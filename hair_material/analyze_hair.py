"""Inspect a hair mesh before any reference is painted.

Writes, for an agent or artist deciding what to paint:
- plain renders of the mesh from the front, back and sides (bases for the reference images),
- the same views coloured by connected component with their numbers (for accessory rules),
- hidden surfaces: faces that face a view but sit behind other hair in every view, also from
  cameras around and above the head, so no outer reference can colour them directly. They are split into the inward-facing lining
  (red in `hidden_*.png`) and outward-facing hair covered by another lock (blue),
- per view and kind, a layer render of only those hidden faces plus the layer file that
  `bake_hair --layer-reference` takes. Layers also use a `below` camera (under the hair,
  tilted 20 degrees to the front) for the inside of the crown and the undersides of locks,
- `analysis.json` with component features, an accessory shortlist and the reasons.

Renders use the same orthographic camera frame as `bake_hair` (+Z = front).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .glb import load_surface, unit
from .part_layout import split_parts
from .reference import HairstyleReference

VIEWS = {
    "front": (0., 0., 1.),
    "back": (0., 0., -1.),
    "left": (1., 0., 0.),    # camera on +X: the character's left side
    "right": (-1., 0., 0.),
}
# Layer-only camera for surfaces facing down (the inside of the crown, undersides of locks).
# No outer reference is painted from here, so it never counts as seeing a face. It is tilted
# 20 degrees to the front because reference projection needs a horizontal camera component.
LAYER_VIEWS = {"below": (0., -.94, .342)}
# Exposure cameras only decide what is hidden; nothing is painted from them. The four outer
# views miss surfaces seen at an angle, such as the rims of crown locks seen from above, and a
# layer colour there shows as specks along the lock edges. A head sphere keeps them from
# looking into the cap through the face opening.
EXPOSURE_VIEWS = [(np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a))
                  for e in np.radians([0, 30, 60]) for a in np.radians(np.arange(0, 360, 22.5))]
HEAD_SCALE = .90      # head sphere radius as a share of the radius fitted to the crown
SIZE = 1024
MARGIN = 48
# Decision thresholds, documented in AGENTS.md.
FACING = .30          # a view faces a surface when n·view exceeds this
HIDDEN_SEEN = .25     # ... and the surface counts as hidden when no view sees it more than this
LAYER_SHARE = .03     # offer layers of a kind when its hidden faces make up 3 % of the hair area
VIEW_SHARE = .005     # a view gets its own layer from 0.5 %; smaller groups join their next best view
LAYER_FILL = .07      # ... and only when its pieces fill 7 % of their render (references need 5 %)
REGION_SHARE = .001   # hidden regions under 0.1 % of the hair area are visibility noise and join the outer hair
SAMPLES = np.array([[1/3, 1/3, 1/3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]], np.float32)


def smoothstep(start, stop, value):
    t = np.clip((value - start) / (stop - start), 0, 1)
    return t * t * (3 - 2 * t)


def view_frame(view):
    """The frame of HairstyleReference.projection: image x = side, image y = down, z = toward camera."""
    forward = unit(np.asarray(view, np.float32))
    side = unit(np.cross([0, 1, 0], forward))
    up = np.cross(forward, side)
    return np.column_stack([side, -up, forward]).astype(np.float32)


@njit(cache=True)
def raster_ids(triangles, depths, height, width):
    depth = np.full((height, width), -np.inf, np.float32)
    face = np.full((height, width), -1, np.int32)
    bary = np.zeros((height, width, 2), np.float32)
    for index in range(len(triangles)):
        a, b, c = triangles[index]
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-8:
            continue
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(width - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(height - 1, int(np.floor(max(a[1], b[1], c[1]))))
        da, db, dc = depths[index]
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / det
                v = (ab[0] * (y - a[1]) - ab[1] * (x - a[0])) / det
                if u >= -1e-5 and v >= -1e-5 and u + v <= 1.00001:
                    z = da * (1 - u - v) + db * u + dc * v
                    if z > depth[y, x]:
                        depth[y, x] = z
                        face[y, x] = index
                        bary[y, x, 0] = u
                        bary[y, x, 1] = v
    return depth, face, bary


class View:
    """One orthographic camera fitted to a set of vertices, isotropic, centred on a square canvas."""

    def __init__(self, name, view, points, size=SIZE, margin=MARGIN):
        self.name, self.view, self.size = name, tuple(view), size
        self.frame = view_frame(view)
        coords = points @ self.frame
        self.low = coords.min(0)
        span = np.maximum(np.ptp(coords, 0), 1e-7)
        self.scale = float(min((size - 2 * margin) / span[0], (size - 2 * margin) / span[1]))
        self.offset = (size - span[:2] * self.scale) / 2
        self.depth_span = float(span[2])

    def project(self, points):
        coords = points @ self.frame
        return (coords[:, :2] - self.low[:2]) * self.scale + self.offset, coords[:, 2]

    def render(self, xyz, faces, factor=1):
        pixels, z = self.project(xyz)
        triangles = (pixels * factor + (factor - 1) / 2)[faces].astype(np.float32)
        return raster_ids(triangles, z[faces].astype(np.float32), self.size * factor, self.size * factor)

    def first_hit(self, depth, points):
        """1 where a point is the nearest surface on its pixel, as clean_strands._first_hit."""
        pixels, z = self.project(points)
        x = np.clip(np.rint(pixels[:, 0]).astype(int), 0, self.size - 1)
        y = np.clip(np.rint(pixels[:, 1]).astype(int), 0, self.size - 1)
        residual = depth[y, x] - z
        limit = max(.015 * max(self.depth_span, .001), 2.6 / max(self.scale, 1e-6))
        return 1 - smoothstep(.1 * limit, limit, residual), x, y


def shaded(view, xyz, normals, faces):
    """Plain clay render with alpha, supersampled twice."""
    depth, face, bary = view.render(xyz, faces, 2)
    covered = face >= 0
    corner_normals = normals[faces[np.maximum(face, 0)]]
    u, v = bary[..., 0:1], bary[..., 1:2]
    n = unit(corner_normals[..., 0, :] * (1 - u - v) + corner_normals[..., 1, :] * u + corner_normals[..., 2, :] * v)
    facing = np.abs(n @ view.frame[:, 2])
    light = np.abs(n @ unit(view.frame[:, 2] - .55 * view.frame[:, 1] + .25 * view.frame[:, 0]))
    gray = np.where(covered, .30 + .40 * facing + .30 * light, 0)
    rgba = np.dstack([gray, gray, gray, covered.astype(np.float32)]).astype(np.float32)
    rgba[..., :3] *= rgba[..., 3:]
    rgba = cv2.resize(rgba, (view.size, view.size), interpolation=cv2.INTER_AREA)
    rgb = rgba[..., :3] / np.maximum(rgba[..., 3:], 1e-6)
    return np.dstack([rgb, rgba[..., 3]])


def save_rgba(path, rgba):
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(path)


def palette(count):
    hues = (np.arange(count) * 0.61803398875) % 1
    hsv = np.stack([hues * 179, np.full(count, 150), np.full(count, 235)], 1).astype(np.uint8)
    return cv2.cvtColor(hsv[None], cv2.COLOR_HSV2RGB)[0].astype(np.float32) / 255


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def label_render(view, xyz, normals, faces, face_component, colors):
    """Components in flat colours with their numbers on the largest visible area."""
    _, face, _ = view.render(xyz, faces)
    covered = face >= 0
    component = np.where(covered, face_component[np.maximum(face, 0)], -1)
    base = shaded(view, xyz, normals, faces)
    rgb = np.where(covered[..., None], colors[np.maximum(component, 0)] * (.55 + .45 * base[..., :3]), 1)
    image = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(image)
    text_font = font(22)
    shown = []
    for index in np.unique(component[covered]):
        region = (component == index).astype(np.uint8)
        if region.sum() < 60:
            continue
        distance = cv2.distanceTransform(region, cv2.DIST_L2, 3)
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        draw.text((int(x), int(y)), str(int(index)), fill=(0, 0, 0), font=text_font, anchor="mm",
                  stroke_width=3, stroke_fill=(255, 255, 255))
        shown.append(int(index))
    return image, shown


def face_samples(xyz, normals, faces, double_sided=False):
    """Sample points and the normal of the side a renderer shows. A single-sided mesh shows the
    side its winding faces; smoothed vertex normals point elsewhere on the folded edges of strand
    cards, and a layer colour there shows on the outside. A double-sided mesh shows both sides,
    so its face keeps the side its vertex normals name."""
    points = np.einsum("sk,fkc->fsc", SAMPLES, xyz[faces])
    corners = xyz[faces]
    geometric = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    authored = normals[faces].mean(1)
    if double_sided:
        geometric *= np.where(np.einsum("fc,fc->f", geometric, authored) < 0, -1, 1)[:, None]
    return points, geometric.astype(np.float32)


def visibility(view, depth, points, face_normals):
    """Per face: facing and first-hit share."""
    count = len(points)
    first, _, _ = view.first_hit(depth, points.reshape(-1, 3))
    facing = face_normals @ view.frame[:, 2]
    return facing, first.reshape(count, -1).mean(1)


def component_features(xyz, faces, fit_faces, pieces, areas, total_area):
    normalized_scale = np.ptp(xyz, 0).max()
    edges = np.sort(np.concatenate([fit_faces[:, [0, 1]], fit_faces[:, [1, 2]], fit_faces[:, [2, 0]]]), 1)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    open_edge = (counts[inverse] == 1).reshape(3, -1).any(0)
    features = []
    for index, piece in enumerate(pieces):
        points = xyz[np.unique(faces[piece])]
        centred = points - points.mean(0)
        extents = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(centred.T)) if len(points) > 3 else np.ones(3), 0))[::-1]
        features.append({
            "component": index,
            "triangles": int(len(piece)),
            "area_share": round(float(areas[piece].sum() / total_area), 4),
            "size": [round(float(v), 3) for v in np.ptp(points, 0) / normalized_scale],
            "centre": [round(float(v), 3) for v in
                       (points.mean(0) - (xyz.max(0) + xyz.min(0)) / 2) / normalized_scale],
            "elongation": round(float(extents[0] / max(extents[1], 1e-9)), 2),
            "flatness": round(float(extents[2] / max(extents[0], 1e-9)), 3),
            "closed": bool(not open_edge[piece].any()),
        })
    return features


def accessory_shortlist(features, limit=12):
    """Ranked hints only. Shape cannot tell a bow from a hair bun; the agent decides from the
    component images and the design sentence."""
    ranked = []
    for item in features:
        if item["area_share"] < .002 or item["area_share"] > .15:
            continue
        reasons = []
        if item["closed"]:
            reasons.append("closed surface")
        if item["flatness"] > .25:
            reasons.append("thick for a strand card")
        if item["elongation"] < 2.2:
            reasons.append("compact, not strand-shaped")
        if len(reasons) >= 2:
            ranked.append((len(reasons), item["area_share"], {"component": item["component"], "reasons": reasons}))
    ranked.sort(key=lambda entry: (-entry[0], -entry[1]))
    return [entry[2] for entry in ranked[:limit]]


def fit_cap(xyz):
    """Centre and radius of the sphere that best fits the top 40 % of the hair: roughly the head."""
    top = xyz[xyz[:, 1] > xyz[:, 1].max() - .4 * np.ptp(xyz[:, 1])].astype(np.float64)
    system = np.column_stack([2 * top, np.ones(len(top))])
    solution, *_ = np.linalg.lstsq(system, (top ** 2).sum(1), rcond=None)
    centre = solution[:3]
    return centre.astype(np.float32), float(np.sqrt(max(solution[3] + centre @ centre, 1e-12)))


def head_sphere(centre, radius, rings=24, segments=48):
    theta = np.linspace(0, np.pi, rings + 1)
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    xyz = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3) * radius + centre
    faces = []
    for r in range(rings):
        for s in range(segments):
            a, b = r * segments + s, r * segments + (s + 1) % segments
            faces += [(a, b, a + segments), (b, b + segments, a + segments)]
    return xyz.astype(np.float32), np.asarray(faces, np.int64)


def exposed(xyz, faces, points, face_normals, centre, radius, double_sided):
    """Largest share of each face seen by an exposure camera, with the head in place. A
    double-sided surface shows the same texels from behind, as at the rims of thin locks."""
    head_xyz, head_faces = head_sphere(centre, HEAD_SCALE * radius)
    all_xyz = np.concatenate([xyz, head_xyz])
    all_faces = np.concatenate([faces, head_faces + len(xyz)])
    best = np.zeros(len(faces), np.float32)
    for direction in EXPOSURE_VIEWS:
        view = View("exposure", direction, xyz)
        depth, _, _ = view.render(all_xyz, all_faces)
        f, first = visibility(view, depth, points, face_normals)
        best = np.maximum(best, first * smoothstep(.07, .40, np.abs(f) if double_sided else f))
    return best


def face_neighbours(faces):
    """Faces sharing an edge, as a sparse matrix."""
    edges = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1).reshape(-1, 2), 1)
    owner = np.repeat(np.arange(len(faces)), 3)
    _, edge = np.unique(edges, axis=0, return_inverse=True)
    order = np.argsort(edge.ravel(), kind="stable")
    same = np.flatnonzero(edge.ravel()[order][1:] == edge.ravel()[order][:-1])
    a, b = owner[order][same], owner[order][same + 1]
    pairs = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(faces),) * 2)
    return (pairs + pairs.T).tocsr()


def regions(mask, neighbours, areas):
    """Edge-connected regions of the faces in mask: the faces, each face's region label and
    each face's region area."""
    selected = np.flatnonzero(mask)
    if not len(selected):
        return selected, selected, np.zeros(0)
    _, label = connected_components(neighbours[selected][:, selected], directed=False)
    return selected, label, np.bincount(label, areas[selected])[label]


def clean_regions(mask, neighbours, areas, total_area):
    """Visibility is judged per triangle, so single triangles flip in and out along a strand.
    Hidden regions too small to be a layer of hair go back to the outer hair, and small holes
    inside a hidden region join it: a layer colour must cover whole stretches of a lock, never a
    lone triangle among outer strands. Larger regions keep their exact outline, so a hidden lock
    is not shortened at its ends."""
    mask = mask.copy()
    selected, _, area = regions(mask, neighbours, areas)
    mask[selected[area < REGION_SHARE * total_area]] = False
    # A hole is a small open region bordered by hidden faces; a separate small piece of the mesh
    # with no hidden neighbour stays outer hair.
    selected, label, area = regions(~mask, neighbours, areas)
    small = area < REGION_SHARE * total_area
    touches = np.asarray(neighbours[selected] @ mask.astype(np.float64)).ravel() > 0
    bordered = np.bincount(label, touches & small, label.max() + 1 if len(label) else 0) > 0
    mask[selected[small & bordered[label]]] = True
    return mask


def layer_fill(view, xyz, faces, chosen):
    """Share of the layer render its pieces cover; scattered slivers cannot be read back as a reference."""
    vertices, local = np.unique(faces[chosen].ravel(), return_inverse=True)
    _, face, _ = View("fill", view.view, xyz[vertices]).render(xyz[vertices], local.reshape(-1, 3))
    return float((face >= 0).mean())


def self_test(path, positions, faces, view, placement=None):
    """IoU of a base render read back as a reference: close to 1, or the cameras disagree."""
    reference = HairstyleReference.load(path, None)
    return float(reference.projection(positions, faces, np.asarray(view, np.float32), placement=placement).iou)


def write_layer(output, layer_name, view, xyz, normals, faces, chosen):
    sub_faces = faces[chosen]
    vertices, local = np.unique(sub_faces.ravel(), return_inverse=True)
    local = local.reshape(-1, 3)
    layer_view = View(layer_name, view.view, xyz[vertices])
    base = output / f"base_{layer_name}.png"
    save_rgba(base, shaded(layer_view, xyz[vertices], normals[vertices], local))
    # The exact camera of the base render. A scattered layer has specks the reference loader
    # discards as noise, so fitting its image by the silhouette's bounding box would drift.
    placement = {"low": [float(v) for v in layer_view.low[:2]], "scale": layer_view.scale / layer_view.size,
                 "offset": [float(v) for v in (layer_view.offset + .5) / layer_view.size]}
    (output / f"{layer_name}.json").write_text(json.dumps(
        {"view": list(view.view), "triangles": int(len(faces)), "placement": placement,
         "faces": np.flatnonzero(chosen).tolist()}), encoding="utf-8")
    return self_test(base, xyz[vertices], local, view.view, placement)


def analyze(mesh, nodes, output):
    xyz, normals, faces, _, double_sided = load_surface(mesh, nodes)
    xyz, normals = xyz.astype(np.float32), unit(normals.astype(np.float32))
    _, _, _, fit_faces, pieces, _, _ = split_parts(xyz, faces, np.zeros(len(faces), np.int32), None)
    face_component = np.empty(len(faces), np.int32)
    for index, piece in enumerate(pieces):
        face_component[piece] = index
    areas = .5 * np.linalg.norm(np.cross(xyz[faces[:, 1]] - xyz[faces[:, 0]], xyz[faces[:, 2]] - xyz[faces[:, 0]]), axis=1)
    total_area = float(areas.sum())
    colors = palette(len(pieces))
    points, face_normals = face_samples(xyz, normals, faces, double_sided)
    output.mkdir(parents=True, exist_ok=True)

    views, facing, seen, view_reports = {}, {}, {}, {}
    for name, direction in VIEWS.items():
        view = View(name, direction, xyz)
        depth, _, _ = view.render(xyz, faces)
        f, first = visibility(view, depth, points, face_normals)
        views[name], facing[name] = view, f
        seen[name] = first * smoothstep(.07, .40, f)
        save_rgba(output / f"base_{name}.png", shaded(view, xyz, normals, faces))
        image, _ = label_render(view, xyz, normals, faces, face_component, colors)
        image.save(output / f"components_{name}.png")
        view_reports[name] = {"direction": list(direction), "base": f"base_{name}.png",
                              "components": f"components_{name}.png", "hidden": f"hidden_{name}.png",
                              "self_test_iou": round(self_test(output / f"base_{name}.png", xyz, faces, direction), 4)}

    for name, direction in LAYER_VIEWS.items():
        view = View(name, direction, xyz)
        depth, _, _ = view.render(xyz, faces)
        views[name], facing[name] = view, visibility(view, depth, points, face_normals)[0]
    names = list(VIEWS) + list(LAYER_VIEWS)
    facing_all = np.stack([facing[n] for n in names])
    seen_all = np.stack([seen[n] for n in VIEWS]).max(0)
    best = facing_all.argmax(0)
    cap_centre, cap_radius = fit_cap(xyz)
    exposure = exposed(xyz, faces, points, face_normals, cap_centre, cap_radius, double_sided)
    hidden = (facing_all.max(0) > FACING) & (seen_all < HIDDEN_SEEN) & (exposure < HIDDEN_SEEN)
    neighbours = face_neighbours(faces)
    hidden = clean_regions(hidden, neighbours, areas, total_area)
    outward = np.einsum("fc,fc->f", face_normals, xyz[faces].mean(1) - cap_centre) > 0
    kinds = {"lining": clean_regions(hidden & ~outward, neighbours, areas, total_area)}
    kinds["under"] = clean_regions(hidden & ~kinds["lining"], neighbours, areas, total_area)

    # Every hidden face of a kind goes to exactly one layer, so no hidden face is left to the
    # outer fill next to a painted neighbour: views with too few faces hand them to the next best.
    hidden_views = [{"view": name, "direction": list(views[name].view)} for name in names]
    layers = []
    for kind, select in kinds.items():
        share = float(areas[select].sum() / total_area)
        allowed = np.ones(len(names), bool)
        while True:
            owner = np.where(allowed[:, None], facing_all, -np.inf).argmax(0)
            shares = np.array([areas[select & (owner == slot)].sum() / total_area for slot in range(len(names))])
            small = allowed & (shares < VIEW_SHARE)
            for slot in np.flatnonzero(allowed & ~small):
                small[slot] = layer_fill(views[names[slot]], xyz, faces, select & (owner == slot)) < LAYER_FILL
            if not small.any() or allowed.sum() == 1:
                break
            allowed[np.flatnonzero(small)[shares[small].argmin()]] = False
        for slot, name in enumerate(names):
            hidden_views[slot][f"{kind}_share"] = round(float(shares[slot]), 4)
        if share < LAYER_SHARE:
            continue
        for slot, name in enumerate(names):
            chosen = select & (owner == slot)
            if not chosen.any():
                continue
            view = views[name]
            layer_name = f"layer_{name}_{kind}"
            iou = write_layer(output, layer_name, view, xyz, normals, faces, chosen)
            layers.append({
                "name": layer_name, "view": name, "direction": list(view.view), "kind": kind,
                "area_share": round(float(areas[chosen].sum() / total_area), 4),
                "triangles": int(chosen.sum()),
                "components": sorted({int(c) for c in face_component[chosen]}),
                "base": f"base_{layer_name}.png", "layer_file": f"{layer_name}.json",
                "self_test_iou": round(iou, 4)})

    # Hidden faces drawn through the hair: lining red, covered outer hair blue.
    for name in names:
        view = views[name]
        base = shaded(view, xyz, normals, faces)
        rgb = np.where(base[..., 3:] > 0, base[..., :3], 1)
        for select, color in ((kinds["under"], (.12, .35, .95)), (kinds["lining"], (.92, .12, .12))):
            if not select.any():
                continue
            _, hidden_face, _ = view.render(xyz, faces[select])
            rgb = np.where((hidden_face >= 0)[..., None], .45 * rgb + .55 * np.array(color), rgb)
        Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB").save(output / f"hidden_{name}.png")

    features = component_features(xyz, faces, fit_faces, pieces, areas, total_area)
    report = {
        "mesh": str(mesh),
        "nodes": nodes,
        "triangles": int(len(faces)),
        "double_sided": bool(double_sided),
        "components": features,
        "accessory_shortlist": accessory_shortlist(features),
        "hidden": {kind: round(float(areas[select].sum() / total_area), 4) for kind, select in kinds.items()},
        "hidden_views": hidden_views,
        "layers": layers,
        "views": view_reports,
        "thresholds": {"facing": FACING, "hidden_seen": HIDDEN_SEEN, "layer_share": LAYER_SHARE,
                       "view_share": VIEW_SHARE, "layer_fill": LAYER_FILL, "head_scale": HEAD_SCALE,
                       "region_share": REGION_SHARE},
    }
    (output / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--node", action="append", default=[], help="Exact source node name, repeatable.")
    settings = parser.parse_args()
    try:
        report = analyze(settings.mesh, settings.node, settings.output)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Hair analysis failed: {exc}\n")
    summary = {"triangles": report["triangles"], "components": len(report["components"]),
               "hidden": report["hidden"],
               "accessory_shortlist": [item["component"] for item in report["accessory_shortlist"]],
               "self_test_iou": {name: item["self_test_iou"] for name, item in report["views"].items()},
               "layers": [(layer["name"], layer["area_share"], layer["self_test_iou"]) for layer in report["layers"]]}
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    sys.exit(main())
