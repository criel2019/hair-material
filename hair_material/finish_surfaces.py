"""Match a raised hair lock to its surrounding cap by transferring color and normals."""

import argparse
import io
import json
from pathlib import Path
import shutil
import tempfile

import cv2
from numba import njit
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .card import png, project, rasterize
from .crown import smooth
from .decorate_hair import replace_texture, texture_data
from .glb import Builder, decode, read, unit
from .part_layout import split_parts


@njit(cache=True)
def front_surface(triangles, values, size):
    depth = np.full((size, size), -np.inf, np.float32)
    output = np.zeros((size, size, values.shape[-1]), np.float32)
    for index, triangle in enumerate(triangles):
        a, b, c = triangle
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-8:
            continue
        for y in range(max(0, int(np.ceil(min(a[1], b[1], c[1])))),
                       min(size, int(np.floor(max(a[1], b[1], c[1]))) + 1)):
            for x in range(max(0, int(np.ceil(min(a[0], b[0], c[0])))),
                           min(size, int(np.floor(max(a[0], b[0], c[0]))) + 1)):
                u = ((x-a[0])*ac[1] - (y-a[1])*ac[0]) / det
                v = (ab[0]*(y-a[1]) - ab[1]*(x-a[0])) / det
                if u < -1e-5 or v < -1e-5 or u+v > 1.00001:
                    continue
                z = a[2] + ab[2]*u + ac[2]*v
                if z > depth[y, x]:
                    depth[y, x] = z
                    output[y, x] = (1-u-v)*values[index, 0] + u*values[index, 1] + v*values[index, 2]
    return output, np.isfinite(depth)


def sampler(image, xy):
    return np.column_stack([map_coordinates(channel, xy[:, ::-1].T, order=1, mode="nearest")
                            for channel in image.transpose(2, 0, 1)])


def average(image, coverage, sigma):
    density = gaussian_filter(coverage.astype(np.float32), sigma)
    colors = gaussian_filter(image * coverage[..., None], (sigma, sigma, 0))
    return colors / np.maximum(density[..., None], 1e-6)


def component(centers, components, anchor):
    point = np.asarray(anchor, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite normalized XYZ surface anchor.")
    face = np.argmin(np.linalg.norm(centers - point, axis=1))
    return next(ids for ids in components if face in ids)


def rewrite_attribute(builder, index, values):
    accessor = builder.doc["accessors"][index]
    view = builder.doc["bufferViews"][accessor["bufferView"]]
    payload = np.ascontiguousarray(values, dtype="<f4").tobytes()
    if (accessor["componentType"] != 5126 or accessor.get("byteOffset", 0)
            or view.get("byteStride") or view["byteLength"] != len(payload)):
        raise ValueError("Expected a tightly packed float attribute from the hair baker.")
    start = view["byteOffset"]
    builder.data[start:start + len(payload)] = payload


def finish(source, rules, destination):
    doc, binary = read(source)
    if doc["asset"].get("generator") != "Hair Material Baker" or len(doc["meshes"]) != 1:
        raise ValueError("Expected a GLB from the hair baker.")
    mesh = doc["meshes"][0]
    if len(mesh["primitives"]) != 1:
        raise ValueError("Expected one baked hair surface.")
    primitive = mesh["primitives"][0]
    attrs = primitive["attributes"]
    pos, normals, uv, tangents = (decode(doc, binary, attrs[name]).copy()
                                  for name in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT"))
    faces = decode(doc, binary, primitive["indices"]).reshape(-1, 3)
    spec = json.loads(rules.read_text(encoding="utf-8-sig"))
    normalized, _, _, _, components, _, _ = split_parts(pos, faces, np.zeros(len(faces)), None)
    centers = normalized[faces].mean(1)
    cap = component(centers, components, spec["cap_anchor"])
    lock = component(centers, components, spec["lock_anchor"])
    if np.array_equal(cap, lock):
        raise ValueError("The cap and lock anchors must select separate connected surfaces.")
    cap_nodes, lock_nodes = np.unique(faces[cap]), np.unique(faces[lock])
    size = 640
    lower = normalized[cap_nodes, :2].min(0)
    pixels_per_unit = (size - 4) / np.ptp(normalized[cap_nodes, :2], axis=0).max()
    plane = normalized.copy()
    plane[:, :2] = (plane[:, :2] - lower) * pixels_per_unit + 2
    front, coverage = front_surface(plane[faces[cap]], np.column_stack([normals, uv])[faces[cap]], size)
    gentle = average(front[..., :3], coverage, .012 * pixels_per_unit)

    affected = np.empty(0, dtype=np.int64)
    root_weight = np.zeros(len(pos), np.float32)
    sheen_scale = 1.
    if "root_blend" in spec:
        root = spec["root_blend"]
        center, width = np.asarray(root["center"]), np.asarray(root["half_extent"])
        strength = float(root.get("normal_strength", 1.))
        sheen_scale = float(root.get("sheen_scale", 1.))
        if (center.shape != (3,) or width.shape != (3,) or (width <= 0).any()
                or not np.isfinite([center, width]).all()
                or not 0 <= strength <= 1 or not 0 <= sheen_scale <= 1):
            raise ValueError("Invalid root blend box.")
        ratio = np.abs((normalized[cap_nodes] - center) / width)
        weight = np.prod(1 - smooth(.58, 1., ratio), axis=1)
        root_weight[cap_nodes] = weight
        if strength > 0:
            root_normals = average(front[..., :3], coverage, .036 * pixels_per_unit)
            smoothed = unit(sampler(root_normals, plane[cap_nodes, :2]))
            inside = (weight > 0) & (np.linalg.norm(smoothed, axis=1) > .5)
            affected = cap_nodes[inside]
            influence = strength * weight[inside, None]
            normals[affected] = unit(normals[affected] + (smoothed[inside] - normals[affected]) * influence)

    _, lock_coverage = front_surface(plane[faces[lock]], normals[faces[lock]], size)
    ys = np.flatnonzero(lock_coverage.any(axis=1))
    if len(ys) < 2:
        raise ValueError("The selected lock does not have a visible frontal footprint.")
    left = np.argmax(lock_coverage[ys], axis=1)
    right = size - 1 - np.argmax(lock_coverage[ys, ::-1], axis=1)

    def width_coordinate(xy):
        middle = np.interp(xy[:, 1], ys, (left + right) / 2)
        half_width = np.maximum(np.interp(xy[:, 1], ys, (right - left) / 2), 1)
        return np.clip((xy[:, 0] - middle) / half_width, -1, 1)

    lock_xy = plane[lock_nodes, :2]
    transferred = sampler(gentle, lock_xy)
    valid = np.linalg.norm(transferred, axis=1) > .3
    transferred = unit(transferred)
    transferred[:, 0] += .13 * width_coordinate(lock_xy)
    normals[lock_nodes[valid]] = unit(transferred[valid])
    affected = np.concatenate((affected, lock_nodes[valid]))
    tangents[affected, :3] = project(tangents[affected, :3], normals[affected])

    material = doc["materials"][primitive["material"]]["pbrMetallicRoughness"]
    raw, view_index = texture_data(doc, binary, material["baseColorTexture"]["index"])
    with Image.open(io.BytesIO(raw)) as image:
        texture = np.asarray(image.convert("RGBA"))
    if texture.shape[0] != texture.shape[1]:
        raise ValueError("Expected a square hair atlas.")
    donor_rgb = np.zeros((size, size, 4), np.float32)
    donor_rgb[coverage] = sampler(texture.astype(np.float32), front[..., 3:5][coverage] * len(texture) - .5)
    palette = average(donor_rgb, coverage, .006 * pixels_per_unit)

    is_lock = np.zeros(len(faces), np.float32)
    is_lock[lock] = 1
    lock_channel = np.broadcast_to(is_lock[:, None, None], (*faces.shape, 1))
    root_channel = np.zeros((*faces.shape, 1), np.float32)
    root_channel[cap, :, 0] = root_weight[faces[cap]]
    channels = np.concatenate([plane[faces, :2], lock_channel, root_channel], axis=2)
    samples, covered, _ = rasterize(uv[faces], channels, len(texture))
    select = (covered > 0) & (samples[..., 2] > .5)
    xy = samples[select, :2]
    color = sampler(palette, xy)
    matches = color[:, 3] > .5
    if not matches.any():
        raise ValueError("The lock did not sample hair color from its cap.")
    matched_xy = xy[matches]
    cross = width_coordinate(matched_xy)
    along = (matched_xy[:, 1] - ys[0]) / (ys[-1] - ys[0])
    taper = smooth(0., .15, along) * (1 - smooth(.82, 1., along))
    pigment = 1 + taper * (.185 * np.exp(-((cross + .20) / .57) ** 2) - .06 * cross ** 2)
    previous = texture[select]
    values = previous.copy()
    values[matches, :3] = np.rint(np.clip(color[matches, :3] * pigment[:, None], 0, 255))
    values[matches, 3] = np.rint(np.clip(color[matches, 3] * .65, 30, 90))
    result = texture.copy()
    result[select] = values
    matte = (covered > 0) & (samples[..., 3] > 0) & (sheen_scale < 1)
    result[matte, 3] = np.rint(texture[matte, 3] * (1 - (1 - sheen_scale) * samples[matte, 3]))
    touched_texels = select | matte
    _, labels = cv2.distanceTransformWithLabels(1-covered, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    touched = np.zeros(labels.max() + 1, bool)
    touched[labels[touched_texels]] = True
    lookup = np.zeros((labels.max() + 1, 4), np.uint8)
    lookup[labels[touched_texels]] = result[touched_texels]
    padding = (covered == 0) & touched[labels]
    result[padding] = lookup[labels[padding]]

    builder = Builder()
    builder.doc, builder.data = doc, bytearray(binary)
    rewrite_attribute(builder, attrs["NORMAL"], normals)
    rewrite_attribute(builder, attrs["TANGENT"], tangents)
    texture_png = png(result)
    replace_texture(builder, view_index, texture_png)
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    report = {"lock_triangles": len(lock), "cap_triangles": len(cap),
              "lock_texels": int(matches.sum()), "lock_island_texels": int(select.sum()),
              "matte_texels": int(matte.sum()), "normal_vertices": len(np.unique(affected)),
              "vertices": len(pos), "triangles": len(faces)}
    with tempfile.TemporaryDirectory(prefix=".hair-finish-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        builder.write(stage / "hair.glb")
        (stage / "hair_base_color.png").write_bytes(texture_png)
        (stage / "hair_finish.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for name in ("hair_highlights.gd", "hair_highlights.gdshader"):
            shutil.copyfile(Path(__file__).with_name(name), stage / name)
        stage.rename(destination)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        finish(args.source, args.rules, args.output)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        parser.exit(1, f"Hair finish failed: {exc}\n")


if __name__ == "__main__":
    main()
