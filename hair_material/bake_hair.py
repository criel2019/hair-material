"""Bake a static hair GLB and one hair reference image into a single opaque draw."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import xatlas

from .card import HairCard, align_card_charts, bake, card_tangents, direction_agreement, png, project, rasterize
from . import clean_strands
from .crown import CrownGuide
from .glb import Builder, decode, load_surface, read, unit
from .lock_uv import LockLayout, surface_metrics
from .overlays import thin_overlays
from .part_layout import fit_parts
from .reference import HairstyleReference, layer_projection


def unwrap(positions, faces, size):
    atlas = xatlas.Atlas()
    atlas.add_mesh(positions, faces.astype(np.uint32))
    charts = xatlas.ChartOptions()
    charts.fix_winding = True
    packing = xatlas.PackOptions()
    packing.resolution = size
    packing.padding = 6
    atlas.generate(charts, packing)
    vertices, wrapped, uv = atlas[0]
    if not np.array_equal(vertices[wrapped], faces):
        raise ValueError("UV generation did not preserve indexed triangle corners.")
    return vertices, wrapped, uv


def pack_locks(positions, faces, layout, size):
    authored = layout.labels != 0
    welded_xyz, welded = np.unique(positions, axis=0, return_inverse=True)
    groups = []
    initial = xatlas.Atlas()
    for label in np.unique(layout.labels):
        ids = np.flatnonzero(layout.labels == label)
        xyz, source = (welded_xyz, welded[faces[ids]]) if label else (positions, faces[ids])
        used, indices = np.unique(source, return_inverse=True)
        separated = indices.reshape(-1, 3).astype(np.uint32)
        initial.add_mesh(xyz[used], separated)
        groups.append((label, ids, separated))
    charts = xatlas.ChartOptions()
    charts.fix_winding = True
    initial.generate(charts)
    connected = np.empty(faces.shape, np.uint32)
    parameter_groups = []
    offset = 0
    # add_uv_mesh may join coincident UVs before it packs the input islands.
    next_chart_x = initial.width + 2.
    for group_id, (label, ids, separated) in enumerate(groups):
        source, triangles, projected = initial[group_id]
        if not np.array_equal(source[triangles], separated):
            raise ValueError("Lock unwrapping reordered indexed triangle corners.")
        unpacked = projected * np.asarray([initial.width, initial.height], np.float32)
        parameters = unpacked.copy()
        if label:
            for chart_id in range(initial.get_mesh_chart_count(group_id)):
                chart_faces = np.asarray(initial.get_mesh_chart(group_id, chart_id).faces, dtype=int)
                used = triangles[chart_faces]
                q = unpacked[used]
                guide = layout.uv[ids[chart_faces]]
                u1, u2 = (guide[:, 1:, 0] - guide[:, :1, 0]).T
                direction = (q[:, 2] - q[:, 0]) * u1[:, None] - (q[:, 1] - q[:, 0]) * u2[:, None]
                orientation = np.linalg.det(guide[:, 1:] - guide[:, :1])
                lengths = np.maximum(np.linalg.norm(direction, axis=1), 1e-12)
                _, _, area = surface_metrics(positions, faces[ids[chart_faces]], q)
                forward = np.sum(direction * (area * np.sign(orientation) / lengths)[:, None], axis=0)
                magnitude = np.linalg.norm(forward)
                if magnitude > 1e-12:
                    x, y = forward / magnitude
                    # A rigid rotation preserves the chart's angles and texel scale.
                    chart_vertices = np.unique(used)
                    rotated = (unpacked[chart_vertices] - q[0, 0]) @ [[y, x], [-x, y]]
                    rotated -= rotated.min(axis=0)
                    parameters[chart_vertices] = rotated + [next_chart_x, 0]
                    next_chart_x += rotated[:, 0].max() + 2.
        connected[ids] = triangles + offset
        parameter_groups.append(parameters)
        offset += len(projected)
    parameters = np.concatenate(parameter_groups)
    corners = parameters[connected]
    _, _, world_area = surface_metrics(positions / layout.scale, faces, corners)
    area = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() * .5
    input_uv = np.ascontiguousarray(parameters * np.sqrt(world_area.sum() / area), dtype=np.float32)
    density = float(size * np.sqrt(.62 / world_area.sum()))
    failed_density = None
    best = None
    for _ in range(12):
        atlas = xatlas.Atlas()
        atlas.add_uv_mesh(input_uv, connected)
        packing = xatlas.PackOptions()
        packing.resolution = size
        packing.padding = max(2, size // 256)
        packing.rotate_charts = False
        packing.rotate_charts_to_axis = False
        packing.texels_per_unit = density
        atlas.generate(pack_options=packing)
        if atlas.atlas_count == 1 and (atlas.width, atlas.height) == (size, size):
            best = atlas, density
            if failed_density is None or failed_density - density < size * .003:
                break
        else:
            failed_density = density
        density = .9 * density if best is None else .5 * (best[1] + failed_density)
    if best is None:
        raise ValueError(f"Unable to fit the lock layout into one {size} px atlas.")
    atlas, density = best
    vertices, wrapped, packed_uv = atlas[0]
    if not np.array_equal(vertices[wrapped], connected):
        raise ValueError("Lock packing reordered indexed triangle corners.")
    keys_out = np.column_stack([wrapped.ravel(), faces.ravel()])
    vertex_data, indices = np.unique(keys_out, axis=0, return_inverse=True)
    uv = packed_uv[vertex_data[:, 0]]
    mapping = vertex_data[:, 1]
    wrapped = indices.reshape(-1, 3)
    before = np.linalg.det(corners[authored, 1:] - corners[authored, :1])
    packed = uv[wrapped[authored]]
    after = np.linalg.det(packed[:, 1:] - packed[:, :1])
    if np.any(before * after <= 0):
        raise ValueError("Lock packing folded or collapsed a straightened triangle.")
    return mapping, wrapped, uv, {"pixels_per_normalized_unit": round(density, 2),
                                  "occupancy": round(atlas.get_utilization(0), 4)}


def write_authoring(stage, xyz, normal, faces, parts, card_uv, card, controls, colors, *, generated_strands=False):
    laid_out = Builder()
    laid_out.doc["samplers"][0]["wrapS"] = 10497 if generated_strands else 33648
    colored = Builder()
    white = colored.texture("White", png(np.full((2, 2, 3), 255, np.uint8)))
    colored_material = colored.material("Reference Color Before Grain", white, double_sided=True)
    if generated_strands:
        preview = clean_strands.card_preview(card.gradient, controls.grain, controls.gradient)
        pixels = np.rint(preview * 255).astype(np.uint8)
    else:
        height, width = card.image.shape[:2]
        u, v = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
        pixels = card.paint(u.ravel(), v.ravel(), controls.grain, controls.gradient, 1).reshape(height, width, 3)
    texture = laid_out.texture("Large Strand Card", png(pixels))
    material = laid_out.material("Reference Grain and Gradient", texture, double_sided=True)
    linear_colors = np.where(colors <= .04045, colors / 12.92,
                             ((colors + .055) / 1.055) ** 2.4)
    # Lay each fitted hair piece directly on a region of the repeated large card.
    # The overlay uses the exact same UV as the baker, moved only in model space.
    order = sorted(parts, key=lambda part: -len(part["face_ids"]))
    row = 0
    left_edge = 0.
    for part in order:
        vertices, local = np.unique(faces[part["face_ids"]], return_inverse=True)
        local = local.reshape(-1, 3)
        uv = card_uv[vertices]
        colored.mesh(part["name"], xyz[vertices], normal[vertices], uv, local,
                     colored_material, colors=linear_colors[vertices])
        left = np.floor(uv[:, 0].min() * 16) / 16 - .12
        right = np.ceil(uv[:, 0].max() * 16) / 16 + .12
        lane = np.asarray([[left, 0], [right, 0], [right, 1], [left, 1]])
        width = (right - left) * .58
        if left_edge + width > 2.5 and left_edge > 0:
            row += 1
            left_edge = 0.
        offset = np.asarray([left_edge - left * .58, row * 1.15])
        left_edge += width + .065
        scale = np.asarray([.58, -1])
        plane = np.column_stack([lane * scale - [0, offset[1]] + [offset[0], 0], np.zeros(4)])
        pieces = np.column_stack([uv * scale - [0, offset[1]] + [offset[0], 0],
                                  np.full(len(uv), .002)])
        # Draw a pale tint outside the renderer so the actual footprint remains inspectable.
        laid_out.mesh(part["name"] + " On Card", pieces, np.tile([0, 0, 1], (len(uv), 1)),
                      uv, local, material, colors=np.tile([.40, .40, .40], (len(uv), 1)))
        laid_out.mesh(part["name"] + " Card", plane, np.tile([0, 0, 1], (4, 1)), lane,
                      np.asarray([[0, 2, 1], [0, 3, 2]]), material)
    colored.write(stage / "colored_hair_parts.glb")
    laid_out.write(stage / "hair_parts_and_card.glb")


def verify_runtime(path, positions, normals, faces, source):
    doc, raw = read(path)
    mesh = doc["meshes"][0]["primitives"][0]
    attrs = mesh["attributes"]
    actual = decode(doc, raw, mesh["indices"]).reshape(-1, 3)
    for name, expected in (("POSITION", positions), ("NORMAL", normals)):
        if not np.array_equal(decode(doc, raw, attrs[name])[actual], expected[faces]):
            raise RuntimeError(f"{name} changed while baking {source}.")
    tangents = decode(doc, raw, attrs["TANGENT"])[:, :3]
    vertex_normals = decode(doc, raw, attrs["NORMAL"])
    if not (np.allclose(np.linalg.norm(tangents, axis=1), 1, atol=1e-5)
            and np.max(np.abs(np.sum(tangents * vertex_normals, axis=1))) < 1e-5):
        raise RuntimeError(f"Invalid strand tangent in {source}.")


def load_layer(path, layer_file, xyz, faces, generated_strands):
    """A reference painted for one hidden layer: faces under other hair, seen without it."""
    spec = json.loads(Path(layer_file).read_text(encoding="utf-8"))
    concept = HairstyleReference.load(path, None)
    concept.color = clean_strands.pigment_field(concept)
    try:
        projection, chosen = layer_projection(concept, xyz, faces, spec)
    except ValueError as exc:
        raise ValueError(f"{layer_file}: {exc}") from None
    if projection.iou < .65:
        print(f"Warning: {Path(path).name} matches its layer silhouette poorly (IoU {projection.iou:.2f} < 0.65); "
              "its colors are not applied. Paint it over the layer's base render.", file=sys.stderr)
    weight = clean_strands.overlap_pigment_weight(projection, concept) if generated_strands else None
    return {"path": Path(path), "file": Path(layer_file), "faces": chosen, "view": tuple(spec["view"]),
            "concept": concept, "projection": projection, "weight": weight}


def shown_side(normals, winding, agreement=.5):
    """Normals for choosing a reference on a single-sided mesh. A renderer shows only the side a
    triangle's winding faces; on the folded edges of strand cards the smoothed normals point
    elsewhere, and the opposite view's colour would show there in triangle patches. Normals that
    agree with the winding stay smooth; the rest turn toward it."""
    normals = normals * np.where(np.sum(normals * winding, axis=1) < 0, -1, 1)[:, None]
    agree = np.sum(normals * winding, axis=1)
    return unit(normals + 4 * np.maximum(agreement - agree, 0)[:, None] * winding)


def apply_layers(layers, projected, owner, positions, normals):
    """Layer pigment replaces the outer views' pigment on its faces wherever the layer image is confident."""
    color, strength = projected[0].copy(), projected[1].copy()
    for index, layer in enumerate(layers):
        selected = owner == index
        if not selected.any():
            continue
        at, at_normals = positions[selected], normals[selected]
        layer_color, layer_strength = clean_strands.apply_fill(
            clean_strands.sample_pigment(layer["projection"], layer["concept"], at, at_normals, layer["weight"]),
            clean_strands.through_pigment([(layer["projection"], layer["concept"])], at, at_normals))
        outer_color, outer_strength = color[selected], strength[selected]
        under = outer_strength * (1 - layer_strength)
        total = layer_strength + under
        color[selected] = ((layer_color * layer_strength[:, None] + outer_color * under[:, None])
                           / np.maximum(total, 1e-6)[:, None])
        strength[selected] = total
    return color.astype(np.float32), strength.astype(np.float32)


def finish(controls):
    started = time.perf_counter()
    strand_finish = getattr(controls, "strand_finish", "legacy")
    clean = strand_finish == "clean"
    generated_strands = clean and controls.reference_kind == "hairstyle" and controls.grain_card is None
    concept = None
    if controls.reference_kind == "hairstyle":
        concept = HairstyleReference.load(controls.reference, controls.crop)
        if clean:
            concept.color = clean_strands.pigment_field(concept)
        if controls.grain_card is not None:
            reference = HairCard.load(controls.grain_card, None)
        else:
            image = clean_strands.card_preview(concept.gradient) if generated_strands else concept.make_card_image()
            reference = HairCard.from_image(image)
        reference.gradient = concept.gradient
    else:
        reference = HairCard.load(controls.reference, controls.crop)
    xyz, normals, faces, primitive, double_sided = load_surface(controls.mesh, controls.node)
    if np.any(~np.isfinite(xyz)) or np.any(~np.isfinite(normals)):
        raise ValueError("Mesh contains non-finite positions or normals.")
    begin_mesh = time.perf_counter()
    if np.ptp(xyz[:, 1]) < 1e-8:
        raise ValueError("Hair must have vertical extent in glTF Y-up coordinates.")
    heights = (xyz[:, 1].max() - xyz[:, 1]) / np.ptp(xyz[:, 1])
    source, part_faces, card_uv, field, parts = fit_parts(
        xyz, normals, faces, primitive, controls.root, controls.parts, controls.density)
    projection = None
    overlap_weight = None
    if concept is not None:
        face_owners = None
        if not clean and controls.reference_detail != "off" and controls.grain > 0 and len(parts) > 1:
            face_owners = np.full(len(faces), -1, np.int32)
            for index, part in enumerate(parts):
                face_owners[part["face_ids"]] = index
        projection = concept.projection(xyz, faces, controls.reference_view, face_owners)
        if generated_strands:
            overlap_weight = clean_strands.overlap_pigment_weight(projection, concept)
    views = []
    if clean and concept is not None:
        views.append((concept, projection, overlap_weight, controls.reference, controls.reference_view))
        for path, view in getattr(controls, "extra_references", []):
            extra = HairstyleReference.load(path, None)
            extra.color = clean_strands.pigment_field(extra)
            extra_projection = extra.projection(xyz, faces, view, None)
            views.append((extra, extra_projection,
                          clean_strands.overlap_pigment_weight(extra_projection, extra) if generated_strands else None,
                          path, view))
        for _, view_projection, _, path, view in views:
            if view_projection.iou < .65:
                print(f"Warning: {path.name} matches the mesh silhouette poorly from view "
                      f"{tuple(round(float(x), 3) for x in view)} (IoU {view_projection.iou:.2f} < 0.65); "
                      "its colors are not applied. Make the reference from this mesh at that view.",
                      file=sys.stderr)
    layers = [load_layer(path, layer_file, xyz, faces, generated_strands)
              for path, layer_file in getattr(controls, "layer_references", [])]

    def pigment(at, at_normals):
        return clean_strands.combine_views([
            clean_strands.sample_pigment(view_projection, view_concept, at, at_normals, weight)
            for view_concept, view_projection, weight, _, _ in views])

    def filled_pigment(at, at_normals):
        # Unseen surfaces continue the reference straight through, under the observed color.
        return clean_strands.apply_fill(pigment(at, at_normals), clean_strands.through_pigment(
            [(view_projection, view_concept) for view_concept, view_projection, _, _, _ in views],
            at, at_normals))

    unseen_vertices = int((pigment(xyz, normals)[1] < .45).sum()) if views else 0
    color = None
    if controls.authoring:
        base_projection = None
        if views:
            base_projection = filled_pigment(xyz, normals)
        elif projection is not None:
            base_projection = projection.sample(concept, xyz, normals)
        color = (reference.paint(np.zeros_like(heights), heights, 0, controls.gradient, 1,
                                 projected=base_projection) / 255).astype(np.float32)
    transfer_detail = (not clean and projection is not None and projection.allows_detail
                       and controls.reference_detail == "auto" and controls.grain > 0)
    shading_normals, overlays = (thin_overlays(projection, xyz, normals, faces, parts)
                                 if transfer_detail else (normals, []))
    part_xyz, part_normals = xyz[source], normals[source]
    # Prepare card patches for broad surfaces before allocating the final UVs.
    # Coil/ribbon pieces retain their explicitly unwound positions on the card.
    patch_source, patch_faces, _ = unwrap(part_xyz, part_faces, 512)
    patch_xyz, patch_normals = part_xyz[patch_source], part_normals[patch_source]
    patch_field, patch_uv = field[patch_source], card_uv[patch_source].copy()
    surface_parts = [part["face_ids"] for part in parts if part["fit"] == "surface"]
    if surface_parts:
        patch_ids, local = np.unique(patch_faces[np.concatenate(surface_parts)].ravel(), return_inverse=True)
        if projection is not None and controls.reference_flow > 0:
            patch_field[patch_ids], _ = projection.guide_flow(
                concept, patch_xyz[patch_ids], patch_normals[patch_ids],
                patch_field[patch_ids], controls.reference_flow)
        patch_uv[patch_ids, 0] = align_card_charts(
            patch_xyz[patch_ids], patch_normals[patch_ids], patch_field[patch_ids], local.reshape(-1, 3),
            patch_uv[patch_ids, 0], patch_source[patch_ids], controls.density, smooth_flow=generated_strands)
    layout_seconds = time.perf_counter() - begin_mesh
    color_v = heights[source[patch_source]]
    lock_layout = LockLayout(controls.lock_layout, xyz, faces) if controls.lock_layout else None
    packing = None
    if lock_layout is None:
        mapping, wrapped, uv = unwrap(patch_xyz, patch_faces, controls.size)
    else:
        mapping, wrapped, uv, packing = pack_locks(patch_xyz, patch_faces, lock_layout, controls.size)
    patch_normals = shading_normals[source[patch_source]]
    surface = np.column_stack([patch_uv[mapping], color_v[mapping]])
    crown = CrownGuide(controls.crown_guide, xyz, faces, primitive) if controls.crown_guide else None
    if concept is not None or crown is not None or lock_layout is not None:
        surface = np.column_stack([surface, patch_xyz[mapping], part_normals[patch_source[mapping]]])
    corners = surface[wrapped]
    if crown is not None:
        guided_faces = patch_faces[crown.face_mask > 0]
        vertices, local_faces = np.unique(guided_faces.ravel(), return_inverse=True)
        prior = card_tangents(patch_xyz, patch_normals, guided_faces, patch_uv[:, 0], patch_field)
        patch_field[vertices] = crown.tangents(patch_xyz[vertices], patch_normals[vertices], prior[vertices],
                                              local_faces.reshape(-1, 3), patch_source[vertices])
        mask = np.broadcast_to(crown.face_mask[:, None, None], (len(faces), 3, 1))
        corners = np.concatenate([corners, mask], axis=2)
    winding_channel = None
    if clean and concept is not None and not double_sided:
        winding_channel = corners.shape[2]
        winding = unit(np.cross(xyz[faces[:, 1]] - xyz[faces[:, 0]], xyz[faces[:, 2]] - xyz[faces[:, 0]]))
        corners = np.concatenate([corners, np.broadcast_to(winding[:, None, :], (len(faces), 3, 3))], axis=2)
    layer_channel = None
    if layers:
        layer_channel = corners.shape[2]
        owner = np.zeros(len(faces), np.float32)
        for index, layer in enumerate(layers):
            owner[layer["faces"]] = index + 1
        corners = np.concatenate([corners, np.broadcast_to(owner[:, None, None], (len(faces), 3, 1))], axis=2)
    if transfer_detail:
        corners = np.concatenate([corners, patch_field[mapping][wrapped]], axis=2)
    if generated_strands:
        from .clump_tone import corner_tone

        corners = np.concatenate([corners, corner_tone(corners)], axis=2)
    points, coverage, footprint = rasterize(uv[wrapped], corners, controls.size)
    clump_tone = points[:, :, -1] if generated_strands else None
    projected = None
    reference_detail = None
    if concept is not None:
        valid = coverage != 0
        positions, normals_at_texels = points[valid, 3:6], points[valid, 6:9]
        if winding_channel is not None:
            normals_at_texels = shown_side(unit(normals_at_texels),
                                           unit(points[valid, winding_channel:winding_channel + 3]))
        if clean:
            projected = filled_pigment(positions, normals_at_texels)
            if layers:
                owner = np.rint(points[valid, layer_channel]).astype(np.int64) - 1
                projected = apply_layers(layers, projected, owner, positions, normals_at_texels)
        elif transfer_detail:
            projected, reference_detail = projection.sample_registered(
                concept, positions, normals_at_texels, points[valid, -3:])
        else:
            projected = projection.sample(concept, positions, normals_at_texels)
    texture = bake(reference, points, coverage, footprint, controls.grain, controls.gradient,
                   1, projected, crown, lock_layout if controls.lock_detail != "legacy" else None,
                   controls.lock_detail, reference_detail, generated_strands=generated_strands,
                   clump_tone=clump_tone)
    if lock_layout is not None and controls.lock_detail == "authored":
        patch_field = lock_layout.tangents(patch_xyz, patch_normals, patch_field)
    tangent = project(patch_field, patch_normals)
    tangent = np.column_stack([tangent, np.ones(len(tangent))])
    if lock_layout is not None:
        # Remove seam duplicates only when all exported vertex data agree.
        attributes = np.column_stack([patch_xyz[mapping], patch_normals[mapping],
                                      uv, tangent[mapping]]).astype(np.float32)
        _, unique, indices = np.unique(attributes, axis=0, return_index=True, return_inverse=True)
        mapping, uv, wrapped = mapping[unique], uv[unique], indices[wrapped]
        surface = surface[unique]
    atlas_png = png(texture)

    destination = controls.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with tempfile.TemporaryDirectory(prefix=".hair-bake-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        runtime = stage / "hair.glb"
        output = Builder()
        material_name = "Hair - Clean Strand Bake" if clean else "Hair - Baked Grain"
        material = output.material(material_name, output.texture("Hair Base Color", atlas_png),
                                   double_sided=double_sided, anisotropy=.25, roughness=.74)
        output.mesh("Baked Hair", patch_xyz[mapping], patch_normals[mapping], uv, wrapped,
                    material, tangent[mapping])
        output.write(runtime)
        verify_runtime(runtime, xyz, shading_normals, faces, controls.mesh)
        (stage / "hair_base_color.png").write_bytes(atlas_png)
        (stage / "grain_card.png").write_bytes(png(np.rint(reference.image * 255).astype(np.uint8)))
        if controls.authoring:
            write_authoring(stage, patch_xyz, patch_normals, patch_faces, parts, patch_uv,
                            reference, controls, color[source[patch_source]], generated_strands=generated_strands)
            if lock_layout is not None:
                card = np.hstack([lock.grain_image() for lock in lock_layout.locks])
                preview = np.rint(np.clip(.5 + card * 2, 0, 1) * 255).astype(np.uint8)
                (stage / "lock_strand_card.png").write_bytes(png(preview))
        for name in ("hair_highlights.gdshader", "hair_highlights.gd"):
            shutil.copyfile(Path(__file__).with_name(name), stage / name)
        report = {
            "mesh": str(controls.mesh.resolve()), "reference": str(controls.reference.resolve()),
            "mesh_sha256": hashlib.sha256(controls.mesh.read_bytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(controls.reference.read_bytes()).hexdigest(),
            "reference_kind": controls.reference_kind,
            "reference_silhouette_iou": round(projection.iou, 4) if concept is not None else None,
            "reference_views": [{"reference": str(Path(path).resolve()), "view": [float(x) for x in view],
                                 "silhouette_iou": round(view_projection.iou, 4)}
                                for _, view_projection, _, path, view in views],
            "layer_references": [{"reference": str(layer["path"].resolve()), "layer": str(layer["file"].resolve()),
                                  "view": [float(x) for x in layer["view"]], "triangles": int(len(layer["faces"])),
                                  "silhouette_iou": round(layer["projection"].iou, 4)} for layer in layers],
            "unseen_vertices": unseen_vertices,
            "reference_color_texels": int((projected[1] > .15).sum()) if projected is not None else 0,
            "reference_detail": ("off" if clean else controls.reference_detail) if concept is not None else None,
            "reference_detail_texels": int((reference_detail[1] > .15).sum()) if reference_detail is not None else 0,
            "overlay_shading_vertices": overlays,
            "grain_card": str(controls.grain_card.resolve()) if controls.grain_card else None,
            "grain_card_sha256": (hashlib.sha256(controls.grain_card.read_bytes()).hexdigest()
                                  if controls.grain_card else None),
            "part_rules": str(controls.parts.resolve()) if controls.parts else None,
            "crown_guide": str(controls.crown_guide.resolve()) if controls.crown_guide else None,
            "lock_layout": str(controls.lock_layout.resolve()) if controls.lock_layout else None,
            "lock_layout_sha256": (hashlib.sha256(controls.lock_layout.read_bytes()).hexdigest()
                                   if controls.lock_layout else None),
            "lock_detail": controls.lock_detail if lock_layout else None,
            "lock_guides": lock_layout.report if lock_layout else [],
            "lock_packing": packing,
            "part_rules_sha256": (hashlib.sha256(controls.parts.read_bytes()).hexdigest()
                                  if controls.parts else None),
            "parts": len(parts), "triangles": len(faces), "vertices_before": len(xyz),
            "vertices_after": len(mapping), "runtime_primitives": 1,
            "geometry_and_normals_verified": True, "source_normals_preserved": not overlays,
            "texture_size": controls.size,
            "covered_texels": int(coverage.sum()), "runtime_glb_bytes": runtime.stat().st_size,
            "grain_alignment_baked": round(direction_agreement(patch_xyz[mapping], patch_field[mapping],
                                                               wrapped, surface[:, 0]), 5) if crown is None else None,
            "crown_guided_triangles": int(crown.face_mask.sum()) if crown else 0,
            "crown_grain_alignment": (crown.alignment(patch_xyz, patch_normals, tangent[:, :3], guided_faces)
                                      if crown else None),
            "part_layout": [dict((k, v) for k, v in part.items() if k != "face_ids")
                            | {"triangles": len(part["face_ids"])} for part in parts],
            "part_layout_seconds": round(layout_seconds, 3),
            "controls": {key: getattr(controls, key) for key in ("grain", "gradient", "density", "root", "crop")},
            "input_seconds": round(begin_mesh - started, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
        }
        if clean:
            report["strand_finish"] = strand_finish
        (stage / "hair_bake.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(destination)
    print(json.dumps(report, ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-kind", choices=("hairstyle", "card"), default="hairstyle",
                        help="The complete hairstyle is the default image input.")
    parser.add_argument("--grain-card", type=Path, help="Optional separate texture for this hairstyle's grain.")
    parser.add_argument("--reference-view", type=float, nargs=3, default=(0., 0., 1.),
                        metavar=("X", "Y", "Z"), help="From the center of the mesh toward the concept camera.")
    parser.add_argument("--extra-reference", action="append", nargs=4, default=[],
                        metavar=("IMAGE", "X", "Y", "Z"),
                        help="Clean finish: another view of the same hairstyle (e.g. back), made from this mesh "
                             "at view X Y Z. Repeatable. Surfaces no view shows continue the nearest seen color.")
    parser.add_argument("--layer-reference", action="append", nargs=2, default=[], dest="layer_references",
                        type=Path, metavar=("IMAGE", "LAYER_JSON"),
                        help="Clean finish: an image painted over a hidden layer's base render from analyze_hair, "
                             "with that layer's JSON. Its colors replace the outer views' on the layer's faces. "
                             "Repeatable.")
    parser.add_argument("--reference-flow", type=float, default=.68,
                        help="Maximum weight of reference strand direction on broad surfaces, 0–1.")
    parser.add_argument("--reference-detail", choices=("auto", "off"), default="auto",
                        help="Transfer the visible concept strokes, or use only card detail for comparison.")
    parser.add_argument("--strand-finish", choices=("legacy", "clean"), default="legacy",
                        help="Clean uses broad reference color, tapered card strokes and softer dynamic lighting.")
    parser.add_argument("--parts", type=Path,
                        help="Optional normalized region definitions for locks welded together in the source.")
    parser.add_argument("--crown-guide", type=Path,
                        help="Optional root and fade guide for a scalp section.")
    parser.add_argument("--lock-layout", type=Path,
                        help="Root-to-tip surface guides and optional nonrepeating card strokes.")
    parser.add_argument("--lock-detail", choices=("legacy", "soft", "authored"), default="authored",
                        help="Compare original, softened, or authored grain using the same lock UV.")
    parser.add_argument("--node", action="append", default=[], help="Exact source node name, repeatable.")
    parser.add_argument("--size", type=int, choices=(512, 1024, 2048), default=1024)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--root", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Optional crown position in glTF coordinates.")
    parser.add_argument("--grain", type=float, default=1.3, help="Strength of the reference strand detail.")
    parser.add_argument("--gradient", type=float, default=1.0,
                        help="Color contrast around the reference's middle tone: scales root-to-tip variation "
                             "and the projected reference colors alike (0 gives one flat color).")
    parser.add_argument("--density", type=float, default=1.0, help="Across-strand sample frequency.")
    parser.add_argument("--authoring", action="store_true", help="Export separated parts with the large card for review.")
    settings = parser.parse_args()
    if not (0 <= settings.grain <= 4 and 0 <= settings.gradient <= 2 and .15 <= settings.density <= 6):
        parser.error("Use grain 0–4, gradient 0–2 and density 0.15–6.")
    if not 0 <= settings.reference_flow <= 1:
        parser.error("Use reference-flow 0–1.")
    if settings.reference_kind == "card" and settings.grain_card is not None:
        parser.error("--grain-card is for whole-hairstyle inputs.")
    try:
        settings.extra_references = [(Path(item[0]), tuple(float(x) for x in item[1:]))
                                     for item in settings.extra_reference]
    except ValueError:
        parser.error("--extra-reference takes IMAGE X Y Z.")
    if settings.extra_references and (settings.strand_finish != "clean" or settings.reference_kind != "hairstyle"):
        parser.error("--extra-reference requires --strand-finish clean with a hairstyle reference.")
    if settings.layer_references and (settings.strand_finish != "clean" or settings.reference_kind != "hairstyle"):
        parser.error("--layer-reference requires --strand-finish clean with a hairstyle reference.")
    if settings.lock_layout is None and settings.lock_detail != "authored":
        parser.error("--lock-detail requires --lock-layout.")
    try:
        finish(settings)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        parser.exit(1, f"Hair bake failed: {exc}\n")


if __name__ == "__main__":
    main()
