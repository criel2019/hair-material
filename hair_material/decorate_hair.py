"""Apply accessory materials to a baked hair GLB without re-unwrapping its mesh."""

import argparse
import io
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image

from .card import png, rasterize
from .glb import Builder, decode, read
from .part_layout import split_parts


def texture_data(doc, data, index):
    image = doc["images"][doc["textures"][index]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    start = view["byteOffset"]
    return data[start:start + view["byteLength"]], image["bufferView"]


def replace_texture(builder, view_index, payload):
    view = builder.doc["bufferViews"][view_index]
    start = view["byteOffset"]
    end = start + (view["byteLength"] + 3) // 4 * 4
    aligned = payload + b"\0" * (-len(payload) % 4)
    delta = len(aligned) - (end - start)
    builder.data[start:end] = aligned
    view["byteLength"] = len(payload)
    for other in builder.doc["bufferViews"]:
        if other["byteOffset"] >= end:
            other["byteOffset"] += delta


def face_materials(positions, faces, rules):
    normalized, _, _, _, components, _, _ = split_parts(
        positions, faces, np.zeros(len(faces), dtype=np.int32), None)
    assigned = np.zeros(len(faces), dtype=np.int32)
    centers = normalized[faces].mean(axis=1)
    for index, rule in enumerate(rules, 1):
        ids = rule["components"]
        if not ids or min(ids) < 0 or max(ids) >= len(components):
            raise ValueError(f"Invalid components for {rule['name']}.")
        selection = np.concatenate([components[part] for part in ids])
        if "min" in rule or "max" in rule:
            inside = (centers[selection] >= rule["min"]) & (centers[selection] <= rule["max"])
            selection = selection[np.all(inside, axis=1)]
        if not len(selection) or np.any(assigned[selection]):
            raise ValueError(f"Missing or overlapping faces for {rule['name']}.")
        assigned[selection] = index
    return assigned


def accessory_maps(albedo, uv, faces, positions, assigned, rules):
    size = len(albedo)
    # Every contribution is sampled on the original atlas. A separate face ID
    # lets the padding use the nearest original UV texel, including at cut edges.
    face_id = np.broadcast_to(assigned[:, None, None], (len(faces), 3, 1))
    corners = np.concatenate([positions[faces], face_id], axis=2).astype(np.float32)
    data, covered, _ = rasterize(uv[faces], corners, size)
    ids = np.rint(data[..., 3]).astype(np.int32)
    mask = (covered != 0) & (ids > 0)
    if not mask.any():
        raise ValueError("No accessory surfaces covered atlas texels.")
    _, nearest = cv2.distanceTransformWithLabels(1 - covered, cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(nearest.max() + 1, np.int32)
    lookup[nearest[covered != 0]] = ids[covered != 0]
    padded_ids = lookup[nearest]
    result = albedo.copy()
    mr = np.empty((size, size, 3), np.uint8)
    mr[:] = (0, 189, 0)
    stats = []
    for index, rule in enumerate(rules, 1):
        color = np.asarray(rule["color"], dtype=float)
        if color.shape != (3,) or not np.isfinite(color).all() or not ((0 <= color) & (color <= 255)).all():
            raise ValueError(f"Invalid RGB for {rule['name']}.")
        roughness, metalness = (float(rule[k]) for k in ("roughness", "metalness"))
        if not (0 <= roughness <= 1 and 0 <= metalness <= 1):
            raise ValueError(f"Out-of-range material for {rule['name']}.")
        valid = ids == index
        padded = padded_ids == index
        if not valid.any():
            raise ValueError(f"No texture coverage for {rule['name']}.")
        y = data[..., 1][valid]
        factor = .88 + .20 * np.clip((y - y.min()) / max(np.ptp(y), 1e-6), 0, 1)
        values = np.rint(np.clip(color * factor[:, None], 0, 255)).astype(np.uint8)
        colors = np.zeros((nearest.max() + 1, 3), np.uint8)
        colors[nearest[valid]] = values
        result[padded, :3] = colors[nearest[padded]]
        result[padded, 3] = 0
        mr[padded] = (255, round(roughness * 255), round(metalness * 255))
        stats.append({"name": rule["name"], "triangles": int((assigned == index).sum()),
                      "texels": int(valid.sum())})
    return result, mr, stats


def decorate(source, rules_path, destination):
    doc, binary = read(source)
    if (doc["asset"].get("generator") != "Hair Material Baker" or len(doc["meshes"]) != 1
            or len(doc["meshes"][0]["primitives"]) != 1):
        raise ValueError("Expected the single-primitive GLB produced by the hair baker.")
    primitive = doc["meshes"][0]["primitives"][0]
    attrs = primitive["attributes"]
    pbr = doc["materials"][primitive["material"]]["pbrMetallicRoughness"]
    if "metallicRoughnessTexture" in pbr:
        raise ValueError("Use the original baked hair.glb as input for accessory edits.")
    raw, view_index = texture_data(doc, binary, pbr["baseColorTexture"]["index"])
    with Image.open(io.BytesIO(raw)) as image:
        if image.size[0] != image.size[1]:
            raise ValueError("Expected a square baked hair atlas.")
        albedo = np.asarray(image.convert("RGBA"))
    positions = decode(doc, binary, attrs["POSITION"])
    faces = decode(doc, binary, primitive["indices"]).reshape(-1, 3)
    uv = decode(doc, binary, attrs["TEXCOORD_0"])
    rules = json.loads(rules_path.read_text(encoding="utf-8-sig"))["accessories"]
    if not rules:
        raise ValueError("At least one accessory rule is required.")
    assigned = face_materials(positions, faces, rules)
    albedo, mr, stats = accessory_maps(albedo, uv, faces, positions, assigned, rules)

    builder = Builder()
    builder.doc, builder.data = doc, bytearray(binary)
    albedo_png = png(albedo)
    replace_texture(builder, view_index, albedo_png)
    map_png = png(mr)
    pbr["metallicRoughnessTexture"] = {"index": builder.texture("Accessory Roughness and Metalness", map_png)}
    pbr["metallicFactor"] = 1.0
    pbr["roughnessFactor"] = 1.0
    material = doc["materials"][primitive["material"]]
    name = "Hair - Clean Strand Bake" if material.get("name") == "Hair - Clean Strand Bake" else "Hair - Baked Grain"
    material["name"] = f"{name} and Accessories"
    if "KHR_materials_anisotropy" in material.get("extensions", {}):
        del material["extensions"]["KHR_materials_anisotropy"]
        doc["extensionsUsed"].remove("KHR_materials_anisotropy")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with tempfile.TemporaryDirectory(prefix=".hair-accessory-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        builder.write(stage / "hair.glb")
        (stage / "hair_base_color.png").write_bytes(albedo_png)
        (stage / "hair_material.png").write_bytes(map_png)
        (stage / "hair_accessories.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        shutil.copyfile(rules_path, stage / "accessory_rules.json")
        for name in ("hair_highlights.gd", "hair_highlights.gdshader"):
            shutil.copyfile(Path(__file__).with_name(name), stage / name)
        stage.rename(destination)
    print(json.dumps(stats, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hair", type=Path, help="Baked hair.glb")
    parser.add_argument("rules", type=Path, help="JSON accessory materials and connected component selections")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        decorate(args.hair, args.rules, args.output)
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"Accessory bake failed: {exc}\n")


if __name__ == "__main__":
    main()
