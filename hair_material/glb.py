"""The static, embedded glTF subset used by the hair material baker."""

import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation


COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2",
              5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def unit(values):
    return values / np.maximum(1e-10, np.linalg.norm(values, axis=-1, keepdims=True))


def read(path):
    raw = Path(path).read_bytes()
    if len(raw) < 20 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError("Expected a binary glTF 2.0 file.")
    chunks = {}
    offset = 12
    while offset < len(raw):
        size, tag = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        chunks[tag] = raw[offset:offset + size]
        offset += size
    return json.loads(chunks[b"JSON"]), chunks.get(b"BIN\0", b"")


def decode(doc, data, index):
    spec = doc["accessors"][index]
    dtype = np.dtype(COMPONENTS[spec["componentType"]])
    count, width = spec["count"], WIDTH[spec["type"]]

    def view(view_spec, length, components, component_dtype):
        buffer = doc["bufferViews"][view_spec["bufferView"]]
        if buffer["buffer"] != 0 or "EXT_meshopt_compression" in buffer.get("extensions", {}):
            raise ValueError("External and compressed GLB buffers are unsupported.")
        offset = buffer.get("byteOffset", 0) + view_spec.get("byteOffset", 0)
        stride = buffer.get("byteStride", components * component_dtype.itemsize)
        return np.ndarray((length, components), dtype=component_dtype, buffer=data,
                          offset=offset, strides=(stride, component_dtype.itemsize))

    values = (view(spec, count, width, dtype).copy() if "bufferView" in spec
              else np.zeros((count, width), dtype))
    if sparse := spec.get("sparse"):
        indices = sparse["indices"]
        ids = view(indices, sparse["count"], 1, np.dtype(COMPONENTS[indices["componentType"]]))
        values[ids[:, 0]] = view(sparse["values"], sparse["count"], width, dtype)
    return values


def transform(node):
    if "matrix" in node:
        return np.asarray(node["matrix"]).reshape(4, 4).T
    matrix = np.eye(4)
    matrix[:3, :3] = (Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix()
                      * node.get("scale", [1, 1, 1]))
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


def load_surface(path, names):
    doc, data = read(path)
    positions, normals, triangles, labels = [], [], [], []
    found = set()
    sidedness = set()
    offset = 0

    def visit(index, parent):
        nonlocal offset
        node = doc["nodes"][index]
        world = parent @ transform(node)
        name = node.get("name", f"Mesh {index}")
        if "mesh" in node and (not names or name in names):
            found.add(name)
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                if ("skin" in node or primitive.get("targets") or primitive.get("mode", 4) != 4
                        or "KHR_draco_mesh_compression" in primitive.get("extensions", {})):
                    raise ValueError(f"{name}: expected static, uncompressed triangles.")
                material = (doc["materials"][primitive["material"]] if "material" in primitive else {})
                if material.get("alphaMode", "OPAQUE") != "OPAQUE":
                    raise ValueError(f"{name}: expected an opaque source surface.")
                sidedness.add(material.get("doubleSided", False))
                attrs = primitive["attributes"]
                p = decode(doc, data, attrs["POSITION"]).astype(np.float32)
                f = (decode(doc, data, primitive["indices"])[:, 0] if "indices" in primitive
                     else np.arange(len(p))).reshape(-1, 3).astype(np.int64)
                basis = world[:3, :3]
                if not np.array_equal(world, np.eye(4)):
                    p = (p @ basis.T + world[:3, 3]).astype(np.float32)
                if np.linalg.det(basis) < 0:
                    f = f[:, [0, 2, 1]]
                if "NORMAL" in attrs:
                    n = decode(doc, data, attrs["NORMAL"]).astype(np.float32)
                    if not np.array_equal(basis, np.eye(3)):
                        n = unit(n @ np.linalg.inv(basis)).astype(np.float32)
                else:
                    n = np.zeros_like(p)
                    a, b, c = np.moveaxis(p[f], 1, 0)
                    face_normals = np.cross(b - a, c - a)
                    for corner in f.T:
                        np.add.at(n, corner, face_normals)
                    n = unit(n)
                positions.append(p)
                normals.append(n)
                triangles.append(f + offset)
                labels.append(np.full(len(f), len(labels), dtype=np.int32))
                offset += len(p)
        for child in node.get("children", []):
            visit(child, world)

    scene = doc["scenes"][doc.get("scene", 0)]
    for root in scene.get("nodes", []):
        visit(root, np.eye(4))
    if not positions or set(names) - found:
        raise ValueError(f"Hair meshes missing from the selected scene: {set(names) - found}.")
    if len(sidedness) != 1:
        raise ValueError("Select either one-sided or two-sided hair parts in one bake.")
    faces = np.concatenate(triangles)
    used = np.unique(faces)
    return (np.concatenate(positions)[used], np.concatenate(normals)[used],
            np.searchsorted(used, faces), np.concatenate(labels), sidedness.pop())


class Builder:
    def __init__(self):
        self.doc = {"asset": {"version": "2.0", "generator": "Hair Material Baker"},
                    "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                    "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}],
                    "materials": [], "textures": [], "images": [],
                    "samplers": [{"magFilter": 9729, "minFilter": 9987,
                                  "wrapS": 33071, "wrapT": 33071}]}
        self.data = bytearray()

    def add(self, key, value):
        index = len(self.doc[key])
        self.doc[key].append(value)
        return index

    def blob(self, payload, target=None):
        self.data.extend(b"\0" * (-len(self.data) % 4))
        spec = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(payload)}
        if target is not None:
            spec["target"] = target
        self.data.extend(payload)
        return self.add("bufferViews", spec)

    def accessor(self, values, component, kind, target, bounds=False):
        values = np.ascontiguousarray(values, dtype=COMPONENTS[component])
        spec = {"bufferView": self.blob(values.tobytes(), target), "count": len(values),
                "type": kind, "componentType": component}
        if bounds:
            spec.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        return self.add("accessors", spec)

    def texture(self, name, png):
        index = self.add("images", {"name": name, "bufferView": self.blob(png),
                                    "mimeType": "image/png"})
        return self.add("textures", {"source": index, "sampler": 0})

    def material(self, name, texture, double_sided=False, anisotropy=0, roughness=.60):
        material = {"name": name, "doubleSided": double_sided, "pbrMetallicRoughness": {
            "baseColorTexture": {"index": texture}, "metallicFactor": 0.0,
            "roughnessFactor": roughness}}
        if anisotropy:
            ext = "KHR_materials_anisotropy"
            self.doc["extensionsUsed"] = [ext]
            material["extensions"] = {ext: {"anisotropyStrength": anisotropy}}
        return self.add("materials", material)

    def mesh(self, name, positions, normals, uv, faces, material, tangents=None, colors=None):
        attrs = {"POSITION": self.accessor(positions, 5126, "VEC3", 34962, bounds=True),
                 "NORMAL": self.accessor(normals, 5126, "VEC3", 34962),
                 "TEXCOORD_0": self.accessor(uv, 5126, "VEC2", 34962)}
        if tangents is not None:
            attrs["TANGENT"] = self.accessor(tangents, 5126, "VEC4", 34962)
        if colors is not None:
            attrs["COLOR_0"] = self.accessor(colors, 5126, "VEC3", 34962)
        component = 5123 if len(positions) <= 65536 else 5125
        primitive = {"attributes": attrs, "material": material,
                     "indices": self.accessor(faces.ravel(), component, "SCALAR", 34963)}
        mesh = self.add("meshes", {"name": name, "primitives": [primitive]})
        node = self.add("nodes", {"name": name, "mesh": mesh})
        self.doc["scenes"][0]["nodes"].append(node)

    def write(self, path):
        self.data.extend(b"\0" * (-len(self.data) % 4))
        self.doc["buffers"][0]["byteLength"] = len(self.data)
        spec = json.dumps(self.doc, separators=(",", ":")).encode()
        spec += b" " * (-len(spec) % 4)
        with Path(path).open("wb") as file:
            file.write(struct.pack("<4sII", b"glTF", 2, 28 + len(spec) + len(self.data)))
            file.write(struct.pack("<I4s", len(spec), b"JSON"))
            file.write(spec)
            file.write(struct.pack("<I4s", len(self.data), b"BIN\0"))
            file.write(self.data)
