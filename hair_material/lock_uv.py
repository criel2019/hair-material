"""Unwrap narrow, authored locks along their root-to-tip arc, then pack the UVs."""

import json

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from .glb import unit


class Lock:
    def __init__(self, spec):
        self.name = spec["name"]
        path = np.asarray(spec["path"], dtype=float)
        width = np.asarray(spec["width"], dtype=float)
        self.facing = spec.get("facing", 1)
        self.depth = float(spec.get("depth", .045))
        self.strokes = np.asarray(spec.get("strokes", []), dtype=float).reshape(-1, 6)
        if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
                or not np.isfinite(path).all() or np.any(np.diff(path[:, 1]) >= 0)
                or width.shape != (len(path),) or not np.isfinite(width).all()
                or np.any(width <= 0) or not 0 < self.depth <= 1
                or self.facing not in (-1, 1) or not np.isfinite(self.strokes).all()):
            raise ValueError(f"Invalid path, width or facing for {self.name}.")
        if len(self.strokes):
            u, start, end, radius, contrast, bend = self.strokes.T
            if (np.any(np.abs(u) >= 1) or np.any(start < 0) or np.any(end > 1)
                    or np.any(end <= start) or np.any(radius <= 0) or np.any(radius > .4)
                    or np.any(np.abs(contrast) > .25) or np.any(np.abs(bend) > .5)):
                raise ValueError(f"Invalid stroke in {self.name}.")
        y = path[::-1, 1]
        self.root, self.tip = y[-1], y[0]
        self.xz = PchipInterpolator(y, path[::-1][:, [0, 2]], extrapolate=False)
        self.width = PchipInterpolator(y, width[::-1], extrapolate=False)
        self.heights = np.linspace(self.root, self.tip, 129)
        center = np.column_stack([self.xz(self.heights), self.heights])
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]

    def coordinates(self, normalized):
        x, y, z = normalized.T
        height = np.clip(y, self.tip, self.root)
        center_x, center_z = self.xz(height).T
        across = (x - center_x) * self.facing
        distance = np.interp(height, self.heights[::-1], self.arc[::-1]) + height - y
        return np.column_stack([across, distance]), across / self.width(height), (
            np.abs(z - center_z) / self.depth)

    def grain_image(self, width=432, height=768):
        u, v = np.meshgrid(np.linspace(-1, 1, width), np.linspace(0, 1, height))
        ink = np.zeros(u.shape, np.float32)
        for location, start, end, radius, contrast, bend in self.strokes:
            along = np.clip((v - start) / (end - start), 0, 1)
            taper = np.sin(np.pi * along) ** .65
            curve = location + bend * np.sin(np.pi * (along - .5))
            spread = radius * (.25 + .75 * taper)
            edge = np.clip((1.35 - abs(u - curve) / spread) / .65, 0, 1)
            ink += contrast * taper * edge ** 2 * (3 - 2 * edge)
        return np.clip(ink, -.25, .25)

    def influence(self, points, normals):
        between = (points[:, 1] < self.root) & (points[:, 1] > self.tip)
        ids = np.flatnonzero(between & (self.facing * normals[:, 2] > .24))
        coordinates, u, depth = self.coordinates(points[ids])
        v = coordinates[:, 1] / self.arc[-1]
        fades = np.clip(np.column_stack([(1 - abs(u)) / .23, (1 - depth) / .45,
                                         np.minimum(v, 1 - v) / .075,
                                         (self.facing * normals[ids, 2] - .24) / .24]), 0, 1)
        weight = np.prod(fades ** 2 * (3 - 2 * fades), axis=1)
        hit = weight > 0
        return ids[hit], u[hit], v[hit], weight[hit]


def surface_metrics(positions, triangles, corners):
    """Return UV orientation, UV-to-surface Jacobian scales and area-weighted geometry."""
    a, b, c = positions[triangles].astype(float).transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    length = np.linalg.norm(e1, axis=1)
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    safe_length = np.maximum(length, 1e-12)
    x = np.einsum("ij,ij->i", e1, e2) / safe_length
    y = np.maximum(area2 / safe_length, 1e-12)
    uv1, uv2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    jac_u = uv1 / safe_length[:, None]
    jac_v = (uv2 - jac_u * x[:, None]) / y[:, None]
    jacobian = np.stack((jac_u, jac_v), axis=-1)
    return np.linalg.det(jacobian), np.linalg.svd(jacobian, compute_uv=False), area2 * .5


def reject_overlap(corners, topology, priority):
    """Keep the closest layer where disconnected sheets cover the same UV area."""
    low, high = corners.min(1), corners.max(1)
    active = np.zeros(len(corners), bool)
    contours = np.ascontiguousarray(corners, dtype=np.float32)
    for index in np.argsort(priority, kind="stable"):
        candidates = np.flatnonzero(active & np.all(low < high[index], axis=1)
                                    & np.all(high > low[index], axis=1))
        for other in candidates:
            if np.isin(topology[index], topology[other]).sum() == 2:
                continue  # Distinct triangles with consistent winding share this edge.
            overlap, _ = cv2.intersectConvexConvex(contours[index], contours[other])
            if overlap > 1e-9:
                break
        else:
            active[index] = True
    return active


class LockLayout:
    def __init__(self, path, xyz, faces):
        self.locks = [Lock(spec) for spec in json.loads(path.read_text(encoding="utf-8-sig"))["locks"]]
        if not self.locks or len({lock.name for lock in self.locks}) != len(self.locks):
            raise ValueError("Supply one or more uniquely named lock guides.")
        self.center = (xyz.min(0) + xyz.max(0)) * .5
        self.scale = np.ptp(xyz, axis=0).max()
        points = (xyz - self.center) / self.scale
        a, b, c = points[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        self.labels = np.zeros(len(faces), np.int32)
        self.uv = np.zeros((*faces.shape, 2), np.float32)
        self.report = []
        centers = points[faces].mean(1)
        _, welded = np.unique(points.round(6), axis=0, return_inverse=True)
        tri = welded[faces]
        for index, lock in enumerate(self.locks, 1):
            metric_uv, _, _ = lock.coordinates(points)
            _, lateral, depth_center = lock.coordinates(centers)
            eligible = (self.labels == 0) & (np.abs(lateral) < 1) & (depth_center < 1)
            eligible &= (centers[:, 1] < lock.root) & (centers[:, 1] > lock.tip)
            eligible &= lock.facing * normals[:, 2] > .30 * np.linalg.norm(normals, axis=1)
            ids = np.flatnonzero(eligible)
            corners = metric_uv[faces[ids]]
            det, scales, area = surface_metrics(points, faces[ids], corners)
            good = (det < -1e-5) & (scales[:, 0] < 2) & (scales[:, 1] > .48)
            good &= scales[:, 0] < 2.8 * scales[:, 1]
            candidate = ids[good]
            selected = reject_overlap(corners[good], tri[candidate], depth_center[candidate])
            accepted = candidate[selected]
            if not len(accepted):
                raise ValueError(f"No non-folded triangles match lock guide {lock.name}.")
            self.labels[accepted] = index
            self.uv[accepted] = metric_uv[faces[accepted]]
            self.report.append({"name": lock.name, "triangles": len(accepted),
                                "distortion_rejected": int((~good).sum()),
                                "overlap_rejected": int((~selected).sum()),
                                "area_fraction": float(area[good][selected].sum() / max(area.sum(), 1e-12))})

    def sample(self, xyz, normals):
        # World-space coordinates give the same sample on both sides of an atlas
        # seam, including the seams between a lock and the automatically unwrapped area.
        points = (xyz - self.center) / self.scale
        ink = np.zeros(len(xyz), np.float32)
        coverage = np.zeros(len(xyz), np.float32)
        for lock in self.locks:
            if not len(lock.strokes):
                continue
            ids, u, v, weight = lock.influence(points, normals)
            source = lock.grain_image()
            for start in range(0, len(ids), 24000):
                block = slice(start, start + 24000)
                vertices = ids[block]
                x = ((u[block] + 1) * (.5 * (source.shape[1] - 1))).astype(np.float32)
                y = (v[block] * (source.shape[0] - 1)).astype(np.float32)
                detail = cv2.remap(source, x[:, None], y[:, None], cv2.INTER_LINEAR)[:, 0]
                blend = (1 - coverage[vertices]) * weight[block]
                ink[vertices] += detail * blend
                coverage[vertices] += blend
        return ink / np.maximum(coverage, 1e-8), coverage

    def tangents(self, xyz, normals, prior):
        points = (xyz - self.center) / self.scale
        result = prior.copy()
        remaining = np.ones(len(xyz), np.float32)
        for lock in self.locks:
            if not len(lock.strokes):
                continue
            ids, _, _, weight = lock.influence(points, normals)
            slope = lock.xz.derivative()(points[ids, 1])[:, 0]
            n = normals[ids]
            along = unit(np.column_stack([slope, np.ones(len(ids)),
                                          -(n[:, 0] * slope + n[:, 1]) / n[:, 2]]))
            along *= np.where(np.sum(along * prior[ids], axis=1) < 0, -1, 1)[:, None]
            amount = remaining[ids] * weight
            result[ids] += (along - prior[ids]) * amount[:, None]
            remaining[ids] -= amount
        return result
