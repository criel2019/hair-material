"""Bake broad locks and fine card grain along a guided crown parting."""

import json
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

from .glb import unit
from .part_layout import split_parts


def smooth(low, high, values):
    x = np.clip((values - low) / (high - low), 0.0, 1.0)
    return x * x * (3 - 2 * x)


class CrownGuide:
    def __init__(self, path, positions, faces, primitive):
        spec = json.loads(path.read_text(encoding="utf-8-sig"))
        self.root = np.asarray(spec["root"], dtype=float)
        self.fade = np.asarray(spec["fade_height"], dtype=float)
        self.turns = int(spec.get("card_repeats", 2))
        self.bend = float(spec.get("bend", .4))
        self.grain = float(spec.get("grain", .65))
        if (self.root.shape != (3,) or self.fade.shape != (2,) or self.fade[0] >= self.fade[1]
                or not np.isfinite(self.root).all() or not np.isfinite(self.fade).all()
                or not 1 <= self.turns <= 8 or not abs(self.bend) <= 4 or not 0 <= self.grain <= 2):
            raise ValueError("Invalid crown guide settings.")
        _, _, _, _, components, _, _ = split_parts(positions, faces, primitive, None)
        lo, hi = positions.min(0), positions.max(0)
        self.origin = (lo + hi) / 2
        self.scale = (hi - lo).max()
        selected = spec.get("components")
        if "surface_anchor" in spec:
            anchor = np.asarray(spec["surface_anchor"], dtype=float)
            if selected is not None or anchor.shape != (3,) or not np.isfinite(anchor).all():
                raise ValueError("Use one finite crown surface anchor or a list of components.")
            target = self.origin + anchor * self.scale
            centers = positions[faces].mean(axis=1)
            closest = np.argmin(np.sum((centers - target)**2, axis=1))
            selected = [index for index, component in enumerate(components) if closest in component]
        if not selected or min(selected) < 0 or max(selected) >= len(components):
            raise ValueError("Invalid crown guide components.")
        self.face_mask = np.zeros(len(faces), np.float32)
        self.face_mask[np.concatenate([components[index] for index in selected])] = 1.

    def coordinates(self, positions):
        points = (positions - self.origin) / self.scale
        x, z = (points - self.root)[:, (0, 2)].T
        radius = np.hypot(x, z)
        region = smooth(*self.fade, points[:, 1])
        spread = smooth(.025, .08, radius)
        angle = np.arctan2(z, x) + self.bend * radius
        # A monotone periodic warp varies lock widths without changing their direction.
        phase = angle + .057 * np.sin(5 * angle + .72) + .023 * np.sin(9 * angle + 2.8)
        distance = np.clip(np.hypot(radius, (points[:, 1] - self.root[1]) * .35) / .44, 0, 1)
        return x, z, radius, phase, distance, region, spread

    def direction(self, positions, normals):
        x, z, radius, _, _, region, spread = self.coordinates(positions)
        radius = np.maximum(radius, 1e-8)
        # The gradient of the angular coordinate, scaled by radius. The
        # monotone warp only scales its magnitude, so its level sets are shared.
        gradient = np.column_stack([-z / radius + self.bend * x,
                                    np.zeros_like(x), x / radius + self.bend * z])
        return unit(np.cross(normals, gradient)), region * spread

    def tangents(self, positions, normals, current, faces, chart_sources):
        fan, weight = self.direction(positions, normals)
        valid = np.linalg.norm(fan, axis=1) > .5
        # Orient the chart towards the crown fan. Orienting the fan towards
        # each chart vertex can flip adjacent axes and cancel interpolation.
        sign = np.where(valid & (np.sum(current * fan, axis=1) < 0), -1., 1.)
        weight *= valid
        axes = unit(current * (sign * (1 - weight))[:, None] + fan * weight[:, None])

        # Follow reliable neighbors before ambiguous ones when choosing signs.
        # Link copies of the same chart vertex so the exported UV cuts agree.
        seams = np.argsort(chart_sources, kind="stable")
        same = chart_sources[seams[:-1]] == chart_sources[seams[1:]]
        seam_edges = np.column_stack([seams[:-1][same], seams[1:][same]])
        face_edges = np.column_stack([faces.ravel(), faces[:, (1, 2, 0)].ravel()])
        edges = np.unique(np.sort(np.concatenate([face_edges, seam_edges]), axis=1), axis=0)
        a, b = edges[edges[:, 0] != edges[:, 1]].T
        agreement = np.einsum("ij,ij->i", axes[a], axes[b])
        graph = coo_matrix((2 - np.abs(agreement), (a, b)), shape=(len(axes),) * 2).tocsr()
        tree = minimum_spanning_tree(graph)
        tree = tree + tree.T
        components, labels = connected_components(tree)
        signs = np.ones(len(axes))
        for component in range(components):
            members = np.flatnonzero(labels == component)
            root = members[np.argmax(weight[members])]
            order, parent = breadth_first_order(tree, root, directed=False)
            for vertex in order[1:]:
                previous = parent[vertex]
                signs[vertex] = signs[previous] * (-1. if axes[vertex] @ axes[previous] < 0 else 1.)
        return axes * signs[:, None]

    def alignment(self, positions, normals, tangents, faces):
        xyz = positions[faces]
        face_normals = unit(normals[faces].sum(axis=1))
        expected, strength = self.direction(xyz.mean(axis=1), face_normals)
        axes = tangents[faces]
        signs = np.where(np.sum(axes * axes[:, :1], axis=2) < 0, -1., 1.)
        actual = unit((axes * signs[:, :, None]).sum(axis=1))
        score = np.abs(np.sum(expected * actual, axis=1))
        area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
        core = (strength > .85) & (area > 0)
        if not core.any():
            return None
        return round(float(np.average(score[core], weights=area[core])), 5)

    def paint(self, card, positions, color_v, projected, existing, gradient, size):
        _, _, radius, phase, v, region, spread = self.coordinates(positions)
        u = phase * self.turns / math.pi
        angular_pixel = .0016 * 1024 / (size * np.maximum(radius, .03))
        colors = card.paint(u, v, self.grain, gradient, 1., sheen_mask=True,
                            footprint=np.clip(angular_pixel, .003, .08),
                            projected=projected, color_v=color_v)
        colors = colors.astype(np.float32)
        if (spread < 1).any():
            base = card.paint(u, v, 0., gradient, 1., sheen_mask=True,
                              projected=projected, color_v=color_v)
            colors = base * (1 - spread[:, None]) + colors * spread[:, None]
        # Low-frequency albedo bands read as locks even when the fine grain
        # becomes subpixel. No independent radial band or extra shader mask.
        broad = .112 * np.cos(11 * phase + .4) + .055 * np.cos(7 * phase - 1.)
        middle = .048 * np.cos(23 * phase + 1.2) * np.exp(-.5 * (23 * angular_pixel)**2)
        variation = (broad + middle) * spread * (.72 + .28 * np.sin(math.pi * v))
        variation *= min(1., self.grain / .65)
        colors[:, :3] *= 1 + variation[:, None]
        colors[:, 3] *= .62
        mixed = existing * (1 - region[:, None]) + colors * region[:, None]
        return np.rint(np.clip(mixed, 0, 255)).astype(np.uint8)
