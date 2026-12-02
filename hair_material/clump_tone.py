"""Bake hair-lock relief and short-range occlusion from the source surface."""

import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

from .card import project
from .glb import unit


def _smooth_along(points, normals, side, neighbors, values, support, across_width, length):
    tangent = np.cross(side, normals)
    smoothed = np.zeros_like(values)
    for index, nearby in enumerate(neighbors):
        delta = points[nearby] - points[index]
        distance = np.linalg.norm(delta, axis=1)
        across = np.sqrt(np.maximum(distance**2 - (delta @ tangent[index])**2, 0))
        weight = np.exp(-.5 * ((across / across_width)**2 + (distance / length)**2))
        weight *= (normals[nearby] @ normals[index] > .66) * support[nearby]
        smoothed[index] = weight @ values[nearby] / max(weight.sum(), 1e-6)
    return smoothed


def _cross_section(points, normals, side, neighbors):
    relief = np.zeros(len(points), np.float32)
    support = np.zeros_like(relief)
    for index, nearby in enumerate(neighbors):
        delta = points[nearby] - points[index]
        across = delta @ side[index]
        height = delta @ normals[index]
        planar = np.sqrt(np.maximum(np.sum(delta**2, axis=1) - height**2, 1e-9))
        weight = (np.abs(across) / planar)**3 * np.clip((normals[nearby] @ normals[index] - .28) / .54, 0, 1)
        weight *= np.clip((planar - .005) / .008, 0, 1) * np.clip((.085 - planar) / .019, 0, 1)
        weight *= np.abs(height) < .72 * planar
        left, right = weight * np.maximum(-across, 0), weight * np.maximum(across, 0)
        left_weight, right_weight = left.sum(), right.sum()
        if min(left_weight, right_weight) < .015:
            continue
        # Opposing slopes cancel tilt on flat surfaces and retain positive values on rounded ridges.
        slope = np.clip(-height / np.maximum(np.abs(across), .004), -.65, .65)
        relief[index] = .5 * (slope @ left / left_weight + slope @ right / right_weight)
        support[index] = min(1., min(left_weight, right_weight) / .065)
    smooth = _smooth_along(points, normals, side, neighbors, relief, support, .014, .044)
    return (.135 * np.tanh(smooth / .16) + .021) * support


@njit(inline="always")
def _hit(origin, direction, triangle):
    # The triangle stores its first point followed by two edges.
    ax, ay, az = triangle[1]
    bx, by, bz = triangle[2]
    wx, wy, wz = direction
    px, py, pz = wy * bz - wz * by, wz * bx - wx * bz, wx * by - wy * bx
    det = ax * px + ay * py + az * pz
    if abs(det) < 1e-10:
        return 0.
    dx, dy, dz = origin - triangle[0]
    u = (dx * px + dy * py + dz * pz) / det
    if u < 0 or u > 1:
        return 0.
    qx, qy, qz = dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax
    v = (wx * qx + wy * qy + wz * qz) / det
    if v < 0 or u + v > 1:
        return 0.
    return (bx * qx + by * qy + bz * qz) / det


@njit(parallel=True)
def _trace(points, normals, side, triangles, offsets, ids, radius):
    result = np.zeros(len(points), np.float32)
    for index in prange(len(points)):
        normal = normals[index]
        origin = points[index] + normal * .0017
        across = side[index]
        along = np.cross(normal, across)
        shadow = 0.
        for ring in range(3):
            up = .19 + ring * .235
            outward = np.sqrt(1 - up**2)
            for sample in range(8):
                angle = (sample + .5 * (ring % 2)) * np.pi / 4
                direction = up * normal + outward * (np.cos(angle) * across + np.sin(angle) * along)
                nearest = radius
                for offset in range(offsets[index], offsets[index + 1]):
                    distance = _hit(origin, direction, triangles[ids[offset]])
                    if .0018 < distance < nearest:
                        nearest = distance
                shadow += (1 - nearest / radius)**1.3
        result[index] = shadow / 24
    return result


def _occlusion(points, normals, side, triangles):
    radius = .061
    reach = radius + .0017
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None, :], axis=2).max(axis=1)
    centers_tree = cKDTree(centers)
    search_radius = reach + radii.max()
    nearby = []
    for point in points:
        candidates = np.asarray(centers_tree.query_ball_point(point, search_radius), dtype=np.int32)
        within_reach = np.linalg.norm(centers[candidates] - point, axis=1) <= reach + radii[candidates]
        nearby.append(candidates[within_reach])
    offsets = np.r_[0, np.cumsum([len(group) for group in nearby])]
    triangles[:, 1:] -= triangles[:, :1]
    return _trace(points, normals, side, triangles, offsets, np.concatenate(nearby), radius)


def corner_tone(corners):
    """Return the RGB gain per triangle corner. UV seam copies share the same gain."""
    positions = corners[:, :, 3:6]
    attributes = corners[:, :, 3:9].reshape(-1, 6)
    vertices, index = np.unique(attributes, axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    height = np.ptp(vertices[:, 1])
    positions = positions.astype(np.float64) / height
    points = vertices[:, :3].astype(np.float64) / height
    normals = vertices[:, 3:].astype(np.float64)
    a, b, c = np.moveaxis(positions, 1, 0)
    ab, ac = b - a, c - a
    u0, u1, u2 = corners[:, :, 0].T
    along = unit(ac * (u1 - u0)[:, None] - ab * (u2 - u0)[:, None])
    face_across = unit(np.cross(unit(np.cross(ab, ac)), along))
    side = np.zeros_like(normals)
    for column in index.T:
        np.add.at(side, column, face_across)
    side = project(side, normals)
    tree = cKDTree(points)
    relief = _cross_section(points, normals, side, tree.query_ball_point(points, .085))
    shadow = _occlusion(points, normals, side, positions)
    shadow = _smooth_along(points, normals, side, tree.query_ball_point(points, .038), shadow,
                           np.ones_like(shadow), .011, .027)
    # Limit shadows to retain painted color in enclosed hair masses.
    tone = .66 * np.maximum(relief, 0) + .52 * np.minimum(relief, 0) - np.clip((shadow - .013) * .85, 0, .16)
    return tone[index, None]
