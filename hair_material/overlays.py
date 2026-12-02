"""Soften the shading of thin locks that are seated on a broad hair surface."""

import cv2
import numpy as np

from .glb import unit
from .reference import raster_depth, raster_gradient


def thin_overlays(projection, positions, normals, faces, parts):
    projected = positions @ projection.frame
    xy = (projected[:, :2] - projection.low[:2]) * projection.scale + projection.margin
    depth = projected[:, 2]
    height, width = projection.depth.shape
    size = min(height, width)
    corners = xy[faces]
    ab, ac = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = .5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    candidates = []
    for part in parts:
        ids = part["face_ids"]
        vertices = np.unique(faces[ids])
        if len(vertices) < 3:
            continue
        screen = xy[vertices]
        direction = np.linalg.eigh(np.cov(screen.T))[1][:, -1]
        length = np.ptp(screen @ direction)
        if length < .095 * size:
            continue
        thickness = .5 * area[ids].sum() / length
        facing = normals[vertices] @ projection.frame[:, 2]
        if 1 <= thickness <= min(.035 * size, .15 * length) and facing.min() < .1 and facing.max() > .5:
            candidates.append(ids)
    if not candidates:
        return normals, []

    # Estimate the support normals from the mesh behind the narrow locks. Both
    # the front visibility and the depth gap must support the same pairing.
    backing = np.ones(len(faces), bool)
    backing[np.concatenate(candidates)] = False
    donor = raster_depth(corners[backing], depth[faces[backing]], height, width)
    valid = np.isfinite(donor)
    mask = valid.astype(np.float32)
    density = cv2.GaussianBlur(mask, (0, 0), 3.0)
    filtered = cv2.GaussianBlur(np.where(valid, donor, 0), (0, 0), 3.0) / np.maximum(density, .001)
    slope = raster_gradient(filtered) * projection.scale
    backing_normals = unit(np.dstack([-slope, np.ones_like(mask)])) @ projection.frame.T
    max_gap = .045 * projection.span[2]
    tolerance = max(.003 * projection.span[2], 2 / projection.scale.min())

    def pixel_at(points):
        x, y = np.rint(points).astype(np.int32).T
        return np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)

    output = normals.copy()
    changed = []
    for ids in candidates:
        pixels = pixel_at(corners[ids].mean(1))
        surface = depth[faces[ids]].mean(1)
        front = np.abs(projection.depth[pixels] - surface) <= tolerance
        gap = surface - donor[pixels]
        support = (gap >= -tolerance) & (gap <= max_gap) & (density[pixels] > .8)
        visible_area = area[ids][front].sum()
        if visible_area < .20 * area[ids].sum() or area[ids][front & support].sum() < .65 * visible_area:
            continue
        vertices = np.unique(faces[ids])
        pixels = pixel_at(xy[vertices])
        gap = depth[vertices] - donor[pixels]
        replacement = backing_normals[pixels]
        align = replacement @ projection.frame[:, 2]
        influence = np.clip(1 - (gap - max_gap * .6) / (max_gap * .4), 0, 1)
        influence *= (gap >= -tolerance) * (density[pixels] > .8) * np.clip((align - .45) / .40, 0, 1)
        rolloff = np.clip(1 - output[vertices] @ projection.frame[:, 2], .25, 1)
        influence *= .90 * rolloff
        use = influence > 0
        selected = vertices[use]
        if len(selected):
            output[selected] = unit(normals[selected] + influence[use, None] * (replacement[use] - normals[selected]))
            changed.append(len(selected))
    return output, changed
