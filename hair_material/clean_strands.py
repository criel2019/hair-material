"""Offline fiber card and broad pigment projection for the clean strand finish."""

from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .reference import smoothstep

CARD_WIDTH = 2048
CARD_HEIGHT = 768


def pigment_field(reference):
    coverage = reference.mask.astype(np.float32)
    sigma = max(reference.mask.shape) * .012
    denominator = cv2.GaussianBlur(coverage, (0, 0), sigma)
    numerator = cv2.GaussianBlur(reference.rgb * coverage[:, :, None], (0, 0), sigma)
    return numerator / np.maximum(denominator[:, :, None], .001)


def overlap_pigment_weight(projection, reference):
    """Fade reference lighting on the farther surface of an internal overlap."""
    depth = projection.depth
    span = max(projection.span[2], .001)
    visible = (reference.mask > 0) & np.isfinite(depth)
    z = np.where(visible, depth, 0).astype(np.float32)
    receivers = np.zeros_like(visible)
    for axis in (0, 1):
        near = np.moveaxis(visible, axis, 0)
        section = np.moveaxis(z, axis, 0)
        marked = np.moveaxis(receivers, axis, 0)
        difference = section[1:] - section[:-1]
        both_visible = near[1:] & near[:-1]
        marked[1:] |= both_visible & (difference < -.065 * span)
        marked[:-1] |= both_visible & (difference > .065 * span)
    if not receivers.any():
        return np.ones_like(z)

    distance, labels = cv2.distanceTransformWithLabels(
        (~receivers).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    seed_depth = np.zeros(int(labels.max()) + 1, np.float32)
    seed_depth[labels[receivers]] = z[receivers]
    # Pixels closer to the camera than the receiver belong to a different layer.
    same_layer = 1 - smoothstep(.025, .065, (z - seed_depth[labels]) / span)
    size = max(z.shape)
    fade = (1 - smoothstep(.027 * size, .077 * size, distance)) * same_layer * visible
    fade = cv2.GaussianBlur(fade.astype(np.float32), (0, 0), .003 * size)
    return 1 - .98 * fade


def sample_pigment(projection, reference, points, normals, overlap_weight=None):
    """Transfer broad color on matched, visible surfaces with guarded layer edges."""
    uv, x, y, residual = projection.coordinates(points)
    facing = normals @ projection.frame[:, 2]
    distance = cv2.distanceTransform(reference.mask, cv2.DIST_L2, 5)[y, x]
    depth_span = max(projection.span[2], .001)
    depth = np.where(np.isfinite(projection.depth), projection.depth, -10 * depth_span).astype(np.float32)
    kernel = np.ones((7, 7), np.uint8)
    depth_range = (cv2.dilate(depth, kernel) - cv2.erode(depth, kernel))[y, x]
    boundary = smoothstep(.012 * depth_span, .06 * depth_span, depth_range)
    visibility = _first_hit(projection, residual) * smoothstep(.07, .40, facing)
    # Tight agreement matters for pigment because a color transition is wider than a strand.
    fit = smoothstep(.65, .94, projection.iou)
    strength = .89 * fit * visibility * (1 - .65 * boundary) * smoothstep(3, 15, distance)
    if overlap_weight is not None:
        strength *= overlap_weight[y, x]
    color = np.column_stack([map_coordinates(ch, uv[:,::-1].T, order=1, mode="nearest")
                             for ch in reference.color.transpose(2,0,1)])
    return color, strength.astype(np.float32)


def combine_views(samples):
    """Merge per-view pigment by visibility; any confident view keeps the result confident."""
    if len(samples) == 1:
        return samples[0]
    colors = np.stack([color for color, _ in samples])
    weights = np.stack([strength for _, strength in samples]).astype(np.float64)
    total = weights.sum(axis=0)
    color = np.einsum("vn,vnc->nc", weights, colors) / np.maximum(total, 1e-6)[:, None]
    color[total <= 1e-6] = colors[0][total <= 1e-6]
    strength = 1 - np.prod(1 - weights, axis=0)
    return color.astype(np.float32), strength.astype(np.float32)


def _first_hit(projection, residual):
    """How surely a point is the nearest surface along its view ray, either side facing."""
    limit = max(.015 * max(projection.span[2], .001), 2.6 / max(projection.scale.min(), 1e-6))
    return 1 - smoothstep(.1 * limit, limit, residual)


def through_pigment(views, points, normals):
    """Project every reference straight through the hair, ignoring occlusion.

    Surfaces that no reference shows directly (the back, inner layers, undersides) take the
    color at the same image position, the way a painter projects a front view through to the
    back. A view that sees the surface first wins, then views facing it; strength only
    depends on the silhouette.
    """
    weights, colors, strengths = [], [], []
    for projection, reference in views:
        uv, x, y, residual = projection.coordinates(points)
        outside = _outside_distance(reference)[y, x]
        inside = (1 - smoothstep(0, .03 * max(reference.mask.shape), outside))
        inside *= smoothstep(.65, .94, projection.iou)
        facing = normals @ projection.frame[:, 2]
        colors.append(np.column_stack([map_coordinates(ch, uv[:, ::-1].T, order=1, mode="nearest")
                                       for ch in _filled_color(reference).transpose(2, 0, 1)]))
        # Soft choice of the most facing view: an opposite view must not tint a surface
        # that another view faces, while side-on surfaces still blend evenly. A view that
        # hits the surface first outranks the rest even from behind, because double-sided
        # cards show their back face there and must read as that view's picture.
        weights.append(inside * np.exp(6 * (facing + 2 * _first_hit(projection, residual))))
        strengths.append(inside)
    weights, strengths = np.stack(weights).astype(np.float64), np.stack(strengths).astype(np.float64)
    color = np.einsum("vn,vnc->nc", weights, np.stack(colors)) / np.maximum(weights.sum(0), 1e-6)[:, None]
    strength = 1 - np.prod(1 - strengths, axis=0)
    return np.column_stack([color, strength]).astype(np.float32)


def _outside_distance(reference):
    if getattr(reference, "_outside", None) is None:
        reference._outside = cv2.distanceTransform((reference.mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return reference._outside


def _robust_blur(reference, sigma):
    """Majority color in an elliptical window, so thin minority strokes do not tint it."""
    coverage = (reference.mask > 0).astype(np.float32)
    size = max(reference.mask.shape)
    blur = lambda image: cv2.GaussianBlur(image, (0, 0), sigma[0] * size, sigmaY=sigma[1] * size)
    plain_weight = blur(coverage)
    broad = blur(reference.rgb * coverage[:, :, None]) / np.maximum(plain_weight[:, :, None], .001)
    for _ in range(4):
        agreement = np.exp(-((reference.rgb - broad) ** 2).sum(2) / (2 * .09**2)) * coverage
        weight = blur(agreement)
        robust = blur(reference.rgb * agreement[:, :, None]) / np.maximum(weight[:, :, None], 1e-6)
        broad = np.where((weight > .05 * plain_weight)[:, :, None], robust, broad)
    # Continue outside the silhouette with the nearest hair color.
    hair = reference.mask > 0
    _, labels = cv2.distanceTransformWithLabels(
        (~hair).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((int(labels.max()) + 1, 3), np.float32)
    lookup[labels[hair]] = broad[hair]
    return np.where(hair[:, :, None], broad, lookup[labels]).astype(np.float32)


def _edge_strength(field, step, axis):
    """Squared color difference across `axis`, holding the image border (no wrap-around)."""
    padding = [(0, 0)] * field.ndim
    padding[axis] = (step, step)
    padded = np.pad(field, padding, mode="edge")
    after = np.take(padded, np.arange(2 * step, padded.shape[axis]), axis=axis)
    before = np.take(padded, np.arange(0, padded.shape[axis] - 2 * step), axis=axis)
    return ((after - before) ** 2).sum(2)


def _filled_color(reference):
    """Broad pigment regions only, with sharp edges where the reference has color blocks.

    A wide blur keeps color blocks and drops the reference's local strand shadows, which would
    otherwise print through as dark blotches on the far side. Every blur follows the local
    majority color, so thin minority strokes (an inner color peeking between strands, single
    streaks) do not spread into a tinted haze. Across a color edge the window narrows: a band
    across the strands (tips, roots) uses a wide-and-short window, a split along them a
    tall-and-narrow one, so neither edge is washed out nor broken into steps. Shading
    alone never switches to the narrow windows.
    """
    if getattr(reference, "_filled", None) is None:
        size = max(reference.mask.shape)
        broad = _robust_blur(reference, (.035, .035))
        bands = _robust_blur(reference, (.05, .012))
        splits = _robust_blur(reference, (.012, .05))
        step = max(2, int(.012 * size))
        across_rows = _edge_strength(bands, step, 0)
        across_columns = _edge_strength(splits, step, 1)
        across_rows = cv2.GaussianBlur(across_rows, (0, 0), .035 * size)
        across_columns = cv2.GaussianBlur(across_columns, (0, 0), .035 * size)
        rows = across_rows / np.maximum(across_rows + across_columns, 1e-9)
        edged = rows[:, :, None] * bands + (1 - rows)[:, :, None] * splits
        # Only a real color block departs this far from the broad color; shading stays below.
        sharp = smoothstep(.04, .10, ((edged - broad) ** 2).sum(2)).astype(np.float32)
        sharp = cv2.GaussianBlur(sharp, (0, 0), .012 * size)
        reference._filled = (broad * (1 - sharp)[:, :, None] + edged * sharp[:, :, None]).astype(np.float32)
    return reference._filled


def apply_fill(projected, fill, ceiling=.89):
    """Place the through-projected pigment under the directly observed pigment."""
    color, strength = projected
    added = (1 - strength) * np.clip(fill[:, 3], 0, 1) * ceiling
    total = strength + added
    color = (color * strength[:, None] + fill[:, :3] * added[:, None]) / np.maximum(total, 1e-6)[:, None]
    return color.astype(np.float32), total.astype(np.float32)


@lru_cache(maxsize=1)
def stroke_card():
    """Create lengthwise tapered fibers with a periodic horizontal boundary."""
    rng = np.random.default_rng(41)
    atlas = np.zeros((CARD_HEIGHT, CARD_WIDTH), np.float32)
    rows = np.linspace(0, 1, CARD_HEIGHT)
    row_indices = np.arange(CARD_HEIGHT)[:, None]
    for count, radius, contrast in ((51, (6, 12), .013), (103, (3.5, 7), .016),
                                    (244, (1.5, 2.8), .027), (424, (.6, 1.4), .026)):
        for i in range(count):
            center = (i + rng.uniform(-.43, .43)) / count * CARD_WIDTH
            width = rng.uniform(*radius)
            bend = rng.uniform(-2.7, 2.7)
            phase = rng.uniform(-np.pi, np.pi)
            start = rng.uniform(-1.10, .55)
            length = rng.uniform(.52, 1.30)
            trail = np.sin(np.pi * np.clip((rows - start) / length, 0, 1)) ** 1.25
            center = center + bend * np.sin(rows * np.pi + phase)
            size = width * (.42 + .58 * trail)
            amplitude = rng.uniform(.52, 1.) * contrast * rng.choice((-1., 1.))
            nearest = np.rint(center).astype(int)
            reach = int(np.ceil(width * 3 + 1))
            samples = nearest[:, None] + np.arange(-reach, reach + 1)
            delta = (samples - center[:, None]) / size[:, None]
            atlas[row_indices, samples % CARD_WIDTH] += (
                (amplitude * trail)[:, None] * np.exp(-.5 * delta**2))
    return atlas - atlas.mean(axis=1, keepdims=True)


def sample_strokes(u, v, footprint):
    card = stroke_card()
    padded = np.pad(card, ((0, 0), (16, 16)), mode="wrap")
    bases = (.40, .8, 1.6, 3.2, 6.4)
    filtered = [cv2.GaussianBlur(padded, (0, 1), radius, borderType=cv2.BORDER_REPLICATE) for radius in bases]
    # The projected texel footprint controls the antialiasing across the fibers.
    level = np.clip(np.log2(np.maximum(.4, footprint * CARD_WIDTH * .44) / .4), 0, len(bases)-1)
    x = ((u % 1) * CARD_WIDTH + 16).astype(np.float32)
    y = (np.clip(v, 0, 1) * (CARD_HEIGHT-1)).astype(np.float32)
    result = np.zeros(len(u), np.float32)
    for i, image in enumerate(filtered):
        w = np.maximum(0, 1-np.abs(level-i))
        indices = np.flatnonzero(w > 0)
        for batch in np.array_split(indices, max(1, (len(indices) + 23999) // 24000)):
            if batch.size:
                pigment = cv2.remap(image, x[batch,None], y[batch,None], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)[:,0]
                result[batch] += pigment * w[batch]
    return np.clip(result, -.059, .059)


def card_preview(palette, grain=1.0, gradient=1.0):
    rows = np.linspace(0, len(palette) - 1, CARD_HEIGHT).round().astype(int)
    middle = palette[len(palette) // 2]
    colors = middle + (palette[rows, None] - middle) * gradient
    return np.clip(colors * (1 + 3.30 * grain * stroke_card()[:, :, None]), 0, 1)


def paint(card, coordinates, footprint, grain, gradient, density, projected, clump_tone=None):
    color = card.paint(coordinates[:, 0], coordinates[:, 1], 0, gradient, density,
                       color_v=coordinates[:, 2], projected=projected).astype(np.float32)
    ink = sample_strokes(coordinates[:, 0] * density, coordinates[:, 1], footprint * density)
    # Scale channels together so the pigment keeps the reference hue.
    rgb = color * (1 + (ink * grain * 3.30)[:, None])
    if clump_tone is not None:
        rgb *= 1 + clump_tone[:, None]
    sheen = np.full(len(rgb), 41, np.uint8)
    return np.rint(np.clip(np.column_stack([rgb, sheen]), 0, 255)).astype(np.uint8)
