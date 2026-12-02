"""Prepare a whole-hairstyle concept and project its visible color design."""

from dataclasses import dataclass

import cv2
from numba import njit
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from .card import LUMA, stroke_detail

from .glb import unit
from .reference_color import displaced_pigment


@dataclass
class HairstyleReference:
    rgb: np.ndarray
    mask: np.ndarray
    gradient: np.ndarray
    color: np.ndarray
    # Loaded image width and height, and where the cropped mask starts in it.
    canvas: tuple | None = None

    @classmethod
    def load(cls, path, crop):
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGBA")
            if crop:
                l, t, r, b = crop
                if not (0 <= l < r <= image.width and 0 <= t < b <= image.height):
                    raise ValueError("--crop must be inside the reference image.")
                image = image.crop(crop)
            image.thumbnail((960, 1152), Image.Resampling.LANCZOS)
            pixels = np.asarray(image)
        rgb = pixels[:, :, :3].astype(np.float32) / 255.0
        if np.mean(pixels[:, :, 3] < 128) > .015:
            foreground = pixels[:, :, 3] >= 160
        else:
            # A clean, uniform backdrop can be keyed from the corners.
            h, w = rgb.shape[:2]
            corners = np.array([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]])
            key = np.median(corners, axis=0)
            if np.max(np.linalg.norm(corners - key, axis=1)) > .075:
                raise ValueError("Use a transparent or solid background for a whole-hairstyle reference.")
            foreground = np.linalg.norm(rgb - key, axis=2) > .09
        _, components, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), 8)
        keep = stats[:, cv2.CC_STAT_AREA] >= max(12, int(foreground.sum() * .00006))
        keep[0] = False
        mask = keep[components].astype(np.uint8)
        if not (.05 < mask.mean() < .96):
            raise ValueError("Could not isolate a complete hairstyle against the reference background.")

        yy, xx = np.where(mask)
        bbox = (slice(max(0, yy.min()-3), yy.max()+4), slice(max(0, xx.min()-3), xx.max()+4))
        rgb, mask = np.ascontiguousarray(rgb[bbox]), np.ascontiguousarray(mask[bbox])
        row = []
        colors = []
        for index, active in enumerate(mask):
            if active.sum() >= 3:
                row.append(index)
                colors.append(np.median(rgb[index, active != 0], axis=0))
        sampled = np.asarray(colors).T
        y = np.arange(len(rgb))
        gradient = np.column_stack([np.interp(y, row, channel) for channel in sampled]).astype(np.float32)
        gradient = cv2.GaussianBlur(gradient[:, None, :], (1, 0), len(y) / 44)[:, 0]
        weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 8)
        color = cv2.GaussianBlur(rgb * mask[:, :, None], (0, 0), 8) / np.maximum(weight[:, :, None], .001)
        canvas = (pixels.shape[1], pixels.shape[0], bbox[1].start, bbox[0].start)
        return cls(rgb, mask, gradient, color, canvas)

    def make_card_image(self):
        """Extract short coherent strokes and align them lengthwise to build a card."""
        detail, angle, coherence, energy = directional_detail(self.rgb)
        interior = cv2.distanceTransform(self.mask, cv2.DIST_L2, 5)
        if not np.any(interior > 4):
            raise ValueError("The hairstyle has no interior area for grain extraction. Supply its separate --grain-card.")
        radius = max(7, min(18, int(np.percentile(interior[self.mask != 0], 74) * .80)))
        score = coherence * np.minimum(energy, np.percentile(energy[interior > 4], 88))
        score = np.where(interior > radius * 1.6, score, 0)
        xs, ys = np.meshgrid(np.linspace(-radius, radius, 64, dtype=np.float32),
                             np.linspace(-radius, radius, 72, dtype=np.float32))
        strips = []
        for _ in range(16):
            j, i = np.unravel_index(score.argmax(), score.shape)
            if score[j, i] <= 0:
                break
            sine, cosine = np.sin(angle[j, i]), np.cos(angle[j, i])
            u = np.asarray(i + cosine*xs - sine*ys, np.float32)
            v = np.asarray(j + sine*xs + cosine*ys, np.float32)
            patch = cv2.remap(detail, u, v, cv2.INTER_LINEAR)
            strips.append(np.average(patch, weights=np.hanning(len(ys)), axis=0))
            score[max(0, j-radius*2):j+radius*2+1, max(0, i-radius*2):i+radius*2+1] = 0
        if not strips:
            raise ValueError("The hairstyle has no interior area for grain extraction. Supply its separate --grain-card.")
        profile = np.concatenate([strip * np.hanning(len(strip)) for strip in strips])
        profile -= np.median(profile)
        palette = self.gradient[np.linspace(0, len(self.gradient)-1, 768).round().astype(int)]
        card = np.clip(palette[:, None] + profile[None, :, None] * 1.4, 0, 1).astype(np.float32)
        return taper_card(card)

    def placed(self, placement):
        """Image mapping of a render whose camera is known, for any resize of the same canvas.

        `placement` gives the view-plane minimum `low`, and `scale` and `offset` as fractions
        of a square canvas: canvas pixel centre = (coords - low) * scale + offset.
        """
        width, height, left, top = self.canvas
        size = np.array([width, height], np.float32)
        low = np.asarray(placement["low"], np.float32)
        scale = np.float32(placement["scale"]) * size
        margin = np.asarray(placement["offset"], np.float32) * size - .5 - np.array([left, top], np.float32)
        return low, scale.astype(np.float32), margin.astype(np.float32)

    def projection(self, positions, faces, view, face_owners=None, placement=None):
        forward = unit(np.asarray(view, np.float32))
        side = unit(np.cross([0, 1, 0], forward))
        if np.linalg.norm(side) < .5:
            raise ValueError("--reference-view needs a horizontal camera direction.")
        up = np.cross(forward, side)
        frame = np.column_stack([side, -up, forward]).astype(np.float32)
        coords = positions @ frame
        low = coords.min(axis=0)
        span = np.maximum(np.ptp(coords, axis=0), 1e-7)
        if placement is None:
            yy, xx = np.where(self.mask)
            margin = np.array([xx.min(), yy.min()], np.float32)
            bounds = np.array([np.ptp(xx), np.ptp(yy)], np.float32)
            scale = bounds / span[:2]
        else:
            low[:2], scale, margin = self.placed(placement)
        projected = (coords[:, :2] - low[:2]) * scale + margin
        owner_ids = np.empty(0, np.int32) if face_owners is None else face_owners
        depth, owners = raster_visible_surface(projected[faces], coords[:, 2][faces],
                                              *self.mask.shape, owner_ids)
        if face_owners is None:
            owners = None
        rendered = np.isfinite(depth)
        silhouette_iou = np.count_nonzero(rendered & self.mask) / np.count_nonzero(rendered | self.mask)
        return Projection(frame, low, span, scale, margin, depth, float(silhouette_iou), owners)


def layer_projection(concept, xyz, faces, spec):
    """Project a layer reference onto its own faces; returns the projection and the face ids.

    The layer image is framed on its own faces, so the projection is fitted to the same faces.
    The base render's recorded camera survives specks the loader drops; a repainted image that
    was reframed still matches by its silhouette, so the better fit wins.
    """
    if spec.get("triangles", len(faces)) != len(faces):
        raise ValueError(f"The layer was made for a mesh with {spec['triangles']} triangles, not {len(faces)}.")
    chosen = np.unique(np.asarray(spec["faces"], np.int64))
    if not len(chosen) or chosen[0] < 0 or chosen[-1] >= len(faces):
        raise ValueError("The layer lists faces outside this mesh.")
    vertices, local = np.unique(faces[chosen].ravel(), return_inverse=True)
    positions, local = xyz[vertices], local.reshape(-1, 3)
    candidates = [concept.projection(positions, local, tuple(spec["view"]))]
    width, height = concept.canvas[:2]
    if "placement" in spec and abs(width - height) <= .01 * max(width, height):
        candidates.append(concept.projection(positions, local, tuple(spec["view"]), placement=spec["placement"]))
    return max(candidates, key=lambda candidate: candidate.iou), chosen


@dataclass
class Projection:
    frame: np.ndarray
    low: np.ndarray
    span: np.ndarray
    scale: np.ndarray
    margin: np.ndarray
    depth: np.ndarray
    iou: float
    owners: np.ndarray | None = None

    def sample(self, reference, points, normals):
        x, y, weight = self.visible_coordinates(reference, points, normals)
        return reference.color[y, x], weight * .76

    def visible_coordinates(self, reference, points, normals):
        _, x, y, residual = self.coordinates(points)
        distance = cv2.distanceTransform(reference.mask, cv2.DIST_L2, 5)[y, x]
        facing = normals @ self.frame[:, 2]
        return x, y, self.color_visibility(distance, residual, facing)

    def coordinates(self, points):
        coords = points @ self.frame
        uv = (coords[:, :2] - self.low[:2]) * self.scale + self.margin
        x, y = np.rint(uv).astype(np.int32).T
        height, width = self.depth.shape
        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)
        return uv, x, y, self.depth[y, x] - coords[:, 2]

    def color_visibility(self, distance, occlusion, facing):
        depth_tolerance = max(self.span[2] * .025, 2 / max(self.scale.min(), 1e-8))
        mask = np.clip((distance - 1) / 6, 0, 1)
        visible = np.isfinite(occlusion) * np.clip(1 - occlusion / depth_tolerance, 0, 1)
        facing = np.clip((facing - .10) / .65, 0, 1)
        match = np.clip((self.iou - .35) / .43, 0, 1)
        return (mask * visible * facing * match).astype(np.float32)

    @property
    def allows_detail(self):
        return self.iou > .54

    def sample_registered(self, reference, points, normals, flow):
        """Sample pigment and strand detail at the same point in the concept."""
        uv, x, y, residual = self.coordinates(points)
        facing_cosine = normals @ self.frame[:, 2]
        tolerance = max(.006 * self.span[2], 2 / self.scale.min())
        visible = np.where(np.isfinite(residual), np.clip(1 - residual / tolerance, 0, 1), 0)
        facing = np.clip((facing_cosine - .10) / .50, 0, 1)
        agreement = np.clip((self.iou - .54) / .29, 0, 1)
        weight = visible * facing * agreement

        offsets, edge_confidence = register_layers(reference, self.depth, self.span[2])
        yyxx = (uv + offsets[y, x])[:, ::-1].T
        distance = cv2.distanceTransform(reference.mask, cv2.DIST_L2, 5)
        interior = map_coordinates(distance, yyxx, order=1, mode="constant")
        pigment_weight = self.color_visibility(distance[y, x], residual, facing_cosine)
        pigment = np.column_stack([map_coordinates(channel, yyxx, order=1, mode="nearest")
                                  for channel in reference.color.transpose(2, 0, 1)])
        threshold = max(.012 * self.span[2], 2.4 / self.scale.min())
        pigment += boundary_pigment_correction(reference, self.depth, threshold, offsets, uv)
        pigment = np.clip(pigment, 0, 1)
        pigment_weight *= np.clip(interior / 4, 0, 1) * edge_confidence[y, x] * .76
        weight *= np.clip((interior - 1.5) / 6, 0, 1) * edge_confidence[y, x]
        detail, angle, coherence, _ = directional_detail(reference.rgb)
        # The structure tensor returns the across-strand gradient. Its doubled
        # angle stays continuous across the unsigned direction's wraparound.
        axis = unit((flow @ self.frame[:, :2]) * self.scale)
        xx, yy = axis.T
        cos = map_coordinates(np.cos(2 * angle) * coherence, yyxx, order=1, mode="nearest")
        sin = map_coordinates(np.sin(2 * angle) * coherence, yyxx, order=1, mode="nearest")
        match = -cos * (xx * xx - yy * yy) - sin * (2 * xx * yy)
        weight *= np.clip((match - .08) / .48, 0, 1)
        # Keep some of the painted clump shading between the fine strokes and
        # the already projected base. Filter along the strand to reject specks.
        mid = cv2.cvtColor(reference.rgb - reference.color, cv2.COLOR_RGB2GRAY) - detail
        paint = detail + .55 * mid
        active = (weight > 0) & (np.linalg.norm(axis, axis=1) > .5)
        relief = np.zeros(len(weight), np.float32)
        relief[active] = integrate_relief(
            paint, distance, self.depth, offsets, uv[active], axis[active],
            normals[active] @ self.frame, self.scale, threshold)
        repair = displaced_pigment(self, reference, offsets)
        if repair is not None:
            correction, replacement, restored = repair
            receives_pigment = pigment_weight > 0
            blend = correction[y, x] * receives_pigment
            pigment += blend[:, None] * (replacement[y, x] - pigment)
            weight *= 1 - blend
            if restored is not None:
                strength, colors = restored
                limit = max(.004 * self.span[2], .65 / self.scale.min())
                use = strength[y, x] * (np.abs(residual) <= limit) * receives_pigment
                pigment += use[:, None] * (colors[y, x] - pigment)
                # The card supplies grain where the displaced projection was replaced.
                weight *= 1 - use
        return (pigment, pigment_weight), (relief, weight.astype(np.float32))

    def guide_flow(self, reference, points, normals, field, strength):
        x, y, visibility = self.visible_coordinates(reference, points, normals)
        _, angle, coherence, energy = directional_detail(reference.rgb)
        limit = np.percentile(energy[reference.mask != 0], 70)
        weight = (visibility * np.clip((coherence[y, x] - .45) / .42, 0, 1)
                  * np.clip(energy[y, x] / max(limit, 1e-7), 0, 1) * strength)
        reference_axis = angle[y, x]
        plane_axis = (-np.sin(reference_axis)[:, None] / self.scale[0] * self.frame[:, 0]
                      + np.cos(reference_axis)[:, None] / self.scale[1] * self.frame[:, 1])
        forward = self.frame[:, 2]
        slope = np.sum(plane_axis * normals, axis=1) / np.maximum(normals @ forward, .12)
        lifted = unit(plane_axis - slope[:, None] * forward)
        lifted *= np.where(np.sum(field * lifted, axis=1) < 0, -1, 1)[:, None]
        return unit(field + weight[:, None] * (lifted - field)).astype(np.float32), weight


def smoothstep(start, stop, u):
    t = np.clip((u - start) / (stop - start), 0, 1)
    return t * t * (3 - 2 * t)


def taper_card(original):
    """Group source strokes into tapered bands without lowering overall grain."""
    rows, cols = original.shape[:2]
    palette = np.median(original, axis=1)
    profile = np.median((original - palette[:, None, :]) @ LUMA, axis=0)
    raw_signal = gaussian_filter1d(profile, 1.1) - gaussian_filter1d(profile, 14)
    grouped = gaussian_filter1d(raw_signal, 4.2)
    energy = gaussian_filter1d(np.abs(raw_signal), 9.0)
    parents, _ = find_peaks(energy, distance=max(15, int(cols / 17)))
    parents = parents[(parents > 13) & (parents < cols - 13)]
    parents = sorted(parents, key=lambda center: energy[center], reverse=True)[:max(4, round(cols / 66))]
    if not parents:
        return original

    rng = np.random.default_rng(41597)
    u = np.arange(cols, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, rows, dtype=np.float32)[:, None]
    signal = np.zeros((rows, cols), np.float32)
    for center in sorted(parents):
        width = float(rng.uniform(5, 10.5))
        # Beyond nine broad Gaussian sigmas, the change is below float
        # precision at the card's pigment level. Evaluate the occupied strip.
        margin = round(9 * 1.85 * width + 4)
        strip = slice(max(0, center - margin), min(cols, center + margin + 1))
        local_u = u[:, strip]
        start = float(rng.uniform(-.12, .40))
        end = float(min(1.19, start + rng.uniform(.42, 1.10)))
        entry = smoothstep(start, start + .15, v)
        exit = 1 - smoothstep(end - .18, end, v)
        taper = entry * exit
        drift = rng.uniform(-3.3, 3.3) * (v - .50) + rng.uniform(-3.0, 3.0) * (v - .50) ** 2
        centerline = center + drift
        sign = 1 if grouped[center] >= 0 else -1
        strength = sign * energy[center]
        spread = width * (.29 + .71 * np.sqrt(taper))
        lateral = (local_u - centerline) / spread
        outer = np.exp(-.5 * (lateral / 1.85) ** 2)
        signal[:, strip] += 1.25 * strength * taper * (np.exp(-.5 * lateral**2) - .40 * outer)

        span = int(np.ceil(1.45 * width))
        near = np.arange(max(2, center - span), min(cols - 2, center + span + 1))
        edges, _ = find_peaks(np.abs(raw_signal[near]), distance=3)
        edges = near[edges]
        edges = sorted(edges, key=lambda offset: abs(raw_signal[offset]), reverse=True)[:2]
        for accent in edges:
            child_start = start + rng.uniform(.05, .22) * (end - start)
            child_end = end - rng.uniform(.12, .39) * (end - start)
            fade = smoothstep(child_start, child_start + .09, v) * (1 - smoothstep(child_end - .10, child_end, v))
            child_width = rng.uniform(.95, 2.25) * (.38 + .62 * np.sqrt(fade))
            child_center = centerline + (accent - center) * (.72 + .28 * taper)
            q = (local_u - child_center) / child_width
            accent_sign = np.sign(raw_signal[accent])
            signal[:, strip] += accent_sign * energy[center] * .57 * fade * np.exp(-.5 * q**2)

    signal -= np.median(signal, axis=1, keepdims=True)
    original_rms = float(np.sqrt(np.mean(stroke_detail(original @ LUMA)**2)))
    scale = 1.0
    for _ in range(4):
        color = np.clip(palette[:, None, :] + signal[..., None] * scale, 0, 1).astype(np.float32)
        current = float(np.sqrt(np.mean(stroke_detail(color @ LUMA)**2)))
        if abs(current - original_rms) <= .015 * original_rms:
            return color
        scale *= original_rms / max(current, 1e-7)
    result = np.clip(palette[:, None, :] + signal[..., None] * scale, 0, 1).astype(np.float32)
    return result


def directional_detail(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 4)
    x = cv2.Sobel(detail, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(detail, cv2.CV_32F, 0, 1)
    xx, yy, xy = [cv2.GaussianBlur(field, (0, 0), 5) for field in (x*x, y*y, x*y)]
    angle = .5 * np.arctan2(2*xy, xx-yy)
    coherence = np.hypot(xx-yy, 2*xy) / np.maximum(xx+yy, 1e-6)
    return detail, angle, coherence, np.sqrt(xx + yy)


def integrate_relief(paint, interior, depth, offsets, uv, axis, normals, scale, threshold):
    """Smooth real strokes along their projected direction up to the first cut."""
    height, width = depth.shape
    step = 3.0 * min(1.25, min(height, width) / 700)
    drift = axis * step
    depth_slope = -normals[:, :2] / (scale * np.maximum(normals[:, 2:], .1))
    substeps = int(np.ceil(step))
    bounds = np.array((width - 1, height - 1))
    pixels = np.rint(uv).astype(np.int32).clip(0, bounds)
    x, y = pixels.T
    origin = depth[y, x]
    color_uv = (uv + offsets[y, x])[:, ::-1].T
    total = map_coordinates(paint, color_uv, order=1, mode="nearest")
    sum_weights = np.ones(len(uv), np.float32)
    for direction in (-1, 1):
        open_path = np.isfinite(origin)
        previous = np.where(open_path, origin, 0)
        previous_pixels = pixels
        for sample in range(1, 4 * substeps + 1):
            position = sample / substeps
            coords = uv + (direction * position) * drift
            integer = np.rint(coords).astype(np.int32).clip(0, bounds)
            x, y = integer.T
            current = depth[y, x]
            finite = np.isfinite(current)
            current = np.where(finite, current, previous)
            expected = np.sum((integer - previous_pixels) * depth_slope, axis=1)
            open_path &= finite & (np.abs(current - previous - expected) < threshold)
            previous, previous_pixels = current, integer
            if sample % substeps:
                continue
            sample_xy = (coords + offsets[y, x])[:, ::-1].T
            inside = map_coordinates(interior, sample_xy, order=1, mode="constant")
            open_path &= inside > 1
            kernel = np.exp(-position * position / 8) * open_path * np.clip((inside - 1) / 2, 0, 1)
            total += map_coordinates(paint, sample_xy, order=1, mode="nearest") * kernel
            sum_weights += kernel
    return total / sum_weights

def raster_gradient(image):
    return np.stack([cv2.Sobel(image, cv2.CV_32F, 1, 0, scale=.125),
                     cv2.Sobel(image, cv2.CV_32F, 0, 1, scale=.125)], axis=-1)


def register_layers(reference, depth, depth_span):
    """Align nearby depth and paint boundaries with a bounded smooth displacement."""
    mask = np.isfinite(depth)
    shape = depth.shape
    offsets = np.zeros((*shape, 2), np.float32)
    confidence = np.ones(shape, np.float32)
    kernel = np.ones((7, 7), np.uint8)
    shared_interior = cv2.erode((mask & (reference.mask != 0)).astype(np.uint8), kernel) != 0
    if not shared_interior.any():
        return offsets, confidence
    z = cv2.GaussianBlur(np.where(mask, depth, 0).astype(np.float32), (0, 0), .9)
    g = raster_gradient(z)
    geometry_strength = np.linalg.norm(g, axis=2)
    geometry_edges = shared_interior & (geometry_strength > .009 * depth_span)
    # The coarse paint gradient ignores narrow strand strokes as matching targets.
    gray = cv2.cvtColor(reference.rgb, cv2.COLOR_RGB2GRAY)
    paint = raster_gradient(cv2.GaussianBlur(gray, (0, 0), 2.0))
    paint_strength = np.linalg.norm(paint, axis=2)
    cutoff = max(.003, np.percentile(paint_strength[shared_interior], 80))
    direction = unit(paint)
    yy, xx = np.indices(shape, dtype=np.float32)
    along = map_coordinates(paint_strength, [yy + direction[..., 1], xx + direction[..., 0]], order=1)
    across = map_coordinates(paint_strength, [yy - direction[..., 1], xx - direction[..., 0]], order=1)
    paint_edges = shared_interior & (paint_strength >= np.maximum(along, across)) & (paint_strength >= cutoff)
    near_edge = cv2.GaussianBlur(geometry_edges.astype(np.float32), (0, 0), 3.0)
    penalty = .73 * np.clip(near_edge * 4, 0, 1)
    confidence -= penalty
    if not geometry_edges.any() or not paint_edges.any():
        return offsets, confidence
    grid = np.zeros(shape, bool)
    grid[::3, ::3] = True
    mesh_points = np.column_stack(np.nonzero(geometry_edges & grid))
    paint_points = np.column_stack(np.nonzero(paint_edges))
    if not len(mesh_points):
        return offsets, confidence

    radius = np.clip(.022 * min(shape), 4, 22)
    tree = cKDTree(paint_points)
    # Use the nearest oriented edge, limiting disagreements to a small fraction of projection size.
    distance, idx = tree.query(mesh_points, k=12, distance_upper_bound=radius)
    targets = paint_points[np.minimum(idx, len(paint_points) - 1)]
    source_direction = unit(g[tuple(mesh_points.T)])
    dest_direction = unit(paint[targets[..., 0], targets[..., 1]])
    agreement = np.abs(np.sum(source_direction[:, None] * dest_direction, axis=-1))
    cost = distance / radius + 1.25 * (1 - agreement)
    cost[agreement < .84] = np.inf
    best = np.argmin(cost, axis=1)
    select = np.arange(len(mesh_points))
    good = cost[select, best] < 1.0
    if not good.any():
        return offsets, confidence
    weights = np.zeros(shape, np.float32)
    gy, gx = mesh_points[good].T
    shift = targets[select[good], best[good]] - mesh_points[good]
    weight = 1 - cost[select[good], best[good]]
    weights[gy, gx] = weight
    offsets[gy, gx] = shift[:, ::-1] * weight[:, None]
    sigma = max(3, radius * .8)
    density = cv2.GaussianBlur(weights, (0, 0), sigma)
    offsets = cv2.GaussianBlur(offsets, (0, 0), sigma)
    offsets /= np.maximum(density[..., None], .0025)
    # Keep strong geometry edges that could not be registered from receiving a
    # second, painted edge when the reference and the mesh overlap poorly.
    confidence += penalty * np.clip(density / .014, 0, 1)
    return offsets, confidence


def boundary_pigment_correction(reference, depth, threshold, offsets, coordinates):
    """Restore each visible layer's pigment within corroborated mesh and paint edges."""
    y, x = np.indices(depth.shape, dtype=np.float32)
    x += offsets[..., 0]
    y += offsets[..., 1]
    pigment = cv2.remap(reference.rgb, x, y, cv2.INTER_LINEAR)
    mask = cv2.remap(reference.mask.astype(np.float32), x, y, cv2.INTER_LINEAR)
    valid = np.isfinite(depth) & (mask > .99)
    surface_depth = np.where(valid, depth, 0).astype(np.float32)
    smooth_pigment = cv2.GaussianBlur(pigment, (0, 0), 2)
    support = np.zeros_like(surface_depth)
    barriers = []
    for axis in (0, 1):
        leading, trailing = (slice(None, -1), slice(1, None))
        start, end = ((leading, slice(None)), (trailing, slice(None))) if axis == 0 else (
            (slice(None), leading), (slice(None), trailing))
        jump = np.abs(surface_depth[start] - surface_depth[end]) > threshold
        barriers.append(np.pad(jump, ((0, 1), (0, 0)) if axis == 0 else ((0, 0), (0, 1))))
        contrast = np.linalg.norm(smooth_pigment[start] - smooth_pigment[end], axis=2)
        evidence = jump * valid[start] * valid[end] * np.clip((contrast - .008) / .026, 0, 1)
        support[start] = np.maximum(support[start], evidence)
        support[end] = np.maximum(support[end], evidence)
    if not np.any(support):
        return np.zeros((len(coordinates), 3), np.float32)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    support = cv2.GaussianBlur(cv2.dilate(support, kernel), (0, 0), 2)
    radius = np.arange(21, dtype=np.float32)
    taps = np.exp(-.5 * (radius / 8) ** 2)
    # Bilinear sampling can also read any of the four pixels next to the support.
    requested = cv2.dilate((support > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # The vertical pass may read up to len(taps) - 1 rows of the horizontal pass.
    prior_rows = cv2.dilate(requested.astype(np.uint8),
                            np.ones((2 * len(taps) - 1, 1), np.uint8)) > 0
    across = filter_pigment(pigment, valid, barriers[1], 1, taps, prior_rows)
    bounded = filter_pigment(across, valid, barriers[0], 0, taps, requested)
    # Keep the original tonal distribution away from depth edges.
    softened_mask = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 8)
    unbounded = cv2.GaussianBlur(pigment * valid[..., None], (0, 0), 8)
    delta = (bounded - unbounded / np.maximum(softened_mask[..., None], 1e-4)) * valid[..., None]
    sample = coordinates[:, ::-1].T
    weight = map_coordinates(support, sample, order=1)
    weight *= map_coordinates(valid.astype(np.float32), sample, order=1) > .5
    correction = np.column_stack([map_coordinates(channel, sample, order=1)
                                  for channel in delta.transpose(2, 0, 1)])
    return correction * weight[:, None]


@njit(cache=True)
def filter_pigment(image, mask, barrier, axis, taps, requested):
    height, width = mask.shape
    result = np.zeros_like(image)
    for row in range(height):
        for col in range(width):
            if not (mask[row, col] and requested[row, col]):
                continue
            color = image[row, col].copy()
            total = 1.
            for sign in (-1, 1):
                for distance in range(1, len(taps)):
                    step = sign * distance
                    y = row + (step if axis == 0 else 0)
                    x = col + (step if axis == 1 else 0)
                    if not (0 <= x < width and 0 <= y < height and mask[y, x]):
                        break
                    if barrier[y - (sign > 0 and axis == 0), x - (sign > 0 and axis == 1)]:
                        break
                    weight = taps[distance]
                    for channel in range(3):
                        color[channel] += weight * image[y, x, channel]
                    total += weight
            result[row, col] = color / total
    return result


def raster_depth(triangles, depths, height, width):
    return raster_visible_surface(triangles, depths, height, width, np.empty(0, np.int32))[0]


@njit(cache=True)
def raster_visible_surface(triangles, depths, height, width, owner_ids):
    depth = np.full((height, width), -np.inf, np.float32)
    keep_owners = len(owner_ids) != 0
    owners = np.full((height, width) if keep_owners else (0, 0), -1, np.int32)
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
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                u = ((x-a[0])*ac[1] - (y-a[1])*ac[0]) / det
                v = (ab[0]*(y-a[1]) - ab[1]*(x-a[0])) / det
                if u >= -1e-5 and v >= -1e-5 and u+v <= 1.00001:
                    z = da * (1-u-v) + db*u + dc*v
                    if z > depth[y, x]:
                        depth[y, x] = z
                        if keep_owners:
                            owners[y, x] = owner_ids[index]
    return depth, owners
