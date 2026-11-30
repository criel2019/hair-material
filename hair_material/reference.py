"""Prepare a whole-hairstyle concept and project its visible color design."""

from dataclasses import dataclass

import cv2
from numba import njit
import numpy as np
from PIL import Image, ImageOps

from .glb import unit


@dataclass
class HairstyleReference:
    rgb: np.ndarray
    mask: np.ndarray
    gradient: np.ndarray
    color: np.ndarray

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
        return cls(rgb, mask, gradient, color)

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
        return np.clip(palette[:, None] + profile[None, :, None] * 1.4, 0, 1).astype(np.float32)

    def projection(self, positions, faces, view):
        forward = unit(np.asarray(view, np.float32))
        side = unit(np.cross([0, 1, 0], forward))
        if np.linalg.norm(side) < .5:
            raise ValueError("--reference-view needs a horizontal camera direction.")
        up = np.cross(forward, side)
        frame = np.column_stack([side, -up, forward]).astype(np.float32)
        coords = positions @ frame
        low = coords.min(axis=0)
        span = np.maximum(np.ptp(coords, axis=0), 1e-7)
        yy, xx = np.where(self.mask)
        margin = np.array([xx.min(), yy.min()], np.float32)
        bounds = np.array([np.ptp(xx), np.ptp(yy)], np.float32)
        scale = bounds / span[:2]
        projected = (coords[:, :2] - low[:2]) * scale + margin
        depth = raster_depth(projected[faces], coords[:, 2][faces], *self.mask.shape)
        rendered = np.isfinite(depth)
        silhouette_iou = np.count_nonzero(rendered & self.mask) / np.count_nonzero(rendered | self.mask)
        return Projection(frame, low, span, scale, margin, depth, float(silhouette_iou))


@dataclass
class Projection:
    frame: np.ndarray
    low: np.ndarray
    span: np.ndarray
    scale: np.ndarray
    margin: np.ndarray
    depth: np.ndarray
    iou: float

    def sample(self, reference, points, normals):
        x, y, weight = self.visible_coordinates(reference, points, normals)
        return reference.color[y, x], weight * .76

    def visible_coordinates(self, reference, points, normals):
        coords = points @ self.frame
        xy = np.rint((coords[:, :2] - self.low[:2]) * self.scale + self.margin).astype(np.int32)
        x, y = xy.T
        x = np.clip(x, 0, self.depth.shape[1] - 1)
        y = np.clip(y, 0, self.depth.shape[0] - 1)
        facing = normals @ self.frame[:, 2]
        distance = cv2.distanceTransform(reference.mask, cv2.DIST_L2, 5)[y, x]
        occlusion = self.depth[y, x] - coords[:, 2]
        depth_tolerance = max(self.span[2] * .025, 2 / max(self.scale.min(), 1e-8))
        mask = np.clip((distance - 1) / 6, 0, 1)
        visible = np.isfinite(occlusion) * np.clip(1 - occlusion / depth_tolerance, 0, 1)
        facing = np.clip((facing - .10) / .65, 0, 1)
        match = np.clip((self.iou - .35) / .43, 0, 1)
        return x, y, (mask * visible * facing * match).astype(np.float32)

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


def directional_detail(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 4)
    x = cv2.Sobel(detail, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(detail, cv2.CV_32F, 0, 1)
    xx, yy, xy = [cv2.GaussianBlur(field, (0, 0), 5) for field in (x*x, y*y, x*y)]
    angle = .5 * np.arctan2(2*xy, xx-yy)
    coherence = np.hypot(xx-yy, 2*xy) / np.maximum(xx+yy, 1e-6)
    return detail, angle, coherence, np.sqrt(xx + yy)


@njit(cache=True)
def raster_depth(triangles, depths, height, width):
    depth = np.full((height, width), -np.inf, np.float32)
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
                    depth[y, x] = max(depth[y, x], da * (1-u-v) + db*u + dc*v)
    return depth
