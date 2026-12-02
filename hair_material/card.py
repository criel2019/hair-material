"""Transfer an image of vertical hair grain to arbitrary UV charts."""

from dataclasses import dataclass
import io

import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsmr

from .glb import unit

LUMA = np.array([.2126, .7152, .0722], np.float32)


@dataclass
class HairCard:
    image: np.ndarray
    gradient: np.ndarray
    detail: np.ndarray

    @classmethod
    def load(cls, path, crop):
        with Image.open(path) as reference:
            source = ImageOps.exif_transpose(reference).convert("RGBA")
            if crop:
                if not (0 <= crop[0] < crop[2] <= source.width and
                        0 <= crop[1] < crop[3] <= source.height):
                    raise ValueError("--crop must be inside the reference image.")
                source = source.crop(crop)
            if source.getextrema()[3][0] < 255:
                raise ValueError("Crop a fully opaque strip of hair from the reference.")
            source.thumbnail((1024, 1536), Image.Resampling.LANCZOS)
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
        return cls.from_image(image)

    @classmethod
    def from_image(cls, image):
        if min(image.shape[:2]) < 16:
            raise ValueError("The card needs at least 16 pixels along each axis.")
        gradient = np.median(image, axis=1).astype(np.float32)
        gradient = cv2.GaussianBlur(gradient[:, None, :], (1, 0), image.shape[0] / 25)[:, 0]
        return cls(image, gradient, stroke_detail(image))

    def paint(self, u, v, grain, gradient, density, sheen_mask=False,
              footprint=None, projected=None, color_v=None, reference_detail=None):
        """u/v are the across- and along-strand coordinates of the large card."""
        v = np.clip(v, 0, 1).astype(np.float32)
        # Mirrored wrapping lets broad hairstyles cross the card with continuous color.
        u = (1 - np.abs(1 - np.mod(u * density, 2))).astype(np.float32)
        rows = np.arange(len(self.gradient))
        color_v = v if color_v is None else np.clip(color_v, 0, 1)
        tones = np.column_stack([np.interp(color_v * rows[-1], rows, ch) for ch in self.gradient.T])
        tone = self.gradient[len(rows) // 2]
        colors = tone + (tones - tone) * gradient
        if projected is not None:
            rgb, weight = projected
            local = tone + (rgb - tone) * gradient
            colors += weight[:, None] * (local - colors)
        sheen = np.empty(len(v), np.float32) if sheen_mask else None
        height, width = self.image.shape[:2]
        level = None
        if footprint is not None:
            # Low-pass the source across the hairs when UV texels compress several strokes.
            sigmas = [0.65, 1.30, 2.60, 5.20, 10.4, 20.8]
            filters = [cv2.GaussianBlur(self.detail, (0, 1), sigma) for sigma in sigmas]
            level = np.clip(np.log2(np.maximum(.65, footprint * density * width * .42) / .65),
                            0, len(filters) - 1)
        # OpenCV remap limits an axis to INT16_MAX. Keep each sample block well below it.
        for start in range(0, len(v), 24000):
            end = min(len(v), start + 24000)
            uu = (u[start:end] * (width - 1))[:, None]
            vv = (v[start:end] * (height - 1))[:, None]
            if level is None:
                detail = sample_strip(self.detail, uu, vv)
            else:
                detail = np.zeros((end - start, 3), np.float32)
                steps = level[start:end]
                for i, filtered in enumerate(filters):
                    weight = 1 - np.abs(steps - i)
                    use = weight > 0
                    if use.any():
                        detail[use] += sample_strip(filtered, uu[use], vv[use]) * weight[use, None]
            strokes = np.clip(detail, -.065, .065)
            if reference_detail is not None:
                relief, weight = (channel[start:end, None] for channel in reference_detail)
                # Keep the card quieter on dark pigments and where it repeats.
                amplitude = .014 + .078 * np.clip(colors[start:end] @ LUMA, 0, 1)[:, None]
                strokes = np.clip(strokes * .60, -amplitude, amplitude)
                strokes += weight * (np.clip(relief * 1.45, -amplitude, amplitude) - strokes)
                detail = strokes
            colors[start:end] += grain * strokes
            if sheen is not None:
                luminance = detail @ LUMA
                sheen[start:end] = np.clip(.31 + 9 * grain * luminance, .10, .90)
        if sheen is not None:
            colors = np.column_stack([colors, sheen])
        return np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)


def stroke_detail(image):
    height, width = image.shape[:2]
    low = cv2.GaussianBlur(image, (0, 0), max(1.5, width / 125), 1.2)
    # Keep lengthwise strokes while rejecting short, isolated marks in the card.
    return cv2.GaussianBlur(image - low, (1, 0), max(1, height / 116))


def sample_strip(image, u, v):
    return cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]


def png(rgb):
    encoded = io.BytesIO()
    Image.fromarray(rgb).save(encoded, format="PNG")
    return encoded.getvalue()


def project(values, normals):
    projected = values - normals * np.sum(values * normals, axis=1, keepdims=True)
    safe_axis = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    fallback = safe_axis - normals * np.sum(safe_axis * normals, axis=1, keepdims=True)
    return unit(np.where(np.linalg.norm(projected, axis=1)[:, None] > 1e-7, projected, fallback))


def curvature_flow(points, normals, prior, graph):
    # Anime Girl's tangent-plane curvature method, normalized to the input height.
    field = prior.copy()
    rings = [graph.indices[a:b] for a, b in zip(graph.indptr[:-1], graph.indptr[1:])]
    for i, ring in enumerate(rings):
        if len(ring) < 3:
            continue
        t = prior[i]
        b = np.cross(normals[i], t)
        local = np.unique(np.concatenate((ring, *(rings[j] for j in ring))))
        delta = points[local] - points[i]
        distance = np.linalg.norm(delta, axis=1)
        mask = (distance > 1e-5) & (distance < .125) & (normals[local] @ normals[i] > .48)
        if mask.sum() < 4:
            continue
        basis = np.array((t, b)).T
        weight = np.exp(-distance[mask] / .053)[:, None]
        matrix = np.linalg.lstsq((delta[mask] @ basis) * weight,
                                 ((normals[local[mask]] - normals[i]) @ basis) * weight, rcond=.04)[0]
        values, vectors = np.linalg.eigh((matrix + matrix.T) * .5)
        weak, strong = np.argsort(np.abs(values))
        direction = vectors[:, weak]
        signed = direction if direction[0] >= 0 else -direction
        strength = min(.84, abs(values[strong] - values[weak]) / 17.)
        field[i] = (1 - strength) * t + strength * (basis @ signed)
    field = project(field, normals)
    for _ in range(3):
        average = np.zeros_like(field)
        for i, ring in enumerate(rings):
            neighbor = field[ring]
            sign = np.where(neighbor @ field[i] < 0, -1, 1)
            average[i] = (neighbor * sign[:, None]).sum(axis=0) / max(len(ring), 1)
        field = project(field + .55 * average, normals)
    return field


def _card_gradient_continuity(positions, faces, edges, edge_ids, edge_counts):
    """Measure changes in card slope across chart edges shared by two faces."""
    opposites = faces[:, (2, 0, 1)].ravel()[np.argsort(edge_ids, kind="stable")]
    internal = edge_counts == 2
    starts = (np.cumsum(edge_counts) - edge_counts)[internal]
    a, b = edges[internal].T
    c, d = opposites[starts], opposites[starts + 1]
    edge = positions[b] - positions[a]
    length_squared = np.maximum(np.sum(edge**2, axis=1), 1e-10)
    ac, ad = positions[c] - positions[a], positions[d] - positions[a]
    tc = np.sum(ac * edge, axis=1) / length_squared
    td = np.sum(ad * edge, axis=1) / length_squared
    hc = np.linalg.norm(ac - tc[:, None] * edge, axis=1)
    hd = np.linalg.norm(ad - td[:, None] * edge, axis=1)
    # A harmonic mean bounds the influence of thin triangles on their neighbors.
    height = 2 * hc * hd / np.maximum(hc + hd, 1e-7)
    wc, wd = height / np.maximum(hc, 1e-7), height / np.maximum(hd, 1e-7)
    weights = .7 * np.column_stack([-(wc * (1 - tc) + wd * (1 - td)),
                                    -(wc * tc + wd * td), wc, wd])
    return coo_matrix((weights.ravel(), (np.repeat(np.arange(len(a)), 4),
                                         np.column_stack([a, b, c, d]).ravel())),
                      shape=(len(a), len(positions))).tocsr()


def align_card_charts(positions, normals, field, faces, old_u, source_vertices, density=1., *, smooth_flow=False):
    """Fit the across-strand coordinate on the actual cut UV charts.

    The global coordinate anchors chart phase. Within each chart, the edge
    differences follow the local strand field, including around curved locks.
    """
    face_edges = np.sort(np.stack([faces.ravel(), faces[:, (1, 2, 0)].ravel()], axis=1), axis=1)
    edges, edge_ids, edge_counts = np.unique(face_edges, axis=0, return_inverse=True, return_counts=True)
    a, b = edges[edges[:, 0] != edges[:, 1]].T
    delta = (positions[b] - positions[a]) / np.ptp(positions[:, 1])
    field = project(field, normals)
    across = np.cross(normals, field)
    target = np.sum(delta * (across[a] + across[b]) * .5, axis=1) * 2.7 * density
    edge_rows = np.arange(len(a))
    vertex_rows = np.arange(len(positions))
    seams = np.bincount(source_vertices)[source_vertices] > 1
    strength = np.where(seams, .18, .035)
    system = coo_matrix(
        (np.r_[-np.ones(len(a)), np.ones(len(a)), strength],
         (np.r_[edge_rows, edge_rows, len(a) + vertex_rows], np.r_[a, b, vertex_rows])),
        shape=(len(a) + len(positions), len(positions)),
    ).tocsr()
    # Solve displacements so an already well-aligned chart keeps its starting phase.
    residual = np.r_[target - (old_u[b] - old_u[a]), np.zeros(len(old_u))]
    iterations = 130
    if smooth_flow:
        continuity = _card_gradient_continuity(positions, faces, edges, edge_ids, edge_counts)
        system = vstack([system, continuity], format="csr")
        residual = np.r_[residual, -(continuity @ old_u)]
        iterations = 220
    return (old_u + lsmr(system, residual, atol=1e-6, btol=1e-6, maxiter=iterations)[0]).astype(np.float32)


def direction_agreement(positions, field, faces, coordinate):
    """Area-weighted agreement between a stripe and the inferred strand tangent."""
    a, b, c = np.moveaxis(positions[faces], 1, 0)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    area = np.linalg.norm(normal, axis=1)
    u0, u1, u2 = coordinate[faces].T
    # This vector is the gradient rotated by 90 degrees within each triangle.
    stripes = unit(ac * (u1 - u0)[:, None] - ab * (u2 - u0)[:, None])
    strand = field[faces]
    directions = np.where(np.sum(strand * strand[:, :1], axis=2) < 0, -1, 1)
    resultant = (strand * directions[:, :, None]).sum(axis=1)
    local = project(resultant, unit(normal))
    scores = np.abs(np.sum(stripes * local, axis=1))
    return float(np.average(scores, weights=area))


def card_tangents(positions, normals, faces, coordinate, prior):
    """Recover the directions of constant card U at vertices on a chart."""
    a, b, c = np.moveaxis(faces, 1, 0)
    ab, ac = positions[b] - positions[a], positions[c] - positions[a]
    stripes = ac * (coordinate[b] - coordinate[a])[:, None] - ab * (coordinate[c] - coordinate[a])[:, None]
    tangent = np.zeros_like(positions)
    for corners in (a, b, c):
        sign = np.where(np.sum(stripes * prior[corners], axis=1) < 0, -1., 1.)
        np.add.at(tangent, corners, stripes * sign[:, None])
    tangent = project(tangent, normals)
    return np.where((np.linalg.norm(tangent, axis=1) > .5)[:, None], tangent, prior)


@njit(cache=True)
def rasterize(uv_triangles, card_triangles, size):
    points = np.zeros((size, size, card_triangles.shape[2]), np.float32)
    mask = np.zeros((size, size), np.uint8)
    footprint = np.zeros((size, size), np.float32)
    for index in range(len(uv_triangles)):
        tri = uv_triangles[index] * size - .5
        a, b, c = tri
        ab, ac = b - a, c - a
        denominator = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(denominator) < 1e-9:
            continue
        d1 = card_triangles[index, 1, 0] - card_triangles[index, 0, 0]
        d2 = card_triangles[index, 2, 0] - card_triangles[index, 0, 0]
        dx = ac[1] * d1 - ab[1] * d2
        dy = ab[0] * d2 - ac[0] * d1
        across = np.sqrt(dx*dx + dy*dy) / abs(denominator)
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(size - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(size - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((x-a[0]) * ac[1] - (y-a[1]) * ac[0]) / denominator
                v = (ab[0] * (y-a[1]) - ab[1] * (x-a[0])) / denominator
                if u >= -1e-5 and v >= -1e-5 and u + v <= 1.00001:
                    mask[y, x] = 1
                    footprint[y, x] = across
                    points[y, x] = (card_triangles[index, 0] * (1-u-v)
                                    + card_triangles[index, 1] * u + card_triangles[index, 2] * v)
    return points, mask, footprint


def bake(card, points, coverage, footprint, grain, gradient, density, projected=None,
         crown=None, locks=None, lock_detail="authored", reference_detail=None, *, generated_strands=False,
         clump_tone=None):
    inside = coverage != 0
    if not inside.any():
        raise ValueError("No hair triangles cover atlas texels at this resolution.")
    uv = points[inside]
    if generated_strands:
        from . import clean_strands

        color = clean_strands.paint(card, uv, footprint[inside], grain, gradient, density, projected,
                                    clump_tone[inside] if clump_tone is not None else None)
    else:
        color = card.paint(uv[:, 0], uv[:, 1], grain, gradient, density, sheen_mask=True,
                           footprint=footprint[inside], projected=projected, color_v=uv[:, 2],
                           reference_detail=reference_detail)
    if reference_detail is not None:
        _, weight = reference_detail
        color[:, 3] = np.rint(color[:, 3] * (.58 - .46 * weight))
    if crown is not None:
        selected = uv[:, 9] > .5
        local = None if projected is None else tuple(channel[selected] for channel in projected)
        color[selected] = crown.paint(card, uv[selected, 3:6], uv[selected, 2], local,
                                      color[selected], gradient, coverage.shape[0])
    if locks is not None:
        ink, coverage_weight = locks.sample(uv[:, 3:6], uv[:, 6:9])
        affected = coverage_weight > 0
        coords = uv[affected]
        if len(coords):
            tones = None if projected is None else tuple(channel[affected] for channel in projected)
            base = card.paint(coords[:, 0], coords[:, 1], 0, gradient, 1, sheen_mask=True,
                              color_v=coords[:, 2], projected=tones).astype(np.float32)
            prior = color[affected].astype(np.float32)
            weight = coverage_weight[affected]
            control = .35 * base + .65 * prior
            if lock_detail == "authored":
                luminance = np.array([.2126, .7152, .0722], np.float32)
                base_luma = base[:, :3] @ luminance
                difference = (control[:, :3] - base[:, :3]) @ luminance
                mean = np.average(difference, weights=weight)
                stroke = ink[affected]
                stroke -= np.average(stroke, weights=weight)
                prior_rms = np.sqrt(np.average((difference - mean) ** 2, weights=weight))
                stroke_rms = np.sqrt(np.average(stroke ** 2, weights=weight))
                adjusted = mean + stroke * (prior_rms / max(stroke_rms, 1e-6))
                # Scale the base hair pigment together so bright marks keep its hue.
                base[:, :3] *= np.maximum(.35, 1 + adjusted / np.maximum(base_luma, 10))[:, None]
                base[:, 3] = np.clip(.31 + adjusted / 255, .18, .45) * 255
            else:
                base = control
            color[affected] = np.rint(np.clip(prior + weight[:, None] * (base - prior), 0, 255))
    _, labels = cv2.distanceTransformWithLabels(1 - coverage, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    # Fill the space around charts to preserve stroke and base color through mipmapping.
    lut = np.zeros((labels.max() + 1, color.shape[1]), np.uint8)
    lut[labels[inside]] = color
    return lut[labels]
