"""Offline validation and recovery of color assignment between visible hair shells."""

import cv2
import numpy as np


def gradient_distance(source):
    return cv2.distanceTransform(source.astype(np.uint8), cv2.DIST_L2, 5)


def palette_regions(rgb, valid, scale):
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), .95 * scale)
    smooth = cv2.GaussianBlur(rgb * valid[..., None], (0, 0), .95 * scale)
    chroma = cv2.cvtColor(smooth / np.maximum(weight[..., None], .001), cv2.COLOR_RGB2LAB)[..., 1:]
    sample = chroma[valid][::16].copy()
    if len(sample) < 64 or np.linalg.norm(np.ptp(np.quantile(sample, [.05, .95], axis=0), axis=0)) < 13:
        return []
    cv2.setRNGSeed(42725)
    _, _, prepared = cv2.kmeans(sample, 4, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 28, .05),
                               1, cv2.KMEANS_PP_CENTERS)
    distances = np.sum((chroma[..., None, :] - prepared)**2, axis=-1)
    classes = distances.argmin(axis=-1)
    # Treat similar chromas as one region. This keeps highlights in the same dye band.
    groups = np.arange(len(prepared))
    for idx, color in enumerate(prepared):
        for near in np.flatnonzero(np.linalg.norm(prepared - color, axis=1) < 12):
            groups[groups == groups[near]] = groups[idx]
    if len(set(groups)) < 2:
        return []
    labels = groups[classes]
    return [(labels == group) & valid for group in np.unique(groups)]


def real_boundaries(owners, depth, valid, depth_span):
    safe_depth = np.where(valid, depth, 0.)
    breaks = np.zeros(valid.shape, bool)
    for axis in (0, 1):
        if axis == 0:
            upper, lower = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        else:
            upper, lower = (slice(None), slice(None, -1)), (slice(None), slice(1, None))
        steps = (valid[upper] & valid[lower] & (owners[upper] != owners[lower])
                 & (np.abs(safe_depth[upper] - safe_depth[lower]) >= .055 * depth_span))
        breaks[upper] |= steps
        breaks[lower] |= steps
    return breaks


def translated_shape(owner_mask, palette_mask, limit):
    # Find a single displacement for the full visible geometry of this owner.
    # Clipping the geometry to a color zone would make an intentional cross-shell stripe appear to match.
    y, x = np.nonzero(owner_mask)
    top, left = int(y.min()), int(x.min())
    bottom, right = int(y.max()) + 1, int(x.max()) + 1
    kernel = owner_mask[top:bottom, left:right].astype(np.float32)
    padded = np.pad(palette_mask.astype(np.float32), limit)
    image = padded[top:bottom + 2*limit, left:right + 2*limit]
    matches = np.maximum(cv2.matchTemplate(image, kernel, cv2.TM_CCORR), 0)
    matches /= np.maximum(owner_mask.sum() + palette_mask.sum() - matches, 1)
    yy, xx = np.indices(matches.shape)
    matches[(yy - limit)**2 + (xx - limit)**2 > limit**2] = 0
    best = np.unravel_index(matches.argmax(), matches.shape)
    offset = np.array(best) - limit
    initial = float(matches[limit, limit])
    best_value = float(matches[best])
    return best_value, initial, offset


def restore_home_rgb(registered_rgb, source_mask, owner_mask, offset_yx, resolution):
    weight = source_mask.astype(np.float32)
    sparse = cv2.GaussianBlur(registered_rgb * weight[..., None], (0, 0), 8 * resolution)
    safe = cv2.GaussianBlur(weight, (0, 0), 8 * resolution)
    isolated = sparse / np.maximum(safe[..., None], 1e-4)
    dy, dx = offset_yx
    inverse = np.array([[1., 0., -dx], [0., 1., -dy]], dtype=np.float32)
    dimensions = weight.shape[::-1]
    preferred = cv2.warpAffine(isolated, inverse, dimensions, flags=cv2.INTER_NEAREST)
    matched = cv2.warpAffine(weight, inverse, dimensions, flags=cv2.INTER_NEAREST) > 0
    # Move the supported motif consistently across the visible owner. Mixing displaced and registered
    # portions of one design leaves duplicate shadows or painted highlights on the same lock.
    repaired = cv2.GaussianBlur(matched.astype(np.float32), (0, 0), 1.1 * resolution)
    strength = np.clip((repaired - .20) / .60, 0, 1) * owner_mask
    overlap = float(np.count_nonzero(matched & owner_mask) / max(1, owner_mask.sum()))
    return strength, preferred, overlap


def displaced_pigment(projection, concept, offsets):
    """Repair a displaced color region only with evidence of the owning mesh part."""
    owners = projection.owners
    if projection.iou < .72 or owners is None:
        return None
    valid = (owners >= 0) & (concept.mask != 0)
    boundaries = real_boundaries(owners, projection.depth, valid, projection.span[2])
    if not boundaries.any():
        return None
    resolution = np.clip(np.sqrt(valid.sum() / 120000), .7, 2.3)

    # Consult chroma and geometry in the same already registered screen coordinates.
    y, x = np.indices(valid.shape, dtype=np.float32)
    x += offsets[..., 0]
    y += offsets[..., 1]
    registered_rgb = cv2.remap(concept.rgb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if not (palettes := palette_regions(registered_rgb, valid, resolution)):
        return None

    min_area = max(180, int(valid.sum() * .003))
    frame_dist = gradient_distance(valid)
    edge_dist = gradient_distance(~boundaries)
    occupancy = np.bincount(owners[valid], minlength=int(owners.max()) + 1)
    suspected = np.zeros(valid.shape, dtype=bool)
    region_list = []
    coords = np.nonzero(valid)
    offset_limit = max(6, round(.17 * min(np.ptp(values) for values in coords)))
    for palette in palettes:
        _, components, stats, _ = cv2.connectedComponentsWithStats(palette.astype(np.uint8), 8)
        qualified = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
        qualified = qualified[qualified != 0]
        core_by_owner = np.zeros((len(qualified), len(occupancy)), dtype=np.float32)
        palette_core = gradient_distance(palette) >= 3 * resolution
        for region_index, component in enumerate(qualified):
            interior = (components == component) & palette_core
            core_by_owner[region_index] = np.bincount(owners[interior], minlength=len(occupancy))
        concentrations = core_by_owner / np.maximum(occupancy, 1)
        repeated_ownership = ((concentrations >= .09).sum(axis=0) >= 2) & (concentrations.sum(axis=0) >= .25)
        shapes_by_owner = {}
        for index in qualified:
            region = components == index
            distances = gradient_distance(region)
            inner = region & (distances >= 3 * resolution)
            assigned = owners[inner]
            if len(assigned) < min_area:
                continue
            counts = np.bincount(assigned, minlength=len(occupancy))
            shares = counts / len(assigned)
            if shares.max() >= .93:
                continue
            border = (distances > 0) & (distances < 2.7 * resolution) & (frame_dist > 7 * resolution)
            if border.sum() < 45:
                continue
            support = float(np.mean(edge_dist[border] < 4 * resolution))
            concentration = counts / np.maximum(occupancy, 1)
            # A small heavily dyed lock can be the origin even where a large rear sheet receives more pixels.
            # Separate parts of one colored lock can be split in screen space by an occluder.
            evidence = np.where(repeated_ownership & (concentration >= .09), concentrations.sum(axis=0), concentration)
            plausible = (shares >= .18) & ((concentration >= .28) | (repeated_ownership & (concentration >= .09)))
            home = int(np.argmax(np.where(plausible, evidence, -1)))

            if home not in shapes_by_owner:
                # Join only comparable colored components on that owner. Independent isolated same-color dye patches
                # elsewhere on the model stay outside the shape-matching test.
                component_shares = core_by_owner[:, home] / np.maximum(core_by_owner.sum(axis=1), 1)
                relevant = qualified[(component_shares >= .18) & (concentrations[:, home] >= .09)]
                target_shape = np.isin(components, relevant)
                shapes_by_owner[home] = (translated_shape(valid & (owners == home), target_shape, offset_limit), target_shape)
            (fit, initial, displacement_xy), target_shape = shapes_by_owner[home]
            if fit < .66 or fit - initial < .18 or np.linalg.norm(displacement_xy) < 5 * resolution:
                continue
            for owner_id in np.flatnonzero((shares >= .12) & (evidence + .16 < evidence[home])):
                recipient = owners == owner_id
                # A true geometry step between those two parts must meet this same color region.
                pair_edge = boundaries & region & (gradient_distance(~recipient) <= 2) & (gradient_distance(owners != home) <= 2)
                if pair_edge.sum() < max(16, int(21 * resolution)):
                    continue
                spill = recipient & region
                suspected |= spill
                region_list.append((spill, recipient, home, fit, target_shape, displacement_xy))

    if not region_list:
        return None
    correction = np.zeros(valid.shape, np.float32)
    replacement = np.zeros_like(concept.rgb)
    exclusion = gradient_distance(~suspected)
    restore_by_part = {}
    conflicting_parts = set()
    for spill, recipient, home, fit, target_shape, offset in region_list:
        # Replacement is drawn from visible, unflagged paint on this same part, sufficiently far from existing spill.
        sources = valid & recipient & (exclusion >= 12 * resolution) & (frame_dist >= 7 * resolution)
        if sources.sum() < min_area:
            continue
        distance, keys = cv2.distanceTransformWithLabels((~sources).astype(np.uint8), cv2.DIST_L2, 5,
                                                         labelType=cv2.DIST_LABEL_PIXEL)
        colors = np.zeros((keys.max() + 1, 3), dtype=np.float32)
        colors[keys[sources]] = concept.color[sources]
        if fit >= .83:
            # Base pigment was sampled after a sigma-eight blur. Its leakage
            # extends a few pixels beyond the core hue region.
            spread = cv2.GaussianBlur(spill.astype(np.float32), (0, 0), 8)
            blend = np.clip((spread - .018) / .15, 0, 1)
        else:
            blend = cv2.GaussianBlur(spill.astype(np.float32), (0, 0), 4 * resolution)
        blend *= np.clip((95 * resolution - distance) / (18 * resolution), 0, 1) * recipient
        apply = blend > correction
        replacement[apply] = colors[keys[apply]]
        correction[apply] = blend[apply]
        if fit >= .83 and np.any(apply & (blend > .4)):
            # A home may be supported by two visible pieces of the same colored region on an occluded lock.
            # Different matching motions for the same part leave its pigment ambiguous.
            prior = restore_by_part.get(home)
            if prior is not None and (prior[0] is not target_shape or not np.array_equal(prior[1], offset)):
                conflicting_parts.add(home)
            else:
                restore_by_part[home] = (target_shape, offset)

    front = None
    for home, (target_shape, offset) in restore_by_part.items():
        if home in conflicting_parts:
            continue
        strength, preferred, coverage = restore_home_rgb(registered_rgb, target_shape, valid & (owners == home),
                                                         offset, resolution)
        if coverage < .82:
            continue
        if front is None:
            front = (np.zeros(valid.shape, np.float32), np.zeros_like(registered_rgb))
        active = strength > 0
        front[0][active] = strength[active]
        front[1][active] = preferred[active]
    return correction, replacement, front
