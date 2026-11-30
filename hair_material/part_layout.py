"""Separate source hair, then fit each piece into the coordinates of a large card."""

import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra
from scipy.sparse.linalg import lsmr

from .card import curvature_flow, project
from .glb import unit


def graph_for(faces, count):
    edges = np.unique(np.sort(np.column_stack(
        [faces.ravel(), faces[:, (1, 2, 0)].ravel()]), axis=1), axis=0)
    i, j = edges[edges[:, 0] != edges[:, 1]].T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(count, count)).tocsr()
    return i, j, graph + graph.T


def split_parts(positions, faces, primitive, part_file):
    low, high = positions.min(0), positions.max(0)
    scale = (high - low).max()
    if high[1] - low[1] < 1e-8:
        raise ValueError("Hair must have vertical extent in glTF Y-up coordinates.")
    normalized = (positions - (high + low) / 2) / scale
    specifications = json.loads(part_file.read_text(encoding="utf-8"))["parts"] if part_file else []
    groups = np.zeros(len(faces), np.int32)
    if specifications:
        centers = normalized[faces].mean(axis=1)
        for index, spec in enumerate(specifications, 1):
            minimum = np.asarray(spec["min"], dtype=float)
            maximum = np.asarray(spec["max"], dtype=float)
            path = np.asarray(spec.get("path", [[0., .25, 0.], [0., -.25, 0.]]), dtype=float)
            if (minimum.shape != (3,) or maximum.shape != (3,)
                    or not np.isfinite([minimum, maximum]).all() or (minimum > maximum).any()
                    or path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
                    or not np.isfinite(path).all() or (np.diff(path[:, 1]) >= 0).any()
                    or spec.get("fit", "auto") not in {"auto", "surface", "ribbon", "coil"}):
                raise ValueError(f"Invalid bounds or fit for part {spec['name']}.")
            inside = np.all((centers >= minimum) & (centers <= maximum), axis=1)
            selected = inside & (groups == 0)
            if not selected.any():
                raise ValueError(f"Part {spec['name']} selects no available faces.")
            groups[selected] = index

    # Duplicate a corner only at an authored part boundary. Weld geometric seams
    # for fitting while keeping the actual source indices and normals for export.
    corner_keys = np.column_stack([np.round(normalized[faces.ravel()], 6),
                                   np.repeat(primitive, 3), np.repeat(groups, 3)])
    _, reps, back = np.unique(corner_keys, axis=0, return_index=True, return_inverse=True)
    fit_faces = back.reshape(-1, 3)
    _, _, graph = graph_for(fit_faces, len(reps))
    count, connected = connected_components(graph)
    labels = connected[fit_faces[:, 0]]
    order = np.argsort(labels, kind="stable")
    pieces = np.split(order, np.cumsum(np.bincount(labels, minlength=count))[:-1])
    part_source, part_corners = np.unique(
        np.column_stack([faces.ravel(), np.repeat(labels, 3)]), axis=0, return_inverse=True)
    return normalized, part_source[:, 0], part_corners.reshape(-1, 3), fit_faces, pieces, groups, specifications


def fit_coil(points, normals, i, j, graph):
    """Unwind an open coil around its axis and measure width from its centerline."""
    xz = points[:, (0, 2)]
    y = points[:, 1]
    middle = (xz.min(0) + xz.max(0)) / 2
    order, parents = breadth_first_order(graph, int(y.argmax()), directed=False)
    scales = np.ptp(xz, axis=0)
    depth = (y - y.mean()) / np.ptp(y)
    best = None
    fixed = np.linspace(-.21, .21, 5)
    shifted = np.linspace(-.4, .4, 5)
    tilted = np.linspace(-.45, .45, 7)
    for offsets, slopes in ((fixed, [0.]), (shifted, tilted)):
        parameters = np.asarray(np.meshgrid(offsets, offsets, slopes, slopes)).reshape(4, -1).T
        for block in np.array_split(parameters, (len(parameters) + 99) // 100):
            center = middle + (block[:, None, :2] + depth[None, :, None] * block[:, None, 2:]) * scales
            relative = xz - center
            angle = np.arctan2(relative[..., 1], relative[..., 0])
            unrolled = np.zeros_like(angle)
            for vertex in order[1:]:
                parent = parents[vertex]
                unrolled[:, vertex] = (unrolled[:, parent]
                                       + (angle[:, vertex] - angle[:, parent] + np.pi) % (2 * np.pi) - np.pi)
            centered = unrolled - unrolled.mean(axis=1)[:, None]
            norm = np.linalg.norm(centered, axis=1) * np.linalg.norm(depth)
            correlation = (centered @ depth) / np.maximum(norm, 1e-12)
            valid = ((np.ptp(unrolled, axis=1) >= 3.5)
                     & (np.max(abs(unrolled[:, i] - unrolled[:, j]), axis=1) < np.pi)
                     & (abs(correlation) >= .77))
            score = np.where(valid, abs(correlation) - .06 * abs(block).sum(axis=1), -np.inf)
            candidate = score.argmax()
            if np.isfinite(score[candidate]) and (best is None or score[candidate] > best[0]):
                best = (score[candidate], correlation[candidate], relative[candidate],
                        unrolled[candidate], block[candidate, 2:] * scales / np.ptp(y))
        if best is not None:
            break
    if best is None:
        return None
    _, correlation, relative, angle, axis_slope = best
    sign = -np.sign(correlation)
    angle *= sign
    line = np.linspace(angle.min(), angle.max(), max(20, round(np.ptp(angle) * 5)))
    nearest = np.rint((angle - line[0]) / (line[1] - line[0])).astype(int)
    low = np.full(len(line), np.inf)
    high = np.full(len(line), -np.inf)
    np.minimum.at(low, nearest, y)
    np.maximum.at(high, nearest, y)
    valid = high >= low
    mid = np.interp(line, line[valid], (low[valid] + high[valid]) / 2)
    mid = gaussian_filter1d(mid, 2.2, mode="nearest")
    center_y = np.interp(angle, line, mid)
    pitch = np.interp(angle, line, np.gradient(mid, line))
    tangent = project(np.column_stack([-relative[:, 1] * sign + pitch * axis_slope[0],
                                      pitch, relative[:, 0] * sign + pitch * axis_slope[1]]), normals)
    return (np.column_stack([(y - center_y) * 2.7, (angle - line[0]) / np.ptp(line)]),
            tangent, float(np.ptp(angle) * np.mean(np.linalg.norm(relative, axis=1))))


def card_fit(points, normals, triangles, crown, mode, path):
    if path is not None:
        path = np.asarray(path[::-1])
        y = np.clip(points[:, 1], path[0, 1], path[-1, 1])
        center = PchipInterpolator(path[:, 1], path[:, (0, 2)], axis=0)
        slope = center.derivative()(y)
        offset = points[:, 0] - center(y)[:, 0]
        width = np.sqrt(1 + slope[:, 0]**2)
        across = offset / width
        # The exported strand axis follows the level sets of the same card U.
        curvature = center.derivative(2)(y)[:, 0]
        dy = -slope[:, 0] / width - offset * slope[:, 0] * curvature / width**3
        dy[points[:, 1] != y] = 0.
        gradient = np.column_stack([1 / width, dy, np.zeros(len(y))])
        tangent = unit(np.cross(gradient, normals))
        prior = project(-np.column_stack([slope[:, 0], np.ones(len(y)), slope[:, 1]]), normals)
        tangent *= np.where(np.sum(prior * tangent, axis=1) < 0, -1., 1.)[:, None]
        tangent = np.where((np.linalg.norm(tangent, axis=1) > .5)[:, None], tangent, prior)
        v = (path[-1, 1] - y) / np.ptp(path[:, 1])
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        return np.column_stack([across * 2.7, v]), tangent, float(length), "path"
    i, j, neighbor = graph_for(triangles, len(points))
    if not len(i):
        return np.zeros((len(points), 2)), project(points - crown, normals), 0., "point"
    delta = points[j] - points[i]
    lengths = np.linalg.norm(delta, axis=1)
    graph = coo_matrix((lengths, (i, j)), shape=neighbor.shape).tocsr()
    graph += graph.T
    y = points[:, 1]
    span = np.ptp(y)
    root = np.flatnonzero(y >= y.max() - max(span * .065, 1e-6))
    tip = np.flatnonzero(y <= y.min() + max(span * .045, 1e-6))
    from_root = dijkstra(graph, indices=root, min_only=True)
    from_tip = dijkstra(graph, indices=tip, min_only=True)
    extent = float(np.median(from_root[tip]))
    corkscrew = extent > span * 1.45 and extent > .09
    if mode == "coil" or (mode == "auto" and corkscrew and len(points) >= 60):
        coil = fit_coil(points, normals, i, j, neighbor)
        if coil is not None:
            return (*coil, "coil")
        if mode == "coil":
            raise ValueError("The selected hair part does not unwrap to an open coil.")
    # The two end distances retain width at the first and last cross-sections.
    v = np.clip(.5 + (from_root - from_tip) / (2 * max(extent, 1e-6)), 0., 1.)

    a, b, c = np.moveaxis(triangles, 1, 0)
    ab = points[b] - points[a]
    ac = points[c] - points[a]
    face_normal = np.cross(ab, ac)
    face_gradient = (np.cross(ac, face_normal) * (v[b] - v[a])[:, None]
                     + np.cross(face_normal, ab) * (v[c] - v[a])[:, None])
    face_gradient /= np.maximum(np.linalg.norm(face_normal, axis=1)**2, 1e-14)[:, None]
    along = np.zeros_like(points)
    for corner in (a, b, c):
        np.add.at(along, corner, unit(face_gradient))

    radial = project(points - crown, normals)
    strand = project(along, normals)
    ribbon = mode == "ribbon" or (mode == "auto" and corkscrew)
    if ribbon:
        field = strand
    else:
        field = curvature_flow(points, normals, radial, neighbor)
    side = np.cross(normals, field)
    observation = np.sum(delta * unit(side[i] + side[j]), axis=1)
    w = 1 / np.sqrt(np.maximum(lengths, 1e-6))
    rows = np.arange(len(i))
    fitting = coo_matrix((np.r_[-w, w], (np.r_[rows, rows], np.r_[i, j])),
                          shape=(len(i), len(points))).tocsr()
    u = lsmr(fitting, observation * w, atol=1e-5, btol=1e-5, maxiter=240)[0]
    return np.column_stack([(u - np.median(u)) * 2.7, v]), field, extent, "ribbon" if ribbon else "surface"


def fit_parts(positions, normals, faces, primitive, root, part_file, density):
    normalized, source, split_faces, fit_faces, pieces, groups, specs = split_parts(
        positions, faces, primitive, part_file)
    low, high = positions.min(0), positions.max(0)
    if root is None:
        crown = np.median(normalized[normalized[:, 1] >= np.quantile(normalized[:, 1], .90)], axis=0)
        crown[1] += .11
    else:
        crown = (np.asarray(root) - (low + high) / 2) / (high - low).max()
    coords = np.empty((len(source), 2), np.float32)
    field = np.empty((len(source), 3), np.float32)
    records = []
    for index, ids in enumerate(pieces):
        local = fit_faces[ids]
        _, reps, back = np.unique(local.ravel(), return_index=True, return_inverse=True)
        corners = split_faces[ids].ravel()
        vertices = source[corners[reps]]
        source_group = groups[ids[0]]
        spec = specs[source_group - 1] if source_group else {}
        uv, direction, extent, method = card_fit(normalized[vertices].astype(np.float64),
                                                 normals[vertices].astype(np.float64),
                                                 back.reshape(-1, 3), crown, spec.get("fit", "auto"),
                                                 spec.get("path"))
        # Shift only by whole mirrored repeats so preview lane placement can
        # change independently of the grain that lands on the source faces.
        uv[:, 0] *= density
        uv[:, 0] += (index * .61803399) % 1 * 2
        coords[corners] = uv[back]
        field[corners] = direction[back]
        records.append({"name": spec.get("name", "Hair Part") + f" {index + 1:03}",
                        "face_ids": ids, "fit": method, "length": round(extent, 5)})
    return source, split_faces, coords, field, records
