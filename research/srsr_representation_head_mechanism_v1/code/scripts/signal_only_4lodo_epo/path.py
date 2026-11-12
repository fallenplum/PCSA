"""Exact supported piecewise-linear VIQ descriptors (not physical SOC/time).

The geometry is calculated in float64 after a frozen source affine transform.
Each phase is divided into 15 equal supported L1 path-length intervals. A bin
intersecting multiple observed runs yields multiple tokens; gaps are never
bridged. Zero-length runs retain a static token. Token padding is explicit.
"""
from __future__ import annotations

import numpy as np

PAIRS = ((0, 1), (0, 2), (1, 2))
FEATURE_ORDER = (
    "start_V", "start_I", "start_Q", "end_V", "end_I", "end_Q",
    "length_mean_V", "length_mean_I", "length_mean_Q",
    "delta_V", "delta_I", "delta_Q", "area_VI", "area_VQ", "area_IQ", "mu",
)


def signed_area(points):
    """Antisymmetric level-two log signature of one supported polyline."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("FINITE_POINTS_N_BY_3_REQUIRED")
    if len(points) < 2:
        return np.zeros(3, dtype=np.float64)
    increments = np.diff(points, axis=0)
    previous = np.vstack((np.zeros((1, 3)), np.cumsum(increments, axis=0)[:-1]))
    return np.array([.5 * np.sum(previous[:, r] * increments[:, s] -
                                previous[:, s] * increments[:, r])
                     for r, s in PAIRS])


def _descriptor(points):
    steps = np.diff(points, axis=0)
    lengths = np.abs(steps).sum(axis=1)
    mu = float(lengths.sum())
    mean = (np.sum((points[:-1] + points[1:]) * .5 * lengths[:, None], axis=0) / mu
            if mu > 0 else points[0])
    return np.concatenate((points[0], points[-1], mean, points[-1] - points[0],
                           signed_area(points), np.array([mu])))


def _clip_polyline(points, start, stop):
    """Retain every original bend inside [start, stop], with exact cut ends."""
    delta = np.diff(points, axis=0)
    lengths = np.abs(delta).sum(axis=1)
    # Inserting repeated identical points does not change the supported path.
    points = points[np.r_[True, lengths > 0]]
    lengths = np.abs(np.diff(points, axis=0)).sum(axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    if len(points) < 2:
        return points
    def at(value):
        index = min(int(np.searchsorted(cumulative, value, side="right") - 1), len(lengths) - 1)
        index = max(index, 0)
        fraction = (value - cumulative[index]) / lengths[index]
        return points[index] + fraction * (points[index + 1] - points[index])
    internal = points[(cumulative > start) & (cumulative < stop)]
    return np.vstack((at(start), internal, at(stop)))


def describe_phase(raw, mask, bins=15):
    """Describe one [points,3] phase with an explicitly observed point mask.

    Run IDs retain gaps. The sequence may have more than ``bins`` tokens; callers
    must pad rather than concatenate across missing intervals. A singleton is a
    static observation, not an observed line segment.
    """
    raw = np.asarray(raw, dtype=np.float64)
    mask = np.asarray(mask)
    if raw.ndim != 2 or raw.shape[1] != 3 or mask.shape != raw.shape[:1] or mask.dtype != np.bool_:
        raise ValueError("PHASE_N_BY_3_AND_BOOLEAN_POINT_MASK_REQUIRED")
    if bins < 1:
        raise ValueError("POSITIVE_PATH_BIN_COUNT_REQUIRED")
    if not np.isfinite(raw[mask]).all():
        raise ValueError("NONFINITE_OBSERVED_VIQ")
    runs = []
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    for begin, end in zip(starts, ends):
        points = raw[begin:end]
        mu = float(np.abs(np.diff(points, axis=0)).sum())
        runs.append((points, mu, int(begin), int(end)))
    total = float(sum(run[1] for run in runs))
    features, run_ids, run_starts, intervals, boundaries = [], [], [], [], []
    cumulative = 0.
    for run_id, (points, mu, begin, end) in enumerate(runs):
        boundaries.append((begin, end))
        if mu == 0:
            features.append(_descriptor(points))
            run_ids.append(run_id)
            run_starts.append(True)
            intervals.append(-1)
            continue
        # Global bin boundaries intersect each run independently. There is no
        # inferred edge or area between the end and start of separate runs.
        edges = np.linspace(0., total, bins + 1)
        cut_points = np.r_[cumulative,
                           edges[(edges > cumulative) & (edges < cumulative + mu)],
                           cumulative + mu]
        for part, (left, right) in enumerate(zip(cut_points[:-1], cut_points[1:])):
            features.append(_descriptor(_clip_polyline(points, left - cumulative, right - cumulative)))
            run_ids.append(run_id)
            run_starts.append(part == 0)
            intervals.append(min(bins - 1, int(np.searchsorted(edges, (left + right) * .5, side="right") - 1)))
        cumulative += mu
    return {
        "features": np.asarray(features, dtype=np.float64).reshape(-1, 16),
        "mask": np.ones(len(features), dtype=bool),
        "run_ids": np.asarray(run_ids, dtype=np.int64),
        "run_index": np.asarray(run_ids, dtype=np.int64),
        "run_starts": np.asarray(run_starts, dtype=bool),
        "length_bin": np.asarray(intervals, dtype=np.int64),
        "bin_index": np.asarray(intervals, dtype=np.int64),
        "run_boundaries": np.asarray(boundaries, dtype=np.int64).reshape(-1, 2),
        "total_length": total,
        "phase_valid": bool(mask.any()),
        "token_count": len(features),
        "static_token_count": sum(float(f[-1]) == 0. for f in features),
    }


def describe_prefix(raw, point_mask, bins=15):
    """Batch arbitrary leading phase dimensions, e.g. [B,100,2,150,3]."""
    raw = np.asarray(raw)
    point_mask = np.asarray(point_mask)
    if raw.ndim < 3 or raw.shape[-1] != 3 or point_mask.shape != raw.shape[:-1] or point_mask.dtype != np.bool_:
        raise ValueError("RAW_LEADING_POINTS_3_AND_BOOLEAN_POINT_MASK_REQUIRED")
    leading = raw.shape[:-2]
    descriptions = [describe_phase(x, m, bins) for x, m in zip(
        raw.reshape(-1, raw.shape[-2], 3), point_mask.reshape(-1, raw.shape[-2]))]
    width = max(1, max((d["token_count"] for d in descriptions), default=0))
    features = np.zeros((len(descriptions), width, 16), dtype=np.float64)
    valid = np.zeros((len(descriptions), width), dtype=bool)
    run_ids = np.full((len(descriptions), width), -1, dtype=np.int64)
    run_starts = np.zeros((len(descriptions), width), dtype=bool)
    length_bin = np.full((len(descriptions), width), -1, dtype=np.int64)
    run_width = max(1, max((len(d["run_boundaries"]) for d in descriptions), default=0))
    run_boundaries = np.full((len(descriptions), run_width, 2), -1, dtype=np.int64)
    run_valid = np.zeros((len(descriptions), run_width), dtype=bool)
    for i, item in enumerate(descriptions):
        count = item["token_count"]
        features[i, :count] = item["features"]
        valid[i, :count] = True
        run_ids[i, :count] = item["run_ids"]
        run_starts[i, :count] = item["run_starts"]
        length_bin[i, :count] = item["length_bin"]
        run_count = len(item["run_boundaries"])
        run_boundaries[i, :run_count] = item["run_boundaries"]
        run_valid[i, :run_count] = True
    return {
        "features": features.reshape(*leading, width, 16),
        "mask": valid.reshape(*leading, width),
        "run_ids": run_ids.reshape(*leading, width),
        "run_index": run_ids.reshape(*leading, width),
        "run_starts": run_starts.reshape(*leading, width),
        "length_bin": length_bin.reshape(*leading, width),
        "bin_index": length_bin.reshape(*leading, width),
        "run_boundaries": run_boundaries.reshape(*leading, run_width, 2),
        "run_mask": run_valid.reshape(*leading, run_width),
        "total_length": np.asarray([d["total_length"] for d in descriptions]).reshape(leading),
        "phase_valid": np.asarray([d["phase_valid"] for d in descriptions], dtype=bool).reshape(leading),
        "token_count": np.asarray([d["token_count"] for d in descriptions], dtype=np.int64).reshape(leading),
        "static_token_count": np.asarray([d["static_token_count"] for d in descriptions], dtype=np.int64).reshape(leading),
        "padded_width": width,
        "bins": int(bins),
        "feature_order": list(FEATURE_ORDER),
    }


extract_prefix = describe_prefix
