"""Single native processed-SOH scorer for neural and Ridge predictions."""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from .common import query_indices, require

WINDOWS = {"full": (1, 4900), "near": (1, 100), "mid": (101, 400), "far": (401, 4900)}
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse", "shape_mse", "cross_term")


def dense_from_queries(queries):
    q = np.asarray(queries)
    require(q.ndim == 2 and q.shape[1] == 128 and np.isfinite(q).all(), "INVALID_QUERY_PREDICTIONS")
    grid = query_indices()
    at = np.arange(100, 5000)
    right = np.searchsorted(grid, at, side="left").clip(1, 127)
    left = right - 1
    weight = (at - grid[left]).astype(np.float64) / (grid[right] - grid[left])
    # FP64 interpolation is shared across arms and all models; integer knots
    # are the sole positions used by loss, inference and full scoring.
    out = np.zeros((len(q), 5000), dtype=np.float64)
    out[:, 100:] = q[:, left].astype(np.float64) * (1 - weight) + q[:, right].astype(np.float64) * weight
    require(np.array_equal(out[:, grid], q.astype(np.float64)), "INTEGER_QUERY_INTERPOLATION_CHANGED_KNOTS")
    return out


def mean(values):
    return math.fsum(float(v) for v in values) / len(values) if len(values) else None


def score(prediction, target, mask, ids, domains, *, source_support=None, provenance=None, offset_group=None):
    """Only frozen target masks determine labels, no SOH>.01 extra filter."""
    prediction, target, mask = np.asarray(prediction), np.asarray(target), np.asarray(mask)
    require(prediction.shape == target.shape == mask.shape and target.ndim == 2 and target.shape[1] == 5000,
            "DENSE_SCORE_SCHEMA_CHANGED")
    require(mask.dtype == np.bool_ and not mask[:, :100].any(), "SCORE_MASK_MUST_BE_CANONICAL_FUTURE")
    require(np.isfinite(prediction[mask]).all() and np.isfinite(target[mask]).all(), "NONFINITE_SUPPORTED_SCORE")
    require(len(ids) == len(domains) == len(target) and len(set(map(str, ids))) == len(ids), "INVALID_SCORE_IDENTITIES")
    rows = []
    h = np.arange(1, 5001) - 100
    for i, (bid, domain) in enumerate(zip(ids, domains)):
        valid = mask[i]
        safe_prediction = np.where(valid, prediction[i], 0).astype(np.float64)
        safe_target = np.where(valid, target[i], 0).astype(np.float64)
        error = .2 * (safe_prediction - safe_target)
        truth = .8 + .2 * safe_target
        bias = float(np.mean(error[valid])) if valid.any() else None
        residual = error - bias if bias is not None else error
        groups = dict(WINDOWS)
        if source_support is not None:
            require(np.asarray(source_support).shape == (128,), "INVALID_SOURCE_QUERY_SUPPORT")
            # Interval boundaries are fixed by nearest preceding saved query.
            nearest = np.searchsorted(query_indices(), np.arange(5000), side="right") - 1
            bins = np.asarray(source_support)[nearest.clip(0, 127)]
            groups.update({"source_0": (bins == 0) & (h > 0), "source_1": (bins == 1) & (h > 0),
                           "source_multi": (bins >= 2) & (h > 0)})
        if provenance is not None:
            # Flags are recorded by the target bridge, never inferred from an error.
            groups.update({"processing_unknown": (np.asarray(provenance)[i] & 8) != 0,
                           "declared_cleaned": (np.asarray(provenance)[i] & 4) != 0,
                           "observed_processed": (np.asarray(provenance)[i] & 2) != 0})
        for window, interval in groups.items():
            support = valid & ((h >= interval[0]) & (h <= interval[1]) if isinstance(interval, tuple) else interval)
            n = int(support.sum())
            row = {"battery_id": str(bid), "domain": str(domain), "window": window, "points": n,
                   "offset_group": str(offset_group[i]) if offset_group is not None else "unassigned"}
            if n:
                e, r = error[support], residual[support]
                mse = float(np.mean(e * e))
                level, shape = bias * bias, float(np.mean(r * r))
                cross = float(2 * bias * np.mean(r))
                require(abs(mse - level - shape - cross) < 1e-10, "LEVEL_SHAPE_IDENTITY_FAILED")
                row.update(mape=float(100 * np.mean(np.abs(e) / np.maximum(np.abs(truth[support]), 1e-6))),
                           mae=float(np.mean(np.abs(e))), rmse=math.sqrt(mse), bias=float(np.mean(e)),
                           mse=mse, level_mse=level, shape_mse=shape, cross_term=cross)
            else:
                row.update({k: None for k in METRICS})
            rows.append(row)
    return aggregate(rows), rows


def aggregate(rows):
    out = {}
    for window in dict.fromkeys(r["window"] for r in rows):
        all_rows = [r for r in rows if r["window"] == window]
        by_domain = {}
        for domain in sorted({r["domain"] for r in all_rows}):
            group = [r for r in all_rows if r["domain"] == domain and r["points"]]
            by_domain[domain] = {"batteries": len(group), "points": sum(r["points"] for r in group),
                                 **{k: mean([r[k] for r in group]) for k in METRICS}}
        supported = [r for r in by_domain.values() if r["batteries"]]
        out[window] = {"batteries": sum(r["batteries"] for r in supported),
            "unsupported_batteries": sum(r["points"] == 0 for r in all_rows),
            "points": sum(r["points"] for r in supported), "domains": len(supported), "by_domain": by_domain,
            **{k: mean([r[k] for r in supported]) for k in METRICS}}
    return out


def assert_same(a, b, path="summary"):
    if isinstance(a, dict):
        require(set(a) == set(b), "SCORE_KEYS_DIFFER:" + path)
        for k in a: assert_same(a[k], b[k], path + "." + k)
    elif a is None or isinstance(a, (str, int, bool)):
        require(a == b, "SCORE_DISAGREES:" + path)
    else:
        require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-11), "SCORE_DISAGREES:" + path)
