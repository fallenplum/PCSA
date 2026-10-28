"""Source-only scalar calibration and fixed-grid N/D fusion.

All predictions are encoded queries that already contain the common anchor.
The two seeds share fitted parameters but are never prediction-ensembled.
This module reads no files and constructs or trains no neural model.
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
import math

import numpy as np

from scripts.causal_delta_bridge.metrics import dense_from_queries
from .common import SEEDS, query_cycles, require

VERSION = "valid_support_horizon_controls_v1"
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
NATIVE_SCALE = 0.2
TIE_TOLERANCE = 1e-12
GRAM_RATIO_THRESHOLD = 1e-8


def _support(mask, domains):
    mask = np.asarray(mask)
    domains = np.asarray(domains).astype(str)
    require(mask.ndim == 2 and mask.shape[1] == 5000 and mask.dtype == np.bool_,
            "CONTROLS_REQUIRE_DENSE_BOOLEAN_V_MASK")
    require(not mask[:, :100].any(), "CONTROLS_V_MASK_CONTAINS_PREFIX")
    require(domains.shape == (len(mask),), "CONTROLS_DOMAIN_LENGTH_CHANGED")
    counts = mask.sum(axis=1).astype(np.int64)
    active = counts > 0
    require(bool(active.any()), "CONTROLS_SOURCE_SUPPORT_EMPTY")
    present_domains = sorted(set(domains[active]))
    batteries_per_domain = {d: int(np.sum(active & (domains == d))) for d in present_domains}
    return mask, domains, counts, active, present_domains, batteries_per_domain


def hierarchical_point_weights(mask, domains, *, seed_count=2):
    """Return [seed,battery,point] weights, including zero-support batteries.

    The hierarchy is equal seeds, equal supported domains, equal supported
    batteries within domain, then equal V points within each battery.
    """
    mask, domains, counts, active, present, batteries = _support(mask, domains)
    require(type(seed_count) is int and seed_count > 0, "INVALID_SEED_COUNT")
    denominators = np.zeros(len(mask), dtype=np.int64)
    for i in np.flatnonzero(active):
        denominators[i] = seed_count * len(present) * batteries[domains[i]] * int(counts[i])
    weights = np.zeros(mask.shape, dtype=np.float64)
    np.divide(mask, denominators[:, None], out=weights, where=mask)
    return np.broadcast_to(weights[None, :, :], (seed_count, *mask.shape))


def weighted_median_midpoint(values, weights, *, integer_denominators=None):
    """Select the midpoint of the complete weighted-median interval.

    Sorting/cumulative search is numeric. Only the candidate boundary is
    checked exactly, grouping equal weights rather than summing a Fraction
    for every point. Integer denominators preserve the exact rational
    hierarchy used by source calibration.
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    require(values.shape == weights.shape and bool(np.isfinite(weights).all())
            and bool((weights >= 0).all()), "INVALID_WEIGHTED_MEDIAN_WEIGHTS")
    positive = weights > 0
    require(bool(positive.any()) and bool(np.isfinite(values[positive]).all()),
            "INVALID_WEIGHTED_MEDIAN_VALUES")
    values, weights = values[positive], weights[positive]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    if integer_denominators is None:
        groups, inverse = np.unique(weights, return_inverse=True)
        exact_weights = [Fraction.from_float(float(w)) for w in groups]
    else:
        raw_denominators = np.asarray(integer_denominators).reshape(-1)
        require(raw_denominators.shape == positive.shape
                and raw_denominators.dtype.kind in "iu"
                and bool((raw_denominators[positive] > 0).all()),
                "INVALID_WEIGHTED_MEDIAN_DENOMINATORS")
        denominators = raw_denominators[positive][order]
        require(np.array_equal(weights, 1.0 / denominators),
                "WEIGHTED_MEDIAN_DENOMINATORS_DISAGREE")
        groups, inverse = np.unique(denominators, return_inverse=True)
        exact_weights = [Fraction(1, int(d)) for d in groups]
    total_counts = np.bincount(inverse, minlength=len(groups))
    half = sum((int(c) * w for c, w in zip(total_counts, exact_weights)), Fraction()) / 2
    # Cumulative float error can move this estimate a few positions, which
    # the exact local correction below repairs without changing the rule.
    index = min(int(np.searchsorted(np.cumsum(weights), float(half), side="left")), len(values) - 1)
    prefix_counts = np.bincount(inverse[:index + 1], minlength=len(groups))
    prefix = sum((int(c) * w for c, w in zip(prefix_counts, exact_weights)), Fraction())
    while index > 0 and prefix - exact_weights[inverse[index]] >= half:
        prefix -= exact_weights[inverse[index]]
        index -= 1
    while prefix < half:
        index += 1
        prefix += exact_weights[inverse[index]]
    if prefix == half:
        return float(values[index] / 2.0 + values[index + 1] / 2.0)
    return float(values[index])


def _queries_by_seed(value, seeds):
    if isinstance(value, Mapping):
        require(set(map(str, value)) == set(map(str, seeds)), "CONTROL_SEED_IDENTITIES_CHANGED")
        value = np.stack([value[s] if s in value else value[str(s)] for s in seeds])
    value = np.asarray(value, dtype=np.float64)
    require(value.ndim == 3 and value.shape[0] == len(seeds) and value.shape[-1] == 128
            and bool(np.isfinite(value).all()), "INVALID_CONTROL_QUERY_PREDICTIONS")
    return value


def _dense(queries):
    return dense_from_queries(queries.reshape(-1, 128)).reshape(*queries.shape[:-1], 5000)


def source_risk(prediction_encoded_by_seed, target_encoded, mask, domains, *, seeds=SEEDS):
    """Mean of each seed's battery-then-domain native full-MAE risk."""
    mask, domains, _, active, present, _ = _support(mask, domains)
    target = np.asarray(target_encoded, dtype=np.float64)
    predictions = np.asarray(prediction_encoded_by_seed, dtype=np.float64)
    require(target.shape == mask.shape and predictions.shape == (len(seeds), *mask.shape),
            "CONTROL_DENSE_SHAPES_CHANGED")
    require(bool(np.isfinite(target[mask]).all())
            and bool(np.isfinite(predictions[:, mask]).all()), "NONFINITE_CONTROL_SOURCE_SCORE")
    by_seed = {}
    for si, seed in enumerate(seeds):
        battery_risk = {}
        for i in np.flatnonzero(active):
            error = NATIVE_SCALE * (predictions[si, i, mask[i]] - target[i, mask[i]])
            battery_risk[i] = float(np.mean(np.abs(error), dtype=np.float64))
        domain_risks = [math.fsum(battery_risk[i] for i in np.flatnonzero(active & (domains == d)))
                        / int(np.sum(active & (domains == d))) for d in present]
        by_seed[str(seed)] = math.fsum(domain_risks) / len(domain_risks)
    return {"source_risk": math.fsum(by_seed.values()) / len(by_seed),
            "source_risk_by_seed": by_seed}


def span_weights(cycles):
    return np.clip((np.asarray(cycles, dtype=np.float64) - 200.0) / 300.0, 0.0, 1.0)


def fuse_queries(q_n, q_d, lambda_near, lambda_far=None):
    """Fuse at the original query knots, before FP64 dense interpolation."""
    n, d = np.asarray(q_n, dtype=np.float64), np.asarray(q_d, dtype=np.float64)
    require(n.shape == d.shape and n.ndim >= 2 and n.shape[-1] == 128
            and bool(np.isfinite(n).all()) and bool(np.isfinite(d).all()), "FUSION_QUERY_SHAPES_CHANGED")
    if lambda_far is None or float(lambda_near) == float(lambda_far):
        coefficient = float(lambda_near)
        # Exact pure-N/pure-D endpoints and the same constant candidates in
        # G and H. Varying H weights follow the registered query-delta form.
        return (1.0 - coefficient) * n + coefficient * d
    w = span_weights(query_cycles())
    coefficient = (1.0 - w) * float(lambda_near) + w * float(lambda_far)
    return n + coefficient * (d - n)


def select_fusion_candidate(candidates, *, horizon):
    """Apply the fixed absolute-MAE tolerance to the global minimum."""
    require(bool(candidates), "EMPTY_FUSION_CANDIDATES")
    best_risk = min(float(c["source_risk"]) for c in candidates)
    tied = [c for c in candidates if float(c["source_risk"]) <= best_risk + TIE_TOLERANCE]
    if not horizon:
        return min(tied, key=lambda c: c["lambda"])
    def key(c):
        near, far = c["lambda_near"], c["lambda_far"]
        return (near != far, abs(far - near), near + far, near, far)
    return min(tied, key=key)


def _identifiability(q_n, q_d, mask, domains):
    delta = q_d - q_n
    w = span_weights(query_cycles())
    directions = [_dense((1.0 - w) * delta) * NATIVE_SCALE,
                  _dense(w * delta) * NATIVE_SCALE]
    weights = hierarchical_point_weights(mask, domains, seed_count=len(q_n))[:, mask]
    x, z = directions[0][:, mask], directions[1][:, mask]
    gram = np.array([[np.sum(weights * x * x, dtype=np.float64), np.sum(weights * x * z, dtype=np.float64)],
                     [np.sum(weights * x * z, dtype=np.float64), np.sum(weights * z * z, dtype=np.float64)]])
    eigenvalues = np.linalg.eigvalsh(gram)
    maximum = float(eigenvalues[1])
    ratio = float(eigenvalues[0] / maximum) if maximum > 0 else None
    full_rank = bool(maximum > 0 and ratio > GRAM_RATIO_THRESHOLD)
    near_points, far_points = int(mask[:, 100:200].sum()), int(mask[:, 500:].sum())
    coverage = near_points > 0 and far_points > 0
    reasons = []
    if not full_rank:
        reasons.append("两参数不可分别识别")
    if not coverage:
        reasons.append("近端V支持不足" if near_points == 0 else "远端V支持不足")
    if full_rank and not coverage:
        reasons.insert(0, "按预定覆盖保护退化")
    return {"gram_native": gram.tolist(), "eigenvalues_native": eigenvalues.tolist(),
            "eigenvalue_ratio": ratio, "required_ratio_strictly_greater_than": GRAM_RATIO_THRESHOLD,
            "gram_full_rank": full_rank, "near_points": near_points, "far_points": far_points,
            "near_batteries": int(mask[:, 100:200].any(axis=1).sum()),
            "far_batteries": int(mask[:, 500:].any(axis=1).sum()),
            "coverage_sufficient": bool(coverage), "identifiable": bool(full_rank and coverage),
            "degeneration_reason": "; ".join(reasons) if reasons else None}


def fit_source_controls(q_n_by_seed, q_d_by_seed, target_encoded, mask, domains, *, role, seeds=SEEDS):
    """Fit one context from source-validation only; return public-safe scalars."""
    require(role == "source_val", "CONTROL_FIT_REQUIRES_SOURCE_VALIDATION_ROLE")
    seeds = tuple(int(s) for s in seeds)
    require(seeds == tuple(SEEDS), "CONTROL_FIT_REQUIRES_EXACT_TWO_SEEDS")
    q_n, q_d = _queries_by_seed(q_n_by_seed, seeds), _queries_by_seed(q_d_by_seed, seeds)
    require(q_n.shape == q_d.shape, "N_D_CONTROL_SHAPES_DISAGREE")
    mask, domains, counts, active, present, batteries = _support(mask, domains)
    target = np.asarray(target_encoded, dtype=np.float64)
    require(target.shape == mask.shape and q_n.shape[1] == len(mask)
            and bool(np.isfinite(target[mask]).all()), "CONTROL_SOURCE_TARGET_SHAPE_CHANGED")
    dense_n, dense_d = _dense(q_n), _dense(q_d)
    weights = hierarchical_point_weights(mask, domains, seed_count=len(seeds))[:, mask].reshape(-1)
    denominator_by_battery = np.zeros(len(mask), dtype=np.int64)
    for i in np.flatnonzero(active):
        denominator_by_battery[i] = len(seeds) * len(present) * batteries[domains[i]] * int(counts[i])
    denominators = np.tile(np.broadcast_to(denominator_by_battery[:, None], mask.shape)[mask], len(seeds))
    methods = {"N": source_risk(dense_n, target, mask, domains, seeds=seeds),
               "D": source_risk(dense_d, target, mask, domains, seeds=seeds)}
    for arm, q, dense in (("N", q_n, dense_n), ("D", q_d, dense_d)):
        residuals = NATIVE_SCALE * (target[mask][None, :] - dense[:, mask])
        offset = weighted_median_midpoint(residuals.reshape(-1), weights,
                                          integer_denominators=denominators)
        methods["C_" + arm] = {"offset_native": offset, "offset_encoded": offset / NATIVE_SCALE,
            **source_risk(_dense(q + offset / NATIVE_SCALE), target, mask, domains, seeds=seeds)}
    g_candidates = [{"lambda": value,
                     **source_risk(_dense(fuse_queries(q_n, q_d, value)), target, mask, domains, seeds=seeds)}
                    for value in GRID]
    methods["G"] = dict(select_fusion_candidate(g_candidates, horizon=False))
    identifiability = _identifiability(q_n, q_d, mask, domains)
    h_candidates = []
    if identifiability["identifiable"]:
        for near in GRID:
            for far in GRID:
                h_candidates.append({"lambda_near": near, "lambda_far": far,
                    **source_risk(_dense(fuse_queries(q_n, q_d, near, far)), target, mask, domains, seeds=seeds)})
        methods["H"] = {**select_fusion_candidate(h_candidates, horizon=True),
                        "degenerate": False, "degeneration_reason": None}
    else:
        selected_g = methods["G"]
        methods["H"] = {"lambda_near": selected_g["lambda"], "lambda_far": selected_g["lambda"],
                        "source_risk": selected_g["source_risk"],
                        "source_risk_by_seed": dict(selected_g["source_risk_by_seed"]),
                        "degenerate": True, "degeneration_reason": identifiability["degeneration_reason"]}
    return {"version": VERSION, "fit_role": role, "seeds": list(seeds),
            "objective": "mean_seed_equal_domain_equal_battery_full_native_MAE",
            "native_per_encoded": NATIVE_SCALE, "tie_tolerance_native_MAE": TIE_TOLERANCE,
            "seed_predictions_ensembled": False, "future_knots": [200, 500], "grid": list(GRID),
            "supported_batteries": int(active.sum()), "unsupported_batteries": int((~active).sum()),
            "supported_points": int(mask.sum()), "supported_domains": len(present),
            "methods": methods, "g_candidates": g_candidates, "h_candidates": h_candidates,
            "identifiability": identifiability,
            "cost": {"neural_fits": 0, "scalar_offset_fits": 2, "G_candidates": len(g_candidates),
                     "H_candidates": len(h_candidates), "parameters_shared_across_seeds": True}}


def apply_controls(q_n, q_d, selection):
    """Apply sealed source scalars to query predictions of one or both seeds."""
    require(selection.get("version") == VERSION and selection.get("fit_role") == "source_val",
            "UNRECOGNIZED_OR_NON_SOURCE_CONTROL_SELECTION")
    n, d = np.asarray(q_n, dtype=np.float64), np.asarray(q_d, dtype=np.float64)
    require(n.shape == d.shape and n.ndim in (2, 3) and n.shape[-1] == 128
            and bool(np.isfinite(n).all()) and bool(np.isfinite(d).all()), "CONTROL_APPLY_QUERY_SHAPES_CHANGED")
    methods = selection["methods"]
    g = fuse_queries(n, d, methods["G"]["lambda"])
    h = g.copy() if methods["H"]["degenerate"] else fuse_queries(
        n, d, methods["H"]["lambda_near"], methods["H"]["lambda_far"])
    return {"C_N": n + float(methods["C_N"]["offset_native"]) / NATIVE_SCALE,
            "C_D": d + float(methods["C_D"]["offset_native"]) / NATIVE_SCALE,
            "G": g, "H": h}
