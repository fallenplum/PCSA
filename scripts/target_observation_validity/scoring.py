"""NumPy-only frozen-prediction observation-support sensitivity.

This module never imports Torch, a predictor, a training runner, a checkpoint or
a Ridge fit. L is replayed and authenticated before any L0/V/U comparisons are
produced. V/U change support only, never processed target values or predictions.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np

from . import common as c
from .contracts import verify_effective_contract


CONTRACTS = ("L", "L0", "V", "U")
WINDOWS = {"full": (100, 5000), "near": (100, 200), "mid": (200, 500), "far": (500, 5000)}
METRICS = ("mae", "rmse", "mape", "bias", "mse", "level_mse", "shape_mse", "cross_term",
           "mape_positive_small_contribution", "mape_positive_large_contribution", "mape_nonpositive_contribution")
ARCHIVE_KEYS = ("queries", "prediction", "target_encoded", "target_mask", "provenance",
                "ids", "domains", "anchor", "query_cycles", "query_indices")
NN_MODELS = tuple("NEURAL_" + arm for arm in c.ARMS)
RIDGE_MODELS = tuple("RIDGE_" + arm for arm in c.RIDGES)
COMPARISONS = (("NEURAL_A", "NEURAL_N"), ("NEURAL_D", "NEURAL_N"), ("NEURAL_D", "NEURAL_A"),
               ("RIDGE_A", "RIDGE_S"), ("RIDGE_D", "RIDGE_S"), ("NEURAL_D", "RIDGE_S"),
               ("NEURAL_D", "RIDGE_A"), ("NEURAL_D", "RIDGE_D"))
COUNT_KEYS = ("registered_batteries", "population_batteries", "batteries", "unsupported_batteries",
              "points", "mape_batteries", "mape_points", "nonpositive_points", "positive_small_points")


def mean(values):
    values = [float(value) for value in values if value is not None]
    return math.fsum(values) / len(values) if values else None


def _minimum(values):
    values = [float(value) for value in values if value is not None]
    return min(values) if values else None


def dense_from_queries(queries):
    """Independent copy of the frozen integer-knot FP64 bridge interpolation."""
    queries = np.asarray(queries)
    c.require(queries.ndim == 2 and queries.shape[1] == 128 and np.isfinite(queries).all(),
              "INVALID_FROZEN_QUERY_ARRAY")
    grid = c.query_indices()
    positions = np.arange(100, 5000)
    right = np.searchsorted(grid, positions, side="left").clip(1, 127)
    left = right - 1
    weight = (positions - grid[left]).astype(np.float64) / (grid[right] - grid[left])
    result = np.zeros((len(queries), 5000), dtype=np.float64)
    result[:, 100:] = queries[:, left].astype(np.float64) * (1 - weight) + queries[:, right].astype(np.float64) * weight
    return result


def validate_archive(archive, *, exact_grid=False):
    required = ("prediction", "target_encoded", "target_mask", "ids", "domains")
    c.require(all(key in archive for key in required), "FROZEN_PREDICTION_FIELDS_REQUIRED")
    prediction, target, mask = (np.asarray(archive[key]) for key in required[:3])
    c.require(prediction.shape == target.shape == mask.shape and target.ndim == 2 and target.shape[1] == 5000,
              "FROZEN_DENSE_ARRAY_SHAPES_CHANGED")
    c.require(mask.dtype == np.bool_ and not mask[:, :100].any(), "FROZEN_FUTURE_MASK_REQUIRED")
    c.require(np.isfinite(prediction[mask]).all() and np.isfinite(target[mask]).all(), "NONFINITE_LEGACY_SUPPORTED_VALUES")
    c.require(len(archive["ids"]) == len(archive["domains"]) == len(target) and
              len(set(map(str, archive["ids"]))) == len(target), "UNIQUE_FROZEN_ARCHIVE_IDENTITIES_REQUIRED")
    if exact_grid:
        c.require(set(archive) == set(ARCHIVE_KEYS) and
                  np.array_equal(archive["query_cycles"], c.query_cycles()) and
                  np.array_equal(archive["query_indices"], c.query_indices()), "FROZEN_QUERY_GRID_OR_SCHEMA_CHANGED")
        c.require(np.array_equal(dense_from_queries(archive["queries"]), prediction), "FROZEN_INTERPOLATION_REPLAY_FAILED")
    return prediction, target, mask


def make_masks(legacy_mask, target_encoded, capacity_state):
    legacy_mask, target, state = np.asarray(legacy_mask), np.asarray(target_encoded), np.asarray(capacity_state)
    c.require(legacy_mask.dtype == np.bool_ and legacy_mask.shape == target.shape == state.shape and
              legacy_mask.ndim == 2 and legacy_mask.shape[1] == 5000, "SENSITIVITY_MASK_SHAPES_CHANGED")
    c.require(not legacy_mask[:, :100].any() and np.isfinite(target[legacy_mask]).all(), "INVALID_LEGACY_TARGET_SUPPORT")
    c.require(np.isin(state, tuple(c.STATE.values())).all(), "UNREGISTERED_OBSERVATION_STATE")
    native = .8 + .2 * target.astype(np.float64)
    return {"L": legacy_mask.copy(), "L0": legacy_mask & (native > .01),
            "V": legacy_mask & (state == c.STATE["supported"]),
            "U": legacy_mask & (state == c.STATE["uncertain"])}


def joint_population(valid_mask):
    """Call with V once: fixed members independent of models and seeds."""
    valid = np.asarray(valid_mask)
    c.require(valid.dtype == np.bool_ and valid.ndim == 2 and valid.shape[1] == 5000, "JOINT_V_MASK_REQUIRED")
    return valid[:, 100:200].any(axis=1) & valid[:, 500:5000].any(axis=1)


def source_interval_support(source_query_support):
    """Match original brackets; report geometric AND positive-weight dependency.

    At exact knots one geometric neighbor has zero weight. It remains visible
    in the left/right inventory but never contributes to active-domain support.
    Domain-set intersections require actual per-domain query support counts.
    """
    rows = list(source_query_support)
    c.require(len(rows) == 128 and [row["query_cycle"] for row in rows] == c.query_cycles().tolist(),
              "EXACT_SOURCE_QUERY_TABLE_REQUIRED")
    sets = []
    for row in rows:
        c.require(isinstance(row.get("by_domain"), dict), "QUERY_DOMAIN_SETS_REQUIRED_FOR_INTERSECTION")
        domains = frozenset(str(domain) for domain, count in row["by_domain"].items() if int(count) > 0)
        c.require(int(row["domain_count"]) == len(domains), "QUERY_DOMAIN_COUNT_SET_MISMATCH")
        sets.append(domains)
    grid = c.query_indices()
    positions = np.arange(5000)
    right = np.searchsorted(grid, positions, side="left").clip(1, 127)
    left = right - 1
    right_weight = (positions - grid[left]).astype(np.float64) / (grid[right] - grid[left])
    left_weight = 1. - right_weight
    nleft = np.asarray([len(sets[index]) for index in left], dtype=np.int64)
    nright = np.asarray([len(sets[index]) for index in right], dtype=np.int64)
    intersections = np.asarray([len(sets[a] & sets[b]) for a, b in zip(left, right)], dtype=np.int64)
    unions = np.asarray([len(sets[a] | sets[b]) for a, b in zip(left, right)], dtype=np.int64)
    active_unions = np.asarray([len((sets[a] if lw > 0 else frozenset()) |
                                  (sets[b] if rw > 0 else frozenset()))
        for a, b, lw, rw in zip(left, right, left_weight, right_weight)], dtype=np.int64)
    exact = np.isin(positions, grid)
    return dict(left_slot=left, right_slot=right, left_cycle=grid[left] + 1, right_cycle=grid[right] + 1,
        weight_left=left_weight, weight_right=right_weight, n_domains_left=nleft, n_domains_right=nright,
        n_domains_intersection=intersections, n_domains_union=unions, n_domains_active_union=active_unions,
        both_supported=(nleft > 0) & (nright > 0), left_only=(nleft > 0) & (nright == 0),
        right_only=(nleft == 0) & (nright > 0), neither_supported=(nleft == 0) & (nright == 0),
        active_none=active_unions == 0, exact_query_knot=exact)


def score_archive(archive, capacity_state, contract, *, population="all", members=None,
                  source_intervals=None, value_origin=None, metadata=None):
    """Per-battery risks; V/U percentage errors use a separate positive subset."""
    c.require(contract in CONTRACTS and population in ("all", "B_joint"), "REGISTERED_SCORE_CONTRACT_REQUIRED")
    prediction, target, legacy = validate_archive(archive)
    masks = make_masks(legacy, target, capacity_state)
    valid = masks[contract]
    chosen = np.ones(len(target), dtype=np.bool_) if members is None else np.asarray(members)
    c.require(chosen.dtype == np.bool_ and chosen.shape == (len(target),), "FIXED_POPULATION_MEMBERSHIP_REQUIRED")
    metadata = {} if metadata is None else dict(metadata)
    c.require(not {"battery_id", "domain", "window", "points", "contract", "population"}.intersection(metadata),
              "METADATA_MAY_NOT_OVERRIDE_SCORE_SUPPORT")
    extra_groups = {}
    if source_intervals is not None:
        for name in ("both_supported", "left_only", "right_only", "neither_supported", "active_none", "exact_query_knot"):
            values = np.asarray(source_intervals[name])
            c.require(values.shape == (5000,) and values.dtype == np.bool_, "SOURCE_INTERVAL_LAYER_SHAPE_CHANGED")
            extra_groups["source_" + name] = values
    rows = []
    if value_origin is not None:
        value_origin = np.asarray(value_origin)
        c.require(value_origin.shape == valid.shape and np.isin(value_origin, np.arange(7)).all(),
                  "UNREGISTERED_TARGET_VALUE_ORIGIN")
    for i, (battery, domain) in enumerate(zip(archive["ids"], archive["domains"])):
        full = valid[i] if chosen[i] else np.zeros(5000, dtype=np.bool_)
        # Identical arithmetic to the frozen bridge: masked, FP64 encoded
        # difference followed by a single .2 conversion, no target shifts.
        safe_pred = np.where(full, prediction[i], 0.).astype(np.float64)
        safe_target = np.where(full, target[i], 0.).astype(np.float64)
        error = .2 * (safe_pred - safe_target)
        truth = .8 + .2 * safe_target
        bias = float(error[full].mean()) if full.any() else None
        groups = {name: (np.arange(5000) >= start) & (np.arange(5000) < stop)
                  for name, (start, stop) in WINDOWS.items()}
        groups.update(extra_groups)
        if contract == "V" and "provenance" in archive:
            # This is the old supplied-product processing-origin flag, not a
            # new assertion that numeric equality proves an instrument origin.
            groups["legacy_processing_unknown"] = (np.asarray(archive["provenance"])[i] & 8) != 0
        if contract == "V" and value_origin is not None:
            groups["value_origin_unknown"] = value_origin[i] == 6
        for window, group in groups.items():
            selected = full & group
            count = int(selected.sum())
            row = {**metadata, "contract": contract, "population": population, "battery_id": str(battery),
                "domain": str(domain), "window": window, "in_population": bool(chosen[i]), "points": count,
                "mape_points": 0, "nonpositive_points": 0, "positive_small_points": 0,
                "target_min": None, "target_min_positive": None, **{metric: None for metric in METRICS}}
            if count:
                ee, yy = error[selected], truth[selected]
                residual = ee - bias
                level, shape, cross = bias * bias, float(np.mean(residual ** 2)), float(2 * bias * np.mean(residual))
                mse = float(np.mean(ee * ee))
                c.require(abs(mse - level - shape - cross) <= 1e-10 * max(1., abs(mse)), "SENSITIVITY_MSE_DECOMPOSITION_FAILED")
                positive = yy > 0
                percentage = np.ones(count, dtype=np.bool_) if contract in ("L", "L0") else positive
                row.update(mae=float(np.abs(ee).mean()), rmse=math.sqrt(mse), bias=float(ee.mean()),
                    mse=mse, level_mse=level, shape_mse=shape, cross_term=cross,
                    nonpositive_points=int((~positive).sum()), positive_small_points=int(((yy > 0) & (yy <= .1)).sum()),
                    target_min=float(yy.min()), target_min_positive=float(yy[positive].min()) if positive.any() else None,
                    mape_points=int(percentage.sum()))
                if percentage.any():
                    denominator = np.maximum(np.abs(yy), 1e-6) if contract == "L" else (
                        np.maximum(yy, .01) if contract == "L0" else np.where(positive, yy, 1.))
                    terms = np.abs(ee) / denominator
                    n = int(percentage.sum())
                    row.update(mape=float(100 * terms[percentage].mean()),
                        mape_positive_small_contribution=float(100 * terms[percentage & positive & (yy <= .1)].sum() / n),
                        mape_positive_large_contribution=float(100 * terms[percentage & (yy > .1)].sum() / n),
                        mape_nonpositive_contribution=float(100 * terms[percentage & ~positive].sum() / n))
            rows.append(row)
    return rows


def _domain_risk(rows):
    population = [row for row in rows if row["in_population"]]
    supported = [row for row in population if row["points"]]
    percentage = [row for row in supported if row["mape"] is not None]
    result = dict(registered_batteries=len(rows), population_batteries=len(population), batteries=len(supported),
        unsupported_batteries=len(population) - len(supported), points=sum(row["points"] for row in supported),
        mape_batteries=len(percentage), mape_points=sum(row["mape_points"] for row in supported),
        nonpositive_points=sum(row["nonpositive_points"] for row in supported),
        positive_small_points=sum(row["positive_small_points"] for row in supported),
        target_min=_minimum(row["target_min"] for row in supported),
        target_min_positive=_minimum(row["target_min_positive"] for row in supported))
    for metric in METRICS:
        result[metric] = mean(row[metric] for row in (percentage if metric.startswith("mape") else supported))
    return result


def aggregate_rows(rows):
    """Return domain and task/seed tables, never flatten queries or seed counts."""
    keys = ("phase", "contract", "population", "task", "model", "seed", "window")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    domain_rows, unit_rows = [], []
    for key, group in groups.items():
        meta = dict(zip(keys, key))
        domains = []
        for domain in sorted({row["domain"] for row in group}):
            risk = _domain_risk([row for row in group if row["domain"] == domain])
            domain_rows.append({**meta, "domain": domain, **risk})
            domains.append(risk)
        supported = [risk for risk in domains if risk["batteries"]]
        percentage = [risk for risk in domains if risk["mape_batteries"]]
        unit_rows.append({**meta, **{name: sum(risk[name] for risk in domains) for name in COUNT_KEYS},
            "supported_domains": len(supported), "mape_domains": len(percentage),
            "target_min": _minimum(risk["target_min"] for risk in supported),
            "target_min_positive": _minimum(risk["target_min_positive"] for risk in supported),
            **{metric: mean(risk[metric] for risk in (percentage if metric.startswith("mape") else supported))
               for metric in METRICS}})
    return domain_rows, unit_rows


def overall_rows(unit_rows):
    """Task/domain mean within each seed, then equal-seed mean; counts once."""
    groups = defaultdict(list)
    for row in unit_rows:
        groups[tuple(row[key] for key in ("phase", "contract", "population", "model", "window", "seed"))].append(row)
    by_seed = []
    for key, group in groups.items():
        meta = dict(zip(("phase", "contract", "population", "model", "window", "seed"), key))
        supported = [row for row in group if row["batteries"]]
        percentage = [row for row in group if row["mape_batteries"]]
        by_seed.append({**meta, "scope": "one_seed", "supported_contexts": len(supported),
            "mape_contexts": len(percentage), **{name: sum(row[name] for row in group) for name in COUNT_KEYS},
            "target_min": _minimum(row["target_min"] for row in supported),
            "target_min_positive": _minimum(row["target_min_positive"] for row in supported),
            **{metric: mean(row[metric] for row in (percentage if metric.startswith("mape") else supported))
               for metric in METRICS}})
    final, seed_groups = [], defaultdict(list)
    for row in by_seed:
        seed_groups[tuple(row[key] for key in ("phase", "contract", "population", "model", "window"))].append(row)
    for key, group in seed_groups.items():
        expected = set(c.SEEDS) if key[3] in NN_MODELS else {None}
        c.require({row["seed"] for row in group} == expected and len(group) == len(expected), "COMPLETE_FROZEN_SEEDS_REQUIRED")
        c.require(all(len({row[name] for row in group}) == 1 for name in (*COUNT_KEYS, "supported_contexts", "mape_contexts")),
                  "FROZEN_SEED_SUPPORT_CHANGED")
        final.append({**dict(zip(("phase", "contract", "population", "model", "window"), key)),
            "scope": "equal_seed_mean", "seed": "mean", "seed_count": len(group),
            **{name: group[0][name] for name in (*COUNT_KEYS, "supported_contexts", "mape_contexts")},
            "target_min": _minimum(row["target_min"] for row in group),
            "target_min_positive": _minimum(row["target_min_positive"] for row in group),
            **{metric: mean(row[metric] for row in group) for metric in METRICS}})
    return by_seed + final


def seed_mean_pairs(rows):
    keys = ("phase", "contract", "population", "task", "domain", "window", "battery_id", "model")
    grouped = defaultdict(list)
    for row in rows:
        if row["in_population"] and row["window"] in WINDOWS:
            grouped[tuple(row[key] for key in keys)].append(row)
    averaged = {}
    for key, group in grouped.items():
        expected = set(c.SEEDS) if key[-1] in NN_MODELS else {None}
        c.require({row["seed"] for row in group} == expected and len(group) == len(expected), "PAIRED_RISKS_NEED_ALL_MODEL_SEEDS")
        c.require(len({row["points"] for row in group}) == 1, "PAIRED_SEED_POINT_SUPPORT_CHANGED")
        averaged[key] = {"points": group[0]["points"], **{metric: mean(row[metric] for row in group) for metric in ("mae", "rmse", "mape")}}
    paired = []
    for key, old in averaged.items():
        for candidate, reference in COMPARISONS:
            if key[-1] != reference:
                continue
            other = (*key[:-1], candidate)
            c.require(other in averaged, "MATCHED_PAIR_MODEL_MISSING")
            new = averaged[other]
            c.require(old["points"] == new["points"], "MATCHED_PAIR_SUPPORT_CHANGED")
            if not old["points"]:
                continue
            paired.append({**dict(zip(keys[:-1], key[:-1])), "candidate": candidate, "reference": reference,
                "points": old["points"], **{metric + "_candidate": new[metric] for metric in ("mae", "rmse", "mape")},
                **{metric + "_reference": old[metric] for metric in ("mae", "rmse", "mape")},
                **{metric + "_delta": new[metric] - old[metric] if new[metric] is not None and old[metric] is not None else None
                   for metric in ("mae", "rmse", "mape")}})
    return paired


def paired_summaries(paired):
    keys = ("phase", "contract", "population", "task", "domain", "window", "candidate", "reference")
    grouped = defaultdict(list)
    for row in paired:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for key, group in grouped.items():
        row = {**dict(zip(keys, key)), "paired_batteries": len(group), "points": sum(value["points"] for value in group)}
        for metric in ("mae", "rmse", "mape"):
            values = [value[metric + "_delta"] for value in group if value[metric + "_delta"] is not None]
            row.update({metric + "_pairs": len(values), metric + "_improved": sum(value < 0 for value in values),
                metric + "_worsened": sum(value > 0 for value in values), metric + "_ties": sum(value == 0 for value in values),
                metric + "_improvement_fraction": mean(value < 0 for value in values),
                metric + "_delta": mean(values)})
        result.append(row)
    return result


def bootstrap_pairs(paired, *, resamples=2000, seed=3407):
    """Domain-stratified paired unique-battery bootstrap for V inner risks.

    All seeds are already averaged WITHIN each battery. Identical ID sets share
    bootstrap draws across models and near/far windows, including B_joint.
    This conditions on exposed development domains and retained weights.
    """
    c.require(resamples == 2000 and seed == 3407, "FIXED_BOOTSTRAP_REGISTRATION_REQUIRED")
    groups = defaultdict(list)
    for row in paired:
        if row["phase"] == "inner" and row["contract"] == "V" and row["mae_delta"] is not None:
            groups[tuple(row[key] for key in ("phase", "contract", "population", "window", "candidate", "reference"))].append(row)
    rng, draws, result = np.random.default_rng(seed), {}, []
    for key in sorted(groups):
        group = groups[key]
        distributions, domains, count = [], [], 0
        for domain in sorted({row["domain"] for row in group}):
            values = sorted((row for row in group if row["domain"] == domain), key=lambda row: row["battery_id"])
            ids = tuple(row["battery_id"] for row in values)
            c.require(len(set(ids)) == len(ids), "BOOTSTRAP_REQUIRES_UNIQUE_INNER_BATTERY_CLUSTERS")
            c.require(len({row["task"] for row in values}) == 1, "INNER_DOMAIN_MUST_HAVE_ONE_REGISTERED_CONTEXT")
            draw_key = domain, ids
            if draw_key not in draws:
                draws[draw_key] = rng.integers(0, len(values), size=(resamples, len(values)))
            deltas = np.asarray([row["mae_delta"] for row in values], dtype=np.float64)
            distributions.append(deltas[draws[draw_key]].mean(axis=1))
            domains.append(domain)
            count += len(values)
        sampled = np.mean(np.stack(distributions), axis=0)
        risk = mean(mean(row["mae_delta"] for row in group if row["domain"] == domain) for domain in domains)
        low, high = np.quantile(sampled, [.025, .975])
        result.append({**dict(zip(("phase", "contract", "population", "window", "candidate", "reference"), key)),
            "metric": "native_MAE_candidate_minus_reference", "mean_delta": risk,
            "conditional_percentile_95_low": float(low), "conditional_percentile_95_high": float(high),
            "domains": domains, "paired_unique_batteries": count, "resamples": resamples, "seed": seed,
            "unit": "within_domain_unique_battery_all_models_seeds_queries_together",
            "development_selection_corrected": False, "arbitrary_new_domain_guarantee": False})
    return result


def _authenticated(root, item):
    relative = item["path"]
    c.require(isinstance(relative, str) and relative and ":" not in relative and
              not Path(relative).is_absolute() and ".." not in Path(relative).parts, "SAFE_RELATIVE_ARTIFACT_REQUIRED")
    path = (Path(root) / relative).resolve()
    c.require(path.is_relative_to(Path(root).resolve()) and c.sha(path) == item["sha256"], "FROZEN_ARTIFACT_BYTES_CHANGED")
    return path


def _csv(path, rows):
    c.require(bool(rows), "NONEMPTY_PUBLIC_SENSITIVITY_TABLE_REQUIRED")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    c.require("battery_id" not in keys, "PRIVATE_BATTERY_ROWS_CANNOT_ENTER_PUBLIC_TABLE")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def _load_census(census_index_path=None):
    rules = c.verify_rule_lock()
    index_path = c.PRIVATE / "CENSUS_INDEX.json" if census_index_path is None else Path(census_index_path)
    if not index_path.is_absolute():
        index_path = c.PRIVATE / index_path
    index_path = index_path.resolve()
    c.require(index_path.is_relative_to(c.PRIVATE.resolve()), "EFFECTIVE_CENSUS_MUST_REMAIN_PRIVATE")
    index = c.read(index_path)
    c.require(index.get("status") == "COMPLETE", "COMPLETE_CENSUS_UNDER_FROZEN_RULES_REQUIRED")
    effective = verify_effective_contract(index)
    rule_sha = effective["rules_sha256"]
    old = c.read(c.OLD_PRIVATE / "P0_DATA_MANIFEST.json")
    c.require(set(index["cells"]) == set(old["cells"]), "REGISTERED_BATTERY_CENSUS_COVERAGE_CHANGED")
    states, origins = {}, {}
    for battery, record in index["cells"].items():
        path = _authenticated(c.PRIVATE, record["capacity_npz"])
        arrays = c.load_npz(path, ("capacity_state", "target_value_origin"))
        c.require(arrays["capacity_state"].shape == arrays["target_value_origin"].shape == (5000,) and
                  np.isin(arrays["capacity_state"], tuple(c.STATE.values())).all() and
                  np.isin(arrays["target_value_origin"], np.arange(7)).all(), "CENSUS_SUPPORT_OR_ORIGIN_CODES_CHANGED")
        states[str(battery)], origins[str(battery)] = arrays["capacity_state"], arrays["target_value_origin"]
    return rules, rule_sha, index_path, states, origins


def _old_specs():
    old_public = c.OLD_ROOT / "results/causal_delta_bridge_20261028"
    decision = c.read(old_public / "P1_DECISION_p1b.json")
    barrier_path = old_public / "P1B_SOURCE_COMPLETE.json"
    c.require(decision["status"] == "P1B_DELTA_NO_GO_STOP" and c.sha(barrier_path) == decision["source_barrier_sha256"],
              "ORIGINAL_NO_GO_AND_SOURCE_BARRIER_MUST_BE_PRESERVED")
    barrier = c.read(barrier_path)
    expected = {(task, arm, seed) for task in c.TASKS for arm in c.ARMS for seed in c.SEEDS}
    c.require(len(barrier["units"]) == 36 and {(u["task"], u["arm"], u["seed"]) for u in barrier["units"]} == expected,
              "ALL_THIRTY_SIX_FROZEN_SOURCE_SELECTIONS_REQUIRED")
    specs = []
    for unit in barrier["units"]:
        source_path = _authenticated(c.OLD_PRIVATE, {"path": unit["receipt_path"], "sha256": unit["receipt_sha256"]})
        _authenticated(c.OLD_PRIVATE, {"path": unit["external_receipt_path"], "sha256": unit["external_receipt_sha256"]})
        selected_path = _authenticated(c.OLD_PRIVATE, {"path": unit["selected_path"], "sha256": unit["selected_sha256"]})
        source = c.read(source_path)
        c.require(source["status"] == "COMPLETE" and source["unit_id"] == unit["unit_id"] and
                  source["selected_checkpoint_sha256"] == unit["selected_sha256"], "FROZEN_SOURCE_SELECTION_IDENTITY_CHANGED")
        inner_path = c.OLD_PRIVATE / "inner" / unit["unit_id"] / "receipt.json"
        inner = c.read(inner_path)
        c.require(inner["status"] == "COMPLETE" and inner["unit_id"] == unit["unit_id"] and
                  inner["selected_checkpoint_sha256"] == c.sha(selected_path) and
                  inner["source_receipt_sha256"] == unit["receipt_sha256"], "FROZEN_INNER_SELECTION_IDENTITY_CHANGED")
        for phase, directory, recorded, filename, summary in (
            ("inner", inner_path.parent, inner, "predictions.npz", inner["summary"]),
            ("source_validation", source_path.parent, source, "source_val.npz", source["source_validation"]),
        ):
            c.require(filename in recorded["private_artifact_sha256"], "FROZEN_SELECTED_PREDICTION_NOT_RECEIPT_BOUND")
            digest = recorded["private_artifact_sha256"][filename]
            path = directory / filename
            c.require(c.sha(path) == digest, "FROZEN_PREDICTION_BYTES_CHANGED")
            specs.append({"phase": phase, "task": unit["task"], "model": "NEURAL_" + unit["arm"],
                "seed": unit["seed"], "path": path, "sha256": digest, "expected_summary": summary})
    for task in c.TASKS:
        for variant in c.RIDGES:
            source_path = c.OLD_PRIVATE / "ridges" / task / variant / "receipt.json"
            inner_path = source_path.with_name("inner_receipt.json")
            source, inner = c.read(source_path), c.read(inner_path)
            c.require(source["status"] == inner["status"] == "COMPLETE" and
                      source["task"] == inner["task"] == task and source["variant"] == inner["variant"] == variant and
                      inner["source_receipt_sha256"] == c.sha(source_path) and
                      source["selected_alpha"] == inner["selected_alpha"], "RETAINED_RIDGE_SELECTION_IDENTITY_CHANGED")
            for phase, filename, recorded, summary in (
                ("inner", "inner.npz", inner, inner["summary"]),
                ("source_validation", "source_val.npz", source, source["source_validation"]),
            ):
                digest = recorded["private_artifact_sha256"][filename]
                path = source_path.parent / filename
                c.require(c.sha(path) == digest, "RETAINED_RIDGE_PREDICTION_BYTES_CHANGED")
                if phase == "inner":
                    c.require((c.OLD_PRIVATE / inner["predictions_path"]).resolve() == path.resolve() and
                              inner["predictions_sha256"] == digest, "RIDGE_INNER_PREDICTION_POINTER_CHANGED")
                specs.append({"phase": phase, "task": task, "model": "RIDGE_" + variant,
                    "seed": None, "path": path, "sha256": digest, "expected_summary": summary})
    c.require(len(specs) == 96, "EXACT_48_INNER_AND_48_SOURCE_VALIDATION_ARCHIVES_REQUIRED")
    return decision, specs


def _load_archive(spec):
    c.require(c.sha(spec["path"]) == spec["sha256"], "FROZEN_PREDICTION_CHANGED_DURING_DIAGNOSIS")
    archive = c.load_npz(spec["path"], ARCHIVE_KEYS)
    validate_archive(archive, exact_grid=True)
    domain = spec["task"].split("__inner_", 1)[1]
    if spec["phase"] == "inner":
        c.require(set(map(str, archive["domains"])) == {domain}, "ONLY_REGISTERED_INNER_DOMAIN_MAY_BE_SCORED")
    else:
        excluded = set(spec["task"].replace("outer_", "", 1).split("__inner_"))
        c.require(not excluded.intersection(set(map(str, archive["domains"]))), "INNER_OR_OUTER_IN_SOURCE_VALIDATION_ARCHIVE")
    return archive


def _census_for(archive, states, origins):
    c.require(all(str(battery) in states for battery in archive["ids"]), "PREDICTION_BATTERY_NOT_IN_REGISTERED_CENSUS")
    return (np.stack([states[str(battery)] for battery in archive["ids"]]),
            np.stack([origins[str(battery)] for battery in archive["ids"]]))


def _compare_L(unit, expected):
    differences = []
    for window in WINDOWS:
        observed = next(row for row in unit if row["window"] == window)
        old = expected[window]
        for key, oldkey in (("batteries", "batteries"), ("points", "points"),
                            ("unsupported_batteries", "unsupported_batteries"), ("supported_domains", "domains")):
            c.require(observed[key] == old[oldkey], "ORIGINAL_L_SCORE_SUPPORT_DOES_NOT_REPLAY")
        for metric in ("mape", "mae", "rmse", "bias", "mse", "level_mse", "shape_mse", "cross_term"):
            if metric not in old:
                continue
            a, b = observed[metric], old[metric]
            if a is None or b is None:
                c.require(a is b, "ORIGINAL_L_NA_DOES_NOT_REPLAY")
            else:
                c.require(math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-11), "ORIGINAL_L_METRIC_DOES_NOT_REPLAY")
                differences.append(abs(float(a) - float(b)))
    return differences


def _source_tables(task, states):
    manifest = c.task_manifest(task)
    item = manifest["files"]["train"]
    path = _authenticated(c.OLD_PRIVATE, item)
    train = c.load_npz(path, ("ids", "domains", "target_mask"))
    capacity = np.stack([states[str(battery)] for battery in train["ids"]])
    query_mask = train["target_mask"][:, c.query_indices()]
    revised = query_mask & (capacity[:, c.query_indices()] == c.STATE["supported"])
    tables = {}
    for name, mask in (("old_actual_training", query_mask), ("V_potential_supervision", revised)):
        rows = []
        for j, cycle in enumerate(c.query_cycles()):
            domains = {str(domain): int(mask[train["domains"] == domain, j].sum())
                       for domain in sorted(set(map(str, train["domains"])))}
            rows.append({"query_cycle": int(cycle), "battery_count": int(mask[:, j].sum()),
                         "domain_count": sum(value > 0 for value in domains.values()), "by_domain": domains})
        tables[name] = rows
    for old, fresh in zip(manifest["source_query_support"], tables["old_actual_training"]):
        c.require(int(old["battery_count"]) == fresh["battery_count"] and
                  {str(k): int(v) for k, v in old["by_domain"].items()} == fresh["by_domain"],
                  "ORIGINAL_SOURCE_QUERY_SUPPORT_DOES_NOT_REPLAY")
    return tables


def _interval_rows(task, version, info):
    groups = defaultdict(list)
    for position in range(100, 5000):
        groups[(int(info["left_slot"][position]), int(info["right_slot"][position]),
                bool(info["exact_query_knot"][position]))].append(position)
    result = []
    for (left, right, knot), positions in groups.items():
        sample = positions[0]
        result.append({"task": task, "support_version": version,
            "start_cycle_inclusive": positions[0] + 1, "stop_cycle_inclusive": positions[-1] + 1,
            "dense_positions": len(positions), "left_query_cycle": int(info["left_cycle"][sample]),
            "right_query_cycle": int(info["right_cycle"][sample]), "exact_query_knot": knot,
            "n_domains_left": int(info["n_domains_left"][sample]), "n_domains_right": int(info["n_domains_right"][sample]),
            "n_domains_intersection": int(info["n_domains_intersection"][sample]),
            "n_domains_union": int(info["n_domains_union"][sample]),
            "n_domains_active_union": int(info["n_domains_active_union"][sample]),
            "left_weight_min": float(info["weight_left"][positions].min()),
            "left_weight_max": float(info["weight_left"][positions].max()),
            "right_weight_min": float(info["weight_right"][positions].min()),
            "right_weight_max": float(info["weight_right"][positions].max()),
            "both_supported": bool(info["both_supported"][sample]),
            "one_endpoint_supported": bool(info["left_only"][sample] or info["right_only"][sample]),
            "neither_supported": bool(info["neither_supported"][sample])})
    return result


def horizon_conflicts(paired):
    grouped = defaultdict(dict)
    for row in paired:
        if row["phase"] == "inner" and row["contract"] == "V" and row["population"] == "B_joint" and row["window"] in ("near", "far"):
            key = tuple(row[key] for key in ("task", "domain", "battery_id", "candidate", "reference"))
            grouped[key][row["window"]] = row["mae_delta"]
    groups = defaultdict(list)
    for key, values in grouped.items():
        c.require(set(values) == {"near", "far"} and all(value is not None for value in values.values()),
                  "JOINT_NEAR_FAR_PAIRED_SUPPORT_MUST_MATCH")
        groups[(key[0], key[1], key[3], key[4])].append(values)
    result = []
    for key, group in groups.items():
        result.append({**dict(zip(("task", "domain", "candidate", "reference"), key)), "contract": "V", "population": "B_joint",
            "paired_batteries": len(group), "both_improve": sum(v["near"] < 0 and v["far"] < 0 for v in group),
            "near_worse_far_improve": sum(v["near"] > 0 and v["far"] < 0 for v in group),
            "near_improve_far_worse": sum(v["near"] < 0 and v["far"] > 0 for v in group),
            "both_worse": sum(v["near"] > 0 and v["far"] > 0 for v in group),
            "at_least_one_tie": sum(v["near"] == 0 or v["far"] == 0 for v in group),
            "mean_near_MAE_delta": mean(v["near"] for v in group), "mean_far_MAE_delta": mean(v["far"] for v in group)})
    return result


def _cohort_hash(archive):
    return c.array_sha({key: archive[key] for key in
        ("ids", "domains", "anchor", "target_encoded", "target_mask", "provenance")})


def _check_overall_replay(overall, decision):
    differences = []
    for row in overall:
        if row["phase"] != "inner" or row["contract"] != "L" or row["population"] != "all" or row["scope"] != "equal_seed_mean":
            continue
        arm = row["model"].split("_", 1)[1]
        old = (decision["overall"][arm] if row["model"] in NN_MODELS else decision["ridge"]["variants"][arm])[row["window"]]
        for metric in ("mape", "mae", "rmse"):
            c.require(math.isclose(row[metric], old[metric], rel_tol=1e-9, abs_tol=1e-11),
                      "ORIGINAL_L_FOUR_DOMAIN_OVERALL_DOES_NOT_REPLAY")
            differences.append(abs(row[metric] - old[metric]))
        for key in ("batteries", "points", "unsupported_batteries"):
            c.require(row[key] == old[key], "ORIGINAL_L_OVERALL_SUPPORT_CHANGED")
    return differences


def _coverage(archive, state, meta):
    """One model-independent inventory per phase/task, without identifiers."""
    masks = make_masks(archive["target_mask"], archive["target_encoded"], state)
    members = joint_population(masks["V"])
    coverage, joint = [], []
    domains = np.asarray(archive["domains"])
    for domain in sorted(set(map(str, domains))):
        selection = domains == domain
        native = .8 + .2 * archive["target_encoded"][selection].astype(np.float64)
        legacy = archive["target_mask"][selection]
        selected_state = state[selection]
        for window, (start, stop) in WINDOWS.items():
            region = np.zeros(5000, dtype=np.bool_)
            region[start:stop] = True
            recorded = legacy & region
            row = {**meta, "domain": domain, "window": window, "registered_batteries": int(selection.sum()),
                   "legacy_points": int(recorded.sum()), "legacy_target_min": _minimum(native[recorded])}
            for contract, mask in masks.items():
                active = mask[selection] & region
                row[contract + "_points"] = int(active.sum())
                row[contract + "_batteries"] = int(active.any(axis=1).sum())
            for name, code in c.STATE.items():
                row[name + "_legacy_points"] = int((recorded & (selected_state == code)).sum())
            coverage.append(row)
            active = masks["V"][selection] & region & members[selection, None]
            joint.append({**meta, "domain": domain, "window": window,
                "registered_batteries": int(selection.sum()), "B_joint_batteries": int(members[selection].sum()),
                "supported_B_joint_batteries": int(active.any(axis=1).sum()), "V_points": int(active.sum())})
    return coverage, joint, members


def _markdown(summary):
    lines = ["# 冻结预测的容量观测支持敏感性", "",
        "本报告仅重算既有选中预测，不训练、不更新权重、不重新选择 checkpoint 或 Ridge alpha。旧 P1b NO-GO 保留。", "",
        "主诊断为真实 SOH 单位 MAE；RMSE 同时报告。L 保持旧桥接评分，L0 只复用旧 N36 点公式，不能称为旧流水线复现。V 为容量有支持且旧 mask 有标签；U 为容量不确定子支持。处理值原样保留，来源 unknown 不会将 supported 改成 uncertain。", "",
        "V/U 的 MAPE 只在严格正标签子支持计算，无新 epsilon；表中同时保留 MAE 支持与 MAPE 支持。正标签 ≤0.1 的贡献仅分解，不删点。", "",
        "以下为四个已暴露 inner 域等权、每电池先算风险、三种子等权的总体值；Ridge 未重复计作三种子。", "",
        "|支持|模型|MAE|RMSE|MAPE（%）|MAE电池|MAE点|MAPE点|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    number = lambda value: "NA" if value is None else f"{value:.9g}"
    for row in summary["overall"]:
        if row["phase"] == "inner" and row["population"] == "all" and row["scope"] == "equal_seed_mean" and row["window"] == "full":
            lines.append(f"|{row['contract']}|{row['model']}|{number(row['mae'])}|{number(row['rmse'])}|{number(row['mape'])}|{row['batteries']}|{row['points']}|{row['mape_points']}|")
    lines += ["", "B_joint 仅用 V 事先固定同时具有近端（记录101–200）及远端（记录501–5000）支持的同一批电池。BJOINT_SUPPORT 和 HORIZON_CONFLICT 保留域、支持数与近远冲突。完整队列和共同队列不可混为同一个估计量。", "",
        "水平项使用每块电池该支持下全未来平均有符号误差；窗口残余仍减同一全程水平，并保留交叉项，因此 level+shape+cross=MSE。各窗口 bias 另行保留。", "",
        "source-validation 的48个既有选中预测同样计算 L/L0/V/U，并按任务、模型、种子、源域保留；这些结果用于解释原选模支持变化，不用于重选。source 的跨任务汇总不是独立域泛化排名。", "",
        "source 区间表同时给出左右 query 的源域支持数、交集、并集及正插值权重的 active union。精确节点的零权重邻居保留在几何支持表中，不冒充实际预测依赖。V potential supervision 仅描述未来重训可能使用的支持，既有模型实际监督仍是 old actual training。", "",
        "配对区间是2000次、seed3407、各域内独立电池重采样，同一电池全部种子先平均风险后配对。区间条件于已暴露域与已选权重，未经开发选择校正，也不保证新域泛化。B_joint 近远使用相同抽样；完整队列近远 ID 集合不同，区间仅解释各窗口效应，不作为近远联合区间。", "",
        "不得从本次支持敏感性直接断言 RAW 或差分机制成立；不得据此追认旧选模为 V 最优、修改旧 GO 门槛或启动新训练。", "",
        f"旧 L 复放：{summary['legacy_replay']['archives']}个归档均通过；最大绝对标量差 {summary['legacy_replay']['maximum_absolute_metric_difference']:.3g}。",
        "所有逐电池表、标签和预测仅保留私有目录；公开文件只含聚合值与匿名支持计数。", ""]
    return "\n".join(lines)


def run_scoring(census_index_path=None):
    """Only invoke after the COMPLETE census under the frozen rules exists."""
    rules, rule_sha, census_path, states, origins = _load_census(census_index_path)
    effective_census_path = census_path.relative_to(c.PRIVATE.resolve()).as_posix()
    index = c.read(census_path)
    effective = verify_effective_contract(index)
    c.require(effective["rules_sha256"] == rule_sha, "EFFECTIVE_RULES_CHANGED_DURING_CENSUS_LOAD")
    implementation_correction_sha256 = effective["implementation_correction_sha256"]
    completion_path = c.PUBLIC / "SCORING_COMPLETION.json"
    if completion_path.exists():
        result = c.read(completion_path)
        c.require(result.get("status") == "COMPLETE" and result["rules_sha256"] == rule_sha and
                  result["census_index_sha256"] == c.sha(census_path) and
                  result.get("effective_census_path") == effective_census_path and
                  result.get("implementation_correction_sha256") == implementation_correction_sha256,
                  "COMPLETED_SCORING_IDENTITY_CHANGED")
        for relative, digest in result["public_sha256"].items():
            c.require(c.sha(c.ROOT / relative) == digest, "COMPLETED_SCORING_OUTPUT_CHANGED")
        return result
    c.PRIVATE.mkdir(parents=True, exist_ok=True)
    claim = c.PRIVATE / "SCORING_CLAIM.json"
    with claim.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"rules_sha256": rule_sha, "census_index_sha256": c.sha(census_path),
                   "effective_census_path": effective_census_path,
                   "implementation_correction_sha256": implementation_correction_sha256,
                   "started_unix": time.time()}, stream)
        stream.write("\n")
    started = time.perf_counter()
    try:
        decision, specs = _old_specs()
        rows, cohort_hashes, differences = [], {}, []
        # Mandatory complete first pass: not one new-support risk is calculated
        # until every original L unit AND the p1b overall replay succeeds.
        for spec in specs:
            archive = _load_archive(spec)
            capacity, _ = _census_for(archive, states, origins)
            key = spec["phase"], spec["task"]
            signature = _cohort_hash(archive)
            c.require(cohort_hashes.setdefault(key, signature) == signature, "FROZEN_MODEL_COHORT_OR_TARGET_CHANGED")
            metadata = {key: spec[key] for key in ("phase", "task", "model", "seed")}
            scored = score_archive(archive, capacity, "L", metadata=metadata)
            _, units = aggregate_rows(scored)
            differences.extend(_compare_L(units, spec["expected_summary"]))
            rows.extend(scored)
        _, units = aggregate_rows(rows)
        differences.extend(_check_overall_replay(overall_rows(units), decision))
        legacy_replay = {"status": "PASS", "archives": len(specs), "scalar_comparisons": len(differences),
            "maximum_absolute_metric_difference": max(differences, default=0.),
            "relative_tolerance": 1e-9, "absolute_tolerance": 1e-11,
            "scope": "all_original_unit_summaries_and_p1b_inner_overall"}
        c.write(c.PRIVATE / "LEGACY_REPLAY_PASS.json", legacy_replay, exclusive=True)
        tables = {task: _source_tables(task, states) for task in c.TASKS}
        intervals = {task: source_interval_support(table["old_actual_training"]) for task, table in tables.items()}
        interval_rows = [row for task, table in tables.items() for version, query_table in table.items()
                         for row in _interval_rows(task, version, source_interval_support(query_table))]
        coverage, joint_rows, members_by_cohort = [], [], {}
        for spec in specs:
            archive = _load_archive(spec)
            capacity, origin = _census_for(archive, states, origins)
            key = spec["phase"], spec["task"]
            c.require(cohort_hashes[key] == _cohort_hash(archive), "FROZEN_COHORT_CHANGED_BETWEEN_PASSES")
            inventory, joint, members = _coverage(archive, capacity, {"phase": key[0], "task": key[1]})
            if key not in members_by_cohort:
                members_by_cohort[key] = members.copy()
                coverage.extend(inventory)
                joint_rows.extend(joint)
            else:
                c.require(np.array_equal(members_by_cohort[key], members), "MODEL_DEPENDENT_B_JOINT_IS_FORBIDDEN")
            metadata = {key: spec[key] for key in ("phase", "task", "model", "seed")}
            for contract in ("L0", "V", "U"):
                rows.extend(score_archive(archive, capacity, contract, metadata=metadata,
                    source_intervals=intervals[spec["task"]] if contract == "V" else None,
                    value_origin=origin if contract == "V" else None))
            rows.extend(score_archive(archive, capacity, "V", population="B_joint", members=members,
                metadata=metadata, value_origin=origin))
        domain_rows, units = aggregate_rows(rows)
        overall = overall_rows(units)
        paired = seed_mean_pairs(rows)
        comparisons, bootstrap, conflicts = paired_summaries(paired), bootstrap_pairs(paired), horizon_conflicts(paired)
        private_risks, private_pairs = c.PRIVATE / "SCORING_BATTERY_RISKS.jsonl", c.PRIVATE / "SCORING_PAIRED_BATTERY_RISKS.jsonl"
        _jsonl(private_risks, rows)
        _jsonl(private_pairs, paired)
        preflight_path = c.PRIVATE / "LEGACY_L_PREFLIGHT.json"
        preflight_opens = 0
        if preflight_path.exists():
            preflight = c.read(preflight_path)
            c.require(preflight["status"] == "PASS" and preflight["scope"] == "L_only_no_L0_V_U_scores" and
                      preflight["archives"] == 96, "PRIOR_L_PREFLIGHT_RECEIPT_INVALID")
            preflight_opens = preflight["archives"]
        prior_path = c.PRIVATE / "PRIOR_SCORING_VERSION_ACCOUNTING.json"
        prior_opens = 0
        if prior_path.exists():
            prior = c.read(prior_path)
            prior_opens = prior["prior_scoring_archive_opens"]
            c.require(type(prior_opens) is int and prior_opens >= 0, "PRIOR_SCORING_VERSION_ACCOUNTING_INVALID")
        counters = {"new_neural_fits": 0, "optimizer_updates": 0, "model_forwards": 0,
                    "weights_decoded": 0, "Ridge_refits": 0, "alpha_reselections": 0,
                    "archives": len(specs), "archive_opens": 2 * len(specs),
                    "additional_L_preflight_archive_opens": preflight_opens,
                    "prior_scoring_archive_opens": prior_opens,
                    "total_recorded_archive_opens": 2 * len(specs) + preflight_opens + prior_opens,
                    "census_batteries": len(states)}
        summary = {"status": "COMPLETE", "rules_sha256": rule_sha, "baseline_commit": c.BASE,
            "implementation_correction_sha256": implementation_correction_sha256,
            "effective_census_path": effective_census_path,
            "overall": overall, "paired": comparisons, "bootstrap": bootstrap,
            "coverage": coverage, "B_joint_support": joint_rows, "horizon_conflicts": conflicts,
            "source_query_support": tables, "legacy_replay": legacy_replay, "counters": counters,
            "source_validation_note": "48 selected archives rescored only; no checkpoint/alpha reselection; task/source-domain breakdown retained",
            "aggregation": "per_battery_risk_then_equal_domain_per_task_then_equal_inner_task_then_equal_seed; Ridge_unseeded",
            "limitations": ["exposed_development_domains", "frozen_selected_weights_not_V_reselected_optimum",
                "L0_old_point_formula_on_current_bridge_not_old_pipeline_reproduction",
                "V_U_MAPE_strictly_positive_subsupport_no_new_epsilon",
                "origin_unknown_kept_when_capacity_supported", "old_P1b_NO_GO_unchanged",
                "bootstrap_conditional_not_selection_corrected_not_new_domain_guarantee"]}
        outputs = []
        for name, table in (("FROZEN_SUPPORT_BY_DOMAIN.csv", domain_rows), ("FROZEN_SUPPORT_BY_TASK_SEED.csv", units),
            ("FROZEN_SUPPORT_OVERALL.csv", overall), ("FROZEN_SUPPORT_PAIRED.csv", comparisons),
            ("FROZEN_SUPPORT_HORIZON_CONFLICT.csv", conflicts), ("SOURCE_INTERVAL_SUPPORT.csv", interval_rows),
            ("FROZEN_SUPPORT_COVERAGE.csv", coverage), ("BJOINT_SUPPORT.csv", joint_rows)):
            path = c.PUBLIC / name
            _csv(path, table)
            outputs.append(path)
        summary_path = c.PUBLIC / "FROZEN_SUPPORT_SENSITIVITY.json"
        bootstrap_path = c.PUBLIC / "FROZEN_SUPPORT_BOOTSTRAP.json"
        report_path = c.REPORT / "FROZEN_SUPPORT_SENSITIVITY.md"
        c.write(summary_path, summary)
        c.write(bootstrap_path, {"status": "COMPLETE", "rules_sha256": rule_sha, "intervals": bootstrap})
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(_markdown(summary))
        outputs.extend((summary_path, bootstrap_path, report_path))
        completion = {"status": "COMPLETE", "rules_sha256": rule_sha, "census_index_sha256": c.sha(census_path),
            "implementation_correction_sha256": implementation_correction_sha256,
            "effective_census_path": effective_census_path,
            **counters, "duration_seconds": time.perf_counter() - started, "legacy_replay": legacy_replay,
            "summary_path": summary_path.relative_to(c.ROOT).as_posix(),
            "public_paths": [path.relative_to(c.ROOT).as_posix() for path in outputs],
            "public_sha256": {path.relative_to(c.ROOT).as_posix(): c.sha(path) for path in outputs},
            "private_sha256": {path.name: c.sha(path) for path in (private_risks, private_pairs)},
            "previous_NO_GO_preserved": True}
        c.write(completion_path, completion, exclusive=True)
        return completion
    except BaseException as error:
        c.write(c.PRIVATE / "SCORING_FAILURE.json", {"status": "FAILED", "exception_type": type(error).__name__,
            "error": str(error), "traceback": traceback.format_exc(), "rules_sha256": rule_sha})
        raise
