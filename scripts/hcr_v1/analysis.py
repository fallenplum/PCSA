"""Pure HCR P2 aggregation and preregistered gates, without model/data access.

Inputs are already-scored K=100 per-battery scalars. This module never opens
prediction/label arrays and never chooses checkpoints, thresholds, or windows.
Battery identifiers are returned only in the separate ``private_pairs`` list.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import product
from typing import Mapping, Sequence


ARMS = ("A00", "A10", "A01", "A11", "A_native_anchor")
FOLDS = ("HUST", "Stanford_2")
SEEDS = (42, 2024)
REQUIRED_METRICS = ("mape", "mae", "rmse")
OPTIONAL_METRICS = ("bias", "centered_rmse")
COMPARISONS = (
    ("H1_feedback", "A00", "A10"),
    ("H2_loss_dynamic", "A10", "A11"),
    ("feedback_with_loss", "A01", "A11"),
    ("loss_static", "A00", "A01"),
    ("combination", "A00", "A11"),
)
BOOTSTRAP_SEED = 20261023
BOOTSTRAP_REPLICATES = 2000
NEAR_THRESHOLD_BAND = (0.015, 0.02)


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _finite(value, name, *, nonnegative=False):
    _need(type(value) in (int, float) and math.isfinite(value), f"NONFINITE_OR_NONNUMERIC_{name}")
    _need(not nonnegative or value >= 0, f"NEGATIVE_{name}")
    return float(value)


def _count(value, name):
    _need(type(value) is int and value >= 0, f"INVALID_{name}")
    return value


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("IDENTITY_MUST_BE_FINITE_JSON") from exc


def _prepare(units: Sequence[Mapping], folds: Mapping):
    """Fail closed on matrix/cohort/signature/support drift before aggregation."""
    _need(isinstance(folds, Mapping) and set(folds) == set(FOLDS), "FIXED_TWO_FOLDS_REQUIRED")
    metadata = {}
    domains_by_battery = {}
    for fold in FOLDS:
        item = folds[fold]
        _need(isinstance(item, Mapping), "FOLD_METADATA_MAPPING_REQUIRED")
        source_domains = item.get("source_domains")
        _need(isinstance(source_domains, (tuple, list)) and
              all(isinstance(d, str) and d for d in source_domains) and
              len(source_domains) == len(set(source_domains)), "FIXED_SOURCE_DOMAINS_REQUIRED")
        _need(fold not in source_domains, "OUTER_DOMAIN_CANNOT_BE_A_SOURCE_DOMAIN")
        validation_cells = item.get("validation_cells")
        _need(isinstance(validation_cells, (tuple, list)), "FIXED_VALIDATION_COHORT_REQUIRED")
        expected = {}
        for cell in validation_cells:
            _need(isinstance(cell, Mapping), "VALIDATION_CELL_MAPPING_REQUIRED")
            uid, domain = cell.get("battery_id"), cell.get("domain")
            _need(isinstance(uid, str) and uid and domain in source_domains,
                  "INVALID_VALIDATION_ID_OR_DOMAIN")
            _need(uid not in expected, "DUPLICATE_VALIDATION_BATTERY")
            _need(uid not in domains_by_battery or domains_by_battery[uid] == domain,
                  "PHYSICAL_BATTERY_DOMAIN_CHANGED")
            expected[uid] = domain
            domains_by_battery[uid] = domain
        metadata[fold] = {"source_domains": tuple(sorted(source_domains)), "expected": expected}
    _need(isinstance(units, (tuple, list)), "UNIT_SEQUENCE_REQUIRED")
    indexed = {}
    optional = set()
    for unit in units:
        _need(isinstance(unit, Mapping), "UNIT_MAPPING_REQUIRED")
        key = (unit.get("arm"), unit.get("fold"), unit.get("seed"))
        _need(key in set(product(ARMS, FOLDS, SEEDS)), "UNREGISTERED_P2_UNIT")
        _need(type(unit.get("seed")) is int, "INTEGER_SEED_REQUIRED")
        _need(key not in indexed, "DUPLICATE_P2_UNIT")
        _need(type(unit.get("stable")) is bool, "EXPLICIT_STABILITY_FLAG_REQUIRED")
        identity = unit.get("evaluation_identity")
        _need(isinstance(identity, Mapping) and bool(identity), "NONEMPTY_EVALUATION_IDENTITY_REQUIRED")
        _canonical(identity)
        cells = unit.get("cells")
        _need(isinstance(cells, (tuple, list)), "CELL_SEQUENCE_REQUIRED")
        cell_map = {}
        for cell in cells:
            _need(isinstance(cell, Mapping), "CELL_MAPPING_REQUIRED")
            uid = cell.get("battery_id")
            _need(isinstance(uid, str) and uid in metadata[key[1]]["expected"] and uid not in cell_map,
                  "UNKNOWN_OR_DUPLICATE_SCORED_BATTERY")
            _need(cell.get("domain") == metadata[key[1]]["expected"][uid], "SCORED_DOMAIN_CHANGED")
            support = _count(cell.get("support"), "FULL_SUPPORT")
            near_support = _count(cell.get("near_support"), "NEAR_SUPPORT")
            _need(near_support <= support, "NEAR_SUPPORT_EXCEEDS_FULL_SUPPORT")
            normalized = {"battery_id": uid, "domain": cell["domain"],
                          "support": support, "near_support": near_support}
            for metric in REQUIRED_METRICS:
                value = cell.get(metric)
                if support:
                    normalized[metric] = _finite(value, metric.upper(), nonnegative=True)
                else:
                    _need(value is None, "UNSUPPORTED_FULL_METRIC_MUST_BE_NONE")
                    normalized[metric] = None
            for metric in OPTIONAL_METRICS:
                if metric in cell:
                    optional.add(metric)
                    value = cell[metric]
                    if support:
                        normalized[metric] = _finite(value, metric.upper(), nonnegative=metric != "bias")
                    else:
                        _need(value is None, "UNSUPPORTED_FULL_METRIC_MUST_BE_NONE")
                        normalized[metric] = None
            if near_support:
                normalized["near_mae"] = _finite(cell.get("near_mae"), "NEAR_MAE", nonnegative=True)
            else:
                _need(cell.get("near_mae") is None, "UNSUPPORTED_NEAR_MAE_MUST_BE_NONE")
                normalized["near_mae"] = None
            cell_map[uid] = normalized
        _need(set(cell_map) == set(metadata[key[1]]["expected"]), "SCORING_COHORT_CHANGED")
        indexed[key] = {"stable": unit["stable"], "identity": _canonical(identity), "cells": cell_map}
    _need(set(indexed) == set(product(ARMS, FOLDS, SEEDS)), "EXACT_20_UNIT_MATRIX_REQUIRED")
    metrics = REQUIRED_METRICS + tuple(m for m in OPTIONAL_METRICS if m in optional)
    reference_support = {}
    for fold in FOLDS:
        reference = indexed[(ARMS[0], fold, SEEDS[0])]
        for arm, seed in product(ARMS, SEEDS):
            unit = indexed[(arm, fold, seed)]
            _need(unit["identity"] == reference["identity"], "EVALUATION_IDENTITY_MISMATCH")
            for uid, cell in unit["cells"].items():
                _need(all(metric in cell for metric in metrics), "OPTIONAL_METRIC_SCHEMA_CHANGED")
                signature = (cell["support"], cell["near_support"])
                ref = reference["cells"][uid]
                _need(signature == (ref["support"], ref["near_support"]), "PAIRED_SUPPORT_CHANGED")
                _need(uid not in reference_support or reference_support[uid] == signature,
                      "PHYSICAL_BATTERY_SUPPORT_CHANGED_ACROSS_FOLDS")
                reference_support[uid] = signature
    return indexed, metadata, metrics, domains_by_battery


def _summarize(cells, metrics, *, expected_domains=()):
    """Within each domain average physical batteries, then average domains."""
    cells = list(cells)
    by_domain = defaultdict(list)
    for cell in cells:
        by_domain[cell["domain"]].append(cell)
    domains = []
    for domain in sorted(set(expected_domains) | set(by_domain)):
        items = by_domain[domain]
        supported = [c for c in items if c["support"] > 0]
        near = [c for c in items if c["near_support"] > 0]
        domains.append({"domain": domain, "possible_batteries": len(items),
            "supported_batteries": len(supported), "near_supported_batteries": len(near),
            "point_occurrences": sum(c["support"] for c in items),
            "near_point_occurrences": sum(c["near_support"] for c in items),
            "metrics": {m: _mean(c[m] for c in supported) for m in metrics},
            "near_mae": _mean(c["near_mae"] for c in near)})
    full_domains = [d for d in domains if d["supported_batteries"]]
    near_domains = [d for d in domains if d["near_supported_batteries"]]
    return {"possible_batteries": len(cells),
        "supported_batteries": sum(d["supported_batteries"] for d in domains),
        "near_supported_batteries": sum(d["near_supported_batteries"] for d in domains),
        "supported_domains": len(full_domains), "near_supported_domains": len(near_domains),
        "validation_domains_without_full_support": [d["domain"] for d in domains
            if d["possible_batteries"] and not d["supported_batteries"]],
        "source_domains_without_validation_batteries": [d["domain"] for d in domains
            if not d["possible_batteries"]],
        "point_occurrences": sum(d["point_occurrences"] for d in domains),
        "near_point_occurrences": sum(d["near_point_occurrences"] for d in domains),
        "metrics": {m: _mean(d["metrics"][m] for d in full_domains) for m in metrics},
        "near_mae": _mean(d["near_mae"] for d in near_domains), "domains": domains}


def _collapse(indexed, arm, metrics, *, fold=None, seed=None):
    """Mean folds within battery/seed, then mean seeds within battery."""
    per_battery_seed = defaultdict(list)
    for (current_arm, current_fold, current_seed), unit in indexed.items():
        if current_arm != arm or (fold is not None and current_fold != fold) or (
            seed is not None and current_seed != seed
        ):
            continue
        for uid, cell in unit["cells"].items():
            per_battery_seed[(uid, current_seed)].append(cell)
    by_battery = defaultdict(list)
    for (uid, _), appearances in per_battery_seed.items():
        first = appearances[0]
        cell = {key: first[key] for key in ("battery_id", "domain", "support", "near_support")}
        cell.update({m: _mean(c[m] for c in appearances) if first["support"] else None for m in metrics})
        cell["near_mae"] = _mean(c["near_mae"] for c in appearances) if first["near_support"] else None
        by_battery[uid].append(cell)
    result = {}
    for uid, seeds in by_battery.items():
        first = seeds[0]
        cell = {key: first[key] for key in ("battery_id", "domain", "support", "near_support")}
        cell.update({m: _mean(c[m] for c in seeds) if first["support"] else None for m in metrics})
        cell["near_mae"] = _mean(c["near_mae"] for c in seeds) if first["near_support"] else None
        result[uid] = cell
    return result


def _paired_summary(base, candidate, metrics):
    _need(set(base) == set(candidate), "INTERNAL_PAIRED_COHORT_MISMATCH")
    supported = [uid for uid in base if base[uid]["support"]]
    domain_flags = defaultdict(list)
    counts = {"improved": 0, "tied": 0, "worsened": 0}
    for uid in supported:
        difference = candidate[uid]["mape"] - base[uid]["mape"]
        state = "improved" if difference < 0 else "worsened" if difference > 0 else "tied"
        counts[state] += 1
        domain_flags[base[uid]["domain"]].append(1.0 if state == "improved" else 0.0)
    b, c = _summarize(base.values(), metrics), _summarize(candidate.values(), metrics)
    base_domains = {row["domain"]: row for row in b["domains"]}
    candidate_domains = {row["domain"]: row for row in c["domains"]}
    domain_counts = {"improved": 0, "tied": 0, "worsened": 0, "unsupported": 0}
    domain_comparisons = []
    for domain in sorted(base_domains):
        bm, cm = base_domains[domain]["metrics"], candidate_domains[domain]["metrics"]
        if bm["mape"] is None or cm["mape"] is None:
            direction = "unsupported"
        else:
            direction = "improved" if cm["mape"] < bm["mape"] else (
                "worsened" if cm["mape"] > bm["mape"] else "tied")
        domain_counts[direction] += 1
        domain_comparisons.append({"domain": domain, "mape_direction": direction,
            "candidate_minus_baseline": {m: cm[m] - bm[m]
                if cm[m] is not None and bm[m] is not None else None for m in metrics},
            "paired_batteries": base_domains[domain]["supported_batteries"]})
    return {"baseline": b, "candidate": c,
        "candidate_minus_baseline": {m: c["metrics"][m] - b["metrics"][m]
            if c["metrics"][m] is not None and b["metrics"][m] is not None else None for m in metrics},
        "paired_batteries": len(supported), "mape_direction_counts": counts,
        "mape_domain_direction_counts": domain_counts, "domain_comparisons": domain_comparisons,
        "mape_battery_improved_fraction": counts["improved"] / len(supported) if supported else None,
        "mape_domain_macro_improved_fraction": _mean(_mean(v) for v in domain_flags.values())}


def _comparison(indexed, metadata, metrics, name, base_arm, candidate_arm, *, omit_domain=None):
    task_rows, private = [], []
    for fold, seed in product(FOLDS, SEEDS):
        b_unit, c_unit = indexed[(base_arm, fold, seed)], indexed[(candidate_arm, fold, seed)]
        base = {uid: cell for uid, cell in b_unit["cells"].items() if cell["domain"] != omit_domain}
        candidate = {uid: cell for uid, cell in c_unit["cells"].items() if cell["domain"] != omit_domain}
        pair = _paired_summary(base, candidate, metrics)
        b, c = pair["baseline"], pair["candidate"]
        adequate = (b["metrics"]["mape"] is not None and b["metrics"]["mape"] > 0 and
                    b["near_mae"] is not None and c["near_mae"] is not None and
                    not b["validation_domains_without_full_support"] and
                    not c["validation_domains_without_full_support"])
        relative = ((b["metrics"]["mape"] - c["metrics"]["mape"]) / b["metrics"]["mape"]
                    if adequate else None)
        near_difference = c["near_mae"] - b["near_mae"] if adequate else None
        task_rows.append({"fold": fold, "seed": seed, "relative_mape_improvement": relative,
            "support_adequate": adequate, "stable": b_unit["stable"] and c_unit["stable"],
            "near_candidate_minus_baseline": near_difference,
            "near_safety_failed": (near_difference > max(0.05 * b["near_mae"], 0.002))
                if adequate else None, **pair})
        if omit_domain is None:
            for uid in sorted(base):
                bc, cc = base[uid], candidate[uid]
                private.append({"comparison": name, "baseline_arm": base_arm,
                    "candidate_arm": candidate_arm, "fold": fold, "seed": seed,
                    "battery_id": uid, "domain": bc["domain"], "support": bc["support"],
                    "near_support": bc["near_support"],
                    "baseline": {m: bc[m] for m in metrics},
                    "candidate": {m: cc[m] for m in metrics},
                    "candidate_minus_baseline": {m: cc[m] - bc[m] if bc["support"] else None
                        for m in metrics},
                    "near_baseline_mae": bc["near_mae"], "near_candidate_mae": cc["near_mae"]})
    enough = all(t["support_adequate"] for t in task_rows)
    relative_mean = _mean(t["relative_mape_improvement"] for t in task_rows) if enough else None
    seed_means = {str(seed): _mean(t["relative_mape_improvement"] for t in task_rows if t["seed"] == seed)
                  if enough else None for seed in SEEDS}
    fold_means = {fold: _mean(t["relative_mape_improvement"] for t in task_rows if t["fold"] == fold)
                  if enough else None for fold in FOLDS}
    near_b = _mean(t["baseline"]["near_mae"] for t in task_rows) if enough else None
    near_c = _mean(t["candidate"]["near_mae"] for t in task_rows) if enough else None
    near_delta = near_c - near_b if enough else None
    near_limit = max(0.05 * near_b, 0.002) if enough else None
    near_failed = near_delta > near_limit if enough else None
    improved_tasks = sum(t["relative_mape_improvement"] > 0 for t in task_rows) if enough else None
    stable = all(t["stable"] for t in task_rows)
    checks = {"support_adequate": enough, "mean_relative_improvement_at_least_2pct":
        relative_mean >= 0.02 if enough else False,
        "at_least_three_of_four_tasks_improve": improved_tasks >= 3 if enough else False,
        "both_seed_means_strictly_positive": all(v > 0 for v in seed_means.values()) if enough else False,
        "no_fold_mean_relative_harm_over_5pct": all(v >= -0.05 for v in fold_means.values()) if enough else False,
        "four_task_mean_near_safety_pass": not near_failed if enough else False,
        "numerically_stable": stable}
    seed_opposite = (seed_means[str(SEEDS[0])] * seed_means[str(SEEDS[1])] < 0) if enough else False
    primary_gate = name in ("H1_feedback", "H2_loss_dynamic") and omit_domain is None
    other_gates_passed = all(value for key, value in checks.items()
                             if key != "mean_relative_improvement_at_least_2pct")
    near_threshold = (primary_gate and enough and other_gates_passed and
                      NEAR_THRESHOLD_BAND[0] <= relative_mean < NEAR_THRESHOLD_BAND[1])
    inconclusive_reasons = []
    if not enough:
        inconclusive_reasons.append("INSUFFICIENT_COMMON_SUPPORT_OR_UNDEFINED_RELATIVE_GAIN")
    if seed_opposite:
        inconclusive_reasons.append("STRICTLY_OPPOSED_SEED_MEAN_DIRECTIONS")
    if near_threshold:
        inconclusive_reasons.append("REGISTERED_1P5_TO_2P0_PCT_BAND_WITH_ALL_OTHER_GATES_PASSED")
    passed = all(checks.values())
    classification = "PASS" if passed else "INCONCLUSIVE" if inconclusive_reasons else "FAIL"
    base_main, cand_main = _collapse(indexed, base_arm, metrics), _collapse(indexed, candidate_arm, metrics)
    if omit_domain is not None:
        base_main = {uid: c for uid, c in base_main.items() if c["domain"] != omit_domain}
        cand_main = {uid: c for uid, c in cand_main.items() if c["domain"] != omit_domain}
    return {"comparison": name, "baseline_arm": base_arm, "candidate_arm": candidate_arm,
        "primary_gate": primary_gate,
        "tasks": task_rows, "mean_task_relative_mape_improvement": relative_mean,
        "improved_tasks": improved_tasks, "seed_mean_relative_improvements": seed_means,
        "fold_mean_relative_improvements": fold_means,
        "near_four_task_mean_baseline_mae": near_b, "near_four_task_mean_candidate_mae": near_c,
        "near_four_task_mean_candidate_minus_baseline": near_delta,
        "near_permitted_harm": near_limit, "near_safety_failed": near_failed,
        "checks": checks, "passed": passed, "seed_directions_opposed": seed_opposite,
        "other_gates_passed_excluding_mean_relative_threshold": other_gates_passed,
        "registered_near_threshold_band": {"lower_inclusive": NEAR_THRESHOLD_BAND[0],
            "upper_exclusive": NEAR_THRESHOLD_BAND[1],
            "purpose": "primary_engineering_INCONCLUSIVE_label_only_not_PASS_or_significance"},
        "near_threshold_label_applies": near_threshold, "classification": classification,
        "classification_sources": (inconclusive_reasons if inconclusive_reasons else
            ["ALL_REGISTERED_PASS_CHECKS_TRUE"] if passed else ["REGISTERED_PASS_CHECKS_FALSE"]),
        "inconclusive": bool(inconclusive_reasons), "inconclusive_reasons": inconclusive_reasons,
        "unique_battery_main_pair": _paired_summary(base_main, cand_main, metrics)}, private


def analyze(units: Sequence[Mapping], folds: Mapping):
    """Return ``(public_aggregates, private_per_battery_pairs)`` for all 20 units.

    ``folds[fold]`` declares ``source_domains`` and ``validation_cells`` with
    battery_id/domain. Each unit declares arm/fold/seed, stable(bool), a nonempty
    common-per-fold evaluation_identity, and cells. Each cell supplies support,
    mape/mae/rmse, near_support/near_mae, plus optional bias/centered_rmse.
    Unsupported metrics must be None, never a zero substituted for absence.
    """
    indexed, metadata, metrics, domains_by_battery = _prepare(units, folds)
    unit_rows = []
    for arm, fold, seed in product(ARMS, FOLDS, SEEDS):
        unit = indexed[(arm, fold, seed)]
        unit_rows.append({"arm": arm, "fold": fold, "seed": seed, "stable": unit["stable"],
            **_summarize(unit["cells"].values(), metrics,
                         expected_domains=metadata[fold]["source_domains"])})
    main_rows, seed_rows, fold_rows = [], [], []
    union_domains = sorted(set(domains_by_battery.values()))
    for arm in ARMS:
        main_rows.append({"arm": arm, **_summarize(_collapse(indexed, arm, metrics).values(), metrics,
                                                   expected_domains=union_domains)})
        for seed in SEEDS:
            seed_rows.append({"arm": arm, "seed": seed,
                **_summarize(_collapse(indexed, arm, metrics, seed=seed).values(), metrics,
                             expected_domains=union_domains)})
        for fold in FOLDS:
            fold_rows.append({"arm": arm, "fold": fold,
                **_summarize(_collapse(indexed, arm, metrics, fold=fold).values(), metrics,
                             expected_domains=metadata[fold]["source_domains"])})
    comparisons, private_pairs = {}, []
    for name, base, candidate in COMPARISONS:
        result, private = _comparison(indexed, metadata, metrics, name, base, candidate)
        comparisons[name] = result
        private_pairs.extend(private)
    h1, h2 = comparisons["H1_feedback"], comparisons["H2_loss_dynamic"]
    task_means = {arm: _mean(row["metrics"]["mape"] for row in unit_rows if row["arm"] == arm)
                  if all(row["metrics"]["mape"] is not None for row in unit_rows if row["arm"] == arm)
                  else None for arm in ARMS}
    bridge_base = task_means["A_native_anchor"]
    bridge_harms = {arm: (task_means[arm] - bridge_base) / bridge_base
        if bridge_base is not None and bridge_base > 0 and task_means[arm] is not None else None
        for arm in ("A00", "A11")}
    bridge_alert = (all(v is not None for v in bridge_harms.values()) and
                    all(v > 0.05 for v in bridge_harms.values()))
    if bridge_alert:
        decision = "PAUSE_QUERY_RECONSTRUCTION_ALERT"
    elif h1["passed"] and h2["passed"]:
        decision = "CANDIDATE_A11"
    elif h1["inconclusive"] or h2["inconclusive"]:
        decision = "INCONCLUSIVE"
    elif h1["passed"]:
        decision = "CANDIDATE_A10"
    elif h2["passed"]:
        decision = "LOSS_ONLY_NO_HEALTH_FEEDBACK_CLAIM"
    else:
        decision = "STOP_HCR_V1"
    influences = []
    for name, base, candidate in COMPARISONS:
        for omitted in union_domains:
            reduced, _ = _comparison(indexed, metadata, metrics, name, base, candidate, omit_domain=omitted)
            original = comparisons[name]["mean_task_relative_mape_improvement"]
            changed = reduced["mean_task_relative_mape_improvement"]
            influences.append({"comparison": name, "omitted_source_domain": omitted,
                "mean_task_relative_mape_improvement": changed,
                "change_from_all_domains": changed - original if changed is not None and original is not None else None,
                "support_adequate": reduced["checks"]["support_adequate"],
                "diagnostic_only_not_a_revised_gate": True})
    appearances = sum(len(indexed[(ARMS[0], fold, seed)]["cells"])
                      for fold, seed in product(FOLDS, SEEDS))
    seed_spreads = []
    for arm in ARMS:
        values = [row["metrics"]["mape"] for row in seed_rows if row["arm"] == arm]
        defined = all(value is not None for value in values)
        center = _mean(values) if defined else None
        seed_spreads.append({"arm": arm, "optimization_seeds": len(SEEDS),
            "mean_seed_macro_mape": center,
            "sample_standard_deviation": math.sqrt(math.fsum((v - center) ** 2 for v in values) /
                (len(values) - 1)) if defined and len(values) > 1 else None,
            "range": max(values) - min(values) if defined else None,
            "descriptive_only_seeds_are_not_independent_batteries": True})
    public = {"status": "COMPLETE_P2_SCALAR_AGGREGATION", "decision": decision,
        "formal_units": 20, "folds": list(FOLDS), "seeds": list(SEEDS), "arms": list(ARMS),
        "full_metrics_reported": list(metrics), "metric_units": {"mape": "percent",
            "mae": "native_SOH", "rmse": "native_SOH", "bias": "native_SOH",
            "centered_rmse": "native_SOH", "relative_improvement": "fraction"},
        "unique_physical_validation_batteries": len(domains_by_battery),
        "fold_seed_battery_appearances_per_arm": appearances,
        "main_aggregation": "mean_available_folds_within_battery_seed_then_mean_seeds_within_battery_then_equal_source_domain_macro",
        "task_aggregation": "physical_battery_mean_within_source_domain_then_equal_observed_validation_domain_macro",
        "gate_relative_aggregation": "equal_mean_of_four_task_relative_improvements_not_ratio_of_means",
        "near_window": "record_offset_tau_1_to_100_inclusive",
        "pass_threshold_numerical_epsilon": 0.0,
        "registered_primary_near_threshold_band": {"lower_inclusive": NEAR_THRESHOLD_BAND[0],
            "upper_exclusive": NEAR_THRESHOLD_BAND[1],
            "requires_all_other_gates_passed": True,
            "changes_PASS_conditions": False, "statistical_significance_interpretation": False},
        "decision_sources": {"H1_classification": h1["classification"],
            "H2_classification": h2["classification"], "bridge_alert": bridge_alert,
            "INCONCLUSIVE_precedes_partial_candidate_promotion": True},
        "unit_summaries": unit_rows,
        "main_unique_battery_summaries": main_rows, "seed_summaries": seed_rows,
        "seed_mape_spread": seed_spreads,
        "fold_cross_seed_summaries": fold_rows, "comparisons": comparisons,
        "bridge_warning": {"triggered": bridge_alert, "mean_task_mape": task_means,
            "relative_harm_vs_bridge": bridge_harms, "threshold": 0.05,
            "meaning": "both_A00_and_A11_harm_over_5pct_requires_pause_not_architecture_promotion"},
        "leave_one_source_domain_influence": influences,
        "bootstrap_computed_by_analyze": False,
        "limitations": ["source_validation_development_domains_previously_exposed",
            "overlapping_folds_and_seeds_are_not_independent_batteries",
            "P2_gates_are_engineering_filters_not_statistical_significance",
            "no_checkpoint_selection_or_outer_evaluation_performed_by_analysis"],
        "input_digest_sha256": hashlib.sha256(_canonical({"units": units, "folds": folds}).encode()).hexdigest()}
    return public, private_pairs


def _percentile(values, probability):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap_intervals(units: Sequence[Mapping], folds: Mapping):
    """Descriptive paired 95% percentile CIs, never used by ``analyze`` gates.

    Fixed 2000 replicates and seed 20261023. Resample unique physical battery
    clusters with replacement *within each source domain*. Each draw carries
    that battery's complete available fold/seed predictions for all five arms.
    Pre-collapsing those fixed matched fold/seed records is algebraically the
    same linear cluster mean; seeds, repeated folds and time points are not
    sampled as independent observations. Domains themselves are held fixed.
    """
    indexed, _, metrics, _ = _prepare(units, folds)
    collapsed = {arm: _collapse(indexed, arm, metrics) for arm in ARMS}
    reference = collapsed[ARMS[0]]
    domain_ids = defaultdict(list)
    for uid, cell in reference.items():
        if cell["support"]:
            domain_ids[cell["domain"]].append(uid)
    domain_ids = {d: sorted(ids) for d, ids in sorted(domain_ids.items())}
    if not domain_ids:
        return {"status": "INSUFFICIENT_SUPPORT", "replicates": 0,
                "registered_replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                "used_for_gate": False, "intervals": []}
    samples = {(name, metric, statistic): [] for name, _, _ in COMPARISONS
               for metric in REQUIRED_METRICS for statistic in ("relative_improvement", "candidate_minus_baseline")}
    generator = random.Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_REPLICATES):
        draws = {d: generator.choices(ids, k=len(ids)) for d, ids in domain_ids.items()}
        means = {arm: {metric: _mean(_mean(collapsed[arm][uid][metric] for uid in drawn)
                    for drawn in draws.values()) for metric in REQUIRED_METRICS} for arm in ARMS}
        for name, base, candidate in COMPARISONS:
            for metric in REQUIRED_METRICS:
                b, c = means[base][metric], means[candidate][metric]
                samples[(name, metric, "candidate_minus_baseline")].append(c - b)
                if b > 0:
                    samples[(name, metric, "relative_improvement")].append((b - c) / b)
    intervals = [{"comparison": name, "metric": metric, "statistic": statistic,
        "valid_replicates": len(values), "lower_95": _percentile(values, .025),
        "upper_95": _percentile(values, .975),
        "status": "COMPLETE_2000_REPLICATES" if len(values) == BOOTSTRAP_REPLICATES else
            "UNDEFINED_FOR_SOME_OR_ALL_RESAMPLES"}
        for (name, metric, statistic), values in samples.items()]
    return {"status": "COMPUTED_DESCRIPTIVE_PAIRED_CLUSTER_BOOTSTRAP",
        "seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES,
        "resampling_unit": "unique_physical_battery_within_source_domain_carrying_all_fold_seed_records",
        "domain_strata_fixed": True, "unique_supported_batteries": sum(map(len, domain_ids.values())),
        "source_domains": len(domain_ids), "used_for_gate": False,
        "interval_method": "percentile_linear_interpolation_2.5_and_97.5_percent",
        "intervals": intervals,
        "limitations": ["does_not_restore_blindness_or_independence_of_development_domains",
            "does_not_estimate_uncertainty_over_new_unseen_domains",
            "does_not_resample_seeds_or_record_points_as_batteries"]}
