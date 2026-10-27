"""Pure aggregate P1 resource gates and evidence-limited P2 entry decisions.

No files, arrays, checkpoints or predictors are read here.  Records must be
uniform inner-development summaries emitted by the shared scorer.  The runner
owns completion barriers and artifact identity checks before calling this API.
Thresholds are relative error ratios, not MAPE percentage-point differences.
"""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import math


TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
ARMS = ("N", "A", "D")
RIDGES = ("S", "A", "D")
WINDOWS = ("full", "near", "mid", "far")
METRICS = ("mape", "mae", "rmse")
THRESHOLDS = {
    "p1a_gain_D_vs_N_strict_min": 0., "p1a_gain_D_vs_A_strict_min": 0.,
    "p1a_full_MAE_relative_worsening_max": .02,
    "p1a_near_far_MAE_relative_worsening_max": .10,
    "p1b_gain_D_vs_N_min_inclusive": .02,
    "p1b_gain_D_vs_A_min_inclusive": .01,
    "p1b_all_three_seeds_D_strictly_better_each_control": True,
    "p1b_improved_inner_domains_each_control_min": 3,
    "p1b_full_MAE_relative_worsening_max": 0.,
    "p1b_near_far_MAE_relative_worsening_max": .05,
}
P2_EVIDENCE_KEYS = ("prefix_geometry_difficulty",
                    "nearest_method_substantive_difference", "frozen_mechanism_test")


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _mean(values):
    values = list(values)
    # Repeating the same saved scalar for three seeds must not manufacture a
    # 1e-17 MAE deterioration against an unseeded Ridge with the same scalar.
    # Decimal arithmetic uses the exact saved scalar representations; no
    # result-dependent epsilon or acceptance tolerance is introduced.
    return float(sum((_decimal(v) for v in values), Decimal(0)) / Decimal(len(values))) if values else None


def _decimal(value):
    return Decimal(str(value))


def _gain(candidate, reference):
    if candidate is None or reference is None or reference == 0:
        return None
    return float((_decimal(reference) - _decimal(candidate)) / _decimal(reference))


def _worsening(candidate, reference):
    if candidate is None or reference is None:
        return None
    if reference == 0:
        return 0. if candidate == 0 else None
    return float((_decimal(candidate) - _decimal(reference)) / _decimal(reference))


def _better(candidate, reference):
    return candidate is not None and reference is not None and _decimal(candidate) < _decimal(reference)


def _within(candidate, reference, maximum):
    if candidate is None or reference is None:
        return False
    if reference == 0:
        return candidate == 0
    return _decimal(candidate) <= _decimal(reference) * (Decimal(1) + _decimal(maximum))


def _support(window):
    return (window["batteries"], window["points"], window["domains"],
            window.get("unsupported_batteries", 0),
            tuple((d, x["batteries"], x["points"]) for d, x in sorted(window["by_domain"].items())))


def _summary(record, task):
    _need(isinstance(record.get("summary"), Mapping), "INNER_SCORER_SUMMARY_REQUIRED")
    result = record["summary"]
    domain = task.split("__inner_", 1)[1]
    for name in WINDOWS:
        _need(name in result and isinstance(result[name], Mapping), "FOUR_FIXED_WINDOWS_REQUIRED")
        window = result[name]
        _need(isinstance(window.get("by_domain"), Mapping) and set(window["by_domain"]) == {domain},
              "EXACT_REGISTERED_INNER_DOMAIN_REQUIRED")
        by_domain = window["by_domain"][domain]
        for key in ("batteries", "points", "domains"):
            _need(type(window.get(key)) is int and window[key] >= 0, "NONNEGATIVE_INTEGER_SUPPORT_REQUIRED")
        _need(type(by_domain.get("batteries")) is int and type(by_domain.get("points")) is int and
              by_domain["batteries"] == window["batteries"] and by_domain["points"] == window["points"],
              "INNER_DOMAIN_SUPPORT_MISMATCH")
        supported = window["batteries"] > 0
        _need(window["domains"] == int(supported) and window["points"] >= window["batteries"] and
              (supported or window["points"] == 0), "INCONSISTENT_WINDOW_SUPPORT")
        for metric in METRICS:
            value, domain_value = window.get(metric), by_domain.get(metric)
            if supported:
                _need(type(value) in (int, float) and math.isfinite(value) and value >= 0 and
                      type(domain_value) in (int, float) and math.isfinite(domain_value) and
                      math.isclose(value, domain_value, rel_tol=1e-12, abs_tol=1e-12),
                      "FINITE_NONNEGATIVE_SUPPORTED_METRIC_REQUIRED")
            else:
                _need(value is None and domain_value is None, "UNSUPPORTED_WINDOW_MUST_BE_NA")
    _need(result["full"]["batteries"] > 0, "EMPTY_INNER_FULL_SUPPORT_IS_P0_BLOCKED")
    return result


def _validated_neural(records, seeds):
    _need(isinstance(records, (list, tuple)), "NEURAL_RECORD_SEQUENCE_REQUIRED")
    expected = {(t, s, a) for t in TASKS for s in seeds for a in ARMS}
    indexed, supports = {}, {}
    for record in records:
        _need(isinstance(record, Mapping), "NEURAL_RECORD_MAPPING_REQUIRED")
        task, seed, arm = record.get("task"), record.get("seed"), record.get("arm")
        _need(type(seed) is int and isinstance(task, str) and isinstance(arm, str), "EXPLICIT_TASK_SEED_ARM_REQUIRED")
        key = task, seed, arm
        _need(key in expected and key not in indexed, "DUPLICATE_OR_UNREGISTERED_NEURAL_UNIT")
        summary = _summary(record, task)
        for window in WINDOWS:
            support_key = task, window
            value = _support(summary[window])
            _need(support_key not in supports or supports[support_key] == value,
                  "MATCHED_ARM_OR_SEED_SUPPORT_CHANGED")
            supports[support_key] = value
        for flag in ("numerical_valid", "data_valid"):
            _need(flag not in record or type(record[flag]) is bool, "BOOLEAN_VALIDITY_FLAG_REQUIRED")
        indexed[key] = record
    _need(set(indexed) == expected and len(records) == len(expected), "EXACT_COMPLETE_NEURAL_MATRIX_REQUIRED")
    return indexed, supports


def _validated_ridge(records, supports, *, required):
    _need(records is None or isinstance(records, (list, tuple)), "RIDGE_RECORD_SEQUENCE_REQUIRED")
    if not records:
        _need(not required, "COMPLETE_TWELVE_RIDGE_RESULTS_REQUIRED")
        return {}
    expected, indexed = {(t, a) for t in TASKS for a in RIDGES}, {}
    for record in records:
        _need(isinstance(record, Mapping), "RIDGE_RECORD_MAPPING_REQUIRED")
        task = record.get("task")
        variant = record.get("variant", record.get("arm"))
        _need(isinstance(task, str) and isinstance(variant, str), "EXPLICIT_RIDGE_TASK_VARIANT_REQUIRED")
        _need(not ("variant" in record and "arm" in record) or record["variant"] == record["arm"],
              "CONFLICTING_RIDGE_VARIANT_IDENTITIES")
        _need(record.get("seed") is None, "RIDGE_HAS_NO_REPEATED_NEURAL_SEED")
        key = task, variant
        _need(key in expected and key not in indexed, "DUPLICATE_OR_UNREGISTERED_RIDGE_UNIT")
        summary = _summary(record, task)
        for window in WINDOWS:
            _need(_support(summary[window]) == supports[task, window], "RIDGE_NEURAL_SCORING_SUPPORT_CHANGED")
        for flag in ("numerical_valid", "data_valid"):
            _need(flag not in record or type(record[flag]) is bool, "BOOLEAN_VALIDITY_FLAG_REQUIRED")
        indexed[key] = record
    _need(set(indexed) == expected and len(records) == 12, "COMPLETE_TWELVE_RIDGE_RESULTS_REQUIRED")
    return indexed


def _average_summaries(summaries):
    """Equal domains/tasks, retaining NA groups and no seed sample multiplier."""
    result = {}
    for window in WINDOWS:
        values = [s[window] for s in summaries]
        supported = [s for s in values if s["batteries"] > 0]
        result[window] = {"participating_domains": [d for s in supported for d in s["by_domain"]],
            "supported_domains": len(supported),
            "batteries": sum(s["batteries"] for s in supported),
            "points": sum(s["points"] for s in supported),
            "unsupported_batteries": sum(s.get("unsupported_batteries", 0) for s in values),
            **{metric: _mean(s[metric] for s in supported) for metric in METRICS}}
    return result


def _neural_aggregates(indexed, seeds):
    by_task = {}
    for task in TASKS:
        by_task[task] = {}
        domain = task.split("__inner_", 1)[1]
        for arm in ARMS:
            by_task[task][arm] = {}
            for window in WINDOWS:
                group = [indexed[task, seed, arm]["summary"][window] for seed in seeds]
                first = group[0]
                values = {metric: _mean(x[metric] for x in group) if first["batteries"] else None
                          for metric in METRICS}
                domain_value = {"batteries": first["batteries"], "points": first["points"], **values}
                by_task[task][arm][window] = {"batteries": first["batteries"], "points": first["points"],
                    "domains": first["domains"], "unsupported_batteries": first.get("unsupported_batteries", 0),
                    "by_domain": {domain: domain_value}, **values}
    overall = {arm: _average_summaries([by_task[t][arm] for t in TASKS]) for arm in ARMS}
    by_seed = {str(seed): {arm: _average_summaries([indexed[t, seed, arm]["summary"] for t in TASKS])
                           for arm in ARMS} for seed in seeds}
    return overall, by_task, by_seed


def _ridge_comparison(indexed, overall):
    if not indexed:
        return {"status": "not_assessed_missing_ridge", "complete": False,
                "neural_advantage_label": "not_assessed", "variants": {}}
    variants = {variant: _average_summaries([indexed[t, variant]["summary"] for t in TASKS])
                for variant in RIDGES}
    valid = all(record.get("numerical_valid", True) and record.get("data_valid", True)
                for record in indexed.values())
    best = min(RIDGES, key=lambda x: (variants[x]["full"]["mape"], RIDGES.index(x)))
    d, reference = overall["D"]["full"], variants[best]["full"]
    if not valid:
        label = "not_assessed_invalid_ridge_result"
    elif not _better(d["mape"], reference["mape"]):
        label = "neural_advantage_not_established"
    elif not _within(d["mae"], reference["mae"], 0.):
        label = "metric_tradeoff"
    else:
        label = "neural_candidate_competitive"
    return {"status": "complete_development_comparison" if valid else "invalid_ridge_result",
        "complete": valid, "variants": variants, "strongest_variant": best,
        "strongest_selection": "minimum_equal_four_inner_domain_MAPE; ties S then A then D",
        "selection_is_development_not_independent_confirmation": True,
        "D_minus_strongest_Ridge_MAPE": d["mape"] - reference["mape"],
        "D_relative_MAPE_difference_vs_Ridge": _worsening(d["mape"], reference["mape"]),
        "D_MAE_relative_difference_vs_selected_Ridge": _worsening(d["mae"], reference["mae"]),
        "neural_advantage_label": label,
        "label_does_not_override_delta_GO_or_authorize_P2": True}


def decide_p1(neural_records, ridge_records, *, stage="p1a"):
    """Validate the exact matrix and apply the taskbook's fixed resource gates.

    A missing explicit data/numerical validity flag defaults to scorer-level
    validation here; this function cannot replace the runner's artifact audit.
    An explicit False vetoes gates.  Unsupported near/far groups stay NA and
    cannot pass; partially supported groups use the same supported domains in
    all arms, as specified by section 7.2.
    """
    _need(stage in ("p1a", "p1b"), "ONLY_P1A_OR_P1B_ALLOWED")
    seeds = (42, 3407) if stage == "p1a" else (42, 3407, 2024)
    indexed, supports = _validated_neural(neural_records, seeds)
    ridge = _validated_ridge(ridge_records, supports, required=stage == "p1b")
    overall, by_task, by_seed = _neural_aggregates(indexed, seeds)
    valid = all(record.get("numerical_valid", True) and record.get("data_valid", True)
                for record in indexed.values())
    improved_domains = {control: [t.split("__inner_", 1)[1] for t in TASKS
        if _better(by_task[t]["D"]["full"]["mape"], by_task[t][control]["full"]["mape"])]
        for control in ("N", "A")}
    seed_directions = {str(seed): {control: _better(by_seed[str(seed)]["D"]["full"]["mape"],
        by_seed[str(seed)][control]["full"]["mape"]) for control in ("N", "A")} for seed in seeds}
    checks = {"data_and_numerical_validity": valid}
    comparisons = {}
    for candidate, reference in (("A", "N"), ("D", "N"), ("D", "A")):
        comparisons[candidate + "_vs_" + reference] = {
            window: {"MAPE_relative_gain": _gain(overall[candidate][window]["mape"], overall[reference][window]["mape"]),
                "MAE_relative_worsening": _worsening(overall[candidate][window]["mae"], overall[reference][window]["mae"])}
            for window in WINDOWS}
    for control in ("N", "A"):
        gain = comparisons["D_vs_" + control]["full"]["MAPE_relative_gain"]
        if stage == "p1a":
            checks["positive_full_MAPE_gain_D_vs_" + control] = gain is not None and _better(0., gain)
            full_limit, window_limit = .02, .10
        else:
            minimum = .02 if control == "N" else .01
            checks["full_MAPE_gain_D_vs_" + control + "_threshold"] = (
                gain is not None and _decimal(gain) >= _decimal(minimum))
            full_limit, window_limit = 0., .05
            checks["all_three_seeds_D_better_than_" + control] = all(
                seed_directions[str(seed)][control] for seed in seeds)
            checks["at_least_three_domains_D_better_than_" + control] = len(improved_domains[control]) >= 3
        checks["full_MAE_guard_D_vs_" + control] = _within(
            overall["D"]["full"]["mae"], overall[control]["full"]["mae"], full_limit)
        for window in ("near", "far"):
            checks[window + "_MAE_guard_D_vs_" + control] = _within(
                overall["D"][window]["mae"], overall[control][window]["mae"], window_limit)
    ridge_comparison = _ridge_comparison(ridge, overall)
    if stage == "p1b":
        checks["same_contract_Ridge_complete_and_valid"] = ridge_comparison["complete"]
    passed = all(checks.values())
    leave_one_out = {}
    for omitted in TASKS:
        keep = [t for t in TASKS if t != omitted]
        means = {a: _mean(by_task[t][a]["full"]["mape"] for t in keep) for a in ARMS}
        leave_one_out[omitted.split("__inner_", 1)[1]] = {
            c + "_vs_" + r: {"relative_MAPE_gain": _gain(means[c], means[r]),
                "direction": "improved" if _better(means[c], means[r]) else
                    "worsened" if _better(means[r], means[c]) else "equal"}
            for c, r in (("A", "N"), ("D", "N"), ("D", "A"))}
    result = {"stage": stage,
        "status": ("P1A_EXPAND_THIRD_SEED" if passed else "P1A_STOP_NO_EXPANSION") if stage == "p1a" else
                  ("P1B_DELTA_GO" if passed else "P1B_DELTA_NO_GO_STOP"),
        "formal_neural_units": len(indexed), "seeds": list(seeds), "tasks": list(TASKS),
        "aggregation": "per_battery_scorer_then_inner_domain_then_equal_seeds_and_four_contexts",
        "seed_is_not_independent_battery": True,
        "threshold_comparison": "relative_error_ratios_using_Decimal_of_scalar_repr; no fitted tolerance",
        "original_thresholds": dict(THRESHOLDS), "checks": checks,
        "failed_checks": [k for k, value in checks.items() if not value],
        "reasons": ["All registered resource gates satisfied."] if passed else
                   ["Failed registered gate: " + k for k, value in checks.items() if not value],
        "overall": overall, "by_task": by_task, "by_seed": by_seed,
        "comparisons": comparisons, "leave_one_inner_domain_out": leave_one_out,
        "improved_inner_domains_D_vs_controls": {control: {"count": len(domains), "domains": domains}
            for control, domains in improved_domains.items()},
        "per_seed_D_strictly_better_than_controls": seed_directions,
        "ridge": ridge_comparison,
        "extension_allowed": stage == "p1a" and passed,
        "additional_neural_fits": 12 if stage == "p1a" and passed else 0,
        "p1_delta_go": stage == "p1b" and passed,
        "p1_delta_go_assessment": "assessed" if stage == "p1b" else "not_assessed_requires_third_seed",
        "validity_flags_omitted_records": sum("numerical_valid" not in r or "data_valid" not in r for r in indexed.values()),
        "legacy_development": True, "independent_generalization_claim": False,
        "automatic_P2_training": False, "automatic_P3_training": False}
    result["p2_entry"] = p2_entry_decision(result)
    return result


def p2_entry_decision(p1_decision, *, evidence=None):
    """Evidence inventory only; even all conditions never authorize P2 training.

    Optional evidence maps the three P2_EVIDENCE_KEYS to objects containing a
    boolean ``met`` and a nonempty list of evidence references.  A bare True or
    missing reference cannot fabricate a literature read or geometric finding.
    """
    _need(isinstance(p1_decision, Mapping) and "p1_delta_go" in p1_decision,
          "P1_DECISION_REQUIRED_BEFORE_P2_ENTRY")
    evidence = {} if evidence is None else evidence
    _need(isinstance(evidence, Mapping) and set(evidence) <= set(P2_EVIDENCE_KEYS),
          "ONLY_REGISTERED_P2_EVIDENCE_ALLOWED")
    assessed = p1_decision.get("p1_delta_go_assessment") == "assessed"
    conditions = {"stable_legal_prefix_delta_increment": {
        "met": assessed and p1_decision["p1_delta_go"] is True,
        "assessment": "assessed" if assessed else "not_assessed_requires_P1b",
        "evidence": ["P1_DECISION fixed three-seed gates"] if assessed else []}}
    for key in P2_EVIDENCE_KEYS:
        item = evidence.get(key)
        if item is None:
            conditions[key] = {"met": False, "assessment": "not_assessed", "evidence": []}
            continue
        _need(isinstance(item, Mapping) and type(item.get("met")) is bool and
              isinstance(item.get("evidence", []), (list, tuple)) and
              all(isinstance(x, str) and bool(x.strip()) for x in item.get("evidence", [])),
              "EXPLICIT_P2_ASSESSMENT_WITH_EVIDENCE_REFERENCES_REQUIRED")
        references = list(item.get("evidence", []))
        conditions[key] = {"met": item["met"] and bool(references),
            "assessment": "assessed" if references else "not_met_missing_evidence",
            "evidence": references}
    met = all(item["met"] for item in conditions.values())
    return {"conditions": conditions, "all_four_conditions_met": met,
        "missing_conditions": [key for key, item in conditions.items() if not item["met"]],
        "neural_advantage_label": p1_decision.get("ridge", {}).get("neural_advantage_label", "not_assessed"),
        "status": "CONDITIONS_DOCUMENTED_FUTURE_REVIEW_ONLY" if met else "P2_ENTRY_NOT_ESTABLISHED",
        "automatic_P2_training": False, "training_authorized_by_this_inventory": False,
        "literature_or_registration_result_invented": False}
