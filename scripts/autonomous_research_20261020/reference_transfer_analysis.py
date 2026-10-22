"""Pure aggregation of the frozen source-domain reference-transfer audit.

Inputs are old.score_predictions cell rows, not arrays or predictions. This
module performs no I/O, fitting, model calls, CI, or data-dependent selection.
It verifies per-cell support COUNTS; pointwise mask/target identity remains
the runner/finalizer's separate shared-held-labels contract.
"""
from __future__ import annotations

from collections import defaultdict
import math
from numbers import Integral, Real


TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
GROUPS = ("H", "H_STRONG", "HM", "HMR", "RIDGE")
SEEDS = (42, 3407)
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150),
           "100_200": (100, 200), "100_300": (100, 300),
           "100_500": (100, 500), "500_5000": (500, 5000),
           **{f"tau{t}": (99 + t, 100 + t) for t in (50, 100, 200, 400)}}
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse",
           "residual_mse", "cross_term", "negative_prediction_fraction")
PAIRS = (("HM", "HMR"), ("H", "HM"), ("H", "HMR"),
         ("H_STRONG", "HMR"), ("RIDGE", "HMR"))
GATE_SPEC = {
    "minimum_relative_full_mae_gain_vs_HM": .03,
    "both_seed_full_mae_gain_strictly_positive_vs_HM": True,
    "minimum_favorable_tasks": 3, "registered_tasks": 4,
    "minimum_favorable_distinct_domains": 6, "registered_distinct_domains": 10,
    "minimum_seed_mean_battery_improvement_fraction": .55,
    "full_mae_strictly_beats": ["H", "H_STRONG", "RIDGE"],
    "maximum_relative_near_mae_harm": .05,
    "near_controls": ["HM", "H_STRONG", "RIDGE"],
    "required_nonempty_windows_per_fold": ["full", "near_100_150"],
}
_ALL = object()


class AnalysisError(ValueError):
    pass


def _need(condition, reason):
    if not condition:
        raise AnalysisError(reason)


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def relative_gain(control, candidate):
    """Positive is favorable; zero/zero=0, zero/positive has no relative gain."""
    if not (_real(control) and _real(candidate)) or min(control, candidate) < 0:
        return None
    return ((control - candidate) / control if control > 0
            else (0. if candidate == 0 else None))


def _validate(records, folds):
    folds, records = tuple(folds), tuple(records)
    _need(len(folds) == 32, "EXACTLY_32_REGISTERED_FOLDS_REQUIRED")
    fold_index = {}
    for fold in folds:
        _need(isinstance(fold, dict), "FOLD_METADATA_REQUIRED")
        fid, task, domain = (fold.get(k) for k in ("fold_id", "task", "held_domain"))
        _need(isinstance(fid, str) and fid and fid not in fold_index, "DUPLICATE_OR_INVALID_FOLD")
        _need(task in TASKS and isinstance(domain, str) and domain, "INVALID_FOLD_TASK_OR_DOMAIN")
        fold_index[fid] = fold
    _need(all(len([f for f in folds if f["task"] == t]) == 8 and
              len({f["held_domain"] for f in folds if f["task"] == t}) == 8
              for t in TASKS), "EIGHT_UNIQUE_HELD_DOMAINS_PER_TASK_REQUIRED")
    _need(len({f["held_domain"] for f in folds}) == 10, "TEN_DISTINCT_HELD_DOMAINS_REQUIRED")
    expected = {(fid, g, seed) for fid in fold_index for g in GROUPS
                for seed in ((None,) if g == "RIDGE" else SEEDS)}
    _need(len(records) == len(expected), "EXACTLY_288_COMPLETE_RECORDS_REQUIRED")
    parsed, reference, task_ids, global_domains = {}, {}, {}, {}
    for record in records:
        _need(isinstance(record, dict), "RECORD_MAPPING_REQUIRED")
        fid, group, seed = (record.get(k) for k in ("fold_id", "group", "seed"))
        _need(fid in fold_index and group in GROUPS, "UNREGISTERED_FOLD_OR_GROUP")
        _need(seed is None if group == "RIDGE" else
              isinstance(seed, Integral) and not isinstance(seed, bool) and seed in SEEDS,
              "RIDGE_HAS_NO_SEED_OR_INVALID_NEURAL_SEED")
        key = (fid, group, seed)
        _need(key in expected and key not in parsed, "DUPLICATE_OR_UNREGISTERED_RECORD")
        fold = fold_index[fid]
        _need(record.get("task") == fold["task"] and
              record.get("held_domain") == fold["held_domain"], "RECORD_FOLD_METADATA_MISMATCH")
        rows = record.get("cells")
        _need(isinstance(rows, (tuple, list)) and rows, "NONEMPTY_CELL_WINDOW_TABLE_REQUIRED")
        index = {}
        for row in rows:
            _need(isinstance(row, dict), "CELL_ROW_MAPPING_REQUIRED")
            uid, domain, horizon = (row.get(k) for k in ("battery_id", "domain", "horizon"))
            _need(isinstance(uid, str) and uid and domain == fold["held_domain"], "CELL_ID_OR_HELD_DOMAIN_MISMATCH")
            _need(horizon in WINDOWS and (uid, horizon) not in index, "UNKNOWN_OR_DUPLICATE_CELL_WINDOW")
            count = row.get("support")
            _need(isinstance(count, Integral) and not isinstance(count, bool) and
                  0 <= count <= WINDOWS[horizon][1] - WINDOWS[horizon][0], "INVALID_WINDOW_SUPPORT_COUNT")
            if count:
                _need(all(_real(row.get(m)) for m in METRICS), "NONFINITE_OR_MISSING_SUPPORTED_METRIC")
                _need(all(row[m] >= 0 for m in METRICS if m not in ("bias", "cross_term")) and
                      row["negative_prediction_fraction"] <= 1, "INVALID_NONNEGATIVE_RISK")
            index[uid, horizon] = row
        ids = {uid for uid, _ in index}
        _need(len(index) == len(ids) * len(WINDOWS), "INCOMPLETE_CELL_WINDOW_TABLE")
        for uid in ids:
            _need(all(index[uid, h]["support"] <= index[uid, "full"]["support"] for h in WINDOWS),
                  "WINDOW_SUPPORT_EXCEEDS_FULL")
            task_key = (fold["task"], uid)
            _need(task_key not in task_ids or task_ids[task_key] == fid, "CELL_REPEATED_ACROSS_HELD_FOLDS_WITHIN_TASK")
            task_ids[task_key] = fid
            _need(uid not in global_domains or global_domains[uid] == domain, "CROSS_TASK_CELL_DOMAIN_CHANGED")
            global_domains[uid] = domain
        if "roles" in fold and isinstance(fold["roles"].get("held"), (list, tuple)):
            _need(ids == set(fold["roles"]["held"]), "LOCKED_HELD_COHORT_MISMATCH")
        if "role_counts" in fold:
            _need(len(ids) == fold["role_counts"]["held"], "LOCKED_HELD_COUNT_MISMATCH")
        support = {(uid, h): int(row["support"]) for (uid, h), row in index.items()}
        if fid not in reference:
            reference[fid] = support
        else:
            _need(support == reference[fid], "INFORMATION_OR_SEED_COHORT_SUPPORT_MISMATCH")
        parsed[key] = index
    _need(set(parsed) == expected, "MISSING_REGISTERED_RECORD")
    return fold_index, parsed, reference


class _Audit:
    def __init__(self, folds, records, support):
        self.folds, self.records, self.support = folds, records, support
        self.fold_metrics = {}
        for key, cells in records.items():
            for horizon in WINDOWS:
                present = [r for (uid, h), r in cells.items() if h == horizon and r["support"]]
                self.fold_metrics[*key, horizon] = {
                    m: _mean(float(r[m]) for r in present) for m in METRICS}

    def fold_ids(self, task=None, domain=None):
        return [fid for fid, f in self.folds.items()
                if (task is None or f["task"] == task) and (domain is None or f["held_domain"] == domain)]

    def aggregate(self, group, horizon, *, task=None, domain=None, seed=_ALL):
        fids = self.fold_ids(task, domain)
        seeds = ((None,) if group == "RIDGE" else SEEDS) if seed is _ALL else (seed,)
        _need(all((fid, group, s) in self.records for fid in fids for s in seeds), "INVALID_AGGREGATION_SEED")
        tasks = sorted({self.folds[fid]["task"] for fid in fids})
        metrics = {}
        for metric in METRICS:
            per_seed = []
            for s in seeds:
                per_task = []
                for t in tasks:
                    values = [self.fold_metrics[fid, group, s, horizon][metric]
                              for fid in fids if self.folds[fid]["task"] == t]
                    risk = _mean(v for v in values if v is not None)
                    if risk is not None:
                        per_task.append(risk)
                if per_task:
                    per_seed.append(_mean(per_task))
            metrics[metric] = _mean(per_seed)
        supported = sum(self.fold_metrics[fid, group, s, horizon]["mae"] is not None
                        for fid in fids for s in seeds)
        # Cohort/point counts count each fold once; seeds do not add batteries.
        ids = {(fid, uid) for fid in fids for uid, h in self.support[fid] if h == horizon}
        scored = {(fid, uid) for fid, uid in ids if self.support[fid][uid, horizon] > 0}
        return {**metrics, "folds_expected": len(fids),
                "folds_supported": sum(any(self.fold_metrics[fid, group, s, horizon]["mae"] is not None
                                           for s in seeds) for fid in fids),
                "record_risks_expected": len(fids) * len(seeds), "record_risks_supported": supported,
                "complete_fold_seed_support": supported == len(fids) * len(seeds),
                "cohort_battery_occurrences": len(ids), "supported_battery_occurrences": len(scored),
                "unsupported_battery_occurrences": len(ids) - len(scored),
                "distinct_supported_batteries": len({uid for _, uid in scored}),
                "points_without_seed_duplication": sum(self.support[fid][uid, horizon] for fid, uid in scored)}

    def fraction(self, control, candidate, horizon, *, task=None, domain=None):
        per_task, improved, total, supported_folds = defaultdict(list), 0, 0, 0
        for fid in self.fold_ids(task, domain):
            values = []
            for (uid, h), count in self.support[fid].items():
                if h != horizon or not count:
                    continue
                risks = {}
                for g in (control, candidate):
                    seeds = (None,) if g == "RIDGE" else SEEDS
                    risks[g] = _mean(float(self.records[fid, g, s][uid, h]["mae"]) for s in seeds)
                better = risks[candidate] < risks[control]
                values.append(float(better))
                improved += int(better)
                total += 1
            if values:
                per_task[self.folds[fid]["task"]].append(_mean(values))
                supported_folds += 1
        return {"fraction_task_fold_equal": _mean(_mean(v) for v in per_task.values()),
                "improved_battery_occurrences": improved, "paired_battery_occurrences": total,
                "folds_supported": supported_folds, "folds_expected": len(self.fold_ids(task, domain)),
                "risk_unit": "same_fold_battery_seed_mean_MAE_before_indicator; ties_not_improved"}

    def compare(self, control, candidate, horizon, *, task=None, domain=None, seed=_ALL):
        before = self.aggregate(control, horizon, task=task, domain=domain,
                                seed=None if control == "RIDGE" else seed)
        after = self.aggregate(candidate, horizon, task=task, domain=domain,
                               seed=None if candidate == "RIDGE" else seed)
        result = {"control_mae": before["mae"], "candidate_mae": after["mae"],
                  "relative_mae_gain": relative_gain(before["mae"], after["mae"]),
                  "complete_fold_seed_support": before["complete_fold_seed_support"] and after["complete_fold_seed_support"],
                  **{f"gain_{m}": before[m] - after[m] if before[m] is not None and after[m] is not None else None
                     for m in METRICS}}
        # Coverage is always based on paired mean risks, not mean seed indicators.
        if seed is _ALL:
            result["paired_seed_mean"] = self.fraction(control, candidate, horizon, task=task, domain=domain)
        if seed is not _ALL:
            result.update(control_seed=None if control == "RIDGE" else seed,
                          candidate_seed=None if candidate == "RIDGE" else seed)
        return result


def analyze(records, folds):
    """Return JSON-safe aggregates, five comparisons and the fixed gate.

    Each neural fold/group requires seeds42/3407; RIDGE requires seed=None
    exactly once. Every cell has all ten original windows, even when support
    is zero. Malformed/mismatched rows raise AnalysisError. Empty full/near
    fold support yields STOP, retaining unsupported cells and available risks.
    """
    fold_index, parsed, support = _validate(records, folds)
    audit = _Audit(fold_index, parsed, support)
    domains = sorted({f["held_domain"] for f in fold_index.values()})
    overall = {g: {h: audit.aggregate(g, h) for h in WINDOWS} for g in GROUPS}
    by_task = {t: {g: {h: audit.aggregate(g, h, task=t) for h in WINDOWS} for g in GROUPS} for t in TASKS}
    by_domain = {d: {g: {h: audit.aggregate(g, h, domain=d) for h in WINDOWS} for g in GROUPS} for d in domains}
    by_seed = {g: {str(s) if s is not None else "NONE": {
        h: audit.aggregate(g, h, seed=s) for h in WINDOWS}
        for s in ((None,) if g == "RIDGE" else SEEDS)} for g in GROUPS}
    comparisons = {}
    for control, candidate in PAIRS:
        comparisons[f"{candidate}_vs_{control}"] = {
            "control": control, "candidate": candidate,
            "overall": {h: audit.compare(control, candidate, h) for h in WINDOWS},
            "by_task": {t: {h: audit.compare(control, candidate, h, task=t) for h in WINDOWS} for t in TASKS},
            "by_domain": {d: {h: audit.compare(control, candidate, h, domain=d) for h in WINDOWS} for d in domains},
            "by_seed": {str(s): {h: audit.compare(control, candidate, h, seed=s) for h in WINDOWS} for s in SEEDS}}
    main = comparisons["HMR_vs_HM"]
    full = main["overall"]["full"]
    gain = full["relative_mae_gain"]
    favorable_tasks = sum(main["by_task"][t]["full"]["gain_mae"] is not None and
                          main["by_task"][t]["full"]["gain_mae"] > 0 for t in TASKS)
    favorable_domains = sum(main["by_domain"][d]["full"]["gain_mae"] is not None and
                            main["by_domain"][d]["full"]["gain_mae"] > 0 for d in domains)
    fraction = full["paired_seed_mean"]["fraction_task_fold_equal"]
    checks = {
        "registered_all_group_seed_cell_support_paired": True,
        "full_and_near_nonempty_in_every_fold_group_seed": all(
            overall[g][h]["complete_fold_seed_support"] for g in GROUPS
            for h in GATE_SPEC["required_nonempty_windows_per_fold"]),
        "HMR_vs_HM_full_relative_MAE_gain_at_least_3pct": gain is not None and gain >= GATE_SPEC["minimum_relative_full_mae_gain_vs_HM"],
        "both_seed_overall_full_MAE_gain_positive_vs_HM": all(
            main["by_seed"][str(s)]["full"]["gain_mae"] is not None and
            main["by_seed"][str(s)]["full"]["gain_mae"] > 0 for s in SEEDS),
        "at_least_3_of_4_tasks_positive_vs_HM": favorable_tasks >= GATE_SPEC["minimum_favorable_tasks"],
        "at_least_6_of_10_distinct_domains_positive_vs_HM": favorable_domains >= GATE_SPEC["minimum_favorable_distinct_domains"],
        "seed_mean_battery_improvement_fraction_at_least_055_vs_HM": fraction is not None and fraction >= GATE_SPEC["minimum_seed_mean_battery_improvement_fraction"],
    }
    for control in GATE_SPEC["full_mae_strictly_beats"]:
        a, b = overall[control]["full"]["mae"], overall["HMR"]["full"]["mae"]
        checks[f"HMR_full_MAE_strictly_beats_{control}"] = a is not None and b is not None and b < a
    for control in GATE_SPEC["near_controls"]:
        a, b = overall[control]["near_100_150"]["mae"], overall["HMR"]["near_100_150"]["mae"]
        checks[f"near_MAE_at_most_5pct_harm_vs_{control}"] = (
            a is not None and b is not None and b <= a * (1. + GATE_SPEC["maximum_relative_near_mae_harm"]))
    passed = all(checks.values())
    return {"overall": overall, "by_task": by_task, "by_seed": by_seed, "by_domain": by_domain,
            "comparisons": comparisons,
            "gate": {"decision": "PASS_STATIC_REFERENCE_TRANSFER" if passed else "STOP_STATIC_REFERENCE_TRANSFER",
                     "checks": checks, "all_checks_pass": passed,
                     "favorable_tasks": favorable_tasks, "registered_tasks": len(TASKS),
                     "favorable_distinct_domains": favorable_domains, "registered_distinct_domains": len(domains),
                     "spec": {k: list(v) if isinstance(v, list) else v for k, v in GATE_SPEC.items()}},
            "support": {"folds": len(fold_index), "tasks": len(TASKS), "distinct_held_domains": len(domains),
                        "neural_records": 256, "selected_ridge_records": 32, "total_records": len(parsed),
                        "ridge_seed_duplication": False, "source_model_fit_budget": 416,
                        "row_count_pairing_verified": True, "pointwise_mask_identity_verified_by_this_module": False},
            "definitions": {"macro_risk_order": "cell_then_fold_then_task_then_seed; RIDGE_one_selected_risk_per_fold",
                            "rmse": "mean_of_cell_RMSE_with_same_hierarchy_not_sqrt_of_macro_MSE",
                            "window_decomposition": "original_full_curve_cell_bias_retained; keep_cross_term; not_independent_window_shape",
                            "seed_mean": "mean_paired_cell_risks_not_mean_predictions_or_mean_indicators",
                            "repeated_tasks": "occurrences_are_not_independent_batteries_or_domains",
                            "qualification": "source_internal_development_only; not_new_network_or_causal_identification"}}
