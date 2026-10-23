"""Pure same-cell, two-window description of the frozen native P0 risks.

This module does not read files, arrays, labels or models.  Count and signature
agreement cannot re-establish pointwise mask identity: that remains the original
finalizer's responsibility.  No fitting, selection, inference or promotion gate
is implemented here.  The caller must separately authorize the real 32-fold
record set; small synthetic fold sets are accepted for engineering tests.
"""
from __future__ import annotations

from collections import defaultdict
import math
from numbers import Integral, Real
import re


TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
GROUPS = ("H", "H_STRONG", "RIDGE", "Z", "C", "F")
CONTROLS = ("H_STRONG", "Z", "C", "RIDGE")
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150),
           "100_200": (100, 200), "100_300": (100, 300),
           "100_500": (100, 500), "500_5000": (500, 5000),
           **{f"tau{t}": (99 + t, 100 + t) for t in (50, 100, 200, 400)}}
ANALYZED_WINDOWS = ("near_100_150", "full", "100_500", "500_5000", "tau400")
PAIRS = tuple(("near_100_150", h) for h in ANALYZED_WINDOWS[1:])
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse",
           "residual_mse", "cross_term", "negative_prediction_fraction")
STATES = ("improve", "tie", "worsen")
REL_TOL = ABS_TOL = 1e-12
_HASH_FIELDS = ("target_sha256", "original_mask_sha256", "scoring_support_sha256",
                "ordered_ids_sha256")


class AnalysisError(ValueError):
    """Malformed or non-comparable input; no records are silently excluded."""


def _need(condition, message):
    if not condition:
        raise AnalysisError(message)


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _close(left, right, message):
    _need(math.isclose(left, right, rel_tol=REL_TOL, abs_tol=ABS_TOL), message)


def _json_value(value):
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, Real):
        return _finite(value)
    if isinstance(value, (list, tuple)):
        return all(_json_value(v) for v in value)
    return isinstance(value, dict) and all(isinstance(k, str) and _json_value(v)
                                          for k, v in value.items())


def _macro(entries, folds):
    """Battery mean, then supported-fold mean, then supported-task mean."""
    by_fold = defaultdict(list)
    for fid, value in entries:
        _need(_finite(value), "NONFINITE_AGGREGATION_VALUE")
        by_fold[fid].append(float(value))
    by_task = defaultdict(list)
    for fid, values in by_fold.items():
        by_task[folds[fid]["task"]].append(_mean(values))
    return _mean(_mean(values) for values in by_task.values())


def _validate(records, folds):
    folds, records = tuple(folds), tuple(records)
    _need(bool(folds), "NONEMPTY_FOLD_SET_REQUIRED")
    fold_index = {}
    for fold in folds:
        _need(isinstance(fold, dict), "FOLD_MAPPING_REQUIRED")
        fid, task, domain = (fold.get(k) for k in ("fold_id", "task", "held_domain"))
        _need(isinstance(fid, str) and fid and fid not in fold_index,
              "INVALID_OR_DUPLICATE_FOLD")
        _need(task in TASKS and isinstance(domain, str) and
              re.fullmatch(r"[A-Za-z0-9_.-]+", domain) is not None,
              "INVALID_TASK_OR_PUBLIC_DOMAIN_TOKEN")
        fold_index[fid] = fold
    expected = {(fid, group, None if group == "RIDGE" else 42)
                for fid in fold_index for group in GROUPS}
    _need(len(records) == len(expected), "EXACT_SIX_RECORDS_PER_FOLD_REQUIRED")
    parsed, support, identities = {}, {}, {}
    task_ids, global_domains = {}, {}
    for record in records:
        _need(isinstance(record, dict), "RECORD_MAPPING_REQUIRED")
        fid, group, seed = (record.get(k) for k in ("fold_id", "group", "seed"))
        _need(fid in fold_index and group in GROUPS, "UNKNOWN_FOLD_OR_GROUP")
        _need(seed is None if group == "RIDGE" else
              isinstance(seed, Integral) and not isinstance(seed, bool) and seed == 42,
              "ONLY_P0_SEED42_AND_NONSEEDED_RIDGE_ALLOWED")
        key = (fid, group, seed)
        _need(key in expected and key not in parsed, "DUPLICATE_OR_UNREGISTERED_RECORD")
        fold = fold_index[fid]
        _need(record.get("task") == fold["task"] and
              record.get("held_domain") == fold["held_domain"], "RECORD_FOLD_MISMATCH")
        _need(isinstance(record.get("summary"), dict), "ORIGINAL_SUMMARY_MAPPING_REQUIRED")
        identity = record.get("evaluation_identity")
        _need(isinstance(identity, dict) and _json_value(identity) and
              all(isinstance(identity.get(k), str) and
                  re.fullmatch(r"[0-9a-f]{64}", identity[k]) is not None for k in _HASH_FIELDS) and
              isinstance(identity.get("supported_points"), Integral) and
              not isinstance(identity["supported_points"], bool) and identity["supported_points"] >= 0,
              "COMPLETE_FINALIZER_EVALUATION_IDENTITY_REQUIRED")
        _need(fid not in identities or identities[fid] == identity,
              "PAIRED_FULL_EVALUATION_IDENTITY_CHANGED")
        identities[fid] = identity
        rows = record.get("cells")
        _need(isinstance(rows, (tuple, list)) and rows, "NONEMPTY_CELL_TABLE_REQUIRED")
        index = {}
        for row in rows:
            _need(isinstance(row, dict), "CELL_ROW_MAPPING_REQUIRED")
            uid, domain, window, count = (row.get(k) for k in
                                         ("battery_id", "domain", "horizon", "support"))
            _need(isinstance(uid, str) and uid and domain == fold["held_domain"] and
                  window in WINDOWS and (uid, window) not in index,
                  "INVALID_OR_DUPLICATE_CELL_WINDOW")
            _need(isinstance(count, Integral) and not isinstance(count, bool) and
                  0 <= count <= WINDOWS[window][1] - WINDOWS[window][0], "INVALID_SUPPORT")
            for metric in METRICS:
                value = row.get(metric)
                if count or value is not None:
                    _need(_finite(value), "NONFINITE_OR_MISSING_METRIC")
                    if metric not in ("bias", "cross_term"):
                        _need(value >= 0, "NEGATIVE_NONNEGATIVE_RISK")
            if row.get("negative_prediction_fraction") is not None:
                _need(row["negative_prediction_fraction"] <= 1, "INVALID_NEGATIVE_PREDICTION_FRACTION")
            if count:
                _close(row["rmse"] ** 2, row["mse"], "CELL_RMSE_SQUARED_DIFFERS_FROM_MSE")
                _close(row["mse"], math.fsum(row[m] for m in
                       ("level_mse", "residual_mse", "cross_term")), "CELL_MSE_DECOMPOSITION_FAILED")
                if window == "full":
                    _close(row["cross_term"], 0., "FULL_WINDOW_CROSS_TERM_IS_NOT_ZERO")
            index[uid, window] = row
        ids = {uid for uid, _ in index}
        _need(len(index) == len(ids) * len(WINDOWS), "ALL_TEN_ORIGINAL_WINDOWS_REQUIRED")
        if "roles" in fold:
            roles = fold["roles"]
            _need(isinstance(roles, dict) and isinstance(roles.get("held"), (list, tuple)) and
                  len(roles["held"]) == len(set(roles["held"])) and ids == set(roles["held"]),
                  "LOCKED_HELD_COHORT_MISMATCH")
        if "role_counts" in fold:
            _need(isinstance(fold["role_counts"], dict) and
                  fold["role_counts"].get("held") == len(ids), "LOCKED_HELD_COUNT_MISMATCH")
        for uid in ids:
            full = index[uid, "full"]
            for window in WINDOWS:
                row = index[uid, window]
                _need(row["support"] <= full["support"], "WINDOW_SUPPORT_EXCEEDS_FULL")
                if row["support"]:
                    _close(row["level_mse"], full["bias"] ** 2,
                           "LEVEL_MSE_IS_NOT_THIS_CELL_FULL_BIAS_SQUARED")
            task_key = (fold["task"], uid)
            _need(task_key not in task_ids or task_ids[task_key] == fid,
                  "BATTERY_REPEATED_WITHIN_TASK")
            _need(uid not in global_domains or global_domains[uid] == fold["held_domain"],
                  "BATTERY_DOMAIN_CHANGED_ACROSS_TASKS")
            task_ids[task_key], global_domains[uid] = fid, fold["held_domain"]
        signature = {(uid, window): int(row["support"]) for (uid, window), row in index.items()}
        _need(fid not in support or support[fid] == signature,
              "PAIRED_COHORT_OR_WINDOW_SUPPORT_CHANGED")
        _need(identity["supported_points"] == sum(index[uid, "full"]["support"] for uid in ids),
              "IDENTITY_SUPPORTED_POINTS_DISAGREE")
        support[fid], parsed[key] = signature, index
    _need(set(parsed) == expected, "MISSING_REGISTERED_RECORD")
    return fold_index, parsed, support


def _state(delta):
    return "improve" if delta < 0 else ("worsen" if delta > 0 else "tie")


def _support(rows, folds, windows, possible_fids):
    supported_folds = len({r["fold_id"] for r in rows})
    supported_tasks = len({folds[r["fold_id"]]["task"] for r in rows})
    possible_tasks = len({folds[fid]["task"] for fid in possible_fids})
    return {"supported_folds": supported_folds, "supported_tasks": supported_tasks,
            "possible_folds": len(possible_fids), "possible_tasks": possible_tasks,
            "empty_folds": len(possible_fids) - supported_folds,
            "empty_tasks": possible_tasks - supported_tasks,
            "unique_battery_count": len({r["battery_id"] for r in rows}),
            "task_fold_battery_appearances": len(rows),
            "point_occurrences_across_task_folds": {
                w: sum(r["support"][w] for r in rows) for w in windows}}


def _window_risk(rows, window, parsed, control, folds):
    result = {}
    for name, group in (("candidate", "F"), ("control", control)):
        seed = None if group == "RIDGE" else 42
        result[name] = {m: _macro(((r["fold_id"], parsed[r["fold_id"], group, seed]
                                   [r["battery_id"], window][m]) for r in rows), folds)
                        for m in METRICS}
        if rows:
            _close(result[name]["mse"], math.fsum(result[name][m] for m in
                   ("level_mse", "residual_mse", "cross_term")), "MACRO_MSE_DECOMPOSITION_FAILED")
    result["delta_candidate_minus_control"] = {
        m: result["candidate"][m] - result["control"][m] if rows else None for m in METRICS}
    return result


def _shape(rows, window, parsed, control, folds, possible_fids):
    eligible = [r for r in rows if window != "tau400" and r["support"][window] >= 2]
    result = {"available": bool(eligible),
              "reason": "SINGLE_OFFSET_NOT_SHAPE_EVIDENCE" if window == "tau400" else
                        ("SUPPORTED_SUBSET" if eligible else "NO_TWO_POINT_SUPPORTED_PAIR"),
              "shape_support": _support(eligible, folds, (window,), possible_fids),
              "excluded_from_shape_task_fold_appearances": len(rows) - len(eligible),
              "tiny_negative_clipping_count": {}, "minimum_raw_window_centered_mse": {}}
    for name, group in (("candidate", "F"), ("control", control)):
        seed = None if group == "RIDGE" else 42
        quantities = {k: [] for k in ("mse", "window_bias_squared", "window_centered_mse")}
        raw, clipped = [], 0
        for event in eligible:
            fid, uid = event["fold_id"], event["battery_id"]
            row = parsed[fid, group, seed][uid, window]
            bias_squared = row["bias"] ** 2
            centered = row["mse"] - bias_squared
            _need(centered >= -ABS_TOL, "WINDOW_CENTERED_MSE_NEGATIVE_BEYOND_TOLERANCE")
            raw.append(centered)
            clipped += int(centered < 0)
            quantities["mse"].append((fid, row["mse"]))
            quantities["window_bias_squared"].append((fid, bias_squared))
            quantities["window_centered_mse"].append((fid, max(0., centered)))
        result[name] = {k: _macro(values, folds) for k, values in quantities.items()}
        result["tiny_negative_clipping_count"][name] = clipped
        result["minimum_raw_window_centered_mse"][name] = min(raw) if raw else None
        if eligible:
            _close(result[name]["mse"], result[name]["window_bias_squared"] +
                   result[name]["window_centered_mse"], "WINDOW_CENTERED_MACRO_IDENTITY_FAILED")
    result["delta_candidate_minus_control"] = {
        k: result["candidate"][k] - result["control"][k] if eligible else None
        for k in result["candidate"]}
    if eligible:
        delta = result["delta_candidate_minus_control"]
        _close(delta["mse"], delta["window_bias_squared"] + delta["window_centered_mse"],
               "WINDOW_CENTERED_DELTA_IDENTITY_FAILED")
    return result


def _scope(events, windows, parsed, control, folds, scope=None):
    near, later = windows
    scope = scope or {"kind": "ALL"}
    possible_fids = [fid for fid, fold in folds.items() if
                     (scope["kind"] != "task" or fold["task"] == scope["task"]) and
                     (scope["kind"] != "domain" or fold["held_domain"] == scope["domain"])]
    paired = [r for r in events if all(r["support"][w] > 0 for w in windows)]
    categories = {}
    for near_state in STATES:
        for later_state in STATES:
            indicators = [(r["fold_id"], int(r["near_state"] == near_state and
                                           r["later_state"] == later_state)) for r in paired]
            raw_count = sum(value for _, value in indicators)
            categories[f"near_{near_state}__later_{later_state}"] = {
                "raw_count": raw_count, "raw_fraction": raw_count / len(paired) if paired else None,
                "macro_fraction": _macro(indicators, folds)}
    near_improved = [r for r in paired if r["near_state"] == "improve"]
    joint = [r for r in near_improved if r["later_state"] == "worsen"]
    near_macro = _macro(((r["fold_id"], int(r["near_state"] == "improve")) for r in paired), folds)
    joint_macro = categories["near_improve__later_worsen"]["macro_fraction"]
    excluded_near = [r for r in events if r["support"][near] > 0 and r["support"][later] == 0]
    excluded_later = [r for r in events if r["support"][near] == 0 and r["support"][later] > 0]
    excluded_both = [r for r in events if all(r["support"][w] == 0 for w in windows)]
    return {"scope": scope, "support": _support(paired, folds, windows, possible_fids),
            "cohort_task_fold_battery_appearances": len(events),
            "exclusions": {"near_supported_later_unsupported": _support(excluded_near, folds, windows, possible_fids),
                           "later_supported_near_unsupported": _support(excluded_later, folds, windows, possible_fids),
                           "both_unsupported": _support(excluded_both, folds, windows, possible_fids)},
            "directions": categories,
            "later_worsen_given_near_improve": {
                "macro_joint_probability": joint_macro,
                "macro_near_improve_probability": near_macro,
                "macro_conditional_probability": joint_macro / near_macro if near_macro else None,
                "raw_joint_count": len(joint), "raw_near_improve_count": len(near_improved),
                "raw_conditional_probability": len(joint) / len(near_improved) if near_improved else None},
            "windows_on_same_pair_intersection": {
                w: _window_risk(paired, w, parsed, control, folds) for w in windows},
            "window_centered_l2": {w: _shape(paired, w, parsed, control, folds, possible_fids) for w in windows}}


def analyze(records, folds):
    """Return ``(public_aggregates, private_events)`` for fixed P0 comparisons.

    Public output contains no battery IDs, fold IDs, input signatures or paths.
    Private events retain recipients and exclusions for reproducibility.  Both
    have descriptive rather than model-selection or causal meaning.
    """
    folds, parsed, support = _validate(records, folds)
    tasks = sorted({f["task"] for f in folds.values()})
    domains = sorted({f["held_domain"] for f in folds.values()})
    comparisons, private_events = {}, []
    for control in CONTROLS:
        comparison = f"F_vs_{control}"
        pair_results = {}
        for near, later in PAIRS:
            pair_name = f"{near}__{later}"
            events = []
            for fid in sorted(folds):
                for uid in sorted({uid for uid, _ in support[fid]}):
                    deltas, states, risks = {}, {}, {}
                    for window in (near, later):
                        if support[fid][uid, window]:
                            f = parsed[fid, "F", 42][uid, window]
                            c = parsed[fid, control, None if control == "RIDGE" else 42][uid, window]
                            deltas[window] = {m: f[m] - c[m] for m in METRICS}
                            states[window] = _state(deltas[window]["mae"])
                            risks[window] = {"candidate": {m: f[m] for m in METRICS},
                                             "control": {m: c[m] for m in METRICS}}
                        else:
                            deltas[window], states[window] = None, None
                            risks[window] = {"candidate": None, "control": None}
                    event = {"fold_id": fid, "task": folds[fid]["task"], "domain": folds[fid]["held_domain"],
                             "battery_id": uid, "comparison": comparison, "pair": pair_name,
                             "control": control, "candidate": "F", "candidate_seed": 42,
                             "control_seed": None if control == "RIDGE" else 42,
                             "near_state": states[near], "later_state": states[later],
                             "support": {w: support[fid][uid, w] for w in (near, later)},
                             "window_risks": risks,
                             "delta_candidate_minus_control": deltas,
                             "in_pair_intersection": all(support[fid][uid, w] > 0 for w in (near, later))}
                    events.append(event)
            private_events.extend(events)
            pair_results[pair_name] = {
                "near_window": near, "later_window": later,
                "ALL": _scope(events, (near, later), parsed, control, folds),
                "tasks": {task: _scope([r for r in events if r["task"] == task],
                                       (near, later), parsed, control, folds,
                                       {"kind": "task", "task": task}) for task in tasks},
                "domains": {domain: _scope([r for r in events if r["domain"] == domain],
                                           (near, later), parsed, control, folds,
                                           {"kind": "domain", "domain": domain}) for domain in domains}}
        comparisons[comparison] = {"candidate": "F", "candidate_seed": 42, "control": control,
                                   "control_seed": None if control == "RIDGE" else 42,
                                   "role": "background_only" if control == "RIDGE" else "registered_diagnostic",
                                   "pairs": pair_results}
    public = {"schema_version": 1, "seeds": [42], "comparisons": comparisons,
              "validation": {"fold_count": len(folds), "task_count": len(tasks), "record_count": len(parsed),
                             "all_ten_cell_windows_present": True,
                             "all_groups_full_evaluation_identity_equal_within_fold": True,
                             "all_groups_cohort_and_window_support_counts_equal": True,
                             "pointwise_mask_identity_verified_by_this_module": False,
                             "pointwise_identity_dependency": "original_finalizer_array_hash_and_scoring_verification"},
              "definitions": {
                  "window_bounds": {w: list(WINDOWS[w]) for w in ANALYZED_WINDOWS},
                  "bounds": "half_open_record_offsets_not_verified_physical_cycles",
                  "direction": "delta_MAE=F-control; negative_improve; exact_zero_tie; positive_worsen; no_epsilon",
                  "intersection": "same_fold_battery_supported_in_both_windows; unchanged_all_group_cohort",
                  "pair_specific_support": "each_pair_has_its_own_two_window_intersection_not_a_common_four_later_window_intersection; rates_across_pairs_are_not_directly_comparable",
                  "macro": "battery_then_supported_fold_then_supported_task_equal; scope_filter_before_aggregation",
                  "conditional": "macro_joint_probability_divided_by_macro_near_improve_probability_on_same_intersection",
                  "risk_decomposition": "original_cell_full_bias_squared_plus_full_centered_residual_MSE_plus_window_cross_term",
                  "level_macro": "mean_of_cell_full_bias_squared_not_squared_macro_bias",
                  "window_centered_l2": "new_derived_MSE_minus_window_bias_squared; distinct_from_original_residual_mse; separate_two_point_support",
                  "shape_clipping": "only_raw_values_in_minus_1e-12_to_zero_clipped_and_counted; larger_negative_rejected",
                  "numeric_identity_tolerance": {"relative": REL_TOL, "absolute": ABS_TOL},
                  "limits": ["descriptive_post_exposure_diagnostic_not_new_model_or_gate",
                             "cross_task_appearances_not_independent_batteries; no_CI_or_p_value",
                             "MSE_decomposition_does_not_explain_MAE_percentage_gains",
                             "tau400_single_offset_has_no_curve_shape_evidence",
                             "overlapping_near_full_and_near_100_500_pairs_not_independent_horizons",
                             "RIDGE_background_does_not_change_original_promotion_gate"]}}
    return public, private_events
