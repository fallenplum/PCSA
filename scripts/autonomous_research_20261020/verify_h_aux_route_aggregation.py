"""Independent flat-weight verification of already-scored H/aux cell risks.

Standard library only: no production analysis/scorer/model import and no array,
target, prediction, scaler or checkpoint reader. CLI has no path override. The
additional verifier lock is independent of the immutable scientific lock.
Actual records may be decoded only after COMPLETE finalization and all opaque
hash/publication gates. This verifies aggregation, not pointwise errors/labels.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "h_aux_route_audit_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
VERIFIER_RELATIVE_PATH = "scripts/autonomous_research_20261020/verify_h_aux_route_aggregation.py"
TEST_RELATIVE_PATH = "tests/test_h_aux_route_aggregation_recompute.py"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407)
ARMS = ("I_H", "I_MR", "J_MR")
VIEWS = ("C_BASE", "C_FUSED", "S_BASE", "S_FUSED")
ROUTE_GROUPS = tuple(f"{arm}__{view}" for arm in ARMS for view in VIEWS)
GROUPS = (*ROUTE_GROUPS, "H_STRONG", "H", "RIDGE")
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150),
           "100_200": (100, 200), "100_300": (100, 300),
           "100_500": (100, 500), "500_5000": (500, 5000),
           **{f"tau{t}": (99+t, 100+t) for t in (50, 100, 200, 400)}}
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse",
           "residual_mse", "cross_term", "negative_prediction_fraction")
GATE_SPEC = {
    "candidate_views": "own_fused_source_selected_S_FUSED_only",
    "controls": ["H_STRONG", "I_H__S_FUSED"],
    "per_seed_full_relative_MAE_gain_minimum": .02,
    "distinct_domains_simultaneously_better_than_both_controls_minimum": 7,
    "distinct_domains_registered": 10,
    "seed_mean_paired_cell_fraction_minimum_each_control": .55,
    "per_seed_near_relative_MAE_harm_maximum_each_control": .02,
    "per_seed_full_RMSE_harm_allowed": 0.,
    "same_candidate_must_pass_all_checks": True,
    "required_complete_windows": ["full", "near_100_150"],
}
DERIVED_FIELDS = ("schema", "overall", "by_task", "by_domain", "by_seed", "by_task_seed",
                  "comparisons", "common_functional_contrasts", "gate", "support")
RECORD_FIELDS = ("fold_id", "task", "held_domain", "group", "seed", "cells", "summary",
                 "arm", "view", "epoch", "provenance")
CELL_FIELDS = ("battery_id", "domain", "horizon", "support", *METRICS)
OUTPUT_ALIASES = ("RESULTS.json", "GATE_DECISION.json", "INDEPENDENT_RECOMPUTATION.json",
                  "SUMMARY.csv", "BY_TASK.csv", "BY_DOMAIN.csv", "BY_TASK_SEED.csv",
                  "COMPARISONS.csv", "FUNCTIONAL_CONTRASTS.csv", "report/RESULTS_REPORT.md")
ABS_TOL = REL_TOL = 1e-12


class VerificationError(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise VerificationError(code)


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def relative_gain(control, candidate):
    if control is None or candidate is None:
        return None
    return (control-candidate)/control if control else (0. if candidate == 0 else None)


def _index(records, folds):
    require(isinstance(records, (list, tuple)) and len(records) == 928, "EXPECTED_928_CELL_METRIC_RECORDS")
    if folds is None:
        metadata = {}
        for record in records:
            require(isinstance(record, dict), "RECORD_MAPPING_REQUIRED")
            row = {key: record.get(key) for key in ("fold_id", "task", "held_domain")}
            fid = row["fold_id"]
            require(isinstance(fid, str) and fid and (fid not in metadata or metadata[fid] == row),
                    "FOLD_METADATA_CONFLICT")
            metadata[fid] = row
        folds = list(metadata.values())
    require(isinstance(folds, (list, tuple)) and len(folds) == 32 and
            all(isinstance(f, dict) for f in folds), "EXPECTED_32_FOLD_MAPPINGS")
    foldmap = {f.get("fold_id"): f for f in folds}
    require(len(foldmap) == 32 and all(isinstance(fid, str) and fid for fid in foldmap), "FOLD_IDS_CHANGED")
    require(all(f.get("task") in TASKS and isinstance(f.get("held_domain"), str) and f["held_domain"]
                for f in folds), "FOLD_TASK_DOMAIN_CHANGED")
    for task in TASKS:
        domains = [f["held_domain"] for f in folds if f["task"] == task]
        require(len(domains) == len(set(domains)) == 8, "EXPECTED_EIGHT_DOMAINS_PER_TASK")
    require(len({f["held_domain"] for f in folds}) == 10, "EXPECTED_TEN_UNIQUE_DOMAINS")
    expected = {(fid, group, seed) for fid in foldmap for group in GROUPS
                for seed in ((None,) if group == "RIDGE" else SEEDS)}
    tables, supports, task_cell, cell_domain = {}, {}, {}, {}
    for record in records:
        require(set(record) <= set(RECORD_FIELDS), "UNKNOWN_RECORD_FIELD_OR_ARRAY_PRODUCT")
        fid, group, seed = (record.get(k) for k in ("fold_id", "group", "seed"))
        require(fid in foldmap and group in GROUPS and
                (seed is None if group == "RIDGE" else
                 isinstance(seed, Integral) and not isinstance(seed, bool) and seed in SEEDS),
                "UNREGISTERED_RECORD_OR_RIDGE_SEED")
        key = fid, group, seed
        require(key in expected and key not in tables, "DUPLICATE_RECORD")
        meta = foldmap[fid]
        require(record.get("task") == meta["task"] and record.get("held_domain") == meta["held_domain"],
                "RECORD_FOLD_METADATA_CHANGED")
        if group in ROUTE_GROUPS:
            arm, view = group.split("__")
            require(record.get("arm") == arm and record.get("view") == view, "ROUTE_ARM_VIEW_CHANGED")
        rows = record.get("cells")
        require(isinstance(rows, (list, tuple)) and rows, "NONEMPTY_CELL_ROWS_REQUIRED")
        table = {}
        for row in rows:
            require(isinstance(row, dict) and set(row) <= set(CELL_FIELDS), "UNKNOWN_CELL_FIELD_OR_ARRAY")
            uid, window = row.get("battery_id"), row.get("horizon")
            require(isinstance(uid, str) and uid and window in WINDOWS and
                    row.get("domain") == meta["held_domain"] and (uid, window) not in table,
                    "CELL_WINDOW_IDENTITY_CHANGED")
            support = row.get("support")
            require(isinstance(support, Integral) and not isinstance(support, bool) and
                    0 <= support <= WINDOWS[window][1]-WINDOWS[window][0], "INVALID_CELL_SUPPORT")
            if support:
                require(all(finite(row.get(m)) for m in METRICS), "NONFINITE_SUPPORTED_RISK")
                require(all(row[m] >= 0 for m in METRICS if m not in ("bias", "cross_term")) and
                        row["negative_prediction_fraction"] <= 1, "INVALID_RISK_RANGE")
            else:
                require(all(row.get(m) is None for m in METRICS), "UNSUPPORTED_RISK_MUST_BE_NULL")
            table[uid, window] = row
        ids = {uid for uid, _ in table}
        require(set(table) == {(uid, w) for uid in ids for w in WINDOWS}, "INCOMPLETE_CELL_WINDOWS")
        for uid in ids:
            require(all(table[uid, w]["support"] <= table[uid, "full"]["support"] for w in WINDOWS),
                    "WINDOW_SUPPORT_EXCEEDS_FULL")
            tk = meta["task"], uid
            require(tk not in task_cell or task_cell[tk] == fid, "CELL_REPEATED_WITHIN_TASK")
            require(uid not in cell_domain or cell_domain[uid] == meta["held_domain"], "CELL_DOMAIN_CHANGED")
            task_cell[tk], cell_domain[uid] = fid, meta["held_domain"]
        if isinstance(meta.get("roles", {}).get("held"), (list, tuple)):
            require(ids == set(meta["roles"]["held"]), "REGISTERED_HELD_COHORT_CHANGED")
        if "role_counts" in meta:
            require(len(ids) == meta["role_counts"]["held"], "REGISTERED_HELD_COUNT_CHANGED")
        countmap = {key: int(row["support"]) for key, row in table.items()}
        require(fid not in supports or countmap == supports[fid], "PAIRED_SUPPORT_COUNTS_CHANGED")
        supports[fid] = countmap
        tables[key] = table
    require(set(tables) == expected, "MISSING_MODEL_FOLD_SEED")
    for fid in foldmap:
        for seed in SEEDS:
            baseline = tables[fid, "H_STRONG", seed]
            for group in ("I_H__C_BASE", "I_MR__C_BASE"):
                require(all(tables[fid, group, seed][key].get(m) == baseline[key].get(m)
                            for key in baseline for m in ("support", *METRICS)),
                        "ISOLATED_COMMON_BASE_NOT_MATCHED_OLD_STRONG")
    return foldmap, tables, supports


def recompute(records, folds=None):
    """Pure flat-cell weights and fsum; does not certify pointwise mask identity.

    Nine risks are means of the supplied cell risks, including RMSE itself.
    Empty windows drop unsupported folds/tasks exactly as registered; complete
    support is separately required by the fixed full/near candidate gates.
    """
    foldmap, tables, supports = _index(records, folds)
    all_fids = sorted(foldmap)
    domains = sorted({f["held_domain"] for f in foldmap.values()})
    cache, weight_cache = {}, {}

    def seeds_of(group):
        return (None,) if group == "RIDGE" else SEEDS

    def selected(task=None, domain=None):
        return tuple(fid for fid in all_fids if (task is None or foldmap[fid]["task"] == task)
                     and (domain is None or foldmap[fid]["held_domain"] == domain))

    def flat_weights(fids, window):
        token = fids, window
        if token not in weight_cache:
            surviving = defaultdict(dict)
            for fid in fids:
                ids = sorted(uid for uid, w in supports[fid] if w == window and supports[fid][uid, w] > 0)
                if ids:
                    surviving[foldmap[fid]["task"]][fid] = ids
            # A cell's complete task/fold/cell weight is written explicitly.
            weight_cache[token] = tuple((fid, uid, 1./(len(surviving)*len(taskfolds)*len(ids)))
                                        for taskfolds in surviving.values()
                                        for fid, ids in taskfolds.items() for uid in ids)
        return weight_cache[token]

    def aggregate(group, window, *, task=None, domain=None, seed="ALL"):
        token = group, window, task, domain, seed
        if token not in cache:
            fids = selected(task, domain)
            seeds = seeds_of(group) if seed == "ALL" else (seed,)
            require(all((fid, group, s) in tables for fid in fids for s in seeds), "INVALID_AGGREGATION_SEED")
            flat = flat_weights(fids, window)
            risk = {m: math.fsum(weight*float(tables[fid, group, s][uid, window][m])/len(seeds)
                                 for fid, uid, weight in flat for s in seeds) if flat else None
                    for m in METRICS}
            cohort = {(fid, uid) for fid in fids for uid, w in supports[fid] if w == window}
            scored = {(fid, uid) for fid, uid in cohort if supports[fid][uid, window] > 0}
            supported_folds = len({fid for fid, _ in scored})
            cache[token] = {**risk, "folds_expected": len(fids), "folds_supported": supported_folds,
                "record_risks_expected": len(fids)*len(seeds),
                "record_risks_supported": supported_folds*len(seeds),
                "complete_fold_seed_support": supported_folds == len(fids),
                "cohort_battery_occurrences": len(cohort), "supported_battery_occurrences": len(scored),
                "unsupported_battery_occurrences": len(cohort)-len(scored),
                "distinct_supported_batteries": len({uid for _, uid in scored}),
                "points_without_seed_duplication": sum(supports[fid][uid, window] for fid, uid in scored)}
        return cache[token]

    def fraction(control, candidate, window, *, task=None, domain=None):
        fids = selected(task, domain)
        flat = flat_weights(fids, window)
        improved, weighted_indicators = 0, []
        for fid, uid, weight in flat:
            # Average two risks, not predictions and not two indicators.
            means = {g: math.fsum(float(tables[fid, g, s][uid, window]["mae"])
                                  for s in seeds_of(g))/len(seeds_of(g)) for g in (control, candidate)}
            better = means[candidate] < means[control]
            improved += int(better)
            weighted_indicators.append(weight*int(better))
        return {"fraction_task_fold_equal": math.fsum(weighted_indicators) if flat else None,
                "improved_battery_occurrences": improved, "paired_battery_occurrences": len(flat),
                "folds_supported": len({fid for fid, _, _ in flat}), "folds_expected": len(fids),
                "risk_unit": "same_fold_battery_seed_mean_MAE_before_indicator; ties_not_improved"}

    def comparison(control, candidate, window, *, task=None, domain=None, seed="ALL"):
        before = aggregate(control, window, task=task, domain=domain, seed=None if control == "RIDGE" else seed)
        after = aggregate(candidate, window, task=task, domain=domain, seed=None if candidate == "RIDGE" else seed)
        value = {"control_mae": before["mae"], "candidate_mae": after["mae"],
                 "relative_mae_gain": relative_gain(before["mae"], after["mae"]),
                 "complete_fold_seed_support": before["complete_fold_seed_support"] and after["complete_fold_seed_support"],
                 **{"gain_"+m: before[m]-after[m] if before[m] is not None and after[m] is not None else None
                    for m in METRICS}}
        if seed == "ALL":
            value["paired_seed_mean"] = fraction(control, candidate, window, task=task, domain=domain)
        else:
            value.update(control_seed=None if control == "RIDGE" else seed,
                         candidate_seed=None if candidate == "RIDGE" else seed)
        return value

    def whole_comparison(control, candidate):
        return {"control": control, "candidate": candidate,
                "overall": {h: comparison(control, candidate, h) for h in WINDOWS},
                "by_task": {t: {h: comparison(control, candidate, h, task=t) for h in WINDOWS} for t in TASKS},
                "by_domain": {d: {h: comparison(control, candidate, h, domain=d) for h in WINDOWS} for d in domains},
                "by_seed": {str(s): {h: comparison(control, candidate, h, seed=s) for h in WINDOWS} for s in SEEDS}}

    def functional(horizon, **scope):
        def difference(left, right):
            left_risk, right_risk = aggregate(left, horizon, **scope), aggregate(right, horizon, **scope)
            return {**{m: left_risk[m]-right_risk[m] if left_risk[m] is not None and right_risk[m] is not None else None
                       for m in METRICS}, "left": left, "right": right,
                    "complete_fold_seed_support": left_risk["complete_fold_seed_support"] and right_risk["complete_fold_seed_support"]}
        d = difference("J_MR__C_BASE", "H_STRONG")
        s = difference("J_MR__C_FUSED", "J_MR__C_BASE")
        total = difference("J_MR__C_FUSED", "H_STRONG")
        return {"d_J": d, "s_J": s, "total": total,
                "sum_minus_total": {m: d[m]+s[m]-total[m] if all(v[m] is not None for v in (d, s, total)) else None
                                    for m in METRICS}}

    def candidate_gate(arm):
        candidate = arm+"__S_FUSED"
        controls = ("H_STRONG", "I_H__S_FUSED")
        checks = {"full_near_complete_all_candidate_control_fold_seeds": all(
            aggregate(g, h)["complete_fold_seed_support"] for g in (candidate, *controls)
            for h in ("full", "near_100_150"))}
        per_seed = {}
        for seed in SEEDS:
            per_seed[str(seed)] = {}
            for control in controls:
                full_compare = comparison(control, candidate, "full", seed=seed)
                b, a = aggregate(control, "near_100_150", seed=seed), aggregate(candidate, "near_100_150", seed=seed)
                bf, af = aggregate(control, "full", seed=seed), aggregate(candidate, "full", seed=seed)
                gain = full_compare["relative_mae_gain"]
                items = {"full_MAE_relative_gain_at_least_002": gain is not None and gain >= .02,
                         "near_MAE_harm_at_most_002": b["mae"] is not None and a["mae"] is not None and a["mae"] <= b["mae"]*1.02,
                         "full_RMSE_not_worse": bf["rmse"] is not None and af["rmse"] is not None and af["rmse"] <= bf["rmse"]}
                checks.update({f"seed{seed}_vs_{control}_{name}": bool(ok) for name, ok in items.items()})
                per_seed[str(seed)][control] = {"checks": items, "full_comparison": full_compare,
                                               "control_near_MAE": b["mae"], "candidate_near_MAE": a["mae"]}
        favorable, per_domain = [], {}
        for domain in domains:
            comparisons = {g: comparison(g, candidate, "full", domain=domain) for g in controls}
            better = all(v["complete_fold_seed_support"] and v["gain_mae"] is not None and v["gain_mae"] > 0
                         for v in comparisons.values())
            per_domain[domain] = {"simultaneously_favorable": better, "comparisons": comparisons}
            if better:
                favorable.append(domain)
        checks["at_least_7_domains_simultaneously_better_than_both"] = len(favorable) >= 7
        fractions = {}
        for control in controls:
            item = fraction(control, candidate, "full")
            fractions[control] = item
            value = item["fraction_task_fold_equal"]
            checks[f"paired_seed_mean_cell_improvement_at_least_055_vs_{control}"] = (
                item["folds_supported"] == item["folds_expected"] and value is not None and value >= .55)
        return {"candidate": arm, "view": "S_FUSED", "checks": checks,
                "all_checks_pass": all(checks.values()), "by_seed": per_seed,
                "domains": per_domain, "simultaneously_favorable_domains": favorable,
                "favorable_distinct_domains": len(favorable), "paired_seed_mean_fractions": fractions}

    pairs = [(f"I_H__C_{v}", f"I_MR__C_{v}") for v in ("BASE", "FUSED")]
    pairs += [(f"I_MR__C_{v}", f"J_MR__C_{v}") for v in ("BASE", "FUSED")]
    pairs += [(control, f"{arm}__S_FUSED") for arm in ARMS for control in ("H_STRONG", "H", "RIDGE")]
    pairs += [("I_H__S_FUSED", f"{arm}__S_FUSED") for arm in ("I_MR", "J_MR")]
    candidate_gates = {arm: candidate_gate(arm) for arm in ("I_MR", "J_MR")}
    eligible = [arm for arm, item in candidate_gates.items() if item["all_checks_pass"]]
    return {
        "schema": "H_AUX_ROUTE_AGGREGATES_V1",
        "overall": {g: {h: aggregate(g, h) for h in WINDOWS} for g in GROUPS},
        "by_task": {t: {g: {h: aggregate(g, h, task=t) for h in WINDOWS} for g in GROUPS} for t in TASKS},
        "by_domain": {d: {g: {h: aggregate(g, h, domain=d) for h in WINDOWS} for g in GROUPS} for d in domains},
        "by_seed": {g: {"NONE" if s is None else str(s): {h: aggregate(g, h, seed=s) for h in WINDOWS}
                        for s in seeds_of(g)} for g in GROUPS},
        "by_task_seed": {t: {g: {"NONE" if s is None else str(s): {
            h: aggregate(g, h, task=t, seed=s) for h in WINDOWS} for s in seeds_of(g)} for g in GROUPS} for t in TASKS},
        "comparisons": {f"{candidate}_vs_{control}": whole_comparison(control, candidate) for control, candidate in pairs},
        "common_functional_contrasts": {
            "overall": {h: functional(h) for h in WINDOWS},
            "by_task": {t: {h: functional(h, task=t) for h in WINDOWS} for t in TASKS},
            "by_domain": {d: {h: functional(h, domain=d) for h in WINDOWS} for d in domains},
            "by_seed": {str(s): {h: functional(h, seed=s) for h in WINDOWS} for s in SEEDS},
            "definition": "same_common_tH_scalar_risk_differences; negative_favorable_for_nonnegative_risks; algebra_not_physical_attribution"},
        "gate": {"decision": "PASS_FUNCTIONAL_DIRECTION_SCREEN" if eligible else "STOP_H_AUX_ROUTE_DIRECTION",
                 "all_checks_pass": bool(eligible), "eligible_candidates": eligible, "candidates": candidate_gates,
                 "spec": {k: list(v) if isinstance(v, list) else v for k, v in GATE_SPEC.items()},
                 "scope": "one_candidate_all_gates; engineering_screen_not_significance_or_novelty"},
        "support": {"folds": 32, "tasks": 4, "distinct_held_domains": 10,
                    "new_fit_units": 192, "route_scored_views": 768, "reused_H_STRONG_records": 64,
                    "background_H_records": 64, "background_RIDGE_records": 32, "total_records": 928,
                    "ridge_seed_duplication": False, "pointwise_mask_identity_verified_by_this_module": False,
                    "isolated_common_base_scored_rows_equal_matched_old_H_STRONG": True},
    }


def compare_recomputed(recomputed, saved):
    """All derived leaves, strict schemas/support/gates, float tolerance 1e-12."""
    require(set(recomputed) == set(DERIVED_FIELDS), "UNEXPECTED_RECOMPUTATION_SCOPE")
    counts = {"compared_fields": 0, "numeric_fields": 0, "maximum_absolute_difference": 0.}
    def visit(expected, actual, *, top=False):
        if isinstance(expected, dict):
            require(isinstance(actual, dict) and (set(expected) <= set(actual) if top else set(expected) == set(actual)),
                    "AGGREGATION_SCHEMA_MISMATCH")
            for key in expected:
                visit(expected[key], actual[key])
        elif isinstance(expected, list):
            require(isinstance(actual, list) and len(actual) == len(expected), "AGGREGATION_LIST_MISMATCH")
            for left, right in zip(expected, actual):
                visit(left, right)
        else:
            counts["compared_fields"] += 1
            if expected is None or isinstance(expected, (bool, int, str)):
                require(type(actual) is type(expected) and actual == expected, "EXACT_SUPPORT_GATE_OR_METADATA_MISMATCH")
            else:
                require(finite(expected) and finite(actual), "NONFINITE_SAVED_AGGREGATE")
                difference = abs(float(expected)-float(actual))
                counts["numeric_fields"] += 1
                counts["maximum_absolute_difference"] = max(counts["maximum_absolute_difference"], difference)
                require(math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL), "NUMERIC_AGGREGATION_MISMATCH")
    visit(recomputed, saved, top=True)
    return counts


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _hex(value, size=64):
    return isinstance(value, str) and len(value) == size and all(c in "0123456789abcdef" for c in value)


def extra_lock_payload(scientific_lock_sha256, verifier_sha256, test_sha256):
    """Pure metadata proposal; does not read/write or freeze a real lock."""
    require(all(_hex(value) for value in (scientific_lock_sha256, verifier_sha256, test_sha256)), "INVALID_LOCK_HASH")
    return {"schema": "H_AUX_ROUTE_AGGREGATION_VERIFICATION_LOCK_V1",
            "status": "FROZEN_POSTFINALIZATION_CELL_AGGREGATION_VERIFIER",
            "scientific_lock_sha256": scientific_lock_sha256,
            "code_sha256": {VERIFIER_RELATIVE_PATH: verifier_sha256, TEST_RELATIVE_PATH: test_sha256},
            "allowed_inputs": {
                "public": ["EXECUTION_LOCK.json", "FINALIZATION_DONE.json", "SOURCE_COMPLETION.json",
                           "RESULTS.json", "GATE_DECISION.json", "AGGREGATION_VERIFICATION_LOCK.json"],
                "private": ["HELD_CELL_RECORDS.json", "SOURCE_COMPLETION_PUBLICATION.json",
                            "AGGREGATION_VERIFICATION_LOCK_PUBLICATION.json"],
                "opaque_done_bound_output_aliases": list(OUTPUT_ALIASES),
                "opaque_code_hash_inputs": [VERIFIER_RELATIVE_PATH, TEST_RELATIVE_PATH]},
            "own_output_existence_guards": ["public/AGGREGATION_VERIFICATION.json",
                                            "private/aggregation_verification/CLAIM.json"],
            "own_private_output_hashed_after_write": "aggregation_verification/AUDITED_SCOPE.json",
            "done_bound_output_aliases": list(OUTPUT_ALIASES),
            "allowed_result_fields": list(DERIVED_FIELDS), "allowed_record_fields": list(RECORD_FIELDS),
            "allowed_cell_fields": list(CELL_FIELDS),
            "public_output": "AGGREGATION_VERIFICATION.json",
            "private_output_directory": "aggregation_verification",
            "absolute_tolerance": ABS_TOL, "relative_tolerance": REL_TOL,
            "function": "second_flat_weight_aggregation_of_frozen_cell_metrics_only",
            "model_fits": 0, "model_forwards": 0, "optimizer_steps": 0,
            "target_prediction_arrays_or_weights_decoded": 0}


def _write_exclusive(path, payload):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def verify_saved():
    """Fixed roots/aliases only. Never call before real finalization completes."""
    output = PUBLIC / "AGGREGATION_VERIFICATION.json"
    audit_dir = PRIVATE / "aggregation_verification"
    require(not output.exists() and not (audit_dir/"CLAIM.json").exists(), "ONE_SHOT_AGGREGATION_VERIFICATION_NO_RETRY")
    # Status gate precedes reading result, gate, or scored cell-risk contents.
    done_path = PUBLIC / "FINALIZATION_DONE.json"
    done = _read(done_path)
    require(done.get("status") == "COMPLETE" and done.get("stage") == NAME, "COMPLETE_NEW_FINALIZATION_REQUIRED")
    lock_path = PUBLIC / "EXECUTION_LOCK.json"
    verifier_lock_path = PUBLIC / "AGGREGATION_VERIFICATION_LOCK.json"
    supplementary = _read(verifier_lock_path)
    expected_code = {VERIFIER_RELATIVE_PATH: _sha(ROOT/VERIFIER_RELATIVE_PATH),
                     TEST_RELATIVE_PATH: _sha(ROOT/TEST_RELATIVE_PATH)}
    scientific_sha = _sha(lock_path)
    require(supplementary == extra_lock_payload(scientific_sha, expected_code[VERIFIER_RELATIVE_PATH],
                                                expected_code[TEST_RELATIVE_PATH]), "EXTRA_VERIFIER_LOCK_CHANGED")
    publication_path = PRIVATE / "AGGREGATION_VERIFICATION_LOCK_PUBLICATION.json"
    publication = _read(publication_path)
    require(publication.get("sha256") == _sha(verifier_lock_path) and _hex(publication.get("remote_head"), 40),
            "PUBLISHED_VERIFIER_LOCK_REQUIRED")
    scientific = _read(lock_path)
    require(scientific.get("schema") == "H_AUX_ROUTE_AUDIT_EXECUTION_LOCK_V1" and
            scientific.get("status") == "FROZEN_H_AUX_ROUTE_SOURCE_FUNCTION_AUDIT" and
            done.get("lock_sha256") == scientific_sha, "SCIENTIFIC_FINALIZATION_LOCK_CHANGED")
    outputs = done.get("output_sha256", {})
    require(set(outputs) == set(OUTPUT_ALIASES), "UNREGISTERED_SCIENTIFIC_OUTPUT_ALIAS")
    output_paths = {name: REPORT/"RESULTS_REPORT.md" if name == "report/RESULTS_REPORT.md" else PUBLIC/name
                    for name in OUTPUT_ALIASES}
    require(all(_hex(outputs[name]) and _sha(path) == outputs[name] for name, path in output_paths.items()),
            "FINALIZATION_BOUND_OUTPUT_CHANGED")
    source_completion_path = PUBLIC / "SOURCE_COMPLETION.json"
    completion_sha = _sha(source_completion_path)
    require(done.get("source_completion_sha256") == completion_sha, "SOURCE_COMPLETION_IDENTITY_CHANGED")
    completion = _read(source_completion_path)
    require(completion.get("status") == "COMPLETE_192_NEW_64_REUSED_UNSCORED" and
            completion.get("lock_sha256") == scientific_sha and completion.get("completed_new_fits") == 192 and
            completion.get("reused_H_STRONG_fits") == 64, "SOURCE_COMPLETION_ACCOUNTING_CHANGED")
    source_publication_path = PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json"
    source_publication = _read(source_publication_path)
    require(source_publication.get("sha256") == completion_sha and _hex(source_publication.get("remote_head"), 40),
            "PUBLISHED_SOURCE_COMPLETION_REQUIRED")
    units = scientific.get("units", [])
    require(isinstance(units, list) and len(units) == 192, "SCIENTIFIC_UNIT_COUNT_CHANGED")
    folds = {}
    for unit in units:
        meta = {key: unit.get(key) for key in ("fold_id", "task", "held_domain")}
        fid = meta["fold_id"]
        require(isinstance(fid, str) and (fid not in folds or folds[fid] == meta), "SCIENTIFIC_FOLD_METADATA_CHANGED")
        folds[fid] = meta
    records_path = PRIVATE / "HELD_CELL_RECORDS.json"
    records_sha = _sha(records_path)
    require(_hex(done.get("private_cell_records_sha256")) and records_sha == done["private_cell_records_sha256"],
            "FINALIZATION_BOUND_CELL_RECORDS_CHANGED")
    result_path, gate_path = PUBLIC/"RESULTS.json", PUBLIC/"GATE_DECISION.json"
    result, gate = _read(result_path), _read(gate_path)
    require(result.get("lock_sha256") == scientific_sha and result.get("source_completion_sha256") == completion_sha and
            result.get("gate") == gate and done.get("decision") == gate.get("decision"), "RESULT_GATE_FINALIZATION_CHANGED")
    audit_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = {"scientific_lock": scientific_sha, "additional_verifier_lock": _sha(verifier_lock_path),
                    "verifier_lock_publication": _sha(publication_path), "finalization_done": _sha(done_path),
                    "source_completion": completion_sha, "source_completion_publication": _sha(source_publication_path),
                    "cell_records": records_sha, "results": outputs["RESULTS.json"], "gate": outputs["GATE_DECISION.json"]}
    _write_exclusive(audit_dir/"CLAIM.json", {"schema": "H_AUX_ROUTE_AGGREGATION_VERIFICATION_CLAIM_V1",
                     "one_shot": True, "input_sha256": input_hashes, "code_sha256": expected_code})
    try:
        records = _read(records_path)
        rebuilt = recompute(records, list(folds.values()))
        counts = compare_recomputed(rebuilt, result)
        # The public standalone gate is separately tied to the recomputed gate.
        require(rebuilt["gate"]["decision"] == gate["decision"], "RECOMPUTED_GATE_DECISION_CHANGED")
        require(_sha(records_path) == records_sha and _sha(done_path) == input_hashes["finalization_done"] and
                _sha(lock_path) == scientific_sha and _sha(verifier_lock_path) == input_hashes["additional_verifier_lock"] and
                all(_sha(path) == outputs[name] for name, path in output_paths.items()) and
                _sha(source_completion_path) == completion_sha and
                _sha(publication_path) == input_hashes["verifier_lock_publication"] and
                _sha(source_publication_path) == input_hashes["source_completion_publication"],
                "AGGREGATION_INPUT_CHANGED_DURING_VERIFICATION")
        scope = {"status": "PASS", "input_sha256": input_hashes, "code_sha256": expected_code,
                 "record_fields_read": list(RECORD_FIELDS), "cell_fields_read": list(CELL_FIELDS),
                 "derived_fields_checked": list(DERIVED_FIELDS), "done_bound_output_aliases": list(OUTPUT_ALIASES),
                 "statistics": counts, "records": len(records), "risk_metrics": list(METRICS), "windows": list(WINDOWS),
                 "aggregate_levels": ["overall", "by_task", "by_domain", "by_seed", "by_task_seed"],
                 "predeclared_comparisons": 15, "candidate_gates": 2, "ridge_records": 32,
                 "pointwise_errors_labels_and_model_predictions_recomputed": False,
                 "execution_ledger_and_explanatory_definitions_recomputed": False,
                 "new_metrics_thresholds_selection_or_diagnostics": False,
                 "model_fits": 0, "model_forwards": 0, "optimizer_steps": 0,
                 "target_or_prediction_arrays_decoded": 0, "model_weights_decoded": 0}
        _write_exclusive(audit_dir/"AUDITED_SCOPE.json", scope)
        receipt = {"schema": "H_AUX_ROUTE_AGGREGATION_VERIFICATION_V1", "status": "PASS", **counts,
                   "records": 928, "new_scored_prediction_views": 832,
                   "new_route_prediction_views": 768, "rescored_old_H_STRONG_prediction_views": 64,
                   "new_scored_prediction_views_meaning": "scoring_actions_in_new_stage_not_new_models_or_fits",
                   "reused_background_records": 96,
                   "groups": 15, "folds": 32, "tasks": 4, "unique_held_domains": 10, "windows": 10, "risk_metrics": 9,
                   "aggregate_levels": 5, "predeclared_comparisons": 15, "candidate_gates": 2,
                   "common_functional_d_s_total_and_sum_checked": True,
                   "seed_risk_means_before_cell_improvement_indicators_checked": True,
                   "ridge_has_one_None_seed": True, "all_derived_fields_checked": list(DERIVED_FIELDS),
                   "input_sha256": input_hashes, "code_sha256": expected_code,
                   "private_audited_scope_sha256": _sha(audit_dir/"AUDITED_SCOPE.json"),
                   "model_fits": 0, "model_forwards": 0, "optimizer_steps": 0,
                   "target_or_prediction_arrays_decoded": 0, "model_weights_decoded": 0,
                   "scope": "second_flat_weight_fsum_aggregation_of_saved_cell_risks_not_pointwise_metric_or_label_regeneration",
                   "execution_accounting_and_explanatory_definitions_recomputed": False}
        _write_exclusive(output, receipt)
        return receipt
    except BaseException as error:
        _write_exclusive(audit_dir/"FAILURE.json", {"status": "FAILED_NO_AUTOMATIC_RETRY",
                         "error_type": type(error).__name__, "input_sha256": input_hashes,
                         "model_fits": 0, "model_forwards": 0, "optimizer_steps": 0,
                         "target_or_prediction_arrays_decoded": 0})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify",))
    parser.parse_args()
    receipt = verify_saved()
    print(json.dumps({key: receipt[key] for key in ("status", "compared_fields", "maximum_absolute_difference")}))
