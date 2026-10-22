"""Pure, schema-checked aggregation for the bounded H/aux route audit.

Only scored per-cell rows enter this module. It never opens files, decodes
arrays, invokes a model, changes preprocessing, or chooses a checkpoint.
Pointwise prediction/label identity is the finalizer's separate obligation.
"""
from __future__ import annotations

from numbers import Integral

from scripts.autonomous_research_20261020 import reference_transfer_analysis as legacy

TASKS, SEEDS = legacy.TASKS, legacy.SEEDS
WINDOWS, METRICS = legacy.WINDOWS, legacy.METRICS
ARMS = ("I_H", "I_MR", "J_MR")
VIEWS = ("C_BASE", "C_FUSED", "S_BASE", "S_FUSED")
ROUTE_GROUPS = tuple(f"{arm}__{view}" for arm in ARMS for view in VIEWS)
BASELINES = ("H_STRONG", "H", "RIDGE")
GROUPS = (*ROUTE_GROUPS, *BASELINES)
CANDIDATES = ("I_MR", "J_MR")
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
AnalysisError = legacy.AnalysisError
need, mean, real = legacy._need, legacy._mean, legacy._real


def _validate(records, folds):
    folds, records = tuple(folds), tuple(records)
    need(len(folds) == 32, "EXACT_32_ROUTE_FOLDS_REQUIRED")
    fold_index = {}
    for fold in folds:
        need(isinstance(fold, dict), "ROUTE_FOLD_MAPPING_REQUIRED")
        fid, task, domain = (fold.get(k) for k in ("fold_id", "task", "held_domain"))
        need(isinstance(fid, str) and fid and fid not in fold_index, "DUPLICATE_ROUTE_FOLD")
        need(task in TASKS and isinstance(domain, str) and domain, "INVALID_ROUTE_TASK_DOMAIN")
        fold_index[fid] = fold
    need(all(sum(f["task"] == t for f in folds) == 8 and
             len({f["held_domain"] for f in folds if f["task"] == t}) == 8 for t in TASKS),
         "EIGHT_DISTINCT_HELD_DOMAINS_PER_TASK_REQUIRED")
    need(len({f["held_domain"] for f in folds}) == 10, "TEN_UNIQUE_ROUTE_DOMAINS_REQUIRED")
    expected = {(fid, g, s) for fid in fold_index for g in GROUPS
                for s in ((None,) if g == "RIDGE" else SEEDS)}
    need(len(records) == len(expected) == 928, "EXACT_928_ROUTE_AND_BACKGROUND_RECORDS_REQUIRED")
    parsed, reference, task_ids, global_domains = {}, {}, {}, {}
    for record in records:
        need(isinstance(record, dict), "ROUTE_RECORD_MAPPING_REQUIRED")
        fid, group, seed = (record.get(k) for k in ("fold_id", "group", "seed"))
        need(fid in fold_index and group in GROUPS, "UNREGISTERED_ROUTE_GROUP_OR_FOLD")
        need(seed is None if group == "RIDGE" else
             isinstance(seed, Integral) and not isinstance(seed, bool) and seed in SEEDS,
             "INVALID_ROUTE_SEED_OR_DUPLICATED_RIDGE")
        key = (fid, group, seed)
        need(key in expected and key not in parsed, "DUPLICATE_ROUTE_RECORD")
        fold = fold_index[fid]
        need(record.get("task") == fold["task"] and record.get("held_domain") == fold["held_domain"],
             "ROUTE_RECORD_FOLD_METADATA_CHANGED")
        if group in ROUTE_GROUPS:
            arm, view = group.split("__")
            need(record.get("arm") == arm and record.get("view") == view,
                 "ROUTE_ARM_VIEW_METADATA_CHANGED")
        rows = record.get("cells")
        need(isinstance(rows, (list, tuple)) and rows, "NONEMPTY_ROUTE_CELL_ROWS_REQUIRED")
        index = {}
        for row in rows:
            need(isinstance(row, dict), "ROUTE_CELL_ROW_MAPPING_REQUIRED")
            uid, domain, horizon = (row.get(k) for k in ("battery_id", "domain", "horizon"))
            need(isinstance(uid, str) and uid and domain == fold["held_domain"], "ROUTE_CELL_DOMAIN_CHANGED")
            need(horizon in WINDOWS and (uid, horizon) not in index, "DUPLICATE_OR_UNKNOWN_ROUTE_WINDOW")
            count = row.get("support")
            need(isinstance(count, Integral) and not isinstance(count, bool) and
                 0 <= count <= WINDOWS[horizon][1] - WINDOWS[horizon][0], "INVALID_ROUTE_SUPPORT")
            if count:
                need(all(real(row.get(m)) for m in METRICS), "NONFINITE_SUPPORTED_ROUTE_METRIC")
                need(all(row[m] >= 0 for m in METRICS if m not in ("bias", "cross_term")) and
                     row["negative_prediction_fraction"] <= 1, "INVALID_ROUTE_RISK_RANGE")
            else:
                need(all(row.get(m) is None for m in METRICS), "UNSUPPORTED_ROUTE_METRIC_MUST_BE_NULL")
            index[uid, horizon] = row
        ids = {uid for uid, _ in index}
        need(len(index) == len(ids) * len(WINDOWS), "INCOMPLETE_ROUTE_CELL_WINDOWS")
        for uid in ids:
            need(all(index[uid, h]["support"] <= index[uid, "full"]["support"] for h in WINDOWS),
                 "ROUTE_WINDOW_SUPPORT_EXCEEDS_FULL")
            tk = (fold["task"], uid)
            need(tk not in task_ids or task_ids[tk] == fid, "REPEATED_HELD_CELL_WITHIN_TASK")
            task_ids[tk] = fid
            need(uid not in global_domains or global_domains[uid] == fold["held_domain"],
                 "CROSS_TASK_CELL_DOMAIN_CHANGED")
            global_domains[uid] = fold["held_domain"]
        if isinstance(fold.get("roles", {}).get("held"), (list, tuple)):
            need(ids == set(fold["roles"]["held"]), "LOCKED_ROUTE_HELD_COHORT_CHANGED")
        if "role_counts" in fold:
            need(len(ids) == fold["role_counts"]["held"], "LOCKED_ROUTE_HELD_COUNT_CHANGED")
        support = {k: int(r["support"]) for k, r in index.items()}
        need(fid not in reference or support == reference[fid], "ROUTE_COHORT_OR_SUPPORT_MISMATCH")
        reference.setdefault(fid, support)
        parsed[key] = index
    need(set(parsed) == expected, "MISSING_ROUTE_RECORDS")
    # The runner independently verifies state/prediction equality at tH. Here
    # equal scored rows are an additional necessary check, not a replacement.
    for fid in fold_index:
        for seed in SEEDS:
            baseline = parsed[fid, "H_STRONG", seed]
            for group in ("I_H__C_BASE", "I_MR__C_BASE"):
                need(all(parsed[fid, group, seed][k].get(m) == baseline[k].get(m)
                         for k in baseline for m in ("support", *METRICS)),
                     "ISOLATED_COMMON_BASE_DIFFERS_FROM_MATCHED_H_STRONG")
    return fold_index, parsed, reference


def _comparison(audit, control, candidate, domains):
    return {
        "control": control, "candidate": candidate,
        "overall": {h: audit.compare(control, candidate, h) for h in WINDOWS},
        "by_task": {t: {h: audit.compare(control, candidate, h, task=t) for h in WINDOWS} for t in TASKS},
        "by_domain": {d: {h: audit.compare(control, candidate, h, domain=d) for h in WINDOWS} for d in domains},
        "by_seed": {str(s): {h: audit.compare(control, candidate, h, seed=s) for h in WINDOWS} for s in SEEDS},
    }


def _risk_difference(audit, left, right, horizon, **scope):
    """Return Risk(left)-Risk(right); this is an algebraic functional contrast."""
    a, b = audit.aggregate(left, horizon, **scope), audit.aggregate(right, horizon, **scope)
    return {**{m: a[m] - b[m] if a[m] is not None and b[m] is not None else None for m in METRICS},
            "left": left, "right": right,
            "complete_fold_seed_support": a["complete_fold_seed_support"] and b["complete_fold_seed_support"]}


def _functional_contrasts(audit, domains):
    def one(h, **scope):
        d = _risk_difference(audit, "J_MR__C_BASE", "H_STRONG", h, **scope)
        s = _risk_difference(audit, "J_MR__C_FUSED", "J_MR__C_BASE", h, **scope)
        total = _risk_difference(audit, "J_MR__C_FUSED", "H_STRONG", h, **scope)
        return {"d_J": d, "s_J": s, "total": total,
                "sum_minus_total": {m: d[m] + s[m] - total[m]
                                     if all(x[m] is not None for x in (d, s, total)) else None for m in METRICS}}
    return {
        "overall": {h: one(h) for h in WINDOWS},
        "by_task": {t: {h: one(h, task=t) for h in WINDOWS} for t in TASKS},
        "by_domain": {d: {h: one(h, domain=d) for h in WINDOWS} for d in domains},
        "by_seed": {str(s): {h: one(h, seed=s) for h in WINDOWS} for s in SEEDS},
        "definition": "same_common_tH_scalar_risk_differences; negative_favorable_for_nonnegative_risks; algebra_not_physical_attribution",
    }


def _candidate_gate(audit, arm, domains):
    candidate, controls = f"{arm}__S_FUSED", tuple(GATE_SPEC["controls"])
    checks = {"full_near_complete_all_candidate_control_fold_seeds": all(
        audit.aggregate(g, h)["complete_fold_seed_support"]
        for g in (candidate, *controls) for h in GATE_SPEC["required_complete_windows"])}
    per_seed = {}
    for seed in SEEDS:
        per_seed[str(seed)] = {}
        for control in controls:
            comparison = audit.compare(control, candidate, "full", seed=seed)
            b = audit.aggregate(control, "near_100_150", seed=seed)
            a = audit.aggregate(candidate, "near_100_150", seed=seed)
            gain = comparison["relative_mae_gain"]
            full_b, full_a = audit.aggregate(control, "full", seed=seed), audit.aggregate(candidate, "full", seed=seed)
            items = {
                "full_MAE_relative_gain_at_least_002": gain is not None and gain >= .02,
                "near_MAE_harm_at_most_002": b["mae"] is not None and a["mae"] is not None and a["mae"] <= b["mae"] * 1.02,
                "full_RMSE_not_worse": full_b["rmse"] is not None and full_a["rmse"] is not None and full_a["rmse"] <= full_b["rmse"],
            }
            checks.update({f"seed{seed}_vs_{control}_{name}": bool(value) for name, value in items.items()})
            per_seed[str(seed)][control] = {"checks": items, "full_comparison": comparison,
                                         "control_near_MAE": b["mae"], "candidate_near_MAE": a["mae"]}
    favorable = []
    domain_checks = {}
    for domain in domains:
        comparisons = {g: audit.compare(g, candidate, "full", domain=domain) for g in controls}
        good = all(v["complete_fold_seed_support"] and v["gain_mae"] is not None and v["gain_mae"] > 0
                   for v in comparisons.values())
        domain_checks[domain] = {"simultaneously_favorable": good, "comparisons": comparisons}
        if good:
            favorable.append(domain)
    checks["at_least_7_domains_simultaneously_better_than_both"] = len(favorable) >= 7
    fractions = {}
    for control in controls:
        item = audit.fraction(control, candidate, "full")
        fractions[control] = item
        value = item["fraction_task_fold_equal"]
        checks[f"paired_seed_mean_cell_improvement_at_least_055_vs_{control}"] = (
            item["folds_supported"] == item["folds_expected"] and value is not None and value >= .55)
    return {"candidate": arm, "view": "S_FUSED", "checks": checks,
            "all_checks_pass": all(checks.values()), "by_seed": per_seed,
            "domains": domain_checks, "simultaneously_favorable_domains": favorable,
            "favorable_distinct_domains": len(favorable), "paired_seed_mean_fractions": fractions}


def analyze(records, folds):
    fold_index, parsed, support = _validate(records, folds)
    audit = legacy._Audit(fold_index, parsed, support)
    domains = sorted({f["held_domain"] for f in fold_index.values()})
    overall = {g: {h: audit.aggregate(g, h) for h in WINDOWS} for g in GROUPS}
    by_task = {t: {g: {h: audit.aggregate(g, h, task=t) for h in WINDOWS} for g in GROUPS} for t in TASKS}
    by_domain = {d: {g: {h: audit.aggregate(g, h, domain=d) for h in WINDOWS} for g in GROUPS} for d in domains}
    by_seed = {g: {"NONE" if s is None else str(s): {h: audit.aggregate(g, h, seed=s) for h in WINDOWS}
                   for s in ((None,) if g == "RIDGE" else SEEDS)} for g in GROUPS}
    by_task_seed = {t: {g: {"NONE" if s is None else str(s): {
        h: audit.aggregate(g, h, task=t, seed=s) for h in WINDOWS}
        for s in ((None,) if g == "RIDGE" else SEEDS)} for g in GROUPS} for t in TASKS}
    mechanism_pairs = [(f"I_H__C_{v}", f"I_MR__C_{v}") for v in ("BASE", "FUSED")]
    mechanism_pairs += [(f"I_MR__C_{v}", f"J_MR__C_{v}") for v in ("BASE", "FUSED")]
    deployment_pairs = [(control, f"{arm}__S_FUSED") for arm in ARMS
                        for control in ("H_STRONG", "H", "RIDGE")]
    deployment_pairs += [("I_H__S_FUSED", f"{arm}__S_FUSED") for arm in CANDIDATES]
    comparisons = {f"{a}_vs_{b}": _comparison(audit, b, a, domains)
                   for b, a in (*mechanism_pairs, *deployment_pairs)}
    candidate_gates = {a: _candidate_gate(audit, a, domains) for a in CANDIDATES}
    eligible = [a for a, item in candidate_gates.items() if item["all_checks_pass"]]
    return {
        "schema": "H_AUX_ROUTE_AGGREGATES_V1", "overall": overall, "by_task": by_task,
        "by_domain": by_domain, "by_seed": by_seed, "by_task_seed": by_task_seed,
        "comparisons": comparisons, "common_functional_contrasts": _functional_contrasts(audit, domains),
        "gate": {"decision": "PASS_FUNCTIONAL_DIRECTION_SCREEN" if eligible else "STOP_H_AUX_ROUTE_DIRECTION",
                 "all_checks_pass": bool(eligible), "eligible_candidates": eligible,
                 "candidates": candidate_gates, "spec": GATE_SPEC,
                 "scope": "one_candidate_all_gates; engineering_screen_not_significance_or_novelty"},
        "support": {"folds": 32, "tasks": 4, "distinct_held_domains": 10,
                    "new_fit_units": 192, "route_scored_views": 768, "reused_H_STRONG_records": 64,
                    "background_H_records": 64, "background_RIDGE_records": 32, "total_records": len(parsed),
                    "ridge_seed_duplication": False, "pointwise_mask_identity_verified_by_this_module": False,
                    "isolated_common_base_scored_rows_equal_matched_old_H_STRONG": True},
        "definitions": {"macro_risk_order": "cell_then_fold_then_task_then_seed; RIDGE_has_no_seed",
                        "cell_fraction": "same_fold_cell_seed_mean_risk_then_strict_indicator_then_equal_fold_task",
                        "rmse": "macro_mean_of_cell_RMSE_not_sqrt_macro_MSE",
                        "window_decomposition": "full_cell_bias_retained_cross_term_kept",
                        "common_vs_selected": "never_mix_tH_functional_views_with_own_fused_selected_deployment",
                        "limitations": ["C_operating_capacity_proxy", "historical_exposure_retained",
                                        "no_J_H_so_no_MR_specific_feedback_claim", "M_and_R_not_separated",
                                        "functional_risk_differences_not_physical_damage_or_old416_attribution"]},
    }
