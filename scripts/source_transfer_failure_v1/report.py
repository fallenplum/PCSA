"""Source-transfer evidence synthesis from saved aggregates only.

No model, solver or array-loader is imported or called. Signs describe all
registered train/validation contexts; historical tests never select a route.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from . import common as c

P0_FILES = ("P0_DATA_SUPPORT.json", "P0_PREDICTION_SCORES.json", "P0_CONDITION_DECOMPOSITION.json")
HYPOTHESES = ("H_condition", "H_horizon", "H_sample", "H_protocol", "H_observability")


def fmt(value):
    if value is None or value == "":
        return "不可估"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.9g}" if math.isfinite(value) else "非有限"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("|", r"\|").replace("\n", " ")


def table(headers, records):
    records = list(records)
    if not records:
        return "NOT_ESTIMABLE：没有可认证且满足该项支持的记录。"
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(fmt(v) for v in row) + " |" for row in records])


def write_csv(path, records):
    records = list(records)
    fields = list(dict.fromkeys(k for row in records for k in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False, sort_keys=True)
                                 if isinstance(v, (dict, list, tuple)) else v) for k, v in row.items()})


def _scalar(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _safe_mean(values):
    values = [float(x) for x in values if _scalar(x)]
    return mean(values) if values else None


def _group_rows(summary):
    values = summary.get("group_risks") or summary.get("by_group") or []
    if isinstance(values, dict):
        values = list(values.values())
    out = {}
    for row in values:
        key = row.get("anonymous_protocol_group") or row.get("group_sha256") or row.get("anonymous_split_group_id")
        if key is None and row.get("split_group_id") is not None:
            key = hashlib.sha256(str(row["split_group_id"]).encode()).hexdigest()
        if key is None:
            continue
        identity = (row.get("source_dataset", row.get("source", "ISU_ILCC")), key)
        c.require(identity not in out, "DUPLICATE_SAVED_PROTOCOL_GROUP")
        out[identity] = row
    return out


def _paired_summary(candidate_summary, control_summary, **identity):
    """Compare saved group risks only; never fabricate cell improvements."""
    a, b = _group_rows(candidate_summary), _group_rows(control_summary)
    result = dict(identity, role="source_validation", population="all",
                  gain_definition="control_MAE_minus_candidate_MAE", group_pairs=[],
                  individual_battery_improvement_not_reconstructed=True)
    if not a or not b:
        return dict(result, status="NOT_ESTIMABLE", reason="saved_group_risks_unavailable",
                    candidate_mae=candidate_summary.get("mae"), control_mae=control_summary.get("mae"),
                    gain=(control_summary["mae"] - candidate_summary["mae"])
                    if _scalar(control_summary.get("mae")) and _scalar(candidate_summary.get("mae")) else None,
                    groups=0, batteries=0, points=0, improved_groups=None)
    if set(a) != set(b):
        return dict(result, status="EXECUTION_LIMITED", reason="group_cohort_mismatch",
                    groups=0, batteries=0, points=0, improved_groups=None, gain=None)
    pairs = []
    for key in sorted(a):
        x, y = a[key], b[key]
        support_fields = ("registered_batteries", "population_batteries", "batteries", "unsupported_batteries", "points")
        if tuple(x.get(k) for k in support_fields) != tuple(y.get(k) for k in support_fields):
            return dict(result, status="EXECUTION_LIMITED", reason="group_scoring_support_mismatch",
                        groups=0, batteries=0, points=0, improved_groups=None, gain=None)
        if not _scalar(x.get("mae")) or not _scalar(y.get("mae")):
            continue
        pairs.append({"source": key[0], "group_sha256": key[1], "batteries": x["batteries"],
                      "points": x["points"], "candidate_mae": x["mae"], "control_mae": y["mae"],
                      "gain": y["mae"] - x["mae"]})
    av, bv = _safe_mean(x["candidate_mae"] for x in pairs), _safe_mean(x["control_mae"] for x in pairs)
    return dict(result, status="ESTIMABLE" if pairs else "NOT_ESTIMABLE", group_pairs=pairs,
                candidate_mae=av, control_mae=bv, gain=bv - av if av is not None and bv is not None else None,
                groups=len(pairs), unsupported_groups=len(a) - len(pairs),
                batteries=sum(x["batteries"] for x in pairs), points=sum(x["points"] for x in pairs),
                improved_groups=sum(x["gain"] > 0 for x in pairs) if pairs else None)


def p1_tables(p1):
    units, baselines = p1.get("units", []), p1.get("full_baselines", [])
    rows, comparisons, supports = [], [], []
    groups = defaultdict(dict)
    for unit in units:
        groups[(unit["split"], unit["subset_seed"])][unit["family"]] = unit
    full = {(u["split"], u["family"]): u for u in baselines}
    for context, families in sorted(groups.items()):
        split, seed = context
        for family, receipt in sorted(families.items()):
            validation = receipt.get("validation") or {}
            for window, summary in validation.items():
                rows.append({"source": "ISU_ILCC", "role": "source_validation", "context": "subset",
                             "split": split, "subset_seed": seed, "family": family, "budget": "A",
                             "train_cells": receipt.get("train_cells"), "train_groups": receipt.get("train_groups"),
                             "window": window, "population": "all", "selected_alpha": receipt.get("selected_alpha"),
                             "fit_status": receipt["status"], **{k: v for k, v in summary.items() if k not in ("by_group", "group_risks")},
                             "coefficient_sha256": receipt.get("coefficient_sha256"),
                             "scaler_context_sha256": receipt.get("scaler_context_sha256"),
                             **{k: receipt.get(k) for k in ("prefix_scaler_sha256", "feature_scaler_sha256", "guard_sha256")}})
            if not validation:
                rows.append({"source": "ISU_ILCC", "role": "source_validation", "context": "subset", "split": split,
                             "subset_seed": seed, "family": family, "population": "all", "window": "full",
                             "status": "EXECUTION_LIMITED", "fit_status": receipt["status"], "mae": None})
        eligible = [x for x in families.values() if x["status"] == "COMPLETE"]
        if eligible:
            support = eligible[0].get("source_query_support", [])
            for receipt in eligible[1:]:
                c.require(receipt.get("source_query_support", []) == support, "S_RAW_SUBTRAIN_QUERY_SUPPORT_DIFFER")
                c.require(receipt.get("scaler_context_sha256") == eligible[0].get("scaler_context_sha256"),
                          "S_RAW_PREPROCESSING_CONTEXT_DIFFER")
            supports.extend({"source": "ISU_ILCC", "split": split, "subset_seed": seed,
                             "query": int(q), "source_train_cells": int(n),
                             "train_cells": eligible[0].get("train_cells"), "train_groups": eligible[0].get("train_groups")}
                            for q, n in zip(c.query_cycles(), support))
        for candidate_family, control_family in (("RAW", "S"),):
            a, b = families.get(candidate_family), families.get(control_family)
            if not a or not b:
                continue
            for window in sorted(set((a.get("validation") or {})) | set((b.get("validation") or {}))):
                comparisons.append(_paired_summary((a.get("validation") or {}).get(window, {}),
                    (b.get("validation") or {}).get(window, {}), source="ISU_ILCC", split=split, subset_seed=seed,
                    window=window, comparison="SUBSET_RAW_VS_S", candidate="Ridge_RAW_A", control="Ridge_S_A",
                    train_cells=a.get("train_cells"), train_groups=a.get("train_groups")))
        for family, a in sorted(families.items()):
            b = full.get((split, family))
            if not b:
                continue
            for window in sorted(set((a.get("validation") or {})) | set((b.get("validation") or {}))):
                comparisons.append(_paired_summary((a.get("validation") or {}).get(window, {}),
                    (b.get("validation") or {}).get(window, {}), source="ISU_ILCC", split=split, subset_seed=seed,
                    window=window, comparison="SUBSET_" + family + "_VS_FULL_" + family,
                    candidate="subset_Ridge_" + family + "_A", control="full_Ridge_" + family + "_A",
                    train_cells=a.get("train_cells"), train_groups=a.get("train_groups")))
    for receipt in baselines:
        for window, summary in (receipt.get("validation") or {}).items():
            rows.append({"source": "ISU_ILCC", "role": "source_validation", "context": "full_train",
                         "split": receipt["split"], "subset_seed": None, "family": receipt["family"], "budget": "A",
                         "train_cells": receipt.get("train_cells"), "train_groups": receipt.get("train_groups"),
                         "window": window, "population": "all", "selected_alpha": receipt.get("selected_alpha"),
                         **{k: v for k, v in summary.items() if k not in ("by_group", "group_risks")}, "fit_status": receipt["status"],
                         "coefficient_sha256": receipt.get("coefficient_sha256"),
                         **{k: receipt.get(k) for k in ("prefix_scaler_sha256", "feature_scaler_sha256", "guard_sha256")}})
    return rows, comparisons, supports


def sample_evidence(comparisons):
    full = [r for r in comparisons if r["comparison"] == "SUBSET_RAW_VS_S" and r["window"] == "full"]
    usable = [r for r in full if r.get("status") == "ESTIMABLE" and _scalar(r.get("gain"))]
    positive = sum(r["gain"] > 0 for r in usable)
    negative = sum(r["gain"] < 0 for r in usable)
    if len(usable) != 8:
        status = "EXECUTION_OR_GROUP_EVIDENCE_LIMITED"
    elif positive == 8:
        status = "RAW_GAIN_RETAINED_IN_ALL_REGISTERED_SUBSETS"
    elif positive == 0:
        status = "RAW_GAIN_NOT_RETAINED_IN_ANY_REGISTERED_SUBSET"
    else:
        status = "SUBSET_COMPOSITION_SENSITIVE"
    return {"status": status, "eligible_contexts": len(usable), "expected_contexts": 8,
            "positive_contexts": positive, "negative_contexts": negative,
            "zero_contexts": len(usable) - positive - negative,
            "sign_rule_is_descriptive_not_model_selection": True,
            "causal_sample_size_proof": False, "architecture_authorized": False}


def _decomposition_units(rows):
    buckets = defaultdict(list)
    fields = ("source", "role", "split", "model", "seed", "window")
    for row in rows:
        buckets[tuple(row.get(k) for k in fields)].append(row)
    out = []
    for key, at in sorted(buckets.items(), key=lambda item: tuple(map(str, item[0]))):
        good = [r for r in at if r.get("status") == "ESTIMABLE"]
        out.append({**dict(zip(fields, key)), "status": "ESTIMABLE" if good else "NOT_ESTIMABLE",
                    "registered_group_occurrences": len(at), "estimable_groups": len(good),
                    "not_estimable_groups": len(at) - len(good),
                    "cells_in_estimable_groups": sum(r.get("cells", 0) for r in good),
                    "common_cell_points": sum(r.get("cell_points", 0) for r in good),
                    **{m: _safe_mean(r.get(m) for r in good) for m in
                       ("mse_total", "mse_common", "mse_centered", "mae_total", "mae_common", "mae_centered")},
                    "aggregation": "equal_estimable_protocol_groups_within_G_model_seed_window_not_primary_MAE_population"})
    return out


def _role_prefix_rows(data):
    return [r for r in data.get("prefix", []) if r.get("scope") == "role"]


def _stats_text(value):
    if not isinstance(value, dict) or not value.get("n"):
        return "NOT_ESTIMABLE"
    return f"n={value['n']}; mean={fmt(value.get('mean'))}; median={fmt(value.get('median'))}; [{fmt(value.get('min'))},{fmt(value.get('max'))}]"


def _read_p0(marker):
    c.require(marker.get("status") == "COMPLETE", "P0_COMPLETION_REQUIRED")
    c.require(marker.get("rules_sha256") == c.sha(c.PREANALYSIS_LOCK), "P0_PREANALYSIS_RULES_CHANGED")
    for name in P0_FILES:
        c.require(name in marker.get("public_sha256", {}) and c.sha(c.PUBLIC / name) == marker["public_sha256"][name],
                  "P0_AGGREGATE_CHANGED_" + name)
    return [c.read(c.PUBLIC / name) for name in P0_FILES]


def _provenance():
    path = c.PUBLIC / "SOURCE_ARTIFACTS.json"
    return c.read(path) if path.exists() else {"status": "UNAVAILABLE", "unavailable": [{"kind": "provenance"}]}


def _certified_csv_exports():
    """Authenticate the dedicated exporter's views before writing any report."""
    path = c.PUBLIC / "CSV_EXPORTS.json"
    if not path.exists():
        return None
    value = c.read(path)
    c.require(value.get("status") == "COMPLETE", "CSV_EXPORTS_NOT_COMPLETE")
    c.require(isinstance(value.get("source_public_json_sha256"), dict)
              and set(P0_FILES) <= set(value["source_public_json_sha256"])
              and isinstance(value.get("outputs"), dict) and bool(value["outputs"]),
              "CSV_EXPORTS_MANIFEST_INCOMPLETE")
    for name, digest in value.get("source_public_json_sha256", {}).items():
        c.require(Path(name).name == name and "/" not in name and "\\" not in name, "CSV_EXPORT_UNSAFE_SOURCE_PATH")
        source = c.PUBLIC / name
        c.require(source.exists() and c.sha(source) == digest, "CSV_EXPORT_SOURCE_CHANGED_" + name)
    for name, item in value.get("outputs", {}).items():
        c.require(Path(name).name == name and "/" not in name and "\\" not in name, "CSV_EXPORT_UNSAFE_OUTPUT_PATH")
        output = c.PUBLIC / name
        c.require(output.exists() and c.sha(output) == item["sha256"], "CSV_EXPORT_OUTPUT_CHANGED_" + name)
    return value


def _verify_paired_summary(p1_result, comparisons):
    if "paired_summary" not in p1_result:
        return
    mapping = {"RAW_minus_S": "SUBSET_RAW_VS_S",
               "subset_RAW_minus_full_RAW": "SUBSET_RAW_VS_FULL_RAW",
               "subset_S_minus_full_S": "SUBSET_S_VS_FULL_S"}
    own = {(r["split"], r["subset_seed"], r["window"], r["comparison"]): r for r in comparisons}
    for value in p1_result["paired_summary"]:
        if value.get("status") != "COMPLETE":
            continue
        key = (value["split"], value["subset_seed"], value["window"], mapping[value["comparison"]])
        c.require(key in own and own[key]["status"] == "ESTIMABLE", "SAVED_P1_PAIRED_EVIDENCE_LOST")
        row = own[key]
        for left, right in (("gain", "gain_mae"), ("candidate_mae", "candidate_mae"),
                            ("control_mae", "baseline_mae")):
            c.require(_scalar(row.get(left)) and _scalar(value.get(right))
                      and abs(row[left] - value[right]) <= 1e-12, "P1_SAVED_GROUP_SUMMARY_DISAGREES")
        for left, right in (("groups", "supported_groups"), ("improved_groups", "improved_groups"),
                            ("batteries", "batteries"), ("points", "points")):
            c.require(row.get(left) == value.get(right), "P1_SAVED_GROUP_SUPPORT_DISAGREES")


def _source_validation_findings(scores):
    lookup = {(r.get("source"), r.get("model"), r.get("population"), r.get("window")): r
              for r in scores.get("overall", []) if r.get("role") == "source_validation"}
    findings = []
    for source in sorted({key[0] for key in lookup}):
        for candidate, control, label in (("Ridge_RAW_A", "Ridge_S_A", "RAW数值信息"),
                                           ("HierMamba_Flow_A", "HierMamba_Direct_A", "Flow预测头")):
            for population, window in (("all", "full"), ("all", "near"), ("all", "far800"), ("JOINT_FIXED", "full")):
                a, b = lookup.get((source, candidate, population, window)), lookup.get((source, control, population, window))
                if a and b and _scalar(a.get("mae")) and _scalar(b.get("mae")):
                    findings.append(f"{source} source-validation {label}，{population}/{window}："
                                    f"{control}={b['mae']:.9g}，{candidate}={a['mae']:.9g}，"
                                    f"control−candidate={b['mae']-a['mae']:.9g}。这是来源内验证现象，不是物理归因。")
    return "\n\n".join(findings) or "source-validation来源汇总不可估；保留逐G/组记录，不由historical test替代。"


def generate(lock, p0_result, p1_result):
    c.require(c.read(c.LOCK) == lock, "REPORT_LOCK_CHANGED")
    data, scores, decomp = _read_p0(p0_result)
    certified_exports = _certified_csv_exports()
    ledger, units = p1_result["ledger"], p1_result.get("units", [])
    c.require(len(units) <= 16 and ledger.get("new_neural_training", 0) == 0
              and ledger.get("physical_optimizer_updates", 0) == 0, "ZERO_NEURAL_AND_GRID_BUDGET_REQUIRED")
    for receipt in units:
        c.require(receipt.get("lock_sha256", c.sha(c.LOCK)) == c.sha(c.LOCK), "P1_RECEIPT_LOCK_CHANGED")
    for name, value in (("P1_FIT_RECEIPTS.json", units), ("P1_FIT_LEDGER.json", ledger),
                        ("FULL_BASELINE_VALIDATION_REPLAY.json", p1_result.get("full_baselines", [])),
                        ("P1_PAIRED_VALIDATION_GROUPS.json", p1_result.get("paired_groups")),
                        ("P1_PAIRED_VALIDATION_SUMMARY.json", p1_result.get("paired_summary"))):
        if value is not None and (c.PUBLIC / name).exists():
            c.require(c.read(c.PUBLIC / name) == value, "P1_SAVED_AGGREGATE_CHANGED_" + name)
    provenance = _provenance()
    p1_rows, pairs, query_support = p1_tables(p1_result)
    _verify_paired_summary(p1_result, pairs)
    sample = sample_evidence(pairs)
    decomposition = _decomposition_units(decomp.get("rows", []))
    support_rows = [r for source in data.get("support", []) for r in source.get("segments", [])]
    query_rows = [dict(r, source=source["source"], split=source["split"])
                  for source in data.get("support", []) for r in source.get("query_rows", [])]
    coverage = [{**{k: r.get(k) for k in ("source", "split", "role", "scope", "group_sha256")},
                 **x} for r in data.get("prefix", []) for x in r.get("RAW_coverage", [])]
    shift_rows = []
    for split in sorted({r["split"] for r in _role_prefix_rows(data)}):
        at = {r["role"]: r for r in _role_prefix_rows(data) if r["split"] == split}
        if "train" in at and "val" in at:
            for field in ("SOH100", "SOH100_minus_SOH1", "valid_prefix_SOH", "nominal_capacity_Ah", "SOH_denominator_Ah"):
                a, b = at["train"].get(field, {}), at["val"].get(field, {})
                shift_rows.append({"source": at["train"]["source"], "split": split, "field": field,
                                   "train_n": a.get("n", 0), "val_n": b.get("n", 0), "train_statistics": a, "val_statistics": b,
                                   "val_minus_train_mean": b["mean"] - a["mean"] if _scalar(a.get("mean")) and _scalar(b.get("mean")) else None,
                                   "status": "ESTIMABLE" if a.get("n") and b.get("n") else "NOT_ESTIMABLE",
                                   "model_route_or_threshold_selected": False})
    exports = {
        "SOURCE_SUPPORT.csv": support_rows, "SOURCE_QUERY_SUPPORT.csv": query_rows,
        "SOURCE_PREFIX_SUMMARY.csv": data.get("prefix", []), "RAW_PREFIX_COVERAGE.csv": coverage,
        "TRAIN_VAL_SHIFT.csv": shift_rows, "HORIZON_MATCHED_RISKS.csv": scores.get("by_split_seed", []),
        "P0_PAIRED_COMPARISONS.csv": scores.get("paired_comparisons", []),
        "CONDITION_DECOMPOSITION.csv": decomp.get("rows", []), "CONDITION_DECOMPOSITION_BY_UNIT.csv": decomposition,
        "ISU_DOWNSAMPLE_RIDGE.csv": p1_rows, "P1_PAIRED_GROUP_COMPARISONS.csv": pairs,
        "P1_QUERY_SUPPORT.csv": query_support,
    }
    for name, rows in exports.items():
        if certified_exports is not None and name in certified_exports["outputs"]:
            # These can contain richer views (all nine alphas, every recorded
            # prefix trait). Preserve the certified bytes rather than replace
            # them with this report's selected-model presentation.
            continue
        c.public_guard(rows)
        write_csv(c.PUBLIC / name, rows)
    final_csv_names = sorted(set(exports) | (set(certified_exports["outputs"]) if certified_exports else set()))
    final_csv_hashes = {name: c.sha(c.PUBLIC / name) for name in final_csv_names}
    unavail = provenance.get("unavailable", []) + scores.get("unavailable", [])
    counts = {"new_Ridge_grids": ledger.get("new_Ridge_grids", 0), "registered_grid_maximum": 16,
              "terminal_grid_receipts": len(units), "completed_grids": sum(r["status"] == "COMPLETE" for r in units),
              "failed_or_limited_grids": sum(r["status"] != "COMPLETE" for r in units),
              "not_started_grids": 16 - len(units), "preprocessor_contexts": ledger.get("preprocessor_contexts", 0),
              "actual_eigh_factorizations": ledger.get("actual_eigh_factorizations"),
              "query_rhs_solves": ledger.get("query_rhs_solves"),
              "Ridge_grid_fit_attempts": ledger.get("fit_attempts"),
              "uncertain_terminal_fit_units": ledger.get("uncertain_terminal_fit_units", []),
              "alpha_candidates_in_fitted_grids": 9 * ledger.get("new_Ridge_grids", 0),
              "new_neural_training": 0, "physical_optimizer_updates": 0, "outer_evaluations": 0,
              "P0_scored_old_prediction_archives": p0_result.get("scored_prediction_archives"),
              "old_selected_coefficient_replays": p0_result.get("old_selected_coefficient_replays_supplied")}
    c.require(counts["new_Ridge_grids"] == sum(r.get("new_Ridge_grids", 0) for r in units), "RIDGE_COST_LEDGER_CHANGED")
    hypotheses = {
        "H_condition": {"status": "GROUP_MEAN_AND_CENTERED_COMPONENTS_MUST_REMAIN_DISTINCT",
                        "evidence": "source-validation common-coordinate MSE rows, equal eligible groups within G/model/seed/window",
                        "counterexample": "common and centered directions can conflict; centered error is not pure aging variance",
                        "needed": "independent condition coverage and within-condition repeats with common labels"},
        "H_horizon": {"status": "SUPPORT_AND_PREDICTION_FUNCTION_REMAIN_COMPETING_EXPLANATIONS",
                      "evidence": "dense/query/nearest-node support plus fixed-window source-validation risk",
                      "counterexample": "72 zero-supervision tail queries do not directly carry original MATR test scoring points",
                      "needed": "same information and evaluable horizon, adequate source support; no test-based window selection"},
        "H_sample": dict(sample, counterexample="subset changes protocol composition, source scalers and per-query support together",
                         needed="retain every preregistered subset and all paired validation groups; no best-subset claim"),
        "H_protocol": {"status": "UNOBSERVED_FUTURE_CONDITIONS_NOT_IDENTIFIED",
                       "evidence": "known design fields and input/target provenance, not source names",
                       "counterexample": "fixed experimental protocols may still permit useful statistical prediction",
                       "needed": "explicit prospective plans/actual-control distinction and genuinely unexposed protocols"},
        "H_observability": {"status": "PREVIOUS_QSR_CANDIDATE_CLOSED_NO_GENERAL_SSM_NEGATION",
                            "evidence": "frozen QSR FULL/PROJECTED and strongest matching reference comparisons",
                            "counterexample": "dynamic readout dependence does not prove extra orthogonal state value or physical state",
                            "needed": "new reproducible source-validation failure not explained by ordinary functions; no more U/rank/spectrum rescue"},
    }
    decision = {"status": "COMPLETE" if len(units) == 16 and ledger.get("status") == "COMPLETE" and not unavail else "PARTIAL",
                "decision": "NO_JUSTIFIED_ARCHITECTURE_NEXT", "counts": counts, "hypotheses": hypotheses,
                "new_architecture_hypothesis": None, "new_architecture_or_training_authorized": False,
                "reason": "Support/condition/sample diagnosis does not isolate a Mamba-specific layer deficiency versus strong ordinary predictors.",
                "main_followup": "先处理可观测条件与测量/任务合同、样本和协议覆盖，规划真正未暴露验证；保留Ridge/GRU/Flow，不再扩容QSR。",
                "sample_conclusion_uses_only_original_source_validation": True, "historical_test_used_for_model_or_threshold_selection": False,
                "sources_pooled_into_cross_source_ranking": False, "MAE_decomposition_additive": False,
                "physical_causal_state_identification": False, "CCF_level_innovation_established": False,
                "unavailable": unavail, "lock_sha256": c.sha(c.LOCK), "preanalysis_sha256": c.sha(c.PREANALYSIS_LOCK),
                "aggregate_csv_sha256": final_csv_hashes,
                "csv_exports_marker_sha256": c.sha(c.PUBLIC / "CSV_EXPORTS.json") if certified_exports else None,
                "preserved_certified_csvs": sorted(set(exports) & set(certified_exports["outputs"])) if certified_exports else []}
    c.public_guard(decision)
    c.write(c.PUBLIC / "DECISION.json", decision)
    _write_reports(lock, data, scores, decomp, decomposition, support_rows, p1_rows, pairs, counts, sample, hypotheses, provenance, decision)
    names = ("MAIN_REPORT.md", "SOURCE_CONTRACT.md", "MECHANISM_EVIDENCE_MATRIX.md")
    done = {"status": decision["status"], "decision": decision["decision"], "counts": counts,
            "lock_sha256": c.sha(c.LOCK), "P0_inputs_sha256": p0_result["public_sha256"],
            "P1_input_sha256": {name: c.sha(c.PUBLIC / name) for name in
                ("P1_FIT_RECEIPTS.json", "P1_FIT_LEDGER.json", "FULL_BASELINE_VALIDATION_REPLAY.json",
                 "P1_PAIRED_VALIDATION_GROUPS.json", "P1_PAIRED_VALIDATION_SUMMARY.json") if (c.PUBLIC / name).exists()},
            "decision_sha256": c.sha(c.PUBLIC / "DECISION.json"), "aggregate_csv_sha256": decision["aggregate_csv_sha256"],
            "csv_exports_marker_sha256": decision["csv_exports_marker_sha256"],
            "preserved_certified_csvs": decision["preserved_certified_csvs"],
            "report_sha256": {name: c.sha(c.REPORT / name) for name in names},
            "model_forwards_by_report": 0, "array_or_target_decodes_by_report": 0, "new_fits_by_report": 0}
    c.public_guard(done)
    c.write(c.REPORT / "REPORT_COMPLETE.json", done)
    return done


def _write_reports(lock, data, scores, decomp, decomposition, support_rows, p1_rows, pairs, counts, sample, hypotheses, provenance, decision):
    contract = [
        "# 来源与信息合同",
        "本轮认证执行仓库为PCSA独立worktree，固定基点 " + c.BASE + "。任务书所写BatteryLife是另一仓库，"
        "不含该base；未向其写入、替换其数据或猜测等价提交。执行身份以SOURCE_ARTIFACTS和锁为准。",
        "只用既有前100条provided记录VIQ、SOH、mask与本电池SOH100 anchor；标签和mask保持V1.1，"
        "不新增清洗、拆分、删除电池或真实寿命归一化。record不是重新认证的物理cycle。",
        "A预算不加入M。S520=SOH数值/mask+coverage/汇总支持率，非纯SOH；RAW880=S520+F360。"
        "F为四个25-record块、双相、VIQ三个通道、15个存储区间摘要，区间不宣称真实SOC。"
        "原始RAW单位V/A/Ah，未按额定容量归一化成统一幅值；训练使用各自train-only统计。"
        "DoD参与旧SOH标签分母及来源追溯，不作为新增合法输入；不能把标签分母当作已观察未来控制。",
        "原ISU G1/G2及MATR MG1/MG2不变；模型内物理/协议隔离不等于跨G/MG全局未暴露。"
        "两来源内部重新拟合不是ISU→MATR零样本迁移，旧test已开发暴露。source-validation用于解释和九alpha选择，"
        "历史test只作冻结描述，不路由模型/子集/阈值。",
        "role级前缀与条件统计（全组、全部RAW块/通道分母见SOURCE_PREFIX_SUMMARY.csv及RAW_PREFIX_COVERAGE.csv）：",
        table(("来源", "G", "role", "canonical电池", "物理电池", "组", "SOH100", "SOH100−SOH1", "有效SOH数", "额定Ah", "标签分母Ah"),
              [(r["source"], r["split"], r["role"], r.get("canonical_cells"), r.get("physical_cells"), r.get("groups"),
                _stats_text(r.get("SOH100")), _stats_text(r.get("SOH100_minus_SOH1")), _stats_text(r.get("valid_prefix_SOH")),
                _stats_text(r.get("nominal_capacity_Ah")), _stats_text(r.get("SOH_denominator_Ah"))) for r in _role_prefix_rows(data)]),
        "known计划字段只用于条件语义描述，不进入A拟合。ISU倍率与MATR两段快充/切换SOC不能冒充全部实际运行工况。"
        "温度、未记录未来使用与化学因素保持UNKNOWN，不由dataset名推出化学因果。",
        "JOINT_FIXED要求同一电池在near、mid、far800、far1000各有至少一个V1.1标签，"
        "按预分析规则固定；它不等同旧B_joint(near与501–5000 far交集)，也不是按模型误差挑子集。"
        "无支持保留NOT_ESTIMABLE及原分母，不填零误差。",
    ]
    main = [
        "# 来源迁移失效与有效信息边界：完整报告",
        "**主要决定：NO_JUSTIFIED_ARCHITECTURE_NEXT。** " + decision["main_followup"],
        "本轮P0→P1→P2是有限来源差异诊断，不提出新网络。所有旧报告、权重、QSR停止记录和负结果保留；"
        "来源分开，不能用跨来源均值或最佳子样本掩盖反例。",
        "## 执行、来源身份与费用",
        "执行锁SHA256 " + c.sha(c.LOCK) + "；预分析规则SHA256 " + c.sha(c.PREANALYSIS_LOCK) + "。",
        table(tuple(counts), [tuple(counts.values())]),
        "P1为G1/G2×4个固定subset seed×S/RAW，最多16个九alpha确定性网格，8个共享预处理context。"
        "新网格不是神经训练，EIGH和query RHS单列；P0旧系数预测重放不等于新增拟合/重选。"
        "失败/UNAVAILABLE不得用其他来源或重训暗中补齐。",
        table(("出处", "状态", "文档", "roles", "旧系数", "旧selected", "缺失"),
              [("SOURCE_ARTIFACTS", provenance.get("status"), len(provenance.get("documents", [])),
                len(provenance.get("roles", [])), len(provenance.get("coefficients", [])),
                len(provenance.get("selected_neural_artifacts", [])), len(provenance.get("unavailable", [])))]),
        "完整字段及任务路径说明见 [SOURCE_CONTRACT](SOURCE_CONTRACT.md)。",
        "## P0：dense观测、实际query监督与评分支持",
        "SOURCE_QUERY_SUPPORT.csv逐128节点列n_train/n_val/n_test，SOURCE_SUPPORT.csv按六个固定坐标段列dense、"
        "query和最近节点分母。dense有标签不表示每个dense点参与训练loss；最近query分类也不是该点直接被监督。",
        table(("来源", "G", "role", "区间", "状态", "dense电池", "dense组", "dense点", "canonical节点",
               "实际有监督节点", "query电池×节点", "最近canonical无train支持点", "超过最大受训query点"),
              [(r["source"], r["split"], r["role"], r["segment"], r["status"], r["dense_cells"], r["dense_groups"],
                r["dense_points"], r["canonical_query_nodes"], r["supervised_query_nodes"], r["supervised_query_cells_nodes"],
                r["points_nearest_canonical_query_has_no_training_support"], r["points_beyond_max_trained_query"])
               for r in support_rows]),
        "72个MATR尾部零监督query不能直接解释原主test失败；应看原评分点是否落入这些区域及范围内支持数量。"
        "覆盖不等于监督充分，不能排除少样本、协议差异或函数学习失配。",
        "## P0：来源/角色/G/seed/窗口/人口的全部风险",
        "风险单位native SOH，误差=.2×encoded误差；先电池后协议组，再来源/G/seed平均风险，"
        "RMSE先逐电池开方后同层级平均。不集成预测，不把seed和角色出现次数当独立物理电池。"
        "full原主分母保留，固定窗口只描述；JOINT_FIXED使用相同电池看近远端，不替换主表。",
        _source_validation_findings(scores),
        table(("来源", "role", "模型", "窗口", "人口", "G", "seed", "MAE", "RMSE", "bias",
               "电池角色出现次数", "点角色出现次数", "不可估split×seed"),
              [(r.get("source"), r.get("role"), r.get("model"), r.get("window"), r.get("population"),
                r.get("splits"), r.get("seeds"), r.get("mae"), r.get("rmse"), r.get("bias"),
                r.get("battery_role_occurrences_not_independent_cells"), r.get("point_role_occurrences"),
                r.get("unsupported_split_seed_units")) for r in scores.get("overall", [])]),
        table(("来源", "role", "G", "模型", "seed", "窗口", "人口", "状态", "注册电池", "评分电池",
               "注册组", "评分组", "点", "MAE", "RMSE", "bias"),
              [(r.get("source"), r.get("role"), r.get("split"), r.get("model"), r.get("seed"), r.get("window"),
                r.get("population"), r.get("status"), r.get("registered_batteries"), r.get("batteries"),
                r.get("registered_groups"), r.get("groups"), r.get("points"), r.get("mae"), r.get("rmse"), r.get("bias"))
               for r in scores.get("by_split_seed", [])]),
        "配对RAW−S、Flow−Direct和Flow−RAW均保留role、人口和窗口，正收益=control−candidate；"
        "全部比较及匿名组支持见P0_PAIRED_COMPARISONS.csv。RAW信息差别与Flow预测头差别不能合并归因。",
        table(("来源", "role", "G", "seed", "候选", "对照", "窗口", "人口", "状态", "收益", "改善组/组", "改善电池/电池"),
              [(r.get("source"), r.get("role"), r.get("split"), r.get("seed"), r.get("candidate"), r.get("control"),
                r.get("window"), r.get("population"), r.get("status"), r.get("gain"),
                f"{r.get('improved_groups')}/{r.get('groups')}", f"{r.get('improved_batteries')}/{r.get('batteries')}")
               for r in scores.get("paired_comparisons", [])]),
        "## P0：共同水平与中心化误差的条件分解",
        "以下只使用同组全部成员的共同标签坐标，至少2个不同物理电池。平方误差有total=common+centered恒等式；"
        "MAE三项不可加。诊断人口与权重不是原主MAE人口；中心化项不是纯个体老化方差。"
        "source_validation才进入机制解释，historical_test仅描述。完整不可估原因与逐组分母见CONDITION_DECOMPOSITION.csv。",
        table(("来源", "role", "G", "模型", "seed", "窗口", "可估组/注册组", "估计电池出现", "共同cell-points",
               "总MSE", "共同MSE", "中心化MSE"),
              [(r["source"], r["role"], r["split"], r["model"], r["seed"], r["window"],
                f"{r['estimable_groups']}/{r['registered_group_occurrences']}", r["cells_in_estimable_groups"],
                r["common_cell_points"], r["mse_total"], r["mse_common"], r["mse_centered"]) for r in decomposition]),
        "不能把ISU的共同项改善外推成“RAW仅编码协议”；MATR若共同项恶化但中心化项改善，正是该简单叙事的反例。"
        "应逐G/窗口核对方向和可估覆盖，不用不同支持组的平均比率代替归因。",
        "## P1：所有~39块完整组子训练集",
        "subset只由原train身份/协议组和固定seed19/41/73/103产生，最多2048候选；优先37–41块、离39最近、最早候选。"
        "每context重拟合prefix与feature scaler和train-zero guard，S/RAW共享，原完整source-validation只选择九alpha。"
        "协议组合、标准化几何与每query支持也随子集改变，因此不是纯样本量因果实验。",
        "**子集方向汇总：**" + fmt(sample),
        table(("来源", "context", "G", "subset seed", "训练电池", "训练组", "模型", "窗口", "人口", "状态",
               "alpha", "评分电池", "组", "点", "MAE", "RMSE", "bias"),
              [(r.get("source"), r.get("context"), r.get("split"), r.get("subset_seed"), r.get("train_cells"),
                r.get("train_groups"), r.get("family"), r.get("window"), r.get("population"), r.get("status", r.get("fit_status")),
                r.get("selected_alpha"), r.get("batteries"), r.get("groups"), r.get("points"),
                r.get("mae"), r.get("rmse"), r.get("bias")) for r in p1_rows]),
        "同验证组配对：SUBSET_RAW_VS_S正收益表示RAW较S更低误差；SUBSET_*_VS_FULL_*正收益表示子集模型较原full-train模型更低。"
        "所有子集都列出，不挑最好subset。确定性完整模型会被多个子集重复配对，不因此成为独立重复。",
        table(("G", "subset seed", "比较", "窗口", "状态", "候选MAE", "对照MAE", "收益", "改善组/组", "电池", "点"),
              [(r.get("split"), r.get("subset_seed"), r.get("comparison"), r.get("window"), r.get("status"),
                r.get("candidate_mae"), r.get("control_mae"), r.get("gain"),
                f"{r.get('improved_groups')}/{r.get('groups')}", r.get("batteries"), r.get("points")) for r in pairs]),
        "若所有子集保持RAW正增量，样本量约39本身不足以解释全部来源差异；若全部失去，样本不足是相容候选但非唯一原因；"
        "若符号混合，则样本/协议组合敏感。任何一种都不单独证明测量、温度、化学或某个Mamba层是唯一原因。",
        "## P2：竞争解释、创新边界与停止",
        "见 [MECHANISM_EVIDENCE_MATRIX](MECHANISM_EVIDENCE_MATRIX.md) 和 [先例边界](PRIOR_ART_AND_INNOVATION_BOUNDARY.md)。"
        "GRU/通用Flow、Ridge/KRR、经验退化函数、条件查询和多尺度Mamba均已有先例；本轮没有完成作者方法同合同新训练。",
        "**NO_JUSTIFIED_ARCHITECTURE_NEXT。** " + decision["reason"],
        "优势是保留来源、角色、支持、全部子集与反例，且只用源验证作解释依据；风险是来源因素共变、协议组少、"
        "重复开发暴露和子集/scaler/支持联动。执行与公式依赖置信度由身份/复算确定；唯一因果解释与论文级创新未建立。",
        "本轮停止：不启动新Mamba模块、更多核、神经训练、outer或新split。真正未暴露验证须有独立来源/协议、"
        "清楚的计划/实际控制语义和同信息强基线；新split名字不抹去历史暴露。",
    ]
    matrix = ["# 五条竞争解释与创新进入条件", "本表只汇总源训练/验证可支持的判断；旧test是冻结描述，不作模块路由。",
              table(("假设", "当前状态", "证据", "反例/未排除解释", "必要外部或匹配证据"),
                    [(name, row.get("status"), row.get("evidence", row.get("eligible_contexts")),
                      row.get("counterexample"), row.get("needed")) for name, row in hypotheses.items()]),
              "H_condition：ISU共同项改善不等于RAW只有群体信息，MATR共同/中心化相反方向尤其限制该解释；"
              "所有共同坐标分解均为诊断人口，不能与全主MAE混为同一分母。",
              "H_sample：完整组下采样同时改变组覆盖、scaler和每query有效标签数，四个seed是预登记子集选择，不是独立来源。"
              "全部subset结果及配对组均保留；不按最佳结果提出新模块。",
              "**当前唯一资源决定：NO_JUSTIFIED_ARCHITECTURE_NEXT。** 本轮没有隔离某个Mamba特有层的必需性，"
              "不指定新的层、更新公式或训练预算来制造创新。若未来重新立项，须先给出一个源验证中可重复的具体未解误差，"
              "再写至多一个精确层替换/数学更新、同信息GRU/Ridge/普通Flow反证控制和真正未暴露来源；"
              "不能只是另一个状态空间核、经验曲线、动态C或多尺度Mamba。",
              "动态C、latent状态与可微物理命名不证明可识别LLI/LAM；QSR负结果只关闭该固定候选。"
              "本轮未确立CCF B/A创新或一般跨工况泛化。"]
    for name, parts in (("SOURCE_CONTRACT.md", contract), ("MAIN_REPORT.md", main), ("MECHANISM_EVIDENCE_MATRIX.md", matrix)):
        text = "\n\n".join(parts) + "\n"
        c.public_guard(text)
        path = c.REPORT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
