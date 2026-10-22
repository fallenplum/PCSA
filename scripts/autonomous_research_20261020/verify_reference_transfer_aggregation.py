"""Second implementation of frozen cell-risk aggregation; no arrays or models.

This module imports no production analysis/scoring helper. Flat explicit row
weights, rather than successive means, implement the registered estimand.
CLI execution is permitted only after complete, hash-bound finalization.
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
PRIVATE = ROOT / ".cache/autonomous_research_20261020/reference_transfer_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020/reference_transfer_v1"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
GROUPS = ("H", "H_STRONG", "HM", "HMR", "RIDGE")
SEEDS = (42, 3407)
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150),
           "100_200": (100, 200), "100_300": (100, 300),
           "100_500": (100, 500), "500_5000": (500, 5000),
           **{f"tau{t}": (99+t, 100+t) for t in (50, 100, 200, 400)}}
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


class VerificationError(ValueError):
    pass


def _require(condition, code):
    if not condition:
        raise VerificationError(code)


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _gain(before, after):
    if before is None or after is None:
        return None
    return (before-after)/before if before else (0. if after == 0 else None)


def _index(records, folds):
    """Structural/count pairing only; historical pointwise masks are not read."""
    if folds is None:
        metadata = {}
        for record in records:
            row = {key: record[key] for key in ("fold_id", "task", "held_domain")}
            fid = row["fold_id"]
            _require(fid not in metadata or metadata[fid] == row, "FOLD_METADATA_CONFLICT")
            metadata[fid] = row
        folds = list(metadata.values())
    foldmap = {row["fold_id"]: row for row in folds}
    _require(len(folds) == len(foldmap) == 32, "EXPECTED_32_FOLDS")
    _require(all(row["task"] in TASKS and isinstance(row["held_domain"], str)
                 and row["held_domain"] for row in folds), "INVALID_TASK_OR_DOMAIN")
    for task in TASKS:
        domains = [row["held_domain"] for row in folds if row["task"] == task]
        _require(len(domains) == len(set(domains)) == 8, "EXPECTED_8_DOMAINS_PER_TASK")
    _require(len({row["held_domain"] for row in folds}) == 10, "EXPECTED_10_DOMAINS")
    expected = {(fid, group, seed) for fid in foldmap for group in GROUPS
                for seed in ((None,) if group == "RIDGE" else SEEDS)}
    _require(len(records) == 288, "EXPECTED_288_RECORDS")
    indexed, support, cell_fold, cell_domain = {}, {}, {}, {}
    for record in records:
        fid, group, seed = (record[key] for key in ("fold_id", "group", "seed"))
        key = fid, group, seed
        _require(group in GROUPS and fid in foldmap and
                 ((seed is None) if group == "RIDGE" else
                  isinstance(seed, Integral) and not isinstance(seed, bool) and seed in SEEDS),
                 "INVALID_GROUP_OR_SEED")
        _require(key in expected and key not in indexed, "DUPLICATE_RECORD")
        meta = foldmap[fid]
        _require(record["task"] == meta["task"] and record["held_domain"] == meta["held_domain"],
                 "RECORD_METADATA_CHANGED")
        rows = record["cells"]
        _require(isinstance(rows, (list, tuple)) and rows, "EMPTY_CELL_TABLE")
        table = {}
        for row in rows:
            uid, window = row["battery_id"], row["horizon"]
            _require(isinstance(uid, str) and uid and window in WINDOWS and
                     row["domain"] == meta["held_domain"] and (uid, window) not in table,
                     "INVALID_CELL_WINDOW_IDENTITY")
            count = row["support"]
            _require(isinstance(count, Integral) and not isinstance(count, bool) and
                     0 <= count <= WINDOWS[window][1]-WINDOWS[window][0], "INVALID_SUPPORT")
            if count:
                _require(all(_finite(row[m]) for m in METRICS), "NONFINITE_RISK")
                _require(all(row[m] >= 0 for m in METRICS if m not in ("bias", "cross_term"))
                         and row["negative_prediction_fraction"] <= 1, "INVALID_RISK")
            table[uid, window] = row
        ids = {uid for uid, _ in table}
        _require(set(table) == {(uid, window) for uid in ids for window in WINDOWS},
                 "INCOMPLETE_WINDOWS")
        for uid in ids:
            _require(all(table[uid, window]["support"] <= table[uid, "full"]["support"]
                         for window in WINDOWS), "WINDOW_EXCEEDS_FULL")
            taskcell = meta["task"], uid
            _require(taskcell not in cell_fold or cell_fold[taskcell] == fid,
                     "CELL_REPEATED_WITHIN_TASK")
            _require(uid not in cell_domain or cell_domain[uid] == meta["held_domain"],
                     "CELL_DOMAIN_CHANGED")
            cell_fold[taskcell], cell_domain[uid] = fid, meta["held_domain"]
        if "roles" in meta and "held" in meta["roles"]:
            _require(ids == set(meta["roles"]["held"]), "HELD_IDS_CHANGED")
        if "role_counts" in meta:
            _require(len(ids) == meta["role_counts"]["held"], "HELD_COUNT_CHANGED")
        counts = {key: int(row["support"]) for key, row in table.items()}
        _require(fid not in support or support[fid] == counts, "PAIRED_SUPPORT_CHANGED")
        support[fid] = counts
        indexed[key] = table
    _require(set(indexed) == expected, "MISSING_MODEL_RECORD")
    return foldmap, indexed, support


def recompute(records, folds=None):
    """Pure independent aggregate/gate reconstruction from fixed cell metrics.

    If folds is omitted, only fold metadata present in the saved records is used.
    This does not re-certify private role IDs or original target/mask provenance.
    """
    foldmap, tables, supports = _index(records, folds)
    allfids = sorted(foldmap)

    def select(task=None, domain=None):
        return [fid for fid in allfids if (task is None or foldmap[fid]["task"] == task)
                and (domain is None or foldmap[fid]["held_domain"] == domain)]

    def seeds_of(group):
        return (None,) if group == "RIDGE" else SEEDS

    def weights(fids, window):
        # Each surviving cell receives one explicit task/fold/cell weight.
        per_task = defaultdict(dict)
        for fid in fids:
            ids = sorted(uid for uid, h in supports[fid] if h == window and supports[fid][uid, h])
            if ids:
                per_task[foldmap[fid]["task"]][fid] = ids
        return [(fid, uid, 1./(len(per_task)*len(taskfolds)*len(ids)))
                for taskfolds in per_task.values() for fid, ids in taskfolds.items() for uid in ids]

    def aggregate(group, window, *, task=None, domain=None, seed="ALL"):
        fids = select(task, domain)
        seeds = seeds_of(group) if seed == "ALL" else (seed,)
        flat = weights(fids, window)
        risks = {metric: (math.fsum(weight*float(tables[fid, group, s][uid, window][metric])/len(seeds)
                                    for fid, uid, weight in flat for s in seeds) if flat else None)
                 for metric in METRICS}
        cohort = {(fid, uid) for fid in fids for uid, h in supports[fid] if h == window}
        scored = {(fid, uid) for fid, uid in cohort if supports[fid][uid, window]}
        nfolds = len({fid for fid, _ in scored})
        return {**risks, "folds_expected": len(fids), "folds_supported": nfolds,
            "record_risks_expected": len(fids)*len(seeds),
            "record_risks_supported": nfolds*len(seeds),
            "complete_fold_seed_support": nfolds == len(fids),
            "cohort_battery_occurrences": len(cohort), "supported_battery_occurrences": len(scored),
            "unsupported_battery_occurrences": len(cohort)-len(scored),
            "distinct_supported_batteries": len({uid for _, uid in scored}),
            "points_without_seed_duplication": sum(supports[fid][uid, window] for fid, uid in scored)}

    def fraction(control, candidate, window, task, domain):
        fids = select(task, domain)
        flat = weights(fids, window)
        better, terms = 0, []
        for fid, uid, weight in flat:
            risks = {g: math.fsum(float(tables[fid, g, s][uid, window]["mae"])
                                  for s in seeds_of(g))/len(seeds_of(g)) for g in (control, candidate)}
            improved = risks[candidate] < risks[control]
            better += int(improved)
            terms.append(weight*int(improved))
        return {"fraction_task_fold_equal": math.fsum(terms) if flat else None,
            "improved_battery_occurrences": better, "paired_battery_occurrences": len(flat),
            "folds_supported": len({fid for fid, _, _ in flat}), "folds_expected": len(fids),
            "risk_unit": "same_fold_battery_seed_mean_MAE_before_indicator; ties_not_improved"}

    def comparison(control, candidate, window, *, task=None, domain=None, seed="ALL"):
        before = aggregate(control, window, task=task, domain=domain,
                           seed=None if control == "RIDGE" else seed)
        after = aggregate(candidate, window, task=task, domain=domain, seed=seed)
        result = {"control_mae": before["mae"], "candidate_mae": after["mae"],
            "relative_mae_gain": _gain(before["mae"], after["mae"]),
            "complete_fold_seed_support": before["complete_fold_seed_support"] and after["complete_fold_seed_support"],
            **{f"gain_{metric}": (before[metric]-after[metric] if before[metric] is not None
                and after[metric] is not None else None) for metric in METRICS}}
        if seed == "ALL":
            result["paired_seed_mean"] = fraction(control, candidate, window, task, domain)
        else:
            result.update(control_seed=None if control == "RIDGE" else seed, candidate_seed=seed)
        return result

    domains = sorted({meta["held_domain"] for meta in foldmap.values()})
    overall = {g: {h: aggregate(g, h) for h in WINDOWS} for g in GROUPS}
    by_task = {t: {g: {h: aggregate(g, h, task=t) for h in WINDOWS} for g in GROUPS} for t in TASKS}
    by_domain = {d: {g: {h: aggregate(g, h, domain=d) for h in WINDOWS} for g in GROUPS} for d in domains}
    by_seed = {g: {str(s) if s is not None else "NONE": {h: aggregate(g, h, seed=s) for h in WINDOWS}
                   for s in seeds_of(g)} for g in GROUPS}
    comparisons = {f"{candidate}_vs_{control}": {
        "control": control, "candidate": candidate,
        "overall": {h: comparison(control, candidate, h) for h in WINDOWS},
        "by_task": {t: {h: comparison(control, candidate, h, task=t) for h in WINDOWS} for t in TASKS},
        "by_domain": {d: {h: comparison(control, candidate, h, domain=d) for h in WINDOWS} for d in domains},
        "by_seed": {str(s): {h: comparison(control, candidate, h, seed=s) for h in WINDOWS} for s in SEEDS}}
        for control, candidate in PAIRS}
    main = comparisons["HMR_vs_HM"]
    favorable_tasks = sum(main["by_task"][t]["full"]["gain_mae"] is not None and
                           main["by_task"][t]["full"]["gain_mae"] > 0 for t in TASKS)
    favorable_domains = sum(main["by_domain"][d]["full"]["gain_mae"] is not None and
                             main["by_domain"][d]["full"]["gain_mae"] > 0 for d in domains)
    full = main["overall"]["full"]
    gain = full["relative_mae_gain"]
    improved_fraction = full["paired_seed_mean"]["fraction_task_fold_equal"]
    checks = {
        "registered_all_group_seed_cell_support_paired": True,
        "full_and_near_nonempty_in_every_fold_group_seed": all(overall[g][h]["complete_fold_seed_support"]
            for g in GROUPS for h in ("full", "near_100_150")),
        "HMR_vs_HM_full_relative_MAE_gain_at_least_3pct": gain is not None and gain >= .03,
        "both_seed_overall_full_MAE_gain_positive_vs_HM": all(
            main["by_seed"][str(s)]["full"]["gain_mae"] is not None and
            main["by_seed"][str(s)]["full"]["gain_mae"] > 0 for s in SEEDS),
        "at_least_3_of_4_tasks_positive_vs_HM": favorable_tasks >= 3,
        "at_least_6_of_10_distinct_domains_positive_vs_HM": favorable_domains >= 6,
        "seed_mean_battery_improvement_fraction_at_least_055_vs_HM": improved_fraction is not None and improved_fraction >= .55,
    }
    for control in ("H", "H_STRONG", "RIDGE"):
        baseline, candidate = overall[control]["full"]["mae"], overall["HMR"]["full"]["mae"]
        checks[f"HMR_full_MAE_strictly_beats_{control}"] = baseline is not None and candidate is not None and candidate < baseline
    for control in ("HM", "H_STRONG", "RIDGE"):
        baseline, candidate = overall[control]["near_100_150"]["mae"], overall["HMR"]["near_100_150"]["mae"]
        checks[f"near_MAE_at_most_5pct_harm_vs_{control}"] = baseline is not None and candidate is not None and candidate <= baseline*1.05
    passed = all(checks.values())
    return {"overall": overall, "by_task": by_task, "by_seed": by_seed, "by_domain": by_domain,
        "comparisons": comparisons,
        "gate": {"decision": "PASS_STATIC_REFERENCE_TRANSFER" if passed else "STOP_STATIC_REFERENCE_TRANSFER",
                 "checks": checks, "all_checks_pass": passed, "favorable_tasks": favorable_tasks,
                 "registered_tasks": 4, "favorable_distinct_domains": favorable_domains,
                 "registered_distinct_domains": 10, "spec": copy_spec()},
        "support": {"folds": 32, "tasks": 4, "distinct_held_domains": 10,
            "neural_records": 256, "selected_ridge_records": 32, "total_records": 288,
            "ridge_seed_duplication": False, "source_model_fit_budget": 416,
            "row_count_pairing_verified": True, "pointwise_mask_identity_verified_by_this_module": False}}


def copy_spec():
    return {key: value.copy() if isinstance(value, list) else value for key, value in GATE_SPEC.items()}


def compare_recomputed(recomputed, saved):
    """Compare all derived leaves; allow only unrelated top-level provenance."""
    counts = {"compared_fields": 0, "numeric_fields": 0, "maximum_absolute_difference": 0.}

    def visit(expected, actual, top=False):
        if isinstance(expected, dict):
            _require(isinstance(actual, dict) and (set(expected) <= set(actual) if top else set(expected) == set(actual)),
                     "AGGREGATE_SCHEMA_MISMATCH")
            for key in expected:
                visit(expected[key], actual[key])
        elif isinstance(expected, list):
            _require(isinstance(actual, list) and len(expected) == len(actual), "AGGREGATE_LIST_MISMATCH")
            for a, b in zip(expected, actual):
                visit(a, b)
        else:
            counts["compared_fields"] += 1
            if expected is None or isinstance(expected, (bool, int, str)):
                _require(type(actual) is type(expected) and actual == expected, "EXACT_SUPPORT_OR_GATE_MISMATCH")
            else:
                _require(_finite(actual), "NONFINITE_SAVED_AGGREGATE")
                error = abs(float(expected)-float(actual))
                counts["numeric_fields"] += 1
                counts["maximum_absolute_difference"] = max(counts["maximum_absolute_difference"], error)
                _require(math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12), "NUMERIC_AGGREGATE_MISMATCH")

    visit(recomputed, saved, top=True)
    return counts


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_saved(*, private_root=PRIVATE, public_root=PUBLIC):
    """No arrays/targets/checkpoints; one immutable post-finalization receipt."""
    private_root, public_root = Path(private_root), Path(public_root)
    output = public_root / "AGGREGATION_RECOMPUTATION.json"
    _require(not output.exists(), "DO_NOT_OVERWRITE_AGGREGATION_RECOMPUTATION")
    done_path = public_root / "FINALIZATION_DONE.json"
    done = _read(done_path)
    _require(done.get("status") == "COMPLETE", "COMPLETE_FINALIZATION_REQUIRED")
    result_path, gate_path = public_root / "RESULTS.json", public_root / "GATE_DECISION.json"
    for path in (result_path, gate_path):
        _require(done["output_sha256"][path.name] == _sha(path), "BOUND_PUBLIC_RESULT_CHANGED")
    result, gate = _read(result_path), _read(gate_path)
    _require(done.get("lock_sha256") == result.get("lock_sha256") and
             done.get("decision") == gate.get("decision") and result["gate"] == gate,
             "FINALIZATION_GATE_IDENTITY_CHANGED")
    records_path = private_root / "HELD_CELL_RECORDS.json"
    records_sha = _sha(records_path)
    records = _read(records_path)
    rebuilt = recompute(records)
    checks = compare_recomputed(rebuilt, result)
    receipt = {"schema": "REFERENCE_TRANSFER_AGGREGATION_RECOMPUTATION_V1", "status": "PASS", **checks,
        "records": len(records), "folds": 32, "metrics": list(METRICS), "comparisons": 5,
        "windows": list(WINDOWS), "all_aggregate_support_comparison_gate_fields_checked": True,
        "input_sha256": {"held_cell_records": records_sha, "results": _sha(result_path),
                         "gate": _sha(gate_path), "finalization_done": _sha(done_path)},
        "source_sha256": _sha(Path(__file__)),
        "model_fits": 0, "model_forwards": 0, "optimizer_updates": 0,
        "target_or_prediction_arrays_decoded": 0, "model_weights_decoded": 0,
        "scope": "second flat-weight aggregation of existing cell metrics; not a new metric/label/model implementation",
        "prior_cell_records_manifest_binding_asserted": False,
        "execution_accounting_and_explanatory_definitions_recomputed": False}
    # Exclusive final create. No old result/gate/report can be overwritten.
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify",))
    parser.parse_args()
    result = verify_saved()
    print(json.dumps({"status": result["status"], "compared_fields": result["compared_fields"],
                      "maximum_absolute_difference": result["maximum_absolute_difference"]}))
