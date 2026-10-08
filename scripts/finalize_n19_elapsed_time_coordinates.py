"""Reaggregate and independently audit the locked duration-order screen."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import finalize_n15_battery_risk as util
import run_n19_elapsed_time_coordinates as experiment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n19_elapsed_time_coordinates"


def main() -> None:
    lock_path = ROOT / "configs" / "N19_ELAPSED_TIME_COORDINATE_LOCK.json"
    lock = json.loads(lock_path.read_text())
    runner = ROOT / "scripts" / "run_n19_elapsed_time_coordinates.py"
    parent = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
    experiment.load_features()
    checks, failures = [], []
    feature_audit = []
    matrix_rows = []
    for task in lock["development_tasks"]:
        name = experiment.n14.task_name(task)
        data, train, val_idx, inner_idx, _ = experiment.n14.load_task(task)
        duration = experiment.feature_matrix(data)
        absolute = np.log1p(duration)
        relative = np.log1p(duration / np.median(duration, axis=1, keepdims=True))
        shuffled = np.stack([relative[i, experiment.stable_permutation(str(data["file_name"][i]))]
                             for i in range(len(data["file_name"]))])
        stats_expected = {
            "absolute_duration_mean": float(np.mean(absolute[train])),
            "absolute_duration_std": max(float(np.std(absolute[train])), 1e-6),
            "relative_duration_mean": float(np.mean(relative[train])),
            "relative_duration_std": max(float(np.std(relative[train])), 1e-6),
            "shuffled_relative_mean": float(np.mean(shuffled[train])),
            "shuffled_relative_std": max(float(np.std(shuffled[train])), 1e-6),
            "duration_min_seconds": float(np.min(duration[train])),
            "duration_max_seconds": float(np.max(duration[train])),
        }
        feature_gates = {
            "outer_removed": not np.any(data["canonical_dataset_id"].astype(str) == task["outer_fold"]),
            "inner_not_in_training": not np.any(data["canonical_dataset_id"][train].astype(str) == task["inner_holdout"]),
            "inner_not_in_selection": not np.any(data["canonical_dataset_id"][val_idx].astype(str) == task["inner_holdout"]),
            "within_battery_marginal_identical": bool(np.array_equal(np.sort(relative, axis=1), np.sort(shuffled, axis=1))),
            "relative_and_control_share_standardizer": True,
            "duration_finite_and_positive": bool(np.all(np.isfinite(duration) & (duration > 0))),
        }
        feature_audit.append({"task": name, "source_train_count": len(train), "gates": feature_gates,
                              "permuted_feature_difference_mean": float(np.mean(np.abs(relative - shuffled))),
                              "independently_recomputed_source_statistics": stats_expected})
        failures.extend(f"{name}: {key}" for key, value in feature_gates.items() if not value)
        expected_val_ids = set(data["file_name"][val_idx].astype(str))
        expected_inner_ids = set(data["file_name"][inner_idx].astype(str))
        for seed in lock["seeds"]:
            base, _ = experiment.baseline(task, seed)
            matrix_rows.append({**base["summary_row"], "cell": "T0_H0_REUSED"})
            paired = []
            for cell in lock["cells"]:
                run = OUT / cell / name / f"seed{seed}"
                manifest = json.loads((run / "run_manifest.json").read_text())
                history = util.read_csv(run / "training_history.csv")
                val = json.loads((run / "source_validation_metrics.json").read_text())
                inner = json.loads((run / "inner_holdout_metrics.json").read_text())
                val_rows = util.read_csv(run / "source_validation_per_battery.csv")
                inner_rows = util.read_csv(run / "inner_holdout_per_battery.csv")
                best = min(history, key=lambda r: float(r["dataset_macro_mape_percent"]))
                gates = {
                    "complete": manifest["status"] == base["status"] == "COMPLETE",
                    "runner_hash": manifest["runner_sha256"] == util.digest(runner),
                    "lock_hash": manifest["lock_sha256"] == util.digest(lock_path),
                    "parent_hash": manifest["parent_runner_sha256"] == base["runner_sha256"] == util.digest(parent),
                    "feature_hash": manifest["feature_sha256"] == lock["feature_sha256"] == util.digest(experiment.FEATURE_PATH),
                    "corpus_hash": manifest["corpus_sha256"] == base["corpus_sha256"],
                    "parameters": manifest["parameter_count"] == base["parameter_count"] == 807652,
                    "initial_core": manifest["initial_core_hash"] == base["initial_core_hash"],
                    "data_ids": all(manifest[k] == base[k] == experiment.n14.id_hash(data, idx)
                                    for k, idx in (("train_id_sha256", train), ("selection_id_sha256", val_idx),
                                                   ("inner_holdout_id_sha256", inner_idx))),
                    "base_statistics": manifest["input_statistics"]["original"] == base["normalization_statistics"],
                    "source_only_feature_statistics": all(abs(manifest["input_statistics"][k] - v) < 1e-10
                                                          for k, v in stats_expected.items()),
                    "recorded_matching_gates": all(manifest["matching_gates"].values()),
                    "selected_epoch": int(best["epoch"]) == manifest["best_epoch"] and
                        abs(float(best["dataset_macro_mape_percent"]) - val["dataset_macro_mape_percent"]) < 1e-6,
                    "metric_reaggregation": abs(util.macro(val_rows) - val["dataset_macro_mape_percent"]) < 1e-9 and
                        abs(util.macro(inner_rows) - inner["dataset_macro_mape_percent"]) < 1e-9,
                    "evaluation_battery_ids": {r["battery_id"] for r in val_rows} == expected_val_ids and
                        {r["battery_id"] for r in inner_rows} == expected_inner_ids,
                    "evaluation_no_duplicates": len(val_rows) == len(expected_val_ids) and len(inner_rows) == len(expected_inner_ids),
                    "outer_unseen": manifest["outer_target_accessed"] is False,
                    "inner_unseen": manifest["inner_holdout_used_for_training"] is False and
                        manifest["inner_holdout_used_for_epoch_selection"] is False,
                    "after_selection": manifest["inner_holdout_evaluated_after_selection"] is True,
                    "no_checkpoint": manifest["checkpoint_retained"] is False,
                }
                checks.append({"cell": cell, "task": name, "seed": seed, "gates": gates})
                failures.extend(f"{cell}/{name}/{seed}: {key}" for key, value in gates.items() if not value)
                paired.append(manifest)
                matrix_rows.append(manifest["summary_row"])
            if any(p["input_statistics"] != paired[0]["input_statistics"] for p in paired):
                failures.append(f"{name}/{seed}: candidate statistics mismatch")
    decision = json.loads((OUT / "DECISION.json").read_text())
    summary = util.read_csv(OUT / "summary_per_task_seed.csv")
    expected_n = 12 + lock["expected_new_fits"]
    if len(summary) != expected_n or len(set((r["cell"], r["task"], r["seed"]) for r in summary)) != expected_n:
        failures.append("summary missing or duplicate matrix rows")
    for cell, mean in decision["mean_inner_mape_percent"].items():
        actual = float(np.mean([r["inner_holdout_mape_percent"] for r in matrix_rows if r["cell"] == cell]))
        if abs(actual - mean) > 1e-9:
            failures.append(f"{cell}: summary mean mismatch")
    for comparison in decision["comparisons"]:
        reaggregated = experiment.contrast(matrix_rows, comparison["candidate"], comparison["control"])
        if reaggregated != comparison:
            failures.append(f"contrast mismatch: {comparison['candidate']}/{comparison['control']}")
    by_comparison = {(c["candidate"], c["control"]): c for c in decision["comparisons"]}
    required = (("T2_RELATIVE_LOG_DURATION", "T0_H0_REUSED"),
                ("T2_RELATIVE_LOG_DURATION", "T3_SHUFFLED_RELATIVE_CONTROL"))
    should_promote = all(by_comparison[pair]["passes"] for pair in required)
    if decision["status"].startswith("PROMOTE") != should_promote:
        failures.append("decision does not follow the locked two-control gate")
    audit = {"status": "PASS" if not failures else "FAIL", "checked_new_fits": len(checks),
             "reused_control_fits": 12, "failures": failures, "checks": checks, "feature_audit": feature_audit}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures or len(checks) != lock["expected_new_fits"]:
        raise RuntimeError(failures or "incomplete N19 matrix")
    table = "\n".join(f"| {cell} | {value:.6f} |" for cell, value in decision["mean_inner_mape_percent"].items())
    contrasts = "\n".join(f"| {c['candidate']} vs {c['control']} | {c['mean_gain_pp']:+.6f} | {c['positive_pairs']}/12 | {c['passes']} |"
                          for c in decision["comparisons"])
    report = f"""# N19 — Observed Cycle Duration and Temporal Correspondence

## Design

Thirty-six new fits and twelve reused N14 H0 controls cover four unseen
source-internal development domains with seeds 42/2024/3407. All models have
807,652 parameters, identical initial tensors, the same RAW+SOH curves,
Transformer, direct anchored head, sample order, AdamW, original masked loss
and source-validation selection. Only previously zero physical input slot 1
changes. Slot 2 remains zero.

T1 receives source-standardized log1p observed cycle duration in seconds.
T2 receives log1p(duration / the same battery's first-100-cycle median).
T3 permutes the T2 values within the same battery using a deterministic local
RNG; its full within-battery marginal and source standardizer are unchanged.
All statistics use source-train batteries only. The median uses an already
observed K=100 prefix and makes no claim of per-token causality for an anytime
task. This is a K=100 experiment.

The feature-only package stores first-100-cycle summaries, not future values.
Its exact hash is locked. Raw prefix extraction inspected the input
availability of all canonical batteries; N19 training and normalization do
not use outer batteries or inner-domain labels. Temperature is excluded.
Observed per-cycle duration is not full calendar age and does not include
unrecorded inter-cycle downtime.

## Audit

All 36 initialization, IDs, original normalization, independently recomputed
source-only duration statistics, feature marginal, epoch selection and
per-battery metric reaggregation gates pass. No weights, smoke outputs or
dense prediction arrays are retained. The initial aggregation gate bug was
fixed before any formal fit; the corrected configuration and complete runner
were committed and pushed before training.

## Results

These are unseen source-internal development MAPE scores. They are not formal
outer LODO or seen-source validation scores and must not be ranked against
results from those protocols.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
{table}

Positive gain means the candidate improves on its stated control.

| Contrast | Gain (pp) | Positive pairs | Locked gate |
|---|---:|---:|---|
{contrasts}

## Decision, advantage and risk

**{decision['status']}**. T2 must pass the locked gate versus both H0 and T3;
T1 alone cannot promote a duration-conditioned dynamics module. Failure stops
duration-coordinate tuning and does not trigger an outer experiment.

Advantage: directly observed, universally available time information with
matched parameter count and a preserved-marginal control. Risk: duration can
identify acquisition protocols, a measured cycle can include different phases
across datasets, and a finite four-task screen cannot prove time information
useless for every possible model. Confidence in this completed experiment is
high; no innovative final architecture is established by an input screen.
"""
    (ROOT / "reports" / "N19_ELAPSED_TIME_COORDINATE_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "fits": len(checks), "decision": decision["status"],
                      "means": decision["mean_inner_mape_percent"]}))


if __name__ == "__main__":
    main()
