"""Audit/report the locked capacity-coordinate and metadata factorial screen."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import finalize_n15_battery_risk as audit_utils

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n16_capacity_coordinates"


def main() -> None:
    lock_path = ROOT / "configs" / "N16_CAPACITY_COORDINATE_LOCK.json"
    lock = json.loads(lock_path.read_text())
    runner = ROOT / "scripts" / "run_n16_capacity_coordinates.py"
    parent = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
    checks, failures = [], []
    for task in lock["development_tasks"]:
        name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for seed in lock["seeds"]:
            paired = []
            for cell in lock["cells"]:
                run = OUT / cell / name / f"seed{seed}"
                manifest = json.loads((run / "run_manifest.json").read_text())
                base = json.loads((ROOT / manifest["baseline_manifest"]).read_text())
                history = audit_utils.read_csv(run / "training_history.csv")
                val = json.loads((run / "source_validation_metrics.json").read_text())
                inner = json.loads((run / "inner_holdout_metrics.json").read_text())
                best = min(history, key=lambda row: float(row["dataset_macro_mape_percent"]))
                val_rows = audit_utils.read_csv(run / "source_validation_per_battery.csv")
                inner_rows = audit_utils.read_csv(run / "inner_holdout_per_battery.csv")
                gates = {
                    "complete": manifest["status"] == base["status"] == "COMPLETE",
                    "runner": manifest["runner_sha256"] == audit_utils.digest(runner),
                    "lock": manifest["lock_sha256"] == audit_utils.digest(lock_path),
                    "parent": manifest["parent_runner_sha256"] == base["runner_sha256"] == audit_utils.digest(parent),
                    "parameters": manifest["parameter_count"] == base["parameter_count"] == lock["parameters_all_cells"],
                    "initial_core": manifest["initial_core_hash"] == base["initial_core_hash"],
                    "corpus": manifest["corpus_sha256"] == base["corpus_sha256"],
                    "data_ids": all(manifest[key] == base[key] for key in
                                    ("train_id_sha256", "selection_id_sha256", "inner_holdout_id_sha256")),
                    "base_statistics": manifest["input_statistics"]["original"] == base["normalization_statistics"],
                    "recorded_matching": all(manifest["matching_gates"].values()),
                    "outer_target_unseen": manifest["outer_target_accessed"] is False,
                    "inner_unseen": manifest["inner_holdout_used_for_training"] is False and
                                    manifest["inner_holdout_used_for_epoch_selection"] is False,
                    "post_selection_evaluation": manifest["inner_holdout_evaluated_after_selection"] is True,
                    "selected_epoch": int(best["epoch"]) == manifest["best_epoch"] and
                        abs(float(best["dataset_macro_mape_percent"]) - val["dataset_macro_mape_percent"]) < 1e-6,
                    "metrics_reaggregate": abs(audit_utils.macro(val_rows) - val["dataset_macro_mape_percent"]) < 1e-9 and
                        abs(audit_utils.macro(inner_rows) - inner["dataset_macro_mape_percent"]) < 1e-9,
                    "inner_count": len(inner_rows) == manifest["inner_holdout_count"],
                    "no_checkpoint": manifest["checkpoint_retained"] is False,
                }
                checks.append({"cell": cell, "task": name, "seed": seed, "gates": gates})
                failures.extend(f"{cell}/{name}/{seed}: {key}" for key, value in gates.items() if not value)
                paired.append(manifest)
            if any(m["input_statistics"] != paired[0]["input_statistics"] for m in paired):
                failures.append(f"{name}/{seed}: paired source statistics mismatch")
    audit = {"status": "PASS" if not failures else "FAIL", "checked_new_fits": len(checks),
             "reused_control_fits": 12, "failures": failures, "checks": checks}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures or len(checks) != lock["expected_new_fits"]:
        raise RuntimeError(failures or "incomplete 36-fit matrix")
    decision = json.loads((OUT / "DECISION.json").read_text())
    rows = audit_utils.read_csv(OUT / "summary_per_task_seed.csv")
    for cell, mean in decision["mean_inner_mape_percent"].items():
        actual = float(np.mean([float(row["inner_holdout_mape_percent"]) for row in rows if row["cell"] == cell]))
        if abs(actual - mean) > 1e-9:
            raise RuntimeError("summary reaggregation mismatch")
    table = "\n".join(f"| {cell} | {value:.6f} |" for cell, value in decision["mean_inner_mape_percent"].items())
    contrasts = "\n".join(f"| {c['candidate']} vs {c['control']} | {c['mean_gain_pp']:+.6f} | {c['positive_pairs']}/12 | {c['passes']} |"
                          for c in decision["comparisons"])
    report = f"""# N16 — Capacity Coordinate and Specification Control

## Design

The completed 2x2 screen reuses twelve exact N14 Q0/H0 fits and adds 36 fits:
Q1 = Q/nominal capacity without explicit size metadata; Q2 = raw Q plus size
metadata; Q3 = Q/nominal capacity plus size metadata. Four source-internal
unseen-domain tasks and seeds 42/2024/3407 use all 807,652 unchanged model
parameters, original loss, data order, AdamW and 40-epoch/patience-10 selection.
The existing zero physical-feature slot receives source-standardized log
nominal capacity in Q2/Q3. This adds specification access, not parameters.
The Q3/Q2 comparison controls for this access.

All source statistics use source-train batteries only. Each outer target is
removed; inner domains enter neither training nor epoch selection. Every
recorded initialization/data/statistics/selection gate passes, and per-battery
metric reaggregation passes. No checkpoints or dense prediction arrays remain.

## Input semantics and prior art

Canonical current was already divided by nominal capacity; it is not divided
again. Canonical Q retains Ah scaling. Prefix Q peaks and nominal sizes differ
substantially across source datasets. Q/nominal is not full SOH in partial
curve windows, especially RWTH and ISU. The fourth coordinate is kept unchanged
and is not relabeled measured SOC.

Nominal-capacity normalization is established preprocessing, including
[Lu et al., Nature Communications 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10183024/).
That work studies cross-domain SOH estimation with unlabeled target samples;
it does not establish gains in this zero-shot full-trajectory LODO protocol.
This experiment therefore cannot establish a standalone architecture novelty.

## Results

Scores are source-internal unseen-domain development MAPE, not formal outer
LODO or ordinary source-validation MAPE.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
{table}

Positive gain means the candidate improves on its stated control.

| Matched contrast | Gain (pp) | Positive pairs | Locked gate passes |
|---|---:|---:|---|
{contrasts}

## Decision, advantage and risk

**{decision['status']}**. Promotion requires Q1 versus Q0, or Q3 versus both
Q0 and Q2, to pass the prespecified mean/pair/task/seed/worst-task thresholds.
No denominator or metadata mixing-coefficient tuning follows a failed gate.

Advantage: the factorial controls separate scale transformation from explicit
specification access at equal parameter count. Risk: metadata can encode
dataset identity, and normalization can remove useful size context; four
development tasks cannot establish universal transfer. Confidence in the
completed artifact audit is high. A passing input screen alone would still
not establish the final innovative end-to-end network.
"""
    (ROOT / "reports" / "N16_CAPACITY_COORDINATE_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "fits": len(checks), "decision": decision["status"],
                      "means": decision["mean_inner_mape_percent"]}))


if __name__ == "__main__":
    main()
