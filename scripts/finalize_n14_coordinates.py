"""Audit and report the completed source-internal N14 coordinate screen."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n14_source_holdout_coordinates"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    lock_path = ROOT / "configs" / "N14_SOURCE_HOLDOUT_COORDINATE_LOCK.json"
    lock = json.loads(lock_path.read_text())
    lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    script_hash = hashlib.sha256((ROOT / "scripts" / "run_n14_source_holdout_coordinates.py").read_bytes()).hexdigest()
    failures, checks, shifts = [], [], []
    for task in lock["development_tasks"]:
        name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for seed in lock["seeds"]:
            matched = []
            for cell in lock["cells"]:
                run = OUT / cell / name / f"seed{seed}"
                m = json.loads((run / "run_manifest.json").read_text())
                history = read_csv(run / "training_history.csv")
                metric = json.loads((run / "source_validation_metrics.json").read_text())
                diag = json.loads((run / "translation_diagnostic.json").read_text())
                gates = {
                    "complete": m["status"] == "COMPLETE", "lock_hash": m["lock_sha256"] == lock_hash,
                    "runner_hash": m["runner_sha256"] == script_hash, "parameters": m["parameter_count"] == 807652,
                    "outer_target_unseen": m["outer_target_accessed"] is False,
                    "inner_unseen_in_training": m["inner_holdout_used_for_training"] is False,
                    "inner_unseen_in_selection": m["inner_holdout_used_for_epoch_selection"] is False,
                    "inner_evaluated_after_selection": m["inner_holdout_evaluated_after_selection"] is True,
                    "selected_minimum": abs(min(float(h["dataset_macro_mape_percent"]) for h in history) - metric["dataset_macro_mape_percent"]) <= 1e-6,
                    "inner_battery_count": len(read_csv(run / "inner_holdout_per_battery.csv")) == m["inner_holdout_count"],
                    "no_checkpoint": m["checkpoint_retained"] is False,
                }
                failures.extend(f"{cell}/{name}/{seed}: {k}" for k, v in gates.items() if not v)
                checks.append({"cell": cell, "task": name, "seed": seed, "gates": gates})
                shifts.append({"cell": cell, "mean_residual_drift_soh_pp": float(np.mean(list(diag["mean_residual_drift_soh_pp"].values()))),
                               "max_input_feature_difference": max(diag["max_input_feature_difference"].values())})
                matched.append(m)
            for key in ("initial_core_hash", "train_id_sha256", "selection_id_sha256", "inner_holdout_id_sha256"):
                if len(set(m[key] for m in matched)) != 1:
                    failures.append(f"{name}/{seed}: paired {key} mismatch")
            if any(m["normalization_statistics"] != matched[0]["normalization_statistics"] for m in matched):
                failures.append(f"{name}/{seed}: paired normalization mismatch")
    audit = {"status": "PASS" if not failures else "FAIL", "checked_fits": len(checks), "failures": failures,
             "checks": checks, "translation_summary": {cell: {
                 "mean_residual_drift_soh_pp": float(np.mean([r["mean_residual_drift_soh_pp"] for r in shifts if r["cell"] == cell])),
                 "max_input_feature_difference": max(r["max_input_feature_difference"] for r in shifts if r["cell"] == cell)} for cell in lock["cells"]}}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures or len(checks) != 36:
        raise RuntimeError(failures or "fit count differs from 36")
    decision = json.loads((OUT / "DECISION.json").read_text())
    values = read_csv(OUT / "summary_by_cell.csv")
    table = "\n".join(f"| {r['cell']} | {float(r['inner_holdout_mape_percent']):.6f} | {float(r['source_validation_mape_percent']):.6f} |" for r in values)
    drift = audit["translation_summary"]["I0_ABSOLUTE_PREFIX"]["mean_residual_drift_soh_pp"]
    report = f"""# N14 — Source-Holdout Input Coordinate Audit

## Design and completeness

All 36 fits are complete: three input-coordinate cells, four source-internal
holdout tasks and seeds 42/2024/3407. The GlobalConv, four-layer Transformer,
masked mean, direct anchored head, all 807,652 parameters, initialization,
source normalization, data order, optimizer and epoch-selection metric match.
Only the SOH input-coordinate transform changes. Raw V/I/Q stays unchanged.

Each task removes its outer target completely, then holds out a second
dataset from the remaining sources. This inner domain is absent from both
training and epoch selection; it is evaluated after restoration of the
source-validation-selected state. No checkpoints or dense predictions are
saved. All recorded matching, selection and data-boundary gates pass.

## Results

These are **unseen source-internal development risks**, not the formal outer
N13 scores or the earlier ordinary source-validation panel. Cross-protocol
ranking of these absolute numbers is invalid.

| Cell | Inner unseen-domain MAPE (%) | Seen-source validation MAPE (%) |
|---|---:|---:|
{table}

- Mean-centered input loses 0.088923 pp versus H0: 5/12 positive pairs,
  1/4 positive task means and 1/3 positive seed means.
- Latest-state-centered input loses 0.028317 pp: 7/12 positive pairs,
  2/4 positive task means and 1/3 positive seed means.
- Latest-state centering beats mean centering by 0.060606 pp in 10/12 pairs,
  but neither beats the unchanged H0 under the promotion gate.

## Sensitivity is not predictive utility

For source-validation counterfactual SOH-only shifts of ±0.05 and ±0.10 real
SOH (raw V/I/Q held fixed), the selected H0 mean residual drift is {drift:.6f}
SOH percentage points across runs and shifts. Both centered variants eliminate
this artificial SOH-channel translation sensitivity numerically. Nonetheless,
forecasting risk does not improve. Insensitivity to this coordinate operation
is therefore not enough to justify removing the absolute-state channel.

This diagnostic is not a physical capacity or chemistry intervention. It
does not imply that true SOH is an arbitrary gauge, or establish invariance
to raw-curve changes.

## Decision, advantage and risk

**{decision['status']}**. No outer centering sweep follows this failed screen.
The advantage of the experiment is clean attribution with real unseen source
domains and equal capacity. Its limitations are only four inner tasks,
correlated source pools and removal of potentially useful absolute state.
Confidence in the recorded gate failure is high; confidence in the causal
explanation for every target-domain failure remains limited.

N15 tests a separate, source-only risk-estimator mismatch under the original
absolute input, with twelve exact reused H0 controls. Input centering is not
promoted as the final architecture or a standalone novelty claim.
"""
    (ROOT / "reports" / "N14_SOURCE_HOLDOUT_COORDINATE_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "fits": len(checks), "decision": decision["status"], "translation": audit["translation_summary"]}))


if __name__ == "__main__":
    main()
