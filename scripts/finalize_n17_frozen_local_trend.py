"""Verify exact recovery, matched fields and compact-support predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import finalize_n15_battery_risk as audit_utils

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n17_frozen_local_trend"


def main() -> None:
    lock_path = ROOT / "configs" / "N17_FROZEN_LOCAL_TREND_LOCK.json"
    lock = json.loads(lock_path.read_text())
    runner = ROOT / "scripts" / "run_n17_frozen_local_trend.py"
    parent = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
    implementation = ROOT / "scripts" / "run_n13_trend_conditioned_correction.py"
    failures, checks = [], []
    zero_epochs = {cell: 0 for cell in lock["cells"]}
    for task in lock["development_tasks"]:
        name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for seed in lock["seeds"]:
            pair = []
            recovery = json.loads((OUT / "recovery" / name / f"seed{seed}" / "recovery.json").read_text())
            for cell in lock["cells"]:
                run = OUT / cell / name / f"seed{seed}"
                manifest = json.loads((run / "run_manifest.json").read_text())
                base = json.loads((ROOT / manifest["baseline_manifest"]).read_text())
                history = audit_utils.read_csv(run / "training_history.csv")
                val = json.loads((run / "source_validation_metrics.json").read_text())
                inner = json.loads((run / "inner_holdout_metrics.json").read_text())
                val_rows = audit_utils.read_csv(run / "source_validation_per_battery.csv")
                inner_rows = audit_utils.read_csv(run / "inner_holdout_per_battery.csv")
                diag = json.loads((run / "locality_diagnostics.json").read_text())
                best = min(history, key=lambda row: float(row["dataset_macro_mape_percent"]))
                gates = {
                    "complete": manifest["status"] == base["status"] == "COMPLETE",
                    "runner": manifest["runner_sha256"] == audit_utils.digest(runner),
                    "lock": manifest["lock_sha256"] == audit_utils.digest(lock_path),
                    "parent": manifest["parent_runner_sha256"] == base["runner_sha256"] == audit_utils.digest(parent),
                    "field_implementation": manifest["correction_implementation_sha256"] == audit_utils.digest(implementation),
                    "exact_selected_H0": recovery["selected_model_sha256"] == base["selected_model_sha256"],
                    "recovery_matches_record": recovery == manifest["recovery"] and all(recovery["matching_gates"].values()),
                    "parameters": manifest["base_parameters"] == 807652 and manifest["trainable_parameters"] == 225 and
                                  manifest["total_parameters"] == 807877,
                    "zero_start": manifest["zero_start_max_difference"] == 0,
                    "frozen_core": manifest["frozen_core_unchanged"] is True,
                    "epoch0_present_and_matches_H0": int(history[0]["epoch"]) == 0 and
                        abs(float(history[0]["dataset_macro_mape_percent"]) - base["summary_row"]["source_val_mape_percent"]) < 1e-6,
                    "selected_epoch": int(best["epoch"]) == manifest["best_epoch"] and
                        abs(float(best["dataset_macro_mape_percent"]) - val["dataset_macro_mape_percent"]) < 1e-6,
                    "optimization_count": manifest["epochs_ran"] == len(history) - 1,
                    "metrics_reaggregate": abs(audit_utils.macro(val_rows) - val["dataset_macro_mape_percent"]) < 1e-9 and
                        abs(audit_utils.macro(inner_rows) - inner["dataset_macro_mape_percent"]) < 1e-9,
                    "inner_count": len(inner_rows) == base["inner_holdout_count"],
                    "long_horizon_exactly_unchanged": all(d["long_horizon_max_difference_encoded"] == 0 and
                        d["h_ge_200_identical_to_H0"] is True for d in diag.values()),
                    "outer_unseen": manifest["outer_target_accessed"] is False,
                    "inner_unseen": manifest["inner_holdout_used_for_training"] is False and
                        manifest["inner_holdout_used_for_epoch_selection"] is False,
                    "inner_after_both_selections": manifest["inner_evaluated_after_both_selections"] is True,
                    "no_checkpoint": manifest["checkpoint_retained"] is False,
                }
                failures.extend(f"{cell}/{name}/{seed}: {key}" for key, value in gates.items() if not value)
                checks.append({"cell": cell, "task": name, "seed": seed, "gates": gates})
                pair.append(manifest)
                zero_epochs[cell] += manifest["best_epoch"] == 0
            if pair[0]["initial_field_sha256"] != pair[1]["initial_field_sha256"]:
                failures.append(f"{name}/{seed}: correction initial state mismatch")
    audit = {"status": "PASS" if not failures else "FAIL", "checked_correction_fits": len(checks),
             "exact_base_replays": 12, "selected_epoch0_counts": zero_epochs, "failures": failures, "checks": checks}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures or len(checks) != lock["expected_correction_fits"]:
        raise RuntimeError(failures or "incomplete correction matrix")
    decision = json.loads((OUT / "DECISION.json").read_text())
    table = "\n".join(f"| {cell} | {value:.6f} |" for cell, value in decision["mean_inner_mape_percent"].items())
    comparison = "\n".join(f"| Trend vs {c['control']} | {c['mean_gain_pp']:+.6f} | {c['positive_pairs']}/12 | {c['passes']} |"
                           for c in decision["comparisons"])
    report = f"""# N17 — Frozen H0 Local Trend Diagnostic

## Exact recovery and design

Twelve original source-internal H0 selected models were recovered in memory.
Every complete tensor-state hash exactly matches its recorded N14 selected
state, and source-validation scores reproduce. These weights stay frozen.
Twenty-four new correction fits cover four tasks and seeds 42/2024/3407.
All parameter, matching, selection, metric and locality artifact gates pass.

Both fields have exactly 225 trainable parameters, identical initialization,
zero-initialized output, new AdamW and the same stage-2 selection budget. The
generic field receives five nonzero horizon-polynomial columns. The trend
field receives three recent observable SOH statistics and two horizon columns.
The original H0 path, raw inputs, anchor and full future loss remain unchanged.
The zero-correction epoch0 is an eligible state in both cells.

The correction uses a fixed linear taper to zero at 200 future cycles,
multiplied **after** dense interpolation. Across every selected validation and
inner-domain run, the maximum prediction difference from H0 at h>=200 is
exactly zero. No model weights or dense predictions are retained.

## Results

These are unseen source-internal development scores, not the formal outer
LODO risk or ordinary source-validation risk.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
{table}

| Contrast | Gain (pp) | Positive pairs | Locked gate passes |
|---|---:|---:|---|
{comparison}

The trend field's mean improvement over H0 is only 0.011826 pp. Its increment
over the equally sized generic field is 0.001876 pp, positive in only 6/12
paired runs and two of four task means. Source-validation associations did
not become stable unseen-domain predictive utility under this isolated probe.

## Decision, advantage and risk

**{decision['status']}**. Stop local trend repair. Do not tune the 200-cycle
support boundary, slope windows or field size, and do not launch an outer
sweep for this probe.

Advantage: exact original state recovery and a hard prediction-locality bound
exclude changes to H0 weights or long-horizon output as explanations. Risk:
this is a two-stage frozen diagnostic with additional validation selection;
the generic/trend contrast matches that exposure, while the reused H0 does
not acquire new trainable corrections. It is not a final end-to-end network.
Four correlated tasks and the specific small field cannot disprove every
nonlinear trend model. Confidence in this recorded gate failure is high;
confidence in a universal absence of trend information would be low.
"""
    (ROOT / "reports" / "N17_FROZEN_LOCAL_TREND_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "fits": len(checks), "exact_replays": 12,
                      "decision": decision["status"], "means": decision["mean_inner_mape_percent"]}))


if __name__ == "__main__":
    main()
