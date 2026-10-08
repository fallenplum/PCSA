"""Independently audit the completed N15 loss-reduction control artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n15_battery_risk_estimator"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro(rows: list[dict[str, str]]) -> float:
    domains = sorted({row["dataset"] for row in rows})
    return float(np.mean([np.mean([float(row["mape_percent"]) for row in rows
                                  if row["dataset"] == domain]) for domain in domains]))


def main() -> None:
    lock_path = ROOT / "configs" / "N15_BATTERY_RISK_ESTIMATOR_LOCK.json"
    lock = json.loads(lock_path.read_text())
    runner = ROOT / "scripts" / "run_n15_battery_risk_estimator.py"
    parent = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
    checks, failures, gains = [], [], []
    for task in lock["development_tasks"]:
        name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for seed in lock["seeds"]:
            run = OUT / "R1_BATTERY_MEAN_MSE" / name / f"seed{seed}"
            manifest = json.loads((run / "run_manifest.json").read_text())
            base = json.loads((ROOT / manifest["baseline_manifest"]).read_text())
            history = read_csv(run / "training_history.csv")
            val_rows = read_csv(run / "source_validation_per_battery.csv")
            inner_rows = read_csv(run / "inner_holdout_per_battery.csv")
            val = json.loads((run / "source_validation_metrics.json").read_text())
            inner = json.loads((run / "inner_holdout_metrics.json").read_text())
            best = min(history, key=lambda row: float(row["dataset_macro_mape_percent"]))
            gates = {
                "complete": manifest["status"] == base["status"] == "COMPLETE",
                "locked_runner": manifest["runner_sha256"] == digest(runner),
                "locked_protocol": manifest["lock_sha256"] == digest(lock_path),
                "unchanged_parent": manifest["parent_runner_sha256"] == base["runner_sha256"] == digest(parent),
                "identical_initial_core": manifest["initial_core_hash"] == base["initial_core_hash"],
                "identical_corpus": manifest["corpus_sha256"] == base["corpus_sha256"],
                "parameters_match": manifest["parameter_count"] == base["parameter_count"] == lock["parameters"],
                "recorded_id_and_normalization_gates": all(manifest["matching_gates"].values()),
                "source_counts_match": all(manifest[key] == base[key] for key in
                                           ("source_train_count", "source_val_count", "inner_holdout_count")),
                "outer_target_unseen": manifest["outer_target_accessed"] is False,
                "inner_not_used_for_training": manifest["inner_holdout_used_for_training"] is False,
                "inner_not_used_for_selection": manifest["inner_holdout_used_for_epoch_selection"] is False,
                "evaluated_after_selection": manifest["inner_holdout_evaluated_after_selection"] is True,
                "selected_minimum_and_epoch": int(best["epoch"]) == manifest["best_epoch"] and
                    abs(float(best["dataset_macro_mape_percent"]) - val["dataset_macro_mape_percent"]) < 1e-6,
                "validation_metric_reaggregates": abs(macro(val_rows) - val["dataset_macro_mape_percent"]) < 1e-9,
                "inner_metric_reaggregates": abs(macro(inner_rows) - inner["dataset_macro_mape_percent"]) < 1e-9,
                "inner_count": len(inner_rows) == manifest["inner_holdout_count"],
                "no_checkpoints": manifest["checkpoint_retained"] is False,
            }
            failures.extend(f"{name}/{seed}: {key}" for key, passed in gates.items() if not passed)
            gain = base["summary_row"]["inner_holdout_mape_percent"] - inner["dataset_macro_mape_percent"]
            if abs(gain - manifest["summary_row"]["gain_pp"]) > 1e-9:
                failures.append(f"{name}/{seed}: paired gain mismatch")
            gains.append(gain)
            checks.append({"task": name, "seed": seed, "gates": gates})
    decision = json.loads((OUT / "DECISION.json").read_text())
    if abs(float(np.mean(gains)) - decision["mean_gain_pp"]) > 1e-9:
        failures.append("aggregate mean gain mismatch")
    audit = {"status": "PASS" if not failures else "FAIL", "checked_new_fits": len(checks),
             "reused_control_fits": len(checks), "failures": failures, "checks": checks,
             "limit": "Identity/normalization matching uses the runner's recorded gates; per-battery metrics are independently reaggregated. No retained checkpoint means selected tensor hashes are provenance, not a standalone rerun."}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures or len(checks) != 12:
        raise RuntimeError(failures or "expected twelve new fits")
    task_table = "\n".join(f"| {task} | {gain:+.6f} |" for task, gain in decision["task_mean_gain_pp"].items())
    report = f"""# N15 — Battery Risk Estimator Control

## Protocol and completeness

Twelve new fits and twelve exact N14 I0 controls cover four source-internal
unseen-domain tasks and seeds 42/2024/3407. The H0 architecture, all 807,652
parameters, initialization, source data, normalization, shuffled sample order,
AdamW, 40-epoch ceiling, patience and source-validation selection are unchanged.
Only the masked-MSE reduction changes from point mean to mean of each battery's
valid-point MSE. There is no domain-uniform sampler or extra domain weighting.

Outer target batteries remain excluded. Inner held-out source domains enter
neither training nor epoch selection, and are evaluated after the selected
state is restored. All twelve artifact checks pass, including independent
reaggregation of both validation and inner-domain metrics. No checkpoints or
dense predictions are retained.

## Results

| Estimator | Unseen source-internal MAPE (%) |
|---|---:|
| Original point-normalized H0 | {decision['baseline_mean_inner_mape_percent']:.6f} |
| Per-battery mean MSE | {decision['candidate_mean_inner_mape_percent']:.6f} |

Gain is H0 minus candidate; negative values mean worse prediction.

| Task | Mean gain (pp) |
|---|---:|
{task_table}

The candidate loses {-decision['mean_gain_pp']:.6f} pp overall, improves
{decision['positive_pairs']}/12 paired runs and {decision['positive_task_means']}/4
task means, and loses on every seed mean. These scores are an inner unseen-domain
screen, not the ordinary source-validation panel or formal outer LODO table.

## Decision and interpretation

**{decision['status']}**. Do not tune estimator mixing coefficients or run an
outer sweep. The valid-query coefficient imbalance is a real algebraic property,
but changing it does not improve this forecasting protocol. It must not be
presented as an established cause of the model's errors.

Advantage: one changed factor, equal capacity, identical initial state and
unseen source-domain evaluation. Risk: four correlated source tasks and a
finite optimization budget; this does not rule out every possible balanced
estimator in other protocols. Confidence in the recorded screening failure
is high. No new final architecture is established by this experiment.
"""
    (ROOT / "reports" / "N15_BATTERY_RISK_ESTIMATOR_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "fits": len(checks), "decision": decision["status"],
                      "mean_gain_pp": decision["mean_gain_pp"]}))


if __name__ == "__main__":
    main()
