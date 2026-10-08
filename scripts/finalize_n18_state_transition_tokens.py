"""Audit and report matched state-transition input attribution."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import finalize_n15_battery_risk as util

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n18_state_transition_tokens"


def main() -> None:
    lock_path = ROOT / "configs" / "N18_STATE_TRANSITION_TOKEN_LOCK.json"
    lock = json.loads(lock_path.read_text())
    runner = ROOT / "scripts" / "run_n18_state_transition_tokens.py"
    engine = ROOT / "scripts" / "run_n16_capacity_coordinates.py"
    parent = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
    checks, failures = [], []
    causality = json.loads((OUT / "FEATURE_CAUSALITY_AUDIT.json").read_text())
    if causality["status"] != "PASS" or not all(v["future_prefix_change_max_difference"] == 0 for v in causality["checks"].values()):
        failures.append("feature-causality gate failed")
    for task in lock["development_tasks"]:
        name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for seed in lock["seeds"]:
            pair = []
            for cell in lock["cells"]:
                run = OUT / cell / name / f"seed{seed}"
                record = json.loads((run / "run_manifest.json").read_text())
                base = json.loads((ROOT / record["baseline_manifest"]).read_text())
                val = json.loads((run / "source_validation_metrics.json").read_text())
                inner = json.loads((run / "inner_holdout_metrics.json").read_text())
                history = util.read_csv(run / "training_history.csv")
                val_rows, inner_rows = util.read_csv(run / "source_validation_per_battery.csv"), util.read_csv(run / "inner_holdout_per_battery.csv")
                best = min(history, key=lambda row: float(row["dataset_macro_mape_percent"]))
                gates = {
                    "complete": record["status"] == base["status"] == "COMPLETE",
                    "runner": record["runner_sha256"] == util.digest(runner),
                    "locked_protocol": record["lock_sha256"] == util.digest(lock_path),
                    "training_engine": record["training_engine_sha256"] == util.digest(engine),
                    "original_parent": record["parent_runner_sha256"] == base["runner_sha256"] == util.digest(parent),
                    "parameters": record["parameter_count"] == base["parameter_count"] == 807652,
                    "initial_core": record["initial_core_hash"] == base["initial_core_hash"],
                    "data_ids": all(record[key] == base[key] for key in ("train_id_sha256", "selection_id_sha256", "inner_holdout_id_sha256")),
                    "base_statistics": record["input_statistics"]["original"] == base["normalization_statistics"],
                    "recorded_matching": all(record["matching_gates"].values()),
                    "same_information": record["extra_observations"] is False and record["activated_physical_slots"] == [1, 2],
                    "selected_epoch": int(best["epoch"]) == record["best_epoch"] and
                        abs(float(best["dataset_macro_mape_percent"]) - val["dataset_macro_mape_percent"]) < 1e-6,
                    "metrics_reaggregate": abs(util.macro(val_rows) - val["dataset_macro_mape_percent"]) < 1e-9 and
                        abs(util.macro(inner_rows) - inner["dataset_macro_mape_percent"]) < 1e-9,
                    "outer_unseen": record["outer_target_accessed"] is False,
                    "inner_unseen": record["inner_holdout_used_for_training"] is False and record["inner_holdout_used_for_epoch_selection"] is False,
                    "after_selection": record["inner_holdout_evaluated_after_selection"] is True,
                    "inner_count": len(inner_rows) == record["inner_holdout_count"],
                    "no_checkpoint": record["checkpoint_retained"] is False,
                }
                failures.extend(f"{cell}/{name}/{seed}: {key}" for key, value in gates.items() if not value)
                checks.append({"cell": cell, "task": name, "seed": seed, "gates": gates})
                pair.append(record)
            if pair[0]["input_statistics"] != pair[1]["input_statistics"]:
                failures.append(f"{name}/{seed}: paired source feature statistics differ")
    audit = {"status": "PASS" if not failures else "FAIL", "new_fits": len(checks), "reused_control_fits": 12,
             "failures": failures, "checks": checks, "feature_causality": causality}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures or len(checks) != lock["expected_new_fits"]:
        raise RuntimeError(failures or "incomplete 24-fit matrix")
    decision = json.loads((OUT / "DECISION.json").read_text())
    rows = util.read_csv(OUT / "summary_per_task_seed.csv")
    for cell, mean in decision["mean_inner_mape_percent"].items():
        actual = float(np.mean([float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == cell]))
        if abs(actual - mean) > 1e-9:
            raise RuntimeError("aggregate differs")
    table = "\n".join(f"| {cell} | {value:.6f} |" for cell, value in decision["mean_inner_mape_percent"].items())
    contrasts = "\n".join(f"| {c['candidate']} vs {c['control']} | {c['mean_gain_pp']:+.6f} | {c['positive_pairs']}/12 | {c['passes']} |"
                          for c in decision["comparisons"])
    report = f"""# N18 — Causal State-Transition Token Attribution

## Design and completeness

Twenty-four new fits and twelve exact reused N14 H0 controls cover four unseen
source-internal domain tasks with seeds 42/2024/3407. All cells keep the same
807,652 parameters, initial tensors, raw curves, absolute SOH channel, history
Transformer, direct anchored head, optimizer, sample order, future loss and
selection metric. Only two previously zero physical input slots change.

S1 activates them using source-standardized SOH squared/cubed. S2 activates
them using signed backward per-cycle SOH rates over fixed 5- and 20-cycle
lags. Thus S1 controls nonlinear state feature expansion at equal active slot
count. Neither model gets extra observations or metadata. Feature values at
cycle k use only cycles up to k. The synthetic causality check and all artifact
gates pass. No weights or dense predictions remain.

The unchanged N16 fitting function is explicitly reused, with its source hash
recorded as a dependency. Its console prefix remains N16; run manifests, lock
hashes and cell names explicitly identify this N18 protocol.

## Results

The following numbers are unseen source-internal development MAPE; they are
not the formal outer LODO scores or ordinary seen-source validation scores.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
{table}

| Contrast | Gain (pp) | Positive pairs | Locked gate passes |
|---|---:|---:|---|
{contrasts}

## Decision, advantage and risk

**{decision['status']}**. S2 must beat both H0 and S1 under all prespecified
mean, task, seed, pair and worst-task gates. A failed screen stops lag/scale
tuning and does not trigger an outer sweep.

Advantage: same input information and parameter count, causal within-prefix
features and an active nonlinear-state control. Risk: measurement noise can
be amplified in rates, source rate distributions can differ, and four inner
tasks provide limited coverage. Even a positive input screen would not alone
justify a final innovative network; a learned transition module and further
attribution would still be required. Confidence in the recorded audit is high.
"""
    (ROOT / "reports" / "N18_STATE_TRANSITION_TOKEN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "fits": len(checks), "decision": decision["status"],
                      "means": decision["mean_inner_mape_percent"]}))


if __name__ == "__main__":
    main()
