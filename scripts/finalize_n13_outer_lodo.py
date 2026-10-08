"""Seal the completed N13 outer result without training or test re-evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n13_outer_lodo"
LOCK_PATH = ROOT / "configs" / "N13_OUTER_LODO_LOCK.json"


def main() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    lock_hash = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
    completion = json.loads((OUT / "N13_OUTER_COMPLETION.json").read_text())
    comparison = json.loads((OUT / "SATF_VS_H0_COMPARISON.json").read_text())
    failures = []
    checked = []
    for fold in lock["folds"]:
        for seed in lock["seeds"]:
            core_hashes = []
            for cell in lock["cells"]:
                run = OUT / cell / fold / f"seed{seed}"
                manifest = json.loads((run / "run_manifest.json").read_text())
                diagnostics = json.loads((run / "decoder_diagnostics.json").read_text())
                gates = {
                    "complete": manifest["status"] == "COMPLETE",
                    "lock_hash": manifest["lock_sha256"] == lock_hash,
                    "zero_start": manifest["zero_start_max_abs_diff"] <= 1e-7,
                    "parameter_count": manifest["parameter_count_total"] == lock["correction"]["total_parameters"][cell],
                    "selected_state_hash": manifest["selected_model_state_hash"] == diagnostics["selected_model_state_hash"],
                    "target_labels_unused_in_training": manifest["target_domain_labels_used_during_training"] is False,
                    "test_evaluation_recorded": manifest["outer_test_accessed"] is True,
                    "no_checkpoint_retained": manifest["checkpoint_artifact_retained"] is False,
                    "required_artifacts": all((run / name).is_file() for name in (
                        "training_history.csv", "validation_per_battery.csv", "validation_metrics.json",
                        "test_per_battery.csv", "test_metrics.json", "source_domain_risk.csv", "risk_profile.json")),
                }
                checked.append({"fold": fold, "seed": seed, "cell": cell, "gates": gates})
                failures.extend(f"{cell}/{fold}/{seed}: {name}" for name, passed in gates.items() if not passed)
                core_hashes.append(manifest["initial_core_hash"])
            if len(set(core_hashes)) != 1:
                failures.append(f"{fold}/{seed}: initial H0 core hash differs between cells")
    if completion["completed_fits"] != 60 or len(checked) != 60:
        failures.append("fit count is not 60")
    audit = {
        "status": "PASS" if not failures else "FAIL", "checked_fits": len(checked),
        "checks": checked, "failures": failures,
        "limit": "artifact consistency audit; target data are not evaluated again",
    }
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    if failures:
        raise RuntimeError(failures)
    gain = comparison["mean_gain_pp"]
    decision = {
        "status": "STOP_SATF_OUTER_NOT_PROMOTED",
        "mean_gain_pp": gain,
        "positive_datasets": comparison["positive_datasets"],
        "mean_gain_gate_passed": gain >= lock["promotion_gate"]["satf_mean_gain_pp_min"],
        "positive_dataset_gate_passed": comparison["positive_datasets"] >= lock["promotion_gate"]["satf_positive_dataset_count_min"],
        "reason": "Equal-dataset outer MAPE worsens despite a positive development screen; HUST deteriorates by 1.652477 pp.",
        "next_work": "Post-hoc failure and train/target feature support audit; no target-based correction tuning.",
        "final_architecture_established": False,
    }
    (OUT / "OUTER_DECISION.json").write_text(json.dumps(decision, indent=2) + "\n")
    table = "\n".join(f"| {name} | {value:+.6f} |" for name, value in comparison["dataset_gain_pp"].items())
    report = f"""# N13 — Outer LODO Confirmation

## Protocol and completeness

The protocol was committed before evaluation. Both cells use K=100, the exact
RAW+SOH GlobalConv/four-layer Transformer/masked-mean/direct anchored head,
AdamW, 40 epochs, patience 10 and seeds 42/2024/3407 in all ten lithium outer
LODO folds. SATF adds the locked 225-parameter trend correction; its last
layer starts at zero. Source-validation selects the checkpoint. Target test
rows are evaluated after selection and never enter training or selection.

All **60/60 fits** are complete. The artifact audit verifies all paired core
initial hashes, zero-start differences (all zero), lock hashes, selected-state
hashes and required validation/test artifacts. No checkpoint is retained.
The audit checks recorded artifacts; it does not constitute a separate test
evaluation or prove every runtime data access from a sandbox trace.

## Formal outer results

The unit of aggregation is a battery's seed-averaged MAPE, followed by an
equal-dataset average. Lower is better.

| Model | Outer MAPE (%) | Gain over H0 (pp) |
|---|---:|---:|
| H0 direct anchored | 2.763750 | — |
| SATF trend correction | 2.879594 | {gain:+.6f} |

The paired dataset bootstrap 95% interval for the gain is
[{comparison['bootstrap95_low']:+.6f}, {comparison['bootstrap95_high']:+.6f}] pp.
SATF improves 6/10 datasets, but the macro mean worsens. The number of
datasets is small; this interval is descriptive and is not proof of a
population-level benefit or harm.

| Held-out dataset | H0 − SATF MAPE (pp) |
|---|---:|
{table}

## Development-to-outer discrepancy

N13's development result was +0.056573 pp over H0, positive in all four fold
means and all three seed means. Those were **source-validation** results,
not held-out target-domain performance. The formal outer result is
−0.115844 pp; HUST alone loses 1.652477 pp. Source-validation improvement
therefore does not establish domain generalization of the correction.

## Decision, advantage and risk

**SATF fails the pre-registered outer mean-gain gate and is not promoted.**
Its useful evidence is a small, matched development gain and improvement on
six outer datasets. Its decisive risk is severe HUST harm and a development
selection criterion that did not predict target generalization. Confidence
in this recorded negative promotion decision is high; confidence in the
causal reason for the failure remains low until diagnostics are complete.

The next work is an explicitly post-hoc audit of per-battery errors, slope
support and source-validation/target disagreement. Existing target metrics
will not be used to fit or tune a corrective model. A final innovative
architecture and superiority over all six baselines have not been established.
"""
    (ROOT / "reports" / "N13_OUTER_LODO_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"artifact_audit": audit["status"], "completed_fits": len(checked), "decision": decision["status"], "mean_gain_pp": gain}))


if __name__ == "__main__":
    main()
