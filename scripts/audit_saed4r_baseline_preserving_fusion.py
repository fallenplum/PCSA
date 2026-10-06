"""Fail-closed audit for the SAED4R baseline-preserving fusion matrix."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_saed4r_baseline_preserving_fusion as runner


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    checks: dict[str, object] = {}
    failures: list[str] = []
    structural_path = runner.OUT / "SAED4R_STRUCTURAL_AUDIT.json"
    structural = json.loads(structural_path.read_text(encoding="utf-8")) if structural_path.is_file() else {}
    checks["structural_probe_pass"] = structural.get("status") == "PASS"
    if not checks["structural_probe_pass"]:
        failures.append("structural probe is missing or failed")
    expected_trained = len(runner.NEW_CELLS) * len(runner.FOLDS) * len(runner.SEEDS)
    manifests = []
    for cell in runner.NEW_CELLS:
        for fold in runner.FOLDS:
            for seed in runner.SEEDS:
                root = runner.OUT / cell / fold / f"seed{seed}"
                manifest_path = root / "run_manifest.json"
                metric_path = root / "validation_metrics.json"
                diag_path = root / "decoder_diagnostics.json"
                if not (manifest_path.is_file() and metric_path.is_file() and diag_path.is_file()):
                    failures.append(f"missing artifact: {cell}/{fold}/seed{seed}")
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))
                manifests.append(manifest)
                if manifest.get("status") != "COMPLETE":
                    failures.append(f"incomplete manifest: {cell}/{fold}/seed{seed}")
                if manifest.get("protocol") != runner.PROTOCOL:
                    failures.append(f"protocol mismatch: {cell}/{fold}/seed{seed}")
                if manifest.get("outer_test_accessed") is not False:
                    failures.append(f"outer test access: {cell}/{fold}/seed{seed}")
                if manifest.get("target_domain_labels_used") is not False:
                    failures.append(f"target labels used: {cell}/{fold}/seed{seed}")
                if int(manifest.get("active_parameter_count", -1)) != runner.ACTIVE_PARAMETER_COUNT:
                    failures.append(f"parameter count mismatch: {cell}/{fold}/seed{seed}")
                if float(manifest.get("initial_behavior_audit", {}).get("initial_output_max_abs_diff_vs_h0", 1.0)) != 0.0:
                    failures.append(f"nonzero initial H0 difference: {cell}/{fold}/seed{seed}")
                required = ["gate_mean_by_future_horizon", "gate_std_by_future_horizon", "gate_horizon_pearson_corr", "correction_mean_abs_by_future_horizon", "gated_correction_mean_abs_by_future_horizon"]
                if any(name not in diagnostics for name in required):
                    failures.append(f"gate diagnostics missing: {cell}/{fold}/seed{seed}")
                for offset in ("50", "100", "200"):
                    if offset not in diagnostics.get("gate_mean_by_future_horizon", {}):
                        failures.append(f"gate horizon {offset} missing: {cell}/{fold}/seed{seed}")
                gate_values = diagnostics.get("gate_mean_by_future_horizon", {})
                if cell in {"B1", "B2"} and any(abs(float(gate_values.get(offset, 1.0)) - 1.0) > 1e-12 for offset in ("50", "100", "200")):
                    failures.append(f"B1/B2 gate not locked one: {cell}/{fold}/seed{seed}")
                if cell == "B3" and diagnostics.get("gate_enabled") is not True:
                    failures.append(f"B3 gate disabled: {fold}/seed{seed}")
                if manifest.get("checkpoint_retained") is not False or manifest.get("validation_predictions_retained") is not False:
                    failures.append(f"retained artifact flag: {cell}/{fold}/seed{seed}")
    checks["trained_manifest_count"] = len(manifests)
    checks["expected_trained_manifest_count"] = expected_trained
    checks["all_trained_manifests_complete"] = len(manifests) == expected_trained
    b0_rows = [runner.load_b0_row(fold, seed) for seed in runner.SEEDS for fold in runner.FOLDS]
    checks["b0_reuse_count"] = len(b0_rows)
    checks["expected_b0_reuse_count"] = len(runner.FOLDS) * len(runner.SEEDS)
    checks["b0_all_outer_test_false"] = all(row.get("outer_test_accessed") is False for row in b0_rows)
    if not checks["b0_all_outer_test_false"]:
        failures.append("B0 reuse includes outer test")
    completion_path = runner.OUT / "SAED4R_COMPLETION.json"
    decision_path = runner.OUT / "SAED4R_DECISION.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8")) if completion_path.is_file() else {}
    decision = json.loads(decision_path.read_text(encoding="utf-8")) if decision_path.is_file() else {}
    checks["completion_status"] = completion.get("status")
    checks["decision_status"] = decision.get("status")
    checks["summary_complete"] = completion.get("status") == "COMPLETE" and decision.get("status") == "COMPLETE"
    if not checks["summary_complete"]:
        failures.append("completion or decision summary is not COMPLETE")
    checks["no_checkpoint_or_prediction_arrays"] = not any(path.suffix.lower() in {".pt", ".pth", ".ckpt", ".npz", ".npy"} for path in runner.OUT.rglob("*"))
    if not checks["no_checkpoint_or_prediction_arrays"]:
        failures.append("checkpoint or prediction array retained")
    checks["status"] = "PASS" if not failures else "FAIL"
    checks["failures"] = failures
    write_json(runner.OUT / "SAED4R_AUDIT.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if checks["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
