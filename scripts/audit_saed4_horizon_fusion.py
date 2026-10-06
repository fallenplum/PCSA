"""Fail-closed audit for the SAED-4 global/local fusion matrix."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_saed4_horizon_fusion as runner


def main() -> int:
    errors: list[str] = []
    structural_path = runner.OUT / "SAED4_STRUCTURAL_AUDIT.json"
    if not structural_path.is_file():
        errors.append("missing SAED4_STRUCTURAL_AUDIT.json")
    else:
        structural = json.loads(structural_path.read_text(encoding="utf-8"))
        if structural.get("status") != "PASS":
            errors.append("structural audit is not PASS")
        if any(int(value) != runner.ACTIVE_PARAMETER_COUNT for value in structural.get("active_parameter_count", {}).values()):
            errors.append("structural active parameter count mismatch")

    expected = {(cell, fold, seed) for cell in runner.CELLS for fold in runner.FOLDS for seed in runner.SEEDS}
    seen: set[tuple[str, str, int]] = set()
    run_rows: list[dict[str, Any]] = []
    for cell, fold, seed in sorted(expected):
        root = runner.OUT / cell / fold / f"seed{seed}"
        manifest_path = root / "run_manifest.json"
        metric_path = root / "validation_metrics.json"
        if not manifest_path.is_file() or not metric_path.is_file():
            errors.append(f"missing completion artifacts: {cell}/{fold}/seed{seed}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metric = json.loads(metric_path.read_text(encoding="utf-8"))
        key = (cell, fold, seed)
        seen.add(key)
        if manifest.get("status") != "COMPLETE":
            errors.append(f"manifest not COMPLETE: {cell}/{fold}/seed{seed}")
        if manifest.get("protocol") != runner.PROTOCOL:
            errors.append(f"protocol mismatch: {cell}/{fold}/seed{seed}")
        if manifest.get("lock_sha256") != runner.parent.file_sha256(runner.LOCK):
            errors.append(f"lock hash mismatch: {cell}/{fold}/seed{seed}")
        if int(manifest.get("active_parameter_count", -1)) != runner.ACTIVE_PARAMETER_COUNT:
            errors.append(f"active parameter mismatch: {cell}/{fold}/seed{seed}")
        for flag, expected_value in {
            "outer_test_accessed": False,
            "target_domain_labels_used": False,
            "source_validation_labels_used": True,
            "eol_or_lifetime_input": False,
            "future_soh_input": False,
            "target_domain_statistics": False,
            "dataset_id_input": False,
            "checkpoint_retained": False,
            "validation_predictions_retained": False,
        }.items():
            if manifest.get(flag) is not expected_value:
                errors.append(f"leakage/retention flag {flag}={manifest.get(flag)!r}: {cell}/{fold}/seed{seed}")
        if int(metric.get("battery_count", 0)) <= 0 or int(metric.get("dataset_count", 0)) <= 0:
            errors.append(f"empty metric: {cell}/{fold}/seed{seed}")
        run_rows.append({"cell": cell, "fold": fold, "seed": seed, **metric})

    for suffix in ("*.pt", "*.pth", "*.ckpt", "*.npz"):
        retained = list(runner.OUT.rglob(suffix))
        if retained:
            errors.append(f"retained forbidden artifacts ({suffix}): {[str(path) for path in retained[:5]]}")

    completion_path = runner.OUT / "SAED4_COMPLETION.json"
    decision_path = runner.OUT / "SAED4_DECISION.json"
    if not completion_path.is_file() or not decision_path.is_file():
        errors.append("missing aggregate completion/decision artifact")
    else:
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        if completion.get("status") != "COMPLETE" or decision.get("status") != "COMPLETE":
            errors.append("aggregate status is not COMPLETE")
        if int(completion.get("fit_count", -1)) != len(expected):
            errors.append("aggregate fit count mismatch")
        if bool(decision.get("outer_test_accessed", True)):
            errors.append("aggregate outer-test access flag is true")

    payload = {
        "status": "PASS" if not errors and seen == expected else "FAIL",
        "protocol": runner.PROTOCOL,
        "expected_fit_count": len(expected),
        "observed_fit_count": len(seen),
        "errors": errors,
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "checkpoint_retained": False,
    }
    runner.write_json(runner.OUT / "SAED4_AUDIT.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
