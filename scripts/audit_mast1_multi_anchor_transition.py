"""Audit MAST-1 completion, matching, consistency execution, and leakage."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mast1_multi_anchor_transition"
LOCK = ROOT / "configs" / "MAST1_MULTI_ANCHOR_TRANSITION_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("D0_direct_anchored", "D1_anchored_basis", "D2_anchored_basis_consistency")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    rows: list[dict] = []
    consistency_positive = 0
    for cell in CELLS:
        for fold in FOLDS:
            root = OUT / cell / fold / "seed2024"
            manifest_path = root / "run_manifest.json"
            metrics_path = root / "validation_metrics.json"
            history_path = root / "training_history.csv"
            if not manifest_path.is_file() or not metrics_path.is_file() or not history_path.is_file():
                errors.append(f"missing artifact {cell}/{fold}")
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "COMPLETE":
                errors.append(f"incomplete manifest {cell}/{fold}")
            if manifest.get("lock_sha256") != sha256(LOCK):
                errors.append(f"lock hash mismatch {cell}/{fold}")
            for key in ("outer_test_accessed", "target_domain_labels_used", "future_labels_used_in_consistency_loss"):
                if manifest.get(key) is not False:
                    errors.append(f"leakage flag {key}=true for {cell}/{fold}")
            if manifest.get("checkpoint_artifact_retained") is not False:
                errors.append(f"checkpoint retention contract failed {cell}/{fold}")
            cutoff_metrics = metrics.get("cutoff_metrics", {})
            if set(cutoff_metrics) != {"25", "50", "75", "100"}:
                errors.append(f"cutoff metric coverage failed {cell}/{fold}")
            with history_path.open(newline="", encoding="utf-8-sig") as f:
                history = list(csv.DictReader(f))
            if cell == "D2_anchored_basis_consistency":
                values = [float(r["train_consistency"]) for r in history]
                if not values or not any(v > 0 for v in values):
                    errors.append(f"D2 consistency loss did not execute {fold}")
                else:
                    consistency_positive += 1
            rows.append({"cell": cell, "fold": fold, "parameter_count": int(manifest["parameter_count"]), "trainable_parameter_count": int(manifest["trainable_parameter_count"]), "dataset_macro_mape_percent": float(metrics["dataset_macro_mape_percent"]), "outer_test_accessed": manifest["outer_test_accessed"]})

    if len(rows) != 12:
        errors.append(f"expected 12 complete rows, found {len(rows)}")
    d0_counts = {r["parameter_count"] for r in rows if r["cell"] == "D0_direct_anchored"}
    basis_counts = {r["parameter_count"] for r in rows if r["cell"] != "D0_direct_anchored"}
    if d0_counts != {807652}:
        errors.append(f"unexpected D0 parameter counts {sorted(d0_counts)}")
    if basis_counts != {807960}:
        errors.append(f"unexpected basis parameter counts {sorted(basis_counts)}")
    if consistency_positive != 4:
        errors.append(f"D2 consistency execution only passed {consistency_positive}/4 folds")

    payload = {
        "protocol": lock["protocol"],
        "status": "PASS" if not errors else "FAIL",
        "checks": {
            "row_count": len(rows),
            "all_runs_complete": len(rows) == 12 and not any("incomplete" in e for e in errors),
            "all_cutoffs_present": not any("cutoff metric coverage" in e for e in errors),
            "d2_consistency_executed_all_folds": consistency_positive == 4,
            "d0_parameter_count": sorted(d0_counts),
            "basis_parameter_count": sorted(basis_counts),
            "max_parameter_delta": max((abs(r["parameter_count"] - 807652) for r in rows), default=None),
            "outer_test_not_accessed": not any(bool(r["outer_test_accessed"]) for r in rows),
        },
        "errors": errors,
    }
    (OUT / "MAST1_AUDIT.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
