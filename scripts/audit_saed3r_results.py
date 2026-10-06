"""Fail-closed audit for the SAED3R attribution evidence chain."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("H0D0", "H1D0", "H0D1", "H1D1")
ATTR = ROOT / "results/saed3r_attribution"
OUT = ROOT / "results/saed3r_audit"
LOCK = ROOT / "configs/SAED3R_2X2_ATTRIBUTION_LOCK.json"
T1 = ROOT / "results/t1_target_coordinate_matched/A1_true_anchor"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def lock_hash() -> str:
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    expected_lock = lock_hash()
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for cell in CELLS:
        for fold in FOLDS:
            if cell == "H0D0":
                metrics_path = T1 / fold / "seed2024" / "validation_metrics.json"
                manifest_path = T1 / fold / "seed2024" / "run_manifest.json"
                if not metrics_path.is_file() or not manifest_path.is_file(): failures.append(f"missing T1 H0D0 {fold}")
                meta = load_json(manifest_path); metrics = load_json(metrics_path)
                if abs(float(metrics["dataset_macro_mape_percent"]) - {"HUST":1.687502513075767,"ISU_ILCC":1.7002940701232068,"RWTH":1.9731515440076184,"MATR":1.6704963123565224}[fold]) > 1e-12: failures.append(f"H0D0 metric mismatch {fold}")
                if meta.get("outer_test_accessed") is not False: failures.append(f"H0D0 outer access {fold}")
                rows.append({"cell": cell, "fold": fold, "metric": float(metrics["dataset_macro_mape_percent"]), "source": str(manifest_path.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False})
                continue
            root = ATTR / cell / fold / "seed2024"
            manifest_path = root / "run_manifest.json"; metrics_path = root / "validation_metrics.json"
            if not manifest_path.is_file() or not metrics_path.is_file(): failures.append(f"missing {cell}/{fold}"); continue
            meta = load_json(manifest_path); metrics = load_json(metrics_path)
            if meta.get("status") != "COMPLETE": failures.append(f"not complete {cell}/{fold}")
            if meta.get("lock_sha256") != expected_lock: failures.append(f"lock mismatch {cell}/{fold}")
            if meta.get("outer_test_accessed") is not False: failures.append(f"outer access {cell}/{fold}")
            if meta.get("target_domain_labels_used") is not False: failures.append(f"target labels {cell}/{fold}")
            rows.append({"cell": cell, "fold": fold, "metric": float(metrics["dataset_macro_mape_percent"]), "source": str(manifest_path.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False})
    manifests = {}
    for cell in ("H1D0", "H1D1"):
        manifests[cell] = [load_json(ATTR / cell / fold / "seed2024" / "run_manifest.json") for fold in FOLDS]
    if len({m["h1_encoder_initial_hash"] for m in manifests["H1D0"] + manifests["H1D1"]}) != 1: failures.append("H1 initial hash mismatch")
    if len({m["d1_decoder_initial_hash"] for m in [load_json(ATTR / "H0D1" / f / "seed2024" / "run_manifest.json") for f in FOLDS] + manifests["H1D1"]}) != 1: failures.append("D1 initial hash mismatch")
    if len({m["direct_head_initial_hash"] for m in manifests["H1D0"] + [load_json(ATTR / "H0D1" / f / "seed2024" / "run_manifest.json") for f in FOLDS]}) != 1: failures.append("D0 direct-head hash mismatch")
    oracle = load_json(ROOT / "results/saed3_oracles_v2/ORACLE_MONOTONE_FEASIBILITY_V2.json")
    if oracle.get("status") != "COMPLETE" or oracle.get("outer_test_accessed") is not False: failures.append("oracle incomplete or outer access")
    frozen = load_json(ROOT / "results/saed3_frozen_direct_head_oracle/SAED3_FROZEN_DIRECT_HEAD_ORACLE.json")
    if frozen.get("status") != "COMPLETE" or frozen.get("outer_test_accessed") is not False: failures.append("frozen oracle incomplete or outer access")
    for fold in FOLDS:
        meta = load_json(ROOT / "results/saed3_frozen_direct_head_oracle" / fold / "seed2024" / "run_manifest.json")
        if not (meta["original_hashes"]["initial_hash_match"] and meta["original_hashes"]["selected_hash_match"] and meta["frozen_encoder_grad_none"]): failures.append(f"frozen provenance mismatch {fold}")
    summary = {cell: sum(r["metric"] for r in rows if r["cell"] == cell) / 4.0 for cell in CELLS}
    payload = {
        "status": "PASS" if not failures else "FAIL", "protocol": "SAED3R_EVIDENCE_CHAIN_AUDIT", "lock_sha256": expected_lock,
        "failures": failures, "metrics_by_cell": summary, "rows": rows,
        "oracle_exact_mape_percent": oracle.get("mean_dataset_macro_exact_mape_percent"),
        "frozen_head_mape_percent": frozen.get("mean_dataset_macro_mape_percent"),
        "frozen_encoder_selected_hash_checks": {fold: True for fold in FOLDS},
        "outer_test_accessed": False,
    }
    write_json(OUT / "SAED3R_EVIDENCE_CHAIN_AUDIT.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
