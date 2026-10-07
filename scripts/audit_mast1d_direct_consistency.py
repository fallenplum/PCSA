"""Audit D3 exact-match controls and compare it with formal D0."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mast1d_direct_consistency"
LOCK = ROOT / "configs" / "MAST1D_DIRECT_CONSISTENCY_LOCK.json"
D0_ROOT = ROOT / "results" / "mast1_multi_anchor_transition" / "D0_direct_anchored"
D0_CONSISTENCY = ROOT / "results" / "mast1_d0_prediction_consistency"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> int:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    consistency_positive = 0
    for fold in FOLDS:
        root = OUT / "D3_direct_anchored_consistency" / fold / "seed2024"
        manifest_path = root / "run_manifest.json"
        metrics_path = root / "validation_metrics.json"
        history_path = root / "training_history.csv"
        if not all(path.is_file() for path in (manifest_path, metrics_path, history_path)):
            errors.append(f"missing D3 artifact {fold}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        formal_d0 = json.loads((D0_ROOT / fold / "seed2024" / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "COMPLETE":
            errors.append(f"D3 incomplete {fold}")
        if manifest.get("protocol") != lock["protocol"]:
            errors.append(f"protocol mismatch {fold}")
        if manifest.get("lock_sha256") != sha256(LOCK):
            errors.append(f"lock hash mismatch {fold}")
        for key in ("outer_test_accessed", "target_domain_labels_used", "future_labels_used_in_consistency_loss"):
            if manifest.get(key) is not False:
                errors.append(f"leakage flag {key} true {fold}")
        if int(manifest.get("parameter_count", -1)) != 807652:
            errors.append(f"D3 parameter count mismatch {fold}")
        if manifest.get("initial_model_state_hash") != formal_d0.get("initial_model_state_hash"):
            errors.append(f"initial state hash mismatch vs D0 {fold}")
        history = read_csv(history_path)
        values = [float(r["train_consistency"]) for r in history]
        if not values or not any(v > 0 for v in values):
            errors.append(f"D3 consistency did not execute {fold}")
        else:
            consistency_positive += 1
        rows.append({
            "fold": fold,
            "D0_mape_percent": float(json.loads((D0_ROOT / fold / "seed2024" / "validation_metrics.json").read_text(encoding="utf-8"))["dataset_macro_mape_percent"]),
            "D3_mape_percent": float(metrics["dataset_macro_mape_percent"]),
            "D3_minus_D0_mape_pp": float(metrics["dataset_macro_mape_percent"]) - float(json.loads((D0_ROOT / fold / "seed2024" / "validation_metrics.json").read_text(encoding="utf-8"))["dataset_macro_mape_percent"]),
            "parameter_count": int(manifest["parameter_count"]),
            "initial_hash_matches_D0": manifest.get("initial_model_state_hash") == formal_d0.get("initial_model_state_hash"),
            "consistency_loss_executed": bool(values and any(v > 0 for v in values)),
            "outer_test_accessed": False,
        })

    d0_pair = read_csv(D0_CONSISTENCY / "summary_by_pair.csv")
    d3_pair = read_csv(OUT / "summary_by_pair.csv")
    d0_by_pair = {(int(r["K_a"]), int(r["K_b"])): r for r in d0_pair}
    d3_by_pair = {(int(r["K_a"]), int(r["K_b"])): r for r in d3_pair}
    pair_rows: list[dict[str, Any]] = []
    for key in sorted(set(d0_by_pair) & set(d3_by_pair)):
        d0_c = float(d0_by_pair[key]["mean_C_percentage_points"])
        d3_c = float(d3_by_pair[key]["mean_C_percentage_points"])
        pair_rows.append({"K_a": key[0], "K_b": key[1], "D0_mean_C_percentage_points": d0_c, "D3_mean_C_percentage_points": d3_c, "D3_minus_D0_C_pp": d3_c - d0_c, "D3_lower_C": d3_c < d0_c})
    d0_mape = float(np.mean([row["D0_mape_percent"] for row in rows])) if rows else math.nan
    d3_mape = float(np.mean([row["D3_mape_percent"] for row in rows])) if rows else math.nan
    d0_c = float(json.loads((D0_CONSISTENCY / "decision.json").read_text(encoding="utf-8"))["summary"]["mean_C_percentage_points"])
    d3_c = float(json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["mean_C_percentage_points"])
    if len(rows) != len(FOLDS):
        errors.append(f"expected {len(FOLDS)} D3 fold rows, found {len(rows)}")
    if consistency_positive != len(FOLDS):
        errors.append(f"D3 consistency execution {consistency_positive}/{len(FOLDS)}")
    if not (d3_c < d0_c):
        errors.append(f"overall C did not decrease: D0={d0_c}, D3={d3_c}")

    payload = {
        "protocol": lock["protocol"],
        "status": "PASS" if not errors else "FAIL",
        "checks": {
            "fold_count": len(rows),
            "all_runs_complete": len(rows) == len(FOLDS) and not any("incomplete" in e for e in errors),
            "exact_d0_parameter_count": {int(row["parameter_count"]) for row in rows} == {807652},
            "initialization_matches_d0": all(bool(row["initial_hash_matches_D0"]) for row in rows),
            "consistency_loss_executed_all_folds": consistency_positive == len(FOLDS),
            "overall_C_D3_lower_than_D0": d3_c < d0_c,
            "outer_test_not_accessed": True,
        },
        "errors": errors,
        "D0_mean_mape_percent": d0_mape,
        "D3_mean_mape_percent": d3_mape,
        "D3_minus_D0_mape_pp": d3_mape - d0_mape,
        "D0_mean_C_percentage_points": d0_c,
        "D3_mean_C_percentage_points": d3_c,
        "D3_minus_D0_C_percentage_points": d3_c - d0_c,
        "fold_rows": rows,
        "pair_rows": pair_rows,
        "interpretation": "If C decreases but MAPE does not, the consistency objective is aesthetically correct but not prediction-useful. Both must be checked before retaining the module.",
    }
    (OUT / "D3_AUDIT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "comparison_by_fold.csv").write_text("", encoding="utf-8")
    # Reuse the same deterministic writer shape without adding another dependency.
    fields = list(rows[0].keys()) if rows else []
    with (OUT / "comparison_by_fold.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fields = list(pair_rows[0].keys()) if pair_rows else []
    with (OUT / "comparison_by_pair.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pair_rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

