"""Replay locked MAST-1 D0 and audit cross-anchor prediction consistency."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import run_mast1_multi_anchor_transition as mast1
from mast1_prediction_consistency import aggregate_consistency, collect_prediction_rows, consistency_rows


LOCK = ROOT / "configs" / "MAST1_D0_PREDICTION_CONSISTENCY_LOCK.json"
FORMAL_ROOT = ROOT / "results" / "mast1_multi_anchor_transition" / "D0_direct_anchored"
OUT = ROOT / "results" / "mast1_d0_prediction_consistency"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    all_prediction_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # train_cell retains no checkpoints.  The temporary run root is removed
    # after the selected-state callback, so this audit does not consume disk.
    with tempfile.TemporaryDirectory(prefix="mast1_d0_replay_", dir=str(ROOT / "results")) as temp_dir:
        replay_root = Path(temp_dir)
        for fold in FOLDS:
            formal_dir = FORMAL_ROOT / fold / "seed2024"
            formal_manifest = json.loads((formal_dir / "run_manifest.json").read_text(encoding="utf-8"))
            captured: list[dict[str, Any]] = []

            def callback(**kwargs: Any) -> None:
                captured.extend(collect_prediction_rows(
                    mast1=mast1,
                    fold=kwargs["fold"],
                    cell=kwargs["cell"],
                    seed=kwargs["seed"],
                    model=kwargs["model"],
                    val_loader=kwargs["val_loader"],
                    device=kwargs["device"],
                    selected_model_state_hash=kwargs["selected_model_state_hash"],
                    horizon=mast1.HORIZON,
                ))

            result = mast1.train_cell(
                fold=fold,
                cell="D0_direct_anchored",
                seed=2024,
                device=device,
                output_root=replay_root,
                post_select_callback=callback,
            )
            replay_hash = str(result["selected_model_state_hash"])
            formal_hash = str(formal_manifest["selected_model_state_hash"])
            if replay_hash != formal_hash:
                errors.append(f"selected state hash mismatch {fold}: {replay_hash} != {formal_hash}")
            metric_delta = abs(float(result["dataset_macro_mape_percent"]) - float(formal_manifest["best_validation_dataset_macro_mape_percent"]))
            if metric_delta > 1e-6:
                errors.append(f"replay selected metric mismatch {fold}: delta={metric_delta}")
            replay_rows.append({
                "fold": fold,
                "formal_selected_model_state_hash": formal_hash,
                "replay_selected_model_state_hash": replay_hash,
                "hash_match": replay_hash == formal_hash,
                "formal_selected_mape_percent": float(formal_manifest["best_validation_dataset_macro_mape_percent"]),
                "replay_selected_mape_percent": float(result["dataset_macro_mape_percent"]),
                "metric_abs_delta": metric_delta,
                "parameter_count": int(result["parameter_count"]),
                "outer_test_accessed": False,
            })
            all_prediction_rows.extend(captured)

    c_rows = consistency_rows(all_prediction_rows)
    summary_by_pair_target, summary_by_pair = aggregate_consistency(c_rows)
    write_csv(OUT / "prediction_rows.csv", all_prediction_rows)
    write_csv(OUT / "consistency_rows.csv", c_rows)
    write_csv(OUT / "summary_by_pair_target.csv", summary_by_pair_target)
    write_csv(OUT / "summary_by_pair.csv", summary_by_pair)
    write_csv(OUT / "replay_gate.csv", replay_rows)
    finite = all(np.isfinite(float(row["C_percentage_points"])) for row in c_rows)
    expected_keys = {(ka, kb, t) for ka, kb in lock["cutoff_pairs"] for t in lock["target_cycles"]}
    observed_keys = {(int(row["K_a"]), int(row["K_b"]), int(row["target_cycle"])) for row in c_rows}
    if expected_keys - observed_keys:
        errors.append(f"missing pair-target coverage: {sorted(expected_keys - observed_keys)}")
    if not c_rows:
        errors.append("no consistency rows")
    if not finite:
        errors.append("non-finite consistency value")
    provenance = {
        "protocol": lock["protocol"],
        "status": "COMPLETE" if not errors else "FAILED",
        "lock_sha256": sha256(LOCK),
        "parent_formal_root": str(FORMAL_ROOT.relative_to(ROOT)).replace("\\", "/"),
        "folds": list(FOLDS),
        "cutoffs": lock["cutoffs"],
        "cutoff_pairs": lock["cutoff_pairs"],
        "target_cycles": lock["target_cycles"],
        "source_validation_only": True,
        "training_performed": False,
        "replay_training_performed": True,
        "decoded_real_soh": True,
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "prediction_row_count": len(all_prediction_rows),
        "consistency_row_count": len(c_rows),
        "replay_rows": replay_rows,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    decision = {
        "status": "PASS" if not errors else "FAIL",
        "interpretation": "Correlation is descriptive. A positive C-error association supports consistency as a predictive baseline deficiency; absence of association does not support adding a consistency module.",
        "checks": {
            "all_replay_hashes_match": all(bool(row["hash_match"]) for row in replay_rows) and len(replay_rows) == len(FOLDS),
            "all_replay_metrics_match": all(float(row["metric_abs_delta"]) <= 1e-6 for row in replay_rows),
            "pair_target_coverage": not bool(expected_keys - observed_keys),
            "finite_consistency_values": finite,
            "outer_test_not_accessed": True,
        },
        "errors": errors,
        "summary": {"mean_C_percentage_points": float(np.mean([float(r["C_percentage_points"]) for r in c_rows])) if c_rows else None, "mean_forecast_mape_percent": float(np.mean([float(r["mean_forecast_mape_percent"]) for r in c_rows])) if c_rows else None},
    }
    (OUT / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

