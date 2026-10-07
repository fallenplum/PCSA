"""Train D3: exact MAST-1 D0 direct head with only consistency loss added."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import run_mast1_multi_anchor_transition as mast1
from mast1_prediction_consistency import aggregate_consistency, collect_prediction_rows, consistency_rows

LOCK = ROOT / "configs" / "MAST1D_DIRECT_CONSISTENCY_LOCK.json"
OUT = ROOT / "results" / "mast1d_direct_consistency"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for fold in FOLDS:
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
            cell="D3_direct_anchored_consistency",
            seed=2024,
            device=device,
            output_root=OUT,
            post_select_callback=callback,
            lock_path=LOCK,
            protocol="MAST1D_DIRECT_ANCHORED_CONSISTENCY",
        )
        all_rows.append(result)
        prediction_rows.extend(captured)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    c_rows = consistency_rows(prediction_rows)
    summary_by_pair_target, summary_by_pair = aggregate_consistency(c_rows)
    write_csv(OUT / "summary_per_fold.csv", all_rows)
    write_csv(OUT / "prediction_rows.csv", prediction_rows)
    write_csv(OUT / "consistency_rows.csv", c_rows)
    write_csv(OUT / "summary_by_pair_target.csv", summary_by_pair_target)
    write_csv(OUT / "summary_by_pair.csv", summary_by_pair)
    mean_mape = float(np.mean([float(row["dataset_macro_mape_percent"]) for row in all_rows]))
    summary = {
        "protocol": "MAST1D_DIRECT_ANCHORED_CONSISTENCY",
        "status": "COMPLETE" if len(all_rows) == len(FOLDS) else "INCOMPLETE",
        "seed": 2024,
        "folds": list(FOLDS),
        "cell": "D3_direct_anchored_consistency",
        "mean_dataset_macro_mape_percent": mean_mape,
        "mean_C_percentage_points": float(np.mean([float(r["C_percentage_points"]) for r in c_rows])) if c_rows else None,
        "parameter_counts": sorted({int(row["parameter_count"]) for row in all_rows}),
        "outer_test_accessed": False,
        "source_validation_only": True,
        "target_domain_labels_used": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "D3_COMPLETION.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())

