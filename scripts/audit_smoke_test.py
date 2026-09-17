from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, read_json, write_json


def main() -> int:
    cells = {}
    for model in ("DLinear", "A0-PM"):
        root = ROOT / "outputs/smoke/CALCE" / model / "seed2024"
        done = read_json(root / "DONE.json")
        lock = read_json(root / "VALIDATION_LOCK.json")
        per_cell = root / ("test_predictions/per_cell.csv" if model == "DLinear" else "test_predictions/test_per_cell.csv")
        with per_cell.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        resume = subprocess.run([
            sys.executable, "scripts/run_paper_cell.py", "--stage", "smoke", "--dataset", "CALCE",
            "--model", model, "--seed", "2024", "--epochs", "1",
        ], cwd=ROOT, capture_output=True, text=True, check=False)
        metric_key = "mape_percent" if model == "DLinear" else "fixed_ensemble_mape_percent"
        cells[model] = {
            "done": done.get("status") == "complete",
            "formal_table_eligible": done.get("formal_table_eligible"),
            "validation_test_accessed": lock.get("test_accessed"),
            "test_open_marker": (root / "TEST_OPENED.json").is_file(),
            "per_cell_rows": len(rows),
            "all_metrics_finite": all(np.isfinite(float(row[metric_key])) for row in rows),
            "resume_skip_verified": resume.returncode == 0 and "SKIP complete" in resume.stdout,
        }
    fold = np.load(ROOT / "cache/fold_corpora/CALCE.npz", allow_pickle=False)
    test = fold["split"].astype(str) == "test"
    target_mask_ok = bool(np.all(fold["trajectory_mask"][test, :100] == 0) and np.all(fold["trajectory_mask"][test, 100:].any(axis=1)))
    fold.close()
    checks = {
        "real_outer_dataset": "CALCE",
        "seed": 2024,
        "epochs": 1,
        "target_mask_k100_valid": target_mask_ok,
        "cells": cells,
        "smoke_excluded_from_paper_statistics": all(value["formal_table_eligible"] is False for value in cells.values()),
    }
    flat = [target_mask_ok]
    for value in cells.values():
        flat.extend([value["done"], value["validation_test_accessed"] is False, value["test_open_marker"], value["per_cell_rows"] == 5, value["all_metrics_finite"], value["resume_skip_verified"]])
    payload = {"status": "PASS" if all(flat) else "FAIL", **checks}
    write_json(ROOT / "audit/SMOKE_TEST_AUDIT.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
