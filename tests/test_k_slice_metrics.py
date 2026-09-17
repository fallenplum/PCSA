from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_bdtf.k_slice_metrics import cached_prediction_k_rows


def test_k100_is_not_averaged_with_earlier_prefixes():
    data = {
        "split": np.asarray(["test"]),
        "file_name": np.asarray(["cell"]),
        "trajectory_mask": np.ones((1, 105), dtype=bool),
        "soh_trajectory": np.zeros((1, 105), dtype=np.float32),
    }
    predictions = np.ones((100, 105), dtype=np.float32)
    predictions[99] = 0.0
    rows = cached_prediction_k_rows(data, predictions, contexts=(10, 100))
    by_context = {int(row["context_cycles"]): float(row["mape_percent"]) for row in rows}
    assert np.isclose(by_context[10], 25.0)
    assert np.isclose(by_context[100], 0.0)


def test_final_correction_uses_selected_context_only():
    data = {
        "split": np.asarray(["test"]),
        "file_name": np.asarray(["cell"]),
        "trajectory_mask": np.ones((1, 105), dtype=bool),
        "soh_trajectory": np.zeros((1, 105), dtype=np.float32),
    }
    predictions = np.zeros((100, 105), dtype=np.float32)
    corrections = np.zeros((1, 100, 2), dtype=np.float32)
    corrections[0, 99] = 0.1
    row = cached_prediction_k_rows(
        data, predictions, contexts=(100,), corrections=corrections
    )[0]
    assert np.isclose(float(row["mape_percent"]), 10.0)
