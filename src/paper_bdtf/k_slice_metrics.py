from __future__ import annotations

from collections.abc import Iterable

import numpy as np


PRIMARY_CONTEXT = 100
AUXILIARY_CONTEXTS = (10, 25, 50)
REPORT_CONTEXTS = (*AUXILIARY_CONTEXTS, PRIMARY_CONTEXT)


def cached_prediction_k_rows(
    data: dict[str, np.ndarray],
    predictions: np.ndarray,
    contexts: Iterable[int] = REPORT_CONTEXTS,
    corrections: np.ndarray | None = None,
) -> list[dict[str, object]]:
    """Reconstruct per-battery MAPE at fixed prefix lengths from sealed exports.

    Prediction rows are ordered battery-major and K-minor, exactly as generated
    by the locked paper evaluator.  Corrections, when supplied, are the saved
    Final-model anchor corrections with shape [battery, 100, anchors].
    """

    selected_contexts = tuple(int(value) for value in contexts)
    if not selected_contexts or any(value < 1 or value > 100 for value in selected_contexts):
        raise ValueError(f"Contexts must be in [1, 100], found {selected_contexts}")
    if len(set(selected_contexts)) != len(selected_contexts):
        raise ValueError(f"Contexts must be unique, found {selected_contexts}")

    split = np.asarray(data["split"]).astype(str)
    indices = np.flatnonzero(split == "test")
    expected_rows = len(indices) * 100
    if predictions.ndim != 2 or predictions.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} battery-major/K-minor prediction rows, "
            f"found {predictions.shape}"
        )
    if corrections is not None and corrections.shape[:2] != (len(indices), 100):
        raise ValueError(
            f"Expected corrections ({len(indices)}, 100, anchors), found {corrections.shape}"
        )

    rows: list[dict[str, object]] = []
    for local_index, battery_index in enumerate(indices):
        valid = np.flatnonzero(np.asarray(data["trajectory_mask"][battery_index]).astype(bool))
        if not len(valid):
            raise ValueError(f"Battery {battery_index} has no valid trajectory")
        eol = int(valid[-1]) + 1
        target = np.asarray(data["soh_trajectory"][battery_index, :eol], dtype=np.float32)
        target_real = target * 0.2 + 0.8
        for context in selected_contexts:
            positions = np.flatnonzero((np.arange(eol) >= context) & (target_real > 0.01))
            if not len(positions):
                raise ValueError(f"Empty future target at battery={battery_index}, K={context}")
            prediction_row = local_index * 100 + context - 1
            prediction_real = (
                np.asarray(predictions[prediction_row, positions], dtype=np.float32) * 0.2
                + 0.8
            )
            if corrections is not None:
                anchors = np.asarray(corrections[local_index, context - 1], dtype=np.float32)
                correction = np.interp(
                    np.linspace(0, len(anchors) - 1, len(positions)),
                    np.arange(len(anchors)),
                    anchors,
                )
                prediction_real = prediction_real * (1.0 + correction)
            percentage = np.abs(prediction_real - target_real[positions]) / target_real[positions]
            rows.append(
                {
                    "battery_id": str(data["file_name"][battery_index]),
                    "context_cycles": context,
                    "valid_points": int(len(positions)),
                    "absolute_percentage_sum": float(percentage.sum()),
                    "mape_percent": float(100.0 * percentage.mean()),
                }
            )
    return rows
