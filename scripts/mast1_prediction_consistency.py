"""Shared source-validation prediction consistency diagnostics for MAST-1/D3."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch


TARGET_CYCLES = (200, 300, 500, 1000, 2000)
PAIRS = ((25, 50), (25, 75), (25, 100), (50, 75), (50, 100), (75, 100))
CUTOFFS = (25, 50, 75, 100)


def collect_prediction_rows(
    mast1: Any,
    fold: str,
    cell: str,
    seed: int,
    model: torch.nn.Module,
    val_loader: Any,
    device: torch.device,
    selected_model_state_hash: str,
    horizon: int,
) -> list[dict[str, Any]]:
    """Collect decoded real-SOH predictions and MAPE on source validation only."""
    model.eval()
    rows: list[dict[str, Any]] = []
    query_positions = model.query_positions.float()
    with torch.no_grad():
        for raw in val_loader:
            batch = mast1.batch_to_device(raw, device)
            delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"], batch["cutoff"])
            pred_queries = delta + batch["anchor_soh"].to(delta.dtype).unsqueeze(-1)
            full_encoded = mast1.n1a.interpolate_queries(pred_queries.float(), query_positions, horizon)
            pred_real = (full_encoded * 0.2 + 0.8).cpu().numpy()
            target_real = (batch["target"].float() * 0.2 + 0.8).cpu().numpy()
            target_mask = batch["target_mask"].bool().cpu().numpy()
            anchor_real = (batch["anchor_soh"].float() * 0.2 + 0.8).cpu().numpy()
            cutoffs = batch["cutoff"].cpu().tolist()
            batteries = [str(x) for x in batch["battery_id"]]
            datasets = [str(x) for x in batch["dataset"]]
            for i, cutoff in enumerate(cutoffs):
                for target_cycle in TARGET_CYCLES:
                    if target_cycle >= pred_real.shape[1] or not target_mask[i, target_cycle]:
                        continue
                    target = float(target_real[i, target_cycle])
                    prediction = float(pred_real[i, target_cycle])
                    abs_error = abs(prediction - target)
                    rows.append({
                        "fold": fold,
                        "cell": cell,
                        "seed": int(seed),
                        "battery_id": batteries[i],
                        "dataset": datasets[i],
                        "cutoff": int(cutoff),
                        "target_cycle": int(target_cycle),
                        "anchor_real_soh": float(anchor_real[i]),
                        "prediction_real_soh": prediction,
                        "target_real_soh": target,
                        "forecast_abs_error_soh": abs_error,
                        "forecast_mape_percent": abs_error / max(abs(target), 0.01) * 100.0,
                        "selected_model_state_hash": selected_model_state_hash,
                        "outer_test_accessed": False,
                    })
    return rows


def consistency_rows(prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int], dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in prediction_rows:
        key = (str(row["fold"]), str(row["battery_id"]), str(row["dataset"]), int(row["target_cycle"]))
        grouped[key][int(row["cutoff"])] = row
    output: list[dict[str, Any]] = []
    for (fold, battery, dataset, target_cycle), by_cutoff in sorted(grouped.items()):
        for ka, kb in PAIRS:
            if ka not in by_cutoff or kb not in by_cutoff:
                continue
            a, b = by_cutoff[ka], by_cutoff[kb]
            delta_a = float(a["prediction_real_soh"]) - float(a["anchor_real_soh"])
            delta_b = float(b["prediction_real_soh"]) - float(b["anchor_real_soh"])
            observed_increment = float(b["anchor_real_soh"]) - float(a["anchor_real_soh"])
            residual = delta_a - observed_increment - delta_b
            output.append({
                "fold": fold,
                "battery_id": battery,
                "dataset": dataset,
                "target_cycle": int(target_cycle),
                "K_a": int(ka),
                "K_b": int(kb),
                "C_soh": abs(residual),
                "C_percentage_points": abs(residual) * 100.0,
                "signed_residual_soh": residual,
                "error_a_mape_percent": float(a["forecast_mape_percent"]),
                "error_b_mape_percent": float(b["forecast_mape_percent"]),
                "mean_forecast_mape_percent": (float(a["forecast_mape_percent"]) + float(b["forecast_mape_percent"])) / 2.0,
                "outer_test_accessed": False,
            })
    return output


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def _corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx, ry = _rank(x), _rank(y)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return pearson, spearman


def aggregate_consistency(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_pair_target: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    by_pair: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (int(row["K_a"]), int(row["K_b"]), int(row["target_cycle"]))
        by_pair_target[key].append(row)
        by_pair[(key[0], key[1])].append(row)

    def summarize(key: tuple[int, int, int] | tuple[int, int], values: list[dict[str, Any]], target_cycle: int | None) -> dict[str, Any]:
        c = np.asarray([float(v["C_percentage_points"]) for v in values], dtype=np.float64)
        e = np.asarray([float(v["mean_forecast_mape_percent"]) for v in values], dtype=np.float64)
        pearson, spearman = _corr(c, e)
        ka, kb = int(key[0]), int(key[1])
        return {
            "K_a": ka,
            "K_b": kb,
            "target_cycle": target_cycle if target_cycle is not None else "ALL",
            "n": int(c.size),
            "mean_C_percentage_points": float(np.mean(c)) if c.size else float("nan"),
            "median_C_percentage_points": float(np.median(c)) if c.size else float("nan"),
            "p90_C_percentage_points": float(np.quantile(c, 0.9)) if c.size else float("nan"),
            "mean_forecast_mape_percent": float(np.mean(e)) if e.size else float("nan"),
            "pearson_C_vs_error": pearson,
            "spearman_C_vs_error": spearman,
            "outer_test_accessed": False,
        }

    return ([summarize(key, values, key[2]) for key, values in sorted(by_pair_target.items())],
            [summarize(key, values, None) for key, values in sorted(by_pair.items())])

