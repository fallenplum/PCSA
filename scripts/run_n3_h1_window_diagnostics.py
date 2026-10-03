"""Formal H1 window ablation on the locked validation folds."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from n3_common import (
    FOLDS, ROOT, full_trajectory, history_from_embeddings, load_fold, load_model,
    metric_rows, move, val_loader, encode, predict_from_history,
)

WINDOWS = {
    "FIRST_25": (0, 25), "FIRST_50": (0, 50), "LAST_10": (90, 100),
    "LAST_25": (75, 100), "LAST_50": (50, 100), "QUARTER_1": (0, 25),
    "QUARTER_2": (25, 50), "QUARTER_3": (50, 75), "QUARTER_4": (75, 100),
    "FULL_100": (0, 100),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary: list[dict] = []
    per_battery: list[dict] = []
    for fold in FOLDS:
        _, data, stats, _, val_idx = load_fold(fold)
        loader = val_loader(data, stats, val_idx)
        model = load_model("N3-H1_MAMBA2", fold, device)
        for name, (start, end) in WINDOWS.items():
            rows: list[dict] = []
            with torch.no_grad():
                for raw in loader:
                    batch = move(raw, device)
                    encoded = encode(model, batch, device)
                    window_mask = torch.zeros_like(batch["cycle_mask"])
                    window_mask[:, start:end] = batch["cycle_mask"][:, start:end]
                    history = history_from_embeddings(model, encoded, window_mask, "normal")
                    anchors = predict_from_history(model, history, window_mask)
                    full = full_trajectory(model, anchors)
                    metric_rows(model, rows, full, batch)
            dataset_means = [
                float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == dataset]))
                for dataset in sorted({r["dataset"] for r in rows})
            ]
            summary.append({
                "variant": "N3-H1_MAMBA2", "fold": fold, "window": name,
                "dataset_macro_mape_percent": float(np.mean(dataset_means)),
                "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])),
            })
            per_battery.extend({"variant": "N3-H1_MAMBA2", "fold": fold, "window": name, **r} for r in rows)
    out = ROOT / "results/n3_windows_h1"
    write_csv(out / "window_summary.csv", summary)
    write_csv(out / "per_battery.csv", per_battery)


if __name__ == "__main__":
    main()
