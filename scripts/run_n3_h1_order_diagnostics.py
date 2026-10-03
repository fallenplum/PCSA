"""Formal H1 Mamba2 order sensitivity diagnostic."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from n3_common import (
    FOLDS, ROOT, SEED, full_trajectory, history_from_embeddings, load_fold,
    load_model, metric_rows, move, val_loader, encode, predict_from_history,
)

CONDITIONS = (
    "normal", "reverse_content_fixed_position", "reverse_content_and_position",
    "shuffle_content_fixed_position", "shuffle_content_and_position", "no_position",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(3407)
    permutation = rng.permutation(100).tolist()
    out_root = ROOT / "results/n3_order_h1"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "shuffle_permutation.json").write_text(
        json.dumps({"seed": 3407, "permutation": permutation}, indent=2), encoding="utf-8"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary: list[dict] = []
    per_battery: list[dict] = []
    for fold in FOLDS:
        _, data, stats, _, val_idx = load_fold(fold)
        loader = val_loader(data, stats, val_idx)
        model = load_model("N3-H1_MAMBA2", fold, device)
        for condition in CONDITIONS:
            rows: list[dict] = []
            with torch.no_grad():
                for raw in loader:
                    batch = move(raw, device)
                    encoded = encode(model, batch, device)
                    history = history_from_embeddings(model, encoded, batch["cycle_mask"], condition, np.asarray(permutation))
                    anchors = predict_from_history(model, history, batch["cycle_mask"])
                    full = full_trajectory(model, anchors)
                    metric_rows(model, rows, full, batch)
            dataset_means = [
                float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == dataset]))
                for dataset in sorted({r["dataset"] for r in rows})
            ]
            summary.append({
                "variant": "N3-H1_MAMBA2", "fold": fold, "condition": condition,
                "dataset_macro_mape_percent": float(np.mean(dataset_means)),
                "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])),
            })
            per_battery.extend({"variant": "N3-H1_MAMBA2", "fold": fold, "condition": condition, **r} for r in rows)
    for condition in CONDITIONS:
        write_csv(out_root / f"{condition}.csv", [r for r in summary if r["condition"] == condition])
    write_csv(out_root / "per_battery.csv", per_battery)
    effects: list[dict] = []
    base = {r["fold"]: r["dataset_macro_mape_percent"] for r in summary if r["condition"] == "normal"}
    for condition in CONDITIONS[1:]:
        values = {r["fold"]: base[r["fold"]] - r["dataset_macro_mape_percent"] for r in summary if r["condition"] == condition}
        effects.append({
            "variant": "N3-H1_MAMBA2", "condition": condition,
            "mean_gain_pp": float(np.mean(list(values.values()))),
            "mean_delta_mape_pp": -float(np.mean(list(values.values()))),
            "positive_folds": int(sum(v > 0 for v in values.values())),
            "fold_gains_pp": json.dumps(values, sort_keys=True),
            "fold_delta_mape_pp": json.dumps({k: -v for k, v in values.items()}, sort_keys=True),
        })
    write_csv(out_root / "order_effects.csv", effects)


if __name__ == "__main__":
    main()
