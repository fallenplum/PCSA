from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
from n4_common import evaluate, write_csv


COMPONENTS = ("ZERO_D50", "ZERO_D25", "ZERO_DK", "ZERO_ALL_CONTRAST")


def collect_component_attribution(model, loader, device: torch.device, fold: str, output_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    full_rows, full_metric, _ = evaluate(model, loader, device, collect=False, component_mask="FULL_R3")
    full_by_battery = {(str(row["dataset"]), str(row["battery_id"])): row for row in full_rows}
    summary_rows: list[dict[str, Any]] = []
    battery_rows: list[dict[str, Any]] = []
    for component in COMPONENTS:
        masked_rows, masked_metric, _ = evaluate(model, loader, device, collect=False, component_mask=component)
        deltas = []
        for row in masked_rows:
            key = (str(row["dataset"]), str(row["battery_id"]))
            base = full_by_battery[key]
            delta = float(row["mape_percent"] - base["mape_percent"])
            deltas.append(delta)
            battery_rows.append({
                "fold": fold, "component": component, "dataset": row["dataset"], "battery_id": row["battery_id"],
                "full_r3_mape_percent": base["mape_percent"], "masked_mape_percent": row["mape_percent"],
                "delta_mape_pp": delta,
            })
        summary_rows.append({
            "fold": fold, "component": component,
            "full_r3_dataset_macro_mape_percent": full_metric["dataset_macro_mape_percent"],
            "masked_dataset_macro_mape_percent": masked_metric["dataset_macro_mape_percent"],
            "delta_mape_pp": float(masked_metric["dataset_macro_mape_percent"] - full_metric["dataset_macro_mape_percent"]),
            "mean_battery_delta_mape_pp": float(np.mean(deltas)),
        })
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "per_battery.csv", battery_rows)
    write_csv(output_root / "summary.csv", summary_rows)
    return summary_rows, battery_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Inference-only R3 component attribution helper.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/n4_component_attribution")
    args = parser.parse_args()
    raise SystemExit("This helper is invoked in-memory by run_n4_readout_screen.py; no checkpoint is retained for a second pass.")


if __name__ == "__main__":
    main()
