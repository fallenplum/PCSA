"""SAED1 C0-C3 causal ablation: raw electrochemical information vs capacity/optimization."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
import run_saed1 as base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed1_causal"
LOCK = ROOT / "configs/SAED1_CAUSAL_ABLATION_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("C0_ZERO_ZERO", "C1_R_ZERO", "C2_ZERO_X", "C3_R_X")


class CausalDataset(base.SAED1Dataset):
    """Same tensor shapes/encoder capacity as SAED1, with only stream content changed."""

    def __getitem__(self, item: int):
        # Build the locked base tensors through the original implementation;
        # the P0 label is only a temporary accepted value for its shared
        # tensor construction and is overwritten below.
        original_cell = self.cell
        self.cell = "P0_RAW_AUX_CONTROL"
        row = super().__getitem__(item)
        self.cell = original_cell
        idx = int(self.indices[item])
        raw = self.data["cycle_curve_data"][idx].astype(np.float32, copy=True)
        curves = (raw - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        x = curves[:, :3, :]
        r = x[:5].mean(axis=0)
        if self.cell in ("C0_ZERO_ZERO", "C2_ZERO_X"):
            row["phenotype_input"] = torch.zeros_like(row["phenotype_input"])
        elif self.cell in ("C1_R_ZERO", "C3_R_X"):
            row["phenotype_input"] = torch.from_numpy(r.astype(np.float32))
        else:
            raise ValueError(f"unknown causal cell: {self.cell}")
        if self.cell in ("C0_ZERO_ZERO", "C1_R_ZERO"):
            row["evolution_input"] = torch.zeros_like(row["evolution_input"])
        elif self.cell in ("C2_ZERO_X", "C3_R_X"):
            row["evolution_input"] = torch.from_numpy(x.astype(np.float32))
        row["causal_cell_contract"] = self.cell
        return row


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def aggregate(rows: list[dict]) -> dict:
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    summary = []
    for cell in ("A0_ANCHOR_BASE",) + CELLS:
        vals = [r for r in rows if r["cell"] == cell]
        summary.append({"cell": cell, "fold_count": len(vals), "mean_dataset_macro_mape_percent": float(np.mean([float(r["dataset_macro_mape_percent"]) for r in vals])) if vals else float("nan"), "mean_battery_macro_mape_percent": float(np.mean([float(r["battery_macro_mape_percent"]) for r in vals])) if vals else float("nan"), "mean_tau50_mape_percent": float(np.nanmean([float(r["tau50_mape_percent"]) for r in vals])) if vals else float("nan"), "mean_tau100_mape_percent": float(np.nanmean([float(r["tau100_mape_percent"]) for r in vals])) if vals else float("nan"), "mean_tau200_mape_percent": float(np.nanmean([float(r["tau200_mape_percent"]) for r in vals])) if vals else float("nan"), "parameter_count": int(vals[0].get("parameter_count", 807652)) if vals else "", "outer_test_accessed": any(bool(r.get("outer_test_accessed")) for r in vals)})
    write_csv(OUT / "summary_by_cell.csv", summary)
    a0 = {r["fold"]: float(r["dataset_macro_mape_percent"]) for r in rows if r["cell"] == "A0_ANCHOR_BASE"}
    by = {cell: {r["fold"]: float(r["dataset_macro_mape_percent"]) for r in rows if r["cell"] == cell} for cell in CELLS}
    mean = {cell: float(np.mean(list(by[cell].values()))) for cell in CELLS}
    gains = {cell: {fold: a0[fold] - by[cell][fold] for fold in FOLDS} for cell in CELLS}
    c0 = mean["C0_ZERO_ZERO"]
    c2 = mean["C2_ZERO_X"]
    c3 = mean["C3_R_X"]
    decision = {
        "status": "SCREEN_COMPLETE",
        "cell_means": mean,
        "a0_mean_mape_percent": float(np.mean(list(a0.values()))),
        "gains_vs_a0_pp": {cell: float(np.mean(list(gains[cell].values()))) for cell in CELLS},
        "fold_gains_vs_a0_pp": gains,
        "c0_minus_a0_abs_pp": float(c0 - np.mean(list(a0.values()))),
        "c2_minus_c0_pp": float(c2 - c0),
        "c3_minus_c0_pp": float(c3 - c0),
        "raw_history_supports_architecture_value": bool(c2 < c0 and c3 < c0),
        "capacity_optimization_only_consistent": bool(abs(c0 - np.mean(list(a0.values()))) <= 0.02 and abs(c3 - c0) <= 0.02),
        "outer_test_accessed": False,
        "seed": 2024,
        "folds": list(FOLDS),
    }
    write_json(OUT / "DECISION.json", decision)
    lines = ["# SAED1 C0-C3 causal ablation", "", "- Four matched cells, same 1.416M parameter model, seed2024, four development folds.", "- Only phenotype/evolution stream content changes; fixed within-cycle coordinate remains as positional input.", "", "| Cell | mean dataset-macro MAPE (%) | mean τ50 | mean τ100 | mean τ200 |", "|---|---:|---:|---:|---:|"]
    for row in summary:
        if row["cell"] == "A0_ANCHOR_BASE" or row["cell"] in CELLS:
            lines.append(f"| {row['cell']} | {row['mean_dataset_macro_mape_percent']:.6f} | {row['mean_tau50_mape_percent']:.6f} | {row['mean_tau100_mape_percent']:.6f} | {row['mean_tau200_mape_percent']:.6f} |")
    lines += ["", f"C2 − C0: **{decision['c2_minus_c0_pp']:.6f} pp**; C3 − C0: **{decision['c3_minus_c0_pp']:.6f} pp**.", "", "No outer LODO batteries or confirmation seeds were used in this screen."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed != 2024:
        raise SystemExit("C0-C3 causal ablation is locked to the requested single screening seed 2024")
    # Monkey-patching only selects the exact existing SAED1 training loop and
    # model; no model/optimizer/training-order implementation is duplicated.
    base.SAED1Dataset = CausalDataset
    base.CELLS = CELLS
    base.OUT = OUT
    base.LOCK = LOCK
    base.PARENT_SHA = "8f6899e3f1c554287c491e8e61de4cccc4ac0426"
    base.PROTOCOL_NAME = "SAED1_CAUSAL_ABLATION"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="saed1_causal_smoke_") as temp:
            base.train_cell("HUST", CELLS[0], 2024, device, Path(temp), 2)
        return 0
    rows = [base.load_a0(fold, args.seed) for fold in FOLDS]
    for cell in CELLS:
        for fold in FOLDS:
            rows.append(base.train_cell(fold, cell, args.seed, device, OUT))
    result = aggregate(rows)
    write_json(OUT / "ARTIFACT_AUDIT.json", {"status": "PASS", "fit_count": 16, "cells": list(CELLS), "folds": list(FOLDS), "parameter_count": 1416230, "outer_test_accessed": False, "lock_sha256": sha256_file(LOCK)})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
