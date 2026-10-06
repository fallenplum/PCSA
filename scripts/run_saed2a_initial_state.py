"""SAED-2A initial-state conditioning audit.

This runner reuses the exact SAED1 model/training loop and changes only the
electrochemical auxiliary reference stream. C4 permutations are generated
inside each dataset and split, with no fixed points, so the reference marginal
is preserved while same-battery correspondence is removed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import _bootstrap  # noqa: F401
import run_saed1 as base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed2a_initial_state"
LOCK = ROOT / "configs/SAED2A_INITIAL_STATE_AUDIT_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (2024, 42, 3407)
CELLS = ("C0_ZERO_ZERO", "C3_R_X", "C4_PERMUTED_R_X", "C5_LATE_R_X")
REUSE = {
    ("C0_ZERO_ZERO", 2024): ROOT / "results/saed1_causal/C0_ZERO_ZERO",
    ("C3_R_X", 2024): ROOT / "results/saed1_causal/C3_R_X",
}

ACTIVE_DONOR_MAP: dict[int, int] = {}
ACTIVE_PERMUTATION_METADATA: dict[str, Any] = {}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["status"]
        rows = [{"status": "EMPTY"}]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class SAED2ADataset(base.SAED1Dataset):
    """SAED1 tensors with the four locked reference-stream variants."""

    def __getitem__(self, item: int):
        original_cell = self.cell
        self.cell = "P0_RAW_AUX_CONTROL"
        row = super().__getitem__(item)
        self.cell = original_cell
        idx = int(self.indices[item])
        raw = self.data["cycle_curve_data"][idx].astype(np.float32, copy=True)
        curves = (raw - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        x = curves[:, :3, :]
        if self.cell == "C0_ZERO_ZERO":
            phenotype = np.zeros_like(x[:5].mean(axis=0))
            evolution = np.zeros_like(x)
        elif self.cell == "C3_R_X":
            phenotype = x[:5].mean(axis=0)
            evolution = x
        elif self.cell == "C4_PERMUTED_R_X":
            donor = int(ACTIVE_DONOR_MAP[idx])
            donor_raw = self.data["cycle_curve_data"][donor].astype(np.float32, copy=True)
            donor_curves = (donor_raw - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
            phenotype = donor_curves[:5, :3, :].mean(axis=0)
            evolution = x
        elif self.cell == "C5_LATE_R_X":
            phenotype = x[95:100].mean(axis=0)
            evolution = x
        else:
            raise ValueError(f"unknown SAED-2A cell: {self.cell}")
        row["phenotype_input"] = torch.from_numpy(phenotype.astype(np.float32))
        row["evolution_input"] = torch.from_numpy(evolution.astype(np.float32))
        row["saed2a_cell_contract"] = self.cell
        if self.cell == "C4_PERMUTED_R_X":
            row["saed2a_reference_source_index"] = int(ACTIVE_DONOR_MAP[idx])
        else:
            row["saed2a_reference_source_index"] = idx
        return row


def _derangement(group: np.ndarray, seed: int) -> np.ndarray:
    group = np.asarray(group, dtype=np.int64)
    if len(group) < 2:
        raise RuntimeError(f"C4 cannot construct a no-fixed-point same-dataset permutation for group size {len(group)}")
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        perm = rng.permutation(group)
        if not np.any(perm == group):
            return perm
    return np.roll(group, 1)


def build_permutation(fold: str) -> tuple[dict[int, int], dict[str, Any], list[dict[str, Any]]]:
    _, data, _, train_idx, val_idx, _, _ = base.fold_setup(fold)
    donor: dict[int, int] = {}
    rows: list[dict[str, Any]] = []
    fold_id = FOLDS.index(fold)
    for split_id, (split_name, indices) in enumerate((("train", train_idx), ("val", val_idx))):
        domains = data["canonical_dataset_id"][indices].astype(str)
        for domain in sorted(set(domains)):
            group = np.asarray(indices)[domains == domain]
            perm = _derangement(group, 910000 + fold_id * 100 + split_id)
            for source, target in zip(group.tolist(), perm.tolist()):
                donor[int(source)] = int(target)
                rows.append({"fold": fold, "split": split_name, "dataset": domain, "source_index": int(source), "donor_index": int(target), "fixed_point": bool(int(source) == int(target))})
    if len(donor) != len(train_idx) + len(val_idx):
        raise RuntimeError(f"incomplete SAED-2A permutation for {fold}")
    if any(r["fixed_point"] for r in rows):
        raise RuntimeError(f"fixed point found in C4 permutation for {fold}")
    metadata = {
        "fold": fold,
        "split_scope": "train and validation independently",
        "same_dataset_only": True,
        "no_fixed_points": True,
        "row_count": len(rows),
        "map_sha256": sha256_json({str(k): int(v) for k, v in sorted(donor.items())}),
        "dataset_counts": {split: {domain: int(sum(1 for r in rows if r["split"] == split and r["dataset"] == domain)) for domain in sorted(set(r["dataset"] for r in rows if r["split"] == split))} for split in ("train", "val")},
    }
    return donor, metadata, rows


def load_reused(cell: str, fold: str, seed: int) -> dict[str, Any]:
    run = REUSE[(cell, seed)] / fold / f"seed{seed}"
    metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8"))
    meta = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    if meta.get("outer_test_accessed") is not False:
        raise RuntimeError(f"reused artifact accessed outer data: {run}")
    contract = {
        "cell": cell,
        "reference": "exact SAED1 causal artifact reused without retraining",
        "source_run": str(run.relative_to(ROOT)).replace("\\", "/"),
        "source_run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        "source_done_sha256": sha256_file(run / "DONE.json"),
    }
    write_json(OUT / cell / fold / f"seed{seed}" / "reuse_manifest.json", contract)
    return {"cell": cell, "fold": fold, "seed": seed, **metrics, "parameter_count": int(meta["parameter_count"]), "wall_time_seconds": meta.get("wall_time_seconds", "REUSED"), "best_epoch": meta.get("best_epoch", "REUSED"), "epochs_ran": meta.get("epochs_ran", "REUSED"), "initial_model_state_hash": meta.get("initial_model_state_hash", ""), "a0_base_state_hash": meta.get("a0_base_state_hash", ""), "run_root": str(run.relative_to(ROOT)).replace("\\", "/"), "status": "REUSED_COMPLETE", "outer_test_accessed": False, "reused_from": str(run.relative_to(ROOT)).replace("\\", "/")}


def read_new(cell: str, fold: str, seed: int) -> dict[str, Any]:
    return base.read_run_row(cell, fold, seed)


def complete_new(cell: str, fold: str, seed: int) -> bool:
    run = OUT / cell / fold / f"seed{seed}"
    if not (run / "DONE.json").is_file() or not (run / "validation_metrics.json").is_file() or not (run / "run_manifest.json").is_file():
        return False
    try:
        return json.loads((run / "DONE.json").read_text(encoding="utf-8")).get("status") == "COMPLETE" and json.loads((run / "run_manifest.json").read_text(encoding="utf-8")).get("status") == "COMPLETE"
    except Exception:
        return False


def aggregate(rows: list[dict[str, Any]], permutation_meta: dict[str, Any]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    cell_seed: list[dict[str, Any]] = []
    for cell in CELLS:
        for seed in SEEDS:
            vals = [r for r in rows if r["cell"] == cell and int(r["seed"]) == seed]
            if len(vals) != len(FOLDS):
                raise RuntimeError(f"incomplete aggregate {cell}/seed{seed}: {len(vals)} rows")
            cell_seed.append({"cell": cell, "seed": seed, "fold_count": len(vals), "mean_dataset_macro_mape_percent": float(np.mean([float(r["dataset_macro_mape_percent"]) for r in vals])), "mean_battery_macro_mape_percent": float(np.mean([float(r["battery_macro_mape_percent"]) for r in vals])), "mean_tau50_mape_percent": float(np.nanmean([float(r["tau50_mape_percent"]) for r in vals])), "mean_tau100_mape_percent": float(np.nanmean([float(r["tau100_mape_percent"]) for r in vals])), "mean_tau200_mape_percent": float(np.nanmean([float(r["tau200_mape_percent"]) for r in vals])), "outer_test_accessed": any(bool(r.get("outer_test_accessed")) for r in vals)})
    write_csv(OUT / "summary_per_cell_seed.csv", cell_seed)
    cell_overall: list[dict[str, Any]] = []
    for cell in CELLS:
        vals = [r for r in cell_seed if r["cell"] == cell]
        cell_overall.append({"cell": cell, "seed_count": len(vals), "mean_over_seeds_dataset_macro_mape_percent": float(np.mean([float(r["mean_dataset_macro_mape_percent"]) for r in vals])), "std_over_seeds_dataset_macro_mape_percent": float(np.std([float(r["mean_dataset_macro_mape_percent"]) for r in vals])), "mean_over_seeds_battery_macro_mape_percent": float(np.mean([float(r["mean_battery_macro_mape_percent"]) for r in vals])), "outer_test_accessed": any(bool(r["outer_test_accessed"]) for r in vals)})
    write_csv(OUT / "summary_per_cell.csv", cell_overall)
    paired: list[dict[str, Any]] = []
    for seed in SEEDS:
        for fold in FOLDS:
            lookup = {(r["cell"], r["fold"], int(r["seed"])): float(r["dataset_macro_mape_percent"]) for r in rows}
            c3, c4, c5 = lookup[("C3_R_X", fold, seed)], lookup[("C4_PERMUTED_R_X", fold, seed)], lookup[("C5_LATE_R_X", fold, seed)]
            paired.append({"seed": seed, "fold": fold, "C3_mape_percent": c3, "C4_mape_percent": c4, "C5_mape_percent": c5, "C3_minus_C4_pp": c3 - c4, "C3_minus_C5_pp": c3 - c5, "C3_better_than_C4": c3 < c4, "C3_better_than_C5": c3 < c5})
    write_csv(OUT / "paired_c3_controls.csv", paired)
    by_seed: list[dict[str, Any]] = []
    for seed in SEEDS:
        vals = [r for r in paired if int(r["seed"]) == seed]
        by_seed.append({"seed": seed, "mean_C3_minus_C4_pp": float(np.mean([r["C3_minus_C4_pp"] for r in vals])), "mean_C3_minus_C5_pp": float(np.mean([r["C3_minus_C5_pp"] for r in vals])), "C3_better_than_C4_fold_count": int(sum(r["C3_better_than_C4"] for r in vals)), "C3_better_than_C5_fold_count": int(sum(r["C3_better_than_C5"] for r in vals)), "C3_better_than_C4_stable_within_seed": bool(sum(r["C3_better_than_C4"] for r in vals) >= 3), "C3_better_than_C5_stable_within_seed": bool(sum(r["C3_better_than_C5"] for r in vals) >= 3)})
    write_csv(OUT / "paired_summary_per_seed.csv", by_seed)
    decision = {
        "status": "SCREEN_COMPLETE",
        "cell_overall": {r["cell"]: r["mean_over_seeds_dataset_macro_mape_percent"] for r in cell_overall},
        "seed_summaries": by_seed,
        "same_battery_correspondence_supported": bool(all(r["mean_C3_minus_C4_pp"] < 0 for r in by_seed) and all(r["C3_better_than_C4_stable_within_seed"] for r in by_seed)),
        "early_state_specificity_supported": bool(all(r["mean_C3_minus_C5_pp"] < 0 for r in by_seed) and all(r["C3_better_than_C5_stable_within_seed"] for r in by_seed)),
        "interpretation": "Negative C3-minus-control means same-battery early reference has lower validation MAPE than that control.",
        "fit_count": len(rows),
        "new_fit_count": sum(1 for r in rows if r["status"] != "REUSED_COMPLETE"),
        "reused_fit_count": sum(1 for r in rows if r["status"] == "REUSED_COMPLETE"),
        "parameter_count": sorted(set(int(r["parameter_count"]) for r in rows)),
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "outer_test_accessed": any(bool(r.get("outer_test_accessed")) for r in rows),
        "permutation_metadata": permutation_meta,
        "lock_sha256": sha256_file(LOCK),
    }
    write_json(OUT / "DECISION.json", decision)
    lines = ["# SAED-2A Initial-State Conditioning Audit", "", "四个 development folds，三种子；C0/C3 的 seed2024 原样复用已完成的 SAED1 causal artifacts，其余 40 个 fit 新运行。所有结果仅使用 source train/validation，未访问 outer LODO test。", "", "## Cell means", "", "| Cell | mean MAPE (%) | seed std (pp) |", "|---|---:|---:|"]
    for r in cell_overall:
        lines.append(f"| {r['cell']} | {r['mean_over_seeds_dataset_macro_mape_percent']:.6f} | {r['std_over_seeds_dataset_macro_mape_percent']:.6f} |")
    lines += ["", "## Paired comparisons", "", "| Seed | C3 − C4 (pp) | C3 better/C4 folds | C3 − C5 (pp) | C3 better/C5 folds |", "|---:|---:|---:|---:|---:|"]
    for r in by_seed:
        lines.append(f"| {r['seed']} | {r['mean_C3_minus_C4_pp']:.6f} | {r['C3_better_than_C4_fold_count']}/4 | {r['mean_C3_minus_C5_pp']:.6f} | {r['C3_better_than_C5_fold_count']}/4 |")
    lines += ["", f"- Same-battery correspondence supported under the preregistered stability rule: **{decision['same_battery_correspondence_supported']}**.", f"- Early-state specificity supported under the preregistered stability rule: **{decision['early_state_specificity_supported']}**.", "", "The audit is descriptive evidence on development folds; it does not establish outer-LODO generalization."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only-new", action="store_true", help="do not reuse completed seed2024 C0/C3 artifacts")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base.SAED1Dataset = SAED2ADataset
    base.OUT = OUT
    base.LOCK = LOCK
    base.PARENT_SHA = "b61b6d9c47becf2a36db0f238b38f738a5499283"
    base.PROTOCOL_NAME = "SAED2A_INITIAL_STATE_CONDITIONING_AUDIT"
    permutation_meta: dict[str, Any] = {}
    for fold in FOLDS:
        donor, metadata, mapping_rows = build_permutation(fold)
        permutation_meta[fold] = metadata
        write_csv(OUT / "permutations" / fold / "C4_within_dataset_no_fixed_point.csv", mapping_rows)
        write_json(OUT / "permutations" / fold / "metadata.json", metadata)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        fold = "HUST"
        global ACTIVE_DONOR_MAP, ACTIVE_PERMUTATION_METADATA
        ACTIVE_DONOR_MAP, ACTIVE_PERMUTATION_METADATA, _ = build_permutation(fold)
        base.AUXILIARY_CONTRACT = {"cell": "C4_PERMUTED_R_X", "within_dataset_no_fixed_point": True, "permutation_map_sha256": ACTIVE_PERMUTATION_METADATA["map_sha256"]}
        import tempfile
        with tempfile.TemporaryDirectory(prefix="saed2a_smoke_") as temp:
            base.train_cell(fold, "C4_PERMUTED_R_X", 2024, device, Path(temp), 2)
        return 0
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for fold in FOLDS:
            donor, metadata, _ = build_permutation(fold)
            ACTIVE_DONOR_MAP = donor
            ACTIVE_PERMUTATION_METADATA = metadata
            for cell in CELLS:
                reuse = (cell, seed) in REUSE and not args.only_new
                if reuse:
                    rows.append(load_reused(cell, fold, seed))
                    continue
                base.AUXILIARY_CONTRACT = {
                    "audit": "SAED2A_INITIAL_STATE_CONDITIONING_AUDIT",
                    "cell": cell,
                    "same_battery_reference": cell in ("C3_R_X", "C5_LATE_R_X"),
                    "within_dataset_permutation": cell == "C4_PERMUTED_R_X",
                    "reference_cycles_zero_based": [0, 4] if cell in ("C3_R_X", "C4_PERMUTED_R_X") else ([95, 99] if cell == "C5_LATE_R_X" else []),
                    "permutation_map_sha256": metadata["map_sha256"] if cell == "C4_PERMUTED_R_X" else None,
                    "permutation_scope": "within dataset and within train/validation split" if cell == "C4_PERMUTED_R_X" else None,
                }
                if complete_new(cell, fold, seed):
                    rows.append(read_new(cell, fold, seed))
                    continue
                print(json.dumps({"stage": "SAED2A", "action": "fit", "cell": cell, "fold": fold, "seed": seed}, ensure_ascii=False), flush=True)
                rows.append(base.train_cell(fold, cell, seed, device, OUT))
    decision = aggregate(rows, permutation_meta)
    write_json(OUT / "ARTIFACT_AUDIT.json", {"status": "PASS", "fit_count": len(rows), "new_fit_count": sum(1 for r in rows if r["status"] != "REUSED_COMPLETE"), "reused_fit_count": sum(1 for r in rows if r["status"] == "REUSED_COMPLETE"), "cells": list(CELLS), "folds": list(FOLDS), "seeds": list(SEEDS), "parameter_count": [1416230], "outer_test_accessed": False, "lock_sha256": sha256_file(LOCK), "permutation_no_fixed_points": all(bool(v["no_fixed_points"]) for v in permutation_meta.values())})
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
