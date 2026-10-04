"""Multi-seed confirmation for the baseline-preserving T2R correction branch."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_t2r_baseline_preserving_correction as base

FOLDS = tuple(base.FOLDS)
SEEDS = (42, 2024, 3407)
CELLS = base.CELLS
OUT = ROOT / "results/t2r_multiseed_confirmation"
LOCK = ROOT / "configs/T2R_MULTISEED_CONFIRMATION_LOCK.json"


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
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prior_r0_root(seed: int) -> Path:
    if seed == 2024:
        return ROOT / "results/t1_target_coordinate_matched/A1_true_anchor"
    return ROOT / "results/t1_multiseed_within_domain/A1_true_anchor"


def reuse_r0() -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS:
        for fold in FOLDS:
            run = prior_r0_root(seed) / fold / f"seed{seed}"
            manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8"))
            rows.append({"cell": "R0_current_A1", "fold": fold, "seed": seed, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "alpha_selected": 0.0, "base_initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def reuse_t2r_2024() -> list[dict[str, Any]]:
    rows = []
    for mode in CELLS[1:]:
        for fold in FOLDS:
            run = ROOT / "results/t2r_baseline_preserving_correction" / mode / fold / "seed2024"
            manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8"))
            rows.append({"cell": mode, "fold": fold, "seed": 2024, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "alpha_selected": manifest["alpha_selected"], "base_initial_model_state_hash": manifest["base_initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def train_cell(fold: str, mode: str, seed: int, device: torch.device) -> dict[str, Any]:
    base.set_seed(seed); reference_base = base.n7.build_base(device).eval(); reference_hash = base.tensor_state_hash(reference_base)
    base.set_seed(seed); model = base.T2RModel(mode, device).to(device); model_base_hash = base.tensor_state_hash(model.base); model.eval()
    data, train_idx, val_idx, split_path = base.t1.load_fold(fold); stats = base.n1.fit_stats(data, train_idx)
    train_ds = base.t1.CoordinateDataset(data, train_idx, stats, train_idx.copy()); val_ds = base.t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=base.n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed)); val_loader = DataLoader(val_ds, batch_size=base.n6.BATCH_SIZE, shuffle=False, num_workers=0)
    with torch.no_grad():
        first = base.n1a.batch_to_device(next(iter(val_loader)), device); ref_out = reference_base(first["curves"], first["physical"], first["cycle_mask"]).trajectory_queries; r_out, initial_delta = model(first["curves"], first["physical"], first["cycle_mask"], first["anchor_soh"]); initial_diff = float(torch.max(torch.abs(r_out - ref_out)).item()); initial_alpha = float(model.alpha.detach().cpu()); initial_delta_norm = float(initial_delta.abs().mean().cpu())
    del reference_base
    if reference_hash != model_base_hash or initial_alpha != 0.0 or initial_diff != 0.0:
        raise RuntimeError(f"baseline-preserving initialization failed: {mode}/{fold}/seed{seed}")
    model.train(); optimizer = torch.optim.AdamW(model.parameters(), lr=base.n6.LR, weight_decay=base.n6.WEIGHT_DECAY); scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); query_indices = torch.from_numpy(base.n6.QUERY_INDICES).long().to(device)
    run_root = OUT / mode / fold / f"seed{seed}"; run_root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "RUNNING", "protocol": "T2R_BASELINE_PRESERVING_MULTI_SEED_CONFIRMATION", "cell": mode, "fold": fold, "seed": seed, "backbone": "N1-C0 GlobalConv + 4-layer Transformer", "immutable_main_path": "base_model.forward -> D0(masked_mean(history)) -> encoded SOH_K + r0", "correction_branch": "shared E_p/E_h/E_s/FiLM/delta_head", "state_input": "E_s(0)" if mode == "R1_history_horizon_residual_field" else "E_s(same-battery encoded SOH_K)", "alpha_initial": initial_alpha, "initial_output_max_abs_diff_vs_reference_base": initial_diff, "initial_delta_abs_mean": initial_delta_norm, "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "split_sha256": base.t1.sha256_file(split_path), "lock_sha256": sha256_file(LOCK), "hyperparameters": {"batch_size": base.n6.BATCH_SIZE, "learning_rate": base.n6.LR, "weight_decay": base.n6.WEIGHT_DECAY, "epochs": base.n6.EPOCHS, "patience": base.n6.PATIENCE, "gradient_clip_norm": base.n6.GRAD_CLIP}, "base_initial_model_state_hash": model_base_hash, "initial_model_state_hash": base.tensor_state_hash(model), "base_parameter_count": int(sum(p.numel() for p in model.base.parameters())), "total_parameter_count": int(sum(p.numel() for p in model.parameters())), "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False, "started_at": time.time()}; write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf; best_epoch = -1; stale = 0; best_state: dict[str, torch.Tensor] | None = None; history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []; started = time.time()
    for epoch in range(1, base.n6.EPOCHS + 1):
        model.train(); train_loss = 0.0; batches = 0; order: list[int] = []
        for raw in train_loader:
            batch = base.n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist()); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                corrected, delta = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"]); target_q, mask_q = base.n1a.query_targets(batch["target"], batch["target_mask"], query_indices); pred_q = corrected + batch["anchor_soh"].to(corrected.dtype).unsqueeze(-1); loss = base.masked_loss(pred_q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), base.n6.GRAD_CLIP); scaler.step(optimizer); scaler.update(); train_loss += float(loss.detach().cpu()); batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)}); _, val_metric = base.evaluate(model, val_loader, device); current = float(val_metric["dataset_macro_mape_percent"]); history.append({"cell": mode, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": train_loss / max(batches, 1), "alpha": float(model.alpha.detach().cpu()), **val_metric}); print(json.dumps({"stage": "T2R-MS", "cell": mode, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "alpha": float(model.alpha.detach().cpu()), "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric: best_metric = current; best_epoch = epoch; stale = 0; best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= base.n6.PATIENCE: break
    if best_state is None: raise RuntimeError(f"no selected state: {mode}/{fold}/seed{seed}")
    model.load_state_dict(best_state, strict=True); val_rows, val_metric = base.evaluate(model, val_loader, device); risk_rows, risk = base.source_profile(val_rows); write_csv(run_root / "training_history.csv", history); write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed}); write_csv(run_root / "validation_per_battery.csv", val_rows); write_csv(run_root / "source_domain_risk.csv", risk_rows); write_json(run_root / "validation_metrics.json", val_metric); write_json(run_root / "risk_profile.json", risk); manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "alpha_selected": float(model.alpha.detach().cpu()), "selected_model_state_hash": base.tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started}); write_json(run_root / "run_manifest.json", manifest)
    return {"cell": mode, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk, "best_epoch": best_epoch, "epochs_ran": len(history), "alpha_selected": float(model.alpha.detach().cpu()), "base_initial_model_state_hash": model_base_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def rows_from_outputs() -> list[dict[str, Any]]:
    rows = reuse_r0() + reuse_t2r_2024()
    for seed in (42, 3407):
        for mode in CELLS[1:]:
            for fold in FOLDS:
                run = OUT / mode / fold / f"seed{seed}"; manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8")); rows.append({"cell": mode, "fold": fold, "seed": seed, "status": manifest["status"], **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "alpha_selected": manifest["alpha_selected"], "base_initial_model_state_hash": manifest["base_initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_fold_seed.csv", rows); by_seed = []
    for cell in CELLS:
        for seed in SEEDS:
            vals = [r for r in rows if r["cell"] == cell and int(r["seed"]) == seed]; by_seed.append({"cell": cell, "seed": seed, "fold_count": len(vals), "mean_dataset_macro_mape_percent": float(np.mean([r["dataset_macro_mape_percent"] for r in vals])), "mean_source_domain_risk_std_percent": float(np.mean([r["source_domain_risk_std_percent"] for r in vals])), "mean_alpha_selected": float(np.mean([r["alpha_selected"] for r in vals])), "outer_test_accessed": any(r["outer_test_accessed"] for r in vals)})
    write_csv(OUT / "summary_by_cell_seed.csv", by_seed); across = []
    for cell in CELLS:
        vals = [r for r in by_seed if r["cell"] == cell]; across.append({"cell": cell, "seed_count": len(vals), "mean_over_seeds_dataset_macro_mape_percent": float(np.mean([r["mean_dataset_macro_mape_percent"] for r in vals])), "std_over_seeds_dataset_macro_mape_percent": float(np.std([r["mean_dataset_macro_mape_percent"] for r in vals])), "mean_over_seeds_source_domain_risk_std_percent": float(np.mean([r["mean_source_domain_risk_std_percent"] for r in vals]))})
    write_csv(OUT / "summary_across_seeds.csv", across)
    lookup = {(r["cell"], int(r["seed"])): r for r in by_seed}; contrasts = []
    for seed in SEEDS:
        r0, r1, r2 = (lookup[(cell, seed)] for cell in CELLS); contrasts.append({"seed": seed, "r0_mape": r0["mean_dataset_macro_mape_percent"], "r1_mape": r1["mean_dataset_macro_mape_percent"], "r2_mape": r2["mean_dataset_macro_mape_percent"], "r1_gain_pp_vs_r0": r0["mean_dataset_macro_mape_percent"] - r1["mean_dataset_macro_mape_percent"], "r2_gain_pp_vs_r0": r0["mean_dataset_macro_mape_percent"] - r2["mean_dataset_macro_mape_percent"], "r2_gain_pp_vs_r1": r1["mean_dataset_macro_mape_percent"] - r2["mean_dataset_macro_mape_percent"], "r1_beats_r0": r1["mean_dataset_macro_mape_percent"] < r0["mean_dataset_macro_mape_percent"], "r2_beats_r0": r2["mean_dataset_macro_mape_percent"] < r0["mean_dataset_macro_mape_percent"], "r2_beats_r1": r2["mean_dataset_macro_mape_percent"] < r1["mean_dataset_macro_mape_percent"]})
    write_csv(OUT / "contrasts_by_seed.csv", contrasts)
    r1_positive = sum(x["r1_beats_r0"] for x in contrasts); r2_positive = sum(x["r2_beats_r0"] for x in contrasts); r2_vs_r1 = sum(x["r2_beats_r1"] for x in contrasts); r0_mean = next(x["mean_over_seeds_dataset_macro_mape_percent"] for x in across if x["cell"] == "R0_current_A1"); r1_mean = next(x["mean_over_seeds_dataset_macro_mape_percent"] for x in across if x["cell"] == "R1_history_horizon_residual_field"); r2_mean = next(x["mean_over_seeds_dataset_macro_mape_percent"] for x in across if x["cell"] == "R2_state_conditioned_residual_field")
    decision = {"r0_mean_mape": r0_mean, "r1_mean_mape": r1_mean, "r2_mean_mape": r2_mean, "r1_gain_pp_vs_r0": r0_mean - r1_mean, "r2_gain_pp_vs_r0": r0_mean - r2_mean, "r2_gain_pp_vs_r1": r1_mean - r2_mean, "r1_beats_r0_seed_count": r1_positive, "r2_beats_r0_seed_count": r2_positive, "r2_beats_r1_seed_count": r2_vs_r1, "status": "R2_STATE_CONDITIONING_SUPPORTED" if r2_mean < r0_mean and r2_mean < r1_mean and r2_positive == len(SEEDS) else ("R1_CORRECTION_MULTI_SEED_SUPPORTED" if r1_mean < r0_mean and r1_positive >= 2 else "NO_CORRECTION_MULTI_SEED_GAIN")}; write_json(OUT / "T2R_MULTISEED_DECISION.json", decision)
    completion = {"status": "COMPLETE" if len(rows) == 36 and all(r["status"] in {"COMPLETE", "REUSED_COMPLETE"} for r in rows) else "INCOMPLETE", "protocol": "T2R_BASELINE_PRESERVING_MULTI_SEED_CONFIRMATION", "folds": list(FOLDS), "seeds": list(SEEDS), "cells": list(CELLS), "row_count": len(rows), "new_fit_count": 16, "reused_fit_count": 20, "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "decision": decision["status"]}; write_json(OUT / "T2R_MULTISEED_COMPLETION.json", completion); return completion


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--aggregate-only", action="store_true"); args = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.aggregate_only: print(json.dumps(aggregate(rows_from_outputs()), ensure_ascii=False, indent=2)); return 0
    rows = reuse_r0() + reuse_t2r_2024()
    for seed in (42, 3407):
        for mode in CELLS[1:]:
            for fold in FOLDS: rows.append(train_cell(fold, mode, seed, device))
    print(json.dumps(aggregate(rows), ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
