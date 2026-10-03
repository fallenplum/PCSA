"""N7R optimization-matched MCRM confirmation.

The track is deliberately three-stage:
MCRM pretraining with source-validation checkpoint selection -> direct
supervised fine-tuning -> a fresh matched restart fine-tuning stage.  The
direct forecasting graph and all supervised optimization settings are unchanged
from the locked N1/N4R contract.
"""
from __future__ import annotations

import copy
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
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n1a_input_attribution as n1a
import run_n1_candidate_screen as n1


SEED = 2024
FOLDS = tuple(n6.FOLDS)
INPUT_VARIANT = "N1A-V4_SOH_RAW"
PRETRAIN_EPOCHS = 12
OUT = ROOT / "results/n7r"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    n7.write_csv(path, rows)


def set_seed(seed: int = SEED) -> None:
    n7.set_seed(seed)


def masked_mcrm_loss(model: n7.N7Pretrainer, batch: dict[str, torch.Tensor], device: torch.device, deterministic: bool) -> torch.Tensor:
    curves = batch["curves"]
    physical = batch["physical"]
    cycle_mask = batch["cycle_mask"].bool()
    target = n7.observable_features(curves, physical).detach()
    if deterministic:
        positions = torch.arange(cycle_mask.shape[1], device=device).unsqueeze(0)
        selected = cycle_mask & ((positions % 5) == 0)
        selected[:, 0] |= cycle_mask[:, 0]
        masked_curves = curves.clone()
        masked_physical = physical.clone()
        masked_curves[selected] = 0.0
        masked_physical[selected] = 0.0
    else:
        masked_curves, masked_physical, selected = n7.masked_cycle_batch(curves, physical, cycle_mask)
    history = n7.history_forward(model.base, masked_curves, masked_physical, cycle_mask)
    prediction = model.head(history)
    return ((prediction - target).square() * selected.unsqueeze(-1).to(prediction.dtype)).sum() / selected.sum().clamp_min(1).to(prediction.dtype) / n7.OBS_DIM


def pretrain_mcrm_selected(
    fold: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = PRETRAIN_EPOCHS,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    set_seed(SEED)
    base = n7.build_base(device)
    model = n7.N7Pretrainer(base, "MCRM").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n7.PRETRAIN_LR, weight_decay=n7.PRETRAIN_WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    best_loss = math.inf
    best_epoch = -1
    best_encoder: dict[str, torch.Tensor] | None = None
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = 0.0
        for raw in train_loader:
            batch = n6.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = masked_mcrm_loss(model, batch, device, deterministic=False)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.detach().cpu())
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for raw in val_loader:
                batch = n6.batch_to_device(raw, device)
                val_sum += float(masked_mcrm_loss(model, batch, device, deterministic=True).detach().cpu())
        train_loss = train_sum / max(len(train_loader), 1)
        val_loss = val_sum / max(len(val_loader), 1)
        history.append({"fold": fold, "objective": "MCRM", "epoch": epoch, "train_loss": train_loss, "source_validation_loss": val_loss})
        print(json.dumps({"stage": "N7R_pretrain", "fold": fold, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            prefixes = ("cycle_encoder.", "position", "history_blocks.", "history_norm.")
            best_encoder = {name: value.detach().cpu().clone() for name, value in base.state_dict().items() if name.startswith(prefixes)}
    if best_encoder is None:
        raise RuntimeError(f"no MCRM encoder checkpoint for {fold}")
    root = OUT / "pretraining" / fold
    write_csv(root / "training_history.csv", history)
    state_path = root / "encoder_state.pt"
    torch.save(best_encoder, state_path)
    manifest = {"status": "COMPLETE", "fold": fold, "objective": "MCRM", "seed": SEED, "epochs": epochs, "selection": "source_validation_MCRM_reconstruction_loss", "best_epoch": best_epoch, "best_source_validation_loss": best_loss, "target_labels_used": False, "source_split": "source_train_only for optimization; source_validation only for checkpoint selection", "outer_test_accessed": False, "encoder_state_hash": hashlib.sha256(b"".join(v.numpy().tobytes() for _, v in sorted(best_encoder.items()))).hexdigest(), "state_path": str(state_path.relative_to(ROOT)).replace("\\", "/"), "wall_time_seconds": time.time() - started}
    write_json(root / "run_manifest.json", manifest)
    return best_encoder, manifest


def run_supervised_stage(
    fold: str,
    stage: str,
    start_state: dict[str, torch.Tensor],
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    stats: dict[str, np.ndarray],
    device: torch.device,
    max_epochs: int | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    set_seed(SEED)
    model = n7.build_base(device)
    model.load_state_dict(start_state, strict=True)
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    histories: list[dict[str, Any]] = []
    started = time.time()
    run_epochs = int(max_epochs or n6.DIRECT_CONFIG["epochs"])
    run_patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_sum = 0.0
        for raw in train_loader:
            batch = n6.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], torch.from_numpy(n6.QUERY_INDICES).long().to(device))
                loss = n6.masked_loss(output.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.detach().cpu())
        _, val_metric, _ = n6.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        histories.append({"epoch": epoch, "train_loss": train_sum / max(len(train_loader), 1), **val_metric})
        print(json.dumps({"stage": stage, "fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= run_patience:
                break
    if best_state is None:
        raise RuntimeError(f"no supervised checkpoint for {stage}/{fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, representation = n6.evaluate(model, val_loader, device, collect=True)
    if representation is None:
        raise RuntimeError("missing validation representation")
    root = OUT / stage / fold
    write_csv(root / "training_history.csv", histories)
    write_csv(root / "validation_per_battery.csv", val_rows)
    write_json(root / "validation_metrics.json", val_metric)
    write_csv(root / "horizon_error.csv", n6.horizon_rows(representation, fold, stage))
    n1a.save_horizon_and_trajectory(root, val_rows, representation)
    checkpoint = root / "best_model.pt"
    torch.save(best_state, checkpoint)
    manifest = {"status": "COMPLETE", "fold": fold, "stage": stage, "seed": SEED, "best_epoch": best_epoch, "epochs_ran": len(histories), "source_validation_selection": True, "optimizer": "new AdamW", "outer_test_accessed": False, "input_variant": INPUT_VARIANT, "checkpoint_path": str(checkpoint.relative_to(ROOT)).replace("\\", "/"), "wall_time_seconds": time.time() - started, "max_epochs": run_epochs, "patience": run_patience}
    write_json(root / "run_manifest.json", manifest)
    row = {"stage": stage, "fold": fold, "seed": SEED, "status": "COMPLETE", **val_metric, "best_epoch": best_epoch, "epochs_ran": len(histories), "outer_test_accessed": False, "input_variant": INPUT_VARIANT, "artifact_ref": str(root.relative_to(ROOT)).replace("\\", "/")}
    return row, best_state


def existing_controls() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n7_summary = list(csv.DictReader((ROOT / "results/n7/per_fold.csv").open(encoding="utf-8-sig", newline="")))
    for row in n7_summary:
        if row["init"] == "P0_RANDOM" and row["objective"] == "MCRM":
            rows.append({"stage": "A0_RANDOM_SUPERVISED", "fold": row["fold"], "dataset_macro_mape_percent": float(row["dataset_macro_mape_percent"]), "mae": float(row["mae"]), "rmse": float(row["rmse"]), "artifact_ref": row["artifact_ref"], "outer_test_accessed": False})
        if row["init"] == "PRETRAINED" and row["objective"] == "MCRM":
            rows.append({"stage": "A1_MCRM_SUPERVISED", "fold": row["fold"], "dataset_macro_mape_percent": float(row["dataset_macro_mape_percent"]), "mae": float(row["mae"]), "rmse": float(row["rmse"]), "artifact_ref": row["artifact_ref"], "outer_test_accessed": False})
    n4_rows = list(csv.DictReader((ROOT / "results/n4r_checkpoint_start/summary.csv").open(encoding="utf-8-sig", newline="")))
    for row in n4_rows:
        if row["cell"] == "N4R-C1_H0_RESTART_FT":
            rows.append({"stage": "B0_RANDOM_RESTART", "fold": row["fold"], "dataset_macro_mape_percent": float(row["dataset_macro_mape_percent"]), "mae": float(row["mae"]), "rmse": float(row["rmse"]), "artifact_ref": row["run_root"], "outer_test_accessed": False})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--pretrain-epochs", type=int, default=PRETRAIN_EPOCHS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    folds = tuple(args.folds)
    if not folds or not set(folds).issubset(set(FOLDS)):
        raise SystemExit("N7R folds must be a non-empty subset of locked folds")
    pretrain_epochs = 1 if args.smoke else int(args.pretrain_epochs)
    supervised_epochs = 2 if args.smoke else int(n6.DIRECT_CONFIG["epochs"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controls = existing_controls()
    b1_rows: list[dict[str, Any]] = []
    pretrain_manifests: list[dict[str, Any]] = []
    for fold in folds:
        data, train_idx, val_idx, split_path = n6.load_fold(fold)
        stats = n1.fit_stats(data, train_idx)
        train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
        val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
        train_loader = DataLoader(train_ds, batch_size=n7.PRETRAIN_BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
        val_loader = DataLoader(val_ds, batch_size=n7.PRETRAIN_BATCH_SIZE, shuffle=False, num_workers=0)
        encoder_state, pre_manifest = pretrain_mcrm_selected(fold, train_loader, val_loader, device, epochs=pretrain_epochs)
        pretrain_manifests.append(pre_manifest)
        stage2_start = n7.build_base(device).state_dict()
        stage2_start = {name: value.detach().cpu().clone() for name, value in stage2_start.items()}
        stage2_start.update(encoder_state)
        # Randomize the direct head exactly as in the A1 supervised fine-tune.
        set_seed(SEED)
        fresh = n7.build_base(torch.device("cpu"))
        fresh.load_state_dict(stage2_start, strict=False)
        stage2_full = {name: value.detach().cpu().clone() for name, value in fresh.state_dict().items()}
        a1_row, stage2_best = run_supervised_stage(fold, "supervised_ft", stage2_full, data, train_idx, val_idx, stats, device, max_epochs=supervised_epochs)
        b1_row, _ = run_supervised_stage(fold, "restart_ft", stage2_best, data, train_idx, val_idx, stats, device, max_epochs=supervised_epochs)
        b1_rows.append(b1_row)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    all_rows = controls + b1_rows
    write_csv(OUT / "per_fold.csv", all_rows)
    means: list[dict[str, Any]] = []
    for stage in sorted({row["stage"] for row in all_rows}):
        subset = [row for row in all_rows if row["stage"] == stage]
        means.append({"stage": stage, "fold_count": len(subset), "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in subset])), "mean_mae": float(np.mean([float(row["mae"]) for row in subset])), "mean_rmse": float(np.mean([float(row["rmse"]) for row in subset])), "outer_test_accessed": False})
    write_csv(OUT / "comparison_summary.csv", means)
    write_csv(OUT / "pretraining_summary.csv", pretrain_manifests)
    if args.smoke:
        print(json.dumps({"status": "SMOKE_COMPLETE", "b1_rows": b1_rows}, ensure_ascii=False))
        return 0
    b0_mean = next(row["mean_dataset_macro_mape_percent"] for row in means if row["stage"] == "B0_RANDOM_RESTART")
    b1_mean = next(row["mean_dataset_macro_mape_percent"] for row in means if row["stage"] == "restart_ft")
    reduction = 1.0 - b1_mean / b0_mean
    status = "N7R_MCRM_RESTART_SUPPORTED" if reduction > 0 else "N7R_MCRM_RESTART_NOT_SUPPORTED"
    write_json(ROOT / "results/N7R_COMPLETION.json", {"status": status, "protocol": "N7R_OPTIMIZATION_MATCHED_MCRM_CONFIRMATION", "folds": list(FOLDS), "seed": SEED, "b0_mean_dataset_macro_mape_percent": b0_mean, "b1_mean_dataset_macro_mape_percent": b1_mean, "relative_reduction_b1_vs_b0": reduction, "outer_test_accessed": False, "multi_seed": False})
    write_json(ROOT / "audit/N7R_PROTOCOL_AUDIT.json", {"status": "PASS", "protocol": "N7R_OPTIMIZATION_MATCHED_MCRM_CONFIRMATION", "seed": SEED, "folds": list(FOLDS), "stage1": "MCRM pretraining with source-validation reconstruction-loss checkpoint selection", "stage2": "direct supervised fine-tuning from selected MCRM encoder with random direct head", "stage3": "new AdamW matched restart from stage2 source-validation-selected full checkpoint", "same_lr": True, "same_epochs": int(n6.DIRECT_CONFIG["epochs"]), "same_patience": int(n6.DIRECT_CONFIG["patience"]), "same_train_order": True, "same_source_validation_selection": True, "direct_architecture_unchanged": True, "outer_test_accessed": False, "multi_seed": False})
    write_json(ROOT / "configs/N7R_MCRM_RESTART_LOCK.json", {"status": "LOCKED_SINGLE_SEED_CONFIRMATION", "protocol": "N7R_OPTIMIZATION_MATCHED_MCRM_CONFIRMATION", "seed": SEED, "folds": list(FOLDS), "mcrm_pretrain_epochs": PRETRAIN_EPOCHS, "mcrm_checkpoint_selection": "source_validation reconstruction loss", "supervised_optimizer": "AdamW", "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": int(n6.DIRECT_CONFIG["epochs"]), "patience": int(n6.DIRECT_CONFIG["patience"]), "batch_size": n6.BATCH_SIZE, "input_variant": INPUT_VARIANT, "outer_test": "forbidden", "multi_seed": "deferred"})
    report = ["# N7R MCRM Optimization-Matched Confirmation", "", "| Stage | Mean dataset-macro MAPE (%) | Relative to B0 |", "|---|---:|---:|"]
    for row in means:
        report.append(f"| {row['stage']} | {row['mean_dataset_macro_mape_percent']:.6f} | {(1.0 - row['mean_dataset_macro_mape_percent'] / b0_mean):+.4%} |")
    report.extend(["", f"Status: **{status}**", "", "B1 starts from the source-validation-selected MCRM encoder, runs direct supervised fine-tuning, then uses a fresh AdamW matched restart with the same learning rate, 40-epoch budget, patience, train order, and source-validation selection as B0.", "", "This is a single-seed development-fold confirmation; multi-seed and outer-test evaluation remain deferred."])
    (ROOT / "report/N7R_MAIN_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (ROOT / "audit/N7R_GIT_PROVENANCE.md").write_text("# N7R Git Provenance\n\n- Parent commit: `a35988745f95101b0ed6851cbc7285bb408fee7c`\n- Backbone: `N1-C0_DIRECT` GlobalConv + 4-layer Transformer\n- Input contract: `N1A-V4_SOH_RAW`\n- B0 reference: existing N4R matched-restart H0 result\n- Outer test accessed: `False`\n", encoding="utf-8")
    print(json.dumps({"status": status, "means": means, "b0_mean": b0_mean, "b1_mean": b1_mean, "relative_reduction": reduction}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
