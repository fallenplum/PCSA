"""N10: source-domain variance-optimal linear anchor screening.

L1 changes only the scalar output coordinate from ``r + S_K`` to
``r + 1.10*S_K``.  All model, loader, optimizer, epoch, patience, and
source-validation selection details are inherited from the locked T1 H0
protocol.  No checkpoint or prediction tensor is retained.
"""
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
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_t1_target_coordinate_matched as t1
from n5r_pipeline import FOLDS, load_fold

SEEDS = (42, 2024, 3407)
LAMBDA = 1.10
INPUT_VARIANT = "N1A-V4_SOH_RAW"
CONTEXT = 100
HORIZON = 5000
CELL = "L1_LAMBDA_1P10"
LOCK_PATH = ROOT / "configs/N10_VARIANCE_OPTIMAL_ANCHOR_LOCK.json"
OUT = ROOT / "results/n10_variance_optimal_anchor"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def lambda_queries(raw: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return raw + float(LAMBDA) * anchor.to(raw.dtype).unsqueeze(-1)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            queries = lambda_queries(output.trajectory_queries, batch["anchor_soh"])
            full = n1a.interpolate_queries(queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    if not rows:
        raise RuntimeError("validation produced no rows")
    by_domain = {name: float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == name])) for name in sorted({r["dataset"] for r in rows})}
    risks = np.asarray(list(by_domain.values()), dtype=np.float64)
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(by_domain),
        "dataset_macro_mape_percent": float(np.mean(risks)),
        "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])),
        "mae": float(np.mean([r["mae"] for r in rows])),
        "rmse": float(np.mean([r["rmse"] for r in rows])),
        "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])),
        "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])),
        "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows])),
        "source_domain_risk_std_percent": float(np.std(risks)),
        "source_domain_risk_max_percent": float(np.max(risks)),
        "source_domain_risk_min_percent": float(np.min(risks)),
    }
    return rows, metric


def train_one(fold: str, seed: int, device: torch.device, output_root: Path, epochs: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = n7.build_base(device)
    initial_hash = tensor_state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_epochs = int(epochs if epochs is not None else n6.DIRECT_CONFIG["epochs"])
    patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    run_root = output_root / CELL / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING", "protocol": "N10_VARIANCE_OPTIMAL_ANCHOR_SCREEN", "cell": CELL,
        "fold": fold, "seed": seed, "lambda": LAMBDA,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer", "input_variant": INPUT_VARIANT,
        "coordinate": "raw output + 1.10 * same-battery encoded SOH100",
        "loss": "masked query MSE after lambda coordinate transform; encoded SOH",
        "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)),
        "outer_test_accessed": False, "target_labels_used": False, "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(LOCK_PATH), "n1_config_sha256": sha256_file(ROOT / "configs/N1_CANDIDATE_CONFIG.json"),
        "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": n6.GRAD_CLIP},
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "initial_model_state_hash": initial_hash, "checkpoint_artifact_retained": False, "started_at": time.time(),
    }
    write_json(run_root / "run_manifest.json", manifest)
    history: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    best_metric, best_epoch, stale, best_state = math.inf, -1, 0, None
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train(); total_loss = 0.0; batches = 0; epoch_order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            epoch_order.extend(int(v) for v in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = lambda_queries(output.trajectory_queries, batch["anchor_soh"])
                loss = n6.masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP); scaler.step(optimizer); scaler.update()
            total_loss += float(loss.detach().cpu()); batches += 1
        orders.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(epoch_order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(epoch_order)})
        _, metric = evaluate(model, val_loader, device); current = float(metric["dataset_macro_mape_percent"])
        history.append({"cell": CELL, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": total_loss / max(batches, 1), **metric})
        print(json.dumps({"stage": "N10", "cell": CELL, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}), flush=True)
        if current < best_metric:
            best_metric, best_epoch, stale = current, epoch, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience: break
    if best_state is None: raise RuntimeError(f"no selected state for {fold}/{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, metric = evaluate(model, val_loader, device)
    risk_rows = [{"domain": domain, "mape_percent": float(np.mean([r["mape_percent"] for r in val_rows if r["dataset"] == domain]))} for domain in sorted({r["dataset"] for r in val_rows})]
    write_csv(run_root / "training_history.csv", history); write_json(run_root / "training_order_hashes.json", {"epochs": orders, "same_loader_seed": seed})
    write_csv(run_root / "validation_per_battery.csv", val_rows); write_csv(run_root / "source_domain_risk.csv", risk_rows); write_json(run_root / "validation_metrics.json", metric)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": CELL, "fold": fold, "seed": seed, "status": "COMPLETE", **metric, "parameter_count": int(manifest["parameter_count"]), "best_epoch": best_epoch, "epochs_ran": len(history), "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--folds", nargs="+", choices=FOLDS, default=list(FOLDS)); parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)); parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(); folds = list(args.folds); seeds = list(args.seeds)
    if args.smoke: folds, seeds = [folds[0]], [seeds[0]]
    if OUT.exists() and not args.smoke: raise RuntimeError("formal N10 output already exists; do not overwrite")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = OUT if not args.smoke else ROOT / "results/n10_variance_optimal_anchor_smoke"
    rows = [train_one(fold, seed, device, root, epochs=2 if args.smoke else None) for fold in folds for seed in seeds]
    if args.smoke:
        write_csv(root / "smoke_summary.csv", rows); print(json.dumps({"status": "SMOKE_COMPLETE", "rows": len(rows)})); return 0
    write_csv(root / "summary_per_fold_seed.csv", rows)
    by_seed = [{"seed": seed, "count": len([r for r in rows if r["seed"] == seed]), "mean_mape_percent": float(np.mean([r["dataset_macro_mape_percent"] for r in rows if r["seed"] == seed]))} for seed in seeds]
    by_fold = [{"fold": fold, "count": len([r for r in rows if r["fold"] == fold]), "mean_mape_percent": float(np.mean([r["dataset_macro_mape_percent"] for r in rows if r["fold"] == fold]))} for fold in folds]
    write_json(root / "N10_COMPLETION.json", {"status": "COMPLETE", "protocol": "N10_VARIANCE_OPTIMAL_ANCHOR_SCREEN", "folds": folds, "seeds": seeds, "cells": ["L1_LAMBDA_1P10"], "parameter_count": sorted({r["parameter_count"] for r in rows}), "outer_test_accessed": False, "by_seed": by_seed, "by_fold": by_fold, "lock_sha256": sha256_file(LOCK_PATH)})
    print(json.dumps({"status": "COMPLETE", "rows": len(rows), "mean_mape_percent": float(np.mean([r["dataset_macro_mape_percent"] for r in rows]))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
