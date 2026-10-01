"""Run one deterministic A1 P1A fit (DIRECT-ABS or STATE-DYN-REC)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from a1_common import ANCHORS, FOLDS, HMAX, K, SEED, TensorBatteryDataset, batch_inputs, fit_stats, load_records, seed_everything, strict_json, tensors, physical_mape
from src.models.a1_state_dynamics import A1StateDynamics, DirectAbsoluteTrajectory


def loss_terms(model, out, batch, direct: bool, device: torch.device):
    q = batch["q"].to(device)
    chi = batch["chi"].to(device)
    chi_mask = batch["chi_mask"].to(device)
    target = batch["trajectory"].to(device)
    tmask = batch["trajectory_mask"].to(device).bool()
    pred = out["future_q"]
    if not tmask.any():
        traj = pred.new_zeros(())
    else:
        traj = ((pred - target)[tmask].float() ** 2).mean()
    state = out["state_seq"]
    q_loss = ((state[..., 0] - q).float() ** 2).mean()
    chi_err = (state[..., 1] - chi).float() ** 2
    chi_loss = chi_err[chi_mask.bool()].mean() if chi_mask.any() else chi_err.new_zeros(())
    dyn_loss = pred.new_zeros(())
    rec_loss = pred.new_zeros(())
    if not direct:
        c = out["context"]
        c_seq = c.unsqueeze(1).expand(-1, K - 1, -1)
        next_state = model.prefix_step(state[:, :-1, :], c_seq)
        dyn_loss = ((next_state - state[:, 1:, :].detach()).float() ** 2).mean()
        if out["rates"] is not None and out["rates"].numel():
            rec_loss = out["rates"][..., 1].float().mean()
    if direct:
        total = traj + 0.50 * q_loss + 0.10 * chi_loss
    else:
        total = traj + 0.50 * q_loss + 0.10 * chi_loss + 0.20 * dyn_loss + 1e-3 * rec_loss
    return total, {"traj": traj.detach(), "q": q_loss.detach(), "chi": chi_loss.detach(), "dyn": dyn_loss.detach(), "rec": rec_loss.detach()}


@torch.no_grad()
def evaluate(model, loader, records, device, direct: bool):
    model.eval()
    all_q, rows = [], []
    diagnostics = []
    offset = 0
    for batch in loader:
        obs, context = batch_inputs(batch, device)
        out = model(obs, context)
        pred = out["future_q"].float().cpu().numpy()
        all_q.append(pred)
        bsz = len(pred)
        for j in range(bsz):
            rec = records[offset + j]
            mask = rec.trajectory_mask.copy()
            mape = physical_mape(pred[j], rec.trajectory, mask)
            horizons = {}
            for tau in [50, 100, 200]:
                idx = K + tau
                horizons[str(tau)] = float(abs((0.8 + 0.2 * pred[j, idx]) - (0.8 + 0.2 * rec.trajectory[idx])) / max(abs(0.8 + 0.2 * rec.trajectory[idx]), 1e-6) * 100.0) if idx < HMAX and mask[idx] else None
            qk = float(out["state_seq"][j, -1, 0].detach().cpu())
            first_future_error = float(abs(pred[j, K] - qk)) if K < HMAX else float("nan")
            if direct:
                state_norm = float(torch.linalg.vector_norm(out["state_seq"][j, -1]).cpu())
                z_norm = float(torch.linalg.vector_norm(out["state_seq"][j, -1, 2:]).cpu())
                d_mean = r_mean = frac = float("nan")
                deriv = float("nan")
            else:
                rates = out["rates"][j].float().cpu().numpy()
                d_mean, r_mean = float(np.mean(rates[:, 0])), float(np.mean(rates[:, 1]))
                frac = float(np.mean(rates[:, 1] > rates[:, 0]))
                deriv = float(np.mean(np.abs(rates)))
                state_norm = float(torch.linalg.vector_norm(out["future_states"][j, -1]).cpu())
                z_norm = float(torch.linalg.vector_norm(out["future_states"][j, -1, 2:]).cpu())
            rows.append({"fold": rec.fold, "split": rec.split, "dataset": rec.dataset, "battery_id": rec.battery_id, "mape_percent": mape, "mape_tau50_percent": horizons["50"], "mape_tau100_percent": horizons["100"], "mape_tau200_percent": horizons["200"], "first_future_continuity_error_q_model": first_future_error, "qhat_K": qk, "q_observed_K": float(rec.q[-1]), "state_norm": state_norm, "z_norm": z_norm, "d_mean": d_mean, "r_mean": r_mean, "fraction_r_gt_d": frac, "rk4_rate_abs_mean": deriv})
        offset += bsz
    pred_array = np.concatenate(all_q, axis=0)
    metrics = pd.DataFrame(rows)
    fold_mape = float(metrics["mape_percent"].mean())
    return metrics, pred_array, fold_mape


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--source-root", type=Path, default=Path("..") / "battery-tsfm-bdtf-paper")
    ap.add_argument("--fold", required=True, choices=FOLDS)
    ap.add_argument("--model", required=True, choices=["DIRECT-ABS", "STATE-DYN-REC"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    root = args.repo_root.resolve()
    source_root = (root / args.source_root).resolve() if not args.source_root.is_absolute() else args.source_root.resolve()
    out_root = root / "results" / "a1_p1a" / args.model / args.fold / "seed2024"
    out_root.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    device = torch.device(args.device)
    records = load_records(source_root, args.fold)
    train_records = [r for r in records if r.split == "train"]
    val_records = [r for r in records if r.split == "val"]
    stats = fit_stats(train_records)
    all_data = tensors(records, stats)
    train_idx = np.asarray([i for i, r in enumerate(records) if r.split == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(records) if r.split == "val"], dtype=np.int64)
    train_ds = TensorBatteryDataset(all_data, train_idx)
    val_ds = TensorBatteryDataset(all_data, val_idx)
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False, num_workers=0)
    direct = args.model == "DIRECT-ABS"
    model = DirectAbsoluteTrajectory() if direct else A1StateDynamics(z_dim=8, recovery=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_metric = float("inf")
    best_epoch = -1
    wait = 0
    history = []
    clip_count = 0
    step_count = 0
    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        agg = {k: 0.0 for k in ["total", "traj", "q", "chi", "dyn", "rec"]}
        n_batches = 0
        for batch in train_loader:
            obs, context = batch_inputs(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=torch.float16 if device.type == "cuda" else torch.float32):
                out = model(obs, context)
                total, terms = loss_terms(model, out, batch, direct, device)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if float(norm) > 1.0:
                clip_count += 1
            step_count += 1
            scaler.step(optimizer)
            scaler.update()
            agg["total"] += float(total.detach().cpu())
            for k, v in terms.items(): agg[k] += float(v.cpu())
            n_batches += 1
        val_metrics, _, val_mape = evaluate(model, val_loader, val_records, device, direct)
        history.append({"epoch": epoch, **{k: v / max(n_batches, 1) for k, v in agg.items()}, "val_mape_percent": val_mape, "clip_frequency": clip_count / max(step_count, 1)})
        if val_mape < best_metric - 1e-9:
            best_metric = val_mape
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), out_root / "best_model.pt")
        else:
            wait += 1
        if wait >= args.patience:
            break
    state = torch.load(out_root / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    train_metrics, train_pred, train_mape = evaluate(model, DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=False, num_workers=0), train_records, device, direct)
    val_metrics, val_pred, val_mape = evaluate(model, val_loader, val_records, device, direct)
    metrics = pd.concat([train_metrics.assign(evaluation_split="train"), val_metrics.assign(evaluation_split="val")], ignore_index=True)
    metrics.to_csv(out_root / "per_battery_metrics.csv", index=False)
    np.savez_compressed(out_root / "predictions.npz", train_pred=train_pred, val_pred=val_pred)
    pd.DataFrame(history).to_csv(out_root / "training_history.csv", index=False)
    summary = {"protocol": "A1_P1A", "model": args.model, "fold": args.fold, "seed": SEED, "batch_size": int(args.batch_size), "epochs_requested": args.epochs, "epochs_run": len(history), "best_epoch": best_epoch, "val_mape_percent": val_mape, "train_mape_percent": train_mape, "clip_frequency": clip_count / max(step_count, 1), "numerical_instability_warning": bool(clip_count / max(step_count, 1) > 0.5), "parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)), "normalization": stats, "device": str(device), "seconds": time.time() - start, "test_status": "sealed_not_evaluated", "outer_test": "sealed"}
    strict_json(out_root / "summary.json", summary)
    strict_json(out_root / "run_manifest.json", {"protocol": "A1_P1A", "model": args.model, "fold": args.fold, "seed": SEED, "K": K, "HMAX": HMAX, "anchors": ANCHORS, "optimizer": "AdamW", "lr": 5e-4, "weight_decay": 1e-2, "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size, "amp": device.type == "cuda", "strict_deterministic": True, "future_initial_state": "predicted_qhat_chihat_z_at_K", "hard_soh_anchor": False, "source_splits": ["train", "val"], "test_split": "sealed_not_evaluated"})
    print(json.dumps({"status": "COMPLETE", "model": args.model, "fold": args.fold, "val_mape_percent": val_mape, "best_epoch": best_epoch, "clip_frequency": clip_count / max(step_count, 1)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
