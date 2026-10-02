"""Run one A1R P1R fit with the frozen cycle-aligned repair."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

# This must be set before CUDA creates the first cuBLAS handle.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from a1_common import FOLDS, K, SEED, TensorBatteryDataset, batch_inputs, fit_stats, load_records, physical_mape, seed_everything, sha256, strict_json, tensors
from a1r_common import N_FUTURE, battery_equal_mse, fit_rate_scales, future_batch, last_valid_chi
from src.models.a1r_state_dynamics import DirectStateAbsoluteR, StateDynamicsR


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12: return float("nan")
    # Average ranks are necessary for tied observed capacity transitions.
    ra = pd.Series(a).rank(method="average").to_numpy(); rb = pd.Series(b).rank(method="average").to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def loss_terms(model, out, batch, model_name: str, scales: dict[str, float], device: torch.device):
    obs, context, target, mask = future_batch(batch, device)
    q = batch["q"].to(device); chi = batch["chi"].to(device); chi_mask = batch["chi_mask"].to(device).bool()
    traj = battery_equal_mse(out["future_q"], target, mask)
    q_loss = ((out["q_hat"] - q).float() ** 2).mean()
    chi_err = (out["chi_hat"] - chi).float() ** 2
    chi_loss = chi_err[chi_mask].mean() if chi_mask.any() else chi_err.new_zeros(())
    rate_loss = traj.new_zeros(()); sep_loss = traj.new_zeros(())
    if model_name != "M0_DIRECT_STATE_ABS_R":
        c_seq = out["context"].unsqueeze(1).expand(-1, K - 1, -1)
        rate = model.observed_rate(obs[:, :-1, :2], c_seq)
        dq = q[:, 1:] - q[:, :-1]
        dchi = chi[:, 1:] - chi[:, :-1]
        q_term = ((rate[..., 0] / scales["q_rate_scale"] - dq / scales["q_rate_scale"]).float() ** 2).mean()
        cm = chi_mask[:, :-1] & chi_mask[:, 1:]
        chi_term = ((rate[..., 1] / scales["chi_rate_scale"] - dchi / scales["chi_rate_scale"]).float() ** 2)[cm].mean() if cm.any() else q_term.new_zeros(())
        rate_loss = 0.5 * q_term + 0.5 * chi_term
        if out["rates"] is not None:
            sep_loss = torch.minimum(out["rates"][..., 0], out["rates"][..., 1]).float().mean() / scales["q_rate_scale"]
        total = traj + 0.50 * q_loss + 0.10 * chi_loss + 0.05 * rate_loss + 1e-3 * sep_loss
    else:
        total = traj + 0.50 * q_loss + 0.10 * chi_loss
    return total, {"trajectory": traj.detach(), "q": q_loss.detach(), "chi": chi_loss.detach(), "rate": rate_loss.detach(), "separation": sep_loss.detach()}


@torch.no_grad()
def evaluate(model, loader, records, model_name: str, scales: dict[str, float], device: torch.device):
    model.eval(); all_pred = []; rows = []; offset = 0; rate_rows = []
    for batch in loader:
        obs, context = batch_inputs(batch, device)
        chi_last = last_valid_chi(obs, batch["chi_mask"].to(device).bool())
        out = model(obs, context, chi_last=chi_last)
        pred = out["future_q"].float().cpu().numpy(); all_pred.append(pred)
        q = batch["q"].to(device); chi = batch["chi"].to(device); cm = batch["chi_mask"].to(device).bool()
        if model_name != "M0_DIRECT_STATE_ABS_R":
            rate = model.observed_rate(obs[:, :-1, :2], out["context"].unsqueeze(1).expand(-1, K - 1, -1)).float().cpu().numpy()
            dq = (q[:, 1:] - q[:, :-1]).float().cpu().numpy(); dchi = (chi[:, 1:] - chi[:, :-1]).float().cpu().numpy(); cm_np = cm.cpu().numpy()
        else:
            rate = None; dq = dchi = cm_np = None
        for j, rec in enumerate(records[offset:offset + len(pred)]):
            full_pred = np.concatenate([np.full(K, np.nan), pred[j]])
            full_mask = np.concatenate([np.zeros(K, dtype=bool), rec.trajectory_mask[K:]])
            mape = physical_mape(full_pred, rec.trajectory, full_mask)
            hs = {}
            for tau in [50, 100, 200]:
                idx = tau - 1
                abs_idx = K + idx
                hs[str(tau)] = float(abs((0.8 + 0.2 * pred[j, idx]) - (0.8 + 0.2 * rec.trajectory[abs_idx])) / max(abs(0.8 + 0.2 * rec.trajectory[abs_idx]), 1e-6) * 100.0) if rec.trajectory_mask[abs_idx] else None
            qhatk = float(out["q_hat"][j, -1].cpu()); chik = float(out["chi_hat"][j, -1].cpu()); qobs = float(rec.q[-1]); valid_idx = torch.where(cm[j])[0].max().item(); chi_obs = float(obs[j, valid_idx, 1].cpu())
            if model_name == "M0_DIRECT_STATE_ABS_R":
                qdot_s = qdot_rmse = qdot_rho = chidot_s = chidot_rmse = chidot_rho = float("nan"); dmean = rmean = rfrac = qrange_min = qrange_max = float("nan"); z_norm = float(out["z_b"][j].norm().cpu())
            else:
                qdot = rate[j, :, 0]; chidot = rate[j, :, 1];
                qdot_rmse = float(np.sqrt(np.mean(((qdot / scales["q_rate_scale"] - dq[j] / scales["q_rate_scale"]) ** 2)))); qdot_s = float(np.mean(qdot)); qdot_rho = _spearman(qdot, dq[j])
                valid_c = cm_np[j, :-1] & cm_np[j, 1:]; chidot_rmse = float(np.sqrt(np.mean(((chidot[valid_c] / scales["chi_rate_scale"] - dchi[j, valid_c] / scales["chi_rate_scale"]) ** 2)))) if valid_c.any() else float("nan"); chidot_s = float(np.mean(chidot)); chidot_rho = _spearman(chidot[valid_c], dchi[j, valid_c]) if valid_c.any() else float("nan")
                dmean = float(np.mean(out["rates"][j, :, 0].cpu().numpy())); rmean = float(np.mean(out["rates"][j, :, 1].cpu().numpy())); rfrac = float(np.mean(out["rates"][j, :, 1].cpu().numpy() > out["rates"][j, :, 0].cpu().numpy())); qrange_min = float(np.min(pred[j])); qrange_max = float(np.max(pred[j])); z_norm = float(out["z_b"][j].norm().cpu())
            rows.append({"fold": rec.fold, "split": rec.split, "dataset": rec.dataset, "battery_id": rec.battery_id, "evaluation_split": "unknown", "mape_percent": mape, "mape_tau50_percent": hs["50"], "mape_tau100_percent": hs["100"], "mape_tau200_percent": hs["200"], "qhat_K": qhatk, "q_observed_K": qobs, "qhat_K_abs_error": abs(qhatk - qobs), "chihat_K": chik, "chi_observed_K": chi_obs, "chihat_K_abs_error": abs(chik - chi_obs), "first_future_continuity_error_q_model": abs(float(pred[j, 0] - out["init_state"][j, 0].cpu())), "first_future_continuity_error_chi": abs(float((out["future_states"][j, 0, 1] - out["init_state"][j, 1]).cpu())) if out["future_states"] is not None else float("nan"), "z_norm": z_norm, "d_mean": dmean, "r_mean": rmean, "fraction_r_gt_d": rfrac, "qdot_mean": qdot_s, "qdot_normalized_rmse": qdot_rmse, "qdot_spearman": qdot_rho, "chidot_mean": chidot_s, "chidot_normalized_rmse": chidot_rmse, "chidot_spearman": chidot_rho, "q_future_min": qrange_min, "q_future_max": qrange_max})
        offset += len(pred)
    return pd.DataFrame(rows), np.concatenate(all_pred, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1]); ap.add_argument("--source-root", type=Path, default=Path("..") / "battery-tsfm-bdtf-paper"); ap.add_argument("--fold", required=True, choices=FOLDS); ap.add_argument("--model", required=True, choices=["M0_DIRECT_STATE_ABS_R", "M1_STATE_DYN_PRED_R", "M2_STATE_DYN_ASSIM_R"]); ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--patience", type=int, default=25); ap.add_argument("--batch-size", type=int, default=256); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); args = ap.parse_args()
    root = args.repo_root.resolve(); source = (root / args.source_root).resolve() if not args.source_root.is_absolute() else args.source_root.resolve(); out = root / "results/a1r_p1" / args.model / args.fold / "seed2024"; out.mkdir(parents=True, exist_ok=True); seed_everything(SEED); device = torch.device(args.device)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if device.type != "cuda":
        raise RuntimeError("The locked A1R protocol requires CUDA + float16 AMP")
    if device.type == "cpu":
        # The vector field is intentionally small; one BLAS thread avoids
        # oversubscription and is materially faster than the default pool.
        torch.set_num_threads(1)
    recs = load_records(source, args.fold); train_recs = [r for r in recs if r.split == "train"]; val_recs = [r for r in recs if r.split == "val"]; stats = fit_stats(train_recs); scales = fit_rate_scales(train_recs, stats); data = tensors(recs, stats); tr_idx = np.asarray([i for i, r in enumerate(recs) if r.split == "train"], dtype=np.int64); va_idx = np.asarray([i for i, r in enumerate(recs) if r.split == "val"], dtype=np.int64); tr_ds = TensorBatteryDataset(data, tr_idx); va_ds = TensorBatteryDataset(data, va_idx); tr_loader = DataLoader(tr_ds, batch_size=min(args.batch_size, len(tr_ds)), shuffle=False, num_workers=0); va_loader = DataLoader(va_ds, batch_size=min(args.batch_size, len(va_ds)), shuffle=False, num_workers=0)
    if args.model == "M0_DIRECT_STATE_ABS_R": model = DirectStateAbsoluteR()
    else: model = StateDynamicsR(scales["q_rate_scale"], scales["chi_rate_scale"], init_mode="predicted" if args.model == "M1_STATE_DYN_PRED_R" else "observed", recovery=True)
    if (args.epochs, args.patience, args.batch_size) != (120, 25, 256):
        raise ValueError("A1R locks epochs=120, patience=25, batch_size=256")
    model.to(device); optim = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2); scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); best = float("inf"); best_epoch = -1; wait = 0; history = []; clip_count = 0; step_count = 0; start = time.time()
    resume_path = out / "resume_training.pt"
    start_epoch = 0
    if resume_path.exists():
        # Only this runner's locally written checkpoint is loaded here.
        resume = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(resume["model"]); optim.load_state_dict(resume["optimizer"]); scaler.load_state_dict(resume["scaler"])
        start_epoch = resume["epoch"] + 1; history = resume["history"]; best = resume["best"]; best_epoch = resume["best_epoch"]; wait = resume["wait"]
        clip_count = resume["clip_count"]; step_count = resume["step_count"]
        torch.set_rng_state(resume["torch_rng"].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in resume["cuda_rng"]])
        np.random.set_state(resume["numpy_rng"]); random.setstate(resume["python_rng"])
    for epoch in range(start_epoch, args.epochs):
        if wait >= args.patience:
            break
        model.train(); agg = {k: 0.0 for k in ["total", "trajectory", "q", "chi", "rate", "separation"]}; n = 0
        for batch in tr_loader:
            obs, context = batch_inputs(batch, device); optim.zero_grad(set_to_none=True)
            chi_last = last_valid_chi(obs, batch["chi_mask"].to(device).bool())
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16 if device.type == "cuda" else torch.float32): outv = model(obs, context, chi_last=chi_last); total, terms = loss_terms(model, outv, batch, args.model, scales, device)
            if not torch.isfinite(total) or not torch.isfinite(outv["future_q"]).all() or outv["future_q"].abs().max() > 20:
                strict_json(out / "NUMERICAL_FAILURE.json", {"epoch": epoch, "status": "FAIL", "reason": "nonfinite loss/prediction or abs(q)>20"})
                raise FloatingPointError("A1R numerical failure")
            scaler.scale(total).backward(); scaler.unscale_(optim); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); clip_count += int(float(norm) > 1.0); step_count += 1; scaler.step(optim); scaler.update(); agg["total"] += float(total.cpu());
            for k, v in terms.items(): agg[k] += float(v.cpu())
            n += 1
        val_df, _ = evaluate(model, va_loader, val_recs, args.model, scales, device); val_mape = float(val_df.mape_percent.mean()); history.append({"epoch": epoch, **{k: v / max(n, 1) for k, v in agg.items()}, "val_mape_percent": val_mape, "clip_frequency": clip_count / max(step_count, 1)})
        if val_mape < best - 1e-9: best = val_mape; best_epoch = epoch; wait = 0; torch.save(model.state_dict(), out / "best_model.pt")
        else: wait += 1
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        strict_json(out / "progress.json", {"epoch": epoch, "best_epoch": best_epoch, "best_val_mape_percent": best, "patience_used": wait, "status": "RUNNING"})
        resume_tmp = out / "resume_training.tmp.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optim.state_dict(), "scaler": scaler.state_dict(), "history": history,
                    "best": best, "best_epoch": best_epoch, "wait": wait, "clip_count": clip_count, "step_count": step_count,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                    "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}, resume_tmp)
        resume_tmp.replace(resume_path)
        print(json.dumps({"epoch": epoch, "val_mape_percent": val_mape, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if wait >= args.patience: break
    state = torch.load(out / "best_model.pt", map_location=device, weights_only=True); model.load_state_dict(state); tr_df, tr_pred = evaluate(model, tr_loader, train_recs, args.model, scales, device); va_df, va_pred = evaluate(model, va_loader, val_recs, args.model, scales, device); tr_df["evaluation_split"] = "train"; va_df["evaluation_split"] = "val"; metrics = pd.concat([tr_df, va_df], ignore_index=True); metrics.to_csv(out / "per_battery_metrics.csv", index=False); metrics[metrics.evaluation_split == "val"].to_csv(out / "dynamics_diagnostics.csv", index=False); np.savez_compressed(out / "predictions.npz", train_pred=tr_pred, val_pred=va_pred); pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    summary = {"protocol": "A1R_P1R", "model": args.model, "fold": args.fold, "seed": SEED, "best_epoch": best_epoch, "epochs_run": len(history), "train_mape_percent": float(tr_df.mape_percent.mean()), "val_mape_percent": float(va_df.mape_percent.mean()), "clip_frequency": clip_count / max(step_count, 1), "numerical_instability_warning": bool(clip_count / max(step_count, 1) > 0.5), "parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)), "normalization": stats, "rate_scales": scales, "device": str(device), "future_axis": "tau=1..4900 written to full_q[:,100:5000]", "seconds": time.time() - start, "test_status": "sealed_not_evaluated", "outer_test": "sealed"}
    strict_json(out / "summary.json", summary)
    strict_json(out / "run_manifest.json", {"protocol": "A1R_P1R", "model": args.model, "fold": args.fold, "seed": SEED, "K": K, "HMAX": 5000, "N_FUTURE": 4900, "anchors": 128, "max_rk4_substep_cycles": 10, "optimizer": "AdamW", "lr": 5e-4, "weight_decay": 1e-2, "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size, "amp": device.type == "cuda", "strict_deterministic": True,
                "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(), "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "hard_soh_anchor": False, "source_splits": ["train", "val"], "outer_test": "sealed_not_evaluated"})
    strict_json(out / "progress.json", {"status": "COMPLETE", "best_epoch": best_epoch, "epochs_run": len(history)})
    strict_json(out / "DONE.json", {"status": "COMPLETE", "model": args.model, "fold": args.fold,
                "artifacts": {name: sha256(out / name) for name in ["summary.json", "run_manifest.json", "training_history.csv", "per_battery_metrics.csv", "predictions.npz", "dynamics_diagnostics.csv"]}})
    print(json.dumps({"status": "COMPLETE", "model": args.model, "fold": args.fold, "val_mape_percent": float(va_df.mape_percent.mean()), "best_epoch": best_epoch}, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
