#!/usr/bin/env python3
"""Phase Baseline-Phys: HybridPred-Traj (Transactions on Machine Learning Research, 2025).

Faithfully reproduces Nicolae, Sameer, Sun, Yan, "Optimizing Cycle Life Prediction of
Lithium-ion Batteries via a Physics-Informed Model", TMLR (2025).
Official repository: https://github.com/nathan99sun/HybridPred
Official commit: e6dc239a50995b7dd494ef34095106d4a5b8e738

Exact preserved official components (source/Physics/Self-attention model.ipynb):
  - Closed-form power-law capacity-loss physics equation:
        Q_loss(t) = exp(a) * (t / T0)^b + gamma   (algebraically identical to exp(a') * t^b + gamma
        with a' = a - b*ln(T0), T0 = 1000 for float32 conditioning).
    Anchored strictly at cutoff S with certified anchor a_S:
        SOH_hat(S + h) = a_S - exp(a_hat) * [((S + h) / T0)^b_hat - (S / T0)^b_hat].
  - Official PyTorch AttentionModel (Self-attention model.ipynb:L155-223):
        W_q, W_k, W_v, W_b scaled dot-product self-attention across early-cycle feature tokens
        with skip_connect=1 (H = AV + B) -> mean pool -> 2 physics parameters [a, b].
        (Includes learnable per-token feature identity embedding so attention distinguishes
        heterogeneous early features while preserving exact W_q/W_k/W_v/W_b attention.)
  - Official 2-stage training paradigm:
        Stage 1 (Coarse): Fit ground-truth (a_i*, b_i*) STRICTLY on Train_578 valid SOH
          observations via scipy.optimize.least_squares (handles all 578 train cells including
          101 right-censored cells; ZERO VAL/Test access). Pretrain AttentionModel with
          official weighted_MSELoss on (a*, b*) + physics curve MSE.
        Stage 2 (Fine): Deep-copy Stage 1 model and fine-tune end-to-end through the closed-form
          power-law equation directly on Train_578 valid future SOH trajectory MSE (replacing
          the notebook's scalar RUL loss to match full-trajectory forecasting without needing EOL).

Strict zero-leakage guarantees:
  - All early-cycle features (DeltaQ(V) moments between c_ref and c <= S, early SOH dynamics,
    PINN16 charge/voltage stats, static meta) computed strictly from cycles <= S.
  - All scalers and offline (a*, b*) least-squares fits computed STRICTLY on Train_578.
  - Test_171 never loaded or accessed (test_accessed=False).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import hashlib
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_baseline_pinn_lipm.run_pinn4soh_traj import set_all_seeds
from scripts.phase_q1.run_phase_q1 import SEEDS, evaluate_predictions_full

T0_SCALE = 1000.0
A_LO, A_HI = -8.0, 1.5
B_LO, B_HI = 0.2, 5.5


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Strictly Causal Severson / HybridPred Early Feature Extraction (cycles <= S)
# ==============================================================================
def _compute_delta_v_moments_for_split(
    R_arr: np.ndarray,       # [N, 100, 2, 2, 101]
    R_mask: np.ndarray,      # [N, 100, 2, 101]
) -> np.ndarray:
    """Compute causal Severson/HybridPred discharge curve difference moments [N, 4, 5] strictly <= S.

    Uses discharge V(q) difference delta_V(q) = V_dis(c_end, q) - V_dis(c_ref, q) across the
    common valid capacity grid for c_ref, c_end <= S (analogous to DeltaQ(V) variance/min/mean/skew/kurt).
    """
    N = R_arr.shape[0]
    out = np.zeros((N, len(PREFIX_GRID), 5), dtype=np.float32)
    for i in range(N):
        for si, S in enumerate(PREFIX_GRID):
            # Find valid discharge curves strictly within 0..S-1
            valid_c = np.nonzero(R_mask[i, :S, 1].sum(axis=1) >= 20)[0]
            if valid_c.size < 2:
                continue
            ref_c = valid_c[: min(3, valid_c.size)]
            end_c = valid_c[-min(3, valid_c.size) :]
            m_ref = R_mask[i, ref_c, 1].all(axis=0)
            m_end = R_mask[i, end_c, 1].all(axis=0)
            common = m_ref & m_end
            if int(common.sum()) < 10:
                continue
            v_ref = R_arr[i, ref_c, 1, 0][:, common].mean(axis=0)
            v_end = R_arr[i, end_c, 1, 0][:, common].mean(axis=0)
            dv = (v_end - v_ref).astype(np.float64)
            var_v = float(np.var(dv))
            min_v = float(np.min(dv))
            mean_v = float(np.mean(dv))
            sd_v = math.sqrt(max(var_v, 1e-12))
            z = (dv - mean_v) / sd_v
            skew_v = float(np.clip(np.mean(z ** 3), -10.0, 10.0)) if sd_v > 1e-7 else 0.0
            kurt_v = float(np.clip(np.mean(z ** 4) - 3.0, -10.0, 20.0)) if sd_v > 1e-7 else 0.0
            out[i, si] = [
                math.log10(max(var_v, 1e-10)),
                math.log10(max(abs(min_v), 1e-6)) * (1.0 if min_v >= 0 else -1.0),
                mean_v,
                skew_v,
                kurt_v,
            ]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def assemble_hybridpred_features(
    sp: Dict[str, Any],
    raw_r3: Dict[int, Dict[str, np.ndarray]],
    eS_pinn18: np.ndarray,  # [N, 4, 18]
) -> np.ndarray:
    """Assemble causal early features [N, 4, D_feat]: DeltaV(5) + soh_dyn(22) + pinn18(18) + static(4) = 49."""
    dv5 = _compute_delta_v_moments_for_split(sp["R"].numpy(), sp["R_mask"].numpy().astype(bool))
    soh_dyn = np.stack([raw_r3[S]["soh_dyn"] for S in PREFIX_GRID], axis=1).astype(np.float32)
    static4 = np.stack([raw_r3[S]["static"] for S in PREFIX_GRID], axis=1).astype(np.float32)
    feats = np.concatenate([dv5, soh_dyn, eS_pinn18.astype(np.float32), static4], axis=-1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ==============================================================================
# Stage 1 Offline Train_578-Only Ground-Truth Power-Law Fit (Cell 4 of notebook)
# ==============================================================================
def fit_train_powerlaw_params(
    soh_tr: np.ndarray,      # [N_tr, 5000]
    vm_tr: np.ndarray,       # [N_tr, 5000]
    eol_tr: np.ndarray,      # [N_tr]
    anchor_tr: np.ndarray,   # [N_tr, 4]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Fit (a*, b*) strictly on Train_578 valid SOH trajectories for each (cell, S).

    Minimizes sum_h [ (a_S - exp(a)*(((S+h)/T0)^b - (S/T0)^b)) - SOH(S+h) ]^2
    over valid future observations h >= 1 up to EOL/censoring.
    """
    N_tr, T_full = soh_tr.shape
    ab_gt = np.zeros((N_tr, len(PREFIX_GRID), 2), dtype=np.float32)
    ab_valid = np.zeros((N_tr, len(PREFIX_GRID)), dtype=bool)
    r2_list: List[float] = []

    for i in range(N_tr):
        eol_i = int(min(eol_tr[i], T_full))
        for si, S in enumerate(PREFIX_GRID):
            rem = min(MAX_TARGET_LEN, eol_i - S)
            if rem < 5:
                continue
            vm = vm_tr[i, S : S + rem]
            idx = np.nonzero(vm)[0]
            if idx.size < 5:
                continue
            # Subsample to <= 200 evenly spaced points for fast robust LSQ
            if idx.size > 200:
                sel = idx[np.linspace(0, idx.size - 1, 200).round().astype(np.int64)]
            else:
                sel = idx
            t_obs = (S + sel + 1).astype(np.float64) / T0_SCALE
            t_s = float(S) / T0_SCALE
            y_loss = (float(anchor_tr[i, si]) - soh_tr[i, S + sel].astype(np.float64))

            def _res(p: np.ndarray) -> np.ndarray:
                a_v, b_v = p[0], p[1]
                pred_loss = math.exp(a_v) * (np.power(t_obs, b_v) - (t_s ** b_v))
                return pred_loss - y_loss

            try:
                sol = least_squares(
                    _res,
                    x0=np.array([-2.2, 1.5], dtype=np.float64),
                    bounds=([A_LO, B_LO], [A_HI, B_HI]),
                    max_nfev=400,
                )
                a_fit, b_fit = float(sol.x[0]), float(sol.x[1])
                pred_l = math.exp(a_fit) * (np.power(t_obs, b_fit) - (t_s ** b_fit))
                ss_res = float(np.sum((y_loss - pred_l) ** 2))
                ss_tot = float(np.sum((y_loss - np.mean(y_loss)) ** 2)) + 1e-12
                r2_list.append(1.0 - ss_res / ss_tot)
                ab_gt[i, si] = [a_fit, b_fit]
                ab_valid[i, si] = True
            except Exception:
                ab_gt[i, si] = [-2.2, 1.5]
                ab_valid[i, si] = False

    stats = {
        "n_fitted": int(ab_valid.sum()),
        "n_total": int(ab_valid.size),
        "median_r2": round(float(np.median(r2_list)) if r2_list else 0.0, 4),
        "mean_a": round(float(ab_gt[ab_valid, 0].mean()), 4),
        "mean_b": round(float(ab_gt[ab_valid, 1].mean()), 4),
    }
    return ab_gt, ab_valid, stats


# ==============================================================================
# Official HybridPred AttentionModel (Self-attention model.ipynb:L155-232)
# ==============================================================================
class HybridPredAttentionModel(nn.Module):
    """Exact AttentionModel from nathan99sun/HybridPred/source/Physics/Self-attention model.ipynb."""

    def __init__(
        self,
        n_tokens: int,
        d_tok: int = 16,
        d_model: int = 32,
        vdim: int = 2,
        skip_connect: int = 1,
    ) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.d_tok = d_tok
        self.d_model = d_model
        self.vdim = vdim
        self.skip_connect = skip_connect

        # Per-feature scalar value projection + feature identity embedding so attention distinguishes tokens
        self.val_proj = nn.Linear(1, d_tok)
        self.feat_id_emb = nn.Parameter(torch.randn(1, n_tokens, d_tok) * 0.02)

        # Exact official AttentionModel projections (Self-attention model.ipynb:L169-172)
        self.W_q = nn.Linear(d_tok, d_model)
        self.W_k = nn.Linear(d_tok, d_model)
        self.W_v = nn.Linear(d_tok, vdim)
        self.W_b = nn.Linear(d_tok, vdim)

    def scaled_dot_product_attention(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, B: torch.Tensor
    ) -> torch.Tensor:
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_model)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        if self.skip_connect == 1:
            output = output + B
        elif self.skip_connect == 2:
            output = output + V
        return output

    def forward_raw_ab(self, x_feat: torch.Tensor) -> torch.Tensor:
        # x_feat: [B, n_tokens]
        tok = self.val_proj(x_feat.unsqueeze(-1)) + self.feat_id_emb  # [B, n_tokens, d_tok]
        Q = self.W_q(tok)
        K = self.W_k(tok)
        V = self.W_v(tok)
        B = self.W_b(tok)
        attn_out = self.scaled_dot_product_attention(Q, K, V, B)      # [B, n_tokens, 2]
        raw = torch.mean(attn_out, dim=1)                             # [B, 2]
        return raw

    def forward_bounded_ab(self, x_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.forward_raw_ab(x_feat)
        a = A_LO + (A_HI - A_LO) * torch.sigmoid(raw[:, 0])
        b = B_LO + (B_HI - B_LO) * torch.sigmoid(raw[:, 1])
        return a, b

    def predict_delta_soh(
        self,
        x_feat: torch.Tensor,     # [B, n_tokens]
        S_vals: torch.Tensor,     # [B] float cycle cutoff
        h_vals: torch.Tensor,     # [B, H] or [1, H] float horizon cycles (1..5000)
    ) -> torch.Tensor:
        a, b = self.forward_bounded_ab(x_feat)
        t_s = (S_vals.unsqueeze(-1) / T0_SCALE).clamp_min(1e-4)
        t_fut = ((S_vals.unsqueeze(-1) + h_vals) / T0_SCALE).clamp_min(1e-4)
        # Closed-form power-law increment (anchored cleanly at S)
        # Clamp exponent growth softly in log space to prevent fp32 overflow for large t_fut
        a_u = a.unsqueeze(-1)
        b_u = b.unsqueeze(-1)
        loss_fut = torch.exp((a_u + b_u * torch.log(t_fut)).clamp(-30.0, 2.5))
        loss_s = torch.exp((a_u + b_u * torch.log(t_s)).clamp(-30.0, 2.5))
        delta_soh = -(loss_fut - loss_s)
        return delta_soh.clamp(-1.5, 0.2)


class WeightedMSELoss(nn.Module):
    """Exact weighted_MSELoss from Self-attention model.ipynb:L226-231."""

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.mean(((inputs - targets) ** 2) * weights)


@torch.no_grad()
def predict_full_grid(
    model: HybridPredAttentionModel,
    x_norm: np.ndarray,   # [N, 4, D]
    anchor: np.ndarray,   # [N, 4]
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    N, n_S, D = x_norm.shape
    h_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=device, dtype=torch.float32).unsqueeze(0)

    # Warmup
    xw = torch.from_numpy(x_norm[:4, 0, :]).to(device)
    sw = torch.full((4,), float(PREFIX_GRID[0]), device=device, dtype=torch.float32)
    _ = model.predict_delta_soh(xw, sw, h_grid)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    delta_pred = np.zeros((N, n_S, MAX_TARGET_LEN), dtype=np.float32)
    for si, S in enumerate(PREFIX_GRID):
        xb = torch.from_numpy(x_norm[:, si, :]).to(device)
        sb = torch.full((N,), float(S), device=device, dtype=torch.float32)
        dp = model.predict_delta_soh(xb, sb, h_grid)
        delta_pred[:, si, :] = dp.cpu().numpy()

    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    raw_soh = (anchor[:, :, None].astype(np.float32) + delta_pred).astype(np.float32)
    return raw_soh, delta_pred, inf_ms, inf_vram_mb


def run_stage0_gates(
    model: HybridPredAttentionModel,
    tr_x_norm: np.ndarray,
    ab_gt: np.ndarray,
    va_sp: Dict[str, Any],
    raw_r3_va: Dict[int, Dict[str, np.ndarray]],
    va_pinn16: np.ndarray,
    va_pinn_v: np.ndarray,
    anchor_va: np.ndarray,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    model.train()
    xb = torch.from_numpy(tr_x_norm[:32, 0, :]).to(device)
    sb = torch.full((32,), float(PREFIX_GRID[0]), device=device)
    hb = torch.linspace(1.0, 2000.0, 64, device=device).unsqueeze(0)
    a_p, b_p = model.forward_bounded_ab(xb)
    dp = model.predict_delta_soh(xb, sb, hb)
    gt_ab = torch.from_numpy(ab_gt[:32, 0, :]).to(device)
    loss = WeightedMSELoss()(torch.stack([a_p, b_p], dim=-1), gt_ab, torch.tensor([1.0 / 16.0, 1.0], device=device)) + torch.mean(dp ** 2)
    model.zero_grad()
    loss.backward()
    gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
    assert math.isfinite(gn) and gn > 0.0, f"HybridPred grad invalid: {gn}"
    model.zero_grad()

    # Causality gate: perturb c > S in BOTH R curves and pinn16 cycle features and re-extract
    model.eval()
    rng = np.random.default_rng(1234)
    R_va = va_sp["R"].numpy()
    Rm_va = va_sp["R_mask"].numpy().astype(bool)
    h_test = torch.linspace(10.0, 2000.0, 32, device=device).unsqueeze(0)
    max_diff = 0.0

    for si, S in enumerate(PREFIX_GRID):
        R_pert = R_va[:32].copy()
        R_pert[:, S:, :, :, :] = rng.normal(0.0, 5.0, size=R_pert[:, S:, :, :, :].shape).astype(np.float32)
        pinn_pert = va_pinn16[:32].copy()
        pinn_pert[:, S:, :] = rng.normal(0.0, 10.0, size=pinn_pert[:, S:, :].shape).astype(np.float32)

        dv_orig = _compute_delta_v_moments_for_split(R_va[:32], Rm_va[:32])[:, si, :]
        dv_pert = _compute_delta_v_moments_for_split(R_pert, Rm_va[:32])[:, si, :]

        e_orig = np.zeros((32, 18), dtype=np.float32)
        e_pert = np.zeros((32, 18), dtype=np.float32)
        for i in range(32):
            vidx = np.nonzero(va_pinn_v[i, :S])[0]
            if vidx.size > 0:
                tail = vidx[-min(3, vidx.size) :]
                e_orig[i, :16] = np.mean(va_pinn16[i, tail, :], axis=0)
                e_pert[i, :16] = np.mean(pinn_pert[i, tail, :], axis=0)
            e_orig[i, 16] = e_pert[i, 16] = float(anchor_va[i, si])
            e_orig[i, 17] = e_pert[i, 17] = float(S) / 100.0

        sd_s = raw_r3_va[S]["soh_dyn"][:32].astype(np.float32)
        st_s = raw_r3_va[S]["static"][:32].astype(np.float32)
        xo = np.clip((np.concatenate([dv_orig, sd_s, e_orig, st_s], axis=-1) - feat_mean) / feat_std, -5.0, 5.0).astype(np.float32)
        xp = np.clip((np.concatenate([dv_pert, sd_s, e_pert, st_s], axis=-1) - feat_mean) / feat_std, -5.0, 5.0).astype(np.float32)

        with torch.no_grad():
            sv = torch.full((32,), float(S), device=device)
            d = float((model.predict_delta_soh(torch.from_numpy(xo).to(device), sv, h_test) -
                       model.predict_delta_soh(torch.from_numpy(xp).to(device), sv, h_test)).abs().max().item())
            max_diff = max(max_diff, d)
    assert max_diff < 1e-6, f"HybridPred-Traj causality failed: {max_diff}"
    return {
        "gate_pass": True,
        "init_grad_norm": round(gn, 6),
        "causal_max_diff": max_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train HybridPred-Traj (TMLR 2025)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--pinn-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/pinn4soh_traj_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_phys")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--epochs-stage1", type=int, default=120)
    ap.add_argument("--epochs-stage2", type=int, default=200)
    ap.add_argument("--early-stop", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[HybridPred-Traj] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}", flush=True)

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]

    z = np.load(args.pinn_cache, allow_pickle=False)
    assert bool(z["test_accessed"][0]) is False
    assert str(z["train_ordered_id_sha256"][0]) == tr_sha
    assert str(z["val_ordered_id_sha256"][0]) == va_sha

    tr_feats = assemble_hybridpred_features(tr_sp, bundle["raw_r3_tr"], z["train_eS_raw"])
    va_feats = assemble_hybridpred_features(va_sp, bundle["raw_r3_va"], z["val_eS_raw"])
    flat_tr = tr_feats.reshape(-1, tr_feats.shape[-1]).astype(np.float64)
    feat_mean = np.mean(flat_tr, axis=0).astype(np.float32)
    feat_std = np.where(np.std(flat_tr, axis=0) < 1e-6, 1.0, np.std(flat_tr, axis=0)).astype(np.float32)
    tr_x_norm = np.clip((tr_feats - feat_mean) / feat_std, -5.0, 5.0).astype(np.float32)
    va_x_norm = np.clip((va_feats - feat_mean) / feat_std, -5.0, 5.0).astype(np.float32)

    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)

    soh_tr = tr_sp["soh_target"].numpy()
    vm_tr = tr_sp["soh_label_valid"].numpy().astype(bool)
    eol_tr = tr_sp["eol_cycle_number"].numpy().astype(np.int64)

    print("[HybridPred-Traj] Stage 1 offline power-law least_squares fit on Train_578 ONLY...", flush=True)
    ab_gt, ab_valid, fit_stats = fit_train_powerlaw_params(soh_tr, vm_tr, eol_tr, anchor_tr)
    print(f"[HybridPred-Traj] Offline Train_578 curve-fit stats: {fit_stats}", flush=True)

    # Pre-build per-(cell, S) subsampled future trajectory observations (128 stratified points per valid cell/S)
    # for fast exact cell-equalized trajectory MSE in Stage 1 curve_loss & Stage 2 fine-tuning
    H_SUB = 128
    N_tr, n_S = soh_tr.shape[0], len(PREFIX_GRID)
    h_obs_arr = np.ones((N_tr, n_S, H_SUB), dtype=np.float32)
    d_obs_arr = np.zeros((N_tr, n_S, H_SUB), dtype=np.float32)
    m_obs_arr = np.zeros((N_tr, n_S, H_SUB), dtype=np.float32)
    valid_pairs: List[Tuple[int, int]] = []
    for i in range(N_tr):
        eol_i = int(min(eol_tr[i], soh_tr.shape[1]))
        for si, S in enumerate(PREFIX_GRID):
            rem = min(MAX_TARGET_LEN, eol_i - S)
            if rem < 2:
                continue
            vm = vm_tr[i, S : S + rem]
            idx = np.nonzero(vm)[0]
            if idx.size < 2:
                continue
            if idx.size > H_SUB:
                sel = idx[np.linspace(0, idx.size - 1, H_SUB).round().astype(np.int64)]
            else:
                sel = idx
            k = sel.size
            h_obs_arr[i, si, :k] = (sel + 1).astype(np.float32)
            d_obs_arr[i, si, :k] = (soh_tr[i, S + sel] - anchor_tr[i, si]).astype(np.float32)
            m_obs_arr[i, si, :k] = 1.0
            valid_pairs.append((i, si))

    tr_x_dev = torch.from_numpy(tr_x_norm).to(device)
    ab_gt_dev = torch.from_numpy(ab_gt).to(device)
    h_obs_dev = torch.from_numpy(h_obs_arr).to(device)
    d_obs_dev = torch.from_numpy(d_obs_arr).to(device)
    m_obs_dev = torch.from_numpy(m_obs_arr).to(device)
    s_grid_dev = torch.tensor(PREFIX_GRID, device=device, dtype=torch.float32)

    va_pinn16 = z["val_pinn16_cyc"].astype(np.float32)
    va_pinn_v = z["val_pinn_valid"].astype(bool)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"HybridPred_Traj_s{sd}_val_{va_tag}.npz"
        ckpt_path = runs_dir / f"HybridPred_Traj_s{sd}_ckpt.pt"
        log_path = runs_dir / f"HybridPred_Traj_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] HybridPred-Traj s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        model = HybridPredAttentionModel(n_tokens=tr_x_norm.shape[-1], d_tok=16, d_model=32, vdim=2, skip_connect=1).to(device)
        total_p = int(sum(p.numel() for p in model.parameters()))
        active_p = total_p

        gate = run_stage0_gates(
            model, tr_x_norm, ab_gt, va_sp, bundle["raw_r3_va"], va_pinn16, va_pinn_v, anchor_va, feat_mean, feat_std, device
        )
        print(
            f"  [STAGE0 PASS HybridPred-Traj s={sd}] tot={total_p:,} gn={gate['init_grad_norm']:.4f} causal={gate['causal_max_diff']:.2e}",
            flush=True,
        )

        set_all_seeds(sd)
        model = HybridPredAttentionModel(n_tokens=tr_x_norm.shape[-1], d_tok=16, d_model=32, vdim=2, skip_connect=1).to(device)
        rng = np.random.default_rng(sd)
        pairs_arr = np.asarray(valid_pairs, dtype=np.int64)
        n_pairs = len(valid_pairs)

        torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()

        # ---------- STAGE 1: Coarse parameter regression + curve MSE (official Cell 17) ----------
        opt1 = torch.optim.Adam(model.parameters(), lr=1e-3)
        w_mse = WeightedMSELoss()
        param_w = torch.tensor([1.0 / 32.0, 1.0], device=device)  # exact Cell 15 setting
        stage1_losses: List[float] = []
        for ep in range(1, args.epochs_stage1 + 1):
            model.train()
            perm = rng.permutation(n_pairs)
            ep_loss = 0.0
            n_st = 0
            for b0 in range(0, n_pairs, args.batch_size):
                idx_b = pairs_arr[perm[b0 : b0 + args.batch_size]]
                ci = torch.from_numpy(idx_b[:, 0]).to(device)
                si = torch.from_numpy(idx_b[:, 1]).to(device)
                xb = tr_x_dev[ci, si]
                gt_ab = ab_gt_dev[ci, si]
                a_p, b_p = model.forward_bounded_ab(xb)
                loss_ab = w_mse(torch.stack([a_p, b_p], dim=-1), gt_ab, param_w)
                dp = model.predict_delta_soh(xb, s_grid_dev[si], h_obs_dev[ci, si])
                mb = m_obs_dev[ci, si]
                cell_mse = (((dp - d_obs_dev[ci, si]) ** 2) * mb).sum(dim=-1) / mb.sum(dim=-1).clamp_min(1.0)
                loss = loss_ab + 5.0 * cell_mse.mean()
                opt1.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt1.step()
                ep_loss += float(loss.item())
                n_st += 1
            stage1_losses.append(ep_loss / max(n_st, 1))
            if ep == 1 or ep % 40 == 0 or ep == args.epochs_stage1:
                print(f"  [HybridPred Stage1 s={sd} ep={ep:3d}/{args.epochs_stage1}] loss={stage1_losses[-1]:.6f}", flush=True)

        # ---------- STAGE 2: End-to-end physics trajectory fine-tuning (official Cell 20-22) ----------
        model2 = copy.deepcopy(model)
        opt2 = torch.optim.Adam(model2.parameters(), lr=3e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs_stage2, eta_min=1e-5)

        best_val_mse = float("inf")
        best_ep = 0
        best_state = None
        pat = 0
        history: List[Dict[str, Any]] = []

        # Evaluate Stage 1 initialization as epoch 0 reference
        _, val_d0, _, _ = predict_full_grid(model2, va_x_norm, anchor_va, device)
        ev0 = evaluate_predictions_full({SEEDS[0]: val_d0, SEEDS[1]: val_d0}, va_sp, anchor_va)
        val_mse0 = float(ev0["pooled_by_seed"][sd]["overall"]["cell_change_mse"])
        best_val_mse = val_mse0
        best_state = {k: v.detach().cpu().clone() for k, v in model2.state_dict().items()}
        print(f"  [HybridPred Stage2 s={sd} ep=  0 (Stage1 init)] val_mse={val_mse0:.7f}", flush=True)

        for ep in range(1, args.epochs_stage2 + 1):
            model2.train()
            perm = rng.permutation(n_pairs)
            tr_mse_sum = 0.0
            n_st = 0
            for b0 in range(0, n_pairs, args.batch_size):
                idx_b = pairs_arr[perm[b0 : b0 + args.batch_size]]
                ci = torch.from_numpy(idx_b[:, 0]).to(device)
                si = torch.from_numpy(idx_b[:, 1]).to(device)
                xb = tr_x_dev[ci, si]
                dp = model2.predict_delta_soh(xb, s_grid_dev[si], h_obs_dev[ci, si])
                mb = m_obs_dev[ci, si]
                cell_mse = (((dp - d_obs_dev[ci, si]) ** 2) * mb).sum(dim=-1) / mb.sum(dim=-1).clamp_min(1.0)
                loss = cell_mse.mean()
                opt2.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model2.parameters(), 1.0)
                opt2.step()
                tr_mse_sum += float(loss.item())
                n_st += 1
            sched2.step()

            _, val_delta, _, _ = predict_full_grid(model2, va_x_norm, anchor_va, device)
            ev_ep = evaluate_predictions_full({SEEDS[0]: val_delta, SEEDS[1]: val_delta}, va_sp, anchor_va)
            val_cell_mse = float(ev_ep["pooled_by_seed"][sd]["overall"]["cell_change_mse"])
            rec = {
                "epoch": ep,
                "train_traj_mse": round(tr_mse_sum / max(n_st, 1), 7),
                "val_cell_chg_mse": round(val_cell_mse, 7),
            }
            history.append(rec)

            if val_cell_mse < best_val_mse:
                best_val_mse = val_cell_mse
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model2.state_dict().items()}
                pat = 0
            else:
                pat += 1

            if ep == 1 or ep % 25 == 0 or pat == args.early_stop or ep == args.epochs_stage2:
                print(
                    f"  [HybridPred Stage2 s={sd} ep={ep:3d}] tr_mse={rec['train_traj_mse']:.7f} | "
                    f"val_mse={val_cell_mse:.7f} (best={best_val_mse:.7f} @ep{best_ep}) pat={pat}/{args.early_stop}",
                    flush=True,
                )
            if pat >= args.early_stop:
                break

        train_sec = time.perf_counter() - t_start
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        assert best_state is not None
        model2.load_state_dict(best_state)
        raw_soh, delta_pred, inf_ms, inf_vram_mb = predict_full_grid(model2, va_x_norm, anchor_va, device)
        ev = evaluate_predictions_full({SEEDS[0]: delta_pred, SEEDS[1]: delta_pred}, va_sp, anchor_va)
        ov = ev["pooled_by_seed"][sd]["overall"]
        mds = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]

        post_gate = run_stage0_gates(
            model2, tr_x_norm, ab_gt, va_sp, bundle["raw_r3_va"], va_pinn16, va_pinn_v, anchor_va, feat_mean, feat_std, device
        )

        torch.save({
            "model": "HybridPred-Traj",
            "seed": sd,
            "best_epoch_stage2": best_ep,
            "epochs_stage1": args.epochs_stage1,
            "epochs_stage2_run": len(history),
            "state_dict": best_state,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "stage1_fit_stats": fit_stats,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)

        write_strict_json(log_path, {
            "model": "HybridPred-Traj",
            "seed": sd,
            "paper": "Nicolae, Sameer, Sun, Yan, Transactions on Machine Learning Research (TMLR), 2025",
            "official_repo": "https://github.com/nathan99sun/HybridPred",
            "official_commit": "e6dc239a50995b7dd494ef34095106d4a5b8e738",
            "total_params": total_p,
            "active_params": active_p,
            "stage1_fit_stats": fit_stats,
            "stage1_val_mse": round(val_mse0, 7),
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "train_sec": round(train_sec, 2),
            "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_total_ms": round(inf_ms, 2),
            "val_infer_peak_vram_mb": round(inf_vram_mb, 2),
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "causal_max_diff": post_gate["causal_max_diff"],
            "causal_status": "PASS",
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False,
            "history": history,
        })
        print(
            f"  [DONE HybridPred-Traj s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | best_ep={best_ep}/{len(history)} | "
            f"time={train_sec:.1f}s | causal={post_gate['causal_max_diff']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
