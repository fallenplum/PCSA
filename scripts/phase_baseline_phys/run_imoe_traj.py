#!/usr/bin/env python3
"""Phase Baseline-Phys: iMOE-Traj (Nature Communications, Vol. 17, Art. 2549, Feb. 2026).

Faithfully reproduces the core neural architecture of Tao et al., "Prediction of
second-life battery degradation trajectory using iMOE", Nature Communications,
Vol. 17, Art. 2549, Feb. 9, 2026 (DOI: 10.1038/s41467-026-69369-1).
Official Zenodo v1.2.0 archive: DOI 10.5281/zenodo.23296001
  File: terencetaothucb-Prediction-of-second-life-battery-degradation-trajectory-using-iMOE-9770136.zip
  SHA256: b9ef3788246e9101c7cdb5a734f8c7b4826871cbb73304be586f85fdc995528b

Exact preserved official architecture (iMOE/models/iMOE.py, 60 lines + exp/exp_forecasting.py):
  - num_experts=5 parallel Linear(seq_len=50, pred_len=36) experts (capacity_fc).
  - Noisy Top-k expert gating with learnable w_noise (5x5), top_k=2, alpha=10.0,
    and exact official decompostion_tp(logits):
      mask = x < kth_largest; softmax(x);
      output[mask] = alpha * log(x[mask] + 1);
      output[~mask] = alpha * (exp(x[~mask]) - 1);
      weights = softmax(output).
  - Exact official load-balancing diversity loss: cv_squared(gates.sum(0)).
  - Use-dependent bidirectional LSTM (input_size=4, hidden_size=64, bidirectional=True)
    concatenating [Degradation_trend, charge_current, discharge_current, Temperature]
    + Linear(128, 1) -> trajectory prediction.

Explicitly documented protocol adaptations for BatteryLife V10 (Train_578 -> VAL_183):
  1. Multi-chemistry voltage window: replaces fixed NCM [3.6, 4.15]V window with per-cell
     causal charging voltage-capacity increment Q_chg(V) resampled to 50 points strictly <= S
     (prevents LFP 2.5-3.65V cells from collapsing to all zeros).
  2. Missing relaxation segments: HUST (0.0% rest) and ISU_ILCC (9.9% rest) lack post-charge
     relaxation curves; combines official 6-d Q(V) features with masked 6-d relaxation features
     (zeroed + explicit rest-availability indicator when absent, generalizing iMOE's TPSL mode)
     plus cutoff state [a_S, S/100] (15-d routing features, standardized strictly on Train_578).
  3. Early-cycle 5000-step horizon: predicts 36 certified B3 horizon knots (h=1..5000) decoded
     by the certified B3 interpolation matrix M_B3 anchored at a_S (replaces sliding pred_len=50).
  4. Causal operating conditions: broadcasts causal static (charge_C, discharge_C, T_static)
     fitted/extracted strictly <= S across the 36 horizon knots (zero future leakage).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_baseline_pinn_lipm.run_pinn4soh_traj import set_all_seeds
from scripts.phase_intramamba.run_phase_intramamba import _compute_soh_loss
from scripts.phase_q1.run_phase_q1 import SEEDS, evaluate_predictions_full, precompute_cell_prefix_gram

SEQ_LEN_IMOE = 50
K_KNOTS = 36


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_skew_kurt(arr: np.ndarray) -> Tuple[float, float]:
    if arr.size < 3:
        return 0.0, 0.0
    m = float(np.mean(arr))
    s = float(np.std(arr))
    if s < 1e-8:
        return 0.0, 0.0
    z = (arr - m) / s
    sk = float(np.clip(np.mean(z ** 3), -10.0, 10.0))
    ku = float(np.clip(np.mean(z ** 4) - 3.0, -10.0, 20.0))
    return sk, ku


def extract_imoe_causal_inputs(
    sp: Dict[str, Any],
    im_x9: np.ndarray,         # [N, 100, 192, 9]
    im_step: np.ndarray,       # [N, 100, 192]  (0=chg, 1=rest, 2=dis, 3=pad)
    im_u_valid: np.ndarray,    # [N] bool
    temp_arr: np.ndarray,      # [N, 4] causal temp
    anchor: np.ndarray,        # [N, 4]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly causal iMOE inputs for all 4 prefixes S in {10, 25, 50, 100}.

    Returns:
      cap_inc  : [N, 4, 50]  charging capacity-increment curve Q(V) normalized to [0, Q/Q_nom]
      features : [N, 4, 15]  6 Q(V) stats + 6 masked relaxation stats + has_rest + a_S + S/100
      op_cond  : [N, 4, 3]   causal [charge_C, discharge_C, Temp_C]
    """
    R_arr = sp["R"].numpy()                         # [N, 100, 2, 2, 101]
    R_mask = sp["R_mask"].numpy().astype(bool)      # [N, 100, 2, 101]
    E_arr = sp["E"].numpy()                         # [N, 100, 8] (E[:,:,0]=cr_c, E[:,:,1]=cr_d)
    E_mask = sp["E_mask"].numpy().astype(bool)

    N = R_arr.shape[0]
    n_S = len(PREFIX_GRID)
    cap_inc = np.zeros((N, n_S, SEQ_LEN_IMOE), dtype=np.float32)
    features = np.zeros((N, n_S, 15), dtype=np.float32)
    op_cond = np.zeros((N, n_S, 3), dtype=np.float32)
    q_grid_101 = np.linspace(0.0, 1.0, 101, dtype=np.float64)

    for i in range(N):
        u_ok = bool(im_u_valid[i])
        for si, S in enumerate(PREFIX_GRID):
            # 1) Charging Q(V) capacity-increment curve strictly from latest valid cycle <= S
            valid_c = np.nonzero(R_mask[i, :S, 0].sum(axis=1) >= 10)[0]
            ci_50 = np.zeros(SEQ_LEN_IMOE, dtype=np.float64)
            v_norm_at_q20 = 0.0
            q_at_v10 = 0.0
            if valid_c.size > 0:
                c_last = int(valid_c[-1])
                m_c = R_mask[i, c_last, 0]
                v_c = R_arr[i, c_last, 0, 0, m_c].astype(np.float64)
                # Scale normalized q progress by actual causal charge capacity (Q/Q_nom) from x9 if available
                chg_pts = (im_step[i, c_last] == 0)
                if chg_pts.any():
                    q_scale = float(np.clip(np.max(im_x9[i, c_last, chg_pts, 3]), 0.05, 2.0))
                else:
                    q_scale = float(np.clip(anchor[i, si], 0.1, 1.5))
                q_c = q_grid_101[m_c] * q_scale

                # Invert monotone charging V(q) -> Q(V) on 50 uniform voltage points within causal [V_min, V_max]
                v_lo, v_hi = float(np.percentile(v_c, 2)), float(np.percentile(v_c, 98))
                if v_hi - v_lo > 1e-3:
                    order = np.argsort(v_c)
                    v_sorted = v_c[order]
                    q_sorted = np.maximum.accumulate(q_c[order])
                    v_tgt = np.linspace(v_lo, v_hi, SEQ_LEN_IMOE)
                    ci_50 = np.interp(v_tgt, v_sorted, q_sorted)
                    ci_50 = ci_50 - ci_50[0]
                    q_at_v10 = float(ci_50[min(5, SEQ_LEN_IMOE - 1)])
                    tgt_q = q_at_v10 + 0.2 * max(float(ci_50[-1]), 0.1)
                    hit = np.argmax(ci_50 >= tgt_q)
                    v_norm_at_q20 = float(hit) / float(SEQ_LEN_IMOE - 1) if hit > 0 else 1.0
                else:
                    ci_50 = np.linspace(0.0, q_scale, SEQ_LEN_IMOE)
                    q_at_v10 = float(ci_50[5])
                    v_norm_at_q20 = 0.2

            cap_inc[i, si] = ci_50.astype(np.float32)
            ci_sk, _ = _safe_skew_kurt(ci_50)
            qv_feats = [
                float(np.mean(ci_50)),
                ci_sk,
                float(np.max(ci_50)),
                float(np.var(ci_50)),
                q_at_v10,
                v_norm_at_q20,
            ]

            # 2) Relaxation voltage statistics strictly <= S (masked to 0 if no rest segment, e.g. HUST)
            rest_feats = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            has_rest = 0.0
            rest_cycs = np.nonzero((im_step[i, :S] == 1).sum(axis=1) >= 3)[0]
            if rest_cycs.size > 0 and u_ok:
                c_r = int(rest_cycs[-1])
                rm = (im_step[i, c_r] == 1)
                v_rel = (im_x9[i, c_r, rm, 1] + im_x9[i, c_r, rm, 4]).astype(np.float64)
                if np.all(np.isfinite(v_rel)) and v_rel.size >= 3:
                    r_sk, r_ku = _safe_skew_kurt(v_rel)
                    rest_feats = [
                        float(np.mean(v_rel)),
                        r_sk,
                        float(np.max(v_rel)),
                        float(np.min(v_rel)),
                        float(np.var(v_rel)),
                        r_ku,
                    ]
                    has_rest = 1.0

            features[i, si] = np.array(
                qv_feats + rest_feats + [has_rest, float(anchor[i, si]), float(S) / 100.0],
                dtype=np.float32,
            )

            # 3) Strictly causal operating conditions [charge_C, discharge_C, Temp_C]
            mc = E_mask[i, :S, 0]
            md = E_mask[i, :S, 1]
            c_rate_chg = float(np.median(E_arr[i, :S, 0][mc])) if mc.any() else 1.0
            c_rate_dis = float(np.median(E_arr[i, :S, 1][md])) if md.any() else 1.0
            t_c = float(temp_arr[i, si]) if np.isfinite(temp_arr[i, si]) else 25.0
            op_cond[i, si] = [c_rate_chg, c_rate_dis, t_c]

    return (
        np.nan_to_num(cap_inc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        np.nan_to_num(op_cond, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
    )


# ==============================================================================
# Official iMOE Architecture (iMOE/models/iMOE.py:L9-60 + exp_forecasting.py:L18-22)
# ==============================================================================
def cv_squared(x: torch.Tensor) -> torch.Tensor:
    """Exact official load-balancing diversity loss from exp/exp_forecasting.py:L18-22."""
    eps = 1e-10
    if x.shape[0] == 1:
        return torch.tensor(0.0, device=x.device, dtype=x.dtype)
    return x.float().var() / (x.float().mean() ** 2 + eps)


class OfficialIMOE(nn.Module):
    """Exact official iMOE Model from iMOE/models/iMOE.py (Zenodo v1.2.0, Nature Comms 2026)."""

    def __init__(
        self,
        seq_len: int = SEQ_LEN_IMOE,
        pred_len: int = K_KNOTS,
        input_dim: int = 15,
        num_experts: int = 5,
        top_k: int = 2,
        alpha: float = 10.0,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.capacity_fc = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(num_experts)])
        self.features_fc = nn.Linear(input_dim, num_experts)
        self.softmax = nn.Softmax(dim=1)
        self.top_k = top_k
        self.alpha = alpha
        self.w_noise = nn.Parameter(torch.zeros(num_experts, num_experts), requires_grad=True)
        self.softplus = nn.Softplus()
        self.noise_epsilon = 1e-5
        self.lstm = nn.LSTM(input_size=4, hidden_size=hidden_dim, batch_first=True, bidirectional=True)
        self.fc_final = nn.Linear(2 * hidden_dim, 1)

    def decompostion_tp(self, x: torch.Tensor) -> torch.Tensor:
        """Exact official Top-k exponential/logarithmic decomposition (iMOE.py:L27-35)."""
        output = torch.zeros_like(x)
        kth_largest_val, _ = torch.kthvalue(x, self.num_experts - self.top_k + 1, dim=1)
        kth_largest_mat = kth_largest_val.unsqueeze(1).expand(-1, self.num_experts)
        mask = x < kth_largest_mat
        x = self.softmax(x)
        output[mask] = self.alpha * torch.log(x[mask] + 1.0)
        output[~mask] = self.alpha * (torch.exp(x[~mask]) - 1.0)
        return output

    def forward(
        self,
        capacity_increment: torch.Tensor,  # [B, 50]
        features: torch.Tensor,            # [B, input_dim]
        charge_current: torch.Tensor,      # [B, pred_len]
        discharge_current: torch.Tensor,   # [B, pred_len]
        temperature: torch.Tensor,         # [B, pred_len]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outs = [fc(capacity_increment) for fc in self.capacity_fc]
        clean_logits = self.features_fc(features)
        if self.training:
            raw_noise_stddev = clean_logits @ self.w_noise
            noise_stddev = self.softplus(raw_noise_stddev) + self.noise_epsilon
            logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
        else:
            logits = clean_logits
        weights = self.decompostion_tp(logits)
        weights = self.softmax(weights)

        degradation_trend = torch.zeros_like(outs[0])
        for i in range(self.num_experts):
            degradation_trend = degradation_trend + weights[:, i].unsqueeze(1) * outs[i]

        lstm_input = torch.cat(
            [
                degradation_trend.unsqueeze(2),
                charge_current.unsqueeze(2),
                discharge_current.unsqueeze(2),
                temperature.unsqueeze(2),
            ],
            dim=2,
        )
        lstm_out, _ = self.lstm(lstm_input)
        final_output = self.fc_final(lstm_out).squeeze(-1)  # [B, pred_len]
        return final_output, weights


@torch.no_grad()
def predict_full_grid(
    model: OfficialIMOE,
    cap_inc: np.ndarray,     # [N, 4, 50]
    feat_norm: np.ndarray,   # [N, 4, 15]
    op_norm: np.ndarray,     # [N, 4, 3]
    anchor: np.ndarray,      # [N, 4]
    M_B3_dev: torch.Tensor,  # [5000, 36]
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    N, n_S, _ = cap_inc.shape

    def _run_prefix(si: int, n_lim: int) -> torch.Tensor:
        ci_t = torch.from_numpy(cap_inc[:n_lim, si, :]).to(device)
        ft_t = torch.from_numpy(feat_norm[:n_lim, si, :]).to(device)
        op_t = torch.from_numpy(op_norm[:n_lim, si, :]).to(device)
        chg = op_t[:, 0:1].expand(-1, K_KNOTS)
        dis = op_t[:, 1:2].expand(-1, K_KNOTS)
        tmp = op_t[:, 2:3].expand(-1, K_KNOTS)
        knots, _ = model(ci_t, ft_t, chg, dis, tmp)
        return knots @ M_B3_dev

    _ = _run_prefix(0, min(8, N))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    delta_pred = np.zeros((N, n_S, MAX_TARGET_LEN), dtype=np.float32)
    for si in range(n_S):
        delta_pred[:, si, :] = _run_prefix(si, N).cpu().numpy()

    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    raw_soh = (anchor[:, :, None].astype(np.float32) + delta_pred).astype(np.float32)
    return raw_soh, delta_pred, inf_ms, inf_vram_mb


def run_stage0_gates(
    model: OfficialIMOE,
    tr_ci: np.ndarray,
    tr_ft: np.ndarray,
    tr_op: np.ndarray,
    gram_dev: Dict[str, Any],
    va_sp: Dict[str, Any],
    va_x9: np.ndarray,
    va_step: np.ndarray,
    va_u_valid: np.ndarray,
    va_temp: np.ndarray,
    anchor_va: np.ndarray,
    ft_mean: np.ndarray,
    ft_std: np.ndarray,
    op_mean: np.ndarray,
    op_std: np.ndarray,
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    model.train()
    B = 32
    ci_t = torch.from_numpy(tr_ci[:B, 0, :]).to(device)
    ft_t = torch.from_numpy(tr_ft[:B, 0, :]).to(device)
    op_t = torch.from_numpy(tr_op[:B, 0, :]).to(device)
    knots, gates = model(
        ci_t, ft_t,
        op_t[:, 0:1].expand(-1, K_KNOTS),
        op_t[:, 1:2].expand(-1, K_KNOTS),
        op_t[:, 2:3].expand(-1, K_KNOTS),
    )
    ci_idx = torch.arange(B, device=device)
    si_idx = torch.zeros(B, dtype=torch.long, device=device)
    loss = _compute_soh_loss(knots, gram_dev, ci_idx, si_idx) + 0.05 * cv_squared(gates.sum(0))
    model.zero_grad()
    loss.backward()

    gn_exp = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.capacity_fc.parameters() if p.grad is not None)).item())
    gn_gate = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in [model.features_fc.weight, model.features_fc.bias, model.w_noise] if p.grad is not None)).item())
    gn_lstm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.lstm.parameters() if p.grad is not None)).item())
    assert math.isfinite(gn_exp) and gn_exp > 0.0
    assert math.isfinite(gn_gate) and gn_gate > 0.0
    assert math.isfinite(gn_lstm) and gn_lstm > 0.0
    model.zero_grad()

    # Causality gate: perturb c > S across R, E, intramamba x9/step and re-extract
    model.eval()
    rng = np.random.default_rng(1234)
    max_diff = 0.0
    sub = 24
    sp_sub_orig = {
        "R": va_sp["R"][:sub].clone(),
        "R_mask": va_sp["R_mask"][:sub].clone(),
        "E": va_sp["E"][:sub].clone(),
        "E_mask": va_sp["E_mask"][:sub].clone(),
    }
    ci_o, ft_o, op_o = extract_imoe_causal_inputs(sp_sub_orig, va_x9[:sub], va_step[:sub], va_u_valid[:sub], va_temp[:sub], anchor_va[:sub])
    ft_o = np.clip((ft_o - ft_mean) / ft_std, -5.0, 5.0).astype(np.float32)
    op_o = np.clip((op_o - op_mean) / op_std, -5.0, 5.0).astype(np.float32)

    for si, S in enumerate(PREFIX_GRID):
        sp_pert = {k: v.clone() for k, v in sp_sub_orig.items()}
        sp_pert["R"][:, S:] = torch.from_numpy(rng.normal(0.0, 5.0, size=tuple(sp_pert["R"][:, S:].shape)).astype(np.float32))
        sp_pert["E"][:, S:] = torch.from_numpy(rng.normal(0.0, 5.0, size=tuple(sp_pert["E"][:, S:].shape)).astype(np.float32))
        x9_p = va_x9[:sub].copy()
        x9_p[:, S:] = rng.normal(0.0, 5.0, size=x9_p[:, S:].shape).astype(np.float32)
        st_p = va_step[:sub].copy()
        st_p[:, S:] = rng.integers(0, 4, size=st_p[:, S:].shape, dtype=st_p.dtype)

        ci_p, ft_p, op_p = extract_imoe_causal_inputs(sp_pert, x9_p, st_p, va_u_valid[:sub], va_temp[:sub], anchor_va[:sub])
        ft_p = np.clip((ft_p - ft_mean) / ft_std, -5.0, 5.0).astype(np.float32)
        op_p = np.clip((op_p - op_mean) / op_std, -5.0, 5.0).astype(np.float32)

        with torch.no_grad():
            def _fwd(ci_a: np.ndarray, ft_a: np.ndarray, op_a: np.ndarray) -> torch.Tensor:
                ot = torch.from_numpy(op_a[:, si, :]).to(device)
                kn, _ = model(
                    torch.from_numpy(ci_a[:, si, :]).to(device),
                    torch.from_numpy(ft_a[:, si, :]).to(device),
                    ot[:, 0:1].expand(-1, K_KNOTS),
                    ot[:, 1:2].expand(-1, K_KNOTS),
                    ot[:, 2:3].expand(-1, K_KNOTS),
                )
                return kn @ M_B3_dev

            d = float((_fwd(ci_o, ft_o, op_o) - _fwd(ci_p, ft_p, op_p)).abs().max().item())
            max_diff = max(max_diff, d)

    assert max_diff < 1e-6, f"iMOE-Traj causality failed: {max_diff}"
    return {
        "gate_pass": True,
        "init_grad_norm_experts": round(gn_exp, 6),
        "init_grad_norm_gate": round(gn_gate, 6),
        "init_grad_norm_lstm": round(gn_lstm, 6),
        "causal_max_diff": max_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train iMOE-Traj (Nature Communications 2026)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--intramamba-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--temp-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_phys")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--early-stop", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--diverloss", type=float, default=0.05)
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[iMOE-Traj] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}", flush=True)

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]

    im = np.load(args.intramamba_cache, allow_pickle=False)
    assert bool(im["test_accessed"][0]) is False
    assert str(im["train_ordered_id_sha256"][0]) == tr_sha
    assert str(im["val_ordered_id_sha256"][0]) == va_sha

    tc = np.load(args.temp_cache, allow_pickle=False)
    assert bool(tc["test_accessed"][0]) is False
    tr_temp = tc["train_temp"].astype(np.float32)
    va_temp = tc["val_temp"].astype(np.float32)

    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)

    print("[iMOE-Traj] Extracting strictly causal charging Q(V) + masked relaxation + op conditions...", flush=True)
    tr_ci, tr_ft_raw, tr_op_raw = extract_imoe_causal_inputs(
        tr_sp, im["train_x9"], im["train_step_id"], im["train_u_init_valid"], tr_temp, anchor_tr
    )
    va_ci, va_ft_raw, va_op_raw = extract_imoe_causal_inputs(
        va_sp, im["val_x9"], im["val_step_id"], im["val_u_init_valid"], va_temp, anchor_va
    )

    # Fit standardizers strictly on Train_578
    ft_flat = tr_ft_raw.reshape(-1, tr_ft_raw.shape[-1]).astype(np.float64)
    ft_mean = np.mean(ft_flat, axis=0).astype(np.float32)
    ft_std = np.where(np.std(ft_flat, axis=0) < 1e-6, 1.0, np.std(ft_flat, axis=0)).astype(np.float32)
    tr_ft = np.clip((tr_ft_raw - ft_mean) / ft_std, -5.0, 5.0).astype(np.float32)
    va_ft = np.clip((va_ft_raw - ft_mean) / ft_std, -5.0, 5.0).astype(np.float32)

    op_flat = tr_op_raw.reshape(-1, tr_op_raw.shape[-1]).astype(np.float64)
    op_mean = np.mean(op_flat, axis=0).astype(np.float32)
    op_std = np.where(np.std(op_flat, axis=0) < 1e-6, 1.0, np.std(op_flat, axis=0)).astype(np.float32)
    tr_op = np.clip((tr_op_raw - op_mean) / op_std, -5.0, 5.0).astype(np.float32)
    va_op = np.clip((va_op_raw - op_mean) / op_std, -5.0, 5.0).astype(np.float32)

    M_B3 = build_b3_interp_matrix_fp64()
    M_B3_dev = torch.from_numpy(M_B3.astype(np.float32)).to(device)
    gram_dev = precompute_cell_prefix_gram(bundle, torch.from_numpy(anchor_tr).float(), M_B3_dev, device)

    # Valid (cell, S) pairs with >= 2 valid future labels
    n_pts_np = gram_dev["n_pts"].detach().cpu().numpy()
    valid_pairs = np.argwhere(n_pts_np >= 2.0).astype(np.int64)
    print(f"[iMOE-Traj] Valid (cell, S) training pairs: {len(valid_pairs)}", flush=True)

    tr_ci_dev = torch.from_numpy(tr_ci).to(device)
    tr_ft_dev = torch.from_numpy(tr_ft).to(device)
    tr_op_dev = torch.from_numpy(tr_op).to(device)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"iMOE_Traj_s{sd}_val_{va_tag}.npz"
        ckpt_path = runs_dir / f"iMOE_Traj_s{sd}_ckpt.pt"
        log_path = runs_dir / f"iMOE_Traj_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] iMOE-Traj s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        model = OfficialIMOE(
            seq_len=SEQ_LEN_IMOE, pred_len=K_KNOTS, input_dim=tr_ft.shape[-1],
            num_experts=5, top_k=2, alpha=10.0, hidden_dim=64,
        ).to(device)
        total_p = int(sum(p.numel() for p in model.parameters()))
        active_p = total_p

        gate = run_stage0_gates(
            model, tr_ci, tr_ft, tr_op, gram_dev,
            va_sp, im["val_x9"], im["val_step_id"], im["val_u_init_valid"], va_temp,
            anchor_va, ft_mean, ft_std, op_mean, op_std, M_B3_dev, device,
        )
        print(
            f"  [STAGE0 PASS iMOE-Traj s={sd}] tot={total_p:,} gn_exp={gate['init_grad_norm_experts']:.4f} "
            f"gn_gate={gate['init_grad_norm_gate']:.4f} gn_lstm={gate['init_grad_norm_lstm']:.4f} "
            f"causal={gate['causal_max_diff']:.2e}",
            flush=True,
        )

        set_all_seeds(sd)
        model = OfficialIMOE(
            seq_len=SEQ_LEN_IMOE, pred_len=K_KNOTS, input_dim=tr_ft.shape[-1],
            num_experts=5, top_k=2, alpha=10.0, hidden_dim=64,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

        rng = np.random.default_rng(sd)
        n_pairs = len(valid_pairs)
        best_val_mse = float("inf")
        best_ep = 0
        best_state = None
        pat = 0
        history: List[Dict[str, Any]] = []

        torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = rng.permutation(n_pairs)
            l_main_sum = l_div_sum = 0.0
            n_st = 0
            for b0 in range(0, n_pairs, args.batch_size):
                idx_b = valid_pairs[perm[b0 : b0 + args.batch_size]]
                ci = torch.from_numpy(idx_b[:, 0]).to(device)
                si = torch.from_numpy(idx_b[:, 1]).to(device)
                ci_in = tr_ci_dev[ci, si]
                ft_in = tr_ft_dev[ci, si]
                op_in = tr_op_dev[ci, si]

                knots, gates = model(
                    ci_in, ft_in,
                    op_in[:, 0:1].expand(-1, K_KNOTS),
                    op_in[:, 1:2].expand(-1, K_KNOTS),
                    op_in[:, 2:3].expand(-1, K_KNOTS),
                )
                l_main = _compute_soh_loss(knots, gram_dev, ci, si)
                l_div = cv_squared(gates.sum(0))
                loss = l_main + args.diverloss * l_div

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                l_main_sum += float(l_main.item())
                l_div_sum += float(l_div.item())
                n_st += 1

            sched.step()

            _, val_delta, _, _ = predict_full_grid(model, va_ci, va_ft, va_op, anchor_va, M_B3_dev, device)
            ev_ep = evaluate_predictions_full({SEEDS[0]: val_delta, SEEDS[1]: val_delta}, va_sp, anchor_va)
            val_cell_mse = float(ev_ep["pooled_by_seed"][sd]["overall"]["cell_change_mse"])
            rec = {
                "epoch": ep,
                "l_main": round(l_main_sum / max(n_st, 1), 7),
                "l_div": round(l_div_sum / max(n_st, 1), 6),
                "val_cell_chg_mse": round(val_cell_mse, 7),
            }
            history.append(rec)

            if val_cell_mse < best_val_mse:
                best_val_mse = val_cell_mse
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1

            if ep == 1 or ep % 25 == 0 or pat == args.early_stop or ep == args.epochs:
                print(
                    f"  [iMOE-Traj s={sd} ep={ep:3d}] L_main={rec['l_main']:.7f} L_div={rec['l_div']:.4f} | "
                    f"val_mse={val_cell_mse:.7f} (best={best_val_mse:.7f} @ep{best_ep}) pat={pat}/{args.early_stop}",
                    flush=True,
                )
            if pat >= args.early_stop:
                break

        train_sec = time.perf_counter() - t_start
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        assert best_state is not None
        model.load_state_dict(best_state)
        raw_soh, delta_pred, inf_ms, inf_vram_mb = predict_full_grid(model, va_ci, va_ft, va_op, anchor_va, M_B3_dev, device)
        ev = evaluate_predictions_full({SEEDS[0]: delta_pred, SEEDS[1]: delta_pred}, va_sp, anchor_va)
        ov = ev["pooled_by_seed"][sd]["overall"]
        mds = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]

        # Record expert routing load on VAL_183
        model.eval()
        with torch.no_grad():
            g_list = []
            for si in range(len(PREFIX_GRID)):
                ot = torch.from_numpy(va_op[:, si, :]).to(device)
                _, g_s = model(
                    torch.from_numpy(va_ci[:, si, :]).to(device),
                    torch.from_numpy(va_ft[:, si, :]).to(device),
                    ot[:, 0:1].expand(-1, K_KNOTS),
                    ot[:, 1:2].expand(-1, K_KNOTS),
                    ot[:, 2:3].expand(-1, K_KNOTS),
                )
                g_list.append(g_s.cpu().numpy())
            mean_expert_weights = [round(float(x), 4) for x in np.concatenate(g_list, axis=0).mean(axis=0)]

        post_gate = run_stage0_gates(
            model, tr_ci, tr_ft, tr_op, gram_dev,
            va_sp, im["val_x9"], im["val_step_id"], im["val_u_init_valid"], va_temp,
            anchor_va, ft_mean, ft_std, op_mean, op_std, M_B3_dev, device,
        )

        torch.save({
            "model": "iMOE-Traj",
            "seed": sd,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "state_dict": best_state,
            "ft_mean": ft_mean,
            "ft_std": ft_std,
            "op_mean": op_mean,
            "op_std": op_std,
            "val_mean_expert_weights": mean_expert_weights,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)

        write_strict_json(log_path, {
            "model": "iMOE-Traj",
            "seed": sd,
            "paper": "Tao et al., Nature Communications, Vol. 17, Art. 2549, Feb. 2026",
            "doi": "10.1038/s41467-026-69369-1",
            "official_zenodo_doi": "10.5281/zenodo.23296001",
            "official_zip_sha256": "b9ef3788246e9101c7cdb5a734f8c7b4826871cbb73304be586f85fdc995528b",
            "total_params": total_p,
            "active_params": active_p,
            "val_mean_expert_weights": mean_expert_weights,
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
            f"  [DONE iMOE-Traj s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | experts={mean_expert_weights} | "
            f"best_ep={best_ep}/{len(history)} | time={train_sec:.1f}s | causal={post_gate['causal_max_diff']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
