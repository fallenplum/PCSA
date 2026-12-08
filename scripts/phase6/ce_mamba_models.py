"""Phase 6 Section 2-4 Formal CE-Mamba Dual-Stream Architecture & Ablation Matrix.

Arms:
  - CE0          : Calibration-only (inherits C2-EndpointRepeat shared nonlinear endpoint repr,
                   plus detached VRCSS bin-proportion calibration head; frozen for Evolution Stream).
  - CE1          : Calibration (frozen) + Evolution (S1-FUSE intra-cycle R encoder + native unmodified
                   Mamba2 cross-cycle encoder), NO centering, NO bound, NO gating.
  - CE2          : CE1 + soft zero-mean residual regularization grouped by Dataset x Prefix x Horizon.
  - CE3          : CE2 + bounded residual readout + 4-DOF prefix-conditioned gate beta(S).
  - CE4          : CE3 + VRCSS physical state space (bin calibration + bounded bin residual +
                   deterministic sum SOH_hat = sum_k q_hat_k + VRCSS bin supervision).
  - CE4-Pool     : Replace cross-cycle Mamba2 with param-matched unordered per-cycle Residual MLP + mean-pool.
  - CE4-NoPhysics: Keep all CE4 inputs & approx params (±2%), remove VRCSS deterministic bin readout & L_bin.

Strict Redlines:
  - Mamba2 internal Δ/A/B/C strictly unmodified (dt_inject=None).
  - NO Group B unstable diffs, NO Flow/ODE, NO fixed knee.
  - Legal physical anchor boundary: ΔSOH(0) = 0 -> SOH_hat(S) = a_S identically.
  - Source training Evolution targets use GroupKFold(aging_condition_id) OOF calibration baseline (stop-grad).
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.models import DeltaModulatedMamba2
from scripts.phase6.common import (
    C2SeqPoolNet,
    D_SEQ,
    H_PHI,
    HORIZON_BUCKETS,
    K_BINS,
    PREFIX_GRID,
    fit_transform_r_base_local,
    fit_transform_seq_v3_100_local,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed, sinusoid

CE_ARMS: Tuple[str, ...] = (
    "CE0",
    "CE1",
    "CE2",
    "CE3",
    "CE4",
    "CE4-Pool",
    "CE4-NoPhysics",
)

R_SCALAR_MAX = 0.25
R_BIN_MAX = 0.08
LAMBDA_CENTER = 0.05
LAMBDA_BIN = 4.0

CAL_STEPS = 400
CAL_LR = 3e-3
CAL_WD = 1.0
CAL_PROP_LR = 2e-3
CAL_PROP_WD = 1e-4

EVO_EPOCHS = 65
EVO_BATCH = 64
EVO_LR = 1e-3
EVO_WD = 0.05


# ---------------------------------------------------------------------------
# 1. Calibration Stream (CE0) with Optional Detached VRCSS Proportion Head
# ---------------------------------------------------------------------------

class CalibrationStream(nn.Module):
    """Calibration Stream built directly on C2-EndpointRepeat shared nonlinear endpoint repr."""

    def __init__(self, d_r3: int = 78, d_step: int = 24, d_seq: int = D_SEQ, h_phi: int = H_PHI, hidden_dim: int = 64, k_knots: int = 36, k_bins: int = K_BINS) -> None:
        super().__init__()
        self.core = C2SeqPoolNet(d_c1=d_r3, d_step=d_step, d_seq=d_seq, h_phi=h_phi, hidden_dim=hidden_dim, k_knots=k_knots)
        # Split head into hidden representation + scalar knot projection + detached VRCSS bin-proportion shift head
        self.k_bins = int(k_bins)
        self.k_knots = int(k_knots)
        self.vrcss_prop_head = nn.Sequential(
            nn.Linear(hidden_dim + k_bins, 64),
            nn.GELU(),
            nn.Linear(64, k_knots * k_bins),
        )
        with torch.no_grad():
            nn.init.normal_(self.vrcss_prop_head[-1].weight, std=1e-3)
            self.vrcss_prop_head[-1].bias.zero_()

    def forward_endpoint_knots(
        self,
        x_r3: torch.Tensor,      # [B, 78]
        x_v3: torch.Tensor,      # [B, 24]
        m_v3: torch.Tensor,      # [B] bool
        x_vS: torch.Tensor,      # [B, 24]
        m_vS: torch.Tensor,      # [B] bool
        S: int,
        p_obs: Optional[torch.Tensor] = None,  # [B, 8]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        L_S = int(S) - 2
        n_init = float(L_S // 2)
        n_late = float(L_S - (L_S // 2))
        z_end = self.core.encode_seq_steps(torch.stack([x_v3, x_vS], dim=1))  # [B, 2, 16]
        w0 = (n_init * m_v3.to(z_end.dtype)).unsqueeze(-1)
        w1 = (n_late * m_vS.to(z_end.dtype)).unsqueeze(-1)
        denom = (w0 + w1).clamp_min(1.0)
        pooled = (z_end[:, 0, :] * w0 + z_end[:, 1, :] * w1) / denom
        h_seq = self.core.seq_norm(pooled) / math.sqrt(float(self.core.d_seq))
        inp = torch.cat([x_r3, h_seq], dim=1)
        h_hid = F.gelu(self.core.head[0](inp))
        k_scalar = self.core.head[2](h_hid)  # [B, 36]
        if p_obs is None:
            return k_scalar, None
        # Detached scalar hidden state ensures VRCSS proportion head NEVER degrades scalar calibration!
        bin_logits = self.vrcss_prop_head(torch.cat([h_hid.detach(), p_obs], dim=-1))
        return k_scalar, bin_logits.view(-1, self.k_knots, self.k_bins)


def _eval_calibration_outputs(
    cal_net: CalibrationStream,
    X_r3: torch.Tensor,     # [N, 4, 78]
    X_seq: torch.Tensor,    # [N, 98, 24]
    m_seq: torch.Tensor,    # [N, 98]
    a_anchor: torch.Tensor, # [N, 4]
    p_obs: torch.Tensor,    # [N, 4, 8]
    M_B3_dev: torch.Tensor, # [36, 5000]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return full predictions (delta_SOH [N, 4, 5000], SOH_cal [N, 4, 5000], q_cal [N, 4, 5000, 8])."""
    cal_net.eval()
    N = X_r3.shape[0]
    deltas, sohs, qs = [], [], []
    with torch.no_grad():
        for si, S in enumerate(PREFIX_GRID):
            k_s, k_bin = cal_net.forward_endpoint_knots(
                X_r3[:, si, :],
                X_seq[:, 0, :], m_seq[:, 0],
                X_seq[:, S - 3, :], m_seq[:, S - 3],
                S,
                p_obs=p_obs[:, si, :],
            )
            d_s = k_s @ M_B3_dev  # [N, 5000]
            soh_s = a_anchor[:, si : si + 1] + d_s
            logit_shift = torch.einsum("nkb,kh->nhb", k_bin, M_B3_dev)  # [N, 5000, 8]
            base_logits = torch.log(p_obs[:, si, :].clamp_min(1e-4))[:, None, :]
            p_h = torch.softmax(base_logits + logit_shift, dim=-1)
            q_s = p_h * torch.clamp_min(soh_s, 0.0).unsqueeze(-1)
            deltas.append(d_s)
            sohs.append(soh_s)
            qs.append(q_s)
    return torch.stack(deltas, dim=1), torch.stack(sohs, dim=1), torch.stack(qs, dim=1)


def _build_supervision_masks(
    soh_target: torch.Tensor,   # [N, 5000]
    soh_valid: torch.Tensor,    # [N, 5000] bool
    vrcss_valid: torch.Tensor,  # [N, 5000] bool
    a_anchor: torch.Tensor,     # [N, 4]
    q_future: torch.Tensor,     # [N, 5000, 8]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct [N, 4, 5000] horizon-indexed future targets & masks aligned to c = S + h."""
    N = soh_target.shape[0]
    dev = soh_target.device
    tgt_delta = torch.zeros((N, 4, MAX_TARGET_LEN), dtype=torch.float32, device=dev)
    tgt_soh = torch.zeros((N, 4, MAX_TARGET_LEN), dtype=torch.float32, device=dev)
    mask_soh = torch.zeros((N, 4, MAX_TARGET_LEN), dtype=torch.bool, device=dev)
    tgt_q = torch.zeros((N, 4, MAX_TARGET_LEN, K_BINS), dtype=torch.float32, device=dev)
    mask_q = torch.zeros((N, 4, MAX_TARGET_LEN), dtype=torch.bool, device=dev)

    q_sum = q_future.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    p_true = q_future / q_sum
    for si, S in enumerate(PREFIX_GRID):
        H_len = MAX_TARGET_LEN - S
        tgt_soh[:, si, :H_len] = soh_target[:, S:]
        tgt_delta[:, si, :H_len] = soh_target[:, S:] - a_anchor[:, si : si + 1]
        mask_soh[:, si, :H_len] = soh_valid[:, S:]
        # Enforce x_target label consistency: sum_k tgt_q[..., k] == soh_target on vrcss_future_valid points
        tgt_q[:, si, :H_len, :] = p_true[:, S:, :] * soh_target[:, S:].unsqueeze(-1)
        mask_q[:, si, :H_len] = vrcss_valid[:, S:]
    return tgt_delta, tgt_soh, mask_soh, (tgt_q, mask_q)


def train_calibration_stream(
    X_r3: torch.Tensor,        # [N, 4, 78]
    X_seq: torch.Tensor,       # [N, 98, 24]
    m_seq: torch.Tensor,       # [N, 98]
    a_anchor: torch.Tensor,    # [N, 4]
    p_obs: torch.Tensor,       # [N, 4, 8]
    soh_target: torch.Tensor,  # [N, 5000]
    soh_valid: torch.Tensor,   # [N, 5000]
    q_future: torch.Tensor,    # [N, 5000, 8]
    vrcss_valid: torch.Tensor, # [N, 5000]
    M_B3_dev: torch.Tensor,    # [36, 5000]
    *,
    seed: int = 42,
    steps: int = CAL_STEPS,
    lr: float = CAL_LR,
    weight_decay: float = CAL_WD,
) -> CalibrationStream:
    """Train CalibrationStream (exact C2-EndpointRepeat scalar head + detached VRCSS bin-proportion head)."""
    dev = X_r3.device
    with isolated_cpu_seed(seed):
        net = CalibrationStream()
    net = net.to(dev)

    # Precompute compact Gram matrices (identical algebraic loss to Phase 5-0 Stage 2!)
    N = X_r3.shape[0]
    K = M_B3_dev.shape[0]
    G_list, r_list = [], []
    total_pts = 0
    for si, S in enumerate(PREFIX_GRID):
        H_len = MAX_TARGET_LEN - S
        m_s = soh_valid[:, S:]  # [N, H_len]
        y_s = torch.where(m_s, soh_target[:, S:] - a_anchor[:, si : si + 1], 0.0)
        M_sub = M_B3_dev[:, :H_len]  # [36, H_len]
        r_s = y_s @ M_sub.T  # [N, 36]
        G_s = torch.einsum("nh,kh,jh->nkj", m_s.float(), M_sub, M_sub)
        G_list.append(G_s)
        r_list.append(r_s)
        total_pts += int(m_s.sum().item())
    G_all = torch.stack(G_list, dim=1)  # [N, 4, 36, 36]
    r_all = torch.stack(r_list, dim=1)  # [N, 4, 36]
    scale = 1.0 / max(float(total_pts), 1.0)

    # Stage A: Scalar calibration head (exact parity with C2-EndpointRepeat: lr=3e-3, WD=1.0)
    scalar_params = list(net.core.parameters())
    opt1 = torch.optim.AdamW(scalar_params, lr=float(lr), weight_decay=float(weight_decay))
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps, eta_min=1e-4)
    net.train()
    for _ in range(steps):
        opt1.zero_grad(set_to_none=True)
        ks = []
        for si, S in enumerate(PREFIX_GRID):
            k_s, _ = net.forward_endpoint_knots(
                X_r3[:, si, :],
                X_seq[:, 0, :], m_seq[:, 0],
                X_seq[:, S - 3, :], m_seq[:, S - 3],
                S, p_obs=None,
            )
            ks.append(k_s)
        k_st = torch.stack(ks, dim=1)  # [N, 4, 36]
        quad = (k_st.unsqueeze(2) @ G_all @ k_st.unsqueeze(3)).sum() * scale
        lin = -2.0 * (k_st * r_all).sum() * scale
        loss = quad + lin
        loss.backward()
        torch.nn.utils.clip_grad_norm_(scalar_params, 1.0)
        opt1.step()
        sched1.step()

    # Stage B: Train detached VRCSS bin-proportion head against observed future bin proportions
    # Compute true proportions p_true on vrcss_valid points
    v_sum = q_future.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    p_true_full = q_future / v_sum  # [N, 5000, 8]
    # Subsample 256 horizon knots/steps? No, [N, 4, 5000, 8] -> train over mini-batches of 64 cells!
    prop_params = list(net.vrcss_prop_head.parameters())
    opt2 = torch.optim.AdamW(prop_params, lr=CAL_PROP_LR, weight_decay=CAL_PROP_WD)
    v_steps = max(80, steps // 2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=v_steps, eta_min=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    bs_v = min(64, N)
    for _ in range(v_steps):
        perm = torch.randperm(N, generator=gen)[:bs_v].to(dev)
        opt2.zero_grad(set_to_none=True)
        loss_p = X_r3.new_tensor(0.0)
        cnt_p = 0
        for si, S in enumerate(PREFIX_GRID):
            H_len = MAX_TARGET_LEN - S
            mv = vrcss_valid[perm, S:]  # [b, H_len]
            if not bool(mv.any()):
                continue
            _, k_bin = net.forward_endpoint_knots(
                X_r3[perm, si, :],
                X_seq[perm, 0, :], m_seq[perm, 0],
                X_seq[perm, S - 3, :], m_seq[perm, S - 3],
                S, p_obs=p_obs[perm, si, :],
            )
            M_sub = M_B3_dev[:, :H_len]  # [36, H_len]
            # Evaluate on sparse strided future indices for speed or full (small [64, 5000, 8] = 10MB!)
            shift = torch.einsum("nkb,kh->nhb", k_bin, M_sub)
            base_l = torch.log(p_obs[perm, si, :].clamp_min(1e-4))[:, None, :]
            p_pred = torch.softmax(base_l + shift, dim=-1)
            pt = p_true_full[perm, S:, :]
            sq = ((p_pred - pt).square().mean(dim=-1)) * mv.float()
            loss_p = loss_p + sq.sum()
            cnt_p += int(mv.sum().item())
        if cnt_p > 0:
            (loss_p / float(cnt_p)).backward()
            torch.nn.utils.clip_grad_norm_(prop_params, 1.0)
            opt2.step()
        sched2.step()

    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def compute_oof_calibration_predictions(
    fold_data: Dict[str, Any],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    seed: int = 42,
    steps: int = CAL_STEPS,
) -> Tuple[CalibrationStream, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Fit 5-fold aging_condition_id-grouped OOF CalibrationStream on source fold, then fit & FREEZE full CalibrationStream."""
    t0 = time.perf_counter()
    X_r3 = fold_data["X_r3_tr"].to(device)
    X_seq = fold_data["X_seq_tr"].to(device)
    m_seq = fold_data["m_seq_tr"].to(device)
    a_tr = fold_data["a_tr"].to(device)
    p_obs = fold_data["p_obs_tr"].to(device)
    soh_t = fold_data["soh_target_tr"].to(device)
    soh_v = fold_data["soh_valid_tr"].to(device)
    q_fut = fold_data["q_future_tr"].to(device)
    vv = fold_data["vrcss_valid_tr"].to(device)
    groups = fold_data["aging_id_tr"]

    n_tr = X_r3.shape[0]
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    soh_cal_oof = torch.zeros((n_tr, 4, MAX_TARGET_LEN), dtype=torch.float32, device=device)
    q_cal_oof = torch.zeros((n_tr, 4, MAX_TARGET_LEN, K_BINS), dtype=torch.float32, device=device)

    has_raw_inner = all(k in fold_data for k in ("tr_sel", "raw_tr_sp", "V_seq_tr_raw", "V_val_tr_raw"))

    for k_fold, (tr_k, va_k) in enumerate(gkf.split(np.arange(n_tr), groups=groups)):
        tk = torch.as_tensor(tr_k, dtype=torch.long, device=device)
        vk = torch.as_tensor(va_k, dtype=torch.long, device=device)
        if has_raw_inner:
            tr_sel = fold_data["tr_sel"]
            in_tr_sel = tr_sel[tr_k]
            in_va_sel = tr_sel[va_k]
            nt_k = len(in_tr_sel)
            xr3_in_tr_st, xr3_in_va_by_S = fit_transform_r_base_local(
                fold_data["raw_tr_sp"], fold_data["raw_tr_sp"],
                tr_idx=in_tr_sel, ev_idx=in_va_sel,
            )
            xseq_in_tr_np, mseq_in_tr_np, xseq_in_va_np, mseq_in_va_np = fit_transform_seq_v3_100_local(
                fold_data["V_seq_tr_raw"], fold_data["V_val_tr_raw"],
                fold_data["V_seq_tr_raw"], fold_data["V_val_tr_raw"],
                tr_idx=in_tr_sel, ev_idx=in_va_sel,
            )
            xr3_in_tr_np = np.stack([xr3_in_tr_st[s * nt_k : (s + 1) * nt_k] for s in range(len(PREFIX_GRID))], axis=1)
            xr3_in_va_np = np.stack([xr3_in_va_by_S[S] for S in PREFIX_GRID], axis=1)
            X_r3_tr_k = torch.from_numpy(xr3_in_tr_np.astype(np.float32)).to(device)
            X_r3_va_k = torch.from_numpy(xr3_in_va_np.astype(np.float32)).to(device)
            X_seq_tr_k = torch.from_numpy(xseq_in_tr_np.astype(np.float32)).to(device)
            m_seq_tr_k = torch.from_numpy(mseq_in_tr_np).to(device)
            X_seq_va_k = torch.from_numpy(xseq_in_va_np.astype(np.float32)).to(device)
            m_seq_va_k = torch.from_numpy(mseq_in_va_np).to(device)
        else:
            X_r3_tr_k, X_r3_va_k = X_r3[tk], X_r3[vk]
            X_seq_tr_k, m_seq_tr_k = X_seq[tk], m_seq[tk]
            X_seq_va_k, m_seq_va_k = X_seq[vk], m_seq[vk]

        cal_k = train_calibration_stream(
            X_r3_tr_k, X_seq_tr_k, m_seq_tr_k, a_tr[tk], p_obs[tk],
            soh_t[tk], soh_v[tk], q_fut[tk], vv[tk], M_B3_dev,
            seed=seed + 13 * (k_fold + 1), steps=steps,
        )
        _, s_oof, q_oof = _eval_calibration_outputs(
            cal_k, X_r3_va_k, X_seq_va_k, m_seq_va_k, a_tr[vk], p_obs[vk], M_B3_dev,
        )
        soh_cal_oof[vk] = s_oof
        q_cal_oof[vk] = q_oof

    # Full source-fold CalibrationStream (frozen for Evolution Stream!)
    cal_full = train_calibration_stream(
        X_r3, X_seq, m_seq, a_tr, p_obs, soh_t, soh_v, q_fut, vv, M_B3_dev,
        seed=seed, steps=steps,
    )
    X_r3_ev = fold_data["X_r3_ev"].to(device)
    X_seq_ev = fold_data["X_seq_ev"].to(device)
    m_seq_ev = fold_data["m_seq_ev"].to(device)
    a_ev = fold_data["a_ev"].to(device)
    p_obs_ev = fold_data["p_obs_ev"].to(device)
    _, soh_cal_ev, q_cal_ev = _eval_calibration_outputs(
        cal_full, X_r3_ev, X_seq_ev, m_seq_ev, a_ev, p_obs_ev, M_B3_dev,
    )
    cal_time = time.perf_counter() - t0
    return cal_full, soh_cal_oof, q_cal_oof, soh_cal_ev, q_cal_ev, cal_time


# ---------------------------------------------------------------------------
# 2. Evolution Stream (CE1..CE4, CE4-Pool, CE4-NoPhysics)
# ---------------------------------------------------------------------------

class SlimMambaResidualBlock(nn.Module):
    """Lightweight pre-norm residual wrapper around unmodified DeltaModulatedMamba2."""

    def __init__(
        self,
        d_model: int = 24,
        d_state: int = 8,
        expand: int = 2,
        headdim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = DeltaModulatedMamba2(
            d_model=d_model, d_state=d_state, expand=expand, headdim=headdim
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, value: torch.Tensor, valid: torch.Tensor, dt_inject: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        value = torch.where(valid[..., None], value, 0.0)
        res = self.mixer(self.norm(value), valid, dt_inject=dt_inject)
        return torch.where(valid[..., None], value + self.dropout(res), 0.0)


class EvolutionStream(nn.Module):
    """Slim (15k-25k params) Intra-cycle R encoder + Cross-cycle Mamba2 (or perm-invariant Pool) + Zero-Init Residual Head."""

    def __init__(
        self,
        arm: str,
        *,
        d_model: int = 24,
        k_knots: int = 36,
        k_bins: int = K_BINS,
    ) -> None:
        super().__init__()
        if arm not in CE_ARMS or arm == "CE0":
            raise ValueError(f"Unsupported Evolution arm: {arm!r}")
        self.arm = arm
        self.d_model = int(d_model)
        self.k_knots = int(k_knots)
        self.k_bins = int(k_bins)
        self.use_vrcss_inputs = arm in ("CE4", "CE4-Pool", "CE4-NoPhysics")
        self.use_vrcss_physics = arm in ("CE4", "CE4-Pool")
        self.use_centering = arm in ("CE2", "CE3", "CE4", "CE4-Pool", "CE4-NoPhysics")
        self.use_bound_and_gate = arm in ("CE3", "CE4", "CE4-Pool", "CE4-NoPhysics")
        self.use_mamba = arm != "CE4-Pool"

        # 1. Intra-cycle S1-FUSE R encoder (kernel=11, stride=10 -> 10 patches * 33 -> d_model=24)
        self.r_patch = nn.Sequential(nn.Linear(33, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.phase_embed = nn.Parameter(torch.empty(2, d_model).normal_(std=0.02))
        self.register_buffer("patch_pos", sinusoid(10, d_model))
        self.local_block = SlimMambaResidualBlock(d_model=d_model, d_state=4, expand=1, headdim=8, dropout=0.1)

        # 2. Per-cycle legal scalar + VRCSS fusion
        d_cyc_scalar = 14 if self.use_vrcss_inputs else 5
        self.cycle_proj = nn.Linear(2 * d_model + d_cyc_scalar, d_model)
        self.register_buffer("cycle_pos", sinusoid(PREFIX_LEN, d_model))

        # 3. Cross-cycle temporal encoder: slim native Mamba2 vs strictly permutation-invariant Pool
        if self.use_mamba:
            self.history_blocks = nn.ModuleList([
                SlimMambaResidualBlock(d_model=d_model, d_state=8, expand=2, headdim=8, dropout=0.1) for _ in range(2)
            ])
        else:
            # Param-matched unordered per-cycle Residual MLP (~22.68k total vs CE4 22.64k)
            h_pool = 95
            self.pool_blocks = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, h_pool),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(h_pool, d_model),
                    nn.Dropout(0.1),
                )
                for _ in range(2)
            ])

        self.history_norm = nn.LayerNorm(d_model)
        self.pool_proj = nn.Linear(2 * d_model if self.use_mamba else d_model, d_model)

        # 4. Zero-initialized residual readout heads (17.7k for CE1..3; ~22.6k for CE4/Pool/NoPhysics)
        d_head_in = d_model + 5
        if self.use_vrcss_physics:
            self.resid_head = nn.Sequential(
                nn.Linear(d_head_in, 24),
                nn.GELU(),
                nn.Linear(24, k_knots * k_bins),
            )
        elif arm == "CE4-NoPhysics":
            self.resid_head = nn.Sequential(
                nn.Linear(d_head_in, 119),
                nn.GELU(),
                nn.Linear(119, k_knots),
            )
        else:
            self.resid_head = nn.Sequential(
                nn.Linear(d_head_in, 48),
                nn.GELU(),
                nn.Linear(48, k_knots),
            )
        # Strict zero-init prevents step-0 variance E[r^2] from polluting strengthened CE0
        with torch.no_grad():
            self.resid_head[-1].weight.zero_()
            self.resid_head[-1].bias.zero_()

        # 5. Low-DOF prefix-conditioned gate beta(S) = sigmoid(gate_logits)
        self.gate_logits = nn.Parameter(torch.zeros(len(PREFIX_GRID)))

    def encode_cycle_tokens(
        self,
        R: torch.Tensor,         # [B, 100, 2, 2, 101]
        R_mask: torch.Tensor,    # [B, 100, 2, 101] bool
        cyc_feat: torch.Tensor,  # [B, 100, D_cyc]
        cyc_valid: torch.Tensor, # [B, 100] bool
    ) -> torch.Tensor:
        """Strictly intra-cycle encoding (zero cross-cycle mixing!)."""
        B, L, BR, CH, _ = R.shape
        r_u = R.unfold(-1, 11, 10).permute(0, 1, 2, 4, 3, 5).reshape(B, L, BR, 10, 22)
        rm_u = R_mask.unfold(-1, 11, 10)  # [B, L, BR, 10, 11]
        r_tok = self.r_patch(torch.cat([r_u, rm_u.float()], dim=-1))
        r_tok = r_tok + self.phase_embed[None, None, :, None, :] + self.patch_pos[None, None, None, :, :]
        local_valid = rm_u.any(-1)
        r_tok = torch.where(local_valid[..., None], r_tok, 0.0)

        flat_out = self.local_block(r_tok.reshape(B * L, BR * 10, self.d_model), local_valid.reshape(B * L, BR * 10), dt_inject=None)
        tok_out = flat_out.reshape(B, L, BR, 10, self.d_model)
        lv_f = local_valid.to(tok_out.dtype).unsqueeze(-1)
        br_pool = (tok_out * lv_f).sum(dim=3) / lv_f.sum(dim=3).clamp_min(1.0)

        if self.use_mamba:
            cf_use = cyc_feat
            c_in = torch.cat([br_pool.reshape(B, L, 2 * self.d_model), cf_use], dim=-1)
            c_tok = self.cycle_proj(c_in) + self.cycle_pos[None, :L, :]
        else:
            # Strict order-invariance for CE4-Pool: zero normalized cycle-index col 4 and omit cycle_pos
            cf_use = cyc_feat.clone()
            cf_use[:, :, 4] = 0.0
            c_in = torch.cat([br_pool.reshape(B, L, 2 * self.d_model), cf_use], dim=-1)
            c_tok = self.cycle_proj(c_in)
        return torch.where(cyc_valid[..., None], c_tok, 0.0)

    def forward_from_cycle_tokens(
        self,
        cyc_tok_S: torch.Tensor,   # [B, S, d_model]
        cyc_valid_S: torch.Tensor, # [B, S]
        si: int,
        S: int,
        M_B3_dev: torch.Tensor,    # [36, 5000]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal cross-cycle encoding at prefix cutoff S -> (raw_res, bounded_res, sat_rate)."""
        B = cyc_tok_S.shape[0]
        h = cyc_tok_S
        if self.use_mamba:
            for blk in self.history_blocks:
                h = blk(h, cyc_valid_S, dt_inject=None)
            h = self.history_norm(h)
            vm = cyc_valid_S.to(h.dtype).unsqueeze(-1)
            h_mean = (h * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
            pos_idx = torch.arange(S, device=h.device)[None, :].expand(B, S)
            last_pos = torch.where(cyc_valid_S, pos_idx, torch.zeros_like(pos_idx)).max(dim=1).values
            h_last = h.gather(1, last_pos[:, None, None].expand(B, 1, self.d_model)).squeeze(1)
            h_evo = F.gelu(self.pool_proj(torch.cat([h_mean, h_last], dim=-1)))
        else:
            for blk in self.pool_blocks:
                h = torch.where(cyc_valid_S[..., None], h + blk(h), 0.0)
            h = self.history_norm(h)
            vm = cyc_valid_S.to(h.dtype).unsqueeze(-1)
            h_mean = (h * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
            h_evo = F.gelu(self.pool_proj(h_mean))

        oh = F.one_hot(torch.full((B,), si, dtype=torch.long, device=h.device), num_classes=4).to(h.dtype)
        s_frac = torch.full((B, 1), float(S) / 100.0, dtype=h.dtype, device=h.device)
        knots = self.resid_head(torch.cat([h_evo, s_frac, oh], dim=-1))

        if self.use_vrcss_physics:
            knots_b = knots.view(B, self.k_knots, self.k_bins)
            raw_res = torch.einsum("nkb,kh->nhb", knots_b, M_B3_dev)  # [B, 5000, 8]
            t_bin = torch.tanh(raw_res / R_BIN_MAX)
            r_bin = R_BIN_MAX * t_bin
            # Effective total SOH residual bound: ||r_bin||_1 <= R_SCALAR_MAX smoothly
            l1 = r_bin.abs().sum(dim=-1, keepdim=True)
            l1_scale = torch.where(
                l1 > 1e-6,
                (R_SCALAR_MAX * torch.tanh(l1 / R_SCALAR_MAX)) / l1.clamp_min(1e-6),
                torch.ones_like(l1),
            )
            bounded_res = r_bin * l1_scale
            sat = ((t_bin.abs() > 0.9) | (torch.tanh(l1 / R_SCALAR_MAX) > 0.9).expand_as(t_bin)).float().mean()
            return raw_res, bounded_res, sat

        raw_res = knots @ M_B3_dev  # [B, 5000]
        if self.use_bound_and_gate:
            t_val = torch.tanh(raw_res / R_SCALAR_MAX)
            bounded_res = R_SCALAR_MAX * t_val
            sat = (t_val.abs() > 0.9).float().mean()
        else:
            bounded_res = raw_res
            sat = raw_res.new_tensor(0.0)
        return raw_res, bounded_res, sat

    def get_beta(self, si: int) -> torch.Tensor:
        if not self.use_bound_and_gate:
            return self.gate_logits.new_tensor(1.0)
        return torch.sigmoid(self.gate_logits[si])


def _dataset_prefix_horizon_centering_loss(
    resid: torch.Tensor,      # [B, 4, 5000] effective SOH residual (SOH_hat - SOH_cal)
    mask_soh: torch.Tensor,   # [B, 4, 5000] bool
    ds_batch: Sequence[str],
) -> torch.Tensor:
    """Soft zero-mean regularizer per Domain x Prefix x Horizon-Step t (zero cross-horizon sign cancellation)."""
    dev = resid.device
    loss_acc = resid.new_tensor(0.0)
    total_w = 0.0
    unique_ds = sorted(set(ds_batch))
    ds_arr = np.asarray(ds_batch)

    for d in unique_ds:
        idx = np.flatnonzero(ds_arr == d)
        if idx.size == 0:
            continue
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
        r_d = resid[idx_t]      # [Nd, 4, 5000]
        m_d = mask_soh[idx_t]   # [Nd, 4, 5000]
        cnt_st = m_d.sum(dim=0) # [4, 5000]
        valid_st = cnt_st > 0
        if not bool(valid_st.any()):
            continue
        sum_st = torch.where(m_d, r_d, 0.0).sum(dim=0)
        mean_st = sum_st[valid_st] / cnt_st[valid_st].float()
        w_st = cnt_st[valid_st].float()
        loss_acc = loss_acc + (w_st * mean_st.square()).sum()
        total_w += float(w_st.sum().item())

    return loss_acc / max(total_w, 1.0)


def train_and_eval_evolution_arm(
    arm: str,
    fold_data: Dict[str, Any],
    soh_cal_oof: torch.Tensor, # [N_tr, 4, 5000] stop-grad OOF calibration SOH
    q_cal_oof: torch.Tensor,   # [N_tr, 4, 5000, 8]
    soh_cal_ev: torch.Tensor,  # [N_ev, 4, 5000] frozen calibration SOH on eval
    q_cal_ev: torch.Tensor,    # [N_ev, 4, 5000, 8]
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = EVO_EPOCHS,
    batch_size: int = EVO_BATCH,
    lr: float = EVO_LR,
    weight_decay: float = EVO_WD,
) -> Dict[str, Any]:
    """Train one EvolutionStream arm against stop-grad OOF residuals and evaluate on ev."""
    if float(weight_decay) < 1e-3:
        raise ValueError(f"EvolutionStream requires explicit regularization weight_decay >= 1e-3, got {weight_decay}")
    with isolated_cpu_seed(seed):
        evo = EvolutionStream(arm=arm)
    evo = evo.to(device)
    n_params = sum(p.numel() for p in evo.parameters())

    R_tr = fold_data["R_tr"].to(device)
    Rm_tr = fold_data["Rm_tr"].to(device)
    cv_tr = fold_data["cyc_valid_tr"].to(device)
    cf_tr = (fold_data["cyc_feat_vrcss_tr"] if evo.use_vrcss_inputs else fold_data["cyc_feat_base_tr"]).to(device)
    soh_t_tr = fold_data["soh_target_tr"].to(device)
    soh_v_tr = fold_data["soh_valid_tr"].to(device)
    a_tr = fold_data["a_tr"].to(device)
    q_fut_tr = fold_data["q_future_tr"].to(device)
    vv_tr = fold_data["vrcss_valid_tr"].to(device)
    ds_tr = list(fold_data["dataset_tr"])

    _, tgt_soh, mask_soh, (tgt_q, mask_q) = _build_supervision_masks(
        soh_t_tr, soh_v_tr, vv_tr, a_tr, q_fut_tr,
    )

    N_tr = R_tr.shape[0]
    steps_per_epoch = max(1, math.ceil(N_tr / batch_size))
    total_steps = epochs * steps_per_epoch
    opt = torch.optim.AdamW(evo.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    t_train0 = time.perf_counter()
    evo.train()
    for _ep in range(epochs):
        perm_all = torch.randperm(N_tr, generator=gen)
        for bi in range(steps_per_epoch):
            b_cpu = perm_all[bi * batch_size : (bi + 1) * batch_size]
            b_idx = b_cpu.to(device)
            b_ds = [ds_tr[i] for i in b_cpu.tolist()]

            opt.zero_grad(set_to_none=True)
            cyc_tok = evo.encode_cycle_tokens(R_tr[b_idx], Rm_tr[b_idx], cf_tr[b_idx], cv_tr[b_idx])

            soh_hats, q_hats, res_effs = [], [], []
            for si, S in enumerate(PREFIX_GRID):
                _, res_b, _ = evo.forward_from_cycle_tokens(cyc_tok[:, :S, :], cv_tr[b_idx, :S], si, S, M_B3_dev)
                beta_s = evo.get_beta(si)
                if evo.use_vrcss_physics:
                    q_hat_s = torch.clamp_min(q_cal_oof[b_idx, si] + beta_s * res_b, 0.0)
                    soh_hat_s = q_hat_s.sum(dim=-1)
                    q_hats.append(q_hat_s)
                    soh_hats.append(soh_hat_s)
                    res_effs.append(soh_hat_s - soh_cal_oof[b_idx, si])
                else:
                    eff_s = beta_s * res_b
                    soh_hat_s = soh_cal_oof[b_idx, si] + eff_s
                    soh_hats.append(soh_hat_s)
                    res_effs.append(eff_s)

            soh_pred = torch.stack(soh_hats, dim=1)   # [b, 4, 5000]
            res_eff = torch.stack(res_effs, dim=1)    # [b, 4, 5000]
            m_b = mask_soh[b_idx]
            loss_soh = (torch.where(m_b, (soh_pred - tgt_soh[b_idx]).square(), 0.0).sum()) / m_b.sum().clamp_min(1.0)
            loss = loss_soh

            if evo.use_centering:
                loss = loss + LAMBDA_CENTER * _dataset_prefix_horizon_centering_loss(res_eff, m_b, b_ds)

            if evo.use_vrcss_physics:
                q_pred = torch.stack(q_hats, dim=1)  # [b, 4, 5000, 8]
                mq_b = mask_q[b_idx]
                if bool(mq_b.any()):
                    loss_bin = (
                        torch.where(mq_b.unsqueeze(-1), (q_pred - tgt_q[b_idx]).square(), 0.0).sum()
                        / (mq_b.sum().clamp_min(1.0) * float(K_BINS))
                    )
                    loss = loss + LAMBDA_BIN * loss_bin

            loss.backward()
            torch.nn.utils.clip_grad_norm_(evo.parameters(), 1.0)
            opt.step()
            sched.step()
    train_s = time.perf_counter() - t_train0

    # Evaluate on ev split strictly with prefix truncation
    R_ev = fold_data["R_ev"].to(device)
    Rm_ev = fold_data["Rm_ev"].to(device)
    cv_ev = fold_data["cyc_valid_ev"].to(device)
    cf_ev = (fold_data["cyc_feat_vrcss_ev"] if evo.use_vrcss_inputs else fold_data["cyc_feat_base_ev"]).to(device)
    a_ev = fold_data["a_ev"].to(device)
    N_ev = R_ev.shape[0]

    evo.eval()
    delta_ev: Dict[int, np.ndarray] = {S: np.zeros((N_ev, MAX_TARGET_LEN), dtype=np.float64) for S in PREFIX_GRID}
    q_pred_ev = np.zeros((N_ev, 4, MAX_TARGET_LEN, K_BINS), dtype=np.float32) if evo.use_vrcss_physics else None
    sat_rates: List[float] = []
    sum_err_max = 0.0
    resid_vals_all: List[np.ndarray] = []

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, N_ev, batch_size):
            sl = slice(start, min(N_ev, start + batch_size))
            cyc_tok = evo.encode_cycle_tokens(R_ev[sl], Rm_ev[sl], cf_ev[sl], cv_ev[sl])
            for si, S in enumerate(PREFIX_GRID):
                _, res_b, sat = evo.forward_from_cycle_tokens(cyc_tok[:, :S, :], cv_ev[sl, :S], si, S, M_B3_dev)
                sat_rates.append(float(sat.item()))
                beta_s = evo.get_beta(si)
                if evo.use_vrcss_physics:
                    q_hat_s = torch.clamp_min(q_cal_ev[sl, si] + beta_s * res_b, 0.0)
                    soh_hat_s = q_hat_s.sum(dim=-1)
                    sum_err_max = max(sum_err_max, float((q_hat_s.sum(dim=-1) - soh_hat_s).abs().max().item()))
                    q_pred_ev[sl, si] = q_hat_s.cpu().numpy()
                    eff = (soh_hat_s - soh_cal_ev[sl, si]).cpu().numpy()
                else:
                    eff = (beta_s * res_b).cpu().numpy()
                    soh_hat_s = soh_cal_ev[sl, si] + beta_s * res_b
                d_s = (soh_hat_s - a_ev[sl, si : si + 1]).cpu().numpy().astype(np.float64)
                delta_ev[S][sl] = d_s
                resid_vals_all.append(eff[:, :1000])  # sample window for telemetry stats
    infer_s = time.perf_counter() - t_inf0

    betas = [float(evo.get_beta(si).item()) for si in range(len(PREFIX_GRID))]
    r_cat = np.concatenate(resid_vals_all, axis=0) if resid_vals_all else np.zeros((1, 1))
    telemetry = {
        "n_params": int(n_params),
        "train_time_s": float(train_s),
        "infer_time_ms_per_cell_prefix": 1000.0 * float(infer_s) / max(N_ev * len(PREFIX_GRID), 1),
        "beta_10": betas[0],
        "beta_25": betas[1],
        "beta_50": betas[2],
        "beta_100": betas[3],
        "resid_mean": float(np.mean(r_cat)),
        "resid_rms": float(np.sqrt(np.mean(r_cat ** 2))),
        "resid_abs_p95": float(np.percentile(np.abs(r_cat), 95)),
        "sat_rate": float(np.mean(sat_rates)) if sat_rates else 0.0,
        "sum_consistency_max_err": float(sum_err_max),
    }
    return {
        "evo_module": evo,
        "delta_ev": delta_ev,
        "q_pred_ev": q_pred_ev,
        "telemetry": telemetry,
    }
