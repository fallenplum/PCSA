"""Module 2: Physics-Neural Partitioned Selective State Space Model (Mamba-inspired).

State vector: h_k = [d_k, r_k, z_k] in R^{2 + m} with fixed m = 16 (total D = 18):
  - d_k: macroscopic apparent capacity loss relative to individual early reference
  - r_k: apparent capacity loss rate (per 1000 cycles)
  - z_k: m=16 neural memory

Implemented strictly as an input-conditioned affine recurrence:
  h_k = Atilde_k h_{k-1} + btilde_k
satisfying associative composition (A2, b2) o (A1, b1) = (A2 @ A1, A2 @ b1 + b2),
with both exact sequential reference and Hillis-Steele parallel associative scan.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping

import torch
from torch import nn

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from . import common as c
from .observer import OBS_SUMMARY_DIM, TOKEN_DIM

REF_WINDOW_RECORDS = 20
MIN_DIS_V_POINTS = 16


def compute_capacity_and_voltage_obs(
    prefix_inputs: Mapping[str, torch.Tensor],
    record_valid: torch.Tensor,
    obs_summary12: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute relative capacity observation l_k, comparability mask m_Q,k, and voltage quality m_V,k.

    Strictly operates on prefix slice ``0..K-1`` so aux cutoffs K40/K60/K80 cannot read later records.
    """
    s_dis = prefix_inputs["S_dis"]
    s_dis_valid = prefix_inputs["S_dis_valid"]
    int_dq_dis = prefix_inputs["integrated_dq"][:, :, 1]
    int_dq_valid_dis = prefix_inputs["integrated_dq_valid"][:, :, 1]
    vv_dis = prefix_inputs["V_visible"][:, :, 1, :]
    vm_dis = prefix_inputs["visible_v_mask"][:, :, 1, :]
    iq_valid = prefix_inputs["iq_valid"]
    feedback_mask = prefix_inputs["feedback_mask"]

    b, k = s_dis.shape
    dtype = s_dis.dtype

    # 1. Discharge voltage window comparability vs early reference records (0..min(20, K)-1)
    v_cnt = vm_dis.sum(dim=-1)
    v_has = v_cnt >= MIN_DIS_V_POINTS
    v_max = torch.where(vm_dis, vv_dis, torch.full_like(vv_dis, -1e9)).amax(dim=-1)
    v_min = torch.where(vm_dis, vv_dis, torch.full_like(vv_dis, 1e9)).amin(dim=-1)
    v_span = torch.where(v_has, v_max - v_min, torch.zeros_like(v_max))

    ref_k = min(REF_WINDOW_RECORDS, k)
    v_has_ref = v_has[:, :ref_k]
    has_any_ref = v_has_ref.any(dim=1)

    nan_val = torch.tensor(float("nan"), dtype=dtype, device=s_dis.device)
    ref_span_med = torch.nanmedian(torch.where(v_has_ref, v_span[:, :ref_k], nan_val), dim=1).values
    ref_min_med = torch.nanmedian(torch.where(v_has_ref, v_min[:, :ref_k], nan_val), dim=1).values
    ref_max_med = torch.nanmedian(torch.where(v_has_ref, v_max[:, :ref_k], nan_val), dim=1).values

    ref_span = torch.where(torch.isfinite(ref_span_med), ref_span_med, torch.zeros_like(ref_span_med))
    ref_min = torch.where(torch.isfinite(ref_min_med), ref_min_med, torch.zeros_like(ref_min_med))
    ref_max = torch.where(torch.isfinite(ref_max_med), ref_max_med, torch.zeros_like(ref_max_med))
    ref_v_ok = has_any_ref & (ref_span > 0.05)

    span_ratio_ok = (v_span >= 0.85 * ref_span.unsqueeze(1)) & (v_span <= 1.15 * ref_span.unsqueeze(1))
    min_shift_ok = (v_min - ref_min.unsqueeze(1)).abs() <= 0.15 * ref_span.unsqueeze(1)
    max_shift_ok = (v_max - ref_max.unsqueeze(1)).abs() <= 0.15 * ref_span.unsqueeze(1)
    v_window_comp = v_has & ref_v_ok.unsqueeze(1) & span_ratio_ok & min_shift_ok & max_shift_ok

    q_ratio_ok = s_dis_valid & (s_dis > 0.05) & (s_dis <= 2.0) & int_dq_valid_dis & (int_dq_dis >= 0.80 * s_dis)
    m_Q = record_valid & q_ratio_ok & v_window_comp

    # Safe cleaning BEFORE log to prevent NaN/Inf propagation through zero gain
    s_dis_safe = torch.where(m_Q, s_dis.clamp(0.05, 2.0), torch.ones_like(s_dis))
    l_k = torch.where(m_Q, -torch.log(s_dis_safe), torch.zeros_like(s_dis))

    # 2. Separate voltage observation quality m_V,k in [0, 1]
    iq_cnt = iq_valid.sum(dim=(-1, -2))
    fb_cnt = feedback_mask.sum(dim=(-1, -2))
    m_V = torch.where(
        record_valid & (iq_cnt > 0),
        fb_cnt.to(dtype=dtype) / iq_cnt.clamp_min(1).to(dtype=dtype),
        torch.zeros_like(s_dis),
    )

    dq_ratio = torch.where(
        s_dis_valid & (s_dis > 0.05) & int_dq_valid_dis,
        (int_dq_dis / s_dis.clamp_min(0.05)).clamp(0.0, 2.0),
        torch.zeros_like(s_dis),
    )
    c_Q = torch.stack(
        (
            m_Q.to(dtype=dtype),
            l_k,
            s_dis_valid.to(dtype=dtype),
            torch.where(record_valid, dq_ratio, torch.zeros_like(dq_ratio)),
        ),
        dim=-1,
    )  # [B, K, 4]
    c_V = torch.cat(
        (
            m_V.unsqueeze(-1),
            torch.where((m_V > 0.0).unsqueeze(-1), obs_summary12, torch.zeros_like(obs_summary12)),
        ),
        dim=-1,
    )  # [B, K, 13]

    return {
        "l_k": l_k,
        "m_Q": m_Q,
        "m_V": m_V,
        "v_window_comp": v_window_comp,
        "c_Q": c_Q,
        "c_V": c_V,
    }


def sequential_affine_scan(A_tilde: torch.Tensor, b_tilde: torch.Tensor) -> torch.Tensor:
    """Exact sequential reference for h_k = A_tilde_k @ h_{k-1} + b_tilde_k with h_{-1} = 0."""
    b, k, d, _ = A_tilde.shape
    h = A_tilde.new_zeros((b, d))
    out = []
    for t in range(k):
        h = torch.bmm(A_tilde[:, t], h.unsqueeze(-1)).squeeze(-1) + b_tilde[:, t]
        out.append(h)
    return torch.stack(out, dim=1)


def associative_affine_scan(A_tilde: torch.Tensor, b_tilde: torch.Tensor) -> torch.Tensor:
    """Parallel prefix scan via associative composition (A2, b2) o (A1, b1) = (A2 @ A1, A2 @ b1 + b2)."""
    k = A_tilde.shape[1]
    A = A_tilde
    b = b_tilde.unsqueeze(-1)
    stride = 1
    while stride < k:
        A_next = torch.matmul(A[:, stride:], A[:, :-stride])
        b_next = torch.matmul(A[:, stride:], b[:, :-stride]) + b[:, stride:]
        A = torch.cat((A[:, :stride], A_next), dim=1)
        b = torch.cat((b[:, :stride], b_next), dim=1)
        stride *= 2
    return b.squeeze(-1)


class PhysicsNeuralSelectiveSSM(nn.Module):
    """Module 2: Mamba-inspired physics-structured selective SSM over early records 0..K-1."""

    Z_DIM = c.STATE_Z_DIM
    TOTAL_DIM = c.STATE_TOTAL_DIM  # 18
    DELTA = c.CYCLE_STEP_DELTA

    def __init__(self, *, init_seed: int = 2024) -> None:
        super().__init__()
        self.init_seed = int(init_seed)
        # Transition + voltage-driven terms take [tokens(64), c_V(13)] = 77 dims
        # Output: gamma(1), lambda_z(16), w(16), b_r(1), b_z(16) = 50 dims
        self.dyn_net = nn.Sequential(
            nn.Linear(TOKEN_DIM + 1 + OBS_SUMMARY_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + self.Z_DIM + self.Z_DIM + 1 + self.Z_DIM),
        )
        # Selective capacity gain K_Q,k takes [tokens(64), c_Q(4), m_V(1)] = 69 dims
        # Output: K_d(1), K_r(1), K_z(16) = 18 dims
        self.gain_net = nn.Sequential(
            nn.Linear(TOKEN_DIM + 4 + 1, 32),
            nn.SiLU(),
            nn.Linear(32, self.TOTAL_DIM),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        m_r3._init_sequential(self.dyn_net, self.init_seed, "v2_ssm.dyn_net")
        m_r3._init_sequential(self.gain_net, self.init_seed, "v2_ssm.gain_net")

    def forward(
        self,
        tokens: torch.Tensor,
        record_valid: torch.Tensor,
        obs_summary12: torch.Tensor,
        prefix_inputs: Mapping[str, torch.Tensor],
        *,
        override_m_Q_mask: torch.Tensor | None = None,
        use_sequential_scan: bool = False,
    ) -> Dict[str, torch.Tensor]:
        b, k, _ = tokens.shape
        dtype = tokens.dtype
        device = tokens.device

        obs = compute_capacity_and_voltage_obs(prefix_inputs, record_valid, obs_summary12)
        m_Q = obs["m_Q"]
        l_k = obs["l_k"]
        c_Q = obs["c_Q"]
        if override_m_Q_mask is not None:
            m_Q = m_Q & override_m_Q_mask
            l_k = torch.where(m_Q, l_k, torch.zeros_like(l_k))
            c_Q = torch.cat((m_Q.to(dtype=dtype).unsqueeze(-1), l_k.unsqueeze(-1), c_Q[..., 2:]), dim=-1)

        m_V = obs["m_V"]
        c_V = obs["c_V"]
        rv = record_valid
        m_Q_f = m_Q.to(dtype=dtype)

        dyn_in = torch.cat((tokens, c_V), dim=-1)
        dyn_in = torch.where(rv.unsqueeze(-1), dyn_in, torch.zeros_like(dyn_in))
        dyn_raw = self.dyn_net(dyn_in)

        idx = 0
        raw_gamma = dyn_raw[..., idx : idx + 1].squeeze(-1); idx += 1
        raw_lam = dyn_raw[..., idx : idx + self.Z_DIM]; idx += self.Z_DIM
        raw_w = dyn_raw[..., idx : idx + self.Z_DIM]; idx += self.Z_DIM
        raw_br = dyn_raw[..., idx : idx + 1].squeeze(-1); idx += 1
        raw_bz = dyn_raw[..., idx : idx + self.Z_DIM]; idx += self.Z_DIM

        delta = self.DELTA
        gamma_k = c.SSM_GAMMA_MIN + (c.SSM_GAMMA_MAX - c.SSM_GAMMA_MIN) * torch.sigmoid(raw_gamma)
        a_k = torch.exp(-gamma_k * delta)  # [B, K]

        lam_z = c.SSM_LAM_MIN + (c.SSM_LAM_MAX - c.SSM_LAM_MIN) * torch.sigmoid(raw_lam)  # [B, K, 16]
        arg_z = -lam_z * delta
        d_diag = torch.exp(arg_z)  # [B, K, 16]

        # Bounded couplings scaled by delta for discrete-step consistency
        w_k = (delta * c.SSM_W_MAX / math.sqrt(float(self.Z_DIM))) * torch.tanh(raw_w)  # [B, K, 16]
        b_r = (delta * c.SSM_BR_MAX) * torch.tanh(raw_br)  # [B, K]
        b_z = (-torch.expm1(arg_z) / lam_z) * c.SSM_BZ_MAX * torch.tanh(raw_bz)  # [B, K, 16]

        # Selective capacity innovation gain K_Q,k (strictly 0 when m_Q == 0)
        gain_in = torch.cat((tokens, c_Q, m_V.unsqueeze(-1)), dim=-1)
        gain_in = torch.where(rv.unsqueeze(-1), gain_in, torch.zeros_like(gain_in))
        gain_raw = self.gain_net(gain_in)

        K_d = m_Q_f * torch.sigmoid(gain_raw[..., 0])  # [B, K] in [0, 1]
        K_r = m_Q_f * c.SSM_KR_MAX * torch.sigmoid(gain_raw[..., 1])  # [B, K] in [0, 50]
        K_z = m_Q_f.unsqueeze(-1) * c.SSM_KZ_MAX * torch.tanh(gain_raw[..., 2:])  # [B, K, 16] in [-5, 5]
        K_Q = torch.cat((K_d.unsqueeze(-1), K_r.unsqueeze(-1), K_z), dim=-1)  # [B, K, 18]

        # Construct Abar_k [B, K, 18, 18] and b_prior,k [B, K, 18]
        Abar = torch.zeros((b, k, self.TOTAL_DIM, self.TOTAL_DIM), device=device, dtype=dtype)
        Abar[..., 0, 0] = 1.0
        Abar[..., 0, 1] = delta
        Abar[..., 1, 1] = a_k
        Abar[..., 1, 2:] = w_k
        z_idx = torch.arange(2, self.TOTAL_DIM, device=device)
        Abar[..., z_idx, z_idx] = d_diag

        b_prior = torch.zeros((b, k, self.TOTAL_DIM), device=device, dtype=dtype)
        b_prior[..., 1] = b_r
        b_prior[..., 2:] = b_z

        # Observation coupling C_Q = [1, 0, ..., 0]:
        # Atilde_k = (I - K_Q,k C_Q) Abar_k = Abar_k - K_Q,k @ Abar_k[..., 0:1, :]
        # btilde_k = (I - K_Q,k C_Q) b_prior,k + K_Q,k l_k
        row0_A = Abar[..., 0:1, :]  # [B, K, 1, 18]
        Atilde_raw = Abar - K_Q.unsqueeze(-1) * row0_A
        b0_prior = b_prior[..., 0:1]  # [B, K, 1] (zero since b_prior[..., 0] = 0, kept explicit for generality)
        btilde_raw = (b_prior - K_Q * b0_prior) + K_Q * l_k.unsqueeze(-1)

        # Hold state exactly across missing records (Atilde = I, btilde = 0)
        eye = torch.eye(self.TOTAL_DIM, device=device, dtype=dtype).view(1, 1, self.TOTAL_DIM, self.TOTAL_DIM)
        Atilde = torch.where(rv[..., None, None], Atilde_raw, eye)
        btilde = torch.where(rv.unsqueeze(-1), btilde_raw, torch.zeros_like(btilde_raw))

        h_seq = sequential_affine_scan(Atilde, btilde) if use_sequential_scan else associative_affine_scan(Atilde, btilde)

        # Last valid state (same convention as FutureReadoutHead.summarize)
        pos = torch.arange(k, device=device, dtype=torch.long).view(1, k)
        cnt = rv.sum(dim=1)
        any_valid = cnt > 0
        last_idx = torch.where(rv, pos, torch.full_like(pos, -1)).amax(dim=1).clamp_min(0)
        h_last = h_seq.gather(1, last_idx.view(b, 1, 1).expand(b, 1, self.TOTAL_DIM)).squeeze(1)
        h_last = torch.where(any_valid.unsqueeze(-1), h_last, torch.zeros_like(h_last))

        return {
            "h_seq": h_seq,
            "h_last": h_last,
            "d_seq": h_seq[..., 0],
            "r_seq": h_seq[..., 1],
            "z_seq": h_seq[..., 2:],
            "d_last": h_last[:, 0],
            "r_last": h_last[:, 1],
            "z_last": h_last[:, 2:],
            "l_k": l_k,
            "m_Q": m_Q,
            "m_V": m_V,
            "v_window_comp": obs["v_window_comp"],
            "K_d": K_d,
            "K_r": K_r,
            "K_z": K_z,
            "w_k": w_k,
            "b_r": b_r,
            "b_z": b_z,
            "a_k": a_k,
            "gamma_k": gamma_k,
            "Abar": Abar,
            "Atilde": Atilde,
            "btilde": btilde,
        }
