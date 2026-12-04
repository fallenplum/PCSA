"""Symmetric Input-Driven (V3-A1) and Observation-Constrained (V3-A2) Selective SSMs."""
from __future__ import annotations

import math
from typing import Dict, Mapping

import torch
from torch import nn

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.sr_psm_v2.ssm import (
    associative_affine_scan,
    compute_capacity_and_voltage_obs,
    sequential_affine_scan,
)
from . import common as c


def center_tokens_early20(tokens_h0: torch.Tensor, record_valid: torch.Tensor) -> torch.Tensor:
    """Strictly causal individual early-20 reference centering of frozen H0 record tokens."""
    b, k, d = tokens_h0.shape
    ref_k = min(c.EARLY_REF_RECORDS, k)
    rv_ref = record_valid[:, :ref_k]
    tok_ref = torch.where(rv_ref.unsqueeze(-1), tokens_h0[:, :ref_k], torch.zeros((b, ref_k, d), dtype=tokens_h0.dtype, device=tokens_h0.device))
    cnt_ref = rv_ref.sum(dim=1)
    mean_ref = tok_ref.sum(dim=1) / cnt_ref.clamp_min(1).to(dtype=tokens_h0.dtype).unsqueeze(-1)
    mean_ref = torch.where((cnt_ref > 0).unsqueeze(-1), mean_ref, torch.zeros_like(mean_ref))
    return torch.where(record_valid.unsqueeze(-1), tokens_h0 - mean_ref.unsqueeze(1), torch.zeros_like(tokens_h0))


def compute_oc_observations(
    prefix_inputs: Mapping[str, torch.Tensor],
    record_valid: torch.Tensor,
    *,
    override_obs_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute certified V2 relative capacity loss l_k, m_Q, m_V, plus causal increment u_Q."""
    b, k = record_valid.shape
    dtype = prefix_inputs["S_dis"].dtype
    device = prefix_inputs["S_dis"].device
    zero_obs12 = torch.zeros((b, k, 12), dtype=dtype, device=device)
    obs = compute_capacity_and_voltage_obs(prefix_inputs, record_valid, zero_obs12)

    m_Q = obs["m_Q"]
    l_k = obs["l_k"]
    c_Q = obs["c_Q"]
    if override_obs_mask is not None:
        m_Q = m_Q & override_obs_mask
        l_k = torch.where(m_Q, l_k, torch.zeros_like(l_k))
        c_Q = torch.cat((m_Q.to(dtype=dtype).unsqueeze(-1), l_k.unsqueeze(-1), c_Q[..., 2:]), dim=-1)

    prev_l = torch.zeros((b,), dtype=dtype, device=device)
    seen_q = torch.zeros((b,), dtype=torch.bool, device=device)
    u_q_steps = []
    hp_steps = []
    for t in range(k):
        mq_t = m_Q[:, t]
        lk_t = l_k[:, t]
        hp_t = mq_t & seen_q
        uq_t = torch.where(mq_t, torch.where(seen_q, lk_t - prev_l, lk_t), torch.zeros_like(lk_t))
        u_q_steps.append(uq_t)
        hp_steps.append(hp_t)
        prev_l = torch.where(mq_t, lk_t, prev_l)
        seen_q = seen_q | mq_t

    u_Q = torch.stack(u_q_steps, dim=1)
    has_prev_Q = torch.stack(hp_steps, dim=1)
    return {
        "l_k": l_k,
        "u_Q": u_Q,
        "has_prev_Q": has_prev_Q,
        "m_Q": m_Q,
        "m_V": obs["m_V"],
        "v_window_comp": obs["v_window_comp"],
        "c_Q": c_Q,
    }


class OCMambaChangeSSM(nn.Module):
    """Unified affine selective SSM for V3-A1 (input_driven) and V3-A2 (innovation_constrained)."""

    Z_DIM = c.STATE_Z_DIM
    TOTAL_DIM = c.STATE_TOTAL_DIM  # 18
    DELTA = c.CYCLE_STEP_DELTA
    REC_INPUT_DIM = 64 + 4 + 1 + 1 + 1  # tokens_centered(64) + c_Q(4) + u_Q(1) + has_prev_Q(1) + m_V(1) = 71

    def __init__(self, *, mode: str, init_seed: int = 2024) -> None:
        super().__init__()
        if mode not in ("input_driven", "innovation_constrained"):
            raise ValueError(f"Unsupported mode {mode!r}")
        self.mode = str(mode)
        self.init_seed = int(init_seed)

        # Transition network: 71 -> 64 -> 50 [gamma(1), lam_z(16), w(16), b_r(1), b_z(16)]
        self.dyn_net = nn.Sequential(
            nn.Linear(self.REC_INPUT_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + self.Z_DIM + self.Z_DIM + 1 + self.Z_DIM),
        )
        # Gain network: 71 -> 32 -> 2 [g_d(1), g_r(1)] (strictly K_z = 0 in both A1 & A2)
        self.gain_net = nn.Sequential(
            nn.Linear(self.REC_INPUT_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        m_r3._init_sequential(self.dyn_net, self.init_seed, "oc_v3_ssm.dyn_net")
        m_r3._init_sequential(self.gain_net, self.init_seed, "oc_v3_ssm.gain_net")

    def forward(
        self,
        tokens_h0: torch.Tensor,
        record_valid: torch.Tensor,
        prefix_inputs: Mapping[str, torch.Tensor],
        *,
        override_obs_mask: torch.Tensor | None = None,
        override_innov_mask: torch.Tensor | None = None,
        use_sequential_scan: bool = False,
    ) -> Dict[str, torch.Tensor]:
        b, k, _ = tokens_h0.shape
        dtype = tokens_h0.dtype
        device = tokens_h0.device
        rv = record_valid

        tok_c = center_tokens_early20(tokens_h0, rv)
        obs = compute_oc_observations(prefix_inputs, rv, override_obs_mask=override_obs_mask)
        m_Q = obs["m_Q"]
        l_k = obs["l_k"]
        u_Q = obs["u_Q"]
        has_prev_Q = obs["has_prev_Q"]
        m_V = obs["m_V"]
        c_Q = obs["c_Q"]

        rec_in = torch.cat(
            (
                tok_c,
                c_Q,
                u_Q.unsqueeze(-1),
                has_prev_Q.to(dtype=dtype).unsqueeze(-1),
                m_V.unsqueeze(-1),
            ),
            dim=-1,
        )
        rec_in = torch.where(rv.unsqueeze(-1), rec_in, torch.zeros_like(rec_in))

        dyn_raw = self.dyn_net(rec_in)
        idx = 0
        raw_gamma = dyn_raw[..., idx : idx + 1].squeeze(-1); idx += 1
        raw_lam = dyn_raw[..., idx : idx + self.Z_DIM]; idx += self.Z_DIM
        raw_w = dyn_raw[..., idx : idx + self.Z_DIM]; idx += self.Z_DIM
        raw_br = dyn_raw[..., idx : idx + 1].squeeze(-1); idx += 1
        raw_bz = dyn_raw[..., idx : idx + self.Z_DIM]; idx += self.Z_DIM

        delta = self.DELTA
        gamma_k = c.SSM_GAMMA_MIN + (c.SSM_GAMMA_MAX - c.SSM_GAMMA_MIN) * torch.sigmoid(raw_gamma)
        a_k = torch.exp(-gamma_k * delta)

        lam_z = c.SSM_LAM_MIN + (c.SSM_LAM_MAX - c.SSM_LAM_MIN) * torch.sigmoid(raw_lam)
        arg_z = -lam_z * delta
        d_diag = torch.exp(arg_z)

        w_k = (delta * c.SSM_W_MAX / math.sqrt(float(self.Z_DIM))) * torch.tanh(raw_w)
        b_r = (delta * c.SSM_BR_MAX) * torch.tanh(raw_br)
        b_z = (-torch.expm1(arg_z) / lam_z) * c.SSM_BZ_MAX * torch.tanh(raw_bz)

        gain_raw = self.gain_net(rec_in)
        m_Q_eff = m_Q if override_innov_mask is None else (m_Q & override_innov_mask)
        m_Q_eff_f = m_Q_eff.to(dtype=dtype)

        K_d = m_Q_eff_f * (c.KD_MIN + (c.KD_MAX - c.KD_MIN) * torch.sigmoid(gain_raw[..., 0]))
        K_r = m_Q_eff_f * (c.KR_MIN + (c.KR_MAX - c.KR_MIN) * torch.sigmoid(gain_raw[..., 1]))
        K_z = torch.zeros((b, k, self.Z_DIM), dtype=dtype, device=device)
        K_vec = torch.cat((K_d.unsqueeze(-1), K_r.unsqueeze(-1), K_z), dim=-1)  # [B, K, 18]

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

        if self.mode == "innovation_constrained":
            # Atilde_k = (I - K_k C_Q) Abar_k, btilde_k = (I - K_k C_Q) b_prior,k + K_k l_k
            row0_A = Abar[..., 0:1, :]
            Atilde_raw = Abar - K_vec.unsqueeze(-1) * row0_A
            b0_prior = b_prior[..., 0:1]
            btilde_raw = (b_prior - K_vec * b0_prior) + K_vec * l_k.unsqueeze(-1)
        else:
            # input_driven (V3-A1): x_k = Abar_k x_{k-1} + b_prior,k + K_k * u_Q,k
            Atilde_raw = Abar
            btilde_raw = b_prior + K_vec * u_Q.unsqueeze(-1)

        eye = torch.eye(self.TOTAL_DIM, device=device, dtype=dtype).view(1, 1, self.TOTAL_DIM, self.TOTAL_DIM)
        Atilde = torch.where(rv[..., None, None], Atilde_raw, eye)
        btilde = torch.where(rv.unsqueeze(-1), btilde_raw, torch.zeros_like(btilde_raw))

        x_seq = sequential_affine_scan(Atilde, btilde) if use_sequential_scan else associative_affine_scan(Atilde, btilde)

        x_prev = torch.cat((torch.zeros_like(x_seq[:, :1]), x_seq[:, :-1]), dim=1)
        x_prior_raw = torch.einsum("bkij,bkj->bki", Abar, x_prev) + b_prior
        x_prior_seq = torch.where(rv.unsqueeze(-1), x_prior_raw, x_prev)

        pos = torch.arange(k, device=device, dtype=torch.long).view(1, k)
        cnt = rv.sum(dim=1)
        any_valid = cnt > 0
        last_idx = torch.where(rv, pos, torch.full_like(pos, -1)).amax(dim=1).clamp_min(0)
        x_last = x_seq.gather(1, last_idx.view(b, 1, 1).expand(b, 1, self.TOTAL_DIM)).squeeze(1)
        x_last = torch.where(any_valid.unsqueeze(-1), x_last, torch.zeros_like(x_last))

        return {
            "x_seq": x_seq,
            "x_prior_seq": x_prior_seq,
            "x_last": x_last,
            "d_seq": x_seq[..., 0],
            "r_seq": x_seq[..., 1],
            "z_seq": x_seq[..., 2:],
            "d_prior_seq": x_prior_seq[..., 0],
            "r_prior_seq": x_prior_seq[..., 1],
            "d_last": x_last[:, 0],
            "r_last": x_last[:, 1],
            "z_last": x_last[:, 2:],
            "l_k": l_k,
            "u_Q": u_Q,
            "has_prev_Q": has_prev_Q,
            "e_Q": torch.where(m_Q_eff, l_k - x_prior_seq[..., 0], torch.zeros_like(l_k)),
            "m_Q": m_Q,
            "m_Q_eff": m_Q_eff,
            "m_V": m_V,
            "v_window_comp": obs["v_window_comp"],
            "K_d": K_d,
            "K_r": K_r,
            "a_k": a_k,
            "gamma_k": gamma_k,
            "tokens_h0_centered": tok_c,
            "Abar": Abar,
            "b_prior": b_prior,
            "Atilde": Atilde,
            "btilde": btilde,
        }
