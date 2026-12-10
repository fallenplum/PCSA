#!/usr/bin/env python3
"""Phase IntraMamba Stage 2: 4 Parameter-Matched (~180k) Single-Cycle Continuous Models.

Four Controlled Arms (sharing identical continuous 14d inputs, 41d bypass, 4-region single-cycle
readout, 4-stat cross-cycle aggregation, macro branch, certified anchor a_S, and 36-knot B3 decoder):
  - A0: Param-matched Multi-Scale Dilated Causal 1D-CNN backbone (~178k)
  - A1: Native 2-layer official mamba_ssm.Mamba2 with learned dt (dt_softplus=True) (~179k)
  - A2: A1 + Linear Physics-Time step (dt_eff = m_k * (dt/10) * softplus(dt_raw + dt_bias))
        + exact ZOH scaling on mamba_chunk_scan_combined scan input (~179k, exact parity with A1)
  - A3: A2 + Train-only Zero-Shortcut Pure-Excitation Overpotential Aux Forward & Huber Loss
        (eta_k zeroed + eta_obs_flag=0 on aux forward; non-neg R_0..R_4 + regularized eps_theta;
         aux grad on shared encoder dynamically clipped <= 15% of main SOH grad norm per step) (~184k)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from mamba_ssm import Mamba2
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
except ImportError:  # Allow CPU-only unit imports without mamba_ssm
    Mamba2 = None  # type: ignore[assignment]
    mamba_chunk_scan_combined = None  # type: ignore[assignment]

INTRA_ARMS: Tuple[str, ...] = ("A0", "A1", "A2", "A3")
ALL_INTRA_ARMS: Tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4")
L_MAX = 192
D_POINT_CONT = 10   # [i, eta, z, q_over_qnom, u_init, q1..q4, log1p(dt/10)]
D_POINT_IN = 14     # 10 cont + step_onehot(3) + eta_obs_flag(1)
D_BYPASS = 41
D_MACRO = 39
D_MODEL = 64
D_CYC_OUT = 96
K_KNOTS = 36
DT_REF_SEC = 10.0
DT_EFF_MAX = 50.0


class CausalDilatedBlock(nn.Module):
    """Residual causal dilated 1D-CNN block with strict right-padding zero masking."""

    def __init__(self, channels: int = D_MODEL, hidden: int = 48, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.dilation = dilation
        self.norm = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, hidden, kernel_size=kernel_size, dilation=dilation, padding=0)
        self.conv2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        # x: [N, L, C], m: [N, L, 1] float
        h = self.norm(x) * m
        h_t = F.pad(h.transpose(1, 2), (self.pad_left, 0))
        h_c = F.gelu(self.conv1(h_t))
        out = self.conv2(self.drop(h_c)).transpose(1, 2)
        return (x + out) * m


class MultiScaleDilatedCNNBackbone(nn.Module):
    """A0: 3-layer multi-scale dilated causal 1D-CNN backbone (receptive field = 125 tokens)."""

    def __init__(self, d_model: int = D_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            CausalDilatedBlock(d_model, hidden=48, kernel_size=5, dilation=1, dropout=dropout),
            CausalDilatedBlock(d_model, hidden=48, kernel_size=5, dilation=6, dropout=dropout),
            CausalDilatedBlock(d_model, hidden=48, kernel_size=5, dilation=24, dropout=dropout),
        ])

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        for blk in self.blocks:
            h = blk(h, m)
        return h * m


class PhysicsTimeZOHMamba2Layer(nn.Module):
    """Official mamba_ssm Mamba2 layer with strict padding zeroing and optional linear physics-time ZOH."""

    def __init__(self, d_model: int = D_MODEL, use_phys_time: bool = False) -> None:
        super().__init__()
        if Mamba2 is None or mamba_chunk_scan_combined is None:
            raise RuntimeError("mamba_ssm CUDA package is required for PhysicsTimeZOHMamba2Layer")
        self.use_phys_time = bool(use_phys_time)
        self.pre_norm = nn.LayerNorm(d_model)
        self.mamba2 = Mamba2(
            d_model=d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            headdim=16,
            ngroups=1,
            chunk_size=64,
        )
        assert self.mamba2.headdim == 16 and self.mamba2.ngroups == 1

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: torch.Tensor) -> torch.Tensor:
        # x: [N, L, D], valid_mask: [N, L] bool, dt_sec: [N, L] float32 (seconds)
        m = valid_mask.to(x.dtype).unsqueeze(-1)  # [N, L, 1]
        u = self.pre_norm(x) * m

        m2 = self.mamba2
        zxbcdt = m2.in_proj(u) * m
        z, xBC, dt_raw = torch.split(
            zxbcdt,
            [m2.d_ssm, m2.d_ssm + 2 * m2.ngroups * m2.d_state, m2.nheads],
            dim=-1,
        )
        # Zero right-padding BEFORE conv1d
        xBC_masked = xBC * m
        d_conv = int(m2.d_conv)
        xBC_t = F.pad(xBC_masked.transpose(1, 2), (d_conv - 1, 0))
        # Group-wise causal conv1d + silu, then STRICT zero mask AFTER conv1d
        xBC_conv = F.conv1d(xBC_t, m2.conv1d.weight, bias=m2.conv1d.bias, padding=0, groups=xBC_masked.shape[-1])
        xBC_act = m2.act(xBC_conv.transpose(1, 2)) * m

        x_ssm, B_ssm, C_ssm = torch.split(
            xBC_act,
            [m2.d_ssm, m2.ngroups * m2.d_state, m2.ngroups * m2.d_state],
            dim=-1,
        )
        x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=m2.headdim)
        B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=m2.ngroups)
        C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=m2.ngroups)
        A = -torch.exp(m2.A_log.float())  # [nheads], strictly negative

        if self.use_phys_time:
            # Linear physical time step: dt_eff = m_k * (dt_sec / 10) * softplus(dt_raw + dt_bias), clamped [0, 50]
            dt_soft = F.softplus(dt_raw.float() + m2.dt_bias.float().view(1, 1, -1))
            dt_eff = (m.float() * (dt_sec.float() / DT_REF_SEC).unsqueeze(-1) * dt_soft).clamp(0.0, DT_EFF_MAX)
            u_zoh = (dt_eff * (-A).view(1, 1, -1)).clamp_min(0.0)
            zoh_scale = torch.where(
                u_zoh > 1e-5,
                -torch.expm1(-u_zoh) / u_zoh.clamp_min(1e-5),
                1.0 - 0.5 * u_zoh,
            )
            x_scan = x_h * zoh_scale.unsqueeze(-1).to(x_h.dtype)
            y_scan = mamba_chunk_scan_combined(
                x_scan,
                dt_eff.to(x_h.dtype),
                A,
                B_g,
                C_g,
                chunk_size=m2.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
        else:
            # Native Mamba2 path: learned dt with dt_softplus=True
            dt_in = dt_raw * m
            y_scan = mamba_chunk_scan_combined(
                x_h,
                dt_in,
                A,
                B_g,
                C_g,
                chunk_size=m2.chunk_size,
                D=None,
                z=None,
                dt_bias=m2.dt_bias,
                dt_softplus=True,
            )

        # Unscaled feedthrough D * x_h strictly masked on padding outside scan
        if m2.D_has_hdim:
            D_term = rearrange(m2.D, "(h p) -> h p", p=m2.headdim).view(1, 1, m2.nheads, m2.headdim) * x_h
        else:
            D_term = m2.D.view(1, 1, m2.nheads, 1) * x_h
        m_h = m.unsqueeze(-1)  # [N, L, 1, 1]
        y_h = (y_scan + D_term) * m_h

        y_flat = rearrange(y_h, "b l h p -> b l (h p)")
        z_masked = z * m
        if m2.rmsnorm:
            y_normed = m2.norm(y_flat, z_masked)
        else:
            y_normed = y_flat * F.silu(z_masked)
        out = m2.out_proj(y_normed) * m
        return (x + out) * m


class Mamba2CycleBackbone(nn.Module):
    """2-layer official Mamba2 backbone (A1 native or A2/A3 physics-time ZOH)."""

    def __init__(self, d_model: int = D_MODEL, use_phys_time: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            PhysicsTimeZOHMamba2Layer(d_model=d_model, use_phys_time=use_phys_time),
            PhysicsTimeZOHMamba2Layer(d_model=d_model, use_phys_time=use_phys_time),
        ])

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: torch.Tensor) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        for layer in self.layers:
            h = layer(h, valid_mask, dt_sec)
        return h * m


class IntraMambaNet(nn.Module):
    """Unified 4-Arm Phase IntraMamba Architecture (~180k params)."""

    def __init__(self, arm: str, dropout: float = 0.1) -> None:
        super().__init__()
        if arm not in ALL_INTRA_ARMS:
            raise ValueError(f"Unknown arm {arm!r}, expected one of {ALL_INTRA_ARMS}")
        self.arm = arm
        self.use_mamba = arm in ("A1", "A2", "A3", "A4")
        self.use_phys_time = arm in ("A2", "A3")
        self.use_aux = arm in ("A3", "A4")

        # 1. Shared Point Projection + Single-Cycle Backbone (d_model=64)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        if self.use_mamba:
            self.cycle_backbone: nn.Module = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=self.use_phys_time)
        else:
            self.cycle_backbone = MultiScaleDilatedCNNBackbone(d_model=D_MODEL, dropout=dropout)

        # 2. Per-Cycle Fusion (4 key regions * 64 + 4 flags + 41 bypass = 301 -> 144 -> 96)
        self.cyc_fuse = nn.Sequential(
            nn.Linear(4 * D_MODEL + 4 + D_BYPASS, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-State Encoder (39 -> 96 -> 96)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Cross-Cycle Statistical Aggregation (4 * 96 + 96 = 480 -> 96) + 36-Knot B3 Head
        self.agg_proj = nn.Sequential(
            nn.Linear(4 * D_CYC_OUT + D_CYC_OUT, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.b3_head = nn.Linear(D_CYC_OUT, K_KNOTS)
        with torch.no_grad():
            nn.init.normal_(self.b3_head.weight, std=1e-3)
            self.b3_head.bias.zero_()

        # 5. A3 Train-Only Zero-Shortcut Pure-Excitation Physical Voltage Aux Head
        if self.use_aux:
            self.aux_r_head = nn.Sequential(
                nn.Linear(4 * D_MODEL, 16),
                nn.GELU(),
                nn.Linear(16, 5),  # R_0, R_1..R_4 (>= 0 via softplus)
            )
            self.aux_eps_head = nn.Sequential(
                nn.Linear(D_MODEL, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            with torch.no_grad():
                self.aux_r_head[-1].bias.fill_(-2.0)
                nn.init.zeros_(self.aux_eps_head[-1].weight)
                nn.init.zeros_(self.aux_eps_head[-1].bias)

    @staticmethod
    def _readout_4_regions(
        h: torch.Tensor,         # [N, L, 64]
        step_id: torch.Tensor,   # [N, L] uint8 (0=chg, 1=rest, 2=dis, 3=pad)
        z_raw: torch.Tensor,     # [N, L] float (0..1 SOC progress, 1->0 during discharge)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract 4 fixed physical key-region summaries per cycle: chg_mean, chg_rest_end, dis_mean, dis_tail20."""
        N, L, _ = h.shape
        dt = h.dtype
        pos = torch.arange(L, device=h.device).unsqueeze(0).expand(N, L)

        def _masked_mean(msk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            cnt = msk.sum(dim=1, keepdim=True)
            has = (cnt > 0).to(dt)
            denom = cnt.clamp_min(1).to(dt).unsqueeze(-1)
            mean_v = (h * msk.to(dt).unsqueeze(-1)).sum(dim=1) / denom.squeeze(1)
            return torch.where(has > 0, mean_v, 0.0), has.squeeze(-1)

        # Region 1: Charge mean (step == 0)
        m_chg = step_id == 0
        r1, f1 = _masked_mean(m_chg)

        # Region 2: End of Charge / Rest (last token with step in {0, 1})
        m_cr = (step_id == 0) | (step_id == 1)
        f2 = m_cr.any(dim=1).to(dt)
        idx2 = torch.where(m_cr, pos, -1).argmax(dim=1).clamp_min(0)
        r2 = torch.where(
            f2.unsqueeze(-1) > 0,
            h.gather(1, idx2.view(N, 1, 1).expand(N, 1, D_MODEL)).squeeze(1),
            0.0,
        )

        # Region 3: Discharge mean (step == 2)
        m_dis = step_id == 2
        r3, f3 = _masked_mean(m_dis)

        # Region 4: Discharge final 20% capacity mean (step==2 & z<=0.20, fallback last step==2)
        m_tail = m_dis & (z_raw <= 0.20 + 1e-6)
        cnt_tail = m_tail.sum(dim=1, keepdim=True)
        has_tail = cnt_tail > 0
        # Fallback: last discharge token if m_dis exists but z_raw <= 0.20 empty
        idx_last_dis = torch.where(m_dis, pos, -1).argmax(dim=1).clamp_min(0)
        r_last_dis = h.gather(1, idx_last_dis.view(N, 1, 1).expand(N, 1, D_MODEL)).squeeze(1)
        r_tail_mean = (h * m_tail.to(dt).unsqueeze(-1)).sum(dim=1) / cnt_tail.clamp_min(1).to(dt)
        has_dis = m_dis.any(dim=1)
        r4 = torch.where(has_tail, r_tail_mean, torch.where(has_dis.unsqueeze(-1), r_last_dis, 0.0))
        f4 = has_dis.to(dt)

        feats = torch.cat([r1, r2, r3, r4], dim=-1)  # [N, 256]
        flags = torch.stack([f1, f2, f3, f4], dim=-1)  # [N, 4]
        return feats, flags

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,    # [N_act, L, 14]
        dt_sec: torch.Tensor,   # [N_act, L]
        step_id: torch.Tensor,  # [N_act, L]
        z_raw: torch.Tensor,    # [N_act, L]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = self._readout_4_regions(h_seq, step_id, z_raw)
        return h_seq, r_feats, r_flags

    def forward_b3_knots(
        self,
        pt_in_full: torch.Tensor,   # [B, S_max, L, 14]
        dt_sec_full: torch.Tensor,  # [B, S_max, L]
        step_full: torch.Tensor,    # [B, S_max, L]
        z_raw_full: torch.Tensor,   # [B, S_max, L]
        bypass_full: torch.Tensor,  # [B, S_max, 41]
        cyc_valid: torch.Tensor,    # [B, S_max] bool
        x_macro: torch.Tensor,      # [B, 39]
        s_len: torch.Tensor,        # [B] int64 (10/25/50/100)
        *,
        eta_aux_bundle: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Compact-pack ONLY active valid cycles <= s_len, encode cycles, aggregate, decode B3."""
        B, S_max, L, _ = pt_in_full.shape
        cyc_idx = torch.arange(1, S_max + 1, device=pt_in_full.device).unsqueeze(0)  # [1, S]
        causal_mask = cyc_valid & (cyc_idx <= s_len.view(B, 1))

        act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
        n_act = int(act_b.numel())
        assert n_act > 0, "Empty valid cycles in batch!"

        pt_act = pt_in_full[act_b, act_c]       # [N_act, L, 14]
        dt_act = dt_sec_full[act_b, act_c]      # [N_act, L]
        st_act = step_full[act_b, act_c]        # [N_act, L]
        z_act = z_raw_full[act_b, act_c]        # [N_act, L]
        bp_act = bypass_full[act_b, act_c]      # [N_act, 41]

        # Trim trailing padded columns across this active batch (chunk-size multiple for Mamba2 alignment)
        max_nv = int((st_act < 3).sum(dim=1).max().item())
        L_trim = max(64, ((max_nv + 63) // 64) * 64)
        L_trim = min(L, L_trim)
        pt_act = pt_act[:, :L_trim, :]
        dt_act = dt_act[:, :L_trim]
        st_act = st_act[:, :L_trim]
        z_act = z_act[:, :L_trim]

        _, r_feats, r_flags = self.encode_cycles_packed(pt_act, dt_act, st_act, z_act)
        cyc_lat = self.cyc_fuse(torch.cat([r_feats, r_flags, bp_act], dim=-1))  # [N_act, 96]

        # Unpack to [B, S_max, 96] strictly masked by causal_mask
        grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=pt_in_full.device)
        grid[act_b, act_c] = cyc_lat

        cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)  # [B, S_max, 1]
        cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)  # [B, 1]

        # Cross-cycle 4 robust summaries (strictly <= s_len):
        # 1) Reference 1..3 cycles mean
        m_ref = causal_mask & (cyc_idx <= 3)
        cnt_ref = m_ref.sum(dim=1).to(cyc_lat.dtype).unsqueeze(-1)
        sum_ref = (grid * m_ref.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1)
        # Fallback to full mean if no valid cycle in 1..3 (rare)
        c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot
        c_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)

        # 2) Endpoint S (last valid cycle <= s_len)
        last_idx = torch.where(causal_mask, cyc_idx - 1, -1).argmax(dim=1).clamp_min(0)
        c_end = grid.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D_CYC_OUT)).squeeze(1)

        # 3) Full prefix mean
        # c_full_mean already computed

        # 4) Second half minus first half over valid cycles in prefix (order-aware stage delta)
        # Rank valid cycles 0..cnt-1 within each cell
        rk = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1  # 0-based rank
        half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2  # ceil(cnt / 2)
        m_first = causal_mask & (rk < half_pt)
        m_second = causal_mask & (rk >= half_pt)
        c_h1 = (grid * m_first.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        c_h2 = (grid * m_second.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        has_both_halves = (m_first.any(dim=1) & m_second.any(dim=1)).to(cyc_lat.dtype).unsqueeze(-1)
        c_half_diff = (c_h2 - c_h1) * has_both_halves

        h_mac = self.macro_enc(x_macro)
        h_fin = self.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
        knots = self.b3_head(h_fin)

        aux_out: Optional[Dict[str, torch.Tensor]] = None
        if self.use_aux and eta_aux_bundle is not None:
            aux_out = self.compute_aux_overpotential_loss(
                pt_act=pt_act,
                dt_act=dt_act,
                st_act=st_act,
                z_act=z_act,
                raw_iq_act=eta_aux_bundle["iq_raw_full"][act_b, act_c, :L_trim, :],
                eta_raw_act=eta_aux_bundle["eta_raw_full"][act_b, act_c, :L_trim],
                u_valid_act=eta_aux_bundle["u_valid_full"][act_b] & (st_act < 3),
            )

        return knots, aux_out

    def compute_aux_overpotential_loss(
        self,
        pt_act: torch.Tensor,      # [N_act, L_trim, 14]
        dt_act: torch.Tensor,      # [N_act, L_trim]
        st_act: torch.Tensor,      # [N_act, L_trim]
        z_act: torch.Tensor,       # [N_act, L_trim]
        raw_iq_act: torch.Tensor,  # [N_act, L_trim, 5] unstandardized [i_raw, q1, q2, q3, q4]
        eta_raw_act: torch.Tensor, # [N_act, L_trim] unstandardized (V - U_init)
        u_valid_act: torch.Tensor, # [N_act, L_trim] bool (u_init_valid & token valid)
    ) -> Dict[str, torch.Tensor]:
        """Pure-excitation forward zeroing eta_k (col 1) AND eta_obs_flag (col 13) to prevent any shortcut."""
        pt_zero_eta = pt_act.clone()
        pt_zero_eta[:, :, 1] = 0.0
        pt_zero_eta[:, :, 13] = 0.0

        h_aux, r_aux, _ = self.encode_cycles_packed(pt_zero_eta, dt_act, st_act, z_act)
        r_raw = self.aux_r_head(r_aux)
        R_coeffs = 0.5 * F.softplus(r_raw)  # strictly positive [N_act, 5] in V/C

        eps_k = 0.10 * torch.tanh(self.aux_eps_head(h_aux).squeeze(-1))  # [N_act, L_trim]
        eta_lin = torch.sum(R_coeffs.unsqueeze(1) * raw_iq_act, dim=-1)  # [N_act, L_trim]
        eta_hat = eta_lin + eps_k

        # Supervise ONLY active charge/discharge points with |i_raw| >= 0.05 C & valid U_init
        i_raw = raw_iq_act[:, :, 0]
        sup_mask = u_valid_act & ((st_act == 0) | (st_act == 2)) & (i_raw.abs() >= 0.05) & torch.isfinite(eta_raw_act)
        if sup_mask.any():
            diff_mv_scaled = (eta_hat[sup_mask] - eta_raw_act[sup_mask]) / 0.1
            huber = F.huber_loss(diff_mv_scaled, torch.zeros_like(diff_mv_scaled), delta=1.0, reduction="mean")
            eps_reg = 1e-3 * torch.mean(eps_k[sup_mask] ** 2)
            loss_aux = huber + eps_reg
            rmse_v = torch.sqrt(torch.mean((eta_hat[sup_mask] - eta_raw_act[sup_mask]) ** 2)).detach()
        else:
            loss_aux = 0.0 * eta_hat.sum()
            rmse_v = torch.zeros((), device=pt_act.device)

        return {
            "loss_aux": loss_aux,
            "rmse_v": rmse_v,
            "n_sup_pts": sup_mask.sum().detach(),
            "R_coeffs_mean": R_coeffs.mean(dim=0).detach(),
        }

    def shared_encoder_params(self) -> List[nn.Parameter]:
        """Parameters shared between SOH forward and A3 aux forward."""
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params


def build_intramamba_param_groups(model: nn.Module, wd_main: float = 0.05, wd_b3: float = 0.1) -> List[Dict[str, Any]]:
    """Strict AdamW param grouping: WD=0 for Mamba2 specials/Norms/biases, WD=0.1 b3_head, WD=0.05 trunk."""
    no_decay, b3_decay, main_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_special = getattr(p, "_no_weight_decay", False) or any(
            tok in name for tok in (".A_log", ".D", ".dt_bias", "norm.", "_norm.", "bias")
        )
        if name.endswith(".bias") or is_special or p.ndim < 2:
            no_decay.append(p)
        elif name.startswith("b3_head."):
            b3_decay.append(p)
        else:
            main_decay.append(p)
    groups = []
    if main_decay:
        groups.append({"params": main_decay, "weight_decay": float(wd_main)})
    if b3_decay:
        groups.append({"params": b3_decay, "weight_decay": float(wd_b3)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def make_intramamba_model(arm: str, dropout: float = 0.1) -> IntraMambaNet:
    return IntraMambaNet(arm=arm, dropout=dropout)
