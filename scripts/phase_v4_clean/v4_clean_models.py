#!/usr/bin/env python3
"""Phase V4-Clean: Condition-Adaptive Single-Cycle Mamba2 Models (4 Controlled Variants).

All 4 variants inherit 100% identical architecture, initialization, 4-region readout, 4-stat cross-cycle
aggregation, macro encoder, certified anchor a_S, 36-knot B3 decoder, and 15%-capped RC overpotential
auxiliary head from frozen A0 (ElectroSSM-Lite, 176,042 train / 170,788 infer params).

Modulation is applied to BOTH Layer 1 and Layer 2 of the single-cycle Mamba2 backbone using ONLY the
13-dim Train_578-standardized static physical condition vector c_cond = x_macro[:, :13]:
  - C2_ZOH       : dt_mod = dt * s_h, x_mod = x, D on x_orig  (ZOH steady-state DC gain conserved; +224 params)
  - C2_DecayOnly : dt_mod = dt * s_h, x_mod = x / s_h, D=None inside scan + external D * x_orig (+224 params)
  - C5_WriteOnly : dt_mod = dt,       x_mod = x * s_h, D=None inside scan + external D * x_orig (+224 params)
  - C1_FiLM      : x_film = (x * s_gamma + beta) * m_h, dt unchanged, D on x_film (+448 params; auto-bottleneck if >=500)

All modulation heads are strictly zero-initialized so Epoch-0 output matches A0 (< 1e-5).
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
except ImportError:
    Mamba2 = None  # type: ignore[assignment]
    mamba_chunk_scan_combined = None  # type: ignore[assignment]

from scripts.phase_electrossm_lite.electrossm_lite_models import (
    D_MACRO_LITE,
    build_variant_from_full_init,
    count_train_and_infer_params,
)
from scripts.phase_intramamba.intramamba_models import (
    D_CYC_OUT,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
    IntraMambaNet,
    build_intramamba_param_groups,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

V4_VARIANTS: Tuple[str, ...] = ("C1_FiLM", "C2_ZOH", "C2_DecayOnly", "C5_WriteOnly")
D_COND = 13  # x_macro[:, :13]: strictly static physical condition Z
LOG2 = math.log(2.0)
DELTA_PARAM_MAX_EXCLUSIVE = 500
FILM_BOTTLENECK_DIM = 4

COND_FEATURE_NAMES: Tuple[str, ...] = (
    "is_lfp",
    "is_nmc",
    "is_nca",
    "is_lco",
    "is_si",
    "log_nom_q",
    "dod",
    "vmin_v",
    "vmax_v",
    "log1p_chg_crate",
    "log1p_dis_crate",
    "temp_c",
    "temp_is_finite",
)


def _compute_D_term(m2: nn.Module, x_in: torch.Tensor) -> torch.Tensor:
    """Compute exact Mamba2 skip connection D * x_in with shape [N, L, H, P]."""
    if m2.D_has_hdim:
        return rearrange(m2.D, "(h p) -> h p", p=m2.headdim).view(1, 1, m2.nheads, m2.headdim) * x_in
    return m2.D.view(1, 1, m2.nheads, 1) * x_in


class CondModMamba2Layer(nn.Module):
    """Single-cycle official Mamba2 layer with strictly bounded, zero-initialized condition modulation."""

    def __init__(
        self,
        mode: str,
        d_model: int = D_MODEL,
        d_cond: int = D_COND,
        film_in_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if Mamba2 is None or mamba_chunk_scan_combined is None:
            raise RuntimeError("mamba_ssm CUDA package is required for CondModMamba2Layer")
        if mode not in V4_VARIANTS:
            raise ValueError(f"Unknown V4 mode {mode!r}, expected one of {V4_VARIANTS}")

        self.mode = mode
        self.d_model = int(d_model)
        self.d_cond = int(d_cond)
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
        self.nheads = int(self.mamba2.nheads)

        if mode in ("C2_ZOH", "C2_DecayOnly", "C5_WriteOnly"):
            self.cond_head: Optional[nn.Linear] = nn.Linear(self.d_cond, self.nheads)
            self.head_gamma: Optional[nn.Linear] = None
            self.head_beta: Optional[nn.Linear] = None
            with torch.no_grad():
                nn.init.zeros_(self.cond_head.weight)
                nn.init.zeros_(self.cond_head.bias)
        else:
            # C1_FiLM: per-head zero-initialized gamma & beta
            in_d = int(film_in_dim) if film_in_dim is not None else self.d_cond
            self.cond_head = None
            self.head_gamma = nn.Linear(in_d, self.nheads)
            self.head_beta = nn.Linear(in_d, self.nheads)
            with torch.no_grad():
                nn.init.zeros_(self.head_gamma.weight)
                nn.init.zeros_(self.head_gamma.bias)
                nn.init.zeros_(self.head_beta.weight)
                nn.init.zeros_(self.head_beta.bias)

    def compute_mod_params(self, c_in: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute bounded modulation parameters from c_in [N, d_in]."""
        if self.mode in ("C2_ZOH", "C2_DecayOnly", "C5_WriteOnly"):
            assert self.cond_head is not None
            g_h = LOG2 * torch.tanh(self.cond_head(c_in).float())  # [N, H] in (-log(2), +log(2))
            s_h = torch.exp(g_h)                                    # [N, H] in (0.5, 2.0)
            return {"g_h": g_h, "s_h": s_h}
        assert self.head_gamma is not None and self.head_beta is not None
        g_gamma = LOG2 * torch.tanh(self.head_gamma(c_in).float())  # [N, H] in (-log(2), +log(2))
        s_gamma = torch.exp(g_gamma)                                # [N, H] in (0.5, 2.0)
        beta = torch.tanh(self.head_beta(c_in).float())             # [N, H] in (-1, 1)
        return {"g_h": g_gamma, "s_h": s_gamma, "beta": beta}

    def _prepare_scan_inputs(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = valid_mask.to(x.dtype).unsqueeze(-1)  # [N, L, 1]
        u = self.pre_norm(x) * m

        m2 = self.mamba2
        zxbcdt = m2.in_proj(u) * m
        z, xBC, dt_raw = torch.split(
            zxbcdt,
            [m2.d_ssm, m2.d_ssm + 2 * m2.ngroups * m2.d_state, m2.nheads],
            dim=-1,
        )
        # Strict right-padding zeroing BEFORE and AFTER causal conv1d (exact A0 parity)
        xBC_masked = xBC * m
        d_conv = int(m2.d_conv)
        xBC_t = F.pad(xBC_masked.transpose(1, 2), (d_conv - 1, 0))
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
        A = -torch.exp(m2.A_log.float())  # [H], strictly negative

        dt_in = dt_raw * m
        dt_base = F.softplus(dt_in.float() + m2.dt_bias.float().view(1, 1, -1))  # [N, L, H]
        return m, z, x_h, B_g, C_g, A, dt_base, m.unsqueeze(-1)

    def _finish_output(
        self,
        x: torch.Tensor,
        y_h: torch.Tensor,
        z: torch.Tensor,
        m: torch.Tensor,
    ) -> torch.Tensor:
        m2 = self.mamba2
        y_flat = rearrange(y_h, "b l h p -> b l (h p)")
        z_masked = z * m
        if m2.rmsnorm:
            y_normed = m2.norm(y_flat, z_masked)
        else:
            y_normed = y_flat * F.silu(z_masked)
        out = m2.out_proj(y_normed) * m
        return (x + out) * m

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        dt_sec: torch.Tensor,
        c_in: torch.Tensor,
        *,
        return_mod: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        del dt_sec  # Native learned dt path (exact A0 parity)
        m2 = self.mamba2
        m, z, x_h, B_g, C_g, A, dt_base, m_h = self._prepare_scan_inputs(x, valid_mask)
        mod = self.compute_mod_params(c_in)

        if self.mode == "C2_ZOH":
            s_h = mod["s_h"]  # [N, H]
            dt_mod = (dt_base * s_h.unsqueeze(1)).to(x_h.dtype)
            y_scan = mamba_chunk_scan_combined(
                x_h,
                dt_mod,
                A,
                B_g,
                C_g,
                chunk_size=m2.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
            # Identical to D=m2.D inside scan since x_mod == x_h; masked cleanly on right-padding
            D_term = _compute_D_term(m2, x_h)
            y_h = (y_scan + D_term) * m_h
        elif self.mode == "C2_DecayOnly":
            s_h = mod["s_h"]  # [N, H]
            dt_mod = (dt_base * s_h.unsqueeze(1)).to(x_h.dtype)
            x_mod = (x_h.float() / s_h.unsqueeze(1).unsqueeze(-1)).to(x_h.dtype)
            y_scan = mamba_chunk_scan_combined(
                x_mod,
                dt_mod,
                A,
                B_g,
                C_g,
                chunk_size=m2.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
            # Unscaled skip connection D * x_orig strictly isolated from 1/s_h
            D_term = _compute_D_term(m2, x_h)
            y_h = (y_scan + D_term) * m_h
        elif self.mode == "C5_WriteOnly":
            s_h = mod["s_h"]  # [N, H]
            dt_mod = dt_base.to(x_h.dtype)
            x_mod = (x_h.float() * s_h.unsqueeze(1).unsqueeze(-1)).to(x_h.dtype)
            y_scan = mamba_chunk_scan_combined(
                x_mod,
                dt_mod,
                A,
                B_g,
                C_g,
                chunk_size=m2.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
            # Unscaled skip connection D * x_orig strictly isolated from s_h
            D_term = _compute_D_term(m2, x_h)
            y_h = (y_scan + D_term) * m_h
        else:
            # C1_FiLM: modulate post-conv scan input x_film = (x * s_gamma + beta) * m_h; dt and A untouched; D acts on x_film
            s_gamma = mod["s_h"]   # [N, H]
            beta = mod["beta"]     # [N, H]
            x_film = (
                x_h.float() * s_gamma.unsqueeze(1).unsqueeze(-1) + beta.unsqueeze(1).unsqueeze(-1)
            ).to(x_h.dtype) * m_h
            dt_mod = dt_base.to(x_h.dtype)
            y_scan = mamba_chunk_scan_combined(
                x_film,
                dt_mod,
                A,
                B_g,
                C_g,
                chunk_size=m2.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
            D_term = _compute_D_term(m2, x_film)
            y_h = (y_scan + D_term) * m_h

        out = self._finish_output(x, y_h, z, m)
        return out, (mod if return_mod else None)

    def forward_explicit_reference(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        c_in: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-PyTorch step-by-step recurrence reference (for Stage 0 Assertion 2 mathematical proof)."""
        m2 = self.mamba2
        m, z, x_h, B_g, C_g, A, dt_base, m_h = self._prepare_scan_inputs(x, valid_mask)
        mod = self.compute_mod_params(c_in)

        N, L, H, P = x_h.shape
        N_st = B_g.shape[-1]
        assert B_g.shape[2] == 1 and C_g.shape[2] == 1

        if self.mode == "C2_ZOH":
            s_decay = mod["s_h"].double()
            s_write = mod["s_h"].double()
            x_eff = x_h.double()
            x_D = x_h
        elif self.mode == "C2_DecayOnly":
            s_decay = mod["s_h"].double()
            s_write = torch.ones_like(s_decay)
            x_eff = x_h.double()
            x_D = x_h
        elif self.mode == "C5_WriteOnly":
            s_decay = torch.ones_like(mod["s_h"].double())
            s_write = mod["s_h"].double()
            x_eff = x_h.double()
            x_D = x_h
        else:
            s_decay = torch.ones((N, H), dtype=torch.float64, device=x.device)
            s_write = torch.ones((N, H), dtype=torch.float64, device=x.device)
            x_film = (
                x_h.float() * mod["s_h"].unsqueeze(1).unsqueeze(-1) + mod["beta"].unsqueeze(1).unsqueeze(-1)
            ).to(x_h.dtype) * m_h
            x_eff = x_film.double()
            x_D = x_film

        A_d = A.double().view(1, H)                    # [1, H]
        dt_d = dt_base.double()                        # [N, L, H]
        B_d = B_g[:, :, 0, :].double()                 # [N, L, N_st]
        C_d = C_g[:, :, 0, :].double()                 # [N, L, N_st]

        state = torch.zeros((N, H, P, N_st), dtype=torch.float64, device=x.device)
        ys = []
        for k in range(L):
            dt_k = dt_d[:, k, :]                       # [N, H]
            a_bar = torch.exp(A_d * dt_k * s_decay)    # [N, H]
            w_k = dt_k * s_write                       # [N, H]
            # H_k = exp(A_h * dt_k * s_decay) * H_{k-1} + (dt_k * s_write) * X_k * B_k^T
            state = (
                a_bar[:, :, None, None] * state
                + w_k[:, :, None, None] * x_eff[:, k, :, :, None] * B_d[:, k, None, None, :]
            )
            y_k = torch.einsum("bhpn,bn->bhp", state, C_d[:, k, :])  # [N, H, P]
            ys.append(y_k)

        y_scan = torch.stack(ys, dim=1).to(x_h.dtype)
        D_term = _compute_D_term(m2, x_D)
        y_h = (y_scan + D_term) * m_h
        return self._finish_output(x, y_h, z, m)


class CondModMamba2Backbone(nn.Module):
    """2-layer condition-adaptive official Mamba2 backbone with automatic C1_FiLM < 500 param budget guard."""

    def __init__(self, mode: str, d_model: int = D_MODEL, d_cond: int = D_COND) -> None:
        super().__init__()
        self.mode = mode
        self.d_model = int(d_model)
        self.d_cond = int(d_cond)

        # Peek nheads for FiLM parameter budget check
        nheads_est = (d_model * 2) // 16  # 8
        film_direct_params = 2 * 2 * (d_cond + 1) * nheads_est
        self.film_use_bottleneck = (mode == "C1_FiLM") and (film_direct_params >= DELTA_PARAM_MAX_EXCLUSIVE)
        if self.film_use_bottleneck:
            self.film_bottleneck: Optional[nn.Module] = nn.Sequential(
                nn.Linear(d_cond, FILM_BOTTLENECK_DIM),
                nn.Tanh(),
            )
            film_in_dim: Optional[int] = FILM_BOTTLENECK_DIM
        else:
            self.film_bottleneck = None
            film_in_dim = None

        self.layers = nn.ModuleList([
            CondModMamba2Layer(mode=mode, d_model=d_model, d_cond=d_cond, film_in_dim=film_in_dim),
            CondModMamba2Layer(mode=mode, d_model=d_model, d_cond=d_cond, film_in_dim=film_in_dim),
        ])

    def _project_cond(self, c_cond: torch.Tensor) -> torch.Tensor:
        if self.film_bottleneck is not None:
            return self.film_bottleneck(c_cond)
        return c_cond

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        dt_sec: torch.Tensor,
        c_cond: torch.Tensor,
        *,
        return_mod: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        c_in = self._project_cond(c_cond)
        mods: List[Dict[str, torch.Tensor]] = []
        for layer in self.layers:
            h, mod = layer(h, valid_mask, dt_sec, c_in, return_mod=return_mod)
            if return_mod and mod is not None:
                mods.append(mod)
        return h * m, (mods if return_mod else None)

    def forward_explicit_reference(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        c_cond: torch.Tensor,
    ) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        c_in = self._project_cond(c_cond)
        for layer in self.layers:
            h = layer.forward_explicit_reference(h, valid_mask, c_in)
        return h * m


class V4CleanNet(nn.Module):
    """Exact A0 (ElectroSSM-Lite) with Condition-Adaptive Intra-Cycle Mamba2 (C1_FiLM / C2_ZOH / C2_DecayOnly / C5_WriteOnly)."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in V4_VARIANTS:
            raise ValueError(f"Unknown V4 variant {variant!r}, expected one of {V4_VARIANTS}")
        self.variant = variant
        self.use_bypass = False
        self.use_soh_stats = False
        self.use_aux = True
        self.macro_dim = D_MACRO_LITE

        # 1. Shared Point Projection + Condition-Adaptive 2-Layer Official Mamba2
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = CondModMamba2Backbone(mode=variant, d_model=D_MODEL, d_cond=D_COND)

        # 2. Per-Cycle Fusion: 260 -> 144 -> 96 (exact A0)
        cyc_in_dim = 4 * D_MODEL + 4
        self.cyc_fuse = nn.Sequential(
            nn.Linear(cyc_in_dim, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-State Encoder: 17 -> 96 -> 96 (exact A0)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Cross-Cycle 4-Stats Aggregation (480 -> 96) + 36-Knot B3 Head (exact A0)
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

        # 5. Train-Only Zero-Shortcut Pure-Excitation RC Overpotential Aux Head (exact A0)
        self.aux_r_head = nn.Sequential(
            nn.Linear(4 * D_MODEL, 16),
            nn.GELU(),
            nn.Linear(16, 5),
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
        h: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return IntraMambaNet._readout_4_regions(h, step_id, z_raw)

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
        c_cond: torch.Tensor,
        *,
        return_mod: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq, mods = self.cycle_backbone(h0, valid_mask, dt_sec, c_cond, return_mod=return_mod)
        r_feats, r_flags = self._readout_4_regions(h_seq, step_id, z_raw)
        return h_seq, r_feats, r_flags, mods

    def forward_b3_knots(
        self,
        pt_in_full: torch.Tensor,
        dt_sec_full: torch.Tensor,
        step_full: torch.Tensor,
        z_raw_full: torch.Tensor,
        bypass_full: Optional[torch.Tensor],
        cyc_valid: torch.Tensor,
        x_macro: torch.Tensor,
        s_len: torch.Tensor,
        *,
        eta_aux_bundle: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        del bypass_full  # ElectroSSM-Lite uses 0d bypass
        B, S_max, L, _ = pt_in_full.shape
        cyc_idx = torch.arange(1, S_max + 1, device=pt_in_full.device).unsqueeze(0)
        causal_mask = cyc_valid & (cyc_idx <= s_len.view(B, 1))

        act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
        assert int(act_b.numel()) > 0, "Empty valid cycles in batch!"

        pt_act = pt_in_full[act_b, act_c]
        dt_act = dt_sec_full[act_b, act_c]
        st_act = step_full[act_b, act_c]
        z_act = z_raw_full[act_b, act_c]
        c_cond_act = x_macro[act_b, :D_COND]  # [N_act, 13], broadcast across cycles per cell

        max_nv = int((st_act < 3).sum(dim=1).max().item())
        L_trim = min(L, max(64, ((max_nv + 63) // 64) * 64))
        pt_act = pt_act[:, :L_trim, :]
        dt_act = dt_act[:, :L_trim]
        st_act = st_act[:, :L_trim]
        z_act = z_act[:, :L_trim]

        _, r_feats, r_flags, _ = self.encode_cycles_packed(pt_act, dt_act, st_act, z_act, c_cond_act)
        cyc_in = torch.cat([r_feats, r_flags], dim=-1)
        cyc_lat = self.cyc_fuse(cyc_in)

        grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=pt_in_full.device)
        grid[act_b, act_c] = cyc_lat

        cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)
        cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        m_ref = causal_mask & (cyc_idx <= 3)
        cnt_ref = m_ref.sum(dim=1).to(cyc_lat.dtype).unsqueeze(-1)
        sum_ref = (grid * m_ref.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1)
        c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot
        c_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)

        last_idx = torch.where(causal_mask, cyc_idx - 1, -1).argmax(dim=1).clamp_min(0)
        c_end = grid.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D_CYC_OUT)).squeeze(1)

        rk = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1
        half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2
        m_first = causal_mask & (rk < half_pt)
        m_second = causal_mask & (rk >= half_pt)
        c_h1 = (grid * m_first.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        c_h2 = (grid * m_second.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        has_both = (m_first.any(dim=1) & m_second.any(dim=1)).to(cyc_lat.dtype).unsqueeze(-1)
        c_half_diff = (c_h2 - c_h1) * has_both

        mac_in = x_macro[:, :D_MACRO_LITE]
        h_mac = self.macro_enc(mac_in)
        h_fin = self.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
        knots = self.b3_head(h_fin)

        aux_out: Optional[Dict[str, torch.Tensor]] = None
        if self.use_aux and eta_aux_bundle is not None:
            aux_out = self.compute_aux_overpotential_loss(
                pt_act=pt_act,
                dt_act=dt_act,
                st_act=st_act,
                z_act=z_act,
                c_cond_act=c_cond_act,
                raw_iq_act=eta_aux_bundle["iq_raw_full"][act_b, act_c, :L_trim, :],
                eta_raw_act=eta_aux_bundle["eta_raw_full"][act_b, act_c, :L_trim],
                u_valid_act=eta_aux_bundle["u_valid_full"][act_b] & (st_act < 3),
            )
        return knots, aux_out

    def compute_aux_overpotential_loss(
        self,
        pt_act: torch.Tensor,
        dt_act: torch.Tensor,
        st_act: torch.Tensor,
        z_act: torch.Tensor,
        c_cond_act: torch.Tensor,
        raw_iq_act: torch.Tensor,
        eta_raw_act: torch.Tensor,
        u_valid_act: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pt_zero_eta = pt_act.clone()
        pt_zero_eta[:, :, 1] = 0.0
        pt_zero_eta[:, :, 13] = 0.0

        h_aux, r_aux, _, _ = self.encode_cycles_packed(pt_zero_eta, dt_act, st_act, z_act, c_cond_act)
        r_raw = self.aux_r_head(r_aux)
        R_coeffs = 0.5 * F.softplus(r_raw)

        eps_k = 0.10 * torch.tanh(self.aux_eps_head(h_aux).squeeze(-1))
        eta_lin = torch.sum(R_coeffs.unsqueeze(1) * raw_iq_act, dim=-1)
        eta_hat = eta_lin + eps_k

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
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params

    def cond_mod_params(self) -> List[Tuple[str, nn.Parameter]]:
        out: List[Tuple[str, nn.Parameter]] = []
        for n, p in self.named_parameters():
            if any(tok in n for tok in ("cond_head", "head_gamma", "head_beta", "film_bottleneck")):
                out.append((n, p))
        return out

    def extract_layer_mod_params(self, c_cond: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        """Extract [Layer 0, Layer 1] modulation dicts {g_h, s_h, ...} for given c_cond [N, 13]."""
        c_in = self.cycle_backbone._project_cond(c_cond)
        return [layer.compute_mod_params(c_in) for layer in self.cycle_backbone.layers]


def build_v4_model_from_a0_init(
    variant: str,
    seed: int,
    device: torch.device,
    dropout: float = 0.1,
) -> V4CleanNet:
    """Copy exact A0 (ElectroSSM-Lite) seed initialization into shared trunk; modulation heads stay strictly zero-init."""
    a0 = build_variant_from_full_init("ElectroSSM-Lite", seed=seed, device=torch.device("cpu"), dropout=dropout)
    a0_sd = a0.state_dict()
    with isolated_cpu_seed(seed):
        model = V4CleanNet(variant=variant, dropout=dropout)
    tgt_sd = model.state_dict()

    loaded_keys = set()
    new_sd: Dict[str, torch.Tensor] = {}
    for k, v in tgt_sd.items():
        if k in a0_sd:
            assert a0_sd[k].shape == v.shape, f"Shape mismatch on {k}: {a0_sd[k].shape} vs {v.shape}"
            new_sd[k] = a0_sd[k].clone()
            loaded_keys.add(k)
        else:
            # Must be one of the newly added condition modulation parameters
            assert any(tok in k for tok in ("cond_head", "head_gamma", "head_beta", "film_bottleneck")), (
                f"Unexpected missing A0 key: {k}"
            )
            new_sd[k] = v.clone()

    assert len(loaded_keys) == len(a0_sd), f"Unmatched A0 keys: {set(a0_sd) - loaded_keys}"
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


def run_aux_packed_v4(
    model: V4CleanNet,
    bt: Dict[str, torch.Tensor],
    act_b: torch.Tensor,
    act_c: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    st_act = bt["step_id"][act_b, act_c]
    max_nv = int((st_act < 3).sum(dim=1).max().item())
    L_trim = min(int(st_act.shape[1]), max(64, ((max_nv + 63) // 64) * 64))
    u_mask = bt["u_valid"][act_b].unsqueeze(1) & (st_act[:, :L_trim] < 3)
    c_cond_act = bt["x_macro"][act_b, :D_COND]
    return model.compute_aux_overpotential_loss(
        bt["pt_in"][act_b, act_c, :L_trim],
        bt["dt_sec"][act_b, act_c, :L_trim],
        st_act[:, :L_trim],
        bt["z_raw"][act_b, act_c, :L_trim],
        c_cond_act,
        bt["iq_raw"][act_b, act_c, :L_trim],
        bt["eta_raw"][act_b, act_c, :L_trim],
        u_mask,
    )


__all__ = [
    "COND_FEATURE_NAMES",
    "D_COND",
    "DELTA_PARAM_MAX_EXCLUSIVE",
    "LOG2",
    "V4_VARIANTS",
    "CondModMamba2Backbone",
    "CondModMamba2Layer",
    "V4CleanNet",
    "build_intramamba_param_groups",
    "build_v4_model_from_a0_init",
    "count_train_and_infer_params",
    "run_aux_packed_v4",
]
