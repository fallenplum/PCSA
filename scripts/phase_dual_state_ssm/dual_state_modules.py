#!/usr/bin/env python3
"""Phase Dual-State-SSM: Region-Wise Diagonal Dual-State SSM Cross-Cycle Modules (V1-V4).

All variants share the EXACT frozen A0 (ElectroSSM-Lite) upstream single-cycle encoder
(14d point input -> 2-layer official Mamba2 -> 4-Region readout u in (B, S, 4, 64)),
17d macro encoder, 36-knot B3 spline head, and 15%-capped pure-excitation RC overpotential
auxiliary head. Instead of mixing regions nonlinearly via cyc_fuse prior to cross-cycle
aggregation, V1-V4 operate directly on u (B, S, 4, 64) and output a (B, 1024) representation
fused with macro_enc (96d) via a parameter-matched bottleneck agg_proj (1120 -> 80 -> 96,
97,808 params vs A0's cyc_fuse + agg_proj = 98,352 params), keeping V4 <= 190,000 params:

  - V1_SepInteract           : Non-recurrent explicit separation h_b = u_ref3 + e_c + LN_inter(h_b * e_end)
  - V2_SingleStateSSM        : Single-state selective diagonal SSM baseline
  - V3_DualStateSSM_LTI      : Dual-state diagonal SSM (slow ref update + LTI degradation recurrence, no gate)
  - V4_DualStateSSM_Selective: Dual-state diagonal SSM + zero-init adaptive write gate g_c & adaptive slow rate alpha_c
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.phase_electrossm_lite.electrossm_lite_models import (
    D_MACRO_LITE,
    ElectroSSMLiteNet,
    build_variant_from_full_init,
    count_train_and_infer_params,
)
from scripts.phase_intramamba.intramamba_models import (
    D_CYC_OUT,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
    IntraMambaNet,
    Mamba2CycleBackbone,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

N_REGIONS = 4
D_AGG_OUT = 1024   # 4 regions x 4 readouts x 64d
D_AGG_MID = 80     # 1120->80->96 = 97,808 params (matches A0 cyc_fuse+agg_proj = 98,352)

DS_VARIANTS: Tuple[str, ...] = (
    "V1_SepInteract",
    "V2_SingleStateSSM",
    "V3_DualStateSSM_LTI",
    "V4_DualStateSSM_Selective",
)

DS_SPECS: Dict[str, Dict[str, Any]] = {
    "V1_SepInteract": {"display_name": "V1: Sep+Interact (No SSM)"},
    "V2_SingleStateSSM": {"display_name": "V2: Single-State Selective SSM"},
    "V3_DualStateSSM_LTI": {"display_name": "V3: Dual-State SSM (LTI)"},
    "V4_DualStateSSM_Selective": {"display_name": "V4: Dual-State SSM (Selective)"},
}


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(float(y)))


class _RegionInteractionNorm(nn.Module):
    """4 independent LayerNorm(64) layers, one per electrochemical region m in {0,1,2,3}."""

    def __init__(self, d_model: int = D_MODEL, n_regions: int = N_REGIONS) -> None:
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_regions)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, 64)
        return torch.stack([self.norms[m](x[:, m, :]) for m in range(len(self.norms))], dim=1)


class V1SepInteractAggregator(nn.Module):
    """V1: Non-recurrent explicit ref/delta separation + per-region LayerNorm multiplicative interaction."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln_inter = _RegionInteractionNorm(d_model=d_model, n_regions=N_REGIONS)

    def forward(
        self,
        u: torch.Tensor,         # (B, S, 4, 64)
        cyc_mask: torch.Tensor,  # (B, S) bool
        *,
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, S, M, D = u.shape
        cm_f = cyc_mask.to(u.dtype).view(B, S, 1, 1)
        cnt_tot = cyc_mask.sum(dim=1).clamp_min(1).to(u.dtype).view(B, 1, 1)

        # Strict mean over first min(3, n_valid) valid cycles
        rank = torch.cumsum(cyc_mask.to(torch.long), dim=1)
        m_ref3 = cyc_mask & (rank <= 3)
        cnt_ref3 = m_ref3.sum(dim=1).clamp_min(1).to(u.dtype).view(B, 1, 1)
        h_b = (u * m_ref3.to(u.dtype).view(B, S, 1, 1)).sum(dim=1) / cnt_ref3  # (B, 4, 64)

        e_c = (u - h_b.unsqueeze(1)) * cm_f  # (B, S, 4, 64)
        idx_grid = torch.arange(S, device=u.device).unsqueeze(0)
        last_idx = torch.where(cyc_mask, idx_grid, -1).argmax(dim=1).clamp_min(0)
        e_end = e_c.gather(1, last_idx.view(B, 1, 1, 1).expand(B, 1, M, D)).squeeze(1)
        e_mean = (e_c * cm_f).sum(dim=1) / cnt_tot
        inter = self.ln_inter(h_b * e_end)

        out = torch.cat([h_b, e_end, inter, e_mean], dim=-1).reshape(B, M * 4 * D)
        diag = None
        if return_diag:
            diag = {"h_b_end": h_b.detach(), "h_d_end": e_end.detach()}
        return out, diag


class V2SingleStateSSMAggregator(nn.Module):
    """V2: Single-state selective diagonal SSM baseline across cycles."""

    def __init__(self, d_model: int = D_MODEL, gate_rank: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        # 1 - exp(-softplus(a_m)) ~= 0.20 => softplus(a_m) = -log(0.8)
        self.a_m = nn.Parameter(torch.full((N_REGIONS, d_model), _inv_softplus(-math.log(0.80))))
        self.beta_m = nn.Parameter(torch.full((N_REGIONS, d_model), _inv_softplus(1.0)))
        self.a_m._no_weight_decay = True     # type: ignore[attr-defined]
        self.beta_m._no_weight_decay = True  # type: ignore[attr-defined]

        # Region-shared low-rank selection gate (zero-init W2 => initial g_c = 1.0)
        self.ln_u = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, gate_rank)
        self.w2 = nn.Linear(gate_rank, d_model)
        with torch.no_grad():
            nn.init.zeros_(self.w2.weight)
            nn.init.zeros_(self.w2.bias)

        self.ln_inter = _RegionInteractionNorm(d_model=d_model, n_regions=N_REGIONS)

    def forward(
        self,
        u: torch.Tensor,         # (B, S, 4, 64)
        cyc_mask: torch.Tensor,  # (B, S) bool
        *,
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, S, M, D = u.shape
        cm_f = cyc_mask.to(u.dtype).view(B, S, 1, 1)
        cnt_tot = cyc_mask.sum(dim=1).clamp_min(1).to(u.dtype).view(B, 1, 1)

        one_minus_A = (1.0 - torch.exp(-F.softplus(self.a_m))).view(1, 1, M, D)
        beta_pos = F.softplus(self.beta_m).view(1, 1, M, D)

        # Vectorized selection gate over all (B, S, 4, 64)
        g_all = 2.0 * torch.sigmoid(self.w2(torch.tanh(self.w1(self.ln_u(u)))))
        kappa_all = torch.clamp(g_all * one_minus_A, min=1e-4, max=0.999)
        bu_all = u * beta_pos

        h = torch.zeros((B, M, D), dtype=u.dtype, device=u.device)
        h_first = torch.zeros((B, M, D), dtype=u.dtype, device=u.device)
        valid_cnt = torch.zeros((B,), dtype=torch.long, device=u.device)
        h_steps: List[torch.Tensor] = []

        for c in range(S):
            m_c = cyc_mask[:, c]
            is_first = (m_c & (valid_cnt == 0)).view(B, 1, 1)
            is_next = (m_c & (valid_cnt > 0)).view(B, 1, 1)
            u_c = u[:, c]
            k_c = kappa_all[:, c]
            h_upd = (1.0 - k_c) * h + k_c * bu_all[:, c]
            h = torch.where(is_first, u_c, torch.where(is_next, h_upd, h))
            h_first = torch.where(is_first, u_c, h_first)
            valid_cnt = valid_cnt + m_c.to(torch.long)
            h_steps.append(h)

        h_seq = torch.stack(h_steps, dim=1)  # (B, S, 4, 64)
        h_end = h
        h_mean = (h_seq * cm_f).sum(dim=1) / cnt_tot
        inter = self.ln_inter(h_first * h_end)

        out = torch.cat([h_first, h_end, inter, h_mean], dim=-1).reshape(B, M * 4 * D)
        diag = None
        if return_diag:
            diag = {"h_b_end": h_first.detach(), "h_d_end": h_end.detach(), "g_seq": g_all.detach()}
        return out, diag


class V3DualStateSSMLTIAggregator(nn.Module):
    """V3: Dual-state diagonal SSM with causal 3-cycle cold start, slow ref EMA & LTI degradation recurrence."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.d_model = int(d_model)
        # Slow reference rate alpha_m = 0.05 * sigmoid(alpha_raw_m), init -2.0 (~0.00596)
        self.alpha_raw_m = nn.Parameter(torch.full((N_REGIONS, d_model), -2.0))
        # Degradation base decay: 1 - exp(-softplus(a_m)) ~= 0.15 => softplus(a_m) = -log(0.85)
        self.a_m = nn.Parameter(torch.full((N_REGIONS, d_model), _inv_softplus(-math.log(0.85))))
        # Write scaling softplus(beta_m) = 1.0
        self.beta_m = nn.Parameter(torch.full((N_REGIONS, d_model), _inv_softplus(1.0)))

        self.alpha_raw_m._no_weight_decay = True  # type: ignore[attr-defined]
        self.a_m._no_weight_decay = True          # type: ignore[attr-defined]
        self.beta_m._no_weight_decay = True       # type: ignore[attr-defined]

        self.ln_inter = _RegionInteractionNorm(d_model=d_model, n_regions=N_REGIONS)

    def forward(
        self,
        u: torch.Tensor,         # (B, S, 4, 64)
        cyc_mask: torch.Tensor,  # (B, S) bool
        *,
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, S, M, D = u.shape
        cm_f = cyc_mask.to(u.dtype).view(B, S, 1, 1)
        cnt_tot = cyc_mask.sum(dim=1).clamp_min(1).to(u.dtype).view(B, 1, 1)

        alpha_m = (0.05 * torch.sigmoid(self.alpha_raw_m)).unsqueeze(0)        # (1, 4, 64)
        kappa_m = (1.0 - torch.exp(-F.softplus(self.a_m))).unsqueeze(0)        # (1, 4, 64)
        beta_pos = F.softplus(self.beta_m).unsqueeze(0)                        # (1, 4, 64)

        h_b = torch.zeros((B, M, D), dtype=u.dtype, device=u.device)
        h_d = torch.zeros((B, M, D), dtype=u.dtype, device=u.device)
        valid_cnt = torch.zeros((B,), dtype=torch.long, device=u.device)
        hd_steps: List[torch.Tensor] = []

        for c in range(S):
            m_c = cyc_mask[:, c]
            u_c = u[:, c]
            idx = valid_cnt + m_c.to(torch.long)

            m1 = (m_c & (idx == 1)).view(B, 1, 1)
            m23 = (m_c & (idx >= 2) & (idx <= 3)).view(B, 1, 1)
            m4p = (m_c & (idx >= 4)).view(B, 1, 1)
            m2p = (m_c & (idx >= 2)).view(B, 1, 1)

            # Compute innovation e_c = u_c - h_b_{c-1} BEFORE updating h_b
            e_c = u_c - h_b

            # Reference state update (strict causal cold start for idx <= 3, slow EMA for idx >= 4, freeze on pad)
            idx_f = idx.clamp_min(1).to(u.dtype).view(B, 1, 1)
            h_b_cold = ((idx_f - 1.0) * h_b + u_c) / idx_f
            h_b_slow = (1.0 - alpha_m) * h_b + alpha_m * u_c
            h_b = torch.where(m1, u_c, torch.where(m23, h_b_cold, torch.where(m4p, h_b_slow, h_b)))

            # Degradation state update (idx == 1 => 0; idx >= 2 => LTI recurrence; pad => freeze)
            h_d_upd = (1.0 - kappa_m) * h_d + kappa_m * (beta_pos * e_c)
            h_d = torch.where(m1, torch.zeros_like(h_d), torch.where(m2p, h_d_upd, h_d))

            valid_cnt = idx
            hd_steps.append(h_d)

        hd_seq = torch.stack(hd_steps, dim=1)  # (B, S, 4, 64)
        h_b_end = h_b
        h_d_end = h_d
        h_d_mean = (hd_seq * cm_f).sum(dim=1) / cnt_tot
        inter = self.ln_inter(h_b_end * h_d_end)

        out = torch.cat([h_b_end, h_d_end, inter, h_d_mean], dim=-1).reshape(B, M * 4 * D)
        diag = None
        if return_diag:
            diag = {
                "h_b_end": h_b_end.detach(),
                "h_d_end": h_d_end.detach(),
                "alpha_const": alpha_m.squeeze(0).detach(),  # (4, 64)
                "kappa_const": kappa_m.squeeze(0).detach(),  # (4, 64)
            }
        return out, diag


class V4DualStateSSMSelectiveAggregator(V3DualStateSSMLTIAggregator):
    """V4: Dual-state diagonal SSM + zero-init adaptive write gate g_c and adaptive slow ref rate alpha_c."""

    def __init__(self, d_model: int = D_MODEL, gate_rank: int = 16) -> None:
        super().__init__(d_model=d_model)
        self.ln_cat = nn.LayerNorm(2 * d_model)
        self.w_shared = nn.Linear(2 * d_model, gate_rank)
        self.w_g = nn.Linear(gate_rank, d_model, bias=True)
        self.w_a = nn.Linear(gate_rank, d_model, bias=False)
        with torch.no_grad():
            # Zero-init w_g and w_a => exact epoch-0 equivalence with V3 (g_c == 1.0, alpha_c == alpha_m)
            nn.init.zeros_(self.w_g.weight)
            nn.init.zeros_(self.w_g.bias)
            nn.init.zeros_(self.w_a.weight)

    def forward(
        self,
        u: torch.Tensor,         # (B, S, 4, 64)
        cyc_mask: torch.Tensor,  # (B, S) bool
        *,
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, S, M, D = u.shape
        cm_f = cyc_mask.to(u.dtype).view(B, S, 1, 1)
        cnt_tot = cyc_mask.sum(dim=1).clamp_min(1).to(u.dtype).view(B, 1, 1)

        one_minus_A = (1.0 - torch.exp(-F.softplus(self.a_m))).unsqueeze(0)  # (1, 4, 64)
        beta_pos = F.softplus(self.beta_m).unsqueeze(0)                      # (1, 4, 64)
        alpha_raw = self.alpha_raw_m.unsqueeze(0)                            # (1, 4, 64)

        h_b = torch.zeros((B, M, D), dtype=u.dtype, device=u.device)
        h_d = torch.zeros((B, M, D), dtype=u.dtype, device=u.device)
        valid_cnt = torch.zeros((B,), dtype=torch.long, device=u.device)
        hd_steps: List[torch.Tensor] = []
        g_steps: List[torch.Tensor] = []
        a_steps: List[torch.Tensor] = []
        m2p_steps: List[torch.Tensor] = []
        m4p_steps: List[torch.Tensor] = []

        for c in range(S):
            m_c = cyc_mask[:, c]
            u_c = u[:, c]
            idx = valid_cnt + m_c.to(torch.long)

            m1 = (m_c & (idx == 1)).view(B, 1, 1)
            m23 = (m_c & (idx >= 2) & (idx <= 3)).view(B, 1, 1)
            m4p = (m_c & (idx >= 4)).view(B, 1, 1)
            m2p = (m_c & (idx >= 2)).view(B, 1, 1)

            # Innovation e_c = u_c - h_b_{c-1} BEFORE updating h_b
            e_c = u_c - h_b

            # Adaptive low-rank gates from [e_c, h_b_{c-1}]
            z_c = torch.tanh(self.w_shared(self.ln_cat(torch.cat([e_c, h_b], dim=-1))))
            g_c = 2.0 * torch.sigmoid(self.w_g(z_c))
            kappa_c = torch.clamp(g_c * one_minus_A, min=1e-4, max=0.999)
            alpha_c = 0.05 * torch.sigmoid(alpha_raw + self.w_a(z_c))

            # Reference state update
            idx_f = idx.clamp_min(1).to(u.dtype).view(B, 1, 1)
            h_b_cold = ((idx_f - 1.0) * h_b + u_c) / idx_f
            h_b_slow = (1.0 - alpha_c) * h_b + alpha_c * u_c
            h_b = torch.where(m1, u_c, torch.where(m23, h_b_cold, torch.where(m4p, h_b_slow, h_b)))

            # Degradation state update
            h_d_upd = (1.0 - kappa_c) * h_d + kappa_c * (beta_pos * e_c)
            h_d = torch.where(m1, torch.zeros_like(h_d), torch.where(m2p, h_d_upd, h_d))

            valid_cnt = idx
            hd_steps.append(h_d)
            if return_diag:
                g_steps.append(g_c.detach())
                a_steps.append(alpha_c.detach())
                m2p_steps.append((m_c & (idx >= 2)).detach())
                m4p_steps.append((m_c & (idx >= 4)).detach())

        hd_seq = torch.stack(hd_steps, dim=1)
        h_b_end = h_b
        h_d_end = h_d
        h_d_mean = (hd_seq * cm_f).sum(dim=1) / cnt_tot
        inter = self.ln_inter(h_b_end * h_d_end)

        out = torch.cat([h_b_end, h_d_end, inter, h_d_mean], dim=-1).reshape(B, M * 4 * D)
        diag = None
        if return_diag:
            diag = {
                "h_b_end": h_b_end.detach(),
                "h_d_end": h_d_end.detach(),
                "g_seq": torch.stack(g_steps, dim=1),          # (B, S, 4, 64)
                "alpha_seq": torch.stack(a_steps, dim=1),      # (B, S, 4, 64)
                "m2p_mask": torch.stack(m2p_steps, dim=1),     # (B, S)
                "m4p_mask": torch.stack(m4p_steps, dim=1),     # (B, S)
            }
        return out, diag


def _make_aggregator(variant: str) -> nn.Module:
    if variant == "V1_SepInteract":
        return V1SepInteractAggregator(d_model=D_MODEL)
    if variant == "V2_SingleStateSSM":
        return V2SingleStateSSMAggregator(d_model=D_MODEL, gate_rank=16)
    if variant == "V3_DualStateSSM_LTI":
        return V3DualStateSSMLTIAggregator(d_model=D_MODEL)
    if variant == "V4_DualStateSSM_Selective":
        return V4DualStateSSMSelectiveAggregator(d_model=D_MODEL, gate_rank=16)
    raise ValueError(f"Unknown Dual-State SSM variant: {variant!r}")


class DualStateSSMNet(nn.Module):
    """ElectroSSM-Lite backbone + V1-V4 pre-fusion region-wise cross-cycle aggregator + 36-knot B3 head."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in DS_SPECS:
            raise ValueError(f"Unknown variant {variant!r}, expected one of {DS_VARIANTS}")
        self.variant = variant
        self.use_bypass = False
        self.use_soh_stats = False
        self.use_mamba = True
        self.use_phys_time = False
        self.use_aux = True
        self.macro_dim = D_MACRO_LITE

        # 1. Exact A0 upstream single-cycle encoder (14d -> 64d -> 2-layer native official Mamba2)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)

        # 2. Region-wise cross-cycle module operating directly on u: (B, S, 4, 64) -> (B, 1024)
        self.cross_cycle_agg = _make_aggregator(variant)

        # 3. Exact A0 macro condition-state encoder (17 -> 96 -> 96)
        self.macro_enc = nn.Sequential(
            nn.Linear(self.macro_dim, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Downstream fusion (1024 + 96 = 1120 -> 80 -> 96, 97,808 params matching A0 cyc_fuse+agg_proj=98,352)
        self.agg_proj = nn.Sequential(
            nn.Linear(D_AGG_OUT + D_CYC_OUT, D_AGG_MID),
            nn.LayerNorm(D_AGG_MID),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D_AGG_MID, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.b3_head = nn.Linear(D_CYC_OUT, K_KNOTS)
        with torch.no_grad():
            nn.init.normal_(self.b3_head.weight, std=1e-3)
            self.b3_head.bias.zero_()

        # 5. Exact A0 train-only pure-excitation physical overpotential aux head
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = self._readout_4_regions(h_seq, step_id, z_raw)
        return h_seq, r_feats, r_flags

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
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, S_max, L, _ = pt_in_full.shape
        cyc_idx = torch.arange(1, S_max + 1, device=pt_in_full.device).unsqueeze(0)
        causal_mask = cyc_valid & (cyc_idx <= s_len.view(B, 1))

        act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
        assert int(act_b.numel()) > 0, "Empty valid cycles in batch!"

        pt_act = pt_in_full[act_b, act_c]
        dt_act = dt_sec_full[act_b, act_c]
        st_act = step_full[act_b, act_c]
        z_act = z_raw_full[act_b, act_c]

        max_nv = int((st_act < 3).sum(dim=1).max().item())
        L_trim = min(L, max(64, ((max_nv + 63) // 64) * 64))
        pt_act = pt_act[:, :L_trim, :]
        dt_act = dt_act[:, :L_trim]
        st_act = st_act[:, :L_trim]
        z_act = z_act[:, :L_trim]

        _, r_feats, _ = self.encode_cycles_packed(pt_act, dt_act, st_act, z_act)

        u_grid = torch.zeros((B, S_max, N_REGIONS, D_MODEL), dtype=r_feats.dtype, device=pt_in_full.device)
        u_grid[act_b, act_c] = r_feats.view(-1, N_REGIONS, D_MODEL)

        h_1024, diag_out = self.cross_cycle_agg(u_grid, causal_mask, return_diag=return_diag)
        h_mac = self.macro_enc(x_macro[:, :D_MACRO_LITE])
        h_fin = self.agg_proj(torch.cat([h_1024, h_mac], dim=-1))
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
        if return_diag:
            return knots, diag_out
        return knots, aux_out

    def compute_aux_overpotential_loss(
        self,
        pt_act: torch.Tensor,
        dt_act: torch.Tensor,
        st_act: torch.Tensor,
        z_act: torch.Tensor,
        raw_iq_act: torch.Tensor,
        eta_raw_act: torch.Tensor,
        u_valid_act: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return ElectroSSMLiteNet.compute_aux_overpotential_loss(
            self, pt_act, dt_act, st_act, z_act, raw_iq_act, eta_raw_act, u_valid_act
        )

    def shared_encoder_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params


def build_dual_state_model(variant: str, seed: int, device: torch.device, dropout: float = 0.1) -> DualStateSSMNet:
    """Copy exact A0 shared initial weights + synchronized agg_proj init across V1-V4 + V3/V4 parity."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    # Build model with deterministic seed; synchronize agg_proj across V1-V4 so V3 & V4 match exactly at epoch 0
    with isolated_cpu_seed(seed + 5000):
        model = DualStateSSMNet(variant=variant, dropout=dropout)
    with isolated_cpu_seed(seed + 5100):
        shared_agg_proj = nn.Sequential(
            nn.Linear(D_AGG_OUT + D_CYC_OUT, D_AGG_MID),
            nn.LayerNorm(D_AGG_MID),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D_AGG_MID, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    ref_sd = ref_a0.state_dict()
    agg_sd = shared_agg_proj.state_dict()
    tgt_sd = model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}
    for k, v in tgt_sd.items():
        if k.startswith("agg_proj."):
            sub_k = k[len("agg_proj."):]
            new_sd[k] = agg_sd[sub_k].clone()
        elif k in ref_sd and ref_sd[k].shape == v.shape:
            new_sd[k] = ref_sd[k].clone()
        else:
            new_sd[k] = v.clone()
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


def build_dual_state_param_groups(
    model: DualStateSSMNet,
    wd_main: float = 0.05,
    wd_b3: float = 0.10,
) -> List[Dict[str, Any]]:
    """Exact A0 AdamW WD grouping: WD=0 for 0D/1D/norms/biases/Mamba specials/SSM diagonal rates; 0.10 b3; 0.05 main."""
    wd_zero, wd_main_p, wd_b3_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "b3_head.weight":
            wd_b3_p.append(p)
        elif (
            p.ndim <= 1
            or name.endswith(".bias")
            or getattr(p, "_no_weight_decay", False)
            or any(tok in name for tok in ("norm", "Norm", "ln_", ".A_log", ".D", ".dt_bias"))
        ):
            wd_zero.append(p)
        else:
            wd_main_p.append(p)
    return [
        {"params": wd_zero, "weight_decay": 0.0},
        {"params": wd_main_p, "weight_decay": float(wd_main)},
        {"params": wd_b3_p, "weight_decay": float(wd_b3)},
    ]


__all__ = [
    "DS_SPECS",
    "DS_VARIANTS",
    "DualStateSSMNet",
    "V1SepInteractAggregator",
    "V2SingleStateSSMAggregator",
    "V3DualStateSSMLTIAggregator",
    "V4DualStateSSMSelectiveAggregator",
    "build_dual_state_model",
    "build_dual_state_param_groups",
    "count_train_and_infer_params",
]
