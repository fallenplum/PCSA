#!/usr/bin/env python3
"""Phase ElectroSSM-Lite: 2x2 Manual Feature Ablation Model Variants built strictly on A4 (ElectroSSM).

Variants (all sharing identical 14d point waveform, 192-pt continuous sequence, 4-scale RC polarization
basis, 2-layer native official Mamba2 with use_phys_time=False, 4-region readout, 4-stat cross-cycle
aggregation, zero-shortcut pure-excitation overpotential aux with 15% grad cap, certified anchor a_S,
and 36-knot B3 spline decoder):
  - ElectroSSM     : 41d bypass + 39d macro (17d static/anchor + 22d SOH stats) -> 184,058 train / 178,804 infer
  - wo_bypass      :  0d bypass + 39d macro (cyc_fuse 260->144->96)             -> 178,154 train / 172,900 infer
  - wo_soh         : 41d bypass + 17d macro (macro_enc 17->96->96, drop 17:39)  -> 181,946 train / 176,692 infer
  - ElectroSSM-Lite:  0d bypass + 17d macro (both dropped)                      -> 176,042 train / 170,788 infer
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.phase_intramamba.intramamba_models import (
    D_BYPASS,
    D_CYC_OUT,
    D_MACRO,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
    IntraMambaNet,
    Mamba2CycleBackbone,
    build_intramamba_param_groups,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

D_MACRO_LITE = 17  # 13d static physical/condition Z + 4d common_anchor (drops [17:39] 22d handcrafted SOH stats)

LITE_VARIANTS: Tuple[str, ...] = ("ElectroSSM", "wo_bypass", "wo_soh", "ElectroSSM-Lite")

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "ElectroSSM": {
        "display_name": "ElectroSSM",
        "use_bypass": True,
        "use_soh_stats": True,
        "bypass_dim": D_BYPASS,
        "macro_dim": D_MACRO,
        "expected_train_params": 184058,
        "expected_infer_params": 178804,
    },
    "wo_bypass": {
        "display_name": "w/o Analytical Bypass",
        "use_bypass": False,
        "use_soh_stats": True,
        "bypass_dim": 0,
        "macro_dim": D_MACRO,
        "expected_train_params": 178154,
        "expected_infer_params": 172900,
    },
    "wo_soh": {
        "display_name": "w/o SOH Statistics",
        "use_bypass": True,
        "use_soh_stats": False,
        "bypass_dim": D_BYPASS,
        "macro_dim": D_MACRO_LITE,
        "expected_train_params": 181946,
        "expected_infer_params": 176692,
    },
    "ElectroSSM-Lite": {
        "display_name": "ElectroSSM-Lite",
        "use_bypass": False,
        "use_soh_stats": False,
        "bypass_dim": 0,
        "macro_dim": D_MACRO_LITE,
        "expected_train_params": 176042,
        "expected_infer_params": 170788,
    },
}


class ElectroSSMLiteNet(nn.Module):
    """Exact A4 (ElectroSSM) architecture with controlled 2x2 ablation on 41d bypass and 22d SOH stats."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in VARIANT_SPECS:
            raise ValueError(f"Unknown variant {variant!r}, expected one of {LITE_VARIANTS}")
        spec = VARIANT_SPECS[variant]
        self.variant = variant
        self.use_bypass = bool(spec["use_bypass"])
        self.use_soh_stats = bool(spec["use_soh_stats"])
        self.use_mamba = True
        self.use_phys_time = False
        self.use_aux = True
        self.bypass_dim = int(spec["bypass_dim"])
        self.macro_dim = int(spec["macro_dim"])

        # 1. Shared Point Projection + 2-Layer Native Official Mamba2 (d_model=64)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)

        # 2. Per-Cycle Fusion: 301->144->96 (with bypass) or 260->144->96 (w/o bypass)
        cyc_in_dim = 4 * D_MODEL + 4 + self.bypass_dim
        self.cyc_fuse = nn.Sequential(
            nn.Linear(cyc_in_dim, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-State Encoder: 39->96->96 (with SOH stats) or 17->96->96 (w/o SOH stats)
        self.macro_enc = nn.Sequential(
            nn.Linear(self.macro_dim, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Cross-Cycle Statistical Aggregation (480 -> 96) + 36-Knot B3 Head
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

        # 5. Train-Only Zero-Shortcut Pure-Excitation Physical Overpotential Aux Head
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

        _, r_feats, r_flags = self.encode_cycles_packed(pt_act, dt_act, st_act, z_act)
        if self.use_bypass:
            assert bypass_full is not None, "bypass_full required when use_bypass=True"
            bp_act = bypass_full[act_b, act_c]
            cyc_in = torch.cat([r_feats, r_flags, bp_act], dim=-1)
        else:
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

        mac_in = x_macro if self.use_soh_stats else x_macro[:, :D_MACRO_LITE]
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
        raw_iq_act: torch.Tensor,
        eta_raw_act: torch.Tensor,
        u_valid_act: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pt_zero_eta = pt_act.clone()
        pt_zero_eta[:, :, 1] = 0.0
        pt_zero_eta[:, :, 13] = 0.0

        h_aux, r_aux, _ = self.encode_cycles_packed(pt_zero_eta, dt_act, st_act, z_act)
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


def build_variant_from_full_init(variant: str, seed: int, device: torch.device, dropout: float = 0.1) -> ElectroSSMLiteNet:
    """Initialize full ElectroSSM (A4) at seed, then copy shared weights & kept input-column slices cleanly."""
    with isolated_cpu_seed(seed):
        full_model = ElectroSSMLiteNet("ElectroSSM", dropout=dropout)
    if variant == "ElectroSSM":
        return full_model.to(device)

    target = ElectroSSMLiteNet(variant, dropout=dropout)
    full_sd = full_model.state_dict()
    tgt_sd = target.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}

    for k, v_tgt in tgt_sd.items():
        v_full = full_sd[k]
        if v_tgt.shape == v_full.shape:
            new_sd[k] = v_full.clone()
        elif k == "cyc_fuse.0.weight":
            # Full: [144, 301], Target w/o bypass: [144, 260] -> exact kept columns [:260]
            assert v_tgt.shape == (144, 260) and v_full.shape == (144, 301)
            new_sd[k] = v_full[:, :260].clone()
        elif k == "macro_enc.0.weight":
            # Full: [96, 39], Target w/o SOH stats: [96, 17] -> exact kept columns [:17]
            assert v_tgt.shape == (96, 17) and v_full.shape == (96, 39)
            new_sd[k] = v_full[:, :17].clone()
        else:
            raise RuntimeError(f"Unexpected shape mismatch for key {k}: {v_tgt.shape} vs {v_full.shape}")

    target.load_state_dict(new_sd, strict=True)
    return target.to(device)


def count_train_and_infer_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    aux = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("aux_"))
    return int(total), int(total - aux)


__all__ = [
    "D_MACRO_LITE",
    "LITE_VARIANTS",
    "VARIANT_SPECS",
    "ElectroSSMLiteNet",
    "build_intramamba_param_groups",
    "build_variant_from_full_init",
    "count_train_and_infer_params",
]
