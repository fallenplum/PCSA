#!/usr/bin/env python3
"""Phase Core Ablation II: Models for A0, A1, A5, A7, A8, A9, A10.

Strict inheritance of frozen ElectroSSM-Lite (7f7dc6be) and Phase Core Ablation (b0ff0d8b):
  - A0  : Exact ElectroSSM-Lite (176,042 train / 170,788 infer)
  - A1  : w/o Physics Loss (170,788 / 170,788)
  - A5  : MLP Reconstruction with Train_578 iq_norm (176,054 / 170,788)
  - A7  : Cross-Cycle Mamba2 with Matched Decoder, w/o Physics Loss (172,516 / 172,516, +1.01% vs A1)
  - A8  : w/o RC Input & w/o Physics Loss (170,788 / 170,788) — completes 2x2 with A0, A1, A2
  - A9  : w/o Voltage Masking in Aux Input (176,042 / 170,788) — keeps eta & eta_mask unmasked in aux
  - A10 : w/o 15% Aux Grad Clip (176,042 / 170,788) — identical to A0 architecture, alpha=1.0 in training
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.phase_core_ablation.core_ablation_models import (
    CoreAblationNet,
    count_train_and_infer_params,
)
from scripts.phase_electrossm_lite.electrossm_lite_models import (
    D_MACRO_LITE,
    ElectroSSMLiteNet,
    build_variant_from_full_init,
)
from scripts.phase_intramamba.intramamba_models import (
    D_CYC_OUT,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
    Mamba2CycleBackbone,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

CA2_VARIANTS: Tuple[str, ...] = ("A0", "A1", "A5", "A7", "A8", "A9", "A10")

CA2_SPECS: Dict[str, Dict[str, Any]] = {
    "A0": {
        "display_name": "ElectroSSM-Lite (A0)",
        "use_aux": True,
        "mask_rc_input": False,
        "mask_aux_eta": True,
        "use_aux_grad_cap": True,
        "aux_mode": "rc_linear",
        "expected_train_params": 176042,
        "expected_infer_params": 170788,
    },
    "A1": {
        "display_name": "w/o Physics Loss (A1)",
        "use_aux": False,
        "mask_rc_input": False,
        "mask_aux_eta": True,
        "use_aux_grad_cap": False,
        "aux_mode": "none",
        "expected_train_params": 170788,
        "expected_infer_params": 170788,
    },
    "A5": {
        "display_name": "MLP Reconstruction (A5)",
        "use_aux": True,
        "mask_rc_input": False,
        "mask_aux_eta": True,
        "use_aux_grad_cap": True,
        "aux_mode": "mlp",
        "expected_train_params": 176054,
        "expected_infer_params": 170788,
    },
    "A7": {
        "display_name": "Cross-Cycle Mamba2 (A7)",
        "use_aux": False,
        "mask_rc_input": False,
        "mask_aux_eta": True,
        "use_aux_grad_cap": False,
        "aux_mode": "none",
        "expected_train_params": 172516,
        "expected_infer_params": 172516,
    },
    "A8": {
        "display_name": "w/o RC & w/o Physics (A8)",
        "use_aux": False,
        "mask_rc_input": True,
        "mask_aux_eta": True,
        "use_aux_grad_cap": False,
        "aux_mode": "none",
        "expected_train_params": 170788,
        "expected_infer_params": 170788,
    },
    "A9": {
        "display_name": "w/o Aux Voltage Mask (A9)",
        "use_aux": True,
        "mask_rc_input": False,
        "mask_aux_eta": False,
        "use_aux_grad_cap": True,
        "aux_mode": "rc_linear",
        "expected_train_params": 176042,
        "expected_infer_params": 170788,
    },
    "A10": {
        "display_name": "w/o 15% Aux Grad Clip (A10)",
        "use_aux": True,
        "mask_rc_input": False,
        "mask_aux_eta": True,
        "use_aux_grad_cap": False,
        "aux_mode": "rc_linear",
        "expected_train_params": 176042,
        "expected_infer_params": 170788,
    },
}


class CrossCycleMamba2Net(nn.Module):
    """A7: Cross-Cycle Mamba2 with Matched Decoder (w/o Physics Loss).

    Architecture:
      14d pt_in -> Linear(14,64)+LN+GELU -> 4-region readout (260d) -> cyc_fuse (260->144->64)
      -> compact chronological Cross-Cycle Mamba2 (2 layers, d_model=64, d_state=16, expand=2, headdim=16, d_conv=4)
      -> post_mamba_proj (64->96+LN) -> 4 cross-cycle stats + 17d macro_enc -> agg_proj (480->96) -> b3_head (96->36).
    """

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.variant = "A7"
        self.use_aux = False
        self.use_aux_grad_cap = False
        self.mask_rc_input = False
        self.mask_aux_eta = True
        self.use_bypass = False
        self.use_soh_stats = False

        # 1. Shared Point Projection (no intra-cycle Mamba2)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)

        # 2. Per-Cycle Fusion: 260 -> 144 -> 64 (d_model for Cross-Cycle Mamba2)
        cyc_in_dim = 4 * D_MODEL + 4
        self.cyc_fuse = nn.Sequential(
            nn.Linear(cyc_in_dim, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_MODEL),
            nn.LayerNorm(D_MODEL),
        )

        # 3. Cross-Cycle Mamba2 (exact same 2-layer Mamba2 config as A0/A1: 56,432 params)
        self.cycle_backbone = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)

        # 4. Post-Mamba2 Projection: 64 -> 96 + LayerNorm
        self.post_mamba_proj = nn.Sequential(
            nn.Linear(D_MODEL, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 5. Macro Condition-State Encoder (17 -> 96 -> 96)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 6. Cross-Cycle Statistical Aggregation (480 -> 96) + 36-Knot B3 Head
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
        device = pt_in_full.device
        cyc_idx = torch.arange(1, S_max + 1, device=device).unsqueeze(0)
        causal_mask = cyc_valid & (cyc_idx <= s_len.view(B, 1))

        act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
        assert int(act_b.numel()) > 0, "Empty valid cycles in batch!"

        pt_act = pt_in_full[act_b, act_c]
        st_act = step_full[act_b, act_c]
        z_act = z_raw_full[act_b, act_c]

        max_nv = int((st_act < 3).sum(dim=1).max().item())
        L_trim = min(L, max(64, ((max_nv + 63) // 64) * 64))
        pt_act = pt_act[:, :L_trim, :]
        st_act = st_act[:, :L_trim]
        z_act = z_act[:, :L_trim]

        # Intra-cycle point projection + 4-region readout (no intra-cycle Mamba2)
        valid_pt = st_act < 3
        m_f = valid_pt.to(pt_act.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_act * m_f))) * m_f
        r_feats, r_flags = ElectroSSMLiteNet._readout_4_regions(h0, st_act, z_act)
        cyc_64 = self.cyc_fuse(torch.cat([r_feats, r_flags], dim=-1))  # [N_act, 64]

        # Compact chronological packing along cycle dimension so missing cycles NEVER contaminate Mamba2 state
        rk_all = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1  # [B, S_max]
        act_pos = rk_all[act_b, act_c]  # 0..n_valid_b-1 chronologically
        max_nc = int(causal_mask.sum(dim=1).max().item())
        # Pad sequence length to multiple of 16 (or min 16) for Mamba2 chunk scan safety
        L_cyc = max(16, ((max_nc + 15) // 16) * 16)
        packed_in = torch.zeros((B, L_cyc, D_MODEL), dtype=cyc_64.dtype, device=device)
        packed_mask = torch.zeros((B, L_cyc), dtype=torch.bool, device=device)
        packed_in[act_b, act_pos] = cyc_64
        packed_mask[act_b, act_pos] = True
        dt_dummy = torch.ones((B, L_cyc), dtype=cyc_64.dtype, device=device)

        # Cross-Cycle Mamba2 recurrence (strictly chronological on valid cycles, zero right-padding contamination)
        packed_out = self.cycle_backbone(packed_in, packed_mask, dt_dummy)  # [B, L_cyc, 64]
        cyc_lat = self.post_mamba_proj(packed_out[act_b, act_pos])          # [N_act, 96]

        # Scatter back to original cycle slots for exact same 4 cross-cycle statistics
        grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=device)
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

        half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2
        m_first = causal_mask & (rk_all < half_pt)
        m_second = causal_mask & (rk_all >= half_pt)
        c_h1 = (grid * m_first.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        c_h2 = (grid * m_second.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        has_both = (m_first.any(dim=1) & m_second.any(dim=1)).to(cyc_lat.dtype).unsqueeze(-1)
        c_half_diff = (c_h2 - c_h1) * has_both

        h_mac = self.macro_enc(x_macro[:, :D_MACRO_LITE])
        h_fin = self.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
        knots = self.b3_head(h_fin)
        return knots, None

    def shared_encoder_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params


class CoreAblationIINet(CoreAblationNet):
    """Extends CoreAblationNet cleanly for A8 (w/o RC & w/o Physics), A9 (w/o Aux Voltage Mask), and A10 (w/o 15% Clip)."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        base_map = {"A0": "A0", "A1": "A1", "A5": "A5", "A8": "A1", "A9": "A0", "A10": "A0"}
        assert variant in base_map, f"Use CrossCycleMamba2Net for A7, got {variant}"
        super().__init__(base_map[variant], dropout=dropout)
        spec = CA2_SPECS[variant]
        self.variant = variant
        self.mask_rc_input = bool(spec["mask_rc_input"])
        self.mask_aux_eta = bool(spec["mask_aux_eta"])
        self.use_aux_grad_cap = bool(spec["use_aux_grad_cap"])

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
        assert self.use_aux and self.aux_eps_head is not None
        if self.mask_aux_eta:
            pt_aux = pt_act.clone()
            pt_aux[:, :, 1] = 0.0
            pt_aux[:, :, 13] = 0.0
        else:
            # A9: keep relative voltage response eta (ch 1) and its valid flag (ch 13) unmasked
            pt_aux = pt_act

        h_aux, r_aux, _ = self.encode_cycles_packed(pt_aux, dt_act, st_act, z_act)
        eps_k = 0.10 * torch.tanh(self.aux_eps_head(h_aux).squeeze(-1))

        if self.aux_mode == "rc_linear":
            assert self.aux_r_head is not None
            r_raw = self.aux_r_head(r_aux)
            R_coeffs = 0.5 * F.softplus(r_raw)
            eta_main = torch.sum(R_coeffs.unsqueeze(1) * raw_iq_act, dim=-1)
        elif self.aux_mode == "mlp":
            assert self.aux_mlp_head is not None
            iq_norm = (raw_iq_act - self.iq_mean.view(1, 1, 5)) / self.iq_std.view(1, 1, 5)
            L_act = raw_iq_act.shape[1]
            r_exp = r_aux.unsqueeze(1).expand(-1, L_act, -1)
            eta_main = self.aux_mlp_head(torch.cat([r_exp, iq_norm], dim=-1)).squeeze(-1)
        else:
            raise RuntimeError(f"Invalid aux_mode={self.aux_mode}")

        eta_hat = eta_main + eps_k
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

        return {"loss_aux": loss_aux, "rmse_v": rmse_v, "n_sup_pts": sup_mask.sum().detach()}


def build_ca2_model(
    variant: str,
    seed: int,
    device: torch.device,
    iq_mean: Optional[torch.Tensor] = None,
    iq_std: Optional[torch.Tensor] = None,
    dropout: float = 0.1,
) -> nn.Module:
    """Initialize exact A0 (ElectroSSM-Lite) at seed, copy ALL unmodified shared weights, deterministically init new modules."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 1000):
        model: nn.Module = CrossCycleMamba2Net(dropout=dropout) if variant == "A7" else CoreAblationIINet(variant, dropout=dropout)

    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}
    for k, v_tgt in tgt_sd.items():
        if k in ("iq_mean", "iq_std"):
            new_sd[k] = v_tgt.clone()
        elif k in ref_sd and ref_sd[k].shape == v_tgt.shape:
            new_sd[k] = ref_sd[k].clone()
        else:
            new_sd[k] = v_tgt.clone()
    model.load_state_dict(new_sd, strict=True)
    if hasattr(model, "set_iq_norm_stats") and iq_mean is not None and iq_std is not None:
        model.set_iq_norm_stats(iq_mean, iq_std)
    return model.to(device)


__all__ = [
    "CA2_SPECS",
    "CA2_VARIANTS",
    "CoreAblationIINet",
    "CrossCycleMamba2Net",
    "build_ca2_model",
    "count_train_and_infer_params",
]
