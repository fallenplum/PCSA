#!/usr/bin/env python3
"""Phase Arch-Attribution: 8 Core Architecture Attribution Variants (G1-G8) built on frozen ElectroSSM-Lite (A0).

Strictly read-only with respect to all historical scripts/weights. All 8 variants inherit A0's
exact dimensions, initialization strategy, and training protocol unless explicitly ablated:

  - G1: w/o Relative Voltage       — Replace eta with Train_578 z-scored absolute V = eta + U_init;
                                     zero U_init (ch 4) & eta_flag (ch 13); disable eta-based RC aux loss.
  - G2: w/o 4-Region Readout       — Replace 4-region readout with masked global mean pool (64)
                                     + Linear(64, 256) + LayerNorm(256); cyc_fuse 256->144->96 (no region flags).
  - G3: w/o Cross-Cycle 4-Stats    — Replace [ref, end, mean, diff] (384d) with causal Masked MeanPool (96d);
                                     agg_proj 192->96.
  - G4: w/o Static Conditions      — Remove 13d static condition metadata [0:13]; macro_enc takes only [13:17] (4d).
  - G5: w/o All Waveforms          — Remove entire waveform encoder/readout/agg/aux; compact 2-layer ResMLP(h=64)
                                     on 17d [static(13)+anchor(4)] -> identical 36-knot anchored B3 decoder.
  - G6: w/o SOH Anchoring          — Remove additive a_S residual (direct absolute SOH prediction via unanchored
                                     37-knot partition-of-unity spline h in {0,5,...,5000}) and remove observed
                                     anchor columns [14:17], keeping only static [0:13] + prefix_s_frac [13:14] (14d).
  - G7: Intra-Cycle Pointwise MLP  — Replace 2-layer Mamba2 (56,432) with 2-layer strictly pointwise Pre-LN ResMLP
                                     (64->217->64, exact backbone params = 56,370, -0.11% vs Mamba2).
  - G8: Standard-Ratio Causal Tfmr — Replace 2-layer Mamba2 with 2-layer Pre-LN TransformerEncoderLayer
                                     (d_model=64, nhead=4, dim_feedforward=256, GELU, dropout=0.1, sinusoidal PE,
                                     explicit upper-triangular causal mask + src_key_padding_mask; 99,968 bb params).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3_1.decoders import B3_KNOTS_36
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
    Mamba2CycleBackbone,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

G_VARIANTS: Tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")

G_SPECS: Dict[str, Dict[str, Any]] = {
    "G1": {
        "display_name": "w/o Relative Voltage (G1)",
        "short_name": "w/o Rel-V",
        "backbone": "mamba2",
        "use_aux": False,
        "use_abs_voltage": True,
        "readout_mode": "4region",
        "agg_mode": "4stats",
        "macro_mode": "full17",
        "use_waveforms": True,
        "use_anchoring": True,
    },
    "G2": {
        "display_name": "w/o 4-Region Readout (G2)",
        "short_name": "w/o 4-Region",
        "backbone": "mamba2",
        "use_aux": True,
        "use_abs_voltage": False,
        "readout_mode": "global_mean",
        "agg_mode": "4stats",
        "macro_mode": "full17",
        "use_waveforms": True,
        "use_anchoring": True,
    },
    "G3": {
        "display_name": "w/o Cross-Cycle 4-Stats (G3)",
        "short_name": "w/o 4-Stats",
        "backbone": "mamba2",
        "use_aux": True,
        "use_abs_voltage": False,
        "readout_mode": "4region",
        "agg_mode": "mean_pool",
        "macro_mode": "full17",
        "use_waveforms": True,
        "use_anchoring": True,
    },
    "G4": {
        "display_name": "w/o Static Conditions (G4)",
        "short_name": "w/o Static-13d",
        "backbone": "mamba2",
        "use_aux": True,
        "use_abs_voltage": False,
        "readout_mode": "4region",
        "agg_mode": "4stats",
        "macro_mode": "anchor4_only",
        "use_waveforms": True,
        "use_anchoring": True,
    },
    "G5": {
        "display_name": "w/o All Waveforms (G5)",
        "short_name": "Static+Anchor Only",
        "backbone": "none",
        "use_aux": False,
        "use_abs_voltage": False,
        "readout_mode": "none",
        "agg_mode": "none",
        "macro_mode": "full17",
        "use_waveforms": False,
        "use_anchoring": True,
    },
    "G6": {
        "display_name": "w/o SOH Anchoring (G6)",
        "short_name": "w/o SOH Anchor",
        "backbone": "mamba2",
        "use_aux": True,
        "use_abs_voltage": False,
        "readout_mode": "4region",
        "agg_mode": "4stats",
        "macro_mode": "static13_plus_s1",
        "use_waveforms": True,
        "use_anchoring": False,
    },
    "G7": {
        "display_name": "Intra-Cycle Pointwise MLP (G7)",
        "short_name": "Pointwise MLP",
        "backbone": "pointwise_mlp",
        "use_aux": True,
        "use_abs_voltage": False,
        "readout_mode": "4region",
        "agg_mode": "4stats",
        "macro_mode": "full17",
        "use_waveforms": True,
        "use_anchoring": True,
    },
    "G8": {
        "display_name": "Std-Ratio Causal Transformer (G8)",
        "short_name": "Causal Tfmr (4x)",
        "backbone": "causal_transformer_4x",
        "use_aux": True,
        "use_abs_voltage": False,
        "readout_mode": "4region",
        "agg_mode": "4stats",
        "macro_mode": "full17",
        "use_waveforms": True,
        "use_anchoring": True,
    },
}


def build_unanchored_b3_interp_matrix_fp64(
    knots: Sequence[int] = B3_KNOTS_36,
    max_h: int = MAX_TARGET_LEN,
) -> np.ndarray:
    """Build [37, max_h] partition-of-unity piecewise-linear spline with free knot at h=0 plus B3_KNOTS_36.

    Unlike anchored M_B3 (which fixes f(0)=0 for delta prediction), this allows smooth absolute SOH
    prediction across h=1..5000 without forcing an artificial cliff toward 0 at h=1..4.
    Every column h=1..max_h satisfies sum_k M[k, h-1] == 1.0 exactly.
    """
    ks = [0] + [int(k) for k in knots]
    K = len(ks)
    M = np.zeros((K, max_h), dtype=np.float64)
    for h in range(1, max_h + 1):
        col = h - 1
        if h >= ks[-1]:
            M[K - 1, col] = 1.0
        else:
            for j in range(1, K):
                if h <= ks[j]:
                    span = float(ks[j] - ks[j - 1])
                    w1 = float(h - ks[j - 1]) / span
                    M[j - 1, col] = 1.0 - w1
                    M[j, col] = w1
                    break
    assert float(np.max(np.abs(M.sum(axis=0) - 1.0))) < 1e-12
    return M


class PointwiseMLPLayer(nn.Module):
    """Single Pre-LN strictly pointwise residual MLP layer (zero cross-token interaction)."""

    def __init__(self, d_model: int = D_MODEL, hidden_dim: int = 217, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * m
        out = self.fc2(self.drop(F.gelu(self.fc1(h))))
        return (x + out) * m


class PointwiseMLPCycleBackbone(nn.Module):
    """G7: 2-layer strictly pointwise Pre-LN ResMLP matching Mamba2 backbone params (56,370 vs 56,432, -0.11%)."""

    def __init__(self, d_model: int = D_MODEL, hidden_dim: int = 217, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            PointwiseMLPLayer(d_model=d_model, hidden_dim=hidden_dim, dropout=dropout),
            PointwiseMLPLayer(d_model=d_model, hidden_dim=hidden_dim, dropout=dropout),
        ])

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        for layer in self.layers:
            h = layer(h, m)
        return h * m


class CausalTransformer4xCycleBackbone(nn.Module):
    """G8: 2-layer standard-ratio (4x FFN) Pre-LN Causal Transformer (d_model=64, nhead=4, d_ff=256).

    Exact backbone parameter count = 2 * 49,984 = 99,968.
    Applies explicit upper-triangular causal attention mask AND src_key_padding_mask=~valid_mask,
    with safe handling for any hypothetical all-padding row (zero NaNs).
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        nhead: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        ])
        pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: Optional[torch.Tensor] = None) -> torch.Tensor:
        L = x.shape[1]
        m_f = valid_mask.to(x.dtype).unsqueeze(-1)
        h = (x + self.pe[:, :L, :]) * m_f
        # Upper-triangular boolean causal mask: True blocks attending to future positions j > i
        causal_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=x.device), diagonal=1)
        key_pad = ~valid_mask
        # For valid tokens i < n_valid, causal_mask allows attending to j <= i (which are all valid).
        # For padded positions i >= n_valid (or all-pad rows), ensure at least j=0 is unmasked so softmax never sees all -inf.
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False
        # Note: if valid tokens are left-packed (0..n_valid-1), key_pad[:, 0] is False for every non-empty row,
        # so even padded query positions i >= n_valid have valid keys 0..n_valid-1 available and cannot produce NaN.
        # Still guard in case a synthetic test ever has valid_mask[:, 0] == False:
        first_pad = key_pad[:, 0]
        if first_pad.any():
            key_pad = key_pad.clone()
            key_pad[first_pad, 0] = False

        for layer in self.layers:
            h = layer(h, src_mask=causal_mask, src_key_padding_mask=key_pad) * m_f
        return h


class CompactStaticResMLP(nn.Module):
    """G5: Compact 2-layer Residual MLP (hidden=64) taking ONLY 17d [static(13) + anchor(4)] -> 36-knot B3."""

    def __init__(self, in_dim: int = D_MACRO_LITE, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(2)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_norm(self.in_proj(x)))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_norm(h)


class ArchAttributionNet(nn.Module):
    """Unified Phase Arch-Attribution Model supporting all 8 controlled variants G1-G8."""

    def __init__(self, variant: str, dropout: float = 0.1, g6_init_bias: float = 0.0) -> None:
        super().__init__()
        if variant not in G_SPECS:
            raise ValueError(f"Unknown attribution variant: {variant}")
        spec = G_SPECS[variant]
        self.variant = variant
        self.backbone_type = str(spec["backbone"])
        self.use_aux = bool(spec["use_aux"])
        self.use_abs_voltage = bool(spec["use_abs_voltage"])
        self.readout_mode = str(spec["readout_mode"])
        self.agg_mode = str(spec["agg_mode"])
        self.macro_mode = str(spec["macro_mode"])
        self.use_waveforms = bool(spec["use_waveforms"])
        self.use_anchoring = bool(spec["use_anchoring"])
        self.k_knots = K_KNOTS if self.use_anchoring else (K_KNOTS + 1)

        if not self.use_waveforms:
            # G5: Pure static + anchor baseline (zero waveform modules)
            self.in_proj: Optional[nn.Module] = None
            self.in_norm: Optional[nn.Module] = None
            self.cycle_backbone: Optional[nn.Module] = None
            self.global_readout_proj: Optional[nn.Module] = None
            self.cyc_fuse: Optional[nn.Module] = None
            self.macro_enc: Optional[nn.Module] = None
            self.agg_proj: Optional[nn.Module] = None
            self.static_mlp: Optional[nn.Module] = CompactStaticResMLP(D_MACRO_LITE, hidden_dim=64, dropout=dropout)
            self.b3_head = nn.Linear(64, self.k_knots)
            with torch.no_grad():
                nn.init.normal_(self.b3_head.weight, std=1e-3)
                self.b3_head.bias.zero_()
            self.aux_r_head: Optional[nn.Module] = None
            self.aux_eps_head: Optional[nn.Module] = None
            return

        self.static_mlp = None

        # 1. Shared Point Projection + Single-Cycle Backbone
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        if self.backbone_type == "mamba2":
            self.cycle_backbone = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)
        elif self.backbone_type == "pointwise_mlp":
            self.cycle_backbone = PointwiseMLPCycleBackbone(d_model=D_MODEL, hidden_dim=217, dropout=dropout)
        elif self.backbone_type == "causal_transformer_4x":
            self.cycle_backbone = CausalTransformer4xCycleBackbone(
                d_model=D_MODEL, nhead=4, dim_feedforward=256, dropout=dropout
            )
        else:
            raise ValueError(f"Unknown backbone: {self.backbone_type}")

        # 2. Within-Cycle Readout & Per-Cycle Fusion
        if self.readout_mode == "4region":
            self.global_readout_proj = None
            cyc_in_dim = 4 * D_MODEL + 4  # 260
        elif self.readout_mode == "global_mean":
            # G2: Masked global mean pool (64) + Linear(64, 256) + LayerNorm(256), no 4-region flags
            self.global_readout_proj = nn.Sequential(
                nn.Linear(D_MODEL, 4 * D_MODEL),
                nn.LayerNorm(4 * D_MODEL),
            )
            cyc_in_dim = 4 * D_MODEL  # 256
        else:
            raise ValueError(f"Unknown readout_mode: {self.readout_mode}")

        self.cyc_fuse = nn.Sequential(
            nn.Linear(cyc_in_dim, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-State Encoder
        if self.macro_mode == "full17":
            macro_in_dim = D_MACRO_LITE  # 17: [0:13] static + [13:17] anchor
        elif self.macro_mode == "anchor4_only":
            macro_in_dim = 4             # G4: ONLY [13:17] prefix/SOH anchor (static 13d completely removed)
        elif self.macro_mode == "static13_plus_s1":
            macro_in_dim = 14            # G6: ONLY [0:13] static + [13:14] prefix_s_frac (anchor values [14:17] removed)
        else:
            raise ValueError(f"Unknown macro_mode: {self.macro_mode}")

        self.macro_enc = nn.Sequential(
            nn.Linear(macro_in_dim, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Cross-Cycle Aggregation + B3 Knot Head
        if self.agg_mode == "4stats":
            agg_in_dim = 4 * D_CYC_OUT + D_CYC_OUT  # 480
        elif self.agg_mode == "mean_pool":
            agg_in_dim = D_CYC_OUT + D_CYC_OUT      # G3: 192
        else:
            raise ValueError(f"Unknown agg_mode: {self.agg_mode}")

        self.agg_proj = nn.Sequential(
            nn.Linear(agg_in_dim, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.b3_head = nn.Linear(D_CYC_OUT, self.k_knots)
        with torch.no_grad():
            nn.init.normal_(self.b3_head.weight, std=1e-3)
            if self.use_anchoring:
                self.b3_head.bias.zero_()
            else:
                self.b3_head.bias.fill_(float(g6_init_bias))

        # 5. Train-Only Zero-Shortcut Pure-Excitation RC Physical Overpotential Aux Head
        if self.use_aux:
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
        else:
            self.aux_r_head = None
            self.aux_eps_head = None

    def _select_macro_input(self, x_macro: torch.Tensor) -> torch.Tensor:
        if self.macro_mode == "full17":
            return x_macro[:, :D_MACRO_LITE]
        if self.macro_mode == "anchor4_only":
            return x_macro[:, 13:D_MACRO_LITE]
        if self.macro_mode == "static13_plus_s1":
            return x_macro[:, :14]  # [0:13] static + [13] prefix_s_frac; [14:17] anchor values strictly excluded
        raise RuntimeError(f"Invalid macro_mode={self.macro_mode}")

    def _readout_cycle(
        self,
        h_seq: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.readout_mode == "4region":
            r_feats, r_flags = ElectroSSMLiteNet._readout_4_regions(h_seq, step_id, z_raw)
            return r_feats, r_flags
        if self.readout_mode == "global_mean":
            assert self.global_readout_proj is not None
            valid_mask = step_id < 3
            m_f = valid_mask.to(h_seq.dtype).unsqueeze(-1)
            cnt = valid_mask.sum(dim=1).clamp_min(1).to(h_seq.dtype).unsqueeze(-1)
            h_mean = (h_seq * m_f).sum(dim=1) / cnt  # [N, 64]
            r_feats = self.global_readout_proj(h_mean)  # [N, 256]
            return r_feats, None
        raise RuntimeError(f"Invalid readout_mode={self.readout_mode}")

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        assert self.use_waveforms and self.in_proj is not None and self.in_norm is not None and self.cycle_backbone is not None
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = self._readout_cycle(h_seq, step_id, z_raw)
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
        if not self.use_waveforms:
            assert self.static_mlp is not None
            h_fin = self.static_mlp(self._select_macro_input(x_macro))
            return self.b3_head(h_fin), None

        assert self.cyc_fuse is not None and self.macro_enc is not None and self.agg_proj is not None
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
        if r_flags is not None:
            cyc_in = torch.cat([r_feats, r_flags], dim=-1)
        else:
            cyc_in = r_feats
        cyc_lat = self.cyc_fuse(cyc_in)

        grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=pt_in_full.device)
        grid[act_b, act_c] = cyc_lat

        cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)
        cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot

        mac_in = self._select_macro_input(x_macro)
        h_mac = self.macro_enc(mac_in)

        if self.agg_mode == "4stats":
            m_ref = causal_mask & (cyc_idx <= 3)
            cnt_ref = m_ref.sum(dim=1).to(cyc_lat.dtype).unsqueeze(-1)
            sum_ref = (grid * m_ref.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1)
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
            h_fin = self.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
        elif self.agg_mode == "mean_pool":
            h_fin = self.agg_proj(torch.cat([c_full_mean, h_mac], dim=-1))
        else:
            raise RuntimeError(f"Invalid agg_mode={self.agg_mode}")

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
        assert self.use_aux and self.aux_r_head is not None and self.aux_eps_head is not None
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
        }

    def shared_encoder_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        if self.in_proj is not None:
            params.extend(self.in_proj.parameters())
        if self.in_norm is not None:
            params.extend(self.in_norm.parameters())
        if self.cycle_backbone is not None:
            params.extend(self.cycle_backbone.parameters())
        if self.global_readout_proj is not None:
            # Included in aux path for G2 (r_aux comes through global_readout_proj)
            params.extend(self.global_readout_proj.parameters())
        return params

    def backbone_param_count(self) -> int:
        if self.cycle_backbone is None:
            return 0
        return int(sum(p.numel() for p in self.cycle_backbone.parameters() if p.requires_grad))


def build_arch_attribution_model(
    variant: str,
    seed: int,
    device: torch.device,
    *,
    dropout: float = 0.1,
    g6_init_bias: float = 0.0,
) -> ArchAttributionNet:
    """Initialize A0 (ElectroSSM-Lite) at seed, copy exact shared weights, deterministically init modified modules."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 2000):
        model = ArchAttributionNet(variant, dropout=dropout, g6_init_bias=g6_init_bias)

    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}

    for k, v_tgt in tgt_sd.items():
        if variant == "G5":
            # G5 is a standalone compact static+anchor ResMLP
            new_sd[k] = v_tgt.clone()
        elif k in ref_sd and ref_sd[k].shape == v_tgt.shape:
            new_sd[k] = ref_sd[k].clone()
        elif k == "cyc_fuse.0.weight" and variant == "G2":
            # Exact first 256 cols corresponding to readout features
            new_sd[k] = ref_sd[k][:, :256].clone()
        elif k == "macro_enc.0.weight" and variant == "G4":
            # Exact anchor columns [13:17]
            new_sd[k] = ref_sd[k][:, 13:17].clone()
        elif k == "macro_enc.0.weight" and variant == "G6":
            # Exact static(13) + prefix_s_frac(1) columns [0:14]
            new_sd[k] = ref_sd[k][:, :14].clone()
        elif k == "b3_head.weight" and variant == "G6":
            # Keep deterministic small-normal init for 37-knot unanchored head
            new_sd[k] = v_tgt.clone()
        elif k == "b3_head.bias" and variant == "G6":
            # Keep Train_578 mean future SOH init bias
            new_sd[k] = v_tgt.clone()
        else:
            new_sd[k] = v_tgt.clone()

    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


__all__ = [
    "G_SPECS",
    "G_VARIANTS",
    "ArchAttributionNet",
    "CausalTransformer4xCycleBackbone",
    "CompactStaticResMLP",
    "PointwiseMLPCycleBackbone",
    "build_arch_attribution_model",
    "build_unanchored_b3_interp_matrix_fp64",
    "count_train_and_infer_params",
]
