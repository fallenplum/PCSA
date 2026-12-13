#!/usr/bin/env python3
"""Phase Core Ablation: Model Variants A0..A6 built strictly on frozen ElectroSSM-Lite (7f7dc6be).

Variants:
  - A0 : ElectroSSM-Lite (176,042 train / 170,788 infer) — frozen certified reference (reused, zero retrain).
  - A1 : w/o Physics Loss (170,788 / 170,788) — disables aux voltage forward/backward completely.
  - A2 : w/o RC Features (176,042 / 170,788) — zeros standardized RC channels [5:9] on main & aux inputs;
         keeps iq_raw and RC response equation in aux head intact.
  - A3 : CNN + Physics (175,626 / 170,372) — replaces Mamba2 (56,432) with MultiScaleDilatedCNNBackbone (56,016).
  - A4 : CNN w/o Physics (170,372 / 170,372) — A3 with aux disabled (2x2 with A0/A1/A3).
  - A5 : MLP Reconstruction (176,054 / 170,788) — replaces aux_r_head (4,197) with point-wise MLP
         Concat(r_aux[256], iq_norm[5]) -> Linear(261,16) -> GELU -> Linear(16,1) (4,209 params),
         where iq_norm is standardized strictly on Train_578 valid points (Patch 7.1).
  - A6 : Transformer + Physics (176,234 / 170,980) — replaces Mamba2 (56,432) with 2-layer Pre-LN
         TransformerEncoderLayer (d_model=64, nhead=4, dim_feedforward=88, GELU, fixed sinusoidal PE,
         exact backbone params = 56,624, +0.34% vs Mamba2) with strict src_key_padding_mask (Patch 7.2).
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
    Mamba2CycleBackbone,
    MultiScaleDilatedCNNBackbone,
    build_intramamba_param_groups,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

CORE_VARIANTS: Tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4", "A5", "A6")
TRAIN_VARIANTS: Tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6")

CORE_SPECS: Dict[str, Dict[str, Any]] = {
    "A0": {
        "display_name": "ElectroSSM-Lite (A0)",
        "backbone": "mamba2",
        "use_aux": True,
        "mask_rc_input": False,
        "aux_mode": "rc_linear",
        "expected_backbone_params": 56432,
        "expected_train_params": 176042,
        "expected_infer_params": 170788,
    },
    "A1": {
        "display_name": "w/o Physics Loss (A1)",
        "backbone": "mamba2",
        "use_aux": False,
        "mask_rc_input": False,
        "aux_mode": "none",
        "expected_backbone_params": 56432,
        "expected_train_params": 170788,
        "expected_infer_params": 170788,
    },
    "A2": {
        "display_name": "w/o RC Features (A2)",
        "backbone": "mamba2",
        "use_aux": True,
        "mask_rc_input": True,
        "aux_mode": "rc_linear",
        "expected_backbone_params": 56432,
        "expected_train_params": 176042,
        "expected_infer_params": 170788,
    },
    "A3": {
        "display_name": "CNN + Physics (A3)",
        "backbone": "cnn",
        "use_aux": True,
        "mask_rc_input": False,
        "aux_mode": "rc_linear",
        "expected_backbone_params": 56016,
        "expected_train_params": 175626,
        "expected_infer_params": 170372,
    },
    "A4": {
        "display_name": "CNN w/o Physics (A4)",
        "backbone": "cnn",
        "use_aux": False,
        "mask_rc_input": False,
        "aux_mode": "none",
        "expected_backbone_params": 56016,
        "expected_train_params": 170372,
        "expected_infer_params": 170372,
    },
    "A5": {
        "display_name": "MLP Reconstruction (A5)",
        "backbone": "mamba2",
        "use_aux": True,
        "mask_rc_input": False,
        "aux_mode": "mlp",
        "expected_backbone_params": 56432,
        "expected_train_params": 176054,
        "expected_infer_params": 170788,
    },
    "A6": {
        "display_name": "Transformer + Physics (A6)",
        "backbone": "transformer",
        "use_aux": True,
        "mask_rc_input": False,
        "aux_mode": "rc_linear",
        "expected_backbone_params": 56624,
        "expected_train_params": 176234,
        "expected_infer_params": 170980,
    },
}


class TransformerCycleBackbone(nn.Module):
    """2-layer Pre-LN TransformerEncoderLayer (d_model=64, nhead=4, d_ff=88, GELU, fixed sinusoidal PE).

    Exact parameter count = 2 * 28,312 = 56,624 (+0.34% vs Mamba2's 56,432).
    Strictly passes src_key_padding_mask=~valid_mask and zeros padded outputs.
    """

    def __init__(self, d_model: int = D_MODEL, nhead: int = 4, dim_feedforward: int = 88, dropout: float = 0.1, max_len: int = 256) -> None:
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

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model], valid_mask: [B, L] bool (True=valid, False=pad)
        L = x.shape[1]
        m_f = valid_mask.to(x.dtype).unsqueeze(-1)
        h = (x + self.pe[:, :L, :]) * m_f
        key_pad = ~valid_mask  # True where padded -> blocked in MultiheadAttention
        # Guard against any hypothetical all-padding row
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=key_pad) * m_f
        return h


class CoreAblationNet(nn.Module):
    """Core ablation variants A0..A6 matching ElectroSSM-Lite (176K) exactly."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in CORE_SPECS:
            raise ValueError(f"Unknown core ablation variant: {variant}")
        spec = CORE_SPECS[variant]
        self.variant = variant
        self.backbone_type = str(spec["backbone"])
        self.use_aux = bool(spec["use_aux"])
        self.mask_rc_input = bool(spec["mask_rc_input"])
        self.aux_mode = str(spec["aux_mode"])
        self.use_bypass = False
        self.use_soh_stats = False
        self.use_mamba = self.backbone_type == "mamba2"
        self.use_phys_time = False

        # 1. Shared Point Projection + Single-Cycle Backbone
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        if self.backbone_type == "mamba2":
            self.cycle_backbone: nn.Module = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)
        elif self.backbone_type == "cnn":
            self.cycle_backbone = MultiScaleDilatedCNNBackbone(d_model=D_MODEL)
        elif self.backbone_type == "transformer":
            self.cycle_backbone = TransformerCycleBackbone(d_model=D_MODEL, nhead=4, dim_feedforward=88, dropout=dropout)
        else:
            raise ValueError(f"Unknown backbone: {self.backbone_type}")

        # 2. Per-Cycle Fusion (260 -> 144 -> 96)
        cyc_in_dim = 4 * D_MODEL + 4
        self.cyc_fuse = nn.Sequential(
            nn.Linear(cyc_in_dim, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-State Encoder (17 -> 96 -> 96)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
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

        # 5. Train-Only Auxiliary Overpotential Head
        if self.use_aux:
            if self.aux_mode == "rc_linear":
                self.aux_r_head: Optional[nn.Module] = nn.Sequential(
                    nn.Linear(4 * D_MODEL, 16),
                    nn.GELU(),
                    nn.Linear(16, 5),
                )
                with torch.no_grad():
                    self.aux_r_head[-1].bias.fill_(-2.0)
                self.aux_mlp_head: Optional[nn.Module] = None
            elif self.aux_mode == "mlp":
                # Patch 7.1: Concat(r_aux [256], iq_norm [5]) -> Linear(261, 16) -> GELU -> Linear(16, 1) = 4,209 params
                self.aux_r_head = None
                self.aux_mlp_head = nn.Sequential(
                    nn.Linear(4 * D_MODEL + 5, 16),
                    nn.GELU(),
                    nn.Linear(16, 1),
                )
            else:
                raise ValueError(f"Unknown aux_mode: {self.aux_mode}")

            self.aux_eps_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(D_MODEL, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            with torch.no_grad():
                nn.init.zeros_(self.aux_eps_head[-1].weight)
                nn.init.zeros_(self.aux_eps_head[-1].bias)
        else:
            self.aux_r_head = None
            self.aux_mlp_head = None
            self.aux_eps_head = None

        # Non-trainable buffers for Train_578-only iq_norm stats (used by A5, 0 trainable params)
        self.register_buffer("iq_mean", torch.zeros(5, dtype=torch.float32))
        self.register_buffer("iq_std", torch.ones(5, dtype=torch.float32))

    def set_iq_norm_stats(self, iq_mean: torch.Tensor, iq_std: torch.Tensor) -> None:
        with torch.no_grad():
            self.iq_mean.copy_(iq_mean.to(self.iq_mean.device, dtype=torch.float32))
            self.iq_std.copy_(iq_std.to(self.iq_std.device, dtype=torch.float32).clamp_min(1e-6))

    def _prepare_pt_in(self, pt_in: torch.Tensor) -> torch.Tensor:
        if self.mask_rc_input:
            out = pt_in.clone()
            out[:, :, 5:9] = 0.0  # A2: zero standardized 4-scale RC response channels
            return out
        return pt_in

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pt_use = self._prepare_pt_in(pt_in)
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_use.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_use * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = ElectroSSMLiteNet._readout_4_regions(h_seq, step_id, z_raw)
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
        assert self.use_aux and self.aux_eps_head is not None
        pt_zero_eta = pt_act.clone()
        pt_zero_eta[:, :, 1] = 0.0
        pt_zero_eta[:, :, 13] = 0.0

        h_aux, r_aux, _ = self.encode_cycles_packed(pt_zero_eta, dt_act, st_act, z_act)
        eps_k = 0.10 * torch.tanh(self.aux_eps_head(h_aux).squeeze(-1))

        if self.aux_mode == "rc_linear":
            assert self.aux_r_head is not None
            r_raw = self.aux_r_head(r_aux)
            R_coeffs = 0.5 * F.softplus(r_raw)
            eta_main = torch.sum(R_coeffs.unsqueeze(1) * raw_iq_act, dim=-1)
        elif self.aux_mode == "mlp":
            assert self.aux_mlp_head is not None
            # Patch 7.1: standardize 5d iq using Train_578 valid-point stats (0 trainable params)
            iq_norm = (raw_iq_act - self.iq_mean.view(1, 1, 5)) / self.iq_std.view(1, 1, 5)
            L_act = raw_iq_act.shape[1]
            r_exp = r_aux.unsqueeze(1).expand(-1, L_act, -1)
            mlp_in = torch.cat([r_exp, iq_norm], dim=-1)  # [N_act, L_act, 261]
            eta_main = self.aux_mlp_head(mlp_in).squeeze(-1)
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

        return {
            "loss_aux": loss_aux,
            "rmse_v": rmse_v,
            "n_sup_pts": sup_mask.sum().detach(),
        }

    def shared_encoder_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params


def build_core_ablation_model(
    variant: str,
    seed: int,
    device: torch.device,
    iq_mean: Optional[torch.Tensor] = None,
    iq_std: Optional[torch.Tensor] = None,
    dropout: float = 0.1,
) -> CoreAblationNet:
    """Initialize A0 (ElectroSSM-Lite) at seed, copy all unmodified shared weights, deterministically init new modules."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 1000):
        model = CoreAblationNet(variant, dropout=dropout)

    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}

    for k, v_tgt in tgt_sd.items():
        if k in ("iq_mean", "iq_std"):
            new_sd[k] = v_tgt.clone()
        elif k in ref_sd and ref_sd[k].shape == v_tgt.shape:
            # Copy exact unmodified A0 initial weight (in_proj, in_norm, cyc_fuse, macro_enc, agg_proj, b3_head,
            # plus cycle_backbone for Mamba2 variants & aux_r_head/aux_eps_head where kept)
            new_sd[k] = ref_sd[k].clone()
        else:
            # New module (CNN backbone, Transformer backbone, or A5 aux_mlp_head): keep independent deterministic init
            new_sd[k] = v_tgt.clone()

    model.load_state_dict(new_sd, strict=True)
    if iq_mean is not None and iq_std is not None:
        model.set_iq_norm_stats(iq_mean, iq_std)
    return model.to(device)


__all__ = [
    "CORE_SPECS",
    "CORE_VARIANTS",
    "TRAIN_VARIANTS",
    "CoreAblationNet",
    "TransformerCycleBackbone",
    "build_core_ablation_model",
    "build_intramamba_param_groups",
    "count_train_and_infer_params",
]
