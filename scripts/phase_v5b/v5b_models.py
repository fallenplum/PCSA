#!/usr/bin/env python3
"""ElectroSSM V5b: Three Controlled Single-Cycle Models (A0, Local, G7).

All three models share 100% identical:
  - 14d point waveform input (including 4-scale RC features) -> in_proj(14->64) + in_norm
  - 4-region physical readout (chg_mean, chg_rest_end, dis_mean, dis_tail20) + 4 flags
  - Per-cycle fusion cyc_fuse (260->144->96, no 41d bypass, matching ElectroSSM-Lite)
  - Macro condition-anchor encoder macro_enc (17->96->96, no 22d SOH stats)
  - Cross-cycle 4-stat aggregation (c_ref, c_end, c_full_mean, c_half_diff + h_mac -> 96)
  - Certified anchor a_S + 36-knot B3 spline decoder
  - Train-only zero-shortcut pure-excitation RC overpotential aux head (15% encoder grad cap)

Only the single-cycle backbone differs across the 3 controlled models:
  - A0    : Native 2-layer official mamba_ssm.Mamba2 (d_model=64, d_state=16, d_conv=4, expand=2, headdim=16, ngroups=1)
            Active/Nominal params: 176,042 train / 170,788 infer (backbone 56,432)
  - Local : Same 2-layer Mamba2 with BOTH layers' cross-step recurrence removed (H_{t-1} == 0),
            retaining causal conv1d (width 4), SiLU, current-step local write:
                y_local[t, head, :] = d[t, head] * X[t, head, :] * dot(B[t, 0, :], C[t, 0, :])
            plus D skip connection, z gating, RMSNorm, out_proj, residual, and valid mask (in BOTH main & aux paths).
            A_log (16 params across 2 layers) is frozen/inactive (requires_grad=False):
            Active params: 176,026 train / 170,772 infer (backbone active 56,416; nominal 176,042 / 170,788).
  - G7    : Repository parameter-matched 2-layer Pointwise Residual MLP (hidden_dim=217, backbone 56,370).
            Active/Nominal params: 175,980 train / 170,726 infer.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from mamba_ssm import Mamba2
except ImportError:  # Allow CPU-only syntax/unit imports on machines without CUDA mamba_ssm
    Mamba2 = None  # type: ignore[assignment]

from scripts.phase_arch_attribution.arch_attribution_models import PointwiseMLPCycleBackbone
from scripts.phase_electrossm_lite.electrossm_lite_models import (
    D_MACRO_LITE,
    build_variant_from_full_init,
)
from scripts.phase_intramamba.intramamba_models import (
    D_CYC_OUT,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
    IntraMambaNet,
    Mamba2CycleBackbone,
    build_intramamba_param_groups,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

V5B_MODELS: Tuple[str, ...] = ("A0", "Local", "G7")

V5B_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "A0": {
        "display_name": "A0 (Native 2L Mamba2)",
        "expected_active_train_params": 176042,
        "expected_active_infer_params": 170788,
        "expected_nominal_train_params": 176042,
        "expected_nominal_infer_params": 170788,
        "expected_active_backbone_params": 56432,
        "expected_inactive_params": 0,
    },
    "Local": {
        "display_name": "Local (Zero-Recur Mamba2 Write)",
        "expected_active_train_params": 176026,
        "expected_active_infer_params": 170772,
        "expected_nominal_train_params": 176042,
        "expected_nominal_infer_params": 170788,
        "expected_active_backbone_params": 56416,
        "expected_inactive_params": 16,
    },
    "G7": {
        "display_name": "G7 (Pointwise ResMLP)",
        "expected_active_train_params": 175980,
        "expected_active_infer_params": 170726,
        "expected_nominal_train_params": 175980,
        "expected_nominal_infer_params": 170726,
        "expected_active_backbone_params": 56370,
        "expected_inactive_params": 0,
    },
}


def _compute_D_term(m2: nn.Module, x_in: torch.Tensor) -> torch.Tensor:
    """Compute exact Mamba2 feedthrough skip D * x_in with shape [N, L, H, P]."""
    if m2.D_has_hdim:
        return rearrange(m2.D, "(h p) -> h p", p=m2.headdim).view(1, 1, m2.nheads, m2.headdim) * x_in
    return m2.D.view(1, 1, m2.nheads, 1) * x_in


class LocalZeroRecurMamba2Layer(nn.Module):
    """Single-cycle Mamba2 layer with cross-step state propagation strictly removed (H_{t-1} == 0).

    Retains exact pre_norm, in_proj, causal conv1d (width 4) + SiLU, dt_bias + softplus,
    current-step local write y_local[t, head, :] = d[t, head] * X[t, head, :] * dot(B[t, 0, :], C[t, 0, :]),
    D skip connection, z gating, RMSNorm, out_proj, residual, and strict right-padding masking.
    A_log is unused and marked requires_grad_(False).
    """

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        if Mamba2 is None:
            raise RuntimeError("mamba_ssm CUDA package is required for LocalZeroRecurMamba2Layer")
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
        # A_log is completely inactive when cross-step recurrence H_{t-1} is removed
        self.mamba2.A_log.requires_grad_(False)

    def _extract_local_components(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=m2.headdim)      # [N, L, H, P]
        B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=m2.ngroups)      # [N, L, 1, N_st]
        C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=m2.ngroups)      # [N, L, 1, N_st]

        dt_in = dt_raw * m
        d = F.softplus(dt_in.float() + m2.dt_bias.float().view(1, 1, -1))  # [N, L, H]
        return m, z, x_h, B_g, C_g, d

    def _finish_output(
        self,
        x: torch.Tensor,
        y_scan: torch.Tensor,
        x_h: torch.Tensor,
        z: torch.Tensor,
        m: torch.Tensor,
    ) -> torch.Tensor:
        m2 = self.mamba2
        D_term = _compute_D_term(m2, x_h)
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

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: Optional[torch.Tensor] = None) -> torch.Tensor:
        del dt_sec  # Native learned dt path (exact A0 parity)
        m, z, x_h, B_g, C_g, d = self._extract_local_components(x, valid_mask)
        # Exact zero-recurrence current-step write for ngroups=1:
        # y_local[t, head, :] = d[t, head] * X[t, head, :] * dot(B[t, 0, :], C[t, 0, :])
        bc_dot = torch.sum(B_g[:, :, 0, :].float() * C_g[:, :, 0, :].float(), dim=-1)  # [N, L]
        y_local = (d.unsqueeze(-1) * x_h.float() * bc_dot.unsqueeze(-1).unsqueeze(-1)).to(x_h.dtype)
        return self._finish_output(x, y_local, x_h, z, m)

    def forward_explicit_zero_state_ref(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Explicit step-by-step SSD recurrence with H_{t-1} forcibly zeroed at every step t (for precheck)."""
        m, z, x_h, B_g, C_g, d = self._extract_local_components(x, valid_mask)
        N, L, H, P = x_h.shape
        N_st = B_g.shape[-1]
        A = -torch.exp(self.mamba2.A_log.float())  # [H]
        y_steps: List[torch.Tensor] = []
        for t in range(L):
            # Explicitly force H_{t-1} = 0 at every step t
            H_prev = torch.zeros((N, H, P, N_st), dtype=torch.float32, device=x.device)
            decay = torch.exp(A.view(1, H) * d[:, t, :]).view(N, H, 1, 1)
            # H_t[h, p, n] = decay * H_prev + d[t, h] * X[t, h, p] * B[t, 0, n]
            d_t = d[:, t, :].view(N, H, 1, 1)
            x_t = x_h[:, t, :, :].float().unsqueeze(-1)     # [N, H, P, 1]
            b_t = B_g[:, t, 0, :].float().view(N, 1, 1, N_st)
            c_t = C_g[:, t, 0, :].float().view(N, 1, 1, N_st)
            H_t = decay * H_prev + d_t * x_t * b_t          # [N, H, P, N_st]
            y_t = torch.sum(H_t * c_t, dim=-1)              # [N, H, P]
            y_steps.append(y_t)
        y_scan = torch.stack(y_steps, dim=1).to(x_h.dtype)  # [N, L, H, P]
        return self._finish_output(x, y_scan, x_h, z, m)


class LocalZeroRecurMamba2Backbone(nn.Module):
    """2-layer LocalZeroRecurMamba2 backbone (receptive field = 7 tokens = 1 + 3 + 3)."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            LocalZeroRecurMamba2Layer(d_model=d_model),
            LocalZeroRecurMamba2Layer(d_model=d_model),
        ])

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        for layer in self.layers:
            h = layer(h, valid_mask, dt_sec)
        return h * m

    def forward_explicit_zero_state_ref(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        for layer in self.layers:
            h = layer.forward_explicit_zero_state_ref(h, valid_mask)
        return h * m


class V5bNet(nn.Module):
    """Unified Phase V5b ElectroSSM-Lite Network for A0, Local, and G7."""

    def __init__(self, model_name: str, dropout: float = 0.1) -> None:
        super().__init__()
        if model_name not in V5B_MODEL_SPECS:
            raise ValueError(f"Unknown V5b model {model_name!r}, expected one of {V5B_MODELS}")
        self.model_name = model_name
        self.use_bypass = False
        self.use_soh_stats = False
        self.use_aux = True
        self.macro_dim = D_MACRO_LITE

        # 1. Shared Point Projection + Single-Cycle Backbone (d_model=64)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        if model_name == "A0":
            self.cycle_backbone: nn.Module = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)
        elif model_name == "Local":
            self.cycle_backbone = LocalZeroRecurMamba2Backbone(d_model=D_MODEL)
        elif model_name == "G7":
            self.cycle_backbone = PointwiseMLPCycleBackbone(d_model=D_MODEL, hidden_dim=217, dropout=dropout)
        else:
            raise ValueError(f"Unsupported model_name={model_name!r}")

        # 2. Per-Cycle Fusion (260 -> 144 -> 96)
        self.cyc_fuse = nn.Sequential(
            nn.Linear(4 * D_MODEL + 4, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-Anchor Encoder (17 -> 96 -> 96)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Cross-Cycle 4-Stat Aggregation (480 -> 96) + 36-Knot B3 Head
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
        del bypass_full  # ElectroSSM-Lite drops 41d bypass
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
        cyc_lat = self.cyc_fuse(torch.cat([r_feats, r_flags], dim=-1))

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
        """Active trainable parameters shared between SOH forward and RC aux forward."""
        params: List[nn.Parameter] = []
        for mod in (self.in_proj, self.in_norm, self.cycle_backbone):
            for p in mod.parameters():
                if p.requires_grad:
                    params.append(p)
        return params


def count_v5b_params(model: nn.Module) -> Dict[str, int]:
    """Explicitly report BOTH active trainable parameters and nominal total parameters."""
    active_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    active_aux = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("aux_"))
    nominal_train = sum(p.numel() for p in model.parameters())
    nominal_aux = sum(p.numel() for n, p in model.named_parameters() if n.startswith("aux_"))
    active_backbone = sum(p.numel() for p in model.cycle_backbone.parameters() if p.requires_grad)
    inactive = nominal_train - active_train
    return {
        "active_train_params": int(active_train),
        "active_infer_params": int(active_train - active_aux),
        "nominal_train_params": int(nominal_train),
        "nominal_infer_params": int(nominal_train - nominal_aux),
        "active_backbone_params": int(active_backbone),
        "inactive_params": int(inactive),
    }


def build_v5b_model(
    model_name: str,
    seed: int,
    device: torch.device,
    *,
    dropout: float = 0.1,
) -> V5bNet:
    """Build A0/Local/G7 with bit-identical shared initialization from fresh ElectroSSM-Lite(seed)."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 2000):
        model = V5bNet(model_name, dropout=dropout)

    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}
    for k, v_tgt in tgt_sd.items():
        if k in ref_sd and ref_sd[k].shape == v_tgt.shape:
            new_sd[k] = ref_sd[k].clone()
        else:
            new_sd[k] = v_tgt.clone()
    model.load_state_dict(new_sd, strict=True)

    # Re-verify A_log freeze on Local after state_dict load
    if model_name == "Local":
        for lyr in model.cycle_backbone.layers:
            lyr.mamba2.A_log.requires_grad_(False)

    return model.to(device)


__all__ = [
    "V5B_MODELS",
    "V5B_MODEL_SPECS",
    "LocalZeroRecurMamba2Layer",
    "LocalZeroRecurMamba2Backbone",
    "V5bNet",
    "build_intramamba_param_groups",
    "build_v5b_model",
    "count_v5b_params",
]
