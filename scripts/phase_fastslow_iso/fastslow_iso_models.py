#!/usr/bin/env python3
"""Phase FastSlow-Iso: Mathematically Isomorphic Fast-Slow Battery Neural Encoder (ElectroSSM-Iso).

Built strictly on top of frozen baseline ElectroSSM-Lite (A0, 176,042 train / 170,788 infer params) with
three lightweight, zero-init-anchored, mathematically isomorphic innovations:

  Fast Scale (Intra-cycle 192 pts):
    eta_c = V_c - U_init
      -> Controlled-Residual Mamba2 (Module 3: LayerScale eta_l init=0.5 + Branch Dropout p=0.1, +128 params)
      -> PA-PhaseAttn (Module 1: Physical-Prior Anchored Phase Query Attention, +2,308 params)
         l_{c,m,k} = (q_m^T K_{c,k}) / sqrt(32) - gamma_m * (1 - pi_{c,m,k}),
         q_m = 0, gamma_m = softplus(gamma_raw) init 5.0; seamlessly degrades to full-cycle content attention
         when a physical phase is absent (e.g., no rest segment on HUST).

  Slow Scale (Cross-cycle S cycles):
    Delta h_c = h_c - h_ref, u_c = (c - c_ref) / max(S - c_ref, 1) in [0, 1]
      -> RA-ExpEvo (Module 2: Reference-Anchored Continuous Exponential-Kernel Differential Operator, +1,816 params)
         g_c = W_2 tanh(W_1 LN(Delta h_c)) in R^4 (hidden=16, W_2 zero-init)
         z^(1) = sum softmax(beta_1 u_c + g_{c,1}) Delta h_c          (beta_1 init 0.0)
         z^(2) = sum softmax(beta_2 u_c + g_{c,2}) Delta h_c          (beta_2 init +6.0)
         z^(3) = sum [softmax(beta_3^+ u_c + g_{c,3}) - softmax(-beta_3^- u_c + g_{c,4})] Delta h_c
                 (beta_3^+, beta_3^- = softplus(...) init +4.0)
         H_deg = [h_ref, z^(1), z^(2), z^(3)] in R^{4 * 96 = 384} (ZERO downstream dim change!)
      -> SOH-Anchored 36-Knot B3 Incremental Decoder (unchanged).

Controlled Variants (all preserving exact A0 14d inputs, 17d macro, aux overpotential loss & 15% grad cap):
  - FS1_Reg  : A0 + Module 3 (LayerScale 0.5 + Branch Dropout 0.1)               -> 176,170 train params
  - FS2_PA   : A0 + Module 1 (PA-PhaseAttn)                                      -> 178,350 train params
  - FS3_RA   : A0 + Module 2 (RA-ExpEvo)                                         -> 177,858 train params
  - FS4_Full : ElectroSSM-Iso (Modules 1 + 2 + 3 combined)                       -> 180,294 train params
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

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
    PhysicsTimeZOHMamba2Layer,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
except ImportError:
    mamba_chunk_scan_combined = None  # type: ignore[assignment]

FS_VARIANTS: Tuple[str, ...] = ("FS1_Reg", "FS2_PA", "FS3_RA", "FS4_Full")

FS_SPECS: Dict[str, Dict[str, Any]] = {
    "FS1_Reg": {
        "display_name": "A0 + Mamba2 LayerScale+Drop (FS1)",
        "use_reg": True,
        "use_pa": False,
        "use_ra": False,
    },
    "FS2_PA": {
        "display_name": "A0 + PA-PhaseAttn (FS2)",
        "use_reg": False,
        "use_pa": True,
        "use_ra": False,
    },
    "FS3_RA": {
        "display_name": "A0 + RA-ExpEvo (FS3)",
        "use_reg": False,
        "use_pa": False,
        "use_ra": True,
    },
    "FS4_Full": {
        "display_name": "ElectroSSM-Iso Full (FS4)",
        "use_reg": True,
        "use_pa": True,
        "use_ra": True,
    },
}


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(float(y)))


class ControlledMamba2Layer(PhysicsTimeZOHMamba2Layer):
    """Native official Mamba2 layer with optional LayerScale (init=0.5) + Branch Dropout (p=0.1) & strict pad mask."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        use_layerscale_drop: bool = False,
        ls_init: float = 0.5,
        branch_dropout: float = 0.1,
    ) -> None:
        super().__init__(d_model=d_model, use_phys_time=False)
        self.use_layerscale_drop = bool(use_layerscale_drop)
        if self.use_layerscale_drop:
            self.layer_scale = nn.Parameter(torch.full((d_model,), float(ls_init)))
            self.branch_drop = nn.Dropout(float(branch_dropout))
        else:
            self.layer_scale = None
            self.branch_drop = None

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: torch.Tensor) -> torch.Tensor:
        if not self.use_layerscale_drop:
            return super().forward(x, valid_mask, dt_sec)

        m = valid_mask.to(x.dtype).unsqueeze(-1)  # [N, L, 1]
        u = self.pre_norm(x) * m

        m2 = self.mamba2
        zxbcdt = m2.in_proj(u) * m
        z, xBC, dt_raw = torch.split(
            zxbcdt,
            [m2.d_ssm, m2.d_ssm + 2 * m2.ngroups * m2.d_state, m2.nheads],
            dim=-1,
        )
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
        A = -torch.exp(m2.A_log.float())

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

        if m2.D_has_hdim:
            D_term = rearrange(m2.D, "(h p) -> h p", p=m2.headdim).view(1, 1, m2.nheads, m2.headdim) * x_h
        else:
            D_term = m2.D.view(1, 1, m2.nheads, 1) * x_h
        m_h = m.unsqueeze(-1)
        y_h = (y_scan + D_term) * m_h

        y_flat = rearrange(y_h, "b l h p -> b l (h p)")
        z_masked = z * m
        if m2.rmsnorm:
            y_normed = m2.norm(y_flat, z_masked)
        else:
            y_normed = y_flat * F.silu(z_masked)
        out = m2.out_proj(y_normed) * m
        # Controlled residual scaling + branch dropout with strict right-padding zeroing
        out = self.branch_drop(self.layer_scale.view(1, 1, -1) * out) * m
        return (x + out) * m


class ControlledMamba2CycleBackbone(nn.Module):
    """2-layer official Mamba2 backbone with optional LayerScale + Branch Dropout."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        use_layerscale_drop: bool = False,
        ls_init: float = 0.5,
        branch_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            ControlledMamba2Layer(
                d_model=d_model,
                use_layerscale_drop=use_layerscale_drop,
                ls_init=ls_init,
                branch_dropout=branch_dropout,
            ),
            ControlledMamba2Layer(
                d_model=d_model,
                use_layerscale_drop=use_layerscale_drop,
                ls_init=ls_init,
                branch_dropout=branch_dropout,
            ),
        ])

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, dt_sec: torch.Tensor) -> torch.Tensor:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        for layer in self.layers:
            h = layer(h, valid_mask, dt_sec)
        return h * m


class PAPhaseAttention(nn.Module):
    """Module 1: Physical-Prior Anchored Phase Query Attention (PA-PhaseAttn, +2,308 params).

    Replaces hard 4-region pooling with soft physics-anchored queries:
      K_c = W_K LN(H_c) in R^{L x 32}
      l_{c,m,k} = (q_m^T K_{c,k}) / sqrt(32) - gamma_m * (1 - pi_{c,m,k})
      alpha_{c,m,k} = softmax_{k: valid}(l_{c,m,k})
      r_{c,m} = sum_k alpha_{c,m,k} H_{c,k} in R^{64}

    4 physical phase indicator masks pi_{c,m,k} in {0, 1}:
      m=1: Charge phase (step_id == 0)
      m=2: Rest / Relaxation phase (step_id == 1; when absent as on HUST, -gamma_2 cancels in softmax -> content attn!)
      m=3: Discharge phase (step_id == 2)
      m=4: Discharge final 20% tail (step_id == 2 & z_raw <= 0.20)
    """

    def __init__(self, d_model: int = D_MODEL, d_key: int = 32, gamma_init: float = 5.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_key = int(d_key)
        self.scale = 1.0 / math.sqrt(float(d_key))
        self.key_norm = nn.LayerNorm(d_model)
        self.key_proj = nn.Linear(d_model, d_key, bias=False)
        self.phase_queries = nn.Parameter(torch.zeros(4, d_key))
        self.gamma_raw = nn.Parameter(torch.full((4,), _inv_softplus(gamma_init)))

    @staticmethod
    def build_phase_masks(step_id: torch.Tensor, z_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return pi_mask [N, 4, L] float and valid_mask [N, L] bool."""
        valid_mask = step_id < 3
        m1 = step_id == 0
        m2 = step_id == 1
        m3 = step_id == 2
        m4 = m3 & (z_raw <= 0.20 + 1e-6)
        pi_mask = torch.stack([m1, m2, m3, m4], dim=1)  # [N, 4, L] bool
        return pi_mask, valid_mask

    def forward(
        self,
        h_seq: torch.Tensor,    # [N, L, 64]
        step_id: torch.Tensor,  # [N, L] uint8
        z_raw: torch.Tensor,    # [N, L] float
        *,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        N, L, _ = h_seq.shape
        pi_bool, valid_mask = self.build_phase_masks(step_id, z_raw)
        pi_f = pi_bool.to(h_seq.dtype)

        # Compute low-rank keys K_c = W_K LN(H_c) strictly masked on valid tokens
        k_proj = self.key_proj(self.key_norm(h_seq))  # [N, L, 32]
        q_scores = torch.einsum("md,nld->nml", self.phase_queries, k_proj) * self.scale  # [N, 4, L]

        gamma = F.softplus(self.gamma_raw).to(h_seq.dtype).view(1, 4, 1)  # strictly > 0, init 5.0
        logits = q_scores - gamma * (1.0 - pi_f)
        # Mask invalid right-padding tokens strictly out of softmax
        logits = logits.masked_fill(~valid_mask.unsqueeze(1), -1e9)

        alpha = F.softmax(logits, dim=-1)
        alpha = alpha * valid_mask.unsqueeze(1).to(alpha.dtype)  # exact 0 on right-padding
        r_4 = torch.einsum("nml,nld->nmd", alpha, h_seq)  # [N, 4, 64]
        r_feats = r_4.reshape(N, 4 * self.d_model)        # [N, 256]
        r_flags = pi_bool.any(dim=-1).to(h_seq.dtype)     # [N, 4] physical phase presence flags
        return r_feats, r_flags, (alpha if return_weights else None)


class RAExpEvoAggregator(nn.Module):
    """Module 2: Reference-Anchored Continuous Exponential-Kernel Differential Operator (RA-ExpEvo, +1,816 params).

    Replaces hard [h_ref, h_end, h_mean, h_half_diff] on per-cycle latents h_c in R^{D_CYC_OUT=96}:
      Delta h_c = h_c - h_ref
      u_c = (c - c_ref) / max(S - c_ref, 1) in [0, 1]   (c_ref = first valid cycle <= S, strictly causal)
      g_c = W_2 tanh(W_1 LN(Delta h_c)) in R^4          (hidden=16, W_2 strictly zero-init)
      z^(1) = sum softmax(beta_1 u_c + g_{c,0}) Delta h_c                     (beta_1 init 0.0)
      z^(2) = sum softmax(beta_2 u_c + g_{c,1}) Delta h_c                     (beta_2 init +6.0)
      z^(3) = sum [softmax(beta_3^+ u_c + g_{c,2}) - softmax(-beta_3^- u_c + g_{c,3})] Delta h_c
              (beta_3^+, beta_3^- = softplus(...) init +4.0)
      Output: [h_ref, z^(1), z^(2), z^(3)] in R^{4 * 96 = 384} -> unchanged agg_proj(480 -> 96)!
    """

    def __init__(self, d_cyc: int = D_CYC_OUT, hidden_dim: int = 16) -> None:
        super().__init__()
        self.d_cyc = int(d_cyc)
        self.dh_norm = nn.LayerNorm(d_cyc)
        self.g_w1 = nn.Linear(d_cyc, hidden_dim)
        self.g_w2 = nn.Linear(hidden_dim, 4)
        with torch.no_grad():
            nn.init.zeros_(self.g_w2.weight)
            nn.init.zeros_(self.g_w2.bias)

        self.beta1 = nn.Parameter(torch.tensor(0.0))
        self.beta2 = nn.Parameter(torch.tensor(6.0))
        self.beta3_pos_raw = nn.Parameter(torch.tensor(_inv_softplus(4.0)))
        self.beta3_neg_raw = nn.Parameter(torch.tensor(_inv_softplus(4.0)))

    def forward(
        self,
        grid: torch.Tensor,         # [B, S_max, D_CYC_OUT]
        causal_mask: torch.Tensor,  # [B, S_max] bool (cyc_valid & cyc_idx <= s_len)
        s_len: torch.Tensor,        # [B] int64
        *,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, S_max, D = grid.shape
        dt = grid.dtype
        cyc_idx = torch.arange(1, S_max + 1, device=grid.device, dtype=torch.long).unsqueeze(0)  # [1, S_max]
        cm_f = causal_mask.to(dt).unsqueeze(-1)  # [B, S_max, 1]

        # 1. Exact same causal reference state h_ref as A0 (mean over valid c <= 3, fallback full prefix mean)
        cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(dt).unsqueeze(-1)
        c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot
        m_ref = causal_mask & (cyc_idx <= 3)
        cnt_ref = m_ref.sum(dim=1).to(dt).unsqueeze(-1)
        sum_ref = (grid * m_ref.to(dt).unsqueeze(-1)).sum(dim=1)
        h_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)  # [B, D]

        # 2. Latent baseline subtraction Delta h_c = h_c - h_ref (strictly 0 on invalid/future cycles)
        delta_h = (grid - h_ref.unsqueeze(1)) * cm_f  # [B, S_max, D]

        # 3. Strictly causal normalized cycle progress u_c = (c - c_ref) / max(S - c_ref, 1) in [0, 1]
        #    c_ref = first valid cycle index <= S
        big_idx = torch.full_like(cyc_idx.expand(B, S_max), S_max + 10)
        c_first = torch.where(causal_mask, cyc_idx.expand(B, S_max), big_idx).min(dim=1, keepdim=True).values  # [B, 1]
        denom = (s_len.view(B, 1) - c_first).clamp_min(1).to(dt)
        u_c = ((cyc_idx.to(dt) - c_first.to(dt)) / denom).clamp(0.0, 1.0) * causal_mask.to(dt)  # [B, S_max]

        # 4. Content micro-adjustment scores g_c in R^4 (zero-init at step 0)
        g_c = self.g_w2(torch.tanh(self.g_w1(self.dh_norm(delta_h))))  # [B, S_max, 4]

        beta3_pos = F.softplus(self.beta3_pos_raw).to(dt)
        beta3_neg = F.softplus(self.beta3_neg_raw).to(dt)

        def _masked_softmax(score: torch.Tensor) -> torch.Tensor:
            sc = score.masked_fill(~causal_mask, -1e9)
            w = F.softmax(sc, dim=-1)
            return w * causal_mask.to(w.dtype)

        w1 = _masked_softmax(self.beta1.to(dt) * u_c + g_c[:, :, 0])
        w2 = _masked_softmax(self.beta2.to(dt) * u_c + g_c[:, :, 1])
        w3_pos = _masked_softmax(beta3_pos * u_c + g_c[:, :, 2])
        w3_neg = _masked_softmax(-beta3_neg * u_c + g_c[:, :, 3])

        z1 = torch.einsum("bs,bsd->bd", w1, delta_h)
        z2 = torch.einsum("bs,bsd->bd", w2, delta_h)
        z3 = torch.einsum("bs,bsd->bd", w3_pos - w3_neg, delta_h)

        h_deg = torch.cat([h_ref, z1, z2, z3], dim=-1)  # [B, 4 * D = 384]
        if not return_weights:
            return h_deg, None
        return h_deg, {
            "u_c": u_c,
            "w1": w1,
            "w2": w2,
            "w3_pos": w3_pos,
            "w3_neg": w3_neg,
        }


class FastSlowIsoNet(nn.Module):
    """Unified Fast-Slow Isomorphic Encoder supporting FS1_Reg, FS2_PA, FS3_RA, FS4_Full on top of A0."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in FS_SPECS:
            raise ValueError(f"Unknown variant {variant!r}, expected one of {FS_VARIANTS}")
        spec = FS_SPECS[variant]
        self.variant = variant
        self.use_reg = bool(spec["use_reg"])
        self.use_pa = bool(spec["use_pa"])
        self.use_ra = bool(spec["use_ra"])
        self.use_aux = True

        # 1. Fast Scale: Point projection + 2-layer Mamba2 (with optional LayerScale + Branch Dropout)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = ControlledMamba2CycleBackbone(
            d_model=D_MODEL,
            use_layerscale_drop=self.use_reg,
            ls_init=0.5,
            branch_dropout=dropout,
        )

        # Optional Module 1: PA-PhaseAttn
        self.phase_attn: Optional[PAPhaseAttention] = (
            PAPhaseAttention(d_model=D_MODEL, d_key=32, gamma_init=5.0) if self.use_pa else None
        )

        # Per-cycle fusion (unchanged 260 -> 144 -> 96)
        self.cyc_fuse = nn.Sequential(
            nn.Linear(4 * D_MODEL + 4, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # Optional Module 2: RA-ExpEvo (unchanged 4 * 96 = 384 output)
        self.ra_expevo: Optional[RAExpEvoAggregator] = (
            RAExpEvoAggregator(d_cyc=D_CYC_OUT, hidden_dim=16) if self.use_ra else None
        )

        # Macro condition encoder (unchanged 17 -> 96 -> 96)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # Downstream fusion & SOH-anchored 36-knot B3 incremental decoder (100% unchanged!)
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

        # Train-only zero-shortcut pure-excitation physical overpotential aux head (100% unchanged!)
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

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        if self.phase_attn is not None:
            r_feats, r_flags, alpha = self.phase_attn(h_seq, step_id, z_raw, return_weights=return_attn)
        else:
            r_feats, r_flags = ElectroSSMLiteNet._readout_4_regions(h_seq, step_id, z_raw)
            alpha = None
        return h_seq, r_feats, r_flags, alpha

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
        return_interpret: bool = False,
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

        _, r_feats, r_flags, alpha_act = self.encode_cycles_packed(
            pt_act, dt_act, st_act, z_act, return_attn=return_interpret
        )
        cyc_lat = self.cyc_fuse(torch.cat([r_feats, r_flags], dim=-1))

        grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=pt_in_full.device)
        grid[act_b, act_c] = cyc_lat

        ra_weights: Optional[Dict[str, torch.Tensor]] = None
        if self.ra_expevo is not None:
            h_deg, ra_weights = self.ra_expevo(grid, causal_mask, s_len, return_weights=return_interpret)
        else:
            cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)
            cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
            c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot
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
            h_deg = torch.cat([c_ref, c_end, c_full_mean, c_half_diff], dim=-1)

        h_mac = self.macro_enc(x_macro[:, :D_MACRO_LITE])
        h_fin = self.agg_proj(torch.cat([h_deg, h_mac], dim=-1))
        knots = self.b3_head(h_fin)

        aux_out: Optional[Dict[str, torch.Tensor]] = None
        if eta_aux_bundle is not None:
            aux_out = self.compute_aux_overpotential_loss(
                pt_act=pt_act,
                dt_act=dt_act,
                st_act=st_act,
                z_act=z_act,
                raw_iq_act=eta_aux_bundle["iq_raw_full"][act_b, act_c, :L_trim, :],
                eta_raw_act=eta_aux_bundle["eta_raw_full"][act_b, act_c, :L_trim],
                u_valid_act=eta_aux_bundle["u_valid_full"][act_b] & (st_act < 3),
            )
        if return_interpret:
            info: Dict[str, Any] = {
                "act_b": act_b,
                "act_c": act_c,
                "L_trim": L_trim,
                "alpha_act": alpha_act,
                "ra_weights": ra_weights,
            }
            if aux_out is not None:
                info["aux_out"] = aux_out
            return knots, info  # type: ignore[return-value]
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

        h_aux, r_aux, _, _ = self.encode_cycles_packed(pt_zero_eta, dt_act, st_act, z_act)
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
        """All parameters shared between main SOH forward and aux overpotential forward (for 15% aux grad cap)."""
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        if self.phase_attn is not None:
            params.extend(self.phase_attn.parameters())
        return params


def build_fastslow_model(variant: str, seed: int, device: torch.device, dropout: float = 0.1) -> FastSlowIsoNet:
    """Copy exact A0 shared initial weights + deterministic init for new Fast-Slow modules."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 4000):
        model = FastSlowIsoNet(variant=variant, dropout=dropout)
    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd = {
        k: (ref_sd[k].clone() if (k in ref_sd and ref_sd[k].shape == v.shape) else v.clone())
        for k, v in tgt_sd.items()
    }
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


def build_fastslow_param_groups(model: FastSlowIsoNet, wd_main: float = 0.05, wd_b3: float = 0.10) -> List[Dict[str, Any]]:
    """Exact same AdamW WD grouping as A0: WD=0 for 0D/1D/norms/biases/Mamba specials/scales/rates; 0.10 b3; 0.05 main."""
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
            or any(tok in name for tok in ("norm", "Norm", ".A_log", ".D", ".dt_bias", "layer_scale", "gamma_raw", "beta"))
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
    "FS_SPECS",
    "FS_VARIANTS",
    "ControlledMamba2CycleBackbone",
    "ControlledMamba2Layer",
    "FastSlowIsoNet",
    "PAPhaseAttention",
    "RAExpEvoAggregator",
    "build_fastslow_model",
    "build_fastslow_param_groups",
    "count_train_and_infer_params",
]
