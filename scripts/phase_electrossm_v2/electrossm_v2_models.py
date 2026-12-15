#!/usr/bin/env python3
"""ElectroSSM v2 Models: Hybrid Multi-Scale Physical-Time + Native Mamba2 & Open-Loop Delta-V Aux Head.

Controlled Variants (Section 5 of ElectroSSM v2 Specification):
  - A0 : Historical ElectroSSM-Lite (reused from certified artifacts, 176,042 train / 170,788 infer)
  - B0 : Native 2-layer Mamba2, w/o aux (= Core Ablation III A1, reused & parity-verified, 170,788)
  - B1 : 4 fixed multi-scale phys heads (tau0=[10,45,180,900]s) + 4 native heads, w/o aux (170,260)
  - B2 : 4 adaptive multi-scale phys heads (tau0=[10,45,180,900]s) + 4 native heads, w/o aux (170,780)
  - B3 : Native 2-layer Mamba2 (same as B0) + open-loop short-term delta-V aux (170,917 train / 170,788 infer)
  - B4 : Pre-registered candidate = B2 backbone + open-loop short-term delta-V aux (170,909 train / 170,780 infer)
  - B5 : B4 with uniform geometric-mean initial tau0 = [92.4021]*4 (170,909 train / 170,780 infer)

Key Engineering Properties:
  1. Unused native-head parameters for the 4 physical heads (in_proj dt_raw rows 0..3, A_log[0:4],
     dt_bias[0:4] = 264 params/layer = 528 params total) are cleanly excluded from the module & optimizer
     so ZERO dead gradients or AdamW weight decay ever act on unused parameters.
  2. Exact shared weight initialization copied from ElectroSSM-Lite (build_variant_from_full_init) at each seed.
  3. Zero-initialized per-layer tau_proj (Linear(64,4), NOT shared across layers): at init (or when zeroed),
     B2 reproduces B1 bit-identically (max diff == 0.0).
  4. Auxiliary short-term voltage-change readout reads y_scan = C * H from the LAST Mamba2 layer BEFORE
     D*x feedthrough, z-gating, out_proj, and residual, via a single shared Linear(128, 1) head.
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
    ElectroSSMLiteNet,
    build_variant_from_full_init,
)
from scripts.phase_intramamba.intramamba_models import (
    D_CYC_OUT,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

TAU0_MULTISCALE: Tuple[float, ...] = (10.0, 45.0, 180.0, 900.0)
TAU0_GEOM_MEAN: float = (10.0 * 45.0 * 180.0 * 900.0) ** 0.25  # 92.40210865...
TAU0_UNIFORM: Tuple[float, ...] = (TAU0_GEOM_MEAN,) * 4

V2_ALL_VARIANTS: Tuple[str, ...] = ("B0", "B1", "B2", "B3", "B4", "B5")
V2_TRAIN_VARIANTS: Tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5")

V2_SPECS: Dict[str, Dict[str, Any]] = {
    "B0": {
        "display_name": "B0: Native Mamba2 w/o Aux (=Hist A1)",
        "layer_mode": "native",
        "tau0": None,
        "use_aux": False,
        "expected_total_params": 170788,
        "expected_eff_params": 170788,
        "expected_infer_params": 170788,
    },
    "B1": {
        "display_name": "B1: 4 Fixed Phys + 4 Native, w/o Aux",
        "layer_mode": "hybrid_fixed",
        "tau0": TAU0_MULTISCALE,
        "use_aux": False,
        "expected_total_params": 170260,
        "expected_eff_params": 170260,
        "expected_infer_params": 170260,
    },
    "B2": {
        "display_name": "B2: 4 Adaptive Phys + 4 Native, w/o Aux",
        "layer_mode": "hybrid_adaptive",
        "tau0": TAU0_MULTISCALE,
        "use_aux": False,
        "expected_total_params": 170780,
        "expected_eff_params": 170780,
        "expected_infer_params": 170780,
    },
    "B3": {
        "display_name": "B3: Native Mamba2 + Open-Loop dV Aux",
        "layer_mode": "native",
        "tau0": None,
        "use_aux": True,
        "expected_total_params": 170917,
        "expected_eff_params": 170917,
        "expected_infer_params": 170788,
    },
    "B4": {
        "display_name": "B4: 4 Adaptive Phys + 4 Native + dV Aux (Candidate)",
        "layer_mode": "hybrid_adaptive",
        "tau0": TAU0_MULTISCALE,
        "use_aux": True,
        "expected_total_params": 170909,
        "expected_eff_params": 170909,
        "expected_infer_params": 170780,
    },
    "B5": {
        "display_name": "B5: B4 w/ Uniform Geom-Mean tau0 (92.4s) + dV Aux",
        "layer_mode": "hybrid_adaptive",
        "tau0": TAU0_UNIFORM,
        "use_aux": True,
        "expected_total_params": 170909,
        "expected_eff_params": 170909,
        "expected_infer_params": 170780,
    },
}


def _causal_depthwise_conv1d_seg_aware(
    x_seq: torch.Tensor,          # [N, L, C] already masked by m
    weight: torch.Tensor,         # [C, 1, K]
    bias: Optional[torch.Tensor], # [C]
    seg_id: Optional[torch.Tensor],  # [N, L] int32 or None
) -> torch.Tensor:
    """Exact causal depthwise conv1d; isolates taps across segment boundaries if seg_id has breaks."""
    K = int(weight.shape[-1])
    if seg_id is None or not bool((seg_id[:, 1:] != seg_id[:, :-1]).any().item()):
        x_t = F.pad(x_seq.transpose(1, 2), (K - 1, 0))
        return F.conv1d(x_t, weight, bias=bias, padding=0, groups=x_seq.shape[-1]).transpose(1, 2)

    # Exact segment-isolated depthwise causal conv1d (K=4)
    N, L, C = x_seq.shape
    w = weight.squeeze(1)  # [C, K], w[:, K-1] is current step (lag 0), w[:, K-1-lag] is lag
    out = torch.zeros_like(x_seq)
    for lag in range(K):
        w_lag = w[:, K - 1 - lag].view(1, 1, C)
        if lag == 0:
            out = out + x_seq * w_lag
        else:
            same_seg = (seg_id[:, lag:] == seg_id[:, :-lag]).to(x_seq.dtype).unsqueeze(-1)
            out[:, lag:, :] = out[:, lag:, :] + (x_seq[:, :-lag, :] * same_seg) * w_lag
    if bias is not None:
        out = out + bias.view(1, 1, C)
    return out


class HybridPhysMamba2Layer(nn.Module):
    """Single Mamba2 layer supporting native (8 native heads) or hybrid (4 phys + 4 native heads)."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        layer_mode: str = "native",
        tau0: Optional[Tuple[float, ...]] = None,
    ) -> None:
        super().__init__()
        if Mamba2 is None or mamba_chunk_scan_combined is None:
            raise RuntimeError("mamba_ssm CUDA package is required for HybridPhysMamba2Layer")
        if layer_mode not in ("native", "hybrid_fixed", "hybrid_adaptive"):
            raise ValueError(f"Unknown layer_mode={layer_mode!r}")

        self.d_model = int(d_model)
        self.layer_mode = layer_mode
        self.is_hybrid = layer_mode in ("hybrid_fixed", "hybrid_adaptive")
        self.is_adaptive = layer_mode == "hybrid_adaptive"

        self.pre_norm = nn.LayerNorm(d_model)
        base_m2 = Mamba2(
            d_model=d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            headdim=16,
            ngroups=1,
            chunk_size=64,
        )
        assert base_m2.d_ssm == 128 and base_m2.nheads == 8 and base_m2.headdim == 16 and base_m2.ngroups == 1
        assert base_m2.d_state == 16 and base_m2.d_conv == 4 and base_m2.in_proj.bias is None

        self.d_ssm = int(base_m2.d_ssm)       # 128
        self.d_state = int(base_m2.d_state)   # 16
        self.nheads = int(base_m2.nheads)     # 8
        self.headdim = int(base_m2.headdim)   # 16
        self.ngroups = int(base_m2.ngroups)   # 1
        self.d_conv = int(base_m2.d_conv)     # 4
        self.chunk_size = int(base_m2.chunk_size)
        self.rmsnorm = bool(base_m2.rmsnorm)
        self.D_has_hdim = bool(base_m2.D_has_hdim)

        if not self.is_hybrid:
            # Keep exact Mamba2 submodule for 100% state-dict & bit parity with historical A1/B0
            self.mamba2: Optional[Mamba2] = base_m2
            self.in_proj_zxb = None
            self.in_proj_dt_nat = None
            self.A_log_nat = None
            self.dt_bias_nat = None
            self.conv1d = None
            self.act = None
            self.D = None
            self.norm = None
            self.out_proj = None
            self.tau_proj = None
        else:
            assert tau0 is not None and len(tau0) == 4
            self.mamba2 = None
            # Cleanly exclude unused 4 physical-head slices of dt_raw, A_log, dt_bias (264 params/layer)
            zxb_dim = self.d_ssm + (self.d_ssm + 2 * self.ngroups * self.d_state)  # 128 + 160 = 288
            self.in_proj_zxb = nn.Linear(d_model, zxb_dim, bias=False)
            self.in_proj_dt_nat = nn.Linear(d_model, 4, bias=False)
            with torch.no_grad():
                self.in_proj_zxb.weight.copy_(base_m2.in_proj.weight[:zxb_dim])
                self.in_proj_dt_nat.weight.copy_(base_m2.in_proj.weight[zxb_dim + 4 : zxb_dim + 8])

            self.A_log_nat = nn.Parameter(base_m2.A_log[4:8].detach().clone())
            self.A_log_nat._no_weight_decay = True  # type: ignore[attr-defined]
            self.dt_bias_nat = nn.Parameter(base_m2.dt_bias[4:8].detach().clone())
            self.dt_bias_nat._no_weight_decay = True  # type: ignore[attr-defined]

            self.conv1d = base_m2.conv1d
            self.act = base_m2.act
            self.D = base_m2.D
            self.D._no_weight_decay = True  # type: ignore[attr-defined]
            self.norm = base_m2.norm
            self.out_proj = base_m2.out_proj

            self.register_buffer("tau0", torch.tensor(tau0, dtype=torch.float32))
            if self.is_adaptive:
                self.tau_proj = nn.Linear(d_model, 4, bias=True)
                with torch.no_grad():
                    nn.init.zeros_(self.tau_proj.weight)
                    nn.init.zeros_(self.tau_proj.bias)
            else:
                self.tau_proj = None

    def copy_from_native_layer(self, ref_layer: nn.Module) -> None:
        """Copy exact shared initial weights from a reference PhysicsTimeZOHMamba2Layer (A0/A1)."""
        with torch.no_grad():
            self.pre_norm.load_state_dict(ref_layer.pre_norm.state_dict())
            ref_m2 = ref_layer.mamba2
            if not self.is_hybrid:
                assert self.mamba2 is not None
                self.mamba2.load_state_dict(ref_m2.state_dict())
            else:
                zxb_dim = self.d_ssm + (self.d_ssm + 2 * self.ngroups * self.d_state)
                self.in_proj_zxb.weight.copy_(ref_m2.in_proj.weight[:zxb_dim])
                self.in_proj_dt_nat.weight.copy_(ref_m2.in_proj.weight[zxb_dim + 4 : zxb_dim + 8])
                self.A_log_nat.copy_(ref_m2.A_log[4:8])
                self.dt_bias_nat.copy_(ref_m2.dt_bias[4:8])
                self.conv1d.load_state_dict(ref_m2.conv1d.state_dict())
                self.D.copy_(ref_m2.D)
                self.norm.load_state_dict(ref_m2.norm.state_dict())
                self.out_proj.load_state_dict(ref_m2.out_proj.state_dict())
                if self.tau_proj is not None:
                    nn.init.zeros_(self.tau_proj.weight)
                    nn.init.zeros_(self.tau_proj.bias)

    def forward(
        self,
        x: torch.Tensor,                       # [N, L, 64]
        valid_mask: torch.Tensor,              # [N, L] bool
        dt_sec: torch.Tensor,                  # [N, L] float32 (seconds)
        *,
        seg_id: Optional[torch.Tensor] = None, # [N, L] int32 (monotone segment index for discontinuity resets)
        return_scan_out: bool = False,
        force_zero_tau_offset: bool = False,
        return_tau_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        N, L, _ = x.shape
        m = valid_mask.to(x.dtype).unsqueeze(-1)  # [N, L, 1]
        u = self.pre_norm(x) * m
        tau_diag: Optional[Dict[str, torch.Tensor]] = None

        if not self.is_hybrid:
            m2 = self.mamba2
            assert m2 is not None
            zxbcdt = m2.in_proj(u) * m
            z, xBC, dt_raw = torch.split(
                zxbcdt,
                [self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
                dim=-1,
            )
            xBC_conv = _causal_depthwise_conv1d_seg_aware(xBC * m, m2.conv1d.weight, m2.conv1d.bias, seg_id)
            xBC_act = m2.act(xBC_conv) * m
            x_ssm, B_ssm, C_ssm = torch.split(
                xBC_act,
                [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
                dim=-1,
            )
            x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=self.headdim)
            B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=self.ngroups)
            C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=self.ngroups)
            A = -torch.exp(m2.A_log.float())
            dt_in = dt_raw * m

            y_scan = mamba_chunk_scan_combined(
                x_h,
                dt_in,
                A,
                B_g,
                C_g,
                chunk_size=self.chunk_size,
                D=None,
                z=None,
                dt_bias=m2.dt_bias,
                seq_idx=seg_id,
                dt_softplus=True,
            )
            y_scan = y_scan * m.unsqueeze(-1)

            D_param = m2.D
            norm_mod = m2.norm
            out_proj = m2.out_proj
        else:
            zxb = self.in_proj_zxb(u) * m
            z, xBC = torch.split(
                zxb,
                [self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state],
                dim=-1,
            )
            dt_raw_nat = self.in_proj_dt_nat(u) * m  # [N, L, 4]

            xBC_conv = _causal_depthwise_conv1d_seg_aware(xBC * m, self.conv1d.weight, self.conv1d.bias, seg_id)
            xBC_act = self.act(xBC_conv) * m
            x_ssm, B_ssm, C_ssm = torch.split(
                xBC_act,
                [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
                dim=-1,
            )
            x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=self.headdim)
            B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=self.ngroups)
            C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=self.ngroups)

            # Physical-time heads 0..3
            if self.is_adaptive and not force_zero_tau_offset:
                assert self.tau_proj is not None
                g_raw = self.tau_proj(u).float()  # [N, L, 4]
                tanh_g = torch.tanh(g_raw)
                tau = self.tau0.view(1, 1, 4) * torch.exp(math.log(2.0) * tanh_g)
            else:
                tanh_g = torch.zeros((N, L, 4), device=x.device, dtype=torch.float32)
                tau = self.tau0.view(1, 1, 4).expand(N, L, 4)

            # Enforce dt=0 at cycle start (pos 0) and at any segment-reset boundary
            dt_clean = dt_sec.float().clamp_min(0.0)
            if L > 0:
                is_start = torch.zeros((N, L), dtype=torch.bool, device=x.device)
                is_start[:, 0] = True
                if seg_id is not None and L > 1:
                    is_start[:, 1:] = seg_id[:, 1:] != seg_id[:, :-1]
                dt_clean = torch.where(is_start, 0.0, dt_clean)

            m_f = valid_mask.float().unsqueeze(-1)  # [N, L, 1]
            r = (dt_clean.unsqueeze(-1) / tau) * m_f  # [N, L, 4], strictly >= 0

            # Exact ZOH write scaling: scan_dt = r, scan_X = X * (-expm1(-r) / r), A_phys = -1
            phi = torch.where(
                r > 1e-5,
                -torch.expm1(-r) / r.clamp_min(1e-5),
                1.0 - 0.5 * r + (r * r) / 6.0,
            )
            x_phys = x_h[:, :, :4, :] * phi.unsqueeze(-1).to(x_h.dtype)

            # Native heads 4..7 (exact original softplus formula, dt_softplus=False in unified scan)
            x_nat = x_h[:, :, 4:, :]
            dt_nat = F.softplus(dt_raw_nat.float() + self.dt_bias_nat.float().view(1, 1, 4)) * m_f
            A_nat = -torch.exp(self.A_log_nat.float())

            x_scan = torch.cat([x_phys, x_nat], dim=2) * m.unsqueeze(-1)
            dt_scan = torch.cat([r, dt_nat], dim=2).to(x_h.dtype)
            A_all = torch.cat([-torch.ones(4, device=x.device, dtype=torch.float32), A_nat], dim=0)

            y_scan = mamba_chunk_scan_combined(
                x_scan,
                dt_scan,
                A_all,
                B_g,
                C_g,
                chunk_size=self.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                seq_idx=seg_id,
                dt_softplus=False,
            )
            y_scan = y_scan * m.unsqueeze(-1)

            if return_tau_diag:
                tau_diag = {
                    "tau": tau.detach(),
                    "tanh_g": tanh_g.detach(),
                    "r": r.detach(),
                    "retention": torch.exp(-r).detach(),
                }

            D_param = self.D
            norm_mod = self.norm
            out_proj = self.out_proj

        # Feedthrough D * x_h added ONCE to both head types outside scan (strictly masked on padding)
        if self.D_has_hdim:
            D_term = rearrange(D_param, "(h p) -> h p", p=self.headdim).view(1, 1, self.nheads, self.headdim) * x_h
        else:
            D_term = D_param.view(1, 1, self.nheads, 1) * x_h
        y_h = (y_scan + D_term) * m.unsqueeze(-1)

        y_flat = rearrange(y_h, "b l h p -> b l (h p)")
        z_masked = z * m
        if self.rmsnorm:
            y_normed = norm_mod(y_flat, z_masked)
        else:
            y_normed = y_flat * F.silu(z_masked)
        out = out_proj(y_normed) * m
        h_out = (x + out) * m

        scan_out_flat = rearrange(y_scan, "b l h p -> b l (h p)") if return_scan_out else None
        return h_out, scan_out_flat, tau_diag


class HybridMamba2CycleBackbone(nn.Module):
    """2-layer single-cycle Mamba2 backbone (native, hybrid_fixed, or hybrid_adaptive)."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        layer_mode: str = "native",
        tau0: Optional[Tuple[float, ...]] = None,
    ) -> None:
        super().__init__()
        self.layer_mode = layer_mode
        self.layers = nn.ModuleList([
            HybridPhysMamba2Layer(d_model=d_model, layer_mode=layer_mode, tau0=tau0),
            HybridPhysMamba2Layer(d_model=d_model, layer_mode=layer_mode, tau0=tau0),
        ])

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        dt_sec: torch.Tensor,
        *,
        seg_id: Optional[torch.Tensor] = None,
        return_last_scan_out: bool = False,
        force_zero_tau_offset: bool = False,
        return_tau_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        m = valid_mask.to(x.dtype).unsqueeze(-1)
        h = x * m
        last_scan: Optional[torch.Tensor] = None
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_tau_diag else None
        for li, layer in enumerate(self.layers):
            want_scan = return_last_scan_out and (li == len(self.layers) - 1)
            h, sc, dg = layer(
                h,
                valid_mask,
                dt_sec,
                seg_id=seg_id,
                return_scan_out=want_scan,
                force_zero_tau_offset=force_zero_tau_offset,
                return_tau_diag=return_tau_diag,
            )
            if want_scan:
                last_scan = sc
            if diags is not None and dg is not None:
                diags.append(dg)
        return h * m, last_scan, diags


class ElectroSSMv2Net(nn.Module):
    """ElectroSSM v2 Architecture (B0..B5) inheriting ElectroSSM-Lite's exact 14d/17d/4-region/B3 stack."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in V2_SPECS:
            raise ValueError(f"Unknown v2 variant {variant!r}, expected one of {V2_ALL_VARIANTS}")
        spec = V2_SPECS[variant]
        self.variant = variant
        self.layer_mode = str(spec["layer_mode"])
        self.use_aux = bool(spec["use_aux"])
        self.tau0 = spec["tau0"]

        # 1. Shared Point Projection + 2-Layer Single-Cycle Mamba2 Backbone
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = HybridMamba2CycleBackbone(
            d_model=D_MODEL,
            layer_mode=self.layer_mode,
            tau0=self.tau0,
        )

        # 2. Per-Cycle Fusion (4 * 64 + 4 flags = 260 -> 144 -> 96)
        self.cyc_fuse = nn.Sequential(
            nn.Linear(4 * D_MODEL + 4, 144),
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

        # 5. Train-only Single-Layer Linear Readout for Open-Loop Short-Term Delta-V Aux (Section 4.5)
        # Reads y_scan = C * H (dim = d_ssm = 128) at target timestamps BEFORE D*x and residual
        if self.use_aux:
            self.aux_dyn_head: Optional[nn.Linear] = nn.Linear(2 * D_MODEL, 1, bias=True)
            with torch.no_grad():
                nn.init.normal_(self.aux_dyn_head.weight, std=1e-2)
                self.aux_dyn_head.bias.zero_()
        else:
            self.aux_dyn_head = None

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
        *,
        seg_id: Optional[torch.Tensor] = None,
        return_last_scan_out: bool = False,
        force_zero_tau_offset: bool = False,
        return_tau_diag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq, last_scan, diags = self.cycle_backbone(
            h0,
            valid_mask,
            dt_sec,
            seg_id=seg_id,
            return_last_scan_out=return_last_scan_out,
            force_zero_tau_offset=force_zero_tau_offset,
            return_tau_diag=return_tau_diag,
        )
        r_feats, r_flags = ElectroSSMLiteNet._readout_4_regions(h_seq, step_id, z_raw)
        return h_seq, r_feats, r_flags, last_scan, diags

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
        seg_id_full: Optional[torch.Tensor] = None,
        force_zero_tau_offset: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        B, S_max, L, _ = pt_in_full.shape
        cyc_idx = torch.arange(1, S_max + 1, device=pt_in_full.device).unsqueeze(0)
        causal_mask = cyc_valid & (cyc_idx <= s_len.view(B, 1))

        act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
        assert int(act_b.numel()) > 0, "Empty valid cycles in batch!"

        pt_act = pt_in_full[act_b, act_c]
        dt_act = dt_sec_full[act_b, act_c]
        st_act = step_full[act_b, act_c]
        z_act = z_raw_full[act_b, act_c]
        seg_act = seg_id_full[act_b, act_c] if seg_id_full is not None else None

        max_nv = int((st_act < 3).sum(dim=1).max().item())
        L_trim = min(L, max(64, ((max_nv + 63) // 64) * 64))
        pt_act = pt_act[:, :L_trim, :]
        dt_act = dt_act[:, :L_trim]
        st_act = st_act[:, :L_trim]
        z_act = z_act[:, :L_trim]
        if seg_act is not None:
            seg_act = seg_act[:, :L_trim]

        _, r_feats, r_flags, _, _ = self.encode_cycles_packed(
            pt_act, dt_act, st_act, z_act,
            seg_id=seg_act,
            force_zero_tau_offset=force_zero_tau_offset,
        )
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
        return knots, None

    def forward_aux_dyn_dv(
        self,
        pt_win: torch.Tensor,      # [N_win, L_aux, 14] strictly causal [prefix | driving]
        dt_win: torch.Tensor,      # [N_win, L_aux] float32 real seconds
        st_win: torch.Tensor,      # [N_win, L_aux] uint8 (<3 valid)
        tgt_pos: torch.Tensor,     # [N_win, 3] long token indices for {30s, 120s, 600s}
        *,
        seg_win: Optional[torch.Tensor] = None,
        force_zero_tau_offset: bool = False,
    ) -> torch.Tensor:
        """Open-loop rollout across [prefix | driving], reading last-layer y_scan = C*H at tgt_pos."""
        assert self.use_aux and self.aux_dyn_head is not None
        valid_mask = st_win < 3
        m_f = valid_mask.to(pt_win.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_win * m_f))) * m_f
        _, last_scan, _ = self.cycle_backbone(
            h0,
            valid_mask,
            dt_win,
            seg_id=seg_win,
            return_last_scan_out=True,
            force_zero_tau_offset=force_zero_tau_offset,
        )
        assert last_scan is not None  # [N_win, L_aux, 128]
        # Gather y_scan = C * H at the 3 target positions
        idx_exp = tgt_pos.long().clamp(0, last_scan.shape[1] - 1).unsqueeze(-1).expand(-1, -1, last_scan.shape[-1])
        scan_at_tgt = last_scan.gather(1, idx_exp)  # [N_win, 3, 128]
        dv_hat = self.aux_dyn_head(scan_at_tgt).squeeze(-1)  # [N_win, 3] in Volts
        return dv_hat

    def compute_aux_dyn_loss(
        self,
        pt_win: torch.Tensor,      # [N_win, L_aux, 14]
        dt_win: torch.Tensor,      # [N_win, L_aux]
        st_win: torch.Tensor,      # [N_win, L_aux]
        tgt_pos: torch.Tensor,     # [N_win, 3]
        tgt_valid: torch.Tensor,   # [N_win, 3] bool
        tgt_dv: torch.Tensor,      # [N_win, 3] float32 (Volts)
    ) -> Dict[str, torch.Tensor]:
        """Huber((dv_hat - dv_true) / 0.1V, delta=1), mean over valid horizons first, then mean over valid windows."""
        dv_hat = self.forward_aux_dyn_dv(pt_win, dt_win, st_win, tgt_pos)
        m_h = tgt_valid.to(dv_hat.dtype)  # [N_win, 3]
        h_cnt = m_h.sum(dim=1)            # [N_win]
        win_ok = h_cnt > 0

        diff_scaled = (dv_hat - tgt_dv) / 0.1
        huber_elem = F.huber_loss(diff_scaled, torch.zeros_like(diff_scaled), delta=1.0, reduction="none")
        win_loss = (huber_elem * m_h).sum(dim=1) / h_cnt.clamp_min(1.0)
        if win_ok.any():
            loss_dyn = win_loss[win_ok].mean()
            sq_err = ((dv_hat - tgt_dv) ** 2)[tgt_valid]
            rmse_v = torch.sqrt(sq_err.mean()).detach()
        else:
            loss_dyn = 0.0 * dv_hat.sum()
            rmse_v = torch.zeros((), device=pt_win.device)

        return {
            "loss_dyn": loss_dyn,
            "dv_hat": dv_hat.detach(),
            "rmse_v": rmse_v,
            "n_valid_wins": win_ok.sum().detach(),
            "n_valid_tgts": tgt_valid.sum().detach(),
        }

    def shared_encoder_params(self) -> List[nn.Parameter]:
        """All shared encoder params (in_proj, in_norm, cycle_backbone including tau_proj!)."""
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params


def build_v2_model(variant: str, seed: int, device: torch.device, dropout: float = 0.1) -> ElectroSSMv2Net:
    """Initialize ElectroSSM-Lite (A0) at `seed`, copy ALL aligned shared weights, deterministically init new modules."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 2000):
        model = ElectroSSMv2Net(variant, dropout=dropout)

    with torch.no_grad():
        model.in_proj.load_state_dict(ref_a0.in_proj.state_dict())
        model.in_norm.load_state_dict(ref_a0.in_norm.state_dict())
        for li in range(2):
            model.cycle_backbone.layers[li].copy_from_native_layer(ref_a0.cycle_backbone.layers[li])
        model.cyc_fuse.load_state_dict(ref_a0.cyc_fuse.state_dict())
        model.macro_enc.load_state_dict(ref_a0.macro_enc.state_dict())
        model.agg_proj.load_state_dict(ref_a0.agg_proj.state_dict())
        model.b3_head.load_state_dict(ref_a0.b3_head.state_dict())

    return model.to(device)


def build_v2_param_groups(model: nn.Module, wd_main: float = 0.05, wd_b3: float = 0.10) -> List[Dict[str, Any]]:
    """Strict AdamW grouping matching ElectroSSM-Lite: WD=0 for Mamba specials/Norms/biases, WD=0.10 b3_head, WD=0.05 rest."""
    wd_zero, wd_m, wd_b = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_special = getattr(p, "_no_weight_decay", False) or any(
            tok in name for tok in ("norm", "Norm", "A_log", ".D", "dt_bias")
        )
        if name == "b3_head.weight":
            wd_b.append(p)
        elif p.ndim <= 1 or name.endswith(".bias") or is_special:
            wd_zero.append(p)
        else:
            wd_m.append(p)
    groups: List[Dict[str, Any]] = []
    if wd_zero:
        groups.append({"params": wd_zero, "weight_decay": 0.0})
    if wd_m:
        groups.append({"params": wd_m, "weight_decay": float(wd_main)})
    if wd_b:
        groups.append({"params": wd_b, "weight_decay": float(wd_b3)})
    return groups


def count_v2_params(model: ElectroSSMv2Net) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    eff = sum(p.numel() for p in model.parameters() if p.requires_grad)
    aux = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("aux_"))
    return {
        "total_params": int(total),
        "effective_trainable_params": int(eff),
        "infer_params": int(eff - aux),
        "aux_params": int(aux),
    }


__all__ = [
    "TAU0_GEOM_MEAN",
    "TAU0_MULTISCALE",
    "TAU0_UNIFORM",
    "V2_ALL_VARIANTS",
    "V2_SPECS",
    "V2_TRAIN_VARIANTS",
    "ElectroSSMv2Net",
    "HybridMamba2CycleBackbone",
    "HybridPhysMamba2Layer",
    "build_v2_model",
    "build_v2_param_groups",
    "count_v2_params",
]
