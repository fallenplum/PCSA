#!/usr/bin/env python3
"""Phase PHY-Mamba Stage 2: Unified 5-Arm Physics-Informed + Ordered Evolution Models.

Five Parameter-Controlled Arms sharing identical Q2-D base stream:
  - M0: Exact reproduction of Q2-D (Q2PhysQ3Net("Q2-D"), 147,574 params).
  - M1: M0 + shared 16-region cycle joint encoder + native Mamba2(32, d_state=16) + valid mean readout.
  - M2: M0 + piecewise positive R_eff head, masked Huber terminal-voltage supervision, detached 4-ch state agg.
  - M3: M1 + M2 physics head & supervision + bounded physical dt modulation before official fused CUDA Mamba2 kernel.
  - M4: Identical to M3 in physics supervision, joint 16-region input, fusion & mean readout, replacing Mamba2 with
        a param-matched (<= 1% diff) per-cycle MLP.

Strict Engineering Guarantees:
  - Official mamba_ssm==2.2.6.post3 fused kernel (mamba_split_conv1d_scan_combined) ONLY.
  - Only modifies tail nheads dims of in_proj output (dt_logits + 0.25*tanh(W_phys * phys)*valid_mask);
    NEVER alters A/B/C/D, dt_bias, Softplus, or CUDA kernels.
  - Strict zero init on W_phys (phys_dt.weight) and delta_fuse, keeping upstream weights non-zero.
  - Downstream physical features (M2/M3/M4) use detached R_hat standardized strictly with Train_578 stats.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from mamba_ssm import Mamba2
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined

from scripts.phase_q1.qemamba_models import (
    D_MODEL,
    K_KNOTS,
    N_REGIONS,
)
from scripts.phase_q2.q2_models import Q2PhysQ3Net

PHY_ARMS: Tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4")
D_PHYS_STREAM = 32
D_PHYS_CH = 4
D_PHYS_DT_IN = 11  # [chg_mean_4, dis_mean_4, chg_valid, dis_valid, log1p(gap_c)]
D_REG_PROJ = 4
D_JOINT_CYCLE = N_REGIONS * D_REG_PROJ  # 64
DELTA_HUBER_V = 0.1


class PhysResHead(nn.Module):
    """Piecewise bounded positive effective resistance head R_hat in [R_min, R_max] (V/C-rate)."""

    def __init__(self, r_min: float, r_max: float, r_med_init: float) -> None:
        super().__init__()
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.fc1 = nn.Linear(D_MODEL, 16)
        self.fc2 = nn.Linear(16, 1)
        p_init = min(max((float(r_med_init) - self.r_min) / max(self.r_max - self.r_min, 1e-6), 0.02), 0.98)
        bias_init = math.log(p_init / (1.0 - p_init))
        with torch.no_grad():
            self.fc2.bias.fill_(bias_init)

    def forward(self, z_abs: torch.Tensor) -> torch.Tensor:
        """z_abs: [B, S, 16, 64] -> R_hat: [B, S, 16] strictly in (R_min, R_max)."""
        raw = self.fc2(F.gelu(self.fc1(z_abs))).squeeze(-1)
        return self.r_min + (self.r_max - self.r_min) * torch.sigmoid(raw)


class PhysStateAggregator(nn.Module):
    """Aggregate detached 4-ch physical state across cycles & 16 regions -> [B, 32]."""

    def __init__(self, d_out: int = D_PHYS_STREAM, dropout: float = 0.1) -> None:
        super().__init__()
        # Per region: mean_4 (4) + last_4 (4) + valid_frac (1) = 9
        self.reg_proj = nn.Linear(2 * D_PHYS_CH + 1, 2)
        self.agg = nn.Linear(N_REGIONS * 2, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        phys_seq_4: torch.Tensor,   # [B, S, 16, 4] detached standardized
        phys_reg_mask: torch.Tensor,  # [B, S, 16] bool (already masked to <= s_len)
        s_denom: torch.Tensor,        # [B, 1]
    ) -> torch.Tensor:
        B, S, M, _ = phys_seq_4.shape
        rm_f = phys_reg_mask.to(phys_seq_4.dtype).unsqueeze(-1)
        cnt = phys_reg_mask.to(phys_seq_4.dtype).sum(dim=1).clamp_min(1.0).unsqueeze(-1)  # [B, 16, 1]
        has_p = phys_reg_mask.any(dim=1)  # [B, 16]
        mean_4 = torch.where(has_p.unsqueeze(-1), (phys_seq_4 * rm_f).sum(dim=1) / cnt, 0.0)

        cyc_idx = torch.arange(1, S + 1, device=phys_seq_4.device).view(1, S, 1)
        last_idx = torch.where(phys_reg_mask, cyc_idx, 0).argmax(dim=1)
        last_raw = phys_seq_4.gather(1, last_idx.view(B, 1, M, 1).expand(B, 1, M, D_PHYS_CH)).squeeze(1)
        last_4 = torch.where(has_p.unsqueeze(-1), last_raw, 0.0)

        vfrac = (phys_reg_mask.to(phys_seq_4.dtype).sum(dim=1) / s_denom).unsqueeze(-1)  # [B, 16, 1]
        reg_in = torch.cat([mean_4, last_4, vfrac], dim=-1)  # [B, 16, 9]
        reg_lat = F.gelu(self.reg_proj(reg_in)).reshape(B, M * 2)  # [B, 32]
        return self.drop(F.gelu(self.norm(self.agg(reg_lat))))


class PhysModMamba2(nn.Module):
    """Official mamba_ssm==2.2.6.post3 Mamba2 fused path with optional pre-scan bounded dt modulation."""

    def __init__(self, d_model: int = D_PHYS_STREAM, has_phys_dt: bool = True) -> None:
        super().__init__()
        self.mamba2 = Mamba2(d_model=d_model, d_state=16, d_conv=4, expand=2, headdim=32)
        assert self.mamba2.use_mem_eff_path, "Official Mamba2 fused mem_eff_path must be active!"
        assert self.mamba2.ngroups == 1 and self.mamba2.headdim == 32
        self.has_phys_dt = bool(has_phys_dt)
        if self.has_phys_dt:
            self.phys_dt = nn.Linear(D_PHYS_DT_IN, self.mamba2.nheads, bias=False)
            with torch.no_grad():
                self.phys_dt.weight.zero_()
        else:
            self.phys_dt = None

    def forward(
        self,
        u: torch.Tensor,                        # [N_act, L_pack, 32]
        phys_dt_in: Optional[torch.Tensor],     # [N_act, L_pack, 11]
        valid_mask: torch.Tensor,               # [N_act, L_pack] bool
        *,
        enable_phys_dt: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dt_delta: Optional[torch.Tensor] = None
        if (not self.has_phys_dt) or (not enable_phys_dt) or (phys_dt_in is None):
            # Exact native Mamba2.forward call
            return self.mamba2(u), None

        zxbcdt = self.mamba2.in_proj(u)
        nh = self.mamba2.nheads
        dt_delta = 0.25 * torch.tanh(self.phys_dt(phys_dt_in)) * valid_mask.unsqueeze(-1).to(zxbcdt.dtype)
        # Non-inplace update of tail nheads dims before official mamba_split_conv1d_scan_combined
        zxbcdt_mod = torch.cat([zxbcdt[..., :-nh], zxbcdt[..., -nh:] + dt_delta], dim=-1)

        A = -torch.exp(self.mamba2.A_log.float())
        dt_limit_kwargs = (
            {} if self.mamba2.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.mamba2.dt_limit)
        )
        out = mamba_split_conv1d_scan_combined(
            zxbcdt_mod,
            rearrange(self.mamba2.conv1d.weight, "d 1 w -> d w"),
            self.mamba2.conv1d.bias,
            self.mamba2.dt_bias,
            A,
            D=rearrange(self.mamba2.D, "(h p) -> h p", p=self.mamba2.headdim)
            if self.mamba2.D_has_hdim
            else self.mamba2.D,
            chunk_size=self.mamba2.chunk_size,
            seq_idx=None,
            activation=self.mamba2.activation,
            rmsnorm_weight=self.mamba2.norm.weight if self.mamba2.rmsnorm else None,
            rmsnorm_eps=self.mamba2.norm.eps if self.mamba2.rmsnorm else 1e-6,
            outproj_weight=self.mamba2.out_proj.weight,
            outproj_bias=self.mamba2.out_proj.bias,
            headdim=None if self.mamba2.D_has_hdim else self.mamba2.headdim,
            ngroups=self.mamba2.ngroups,
            norm_before_gate=self.mamba2.norm_before_gate,
            **dt_limit_kwargs,
        )
        if self.mamba2.process_group is not None:
            raise RuntimeError("Distributed process_group is not expected in single-GPU run.")
        return out, dt_delta


class ParamMatchedCycleMLP(nn.Module):
    """M4 ablation: param-matched unordered per-cycle MLP replacing Mamba2 (same joint input & mean readout)."""

    def __init__(self, d_model: int = D_PHYS_STREAM, hidden_dim: int = 120, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(
        self,
        u: torch.Tensor,
        phys_dt_in: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        enable_phys_dt: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        return self.mlp(u), None


class PhyMambaNet(nn.Module):
    """Unified Phase PHY-Mamba architecture across M0..M4 sharing identical Q2-D base stream."""

    def __init__(
        self,
        arm: str,
        *,
        r_min: float,
        r_max: float,
        r_med_init: float,
        phys_med_br: torch.Tensor,    # [2, 4]
        phys_scale_br: torch.Tensor,  # [2, 4]
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if arm not in PHY_ARMS:
            raise ValueError(f"Unknown arm {arm!r}, expected one of {PHY_ARMS}")
        self.arm = arm
        self.use_joint_seq = arm in ("M1", "M3", "M4")
        self.use_phys = arm in ("M2", "M3", "M4")
        self.use_mamba = arm in ("M1", "M3")
        self.use_phys_dt = (arm == "M3")

        # 1. Exact Q2-D shared base stream (constructed FIRST for identical seed parity on M0)
        self.base = Q2PhysQ3Net("Q2-D", d_model=D_MODEL, dropout=dropout)

        # Register frozen Train_578-only physical standardizer buffers as per-region [16, 4]
        med_16 = torch.cat([phys_med_br[0:1].expand(8, 4), phys_med_br[1:2].expand(8, 4)], dim=0)
        sc_16 = torch.cat([phys_scale_br[0:1].expand(8, 4), phys_scale_br[1:2].expand(8, 4)], dim=0)
        self.register_buffer("phys_med_16", med_16.float())
        self.register_buffer("phys_scale_16", sc_16.float())

        # 2. Physical effective resistance branch (M2, M3, M4)
        if self.use_phys:
            self.phys_head = PhysResHead(r_min=r_min, r_max=r_max, r_med_init=r_med_init)
            self.phys_agg = PhysStateAggregator(d_out=D_PHYS_STREAM, dropout=dropout)

        # 3. Joint 16-region cycle sequence encoder (M1, M3, M4)
        if self.use_joint_seq:
            d_reg_in = 68 + (5 if self.use_phys else 0)  # seq_z(64), dp(1), G(1), wm(1), cm(1) [+ phys4(4), rm(1)]
            self.joint_reg_proj = nn.Linear(d_reg_in, D_REG_PROJ)
            self.joint_cyc_proj = nn.Linear(D_JOINT_CYCLE + 2, D_PHYS_STREAM)
            self.joint_cyc_norm = nn.LayerNorm(D_PHYS_STREAM)
            self.seq_norm = nn.LayerNorm(D_PHYS_STREAM)
            self.seq_drop = nn.Dropout(dropout)
            if self.use_mamba:
                self.temporal_block = PhysModMamba2(d_model=D_PHYS_STREAM, has_phys_dt=self.use_phys_dt)
            else:
                self.temporal_block = ParamMatchedCycleMLP(d_model=D_PHYS_STREAM, hidden_dim=120, dropout=dropout)

        # 4. Zero-initialized residual fusion into shared hidden representation h_final (NO independent residual head)
        if self.arm in ("M1", "M2"):
            self.delta_fuse = nn.Linear(D_PHYS_STREAM, D_MODEL)
            with torch.no_grad():
                self.delta_fuse.weight.zero_()
                self.delta_fuse.bias.zero_()
        elif self.arm in ("M3", "M4"):
            self.delta_fuse = nn.Linear(2 * D_PHYS_STREAM, D_MODEL)
            with torch.no_grad():
                self.delta_fuse.weight.zero_()
                self.delta_fuse.bias.zero_()

    def _run_base_stream(
        self,
        wave_s: torch.Tensor,
        wave_mask_s: torch.Tensor,
        cap_mask_s: torch.Tensor,
        seg_cov_s: torch.Tensor,
        p_s: torch.Tensor,
        dp_s: torch.Tensor,
        g_rel_s: torch.Tensor,
        p_ref: torch.Tensor,
        p_ref_valid: torch.Tensor,
        x_macro: torch.Tensor,
        s_len: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Execute Q2PhysQ3Net('Q2-D') verbatim up to h_final while exposing z_abs & causal intermediates."""
        b = self.base
        B, S, M, _, _ = wave_s.shape
        assert M == N_REGIONS and S >= 1
        if s_len is not None:
            cyc_pos = torch.arange(1, S + 1, device=wave_s.device).view(1, S, 1)
            causal_win = cyc_pos <= s_len.view(B, 1, 1)
            wave_mask_s = wave_mask_s & causal_win
            cap_mask_s = cap_mask_s & causal_win
            s_denom = s_len.to(wave_s.dtype).clamp_min(1.0).view(B, 1)
        else:
            causal_win = torch.ones((B, S, 1), dtype=torch.bool, device=wave_s.device)
            s_denom = torch.full((B, 1), float(S), dtype=wave_s.dtype, device=wave_s.device)

        z_abs = b.local_cnn(wave_s, wave_mask_s)  # [B, S, 16, 64]

        n_ref_cyc = min(3, S)
        wm_ref = wave_mask_s[:, :n_ref_cyc, :]
        z_ref_valid = wm_ref.any(dim=1)
        ref_cnt = wm_ref.to(z_abs.dtype).sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        z_ref_raw = (z_abs[:, :n_ref_cyc] * wm_ref.to(z_abs.dtype).unsqueeze(-1)).sum(dim=1) / ref_cnt
        z_ref = torch.where(z_ref_valid.unsqueeze(-1), z_ref_raw, 0.0)

        cyc_idx = torch.arange(1, S + 1, device=wave_s.device).view(1, S, 1)
        last_w_idx = torch.where(wave_mask_s, cyc_idx, 0).argmax(dim=1)
        has_w = wave_mask_s.any(dim=1)
        z_last_raw = z_abs.gather(1, last_w_idx.view(B, 1, M, 1).expand(B, 1, M, D_MODEL)).squeeze(1)
        z_last = torch.where(has_w.unsqueeze(-1), z_last_raw, 0.0)

        p_ref_clean = torch.where(p_ref_valid, p_ref, 0.0)
        dp_clean = torch.where(p_ref_valid.unsqueeze(1) & cap_mask_s, dp_s, 0.0)
        g_rel_clean = torch.where(p_ref_valid.unsqueeze(1) & cap_mask_s, g_rel_s, 0.0)
        seg_cov_clean = torch.where(wave_mask_s, seg_cov_s, 0.0)

        last_c_idx = torch.where(cap_mask_s, cyc_idx, 0).argmax(dim=1)
        has_c = cap_mask_s.any(dim=1)
        p_last = torch.where(has_c, p_s.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        dp_last = torch.where(has_c & p_ref_valid, dp_clean.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        g_rel_last = torch.where(has_c & p_ref_valid, g_rel_clean.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)

        cap_valid_frac = cap_mask_s.to(z_abs.dtype).sum(dim=1) / s_denom
        wave_valid_frac = wave_mask_s.to(z_abs.dtype).sum(dim=1) / s_denom
        seg_cov_mean = torch.where(
            has_w,
            seg_cov_clean.sum(dim=1) / wave_mask_s.to(z_abs.dtype).sum(dim=1).clamp_min(1.0),
            0.0,
        )

        dz_valid = wave_mask_s & z_ref_valid.unsqueeze(1)
        seq_z = torch.where(dz_valid.unsqueeze(-1), z_abs - z_ref.unsqueeze(1), 0.0)
        p_ref_valid_step = p_ref_valid.to(z_abs.dtype).unsqueeze(1).expand(B, S, M)

        step_core = torch.cat(
            [
                seq_z,
                dp_clean.unsqueeze(-1),
                g_rel_clean.unsqueeze(-1),
                wave_mask_s.to(z_abs.dtype).unsqueeze(-1),
                seg_cov_clean.unsqueeze(-1),
                p_ref_valid_step.unsqueeze(-1),
            ],
            dim=-1,
        )

        packed_in, n_valid_act, act_bm, n_valid_all = b._compact_pack_cycles_q2(step_core, cap_mask_s)
        h_evo_flat = torch.zeros((B * M, D_MODEL), dtype=z_abs.dtype, device=z_abs.device)
        if act_bm.numel() > 0:
            h_seq = b.step_norm(b.step_proj(packed_in))
            h_act = b.unordered_pool(h_seq, n_valid_act)
            h_evo_flat[act_bm] = h_act
        h_evo = h_evo_flat.view(B, M, D_MODEL)

        scalars_9 = torch.stack(
            [
                p_ref_clean,
                p_last,
                dp_last,
                g_rel_last,
                cap_valid_frac,
                wave_valid_frac,
                seg_cov_mean,
                p_ref_valid.to(z_abs.dtype),
                z_ref_valid.to(z_abs.dtype),
            ],
            dim=-1,
        )

        mod_emb = b.e_mod.unsqueeze(1).expand(2, 8, D_MODEL).reshape(N_REGIONS, D_MODEL)
        bin_emb = b.e_bin.unsqueeze(0).expand(2, 8, D_MODEL).reshape(N_REGIONS, D_MODEL)
        tok_raw = b.tok_norm(b.tok_proj(torch.cat([h_evo, z_ref, z_last, scalars_9], dim=-1)))
        tokens = tok_raw + (mod_emb + bin_emb).unsqueeze(0)

        tok_valid = n_valid_all.view(B, M) > 0
        tokens = torch.where(tok_valid.unsqueeze(-1), tokens, 0.0)

        h_macro = b.macro_enc(x_macro)
        q_cond = b.query_proj(h_macro).unsqueeze(1)
        h_reg, _ = b.cross_region(tokens, tok_valid, q_cond)
        h_base = b.final_norm(b.final_drop(F.gelu(b.final_proj(torch.cat([h_reg, h_macro], dim=-1)))))

        return {
            "h_base": h_base,
            "z_abs": z_abs,
            "seq_z": seq_z,
            "dp_clean": dp_clean,
            "g_rel_clean": g_rel_clean,
            "wave_mask_s": wave_mask_s,
            "cap_mask_s": cap_mask_s,
            "causal_win": causal_win,
            "s_denom": s_denom,
        }

    def _compute_physics_head_and_seq(
        self,
        z_abs: torch.Tensor,            # [B, S, 16, 64]
        causal_win: torch.Tensor,       # [B, S, 1] bool
        v_obs_s: torch.Tensor,          # [B, S, 16, 16] V
        i_c_s: torch.Tensor,            # [B, S, 16, 16] C-rate
        u_init_s: torch.Tensor,         # [B, S, 16, 16] V
        phys_pt_mask_s: torch.Tensor,   # [B, S, 16, 16] bool
        phys_reg_mask_s: torch.Tensor,  # [B, S, 16] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute R_hat (grad -> local_cnn), voltage Huber loss, and detached standardized 4-ch sequence."""
        R_hat = self.phys_head(z_abs)  # [B, S, 16]
        pt_m = phys_pt_mask_s & causal_win.unsqueeze(-1)
        rm_m = phys_reg_mask_s & causal_win
        v_hat = u_init_s + R_hat.unsqueeze(-1) * i_c_s  # V_hat = U_init + R_eff * i

        # Cell/prefix-equal masked Huber((V_hat - V) / 0.1V)
        err = (v_hat - v_obs_s) / DELTA_HUBER_V
        huber = F.huber_loss(err, torch.zeros_like(err), reduction="none", delta=1.0)
        num = (huber * pt_m.to(err.dtype)).sum(dim=(1, 2, 3))
        den = pt_m.to(err.dtype).sum(dim=(1, 2, 3))
        has_pt = den > 0
        l_phys = torch.where(has_pt, num / den.clamp_min(1.0), 0.0).sum() / has_pt.to(err.dtype).sum().clamp_min(1.0)

        # Detached 4-ch physical features strictly isolated from backprop
        with torch.no_grad():
            R_det = R_hat.detach()
            R_zero = torch.where(rm_m, R_det, 0.0)
            n_ref = min(3, R_zero.shape[1])
            rm_ref = rm_m[:, :n_ref, :]
            r_ref_valid = rm_ref.any(dim=1)  # [B, 16]
            ref_cnt = rm_ref.to(R_det.dtype).sum(dim=1).clamp_min(1.0)
            r_ref = torch.where(r_ref_valid, R_zero[:, :n_ref].sum(dim=1) / ref_cnt, 0.0)
            dR = torch.where(rm_m & r_ref_valid.unsqueeze(1), R_zero - r_ref.unsqueeze(1), 0.0)

            pt_f = pt_m.to(R_det.dtype)
            pt_cnt = pt_f.sum(dim=-1).clamp_min(1.0)
            mean_i = (i_c_s * pt_f).sum(dim=-1) / pt_cnt
            pol_v = R_zero * mean_i
            v_res_mean = ((v_obs_s - (u_init_s + R_det.unsqueeze(-1) * i_c_s)) * pt_f).sum(dim=-1) / pt_cnt

            raw_4 = torch.stack([R_zero, dR, pol_v, v_res_mean], dim=-1)  # [B, S, 16, 4]
            std_4 = 5.0 * torch.tanh(
                (raw_4 - self.phys_med_16.view(1, 1, N_REGIONS, D_PHYS_CH))
                / (5.0 * self.phys_scale_16.view(1, 1, N_REGIONS, D_PHYS_CH))
            )
            std_4 = torch.where(rm_m.unsqueeze(-1), std_4, 0.0)
            # Ensure missing initial reference cycles 1..3 keep dR strictly at 0.0
            dr_clean = torch.where(rm_m & r_ref_valid.unsqueeze(1), std_4[..., 1], 0.0)
            phys_seq_4 = torch.stack([std_4[..., 0], dr_clean, std_4[..., 2], std_4[..., 3]], dim=-1)

        return R_hat, l_phys, phys_seq_4, rm_m, pt_m

    @staticmethod
    def _compact_pack_joint_cycles(
        cyc_feat: torch.Tensor,          # [B, S, 64]
        cyc_valid: torch.Tensor,         # [B, S] bool
        cyc_phys_10: Optional[torch.Tensor],  # [B, S, 10]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, Fdim = cyc_feat.shape
        n_valid_all = cyc_valid.sum(dim=1)
        act_b = torch.nonzero(n_valid_all > 0, as_tuple=False).squeeze(-1)
        if act_b.numel() == 0:
            empty_j = torch.zeros((0, 1, Fdim + 2), dtype=cyc_feat.dtype, device=cyc_feat.device)
            empty_p = (
                torch.zeros((0, 1, D_PHYS_DT_IN), dtype=cyc_feat.dtype, device=cyc_feat.device)
                if cyc_phys_10 is not None
                else None
            )
            return (
                empty_j,
                empty_p,
                torch.zeros((0,), dtype=torch.long, device=cyc_feat.device),
                act_b,
                n_valid_all,
            )

        n_val_act = n_valid_all[act_b]
        L_pack = int(n_val_act.max().item())
        vm_act = cyc_valid[act_b]
        cf_act = cyc_feat[act_b]
        N_act = act_b.shape[0]

        pos_in_pack = torch.cumsum(vm_act.long(), dim=1) - 1
        row_id, cyc_id = torch.nonzero(vm_act, as_tuple=True)
        dst_col = pos_in_pack[row_id, cyc_id]

        packed_core = torch.zeros((N_act, L_pack, Fdim), dtype=cyc_feat.dtype, device=cyc_feat.device)
        packed_c = torch.zeros((N_act, L_pack), dtype=cyc_feat.dtype, device=cyc_feat.device)
        packed_core[row_id, dst_col] = cf_act[row_id, cyc_id]
        packed_c[row_id, dst_col] = cyc_id.to(cyc_feat.dtype) + 1.0

        t_grid = torch.arange(L_pack, device=cyc_feat.device).unsqueeze(0)
        valid_pack = t_grid < n_val_act.unsqueeze(1)
        gap_feat = torch.zeros((N_act, L_pack), dtype=cyc_feat.dtype, device=cyc_feat.device)
        if L_pack > 1:
            dc = (packed_c[:, 1:] - packed_c[:, :-1]).clamp_min(0.0)
            gap_feat[:, 1:] = torch.where(valid_pack[:, 1:], torch.log1p(dc), 0.0)
        pos_feat = torch.where(valid_pack, torch.log1p(packed_c) / math.log1p(100.0), 0.0)

        packed_joint = torch.cat([packed_core, gap_feat.unsqueeze(-1), pos_feat.unsqueeze(-1)], dim=-1)  # [N_act, L_pack, 66]

        packed_phys: Optional[torch.Tensor] = None
        if cyc_phys_10 is not None:
            cp_act = cyc_phys_10[act_b]
            p_core = torch.zeros((N_act, L_pack, 10), dtype=cyc_feat.dtype, device=cyc_feat.device)
            p_core[row_id, dst_col] = cp_act[row_id, cyc_id]
            packed_phys = torch.cat([p_core, gap_feat.unsqueeze(-1)], dim=-1)  # [N_act, L_pack, 11]

        return packed_joint, packed_phys, n_val_act, act_b, n_valid_all

    def forward(
        self,
        wave_s: torch.Tensor,
        wave_mask_s: torch.Tensor,
        cap_mask_s: torch.Tensor,
        seg_cov_s: torch.Tensor,
        p_s: torch.Tensor,
        dp_s: torch.Tensor,
        g_rel_s: torch.Tensor,
        p_ref: torch.Tensor,
        p_ref_valid: torch.Tensor,
        x_macro: torch.Tensor,
        *,
        v_obs_s: Optional[torch.Tensor] = None,
        i_c_s: Optional[torch.Tensor] = None,
        u_init_s: Optional[torch.Tensor] = None,
        phys_pt_mask_s: Optional[torch.Tensor] = None,
        phys_reg_mask_s: Optional[torch.Tensor] = None,
        s_len: Optional[torch.Tensor] = None,
        disable_phys_dt: bool = False,
        perm_mid_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        # Fast path for M0 exact parity
        base_out = self._run_base_stream(
            wave_s, wave_mask_s, cap_mask_s, seg_cov_s, p_s, dp_s, g_rel_s, p_ref, p_ref_valid, x_macro, s_len
        )
        h_base = base_out["h_base"]
        if self.arm == "M0":
            knots = self.base.b3_head(h_base)
            return {"knots": knots, "l_phys": None, "R_hat": None, "dt_delta": None, "v_hat": None}

        B = wave_s.shape[0]
        l_phys: Optional[torch.Tensor] = None
        R_hat: Optional[torch.Tensor] = None
        phys_seq_4: Optional[torch.Tensor] = None
        rm_m: Optional[torch.Tensor] = None
        pt_m: Optional[torch.Tensor] = None
        h_phys_agg: Optional[torch.Tensor] = None

        if self.use_phys:
            assert v_obs_s is not None and i_c_s is not None and u_init_s is not None
            assert phys_pt_mask_s is not None and phys_reg_mask_s is not None
            R_hat, l_phys, phys_seq_4, rm_m, pt_m = self._compute_physics_head_and_seq(
                base_out["z_abs"],
                base_out["causal_win"],
                v_obs_s,
                i_c_s,
                u_init_s,
                phys_pt_mask_s,
                phys_reg_mask_s,
            )
            h_phys_agg = self.phys_agg(phys_seq_4, rm_m, base_out["s_denom"])

        dt_delta_act: Optional[torch.Tensor] = None
        valid_pack_act: Optional[torch.Tensor] = None
        h_seq_mean: Optional[torch.Tensor] = None

        if self.use_joint_seq:
            wm_c = base_out["wave_mask_s"]
            cm_c = base_out["cap_mask_s"]
            reg_parts = [
                base_out["seq_z"],
                base_out["dp_clean"].unsqueeze(-1),
                base_out["g_rel_clean"].unsqueeze(-1),
                wm_c.to(h_base.dtype).unsqueeze(-1),
                cm_c.to(h_base.dtype).unsqueeze(-1),
            ]
            cyc_phys_10: Optional[torch.Tensor] = None
            if self.use_phys:
                assert phys_seq_4 is not None and rm_m is not None
                reg_parts.extend([phys_seq_4, rm_m.to(h_base.dtype).unsqueeze(-1)])
                # Cycle-level detached charge(0..7)/discharge(8..15) physical means for M3 dt modulator
                rm_chg = rm_m[:, :, :8].to(h_base.dtype)
                rm_dis = rm_m[:, :, 8:].to(h_base.dtype)
                chg_v = rm_m[:, :, :8].any(dim=-1).to(h_base.dtype)
                dis_v = rm_m[:, :, 8:].any(dim=-1).to(h_base.dtype)
                chg_m4 = (phys_seq_4[:, :, :8, :] * rm_chg.unsqueeze(-1)).sum(dim=2) / rm_chg.sum(dim=2, keepdim=True).clamp_min(1.0)
                dis_m4 = (phys_seq_4[:, :, 8:, :] * rm_dis.unsqueeze(-1)).sum(dim=2) / rm_dis.sum(dim=2, keepdim=True).clamp_min(1.0)
                chg_m4 = chg_m4 * chg_v.unsqueeze(-1)
                dis_m4 = dis_m4 * dis_v.unsqueeze(-1)
                cyc_phys_10 = torch.cat([chg_m4, dis_m4, chg_v.unsqueeze(-1), dis_v.unsqueeze(-1)], dim=-1)  # [B, S, 10]

            reg_in = torch.cat(reg_parts, dim=-1)  # [B, S, 16, d_reg_in]
            # Mask inactive capacity regions cleanly before projection
            reg_lat = torch.where(cm_c.unsqueeze(-1), self.joint_reg_proj(reg_in), 0.0)
            cyc_feat = reg_lat.reshape(B, wave_s.shape[1], D_JOINT_CYCLE)  # [B, S, 64]
            cyc_valid = cm_c.any(dim=-1)  # [B, S]

            packed_j, packed_p, n_val_act, act_b, _ = self._compact_pack_joint_cycles(cyc_feat, cyc_valid, cyc_phys_10)

            # Optional frozen middle-cycle joint permutation diagnostic (keeps first & last valid cycles fixed)
            if perm_mid_seed is not None and act_b.numel() > 0:
                gen = torch.Generator(device="cpu").manual_seed(int(perm_mid_seed))
                packed_j = packed_j.clone()
                if packed_p is not None:
                    packed_p = packed_p.clone()
                for ri in range(act_b.shape[0]):
                    nv = int(n_val_act[ri].item())
                    if nv >= 4:
                        p_idx = torch.randperm(nv - 2, generator=gen, device="cpu").to(packed_j.device) + 1
                        packed_j[ri, 1 : nv - 1] = packed_j[ri, p_idx]
                        if packed_p is not None:
                            packed_p[ri, 1 : nv - 1] = packed_p[ri, p_idx]

            h_seq_flat = torch.zeros((B, D_PHYS_STREAM), dtype=h_base.dtype, device=h_base.device)
            if act_b.numel() > 0:
                u_seq = self.joint_cyc_norm(self.joint_cyc_proj(packed_j))
                L_pack = u_seq.shape[1]
                valid_pack = torch.arange(L_pack, device=u_seq.device).unsqueeze(0) < n_val_act.unsqueeze(1)
                valid_pack_act = valid_pack
                t_out, dt_delta_act = self.temporal_block(
                    self.seq_norm(u_seq),
                    packed_p,
                    valid_pack,
                    enable_phys_dt=(self.use_phys_dt and not disable_phys_dt),
                )
                u_upd = u_seq + self.seq_drop(t_out)
                u_upd = torch.where(valid_pack.unsqueeze(-1), u_upd, 0.0)
                h_mean = u_upd.sum(dim=1) / n_val_act.to(u_upd.dtype).clamp_min(1.0).unsqueeze(-1)
                h_seq_flat[act_b] = h_mean
            h_seq_mean = h_seq_flat

        if self.arm == "M1":
            h_final = h_base + self.delta_fuse(h_seq_mean)
        elif self.arm == "M2":
            h_final = h_base + self.delta_fuse(h_phys_agg)
        else:
            # M3 / M4
            h_final = h_base + self.delta_fuse(torch.cat([h_seq_mean, h_phys_agg], dim=-1))

        knots = self.base.b3_head(h_final)
        return {
            "knots": knots,
            "l_phys": l_phys,
            "R_hat": R_hat,
            "rm_m": rm_m,
            "pt_m": pt_m,
            "dt_delta": dt_delta_act,
            "valid_pack": valid_pack_act,
        }


def make_phy_mamba_model(
    arm: str,
    *,
    r_min: float,
    r_max: float,
    r_med_init: float,
    phys_med_br: torch.Tensor,
    phys_scale_br: torch.Tensor,
    dropout: float = 0.1,
) -> PhyMambaNet:
    return PhyMambaNet(
        arm=arm,
        r_min=r_min,
        r_max=r_max,
        r_med_init=r_med_init,
        phys_med_br=phys_med_br,
        phys_scale_br=phys_scale_br,
        dropout=dropout,
    )


def build_phy_mamba_param_groups(
    model: PhyMambaNet,
    *,
    wd_main: float = 0.05,
    wd_b3: float = 0.1,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Exact AdamW parameter grouping matching Q2 + Lock-in Patch #4 (phys_dt WD=0.0, b3_head.weight WD=0.1)."""
    zero_params: List[nn.Parameter] = []
    b3_params: List[nn.Parameter] = []
    main_params: List[nn.Parameter] = []
    zero_names: List[str] = []
    b3_names: List[str] = []
    main_names: List[str] = []

    norm_param_ids = set()
    for mod in model.modules():
        if isinstance(mod, (nn.LayerNorm, nn.RMSNorm)) or "rmsnorm" in type(mod).__name__.lower():
            for p in mod.parameters(recurse=False):
                norm_param_ids.add(id(p))

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_special_mamba = leaf in ("A_log", "D", "dt_bias") or bool(getattr(p, "_no_weight_decay", False))
        is_norm = id(p) in norm_param_ids or ".norm" in name or "mamba_norm" in name
        is_bias = leaf == "bias"
        is_emb = leaf in ("e_mod", "e_bin")
        is_phys_dt = ".phys_dt." in name

        if is_special_mamba or is_norm or is_bias or is_emb or is_phys_dt:
            zero_params.append(p)
            zero_names.append(name)
        elif name.endswith("b3_head.weight"):
            b3_params.append(p)
            b3_names.append(name)
        else:
            main_params.append(p)
            main_names.append(name)

    tot_req = sum(p.numel() for p in model.parameters() if p.requires_grad)
    grp_tot = sum(p.numel() for p in zero_params + b3_params + main_params)
    assert tot_req == grp_tot, f"Param grouping mismatch: {grp_tot} != {tot_req}"

    groups = [
        {"params": zero_params, "weight_decay": 0.0},
        {"params": main_params, "weight_decay": float(wd_main)},
        {"params": b3_params, "weight_decay": float(wd_b3)},
    ]
    names_map = {"wd_0": zero_names, "wd_main": main_names, "wd_b3": b3_names}
    return groups, names_map
