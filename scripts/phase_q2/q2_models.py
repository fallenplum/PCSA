#!/usr/bin/env python3
"""Phase Q2 Stage 2: Physically Scale-Consistent Q3 + 4-Arm Controlled Ablation Models.

Four Arms (Train_578 -> VAL_183, equal 60-epoch / 4,380-step budget, identical AdamW WD grouping):
  - Q2-A: Exact reproduction of Phase Q1's Q3 (QEMambaPlusNet("Q3"), 147,186 params, raw Q1 waveform cache).
  - Q2-B: Physically scale-consistent Q3 + reliability tokens & missing-ref isolation (Q2PhysQ3Net(use_mamba=True), 147,506 params).
  - Q2-C: Q2-B with hybrid quantile regions replaced by uniform voltage regions (147,506 params).
  - Q2-D: Q2-B with Mamba2 replaced by param-matched unordered cycle pooling (147,574 params).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba2

from scripts.phase_q1.qemamba_models import (
    C_WAVE,
    D_MACRO,
    D_MODEL,
    K_BINS,
    K_KNOTS,
    LocalWaveCNN,
    N_REGIONS,
    OrdinaryRegionFusion,
    QEMambaPlusNet,
    UnorderedCyclePool,
    build_adamw_param_groups,
)

Q2_ARMS: Tuple[str, ...] = ("Q2-A", "Q2-B", "Q2-C", "Q2-D")
D_STEP_IN_Q2 = 71  # 64 (dz) + 2 (dp, G) + 3 (wave_mask, seg_cap_cov, p_ref_valid) + 2 (gap, pos)
N_SCALARS_Q2 = 9   # p_ref, p_last, dp_last, g_rel_last, cap_valid_frac, wave_valid_frac, seg_cap_cov_mean, p_ref_valid, z_ref_valid


class Q2PhysQ3Net(nn.Module):
    """Q3 architecture upgraded with physically scale-consistent tokens & strict missing-reference isolation."""

    def __init__(self, arm: str, d_model: int = D_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        if arm not in ("Q2-B", "Q2-C", "Q2-D"):
            raise ValueError(f"Q2PhysQ3Net supports Q2-B/C/D, got {arm!r}")
        self.arm = arm
        self.use_mamba = (arm != "Q2-D")

        self.local_cnn = LocalWaveCNN(in_ch=C_WAVE, d_model=d_model)

        self.step_proj = nn.Linear(D_STEP_IN_Q2, d_model)
        self.step_norm = nn.LayerNorm(d_model)
        self.step_drop = nn.Dropout(dropout)
        if self.use_mamba:
            self.mamba_norm = nn.LayerNorm(d_model)
            self.mamba2 = Mamba2(d_model=d_model, d_state=64, d_conv=4, expand=2, headdim=64)
            self.mamba_drop = nn.Dropout(dropout)
        else:
            self.unordered_pool = UnorderedCyclePool(d_model=d_model, hidden_dim=266, dropout=dropout)

        self.tok_proj = nn.Linear(3 * d_model + N_SCALARS_Q2, d_model)
        self.tok_norm = nn.LayerNorm(d_model)
        self.e_mod = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.e_bin = nn.Parameter(torch.randn(K_BINS, d_model) * 0.02)

        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.query_proj = nn.Linear(d_model, d_model)

        # Q3 ordinary region fusion ONLY (no cross-region attention)
        self.cross_region = OrdinaryRegionFusion(d_model=d_model, dropout=dropout)

        self.final_proj = nn.Linear(2 * d_model, d_model)
        self.final_norm = nn.LayerNorm(d_model)
        self.final_drop = nn.Dropout(dropout)
        self.b3_head = nn.Linear(d_model, K_KNOTS)
        with torch.no_grad():
            nn.init.normal_(self.b3_head.weight, std=1e-3)
            self.b3_head.bias.zero_()

    @staticmethod
    def _compact_pack_cycles_q2(
        step_feat: torch.Tensor,   # [B, S, 16, 69]
        valid_step: torch.Tensor,  # [B, S, 16] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, M, Fdim = step_feat.shape
        BM = B * M
        sf_flat = step_feat.permute(0, 2, 1, 3).reshape(BM, S, Fdim)
        vm_flat = valid_step.permute(0, 2, 1).reshape(BM, S)

        n_valid_all = vm_flat.sum(dim=1)
        act_bm = torch.nonzero(n_valid_all > 0, as_tuple=False).squeeze(-1)
        if act_bm.numel() == 0:
            return (
                torch.zeros((0, 1, D_STEP_IN_Q2), dtype=step_feat.dtype, device=step_feat.device),
                torch.zeros((0,), dtype=torch.long, device=step_feat.device),
                act_bm,
                n_valid_all,
            )

        n_valid_act = n_valid_all[act_bm]
        L_pack = int(n_valid_act.max().item())
        vm_act = vm_flat[act_bm]
        sf_act = sf_flat[act_bm]
        N_act = act_bm.shape[0]

        pos_in_pack = torch.cumsum(vm_act.long(), dim=1) - 1
        row_id, cyc_id = torch.nonzero(vm_act, as_tuple=True)
        dst_col = pos_in_pack[row_id, cyc_id]

        packed_core = torch.zeros((N_act, L_pack, Fdim), dtype=step_feat.dtype, device=step_feat.device)
        packed_c = torch.zeros((N_act, L_pack), dtype=step_feat.dtype, device=step_feat.device)
        packed_core[row_id, dst_col] = sf_act[row_id, cyc_id]
        packed_c[row_id, dst_col] = cyc_id.to(step_feat.dtype) + 1.0

        t_grid = torch.arange(L_pack, device=step_feat.device).unsqueeze(0)
        valid_pack = t_grid < n_valid_act.unsqueeze(1)
        gap_feat = torch.zeros((N_act, L_pack), dtype=step_feat.dtype, device=step_feat.device)
        if L_pack > 1:
            dc = (packed_c[:, 1:] - packed_c[:, :-1]).clamp_min(0.0)
            gap_feat[:, 1:] = torch.where(valid_pack[:, 1:], torch.log1p(dc), 0.0)
        pos_feat = torch.where(valid_pack, torch.log1p(packed_c) / math.log1p(100.0), 0.0)

        packed_in = torch.cat([packed_core, gap_feat.unsqueeze(-1), pos_feat.unsqueeze(-1)], dim=-1)
        return packed_in, n_valid_act, act_bm, n_valid_all

    def forward_b3_knots(
        self,
        wave_s: torch.Tensor,         # [B, S, 16, 16, 6]
        wave_mask_s: torch.Tensor,    # [B, S, 16] bool
        cap_mask_s: torch.Tensor,     # [B, S, 16] bool
        seg_cov_s: torch.Tensor,      # [B, S, 16]
        p_s: torch.Tensor,            # [B, S, 16]
        dp_s: torch.Tensor,           # [B, S, 16]
        g_rel_s: torch.Tensor,        # [B, S, 16]
        p_ref: torch.Tensor,          # [B, 16]
        p_ref_valid: torch.Tensor,    # [B, 16] bool
        x_macro: torch.Tensor,        # [B, 39]
        *,
        s_len: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        B, S, M, _, _ = wave_s.shape
        assert M == N_REGIONS and S >= 1
        if s_len is not None:
            cyc_pos = torch.arange(1, S + 1, device=wave_s.device).view(1, S, 1)
            causal_win = cyc_pos <= s_len.view(B, 1, 1)
            wave_mask_s = wave_mask_s & causal_win
            cap_mask_s = cap_mask_s & causal_win
            s_denom = s_len.to(wave_s.dtype).clamp_min(1.0).view(B, 1)
        else:
            s_denom = torch.full((B, 1), float(S), dtype=wave_s.dtype, device=wave_s.device)

        # Axis 1: Shared Local 1D-CNN on valid micro-grid waveforms
        z_abs = self.local_cnn(wave_s, wave_mask_s)  # [B, S, 16, 64]

        # Strictly causal initial reference morphology from cycles 1..3 ONLY + validity mask
        n_ref_cyc = min(3, S)
        wm_ref = wave_mask_s[:, :n_ref_cyc, :]
        z_ref_valid = wm_ref.any(dim=1)  # [B, 16] bool
        ref_cnt = wm_ref.to(z_abs.dtype).sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        z_ref_raw = (z_abs[:, :n_ref_cyc] * wm_ref.to(z_abs.dtype).unsqueeze(-1)).sum(dim=1) / ref_cnt
        z_ref = torch.where(z_ref_valid.unsqueeze(-1), z_ref_raw, 0.0)

        # Latest valid waveform morphology <= S
        cyc_idx = torch.arange(1, S + 1, device=wave_s.device).view(1, S, 1)
        last_w_idx = torch.where(wave_mask_s, cyc_idx, 0).argmax(dim=1)
        has_w = wave_mask_s.any(dim=1)
        z_last_raw = z_abs.gather(1, last_w_idx.view(B, 1, M, 1).expand(B, 1, M, D_MODEL)).squeeze(1)
        z_last = torch.where(has_w.unsqueeze(-1), z_last_raw, 0.0)

        # Strict isolation of missing initial capacity reference (NEVER fabricate delta from 0 or uniform 1/8)
        p_ref_clean = torch.where(p_ref_valid, p_ref, 0.0)
        dp_clean = torch.where(p_ref_valid.unsqueeze(1) & cap_mask_s, dp_s, 0.0)
        g_rel_clean = torch.where(p_ref_valid.unsqueeze(1) & cap_mask_s, g_rel_s, 0.0)
        seg_cov_clean = torch.where(wave_mask_s, seg_cov_s, 0.0)

        # Latest valid capacity scalars <= S
        last_c_idx = torch.where(cap_mask_s, cyc_idx, 0).argmax(dim=1)
        has_c = cap_mask_s.any(dim=1)
        p_last = torch.where(has_c, p_s.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        dp_last = torch.where(has_c & p_ref_valid, dp_clean.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        g_rel_last = torch.where(has_c & p_ref_valid, g_rel_clean.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)

        cap_valid_frac = cap_mask_s.to(z_abs.dtype).sum(dim=1) / s_denom
        wave_valid_frac = wave_mask_s.to(z_abs.dtype).sum(dim=1) / s_denom
        seg_cov_mean = torch.where(has_w, seg_cov_clean.sum(dim=1) / wave_mask_s.to(z_abs.dtype).sum(dim=1).clamp_min(1.0), 0.0)

        # Reference-relative morphology ONLY when BOTH current cycle waveform AND cycles 1..3 ref are valid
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
        )  # [B, S, 16, 69]

        # Axis 2: Compact-packed sequence encoding (official Mamba2 or UnorderedPool for Q2-D)
        packed_in, n_valid_act, act_bm, n_valid_all = self._compact_pack_cycles_q2(step_core, cap_mask_s)
        h_evo_flat = torch.zeros((B * M, D_MODEL), dtype=z_abs.dtype, device=z_abs.device)
        if act_bm.numel() > 0:
            h_seq = self.step_norm(self.step_proj(packed_in))
            if self.use_mamba:
                m_out = self.mamba2(self.mamba_norm(h_seq))
                h_seq = h_seq + self.mamba_drop(m_out)
                h_act = h_seq[torch.arange(act_bm.shape[0], device=z_abs.device), n_valid_act - 1, :]
            else:
                h_act = self.unordered_pool(h_seq, n_valid_act)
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

        mod_emb = self.e_mod.unsqueeze(1).expand(2, K_BINS, D_MODEL).reshape(N_REGIONS, D_MODEL)
        bin_emb = self.e_bin.unsqueeze(0).expand(2, K_BINS, D_MODEL).reshape(N_REGIONS, D_MODEL)
        tok_raw = self.tok_norm(self.tok_proj(torch.cat([h_evo, z_ref, z_last, scalars_9], dim=-1)))
        tokens = tok_raw + (mod_emb + bin_emb).unsqueeze(0)

        tok_valid = n_valid_all.view(B, M) > 0
        tokens = torch.where(tok_valid.unsqueeze(-1), tokens, 0.0)

        h_macro = self.macro_enc(x_macro)
        q_cond = self.query_proj(h_macro).unsqueeze(1)
        h_reg, _ = self.cross_region(tokens, tok_valid, q_cond)

        h_final = self.final_norm(self.final_drop(F.gelu(self.final_proj(torch.cat([h_reg, h_macro], dim=-1)))))
        return self.b3_head(h_final), None


def make_q2_model(arm: str) -> nn.Module:
    if arm == "Q2-A":
        return QEMambaPlusNet("Q3")
    if arm in ("Q2-B", "Q2-C", "Q2-D"):
        return Q2PhysQ3Net(arm)
    raise ValueError(f"Unknown Phase Q2 arm: {arm!r}")
