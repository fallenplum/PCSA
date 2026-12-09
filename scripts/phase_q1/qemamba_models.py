#!/usr/bin/env python3
"""Phase Q1 Stage 2: Frozen Q-EMamba+ 3-Axis Physical Synergy & 5-Arm Ablation Models.

Three Orthogonal Axes + Certified Anchor & Historical B3 36-Knot Decoder:
  - Axis 1 (Local 1D-CNN): Shared 1D-CNN along within-region capacity-progress grid (L=16, C_in=6).
  - Axis 2 (Cross-Cycle Official Mamba2): Official mamba_ssm.Mamba2 over compact-packed valid cycles
      with log(1 + gap_c) and relative cycle position; Δ/A/B/C untouched; zero right-padding pollution.
  - Axis 3 (Cross-Region Attention): Masked self-attention over M=16 regions (8 charge + 8 discharge
      with learnable modality & bin-order embeddings) + condition-state Query cross-attention.

Five Parameter-Matched Arms (±1%):
  - Q0: Hybrid quantile regions replaced with uniform voltage regions (uses uniform npz cache).
  - Q1: Reference-relative (Δz, Δp, G) replaced with information-equivalent absolute (z_abs, p, cumsum(p)).
  - Q2: Cross-cycle Mamba2 replaced with param-matched unordered per-cycle MLP + mean pooling.
  - Q3: Cross-region Attention replaced with param-matched ordinary token mean-pool + MLP fusion.
  - Q4: Full Q-EMamba+ (hybrid quantile + reference-relative + Mamba2 + Cross-Region Attention).

Strict Regularization & Engineering Redlines:
  - AdamW weight decay grouping via build_adamw_param_groups():
      * WD = 0.0: Mamba2 special params (A_log, D, dt_bias, _no_weight_decay), LayerNorm/RMSNorm,
                  ALL biases, and token embeddings (e_mod, e_bin).
      * WD = 0.1: terminal B3 linear decoder weight (b3_head.weight).
      * WD = 0.05: all other CNN / Mamba2 / Attention / MLP matrix weights.
  - Official mamba_ssm.Mamba2 ONLY; no Dense SSD fallback.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba2
from scripts.phase6.common import PREFIX_GRID

Q1_ARMS: Tuple[str, ...] = ("Q0", "Q1", "Q2", "Q3", "Q4")
N_REGIONS = 16  # 8 charge + 8 discharge
K_BINS = 8
L_GRID = 16
C_WAVE = 6
D_MODEL = 64
D_MACRO = 39    # 13 (Z) + 4 (common_anchor) + 22 (soh_dyn)
D_STEP_IN = 69  # 64 (z/dz) + 2 (p/dp, G/G_abs) + 1 (wave_mask) + 1 (log1p(gap_c)) + 1 (pos_c)
K_KNOTS = 36


# =============================================================================
# Train-578 Strictly Fitted Standardizers (Zero Leakage from VAL_183 or Test)
# =============================================================================

def _fit_robust_stats_masked(arr: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """arr: [M_samples, D]. Fit median & max(IQR/1.349, std, 1e-4) strictly on valid train entries."""
    if valid_mask is not None:
        arr = arr[valid_mask]
    d = arr.shape[1]
    if arr.shape[0] == 0:
        return np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)
    med = np.nanmedian(arr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(arr), arr, med[None, :])
    q75 = np.percentile(imp, 75, axis=0)
    q25 = np.percentile(imp, 25, axis=0)
    iqr_scale = (q75 - q25) / 1.349
    std_scale = np.std(imp, axis=0)
    scale = np.maximum(np.maximum(iqr_scale, std_scale), 1e-4)
    return med, scale


def fit_apply_wave_standardizer(
    wave_tr: np.ndarray,      # [N_tr, 100, 2, 8, 16, 6]
    wmask_tr: np.ndarray,     # [N_tr, 100, 2, 8]
    wave_ev: np.ndarray,      # [N_ev, 100, 2, 8, 16, 6]
    wmask_ev: np.ndarray,     # [N_ev, 100, 2, 8]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit per-branch, per-channel robust standardization strictly on Train_578 wave_mask==True."""
    out_tr = np.zeros_like(wave_tr, dtype=np.float32)
    out_ev = np.zeros_like(wave_ev, dtype=np.float32)
    for br in (0, 1):
        wt = wave_tr[:, :, br, :, :, :].astype(np.float64)  # [N_tr, 100, 8, 16, 6]
        mt = wmask_tr[:, :, br, :]                           # [N_tr, 100, 8]
        we = wave_ev[:, :, br, :, :, :].astype(np.float64)
        me = wmask_ev[:, :, br, :]

        vals_tr = wt[mt].reshape(-1, C_WAVE)
        med, scale = _fit_robust_stats_masked(vals_tr)

        zt = 5.0 * np.tanh((wt - med.reshape(1, 1, 1, 1, C_WAVE)) / (5.0 * scale.reshape(1, 1, 1, 1, C_WAVE)))
        ze = 5.0 * np.tanh((we - med.reshape(1, 1, 1, 1, C_WAVE)) / (5.0 * scale.reshape(1, 1, 1, 1, C_WAVE)))
        out_tr[:, :, br] = np.where(mt[:, :, :, None, None], zt, 0.0).astype(np.float32)
        out_ev[:, :, br] = np.where(me[:, :, :, None, None], ze, 0.0).astype(np.float32)

    # Flatten (br=2, bin=8) -> M=16 regions: [N, 100, 16, 16, 6]
    n_tr, s_max = out_tr.shape[:2]
    n_ev = out_ev.shape[0]
    return (
        torch.from_numpy(out_tr.reshape(n_tr, s_max, N_REGIONS, L_GRID, C_WAVE)),
        torch.from_numpy(out_ev.reshape(n_ev, s_max, N_REGIONS, L_GRID, C_WAVE)),
    )


def assemble_macro_features(
    ext: Dict[str, Any],
    raw_r3_sp: Dict[int, Dict[str, Any]],
) -> np.ndarray:
    """Assemble raw unstandardized [N, 4, 39] causal macro features: [Z(13), common_anchor(4), soh_dyn(22)]."""
    n = ext["c_init"].size
    out = np.zeros((n, 4, D_MACRO), dtype=np.float64)
    for si, S in enumerate(PREFIX_GRID):
        out[:, si, 0:13] = ext["z_by_S"][S]
        out[:, si, 13:17] = np.asarray(raw_r3_sp[S]["common_anchor"], dtype=np.float64)
        out[:, si, 17:39] = ext["soh_dyn_by_S"][S]
    return out


def fit_apply_macro_standardizer(
    macro_tr: np.ndarray,     # [N_tr, 4, 39]
    macro_ev: np.ndarray,     # [N_ev, 4, 39]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Joint [N_tr*4, 39] robust standardization keeping binary one-hot/flag cols intact."""
    binary_cols = {0, 1, 2, 3, 4, 12, 16}  # chem flags + temp_is_finite + anchor_valid
    cont_cols = [j for j in range(D_MACRO) if j not in binary_cols]
    flat_tr = macro_tr.reshape(-1, D_MACRO)
    flat_ev = macro_ev.reshape(-1, D_MACRO)
    med, scale = _fit_robust_stats_masked(flat_tr[:, cont_cols])

    tr_out = np.where(np.isfinite(flat_tr), flat_tr, 0.0).astype(np.float32).copy()
    ev_out = np.where(np.isfinite(flat_ev), flat_ev, 0.0).astype(np.float32).copy()
    for ci, j in enumerate(cont_cols):
        vt = np.where(np.isfinite(flat_tr[:, j]), flat_tr[:, j], med[ci])
        ve = np.where(np.isfinite(flat_ev[:, j]), flat_ev[:, j], med[ci])
        tr_out[:, j] = (3.0 * np.tanh((vt - med[ci]) / (3.0 * scale[ci]))).astype(np.float32)
        ev_out[:, j] = (3.0 * np.tanh((ve - med[ci]) / (3.0 * scale[ci]))).astype(np.float32)

    tr_r = tr_out.reshape(macro_tr.shape[0], 4, D_MACRO)
    ev_r = ev_out.reshape(macro_ev.shape[0], 4, D_MACRO)
    # Guard prefix_s_frac (col 13) against collapse
    s_span = float(np.max(np.abs(tr_r[:, 3, 13] - tr_r[:, 0, 13])))
    assert s_span > 1.0, f"Macro prefix_s_frac span collapsed: {s_span}"
    return torch.from_numpy(tr_r), torch.from_numpy(ev_r)


# =============================================================================
# Q-EMamba+ & Ablation Modules
# =============================================================================

class LocalWaveCNN(nn.Module):
    """Axis 1: Shared 1D-CNN along within-region capacity-progress axis (L=16)."""

    def __init__(self, in_ch: int = C_WAVE, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(48, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, wave_s: torch.Tensor, wave_mask_s: torch.Tensor) -> torch.Tensor:
        """
        wave_s: [B, S, 16, 16, 6]
        wave_mask_s: [B, S, 16] bool
        Returns z_abs: [B, S, 16, 64], zeroed where ~wave_mask_s.
        """
        B, S, M, L, C = wave_s.shape
        out = torch.zeros((B, S, M, D_MODEL), dtype=wave_s.dtype, device=wave_s.device)
        idx = torch.nonzero(wave_mask_s, as_tuple=False)  # [N_act, 3]
        if idx.shape[0] == 0:
            return out
        w_act = wave_s[idx[:, 0], idx[:, 1], idx[:, 2]]  # [N_act, 16, 6]
        x = self.conv(w_act.transpose(1, 2))             # [N_act, 64, 16]
        feat = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=-1)  # [N_act, 128]
        z_act = self.norm(self.proj(feat))               # [N_act, 64]
        out[idx[:, 0], idx[:, 1], idx[:, 2]] = z_act
        return out


class UnorderedCyclePool(nn.Module):
    """Q2 ablation: param-matched permutation-invariant per-cycle MLP + masked mean pool."""

    def __init__(self, d_model: int = D_MODEL, hidden_dim: int = 266, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h_seq: torch.Tensor, n_valid: torch.Tensor) -> torch.Tensor:
        """h_seq: [N_act, L_pack, 64], n_valid: [N_act]. Strictly permutation-invariant over 0..n_valid-1."""
        L_pack = h_seq.shape[1]
        pos = torch.arange(L_pack, device=h_seq.device).unsqueeze(0)
        mask = pos < n_valid.unsqueeze(1)  # [N_act, L_pack]
        h_clean = torch.where(mask.unsqueeze(-1), h_seq, 0.0)
        h_upd = h_clean + self.drop(self.mlp(self.norm(h_clean)))
        h_upd = torch.where(mask.unsqueeze(-1), h_upd, 0.0)
        denom = n_valid.to(h_upd.dtype).clamp_min(1.0).unsqueeze(-1)
        return h_upd.sum(dim=1) / denom


class CrossRegionAttentionBlock(nn.Module):
    """Axis 3: Pre-norm masked self-attention over M=16 regions + condition-state Query cross-attention."""

    def __init__(self, d_model: int = D_MODEL, nheads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.drop_sa = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.drop_ffn = nn.Dropout(dropout)

        self.norm_ca_q = nn.LayerNorm(d_model)
        self.norm_ca_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.drop_ca = nn.Dropout(dropout)
        self.cross_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,     # [B, 16, 64]
        tok_valid: torch.Tensor,  # [B, 16] bool
        q_cond: torch.Tensor,     # [B, 1, 64]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        any_valid = tok_valid.any(dim=1)  # [B]
        # Avoid all-True key_padding_mask NaN inside softmax by unmasking idx 0 on empty rows (zeroed at output)
        safe_valid = tok_valid.clone()
        safe_valid[~any_valid, 0] = True
        kpm = ~safe_valid  # True = ignored in MultiheadAttention

        tn = self.norm_sa(tokens)
        sa_out, _ = self.self_attn(tn, tn, tn, key_padding_mask=kpm, need_weights=False)
        tokens = tokens + self.drop_sa(sa_out)
        tokens = tokens + self.drop_ffn(self.ffn(self.norm_ffn(tokens)))
        tokens = torch.where(tok_valid.unsqueeze(-1), tokens, 0.0)

        qn = self.norm_ca_q(q_cond)
        kvn = self.norm_ca_kv(tokens)
        ca_out, attn_w = self.cross_attn(
            qn, kvn, kvn,
            key_padding_mask=kpm,
            need_weights=True,
            average_attn_weights=True,
        )
        h_reg = self.cross_norm(q_cond + self.drop_ca(ca_out)).squeeze(1)
        h_reg = torch.where(any_valid.unsqueeze(-1), h_reg, 0.0)
        attn_weights = attn_w.squeeze(1) * tok_valid.to(attn_w.dtype)  # [B, 16]
        return h_reg, attn_weights


class OrdinaryRegionFusion(nn.Module):
    """Q3 ablation: param-matched ordinary per-token MLP + masked mean pool + concat-MLP with q_cond."""

    def __init__(self, d_model: int = D_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        self.tok_norm = nn.LayerNorm(d_model)
        self.tok_mlp = nn.Sequential(
            nn.Linear(d_model, 168),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(168, d_model),
        )
        self.drop_tok = nn.Dropout(dropout)
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_model, 144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,     # [B, 16, 64]
        tok_valid: torch.Tensor,  # [B, 16] bool
        q_cond: torch.Tensor,     # [B, 1, 64]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        any_valid = tok_valid.any(dim=1)
        t_clean = torch.where(tok_valid.unsqueeze(-1), tokens, 0.0)
        t_upd = t_clean + self.drop_tok(self.tok_mlp(self.tok_norm(t_clean)))
        t_upd = torch.where(tok_valid.unsqueeze(-1), t_upd, 0.0)
        denom = tok_valid.to(t_upd.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
        h_pool = t_upd.sum(dim=1) / denom
        h_reg = self.out_norm(self.fuse(torch.cat([h_pool, q_cond.squeeze(1)], dim=-1)))
        h_reg = torch.where(any_valid.unsqueeze(-1), h_reg, 0.0)
        return h_reg, None


class QEMambaPlusNet(nn.Module):
    """Q-EMamba+ and its 4 parameter-matched ablation variants (Q0..Q4)."""

    def __init__(self, arm: str, d_model: int = D_MODEL, dropout: float = 0.1) -> None:
        super().__init__()
        if arm not in Q1_ARMS:
            raise ValueError(f"Unknown Phase Q1 arm: {arm!r}")
        self.arm = arm
        self.use_abs = (arm == "Q1")
        self.use_mamba = (arm != "Q2")
        self.use_attn = (arm != "Q3")

        # Axis 1: Shared Local 1D-CNN
        self.local_cnn = LocalWaveCNN(in_ch=C_WAVE, d_model=d_model)

        # Axis 2: Step input projection + Official Mamba2 (or Unordered Pool for Q2)
        self.step_proj = nn.Linear(D_STEP_IN, d_model)
        self.step_norm = nn.LayerNorm(d_model)
        self.step_drop = nn.Dropout(dropout)
        if self.use_mamba:
            self.mamba_norm = nn.LayerNorm(d_model)
            self.mamba2 = Mamba2(d_model=d_model, d_state=64, d_conv=4, expand=2, headdim=64)
            self.mamba_drop = nn.Dropout(dropout)
        else:
            self.unordered_pool = UnorderedCyclePool(d_model=d_model, hidden_dim=266, dropout=dropout)

        # Initial + Current Morphology + Macro Summaries -> Token Space
        self.tok_proj = nn.Linear(3 * d_model + 6, d_model)
        self.tok_norm = nn.LayerNorm(d_model)
        self.e_mod = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.e_bin = nn.Parameter(torch.randn(K_BINS, d_model) * 0.02)

        # Macro Physical Encoder + Condition-State Query
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.query_proj = nn.Linear(d_model, d_model)

        # Axis 3: Cross-Region Attention (or Ordinary Fusion for Q3)
        if self.use_attn:
            self.cross_region = CrossRegionAttentionBlock(d_model=d_model, nheads=4, dropout=dropout)
        else:
            self.cross_region = OrdinaryRegionFusion(d_model=d_model, dropout=dropout)

        # Final Joint Representation + Historical B3 36-Knot Decoder
        self.final_proj = nn.Linear(2 * d_model, d_model)
        self.final_norm = nn.LayerNorm(d_model)
        self.final_drop = nn.Dropout(dropout)
        self.b3_head = nn.Linear(d_model, K_KNOTS)
        with torch.no_grad():
            nn.init.normal_(self.b3_head.weight, std=1e-3)
            self.b3_head.bias.zero_()

    @staticmethod
    def _compact_pack_cycles(
        step_feat: torch.Tensor,   # [B, S, 16, 67]
        valid_step: torch.Tensor,  # [B, S, 16] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized left-aligned compact packing of valid cycles (zero Python loop, zero right-pad leakage)."""
        B, S, M, Fdim = step_feat.shape
        BM = B * M
        # Reshape to [BM, S, Fdim] and [BM, S]
        sf_flat = step_feat.permute(0, 2, 1, 3).reshape(BM, S, Fdim)
        vm_flat = valid_step.permute(0, 2, 1).reshape(BM, S)

        n_valid_all = vm_flat.sum(dim=1)  # [BM]
        act_bm = torch.nonzero(n_valid_all > 0, as_tuple=False).squeeze(-1)
        if act_bm.numel() == 0:
            return (
                torch.zeros((0, 1, D_STEP_IN), dtype=step_feat.dtype, device=step_feat.device),
                torch.zeros((0,), dtype=torch.long, device=step_feat.device),
                act_bm,
                n_valid_all,
            )

        n_valid_act = n_valid_all[act_bm]
        L_pack = int(n_valid_act.max().item())
        vm_act = vm_flat[act_bm]          # [N_act, S]
        sf_act = sf_flat[act_bm]          # [N_act, S, 67]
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
        wave_s: torch.Tensor,      # [B, S, 16, 16, 6]
        wave_mask_s: torch.Tensor, # [B, S, 16] bool
        cap_mask_s: torch.Tensor,  # [B, S, 16] bool
        p_s: torch.Tensor,         # [B, S, 16]
        dp_s: torch.Tensor,        # [B, S, 16]
        g_rel_s: torch.Tensor,     # [B, S, 16]
        g_abs_s: torch.Tensor,     # [B, S, 16]
        p_ref: torch.Tensor,       # [B, 16]
        x_macro: torch.Tensor,     # [B, 39]
        *,
        s_len: Optional[torch.Tensor] = None,              # [B] int64 actual prefix length per row (<= S)
        override_tok_valid: Optional[torch.Tensor] = None,  # [B, 16] bool for Stage 4 no-retrain occlusion
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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

        # Axis 1: Shared 1D-CNN on micro-grid axis (L=16)
        z_abs = self.local_cnn(wave_s, wave_mask_s)  # [B, S, 16, 64]

        # Strictly causal initial reference morphology from cycles 1..3 ONLY
        n_ref_cyc = min(3, S)
        wm_ref = wave_mask_s[:, :n_ref_cyc, :]
        ref_cnt = wm_ref.to(z_abs.dtype).sum(dim=1).clamp_min(1.0).unsqueeze(-1)  # [B, 16, 1]
        z_ref = (z_abs[:, :n_ref_cyc] * wm_ref.to(z_abs.dtype).unsqueeze(-1)).sum(dim=1) / ref_cnt  # [B, 16, 64]

        # Latest valid observed waveform morphology <= S
        cyc_idx = torch.arange(1, S + 1, device=wave_s.device).view(1, S, 1)
        last_w_idx = torch.where(wave_mask_s, cyc_idx, 0).argmax(dim=1)  # [B, 16]
        has_w = wave_mask_s.any(dim=1)  # [B, 16]
        z_last_raw = z_abs.gather(1, last_w_idx.view(B, 1, M, 1).expand(B, 1, M, D_MODEL)).squeeze(1)
        z_last = torch.where(has_w.unsqueeze(-1), z_last_raw, 0.0)

        # Latest valid capacity scalars <= S
        last_c_idx = torch.where(cap_mask_s, cyc_idx, 0).argmax(dim=1)  # [B, 16]
        has_c = cap_mask_s.any(dim=1)  # [B, 16]
        p_last = torch.where(has_c, p_s.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        dp_last = torch.where(has_c, dp_s.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        g_rel_last = torch.where(has_c, g_rel_s.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        g_abs_last = torch.where(has_c, g_abs_s.gather(1, last_c_idx.unsqueeze(1)).squeeze(1), 0.0)
        g_abs_ref = torch.cumsum(p_ref.view(B, 2, K_BINS), dim=-1).view(B, N_REGIONS)

        cap_valid_frac = cap_mask_s.to(z_abs.dtype).sum(dim=1) / s_denom
        wave_valid_frac = wave_mask_s.to(z_abs.dtype).sum(dim=1) / s_denom

        if self.use_abs:
            # Q1: information-equivalent absolute features
            seq_z = z_abs
            ch_a = p_s
            ch_b = g_abs_s
            scalars_6 = torch.stack([p_ref, p_last, g_abs_ref, g_abs_last, cap_valid_frac, wave_valid_frac], dim=-1)
        else:
            # Q0/Q2/Q3/Q4: reference-relative features
            seq_z = torch.where(wave_mask_s.unsqueeze(-1), z_abs - z_ref.unsqueeze(1), 0.0)
            ch_a = dp_s
            ch_b = g_rel_s
            scalars_6 = torch.stack([p_ref, p_last, dp_last, g_rel_last, cap_valid_frac, wave_valid_frac], dim=-1)

        step_core = torch.cat(
            [seq_z, ch_a.unsqueeze(-1), ch_b.unsqueeze(-1), wave_mask_s.to(z_abs.dtype).unsqueeze(-1)],
            dim=-1,
        )  # [B, S, 16, 67]

        # Axis 2: Compact-packed sequence encoding (official Mamba2 or Unordered Pool for Q2)
        packed_in, n_valid_act, act_bm, n_valid_all = self._compact_pack_cycles(step_core, cap_mask_s)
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

        # Construct region tokens with modality (charge/discharge) & bin-order embeddings
        mod_emb = self.e_mod.unsqueeze(1).expand(2, K_BINS, D_MODEL).reshape(N_REGIONS, D_MODEL)
        bin_emb = self.e_bin.unsqueeze(0).expand(2, K_BINS, D_MODEL).reshape(N_REGIONS, D_MODEL)
        tok_raw = self.tok_norm(self.tok_proj(torch.cat([h_evo, z_ref, z_last, scalars_6], dim=-1)))
        tokens = tok_raw + (mod_emb + bin_emb).unsqueeze(0)

        tok_valid = (n_valid_all.view(B, M) > 0)
        if override_tok_valid is not None:
            tok_valid = tok_valid & override_tok_valid
        tokens = torch.where(tok_valid.unsqueeze(-1), tokens, 0.0)

        # Macro physical condition-state query & Axis 3 cross-region interaction
        h_macro = self.macro_enc(x_macro)
        q_cond = self.query_proj(h_macro).unsqueeze(1)
        h_reg, attn_weights = self.cross_region(tokens, tok_valid, q_cond)

        # Joint representation -> historical B3 36-knot head
        h_final = self.final_norm(self.final_drop(F.gelu(self.final_proj(torch.cat([h_reg, h_macro], dim=-1)))))
        k_knots = self.b3_head(h_final)
        return k_knots, attn_weights


def build_adamw_param_groups(
    model: QEMambaPlusNet,
    *,
    wd_main: float = 0.05,
    wd_b3: float = 0.1,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Group parameters strictly per Chief-Architect patch:
      - WD = 0.0 : Mamba2 special params (A_log, D, dt_bias, _no_weight_decay), LayerNorm/RMSNorm,
                   ALL biases, and token embeddings (e_mod, e_bin).
      - WD = 0.1 : b3_head.weight.
      - WD = 0.05: all remaining matrix weights (CNN, Mamba2 projections/conv1d.weight, Attention, MLPs).
    """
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
        is_special_mamba = (
            leaf in ("A_log", "D", "dt_bias")
            or bool(getattr(p, "_no_weight_decay", False))
        )
        is_norm = id(p) in norm_param_ids or ".norm" in name or "mamba_norm" in name
        is_bias = leaf == "bias"
        is_emb = leaf in ("e_mod", "e_bin")

        if is_special_mamba or is_norm or is_bias or is_emb:
            zero_params.append(p)
            zero_names.append(name)
        elif name == "b3_head.weight":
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
