#!/usr/bin/env python3
"""Phase Baselines-9 Stage 2 (Batch B): PG-LSTM and CP-Mamba Domain-Specific Baselines.

1. PG-LSTM (Physics-Guided LSTM):
   - Cross-cycle 2-layer LSTM (hidden_dim=128, dropout=0.1) using strictly packed variable-length
     prefixes c = 1..S (zero future leakage for c > S).
   - Input per cycle: downsampled 3-ch curve summary (12 pts x 3 = 36d) + [soh_c, CE_c, EE_c] = 39d.
   - Fuses final hidden state with 17d static condition & legal anchor metadata -> 5000-step trajectory.
   - Total params ~290K (within 150K-300K target).
   - Trained with PG loss: L_SOH + lambda_mono * E[ReLU(y_{t+1}-y_t)^2] + lambda_smooth * E[(y_{t+2}-2y_{t+1}+y_t)^2].

2. CP-Mamba (Cross-Cycle CyclePatch Mamba2):
   - Identical CyclePatch intra-cycle embedding (900 -> 128, 6 MLPBlocks, PositionalEmbedding) and
     output_projection (100*128 -> 5000) as official CPTransformer.
   - Replaces ONLY the cross-cycle Transformer encoder with 2 layers of official native mamba_ssm.Mamba2
     scanning along the cycle axis c = 1..100 with strict right-padding zeroing (zero leakage for c > S).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.utils.rnn import pack_padded_sequence

try:
    from mamba_ssm import Mamba2
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
except ImportError:
    Mamba2 = None  # type: ignore[assignment]
    mamba_chunk_scan_combined = None  # type: ignore[assignment]


class _CPMLPBlock(nn.Module):
    """Exact replica of official CPTransformer MLPBlock."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(x)))
        h = self.drop(self.fc2(h))
        return self.norm(x + h)


class _MaskedCrossCycleMamba2Layer(nn.Module):
    """Official mamba_ssm.Mamba2 layer scanning along cycle axis with strict zero right-padding."""

    def __init__(self, d_model: int = 128, d_state: int = 16, d_conv: int = 4, expand: int = 2, headdim: int = 32) -> None:
        super().__init__()
        if Mamba2 is None or mamba_chunk_scan_combined is None:
            raise RuntimeError("mamba_ssm CUDA package is required for CP-Mamba")
        self.pre_norm = nn.LayerNorm(d_model)
        self.mamba2 = Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            ngroups=1,
            chunk_size=64,
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], valid_mask: [B, L] float/bool (1=valid, 0=pad)
        m = valid_mask.to(x.dtype).unsqueeze(-1)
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

        y_scan = mamba_chunk_scan_combined(
            x_h,
            dt_raw * m,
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
        y_h = (y_scan + D_term) * m.unsqueeze(-1)
        y_flat = rearrange(y_h, "b l h p -> b l (h p)")
        z_masked = z * m
        y_normed = m2.norm(y_flat, z_masked) if m2.rmsnorm else y_flat * F.silu(z_masked)
        out = m2.out_proj(y_normed) * m
        return (x + out) * m


class CPMambaModel(nn.Module):
    """Cross-Cycle Mamba2 matching CPTransformer CyclePatch input/output heads (2-layer official Mamba2)."""

    def __init__(
        self,
        charge_discharge_length: int = 300,
        early_cycle_threshold: int = 100,
        pred_len: int = 5000,
        d_model: int = 128,
        d_ff: int = 256,
        e_layers: int = 6,
        mamba_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.early_cycle_threshold = early_cycle_threshold
        self.pred_len = pred_len
        self.d_model = d_model

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(charge_discharge_length * 3, d_model)
        self.intra_MLP = nn.ModuleList([
            _CPMLPBlock(d_model, d_ff, d_model, dropout) for _ in range(e_layers)
        ])

        pe = torch.zeros(early_cycle_threshold, d_model)
        pos = torch.arange(0, early_cycle_threshold, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

        self.mamba_blocks = nn.ModuleList([
            _MaskedCrossCycleMamba2Layer(d_model=d_model, d_state=16, d_conv=4, expand=2, headdim=32)
            for _ in range(mamba_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        # Pad sequence to chunk_size multiple (128) cleanly inside scan, then slice back to 100
        self.output_projection = nn.Linear(d_model * early_cycle_threshold, pred_len)

    def forward(self, cycle_curve_data: torch.Tensor, curve_attn_mask: torch.Tensor) -> torch.Tensor:
        # cycle_curve_data: [B, 100, 3, 300], curve_attn_mask: [B, 100] (1=valid, 0=pad)
        B, L, _, _ = cycle_curve_data.shape
        m = curve_attn_mask.to(cycle_curve_data.dtype)
        x = cycle_curve_data * m.unsqueeze(-1).unsqueeze(-1)
        x = self.intra_flatten(x)
        h = self.intra_embed(x) * m.unsqueeze(-1)
        for blk in self.intra_MLP:
            h = blk(h) * m.unsqueeze(-1)
        h = (h + self.pe[:, :L, :].to(h.dtype)) * m.unsqueeze(-1)

        # Pad to multiple of chunk_size=64 (100 -> 128) with strict zeros
        pad_len = ((L + 63) // 64) * 64 - L
        if pad_len > 0:
            h_pad = F.pad(h, (0, 0, 0, pad_len))
            m_pad = F.pad(m, (0, pad_len))
        else:
            h_pad, m_pad = h, m

        for mb in self.mamba_blocks:
            h_pad = mb(h_pad, m_pad)
        h_out = self.final_norm(h_pad[:, :L, :]) * m.unsqueeze(-1)
        return self.output_projection(h_out.reshape(B, -1))


class PGLSTMModel(nn.Module):
    """Physics-Guided 2-Layer LSTM (hidden_dim=128, dropout=0.1, ~285K params, zero future leakage)."""

    def __init__(
        self,
        n_curve_bins: int = 12,
        meta_dim: int = 17,
        hidden_dim: int = 128,
        num_layers: int = 2,
        bottleneck_dim: int = 12,
        pred_len: int = 5000,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_curve_bins = n_curve_bins
        in_dim = n_curve_bins * 3 + 3  # 36 curve summary + [soh, CE, EE] = 39
        self.in_norm = nn.LayerNorm(in_dim)
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.meta_enc = nn.Sequential(
            nn.Linear(meta_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + 32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, bottleneck_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(bottleneck_dim, pred_len)

    def forward(
        self,
        cycle_curve_data: torch.Tensor,    # [B, 100, 3, 300]
        curve_attn_mask: torch.Tensor,     # [B, 100] (1 for c <= S, 0 for c > S)
        soh_input: torch.Tensor,           # [B, 100, 1]
        cycle_level_features: torch.Tensor,# [B, 100, 2] (CE, EE)
        meta_17d: torch.Tensor,            # [B, 17]
    ) -> torch.Tensor:
        B, L, C, FL = cycle_curve_data.shape
        m = curve_attn_mask.to(cycle_curve_data.dtype)
        # Pool 300 curve points -> 12 uniform bins per channel: [B, 100, 3, 12] -> [B, 100, 36]
        c_masked = cycle_curve_data * m.unsqueeze(-1).unsqueeze(-1)
        c_pool = F.adaptive_avg_pool1d(c_masked.reshape(B * L, C, FL), self.n_curve_bins).reshape(B, L, C * self.n_curve_bins)
        seq_in = torch.cat([c_pool, soh_input * m.unsqueeze(-1), cycle_level_features * m.unsqueeze(-1)], dim=-1)
        seq_in = self.in_norm(seq_in) * m.unsqueeze(-1)

        lengths = curve_attn_mask.sum(dim=1).long().clamp(min=1, max=L).cpu()
        packed = pack_padded_sequence(seq_in, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h_last = h_n[-1]  # [B, hidden_dim]
        h_meta = self.meta_enc(meta_17d)
        z = self.fuse(torch.cat([h_last, h_meta], dim=-1))
        return self.head(z)


def compute_pg_physics_losses(
    pred_norm: torch.Tensor,    # [B, 5000]
    s_lengths: torch.Tensor,    # [B] int64 (prefix lengths S)
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute monotonicity & 2nd-order smoothness penalties on future trajectory c > S."""
    B, T = pred_norm.shape
    t_idx = torch.arange(T, device=pred_norm.device).unsqueeze(0)  # [1, T]
    # Diff1: y_{t+1} - y_t for t >= S (so future steps only)
    d1 = pred_norm[:, 1:] - pred_norm[:, :-1]  # [B, T-1]
    m1 = (t_idx[:, :-1] >= s_lengths.unsqueeze(1)).to(pred_norm.dtype)
    viol = F.relu(d1)
    l_mono = ((viol ** 2) * m1).sum() / m1.sum().clamp_min(1.0)
    viol_rate = float(((d1 > 1e-6).to(pred_norm.dtype) * m1).sum().item() / max(float(m1.sum().item()), 1.0))

    # Diff2: y_{t+2} - 2*y_{t+1} + y_t for t >= S
    d2 = pred_norm[:, 2:] - 2.0 * pred_norm[:, 1:-1] + pred_norm[:, :-2]
    m2 = (t_idx[:, :-2] >= s_lengths.unsqueeze(1)).to(pred_norm.dtype)
    l_smooth = ((d2 ** 2) * m2).sum() / m2.sum().clamp_min(1.0)
    return l_mono, l_smooth, viol_rate
