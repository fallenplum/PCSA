"""Four-arm Phase 2A architectures: A0 (B0-Full), A1 (Clean-Base), A2 (PhaseBand-Mamba), A3 (Clean-Base + Analytic-Res).

Strict Phase 2A constraints:
  - Native Mamba2 ONLY: ZERO modifications to Mamba2 internal Δ/A/B/C, zero dt_inject.
  - ZERO E features in A1/A2/A3. ZERO Flow/ODE decoders.
  - M=4 fixed disjoint SOC bands isolated BEFORE intra-cycle encoding (no cross-band mixing
    inside local encoder, and no cross-band state mixing before fusion in A2).
  - Shared CalibratedPhysicsAnchor with 0.05*tanh(f_b) (no 0.0 cliff on unobserved anchors).
  - A3 uses compact 64-knot residual head (params(A3) <= params(A1)) with detached t in [1..1000]
    analytic L2 budget and |eps|_inf <= 0.01.
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.models import B0BatteryMFormerWrapper
from scripts.phaseband_mamba_phase2a.analytic import PARAM_BOUNDS, torch_degradation_integral
from scripts.phaseband_mamba_phase2a.data_pipeline import (
    NUM_SOC_BANDS,
    SOC_BAND_PADDED_LEN,
    SOC_BAND_SLICES,
)
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import GatedRMSNorm, dense_ssd, isolated_cpu_seed, sinusoid

PHASE2A_ARMS = ("A0", "A1", "A2", "A3")
WIDTH = 64


# ---------------------------------------------------------------------------
# Native Mamba2 / SSD Block (Unmodified Δ/A/B/C + Missing Token State Lock)
# ---------------------------------------------------------------------------

class NativeMamba2(nn.Module):
    """Unmodified 1-group Mamba2/SSD preserving exact identity state on invalid tokens."""

    def __init__(self, d_model: int = WIDTH, d_state: int = 16, d_conv: int = 4, expand: int = 2, headdim: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.headdim = headdim
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        ch = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(ch, ch, d_conv, padding=d_conv - 1, groups=ch, bias=True)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads, dtype=torch.float32).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = GatedRMSNorm(self.d_inner, eps=1e-5)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if valid.shape != u.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("BOOLEAN_MAMBA_TOKEN_MASK_REQUIRED")
        u_clean = torch.where(valid[..., None], u, 0.0)
        z, xbc, dt = torch.split(
            self.in_proj(u_clean),
            [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads],
            dim=-1,
        )
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, : u.shape[1]].transpose(1, 2))
        xbc = torch.where(valid[..., None], xbc, 0.0)
        x, B, C = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], dim=-1)

        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(acc) + self.dt_bias.to(acc)), 0.0)
        x_in = torch.where(valid[..., None], x, 0.0)
        A = -self.A_log.to(acc).exp()

        y = dense_ssd(x_in.reshape(*x_in.shape[:2], self.nheads, self.headdim), delta, A, B, C, self.D)
        y = y.reshape(*x_in.shape[:2], self.d_inner).to(x.dtype)
        out = self.out_proj(self.norm(y, z))
        return torch.where(valid[..., None], out, 0.0)


class NativeResidualBlock(nn.Module):
    def __init__(self, d_state: int = 16, expand: int = 2, headdim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.mixer = NativeMamba2(d_model=WIDTH, d_state=d_state, expand=expand, headdim=headdim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        value = torch.where(valid[..., None], value, 0.0)
        res = self.mixer(self.norm(value), valid)
        return torch.where(valid[..., None], value + self.dropout(res), 0.0)


# ---------------------------------------------------------------------------
# Shared Frontend, MetaEncoder, CalibratedPhysicsAnchor, and Heads
# ---------------------------------------------------------------------------

class MetaEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1024 + 4, WIDTH),
            nn.GELU(),
            nn.LayerNorm(WIDTH),
        )

    def forward(self, qwen3_emb: torch.Tensor, static_meta: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([qwen3_emb, static_meta], dim=-1))


class CalibratedPhysicsAnchor(nn.Module):
    """Bounded anchor calibration 0.05*tanh(f_b) for observed anchors & learned baseline when missing."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH + WIDTH + 4, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        with torch.no_grad():
            nn.init.normal_(self.net[-1].weight, std=1e-3)
            self.net[-1].bias.zero_()

    def forward(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        physics_anchor: torch.Tensor,
        anchor_valid: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat([
            z_prefix,
            meta_emb,
            physics_anchor[:, None],
            anchor_valid.float()[:, None],
            (anchor_age.float() / 100.0)[:, None],
            (cutoff_s.float() / 100.0)[:, None],
        ], dim=-1)
        raw = self.net(feat)
        calib_obs = 0.05 * torch.tanh(raw[:, 0])
        miss_base = 1.0 + 0.25 * torch.tanh(raw[:, 1])
        hat_a = torch.where(anchor_valid, physics_anchor + calib_obs, miss_base)
        return hat_a, calib_obs


class FixedSOCBandLocalEncoder(nn.Module):
    """Strictly isolates M=4 SOC phase bands BEFORE patching, conv, or intra-cycle Mamba2.

    Each band processes charge (br=0) and discharge (br=1) separately through a shared
    NativeMamba2Block, pools within-band patches, and fuses charge+discharge into h_band [B, L, 4, 64].
    """

    def __init__(self):
        super().__init__()
        # 5 patches/band * 6 bins * (2 R ch + R_mask + d + d_mask = 5 features/bin) => 30 dims
        self.patch_proj = nn.Sequential(nn.Linear(30, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
        self.phase_embed = nn.Parameter(torch.empty(2, WIDTH).normal_(std=0.02))
        self.register_buffer("patch_pos", sinusoid(5, WIDTH))
        self.local_block = NativeResidualBlock(d_state=4, expand=1, headdim=16, dropout=0.1)
        self.band_branch_fuse = nn.Sequential(
            nn.Linear(2 * WIDTH + 2, WIDTH),
            nn.GELU(),
            nn.LayerNorm(WIDTH),
        )

    @staticmethod
    def _partition_bands(x: torch.Tensor) -> torch.Tensor:
        """Partition last SOC axis (101) into M=4 contiguous padded bands [..., 4, 26]."""
        parts = []
        for lo, hi in SOC_BAND_SLICES:
            sl = x[..., lo:hi]
            if hi - lo < SOC_BAND_PADDED_LEN:
                sl = F.pad(sl, (0, SOC_BAND_PADDED_LEN - (hi - lo)), value=0)
            parts.append(sl)
        return torch.stack(parts, dim=-2)

    def forward(
        self,
        R: torch.Tensor,
        R_mask: torch.Tensor,
        d: torch.Tensor,
        d_mask: torch.Tensor,
        cyc_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, BR, CH, _ = R.shape
        # Partition into [B, L, BR, ..., M=4, 26] strictly before unfolding
        R_b = self._partition_bands(R).permute(0, 1, 2, 4, 3, 5)        # [B, L, BR, 4, 2, 26]
        Rm_b = self._partition_bands(R_mask)                              # [B, L, BR, 4, 26]
        d_b = self._partition_bands(d)                                    # [B, L, BR, 4, 26]
        dm_b = self._partition_bands(d_mask)                              # [B, L, BR, 4, 26]

        # Non-overlapping/strided patches STRICTLY within each band: width=6, stride=5 -> 5 patches
        ru = R_b.unfold(-1, 6, 5).permute(0, 1, 2, 3, 5, 4, 6).reshape(B, L, BR, NUM_SOC_BANDS, 5, 12)
        rmu = Rm_b.unfold(-1, 6, 5)                                       # [B, L, BR, 4, 5, 6]
        du = d_b.unfold(-1, 6, 5)                                         # [B, L, BR, 4, 5, 6]
        dmu = dm_b.unfold(-1, 6, 5)                                       # [B, L, BR, 4, 5, 6]
        du_clean = torch.where(dmu, du, 0.0)

        p_in = torch.cat([ru, rmu.float(), du_clean, dmu.float()], dim=-1)  # [B, L, BR, 4, 5, 30]
        p_tok = self.patch_proj(p_in)
        p_tok = p_tok + self.phase_embed[None, None, :, None, None, :] + self.patch_pos[None, None, None, None, :, :]
        p_valid = rmu.any(-1)                                             # [B, L, BR, 4, 5]
        p_tok = torch.where(p_valid[..., None], p_tok, 0.0)

        # Isolate every (cell, cycle, branch, band) as its own 5-step sequence
        n_seq = B * L * BR * NUM_SOC_BANDS
        flat_tok = p_tok.reshape(n_seq, 5, WIDTH)
        flat_val = p_valid.reshape(n_seq, 5)
        tok_out = self.local_block(flat_tok, flat_val).reshape(B, L, BR, NUM_SOC_BANDS, 5, WIDTH)

        w_p = p_valid.float()[..., None]
        pooled_br = (tok_out * w_p).sum(dim=4) / w_p.sum(dim=4).clamp_min(1.0)  # [B, L, 2, 4, 64]
        branch_valid = p_valid.any(-1)                                    # [B, L, 2, 4]
        pooled_br = torch.where(branch_valid[..., None], pooled_br, 0.0)

        # Transpose to [B, L, 4, 2, 64] and fuse charge + discharge per band
        br_b = pooled_br.permute(0, 1, 3, 2, 4).reshape(B, L, NUM_SOC_BANDS, 2 * WIDTH)
        bv_b = branch_valid.permute(0, 1, 3, 2)                           # [B, L, 4, 2]
        band_valid = bv_b.any(-1) & cyc_valid.unsqueeze(-1)               # [B, L, 4]
        h_band = self.band_branch_fuse(torch.cat([br_b, bv_b.float()], dim=-1))
        h_band = torch.where(band_valid[..., None], h_band, 0.0)
        return h_band, band_valid


class DirectAnchoredTrajectoryHead(nn.Module):
    """Shared direct trajectory head anchored at CalibratedPhysicsAnchor hat_a_S."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH + WIDTH + 2, 128),
            nn.GELU(),
            nn.Linear(128, MAX_TARGET_LEN),
        )
        with torch.no_grad():
            nn.init.normal_(self.mlp[-1].weight, std=1e-3)
            self.mlp[-1].bias.zero_()

    def forward(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        hat_a_S: torch.Tensor,
        anchor_cn: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
    ) -> torch.Tensor:
        dev = z_prefix.device
        feat = torch.cat([
            z_prefix,
            meta_emb,
            (anchor_age.float() / 100.0)[:, None],
            (cutoff_s.float() / 100.0)[:, None],
        ], dim=-1)
        rel_delta = self.mlp(feat)  # [B, 5000] for offsets h = 1..5000 after anchor_cn
        c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]
        t_idx = (c_grid - anchor_cn[:, None] - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
        shifted_delta = rel_delta.gather(1, t_idx)
        return hat_a_S[:, None] + torch.where(c_grid > cutoff_s[:, None], shifted_delta, 0.0)


class AnalyticResidualHead(nn.Module):
    """Compact 5-param analytic integral + 64-knot piecewise-linear bounded residual head (params <= A1)."""

    NUM_KNOTS = 64

    def __init__(self):
        super().__init__()
        in_dim = WIDTH + WIDTH + 3  # z_prefix(64) + meta_emb(64) + hat_a_S(1) + anchor_age/100(1) + cutoff_s/100(1)
        self.analytic_mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 5),
        )
        self.res_mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.NUM_KNOTS),
        )
        with torch.no_grad():
            nn.init.normal_(self.res_mlp[-1].weight, std=1e-3)
            self.res_mlp[-1].bias.zero_()

        # Exact linear interpolation matrix from 64 uniform positive knots t_j = j*(5000/64), with knot_0(t=0)=0
        t_grid = torch.arange(1, MAX_TARGET_LEN + 1, dtype=torch.float32)  # [5000]
        step = float(MAX_TARGET_LEN) / float(self.NUM_KNOTS)                # 78.125
        u = t_grid / step
        j0 = torch.floor(u).long().clamp(0, self.NUM_KNOTS - 1)
        w1 = u - j0.float()
        w0 = 1.0 - w1
        mat = torch.zeros((self.NUM_KNOTS, MAX_TARGET_LEN), dtype=torch.float32)
        h_idx = torch.arange(MAX_TARGET_LEN, dtype=torch.long)
        # Knot 0 (t=0) has fixed amplitude 0.0, so only j >= 1 contribute
        m0 = j0 >= 1
        mat[(j0[m0] - 1), h_idx[m0]] += w0[m0]
        j1 = j0 + 1
        m1 = j1 <= self.NUM_KNOTS
        mat[(j1[m1] - 1), h_idx[m1]] += w1[m1]
        self.register_buffer("interp_mat", mat)
        self.register_buffer("h_grid", t_grid[None, :])  # [1, 5000]

    @staticmethod
    def _map_params(raw5: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        s = torch.sigmoid(raw5)
        r0 = PARAM_BOUNDS["r0"][0] + (PARAM_BOUNDS["r0"][1] - PARAM_BOUNDS["r0"][0]) * s[:, 0]
        re = PARAM_BOUNDS["re"][0] + (PARAM_BOUNDS["re"][1] - PARAM_BOUNDS["re"][0]) * s[:, 1]
        rk = PARAM_BOUNDS["rk"][0] + (PARAM_BOUNDS["rk"][1] - PARAM_BOUNDS["rk"][0]) * s[:, 2]
        lam = PARAM_BOUNDS["lam"][0] + (PARAM_BOUNDS["lam"][1] - PARAM_BOUNDS["lam"][0]) * s[:, 3]
        kappa = PARAM_BOUNDS["kappa"][0] + (PARAM_BOUNDS["kappa"][1] - PARAM_BOUNDS["kappa"][0]) * s[:, 4]
        return r0, re, rk, lam, kappa

    def forward_components(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        hat_a_S: torch.Tensor,
        anchor_cn: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        feat = torch.cat([
            z_prefix,
            meta_emb,
            hat_a_S[:, None],
            (anchor_age.float() / 100.0)[:, None],
            (cutoff_s.float() / 100.0)[:, None],
        ], dim=-1)
        r0, re, rk, lam, kappa = self._map_params(self.analytic_mlp(feat))
        D_full = torch_degradation_integral(
            self.h_grid, r0[:, None], re[:, None], rk[:, None], lam[:, None], kappa[:, None]
        ).to(z_prefix.dtype)  # [B, 5000]

        knots = self.res_mlp(feat)                                        # [B, 64]
        eps_interp = knots @ self.interp_mat                              # [B, 5000], eps(0)=0 implicitly
        eps_raw = 0.01 * torch.tanh(eps_interp)                           # ||eps_raw||_inf <= 0.01

        # Fixed standard horizon t in [1, 1000] detached L2 budget (prevents cheating via r0/rk blowup)
        norm_d_1000 = D_full[:, :1000].square().sum(dim=-1, keepdim=True).sqrt().detach()
        budget_1000 = 0.20 * norm_d_1000 + 1e-6
        norm_e_1000 = eps_raw[:, :1000].square().sum(dim=-1, keepdim=True).sqrt() + 1e-8
        scale = torch.clamp(budget_1000 / norm_e_1000, max=1.0)
        eps_full = scale * eps_raw

        c_grid = self.h_grid.long()                                       # [1, 5000]
        t_idx = (c_grid - anchor_cn[:, None] - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
        d_shift = D_full.gather(1, t_idx)
        e_shift = eps_full.gather(1, t_idx)
        active = c_grid > cutoff_s[:, None]
        pred = hat_a_S[:, None] + torch.where(active, -d_shift + e_shift, 0.0)
        return {
            "pred": pred,
            "D_full": D_full,
            "eps_full": eps_full,
            "eps_raw": eps_raw,
            "r0": r0, "re": re, "rk": rk, "lam": lam, "kappa": kappa,
        }

    def forward(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        hat_a_S: torch.Tensor,
        anchor_cn: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_components(z_prefix, meta_emb, hat_a_S, anchor_cn, anchor_age, cutoff_s)["pred"]


# ---------------------------------------------------------------------------
# Phase 2A Four Arms: A0, A1, A2, A3
# ---------------------------------------------------------------------------

class A0B0FullBaseline(B0BatteryMFormerWrapper):
    """A0: Official BatteryMFormer (seed2024 Li_ion) with full convergence protocol tag."""

    FULL_CONVERGENCE_PROTOCOL = {
        "epochs": 60,
        "batch_size": 64,
        "lr": 1.5e-4,
        "lambda_recovery": 100.0,
        "lambda_mem": 10.0,
        "lambda_life_loss": 0.0,
    }


class _CleanBandBackboneBase(nn.Module):
    """Shared encoder scaffolding for A1, A2, A3 using Native Mamba2 only (NO E features)."""

    def __init__(self, seed: int = 42, use_phase_band_ssm: bool = False):
        super().__init__()
        self.use_phase_band_ssm = use_phase_band_ssm
        with isolated_cpu_seed(_seed(seed, "phase2a_common_backbone")):
            self.local_enc = FixedSOCBandLocalEncoder()
            self.band_embed = nn.Parameter(torch.empty(NUM_SOC_BANDS, WIDTH).normal_(std=0.02))
            self.band_agg = nn.Sequential(
                nn.Linear(NUM_SOC_BANDS * WIDTH + NUM_SOC_BANDS, WIDTH),
                nn.GELU(),
                nn.LayerNorm(WIDTH),
            )
            self.register_buffer("cycle_pos", sinusoid(PREFIX_LEN, WIDTH))
            self.history_blocks = nn.ModuleList([
                NativeResidualBlock(d_state=16, expand=2, headdim=16, dropout=0.1) for _ in range(2)
            ])
            self.history_norm = nn.LayerNorm(WIDTH)
            self.pool_proj = nn.Linear(2 * WIDTH, WIDTH)
            self.meta_enc = MetaEncoder()
            self.anchor_cal = CalibratedPhysicsAnchor()

    @staticmethod
    def _masked_mean_and_last(h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, L, D = h.shape
        w = valid.float()[..., None]
        mean_h = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        slots = torch.arange(L, device=h.device)[None, :].expand(B, -1)
        last_idx = torch.where(valid, slots, -1).max(dim=1).values
        last_h = h[torch.arange(B, device=h.device), last_idx.clamp_min(0)]
        last_h = torch.where((last_idx >= 0)[:, None], last_h, 0.0)
        return torch.cat([mean_h, last_h], dim=-1)

    def encode_band_trajectories(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return pre-fusion cross-cycle per-band states [B, L, 4, 64] & valid [B, L, 4] (A2 isolation)."""
        h_band, band_valid = self.local_enc(
            batch["R"], batch["R_mask"], batch["d"], batch["d_mask"], batch["cycle_valid_mask"]
        )
        B, L, M, D = h_band.shape
        hb = h_band + self.band_embed[None, None, :, :] + self.cycle_pos[None, :, None, :]
        hb = torch.where(band_valid[..., None], hb, 0.0)
        flat_h = hb.permute(0, 2, 1, 3).reshape(B * M, L, D)
        flat_v = band_valid.permute(0, 2, 1).reshape(B * M, L)
        for blk in self.history_blocks:
            flat_h = blk(flat_h, flat_v)
        flat_h = torch.where(flat_v[..., None], self.history_norm(flat_h), 0.0)
        return flat_h.reshape(B, M, L, D).permute(0, 2, 1, 3), band_valid

    def encode_prefix(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_phase_band_ssm:
            h_band, band_valid = self.local_enc(
                batch["R"], batch["R_mask"], batch["d"], batch["d_mask"], batch["cycle_valid_mask"]
            )
            hb = torch.where(band_valid[..., None], h_band + self.band_embed[None, None, :, :], 0.0)
            cyc_valid = band_valid.any(-1) & batch["cycle_valid_mask"]
            u_hist = self.band_agg(torch.cat([hb.flatten(2), band_valid.float()], dim=-1)) + self.cycle_pos[None]
            h = torch.where(cyc_valid[..., None], u_hist, 0.0)
            for blk in self.history_blocks:
                h = blk(h, cyc_valid)
            h = torch.where(cyc_valid[..., None], self.history_norm(h), 0.0)
            z_prefix = self.pool_proj(self._masked_mean_and_last(h, cyc_valid))
        else:
            h_hist_band, band_valid = self.encode_band_trajectories(batch)  # [B, L, 4, 64]
            B, L, M, D = h_hist_band.shape
            flat_h = h_hist_band.permute(0, 2, 1, 3).reshape(B * M, L, D)
            flat_v = band_valid.permute(0, 2, 1).reshape(B * M, L)
            z_b = self.pool_proj(self._masked_mean_and_last(flat_h, flat_v)).reshape(B, M, D)
            has_b = band_valid.any(dim=1)                                   # [B, 4]
            z_b = torch.where(has_b[..., None], z_b, 0.0)
            z_prefix = self.band_agg(torch.cat([z_b.flatten(1), has_b.float()], dim=-1))

        meta_emb = self.meta_enc(batch["qwen3_emb"], batch["static_meta"])
        hat_a_S, calib_obs = self.anchor_cal(
            z_prefix,
            meta_emb,
            batch["physics_anchor"],
            batch["anchor_valid"],
            batch["anchor_age"],
            batch["cutoff_s"],
        )
        return z_prefix, meta_emb, hat_a_S, calib_obs


class A1CleanBaseModel(_CleanBandBackboneBase):
    """A1: Clean-Base (aggregates M=4 SOC bands BEFORE single cross-cycle Native Mamba2 + DirectHead)."""

    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, use_phase_band_ssm=False)
        with isolated_cpu_seed(_seed(seed, "phase2a_direct_head")):
            self.head = DirectAnchoredTrajectoryHead()

    def forward(self, batch: Dict[str, Any], return_aux: bool = False):
        z_prefix, meta_emb, hat_a_S, calib_obs = self.encode_prefix(batch)
        pred = self.head(
            z_prefix, meta_emb, hat_a_S, batch["anchor_cn"], batch["anchor_age"], batch["cutoff_s"]
        )
        if return_aux:
            return pred, hat_a_S, calib_obs
        return pred


class A2PhaseBandMambaModel(_CleanBandBackboneBase):
    """A2: PhaseBand-Mamba (4 isolated band cross-cycle Native Mamba2s with shared weights -> fusion)."""

    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, use_phase_band_ssm=True)
        with isolated_cpu_seed(_seed(seed, "phase2a_direct_head")):
            self.head = DirectAnchoredTrajectoryHead()

    def forward(self, batch: Dict[str, Any], return_aux: bool = False):
        z_prefix, meta_emb, hat_a_S, calib_obs = self.encode_prefix(batch)
        pred = self.head(
            z_prefix, meta_emb, hat_a_S, batch["anchor_cn"], batch["anchor_age"], batch["cutoff_s"]
        )
        if return_aux:
            return pred, hat_a_S, calib_obs
        return pred


class A3CleanBaseAnalyticResModel(_CleanBandBackboneBase):
    """A3: Inherits exact A1 encoder, replaces DirectHead with compact AnalyticResidualHead."""

    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, use_phase_band_ssm=False)
        with isolated_cpu_seed(_seed(seed, "phase2a_analytic_head")):
            self.head = AnalyticResidualHead()

    def forward_components(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        z_prefix, meta_emb, hat_a_S, calib_obs = self.encode_prefix(batch)
        out = self.head.forward_components(
            z_prefix, meta_emb, hat_a_S, batch["anchor_cn"], batch["anchor_age"], batch["cutoff_s"]
        )
        out["hat_a_S"] = hat_a_S
        out["calib_obs"] = calib_obs
        return out

    def forward(self, batch: Dict[str, Any], return_aux: bool = False):
        out = self.forward_components(batch)
        if return_aux:
            return out["pred"], out["hat_a_S"], out["calib_obs"]
        return out["pred"]


def build_phase2a_arm(arm: str, seed: int = 42) -> nn.Module:
    if arm == "A0":
        return A0B0FullBaseline(seed=seed)
    if arm == "A1":
        return A1CleanBaseModel(seed=seed)
    if arm == "A2":
        return A2PhaseBandMambaModel(seed=seed)
    if arm == "A3":
        return A3CleanBaseAnalyticResModel(seed=seed)
    raise ValueError(f"Unknown Phase 2A arm: {arm!r}")
