"""Phase 2B four-arm models with Section 0 fixes:
- A0 (B0-Full): official 300-epoch / patience-30 / seed2024 Li_ion protocol.
- A1 (Clean-Base) & A2 (PhaseBand-Mamba): identical 842,670 params, unified origin_cn time origin.
- A3 (Analytic-Res): inverse-sigmoid physical bias init (r0=1e-4, re=0, rk=1e-4, lam=0.01, kappa=1000),
  ||eps||_inf <= 0.01, detached L2<=20% budget at ALL fixed horizons H in (100, 500, 1000, 5000),
  unified origin_cn time origin, and disable_residual switch for frozen-weight residual-off check.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
from torch import nn

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phaseband_mamba_phase2a.analytic import PARAM_BOUNDS, PARAM_NAMES, torch_degradation_integral
from scripts.phaseband_mamba_phase2a.models import (
    PHASE2A_ARMS,
    WIDTH,
    A0B0FullBaseline,
    DirectAnchoredTrajectoryHead,
    _CleanBandBackboneBase,
)
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

PHASE2B_ARMS = PHASE2A_ARMS
RESIDUAL_BUDGET_HORIZONS = (100, 500, 1000, 5000)

# Section 0.2 physically grounded initial analytic parameters (w = 100 fixed)
A3_ANALYTIC_INITS: Dict[str, float] = {
    "r0": 1e-4,
    "re": 0.0,
    "rk": 1e-4,
    "lam": 0.01,
    "kappa": 1000.0,
}


def _inverse_sigmoid_bias(target: float, lo: float, hi: float) -> float:
    p = (target - lo) / (hi - lo)
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return float(math.log(p / (1.0 - p)))


class UnifiedDirectTrajectoryHead(DirectAnchoredTrajectoryHead):
    """Uses unified origin_cn (anchor_cn if valid else cutoff_s) so pred[:, origin_cn-1] == hat_a_S."""

    def forward(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        hat_a_S: torch.Tensor,
        origin_cn: torch.Tensor,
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
        rel_delta = self.mlp(feat)
        c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]
        t_idx = (c_grid - origin_cn[:, None] - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
        shifted_delta = rel_delta.gather(1, t_idx)
        return hat_a_S[:, None] + torch.where(c_grid > cutoff_s[:, None], shifted_delta, 0.0)


class Phase2BAnalyticResidualHead(nn.Module):
    """Compact 5-param analytic integral + 64-knot residual head with multi-horizon L2 budget & physical init."""

    NUM_KNOTS = 64

    def __init__(self):
        super().__init__()
        in_dim = WIDTH + WIDTH + 3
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
            nn.init.normal_(self.analytic_mlp[-1].weight, std=1e-3)
            for idx, pname in enumerate(PARAM_NAMES):
                lo, hi = PARAM_BOUNDS[pname]
                self.analytic_mlp[-1].bias[idx] = _inverse_sigmoid_bias(A3_ANALYTIC_INITS[pname], lo, hi)
            nn.init.normal_(self.res_mlp[-1].weight, std=1e-3)
            self.res_mlp[-1].bias.zero_()

        t_grid = torch.arange(1, MAX_TARGET_LEN + 1, dtype=torch.float32)
        step = float(MAX_TARGET_LEN) / float(self.NUM_KNOTS)
        u = t_grid / step
        j0 = torch.floor(u).long().clamp(0, self.NUM_KNOTS - 1)
        w1 = u - j0.float()
        w0 = 1.0 - w1
        mat = torch.zeros((self.NUM_KNOTS, MAX_TARGET_LEN), dtype=torch.float32)
        h_idx = torch.arange(MAX_TARGET_LEN, dtype=torch.long)
        m0 = j0 >= 1
        mat[(j0[m0] - 1), h_idx[m0]] += w0[m0]
        j1 = j0 + 1
        m1 = j1 <= self.NUM_KNOTS
        mat[(j1[m1] - 1), h_idx[m1]] += w1[m1]
        self.register_buffer("interp_mat", mat)
        self.register_buffer("h_grid", t_grid[None, :])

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
        origin_cn: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
        *,
        disable_residual: bool = False,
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
        eps_interp = knots @ self.interp_mat                              # [B, 5000], eps(0)=0
        eps_raw = 0.01 * torch.tanh(eps_interp)                           # ||eps_raw||_inf <= 0.01

        # Enforce detached <= 20% L2 budget across ALL fixed cumulative horizons H in (100, 500, 1000, 5000)
        scales = []
        for h in RESIDUAL_BUDGET_HORIZONS:
            nd_h = D_full[:, :h].square().sum(dim=-1, keepdim=True).sqrt().detach()
            budget_h = 0.20 * nd_h + 1e-6
            ne_h = eps_raw[:, :h].square().sum(dim=-1, keepdim=True).sqrt() + 1e-8
            scales.append(torch.clamp(budget_h / ne_h, max=1.0))
        scale = torch.minimum(torch.minimum(scales[0], scales[1]), torch.minimum(scales[2], scales[3]))
        eps_full = torch.zeros_like(eps_raw) if disable_residual else (scale * eps_raw)

        c_grid = self.h_grid.long()
        t_idx = (c_grid - origin_cn[:, None] - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
        d_shift = D_full.gather(1, t_idx)
        e_shift = eps_full.gather(1, t_idx)
        active = c_grid > cutoff_s[:, None]
        pred = hat_a_S[:, None] + torch.where(active, -d_shift + e_shift, 0.0)
        return {
            "pred": pred,
            "D_full": D_full,
            "eps_full": eps_full,
            "eps_raw": eps_raw,
            "scale": scale,
            "r0": r0, "re": re, "rk": rk, "lam": lam, "kappa": kappa,
        }


class A0FullProtocolModel(A0B0FullBaseline):
    """A0: Restored official 300-epoch, patience-30, batch-128 (64x2 accum), CosineAnnealingLR protocol."""

    FULL_CONVERGENCE_PROTOCOL = {
        "max_epochs": 300,
        "patience": 30,
        "micro_batch_size": 64,
        "grad_accum_steps": 2,
        "effective_batch_size": 128,
        "lr": 1.5e-4,
        "weight_decay": 0.0,
        "lradj": "cosine_300_eta1e-8",
        "lambda_recovery": 100.0,
        "lambda_mem": 10.0,
        "lambda_life_loss": 0.0,
    }


class A1Phase2BModel(_CleanBandBackboneBase):
    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, use_phase_band_ssm=False)
        with isolated_cpu_seed(_seed(seed, "phase2a_direct_head")):
            self.head = UnifiedDirectTrajectoryHead()

    def forward(self, batch: Dict[str, Any], return_aux: bool = False):
        z_prefix, meta_emb, hat_a_S, calib_obs = self.encode_prefix(batch)
        pred = self.head(
            z_prefix, meta_emb, hat_a_S, batch["origin_cn"], batch["anchor_age"], batch["cutoff_s"]
        )
        if return_aux:
            return pred, hat_a_S, calib_obs
        return pred


class A2Phase2BModel(_CleanBandBackboneBase):
    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, use_phase_band_ssm=True)
        with isolated_cpu_seed(_seed(seed, "phase2a_direct_head")):
            self.head = UnifiedDirectTrajectoryHead()

    def forward(self, batch: Dict[str, Any], return_aux: bool = False):
        z_prefix, meta_emb, hat_a_S, calib_obs = self.encode_prefix(batch)
        pred = self.head(
            z_prefix, meta_emb, hat_a_S, batch["origin_cn"], batch["anchor_age"], batch["cutoff_s"]
        )
        if return_aux:
            return pred, hat_a_S, calib_obs
        return pred


class A3Phase2BModel(_CleanBandBackboneBase):
    def __init__(self, seed: int = 42):
        super().__init__(seed=seed, use_phase_band_ssm=False)
        with isolated_cpu_seed(_seed(seed, "phase2b_analytic_head")):
            self.head = Phase2BAnalyticResidualHead()

    def forward_components(self, batch: Dict[str, Any], *, disable_residual: bool = False) -> Dict[str, torch.Tensor]:
        z_prefix, meta_emb, hat_a_S, calib_obs = self.encode_prefix(batch)
        out = self.head.forward_components(
            z_prefix,
            meta_emb,
            hat_a_S,
            batch["origin_cn"],
            batch["anchor_age"],
            batch["cutoff_s"],
            disable_residual=disable_residual,
        )
        out["hat_a_S"] = hat_a_S
        out["calib_obs"] = calib_obs
        return out

    def forward(self, batch: Dict[str, Any], return_aux: bool = False, *, disable_residual: bool = False):
        out = self.forward_components(batch, disable_residual=disable_residual)
        if return_aux:
            return out["pred"], out["hat_a_S"], out["calib_obs"]
        return out["pred"]


def build_phase2b_arm(arm: str, seed: int = 42) -> nn.Module:
    if arm == "A0":
        return A0FullProtocolModel(seed=seed)
    if arm == "A1":
        return A1Phase2BModel(seed=seed)
    if arm == "A2":
        return A2Phase2BModel(seed=seed)
    if arm == "A3":
        return A3Phase2BModel(seed=seed)
    raise ValueError(f"Unknown Phase 2B arm: {arm!r}")
