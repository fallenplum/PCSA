"""Five-parameter analytic degradation rate & exact FP64 integral (w = 100 fixed).

Rate model:
    v(t) = r0 + re * exp(-lam * t) + rk * sigmoid((t - kappa) / w),  w = 100.0

Closed-form integral D(t) = \\int_0^t v(\\tau) d\\tau with D(0) = 0:
    D(t) = r0 * t
         + re * (1 - exp(-lam * t)) / lam             [stable expm1 + small-x Taylor]
         + rk * w * (softplus((t - kappa)/w) - softplus(-kappa/w))

No E features, no Mamba2 Δ/A/B/C modifications, and D(0) == 0 identically.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

ANALYTIC_W = 100.0

# Pre-locked Phase 2A bounds (strictly independent of validation fits)
PARAM_NAMES = ("r0", "re", "rk", "lam", "kappa")
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "r0": (0.0, 0.01),
    "re": (-0.02, 0.02),
    "rk": (0.0, 0.02),
    "lam": (0.002, 0.50),
    "kappa": (0.0, 5000.0),
}
PARAM_LOWER = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES], dtype=np.float64)
PARAM_UPPER = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES], dtype=np.float64)


# ---------------------------------------------------------------------------
# NumPy FP64 Implementation (CPU S3-P0 Oracle & Numerical Integration Checks)
# ---------------------------------------------------------------------------

def _np_stable_softplus_scalar(x: float) -> float:
    if x > 0.0:
        return x + float(np.log1p(np.exp(-x)))
    if x > -30.0:
        return float(np.log1p(np.exp(x)))
    if x > -700.0:
        return float(np.exp(x))
    return 0.0


def _np_stable_softplus_arr(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x64)
    pos = x64 > 0.0
    mid = (~pos) & (x64 > -30.0)
    tail = (~pos) & (~mid) & (x64 > -700.0)
    out[pos] = x64[pos] + np.log1p(np.exp(-x64[pos]))
    out[mid] = np.log1p(np.exp(x64[mid]))
    out[tail] = np.exp(x64[tail])
    return out


def _np_softplus_diff(x1: np.ndarray, x0: float) -> np.ndarray:
    """Compute softplus(x1) - softplus(x0) stably across all tail regimes (x1 >= x0)."""
    x1_64 = np.asarray(x1, dtype=np.float64)
    diff = np.empty_like(x1_64)
    both_tail = (x1_64 <= -30.0) & (x0 <= -30.0)
    if np.any(both_tail):
        x1t = np.maximum(x1_64[both_tail], -700.0)
        # exp(x1) - exp(x0) = exp(x1) * (-expm1(x0 - x1)) with x0 - x1 <= 0
        diff[both_tail] = np.exp(x1t) * (-np.expm1(x0 - x1t))
    not_tail = ~both_tail
    if np.any(not_tail):
        diff[not_tail] = _np_stable_softplus_arr(x1_64[not_tail]) - _np_stable_softplus_scalar(float(x0))
    return diff


def np_degradation_rate(
    t: np.ndarray,
    r0: float,
    re: float,
    rk: float,
    lam: float,
    kappa: float,
    w: float = ANALYTIC_W,
) -> np.ndarray:
    t64 = np.asarray(t, dtype=np.float64)
    arg = np.clip((t64 - kappa) / w, -700.0, 700.0)
    sig = np.where(arg >= 0.0, 1.0 / (1.0 + np.exp(-arg)), np.exp(arg) / (1.0 + np.exp(arg)))
    exp_term = np.exp(-np.clip(lam * t64, -700.0, 700.0))
    return r0 + re * exp_term + rk * sig


def np_degradation_integral(
    t: np.ndarray,
    r0: float,
    re: float,
    rk: float,
    lam: float,
    kappa: float,
    w: float = ANALYTIC_W,
) -> np.ndarray:
    t64 = np.asarray(t, dtype=np.float64)
    z = lam * t64
    small = np.abs(z) < 1e-7
    exp_int = np.empty_like(t64)
    exp_int[small] = t64[small] * (1.0 - 0.5 * z[small] + (z[small] ** 2) / 6.0)
    exp_int[~small] = -np.expm1(-np.minimum(z[~small], 700.0)) / lam

    x1 = (t64 - kappa) / w
    x0 = -kappa / w
    sig_int = w * _np_softplus_diff(x1, x0)
    ans = r0 * t64 + re * exp_int + rk * sig_int
    return np.where(t64 == 0.0, 0.0, ans)


# ---------------------------------------------------------------------------
# PyTorch FP64-Internal Closed-Form Integral (Gradient-Safe for Arm A3)
# ---------------------------------------------------------------------------

def _torch_stable_softplus(x: torch.Tensor) -> torch.Tensor:
    pos = x > 0.0
    mid = (~pos) & (x > -30.0)
    x_pos = x.clamp_min(0.0)
    x_mid = x.clamp(min=-30.0, max=0.0)
    x_tail = x.clamp(min=-700.0, max=-30.0)
    out_pos = x_pos + torch.log1p(torch.exp(-x_pos))
    out_mid = torch.log1p(torch.exp(x_mid))
    out_tail = torch.where(x > -700.0, torch.exp(x_tail), torch.zeros_like(x))
    return torch.where(pos, out_pos, torch.where(mid, out_mid, out_tail))


def torch_degradation_integral(
    t: torch.Tensor,
    r0: torch.Tensor,
    re: torch.Tensor,
    rk: torch.Tensor,
    lam: torch.Tensor,
    kappa: torch.Tensor,
    w: float = ANALYTIC_W,
) -> torch.Tensor:
    """Broadcast-capable FP64 closed-form integral D(t) guaranteeing D(0)=0 & finite grads."""
    t64 = t.to(torch.float64)
    r0_64 = r0.to(torch.float64)
    re_64 = re.to(torch.float64)
    rk_64 = rk.to(torch.float64)
    lam_64 = lam.to(torch.float64)
    kap_64 = kappa.to(torch.float64)

    z = lam_64 * t64
    small = z.abs() < 1e-7
    z_safe = torch.where(small, torch.ones_like(z), z).clamp_max(700.0)
    lam_safe = torch.where(small, torch.ones_like(lam_64), lam_64)
    exp_small = t64 * (1.0 - 0.5 * z + (z * z) / 6.0)
    exp_reg = -torch.expm1(-z_safe) / lam_safe
    exp_int = torch.where(small, exp_small, exp_reg)

    x1 = (t64 - kap_64) / w
    x0 = -kap_64 / w
    both_tail = (x1 <= -30.0) & (x0 <= -30.0)
    x1t = x1.clamp(min=-700.0, max=-30.0)
    tail_diff = torch.exp(x1t) * (-torch.expm1((x0 - x1).clamp(min=-700.0, max=0.0)))
    gen_diff = _torch_stable_softplus(x1) - _torch_stable_softplus(x0)
    sig_int = w * torch.where(both_tail, tail_diff, gen_diff)

    ans = r0_64 * t64 + re_64 * exp_int + rk_64 * sig_int
    return torch.where(t64 == 0.0, torch.zeros_like(ans), ans)
