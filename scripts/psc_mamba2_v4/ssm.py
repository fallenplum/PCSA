"""Unit-static-gain multi-scale relaxation kernels and Mamba2 cross-cycle blocks (Section 5)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from src.models.battery_mamba_prefix_future.model import GatedRMSNorm
from . import common as c


def dense_unit_gain_ssd(
    x: torch.Tensor,
    delta: torch.Tensor,
    lam: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    *,
    head_state_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact causal O(L^2) dense SSD for unit-static-gain exponential relaxation.

    Recurrence:
        L[k, h] = -lam[h] * delta[k, h] <= 0
        a[k, h] = exp(L[k, h]), g[k, h] = -expm1(L[k, h])
        H[k, h] = a[k, h] * H[k-1, h] + g[k, h] * (x[k, h] @ B[k].T)
        y[k, h] = H[k, h] @ C[k] + D[h] * x[k, h]

    Dense weight for i <= k:
        W[k, i, h] = g[i, h] * exp(sum_{j=i+1..k} L[j, h])
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_f = x.to(acc)
        delta_f = delta.to(acc)
        lam_f = lam.to(acc)
        B_f = B.to(acc)
        C_f = C.to(acc)
        D_f = D.to(acc)

        L = -delta_f * lam_f[None, None, :]  # [B, L, H], <= 0
        g = -torch.expm1(L)  # [B, L, H], in [0, 1)

        cumL = L.permute(0, 2, 1).cumsum(dim=-1)  # [B, H, L]
        log_decay = cumL[:, :, :, None] - cumL[:, :, None, :]  # [B, H, L, L]
        causal = torch.ones(x_f.shape[1], x_f.shape[1], device=x.device, dtype=torch.bool).tril()
        decay = torch.exp(log_decay.masked_fill(~causal, -torch.inf))  # [B, H, L, L]
        bc = C_f @ B_f.transpose(1, 2)  # [B, L, L]
        weights = decay * bc[:, None, :, :]  # [B, H, L, L]
        write = (x_f * g[..., None]).permute(0, 2, 1, 3)  # [B, H, L, P]
        y_ssm = (weights @ write).permute(0, 2, 1, 3)  # [B, L, H, P]

        if head_state_mask is not None:
            y_ssm = y_ssm * head_state_mask.to(acc)[None, None, :, None]

        y = y_ssm + x_f * D_f[None, None, :, None]
        return y.to(x.dtype)


def serial_unit_gain_ssd(
    x: torch.Tensor,
    delta: torch.Tensor,
    lam: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    *,
    head_state_mask: Optional[torch.Tensor] = None,
    return_states: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Explicit step-by-step recurrence matching dense_unit_gain_ssd exactly."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_f = x.to(acc)
        delta_f = delta.to(acc)
        lam_f = lam.to(acc)
        B_f = B.to(acc)
        C_f = C.to(acc)
        D_f = D.to(acc)

        bsz, seqlen, nheads, headdim = x_f.shape
        d_state = B_f.shape[-1]
        H = x_f.new_zeros(bsz, nheads, headdim, d_state)
        out = []
        states = []
        y_ssm_list = []
        a_list = []
        g_list = []
        write_list = []

        hm = head_state_mask.to(acc)[None, :, None] if head_state_mask is not None else None
        for t in range(seqlen):
            L_t = -delta_f[:, t, :] * lam_f[None, :]
            a_t = torch.exp(L_t)
            g_t = -torch.expm1(L_t)
            u_t = x_f[:, t, :, :, None] * B_f[:, t, None, None, :]
            H = a_t[..., None, None] * H + g_t[..., None, None] * u_t
            y_ssm_t = (H * C_f[:, t, None, None, :]).sum(dim=-1)
            if hm is not None:
                y_ssm_t = y_ssm_t * hm
            y_t = y_ssm_t + x_f[:, t] * D_f[None, :, None]
            out.append(y_t)
            if return_states:
                states.append(H)
                y_ssm_list.append(y_ssm_t)
                a_list.append(a_t)
                g_list.append(g_t)
                write_list.append(g_t[..., None, None] * u_t)

        y = torch.stack(out, dim=1).to(x.dtype)
        if not return_states:
            return y, None
        diag = {
            "states": torch.stack(states, dim=1),  # [B, L, H, P, N]
            "y_ssm": torch.stack(y_ssm_list, dim=1),  # [B, L, H, P]
            "y_D": x_f * D_f[None, None, :, None],
            "a": torch.stack(a_list, dim=1),
            "g": torch.stack(g_list, dim=1),
            "write_terms": torch.stack(write_list, dim=1),
        }
        return y, diag


class UnitGainLearnableMamba2(nn.Module):
    """M1-G mixer: DenseMamba2 geometry/parameterization with unit-static-gain exponential write."""

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 16,
        obs_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.headdim = headdim
        if self.d_inner % headdim != 0:
            raise ValueError("d_inner must divide headdim")
        self.nheads = self.d_inner // headdim
        self.obs_scale = float(obs_scale)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        channels = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(channels, channels, d_conv, padding=d_conv - 1, groups=channels, bias=True)

        dt = torch.exp(torch.rand(self.nheads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads, dtype=torch.float32).uniform_(1.0, 16.0).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = GatedRMSNorm(self.d_inner, eps=1e-5)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(
        self,
        u: torch.Tensor,
        valid: torch.Tensor,
        delta_scalar: Optional[torch.Tensor] = None,
        *,
        half_life_perm: Optional[torch.Tensor] = None,
        head_state_mask: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        u = torch.where(valid[..., None], u, 0.0)
        z, xbc, dt = torch.split(self.in_proj(u), [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, : u.shape[1]].transpose(1, 2))
        xbc = torch.where(valid[..., None], xbc, 0.0)
        x, B, C = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], -1)

        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(acc) + self.dt_bias.to(acc)), 0.0)
        lam = self.A_log.to(acc).exp()
        x_h = x.reshape(*x.shape[:2], self.nheads, self.headdim)

        y_dense = dense_unit_gain_ssd(x_h, delta, lam, B, C, self.D, head_state_mask=head_state_mask)
        result = self.out_proj(self.norm(y_dense.reshape(*x.shape[:2], self.d_inner).to(x.dtype), z))
        result = torch.where(valid[..., None], result, 0.0)

        if not return_diagnostics:
            return result, None

        with torch.no_grad():
            _, s_diag = serial_unit_gain_ssd(x_h, delta, lam, B, C, self.D, head_state_mask=head_state_mask, return_states=True)
        assert s_diag is not None
        diag = {
            "x": x_h,
            "B": B,
            "C": C,
            "z": z,
            "delta": delta,
            "lam": lam,
            **s_diag,
        }
        return result, diag


class FixedSpectrumRelaxationMamba2(nn.Module):
    """M2 mixer: fixed log-spaced half-life relaxation spectrum [2..256] driven by shared scalar clock."""

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 16,
        half_lives: Tuple[float, ...] = c.HALF_LIVES,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.headdim = headdim
        if self.d_inner % headdim != 0:
            raise ValueError("d_inner must divide headdim")
        self.nheads = self.d_inner // headdim
        if len(half_lives) != self.nheads:
            raise ValueError(f"Expected {self.nheads} half_lives, got {len(half_lives)}")

        self.register_buffer("half_lives", torch.tensor(half_lives, dtype=torch.float32))
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state, bias=False)
        channels = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(channels, channels, d_conv, padding=d_conv - 1, groups=channels, bias=True)
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = GatedRMSNorm(self.d_inner, eps=1e-5)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(
        self,
        u: torch.Tensor,
        valid: torch.Tensor,
        delta_scalar: torch.Tensor,
        *,
        half_life_perm: Optional[torch.Tensor] = None,
        head_state_mask: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if delta_scalar.shape != u.shape[:2]:
            raise ValueError(f"delta_scalar shape {delta_scalar.shape} != {u.shape[:2]}")
        u = torch.where(valid[..., None], u, 0.0)
        z, xbc = torch.split(self.in_proj(u), [self.d_inner, self.d_inner + 2 * self.d_state], -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, : u.shape[1]].transpose(1, 2))
        xbc = torch.where(valid[..., None], xbc, 0.0)
        x, B, C = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], -1)

        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta_m = torch.where(valid, delta_scalar.to(acc).clamp_min(0.0), 0.0)
        delta = delta_m[..., None].expand(-1, -1, self.nheads)
        hl = self.half_lives if half_life_perm is None else self.half_lives[half_life_perm]
        lam = math.log(2.0) / hl.to(acc)
        x_h = x.reshape(*x.shape[:2], self.nheads, self.headdim)

        y_dense = dense_unit_gain_ssd(x_h, delta, lam, B, C, self.D, head_state_mask=head_state_mask)
        result = self.out_proj(self.norm(y_dense.reshape(*x.shape[:2], self.d_inner).to(x.dtype), z))
        result = torch.where(valid[..., None], result, 0.0)

        if not return_diagnostics:
            return result, None

        with torch.no_grad():
            _, s_diag = serial_unit_gain_ssd(x_h, delta, lam, B, C, self.D, head_state_mask=head_state_mask, return_states=True)
        assert s_diag is not None
        diag = {
            "x": x_h,
            "B": B,
            "C": C,
            "z": z,
            "delta": delta,
            "lam": lam,
            **s_diag,
        }
        return result, diag


class CrossCycleRelaxationBlock(nn.Module):
    """Pre-norm residual cross-cycle mixer matching StandardBlock masking and dropout."""

    def __init__(self, mixer: nn.Module, width: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mixer = mixer
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        value: torch.Tensor,
        valid: torch.Tensor,
        delta_scalar: Optional[torch.Tensor] = None,
        *,
        half_life_perm: Optional[torch.Tensor] = None,
        head_state_mask: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        value = torch.where(valid[..., None], value, 0.0)
        mixed, diag = self.mixer(
            self.norm(value),
            valid,
            delta_scalar,
            half_life_perm=half_life_perm,
            head_state_mask=head_state_mask,
            return_diagnostics=return_diagnostics,
        )
        out = torch.where(valid[..., None], value + self.dropout(mixed), 0.0)
        if diag is not None:
            diag["residual_in"] = value
            diag["residual_added"] = mixed
        return out, diag
