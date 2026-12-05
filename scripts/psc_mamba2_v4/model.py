"""Unified 5-arm model family sharing Vanilla-Mamba2-Flow backbone and Future Flow head (Sections 2 & 7)."""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow
from scripts.signal_only_4lodo_epo.model import _seed
from scripts.state_dynamics_shared_flow.model import flow
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from . import common as c
from .ssm import (
    CrossCycleRelaxationBlock,
    FixedSpectrumRelaxationMamba2,
    UnitGainLearnableMamba2,
)


class PSCMamba2V4Model(PooledStateDynamicsFlow):
    """Unified builder/model supporting M0, M1-G, M2-Const, M2-Learned, and M2-Physics.

    Preserves 100% of Vanilla-Mamba2-Flow's local encoder, cycle projection, pooling,
    anchor head, 16D analytical bounded diagonal flow, and future decoder.
    """

    def __init__(self, arm: str, seed: int = 2024, *, m1g_obs_scale: float = 1.0) -> None:
        if arm not in c.ARMS:
            raise ValueError(f"Unregistered arm {arm!r}; expected one of {c.ARMS}")
        super().__init__(backbone="M", seed=int(seed), require_canonical=False)
        self.arm = arm
        self.seed_id = int(seed)

        if arm == "M0":
            return

        # Remove M0's condition_blocks before constructing new cross-cycle blocks
        del self.condition_blocks

        with isolated_cpu_seed(_seed(int(seed), "psc_v4_phys_obs_proj")):
            self.phys_obs_proj = nn.Sequential(
                nn.Linear(c.OBS_DIM, 32),
                nn.GELU(),
                nn.Linear(32, 64),
            )

        if arm == "M1-G":
            with isolated_cpu_seed(_seed(int(seed), "psc_v4_m1g_blocks")):
                self.condition_blocks = nn.ModuleList(
                    [
                        CrossCycleRelaxationBlock(UnitGainLearnableMamba2(obs_scale=m1g_obs_scale)),
                        CrossCycleRelaxationBlock(UnitGainLearnableMamba2(obs_scale=m1g_obs_scale)),
                    ]
                )
        else:
            with isolated_cpu_seed(_seed(int(seed), "psc_v4_m2_blocks")):
                self.condition_blocks = nn.ModuleList(
                    [
                        CrossCycleRelaxationBlock(FixedSpectrumRelaxationMamba2()),
                        CrossCycleRelaxationBlock(FixedSpectrumRelaxationMamba2()),
                    ]
                )

        if arm == "M2-Learned":
            with isolated_cpu_seed(_seed(int(seed), "psc_v4_clock_mlp")):
                self.clock_mlp = nn.Sequential(
                    nn.Linear(c.OBS_DIM, 32),
                    nn.GELU(),
                    nn.Linear(32, 1),
                )
                with torch.no_grad():
                    nn.init.normal_(self.clock_mlp[-1].weight, std=0.02)
                    # sigmoid(-ln(2)) = 1/3 -> 3*sigmoid(...) = 1.0
                    self.clock_mlp[-1].bias.fill_(-math.log(2.0))

    def _resolve_delta(
        self,
        A_cut: torch.Tensor,
        valid: torch.Tensor,
        m_rec_cut: torch.Tensor,
        m_bal_cut: torch.Tensor,
        delta_phys_cut: Optional[torch.Tensor],
        delta_override: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if self.arm in ("M0", "M1-G"):
            return None
        if delta_override is not None:
            return torch.where(valid, delta_override.to(A_cut.dtype), 0.0)
        if self.arm == "M2-Const":
            return torch.where(valid & m_rec_cut, 1.0, 0.0).to(A_cut.dtype)
        if self.arm == "M2-Physics":
            if delta_phys_cut is None:
                raise ValueError("M2-Physics requires physical Delta input")
            return torch.where(valid, delta_phys_cut.to(A_cut.dtype), 0.0)
        if self.arm == "M2-Learned":
            raw_delta = 3.0 * torch.sigmoid(self.clock_mlp(A_cut).squeeze(-1))
            # Apply missing and uncomputable-throughput fallback rule matching M2-Physics
            delta = torch.where(~(valid & m_rec_cut), 0.0, torch.where(m_bal_cut, raw_delta, 1.0))
            return delta
        raise RuntimeError(f"Unhandled arm {self.arm}")

    def infer_v4(
        self,
        raw: torch.Tensor,
        point_mask: torch.Tensor,
        cutoff: int = 100,
        *,
        A_k: Optional[torch.Tensor] = None,
        m_rec: Optional[torch.Tensor] = None,
        m_bal: Optional[torch.Tensor] = None,
        delta_phys: Optional[torch.Tensor] = None,
        delta_override: Optional[torch.Tensor] = None,
        half_life_perm: Optional[torch.Tensor] = None,
        head_state_mask: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, Any]]:
        if cutoff not in c.CUTOFFS:
            raise ValueError(f"Unregistered cutoff {cutoff}")
        e, valid, _ = self.local_encode(raw, point_mask, cutoff)

        if self.arm == "M0":
            x = torch.where(valid[..., None], e + self.record_position[None, :cutoff], 0.0)
            block_diags = []
            for block in self.condition_blocks:
                if not return_diagnostics:
                    x = block(x, valid)
                else:
                    # Capture StandardBlock dense internals cleanly
                    val_in = torch.where(valid[..., None], x, 0.0)
                    mixer = block.mixer
                    u_m = torch.where(valid[..., None], block.norm(val_in), 0.0)
                    z_m, xbc_m, dt_m = torch.split(
                        mixer.in_proj(u_m), [mixer.d_inner, mixer.d_inner + 2 * mixer.d_state, mixer.nheads], -1
                    )
                    xbc_m = torch.nn.functional.silu(
                        mixer.conv1d(xbc_m.transpose(1, 2))[:, :, : u_m.shape[1]].transpose(1, 2)
                    )
                    xbc_m = torch.where(valid[..., None], xbc_m, 0.0)
                    xm, Bm, Cm = torch.split(xbc_m, [mixer.d_inner, mixer.d_state, mixer.d_state], -1)
                    acc = torch.float64 if xm.dtype == torch.float64 else torch.float32
                    dm = torch.where(valid[..., None], torch.nn.functional.softplus(dt_m.to(acc) + mixer.dt_bias.to(acc)), 0.0)
                    Am = -mixer.A_log.to(acc).exp()
                    # Explicit serial M0 SSM for diag norms (no grad needed)
                    with torch.no_grad():
                        xh = xm.reshape(*xm.shape[:2], mixer.nheads, mixer.headdim).to(acc)
                        H = xh.new_zeros(len(xh), mixer.nheads, mixer.headdim, mixer.d_state)
                        y_ssm_l, st_l, wr_l = [], [], []
                        for t in range(xh.shape[1]):
                            a_t = torch.exp(dm[:, t] * Am[None, :])
                            wr_t = dm[:, t, :, None, None] * (xh[:, t, :, :, None] * Bm[:, t, None, None, :].to(acc))
                            H = a_t[..., None, None] * H + wr_t
                            y_ssm_l.append((H * Cm[:, t, None, None, :].to(acc)).sum(-1))
                            st_l.append(H)
                            wr_l.append(wr_t)
                        y_ssm_t = torch.stack(y_ssm_l, 1)
                        y_d_t = xh * mixer.D.to(acc)[None, None, :, None]
                    block_diags.append(
                        {
                            "x": xh,
                            "B": Bm,
                            "C": Cm,
                            "delta": dm,
                            "lam": -Am,
                            "g": dm,  # M0 raw write coefficient is dt
                            "states": torch.stack(st_l, 1),
                            "y_ssm": y_ssm_t,
                            "y_D": y_d_t,
                            "write_terms": torch.stack(wr_l, 1),
                            "residual_in": val_in,
                        }
                    )
                    x = block(x, valid)
            delta_used = None
        else:
            if A_k is None or m_rec is None or m_bal is None:
                raise ValueError(f"{self.arm} requires A_k, m_rec, and m_bal inputs")
            A_cut = A_k[:, :cutoff].to(e.dtype)
            m_rec_cut = m_rec[:, :cutoff]
            m_bal_cut = m_bal[:, :cutoff]
            delta_phys_cut = delta_phys[:, :cutoff] if delta_phys is not None else None
            delta_over_cut = delta_override[:, :cutoff] if delta_override is not None else None

            obs_emb = self.phys_obs_proj(A_cut)
            x = torch.where(valid[..., None], e + obs_emb + self.record_position[None, :cutoff], 0.0)
            delta_used = self._resolve_delta(A_cut, valid, m_rec_cut, m_bal_cut, delta_phys_cut, delta_over_cut)

            block_diags = []
            for block in self.condition_blocks:
                x, bdiag = block(
                    x,
                    valid,
                    delta_used,
                    half_life_perm=half_life_perm,
                    head_state_mask=head_state_mask,
                    return_diagnostics=return_diagnostics,
                )
                if bdiag is not None:
                    block_diags.append(bdiag)

        x = torch.where(valid[..., None], self.condition_norm(x), 0.0)
        mean = x.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=x.device)[None], -1).max(-1).values
        last = x[torch.arange(len(x), device=x.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.0)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        future_theta = self.generator_f(condition)
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)

        ctx: Dict[str, Any] = {
            "c": condition,
            "theta_f": future_theta,
            "valid": valid,
            "state": state,
            "summary": summary,
            "delta_used": delta_used,
        }
        if return_diagnostics:
            ctx["block_diags"] = block_diags
        return state, anchor, future_theta, ctx

    def forward(
        self,
        raw: torch.Tensor,
        point_mask: torch.Tensor,
        query_records: Optional[torch.Tensor] = None,
        cutoff: int = 100,
        return_context: bool = False,
        *,
        A_k: Optional[torch.Tensor] = None,
        m_rec: Optional[torch.Tensor] = None,
        m_bal: Optional[torch.Tensor] = None,
        delta_phys: Optional[torch.Tensor] = None,
        delta_override: Optional[torch.Tensor] = None,
        half_life_perm: Optional[torch.Tensor] = None,
        head_state_mask: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        state, anchor, theta, context = self.infer_v4(
            raw,
            point_mask,
            cutoff=cutoff,
            A_k=A_k,
            m_rec=m_rec,
            m_bal=m_bal,
            delta_phys=delta_phys,
            delta_override=delta_override,
            half_life_perm=half_life_perm,
            head_state_mask=head_state_mask,
            return_diagnostics=return_diagnostics,
        )
        q = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all()) or not bool((q >= cutoff).all()):
            raise ValueError("KNOWN_FUTURE_QUERY_REQUIRED")
        tau = (q.to(raw.dtype) - float(cutoff)) / 1000.0
        future = flow(state[:, None], tau[None, :, None], (theta[0][:, None], theta[1][:, None]))
        correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
        correction = torch.where((q == cutoff)[None], 0.0, correction)
        prediction = anchor[:, None] + correction
        result: Dict[str, Any] = {"queries": prediction, "anchor": anchor}
        if return_context or return_diagnostics:
            result["context"] = dict(context, future=future)
        return result


def build_model(arm: str, seed: int = 2024, *, m1g_obs_scale: float = 1.0) -> Tuple[PSCMamba2V4Model, Dict[str, Any]]:
    model = PSCMamba2V4Model(arm=arm, seed=int(seed), m1g_obs_scale=m1g_obs_scale)
    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "arm": arm,
        "seed": int(seed),
        "parameters": int(total_params),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "initial_state_sha256": c.model_state_sha256(model),
        "m1g_obs_scale": float(m1g_obs_scale),
        "half_lives": list(c.HALF_LIVES) if arm.startswith("M2") else None,
        "obs_dim": 0 if arm == "M0" else c.OBS_DIM,
    }
    return model, meta


def extract_model_inputs(
    pack: Mapping[str, np.ndarray],
    obs_pack: Mapping[str, np.ndarray] | None,
    indices: slice | np.ndarray,
    device: torch.device | str,
    *,
    arm: str,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {
        "raw": torch.as_tensor(np.ascontiguousarray(pack["raw"][indices]), dtype=torch.float32, device=device),
        "point_mask": torch.as_tensor(np.ascontiguousarray(pack["point_mask"][indices]), dtype=torch.bool, device=device),
    }
    if arm != "M0":
        assert obs_pack is not None
        out["A_k"] = torch.as_tensor(np.ascontiguousarray(obs_pack["A_k"][indices]), dtype=torch.float32, device=device)
        out["m_rec"] = torch.as_tensor(np.ascontiguousarray(obs_pack["m_rec"][indices]), dtype=torch.bool, device=device)
        out["m_bal"] = torch.as_tensor(np.ascontiguousarray(obs_pack["m_bal"][indices]), dtype=torch.bool, device=device)
        if arm == "M2-Physics":
            out["delta_phys"] = torch.as_tensor(
                np.ascontiguousarray(obs_pack["Delta"][indices]), dtype=torch.float32, device=device
            )
    return out
