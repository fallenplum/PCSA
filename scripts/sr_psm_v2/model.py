"""Unified SR-PSM V2 Model combining Module 1, Module 2, Direct Anchor Head, and Module 3."""
from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from . import common as c
from .dynamics import AutonomousDegradationDynamics
from .observer import TOKEN_DIM, V2IntraRecordEncoder
from .ssm import PhysicsNeuralSelectiveSSM


class SRPSMModel(nn.Module):
    """Self-Referenced Physics-Structured Selective SSM with Autonomous Degradation Dynamics.

    Arms:
      - V2-C1: bounded damage feedback disabled (a = 0)
      - V2-C2: bounded damage feedback enabled (a >= 0)
    Both arms share identical initialization, architecture, Anchor head, and training loss.
    """

    def __init__(
        self,
        arm: str,
        calibration: Mapping[str, Any],
        *,
        seed: int = 2024,
        max_substep_cycles: int = c.DEFAULT_MAX_SUBSTEP_CYCLES,
    ) -> None:
        super().__init__()
        if arm not in c.NEW_ARMS:
            raise ValueError(f"SRPSMModel requires arm in {c.NEW_ARMS}, got {arm!r}")
        self.arm = str(arm)
        self.seed = int(seed)
        self.enable_damage_feedback = arm == "V2-C2"

        # Module 1: Self-referenced 1st-order polarization observer & record encoder
        self.intra_encoder = V2IntraRecordEncoder(calibration, init_seed=self.seed)
        # Module 2: Physics-neural partitioned selective SSM (Mamba-inspired)
        self.module2 = PhysicsNeuralSelectiveSSM(init_seed=self.seed)

        # Direct K100 Anchor Head (Route-10 style 128 -> 64 -> 1 + lightweight state bridge, no <=1 clamp)
        self.state_to_anchor = nn.Linear(c.STATE_TOTAL_DIM, 128)
        m_r3._init_linear(self.state_to_anchor, m_r3._derive_seed(self.seed, "v2_anchor.state_bridge"))
        self.anchor_mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        m_r3._init_sequential(self.anchor_mlp, self.seed, "v2_anchor.mlp")

        # Module 3: Autonomous degradation dynamics
        self.dynamics = AutonomousDegradationDynamics(
            enable_damage_feedback=self.enable_damage_feedback,
            max_substep_cycles=max_substep_cycles,
            init_seed=self.seed,
        )

    @staticmethod
    def _summarize_tokens(tokens: torch.Tensor, record_valid: torch.Tensor) -> torch.Tensor:
        return m_r3.FutureReadoutHead.summarize(tokens, record_valid)  # [B, 128]

    def encode_records(self, forward_inputs: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        return self.intra_encoder(forward_inputs)

    @staticmethod
    def slice_prefix_inputs(forward_inputs: Mapping[str, torch.Tensor], cutoff: int) -> Dict[str, torch.Tensor]:
        rec_keys = set(obs_r2.RECORD_AXIS_KEYS)
        out: Dict[str, torch.Tensor] = {}
        for k, v in forward_inputs.items():
            out[k] = v[:, :cutoff] if k in rec_keys else v
        return out

    def forecast_from_encoded(
        self,
        encoded: Mapping[str, Any],
        forward_inputs: Mapping[str, torch.Tensor],
        cutoff: int,
        *,
        override_m_Q_mask: torch.Tensor | None = None,
        override_a_zero: bool = False,
        override_beta_zero: bool = False,
        use_sequential_scan: bool = False,
        custom_max_substep_cycles: int | None = None,
    ) -> Dict[str, Any]:
        tokens_k = encoded["tokens"][:, :cutoff]
        rv_k = encoded["record_valid"][:, :cutoff]
        obs_sum_k = encoded["obs_summary12"][:, :cutoff]
        prefix_inputs = self.slice_prefix_inputs(forward_inputs, cutoff)

        ssm_out = self.module2(
            tokens_k,
            rv_k,
            obs_sum_k,
            prefix_inputs,
            override_m_Q_mask=override_m_Q_mask,
            use_sequential_scan=use_sequential_scan,
        )
        summary_tokens = self._summarize_tokens(tokens_k, rv_k)  # [B, 128]
        anchor_in = summary_tokens + self.state_to_anchor(ssm_out["h_last"])
        anchor_encoded = self.anchor_mlp(anchor_in).squeeze(-1)  # [B]
        anchor_native = c.NATIVE_SOH_OFFSET + c.NATIVE_SOH_SCALE * anchor_encoded

        dyn_out = self.dynamics(
            ssm_out["h_last"],
            summary_tokens,
            anchor_native,
            cutoff=cutoff,
            override_a_zero=override_a_zero,
            override_beta_zero=override_beta_zero,
            custom_max_substep_cycles=custom_max_substep_cycles,
        )

        return {
            "anchor": anchor_encoded,
            "anchor_native": anchor_native,
            "queries": dyn_out["queries"],
            "soh_native_queries": dyn_out["soh_native_queries"],
            "ssm_out": ssm_out,
            "dyn_out": dyn_out,
            "summary_tokens": summary_tokens,
        }

    def forward(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
        cutoff: int | None = None,
        *,
        override_m_Q_mask: torch.Tensor | None = None,
        override_a_zero: bool = False,
        override_beta_zero: bool = False,
        use_sequential_scan: bool = False,
        custom_max_substep_cycles: int | None = None,
    ) -> Dict[str, Any]:
        k = int(forward_inputs["q"].shape[1])
        use_k = k if cutoff is None else int(cutoff)
        if use_k > k:
            raise ValueError(f"Requested cutoff {use_k} > input record length {k}")
        enc = self.encode_records(self.slice_prefix_inputs(forward_inputs, use_k) if use_k != k else forward_inputs)
        fc = self.forecast_from_encoded(
            enc,
            forward_inputs,
            use_k,
            override_m_Q_mask=override_m_Q_mask,
            override_a_zero=override_a_zero,
            override_beta_zero=override_beta_zero,
            use_sequential_scan=use_sequential_scan,
            custom_max_substep_cycles=custom_max_substep_cycles,
        )
        return {
            **fc,
            "V_prior": enc["V_prior"],
            "tokens": enc["tokens"],
            "record_valid": enc["record_valid"],
            "obs_summary12": enc["obs_summary12"],
            "obs_out": enc["obs_out"],
        }

    def parameter_breakdown(self) -> Dict[str, Any]:
        groups = {
            "module1_observer": sum(p.numel() for p in self.intra_encoder.observer.parameters() if p.requires_grad),
            "module1_point_mlp": sum(p.numel() for p in self.intra_encoder.point_mlp.parameters() if p.requires_grad),
            "module1_record_proj": sum(p.numel() for p in self.intra_encoder.record_proj.parameters() if p.requires_grad),
            "module2_ssm": sum(p.numel() for p in self.module2.parameters() if p.requires_grad),
            "anchor_head": sum(p.numel() for p in self.state_to_anchor.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.anchor_mlp.parameters() if p.requires_grad),
            "module3_dynamics": sum(p.numel() for p in self.dynamics.parameters() if p.requires_grad),
        }
        total = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        if sum(groups.values()) != total:
            raise RuntimeError("Parameter group sum mismatch")

        # Count structurally disconnected weights/biases in V2-C1:
        # dynamics.param_mlp.2.{weight,bias} rows [1, 2, 3, 21..36] (total 19 output units * (64 + 1 bias) = 1235)
        disconnected_slices = [1, 2, 3] + list(range(5 + c.STATE_Z_DIM, 5 + 2 * c.STATE_Z_DIM))
        if self.enable_damage_feedback:
            disconnected_count = 0
            disconnected_desc = "none (all output heads active)"
        else:
            # 19 output rows in final Linear(64, 37) + bias entries
            disconnected_count = int(len(disconnected_slices) * (64 + 1))
            disconnected_desc = "dynamics.param_mlp.2 rows [a, D_c, w, beta[0..15]] (19 * 65 = 1235 scalars structurally unused because a=0)"
        return {
            "arm": self.arm,
            "total_params": total,
            "active_trainable_params": total - disconnected_count,
            "disconnected_params": disconnected_count,
            "disconnected_desc": disconnected_desc,
            "by_module": groups,
        }
