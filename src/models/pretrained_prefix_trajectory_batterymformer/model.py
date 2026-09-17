from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models.hyper_degradation_batterymformer.model import (
    HyperLowRankExtrapolation,
    Model as HyperModel,
)
from src.models.prefix_trajectory_pretraining import PrefixTrajectoryPredictor


class PretrainedTrajectoryExtrapolation(HyperLowRankExtrapolation):
    """Fuse a source-pretrained trajectory hypothesis with an exact-zero gate."""

    def __init__(self, base_head: nn.Linear, configs) -> None:
        super().__init__(
            base_head,
            configs.d_llm,
            configs.hyper_adapter_rank,
            configs.hyper_adapter_experts,
            configs.hyper_adapter_hidden,
            configs.hyper_adapter_top_k,
            configs.hyper_adapter_dropout,
        )
        self.trajectory_branch = PrefixTrajectoryPredictor(
            pred_len=configs.pred_len,
            dropout=configs.hyper_adapter_dropout,
        )
        checkpoint = torch.load(
            Path(configs.prefix_trajectory_pretrain_checkpoint),
            map_location="cpu",
            weights_only=False,
        )
        self.trajectory_branch.load_state_dict(checkpoint["state_dict"])
        for parameter in self.trajectory_branch.parameters():
            parameter.requires_grad = False
        self.trajectory_gate = nn.Parameter(
            torch.zeros(configs.prefix_trajectory_gate_points)
        )
        self.max_blend = float(configs.prefix_trajectory_max_blend)
        self.source_eol_threshold = float(
            configs.prefix_trajectory_source_eol_threshold
        )
        self.target_eol_threshold = float(configs.eol_threshold)
        self._raw_curves: torch.Tensor | None = None
        self._raw_mask: torch.Tensor | None = None
        self.last_trajectory_gate: torch.Tensor | None = None
        self.last_pretrained_trajectory: torch.Tensor | None = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.trajectory_branch.eval()
        return self

    def set_raw_context(self, curves: torch.Tensor, mask: torch.Tensor) -> None:
        self._raw_curves = curves
        self._raw_mask = mask

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self._raw_curves is None or self._raw_mask is None:
            raise RuntimeError("Raw curve context was not set")
        adapted = self.adapt_latent(latent)
        base = F.linear(adapted, self.weight, self.bias)
        with torch.no_grad():
            pretrained = self.trajectory_branch.predict_trajectory(
                self._raw_curves, self._raw_mask
            )
            pretrained_real = (
                pretrained * (1.0 - self.source_eol_threshold)
                + self.source_eol_threshold
            )
            pretrained = (
                pretrained_real - self.target_eol_threshold
            ) / (1.0 - self.target_eol_threshold)
        gate = F.interpolate(
            self.trajectory_gate.reshape(1, 1, -1),
            size=self.out_features,
            mode="linear",
            align_corners=True,
        ).reshape(-1)
        gate = self.max_blend * torch.tanh(gate)
        self.last_trajectory_gate = gate.detach()
        self.last_pretrained_trajectory = pretrained.detach()
        return base + gate.unsqueeze(0) * (pretrained - base)


class Model(HyperModel):
    """BatteryMFormer with source-pretrained end-to-end prefix trajectory prior."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        previous = self.output_extrapolation
        base = nn.Linear(previous.in_features, previous.out_features)
        with torch.no_grad():
            base.weight.copy_(previous.weight)
            base.bias.copy_(previous.bias)
        self.output_extrapolation = PretrainedTrajectoryExtrapolation(base, configs)
        self.output_extrapolation.weight.requires_grad = False
        self.output_extrapolation.bias.requires_grad = False
        if self.freeze_backbone:
            for name, parameter in self.named_parameters():
                parameter.requires_grad = name.startswith(
                    "output_extrapolation."
                ) and not (
                    name in {
                        "output_extrapolation.weight",
                        "output_extrapolation.bias",
                    }
                    or name.startswith("output_extrapolation.trajectory_branch.")
                )

    def forward(
        self,
        cycle_curve_data,
        curve_attn_mask,
        soh_trajectory=None,
        trajectory_mask=None,
        return_components=False,
        aging_condition_embedding=None,
        soc_input=None,
        soh_input=None,
        cycle_level_features=None,
        life_labels=None,
        return_embedding=False,
    ):
        canonical = torch.cat(
            [cycle_curve_data, soc_input.unsqueeze(2)], dim=2
        )
        self.output_extrapolation.set_raw_context(canonical, curve_attn_mask)
        return super().forward(
            cycle_curve_data=cycle_curve_data,
            curve_attn_mask=curve_attn_mask,
            soh_trajectory=soh_trajectory,
            trajectory_mask=trajectory_mask,
            return_components=return_components,
            aging_condition_embedding=aging_condition_embedding,
            soc_input=soc_input,
            soh_input=soh_input,
            cycle_level_features=cycle_level_features,
            life_labels=life_labels,
            return_embedding=return_embedding,
        )
