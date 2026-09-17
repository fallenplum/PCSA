from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


@dataclass
class ThresholdProbabilisticOutput:
    trajectory_quantiles: torch.Tensor
    soft_eol_quantiles: torch.Tensor
    eol_quantiles: torch.Tensor
    coordinate_gate: torch.Tensor | None
    tail_center: torch.Tensor | None
    empirical_eol: torch.Tensor | None


def soft_threshold_eol(
    trajectory_quantiles: torch.Tensor,
    context_cycles: torch.Tensor,
    temperature: float = 0.03,
) -> torch.Tensor:
    horizon = trajectory_quantiles.shape[1]
    cycle_numbers = torch.arange(
        1,
        horizon + 1,
        dtype=trajectory_quantiles.dtype,
        device=trajectory_quantiles.device,
    ).view(1, -1, 1)
    context = context_cycles.to(trajectory_quantiles).view(-1, 1, 1)
    future = cycle_numbers > context
    survival = torch.sigmoid(
        trajectory_quantiles / max(float(temperature), 1e-4)
    )
    remaining = (survival * future).sum(dim=1)
    return context.squeeze(1) + remaining


def hard_threshold_eol(
    trajectory_quantiles: torch.Tensor,
    context_cycles: torch.Tensor,
) -> torch.Tensor:
    horizon = trajectory_quantiles.shape[1]
    cycle_numbers = torch.arange(
        1,
        horizon + 1,
        device=trajectory_quantiles.device,
    ).view(1, -1, 1)
    context = context_cycles.to(
        device=trajectory_quantiles.device
    ).view(-1, 1, 1)
    eligible_crossing = (
        (cycle_numbers > context) & (trajectory_quantiles <= 0.0)
    )
    sentinel = torch.full_like(cycle_numbers, horizon + 1)
    first = torch.where(
        eligible_crossing,
        cycle_numbers,
        sentinel,
    ).amin(dim=1)
    return first.clamp_max(horizon).to(trajectory_quantiles)


class ThresholdConsistentProbabilisticPCSA(nn.Module):
    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        hidden_dim: int = 128,
        anchor_count: int = 128,
        horizon: int = 5000,
        dropout: float = 0.2,
        probabilistic: bool = True,
        eol_temperature: float = 0.03,
        tail_completion: bool = False,
        tail_temperature_cycles: float = 25.0,
        direct_eol_head: bool = False,
        log_eol_mean: float = 6.5,
        log_eol_std: float = 0.5,
        physics_eol_feature: bool = False,
        physical_soh_mean: float = 1.0,
        physical_soh_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.horizon = horizon
        self.anchor_count = anchor_count
        self.probabilistic = probabilistic
        self.eol_temperature = eol_temperature
        self.tail_completion = tail_completion
        self.tail_temperature_cycles = tail_temperature_cycles
        self.direct_eol_head = direct_eol_head
        self.physics_eol_feature = physics_eol_feature
        self.width_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, anchor_count * 2),
        )
        nn.init.zeros_(self.width_head[-1].weight)
        nn.init.constant_(self.width_head[-1].bias, -2.5)
        if tail_completion:
            self.tail_head = nn.Sequential(
                nn.LayerNorm(hidden_dim + 1),
                nn.Linear(hidden_dim + 1, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.zeros_(self.tail_head[-1].weight)
            nn.init.constant_(self.tail_head[-1].bias, -2.0)
        else:
            self.tail_head = None
        if direct_eol_head:
            self.eol_head = nn.Sequential(
                nn.LayerNorm(hidden_dim + 2 + int(physics_eol_feature)),
                nn.Linear(
                    hidden_dim + 2 + int(physics_eol_feature),
                    hidden_dim,
                ),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 3),
            )
            nn.init.zeros_(self.eol_head[-1].weight)
            with torch.no_grad():
                self.eol_head[-1].bias.zero_()
                self.eol_head[-1].bias[1:].fill_(-0.43)
        else:
            self.eol_head = None
        self.register_buffer(
            "log_eol_mean",
            torch.tensor(float(log_eol_mean)),
        )
        self.register_buffer(
            "log_eol_std",
            torch.tensor(max(float(log_eol_std), 1e-4)),
        )
        self.register_buffer(
            "physical_soh_mean",
            torch.tensor(float(physical_soh_mean)),
        )
        self.register_buffer(
            "physical_soh_std",
            torch.tensor(max(float(physical_soh_std), 1e-6)),
        )

    def forward(
        self,
        backbone_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        current_soh: torch.Tensor,
        context_cycles: torch.Tensor,
    ) -> ThresholdProbabilisticOutput:
        median = self.base_model(
            backbone_features,
            physical_features,
            cycle_mask,
            trajectory_baseline=current_soh,
        )
        representation = self.base_model.last_representation
        if representation is None:
            raise RuntimeError("PCSA did not expose its prefix representation")
        tail_center = None
        if self.tail_head is not None:
            context_fraction = (
                context_cycles.to(representation).unsqueeze(-1)
                / float(self.horizon)
            )
            available = (
                float(self.horizon)
                - context_cycles.to(representation)
            )
            tail_center = (
                context_cycles.to(representation)
                + torch.sigmoid(
                    self.tail_head(
                        torch.cat(
                            [representation, context_fraction],
                            dim=-1,
                        )
                    ).squeeze(-1)
                )
                * available
            )
            position = (tail_center - 1.0).clamp(0.0, self.horizon - 1.0)
            left = position.floor().long()
            right = (left + 1).clamp_max(self.horizon - 1)
            fraction = position - left.to(position)
            batch = torch.arange(len(median), device=median.device)
            center_value = (
                median[batch, left] * (1.0 - fraction)
                + median[batch, right] * fraction
            ).clamp_min(0.02)
            cycles = torch.arange(
                1,
                self.horizon + 1,
                dtype=median.dtype,
                device=median.device,
            ).view(1, -1)
            tail_gate = torch.sigmoid(
                (cycles - tail_center.unsqueeze(1))
                / max(float(self.tail_temperature_cycles), 1.0)
            )
            median = median - 2.0 * center_value.unsqueeze(1) * tail_gate
        if self.probabilistic:
            raw_width = self.width_head(representation).reshape(
                -1,
                2,
                self.anchor_count,
            )
            width = F.interpolate(
                F.softplus(raw_width),
                size=self.horizon,
                mode="linear",
                align_corners=True,
            ).transpose(1, 2)
            lower = median - width[..., 0]
            upper = median + width[..., 1]
        else:
            lower = median
            upper = median
        quantiles = torch.stack([lower, median, upper], dim=-1)
        soft_eol = soft_threshold_eol(
            quantiles,
            context_cycles,
            self.eol_temperature,
        )
        empirical_eol = None
        if self.eol_head is not None:
            context_fraction = (
                context_cycles.to(representation).unsqueeze(-1)
                / float(self.horizon)
            )
            eol_inputs = [
                representation,
                current_soh.to(representation).unsqueeze(-1),
                context_fraction,
            ]
            if self.physics_eol_feature:
                observed_soh = (
                    physical_features[..., 0].to(representation)
                    * self.physical_soh_std
                    + self.physical_soh_mean
                )
                count = cycle_mask.sum(dim=1).clamp_min(1)
                batch = torch.arange(len(observed_soh), device=median.device)
                first_soh = observed_soh[:, 0]
                last_soh = observed_soh[batch, count - 1]
                span = (count - 1).to(representation).clamp_min(1.0)
                decline_rate = ((first_soh - last_soh) / span).clamp_min(
                    1e-5
                )
                remaining = (
                    (last_soh - 0.8).clamp_min(0.0) / decline_rate
                )
                empirical_eol = (
                    context_cycles.to(representation) + remaining
                ).clamp(
                    min=1.0,
                    max=float(self.horizon),
                )
                empirical_standardized = (
                    torch.log(empirical_eol.clamp_min(2.0))
                    - self.log_eol_mean
                ) / self.log_eol_std
                eol_inputs.append(empirical_standardized.unsqueeze(-1))
            eol_raw = self.eol_head(
                torch.cat(eol_inputs, dim=-1)
            )
            center, lower_raw, upper_raw = eol_raw.unbind(dim=-1)
            standardized = torch.stack(
                [
                    center - F.softplus(lower_raw),
                    center,
                    center + F.softplus(upper_raw),
                ],
                dim=-1,
            )
            minimum = context_cycles.to(representation).unsqueeze(-1) + 1.0
            eol_quantiles = torch.exp(
                standardized * self.log_eol_std + self.log_eol_mean
            ).clamp_max(float(self.horizon))
            eol_quantiles = torch.maximum(eol_quantiles, minimum)
        else:
            eol_quantiles = soft_eol
        return ThresholdProbabilisticOutput(
            trajectory_quantiles=quantiles,
            soft_eol_quantiles=soft_eol,
            eol_quantiles=eol_quantiles,
            coordinate_gate=self.base_model.last_coordinate_gate,
            tail_center=tail_center,
            empirical_eol=empirical_eol,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
