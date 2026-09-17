from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models.hyper_degradation_batterymformer.model import HyperLowRankExtrapolation
from src.models.raw_curve_shape_pretraining import RawCurveShapeEncoder
from src.models.shape_prefix_consistency.model import Model as ShapeConsistencyModel


class RawShapeExtrapolation(HyperLowRankExtrapolation):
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
        self.raw_encoder = RawCurveShapeEncoder(
            hidden_dim=64,
            shape_dim=configs.spc_shape_dim,
            pooled_points=8,
            dropout=configs.hyper_adapter_dropout,
        )
        checkpoint = torch.load(
            Path(configs.raw_shape_init_checkpoint),
            map_location="cpu",
            weights_only=False,
        )
        self.raw_encoder.load_state_dict(checkpoint["state_dict"])
        self.shape_feedback = nn.Linear(
            configs.spc_shape_dim, self.in_features, bias=False
        )
        self.shape_gate = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.shape_feedback.weight)
        self._raw_curves: torch.Tensor | None = None
        self._raw_mask: torch.Tensor | None = None
        self.last_shape_latent: torch.Tensor | None = None

    def set_raw_context(self, curves: torch.Tensor, mask: torch.Tensor) -> None:
        self._raw_curves = curves
        self._raw_mask = mask

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self._raw_curves is None or self._raw_mask is None:
            raise RuntimeError("Raw curve context was not set")
        adapted = self.adapt_latent(latent)
        shape = self.raw_encoder(self._raw_curves, self._raw_mask)
        final_latent = adapted + torch.sigmoid(self.shape_gate) * self.shape_feedback(shape)
        self.last_shape_latent = shape
        self.last_adapted_latent = final_latent
        return F.linear(final_latent, self.weight, self.bias)


class Model(ShapeConsistencyModel):
    """Inject a source-pretrained raw-curve degradation representation into BMF."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        previous = self.output_extrapolation
        base = nn.Linear(previous.in_features, previous.out_features)
        with torch.no_grad():
            base.weight.copy_(previous.weight)
            base.bias.copy_(previous.bias)
        self.output_extrapolation = RawShapeExtrapolation(base, configs)
        self.output_extrapolation.weight.requires_grad = False
        self.output_extrapolation.bias.requires_grad = False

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
