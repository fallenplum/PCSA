from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models.hyper_degradation_batterymformer.model import (
    HyperLowRankExtrapolation,
    Model as HyperModel,
)
from src.models.prefix_trajectory_consistency.model import (
    prefix_trajectory_consistency_losses,
)
from src.models.trajectory_latent_alignment.model import (
    FullTrajectoryLatentAutoencoder,
)


class ShapeConsistentExtrapolation(HyperLowRankExtrapolation):
    """Predict a complete-path shape bottleneck and feed it back into decoding."""

    def __init__(self, base_head: nn.Linear, configs) -> None:
        super().__init__(
            base_head=base_head,
            condition_dim=configs.d_llm,
            rank=configs.hyper_adapter_rank,
            expert_count=configs.hyper_adapter_experts,
            hidden_dim=configs.hyper_adapter_hidden,
            top_k=configs.hyper_adapter_top_k,
            dropout=configs.hyper_adapter_dropout,
        )
        hidden = int(configs.spc_shape_hidden)
        shape_dim = int(configs.spc_shape_dim)
        self.shape_head = nn.Sequential(
            nn.LayerNorm(self.in_features),
            nn.Linear(self.in_features, hidden),
            nn.GELU(),
            nn.Dropout(configs.hyper_adapter_dropout),
            nn.Linear(hidden, shape_dim),
            nn.Tanh(),
        )
        self.shape_feedback = nn.Linear(shape_dim, self.in_features, bias=False)
        self.shape_gate = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.shape_feedback.weight)
        self.last_shape_latent: torch.Tensor | None = None

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        adapted = self.adapt_latent(latent)
        shape_latent = self.shape_head(adapted)
        final_latent = adapted + torch.sigmoid(self.shape_gate) * self.shape_feedback(
            shape_latent
        )
        self.last_shape_latent = shape_latent
        self.last_adapted_latent = final_latent
        return F.linear(final_latent, self.weight, self.bias)


class Model(HyperModel):
    """BatteryMFormer with source-pretrained complete-shape prefix consistency."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        base_linear = nn.Linear(
            self.output_extrapolation.in_features,
            self.output_extrapolation.out_features,
        )
        with torch.no_grad():
            base_linear.weight.copy_(self.output_extrapolation.weight)
            base_linear.bias.copy_(self.output_extrapolation.bias)
        self.output_extrapolation = ShapeConsistentExtrapolation(base_linear, configs)
        self.output_extrapolation.weight.requires_grad = False
        self.output_extrapolation.bias.requires_grad = False

        checkpoint_path = Path(configs.spc_teacher_checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing shape teacher checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.shape_teacher = FullTrajectoryLatentAutoencoder(
            shape_points=int(configs.spc_shape_points),
            shape_dim=int(configs.spc_shape_dim),
            life_dim=16,
            hidden_dim=128,
            dropout=0.1,
        )
        self.shape_teacher.load_state_dict(checkpoint["state_dict"])
        self.shape_teacher.eval()
        for parameter in self.shape_teacher.parameters():
            parameter.requires_grad = False
        self.register_buffer(
            "spc_shape_mean",
            torch.as_tensor(checkpoint["shape_mean"], dtype=torch.float32),
        )
        shape_std = torch.as_tensor(checkpoint["shape_std"], dtype=torch.float32)
        self.register_buffer("spc_shape_std", shape_std.clamp_min(1e-4))
        self.spc_eol_threshold = float(configs.eol_threshold)
        self.spc_relative_shape = bool(configs.spc_relative_shape)

    def train(self, mode: bool = True):
        super().train(mode)
        self.shape_teacher.eval()
        return self

    def _trajectory_shape(
        self,
        trajectory: torch.Tensor,
        trajectory_mask: torch.Tensor,
    ) -> torch.Tensor:
        shapes = []
        for values, mask in zip(trajectory.float(), trajectory_mask.bool()):
            valid = torch.nonzero(mask, as_tuple=False).flatten()
            if len(valid) == 0:
                raise ValueError("Trajectory mask contains no valid target")
            complete = values[: int(valid[-1]) + 1]
            resampled = F.interpolate(
                complete.reshape(1, 1, -1),
                size=self.spc_shape_mean.numel(),
                mode="linear",
                align_corners=True,
            ).reshape(-1)
            real_soh = (
                resampled * (1.0 - self.spc_eol_threshold)
                + self.spc_eol_threshold
            )
            if self.spc_relative_shape:
                scale = (real_soh[0] - real_soh[-1]).clamp_min(1e-4)
                real_soh = (real_soh - real_soh[0]) / scale
            shapes.append(real_soh)
        shape = torch.stack(shapes)
        return (shape - self.spc_shape_mean) / self.spc_shape_std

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
        result = super().forward(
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
        if not self.training:
            return result
        if return_embedding:
            raise ValueError("return_embedding is not supported during SPC training")
        output, _, _, _, augmentation_loss = result
        student_shape = self.output_extrapolation.last_shape_latent
        if student_shape is None:
            raise RuntimeError("Student shape latent was not captured")
        with torch.no_grad():
            shape = self._trajectory_shape(soh_trajectory, trajectory_mask)
            dummy_life = torch.zeros(len(shape), device=shape.device)
            _, teacher_shape, _ = self.shape_teacher.encode(shape, dummy_life)
        direct, relational = prefix_trajectory_consistency_losses(
            student_shape, teacher_shape
        )
        zero = output.new_zeros(())
        return output, direct, relational, zero, augmentation_loss
