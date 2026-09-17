from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter.lora import (
    LoRALinear,
    ResidualLoRALinear,
)


RESPONSE_CHANNELS = (0, 2)
PROTOCOL_CHANNELS = (1, 3)


class TotoBatteryContinuationModel(nn.Module):
    """Battery-domain adaptation over Toto's final time/space layers."""

    def __init__(
        self,
        backbone: nn.Module,
        max_cycles: int = 100,
        points_per_cycle: int = 320,
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.05,
        train_layer_indices: Iterable[int] = (10, 11),
        objective_variant: str = "v1_delta",
        context_projection_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.max_cycles = int(max_cycles)
        self.points_per_cycle = int(points_per_cycle)
        self.patch_size = int(backbone.patch_embed.patch_size)
        if self.points_per_cycle % self.patch_size:
            raise ValueError("points_per_cycle must be divisible by patch size")
        self.patches_per_cycle = self.points_per_cycle // self.patch_size
        self.hidden_dim = int(backbone.embed_dim)
        self.objective_variant = str(objective_variant)
        if self.objective_variant not in {
            "v1_delta",
            "v2_robust",
            "v3_trajectory_shape",
            "v4_delta_shape",
            "v5_factorized_residual",
            "v7_distributional_residual",
        }:
            raise ValueError(
                f"Unsupported objective_variant: {self.objective_variant}"
            )
        self.train_layer_indices = tuple(sorted(set(train_layer_indices)))
        if not self.train_layer_indices:
            raise ValueError("At least one trainable layer is required")
        if self.train_layer_indices != tuple(
            range(self.train_layer_indices[0], len(backbone.transformer.layers))
        ):
            raise ValueError("Trainable Toto layers must form a final contiguous suffix")
        self.frozen_layer_count = self.train_layer_indices[0]

        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        replaced = []
        for index in self.train_layer_indices:
            attention = self.backbone.transformer.layers[index].attention
            for name in ("wQKV", "wO"):
                base = getattr(attention, name)
                setattr(
                    attention,
                    name,
                    LoRALinear(
                        base=base,
                        rank=lora_rank,
                        alpha=lora_alpha,
                        dropout=lora_dropout,
                    ),
                )
                replaced.append(f"transformer.layers.{index}.attention.{name}")
            for norm in (
                self.backbone.transformer.layers[index].norm1,
                self.backbone.transformer.layers[index].norm2,
            ):
                for parameter in norm.parameters():
                    parameter.requires_grad_(True)
        self.lora_targets = tuple(replaced)

        self.cycle_embedding = nn.Parameter(
            torch.zeros(1, 1, self.max_cycles, 1, self.hidden_dim)
        )
        self.patch_embedding = nn.Parameter(
            torch.zeros(1, 1, 1, self.patches_per_cycle, self.hidden_dim)
        )
        self.role_embedding = nn.Parameter(
            torch.zeros(1, 4, 1, 1, self.hidden_dim)
        )
        self.register_buffer(
            "mask_token",
            torch.zeros(1, 1, 1, self.hidden_dim),
            persistent=False,
        )
        self.reconstruction_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.patch_size),
        )
        self.next_cycle_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(
                self.hidden_dim,
                len(RESPONSE_CHANNELS)
                * self.patches_per_cycle
                * self.patch_size,
            ),
        )
        self.degradation_delta_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 3),
        )
        if self.objective_variant == "v2_robust":
            self.efficiency_delta_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.GELU(),
                nn.Linear(self.hidden_dim // 2, 2),
            )
            descriptor_dim = 4 * self.hidden_dim
            self.context_projector = nn.Sequential(
                nn.LayerNorm(descriptor_dim),
                nn.Linear(descriptor_dim, context_projection_dim),
                nn.GELU(),
                nn.Linear(context_projection_dim, context_projection_dim),
            )
            self.context_predictor = nn.Sequential(
                nn.LayerNorm(context_projection_dim),
                nn.Linear(context_projection_dim, context_projection_dim),
                nn.GELU(),
                nn.Linear(context_projection_dim, context_projection_dim),
            )
        if self.objective_variant in {
            "v3_trajectory_shape",
            "v4_delta_shape",
        }:
            descriptor_dim = 4 * self.hidden_dim
            self.trajectory_shape_head = nn.Sequential(
                nn.LayerNorm(descriptor_dim),
                nn.Linear(descriptor_dim, 256),
                nn.GELU(),
                nn.Linear(256, 48),
                nn.Tanh(),
            )
        if self.objective_variant in {
            "v5_factorized_residual",
            "v7_distributional_residual",
        }:
            descriptor_dim = 4 * self.hidden_dim
            self.factorized_projector = nn.Sequential(
                nn.LayerNorm(descriptor_dim),
                nn.Linear(descriptor_dim, 256),
                nn.GELU(),
            )
            self.factorized_shape_head = nn.Sequential(
                nn.Linear(256, 48),
                nn.Tanh(),
            )
            self.factorized_life_head = nn.Linear(256, 1)
            self.factorized_anchor_head = nn.Linear(256, 5)
            if self.objective_variant == "v7_distributional_residual":
                self.factorized_shape_log_variance_head = nn.Linear(256, 48)
                self.factorized_life_log_variance_head = nn.Linear(256, 1)
                self.factorized_anchor_log_variance_head = nn.Linear(256, 5)
        nn.init.normal_(self.cycle_embedding, std=0.01)
        nn.init.normal_(self.patch_embedding, std=0.01)
        nn.init.normal_(self.role_embedding, std=0.01)
        nn.init.zeros_(self.reconstruction_head[-1].bias)
        nn.init.zeros_(self.next_cycle_head[-1].bias)
        nn.init.zeros_(self.degradation_delta_head[-1].bias)
        if self.objective_variant == "v2_robust":
            nn.init.zeros_(self.efficiency_delta_head[-1].bias)
            nn.init.zeros_(self.context_projector[-1].bias)
            nn.init.zeros_(self.context_predictor[-1].bias)
        if self.objective_variant in {
            "v3_trajectory_shape",
            "v4_delta_shape",
        }:
            nn.init.zeros_(self.trajectory_shape_head[-2].bias)
        if self.objective_variant in {
            "v5_factorized_residual",
            "v7_distributional_residual",
        }:
            nn.init.zeros_(self.factorized_projector[1].bias)
            nn.init.zeros_(self.factorized_shape_head[0].bias)
            nn.init.zeros_(self.factorized_life_head.bias)
            nn.init.zeros_(self.factorized_anchor_head.bias)
        if self.objective_variant == "v7_distributional_residual":
            for module in (
                self.factorized_shape_log_variance_head,
                self.factorized_life_log_variance_head,
                self.factorized_anchor_log_variance_head,
            ):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _context_descriptor(cycle_tokens: torch.Tensor) -> torch.Tensor:
        window = min(5, cycle_tokens.shape[1])
        first = cycle_tokens[:, :window].mean(dim=1)
        recent = cycle_tokens[:, -window:].mean(dim=1)
        return torch.cat(
            [
                first,
                recent,
                recent - first,
                cycle_tokens.mean(dim=1),
            ],
            dim=-1,
        )

    def context_state(
        self,
        cycle_tokens: torch.Tensor,
        use_predictor: bool,
    ) -> torch.Tensor:
        """Project a prefix into a full-degradation-state prediction space."""
        if self.objective_variant != "v2_robust":
            raise RuntimeError("context_state requires objective_variant=v2_robust")
        descriptor = self._context_descriptor(cycle_tokens)
        projected = self.context_projector(descriptor)
        if use_predictor:
            projected = self.context_predictor(projected)
        return F.normalize(projected.float(), dim=-1)

    def predict_trajectory_shape(
        self,
        cycle_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if self.objective_variant not in {
            "v3_trajectory_shape",
            "v4_delta_shape",
        }:
            raise RuntimeError(
                "predict_trajectory_shape requires "
                "a trajectory-shape objective variant"
            )
        return self.trajectory_shape_head(
            self._context_descriptor(cycle_tokens)
        ).float()

    def predict_factorized_targets(
        self,
        cycle_tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.objective_variant not in {
            "v5_factorized_residual",
            "v7_distributional_residual",
        }:
            raise RuntimeError(
                "predict_factorized_targets requires "
                "a factorized residual objective"
            )
        state = self.factorized_projector(
            self._context_descriptor(cycle_tokens)
        )
        result = {
            "trajectory_shape": self.factorized_shape_head(state).float(),
            "remaining_life": self.factorized_life_head(state).squeeze(-1).float(),
            "future_residual_anchors": self.factorized_anchor_head(state).float(),
        }
        if self.objective_variant == "v7_distributional_residual":
            result.update(
                {
                    "trajectory_shape_log_variance": (
                        self.factorized_shape_log_variance_head(state)
                        .float()
                        .clamp(-6.0, 4.0)
                    ),
                    "remaining_life_log_variance": (
                        self.factorized_life_log_variance_head(state)
                        .squeeze(-1)
                        .float()
                        .clamp(-6.0, 4.0)
                    ),
                    "future_residual_anchor_log_variance": (
                        self.factorized_anchor_log_variance_head(state)
                        .float()
                        .clamp(-6.0, 4.0)
                    ),
                }
            )
        return result

    def load_base_adaptation_state_dict(
        self,
        state: dict[str, torch.Tensor],
    ) -> None:
        current = self.state_dict()
        unknown = sorted(set(state).difference(current))
        if unknown:
            raise RuntimeError(
                f"Unknown base adaptation keys: {unknown[:3]}"
            )
        with torch.no_grad():
            for name, value in state.items():
                if current[name].shape != value.shape:
                    raise RuntimeError(
                        f"Base adaptation shape mismatch for {name}: "
                        f"{tuple(value.shape)} != {tuple(current[name].shape)}"
                    )
                current[name].copy_(value)

    def enable_residual_lora(
        self,
        residual_rank: int,
        residual_alpha: float,
        dropout: float,
    ) -> None:
        if self.objective_variant not in {
            "v5_factorized_residual",
            "v7_distributional_residual",
        }:
            raise RuntimeError(
                "Residual LoRA requires a factorized residual objective"
            )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        replaced = []
        for index in self.train_layer_indices:
            attention = self.backbone.transformer.layers[index].attention
            for name in ("wQKV", "wO"):
                trained = getattr(attention, name)
                if not isinstance(trained, LoRALinear):
                    raise RuntimeError(
                        f"Expected trained LoRALinear at layer {index}.{name}"
                    )
                residual = ResidualLoRALinear(
                    trained=trained,
                    residual_rank=residual_rank,
                    residual_alpha=residual_alpha,
                    dropout=dropout,
                ).to(
                    device=trained.base.weight.device,
                    dtype=trained.base.weight.dtype,
                )
                setattr(attention, name, residual)
                replaced.append(
                    f"transformer.layers.{index}.attention.{name}"
                )
        for module in (
            self.factorized_projector,
            self.factorized_shape_head,
            self.factorized_life_head,
            self.factorized_anchor_head,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        if self.objective_variant == "v7_distributional_residual":
            for module in (
                self.factorized_shape_log_variance_head,
                self.factorized_life_log_variance_head,
                self.factorized_anchor_log_variance_head,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        self.residual_lora_targets = tuple(replaced)

    def train(self, mode: bool = True) -> TotoBatteryContinuationModel:
        super().train(mode)
        self.backbone.eval()
        for index in self.train_layer_indices:
            self.backbone.transformer.layers[index].train(mode)
        for child in self.modules():
            if isinstance(child, ResidualLoRALinear):
                child.base_dropout.eval()
        return self

    def _resample(self, curves: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, points = curves.shape
        if points == self.points_per_cycle:
            return curves
        resized = F.interpolate(
            curves.reshape(batch * cycles * channels, 1, points),
            size=self.points_per_cycle,
            mode="linear",
            align_corners=True,
        )
        return resized.reshape(
            batch,
            cycles,
            channels,
            self.points_per_cycle,
        )

    def _frozen_prefix(
        self,
        curves: torch.Tensor,
        response_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        curves = self._resample(curves.float())
        batch, cycles, channels, points = curves.shape
        values = curves.permute(0, 2, 1, 3).reshape(
            batch,
            channels,
            cycles * points,
        )
        padding = torch.ones_like(values, dtype=torch.bool)
        ids = torch.zeros_like(values, dtype=torch.long)
        with torch.no_grad():
            scaled, _, _ = self.backbone.scaler(
                values,
                weights=torch.ones_like(values),
                padding_mask=padding,
            )
            embeddings, reduced_ids = self.backbone.patch_embed(scaled, ids)
            hidden = embeddings.reshape(
                batch,
                channels,
                cycles,
                self.patches_per_cycle,
                self.hidden_dim,
            )
            if response_mask is not None:
                for channel in RESPONSE_CHANNELS:
                    hidden[:, channel] = torch.where(
                        response_mask.unsqueeze(-1),
                        self.mask_token.to(hidden),
                        hidden[:, channel],
                    )
            hidden = hidden.reshape(
                batch,
                channels,
                cycles * self.patches_per_cycle,
                self.hidden_dim,
            )
            for index in range(self.frozen_layer_count):
                hidden = self.backbone.transformer.layers[index](
                    index,
                    hidden,
                    None,
                    None,
                )
        scaled_patches = scaled.reshape(
            batch,
            channels,
            cycles,
            self.patches_per_cycle,
            self.patch_size,
        )
        return hidden.detach(), scaled_patches.detach()

    def encode(
        self,
        curves: torch.Tensor,
        response_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, scaled_patches = self._frozen_prefix(curves, response_mask)
        batch, channels, token_count, _ = hidden.shape
        cycles = token_count // self.patches_per_cycle
        hidden = hidden.reshape(
            batch,
            channels,
            cycles,
            self.patches_per_cycle,
            self.hidden_dim,
        )
        hidden = (
            hidden
            + self.cycle_embedding[:, :, :cycles]
            + self.patch_embedding
            + self.role_embedding
        )
        hidden = hidden.reshape(
            batch,
            channels,
            token_count,
            self.hidden_dim,
        )
        for index in self.train_layer_indices:
            hidden = self.backbone.transformer.layers[index](
                index,
                hidden,
                None,
                None,
            )
        hidden = hidden.reshape(
            batch,
            channels,
            cycles,
            self.patches_per_cycle,
            self.hidden_dim,
        )
        return hidden, scaled_patches

    def forward(
        self,
        curves: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hidden, scaled_patches = self.encode(curves, response_mask)
        response_hidden = hidden[:, RESPONSE_CHANNELS]
        reconstruction = self.reconstruction_head(response_hidden)
        cycle_tokens = hidden.mean(dim=(1, 3))
        next_cycle = self.next_cycle_head(cycle_tokens[:, :-1]).reshape(
            len(curves),
            cycle_tokens.shape[1] - 1,
            len(RESPONSE_CHANNELS),
            self.patches_per_cycle,
            self.patch_size,
        )
        degradation_delta = self.degradation_delta_head(cycle_tokens[:, :-1])
        result = {
            "hidden": hidden,
            "cycle_tokens": cycle_tokens,
            "scaled_patches": scaled_patches,
            "reconstruction": reconstruction,
            "next_cycle": next_cycle,
            "degradation_delta": degradation_delta,
        }
        if self.objective_variant == "v2_robust":
            result["efficiency_delta"] = self.efficiency_delta_head(
                cycle_tokens[:, :-1]
            )
        return result

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        trainable = {
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        return {
            name: value.detach().cpu()
            for name, value in self.state_dict().items()
            if name in trainable
        }

    def load_trainable_state_dict(
        self,
        state: dict[str, torch.Tensor],
    ) -> None:
        incompatible = self.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected battery adaptation keys: {incompatible.unexpected_keys}"
            )
        expected = {
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        missing_trainable = expected.difference(state)
        if missing_trainable:
            raise RuntimeError(
                f"Missing battery adaptation keys: {sorted(missing_trainable)}"
            )
