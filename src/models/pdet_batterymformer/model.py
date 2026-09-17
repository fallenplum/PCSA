from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_OFFICIAL_ROOT = _PROJECT_ROOT / "third_party" / "BatteryMFormer"
if str(_OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL_ROOT))

from models.BatteryMFormer import Model as BatteryMFormer  # noqa: E402


EVENT_NAMES = (
    "activation",
    "linear_decline",
    "knee",
    "late_acceleration",
    "recovery",
)


@dataclass
class PDETDiagnostics:
    shape_prediction: torch.Tensor
    shape_target: torch.Tensor
    event_prediction: torch.Tensor
    event_target: torch.Tensor
    eol_quantiles: torch.Tensor
    residual_coefficients: torch.Tensor
    residual: torch.Tensor
    event_attention: torch.Tensor


def _config(configs: object, name: str, default: object) -> object:
    return getattr(configs, name, default)


class Model(nn.Module):
    """Event-aligned residual adapter over a pretrained BatteryMFormer."""

    def __init__(self, configs: object) -> None:
        super().__init__()
        self.configs = configs
        self.base = BatteryMFormer(configs)
        self._load_base_checkpoint(str(_config(configs, "pdet_init_checkpoint", "")))
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

        self.horizon = int(configs.pred_len)
        self.hidden_dim = int(configs.d_model)
        self.shape_points = int(_config(configs, "pdet_shape_points", 32))
        self.event_count = len(EVENT_NAMES)
        self.bases_per_event = int(_config(configs, "pdet_bases_per_event", 3))
        if self.bases_per_event != 3:
            raise ValueError("PDET v1 defines exactly three bases per event")
        self.max_residual = float(_config(configs, "pdet_max_residual", 0.20))
        dropout = float(_config(configs, "pdet_dropout", configs.dropout))

        self.event_queries = nn.Parameter(
            torch.empty(1, self.event_count, self.hidden_dim)
        )
        nn.init.normal_(self.event_queries, std=0.02)
        self.context_projection = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.event_attention = nn.MultiheadAttention(
            self.hidden_dim,
            int(configs.n_heads),
            dropout=dropout,
            batch_first=True,
        )
        event_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=int(configs.n_heads),
            dim_feedforward=self.hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_mixer = nn.TransformerEncoder(
            event_layer,
            num_layers=int(_config(configs, "pdet_event_layers", 1)),
            enable_nested_tensor=False,
        )
        self.event_scalar_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.hidden_dim),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.hidden_dim, 1),
                )
                for _ in EVENT_NAMES
            ]
        )
        self.shape_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * self.event_count),
            nn.Linear(
                self.hidden_dim * self.event_count,
                self.hidden_dim * 3,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim * 3, self.shape_points),
        )
        self.eol_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim * 2, 3),
        )
        self.residual_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.hidden_dim),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.hidden_dim, self.bases_per_event),
                )
                for _ in EVENT_NAMES
            ]
        )
        for head in self.residual_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

        self.register_buffer(
            "event_scales",
            torch.tensor([0.10, 1.0, 1.0, 1.0, 0.10]),
        )
        self.register_buffer(
            "relative_shape_grid",
            torch.linspace(0.0, 1.0, self.shape_points),
        )
        self.last_diagnostics: PDETDiagnostics | None = None

    def _load_base_checkpoint(self, checkpoint: str) -> None:
        if not checkpoint:
            return
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"PDET base checkpoint not found: {path}")
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
        incompatible = self.base.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "PDET base checkpoint does not match BatteryMFormer: "
                f"missing={incompatible.missing_keys[:5]}, "
                f"unexpected={incompatible.unexpected_keys[:5]}"
            )

    def train(self, mode: bool = True) -> Model:
        super().train(mode)
        self.base.eval()
        return self

    @staticmethod
    def _eol_from_mask(mask: torch.Tensor) -> torch.Tensor:
        indices = torch.arange(mask.shape[1], device=mask.device)
        indices = indices.unsqueeze(0).expand_as(mask)
        last = torch.where(mask > 0, indices, -torch.ones_like(indices)).amax(dim=1)
        return (last + 1).clamp_min(2)

    def _relative_shape(
        self,
        trajectory: torch.Tensor,
        trajectory_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eol = self._eol_from_mask(trajectory_mask)
        positions = self.relative_shape_grid.to(trajectory)
        positions = positions.unsqueeze(0) * (eol.to(trajectory) - 1).unsqueeze(1)
        left = positions.floor().long().clamp(0, self.horizon - 1)
        right = (left + 1).clamp(0, self.horizon - 1)
        weight = positions - left.to(positions)
        shape = trajectory.gather(1, left) * (1.0 - weight)
        shape = shape + trajectory.gather(1, right) * weight
        return shape, eol

    def _event_descriptors(self, shape: torch.Tensor) -> torch.Tensor:
        delta = shape[:, 1:] - shape[:, :-1]
        degradation_rate = -delta * float(self.shape_points - 1)
        second = delta[:, 1:] - delta[:, :-1]
        early_end = max(2, self.shape_points // 5)
        middle_start = max(1, self.shape_points // 4)
        middle_end = max(middle_start + 1, 3 * self.shape_points // 5)
        late_start = max(1, 3 * self.shape_points // 4)

        activation = (shape[:, :early_end].amax(dim=1) - shape[:, 0]).clamp_min(0.0)
        linear = degradation_rate[:, middle_start:middle_end].mean(dim=1)
        curvature = F.relu(-second)
        knee_grid = torch.linspace(
            1.0 / (self.shape_points - 1),
            (self.shape_points - 2.0) / (self.shape_points - 1),
            curvature.shape[1],
            device=shape.device,
            dtype=shape.dtype,
        )
        knee_weight = F.softmax(curvature / 0.03, dim=1)
        knee = (knee_weight * knee_grid.unsqueeze(0)).sum(dim=1)
        late_rate = degradation_rate[:, late_start:].mean(dim=1)
        acceleration = (late_rate - linear).clamp_min(0.0)
        recovery = F.relu(delta).sum(dim=1)
        return torch.stack(
            [activation, linear, knee, acceleration, recovery],
            dim=1,
        )

    @staticmethod
    def _noncrossing_eol(raw: torch.Tensor) -> torch.Tensor:
        center_raw, lower_raw, upper_raw = raw.unbind(dim=-1)
        center = 0.02 + 0.98 * torch.sigmoid(center_raw)
        lower = center * torch.sigmoid(lower_raw)
        upper = center + (1.0 - center) * torch.sigmoid(upper_raw)
        return torch.stack([lower, center, upper], dim=-1)

    @staticmethod
    def _base_eol_fraction(base_trajectory: torch.Tensor) -> torch.Tensor:
        below = base_trajectory <= 0.0
        first = below.float().argmax(dim=1)
        has_crossing = below.any(dim=1)
        fallback = base_trajectory.abs().argmin(dim=1)
        eol = torch.where(has_crossing, first, fallback).clamp_min(2)
        return (eol.to(base_trajectory) + 1.0) / float(base_trajectory.shape[1])

    def _event_bases(
        self,
        base_trajectory: torch.Tensor,
    ) -> torch.Tensor:
        eol_fraction = self._base_eol_fraction(base_trajectory.detach())
        absolute = torch.linspace(
            1.0 / self.horizon,
            1.0,
            self.horizon,
            device=base_trajectory.device,
            dtype=base_trajectory.dtype,
        )
        relative = absolute.unsqueeze(0) / eol_fraction.unsqueeze(1).clamp_min(0.02)
        relative = relative.clamp(0.0, 1.25)

        def rbf(center: float, width: float) -> torch.Tensor:
            return torch.exp(-0.5 * ((relative - center) / width).square())

        def hinge(center: float, width: float) -> torch.Tensor:
            return F.softplus((relative - center) / width) * width

        groups = [
            [rbf(0.05, 0.04), rbf(0.12, 0.06), rbf(0.20, 0.08)],
            [relative, relative.square(), torch.log1p(relative)],
            [hinge(0.40, 0.05), hinge(0.55, 0.05), hinge(0.70, 0.05)],
            [hinge(0.65, 0.06).square(), hinge(0.80, 0.05).square(), hinge(0.90, 0.04).square()],
            [rbf(0.40, 0.05), rbf(0.65, 0.05), rbf(0.85, 0.05)],
        ]
        bases = torch.stack([basis for group in groups for basis in group], dim=1)
        bases = bases[:, :, :] - bases[:, :, :1]
        scale = bases.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        return bases / scale

    def _attend_events(
        self,
        representation: torch.Tensor,
        source_tokens: torch.Tensor,
        curve_attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        queries = self.event_queries.expand(len(representation), -1, -1)
        queries = queries + self.context_projection(representation).unsqueeze(1)
        patch_count = source_tokens.shape[1] - curve_attn_mask.shape[1]
        patch_mask = torch.ones(
            len(source_tokens),
            patch_count,
            dtype=torch.bool,
            device=source_tokens.device,
        )
        source_mask = torch.cat([curve_attn_mask.bool(), patch_mask], dim=1)
        attended, attention = self.event_attention(
            queries,
            source_tokens,
            source_tokens,
            key_padding_mask=~source_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        return self.event_mixer(queries + attended), attention

    def _auxiliary_losses(
        self,
        shape_prediction: torch.Tensor,
        shape_target: torch.Tensor,
        event_prediction: torch.Tensor,
        event_target: torch.Tensor,
        eol_quantiles: torch.Tensor,
        eol_target: torch.Tensor,
        coefficients: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shape_loss = F.smooth_l1_loss(shape_prediction, shape_target, beta=0.02)
        event_loss = F.smooth_l1_loss(
            event_prediction,
            event_target / self.event_scales.to(event_target),
            beta=0.1,
        )
        quantiles = eol_quantiles.new_tensor([0.1, 0.5, 0.9])
        error = eol_target.unsqueeze(1) - eol_quantiles
        eol_loss = torch.maximum(
            quantiles * error,
            (quantiles - 1.0) * error,
        ).mean()
        residual_regularization = coefficients.square().mean()
        return shape_loss, eol_loss, event_loss, residual_regularization

    def forward(
        self,
        cycle_curve_data: torch.Tensor,
        curve_attn_mask: torch.Tensor,
        soh_trajectory: torch.Tensor | None = None,
        trajectory_mask: torch.Tensor | None = None,
        return_components: bool = False,
        aging_condition_embedding: torch.Tensor | None = None,
        soc_input: torch.Tensor | None = None,
        soh_input: torch.Tensor | None = None,
        cycle_level_features: torch.Tensor | None = None,
        life_labels: torch.Tensor | None = None,
        return_embedding: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        del return_components, life_labels
        with torch.no_grad():
            base_output, representation = self.base(
                cycle_curve_data=cycle_curve_data,
                curve_attn_mask=curve_attn_mask,
                aging_condition_embedding=aging_condition_embedding,
                soc_input=soc_input,
                soh_input=soh_input,
                cycle_level_features=cycle_level_features,
                return_embedding=True,
            )
            source_tokens = self.base.last_source_tokens
            if source_tokens is None:
                raise RuntimeError("BatteryMFormer did not expose source tokens")
            source_tokens = source_tokens.detach()
            representation = representation.detach()

        event_tokens, attention = self._attend_events(
            representation,
            source_tokens,
            curve_attn_mask,
        )
        event_prediction = torch.cat(
            [head(event_tokens[:, index]) for index, head in enumerate(self.event_scalar_heads)],
            dim=1,
        )
        shape_prediction = self.shape_head(event_tokens.flatten(1))
        eol_quantiles = self._noncrossing_eol(self.eol_head(representation))
        coefficients = torch.stack(
            [head(event_tokens[:, index]) for index, head in enumerate(self.residual_heads)],
            dim=1,
        )
        bases = self._event_bases(base_output)
        residual = self.max_residual * torch.einsum(
            "bej,bejt->bt",
            torch.tanh(coefficients),
            bases.view(
                len(bases),
                self.event_count,
                self.bases_per_event,
                self.horizon,
            ),
        ) / math.sqrt(float(self.event_count * self.bases_per_event))
        output = base_output + residual

        if not self.training:
            if return_embedding:
                return output, event_tokens.mean(dim=1)
            return output
        if soh_trajectory is None or trajectory_mask is None:
            raise ValueError("PDET training requires trajectory targets and masks")
        shape_target, eol = self._relative_shape(soh_trajectory, trajectory_mask)
        event_target = self._event_descriptors(shape_target)
        losses = self._auxiliary_losses(
            shape_prediction,
            shape_target,
            event_prediction,
            event_target,
            eol_quantiles,
            eol.to(eol_quantiles) / float(self.horizon),
            coefficients,
        )
        self.last_diagnostics = PDETDiagnostics(
            shape_prediction=shape_prediction.detach(),
            shape_target=shape_target.detach(),
            event_prediction=(event_prediction * self.event_scales).detach(),
            event_target=event_target.detach(),
            eol_quantiles=(eol_quantiles * float(self.horizon)).detach(),
            residual_coefficients=coefficients.detach(),
            residual=residual.detach(),
            event_attention=attention.detach(),
        )
        return output, *losses

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
