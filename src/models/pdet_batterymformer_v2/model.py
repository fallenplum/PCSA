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
class ResidualTeacherDiagnostics:
    student_coefficients: torch.Tensor
    teacher_coefficients: torch.Tensor
    predicted_reliability: torch.Tensor
    teacher_reliability: torch.Tensor
    student_residual: torch.Tensor
    teacher_projection: torch.Tensor
    event_attention: torch.Tensor


def _config(configs: object, name: str, default: object) -> object:
    return getattr(configs, name, default)


class Model(nn.Module):
    """Distills complete-trajectory residuals into early-cycle event tokens."""

    def __init__(self, configs: object) -> None:
        super().__init__()
        self.configs = configs
        self.base = BatteryMFormer(configs)
        checkpoint = str(
            _config(
                configs,
                "pdet_v2_init_checkpoint",
                _config(configs, "pdet_init_checkpoint", ""),
            )
        )
        self._load_base_checkpoint(checkpoint)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

        self.horizon = int(configs.pred_len)
        self.hidden_dim = int(configs.d_model)
        self.event_count = len(EVENT_NAMES)
        self.bases_per_event = int(_config(configs, "pdet_v2_bases_per_event", 3))
        if self.bases_per_event != 3:
            raise ValueError("PDET v2 defines exactly three bases per event")
        self.coefficient_count = self.event_count * self.bases_per_event
        self.max_residual = float(_config(configs, "pdet_v2_max_residual", 0.20))
        self.teacher_ridge = float(_config(configs, "pdet_v2_teacher_ridge", 1e-4))
        self.teacher_clip = float(_config(configs, "pdet_v2_teacher_clip", 0.95))
        dropout = float(_config(configs, "pdet_v2_dropout", 0.10))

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
            dim_feedforward=self.hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_mixer = nn.TransformerEncoder(
            event_layer,
            num_layers=int(_config(configs, "pdet_v2_event_layers", 1)),
            enable_nested_tensor=False,
        )
        self.coefficient_heads = nn.ModuleList(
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
        for head in self.coefficient_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

        self.reliability_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.zeros_(self.reliability_head[-1].weight)
        nn.init.constant_(self.reliability_head[-1].bias, -1.0986123)
        self.last_diagnostics: ResidualTeacherDiagnostics | None = None

    def _load_base_checkpoint(self, checkpoint: str) -> None:
        if not checkpoint:
            return
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"PDET v2 base checkpoint not found: {path}")
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
        incompatible = self.base.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "PDET v2 checkpoint does not match BatteryMFormer: "
                f"missing={incompatible.missing_keys[:5]}, "
                f"unexpected={incompatible.unexpected_keys[:5]}"
            )

    def train(self, mode: bool = True) -> Model:
        super().train(mode)
        self.base.eval()
        return self

    @staticmethod
    def _base_eol_fraction(base_trajectory: torch.Tensor) -> torch.Tensor:
        below = base_trajectory <= 0.0
        first = below.float().argmax(dim=1)
        has_crossing = below.any(dim=1)
        fallback = base_trajectory.abs().argmin(dim=1)
        eol = torch.where(has_crossing, first, fallback).clamp_min(2)
        return (eol.to(base_trajectory) + 1.0) / float(base_trajectory.shape[1])

    def _event_bases(self, base_trajectory: torch.Tensor) -> torch.Tensor:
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
            [
                hinge(0.65, 0.06).square(),
                hinge(0.80, 0.05).square(),
                hinge(0.90, 0.04).square(),
            ],
            [rbf(0.40, 0.05), rbf(0.65, 0.05), rbf(0.85, 0.05)],
        ]
        bases = torch.stack([basis for group in groups for basis in group], dim=1)
        bases = bases - bases[:, :, :1]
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

    def _teacher_projection(
        self,
        base_output: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        bases: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            scale = self.max_residual / math.sqrt(float(self.coefficient_count))
            design = (scale * bases).float()
            target_residual = (target - base_output).float()
            valid = mask.float()
            valid_count = valid.sum(dim=1).clamp_min(1.0)
            weighted_design = design * valid.unsqueeze(1)
            gram = torch.einsum("bjt,bkt->bjk", weighted_design, design)
            gram = gram / valid_count[:, None, None]
            identity = torch.eye(
                self.coefficient_count,
                device=gram.device,
                dtype=gram.dtype,
            ).unsqueeze(0)
            gram = gram + self.teacher_ridge * identity
            rhs = torch.einsum(
                "bjt,bt->bj",
                weighted_design,
                target_residual,
            ) / valid_count[:, None]
            bounded = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
            bounded = bounded.clamp(-self.teacher_clip, self.teacher_clip)
            latent = torch.atanh(bounded)
            projection = torch.einsum("bj,bjt->bt", bounded, design)

            base_mse = (target_residual.square() * valid).sum(dim=1) / valid_count
            projected_error = target_residual - projection
            projected_mse = (projected_error.square() * valid).sum(dim=1) / valid_count
            reliability = ((base_mse - projected_mse) / base_mse.clamp_min(1e-6))
            reliability = reliability.clamp(0.0, 1.0)
        return latent, reliability, projection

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
        latent_coefficients = torch.stack(
            [
                head(event_tokens[:, index])
                for index, head in enumerate(self.coefficient_heads)
            ],
            dim=1,
        )
        bounded_coefficients = torch.tanh(latent_coefficients)
        predicted_reliability = torch.sigmoid(
            self.reliability_head(event_tokens.mean(dim=1))
        ).squeeze(-1)
        bases = self._event_bases(base_output)
        scale = self.max_residual / math.sqrt(float(self.coefficient_count))
        residual = predicted_reliability.unsqueeze(1) * scale * torch.einsum(
            "bej,bejt->bt",
            bounded_coefficients,
            bases.view(
                len(bases),
                self.event_count,
                self.bases_per_event,
                self.horizon,
            ),
        )
        output = base_output + residual

        if not self.training:
            if return_embedding:
                return output, event_tokens.mean(dim=1)
            return output
        if soh_trajectory is None or trajectory_mask is None:
            raise ValueError("PDET v2 training requires trajectory targets and masks")

        teacher_latent, teacher_reliability, teacher_projection = (
            self._teacher_projection(
                base_output,
                soh_trajectory,
                trajectory_mask,
                bases,
            )
        )
        student_latent = latent_coefficients.flatten(1).float()
        per_sample_coefficient_loss = F.smooth_l1_loss(
            student_latent,
            teacher_latent,
            beta=0.2,
            reduction="none",
        ).mean(dim=1)
        coefficient_loss = (
            per_sample_coefficient_loss * (0.25 + 0.75 * teacher_reliability)
        ).mean()
        reliability_loss = F.smooth_l1_loss(
            predicted_reliability.float(),
            teacher_reliability,
            beta=0.1,
        )
        valid = trajectory_mask.float()
        projection_loss = (
            ((residual.float() - teacher_projection).square() * valid).sum()
            / valid.sum().clamp_min(1.0)
        )
        regularization = bounded_coefficients.float().square().mean()
        self.last_diagnostics = ResidualTeacherDiagnostics(
            student_coefficients=bounded_coefficients.detach(),
            teacher_coefficients=torch.tanh(teacher_latent).view_as(
                bounded_coefficients
            ).detach(),
            predicted_reliability=predicted_reliability.detach(),
            teacher_reliability=teacher_reliability.detach(),
            student_residual=residual.detach(),
            teacher_projection=teacher_projection.detach(),
            event_attention=attention.detach(),
        )
        return (
            output,
            coefficient_loss,
            reliability_loss,
            projection_loss,
            regularization,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
