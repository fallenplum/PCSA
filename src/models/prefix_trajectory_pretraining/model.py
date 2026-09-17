from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.raw_curve_shape_pretraining import RawCurveShapeEncoder


class PrefixTrajectoryPredictor(nn.Module):
    """Predict a complete SOH trajectory from an early raw-curve prefix."""

    def __init__(
        self,
        hidden_dim: int = 64,
        latent_dim: int = 48,
        pooled_points: int = 8,
        pred_len: int = 5000,
        trajectory_points: int = 128,
        velocity_dim: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.trajectory_points = trajectory_points
        self.encoder = RawCurveShapeEncoder(
            hidden_dim=hidden_dim,
            shape_dim=latent_dim,
            pooled_points=pooled_points,
            dropout=dropout,
        )
        self.trajectory_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, trajectory_points),
        )
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, velocity_dim),
        )
        cycle_feature_dim = 4 * (pooled_points + 2)
        self.reconstruction_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, cycle_feature_dim),
        )

    def forward(
        self,
        curves: torch.Tensor,
        cycle_mask: torch.Tensor,
        reconstruction_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        clean_cycle_features = self.encoder._cycle_features(curves).detach()
        encoded_curves = curves
        if reconstruction_mask is not None:
            encoded_curves = curves.masked_fill(
                reconstruction_mask[:, :, None, None], 0.0
            )
        tokens = self.encoder.encode_tokens(encoded_curves, cycle_mask)
        latent = self.encoder.pool_tokens(tokens, cycle_mask)
        return {
            "trajectory": self.trajectory_head(latent),
            "velocity": self.velocity_head(latent),
            "reconstruction": self.reconstruction_head(tokens),
            "reconstruction_target": clean_cycle_features,
            "latent": latent,
        }

    def predict_trajectory(
        self, curves: torch.Tensor, cycle_mask: torch.Tensor
    ) -> torch.Tensor:
        anchors = self(curves, cycle_mask)["trajectory"]
        return F.interpolate(
            anchors.unsqueeze(1),
            size=self.pred_len,
            mode="linear",
            align_corners=True,
        ).squeeze(1)


def masked_trajectory_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    weights = mask.to(prediction)
    return ((prediction - target).square() * weights).sum() / weights.sum().clamp_min(1)


def masked_reconstruction_huber(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction[mask], target[mask])
