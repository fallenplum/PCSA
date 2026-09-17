from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.daprformer.encoder import (
    BatteryEncoder,
    CycleConvTransformerEncoder,
)


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, expansion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class CyclePatchEncoder(BatteryEncoder):
    """BatteryLife-style CyclePatch followed by MLP or Transformer mixing."""

    def __init__(
        self,
        input_channels: int,
        points_per_cycle: int,
        max_cycles: int,
        hidden_dim: int,
        intra_layers: int,
        inter_layers: int,
        n_heads: int,
        dropout: float,
        inter_mode: str,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.points_per_cycle = points_per_cycle
        self.max_cycles = max_cycles
        self.hidden_dim = hidden_dim
        self.inter_mode = inter_mode
        self.patch_projection = nn.Linear(
            points_per_cycle * input_channels * 2,
            hidden_dim,
        )
        self.intra_blocks = nn.Sequential(
            *[
                ResidualMLPBlock(hidden_dim, hidden_dim * 2, dropout)
                for _ in range(intra_layers)
            ]
        )
        self.position = nn.Parameter(torch.zeros(1, max_cycles, hidden_dim))
        if inter_mode == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.inter = nn.TransformerEncoder(layer, num_layers=inter_layers)
            pooled_dim = hidden_dim * max_cycles
        elif inter_mode == "mlp":
            self.inter = nn.Sequential(
                nn.Linear(hidden_dim * max_cycles, hidden_dim),
                nn.GELU(),
                *[
                    ResidualMLPBlock(hidden_dim, hidden_dim * 2, dropout)
                    for _ in range(inter_layers)
                ],
            )
            pooled_dim = hidden_dim
        else:
            raise ValueError(f"Unknown inter_mode: {inter_mode}")
        self.final = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.position, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del metadata
        if x.ndim != 4 or valid_mask.shape != x.shape:
            raise ValueError("x and valid_mask must have shape [B,K,L,C]")
        batch, cycles, points, channels = x.shape
        if points != self.points_per_cycle or channels != self.input_channels:
            raise ValueError("Input geometry does not match CyclePatchEncoder")
        if cycles != self.max_cycles:
            raise ValueError("CyclePatchEncoder expects the configured cycle count")

        cycle_valid = valid_mask.any(dim=(-1, -2))
        patch = torch.cat([x, valid_mask.to(x)], dim=-1).reshape(batch, cycles, -1)
        tokens = self.intra_blocks(self.patch_projection(patch))
        tokens = tokens + self.position[:, :cycles]
        if self.inter_mode == "transformer":
            tokens = self.inter(tokens, src_key_padding_mask=~cycle_valid)
            pooled = tokens.masked_fill(~cycle_valid.unsqueeze(-1), 0.0).reshape(
                batch,
                -1,
            )
        else:
            pooled = self.inter(
                tokens.masked_fill(~cycle_valid.unsqueeze(-1), 0.0).reshape(
                    batch,
                    -1,
                )
            )
        return self.final(pooled), tokens


class DirectTrajectoryDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, horizon),
        )
        nn.init.constant_(self.net[-1].bias, 0.9)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding)


class DegradationBasisDecoder(nn.Module):
    """Continuous trend decoder with non-negative degradation and signed recovery."""

    def __init__(
        self,
        hidden_dim: int,
        horizon: int,
        basis_count: int,
        dropout: float,
        use_recovery: bool,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.basis_count = basis_count
        self.use_recovery = use_recovery
        centers = torch.linspace(0.0, 1.0, basis_count)
        time = torch.linspace(0.0, 1.0, horizon)
        width = 1.5 / max(1, basis_count - 1)
        basis = torch.exp(-0.5 * ((time[:, None] - centers[None, :]) / width) ** 2)
        basis = basis / basis.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("basis", basis)
        output_dim = 2 + basis_count
        if use_recovery:
            output_dim += basis_count + 1
        self.parameter_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, output_dim),
        )
        with torch.no_grad():
            self.parameter_head[-1].bias.zero_()
            self.parameter_head[-1].bias[1] = -1.4

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        parameters = self.parameter_head(embedding)
        cursor = 0
        initial_soh = 1.0 + 0.08 * torch.tanh(parameters[:, cursor : cursor + 1])
        cursor += 1
        total_drop = F.softplus(parameters[:, cursor : cursor + 1])
        cursor += 1
        hazard_weights = F.softplus(
            parameters[:, cursor : cursor + self.basis_count]
        )
        cursor += self.basis_count
        hazard = hazard_weights @ self.basis.transpose(0, 1)
        cumulative = torch.cumsum(hazard, dim=-1)
        cumulative = cumulative / cumulative[:, -1:].clamp_min(1e-6)
        trajectory = initial_soh - total_drop * cumulative
        if self.use_recovery:
            recovery_weights = torch.tanh(
                parameters[:, cursor : cursor + self.basis_count]
            )
            cursor += self.basis_count
            recovery_scale = 0.08 * torch.sigmoid(parameters[:, cursor : cursor + 1])
            recovery = recovery_weights @ self.basis.transpose(0, 1)
            recovery = recovery - recovery[:, :1]
            recovery = recovery / recovery.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            trajectory = trajectory + recovery_scale * recovery
        return trajectory


class SmoothResidualDecoder(nn.Module):
    """Linear degradation trend plus a low-rank smooth residual manifold."""

    def __init__(
        self,
        hidden_dim: int,
        horizon: int,
        basis_count: int,
        dropout: float,
    ) -> None:
        super().__init__()
        time = torch.linspace(0.0, 1.0, horizon)
        frequencies = torch.arange(1, basis_count + 1, dtype=torch.float32)
        basis = torch.sin(torch.pi * time[:, None] * frequencies[None, :])
        basis = basis / frequencies.square()[None, :]
        self.register_buffer("basis", basis)
        self.parameter_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, basis_count + 3),
        )
        with torch.no_grad():
            self.parameter_head[-1].bias.zero_()
            self.parameter_head[-1].bias[1] = -1.4
            self.parameter_head[-1].bias[2] = -2.0

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        parameters = self.parameter_head(embedding)
        initial_soh = 1.0 + 0.08 * torch.tanh(parameters[:, 0:1])
        total_drop = F.softplus(parameters[:, 1:2])
        residual_scale = 0.12 * torch.sigmoid(parameters[:, 2:3])
        coefficients = torch.tanh(parameters[:, 3:])
        time = torch.linspace(
            0.0,
            1.0,
            self.basis.shape[0],
            device=embedding.device,
            dtype=embedding.dtype,
        )
        trend = initial_soh - total_drop * time.unsqueeze(0)
        residual = coefficients @ self.basis.to(embedding).transpose(0, 1)
        return trend + residual_scale * residual


@dataclass
class BDTFOutput:
    trajectory: torch.Tensor
    embedding: torch.Tensor
    cycle_tokens: torch.Tensor


class BDTFModel(nn.Module):
    def __init__(self, encoder: BatteryEncoder, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> BDTFOutput:
        embedding, cycle_tokens = self.encoder(x, None, valid_mask)
        return BDTFOutput(
            trajectory=self.decoder(embedding),
            embedding=embedding,
            cycle_tokens=cycle_tokens,
        )


def build_bdtf_model(
    variant: str,
    input_channels: int,
    points_per_cycle: int,
    context_cycles: int,
    horizon: int,
    hidden_dim: int,
    layers: int,
    n_heads: int,
    dropout: float,
    basis_count: int,
) -> BDTFModel:
    if variant.startswith("cyclepatch"):
        inter_mode = "mlp" if "_mlp_" in variant else "transformer"
        encoder: BatteryEncoder = CyclePatchEncoder(
            input_channels=input_channels,
            points_per_cycle=points_per_cycle,
            max_cycles=context_cycles,
            hidden_dim=hidden_dim,
            intra_layers=layers,
            inter_layers=layers,
            n_heads=n_heads,
            dropout=dropout,
            inter_mode=inter_mode,
        )
    elif variant.startswith("cycleconv"):
        encoder = CycleConvTransformerEncoder(
            input_channels=input_channels,
            hidden_dim=hidden_dim,
            max_cycles=context_cycles,
            cycle_layers=layers,
            n_heads=n_heads,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown BDTF variant: {variant}")

    if variant.endswith("_direct"):
        decoder: nn.Module = DirectTrajectoryDecoder(hidden_dim, horizon, dropout)
    elif variant.endswith("_basis"):
        decoder = DegradationBasisDecoder(
            hidden_dim,
            horizon,
            basis_count,
            dropout,
            use_recovery=True,
        )
    elif variant.endswith("_basis_no_recovery"):
        decoder = DegradationBasisDecoder(
            hidden_dim,
            horizon,
            basis_count,
            dropout,
            use_recovery=False,
        )
    elif variant.endswith("_smooth_residual"):
        decoder = SmoothResidualDecoder(
            hidden_dim,
            horizon,
            basis_count,
            dropout,
        )
    else:
        raise ValueError(f"Unknown BDTF decoder variant: {variant}")
    return BDTFModel(encoder, decoder)
