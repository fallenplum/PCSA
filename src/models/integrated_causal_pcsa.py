"""Deployable one-forward PCSA trajectory model with causal residual correction."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.models.causal_token_residual_adapter import CausalTokenResidualAdapter
from src.models.moirai_battery_adapter.model import MoiraiBatteryAdapter


class IntegratedCausalPCSA(nn.Module):
    """Apply a prefix-causal multiplicative correction to a PCSA trajectory."""

    def __init__(
        self,
        pcsa: nn.Module,
        residual_adapter: CausalTokenResidualAdapter,
        use_residual_correction: bool = True,
        normalized_soh_offset: float = 0.8,
        normalized_soh_scale: float = 0.2,
    ) -> None:
        super().__init__()
        self.pcsa = pcsa
        self.residual_adapter = residual_adapter
        self.use_residual_correction = bool(use_residual_correction)
        self.normalized_soh_offset = float(normalized_soh_offset)
        self.normalized_soh_scale = float(normalized_soh_scale)

    @staticmethod
    def _prefix_correction(
        all_corrections: torch.Tensor,
        cycle_mask: torch.Tensor,
        horizon: int,
    ) -> torch.Tensor:
        if all_corrections.ndim != 3:
            raise ValueError("Corrections must have shape [B, K, anchors]")
        if cycle_mask.shape != all_corrections.shape[:2]:
            raise ValueError("cycle_mask does not align with correction tokens")
        positions = torch.arange(cycle_mask.shape[1], device=cycle_mask.device)
        prefix_index = (cycle_mask.long() * positions.unsqueeze(0)).amax(dim=1)
        selected = all_corrections[
            torch.arange(len(all_corrections), device=all_corrections.device),
            prefix_index,
        ]
        return F.interpolate(
            selected.unsqueeze(1),
            size=horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
        return_components: bool = False,
        **pcsa_kwargs: Any,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        base_normalized = self.pcsa(
            moirai_features,
            physical_features,
            cycle_mask,
            trajectory_baseline=trajectory_baseline,
            **pcsa_kwargs,
        )
        if self.use_residual_correction:
            all_corrections = self.residual_adapter(moirai_features)
            correction = self._prefix_correction(
                all_corrections,
                cycle_mask.bool(),
                base_normalized.shape[-1],
            )
            base_real = (
                base_normalized * self.normalized_soh_scale
                + self.normalized_soh_offset
            )
            final_real = base_real * (1.0 + correction)
            final_normalized = (
                final_real - self.normalized_soh_offset
            ) / self.normalized_soh_scale
        else:
            correction = torch.zeros_like(base_normalized)
            final_normalized = base_normalized
        if return_components:
            return {
                "trajectory": final_normalized,
                "base_trajectory": base_normalized,
                "multiplicative_correction": correction,
            }
        return final_normalized

    @staticmethod
    def trajectory_smoothness_loss(correction: torch.Tensor) -> torch.Tensor:
        if correction.shape[-1] < 2:
            return correction.new_zeros(())
        return (correction[..., 1:] - correction[..., :-1]).abs().mean()


def load_integrated_causal_pcsa(
    checkpoint: dict[str, Any],
    moirai_dim: int,
    device: torch.device,
) -> IntegratedCausalPCSA:
    """Reconstruct both trained PCSA and correction head from one checkpoint."""

    manifest = checkpoint["pcsa_manifest"]
    pcsa = MoiraiBatteryAdapter(
        moirai_dim=moirai_dim,
        physical_dim=3,
        hidden_dim=int(manifest["hidden_dim"]),
        horizon=5000,
        anchor_count=int(manifest["anchor_count"]),
        pyramid_bins=(1, 4, 8),
        temporal_layers=int(manifest["temporal_layers"]),
        n_heads=4,
        dropout=float(manifest["dropout"]),
        adapter_variant=str(manifest["adapter_variant"]),
        trajectory_decoder=str(manifest["trajectory_decoder"]),
        trajectory_decoder_layers=int(manifest["trajectory_decoder_layers"]),
        token_normalization=str(manifest.get("token_normalization", "none")),
        descriptor_auxiliary=float(manifest.get("descriptor_loss_weight", 0.0)) > 0,
    )
    pcsa.load_state_dict(checkpoint["pcsa_state_dict"])
    pcsa.use_trajectory_baseline = (
        str(manifest.get("trajectory_baseline", "none")) == "last_soh"
        or str(manifest.get("trajectory_decoder")) == "dual_coordinate"
    )
    adapter = CausalTokenResidualAdapter(**checkpoint["residual_config"])
    if checkpoint["residual_adapter"] is not None:
        adapter.load_state_dict(checkpoint["residual_adapter"])
    model = IntegratedCausalPCSA(
        pcsa=pcsa,
        residual_adapter=adapter,
        use_residual_correction=bool(checkpoint["use_residual_correction"]),
    )
    return model.to(device).eval()
