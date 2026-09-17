from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.hyper_degradation_batterymformer.model import Model as HyperModel


def prefix_trajectory_consistency_losses(
    prefix_latent: torch.Tensor,
    trajectory_latent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match each prefix to its full path and preserve batch degradation geometry."""
    prefix = F.normalize(prefix_latent.float(), dim=-1, eps=1e-8)
    trajectory = F.normalize(trajectory_latent.float(), dim=-1, eps=1e-8)
    direct = (1.0 - (prefix * trajectory).sum(dim=-1)).mean()

    if prefix.shape[0] < 2:
        relational = direct.new_zeros(())
    else:
        prefix_geometry = prefix @ prefix.transpose(0, 1)
        trajectory_geometry = trajectory @ trajectory.transpose(0, 1)
        off_diagonal = ~torch.eye(
            prefix.shape[0], dtype=torch.bool, device=prefix.device
        )
        relational = F.smooth_l1_loss(
            prefix_geometry[off_diagonal],
            trajectory_geometry[off_diagonal],
        )
    return direct, relational


class Model(HyperModel):
    """Align the deployed early-prefix latent with a frozen full-path teacher."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        self._trajectory_teacher_latent: torch.Tensor | None = None
        self.trajectory_encoder.register_forward_hook(self._capture_teacher_latent)

    def _capture_teacher_latent(self, _module, _inputs, output) -> None:
        self._trajectory_teacher_latent = output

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
        self._trajectory_teacher_latent = None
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
            raise ValueError("return_embedding is not supported during PTC training")

        output, _, _, _, augmentation_loss = result
        prefix_latent = self.output_extrapolation.last_adapted_latent
        if prefix_latent is None:
            raise RuntimeError("Prefix latent was not captured by the output adapter")

        # The released trajectory encoder defines the target space. It is never
        # used at inference and gradients cannot leak through the full trajectory.
        if self._trajectory_teacher_latent is None:
            raise RuntimeError("Full-trajectory teacher latent was not captured")
        trajectory_latent = self._unit_norm_keep_dir(
            self._trajectory_teacher_latent.detach()
        )
        direct_loss, relational_loss = prefix_trajectory_consistency_losses(
            prefix_latent,
            trajectory_latent,
        )
        zero = output.new_zeros(())
        return output, direct_loss, relational_loss, zero, augmentation_loss
