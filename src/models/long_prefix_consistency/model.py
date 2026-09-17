from __future__ import annotations

import torch
import torch.nn.functional as F

from models.BatteryMFormer import Model as BatteryMFormerModel
from src.models.hyper_degradation_batterymformer.model import Model as HyperModel
from src.models.prefix_trajectory_consistency.model import (
    prefix_trajectory_consistency_losses,
)


class Model(HyperModel):
    """Distill a same-cell long raw-curve prefix into every shorter prefix."""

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
        teacher_cycle_curve_data=None,
        teacher_curve_attn_mask=None,
        teacher_soc_input=None,
        teacher_soh_input=None,
        teacher_cycle_level_features=None,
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
            raise ValueError("return_embedding is not supported during LPC training")
        if teacher_cycle_curve_data is None:
            raise ValueError("LPC training requires a train-only long-prefix teacher view")

        output, _, _, _, augmentation_loss = result
        student_latent = self.output_extrapolation.last_adapted_latent
        if student_latent is None:
            raise RuntimeError("Short-prefix latent was not captured")

        was_training = self.training
        self.eval()
        with torch.no_grad():
            teacher_condition = aging_condition_embedding.squeeze(1).float()
            teacher_prefix = self._prefix_state(
                teacher_soh_input, teacher_curve_attn_mask
            )
            self.output_extrapolation.set_context(teacher_condition, teacher_prefix)
            BatteryMFormerModel.forward(
                self,
                cycle_curve_data=teacher_cycle_curve_data,
                curve_attn_mask=teacher_curve_attn_mask,
                soh_trajectory=soh_trajectory,
                trajectory_mask=trajectory_mask,
                aging_condition_embedding=aging_condition_embedding,
                soc_input=teacher_soc_input,
                soh_input=teacher_soh_input,
                cycle_level_features=teacher_cycle_level_features,
                life_labels=life_labels,
            )
            teacher_latent = self.output_extrapolation.last_adapted_latent.detach()
        self.train(was_training)

        student_normalized = F.layer_norm(
            student_latent.float(), (student_latent.shape[-1],)
        )
        teacher_normalized = F.layer_norm(
            teacher_latent.float(), (teacher_latent.shape[-1],)
        )
        direct, relational = prefix_trajectory_consistency_losses(
            student_normalized, teacher_normalized
        )
        direct = direct + F.smooth_l1_loss(
            student_normalized, teacher_normalized
        )
        zero = output.new_zeros(())
        return output, direct, relational, zero, augmentation_loss
