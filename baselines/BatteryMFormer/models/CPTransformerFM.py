"""Feature-matched CPTransformer baseline.

This module keeps the published CPTransformer curve encoder and temporal
Transformer intact, while exposing exactly the same visible physical inputs as
the paper PCSA model: SOH, coulombic efficiency (CE), and energy efficiency
(EE).  The three features are computed upstream from the observed prefix only
and are normalized with training-fold statistics by the corpus dataset.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.CPTransformer import Model as CPTransformerModel


class Model(CPTransformerModel):
    """CPTransformer with an additive SOH/CE/EE token projection."""

    def __init__(self, configs):
        super().__init__(configs)
        self.physical_dim = 3
        self.physical_embed = nn.Sequential(
            nn.LayerNorm(self.physical_dim),
            nn.Linear(self.physical_dim, self.d_model),
        )
        self.fusion_norm = nn.LayerNorm(self.d_model)

    def curve_backbone_features(
        self,
        cycle_curve_data: torch.Tensor,
        curve_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return prefix-causal per-cycle curve tokens before temporal mixing.

        Each output token depends only on the corresponding cycle curve.  This
        makes the tokens safe for reuse by PCSA at K=10/25/50/100 without
        leaking later visible cycles into earlier token positions.
        """
        mask = curve_attn_mask.unsqueeze(-1).unsqueeze(-1)
        curves = cycle_curve_data * mask
        tokens = self.intra_embed(self.intra_flatten(curves))
        for block in self.intra_MLP:
            tokens = block(tokens)
        return tokens.masked_fill(~curve_attn_mask.bool().unsqueeze(-1), 0.0)

    def feature_matched_tokens(
        self,
        cycle_curve_data: torch.Tensor,
        curve_attn_mask: torch.Tensor,
        soh_input: torch.Tensor,
        cycle_level_features: torch.Tensor,
    ) -> torch.Tensor:
        curve_tokens = self.curve_backbone_features(
            cycle_curve_data, curve_attn_mask
        )
        physical = torch.cat([soh_input, cycle_level_features], dim=-1)
        physical = physical.masked_fill(
            ~curve_attn_mask.bool().unsqueeze(-1), 0.0
        )
        tokens = self.fusion_norm(curve_tokens + self.physical_embed(physical))
        return tokens.masked_fill(
            ~curve_attn_mask.bool().unsqueeze(-1), 0.0
        )

    def forecast_feature_matched(
        self,
        cycle_curve_data: torch.Tensor,
        curve_attn_mask: torch.Tensor,
        soh_input: torch.Tensor,
        cycle_level_features: torch.Tensor,
    ) -> torch.Tensor:
        batch = cycle_curve_data.shape[0]
        tokens = self.feature_matched_tokens(
            cycle_curve_data,
            curve_attn_mask,
            soh_input,
            cycle_level_features,
        )
        tokens = self.pe(tokens) + tokens
        enc_self_mask = self._get_attention_mask(curve_attn_mask)
        encoded, _ = self.encoder(tokens, attn_mask=enc_self_mask)
        return self.output_projection(encoded.reshape(batch, -1))

    def forward(
        self,
        cycle_curve_data=None,
        curve_attn_mask=None,
        soh_input=None,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        aging_condition_embedding=None,
        soh_trajectory=None,
        trajectory_mask=None,
        soc_input=None,
        cycle_level_features=None,
        life_labels=None,
        return_embedding=False,
    ):
        if self.configs.input_mode != "current_voltage":
            raise ValueError(
                "CPTransformer-FM is locked to current_voltage plus "
                "SOH/CE/EE inputs"
            )
        if soh_input is None or cycle_level_features is None:
            raise ValueError("CPTransformer-FM requires SOH, CE, and EE")
        output = self.forecast_feature_matched(
            cycle_curve_data,
            curve_attn_mask,
            soh_input,
            cycle_level_features,
        )
        if self.training:
            return output, 0.0, 0.0, 0.0, 0.0
        return output
