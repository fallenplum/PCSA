"""Prefix-causal physical descriptor conditioning for the shared local mixer."""
from __future__ import annotations

import torch
from torch import nn


class PhysicalDualViewAdapter(nn.Module):
    def __init__(self, hidden=64, inner=16, contribution_scale=.03):
        super().__init__()

        def encoders():
            return nn.ModuleList([
                nn.Sequential(nn.Linear(12, inner), nn.GELU(), nn.Linear(inner, inner))
                for _ in range(4)
            ])

        self.absolute_encoder = encoders()
        self.reference_encoder = encoders()
        self.innovation_encoder = encoders()
        self.absolute_projection = nn.Linear(4 * inner, hidden)
        self.reference_projection = nn.Linear(4 * inner, hidden)
        self.innovation_projection = nn.Linear(4 * inner, hidden)
        self.readout_projection = nn.Linear(hidden * 2 + 1, hidden)
        self.abs_scale = nn.Parameter(torch.tensor(float(contribution_scale)))
        self.ref_scale = nn.Parameter(torch.tensor(float(contribution_scale)))
        self.innov_scale = nn.Parameter(torch.tensor(float(contribution_scale)))
        self.read_scale = nn.Parameter(torch.tensor(float(contribution_scale)))

    @staticmethod
    def _relative(values, available):
        """Compute first-observed and previous-observed differences causally."""
        length = values.shape[1]
        positions = torch.arange(length, device=values.device)[None, :, None, None]
        positions = positions.expand_as(available)

        first = torch.where(available, positions, length).cummin(dim=1).values
        first_seen = first < length
        first = torch.where(first_seen, first, 0)
        first_value = values.gather(1, first)
        reference_mask = available & first_seen
        reference = torch.where(reference_mask, values - first_value, 0.)

        last = torch.where(available, positions, -1).cummax(dim=1).values
        previous = torch.cat((torch.full_like(last[:, :1], -1), last[:, :-1]), dim=1)
        previous_value = values.gather(1, previous.clamp_min(0))
        innovation_mask = available & (previous >= 0)
        innovation = torch.where(innovation_mask, values - previous_value, 0.)
        return reference, reference_mask, innovation, innovation_mask

    @staticmethod
    def _encode(values, mask, encoders, projection):
        channels = []
        for index, encoder in enumerate(encoders):
            observed = mask[:, :, index]
            clean = torch.where(observed, values[:, :, index], 0.)
            pair = torch.cat((clean, observed.to(values.dtype)), dim=-1)
            active = observed.any(dim=-1, keepdim=True).to(values.dtype)
            channels.append(encoder(pair) * active)
        encoded = projection(torch.cat(channels, dim=-1))
        # No previous observation gives an unavailable innovation.
        return encoded * mask.any(dim=(-1, -2)).unsqueeze(-1).to(values.dtype)

    def forward(self, features, cutoff=100):
        if features.ndim != 3 or features.shape[1:] != (100, 48):
            raise ValueError('PHYSICAL_V2_FEATURES_BATCH_100_48_REQUIRED')
        if cutoff not in (40, 60, 80, 100):
            raise ValueError('REGISTERED_CUTOFF_40_60_80_100_REQUIRED')

        allowed = torch.arange(100, device=features.device)[None, :, None] < cutoff
        packed = torch.where(allowed, features, 0.).reshape(len(features), 100, 4, 12)
        availability = packed[..., 6:]
        if not bool(torch.isfinite(availability).all()
                    and ((availability == 0) | (availability == 1)).all()):
            raise ValueError('PHYSICAL_FEATURE_MASK_MUST_BE_BINARY')
        valid = availability.bool()
        values = torch.where(valid, packed[..., :6], 0.)
        if not bool(torch.isfinite(values).all()):
            raise ValueError('NONFINITE_OBSERVED_PHYSICAL_FEATURE')

        reference, reference_mask, innovation, innovation_mask = self._relative(values, valid)
        absolute = self._encode(values, valid, self.absolute_encoder, self.absolute_projection)
        relative = self._encode(reference, reference_mask, self.reference_encoder, self.reference_projection)
        change = self._encode(innovation, innovation_mask, self.innovation_encoder, self.innovation_projection)
        group_valid = valid.any(dim=-1)
        any_valid = group_valid.any(dim=-1, keepdim=True).to(features.dtype)
        confidence = valid.to(features.dtype).mean(dim=(-1, -2)).unsqueeze(-1)
        read_cond = self.readout_projection(torch.cat((absolute, relative, confidence), dim=-1))
        return {
            'content': self.abs_scale * absolute * any_valid,
            'delta': self.ref_scale * relative * any_valid,
            'B': self.innov_scale * change * any_valid,
            'C': self.read_scale * read_cond * any_valid,
            'diagnostics': {
                'coverage': confidence,
                'physical_groups_present': group_valid,
                'reference_mask': reference_mask,
                'innovation_mask': innovation_mask,
            },
        }
