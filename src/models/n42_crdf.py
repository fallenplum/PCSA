"""Prefix-only, bounded condition transport; original A8 forecasting path."""
import torch
from torch import nn


def descriptors(curves):
    # Fixed bins on the existing resampled index axis, NOT calibrated SOC bins.
    x = curves[:, :, :3].float()
    return x.reshape(*x.shape[:3], 15, 20).mean(-1).flatten(-2)


class ConditionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())

    def forward(self, conditions):
        return self.net(conditions)


class ReferenceTransport(nn.Module):
    """Potential differences force G(r,c,c)=r and bounded displacement.

    Fitted on source-train cycles 6:10 only, frozen during forecasting. It cannot
    receive current curves, SOH, cycle index, domain identity or future labels.
    Early near-constant health is an assumption, not an identified causal fact.
    """
    def __init__(self, rho):
        super().__init__()
        self.context = nn.Linear(45, 16)
        self.readout = nn.Linear(16, 45)
        self.register_buffer('rho', torch.as_tensor(rho).float())
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def potential(self, reference, embedding):
        context = self.context(reference).sigmoid()
        return self.rho * self.readout(context * embedding).tanh()

    def forward(self, reference, conditions, reference_conditions, encoder):
        return reference + self.potential(reference, encoder(conditions)) - self.potential(
            reference, encoder(reference_conditions))


class UnconditionalReference(ReferenceTransport):
    def forward(self, reference, *unused):
        return reference + self.rho * self.readout(self.context(reference).sigmoid()).tanh()


class CRDFModel(nn.Module):
    def __init__(self, base, cell, encoder, transport=None):
        super().__init__()
        self.base, self.cell = base, cell
        self.condition_encoder = encoder.requires_grad_(False)
        self.transport = transport.requires_grad_(False) if transport is not None else None
        width = 71 if cell == 'B7' else 64
        self.adapter = nn.Sequential(nn.Linear(106, width), nn.GELU(), nn.Linear(width, 128))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    @property
    def query_positions(self):
        return self.base.query_positions

    def input_features(self, curves, physical):
        u = descriptors(curves)
        reference = u[:, :5].mean(1, keepdim=True)
        c = physical[:, :, 3:9].float()
        ce = self.condition_encoder(c)
        if self.cell == 'B2':
            second = torch.zeros_like(u)
            matched = reference.expand_as(u)
        elif self.cell == 'B3':
            matched = reference.expand_as(u)
            second = u - matched
        elif self.cell == 'B7':
            matched = reference.expand_as(u)
            second = matched
        else:
            matched = self.transport(reference, c, c[:, :5].mean(1, keepdim=True), self.condition_encoder)
            matched = matched.expand_as(u)
            second = u - matched
        return torch.cat([u, second, ce], -1), u, matched

    def forward(self, curves, physical, mask, anchor):
        features, u, matched = self.input_features(curves, physical)
        correction = self.adapter(features)
        h = self.base.cycle_encoder(curves, physical[:, :, :3]) + correction
        h = h + self.base.position[:, :curves.shape[1]]
        for block in self.base.history_blocks:
            h, _, _ = block(h, ~mask.bool())
        h = self.base.history_norm(h)
        w = mask[:, :, None].to(h.dtype)
        pooled = (h * w).sum(1) / w.sum(1).clamp_min(1)
        residual = self.base.direct_head(pooled, self.query_positions)
        return residual + anchor.float()[:, None], {
            'history_pooled': pooled, 'descriptor': u, 'matched_reference': matched,
            'input_token_correction': correction}
