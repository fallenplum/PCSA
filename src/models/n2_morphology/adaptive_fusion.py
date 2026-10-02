"""Feature-wise continuous fusion; SOH is used only in latent space."""
import torch
from torch import nn


class AdaptiveFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(129, 64), nn.GELU(), nn.Linear(64, 64), nn.Sigmoid())
        self.projection = nn.Sequential(nn.Linear(129, 128), nn.LayerNorm(128))

    def forward(self, absolute, deformation, q):
        gate = self.gate(torch.cat([absolute, deformation, q], -1))
        fused = torch.cat([gate * absolute, (1.0 - gate) * deformation, q], -1)
        return self.projection(fused), gate
