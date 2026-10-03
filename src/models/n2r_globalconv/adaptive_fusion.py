from torch import nn
import torch


class GlobalAdaptiveFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(129, 64), nn.GELU(), nn.Linear(64, 64), nn.Sigmoid())
        self.projection = nn.Sequential(nn.Linear(129, 128), nn.LayerNorm(128))

    def forward(self, absolute, second, q):
        gate = self.gate(torch.cat([absolute, second, q], dim=-1))
        fused = torch.cat([gate * absolute, (1.0 - gate) * second, q], dim=-1)
        return self.projection(fused), gate
