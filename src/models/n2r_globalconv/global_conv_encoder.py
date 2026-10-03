"""The N1A/N2 C0 global Conv1D morphology extractor and shared projection."""
import torch
from torch import nn


class GlobalConvMorphologyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )

    def forward(self, curves):
        batch, cycles, channels, length = curves.shape
        if (cycles, channels, length) != (100, 4, 300):
            raise ValueError("N2R requires [B,100,4,300] legal prefix curves")
        encoded = self.conv(curves.reshape(batch * cycles, channels, length))
        return encoded.flatten(1).reshape(batch, cycles, 512)


class SharedMorphologyProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.LayerNorm(64))

    def forward(self, conv_features):
        return self.projection(conv_features)
