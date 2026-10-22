"""Direct information-budget baselines, not an observer or a new mechanism.

Preprocessing chooses the information group and may drop source-constant columns.
The model receives only its resulting input dimension, with no group flag. Width
matches total trainable parameters approximately; this does not establish equal
effective capacity across different inputs. No loss, scaler, or trainer is defined.
"""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn

TARGET_PARAMETERS = 93344


class CRawInformationMLP(nn.Module):
    def __init__(self, input_dim: int, seed: int):
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, Integral) or not 1 <= input_dim <= 670:
            raise ValueError("input_dim must be an integer from 1 to 670")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer")
        self.input_dim = int(input_dim)
        self.width = round((TARGET_PARAMETERS - 16640) / (self.input_dim + 129))
        self.parameter_count = self.width * (self.input_dim + 129) + 16640
        # Seed the CPU generator only; torch.manual_seed also touches CUDA RNG.
        # The two independent seeds make the final head identical across widths.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(int(seed) + 8851)
            self.extractor = nn.Sequential(
                nn.Linear(self.input_dim, self.width, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(self.width, 128, dtype=torch.float32),
                nn.GELU(),
            )
            torch.default_generator.manual_seed(int(seed) + 9901)
            self.common_head = nn.Linear(128, 128, dtype=torch.float32)
            self.register_buffer("query_positions", torch.linspace(100, 4999, 128, dtype=torch.float32))

    def forward(self, features: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        """Return 128 encoded queries, adding this cell's encoded anchor once."""
        if not isinstance(features, torch.Tensor) or not isinstance(anchor, torch.Tensor):
            raise ValueError("features and anchor must be tensors")
        if features.ndim != 2 or features.shape[1] != self.input_dim or features.shape[0] == 0:
            raise ValueError("features must have nonempty exact shape [B,input_dim]")
        if anchor.shape != (features.shape[0],):
            raise ValueError("anchor must have exact shape [B]")
        if features.dtype != torch.float32 or anchor.dtype != torch.float32 or self.common_head.weight.dtype != torch.float32:
            raise ValueError("features, anchor and model must be FP32")
        if features.device != self.common_head.weight.device or anchor.device != features.device:
            raise ValueError("features, anchor and model must share a device")
        if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(anchor).all()):
            raise ValueError("features and anchor must be finite")
        return self.common_head(self.extractor(features)) + anchor[:, None]


def build_model(input_dim: int, seed: int) -> CRawInformationMLP:
    """Build an FP32 CPU model and restore the caller's CPU RNG state."""
    return CRawInformationMLP(input_dim, seed)
