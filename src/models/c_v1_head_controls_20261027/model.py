"""Three conventional heads; input is frozen H and the observed encoded anchor.

No encoder, labels, masks, identities, lifetime, or future length is accepted.
Heads have nearly equal total parameters, not identical effective capacity or
initial weights.  Linear/MHA/LayerNorm use ordinary stock PyTorch initializers.
Standard attention contains familiar symmetries (e.g. key-bias translation);
parameter-count matching does not remove these function-space redundancies.
"""
from __future__ import annotations

import torch
from torch import nn


ARMS = ("POOL_NODES", "TOKEN_QUERY", "POOL_FUNCTION")
PARAMETER_COUNTS = {"POOL_NODES": 24832, "TOKEN_QUERY": 24815, "POOL_FUNCTION": 24821}


def query_positions() -> torch.Tensor:
    """The exact original C-v1 FP32 inference grid, independent of labels."""
    return torch.linspace(100.0, 4999.0, 128, dtype=torch.float32)


class MatchedHead(nn.Module):
    def __init__(self, arm: str, positions: torch.Tensor | None = None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown registered head")
        self.arm = arm
        grid = query_positions() if positions is None else positions.detach().clone()
        if grid.device.type != "cpu" or grid.dtype != torch.float32 or grid.shape != (128,):
            raise ValueError("positions must be the original CPU FP32 [128] grid")
        if not torch.equal(grid, query_positions()):
            raise ValueError("Original C-v1 query positions changed")
        self.register_buffer("query_positions", grid, persistent=True)
        if arm == "POOL_NODES":
            self.readout = nn.Sequential(nn.Linear(64, 128, dtype=torch.float32), nn.GELU(),
                                         nn.Dropout(.1), nn.Linear(128, 128, dtype=torch.float32))
        elif arm == "TOKEN_QUERY":
            self.time_projection = nn.Linear(2, 64, dtype=torch.float32)
            self.attention = nn.MultiheadAttention(64, 2, dropout=.1, batch_first=True,
                                                   dtype=torch.float32)
            self.query_norm = nn.LayerNorm(64, dtype=torch.float32)
            self.readout = nn.Sequential(nn.Linear(64, 119, dtype=torch.float32), nn.GELU(),
                                         nn.Dropout(.1), nn.Linear(119, 1, dtype=torch.float32))
        else:
            self.readout = nn.Sequential(nn.Linear(66, 365, dtype=torch.float32), nn.GELU(),
                                         nn.Dropout(.1), nn.Linear(365, 1, dtype=torch.float32))
        actual = sum(parameter.numel() for parameter in self.parameters())
        if actual != PARAMETER_COUNTS[arm]:
            raise RuntimeError("Registered active-head parameter count changed")

    def time_features(self) -> torch.Tensor:
        h = (self.query_positions - 99.0) / 4900.0
        return torch.stack((h, h.square()), dim=-1)

    def residual(self, H: torch.Tensor) -> torch.Tensor:
        if H.ndim != 3 or H.shape[0] < 1 or H.shape[1:] != (100, 64):
            raise ValueError("Frozen H must have exact shape [B,100,64]")
        if H.dtype != torch.float32 or H.device.type != "cpu" or not bool(torch.isfinite(H).all()):
            raise ValueError("Frozen H must be finite CPU FP32")
        if self.arm == "POOL_NODES":
            return self.readout(H.mean(dim=1))
        time = self.time_features()
        if self.arm == "TOKEN_QUERY":
            query = self.time_projection(time).unsqueeze(0).expand(H.shape[0], -1, -1)
            attended, _ = self.attention(query, H, H, need_weights=False)
            return self.readout(self.query_norm(query + attended)).squeeze(-1)
        pooled = H.mean(dim=1).unsqueeze(1).expand(-1, len(time), -1)
        condition = time.unsqueeze(0).expand(H.shape[0], -1, -1)
        return self.readout(torch.cat((pooled, condition), dim=-1)).squeeze(-1)

    def forward(self, H: torch.Tensor, z100: torch.Tensor) -> torch.Tensor:
        if z100.shape != (H.shape[0],) or z100.dtype != torch.float32 or z100.device.type != "cpu":
            raise ValueError("Observed encoded z100 must have exact CPU FP32 shape [B]")
        if not bool(torch.isfinite(z100).all()):
            raise ValueError("Nonfinite observed anchor")
        return self.residual(H) + z100[:, None]


def build_head(arm: str, seed: int, positions: torch.Tensor | None = None) -> MatchedHead:
    """Reset the same CPU seed per arm; different structures have different weights."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    torch.manual_seed(seed)
    return MatchedHead(arm, positions).cpu()
