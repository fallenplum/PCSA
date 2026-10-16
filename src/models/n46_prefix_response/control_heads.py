"""Parameter-matched controls. All consume the same detached base features."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class GenericCorrection(nn.Module):
    """C_POOL: 130->29->128 + global zero-start scalar; 7,640 parameters."""
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(130, 29), nn.Tanh(), nn.Linear(29, 128))
        self.gamma_raw = nn.Parameter(torch.zeros(()))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, pooled: Tensor, anchor: Tensor) -> Tensor:
        # N46-E01: honor the registered FP32-head contract under base AMP.
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            u = torch.cat((pooled.detach().float(), anchor.detach().float()[:, None],
                           pooled.new_ones((pooled.shape[0], 1)).float()), -1)
            return torch.tanh(self.gamma_raw) * self.net(u)


class DirectResponseCorrection(nn.Module):
    """C_RESP: 154->27->128 + zero-start scalar; 7,770 parameters.

    The original innovations and their validity mask are provided, not only
    absolute SOH levels. This is a strong control for 'response as a feature'.
    """
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(154, 27), nn.Tanh(), nn.Linear(27, 128))
        self.gamma_raw = nn.Parameter(torch.zeros(()))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, pooled: Tensor, anchor: Tensor, response: Tensor, mask: Tensor) -> Tensor:
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            r = torch.where(mask.bool(), response.detach().float(), 0.0)
            u = torch.cat((pooled.detach().float(), anchor.detach().float()[:, None],
                           pooled.new_ones((pooled.shape[0], 1)).float(), r, mask.float()), -1)
            return torch.tanh(self.gamma_raw) * self.net(u)
