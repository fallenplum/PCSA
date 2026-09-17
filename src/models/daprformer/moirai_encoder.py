from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from uni2ts.common.torch_util import packed_causal_attention_mask
from uni2ts.model.moirai_moe import MoiraiMoEModule

from .encoder import BatteryEncoder


class FrozenFeatureBatteryEncoder(BatteryEncoder):
    """Project fixed pretrained battery features into the common encoder space."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 2:
            raise ValueError(f"Expected frozen features [B,F], got {tuple(x.shape)}")
        z = self.projection(x)
        return z, z.unsqueeze(1)


class MoiraiFrozenFeatureExtractor:
    """Leakage-safe fold-specific pooled representations from frozen Moirai-MoE."""

    def __init__(
        self,
        model_name: str,
        patch_size: int,
        device: torch.device,
        local_files_only: bool,
    ) -> None:
        self.module = MoiraiMoEModule.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        ).to(device)
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        if patch_size not in {int(value) for value in self.module.patch_sizes}:
            raise ValueError(f"Patch size {patch_size} not supported by {self.module.patch_sizes}")
        self.patch_size = int(patch_size)
        self.device = device
        self.feature_dim = int(self.module.d_model) * 3

    @staticmethod
    def standardize(
        x: np.ndarray,
        mask: np.ndarray,
        fit_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        samples, cycles, points, channels = x.shape
        values = x.reshape(samples, cycles * points, channels).astype(np.float32, copy=True)
        observed = mask.reshape(samples, cycles * points, channels).astype(bool, copy=True)
        observed &= np.isfinite(values)
        values[~np.isfinite(values)] = 0.0
        means = np.zeros(channels, dtype=np.float32)
        stds = np.ones(channels, dtype=np.float32)
        for channel in range(channels):
            selected = values[fit_indices, ..., channel][observed[fit_indices, ..., channel]]
            if selected.size:
                means[channel] = float(selected.mean())
                std = float(selected.std())
                stds[channel] = std if std > 1e-6 else 1.0
        values = (values - means.reshape(1, 1, -1)) / stds.reshape(1, 1, -1)
        values[~observed] = 0.0
        return values, observed, means, stds

    def _encode_batch(self, values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        batch, time_steps, channels = values.shape
        pad = (-time_steps) % self.patch_size
        if pad:
            values = F.pad(values, (0, 0, 0, pad), value=0.0)
            observed = F.pad(observed, (0, 0, 0, pad), value=False)
            time_steps = values.shape[1]
        token_steps = time_steps // self.patch_size
        target = rearrange(values, "b (seq p) c -> b (c seq) p", p=self.patch_size)
        observed_mask = rearrange(observed, "b (seq p) c -> b (c seq) p", p=self.patch_size)
        sample_id = repeat(
            torch.ones((batch, token_steps), dtype=torch.long, device=values.device),
            "b seq -> b (c seq)",
            c=channels,
        )
        time_id = repeat(
            torch.arange(token_steps, dtype=torch.long, device=values.device),
            "seq -> b c seq",
            b=batch,
            c=channels,
        ).reshape(batch, channels * token_steps)
        variate_id = repeat(
            torch.arange(channels, dtype=torch.long, device=values.device),
            "c -> b c seq",
            b=batch,
            seq=token_steps,
        ).reshape(batch, channels * token_steps)
        patch_size = torch.full_like(sample_id, fill_value=self.patch_size)
        token_observed = observed_mask.any(dim=-1)
        loc, scale = self.module.scaler(target, observed_mask, sample_id, variate_id)
        scaled = (target - loc) / scale
        representations = F.silu(self.module.in_proj(scaled, patch_size))
        representations = self.module.feat_proj(representations, patch_size)
        representations = representations + self.module.res_proj(scaled, patch_size)
        attention_mask = packed_causal_attention_mask(sample_id, time_id)
        encoded = self.module.encoder(
            representations,
            attention_mask,
            time_id=time_id,
            var_id=variate_id,
        )
        token_float = token_observed.to(encoded.dtype)
        denominator = token_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_pool = (encoded * token_float.unsqueeze(-1)).sum(dim=1) / denominator
        max_pool = encoded.masked_fill(~token_observed.unsqueeze(-1), -1e9).amax(dim=1)
        observed_time = time_id.masked_fill(~token_observed, -1)
        last_time = observed_time.amax(dim=1, keepdim=True)
        last_mask = (observed_time == last_time).to(encoded.dtype)
        last_pool = (encoded * last_mask.unsqueeze(-1)).sum(dim=1)
        last_pool = last_pool / last_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return torch.cat([mean_pool, max_pool, last_pool], dim=-1)

    def extract(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        fit_indices: np.ndarray,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values, observed, means, stds = self.standardize(x, mask, fit_indices)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(values), torch.from_numpy(observed)),
            batch_size=batch_size,
            shuffle=False,
        )
        features: list[np.ndarray] = []
        with torch.no_grad():
            for batch_values, batch_observed in loader:
                pooled = self._encode_batch(
                    batch_values.to(self.device),
                    batch_observed.to(self.device),
                )
                features.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(features, axis=0), means, stds
