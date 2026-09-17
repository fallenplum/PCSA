from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models.BatteryMFormer import Model as BatteryMFormerModel


class HyperLowRankExtrapolation(nn.Module):
    """Identity-initialized personalized latent adapter before trajectory decode."""

    def __init__(
        self,
        base_head: nn.Linear,
        condition_dim: int,
        rank: int,
        expert_count: int,
        hidden_dim: int,
        top_k: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= expert_count:
            raise ValueError("top_k must be in [1, expert_count]")
        self.in_features = base_head.in_features
        self.out_features = base_head.out_features
        self.weight = nn.Parameter(base_head.weight.detach().clone())
        self.bias = nn.Parameter(base_head.bias.detach().clone())
        self.rank = rank
        self.expert_count = expert_count
        self.top_k = top_k
        self.latent_norm = nn.LayerNorm(self.in_features)
        self.condition_encoder = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.prefix_encoder = nn.Sequential(
            nn.LayerNorm(7),
            nn.Linear(7, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.router = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, expert_count),
        )
        self.down = nn.Parameter(
            torch.empty(expert_count, rank, self.in_features)
        )
        self.up = nn.Parameter(
            torch.zeros(expert_count, self.in_features, rank)
        )
        self.adapter_gate = nn.Parameter(torch.tensor(-2.0))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self._condition: torch.Tensor | None = None
        self._prefix: torch.Tensor | None = None
        self.last_router_weights: torch.Tensor | None = None
        self.last_input_latent: torch.Tensor | None = None
        self.last_adapted_latent: torch.Tensor | None = None

    def set_context(
        self,
        condition: torch.Tensor,
        prefix: torch.Tensor,
    ) -> None:
        self._condition = condition
        self._prefix = prefix

    def adapt_latent(self, latent: torch.Tensor) -> torch.Tensor:
        if self._condition is None or self._prefix is None:
            raise RuntimeError("Hyper adapter context was not set before decoding")
        route_logits = self.router(
            torch.cat(
                [
                    self.condition_encoder(self._condition),
                    self.prefix_encoder(self._prefix),
                ],
                dim=-1,
            )
        )
        top_values, top_indices = torch.topk(
            route_logits, self.top_k, dim=-1
        )
        sparse = torch.zeros_like(route_logits)
        top_weights = torch.softmax(top_values.float(), dim=-1).to(sparse)
        sparse.scatter_(1, top_indices, top_weights)
        normalized = self.latent_norm(latent)
        low_rank = torch.einsum("bd,mrd->bmr", normalized, self.down)
        low_rank = F.gelu(low_rank)
        updates = torch.einsum("bmr,mdr->bmd", low_rank, self.up)
        update = torch.sum(sparse.unsqueeze(-1) * updates, dim=1)
        adapted = latent + torch.sigmoid(self.adapter_gate) * update
        self.last_router_weights = sparse.detach()
        self.last_input_latent = latent
        self.last_adapted_latent = adapted
        return adapted

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        adapted = self.adapt_latent(latent)
        return F.linear(adapted, self.weight, self.bias)


class Model(BatteryMFormerModel):
    """BatteryMFormer with protocol-conditioned low-rank latent experts."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        self.output_extrapolation = HyperLowRankExtrapolation(
            self.output_extrapolation,
            condition_dim=configs.d_llm,
            rank=configs.hyper_adapter_rank,
            expert_count=configs.hyper_adapter_experts,
            hidden_dim=configs.hyper_adapter_hidden,
            top_k=configs.hyper_adapter_top_k,
            dropout=configs.hyper_adapter_dropout,
        )
        self.freeze_backbone = bool(configs.hyper_freeze_backbone)
        if self.freeze_backbone:
            for name, parameter in self.named_parameters():
                parameter.requires_grad = name.startswith(
                    "output_extrapolation."
                ) and name not in {
                    "output_extrapolation.weight",
                    "output_extrapolation.bias",
                }

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_backbone:
            for name, module in self.named_children():
                if name != "output_extrapolation":
                    module.eval()
            self.output_extrapolation.train(True)
        return self

    @staticmethod
    def _slope(values: torch.Tensor, valid: torch.Tensor, window: int) -> torch.Tensor:
        batch, length = values.shape
        counts = valid.sum(dim=1).long().clamp_min(1)
        positions = torch.arange(length, device=values.device).expand(batch, -1)
        selected = valid & (
            positions >= (counts - window).clamp_min(0).unsqueeze(1)
        )
        weights = selected.to(values)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        mean_x = (positions.to(values) * weights).sum(dim=1) / denominator
        mean_y = (values * weights).sum(dim=1) / denominator
        centered_x = positions.to(values) - mean_x.unsqueeze(1)
        covariance = (
            centered_x * (values - mean_y.unsqueeze(1)) * weights
        ).sum(dim=1)
        variance = (centered_x.square() * weights).sum(dim=1).clamp_min(1.0)
        slope = covariance / variance
        return torch.where(denominator > 1, slope, torch.zeros_like(slope))

    def _prefix_state(
        self,
        soh_input: torch.Tensor,
        curve_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        values = soh_input.squeeze(-1)
        valid = curve_attn_mask.bool()
        counts = valid.sum(dim=1).long().clamp_min(1)
        batch_index = torch.arange(len(values), device=values.device)
        last = values[batch_index, counts - 1]
        first = values[:, 0]
        short = self._slope(values, valid, 5)
        medium = self._slope(values, valid, 20)
        differences = values[:, 1:] - values[:, :-1]
        pair_valid = valid[:, 1:] & valid[:, :-1]
        volatility = torch.sqrt(
            (differences.square() * pair_valid.to(values)).sum(dim=1)
            / pair_valid.sum(dim=1).clamp_min(1).to(values)
        )
        recovery = (
            F.relu(differences) * pair_valid.to(values)
        ).sum(dim=1) / pair_valid.sum(dim=1).clamp_min(1).to(values)
        context_fraction = counts.to(values) / values.shape[1]
        return torch.stack(
            [
                last,
                last - first,
                short,
                medium,
                volatility,
                recovery,
                context_fraction,
            ],
            dim=-1,
        )

    def forward(
        self,
        cycle_curve_data,
        curve_attn_mask,
        soh_trajectory=None,
        trajectory_mask=None,
        return_components=False,
        aging_condition_embedding=None,
        soc_input=None,
        soh_input=None,
        cycle_level_features=None,
        life_labels=None,
        return_embedding=False,
    ):
        condition = aging_condition_embedding.squeeze(1).float()
        prefix = self._prefix_state(soh_input, curve_attn_mask)
        self.output_extrapolation.set_context(condition, prefix)
        return super().forward(
            cycle_curve_data=cycle_curve_data,
            curve_attn_mask=curve_attn_mask,
            soh_trajectory=soh_trajectory,
            trajectory_mask=trajectory_mask,
            return_components=return_components,
            aging_condition_embedding=aging_condition_embedding,
            soc_input=soc_input,
            soh_input=soh_input,
            cycle_level_features=cycle_level_features,
            life_labels=life_labels,
            return_embedding=return_embedding,
        )
