from __future__ import annotations

import torch
from torch import nn


class ExpertAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class DMLCDegradationRouter(nn.Module):
    """Route absolute, change, and protocol-response views per visible cycle."""

    def __init__(
        self,
        base_dim: int,
        response_dim: int,
        protocol_dim: int,
        hidden_dim: int,
        dropout: float,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if top_k not in {1, 2, 3}:
            raise ValueError("top_k must be in {1, 2, 3}")
        self.expert_count = 3
        self.top_k = top_k
        self.base_projection = nn.Sequential(
            nn.LayerNorm(base_dim),
            nn.Linear(base_dim, hidden_dim),
        )
        self.response_projection = nn.Sequential(
            nn.LayerNorm(response_dim),
            nn.Linear(response_dim, hidden_dim),
        )
        self.protocol_projection = nn.Sequential(
            nn.LayerNorm(protocol_dim),
            nn.Linear(protocol_dim, hidden_dim),
            nn.GELU(),
        )
        self.protocol_modulation = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        nn.init.zeros_(self.protocol_modulation[-1].weight)
        nn.init.zeros_(self.protocol_modulation[-1].bias)

        self.absolute_expert = ExpertAdapter(
            hidden_dim * 3,
            hidden_dim,
            dropout,
        )
        self.change_expert = ExpertAdapter(
            hidden_dim * 4,
            hidden_dim,
            dropout,
        )
        self.protocol_response_expert = ExpertAdapter(
            hidden_dim * 3,
            hidden_dim,
            dropout,
        )
        self.router = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.expert_count),
        )
        nn.init.normal_(self.router[-1].weight, std=1e-2)
        nn.init.zeros_(self.router[-1].bias)
        self.output_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.output_gate[-2].weight)
        nn.init.constant_(self.output_gate[-2].bias, -2.0)

        self.last_router_weights: torch.Tensor | None = None
        self.last_top2_indices: torch.Tensor | None = None
        self.last_expert_outputs: torch.Tensor | None = None
        self.last_balance_loss: torch.Tensor | None = None
        self.last_diversity_loss: torch.Tensor | None = None

    @staticmethod
    def _previous(values: torch.Tensor) -> torch.Tensor:
        return torch.cat([values[:, :1], values[:, :-1]], dim=1)

    @staticmethod
    def _causal_mean(values: torch.Tensor, window: int) -> torch.Tensor:
        cumulative = torch.cat(
            [
                torch.zeros_like(values[:, :1]),
                values.cumsum(dim=1),
            ],
            dim=1,
        )
        cycles = values.shape[1]
        end = torch.arange(1, cycles + 1, device=values.device)
        start = (end - window).clamp_min(0)
        total = cumulative[:, end] - cumulative[:, start]
        count = (end - start).to(values).reshape(1, cycles, 1)
        return total / count

    @staticmethod
    def _diversity(
        outputs: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized = torch.nn.functional.normalize(outputs.float(), dim=-1)
        similarity = torch.einsum(
            "bkmh,bknh->bkmn",
            normalized,
            normalized,
        )
        off_diagonal = ~torch.eye(
            outputs.shape[2],
            dtype=torch.bool,
            device=outputs.device,
        )
        valid = mask[:, :, None, None] & off_diagonal[None, None]
        return similarity.square()[valid].mean()

    def forward(
        self,
        base_features: torch.Tensor,
        response_features: torch.Tensor,
        protocol_features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cycle_mask = cycle_mask.bool()
        base = self.base_projection(base_features.float())
        response = self.response_projection(response_features.float())
        protocol = self.protocol_projection(protocol_features.float())
        base = base.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        response = response.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        protocol = protocol.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)

        first = response[:, :1].expand_as(response)
        previous = self._previous(response)
        short_mean = self._causal_mean(response, window=5)
        medium_mean = self._causal_mean(response, window=25)
        scale, shift = self.protocol_modulation(protocol).chunk(2, dim=-1)
        conditioned_response = response * (
            1.0 + 0.5 * torch.tanh(scale)
        ) + 0.1 * shift

        expert_outputs = torch.stack(
            [
                self.absolute_expert(
                    torch.cat([base, response, response - base], dim=-1)
                ),
                self.change_expert(
                    torch.cat(
                        [
                            response - first,
                            response - previous,
                            response - short_mean,
                            response - medium_mean,
                        ],
                        dim=-1,
                    )
                ),
                self.protocol_response_expert(
                    torch.cat(
                        [
                            base,
                            conditioned_response,
                            conditioned_response - base,
                        ],
                        dim=-1,
                    )
                ),
            ],
            dim=2,
        )
        logits = self.router(torch.cat([base, response, protocol], dim=-1))
        logits = logits.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        top_values, top_indices = torch.topk(logits, k=self.top_k, dim=-1)
        sparse_logits = torch.full_like(logits, float("-inf"))
        sparse_logits.scatter_(-1, top_indices, top_values)
        weights = torch.softmax(sparse_logits, dim=-1)
        weights = weights.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        routed = (weights.unsqueeze(-1) * expert_outputs).sum(dim=2)
        output_gate = self.output_gate(torch.cat([base, routed], dim=-1))
        residual = output_gate * routed
        residual = residual.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)

        valid_weights = weights[cycle_mask]
        importance = valid_weights.mean(dim=0)
        self.last_balance_loss = (
            importance - (1.0 / self.expert_count)
        ).square().mean()
        self.last_diversity_loss = self._diversity(
            expert_outputs,
            cycle_mask,
        )
        self.last_router_weights = weights.detach()
        self.last_top2_indices = top_indices.detach()
        self.last_expert_outputs = expert_outputs.detach()
        return residual, weights, weights


class ContextReliabilityFusion(nn.Module):
    """Continuously trade local response against longitudinal change memory."""

    def __init__(
        self,
        base_dim: int,
        response_dim: int,
        protocol_dim: int,
        hidden_dim: int,
        dropout: float,
        max_cycles: int = 100,
    ) -> None:
        super().__init__()
        self.max_cycles = max_cycles
        self.base_projection = nn.Sequential(
            nn.LayerNorm(base_dim),
            nn.Linear(base_dim, hidden_dim),
        )
        self.response_projection = nn.Sequential(
            nn.LayerNorm(response_dim),
            nn.Linear(response_dim, hidden_dim),
        )
        self.protocol_projection = nn.Sequential(
            nn.LayerNorm(protocol_dim),
            nn.Linear(protocol_dim, hidden_dim),
            nn.GELU(),
        )
        self.context_projection = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.absolute_branch = ExpertAdapter(
            hidden_dim * 3,
            hidden_dim,
            dropout,
        )
        self.change_branch = ExpertAdapter(
            hidden_dim * 4,
            hidden_dim,
            dropout,
        )
        self.reliability_router = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.normal_(self.reliability_router[-1].weight, std=1e-2)
        nn.init.zeros_(self.reliability_router[-1].bias)
        self.output_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.output_gate[-2].weight)
        nn.init.constant_(self.output_gate[-2].bias, -2.0)
        self.last_router_weights: torch.Tensor | None = None
        self.last_expert_outputs: torch.Tensor | None = None

    def forward(
        self,
        base_features: torch.Tensor,
        response_features: torch.Tensor,
        protocol_features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cycle_mask = cycle_mask.bool()
        base = self.base_projection(base_features.float())
        response = self.response_projection(response_features.float())
        protocol = self.protocol_projection(protocol_features.float())
        visible = cycle_mask.unsqueeze(-1)
        base = base.masked_fill(~visible, 0.0)
        response = response.masked_fill(~visible, 0.0)
        protocol = protocol.masked_fill(~visible, 0.0)

        first = response[:, :1].expand_as(response)
        previous = DMLCDegradationRouter._previous(response)
        short_mean = DMLCDegradationRouter._causal_mean(response, window=5)
        medium_mean = DMLCDegradationRouter._causal_mean(response, window=25)
        absolute = self.absolute_branch(
            torch.cat([base, response, response - base], dim=-1)
        )
        change = self.change_branch(
            torch.cat(
                [
                    response - first,
                    response - previous,
                    response - short_mean,
                    response - medium_mean,
                ],
                dim=-1,
            )
        )
        context_fraction = (
            cycle_mask.sum(dim=1, keepdim=True).to(base)
            / float(self.max_cycles)
        )
        context = self.context_projection(context_fraction).unsqueeze(1)
        context = context.expand(-1, base.shape[1], -1)
        weights = torch.softmax(
            self.reliability_router(
                torch.cat([base, response, protocol, context], dim=-1)
            ),
            dim=-1,
        )
        weights = weights.masked_fill(~visible, 0.0)
        experts = torch.stack([absolute, change], dim=2)
        routed = (weights.unsqueeze(-1) * experts).sum(dim=2)
        gate = self.output_gate(torch.cat([base, routed, context], dim=-1))
        residual = (gate * routed).masked_fill(~visible, 0.0)
        self.last_router_weights = weights.detach()
        self.last_expert_outputs = experts.detach()
        return residual, weights, weights
