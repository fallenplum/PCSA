from __future__ import annotations

import torch
from torch import nn


_DETERMINISTIC_INTERPOLATION_CACHE: dict[tuple[str, str, int, int], torch.Tensor] = {}


def deterministic_linear_interpolate(
    values: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Linear interpolation written as a fixed matrix multiply.

    CUDA's native ``upsample_linear1d_backward`` is not implemented for
    ``torch.use_deterministic_algorithms(True)`` on the current PyTorch/CUDA
    stack.  Building the interpolation matrix on CPU and applying it with a
    deterministic GEMM keeps the same align-corners=True semantics while
    allowing the strict reproducibility gate to run.
    """
    source = values.shape[-1]
    if source == size:
        return values
    key = (str(values.device), str(values.dtype), source, size)
    weights = _DETERMINISTIC_INTERPOLATION_CACHE.get(key)
    if weights is None:
        positions = torch.linspace(
            0.0,
            float(source - 1),
            size,
            dtype=torch.float64,
        )
        left = positions.floor().long()
        right = positions.ceil().long()
        fraction = positions - left.to(torch.float64)
        cpu_weights = torch.zeros(size, source, dtype=torch.float32)
        rows = torch.arange(size)
        cpu_weights[rows, left] += (1.0 - fraction).to(torch.float32)
        cpu_weights[rows, right] += fraction.to(torch.float32)
        weights = cpu_weights.to(device=values.device, dtype=values.dtype)
        _DETERMINISTIC_INTERPOLATION_CACHE[key] = weights
    return torch.matmul(values, weights.transpose(0, 1))


class ResidualFeedForward(nn.Module):
    def __init__(self, hidden_dim: int, expansion_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, expansion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class SOCPatchCycleEncoder(nn.Module):
    """Encode local SOC regions and softly pool them into cycle tokens."""

    def __init__(
        self,
        input_channels: int,
        points_per_cycle: int,
        patch_length: int,
        patch_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if points_per_cycle % patch_length != 0:
            raise ValueError("points_per_cycle must be divisible by patch_length")
        self.patch_count = points_per_cycle // patch_length
        self.patch_projection = nn.Conv1d(
            input_channels,
            patch_dim,
            kernel_size=patch_length,
            stride=patch_length,
        )
        self.patch_position = nn.Parameter(
            torch.zeros(1, 1, self.patch_count, patch_dim)
        )
        self.patch_mixer = ResidualFeedForward(
            patch_dim,
            patch_dim * 2,
            dropout,
        )
        self.patch_score = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(patch_dim * 2),
            nn.Linear(patch_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.patch_position, std=0.02)

    def forward(
        self,
        curves: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, cycles, channels, points = curves.shape
        flattened = curves.reshape(batch * cycles, channels, points)
        patches = self.patch_projection(flattened).transpose(1, 2)
        patches = patches.view(batch, cycles, self.patch_count, -1)
        patches = self.patch_mixer(patches + self.patch_position)
        scores = self.patch_score(patches).squeeze(-1)
        weights = scores.softmax(dim=-1)
        attentive = (patches * weights.unsqueeze(-1)).sum(dim=2)
        average = patches.mean(dim=2)
        cycle_tokens = self.output(torch.cat([attentive, average], dim=-1))
        cycle_tokens = cycle_tokens * cycle_mask.unsqueeze(-1).to(cycle_tokens)
        return cycle_tokens, weights


class BudgetAwareQueryPool(nn.Module):
    """Learn degradation queries whose priors depend on the visible budget."""

    def __init__(
        self,
        hidden_dim: int,
        num_queries: int,
        n_heads: int,
        max_cycles: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.max_cycles = max_cycles
        self.queries = nn.Parameter(torch.zeros(1, num_queries, hidden_dim))
        self.budget_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.queries, std=0.02)

    def forward(
        self,
        cycle_tokens: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = len(cycle_tokens)
        budget = cycle_mask.sum(dim=1, keepdim=True).to(cycle_tokens)
        budget = budget / float(self.max_cycles)
        queries = self.queries.expand(batch, -1, -1)
        queries = queries + self.budget_embedding(budget).unsqueeze(1)
        pooled, attention = self.cross_attention(
            queries,
            cycle_tokens,
            cycle_tokens,
            key_padding_mask=~cycle_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        return self.norm(queries + pooled), attention


class StagePyramidPool(nn.Module):
    """Pool relative early/middle/late stages at multiple resolutions."""

    def __init__(
        self,
        hidden_dim: int,
        bins: tuple[int, ...],
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.bins = bins
        self.total_tokens = sum(bins)
        self.scorers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in bins
            ]
        )
        self.stage_position = nn.Parameter(
            torch.zeros(1, self.total_tokens, hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.mixer = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        nn.init.normal_(self.stage_position, std=0.02)

    def forward(
        self,
        cycle_tokens: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rank = cycle_mask.cumsum(dim=1) - 1
        budget = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1)
        fraction = (rank.to(cycle_tokens) + 0.5) / budget.to(cycle_tokens)
        pooled_tokens = []
        token_masks = []
        all_weights = []
        for bin_count, scorer in zip(self.bins, self.scorers):
            assignment = torch.floor(fraction * bin_count).long()
            assignment = assignment.clamp(0, bin_count - 1)
            scores = scorer(cycle_tokens).squeeze(-1)
            for bin_index in range(bin_count):
                member = cycle_mask & (assignment == bin_index)
                logits = scores.masked_fill(~member, -1e4)
                weights = logits.softmax(dim=-1) * member.to(scores)
                weights = weights / weights.sum(
                    dim=-1,
                    keepdim=True,
                ).clamp_min(1e-6)
                pooled_tokens.append(
                    (cycle_tokens * weights.unsqueeze(-1)).sum(dim=1)
                )
                token_masks.append(member.any(dim=1))
                all_weights.append(weights)
        pooled = torch.stack(pooled_tokens, dim=1)
        token_mask = torch.stack(token_masks, dim=1)
        pooled = pooled + self.stage_position
        pooled = pooled.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        pooled = self.mixer(
            pooled,
            src_key_padding_mask=~token_mask,
        )
        pooled = pooled.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return pooled, torch.stack(all_weights, dim=1)


class TrajectoryHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        pred_len: int,
        anchor_count: int,
        decoder: str,
        dropout: float,
        linear_initialization: bool,
    ) -> None:
        super().__init__()
        if decoder not in {"direct", "anchor"}:
            raise ValueError(f"Unknown trajectory decoder: {decoder}")
        self.pred_len = pred_len
        self.decoder = decoder
        output_dim = pred_len if decoder == "direct" else anchor_count
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, output_dim),
        )
        if linear_initialization:
            with torch.no_grad():
                self.net[-1].weight.zero_()
                self.net[-1].bias.copy_(
                    torch.linspace(1.0, 0.0, output_dim)
                )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        trajectory = self.net(representation)
        if self.decoder == "anchor":
            trajectory = deterministic_linear_interpolate(
                trajectory.unsqueeze(1), self.pred_len
            ).squeeze(1)
        return trajectory


class Model(nn.Module):
    """Budget-aware raw-cycle encoder for full SOH trajectory forecasting."""

    def __init__(self, configs) -> None:
        super().__init__()
        if configs.input_mode != "current_voltage":
            raise ValueError("DegradationQueryFormer requires current_voltage input")
        self.configs = configs
        hidden_dim = configs.d_model
        max_cycles = configs.early_cycle_threshold - configs.seq_len + 1
        patch_length = getattr(configs, "dq_patch_length", 15)
        patch_dim = getattr(configs, "dq_patch_dim", 64)
        num_queries = getattr(configs, "dq_num_queries", 8)
        cycle_layers = getattr(configs, "dq_cycle_layers", 2)
        anchor_count = getattr(configs, "dq_anchor_count", 128)
        decoder = getattr(configs, "dq_decoder", "direct")
        pooling = getattr(configs, "dq_pooling", "query")
        pyramid_bins = tuple(
            int(value)
            for value in str(
                getattr(configs, "dq_pyramid_bins", "1,4,8")
            ).split(",")
            if value
        )
        linear_initialization = bool(
            getattr(configs, "dq_linear_initialization", 0)
        )

        self.max_cycles = max_cycles
        self.cycle_encoder = SOCPatchCycleEncoder(
            input_channels=3,
            points_per_cycle=configs.charge_discharge_length,
            patch_length=patch_length,
            patch_dim=patch_dim,
            hidden_dim=hidden_dim,
            dropout=configs.dropout,
        )
        self.delta_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(configs.dropout),
        )
        self.cycle_position = nn.Parameter(
            torch.zeros(1, max_cycles, hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=configs.n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer,
            num_layers=cycle_layers,
            enable_nested_tensor=False,
        )
        self.pooling = pooling
        if pooling == "query":
            self.pool = BudgetAwareQueryPool(
                hidden_dim=hidden_dim,
                num_queries=num_queries,
                n_heads=configs.n_heads,
                max_cycles=max_cycles,
                dropout=configs.dropout,
            )
            pooled_token_count = num_queries
        elif pooling == "pyramid":
            self.pool = StagePyramidPool(
                hidden_dim=hidden_dim,
                bins=pyramid_bins,
                n_heads=configs.n_heads,
                dropout=configs.dropout,
            )
            pooled_token_count = sum(pyramid_bins)
        else:
            raise ValueError(f"Unknown cycle pooling mode: {pooling}")
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * (pooled_token_count + 1)),
            nn.Linear(
                hidden_dim * (pooled_token_count + 1),
                hidden_dim * 2,
            ),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.trajectory_head = TrajectoryHead(
            hidden_dim=hidden_dim,
            pred_len=configs.pred_len,
            anchor_count=anchor_count,
            decoder=decoder,
            dropout=configs.dropout,
            linear_initialization=linear_initialization,
        )
        self.last_cycle_attention: torch.Tensor | None = None
        self.last_soc_attention: torch.Tensor | None = None
        nn.init.normal_(self.cycle_position, std=0.02)

    def forecast(
        self,
        cycle_curve_data: torch.Tensor,
        curve_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        cycle_mask = curve_attn_mask.bool()
        curves = cycle_curve_data * cycle_mask[:, :, None, None].to(
            cycle_curve_data
        )
        cycle_tokens, soc_attention = self.cycle_encoder(curves, cycle_mask)
        first = cycle_tokens[:, :1].expand_as(cycle_tokens)
        previous = torch.cat(
            [cycle_tokens[:, :1], cycle_tokens[:, :-1]],
            dim=1,
        )
        tokens = self.delta_projection(
            torch.cat(
                [cycle_tokens, cycle_tokens - first, cycle_tokens - previous],
                dim=-1,
            )
        )
        tokens = tokens + self.cycle_position[:, : tokens.shape[1]]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(
            tokens,
            src_key_padding_mask=~cycle_mask,
        )
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        pooled_tokens, cycle_attention = self.pool(tokens, cycle_mask)
        mean_token = tokens.sum(dim=1) / cycle_mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1).to(tokens)
        representation = self.fusion(
            torch.cat([pooled_tokens.flatten(1), mean_token], dim=-1)
        )
        self.last_cycle_attention = cycle_attention.detach()
        self.last_soc_attention = soc_attention.detach()
        return self.trajectory_head(representation)

    def forward(
        self,
        cycle_curve_data=None,
        curve_attn_mask=None,
        soh_input=None,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        aging_condition_embedding=None,
        soh_trajectory=None,
        trajectory_mask=None,
        soc_input=None,
        cycle_level_features=None,
        life_labels=None,
        return_embedding=False,
    ):
        del (
            soh_input,
            x_mark_enc,
            x_dec,
            x_mark_dec,
            aging_condition_embedding,
            soh_trajectory,
            trajectory_mask,
            soc_input,
            cycle_level_features,
            life_labels,
            return_embedding,
        )
        output = self.forecast(cycle_curve_data, curve_attn_mask)
        if self.training:
            zero = output.new_zeros(())
            return output, zero, zero, zero, zero
        return output
