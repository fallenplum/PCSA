from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Frozen linear layer with a trainable low-rank residual."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / self.rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, base.out_features, bias=False)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.lora_b(self.lora_a(self.dropout(x)))
        return self.base(x) + residual * self.scale


class ResidualLoRALinear(nn.Module):
    """Frozen trained LoRA plus a zero-initialized trainable residual LoRA."""

    def __init__(
        self,
        trained: LoRALinear,
        residual_rank: int,
        residual_alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if residual_rank <= 0:
            raise ValueError("Residual LoRA rank must be positive")
        self.base = trained.base
        self.base_rank = trained.rank
        self.base_scale = trained.scale
        self.base_dropout = trained.dropout
        self.base_lora_a = trained.lora_a
        self.base_lora_b = trained.lora_b
        self.residual_rank = int(residual_rank)
        self.residual_scale = float(residual_alpha) / self.residual_rank
        self.residual_dropout = nn.Dropout(dropout)
        self.residual_lora_a = nn.Linear(
            self.base.in_features,
            self.residual_rank,
            bias=False,
        )
        self.residual_lora_b = nn.Linear(
            self.residual_rank,
            self.base.out_features,
            bias=False,
        )
        nn.init.kaiming_uniform_(
            self.residual_lora_a.weight,
            a=math.sqrt(5),
        )
        nn.init.zeros_(self.residual_lora_b.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        for parameter in self.base_lora_a.parameters():
            parameter.requires_grad_(False)
        for parameter in self.base_lora_b.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_residual = self.base_lora_b(
            self.base_lora_a(self.base_dropout(x))
        )
        residual = self.residual_lora_b(
            self.residual_lora_a(self.residual_dropout(x))
        )
        return (
            self.base(x)
            + base_residual * self.base_scale
            + residual * self.residual_scale
        )


class ConditionedResidualLoRALinear(ResidualLoRALinear):
    """Residual LoRA whose rank channels are modulated per input cycle."""

    def __init__(
        self,
        trained: LoRALinear,
        residual_rank: int,
        residual_alpha: float,
        dropout: float,
        condition_dim: int,
        condition_hidden_dim: int,
    ) -> None:
        super().__init__(
            trained=trained,
            residual_rank=residual_rank,
            residual_alpha=residual_alpha,
            dropout=dropout,
        )
        self.condition_dim = int(condition_dim)
        self.condition_gate = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, condition_hidden_dim),
            nn.GELU(),
            nn.Linear(condition_hidden_dim, residual_rank),
        )
        nn.init.zeros_(self.condition_gate[-1].weight)
        nn.init.zeros_(self.condition_gate[-1].bias)
        self._condition: torch.Tensor | None = None
        self.last_gate: torch.Tensor | None = None

    def set_condition(self, condition: torch.Tensor | None) -> None:
        self._condition = condition

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._condition is None:
            raise RuntimeError("Conditioned residual LoRA requires context")
        if x.shape[0] != self._condition.shape[0]:
            raise ValueError(
                "Condition batch does not match LoRA input: "
                f"{self._condition.shape[0]} != {x.shape[0]}"
            )
        base_residual = self.base_lora_b(
            self.base_lora_a(self.base_dropout(x))
        )
        rank_values = self.residual_lora_a(self.residual_dropout(x))
        gate = 1.0 + 0.5 * torch.tanh(
            self.condition_gate(self._condition.float())
        )
        while gate.ndim < rank_values.ndim:
            gate = gate.unsqueeze(1)
        residual = self.residual_lora_b(rank_values * gate.to(rank_values))
        self.last_gate = gate.detach()
        return (
            self.base(x)
            + base_residual * self.base_scale
            + residual * self.residual_scale
        )


def _resolve_parent(module: nn.Module, name: str) -> tuple[nn.Module, str]:
    parts = name.split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_lora_to_moirai(
    module: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    target_names: Iterable[str] = ("q_proj", "v_proj"),
) -> list[str]:
    """Freeze Moirai and attach LoRA to the requested attention projections."""

    targets = set(target_names)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    replacements: list[tuple[str, nn.Linear]] = []
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            replacements.append((name, child))
    if not replacements:
        raise ValueError(f"No LoRA targets found for {sorted(targets)}")
    replaced_names = []
    for name, child in replacements:
        parent, attribute = _resolve_parent(module, name)
        setattr(
            parent,
            attribute,
            LoRALinear(
                base=child,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
            ),
        )
        replaced_names.append(name)
    return replaced_names


def add_residual_lora_to_moirai(
    module: nn.Module,
    residual_rank: int,
    residual_alpha: float,
    dropout: float,
) -> list[str]:
    """Freeze existing LoRA branches and attach trainable residual branches."""

    replacements = [
        (name, child)
        for name, child in module.named_modules()
        if isinstance(child, LoRALinear)
    ]
    if not replacements:
        raise ValueError("No trained LoRA modules found")
    replaced_names = []
    for name, child in replacements:
        parent, attribute = _resolve_parent(module, name)
        setattr(
            parent,
            attribute,
            ResidualLoRALinear(
                trained=child,
                residual_rank=residual_rank,
                residual_alpha=residual_alpha,
                dropout=dropout,
            ),
        )
        replaced_names.append(name)
    return replaced_names


def add_conditioned_residual_lora_to_moirai(
    module: nn.Module,
    residual_rank: int,
    residual_alpha: float,
    dropout: float,
    condition_dim: int = 13,
    condition_hidden_dim: int = 16,
) -> list[str]:
    """Attach matched residual LoRA branches with sample-dependent gates."""

    replacements = [
        (name, child)
        for name, child in module.named_modules()
        if isinstance(child, LoRALinear)
    ]
    if not replacements:
        raise ValueError("No trained LoRA modules found")
    replaced_names = []
    for name, child in replacements:
        parent, attribute = _resolve_parent(module, name)
        setattr(
            parent,
            attribute,
            ConditionedResidualLoRALinear(
                trained=child,
                residual_rank=residual_rank,
                residual_alpha=residual_alpha,
                dropout=dropout,
                condition_dim=condition_dim,
                condition_hidden_dim=condition_hidden_dim,
            ),
        )
        replaced_names.append(name)
    return replaced_names


def set_conditioned_lora_context(
    module: nn.Module,
    condition: torch.Tensor | None,
) -> None:
    for child in module.modules():
        if isinstance(child, ConditionedResidualLoRALinear):
            child.set_condition(condition)


def conditioned_residual_lora_state_dict(
    module: nn.Module,
) -> dict[str, torch.Tensor]:
    prefixes = (
        ".base_lora_a.",
        ".base_lora_b.",
        ".residual_lora_a.",
        ".residual_lora_b.",
        ".condition_gate.",
    )
    return {
        name: value.detach().cpu()
        for name, value in module.state_dict().items()
        if any(prefix in name for prefix in prefixes)
    }


def load_conditioned_residual_lora_state_dict(
    module: nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    current = module.state_dict()
    missing = sorted(set(state) - set(current))
    if missing:
        raise ValueError(
            f"Conditioned LoRA checkpoint has unknown keys: {missing[:3]}"
        )
    with torch.no_grad():
        for name, value in state.items():
            current[name].copy_(value)


def curve_response_condition(
    values: torch.Tensor,
    absolute_position: torch.Tensor,
) -> torch.Tensor:
    """Summarize one normalized raw cycle without future information."""

    if values.ndim < 3 or values.shape[-1] != 3:
        raise ValueError("Expected [..., points, 3] normalized curves")
    mean = values.mean(dim=-2)
    std = values.std(dim=-2, unbiased=False)
    endpoint = values[..., -1, :] - values[..., 0, :]
    differences = values[..., 1:, :] - values[..., :-1, :]
    difference_rms = differences.square().mean(dim=-2).sqrt()
    return torch.cat(
        [
            mean,
            std,
            endpoint,
            difference_rms,
            absolute_position.unsqueeze(-1).to(values),
        ],
        dim=-1,
    ).clamp(-5.0, 5.0)


def conditioned_lora_gate_statistics(
    module: nn.Module,
) -> dict[str, float]:
    gates = [
        child.last_gate.float().reshape(-1)
        for child in module.modules()
        if (
            isinstance(child, ConditionedResidualLoRALinear)
            and child.last_gate is not None
        )
    ]
    if not gates:
        return {}
    values = torch.cat(gates)
    return {
        "gate_mean": float(values.mean()),
        "gate_std": float(values.std(unbiased=False)),
        "gate_min": float(values.min()),
        "gate_max": float(values.max()),
    }


def lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in module.state_dict().items()
        if ".lora_a." in name or ".lora_b." in name
    }


def load_lora_state_dict(
    module: nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    current = module.state_dict()
    missing = sorted(set(state) - set(current))
    if missing:
        raise ValueError(f"LoRA checkpoint has unknown keys: {missing[:3]}")
    with torch.no_grad():
        for name, value in state.items():
            current[name].copy_(value)


def merged_residual_lora_state_dict(
    module: nn.Module,
) -> tuple[dict[str, torch.Tensor], dict[str, float | int]]:
    """Merge frozen and residual branches into one inference LoRA checkpoint."""

    state: dict[str, torch.Tensor] = {}
    merged_rank = None
    dropout = None
    for name, child in module.named_modules():
        if not isinstance(child, ResidualLoRALinear):
            continue
        rank = child.base_rank + child.residual_rank
        if merged_rank is None:
            merged_rank = rank
            dropout = float(child.residual_dropout.p)
        elif merged_rank != rank:
            raise ValueError("Residual LoRA ranks must match across targets")
        merged_a = torch.cat(
            [
                child.base_lora_a.weight,
                child.residual_lora_a.weight,
            ],
            dim=0,
        )
        merged_b = torch.cat(
            [
                child.base_lora_b.weight * child.base_scale,
                child.residual_lora_b.weight * child.residual_scale,
            ],
            dim=1,
        )
        state[f"{name}.lora_a.weight"] = merged_a.detach().cpu()
        state[f"{name}.lora_b.weight"] = merged_b.detach().cpu()
    if merged_rank is None:
        raise ValueError("No residual LoRA modules found")
    return state, {
        "rank": int(merged_rank),
        "alpha": float(merged_rank),
        "dropout": float(dropout),
    }


def residual_lora_penalty(module: nn.Module) -> torch.Tensor:
    penalties = [
        child.residual_lora_b.weight.square().mean()
        for child in module.modules()
        if isinstance(child, ResidualLoRALinear)
    ]
    if not penalties:
        raise ValueError("No residual LoRA modules found")
    return torch.stack(penalties).mean()


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )
