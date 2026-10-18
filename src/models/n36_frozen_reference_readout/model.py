"""Three lightweight readouts on a fully frozen, independently verified A.

The input condition uses the *existing* source-training condition statistics.
Its first 45 channel-major entries become 15 stored-coordinate tokens; these
are neither physical SOC intervals nor a new feature/scaler fit.  Only the
new head is trained.  There is no joint fine-tuning or new anchor operation.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

ARMS = ("R1", "R2", "R3")
HISTORY_WIDTH = 128
SOH_FEATURES = 8
REFERENCE_TOKENS = 15
WIDTH = 32
HORIZON_ORIGIN = 99.0
HORIZON_SCALE = 4900.0


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def fixed_horizon_features(query_positions: torch.Tensor) -> torch.Tensor:
    """Known record offsets only, independent of labels, masks and lifetimes.

    The eight coordinates are h, sin(pi*h), cos(pi*h), sin(2*pi*h),
    cos(2*pi*h), sin(4*pi*h), cos(4*pi*h), and one.  A query at slot 99
    has h=0.  No zero-at-origin constraint is imposed on the new correction.
    """
    positions = torch.as_tensor(query_positions, dtype=torch.float32)
    if positions.ndim != 1 or not positions.numel() or not torch.isfinite(positions).all():
        raise ValueError("EXPECTED_FINITE_NONEMPTY_QUERY_POSITIONS")
    if not (positions >= HORIZON_ORIGIN).all():
        raise ValueError("QUERY_POSITION_BEFORE_PREFIX_ANCHOR")
    h = (positions - HORIZON_ORIGIN) / HORIZON_SCALE
    return torch.stack([
        h, torch.sin(math.pi * h), torch.cos(math.pi * h),
        torch.sin(2 * math.pi * h), torch.cos(2 * math.pi * h),
        torch.sin(4 * math.pi * h), torch.cos(4 * math.pi * h),
        torch.ones_like(h),
    ], dim=-1)


def _fixed_position_encoding(length: int, width: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, width, 2, dtype=torch.float32)
                          * (-math.log(10000.0) / width))
    result = torch.zeros(length, width, dtype=torch.float32)
    result[:, 0::2] = torch.sin(position * frequency)
    result[:, 1::2] = torch.cos(position * frequency)
    return result


def reference_tokens_from_condition(normalized_condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the already standardized original 53-vector without refitting.

    Existing condition summaries are channel-major [3,15].  Attention expects
    [15,3].  Standardization precedes this permutation, retaining every old
    source-training mean/std entry and the eight original SOH definitions.
    """
    if normalized_condition.ndim != 2 or normalized_condition.shape[1] != 53:
        raise ValueError("EXPECTED_NORMALIZED_CONDITION_B_53")
    if not torch.isfinite(normalized_condition).all():
        raise ValueError("NONFINITE_NORMALIZED_CONDITION")
    reference = normalized_condition[:, :45].reshape(-1, 3, REFERENCE_TOKENS).transpose(1, 2).contiguous()
    return reference, normalized_condition[:, 45:]


def _seeded_module(seed: int, factory) -> nn.Module:
    # CPU-only initialization streams do not consume the caller's RNG or CUDA
    # RNG.  Common modules consequently have identical tensors in all arms.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return factory()


class FrozenReferenceReadoutHead(nn.Module):
    """R1=no reference; R2=ordinary pooled reference; R3=cross-attention.

    All heads concatenate the shared 32-wide state/SOH/h query and a useful
    second 32-wide branch. R1's branch transforms that query. R2's branch is
    a query-independent pooled reference transform. R3 reads the 15 local
    tokens with two-head cross-attention. Their actual trainable counts are
    12,033 / 12,033 / 12,033. Bias-free ordinary branches supply useful
    transformations instead of inactive parameters for exact matching.

    No unused padding parameters are registered. Attention bias is disabled:
    in particular a key bias would cancel exactly inside the softmax.
    """

    def __init__(self, arm: str, query_positions: torch.Tensor, seed: int = 0):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"UNKNOWN_FROZEN_READOUT_ARM:{arm}")
        self.arm = arm
        positions = torch.as_tensor(query_positions, dtype=torch.float32).detach().clone()
        self.register_buffer("query_positions", positions)
        self.register_buffer("horizon_features", fixed_horizon_features(positions))
        self.query_mlp = _seeded_module(seed + 18001, lambda: nn.Sequential(
            nn.Linear(HISTORY_WIDTH + SOH_FEATURES + 8, WIDTH), nn.GELU(),
            nn.Linear(WIDTH, WIDTH), nn.GELU(),
        ))
        if arm == "R1":
            self.condition_branch = _seeded_module(seed + 18002, lambda: nn.Sequential(
                nn.Linear(WIDTH, 66, bias=False), nn.GELU(), nn.Linear(66, WIDTH, bias=False),
            ))
        else:
            self.reference_projection = _seeded_module(seed + 18003, lambda: nn.Linear(3, WIDTH))
            self.register_buffer("reference_position", _fixed_position_encoding(REFERENCE_TOKENS, WIDTH))
            if arm == "R2":
                self.condition_branch = _seeded_module(seed + 18004, lambda: nn.Sequential(
                    nn.Linear(WIDTH, 64, bias=False), nn.GELU(), nn.Linear(64, WIDTH, bias=False),
                ))
            else:
                self.reference_attention = _seeded_module(seed + 18005, lambda: nn.MultiheadAttention(
                    WIDTH, 2, dropout=0.0, bias=False, batch_first=True,
                ))
        self.readout = _seeded_module(seed + 18006, lambda: nn.Sequential(
            nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1),
        ))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def _validate_inputs(self, pooled: torch.Tensor, soh: torch.Tensor, reference: torch.Tensor | None):
        if pooled.ndim != 2 or pooled.shape[1] != HISTORY_WIDTH:
            raise ValueError("EXPECTED_FROZEN_HISTORY_B_128")
        if soh.shape != (pooled.shape[0], SOH_FEATURES):
            raise ValueError("EXPECTED_PREFIX_SOH_B_8")
        if not torch.isfinite(pooled).all() or not torch.isfinite(soh).all():
            raise ValueError("NONFINITE_FROZEN_HISTORY_OR_SOH")
        if self.arm != "R1":
            if reference is None or reference.shape != (pooled.shape[0], REFERENCE_TOKENS, 3):
                raise ValueError("EXPECTED_REFERENCE_B_15_3")
            if not torch.isfinite(reference).all():
                raise ValueError("NONFINITE_REFERENCE")

    def forward_with_details(self, pooled: torch.Tensor, soh: torch.Tensor,
                             reference: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        self._validate_inputs(pooled, soh, reference)
        batch, queries = pooled.shape[0], self.query_positions.numel()
        # Cache boundaries are explicit. The trained head cannot propagate a
        # gradient into the original A or source-derived, fixed summaries.
        pooled, soh = pooled.detach(), soh.detach()
        joined = torch.cat([
            pooled[:, None, :].expand(-1, queries, -1),
            soh[:, None, :].expand(-1, queries, -1),
            self.horizon_features[None].expand(batch, -1, -1),
        ], dim=-1)
        query = self.query_mlp(joined)
        details: dict[str, Any] = {"query": query}
        if self.arm == "R1":
            branch = self.condition_branch(query)
        else:
            reference = reference.detach()
            tokens = torch.nn.functional.gelu(
                self.reference_projection(reference) + self.reference_position[None])
            details["reference_tokens"] = tokens
            if self.arm == "R2":
                # There is no query-dependent weighting or attention here.
                pooled_reference = tokens.mean(dim=1)
                branch = self.condition_branch(pooled_reference)[:, None, :].expand(-1, queries, -1)
                details["pooled_reference"] = pooled_reference
            else:
                branch, weights = self.reference_attention(
                    query, tokens, tokens, need_weights=True, average_attn_weights=False,
                )
                details["attention_weights"] = weights
        details["readout_branch"] = branch
        correction = self.readout(torch.cat([query, branch], dim=-1)).squeeze(-1)
        details["correction"] = correction
        return correction, details

    def forward(self, pooled: torch.Tensor, soh: torch.Tensor,
                reference: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_with_details(pooled, soh, reference)[0]


def build_head(arm: str, seed: int, query_positions: torch.Tensor,
               device: torch.device | str = "cpu") -> FrozenReferenceReadoutHead:
    """Construct only a new head; an existing A checkpoint is never rebuilt."""
    return FrozenReferenceReadoutHead(arm, query_positions, seed=seed).to(device)


class FrozenBackboneReadout(nn.Module):
    """Optional live wrapper, mathematically equivalent to cached A features.

    The runner may instead cache A's original predictions and pooled history
    once and train just ``head``. A is always evaluated under no_grad, remains
    in eval mode even after ``train()``, and has no trainable parameters. The
    original prediction already contains A's anchor exactly once.
    """

    def __init__(self, backbone: nn.Module, head: FrozenReferenceReadoutHead):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, mask: torch.Tensor,
                anchor: torch.Tensor, normalized_condition: torch.Tensor):
        self.backbone.eval()
        with torch.no_grad():
            baseline, reps = self.backbone(curves, physical, mask, anchor)
            pooled = reps["history_pooled"].detach()
        reference, soh = reference_tokens_from_condition(normalized_condition)
        correction, details = self.head.forward_with_details(pooled, soh, reference)
        if correction.shape != baseline.shape:
            raise ValueError("BASELINE_QUERY_SHAPE_MISMATCH")
        return baseline.detach() + correction, {
            "baseline_prediction": baseline.detach(), "history_pooled": pooled,
            **details,
        }
