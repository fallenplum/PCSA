"""N/A content controls with one zero-initialized linear metadata interface.

The CausalDeltaBridge base assertions run before the new projection is added.
All arms have exactly the same registered graph and parameter initialization.
"""
from __future__ import annotations

import random
import numpy as np
import torch
from torch import nn

from src.models.causal_delta_bridge.model import (
    CausalDeltaBridgeModel, FORWARD_PARAMETER_COUNT, REGISTERED_PARAMETER_COUNT,
    UNUSED_BASE_PREFIXES, _binary_mask, _require, prepare_raw_slots, state_hash,
)
from src.models.n1_history_query.model import N1HistoryQueryModel
from src.models.n36_change_context.model import N36Model

ARMS = ("N", "A", "N+M", "A+M")


class ConditionGeneralizationModel(CausalDeltaBridgeModel):
    def __init__(self, arm, base, metadata_dim):
        _require(arm in ARMS, "UNKNOWN_CONDITION_GENERALIZATION_ARM")
        _require(type(metadata_dim) is int and metadata_dim >= 0, "METADATA_DIM_MUST_BE_NONNEGATIVE")
        # This invokes both original total/active capacity assertions unchanged.
        super().__init__(arm.split("+")[0], base)
        self.arm = arm
        self.metadata_dim = metadata_dim
        self.metadata_projection = nn.Linear(metadata_dim, 128, bias=False)
        nn.init.zeros_(self.metadata_projection.weight)
        _require(self.registered_parameters == REGISTERED_PARAMETER_COUNT + 128 * metadata_dim,
                 "NEW_WRAPPER_PARAMETER_COUNT_MISMATCH")
        _require(self.forward_active_parameters == FORWARD_PARAMETER_COUNT + 128 * metadata_dim,
                 "NEW_WRAPPER_ACTIVE_PARAMETER_COUNT_MISMATCH")

    @property
    def uses_metadata(self):
        return self.arm.endswith("+M")

    @property
    def registered_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def forward_active_parameters(self):
        return sum(p.numel() for name, p in self.named_parameters()
                   if not name.startswith(UNUSED_BASE_PREFIXES))

    def raw_slots(self, raw, point_mask):
        return prepare_raw_slots(raw, point_mask, self.arm.split("+")[0])

    def condition_embedding(self, metadata):
        _require(torch.is_tensor(metadata) and metadata.ndim == 2
                 and metadata.shape[1] == self.metadata_dim, "METADATA_SHAPE_CHANGED")
        _require(metadata.device == self.metadata_projection.weight.device,
                 "METADATA_MODEL_DEVICE_MISMATCH")
        _require(bool(torch.isfinite(metadata).all()), "NONFINITE_METADATA")
        if not self.uses_metadata:
            # Covers numeric values, category encodings and presence indicators.
            _require(bool(torch.all(metadata == 0)), "NONZERO_METADATA_IN_M0")
        return self.metadata_projection(metadata.float())

    def representations(self, raw, physical, soh_mask, *, point_mask, metadata):
        reps = super().representations(raw, physical, soh_mask, point_mask=point_mask)
        embedding = self.condition_embedding(metadata)
        _require(embedding.shape[0] == raw.shape[0], "METADATA_BATCH_MISMATCH")
        reps["metadata_embedding"] = embedding
        reps["fused"] = reps["fused"] + embedding[:, None, :] * soh_mask[:, :, None].to(embedding.dtype)
        return reps

    def forward(self, raw, physical, soh_mask, anchor, point_mask, metadata):
        # Preserve the original prefix/anchor validation before the same N36
        # history-position/pooling/direct-head/one-anchor path.
        _require(torch.is_tensor(raw) and raw.ndim == 5 and raw.shape[0] > 0,
                 "RAW_REQUIRES_NONEMPTY_BATCH")
        count = raw.shape[0]
        _require(torch.is_tensor(physical) and tuple(physical.shape) == (count, 100, 3)
                 and physical.device == raw.device, "PHYSICAL_REQUIRES_B_100_3_SAME_DEVICE")
        valid = _binary_mask(soh_mask, (count, 100), raw.device, "SOH_CYCLE_MASK")
        _require(bool(valid[:, 99].all()), "BLOCKED_MISSING_SOH100")
        _require(bool(torch.isfinite(physical.masked_select(valid[:, :, None])).all()),
                 "NONFINITE_SUPPORTED_PHYSICAL")
        _require(bool(torch.all(physical[:, :, 1:].masked_select(valid[:, :, None]) == 0)),
                 "CE_EE_MUST_BE_ZERO")
        _require(torch.is_tensor(anchor) and tuple(anchor.shape) == (count,)
                 and anchor.device == raw.device and bool(torch.isfinite(anchor).all()),
                 "INVALID_PREFIX_ANCHOR")
        _require(raw.device == self.base.query_positions.device, "MODEL_AND_INPUT_DEVICE_MISMATCH")
        physical = torch.where(valid[:, :, None], physical.float(), torch.zeros_like(physical, dtype=torch.float32))
        return N36Model.forward(self, raw, physical, valid, anchor,
                                point_mask=point_mask, metadata=metadata)


def build(arm: str, seed: int, metadata_dim: int, device="cpu"):
    """Return the model and independently named complete/legacy hashes."""
    _require(arm in ARMS and type(seed) is int, "REGISTERED_ARM_AND_INTEGER_SEED_REQUIRED")
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    base = N1HistoryQueryModel("N1-C0_DIRECT", d_model=128, history_layers=4,
        n_heads=8, hidden_dim=256, dropout=.1, query_count=128,
        context_cycles=100, horizon=5000).to(device)
    legacy_base = state_hash(base)
    legacy_common = state_hash({k: v for k, v in base.state_dict().items()
        if k.startswith(("position", "history_blocks", "history_norm", "direct_head"))})
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        torch.manual_seed(seed + 3600)
        model = ConditionGeneralizationModel(arm, base, metadata_dim).to(device)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    hashes = {
        "initial_state_sha256": state_hash(model),
        "shared_initial_sha256": state_hash(dict(model.named_parameters())),
        "legacy_base_initial_sha256": legacy_base,
        "legacy_partial_common_initial_sha256": legacy_common,
        "registered_parameters": model.registered_parameters,
        "forward_active_parameters": model.forward_active_parameters,
    }
    return model, hashes
