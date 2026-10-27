"""Matched N/A/D bridge; fixed N36 A2 history, two local encoders and head.

The sole content intervention is null / absolute / self-relative RAW after the
shared source scaler.  RAW point support is distinct from the SOH cycle mask.
The common -1/0 mask context is a missingness adapter, not a new mechanism.
Original unexecuted query modules remain registered for lineage compatibility;
their parameters are disclosed separately and never presented as active capacity.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

from src.models.n1_history_query.model import N1HistoryQueryModel
from src.models.n36_change_context.model import N36Model


ARMS = ("N", "A", "D")
REGISTERED_PARAMETER_COUNT = 803204
FORWARD_PARAMETER_COUNT = 686336
UNUSED_BASE_PREFIXES = (
    "base.time_embedding.", "base.query_attention.", "base.query_norm.",
    "base.absolute_head.", "base.semantic_heads.",
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def query_cycles() -> torch.Tensor:
    """One saved, integral, 1-based canonical-cycle query contract."""
    values = np.rint(np.linspace(101, 5000, 128, dtype=np.float64)).astype(np.int64)
    return torch.from_numpy(values.copy())


def state_hash(value) -> str:
    """Original N36 key/tensor-byte recipe; shapes live in the execution lock."""
    state = value.state_dict() if hasattr(value, "state_dict") else value
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _binary_mask(mask, shape, device, label):
    _require(torch.is_tensor(mask) and tuple(mask.shape) == tuple(shape), label + "_SHAPE")
    _require(mask.device == device, label + "_DEVICE")
    _require(bool(torch.all((mask == 0) | (mask == 1))), label + "_NON_BINARY")
    return mask.bool()


def _early_reference(absolute, observed):
    """Masked linear quantiles/winsorized mean over exactly slots 1--5.

    A five-slot sort implements the same linear 25/75 quantiles as nanquantile,
    but never sends an all-NaN coordinate through arithmetic.  Infinity is only
    a sort sentinel; unsupported gathered entries are replaced before lerp.
    No sixth slot, last-valid reference or second normalization is introduced.
    """
    first = absolute[:, :5]
    valid = observed[:, :5, None, :].expand_as(first)
    count = valid.sum(1, keepdim=True)
    ordered = first.masked_fill(~valid, float("inf")).sort(dim=1).values

    def quantile(fraction):
        position = (count - 1).clamp_min(0).to(first.dtype) * fraction
        lower, upper = position.floor().long(), position.ceil().long()
        low = ordered.gather(1, lower)
        high = ordered.gather(1, upper)
        low = torch.where(count > 0, low, torch.zeros_like(low))
        high = torch.where(count > 0, high, torch.zeros_like(high))
        return torch.lerp(low, high, position - lower.to(position.dtype))

    low, high = quantile(.25), quantile(.75)
    winsorized = torch.maximum(torch.minimum(first, high), low)
    winsorized = torch.where(valid, winsorized, torch.zeros_like(winsorized))
    reference = winsorized.sum(1, keepdim=True) / count.clamp_min(1).to(first.dtype)
    # RAW support is common to the three V/I/Q channels, not inferred from values.
    reference_mask = observed[:, :5].any(1, keepdim=True)
    return reference, reference_mask


def prepare_raw_slots(raw, point_mask, arm):
    """Pure prefix transformation, accepting C phase/channel geometry only.

    raw [B,100,2,3,150] is already source-standardized. point_mask has shape
    [B,100,2,150]. This function accepts no SOH, labels, identity or future length.
    All invalid raw values are replaced before arithmetic and normalization is
    never fitted here. Returned masks describe actual observed support.
    """
    _require(arm in ARMS, "UNKNOWN_CAUSAL_DELTA_ARM")
    _require(torch.is_tensor(raw) and raw.ndim == 5 and tuple(raw.shape[1:]) == (100, 2, 3, 150)
             and raw.shape[0] > 0, "RAW_REQUIRES_B_100_2_3_150")
    _require(raw.is_floating_point(), "RAW_MUST_BE_FLOATING")
    observed = _binary_mask(point_mask, (raw.shape[0], 100, 2, 150), raw.device, "RAW_POINT_MASK")
    valid = observed[:, :, :, None, :].expand_as(raw)
    _require(bool(torch.isfinite(raw.masked_select(valid)).all()), "NONFINITE_SUPPORTED_RAW")
    safe = torch.where(valid, raw.float(), torch.zeros_like(raw, dtype=torch.float32))
    absolute = safe.permute(0, 1, 3, 2, 4).reshape(raw.shape[0], 100, 3, 300)
    flat_observed = observed.reshape(raw.shape[0], 100, 300)
    reference, reference_mask = _early_reference(absolute, flat_observed)
    common = flat_observed & reference_mask
    absolute = torch.where(common[:, :, None, :], absolute, torch.zeros_like(absolute))
    if arm == "N":
        content = torch.zeros_like(absolute)
    elif arm == "A":
        content = absolute
    else:
        content = torch.where(common[:, :, None, :], absolute - reference, torch.zeros_like(absolute))
    context = (common.to(torch.float32) - 1.)[:, :, None, :].expand(-1, -1, 3, -1)
    _require(bool(torch.isfinite(reference).all()) and bool(torch.isfinite(content).all()),
             "NONFINITE_PREPARED_RAW_SLOT")
    return dict(absolute=absolute, reference=reference, reference_mask=reference_mask,
                Mstar=common, content=content, context=context)


class CausalDeltaBridgeModel(N36Model):
    def __init__(self, arm, base):
        _require(arm in ARMS, "UNKNOWN_CAUSAL_DELTA_ARM")
        super().__init__("A2", base)
        self.arm = arm
        cycles = query_cycles()
        self.register_buffer("query_cycles", cycles)
        self.register_buffer("query_indices", cycles - 1)
        self.base.query_positions.copy_(self.query_indices.to(self.base.query_positions))
        _require(sum(p.numel() for p in self.parameters()) == REGISTERED_PARAMETER_COUNT,
                 "ORIGINAL_N36_A2_REGISTERED_PARAMETER_COUNT_CHANGED")
        active = sum(p.numel() for name, p in self.named_parameters()
                     if not name.startswith(UNUSED_BASE_PREFIXES))
        _require(active == FORWARD_PARAMETER_COUNT, "ORIGINAL_N36_A2_FORWARD_PARAMETER_GRAPH_CHANGED")

    def raw_slots(self, raw, point_mask):
        return prepare_raw_slots(raw, point_mask, self.arm)

    def representations(self, raw, physical, soh_mask, *, point_mask):
        slots = self.raw_slots(raw, point_mask)
        delta, _ = self.delta_encoder(slots["content"], soh_mask)
        context, _ = self.context_encoder(slots["context"], soh_mask)
        shared = self.soh_projection(physical)
        pre = torch.cat((delta, context), -1)
        return dict(z_delta=delta, z_context=context, shared_soh=shared,
                    pre_fusion=pre, fused=self.fusion(pre) + shared,
                    delta_input=slots["content"], context_input=slots["context"],
                    reference=slots["reference"], reference_mask=slots["reference_mask"],
                    Mstar=slots["Mstar"])

    def forward(self, raw, physical, soh_mask, anchor, point_mask):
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
        _require(torch.is_tensor(anchor) and tuple(anchor.shape) == (count,) and
                 anchor.device == raw.device and bool(torch.isfinite(anchor).all()), "INVALID_PREFIX_ANCHOR")
        _require(raw.device == self.base.query_positions.device, "MODEL_AND_INPUT_DEVICE_MISMATCH")
        physical = torch.where(valid[:, :, None], physical.float(), torch.zeros_like(physical, dtype=torch.float32))
        # N36Model.forward invokes our representations, then the unchanged
        # history/pooling/direct-head path and adds this encoded anchor once.
        return super().forward(raw, physical, valid, anchor, point_mask=point_mask)


def build(arm: str, seed: int, device="cpu"):
    """Original base seed s and A2 seed s+3600; the content arm draws no RNG.

    The returned base hash is the original base initialization BEFORE replacing
    its old query buffer; full new state hashing must include the saved integral
    grid. The common history/head hash excludes that buffer, as in old N36.
    """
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
    initial = state_hash(base)
    common = state_hash({k: v for k, v in base.state_dict().items()
                         if k.startswith(("position", "history_blocks", "history_norm", "direct_head"))})
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        torch.manual_seed(seed + 3600)
        model = CausalDeltaBridgeModel(arm, base).to(device)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    return model, initial, common
