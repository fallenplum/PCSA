"""Reference-conditioned difference modulation; no alternative prediction head.

A is the original N36 retrospective R3 graph. B/C/D retain every R3 parameter,
including its zero-context branch, and modify only its 128-wide delta tokens
before the existing fusion. The condition is prefix-observable under the old
processed-data contract; this does not establish causal upstream provenance.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn

from src.models.n36_change_context.encoders import public_soh, reference_change
from src.models.n36_mechanism_attribution.model import N36MechanismModel

ARMS = ("A", "B", "C", "D")
PREFIX_LENGTH = 100
REFERENCE_FEATURES = 45
CONDITION_FEATURES = 53
RANK = 8


def _stats_tensor(value, size, name, device, *, positive=False):
    value = torch.as_tensor(value, dtype=torch.float32, device=device)
    if value.shape != (size,) or not torch.isfinite(value).all():
        raise ValueError(f"INVALID_{name.upper()}")
    if positive and not (value > 0).all():
        raise ValueError(f"NONPOSITIVE_{name.upper()}")
    return value


def condition_raw(curves, physical, mask, physical_mean, physical_std):
    """Return float32 [B,53] without constructing or mutating a model.

    The first 45 values are channel-major means of the old winsorized first-five
    reference over 15 fixed stored-coordinate intervals of length 20. They are
    not SOC bins. The final eight values exactly use ``public_soh`` in restored
    encoded SOH units y=(SOH-.8)/.2, not in normalized physical-channel units.
    Invalid interior slots are zeroed before any arithmetic. Slots 0 and 99
    must both be observed; an absent first slot is never replaced by a value.
    Input suffixes, if present for an acceptance check, are ignored explicitly.
    """
    if curves.ndim != 4 or curves.shape[1] < 100 or tuple(curves.shape[2:]) != (4, 300):
        raise ValueError("EXPECTED_CURVES_B_AT_LEAST_100_4_300")
    b = curves.shape[0]
    if physical.ndim != 3 or physical.shape[0] != b or physical.shape[1] < 100 or physical.shape[2] != 3:
        raise ValueError("EXPECTED_PHYSICAL_B_AT_LEAST_100_3")
    if mask.ndim != 2 or mask.shape[0] != b or mask.shape[1] < 100:
        raise ValueError("EXPECTED_MASK_B_AT_LEAST_100")
    valid = mask[:, :100]
    if not torch.all((valid == 0) | (valid == 1)):
        raise ValueError("NON_BINARY_CYCLE_MASK")
    valid = valid.bool()
    if not valid[:, 0].all():
        raise ValueError("BLOCKED_MISSING_SOH_FIRST_SLOT_0")
    if not valid[:, 99].all():
        raise ValueError("BLOCKED_MISSING_ANCHOR_SLOT_99")
    means = _stats_tensor(physical_mean, 3, "physical_mean", curves.device)
    stds = _stats_tensor(physical_std, 3, "physical_std", curves.device, positive=True)
    # Keep summaries and scaler arithmetic float32 even inside a mixed-precision
    # model call. Only the subsequent learned network may run under autocast.
    with torch.autocast(device_type=curves.device.type, enabled=False):
        x = curves[:, :100].float().masked_fill(~valid[:, :, None, None], 0)
        p = physical[:, :100].float().masked_fill(~valid[:, :, None], 0)
        if not torch.isfinite(x[:, :, :3].masked_select(valid[:, :, None, None])).all():
            raise ValueError("NONFINITE_OBSERVED_CURVES")
        if not torch.isfinite(p.masked_select(valid[:, :, None])).all():
            raise ValueError("NONFINITE_OBSERVED_PHYSICAL")
        reference, _ = reference_change(x, valid)
        summary = reference.reshape(b, 3, 15, 20).mean(-1).flatten(1)
        y = (p[:, :, 0] * stds[0] + means[0]).masked_fill(~valid, 0)
        soh = public_soh(y, valid)
        result = torch.cat([summary, soh], dim=-1)
        if result.shape != (b, 53) or not torch.isfinite(result).all():
            raise ValueError("NONFINITE_OR_INVALID_CONDITION_VECTOR")
        return result


class N36ReferenceModulationModel(N36MechanismModel):
    """A=original R3; B=SOH multiplicative; C=reference additive; D=full multiply."""

    def __init__(self, arm, base):
        if arm not in ARMS:
            raise ValueError(f"UNKNOWN_REFERENCE_MODULATION_ARM:{arm}")
        # Keep the old R3 arm selector for its exact slot and validation rules.
        super().__init__("R3", base)
        self.modulation_arm = arm
        if arm == "A":
            # No new parameters or buffers: A's state_dict is exactly old R3.
            return
        self.condition_mlp = nn.Sequential(nn.Linear(53, 32), nn.GELU(), nn.Linear(32, 8))
        self.interaction_down = nn.Linear(128, 8, bias=False)
        self.interaction_up = nn.Linear(8, 128, bias=False)
        nn.init.zeros_(self.interaction_up.weight)
        self.register_buffer("physical_mean", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("physical_std", torch.ones(3, dtype=torch.float32))
        self.register_buffer("condition_mean", torch.zeros(53, dtype=torch.float32))
        self.register_buffer("condition_std", torch.ones(53, dtype=torch.float32))

    def set_condition_stats(self, physical_mean, physical_std, condition_mean, condition_std):
        """Load source-train scalers without changing any parameter or RNG state.

        Population standard deviations below 1e-6 must already have been mapped
        to 1 by the source-only fitter. A validates the same interface but keeps
        no extra state, preserving its original R3 checkpoint graph exactly.
        """
        device = next(self.parameters()).device
        values = {
            "physical_mean": _stats_tensor(physical_mean, 3, "physical_mean", device),
            "physical_std": _stats_tensor(physical_std, 3, "physical_std", device, positive=True),
            "condition_mean": _stats_tensor(condition_mean, 53, "condition_mean", device),
            "condition_std": _stats_tensor(condition_std, 53, "condition_std", device, positive=True),
        }
        if self.modulation_arm != "A":
            with torch.no_grad():
                for name, value in values.items():
                    getattr(self, name).copy_(value)
        return self

    def condition_raw(self, curves, physical, mask):
        if self.modulation_arm == "A":
            raise ValueError("ORIGINAL_R3_A_HAS_NO_CONDITION_BUFFERS")
        return condition_raw(curves, physical, mask, self.physical_mean, self.physical_std)

    def condition_inputs(self, curves, physical, mask):
        """Return the actual z-scored MLP input, including B's inactive columns."""
        raw = self.condition_raw(curves, physical, mask)
        normalized = (raw - self.condition_mean) / self.condition_std
        if self.modulation_arm == "B":
            normalized = torch.cat([torch.zeros_like(normalized[:, :45]), normalized[:, 45:]], -1)
        return raw, normalized

    def representations(self, curves, physical, mask, **kwargs):
        # A has precisely the old code path; it performs no condition work.
        reps = super().representations(curves, physical, mask, **kwargs)
        if self.modulation_arm == "A":
            return reps
        raw, normalized = self.condition_inputs(curves, physical, mask)
        coefficients = self.condition_mlp(normalized)
        projected = self.interaction_down(reps["z_delta"])
        if self.modulation_arm == "C":
            interaction = projected + coefficients[:, None, :]
        else:
            interaction = projected * coefficients[:, None, :]
        residual = self.interaction_up(interaction)
        residual = residual.masked_fill(~mask.bool()[:, :, None], 0)
        modulated = reps["z_delta"] + residual
        pre = torch.cat([modulated, reps["z_context"]], -1)
        reps.update(
            z_delta_unmodulated=reps["z_delta"], z_delta=modulated,
            condition_raw=raw, condition_input=normalized,
            condition_coefficients=coefficients, interaction_projected=projected,
            interaction_low_rank=interaction, modulation_residual=residual,
            pre_fusion=pre, fused=self.fusion(pre) + reps["shared_soh"],
        )
        return reps


def build(arm: str, seed: int, device: torch.device):
    """Build all shared R3 weights identically and restore its post-base RNG.

    B/C/D differ only in a Python arm selector. Their structure, parameter
    values and default buffers are byte-identical at the same seed. Source
    scalers are loaded afterwards and are never included in parameter hashes.
    """
    root = Path(__file__).resolve().parents[3]
    scripts = str(root / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import n36_common as original

    device = torch.device(device)
    original.seed(seed)
    base = original.n7.build_base(device)
    initial = original.thash(base.state_dict())
    common = original.thash({k: v for k, v in base.state_dict().items()
                             if k.startswith(("position", "history_blocks", "history_norm", "direct_head"))})
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state_all() if device.type == "cuda" or torch.cuda.is_initialized() else None
    try:
        torch.manual_seed(seed + 3600)
        model = N36ReferenceModulationModel(arm, base).to(device)
    finally:
        torch.set_rng_state(rng)
        if crng is not None:
            torch.cuda.set_rng_state_all(crng)
    return model, initial, common
