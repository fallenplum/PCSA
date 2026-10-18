"""Matched N36 encoder/input interventions, without changing the old models.

Inputs have already passed the original source-train normalization.  In
particular, R3 does not fit a second scaler for its self-relative difference.
This module makes no claim that the legacy processed SOH is prefix-causal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from src.models.n36_change_context.encoders import reference_change
from src.models.n36_change_context.model import N36Model

ARMS = ("R0", "R1", "R2", "R3")


class N36MechanismModel(N36Model):
    """R0 uses A1; R1/R2/R3 all instantiate the complete original A2 graph.

    The two local branches remain instantiated even with constant zero slots.
    A zero-input projection can have zero weight gradients while its bias and
    subsequent operations remain learnable.  Original unused base query heads
    are also retained, matching the original N36 parameter registration.
    """

    def __init__(self, arm, base):
        if arm not in ARMS:
            raise ValueError(f"UNKNOWN_ATTRIBUTION_ARM:{arm}")
        super().__init__("A1" if arm == "R0" else "A2", base)
        self.arm = arm

    def _prepare(self, curves, physical, mask):
        if curves.ndim != 4 or tuple(curves.shape[1:]) != (100, 4, 300):
            raise ValueError("EXPECTED_CURVES_B_100_4_300")
        if physical.shape != (curves.shape[0], 100, 3):
            raise ValueError("EXPECTED_PHYSICAL_B_100_3")
        if mask.shape != curves.shape[:2]:
            raise ValueError("EXPECTED_MASK_B_100")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("NON_BINARY_CYCLE_MASK")
        valid = mask.bool()
        # This is the original N32 fixed-prefix anchor eligibility condition.
        if not valid[:, 99].all():
            raise ValueError("BLOCKED_MISSING_ANCHOR_SLOT_99")
        if not torch.isfinite(physical.masked_select(valid[:, :, None])).all():
            raise ValueError("NONFINITE_OBSERVED_PHYSICAL")
        if self.arm == "R0":
            observed = curves[:, :, 3:4].masked_select(valid[:, :, None, None])
        elif self.arm in {"R2", "R3"}:
            observed = curves[:, :, :3].masked_select(valid[:, :, None, None])
        else:
            observed = curves.new_empty(0)
        if not torch.isfinite(observed).all():
            raise ValueError("NONFINITE_OBSERVED_CURVES")
        # masked_fill, rather than multiplication, prevents NaN * 0 leakage.
        # For finite legacy inputs R3's invalid deltas were already exactly
        # zero; R0's cycle encoder is independent across cycle slots.
        curves = curves.masked_fill(~valid[:, :, None, None], 0)
        physical = physical.masked_fill(~valid[:, :, None], 0)
        return curves, physical, valid

    def raw_slots(self, curves, mask):
        """Return the actual delta/context slots for acceptance and diagnosis.

        ``curves`` must have original source-train-standardized values.  The
        mismatch diagnostic may replace delta only after these slots exist.
        """
        x = curves[:, :, :3].float().masked_fill(~mask.bool()[:, :, None, None], 0)
        if self.arm == "R1":
            delta = torch.zeros_like(x)
        elif self.arm == "R2":
            delta = x
        elif self.arm == "R3":
            safe_curves = curves.masked_fill(~mask.bool()[:, :, None, None], 0)
            _, delta = reference_change(safe_curves, mask)
        else:
            raise ValueError("R0_HAS_NO_A2_RAW_SLOTS")
        return delta, torch.zeros_like(delta)

    def representations(self, curves, physical, mask, donor_delta=None, delta_override=None, **kwargs):
        if kwargs:
            raise ValueError("UNREGISTERED_INTERVENTION_ARGUMENT")
        if delta_override is not None:
            if donor_delta is not None:
                raise ValueError("DUPLICATE_DELTA_OVERRIDE_ARGUMENT")
            donor_delta = delta_override
        if self.arm == "R0":
            if donor_delta is not None:
                raise ValueError("DELTA_MISMATCH_IS_R3_ONLY")
            curves = curves.clone()
            curves[:, :, :3] = 0
            return {"fused": self.base.cycle_encoder(curves, physical),
                    "shared_soh": physical[:, :, 0:1]}
        delta, context = self.raw_slots(curves, mask)
        if donor_delta is not None:
            if self.arm != "R3":
                raise ValueError("DELTA_MISMATCH_IS_R3_ONLY")
            if donor_delta.shape != delta.shape:
                raise ValueError("DONOR_DELTA_SHAPE_MISMATCH")
            if not torch.isfinite(donor_delta.masked_select(mask[:, :, None, None].bool())).all():
                raise ValueError("NONFINITE_OBSERVED_DONOR_DELTA")
            # Donor support compatibility must be checked by the registered
            # donor map before this forward; no mask can be inferred from 0s.
            delta = donor_delta.masked_fill(~mask[:, :, None, None].bool(), 0)
        zd, _ = self.delta_encoder(delta, mask)
        zc, _ = self.context_encoder(context, mask)
        shared = self.soh_projection(physical)
        pre = torch.cat([zd, zc], -1)
        return {"z_delta": zd, "z_context": zc, "shared_soh": shared,
                "pre_fusion": pre, "fused": self.fusion(pre) + shared,
                "delta_input": delta, "context_input": context}

    def forward(self, curves, physical, mask, anchor, **kwargs):
        curves, physical, valid = self._prepare(curves, physical, mask)
        if anchor.shape != (curves.shape[0],) or not torch.isfinite(anchor).all():
            raise ValueError("NONFINITE_OR_INVALID_ANCHOR")
        # The inherited forward adds the supplied anchor exactly once.
        return super().forward(curves, physical, valid, anchor, **kwargs)


def build(arm: str, seed: int, device: torch.device):
    """Return model, original base hash, and common history/head hash.

    This follows n36_common.build's two RNG streams exactly.  Building all
    three A2 arms from the same seed produces identical state_dict tensors.
    The RAW choice is a non-parameter Python attribute, not an RNG event.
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
    crng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        torch.manual_seed(seed + 3600)
        model = N36MechanismModel(arm, base).to(device)
    finally:
        torch.set_rng_state(rng)
        if crng is not None:
            torch.cuda.set_rng_state_all(crng)
    return model, initial, common
