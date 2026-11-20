"""Matched voltage-loss/readout controls for the existing FlexibleQuery arm."""
from copy import deepcopy

from ..voltage_state_mamba.model import VoltageStateMamba
from ..voltage_state_mamba.voltage import reconstruct_voltage
from ..voltage_state_mamba_followup.model import FollowupMamba


ARMS = ("FlexNoVoltage", "FlexFreeVoltage")


class FlexAblationMamba(FollowupMamba):
    """Keep the parent forecast path and change only its voltage supervision.

    FlexNoVoltage returns the original constrained voltage reconstruction for
    direct verification. Its zero voltage-loss weight belongs to the runner.
    FlexFreeVoltage adds the original 198-parameter free voltage basis, with
    precisely its historical per-seed initialization.
    """

    def __init__(self, base, arm, seed):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(base, "FlexibleQuery", seed)
        self.arm = arm
        if arm == "FlexFreeVoltage":
            original = VoltageStateMamba(base, "FreeVoltage", seed)
            self.free_basis = deepcopy(original.free_basis)

    def forward(self, local, valid, geometry, cutoff, *, voltage=False, change=None):
        if voltage and cutoff != 100:
            raise ValueError("Voltage supervision uses the K100 masked view")
        result = super().forward(local, valid, geometry, cutoff, voltage=False, change=change)
        if voltage:
            state = result["state"]
            if self.arm == "FlexFreeVoltage":
                result["voltage"] = self.free_voltage(geometry, state)
            else:
                result["voltage"] = reconstruct_voltage(
                    geometry, .12 * state[..., :4], state[..., 4], state[..., 5]
                )["voltage"]
        return result
