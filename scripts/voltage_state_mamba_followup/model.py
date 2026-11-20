"""Use the original Shared state estimator with an optional query readout."""
import torch
from torch import nn

from ..voltage_state_mamba.model import VoltageStateMamba


ARMS = ("NoVoltage", "FlexibleQuery")


class FlexibleReadout(nn.Module):
    """Unconstrained query residual using only s, six states, trends and c."""
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(23, 32), nn.SiLU(), nn.Linear(32, 24),
                                     nn.SiLU(), nn.Linear(24, 1, bias=False))

    def forward(self, initial_health, initial_state, trend, reference, elapsed):
        known = torch.cat((((initial_health-.8)/.2)[:, None], initial_state, trend, reference), -1)
        elapsed = torch.cat((elapsed.new_zeros(1), elapsed))
        time = torch.stack((elapsed/5, torch.log1p(elapsed), torch.sin(elapsed),
                            -torch.expm1(-elapsed/.15), -torch.expm1(-elapsed/.5),
                            -torch.expm1(-elapsed/2)), -1)
        inputs = torch.cat((known[:, None].expand(-1, len(time), -1),
                            time[None].expand(len(known), -1, -1)), -1)
        residual = self.readout(inputs).squeeze(-1)
        native = initial_health[:, None]+.2*(residual[:, 1:]-residual[:, :1])
        # The original wrapper exposes these diagnostics for its state rollout.
        # This readout has no corresponding decomposition.
        return dict(native=native, health=None, deviation=None, hazard=None, slow_state=None)


class FollowupMamba(VoltageStateMamba):
    def __init__(self, base, arm, seed):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(base, "Shared", seed)
        self.arm = arm
        if arm == "FlexibleQuery":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+28521)
                self.rollout = FlexibleReadout()
