"""Ordinary record Mamba with matched voltage and forecast-state controls."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .voltage import reconstruct_voltage


ARMS = ("Direct", "FreeVoltage", "Shared", "Unlinked")
CUTOFFS = (40, 60, 80, 100)


def masked_mean(values, valid):
    return torch.where(valid[..., None], values, 0.).sum(1) / valid.sum(1).clamp_min(1)[:, None]


def at_last(values, valid):
    idx = torch.where(valid, torch.arange(valid.shape[1], device=valid.device), -1).amax(1)
    item = values[torch.arange(len(values), device=values.device), idx.clamp_min(0)]
    return torch.where((idx >= 0)[:, None], item, 0.)


def span_summary(states, valid):
    initial = masked_mean(states[:, :20], valid[:, :20])
    last = at_last(states, valid)
    return last, last-initial


class StateRollout(nn.Module):
    """Shared interval rule; the observed history reaches it only via s,z,eta,c."""
    def __init__(self):
        super().__init__()
        self.transition = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 12))
        self.hazard = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 1))
        self.observation_bias = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 2))
        with torch.no_grad():
            self.hazard[-1].bias.fill_(-3.2)
            self.observation_bias[-1].bias.zero_()

    def forward(self, initial_health, initial_state, trend, reference, elapsed):
        known = torch.cat((initial_state, trend, reference), -1)
        equilibrium, log_speed = self.transition(known).chunk(2, -1)
        equilibrium = equilibrium.tanh()
        speed = F.softplus(log_speed) + .01
        # This affine transition has a semigroup, so all 128 left endpoints can
        # be evaluated in parallel without changing the discrete health updates.
        left = torch.cat((elapsed.new_zeros(1), elapsed[:-1]))
        change = initial_state-equilibrium
        modes_left = equilibrium[:, None] + torch.exp(-left[None, :, None]*speed[:, None])*change[:, None]
        context = torch.cat((trend, reference), -1)[:, None].expand(-1, len(elapsed), -1)
        hazard = F.softplus(self.hazard(torch.cat((modes_left, context), -1))).squeeze(-1)
        integral = ((elapsed-left)[None] * hazard).cumsum(-1)
        health = initial_health[:, None] * torch.exp(-integral)
        # Two coefficients and a global magnitude bound, anchored to zero.
        amplitude = self.observation_bias(known)
        modes = torch.stack((-torch.expm1(-elapsed/.15), -torch.expm1(-elapsed/2.)), -1)
        deviation = .04*torch.tanh(amplitude @ modes.T)
        return dict(health=health, native=health+deviation, deviation=deviation, hazard=hazard,
                    slow_state=equilibrium[:, None]+torch.exp(-elapsed[None, :, None]*speed[:, None])*change[:, None])


class VoltageStateMamba(nn.Module):
    """Use the unchanged record backbone while replacing the readout."""
    def __init__(self, base, arm, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.condition_blocks = deepcopy(base.condition_blocks)
        self.condition_norm = deepcopy(base.condition_norm)
        self.register_buffer("record_position", base.record_position.clone())
        self.register_buffer("query_records", base.query_records.clone())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 21879)
            if arm == "Direct":
                self.condition_pool = deepcopy(base.condition_pool)
                self.state_projection = deepcopy(base.state_projection)
                self.anchor_head = deepcopy(base.anchor_head)
                self.direct_head = nn.Linear(128, len(self.query_records))
            else:
                self.health_initial = nn.Linear(64, 1)
                self.health_step = nn.Linear(64, 1)
                self.slow = nn.Linear(64, 6)
                self.rollout = StateRollout()
                if arm == "FreeVoltage":
                    # An unrestricted learned scalar readout with position,
                    # current and phase, using exactly the same six state inputs.
                    self.free_basis = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 6))
                if arm == "Unlinked":
                    self.forecast_slow = deepcopy(self.slow)
                with torch.no_grad():
                    self.health_initial.bias.fill_(math.log(.34/.16))
                    self.health_step.bias.fill_(-2.5)
        self.requires_grad_(True)

    def history(self, local, valid):
        x = torch.where(valid[..., None], local+self.record_position[None, :local.shape[1]], 0.)
        for block in self.condition_blocks:
            x = block(x, valid)
        return torch.where(valid[..., None], self.condition_norm(x), 0.)

    def free_voltage(self, geometry, state):
        pos = geometry["normalized_q"].clamp(0.,1.)
        scale = (.01/geometry["r0_base"]).clamp_min(.05)
        current = geometry["current"]/scale[:, None, None, None]
        phase = (2*torch.arange(2, device=pos.device, dtype=pos.dtype)-1)[None, None, :, None].expand_as(pos)
        predictors = torch.stack((pos, current.clamp(-8,8), geometry["delta_q"]/geometry["lambda_Ah"][:,None,:,None],
                                  phase, geometry["reference_lookup"]), -1)
        return geometry["reference_lookup"] + .12*(self.free_basis(predictors)*state[:, :, None, None]).sum(-1)

    def forward(self, local, valid, geometry, cutoff, *, voltage=False, change=None):
        if cutoff not in CUTOFFS or local.shape[1] < cutoff:
            raise ValueError("Registered cutoff required")
        valid = valid[:, :cutoff]
        history = self.history(local[:, :cutoff], valid)
        if self.arm == "Direct":
            summary = torch.cat((masked_mean(history, valid), at_last(history, valid)), -1)
            anchor = self.anchor_head(torch.cat((self.state_projection(summary).tanh(), self.condition_pool(summary)), -1)).squeeze(-1)
            return dict(anchor=anchor, queries=anchor[:,None]+self.direct_head(summary))
        initial = .65+.5*self.health_initial(masked_mean(history[:, :20], valid[:, :20])).sigmoid().squeeze(-1)
        use_step = valid & (torch.arange(cutoff, device=valid.device) >= 20)
        shrinkage = .001*F.softplus(self.health_step(history).squeeze(-1))*use_step
        historical_health = initial[:, None]*torch.exp(-shrinkage.cumsum(-1))
        health = historical_health[:, -1]
        obs_state = self.slow(history).tanh()
        forecast_state = obs_state if self.arm != "Unlinked" else self.forecast_slow(history).tanh()
        last, trend = span_summary(forecast_state, valid)
        if change is not None:
            last, trend = change(last, trend)
        elapsed = (self.query_records.to(local.dtype)-cutoff)/1000.
        roll = self.rollout(health, last, trend, geometry["reference_summary"], elapsed)
        # Existing objective and scoring use the benchmark's encoded SOH scale.
        result = dict(anchor=(health-.8)/.2, queries=(roll["native"]-.8)/.2,
                      state=obs_state, historical_health=historical_health, forecast_state=last,
                      forecast_trend=trend, future_health=roll["health"], future_hazard=roll["hazard"],
                      future_state=roll["slow_state"], deviation=roll["deviation"])
        step = (valid[:, 1:] & valid[:, :-1]).to(local.dtype)
        differences = (obs_state[:, 1:]-obs_state[:, :-1]).square().mean(-1)
        smooth = (differences*step).sum(1)/step.sum(1).clamp_min(1)
        curvature = obs_state[..., :4].diff(n=2, dim=-1).square().mean(-1)
        smooth = smooth + .25*(curvature*valid).sum(1)/valid.sum(1).clamp_min(1)
        result["regularity"] = smooth
        if voltage:
            if cutoff != 100:
                raise ValueError("Voltage supervision uses the K100 masked view")
            if self.arm == "FreeVoltage":
                result["voltage"] = self.free_voltage(geometry, obs_state)
            else:
                rebuilt = reconstruct_voltage(geometry, .12*obs_state[..., :4], obs_state[..., 4], obs_state[..., 5])
                result["voltage"] = rebuilt["voltage"]
        return result


class FrozenLocalEncoder(nn.Module):
    """Keep the original per-record raw VIQ encoder in eval mode."""
    def __init__(self, base):
        super().__init__()
        self.base = base.eval()
        self.base.requires_grad_(False)

    @torch.no_grad()
    def forward(self, scaled_viq, point_mask, held_voltage_mask=None):
        if held_voltage_mask is not None:
            voltage = torch.where(held_voltage_mask, 0., scaled_viq[...,0])
            scaled_viq = torch.cat((voltage[..., None], scaled_viq[...,1:]), -1)
        local, valid, _ = self.base.local_encode(scaled_viq, point_mask, cutoff=100)
        return local, valid
