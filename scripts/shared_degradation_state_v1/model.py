"""Shared capacity–resistance closure and two matched interventions."""
import torch
from torch import nn

from .observations import DMAX, KNOTS, OFFSET

ARMS = ("P-Shared", "P-Uncoupled", "P-FreeTransition")
INPUTS = ("features", "q", "current", "dt", "mean_i", "valid", "timing", "ref_idx",
          "ref_span", "ref_q", "ref_v", "ref_i", "knot_index", "knot_frac")


def affine_scan(a, b):
    """Inclusive scan of p[j] = a[j] p[j-1] + b[j], with p[-1] = 0."""
    stride = 1
    while stride < a.shape[-1]:
        b = torch.cat((b[..., :stride], b[..., stride:] + a[..., stride:] * b[..., :-stride]), -1)
        a = torch.cat((a[..., :stride], a[..., stride:] * a[..., :-stride]), -1)
        stride *= 2
    return b


def transition(dt, tau, rp, free=False):
    if free:
        a = torch.sigmoid(torch.log(tau / 40.) - torch.log(dt.clamp_min(1e-6) / 40.))
        b = rp * dt / (dt + 40.)
        return a, b
    decay = -dt / tau
    return torch.exp(decay), rp * -torch.expm1(decay)


class PhysicalNet(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.record = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.static = nn.Linear(32, 4)
        self.local = nn.GRU(32, 24, batch_first=True)
        self.loss_increment = nn.Linear(24, 1)
        self.initial = nn.Linear(24, 4)
        # The predictors see the inferred low-dimensional state, identifiable
        # observation features and support summaries through a separate GRU.
        self.history = nn.GRU(20, 32, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(64, 32), nn.SiLU())
        self.anchor = nn.Linear(32, 1)
        self.future_rate = nn.Linear(32, 8)
        self.register_buffer("future_edges", torch.tensor(
            [100, 140, 240, 500, 800, 1200, 2000, 3200, 5000], dtype=torch.float32), persistent=False)
        if arm == "P-Uncoupled":
            self.resistance_increment = nn.Linear(24, 1)
        with torch.no_grad():
            self.loss_increment.bias.fill_(-2.)
            self.future_rate.bias.fill_(-.75)
            if arm == "P-Uncoupled":
                self.resistance_increment.load_state_dict(self.loss_increment.state_dict())

    def forward(self, inputs, queries, *, voltage=True):
        features = inputs["features"]
        n, records, _ = features.shape
        batch = torch.arange(n, device=features.device)
        ref = inputs["ref_idx"].long()
        pos = torch.arange(records, device=features.device)
        after_ref = pos[None, :] > ref[:, None]
        span = inputs["ref_span"]
        valid = inputs["valid"].any(-1)
        encoded = self.record(features)
        latent, _ = self.local(encoded)
        r0, coupling, rp, tau = self.static(encoded[batch, ref]).unbind(-1)
        r0 = .12 * torch.sigmoid(r0 - 1.5)
        coupling = .18 * torch.sigmoid(coupling - 1.5)
        rp = .12 * torch.sigmoid(rp - 1.5)
        tau = 3 + 180 * torch.sigmoid(tau - 1.0)
        accumulate = after_ref & valid.any(-1)
        hazards = .025 * torch.sigmoid(self.loss_increment(latent)[..., 0])
        damage = DMAX * -torch.expm1(-(hazards * accumulate).cumsum(-1))
        resistance_state = damage
        if self.arm == "P-Uncoupled":
            independent = .025 * torch.sigmoid(self.resistance_increment(latent)[..., 0])
            resistance_state = DMAX * -torch.expm1(-(independent * accumulate).cumsum(-1))
        film = coupling[:, None] * resistance_state
        dx0, dx1, p0, p1 = self.initial(latent).unbind(-1)
        offset = OFFSET * torch.tanh(torch.stack((dx0, dx1), -1)) * span[:, None]
        offset = offset * (pos[None, :] != ref[:, None])[:, :, None]
        initial_p = .06 * torch.tanh(torch.stack((p0, p1), -1))
        ref_drop = (inputs["ref_v"][..., -1] - inputs["ref_v"][..., 0]).abs()
        conditions = features.reshape(n, records, 2, 16)[..., :6].flatten(2)
        state = torch.cat((damage[..., None], film[..., None], conditions,
                           span[:, None, :].expand(-1, records, -1),
                           ref_drop[:, None, :].expand(-1, records, -1),
                           r0[:, None, None].expand(-1, records, -1),
                           rp[:, None, None].expand(-1, records, -1)), -1)
        history, _ = self.history(state)
        visible_record = valid.any(-1)
        hmean = (history * visible_record[..., None]).sum(1) / visible_record.sum(1, keepdim=True).clamp_min(1)
        last = torch.where(visible_record, pos[None, :], -1).max(1).values.clamp_min(0)
        h = self.readout(torch.cat((hmean, history[batch, last]), -1))
        anchor = .25 + torch.sigmoid(self.anchor(h).squeeze(1) + .8)
        width = self.future_edges[1:] - self.future_edges[:-1]
        durations = (queries[:, None] - self.future_edges[:-1]).clamp_min(0).minimum(width)
        increments = .0015 * torch.nn.functional.softplus(self.future_rate(h))
        integral = increments @ durations.T
        d100 = damage[:, -1:]
        remaining = (1 - d100) * torch.exp(-integral)
        future_d = 1 - remaining
        soh = anchor[:, None] * remaining / (1 - d100)
        result = dict(anchor=anchor, soh=soh, damage=damage, future_damage=future_d,
                      film=film, gamma=coupling, offset=offset, initial_p=initial_p)
        if not voltage:
            return result
        tau_b = tau[:, None, None, None]
        rp_b = rp[:, None, None, None]
        a, b = transition(inputs["dt"], tau_b, rp_b, self.arm == "P-FreeTransition")
        timing = inputs["timing"]
        a = torch.where(timing, a, 0.)
        forcing = torch.where(timing, b * inputs["mean_i"], initial_p[..., None])
        p = affine_scan(a, forcing)
        ref_p = p[batch, ref]
        left = inputs["knot_index"].long()
        ph = torch.lerp(ref_p.gather(-1, left), ref_p.gather(-1, (left + 1).clamp_max(ref_p.size(-1)-1)),
                        inputs["knot_frac"])
        raw_u = inputs["ref_v"] + inputs["ref_i"] * r0[:, None, None] + ph
        # Charge-ordered reference rises with charge-throughput in phase 0
        # and falls with discharge-throughput in phase 1.
        sign = raw_u.new_tensor([1., -1.])[None, :, None]
        u = (raw_u * sign).cummax(-1).values * sign
        q_coordinate = inputs["q"] / (1 - damage[..., None, None]) + offset[..., None]
        # q_coordinate is oriented through-charge; signed x grows on charge
        # and falls on discharge. The lookup uses the oriented representation.
        start = inputs["ref_q"][..., 0][:, None, :, None]
        span_q = (inputs["ref_q"][..., -1] - inputs["ref_q"][..., 0])[:, None, :, None]
        index = ((q_coordinate - start) * (KNOTS - 1) / span_q.clamp_min(1e-8)).clamp(0, KNOTS - 1)
        lo = index.floor().long().clamp_max(KNOTS - 2)
        expand = u[:, None].expand(-1, records, -1, -1)
        effective_ref = torch.lerp(expand.gather(-1, lo), expand.gather(-1, lo + 1), index - lo)
        voltage_pred = effective_ref - inputs["current"] * (r0[:, None] + film)[..., None, None] - p
        result.update(voltage=voltage_pred, polarization=p, reference_potential=u,
                      reference_unprojected=raw_u, charge_coordinate=q_coordinate)
        return result
