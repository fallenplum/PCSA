"""Strict VIQ observation inference and shared/untied diagonal affine flow."""
from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F
from scripts.signal_only_4lodo_epo.model import SignalOnlyMamba, _seed, parameter_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed, sinusoid


def flow(state, delta, theta):
    rate, mean = theta
    decay = torch.exp(-rate * delta)
    return decay * state + (-torch.expm1(-rate * delta)) * mean


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, dropout=0., batch_first=True)
        self.norm2 = nn.LayerNorm(64)
        self.ff = nn.Sequential(nn.Linear(64, 88), nn.GELU(), nn.Linear(88, 64))
        self.dropout = nn.Dropout(.1)

    def forward(self, x, valid):
        n = x.shape[1]
        allowed = torch.ones(n, n, device=x.device, dtype=torch.bool).tril()[None] & valid[:, None]
        # Completely unsupported rows get a finite zero-valued dummy key;
        # their outputs are cleared before they can enter a supported state.
        empty = ~allowed.any(-1)
        allowed = allowed.clone()
        allowed[:, :, 0] |= empty
        mask = ~allowed[:, None].expand(-1, 4, -1, -1).reshape(-1, n, n)
        v = torch.where(valid[..., None], self.norm1(x), 0.)
        a = self.attention(v, v, v, attn_mask=mask, need_weights=False)[0]
        x = torch.where(valid[..., None], x + self.dropout(a), 0.)
        return torch.where(valid[..., None], x + self.dropout(self.ff(self.norm2(x))), 0.)


def rate_bias(r):
    rate = torch.logspace(math.log10(.3), math.log10(30.), r) - 1e-4
    return torch.log(torch.expm1(rate))


class Generator(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 2*r))
        with torch.no_grad():
            self.net[-1].weight[:r].zero_()
            self.net[-1].bias[:r].copy_(rate_bias(r))
            self.net[-1].weight[r:].normal_(std=1e-3)
            self.net[-1].bias[r:].zero_()

    def forward(self, c):
        rate, mean = self.net(c).chunk(2, -1)
        return F.softplus(rate) + 1e-4, mean.tanh()


class StateDynamicsFlow(nn.Module):
    def __init__(self, backbone='M', shared=True, r=16, seed=42, variant=None):
        super().__init__()
        if backbone not in ('M', 'A') or r not in (8, 16, 64):
            raise ValueError('UNREGISTERED_MODEL')
        self.backbone, self.shared, self.r, self.variant = backbone, shared, r, variant
        self.fair_arm = 'B0-FAIR'
        base = SignalOnlyMamba('B0', seed)
        self.frontend, self.local = base.frontend, base.local
        self.cycle_projection = base.cycle_projection
        if backbone == 'M':
            self.condition_blocks = base.history
        else:
            with isolated_cpu_seed(_seed(seed, 'sd_condition_attention')):
                self.condition_blocks = nn.ModuleList([AttentionBlock(), AttentionBlock()])
        self.condition_norm = base.history_norm
        with isolated_cpu_seed(_seed(seed, 'sd_condition_pool')):
            self.condition_pool = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 16))
        with isolated_cpu_seed(_seed(seed, 'sd_generator_r'+str(r))):
            if variant == 'GLOBAL':
                self.global_rate = nn.Parameter(rate_bias(r))
                self.global_mean = nn.Parameter(torch.zeros(r))
            else:
                self.generator_h = Generator(r)
                if not shared:
                    self.generator_f = deepcopy(self.generator_h)
        with isolated_cpu_seed(_seed(seed, 'sd_measurement_r'+str(r))):
            self.measurement = nn.Linear(64, r)
        with isolated_cpu_seed(_seed(seed, 'sd_gain_r'+str(r))):
            bias = math.log(math.expm1(10. - 1e-4))
            if variant == 'FIXEDGAIN':
                self.global_kappa = nn.Parameter(torch.full((r,), bias))
            else:
                self.gain = nn.Sequential(nn.Linear(82, 32), nn.GELU(), nn.Linear(32, r))
                with torch.no_grad():
                    self.gain[-1].weight.normal_(std=1e-3)
                    self.gain[-1].bias.fill_(bias)
        with isolated_cpu_seed(_seed(seed, 'sd_anchor_r'+str(r))):
            self.anchor_head = nn.Sequential(nn.Linear(r+16, 32), nn.GELU(), nn.Linear(32, 1))
        with isolated_cpu_seed(_seed(seed, 'sd_decoder_r'+str(r))):
            self.decoder = nn.Sequential(nn.Linear(r, 64), nn.GELU(), nn.Linear(64, 1, bias=False))
            nn.init.normal_(self.decoder[-1].weight, std=.01)
        self.register_buffer('record_position', sinusoid(100, 64))
        self.register_buffer('query_records', torch.linspace(101., 5000., 128, dtype=torch.float64).round().long())

    def local_encode(self, raw, point_mask, cutoff):
        if raw.shape[1:] != (100, 2, 150, 3) or point_mask.dtype != torch.bool:
            raise ValueError('FIXED_INPUT_GEOMETRY_REQUIRED')
        allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
        mask = point_mask & allowed
        raw = torch.where(mask[..., None], raw, 0.)
        tokens, valid = self.frontend(raw, mask, None, None)
        shape = tokens.shape
        tokens = self.local(tokens.reshape(-1, 15, 64), valid.reshape(-1, 15)).reshape(shape)
        pooled = (tokens * valid[..., None]).sum(-2) / valid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (raw[..., 1:, :] - raw[..., :-1, :]).abs().sum(-1), 0.).sum(-1)
        e = self.cycle_projection(torch.cat((pooled.flatten(2), phase_valid.to(raw.dtype), lengths), -1))
        v = phase_valid.any(-1)
        e = torch.where(v[..., None], e, 0.)
        return e[:, :cutoff], v[:, :cutoff], mask[:, :cutoff].float().mean(-1)

    def infer(self, raw, point_mask, cutoff=100, history_identity=False, theta_override=None):
        e, valid, rho_phase = self.local_encode(raw, point_mask, cutoff)
        x = torch.where(valid[..., None], e+self.record_position[None, :cutoff], 0.)
        for block in self.condition_blocks:
            x = block(x, valid)
        x = torch.where(valid[..., None], self.condition_norm(x), 0.)
        mean = x.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        ix = torch.where(valid, torch.arange(cutoff, device=x.device)[None], -1).max(-1).values
        last = x[torch.arange(len(x), device=x.device), ix.clamp_min(0)]
        last = torch.where((ix >= 0)[:, None], last, 0.)
        c = self.condition_pool(torch.cat((mean, last), -1))
        if self.variant == 'GLOBAL':
            th = (F.softplus(self.global_rate)[None].expand(len(c), -1)+1e-4,
                self.global_mean.tanh()[None].expand(len(c), -1))
            tf = th
        else:
            th = self.generator_h(c)
            tf = th if self.shared else self.generator_f(c)
        if theta_override is not None:
            th, tf = theta_override
        m = self.measurement(e).tanh()
        if self.variant == 'FIXEDGAIN':
            kappa = (F.softplus(self.global_kappa)+1e-4)[None, None].expand_as(m)
        else:
            kappa = F.softplus(self.gain(torch.cat((e, c[:, None].expand(-1, cutoff, -1), rho_phase), -1)))+1e-4
        g = -torch.expm1(-kappa*rho_phase.mean(-1, keepdim=True)*.001)
        state = e.new_zeros(len(e), self.r)
        prior_steps, correction_steps = [], []
        for k in range(cutoff):
            prior = state if history_identity else flow(state, .001, th)
            correction = g[:, k]*(m[:, k]-prior)
            prior_steps.append((prior-state).norm(dim=-1))
            correction_steps.append(correction.norm(dim=-1))
            state = prior+correction
        anchor = self.anchor_head(torch.cat((state, c), -1)).squeeze(-1)
        return state, anchor, tf, dict(c=c, theta_h=th, theta_f=tf, gate=g, kappa=kappa,
            prior_steps=torch.stack(prior_steps, 1), correction_steps=torch.stack(correction_steps, 1), valid=valid)

    def forward(self, raw, point_mask, query_records=None, cutoff=100, return_context=False,
                future_identity=False, history_identity=False, theta_override=None):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError('UNREGISTERED_CUTOFF')
        state, anchor, theta, context = self.infer(raw, point_mask, cutoff, history_identity, theta_override)
        q = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all()) or not bool((q >= cutoff).all()):
            raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        tau = (q.to(raw.dtype)-cutoff)/1000.
        future = state[:, None].expand(-1, len(q), -1) if future_identity else flow(
            state[:, None], tau[None, :, None], (theta[0][:, None], theta[1][:, None]))
        correction = self.decoder(future).squeeze(-1)-self.decoder(state).squeeze(-1)[:, None]
        correction = torch.zeros_like(correction) if future_identity else torch.where(
            (q == cutoff)[None], 0., correction)
        prediction = anchor[:, None] + correction
        result = dict(queries=prediction, anchor=anchor)
        if return_context:
            result['context'] = dict(context, state=state, future=future)
        return result


def build(arm, seed, backbone=None):
    if arm == 'C0':
        network = SignalOnlyMamba('B0', seed)
        network.fair_arm = 'B0-FAIR'
    elif arm.startswith('C-'):
        network = StateDynamicsFlow(arm[2], arm[3] == 'S', seed=seed)
    elif arm in ('A-GLOBAL', 'A-FIXEDGAIN', 'D-R8', 'D-R64', 'T-MULTI-S', 'T-MULTI-U'):
        network = StateDynamicsFlow(backbone, arm != 'T-MULTI-U',
            r=int(arm[3:]) if arm.startswith('D-R') else 16, seed=seed,
            variant=arm[2:] if arm.startswith('A-') else None)
    else:
        from scripts.mamba_flow_fair_confirmation.models import build as fair_build
        return fair_build(arm, seed, 'cpu')
    return network, dict(arm=arm, seed=seed, backbone=backbone,
        parameters=sum(p.numel() for p in network.parameters()),
        active_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad),
        initial_state_sha256=parameter_hash(network))
