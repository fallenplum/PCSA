"""Route local Mamba selection slices while preserving original content and Flow."""
import torch
from torch import nn
from torch.nn import functional as F

from . import common as c
from scripts.common_flow_state_encoder_factorial import model as original
from scripts.signal_only_4lodo_epo.model import parameter_hash, _seed
from scripts.multiprefix_signal_confirmation.model import prefix_support
from scripts.state_dynamics_shared_flow.model import flow
from src.models.battery_mamba_prefix_future.model import dense_ssd, isolated_cpu_seed


def selection_kernel(delta, A, B, C):
    """K[t,j,h], including the write delta, in FP64 for descriptive analysis."""
    d, a, b, cv = (v.double() for v in (delta, A, B, C))
    cumulative = (d * a).permute(0, 2, 1).cumsum(-1)
    decay_log = cumulative[..., :, None] - cumulative[..., None, :]
    causal = torch.ones(d.shape[1], d.shape[1], device=d.device, dtype=torch.bool).tril()
    decay = decay_log.masked_fill(~causal, -torch.inf).exp()
    return decay * (cv @ b.transpose(-1, -2))[:, None] * d.permute(0, 2, 1)[:, :, None]


class SelfReferenceFlow(original.PooledStateDynamicsFlow):
    def local_block(self, raw_tokens, reference_tokens, valid):
        if self.sr_arm in ('PM16', 'SR-000', 'NORM'):
            if not self.capture_selection:
                return self.local(raw_tokens, valid)
            bits = (False, False, False)
        elif self.sr_arm == 'FUSE':
            raw_tokens = raw_tokens + self.fusion(torch.cat((raw_tokens, reference_tokens), -1))
            if not self.capture_selection:
                return self.local(raw_tokens, valid)
            bits = (False, False, False)
        else:
            bits = tuple(x == '1' for x in self.sr_arm[-3:])
        value = torch.where(valid[..., None], raw_tokens, 0.)
        mixer = self.local.mixer
        raw_norm = torch.where(valid[..., None], self.local.norm(value), 0.)
        projected = mixer.in_proj(raw_norm)
        z, xbc, dt = torch.split(projected, [64, 72, 4], -1)
        x, B, C = torch.split(xbc, [64, 4, 4], -1)
        if any(bits):
            reference_tokens = torch.where(valid[..., None], reference_tokens, 0.)
            ref_norm = torch.where(valid[..., None], self.local.norm(reference_tokens), 0.)
            ref_projected = mixer.in_proj(ref_norm)
            _, ref_xbc, ref_dt = torch.split(ref_projected, [64, 72, 4], -1)
            _, ref_B, ref_C = torch.split(ref_xbc, [64, 4, 4], -1)
            dt = ref_dt if bits[0] else dt
            B = ref_B if bits[1] else B
            C = ref_C if bits[2] else C
        combined = torch.cat((x, B, C), -1)
        combined = F.silu(mixer.conv1d(combined.transpose(1, 2))[:, :, :value.shape[1]].transpose(1, 2))
        combined = torch.where(valid[..., None], combined, 0.)
        x, B, C = torch.split(combined, [64, 4, 4], -1)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(dtype) + mixer.dt_bias.to(dtype)), 0.)
        A = -mixer.A_log.to(dtype).exp()
        y = dense_ssd(x.reshape(*x.shape[:2], 4, 16), delta, A, B, C, mixer.D)
        result = mixer.out_proj(mixer.norm(y.reshape(*x.shape[:2], 64).to(x.dtype), z))
        output = torch.where(valid[..., None], value + self.local.dropout(result), 0.)
        if self.capture_selection:
            take = self._capture_indices
            self.selection_details = dict(
                delta=delta[take].detach(), B=B[take].detach(), C=C[take].detach(),
                content=x[take].detach(), gate=z[take].detach(),
                valid=valid[take].detach(), A=A.detach(),
                kernel=selection_kernel(delta[take], A, B[take], C[take]).detach())
        return output

    def local_encode_views(self, raw, reference, point_mask, cutoff):
        mask = prefix_support(raw, point_mask, cutoff)
        prefix_support(reference, point_mask, cutoff)
        raw = torch.where(mask[..., None], raw, 0.)
        reference = torch.where(mask[..., None], reference, 0.)
        if self.sr_arm == 'NORM':
            raw = reference
        tokens, valid = self.frontend(raw, mask, None, None)
        need_ref = self.sr_arm == 'FUSE' or (self.sr_arm.startswith('SR-') and self.sr_arm != 'SR-000')
        reference_tokens = self.frontend(reference, mask, None, None)[0] if need_ref else tokens
        if self.capture_selection:
            positions = torch.tensor([r - 1 for r in c.RECORDS], device=raw.device)
            b = torch.arange(len(raw), device=raw.device)[:, None, None]
            p = torch.arange(2, device=raw.device)[None, None, :]
            self._capture_indices = ((b * 100 + positions[None, :, None]) * 2 + p).flatten()
        shape = tokens.shape
        tokens = self.local_block(tokens.reshape(-1, 15, 64), reference_tokens.reshape(-1, 15, 64), valid.reshape(-1, 15)).reshape(shape)
        pooled = (tokens * valid[..., None]).sum(-2) / valid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (raw[..., 1:, :] - raw[..., :-1, :]).abs().sum(-1), 0.).sum(-1)
        e = self.cycle_projection(torch.cat((pooled.flatten(2), phase_valid.to(raw.dtype), lengths), -1))
        v = phase_valid.any(-1)
        e = torch.where(v[..., None], e, 0.)
        return e[:, :cutoff], v[:, :cutoff]

    def infer(self, raw, point_mask, cutoff=100, history_identity=False, theta_override=None, reference=None):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError('REGISTERED_PREFIX_REQUIRED')
        if reference is None:
            if self.sr_arm not in ('PM16', 'SR-000'):
                raise ValueError('AUTHENTICATED_REFERENCE_VIEW_REQUIRED')
            reference = raw
        e, valid = self.local_encode_views(raw, reference, point_mask, cutoff)
        value = torch.where(valid[..., None], e + self.record_position[None, :cutoff], 0.)
        for block in self.condition_blocks:
            value = block(value, valid)
        value = torch.where(valid[..., None], self.condition_norm(value), 0.)
        mean = value.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=value.device)[None], -1).max(-1).values
        last = value[torch.arange(len(value), device=value.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        theta = self.generator_f(condition)
        if theta_override is not None:
            _, theta = theta_override
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        return state, anchor, theta, dict(c=condition, theta_f=theta, valid=valid)

    def forward(self, raw, point_mask, reference=None, query_records=None, cutoff=100, return_context=False):
        state, anchor, theta, context = self.infer(raw, point_mask, cutoff, reference=reference)
        q = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all() and (q >= cutoff).all()):
            raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        tau = (q.to(raw.dtype) - cutoff) / 1000.
        future = flow(state[:, None], tau[None, :, None], (theta[0][:, None], theta[1][:, None]))
        correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
        correction = torch.where((q == cutoff)[None], 0., correction)
        result = dict(queries=anchor[:, None] + correction, anchor=anchor)
        if return_context:
            result['context'] = dict(context, state=state, future=future)
        return result

    def forward_physical(self, physical_viq, point_mask, original_scaler, reference_scaler, **kwargs):
        from .views import construct_views
        import numpy as np
        physical = np.asarray(physical_viq, dtype=np.float32)
        mask = np.asarray(point_mask, dtype=bool)
        if physical.ndim == 4:
            physical, mask = physical[None], mask[None]
        cutoff = kwargs.get('cutoff', 100)
        allowed = np.arange(100)[None, :, None, None] < cutoff
        mask = mask & (allowed if mask.ndim == 4 else allowed[0])
        physical = np.where(mask[..., None], physical, np.float32(0))
        R, N, _ = construct_views(physical, mask, original_scaler, reference_scaler)
        device = next(self.parameters()).device
        return self(torch.as_tensor(R, device=device), torch.as_tensor(mask, device=device),
                    reference=torch.as_tensor(N, device=device), **kwargs)


def build(arm, seed=3407, *, require_canonical=False):
    assert arm in (*c.ARMS, 'SR-000')
    network, metadata = original.build('PM16', seed, require_canonical=False)
    path, entry = c.initializer(seed)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['untrained'] is True and saved['arm'] == 'PM16' and saved['seed'] == seed
    network.load_state_dict(saved['model'], strict=True)
    assert parameter_hash(network) == entry['initial_state_sha256']
    base_hash = parameter_hash(network)
    network.__class__ = SelfReferenceFlow
    network._forward_pre_hooks.clear()
    network._forward_pre_hooks_with_kwargs.clear()
    network.sr_arm = arm
    network.capture_selection = False
    if arm == 'FUSE':
        with isolated_cpu_seed(_seed(seed, 'pcsa_self_reference_selection_fuse_v1')):
            network.fusion = nn.Linear(128, 64)
            nn.init.zeros_(network.fusion.weight)
            nn.init.zeros_(network.fusion.bias)
    total = sum(p.numel() for p in network.parameters())
    assert total == (108781 if arm == 'FUSE' else 100525)
    metadata.update(arm=arm, builder_arm=arm, loss_arm=arm, parameters=total, active_parameters=total,
        initial_state_sha256=parameter_hash(network), original_PM16_initial_state_sha256=base_hash,
        original_PM16_archive_sha256=entry['sha256'], shared_embedding_and_local_norm=True,
        routing_location='local_Mamba_pre_depthwise_projection_slices', state_dim=16,
        no_observed_SOH_or_metadata_input=True)
    return network, metadata


def training_mechanism(model, update):
    def norm(parameters):
        values = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
        return float(torch.stack(values).sum().sqrt()) if values else 0.
    grad = model.local.mixer.in_proj.weight.grad
    slices = {'z': (0, 64), 'x': (64, 128), 'B': (128, 132), 'C': (132, 136), 'delta': (136, 140)}
    return dict(optimizer_update=update, gradient_scope='effective_batch_before_clip',
        projection_gradient_norms={name: float(grad[a:b].norm()) for name, (a, b) in slices.items()},
        norms={name: norm(module.parameters()) for name, module in (
            ('frontend', model.frontend), ('local', model.local), ('history', model.condition_blocks),
            ('anchor', model.anchor_head), ('decoder', model.decoder), ('state_projection', model.state_projection))},
        fusion_gradient_norm=norm(model.fusion.parameters()) if model.sr_arm == 'FUSE' else None)
