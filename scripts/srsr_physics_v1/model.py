"""Observable-proxy routing and record-coordinate effective diffusion wrappers."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.common_flow_state_encoder_factorial import model as original
from scripts.multiprefix_signal_confirmation.model import prefix_support
from scripts.self_reference_selection.model import SelfReferenceFlow, selection_kernel
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.state_dynamics_shared_flow.model import flow
from src.models.battery_mamba_prefix_future.model import dense_ssd, isolated_cpu_seed


ARMS = ('R0', 'R1', 'R2', 'R3', 'R4', 'N1', 'N2', 'F0', 'F1', 'F2', 'F3', 'F4', 'F5')
INITIALIZERS = {
    2024: 'fa612c573b3453ca088f577b482afe5a9f01b42ee265bf5c5889d2bbc30b9dda',
    31415: '3b977e1f7c18ada385a4e3b872a09c2f8560aa96db6f2092edab22984628f6ba',
    1234: '6e725b9ceac66b05dc67d7ddccdbdd5cd8a0dceb5e4e75b0447fc1de27c50051',
}
CAPTURE_RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
DAMAGE_EPSILON = 1e-4
RESIDUAL_NATIVE_BOUND = .05


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def diffusion_increment(initial, rate, tau):
    """Stable sqrt(initial**2 + 2*rate*tau) - initial for nonnegative tau."""
    advance = 2 * rate * tau
    return advance / (torch.sqrt(initial.square() + advance) + initial)


class PhysicsFlow(SelfReferenceFlow):
    def local_block(self, raw_tokens, reference_tokens, valid):
        if self.feature_mode == 'R0' and self.capture_selection:
            return self._local_mix(raw_tokens, (reference_tokens,) * 3, valid)
        return super().local_block(raw_tokens, reference_tokens, valid)

    def _features(self, features, cutoff, batch):
        if features is None or features.shape != (batch, 100, 48):
            raise ValueError('OBSERVABLE_FEATURES_BATCH_BY100_BY48_REQUIRED')
        allowed = torch.arange(100, device=features.device)[None, :, None] < cutoff
        safe = torch.where(allowed, features, 0.).reshape(batch, 100, 4, 12)
        availability = safe[..., 6:]
        if not bool(torch.isfinite(availability).all() and ((availability == 0) | (availability == 1)).all()):
            raise ValueError('BINARY_OBSERVABILITY_FLAGS_REQUIRED')
        values = torch.where(availability.bool(), safe[..., :6], 0.)
        if not bool(torch.isfinite(values).all()):
            raise ValueError('NONFINITE_OBSERVED_PROXY_FEATURE')
        clean = torch.cat((values, availability), -1)
        encoded = torch.stack([encoder(clean[:, :, index])
                               for index, encoder in enumerate(self.physics_groups)], dim=2)
        return encoded, self.physics_feature_projection(encoded)

    def _damage_parameters(self, context):
        rate_raw, initial_raw = self.generator_f.net(context).chunk(2, -1)
        return F.softplus(rate_raw) + 1e-4, F.softplus(initial_raw) + DAMAGE_EPSILON

    def _observed_damage(self, encoded, record_valid):
        context = encoded.mean(2)
        rate, _ = self._damage_parameters(context)
        first = torch.where(record_valid, torch.arange(100, device=context.device)[None], 100).min(-1).values
        initial_context = context[torch.arange(len(context), device=context.device), first.clamp_max(99)]
        initial_context = torch.where((first < 100)[:, None], initial_context, 0.)
        _, initial = self._damage_parameters(initial_context)
        later_observation = record_valid & (record_valid.long().cumsum(1) > 1)
        integrated = (rate * later_observation[..., None] * .001).cumsum(1)
        return 2 * integrated / (torch.sqrt(initial[:, None].square() + 2 * integrated) + initial[:, None])

    def _project(self, token, valid):
        clean = torch.where(valid[..., None], token, 0.)
        return self.local.mixer.in_proj(torch.where(valid[..., None], self.local.norm(clean), 0.))

    def _local_mix(self, raw, selectors, valid):
        mixer = self.local.mixer
        projections = {}
        for token in (raw, *selectors):
            if id(token) not in projections:
                projections[id(token)] = self._project(token, valid)
        projected = projections[id(raw)]
        z, x = projected[..., :64], projected[..., 64:128]
        dt = projections[id(selectors[0])][..., 136:140]
        b = projections[id(selectors[1])][..., 128:132]
        c = projections[id(selectors[2])][..., 132:136]
        xbc = F.silu(mixer.conv1d(torch.cat((x, b, c), -1).transpose(1, 2))[:, :, :raw.shape[1]].transpose(1, 2))
        x, b, c = torch.split(torch.where(valid[..., None], xbc, 0.), (64, 4, 4), -1)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(dtype) + mixer.dt_bias.to(dtype)), 0.)
        a = -mixer.A_log.to(dtype).exp()
        mixed = dense_ssd(x.reshape(*x.shape[:2], 4, 16), delta, a, b, c, mixer.D)
        result = mixer.out_proj(mixer.norm(mixed.reshape(*x.shape[:2], 64).to(x.dtype), z))
        output = torch.where(valid[..., None], raw + self.local.dropout(result), 0.)
        if self.capture_selection:
            self.selection_full = dict(delta=delta, B=b, C=c, content=x, gate=z,
                                       mixed=mixed, output=output, valid=valid,
                                       capture_indices=self._capture_indices)
            if self.capture_operator_grad:
                for value in self.selection_full.values():
                    if value.requires_grad:
                        value.retain_grad()
            else:
                self.selection_full = {name: value.detach() for name, value in self.selection_full.items()}
            self._capture_operators(x, z, delta, a, b, c, valid, mixed)
        return output

    def _capture_operators(self, x, z, delta, a, b, c, valid, mixed):
        take = self._capture_indices
        x, z, delta, b, c, valid = [value[take] for value in (x, z, delta, b, c, valid)]
        heads = x.reshape(*x.shape[:2], 4, 16)
        state = x.new_zeros(len(x), 4, 16, 4)
        states, writes, reads, decays = [], [], [], []
        for index in range(x.shape[1]):
            decay = torch.exp(delta[:, index] * a)
            write = delta[:, index, :, None, None] * heads[:, index, :, :, None] * b[:, index, None, None, :]
            state = decay[:, :, None, None] * state + write
            states.append(state)
            writes.append(write)
            reads.append((state * c[:, index, None, None, :]).sum(-1))
            decays.append(decay)
        read = torch.stack(reads, 1)
        skip = heads * self.local.mixer.D[None, None, :, None]
        reconstructed = read + skip
        payload = dict(delta=delta, A=a, B=b, C=c, content=x, gate=z, valid=valid,
                       D=self.local.mixer.D, kernel=selection_kernel(delta, a, b, c),
                       state_sequence=torch.stack(states, 1), write=torch.stack(writes, 1),
                       decay=torch.stack(decays, 1), state_readout=read, skip=skip,
                       reconstruction_error=(reconstructed - mixed[take]).abs().max())
        self.selection_details = payload if self.capture_operator_grad else {
            name: value.detach() for name, value in payload.items()}

    def local_encode_views(self, raw, reference, point_mask, cutoff, features=None):
        if self.feature_mode == 'R0':
            return super().local_encode_views(raw, reference, point_mask, cutoff)
        mask = prefix_support(raw, point_mask, cutoff)
        prefix_support(reference, point_mask, cutoff)
        raw, reference = torch.where(mask[..., None], raw, 0.), torch.where(mask[..., None], reference, 0.)
        tokens, valid = self.frontend(raw, mask, None, None)
        ref_tokens = self.frontend(reference, mask, None, None)[0]
        encoded, feature_tokens = self._features(features, cutoff, len(raw))
        absolute, relative, innovation, quality = [feature_tokens[:, :, index, None, None]
                                                  for index in range(4)]

        def fusion(left, right):
            return self.physics_fusion(torch.cat((left, right.expand_as(left)), -1))

        if self.feature_mode == 'R1':
            content = tokens + fusion(tokens, ref_tokens + absolute + relative + innovation + quality)
            selectors = (content, content, content)
        elif self.feature_mode == 'R3':
            condition = absolute + relative + innovation + quality
            gamma = fusion(tokens, condition)
            beta = fusion(ref_tokens, condition)
            content = (1 + gamma.tanh()) * tokens + beta
            selectors = (content, content, content)
        else:
            content = tokens + fusion(tokens, absolute)
            if self.feature_mode == 'R4':
                selectors = tuple(ref_tokens + fusion(ref_tokens, value) for value in (relative, innovation, quality))
            else:
                selected = ref_tokens + fusion(ref_tokens, relative + innovation + quality)
                if self.dynamics_arm == 'F4':
                    observed = self._observed_damage(encoded, mask.any(-1).any(-1))
                    selected = selected + self.physics_history_projection(observed)[:, :, None, None]
                selectors = (selected, selected, selected)
        shape = content.shape
        if self.capture_selection:
            positions = torch.as_tensor([index - 1 for index in CAPTURE_RECORDS], device=raw.device)
            batch = torch.arange(len(raw), device=raw.device)[:, None, None]
            phases = torch.arange(2, device=raw.device)[None, None, :]
            self._capture_indices = ((batch * 100 + positions[None, :, None]) * 2 + phases).flatten()
        flat_content = content.reshape(-1, 15, 64)
        flat_selectors = []
        flattened = {id(content): flat_content}
        for value in selectors:
            if id(value) not in flattened:
                flattened[id(value)] = value.reshape(-1, 15, 64)
            flat_selectors.append(flattened[id(value)])
        mixed = self._local_mix(flat_content, tuple(flat_selectors), valid.reshape(-1, 15)).reshape(shape)
        pooled = (mixed * valid[..., None]).sum(-2) / valid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (raw[..., 1:, :] - raw[..., :-1, :]).abs().sum(-1), 0.).sum(-1)
        encoded_cycles = self.cycle_projection(torch.cat((pooled.flatten(2), phase_valid.to(raw.dtype), lengths), -1))
        record_valid = phase_valid.any(-1)
        encoded_cycles = torch.where(record_valid[..., None], encoded_cycles, 0.)
        return encoded_cycles[:, :cutoff], record_valid[:, :cutoff]

    def infer(self, raw, point_mask, cutoff=100, history_identity=False, theta_override=None,
              reference=None, features=None):
        if self.feature_mode == 'R0':
            return super().infer(raw, point_mask, cutoff, history_identity, theta_override, reference)
        if cutoff not in (40, 60, 80, 100) or reference is None:
            raise ValueError('REGISTERED_CUTOFF_AND_REFERENCE_REQUIRED')
        encoded, valid = self.local_encode_views(raw, reference, point_mask, cutoff, features)
        value = torch.where(valid[..., None], encoded + self.record_position[None, :cutoff], 0.)
        for block in self.condition_blocks:
            value = block(value, valid)
        value = torch.where(valid[..., None], self.condition_norm(value), 0.)
        mean = value.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=value.device)[None], -1).max(-1).values
        last = value[torch.arange(len(value), device=value.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        theta = self._damage_parameters(condition) if self.effective_diffusion else self.generator_f(condition)
        if theta_override is not None:
            _, theta = theta_override
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        return state, anchor, theta, dict(c=condition, theta_f=theta, valid=valid)

    def forward(self, raw, point_mask, reference=None, features=None, query_records=None,
                cutoff=100, return_context=False):
        state, anchor, theta, context = self.infer(raw, point_mask, cutoff, reference=reference, features=features)
        query = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if query.ndim != 1 or not bool(torch.isfinite(query).all() and (query >= cutoff).all()):
            raise ValueError('KNOWN_QUERY_AT_OR_AFTER_CUTOFF_REQUIRED')
        tau = (query.to(raw.dtype) - cutoff) / 1000.
        if self.effective_diffusion:
            rate, initial = theta
            damage = diffusion_increment(initial[:, None], rate[:, None], tau[None, :, None])
            gain = F.softplus(self.physics_damage_gain)
            native_delta = -(damage * gain).mean(-1)
            if self.dynamics_arm == 'F3':
                condition = context['c'][:, None].expand(-1, len(query), -1)
                observed_tau = tau[None, :, None].expand(len(raw), -1, -1)
                at_tau = self.physics_residual(torch.cat((condition, observed_tau), -1)).squeeze(-1)
                residual = RESIDUAL_NATIVE_BOUND * (tau / (tau + 1))[None] * at_tau.tanh()
                native_delta = native_delta + residual
                context['native_residual'] = residual
            correction = native_delta / .2
            context.update(effective_damage=damage, effective_rate=rate, effective_initial=initial,
                           native_delta=native_delta, positive_damage_gain=gain)
        else:
            future = flow(state[:, None], tau[None, :, None], (theta[0][:, None], theta[1][:, None]))
            correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
            context['future'] = future
        correction = torch.where((query == cutoff)[None], 0., correction)
        result = dict(queries=anchor[:, None] + correction, anchor=anchor)
        if return_context:
            result['context'] = dict(context, state=state, native_anchor=.8 + .2 * anchor,
                                     native_prediction=.8 + .2 * result['queries'])
        return result


def build(arm, seed, initializer_path):
    if arm not in ARMS or int(seed) not in INITIALIZERS:
        raise ValueError('REGISTERED_PHYSICS_ARM_AND_THREE_SEED_REQUIRED')
    seed = int(seed)
    initializer_path = Path(initializer_path)
    archive_sha = _file_sha(initializer_path)
    if archive_sha != INITIALIZERS[seed]:
        raise ValueError('AUTHENTICATED_PM16_INITIALIZER_SHA_REQUIRED')
    base = original.PooledStateDynamicsFlow('M', seed, require_canonical=False)
    saved = torch.load(initializer_path, map_location='cpu', weights_only=True)
    if saved['untrained'] is not True or saved['arm'] != 'PM16' or saved['seed'] != seed:
        raise ValueError('UNTRAINED_PM16_ARCHIVE_IDENTITY_REQUIRED')
    base.load_state_dict(saved['model'], strict=True)
    if sum(parameter.numel() for parameter in base.parameters()) != 100525:
        raise ValueError('ORIGINAL_PM16_PARAMETER_CONTRACT_REQUIRED')
    original_hash = parameter_hash(base)
    base.__class__ = PhysicsFlow
    base._forward_pre_hooks.clear()
    base._forward_pre_hooks_with_kwargs.clear()
    base.arm, base.native_output = arm, False
    base.dynamics_arm = arm if arm.startswith('F') else 'F0'
    base.feature_mode = arm if arm in ('R0', 'R1', 'R2', 'R3', 'R4') else 'R2'
    if arm == 'F5':
        base.feature_mode = 'R1'
    base.sr_arm = 'PM16' if base.feature_mode in ('R1', 'R3') else 'SR-111'
    base.capture_selection = base.capture_operator_grad = False
    base.effective_diffusion = arm in ('F2', 'F3', 'F4', 'F5')
    if base.feature_mode != 'R0':
        with isolated_cpu_seed(_seed(seed, 'srsr_physics_common_features_v1')):
            base.physics_groups = nn.ModuleList([nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, 16))
                                                for _ in range(4)])
            base.physics_feature_projection = nn.Linear(16, 64)
            base.physics_fusion = nn.Linear(128, 64)
            nn.init.normal_(base.physics_fusion.weight, std=1e-3)
            nn.init.zeros_(base.physics_fusion.bias)
    if base.effective_diffusion:
        del base.decoder
        base.physics_damage_gain = nn.Parameter(torch.full((16,), math.log(math.expm1(.01))))
    if arm == 'F3':
        with isolated_cpu_seed(_seed(seed, 'srsr_physics_bounded_residual_v1')):
            base.physics_residual = nn.Sequential(nn.Linear(17, 16), nn.GELU(), nn.Linear(16, 1))
            nn.init.normal_(base.physics_residual[-1].weight, std=1e-3)
            nn.init.zeros_(base.physics_residual[-1].bias)
    if arm == 'F4':
        with isolated_cpu_seed(_seed(seed, 'srsr_physics_observed_damage_feedback_v1')):
            base.physics_history_projection = nn.Linear(16, 64)
            nn.init.normal_(base.physics_history_projection.weight, std=1e-3)
            nn.init.zeros_(base.physics_history_projection.bias)
    parameters = sum(parameter.numel() for parameter in base.parameters())
    expected = 100525 if arm == 'R0' else {'F2': 110653, 'F3': 110958, 'F4': 111741, 'F5': 110653}.get(arm, 111789)
    if parameters != expected:
        raise ValueError('PHYSICS_ACTIVE_PARAMETER_REGISTRY_MISMATCH')
    metadata = dict(arm=arm, seed=seed, parameters=parameters,
                    nominal_trainable_parameters=sum(parameter.numel() for parameter in base.parameters() if parameter.requires_grad),
                    effective_gradient_activity_requires_observed_data_measurement=True,
                    original_PM16_parameters=100525, original_PM16_initial_state_sha256=original_hash,
                    initializer_archive_sha256=archive_sha, initial_state_sha256=parameter_hash(base),
                    feature_mode=base.feature_mode, dynamics_mode=base.dynamics_arm,
                    feature_group_layout='ABS_REF_innovation_quality_each6values6availability',
                    output_space='encoded', native_output=False, state_dimension=16,
                    native_delta_to_encoded_divisor=.2, provided_record_time_divisor=1000.,
                    damage_epsilon=DAMAGE_EPSILON if base.effective_diffusion else None,
                    residual_native_bound=RESIDUAL_NATIVE_BOUND if arm == 'F3' else None,
                    no_SOH_or_metadata_deployment_input=True, physical_state_identification_claim=False,
                    history_feedback='shared_effective_diffusion_head_on_observed_feature_context' if arm == 'F4' else None,
                    parameter_removed_from_base='decoder' if base.effective_diffusion else None)
    return base, metadata
