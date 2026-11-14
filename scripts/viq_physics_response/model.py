"""VIQ response views and staged encoder/decoder controls on authenticated PM16."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.multiprefix_signal_confirmation.model import prefix_support
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.srsr_physics_v1 import model as original
from scripts.state_dynamics_shared_flow.model import AttentionBlock, flow
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from .protocol import canonical_config, config_sha256


FEATURE_INDICES = {
    'F1': tuple(range(12)),
    'F2': tuple(range(14)),
    'F3': (*range(12), *range(14, 20)),
    'F4': (*range(12), *range(14, 26)),
}
ODE_NODES = 16
ODE_FINAL_TAU = 5.


class ResponseAdapter(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(2 * features, 16), nn.GELU(), nn.Linear(16, 64))
            for name in ('level', 'reference', 'innovation', 'second')
        })
        self.scales = nn.Parameter(torch.full((4,), .03))

    @staticmethod
    def evolution(values, observed):
        length = values.shape[1]
        positions = torch.arange(length, device=values.device)[None, :, None].expand_as(observed)
        first = torch.where(observed, positions, length).cummin(dim=1).values
        first = torch.where(first < length, first, 0)
        reference = torch.where(observed, values - values.gather(1, first), 0.)
        latest = torch.where(observed, positions, -1).cummax(dim=1).values
        previous = torch.cat((torch.full_like(latest[:, :1], -1), latest[:, :-1]), dim=1)
        innovation_mask = observed & (previous >= 0)
        innovation = torch.where(innovation_mask, values - values.gather(1, previous.clamp_min(0)), 0.)
        gap = torch.where(innovation_mask, positions - previous, 0)
        first_previous = torch.cat((torch.zeros_like(values[:, :1]), values[:, :-1]), dim=1)
        second_previous = torch.cat((torch.zeros_like(values[:, :2]), values[:, :-2]), dim=1)
        observed_previous = torch.cat((torch.zeros_like(observed[:, :1]), observed[:, :-1]), dim=1)
        observed_second = torch.cat((torch.zeros_like(observed[:, :2]), observed[:, :-2]), dim=1)
        second_mask = observed & observed_previous & observed_second
        second = torch.where(second_mask, values - 2 * first_previous + second_previous, 0.)
        return dict(level=(values, observed), reference=(reference, observed),
                    innovation=(innovation, innovation_mask), second=(second, second_mask),
                    previous_valid_gap=gap)

    def forward(self, values, observed):
        evolution = self.evolution(values, observed)
        result = {}
        for index, name in enumerate(('level', 'reference', 'innovation', 'second')):
            value, mask = evolution[name]
            clean = torch.where(mask, value, 0.)
            active = mask.any(dim=-1, keepdim=True).to(values.dtype)
            result[name] = self.scales[index] * self.encoders[name](torch.cat((clean, mask.to(values.dtype)), dim=-1)) * active
        result['joint'] = sum(result[name] for name in ('level', 'reference', 'innovation', 'second')) * .25
        result['previous_valid_gap'] = evolution['previous_valid_gap']
        result['innovation_mask'] = evolution['innovation'][1]
        result['second_mask'] = evolution['second'][1]
        return result


class LocalTCN(nn.Module):
    """Two shared causal depthwise/pointwise residual layers within each phase."""
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleDict(dict(
            norm=nn.LayerNorm(64), depthwise=nn.Conv1d(64, 64, 3, padding=2, groups=64),
            pointwise=nn.Linear(64, 64), dropout=nn.Dropout(.1))) for _ in range(2)])

    def forward(self, value, valid):
        for layer in self.layers:
            clean = torch.where(valid[..., None], layer['norm'](value), 0.)
            mixed = layer['depthwise'](clean.transpose(1, 2))[..., :value.shape[1]].transpose(1, 2)
            value = torch.where(valid[..., None], value + layer['dropout'](layer['pointwise'](F.gelu(mixed))), 0.)
        return value


class MaskedGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(64, 64)
        self.dropout = nn.Dropout(.1)

    def forward(self, value, valid):
        state = value.new_zeros(len(value), 64)
        outputs = []
        for index in range(value.shape[1]):
            updated = self.cell(torch.where(valid[:, index, None], value[:, index], 0.), state)
            state = torch.where(valid[:, index, None], updated, state)
            outputs.append(torch.where(valid[:, index, None], self.dropout(state), 0.))
        return torch.stack(outputs, dim=1)


class TokenMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.net = nn.Sequential(nn.Linear(64, 96), nn.GELU(), nn.Linear(96, 64), nn.Dropout(.1))

    def forward(self, value, valid):
        clean = torch.where(valid[..., None], self.norm(value), 0.)
        return torch.where(valid[..., None], value + self.net(clean), 0.)


class VIQPhysicsResponse(original.PhysicsFlow):
    def _physical_conditions(self, features, feature_mask, record_valid, cutoff):
        if features is None or feature_mask is None or features.shape != (len(record_valid), 100, 26) or feature_mask.shape != features.shape:
            raise ValueError('PHYSICAL_BANK_AND_AVAILABILITY_BATCH_100_26_REQUIRED')
        allowed = (torch.arange(100, device=features.device)[None] < cutoff) & record_valid
        safe_mask = torch.where(allowed[..., None], feature_mask, 0)
        if not bool(torch.isfinite(safe_mask).all() and ((safe_mask == 0) | (safe_mask == 1)).all()):
            raise ValueError('BINARY_OBSERVABLE_FEATURE_MASK_REQUIRED')
        observed = safe_mask.bool().index_select(-1, self.response_feature_indices)
        value = features.index_select(-1, self.response_feature_indices)
        value = torch.where(observed, value, 0.)
        if not bool(torch.isfinite(value).all()):
            raise ValueError('NONFINITE_OBSERVED_RESPONSE_FEATURE')
        return self.response_adapter(value, observed)

    def local_encode_views(self, raw, reference, point_mask, cutoff, features=None,
                           shape_viq=None, shape_mask=None, feature_mask=None):
        config = self.response_config
        view = config['view']
        if view == 'N_ONLY':
            if shape_viq is None or shape_mask is None:
                raise ValueError('OBSERVED_SHAPE_VIEW_REQUIRED')
            support = prefix_support(shape_viq, shape_mask, cutoff)
            primary = torch.where(support[..., None], shape_viq, 0.)
            tokens, valid = self.frontend(primary, support, None, None)
            other, other_valid = None, None
        else:
            support = prefix_support(raw, point_mask, cutoff)
            primary = torch.where(support[..., None], raw, 0.)
            tokens, valid = self.frontend(primary, support, None, None)
            other, other_valid = None, None
            if view == 'LEGACY_FUSION':
                if reference is None:
                    raise ValueError('ORIGINAL_SELF_REFERENCE_VIQ_REQUIRED')
                prefix_support(reference, point_mask, cutoff)
                normalized = torch.where(support[..., None], reference, 0.)
                other, other_valid = self.frontend(normalized, support, None, None)
            elif view in ('FUSION', 'ROUTE'):
                if shape_viq is None or shape_mask is None:
                    raise ValueError('OBSERVED_SHAPE_VIEW_REQUIRED')
                shape_support = prefix_support(shape_viq, shape_mask, cutoff)
                normalized = torch.where(shape_support[..., None], shape_viq, 0.)
                other, other_valid = self.frontend(normalized, shape_support, None, None)

        if config['local'] == 'TCN_MAMBA':
            tokens = self.response_tcn(tokens.reshape(-1, 15, 64), valid.reshape(-1, 15)).reshape_as(tokens)
            if other is not None:
                other = self.response_tcn(other.reshape(-1, 15, 64), other_valid.reshape(-1, 15)).reshape_as(other)
        phase_valid = support.any(dim=-1)
        record_valid = phase_valid.any(dim=-1)
        conditions = self._physical_conditions(features, feature_mask, record_valid, cutoff)
        positioned = {name: conditions[name][:, :, None, None] for name in ('level', 'reference', 'innovation', 'second', 'joint')}
        self.response_context = dict(previous_valid_record_gap=conditions['previous_valid_gap'],
                                     innovation_mask=conditions['innovation_mask'], second_difference_mask=conditions['second_mask'])

        routed = view == 'ROUTE' and config['local'] != 'TCN'
        if routed:
            content = tokens + positioned['level']
            ordinary = tokens + positioned['joint']
            proposed = (other + (positioned['reference'] + positioned['second']) * .5,
                        other + positioned['innovation'], other + positioned['level'])
            selectors = tuple(torch.where(other_valid[..., None], proposal, ordinary) if enabled == '1' else ordinary
                              for proposal, enabled in zip(proposed, config['route_bits']))
            self.response_context['shape_selector_fallback_patches'] = valid & ~other_valid
        else:
            content = tokens + positioned['joint']
            if other is not None:
                content = content + other
            selectors = (content, content, content)
            self.response_context['shape_selector_fallback_patches'] = None

        flat_content = content.reshape(-1, 15, 64)
        flat_valid = valid.reshape(-1, 15)
        if config['local'] == 'TCN':
            mixed = self.response_tcn(flat_content, flat_valid).reshape_as(content)
            if self.capture_selection:
                self.selection_details = dict(available=False, reason='NO_LOCAL_SSM_IN_TCN_ONLY_CONTROL')
                self.selection_full = {}
        else:
            if self.capture_selection:
                records = torch.as_tensor([record - 1 for record in original.CAPTURE_RECORDS], device=raw.device)
                batch = torch.arange(len(raw), device=raw.device)[:, None, None]
                phases = torch.arange(2, device=raw.device)[None, None]
                self._capture_indices = ((batch * 100 + records[None, :, None]) * 2 + phases).flatten()
            flattened = {id(content): flat_content}
            flat_selectors = []
            for selector in selectors:
                if id(selector) not in flattened:
                    flattened[id(selector)] = selector.reshape(-1, 15, 64)
                flat_selectors.append(flattened[id(selector)])
            mixed = self._local_mix(flat_content, tuple(flat_selectors), flat_valid).reshape_as(content)
        pooled = (mixed * valid[..., None]).sum(dim=-2) / valid.sum(dim=-1).clamp_min(1)[..., None]
        edges = support[..., 1:] & support[..., :-1]
        lengths = torch.where(edges, (primary[..., 1:, :] - primary[..., :-1, :]).abs().sum(dim=-1), 0.).sum(dim=-1)
        encoded = self.cycle_projection(torch.cat((pooled.flatten(2), phase_valid.to(primary.dtype), lengths), dim=-1))
        encoded = torch.where(record_valid[..., None], encoded, 0.)
        return encoded[:, :cutoff], record_valid[:, :cutoff]

    def infer(self, raw, point_mask, cutoff=100, reference=None, features=None,
              shape_viq=None, shape_mask=None, feature_mask=None):
        encoded, valid = self.local_encode_views(raw, reference, point_mask, cutoff, features,
                                                 shape_viq, shape_mask, feature_mask)
        value = torch.where(valid[..., None], encoded + self.record_position[None, :cutoff], 0.)
        for block in self.condition_blocks:
            value = block(value, valid)
        value = torch.where(valid[..., None], self.condition_norm(value), 0.)
        mean = value.sum(dim=1) / valid.sum(dim=1).clamp_min(1)[:, None]
        index = torch.where(valid, torch.arange(cutoff, device=value.device)[None], -1).max(dim=-1).values
        last = value[torch.arange(len(value), device=value.device), index.clamp_min(0)]
        last = torch.where((index >= 0)[:, None], last, 0.)
        summary = torch.cat((mean, last), dim=-1)
        condition = self.condition_pool(summary)
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), dim=-1)).squeeze(-1)
        return state, anchor, dict(c=condition, valid=valid, response=self.response_context)

    def _ode_states(self, state, condition, tau):
        grid = torch.linspace(0., ODE_FINAL_TAU, ODE_NODES, device=state.device, dtype=state.dtype)
        trajectory, current = [state], state

        def velocity(value, time):
            coordinate = time.to(value).reshape(1, 1).expand(len(value), 1)
            return self.response_ode(torch.cat((value, condition, coordinate), dim=-1))

        for left, right in zip(grid[:-1], grid[1:]):
            step = right - left
            k1 = velocity(current, left)
            k2 = velocity(current + step * k1 * .5, left + step * .5)
            k3 = velocity(current + step * k2 * .5, left + step * .5)
            k4 = velocity(current + step * k3, right)
            current = current + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            trajectory.append(current)
        stacked = torch.stack(trajectory, dim=1)
        left = torch.searchsorted(grid, tau, right=True).sub(1).clamp(0, ODE_NODES - 2)
        fraction = (tau - grid[left]) / (grid[left + 1] - grid[left])
        return stacked[:, left] * (1 - fraction[None, :, None]) + stacked[:, left + 1] * fraction[None, :, None]

    def forward(self, raw, point_mask, reference=None, shape_viq=None, shape_mask=None,
                features=None, feature_mask=None, query_records=None, cutoff=100, return_context=False):
        state, anchor, context = self.infer(raw, point_mask, cutoff, reference, features,
                                            shape_viq, shape_mask, feature_mask)
        query = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if query.ndim != 1 or query.numel() == 0 or not bool(torch.isfinite(query).all() and (query >= cutoff).all() and (query <= 5000).all()):
            raise ValueError('KNOWN_QUERY_BETWEEN_CUTOFF_AND_5000_REQUIRED')
        tau = (query.to(state.dtype) - cutoff) / 1000.
        decoder = self.response_config['decoder']
        if decoder == 'QUERY_MLP':
            common = torch.cat((state, context['c']), dim=-1)[:, None].expand(-1, len(query), -1)
            time = tau[None, :, None].expand(len(raw), -1, -1)
            at_tau = self.response_query(torch.cat((common, time), dim=-1)).squeeze(-1)
            at_zero = self.response_query(torch.cat((common[:, 0], state.new_zeros(len(raw), 1)), dim=-1)).squeeze(-1)
            correction = at_tau - at_zero[:, None]
        else:
            if decoder == 'FLOW':
                theta = self.generator_f(context['c'])
                future = flow(state[:, None], tau[None, :, None], (theta[0][:, None], theta[1][:, None]))
                context['theta_f'] = theta
            else:
                future = self._ode_states(state, context['c'], tau)
            correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
            context['future'] = future
        correction = torch.where((query == cutoff)[None], 0., correction)
        result = dict(queries=anchor[:, None] + correction, anchor=anchor)
        if return_context:
            result['context'] = dict(context, state=state, native_anchor=.8 + .2 * anchor,
                                     decoder=decoder, native_prediction=.8 + .2 * result['queries'])
        return result


def build_for_runtime(config, seed, initializer_path):
    config = canonical_config(config)
    base, metadata = original.build('R0', int(seed), Path(initializer_path))
    base.__class__ = VIQPhysicsResponse
    base.response_config = config
    base.feature_mode = 'VIQ_RESPONSE'
    base.native_output = False
    base.register_buffer('response_feature_indices', torch.as_tensor(FEATURE_INDICES[config['feature_set']], dtype=torch.long))
    features = len(FEATURE_INDICES[config['feature_set']])
    with isolated_cpu_seed(_seed(seed, f'viq_response_adapter_v1_F{features}')):
        base.response_adapter = ResponseAdapter(features)
    if config['local'] != 'MAMBA':
        with isolated_cpu_seed(_seed(seed, 'viq_response_shared_local_tcn_v1')):
            base.response_tcn = LocalTCN()
        if config['local'] == 'TCN':
            del base.local
    if config['cross'] != 'MAMBA':
        count = len(base.condition_blocks)
        constructor = {'GRU': MaskedGRU, 'TRANSFORMER': AttentionBlock, 'MLP': TokenMLP}[config['cross']]
        with isolated_cpu_seed(_seed(seed, 'viq_response_cross_' + config['cross'])):
            base.condition_blocks = nn.ModuleList([constructor() for _ in range(count)])
    if config['decoder'] != 'FLOW':
        del base.generator_f
        with isolated_cpu_seed(_seed(seed, 'viq_response_decoder_' + config['decoder'])):
            if config['decoder'] == 'QUERY_MLP':
                del base.decoder
                base.response_query = nn.Sequential(nn.Linear(33, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1))
            else:
                base.response_ode = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, 16))
    config_sha = config_sha256(config)
    base.arm = 'CFG_' + config_sha[:12]
    parameters = sum(parameter.numel() for parameter in base.parameters())
    initial = parameter_hash(base)
    metadata.update(arm=base.arm, configuration=config, configuration_sha256=config_sha, config_sha256=config_sha,
                    feature_mode=base.feature_mode,
                    parameters=parameters, nominal_trainable_parameters=sum(parameter.numel() for parameter in base.parameters() if parameter.requires_grad),
                    initial_state_sha256=initial, initial_state_hash=initial, init_state_hash=initial,
                    response_feature_indices=list(FEATURE_INDICES[config['feature_set']]), response_feature_dimension=features,
                    response_adapter_parameters=sum(parameter.numel() for parameter in base.response_adapter.parameters()),
                    permanent_G3_branch=False, local_ssm_present=config['local'] != 'TCN',
                    ordinary_factorial_selector='R_tokens_plus_mean_of_all_four_response_embeddings',
                    routed_content='R_tokens_plus_level_response_embedding',
                    routed_delta='shape_tokens_plus_mean_reference_and_strict_second_difference',
                    routed_B='shape_tokens_plus_previous_valid_observation_difference',
                    routed_C='shape_tokens_plus_level_response_embedding',
                    innovation_coordinate='previous_valid_retained_record_difference_without_gap_division',
                    previous_valid_gap_recorded=True, second_difference_requires_three_adjacent_valid_records=True,
                    N_ONLY_policy='shape_tokens_and_common_observed_descriptors;all_missing_records_masked;no_R_or_legacy_N_fallback',
                    N_ONLY_descriptors_may_retain_absolute_scale=True,
                    shape_selector_fallback='ordinary_R_selector_at_unobserved_shape_patch;no_domain_or_fallback_flag_input',
                    shape_view='qualified_segment_resampled_to_uniform_charge_progress_150_points_Vtilde_Itilde_xi',
                    pointwise_R_shape_physical_alignment_certified=False,
                    effective_view='FUSION' if config['local'] == 'TCN' and config['view'] == 'ROUTE' else config['view'],
                    TCN_only_is_whole_local_family_control=config['local'] == 'TCN',
                    effective_gradient_activity_requires_observed_data_measurement=True,
                    decoder=config['decoder'], output_space='encoded', native_output=False,
                    ode_nodes=ODE_NODES if config['decoder'] == 'ODE' else None,
                    ode_RK4_steps=ODE_NODES - 1 if config['decoder'] == 'ODE' else None,
                    ode_function_evaluations=4 * (ODE_NODES - 1) if config['decoder'] == 'ODE' else None,
                    ode_grid_tau=[0., ODE_FINAL_TAU] if config['decoder'] == 'ODE' else None,
                    ode_query_state_interpolation='linear_on_fixed_known_query_coordinate_grid' if config['decoder'] == 'ODE' else None,
                    no_observed_SOH_or_domain_deployment_input=True, physical_state_identification_claim=False)
    return base, metadata


build = build_for_runtime
