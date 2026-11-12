"""Matched SRSR/raw local routing with inherited Direct and Query readouts."""
import torch
from torch import nn

from scripts.viq10lodo_factorial_extension import model as reference
from scripts.pm16_flow_vs_query.model import (
    HEAD_SEED_TAG as QUERY_HEAD_SEED_TAG,
    SharedTimeQuery,
    common_state_hash as query_common_state_hash,
)
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.signal_only_4lodo_epo.train import state_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


DIRECT_HEAD_SEED_TAG = 'pcsa_official_mamba3_direct_v1_residual_128'
DIRECT_ARMS = ('SR111-DIRECT', 'SR000-DIRECT')
QUERY_ARMS = ('SR000-QUERY',)


def common_state(network):
    """Common history and learned-anchor tensors across all three heads."""
    return {
        name: value
        for name, value in network.state_dict().items()
        if not name.startswith(('generator_f.', 'decoder.', 'direct_head.'))
    }


class SRDirect(reference.SelfReferenceFlow):
    """Use the exact previous Direct128 head on the inherited SRSR history."""

    def infer(self, raw, point_mask, cutoff=100, history_identity=False,
              theta_override=None, reference=None):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError('REGISTERED_PREFIX_REQUIRED')
        if history_identity or theta_override is not None:
            raise ValueError('UNREGISTERED_HISTORY_OR_THETA_INTERVENTION')
        if reference is None:
            if self.sr_arm != 'SR-000':
                raise ValueError('AUTHENTICATED_REFERENCE_VIEW_REQUIRED')
            reference = raw
        embedding, valid = self.local_encode_views(raw, reference, point_mask, cutoff)
        history = torch.where(
            valid[..., None], embedding + self.record_position[None, :cutoff], 0.0)
        for block in self.condition_blocks:
            history = block(history, valid)
        history = torch.where(valid[..., None], self.condition_norm(history), 0.0)
        mean = history.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(
            valid, torch.arange(cutoff, device=raw.device)[None], -1).max(-1).values
        last = history[torch.arange(len(raw), device=raw.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.0)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        context = dict(summary=summary, state=state, c=condition, valid=valid)
        return state, anchor, None, context

    def forward(self, raw, point_mask, reference=None, query_records=None,
                cutoff=100, return_context=False):
        _, anchor, _, context = self.infer(
            raw, point_mask, cutoff, reference=reference)
        residual = self.direct_head(context['summary'])
        query = self.query_records if query_records is None else torch.as_tensor(
            query_records, device=raw.device)
        if query.ndim != 1 or not bool(torch.isfinite(query).all()) or not bool(
                (query >= cutoff).all()):
            raise ValueError('REGISTERED_KNOWN_QUERY_REQUIRED')
        matches = query[:, None] == self.query_records[None]
        if not bool(matches.any(-1).all()):
            raise ValueError('DIRECT_HEAD_USES_FIXED_128_QUERY_COORDINATES')
        prediction = anchor[:, None] + residual[:, matches.to(torch.int64).argmax(-1)]
        result = dict(queries=prediction, anchor=anchor)
        if return_context:
            result['context'] = context
        return result


class RawSharedTimeQuery(reference.SelfReferenceFlow):
    """Original PM16 SharedTimeQuery on the unchanged raw-view history."""
    readout = SharedTimeQuery.readout

    def forward(self, raw, point_mask, reference=None, query_records=None,
                cutoff=100, return_context=False):
        state, anchor, theta, context = self.infer(
            raw, point_mask, cutoff, reference=reference)
        query = self.query_records if query_records is None else query_records
        result = dict(
            queries=self.readout(state, anchor, theta, query, cutoff),
            anchor=anchor)
        if return_context:
            result['context'] = dict(context, state=state)
        return result


def build(arm, seed=2024, *, require_canonical=True):
    if arm not in (*DIRECT_ARMS, *QUERY_ARMS):
        raise ValueError('UNREGISTERED_HEAD_INTERACTION_ARM')
    routing = 'SR-111' if arm == 'SR111-DIRECT' else 'SR-000'
    network, metadata = reference.build(
        routing, seed, require_canonical=require_canonical)
    authenticated_flow_hash = parameter_hash(network)
    shared_hash = state_hash(common_state(network))
    if arm in DIRECT_ARMS:
        del network.generator_f
        del network.decoder
        with isolated_cpu_seed(_seed(seed, DIRECT_HEAD_SEED_TAG)):
            network.direct_head = nn.Linear(128, 128)
        network.__class__ = SRDirect
        expected_parameters = 114285
        head_parameters = 16512
        initialization_key = DIRECT_HEAD_SEED_TAG
        future_implementation = 'direct_fixed_128_query_residual;no_flow_no_future_state'
    else:
        query_shared_hash = query_common_state_hash(network)
        with isolated_cpu_seed(_seed(seed, QUERY_HEAD_SEED_TAG)):
            network.decoder = nn.Sequential(
                nn.Linear(50, 22), nn.GELU(), nn.Linear(22, 1, bias=False))
            nn.init.normal_(network.decoder[-1].weight, mean=0.0, std=0.01)
        network.__class__ = RawSharedTimeQuery
        assert query_common_state_hash(network) == query_shared_hash
        expected_parameters = 100517
        head_parameters = 1144
        initialization_key = QUERY_HEAD_SEED_TAG
        future_implementation = 'anchored_shared_time_query_50_22'
    network.arm = arm
    network.native_output = False
    assert network.sr_arm == routing
    assert state_hash(common_state(network)) == shared_hash
    parameters = sum(parameter.numel() for parameter in network.parameters())
    assert parameters == expected_parameters
    metadata.update(
        arm=arm, builder_arm=arm, loss_arm=arm, routing_arm=routing,
        parameters=parameters, active_parameters=parameters,
        initial_state_sha256=parameter_hash(network),
        common_state_sha256=shared_hash,
        authenticated_flow_initial_state_sha256=authenticated_flow_hash,
        head_parameters=head_parameters, head_initialization_key=initialization_key,
        future_forward_implementation=future_implementation,
        encoder_and_anchor_jointly_trained=True,
        no_observed_SOH_or_metadata_input=True,
        pretrained_selected_weights_loaded=False,
        native_output=False, output_space='encoded')
    if arm in QUERY_ARMS:
        metadata['common_initial_state_sha256'] = query_common_state_hash(network)
        metadata['decoder_parameters'] = head_parameters
        metadata['decoder_initialization_key'] = initialization_key
    return network, metadata


def training_mechanism(model, update):
    if model.arm in QUERY_ARMS:
        return reference.training_mechanism(model, update)
    norms = {}
    for name, module in (
        ('frontend', model.frontend), ('local', model.local),
        ('history', model.condition_blocks), ('direct_head', model.direct_head),
        ('condition_pool', model.condition_pool),
        ('state_projection', model.state_projection), ('anchor', model.anchor_head),
    ):
        gradients = [
            parameter.grad.detach().square().sum()
            for parameter in module.parameters() if parameter.grad is not None
        ]
        norms[name] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
    return dict(
        optimizer_update=update,
        gradient_scope='effective_batch_before_clip', norms=norms)
