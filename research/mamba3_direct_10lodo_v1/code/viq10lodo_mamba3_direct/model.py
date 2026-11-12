"""Authenticated official Mamba3 history with a direct residual readout."""
import torch
from torch import nn
from . import common as c
from scripts.viq10lodo_official_mamba import model as original
from scripts.viq10lodo_official_mamba import common as original_common
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.signal_only_4lodo_epo.train import state_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

HEAD_SEED_TAG = 'pcsa_official_mamba3_direct_v1_residual_128'


class OfficialMamba3Direct(nn.Module):
    native_output = False

    def __init__(self, authenticated_flow, seed):
        super().__init__()
        self.arm, self.fair_arm = 'Mamba3-Direct', 'B0-FAIR'
        for name, module in authenticated_flow.named_children():
            if name not in ('generator_f', 'decoder'):
                self.add_module(name, module)
        for name, value in authenticated_flow.named_buffers(recurse=False):
            self.register_buffer(name, value, persistent=name not in authenticated_flow._non_persistent_buffers_set)
        with isolated_cpu_seed(_seed(seed, HEAD_SEED_TAG)):
            self.direct_head = nn.Linear(128, 128)

    local_encode = original.OfficialMamba3Flow.local_encode

    def forward(self, raw, point_mask, query_records=None, cutoff=100, return_context=False):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError('REGISTERED_PREFIX_REQUIRED')
        embedding, valid, _ = self.local_encode(raw, point_mask, cutoff)
        history = torch.where(valid[..., None], embedding + self.record_position[None, :cutoff], 0.0)
        for block in self.condition_blocks:
            history = block(history, valid)
        history = torch.where(valid[..., None], self.condition_norm(history), 0.0)
        mean = history.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=raw.device)[None], -1).max(-1).values
        last = history[torch.arange(len(raw), device=raw.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.0)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        residual = self.direct_head(summary)
        q = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all()) or not bool((q >= cutoff).all()):
            raise ValueError('REGISTERED_KNOWN_QUERY_REQUIRED')
        matches = q[:, None] == self.query_records[None]
        if not bool(matches.any(-1).all()):
            raise ValueError('DIRECT_HEAD_USES_FIXED_128_QUERY_COORDINATES')
        prediction = anchor[:, None] + residual[:, matches.to(torch.int64).argmax(-1)]
        result = dict(queries=prediction, anchor=anchor)
        if return_context:
            result['context'] = dict(summary=summary, state=state, c=condition, valid=valid)
        return result


def common_state(model):
    return {name: value for name, value in model.state_dict().items()
            if not name.startswith(('generator_f.', 'decoder.', 'direct_head.'))}


def build(arm, seed, *, require_canonical=True):
    assert arm == 'Mamba3-Direct'
    flow, metadata = original.build('Mamba3-Flow', seed, require_canonical=require_canonical)
    authentication = original_common.read(original_common.PUBLIC / 'INITIALIZER_AUTHENTICATION.json')
    expected = authentication['flow_initializations']['Mamba3-Flow/' + str(seed)]
    assert parameter_hash(flow) == expected['initial_state_sha256']
    source_initial = parameter_hash(flow)
    shared_hash = state_hash(common_state(flow))
    network = OfficialMamba3Direct(flow, seed)
    assert state_hash(common_state(network)) == shared_hash
    assert not hasattr(network, 'generator_f') and not hasattr(network, 'decoder')
    count = sum(parameter.numel() for parameter in network.parameters())
    metadata.update(arm=arm, parameters=count, active_parameters=count,
        initial_state_sha256=parameter_hash(network), common_state_sha256=shared_hash,
        authenticated_Mamba3_Flow_initial_state_sha256=source_initial,
        original_initializer_receipt_sha256=c.sha(original_common.PUBLIC / 'INITIALIZER_AUTHENTICATION.json'),
        direct_head_parameters=sum(p.numel() for p in network.direct_head.parameters()),
        head_initialization_key=HEAD_SEED_TAG,
        implementation='official_Mamba3_SISO_same_history_learned_anchor_plus_Linear128_residual',
        future_forward_implementation='direct_fixed_128_query_residual;no_flow_no_future_state',
        native_output=False, output_space='encoded', pretrained_selected_weights_loaded=False)
    return network, metadata


def training_mechanism(model, update):
    norms = {}
    for name, module in [('frontend', model.frontend), ('local', model.local),
                         ('history', model.condition_blocks), ('direct_head', model.direct_head),
                         ('condition_pool', model.condition_pool), ('state_projection', model.state_projection),
                         ('anchor_head', model.anchor_head)]:
        gradients = [p.grad.square().sum() for p in module.parameters() if p.grad is not None]
        norms[name] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
    return dict(optimizer_update=update, gradient_scope='effective_batch_before_clip', norms=norms)
