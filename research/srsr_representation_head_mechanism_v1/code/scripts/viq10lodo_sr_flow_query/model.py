import torch
from torch import nn
from scripts.viq10lodo_factorial_extension import model as sr
from scripts.pm16_flow_vs_query.model import SharedTimeQuery, HEAD_SEED_TAG, common_state_hash
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

class SRSharedTimeQuery(sr.SelfReferenceFlow):
    readout = SharedTimeQuery.readout

    def forward(self, raw, point_mask, reference=None, query_records=None, cutoff=100, return_context=False):
        state,anchor,theta,context = self.infer(raw,point_mask,cutoff,reference=reference)
        query = self.query_records if query_records is None else query_records
        result = dict(queries=self.readout(state,anchor,theta,query,cutoff),anchor=anchor)
        if return_context:
            result['context'] = dict(context,state=state)
        return result

def build(arm, seed=2024, *, require_canonical=True):
    assert arm in ('SR111-QUERY', 'SR111-FLOW')
    network,metadata = sr.build('SR-111',seed,require_canonical=True)
    original_hash = parameter_hash(network)
    shared_hash = common_state_hash(network)
    if arm == 'SR111-QUERY':
        with isolated_cpu_seed(_seed(seed,HEAD_SEED_TAG)):
            decoder = nn.Sequential(nn.Linear(50,22),nn.GELU(),nn.Linear(22,1,bias=False))
            nn.init.normal_(decoder[-1].weight,mean=0.,std=.01)
        network.decoder = decoder
        network.__class__ = SRSharedTimeQuery
    assert common_state_hash(network) == shared_hash
    count = sum(parameter.numel() for parameter in network.parameters())
    assert count == (100517 if arm == 'SR111-QUERY' else 100525)
    metadata.update(arm=arm,parameters=count,active_parameters=count,
        initial_state_sha256=parameter_hash(network),common_initial_state_sha256=shared_hash,
        authenticated_SR111_full_initial_state_sha256=original_hash,
        decoder_parameters=sum(parameter.numel() for parameter in network.decoder.parameters()),
        decoder_initialization_key=HEAD_SEED_TAG if arm=='SR111-QUERY' else 'inherited_flow_decoder',
        future_forward_implementation='anchored_shared_time_query_50_22' if arm=='SR111-QUERY' else 'inherited_analytic_flow',
        encoder_and_anchor_jointly_trained=True,soh100_deployment_input=False)
    return network,metadata

training_mechanism = sr.training_mechanism
