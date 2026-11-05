"""Authenticated pooled Mamba/Attention interfaces and the fixed shared query."""
import torch
from . import common as c
from scripts.common_flow_state_encoder_factorial import model as reference
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash
from scripts.pm16_flow_vs_query.model import SharedTimeQuery,common_state_hash,HEAD_SEED_TAG
from scripts.signal_only_4lodo_epo.model import parameter_hash


def restore_untrained_query(network,seed):
    auth=c.read(c.PUBLIC/'QUERY_INITIALIZER_AUTHENTICATION.json')['entries'][str(seed)]
    path=c.HISTORY_PRIVATE/'initializations'/('QUERY_seed'+str(seed)+'.pt')
    assert c.sha(path)==auth['archive_sha256']
    archive=torch.load(path,map_location='cpu',weights_only=False)
    assert archive['untrained'] is True and archive['seed']==seed
    assert state_hash(archive['model'])==auth['full_state_sha256']
    state={k.removeprefix('decoder.'):v for k,v in archive['model'].items() if k.startswith('decoder.')}
    assert sum(v.numel() for v in state.values())==1144 and len(state)==3
    algorithm_matches=all(torch.equal(v,network.decoder.state_dict()[k]) for k,v in state.items())
    # The archived untrained tensors are authoritative, independently of constructors.
    network.decoder.load_state_dict(state,strict=True)
    assert state_hash(network.decoder.state_dict())==state_hash(state)
    return dict(query_untrained_archive_sha256=auth['archive_sha256'],query_untrained_decoder_sha256=state_hash(state),query_seed_algorithm_matches_archive=algorithm_matches)


def build(arm,seed=3407,*,require_canonical=False):
    assert arm in c.ARMS
    base=arm.removesuffix('-QUERY')
    network,metadata=reference.build(base,seed,require_canonical=require_canonical)
    base_hash=parameter_hash(network);common_hash=common_state_hash(network);count=metadata['parameters']
    query=arm.endswith('-QUERY');identity={}
    if query:
        network=SharedTimeQuery(network,seed);identity=restore_untrained_query(network,seed)
    assert common_state_hash(network)==common_hash
    total=sum(p.numel() for p in network.parameters())
    assert total==count-8*int(query)
    metadata=dict(metadata,**identity,arm=arm,loss_arm=arm,builder_arm=arm,initial_state_sha256=parameter_hash(network),
        parameters=total,active_parameters=total,authenticated_flow_initial_state_sha256=base_hash,
        common_initial_state_sha256=common_hash,decoder_parameters=1144 if query else 1152,
        head_initialization_tag=HEAD_SEED_TAG if query else 'sd_decoder_r16',
        future_forward_implementation='SharedTimeQuery.forward' if query else 'StateDynamicsFlow.forward',
        all_arms_contain_local_Mamba=True,risk_balancing_enabled=False,source_identity_used_in_training_loss=False)
    return network,metadata
