"""Authenticated PM16 history encoder with the registered shared time query."""
import torch
from torch import nn
from . import common as c
from scripts.common_flow_state_encoder_factorial import model as reference
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash
from scripts.signal_only_4lodo_epo.model import _seed,parameter_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from scripts.multiprefix_signal_confirmation.model import observer_input_guard


HEAD_SEED_TAG='pm16_shared_query_50_22_v1'


def common_state_hash(network):
    return state_hash({name:value for name,value in network.state_dict().items() if not name.startswith('decoder.')})


class SharedTimeQuery(reference.PooledStateDynamicsFlow):
    """Adopt authenticated common modules and replace only their decoder."""
    def __init__(self,authenticated_flow,seed):
        nn.Module.__init__(self)
        for name in ('backbone','shared','r','variant','fair_arm','initialization_metadata'):
            setattr(self,name,getattr(authenticated_flow,name))
        with isolated_cpu_seed(_seed(seed,HEAD_SEED_TAG)):
            query_head=nn.Sequential(nn.Linear(50,22),nn.GELU(),nn.Linear(22,1,bias=False))
            nn.init.normal_(query_head[-1].weight,mean=0.,std=.01)
        for name,module in authenticated_flow.named_children():
            self.add_module(name,query_head if name=='decoder' else module)
        for name,value in authenticated_flow.named_buffers(recurse=False):
            self.register_buffer(name,value,persistent=name not in authenticated_flow._non_persistent_buffers_set)
        self.register_forward_pre_hook(observer_input_guard,with_kwargs=True)

    def readout(self,state,anchor,theta,query_records,cutoff):
        q=torch.as_tensor(query_records,device=state.device)
        if q.ndim!=1 or not bool(torch.isfinite(q).all()) or not bool((q>=cutoff).all()):
            raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        rate,mean=theta
        features=torch.cat((state,mean,torch.log1p(rate)),-1)
        tau=(q.to(state.dtype)-cutoff)/1000.
        clock=torch.stack((tau,torch.log1p(tau)),-1)
        u=torch.cat((features[:,None].expand(-1,len(q),-1),clock[None].expand(len(state),-1,-1)),-1)
        u0=torch.cat((features,features.new_zeros(len(state),2)),-1)
        correction=self.decoder(u).squeeze(-1)-self.decoder(u0).squeeze(-1)[:,None]
        correction=torch.where((q==cutoff)[None],0.,correction)
        return anchor[:,None]+correction

    def forward(self,raw,point_mask,query_records=None,cutoff=100,return_context=False):
        if cutoff not in (40,60,80,100):raise ValueError('UNREGISTERED_CUTOFF')
        state,anchor,theta,context=self.infer(raw,point_mask,cutoff)
        q=self.query_records if query_records is None else query_records
        result=dict(queries=self.readout(state,anchor,theta,q,cutoff),anchor=anchor)
        if return_context:result['context']=dict(context,state=state)
        return result


def build(arm,seed=3407,*,require_canonical=False):
    assert arm in ('PM16','PM16-QUERY')
    network,metadata=reference.build('PM16',seed,require_canonical=require_canonical)
    full_flow_hash=parameter_hash(network);common_hash=common_state_hash(network)
    if arm=='PM16-QUERY':network=SharedTimeQuery(network,seed)
    assert common_state_hash(network)==common_hash
    count=sum(p.numel() for p in network.parameters())
    assert count==(100525 if arm=='PM16' else 100517)
    metadata=dict(metadata,arm=arm,loss_arm=arm,builder_arm=arm,
        initial_state_sha256=parameter_hash(network),parameters=count,active_parameters=count,
        authenticated_flow_initial_state_sha256=full_flow_hash,common_initial_state_sha256=common_hash,
        decoder_parameters=sum(p.numel() for p in network.decoder.parameters()),
        head_initialization_tag=HEAD_SEED_TAG if arm=='PM16-QUERY' else 'sd_decoder_r16',
        future_forward_implementation='SharedTimeQuery.forward' if arm=='PM16-QUERY' else 'StateDynamicsFlow.forward',
        risk_balancing_enabled=False,source_identity_used_in_training_loss=False)
    return network,metadata
