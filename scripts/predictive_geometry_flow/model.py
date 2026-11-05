"""Keep the authenticated PM16, replacing only its post-generator interface."""
import torch
from torch import nn
from .geometry import PredictiveGeometryRefiner,MODES
from scripts.common_flow_state_encoder_factorial import model as reference
from scripts.backbone_flow_factorial_closure import model as prior_builder
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash
from scripts.signal_only_4lodo_epo.model import _seed,parameter_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from scripts.multiprefix_signal_confirmation.model import observer_input_guard
from scripts.state_dynamics_shared_flow.model import flow

PROPOSAL_SEED_KEY='pcsa_pg_flow_proposal_v1'


class PredictiveGeometryFlow(reference.PooledStateDynamicsFlow):
    def __init__(self,base,mode,seed):
        nn.Module.__init__(self)
        for name in ('backbone','shared','r','variant','fair_arm','initialization_metadata'):
            setattr(self,name,getattr(base,name))
        for name,module in base.named_children():self.add_module(name,module)
        for name,value in base.named_buffers(recurse=False):
            self.register_buffer(name,value,persistent=name not in base._non_persistent_buffers_set)
        with isolated_cpu_seed(_seed(seed,PROPOSAL_SEED_KEY)):
            self.refiner=PredictiveGeometryRefiner(mode)
        self.register_forward_pre_hook(observer_input_guard,with_kwargs=True)

    def infer(self,raw,point_mask,cutoff=100,*,details=False):
        e,valid,_=self.local_encode(raw,point_mask,cutoff)
        x=torch.where(valid[...,None],e+self.record_position[None,:cutoff],0.)
        for block in self.condition_blocks:x=block(x,valid)
        x=torch.where(valid[...,None],self.condition_norm(x),0.)
        mean=x.sum(1)/valid.sum(1).clamp_min(1)[:,None]
        indices=torch.where(valid,torch.arange(cutoff,device=x.device)[None],-1).max(-1).values
        last=x[torch.arange(len(x),device=x.device),indices.clamp_min(0)]
        last=torch.where((indices>=0)[:,None],last,0.)
        summary=torch.cat((mean,last),-1)
        condition=self.condition_pool(summary)
        raw_state=self.state_projection(summary)
        raw_rate,raw_mean=self.generator_f.net(condition).chunk(2,-1)
        rate=torch.nn.functional.softplus(raw_rate)+1e-4
        base_state=raw_state.tanh()
        anchor=self.anchor_head(torch.cat((base_state,condition),-1)).squeeze(-1)
        (state,mean,rate),info=self.refiner(summary,raw_state,raw_mean,rate,self.decoder,self.query_records,cutoff,details=details)
        return state,anchor,(rate,mean),dict(c=condition,theta_f=(rate,mean),valid=valid,refinement=info)

    def forward(self,raw,point_mask,query_records=None,cutoff=100,return_context=False):
        if cutoff not in (40,60,80,100):raise ValueError('UNREGISTERED_CUTOFF')
        state,anchor,theta,context=self.infer(raw,point_mask,cutoff,details=return_context)
        q=self.query_records if query_records is None else torch.as_tensor(query_records,device=raw.device)
        if q.ndim!=1 or not bool(torch.isfinite(q).all()) or not bool((q>=cutoff).all()):
            raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        tau=(q.to(state.dtype)-cutoff)/1000.
        future=flow(state[:,None],tau[None,:,None],(theta[0][:,None],theta[1][:,None]))
        correction=self.decoder(future).squeeze(-1)-self.decoder(state).squeeze(-1)[:,None]
        correction=torch.where((q==cutoff)[None],0.,correction)
        result=dict(queries=anchor[:,None]+correction,anchor=anchor)
        if return_context:result['context']=dict(context,state=state,future=future)
        return result


def build(arm,seed=3407,*,require_canonical=False):
    if arm in ('PM16','PA16-QUERY'):
        return prior_builder.build(arm,seed,require_canonical=require_canonical)
    assert arm in MODES
    network,metadata=reference.build('PM16',seed,require_canonical=require_canonical)
    common=state_hash(network.state_dict());network=PredictiveGeometryFlow(network,arm,seed)
    assert state_hash({k:v for k,v in network.state_dict().items() if not k.startswith('refiner.')})==common
    count=sum(p.numel() for p in network.parameters());assert count==106237
    return network,dict(metadata,arm=arm,loss_arm=arm,parameters=count,active_parameters=count,
        initial_state_sha256=parameter_hash(network),common_initial_state_sha256=common,
        refinement_parameters=5712,proposal_initialization_key=PROPOSAL_SEED_KEY,
        geometry_backward='detached_current_metric_first_order',future_forward_implementation='PredictiveGeometryFlow.forward')
