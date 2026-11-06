"""Predicted future-code bridge; no teacher products enter deployment forward."""
import torch
from torch import nn
from scripts.common_flow_state_encoder_factorial import model as reference
from scripts.backbone_flow_factorial_closure import model as prior_builder
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash
from scripts.signal_only_4lodo_epo.model import _seed,parameter_hash
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from scripts.multiprefix_signal_confirmation.model import observer_input_guard

ARMS=('FSD-CAP','FSD-ISO','FSD-SUB')
KEY='pcsa_fsd_future_code_bridge_v1'

class FutureSubspaceFlow(reference.PooledStateDynamicsFlow):
    def __init__(self,base,arm,seed):
        nn.Module.__init__(self)
        for name in ('backbone','shared','r','variant','fair_arm','initialization_metadata'):setattr(self,name,getattr(base,name))
        for name,module in base.named_children():self.add_module(name,module)
        for name,value in base.named_buffers(recurse=False):self.register_buffer(name,value,persistent=name not in base._non_persistent_buffers_set)
        with isolated_cpu_seed(_seed(seed,KEY)):
            self.future_code=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,8))
            self.future_fusion=nn.Linear(8,128,bias=False)
            nn.init.zeros_(self.future_fusion.weight)
        self.fsd_arm=arm
        self.register_forward_pre_hook(observer_input_guard,with_kwargs=True)

    def infer(self,raw,point_mask,cutoff=100,history_identity=False,theta_override=None,fusion_zero=False):
        # Literal PM16 encoding and pooling before the registered bridge.
        allowed=torch.arange(100,device=raw.device)[None,:,None,None]<cutoff
        if not bool(torch.isfinite(raw[point_mask&allowed]).all()):raise ValueError('NONFINITE_OBSERVED_VIQ')
        e,valid,_=self.local_encode(raw,point_mask,cutoff)
        x=torch.where(valid[...,None],e+self.record_position[None,:cutoff],0.)
        for block in self.condition_blocks:x=block(x,valid)
        x=torch.where(valid[...,None],self.condition_norm(x),0.)
        mean=x.sum(1)/valid.sum(1).clamp_min(1)[:,None]
        ix=torch.where(valid,torch.arange(cutoff,device=x.device)[None],-1).max(-1).values
        last=x[torch.arange(len(x),device=x.device),ix.clamp_min(0)]
        last=torch.where((ix>=0)[:,None],last,0.)
        summary=torch.cat((mean,last),-1)
        code=self.future_code(summary)
        change=self.future_fusion(code)
        enhanced=summary+(torch.zeros_like(change) if fusion_zero else change)
        condition=self.condition_pool(enhanced);theta=self.generator_f(condition)
        if theta_override is not None:_,theta=theta_override
        state=self.state_projection(enhanced).tanh()
        anchor=self.anchor_head(torch.cat((state,condition),-1)).squeeze(-1)
        return state,anchor,theta,dict(c=condition,theta_f=theta,valid=valid,global_summary=summary,
            predicted_code=code,fusion_change=change)

    def forward(self,raw,point_mask,query_records=None,cutoff=100,return_context=False,fusion_zero=False):
        from scripts.state_dynamics_shared_flow.model import flow
        if cutoff not in (40,60,80,100):raise ValueError('UNREGISTERED_CUTOFF')
        state,anchor,theta,context=self.infer(raw,point_mask,cutoff,fusion_zero=fusion_zero)
        q=self.query_records if query_records is None else torch.as_tensor(query_records,device=raw.device)
        if q.ndim!=1 or not bool(torch.isfinite(q).all()) or not bool((q>=cutoff).all()):raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        future=flow(state[:,None],((q.to(state.dtype)-cutoff)/1000.)[None,:,None],(theta[0][:,None],theta[1][:,None]))
        correction=self.decoder(future).squeeze(-1)-self.decoder(state).squeeze(-1)[:,None]
        correction=torch.where((q==cutoff)[None],0.,correction)
        result=dict(queries=anchor[:,None]+correction,anchor=anchor)
        if return_context:result['context']=dict(context,state=state,future=future)
        return result

def build(arm,seed=3407,*,require_canonical=False):
    if arm in ('PM16','PA16-QUERY'):return prior_builder.build(arm,seed,require_canonical=require_canonical)
    assert arm in ARMS
    base,metadata=reference.build('PM16',seed,require_canonical=require_canonical)
    common=state_hash(base.state_dict());network=FutureSubspaceFlow(base,arm,seed)
    assert state_hash({k:v for k,v in network.state_dict().items() if not k.startswith(('future_code.','future_fusion.'))})==common
    count=sum(p.numel() for p in network.parameters());assert count==105941,count
    return network,dict(metadata,arm=arm,loss_arm=arm,parameters=count,active_parameters=count,
        initial_state_sha256=parameter_hash(network),common_initial_state_sha256=common,new_parameters=5416,
        bridge_initialization_key=KEY,teacher_in_forward=False,teacher_in_state_dict=False)
