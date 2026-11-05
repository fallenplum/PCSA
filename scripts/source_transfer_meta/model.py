"""Original PM16 parameters and outputs; expose only the existing summary."""
import torch
from torch import nn
from scripts.common_flow_state_encoder_factorial import model as original
from scripts.backbone_flow_factorial_closure import model as query_reference
from scripts.state_dynamics_shared_flow.model import flow

HEAD_MODULES=('condition_pool','state_projection','generator_f','anchor_head','decoder')
NEW_ARMS=('PM16-META-DOM','PM16-META-MIX')


class MetaPM16(original.PooledStateDynamicsFlow):
    def infer(self,*args,**kwargs):
        captured=[]
        timing=[torch.cuda.Event(enable_timing=True) for _ in range(3)] if self.training and getattr(self,'_record_training_cost',False) else None
        if timing:timing[0].record()
        def capture(module,inputs):
            captured.append(inputs[0])
            if timing:timing[1].record()
        handle=self.condition_pool.register_forward_pre_hook(capture)
        try:state,anchor,theta,context=super().infer(*args,**kwargs)
        finally:handle.remove()
        assert len(captured)==1
        result=dict(context,summary=captured[0])
        if timing:result['_cost_events']=timing
        return state,anchor,theta,result

    def forward(self,*args,**kwargs):
        result=super().forward(*args,**kwargs)
        if 'context' in result and '_cost_events' in result['context']:
            result['context']['_cost_events'][2].record()
        return result


class FunctionalHead(nn.Module):
    """An unattached view of the same five head modules, with functional weights."""
    def __init__(self,network):
        super().__init__()
        for name in HEAD_MODULES:self.add_module(name,getattr(network,name))

    def forward(self,summary,query_records,cutoff):
        condition=self.condition_pool(summary)
        rate,mean=self.generator_f(condition)
        state=self.state_projection(summary).tanh()
        anchor=self.anchor_head(torch.cat((state,condition),-1)).squeeze(-1)
        tau=(query_records.to(summary.dtype)-cutoff)/1000.
        future=flow(state[:,None],tau[None,:,None],(rate[:,None],mean[:,None]))
        correction=self.decoder(future).squeeze(-1)-self.decoder(state).squeeze(-1)[:,None]
        correction=torch.where((query_records==cutoff)[None],0.,correction)
        return dict(queries=anchor[:,None]+correction,anchor=anchor)


def head_parameters(network):
    result={name:p for name,p in network.named_parameters() if name.split('.')[0] in HEAD_MODULES}
    assert sum(p.numel() for p in result.values())==18953
    assert sum(p.numel() for p in network.parameters())==100525
    return result


def build(arm,seed=3407,*,require_canonical=False):
    if arm in ('PM16','PA16-QUERY'):
        return query_reference.build(arm,seed,require_canonical=require_canonical)
    assert arm in NEW_ARMS
    network,metadata=original.build('PM16',seed,require_canonical=require_canonical)
    network.__class__=MetaPM16
    head_parameters(network)
    return network,dict(metadata,arm=arm,loss_arm=arm,builder_arm='PM16',
        head_parameters=18953,encoder_parameters=81572,new_parameters=0,
        meta_gradient='conditional_exact_head_second_order;encoder_base_only',
        summary_interface='original_condition_pool_input_hook;no_extra_encoder_forward')
