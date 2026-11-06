"""Replace only PM16's initial-state mapping, preserving authenticated common tensors."""
import torch
from torch.nn import functional as F
from .mode_query import ModeReader
from scripts.common_flow_state_encoder_factorial import model as base
from scripts.state_dynamics_shared_flow.model import flow
from scripts.signal_only_4lodo_epo.model import parameter_hash

class ModeQueryFlow(base.PooledStateDynamicsFlow):
    def infer(self,raw,point_mask,cutoff=100,history_identity=False,theta_override=None,reader_mode='ORIGINAL'):
        e,valid,_=self.local_encode(raw,point_mask,cutoff)
        x=torch.where(valid[...,None],e+self.record_position[None,:cutoff],0.)
        for block in self.condition_blocks:x=block(x,valid)
        H=torch.where(valid[...,None],self.condition_norm(x),0.)
        mean=H.sum(1)/valid.sum(1).clamp_min(1)[:,None]
        indices=torch.where(valid,torch.arange(cutoff,device=H.device)[None],-1).max(-1).values
        last=H[torch.arange(len(H),device=H.device),indices.clamp_min(0)]
        last=torch.where((indices>=0)[:,None],last,0.)
        summary=torch.cat((mean,last),-1);condition=self.condition_pool(summary)
        theta=self.generator_f(condition)
        if theta_override is not None:_,theta=theta_override
        rate=theta[0]
        if reader_mode=='QUERY_REF':rate=self.state_reader.lambda_init[None].expand_as(rate)
        elif reader_mode=='QUERY_ROLL1':rate=rate.roll(1,-1)
        elif reader_mode!='ORIGINAL':raise ValueError('UNREGISTERED_READER_INTERVENTION')
        reader_rate=rate.detach() if self.arm=='MQ-SG' else rate
        state,details=self.state_reader(H,valid,reader_rate)
        anchor=self.anchor_head(torch.cat((state,condition),-1)).squeeze(-1)
        return state,anchor,theta,dict(c=condition,theta_f=theta,valid=valid,history=H,summary=summary,reader_rate=rate,**details)

    def readout(self,state,condition,theta,query_records,cutoff,future_identity=False,anchor=None):
        q=self.query_records if query_records is None else torch.as_tensor(query_records,device=state.device)
        if q.ndim!=1 or not bool(torch.isfinite(q).all() and (q>=cutoff).all()):raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        tau=(q.to(state.dtype)-cutoff)/1000.
        future=state[:,None].expand(-1,len(q),-1) if future_identity else flow(state[:,None],tau[None,:,None],(theta[0][:,None],theta[1][:,None]))
        correction=self.decoder(future).squeeze(-1)-self.decoder(state).squeeze(-1)[:,None]
        correction=torch.zeros_like(correction) if future_identity else torch.where((q==cutoff)[None],0.,correction)
        if anchor is None:anchor=self.anchor_head(torch.cat((state,condition),-1)).squeeze(-1)
        return dict(queries=anchor[:,None]+correction,anchor=anchor),future

    def forward(self,raw,point_mask,query_records=None,cutoff=100,return_context=False,future_identity=False,history_identity=False,theta_override=None,reader_mode='ORIGINAL'):
        if cutoff not in (40,60,80,100):raise ValueError('UNREGISTERED_CUTOFF')
        state,anchor,theta,context=self.infer(raw,point_mask,cutoff,history_identity,theta_override,reader_mode)
        result,future=self.readout(state,context['c'],theta,query_records,cutoff,future_identity,anchor)
        if return_context:result['context']=dict(context,state=state,future=future)
        return result

def build(arm,seed=3407,*,require_canonical=False):
    if arm not in ('MQ-STATIC','MQ-FLOW','MQ-SG'):
        from scripts.backbone_flow_factorial_closure.model import build as old
        return old(arm,seed,require_canonical=require_canonical)
    network,meta=base.build('PM16',seed,require_canonical=require_canonical)
    original_hash=parameter_hash(network)
    final=network.generator_f.net[-1]
    assert torch.count_nonzero(final.weight[:16])==0
    reference=F.softplus(final.bias[:16])+1e-4
    assert sum(p.numel() for p in network.state_projection.parameters())==5816
    del network.state_projection
    network.state_reader=ModeReader('MQ-FLOW' if arm=='MQ-SG' else arm,seed,reference)
    network.arm=arm
    network.__class__=ModeQueryFlow
    if require_canonical:
        from . import common as c
        archive_arm='MQ-FLOW' if arm=='MQ-SG' else arm
        auth=c.read(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json')
        entry=auth['untrained_archives'][archive_arm+'/'+str(seed)]
        path=c.PRIVATE/'initializations'/entry['filename']
        assert c.sha(path)==entry['sha256'], 'MQ_UNTRAINED_ARCHIVE_SHA'
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['untrained'] is True and saved['seed']==seed and saved['arm']==archive_arm
        state=saved['model'];original=network.state_dict()
        assert list(state)==list(original)
        for name,tensor in state.items():
            assert tensor.shape==original[name].shape and tensor.dtype==original[name].dtype and torch.isfinite(tensor).all(),name
        network.load_state_dict(state,strict=True)
        assert parameter_hash(network)==auth['initializations'][archive_arm+'/'+str(seed)]['initial_state_sha256']
        meta.update(mode_reader_untrained_archive_restored=True,mode_reader_archive_sha256=entry['sha256'])
    total=sum(p.numel() for p in network.parameters());assert total==99845
    return network,dict(meta,arm=arm,loss_arm=arm,builder_arm=arm,parameters=total,active_parameters=total,
        initial_state_sha256=parameter_hash(network),authenticated_PM16_initial_state_sha256=original_hash,
        state_estimator='mode_query_reader',state_estimator_parameters=5136,state_estimator_parameter_difference_from_observer=-688,
        removed_state_projection_parameters=5816,initialization_tag='pcsa_mode_query_flow_v1_reader',
        future_forward_implementation='unchanged_diagonal_affine_flow_and_decoder_difference')
