"""Keep the authenticated PM16 history; replace only future advancement."""
import numpy as np
import torch
from torch.nn import functional as F
from . import common as c
from .clock import ClockController,normalized_clock,parameters_from_raw,rate_multiplier
from scripts.common_flow_state_encoder_factorial import model as base
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.state_dynamics_shared_flow.model import flow

class NormalizedClockFlow(base.PooledStateDynamicsFlow):
    def infer(self,raw,point_mask,cutoff=100,history_identity=False,theta_override=None):
        state,anchor,theta,context=super().infer(raw,point_mask,cutoff,history_identity,theta_override)
        context['clock_raw']=self.clock_controller(context['c'])
        return state,anchor,theta,context

    def readout(self,state,condition,theta,clock_raw,query_records=None,cutoff=100,anchor=None,mode='ORIGINAL'):
        q=self.query_records if query_records is None else torch.as_tensor(query_records,device=state.device)
        if q.ndim!=1 or not bool(torch.isfinite(q).all() and (q>=cutoff).all()):raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        tau=(q.to(state.dtype)-cutoff)/1000.;tau=tau[None].expand(len(state),-1)
        rate,mean=theta
        if self.arm=='NC-RATE':
            T=tau;speed=torch.ones_like(tau);multipliers=rate_multiplier(clock_raw,self.clock_controller.basis)
            effective_rate=rate*(torch.ones_like(multipliers) if mode=='RATE_ONE' else multipliers)
            if mode not in ('ORIGINAL','RATE_ONE'):raise ValueError('INVALID_RATE_DIAGNOSTIC')
        else:
            T,speed=normalized_clock(tau,clock_raw);effective_rate=rate;multipliers=torch.ones_like(rate)
            if mode=='IDENTITY':T=tau
            elif mode=='AFFINE':
                fixed=(self.query_records.to(state.dtype)-cutoff)/1000.
                fixedT,_=normalized_clock(fixed[None],clock_raw)
                k=(fixed[None]*fixedT).sum(-1)/fixed.square().sum().clamp_min(1e-12);T=k[:,None]*tau
            elif mode!='ORIGINAL':raise ValueError('INVALID_CLOCK_DIAGNOSTIC')
        future=flow(state[:,None],T[...,None],(effective_rate[:,None],mean[:,None]))
        if anchor is None:anchor=self.anchor_head(torch.cat((state,condition),-1)).squeeze(-1)
        residual=self.decoder(future).squeeze(-1)-self.decoder(state).squeeze(-1)[:,None]
        residual=torch.where((q==cutoff)[None],0.,residual)
        return dict(queries=anchor[:,None]+residual,anchor=anchor),dict(future=future,T=T,speed=speed,rate_multiplier=multipliers,effective_rate=effective_rate)

    def forward(self,raw,point_mask,query_records=None,cutoff=100,return_context=False,history_identity=False,theta_override=None):
        if cutoff not in (40,60,80,100):raise ValueError('REGISTERED_PREFIX_REQUIRED')
        state,anchor,theta,context=self.infer(raw,point_mask,cutoff,history_identity,theta_override)
        result,details=self.readout(state,context['c'],theta,context['clock_raw'],query_records,cutoff,anchor)
        if self.training and cutoff==100 and getattr(self,'_collect_clock_diagnostics',False):self._training_clock_outputs.append(context['clock_raw'].detach())
        if return_context:result['context']=dict(context,state=state,anchor=anchor,**details)
        return result

def build(arm,seed=3407,*,require_canonical=False):
    if arm not in c.NEW_ARMS:
        if arm=='PM16':return base.build('PM16',seed,require_canonical=require_canonical)
        from scripts.backbone_flow_factorial_closure.model import build as old
        return old(arm,seed,require_canonical=require_canonical)
    network,meta=base.build('PM16',seed,require_canonical=require_canonical)
    if require_canonical:
        auth=c.read(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json');entry=auth['base_archives'][str(seed)]
        path=c.PRIVATE/'initializations'/entry['filename'];assert c.sha(path)==entry['sha256']
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['untrained'] is True and saved['arm']=='PM16' and saved['seed']==seed
        network.load_state_dict(saved['model'],strict=True)
        assert parameter_hash(network)==entry['initial_state_sha256']
    base_hash=parameter_hash(network);reference=F.softplus(network.generator_f.net[-1].bias[:16])+1e-4
    network.clock_controller=ClockController(arm,seed,reference)
    network.arm=arm;network.__class__=NormalizedClockFlow
    if require_canonical:
        auth=c.read(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json');entry=auth.get('arm_archives',{}).get(arm+'/'+str(seed))
        if entry:
            path=c.PRIVATE/'initializations'/entry['filename'];assert c.sha(path)==entry['sha256']
            saved=torch.load(path,map_location='cpu',weights_only=True)
            assert saved['untrained'] is True and saved['arm']==arm and saved['seed']==seed
            network.load_state_dict(saved['model'],strict=True)
            assert parameter_hash(network)==entry['initial_state_sha256']
        else:assert not (c.REPORT/'EXPERIMENT_LOCK.json').exists(),'FORMAL_INITIAL_ARCHIVE_REQUIRED'
    total=sum(p.numel() for p in network.parameters());assert total==c.read(c.SPEC)['architecture']['parameters'][arm]
    return network,dict(meta,arm=arm,loss_arm=arm,builder_arm=arm,parameters=total,active_parameters=total,
        initial_state_sha256=parameter_hash(network),authenticated_PM16_initial_state_sha256=base_hash,
        clock_controller_parameters=total-100525,initialization_tag='pcsa_normalized_clock_flow_v1_controller',
        future_forward_implementation='normalized_non_autonomous_clock_or_matched_constant_rate')

def training_mechanism(model,update):
    raw=torch.cat(model._training_clock_outputs);gamma,onset,width=parameters_from_raw(raw)
    groups={'controller':list(model.clock_controller.parameters()),'generator':list(model.generator_f.parameters()),
        'encoder':list(model.condition_blocks.parameters()),'frontend':list(model.frontend.parameters()),
        'anchor':list(model.anchor_head.parameters()),'decoder':list(model.decoder.parameters()),'state_projection':list(model.state_projection.parameters())}
    def norm(parameters):return float(torch.sqrt(sum((p.grad.detach().square().sum() for p in parameters if p.grad is not None),raw.new_zeros(()))))
    def stats(t):
        t=t.float();return dict(min=float(t.min()),mean=float(t.mean()),median=float(t.median()),max=float(t.max()))
    control=model.clock_controller
    row_norms=[float(x.abs()) for x in control.raw.grad] if model.arm=='NC-GLOBAL' else []
    if model.arm!='NC-GLOBAL':
        row_norms=[float(torch.sqrt(control.net[-1].weight.grad[j].square().sum()+control.net[-1].bias.grad[j].square())) for j in range(3)]
    return dict(optimizer_update=update,gradient_scope='full_effective_batch_before_clip',norms={k:norm(v) for k,v in groups.items()},controller_output_row_gradient_norms=row_norms,
        raw_coordinates=[stats(raw[:,j]) for j in range(3)],clock_active=model.arm!='NC-RATE',
        gamma=stats(gamma) if model.arm!='NC-RATE' else None,onset=stats(onset) if model.arm!='NC-RATE' else None,width=stats(width) if model.arm!='NC-RATE' else None,
        rate_multipliers=stats(rate_multiplier(raw,control.basis)) if model.arm=='NC-RATE' else None)
