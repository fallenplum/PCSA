"""PM16 with a shared-token local selective memory and fixed correspondence."""
import torch
from torch import nn
from torch.nn import functional as F
from scripts.common_flow_state_encoder_factorial import model as reference
from scripts.backbone_flow_factorial_closure import model as prior_builder
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash
from scripts.signal_only_4lodo_epo.model import _seed,parameter_hash
from src.models.battery_mamba_prefix_future.model import DenseMamba2,isolated_cpu_seed
from scripts.multiprefix_signal_confirmation.model import observer_input_guard

ARMS=('CT-FEAT','CT-NODISP','CT-FULL')
KEY='pcsa_correspondence_transport_mamba_v1'


@torch.jit.script
def transported_scan(x,dt,A,b,c,D,w,valid):
    # x [B,K,P,L,H,F], b/c [B,K,P,L,N], W [B,K,P,L,L].
    B,K,P,L,H,Fdim=x.shape
    N=b.shape[-1]
    state=x.new_zeros((B,P,L,H,Fdim,N))
    outputs=torch.jit.annotate(list[torch.Tensor],[])
    for k in range(K):
        transported=torch.matmul(w[:,k].reshape(B*P,L,L),state.reshape(B*P,L,H*Fdim*N)).reshape(B,P,L,H,Fdim,N)
        decay=torch.exp(dt[:,k]*A)[...,None,None]
        state=decay*transported+dt[:,k,...,None,None]*x[:,k,...,None]*b[:,k,:,:,None,None,:]
        state=torch.where(valid[:,k,:,:,None,None,None],state,0.)
        y=(state*c[:,k,:,:,None,None,:]).sum(-1)+x[:,k]*D[None,None,None,:,None]
        outputs.append(torch.where(valid[:,k,:,:,None,None],y,0.))
    return torch.stack(outputs,1)


class RegionalMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection=nn.Linear(71,32)
        self.norm=nn.LayerNorm(32)
        self.mixer=DenseMamba2(d_model=32,d_state=8,d_conv=1,expand=2,headdim=16)
        self.dropout=nn.Dropout(.1)
        self.fusion=nn.Linear(128,128,bias=False)
        nn.init.zeros_(self.fusion.weight)

    def forward(self,tokens,features,w,valid,*,transport=True,nodisp=False,zero_displacement=False):
        if zero_displacement:
            features=features.clone();features[...,3]=0
        full=torch.cat((tokens,features),-1)
        if nodisp:full=torch.cat((full[...,:67],full[...,68:]),-1)
        u=self.input_projection(full)
        m=self.mixer
        z,xbc,dt=torch.split(m.in_proj(self.norm(u)),[64,80,4],-1)
        # d_conv=1: no temporal cache or spatial mixing.
        xbc=F.silu(xbc*m.conv1d.weight[:,0,0]+m.conv1d.bias)
        x,b,c=torch.split(xbc,[64,8,8],-1)
        delta=F.softplus(dt+m.dt_bias)
        if not transport:
            prev=torch.cat((torch.zeros_like(valid[:,:1]),valid[:,:-1]),1)
            w=torch.diag_embed((valid&prev).to(u.dtype))
        y=transported_scan(x.reshape(*x.shape[:-1],4,16),delta,-m.A_log.exp(),b,c,m.D,w,valid)
        y=m.out_proj(m.norm(y.flatten(-2),z))
        output=torch.where(valid[...,None],u+self.dropout(y),0.)
        by_record=output.sum(-2)/valid.sum(-1).clamp_min(1)[...,None]
        record_valid=valid.any(-1)
        mean=by_record.sum(1)/record_valid.sum(1).clamp_min(1)[...,None]
        ix=torch.where(record_valid,torch.arange(valid.shape[1],device=u.device)[None,:,None],-1).max(1).values
        last=by_record[torch.arange(len(u),device=u.device)[:,None],ix.clamp_min(0),torch.arange(2,device=u.device)[None]]
        last=torch.where((ix>=0)[...,None],last,0.)
        region=torch.cat((mean,last),-1).flatten(1)
        return region,self.fusion(region)


class CorrespondenceTransportFlow(reference.PooledStateDynamicsFlow):
    def __init__(self,base,arm,seed):
        nn.Module.__init__(self)
        for name in ('backbone','shared','r','variant','fair_arm','initialization_metadata'):setattr(self,name,getattr(base,name))
        for name,module in base.named_children():self.add_module(name,module)
        for name,value in base.named_buffers(recurse=False):self.register_buffer(name,value,persistent=name not in base._non_persistent_buffers_set)
        with isolated_cpu_seed(_seed(seed,KEY)):
            self.region=RegionalMemory()
            if arm=='CT-NODISP':
                full=self.region.input_projection;small=nn.Linear(70,32)
                with torch.no_grad():
                    small.weight.copy_(torch.cat((full.weight[:,:67],full.weight[:,68:]),-1));small.bias.copy_(full.bias)
                self.region.input_projection=small
        self.ct_arm=arm
        self.register_forward_pre_hook(observer_input_guard,with_kwargs=True)

    def local_and_region(self,raw,point_mask,cutoff,ct_w,ct_features):
        allowed=torch.arange(100,device=raw.device)[None,:,None,None]<cutoff
        mask=point_mask&allowed
        raw=torch.where(mask[...,None],raw,0.)
        tokens,valid=self.frontend(raw,mask,None,None)
        shape=tokens.shape
        tokens=self.local(tokens.reshape(-1,15,64),valid.reshape(-1,15)).reshape(shape)
        pooled=(tokens*valid[...,None]).sum(-2)/valid.sum(-1).clamp_min(1)[...,None]
        phase_valid=mask.any(-1)
        edges=mask[...,1:]&mask[...,:-1]
        lengths=torch.where(edges,(raw[...,1:,:]-raw[...,:-1,:]).abs().sum(-1),0.).sum(-1)
        e=self.cycle_projection(torch.cat((pooled.flatten(2),phase_valid.to(raw.dtype),lengths),-1))
        v=phase_valid.any(-1);e=torch.where(v[...,None],e,0.)
        return e[:,:cutoff],v[:,:cutoff],tokens[:,:cutoff],valid[:,:cutoff]

    def infer(self,raw,point_mask,cutoff=100,history_identity=False,theta_override=None,
              ct_w=None,ct_features=None,state_identity=False,zero_displacement=False):
        if ct_w is None or ct_features is None:
            raise ValueError('FROZEN_PREFIX_CORRESPONDENCE_REQUIRED')
        e,valid,tokens,patch_valid=self.local_and_region(raw,point_mask,cutoff,ct_w,ct_features)
        x=torch.where(valid[...,None],e+self.record_position[None,:cutoff],0.)
        for block in self.condition_blocks:x=block(x,valid)
        x=torch.where(valid[...,None],self.condition_norm(x),0.)
        mean=x.sum(1)/valid.sum(1).clamp_min(1)[:,None]
        ix=torch.where(valid,torch.arange(cutoff,device=x.device)[None],-1).max(-1).values
        last=x[torch.arange(len(x),device=x.device),ix.clamp_min(0)]
        last=torch.where((ix>=0)[:,None],last,0.)
        global_summary=torch.cat((mean,last),-1)
        region,change=self.region(tokens,ct_features[:,:cutoff],ct_w[:,:cutoff],patch_valid,
            transport=self.ct_arm!='CT-FEAT' and not state_identity,nodisp=self.ct_arm=='CT-NODISP',zero_displacement=zero_displacement)
        summary=global_summary+change
        condition=self.condition_pool(summary);theta=self.generator_f(condition)
        if theta_override is not None:_,theta=theta_override
        state=self.state_projection(summary).tanh()
        anchor=self.anchor_head(torch.cat((state,condition),-1)).squeeze(-1)
        return state,anchor,theta,dict(c=condition,theta_f=theta,valid=valid,
            global_summary=global_summary,regional_summary=region,regional_change=change)

    def forward(self,raw,point_mask,query_records=None,cutoff=100,return_context=False,
                ct_w=None,ct_features=None,state_identity=False,zero_displacement=False):
        from scripts.state_dynamics_shared_flow.model import flow
        if cutoff not in (40,60,80,100):raise ValueError('UNREGISTERED_CUTOFF')
        state,anchor,theta,context=self.infer(raw,point_mask,cutoff,ct_w=ct_w,ct_features=ct_features,
            state_identity=state_identity,zero_displacement=zero_displacement)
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
    common=state_hash(base.state_dict());network=CorrespondenceTransportFlow(base,arm,seed)
    assert state_hash({k:v for k,v in network.state_dict().items() if not k.startswith('region.')})==common
    count=sum(p.numel() for p in network.parameters())
    assert count=={'CT-FEAT':126297,'CT-NODISP':126265,'CT-FULL':126297}[arm],count
    return network,dict(metadata,arm=arm,loss_arm=arm,parameters=count,active_parameters=count,
        initial_state_sha256=parameter_hash(network),common_initial_state_sha256=common,
        regional_parameters=count-100525,regional_initialization_key=KEY,expected_full_to_nodisp_deleted_column=67,
        future_forward_implementation='unchanged_PM16_flow_anchor_decoder_equations')
