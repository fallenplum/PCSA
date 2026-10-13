"""N34 repaired cells. No target, lifetime, or domain identifier enters forward."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class N34FixedRK4(nn.Module):
    def __init__(self, field, steps=16, time_scale=5000.0, method='rk4'):
        super().__init__(); self.field=field; self.steps=steps; self.time_scale=time_scale; self.method=method; self.nfe=0

    def forward(self, z0, query_cycles):
        with torch.autocast(device_type=z0.device.type, enabled=False):
            q=query_cycles.float()/self.time_scale
            if (q<0).any(): raise ValueError('negative absolute cycle gap')
            z=z0.float(); end=q.max().clamp_min(1e-8); dt=end/self.steps; grid=[z]; self.nfe=0
            for k in range(self.steps):
                t=dt*k
                def call(y,s):
                    self.nfe+=1
                    return self.field(torch.cat([y,s.expand(y.shape[0],1)],-1))
                a=call(z,t)
                if self.method=='euler': z=z+dt*a
                else:
                    b=call(z+dt*a/2,t+dt/2); c=call(z+dt*b/2,t+dt/2); d=call(z+dt*c,t+dt)
                    z=z+dt*(a+2*b+2*c+d)/6
                grid.append(z)
            v=torch.stack(grid,1); pos=(q/end*self.steps).clamp(0,self.steps)
            lo=pos.floor().long().clamp_max(self.steps-1); frac=(pos-lo)[None,:,None]
            return v[:,lo]*(1-frac)+v[:,lo+1]*frac


def interp_knots(v,gaps):
    pos=(gaps.float()/5000*(v.shape[-1]-1)).clamp(0,v.shape[-1]-1)
    lo=pos.floor().long().clamp_max(v.shape[-1]-2); f=(pos-lo)[None,:]
    return v[:,lo]*(1-f)+v[:,lo+1]*f


class N34SplineDecoder(nn.Module):
    def __init__(self,d_model=128,knots=17,hidden=64,correction=False):
        super().__init__(); self.head=nn.Sequential(nn.Linear(d_model,hidden),nn.GELU(),nn.Linear(hidden,knots)); self.correction=correction
        if correction: self.alpha=nn.Parameter(torch.zeros(()))
    def forward(self,h,gaps):
        v=self.head(h); v=v-v[:,:1]; out=interp_knots(v,gaps)
        return self.alpha*out if self.correction else out


class DynamicsDecoder(nn.Module):
    """Joint latent/loss integration with fixed history context and optional feedback."""
    def __init__(self,cell,d_model=128,latent=32,steps=16):
        super().__init__(); self.cell=cell; self.latent=latent; self.steps=steps
        self.state=nn.Linear(d_model,latent)
        self.field=nn.Sequential(nn.Linear(2*latent+1,64),nn.Tanh(),nn.Linear(64,latent))
        self.readout=nn.Linear(latent,1)
        self.free=cell=='D0_FREE_NODE'
        if not self.free: self.rate=nn.Sequential(nn.Linear(2*latent+1,64),nn.Tanh(),nn.Linear(64,1))
        if cell=='D5_SIGNED_RECOVERY_NODE': self.recovery=nn.Sequential(nn.Linear(latent+1,32),nn.Tanh(),nn.Linear(32,1))
        self.nfe=0; self.last_recovery=None

    def forward(self,h,gaps,donor=None):
        with torch.autocast(device_type=h.device.type,enabled=False):
            z0=self.state(h.float()); ctx=z0
            if donor is not None: z0=z0[donor]; ctx=ctx[donor]
            q=gaps.float()/5000; end=q.max().clamp_min(1e-8); dt=end/self.steps
            z=z0; loss=z0.new_zeros(z0.shape[0],1); grid=[torch.cat([z,loss],-1)]; self.nfe=0
            timeonly=self.cell in {'D1_TIME_ONLY_INTEGRAL','H2_DIRECT_PLUS_TIME_INTEGRAL'}
            autonomous=self.cell=='D2_AUTONOMOUS_NODE'; discrete=self.cell=='D6_DISCRETE_TRANSITION'
            def rhs(y,t):
                state=y[:,:self.latent]; tt=torch.zeros_like(t) if autonomous else t
                feedback=z0 if timeonly else state
                inputs=torch.cat([feedback,ctx,tt.expand(y.shape[0],1)],-1)
                dz=self.field(inputs); self.nfe+=1
                if self.free: rate=torch.zeros_like(y[:,-1:])
                else:
                    # field/readout contributes to the time-only rate too, so
                    # matched controls have equal active capacity.
                    raw=self.rate(inputs)+self.readout(dz)
                    rate=F.softplus(raw) if self.cell in {'D4_MONOTONE_LOSS_NODE','D5_SIGNED_RECOVERY_NODE'} else raw
                return torch.cat([dz,rate],-1)
            y=grid[0]
            for k in range(self.steps):
                t=dt*k; a=rhs(y,t)
                if discrete: y=y+dt*a
                else:
                    b=rhs(y+dt*a/2,t+dt/2); c=rhs(y+dt*b/2,t+dt/2); d=rhs(y+dt*c,t+dt)
                    y=y+dt*(a+2*b+2*c+d)/6
                grid.append(y)
            v=torch.stack(grid,1); pos=(q/end*self.steps).clamp(0,self.steps); lo=pos.floor().long().clamp_max(self.steps-1); f=(pos-lo)[None,:,None]
            states=v[:,lo]*(1-f)+v[:,lo+1]*f
            out=(self.readout(states[:,:,:self.latent])-self.readout(z0)[:,None]).squeeze(-1) if self.free else -states[:,:,-1]
            self.last_recovery=None
            if hasattr(self,'recovery'):
                inp=torch.cat([states[:,:,:self.latent],q[None,:,None].expand(h.shape[0],-1,1)],-1)
                baseline=self.recovery(torch.cat([z0,torch.zeros_like(z0[:,:1])],-1))
                recovery=.25*(torch.tanh(self.recovery(inp).squeeze(-1))-torch.tanh(baseline))
                out=out+recovery; self.last_recovery=recovery
            return out


class N34Model(nn.Module):
    CELLS={x for group in (
        ('F0_SOH_ONLY','F1_EARLY_STATS','F2_FULL_RAW_SADT','F3_CURVE_SHUFFLE','F4_SOHSLOPE_ONLY','F5_RICH_FEATURES_MATCHED'),
        ('S0_SADT_DIRECT','S1_PARAM_MATCHED_DIRECT','S2_SPLINE17','S3_SPLINE17_CAPACITY_MATCHED','S4_PARAMETRIC_TREND','S5_SMOOTH_PLUS_RATE_LOSS'),
        ('D0_FREE_NODE','D1_TIME_ONLY_INTEGRAL','D2_AUTONOMOUS_NODE','D3_NONAUTONOMOUS_NODE','D4_MONOTONE_LOSS_NODE','D5_SIGNED_RECOVERY_NODE','D6_DISCRETE_TRANSITION','D7_SHUFFLED_STATE_NODE'),
        ('H0_DIRECT_PLUS_SPLINE','H1_DIRECT_PLUS_ODE','H2_DIRECT_PLUS_TIME_INTEGRAL','H3_DIRECT_PLUS_ODE_RATE')) for x in group}
    def __init__(self,cell,base,d_model=128):
        super().__init__()
        if cell not in self.CELLS: raise ValueError(cell)
        self.cell=cell; self.base=base
        self.register_buffer('query_cycles',base.query_positions.detach().clone())
        self.register_buffer('gaps',self.query_cycles-99.)
        self.primary=cell.startswith('D') or cell in {'S2_SPLINE17','S3_SPLINE17_CAPACITY_MATCHED','S4_PARAMETRIC_TREND','S5_SMOOTH_PLUS_RATE_LOSS'}
        if self.primary: self.base.direct_head=nn.Identity()
        if cell=='S1_PARAM_MATCHED_DIRECT': self.base.direct_head=nn.Sequential(nn.Linear(128,288),nn.GELU(),nn.Dropout(.1),nn.Linear(288,128))
        if cell in {'S2_SPLINE17','S3_SPLINE17_CAPACITY_MATCHED','S5_SMOOTH_PLUS_RATE_LOSS','H0_DIRECT_PLUS_SPLINE'}:
            self.spline=N34SplineDecoder(hidden=104 if cell=='S3_SPLINE17_CAPACITY_MATCHED' else 64,correction=cell.startswith('H'))
        if cell=='S4_PARAMETRIC_TREND': self.trend=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,4))
        if cell.startswith('D') or cell in {'H1_DIRECT_PLUS_ODE','H2_DIRECT_PLUS_TIME_INTEGRAL','H3_DIRECT_PLUS_ODE_RATE'}:
            self.dynamics=DynamicsDecoder('D3_NONAUTONOMOUS_NODE' if cell=='D7_SHUFFLED_STATE_NODE' else cell)
            if cell.startswith('H'): self.alpha=nn.Parameter(torch.zeros(()))
        if cell=='F5_RICH_FEATURES_MATCHED':
            # Descriptor-only MLP with budget matched to the active SADT (~691K).
            self.base.cycle_encoder=nn.Identity(); self.base.history_blocks=nn.ModuleList([]); self.base.history_norm=nn.Identity(); self.base.direct_head=nn.Identity(); self.base.position.requires_grad_(False)
            self.feature_mlp=nn.Sequential(nn.Linear(121,512),nn.GELU(),nn.Linear(512,512),nn.GELU(),nn.Linear(512,576),nn.GELU(),nn.Linear(576,128))

    @property
    def query_positions(self): return self.query_cycles

    def encode(self,curves,physical,mask):
        h=self.base.cycle_encoder(curves,physical)+self.base.position[:,:curves.shape[1]]
        for block in self.base.history_blocks: h,_,_=block(h,~mask.bool())
        h=self.base.history_norm(h); w=mask.to(h.dtype).unsqueeze(-1)
        return (h*w).sum(1)/w.sum(1).clamp_min(1)

    @staticmethod
    def descriptors(curves,physical):
        raw=curves[:,:,:3]; a=raw[:,:10].mean((1,3)); b=raw[:,-10:].mean((1,3)); sa=raw[:,:10].std((1,3),unbiased=False); sb=raw[:,-10:].std((1,3),unbiased=False)
        soh=physical[:,:,0]; x=torch.linspace(-1,1,soh.shape[1],device=soh.device,dtype=soh.dtype)
        slope=(soh*x).mean(1,keepdim=True)/(x*x).mean()
        return torch.cat([soh[:,-1:],soh[:,:10].mean(1,keepdim=True),soh[:,-10:].mean(1,keepdim=True),slope,a,b,sa,sb,b-a],-1)

    def forward(self,curves,physical,mask,anchor,donor=None):
        cell=self.cell; desc=None
        if cell in {'F1_EARLY_STATS','F5_RICH_FEATURES_MATCHED'}: desc=self.descriptors(curves,physical)
        if cell=='F5_RICH_FEATURES_MATCHED': pred=self.feature_mlp(torch.cat([physical[:,:,0],desc,physical[:,-1,:2]],-1)); pooled=None
        else:
            if cell in {'F0_SOH_ONLY','F4_SOHSLOPE_ONLY'}:
                curves=curves.clone(); curves[:,:,:3]=0
            if cell=='F1_EARLY_STATS':
                curves=curves.clone(); curves[:,:,:3]=0
                # The 15 descriptor entries are deterministically broadcast
                # onto three channels/5 canonical regions; no new parameters.
                curves[:,:,:3]=desc[:,4:].reshape(-1,1,3,5).repeat(1,100,1,60).reshape(-1,100,3,300)
            if cell=='F3_CURVE_SHUFFLE':
                curves=curves.clone(); perm=torch.randperm(100,generator=torch.Generator().manual_seed(2024)).to(curves.device); curves[:,:,:3]=curves[:,perm,:3]
            if cell=='F4_SOHSLOPE_ONLY':
                physical=physical.clone(); y=physical[:,:,0]; x=torch.linspace(-1,1,100,device=y.device,dtype=y.dtype)
                slope=(y*x).mean(1,keepdim=True)/(x*x).mean(); centered=x.square()-x.square().mean(); curvature=(y*centered).mean(1,keepdim=True)/(centered.square().mean())
                physical[:,:,0]=y[:,-1:]+slope*(x-1)+curvature*(x.square()-1)
            pooled=self.encode(curves,physical,mask)
            pred=self.base.direct_head(pooled) if not self.primary else None
            if hasattr(self,'spline'):
                v=self.spline(pooled,self.gaps)
                pred=pred+v if cell.startswith('H') else v
            if hasattr(self,'trend'):
                par=self.trend(pooled.float()); a,b,c,d=F.softplus(par).unbind(-1); t=self.gaps[None]/5000
                pred=-(a[:,None]*t.pow(1+b[:,None])+c[:,None]*(1-torch.exp(-d[:,None]*t)))
            if hasattr(self,'dynamics'):
                v=self.dynamics(pooled,self.gaps,donor=donor)
                pred=pred+self.alpha*v if cell.startswith('H') else v
        return pred+anchor.float()[:,None],{'cell':cell,'nfe':getattr(getattr(self,'dynamics',None),'nfe',0)}

    def auxiliary_loss(self,pred,target,mask):
        zero=pred.sum()*0
        if self.cell not in {'S5_SMOOTH_PLUS_RATE_LOSS','H3_DIRECT_PLUS_ODE_RATE','D5_SIGNED_RECOVERY_NODE'}: return zero
        if self.cell=='D5_SIGNED_RECOVERY_NODE': return .01*self.dynamics.last_recovery.square().mean()
        # Caller supplies consecutive original labels, never interpolated labels.
        valid=mask[:,1:]&mask[:,:-1]
        dp=(pred[:,1:]-pred[:,:-1]).float(); dt=(target[:,1:]-target[:,:-1]).float()
        return .01*((dp-dt).square()*valid).sum()/valid.sum().clamp_min(1)
