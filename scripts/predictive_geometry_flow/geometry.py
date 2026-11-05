"""First-order, detached output metric and bounded parameter refinement."""
import math
import torch
from torch import nn

RADIUS = 0.25
BETA = 4.0
METRIC_EPSILON = 1e-6
PROBE_INDICES = (0,8,17,25,34,42,51,59,68,76,85,93,102,110,119,127)
MODES = ('PG-RAW','PG-ISO','PG-GEOM')


def decoder_input_gradient(decoder, value):
    first, activation, last = decoder
    assert isinstance(first,nn.Linear) and isinstance(activation,nn.GELU)
    assert activation.approximate=='none' and last.bias is None
    pre = torch.nn.functional.linear(value,first.weight,first.bias)
    derivative = .5*(1+torch.erf(pre/math.sqrt(2))) + pre*torch.exp(-.5*pre.square())/math.sqrt(2*math.pi)
    return (derivative*last.weight[0])@first.weight


def analytic_jacobian(decoder,state,mean,rate,tau):
    """Native residual RMS rows, with anchor fixed; pre-tanh and log-rate coordinates."""
    clock=rate[:,None]*tau[None,:,None]
    decay=torch.exp(-clock)
    future=decay*state[:,None]-torch.expm1(-clock)*mean[:,None]
    at_future=decoder_input_gradient(decoder,future)
    at_start=decoder_input_gradient(decoder,state)[:,None]
    state_part=(at_future*decay-at_start)*(1-state[:,None].square())
    mean_part=at_future*(-torch.expm1(-clock))*(1-mean[:,None].square())
    clock_decay=torch.where(torch.isfinite(clock),clock*decay,0.)
    rate_part=-at_future*clock_decay*(state-mean)[:,None]
    result=(.2/math.sqrt(len(tau)))*torch.cat((state_part,mean_part,rate_part),-1)
    return torch.where((tau==0)[None,:,None],0.,result)


def metric_factor(jacobian):
    """Recomputed every forward, with no gradient through the metric or Cholesky."""
    with torch.no_grad():
        j=jacobian.detach()
        normalized=j/torch.sqrt(j.square().sum((-2,-1),keepdim=True)+METRIC_EPSILON**2)
        identity=torch.eye(normalized.shape[-2],dtype=j.dtype,device=j.device)
        system=identity+BETA*(normalized@normalized.transpose(-2,-1))
        factor=torch.linalg.cholesky(system)
        inverse_trace=torch.cholesky_solve(identity.expand_as(system),factor).diagonal(dim1=-2,dim2=-1).sum(-1)
        mean_contraction=(j.shape[-1]-j.shape[-2]+inverse_trace)/j.shape[-1]
    return normalized,factor,mean_contraction


def apply_geometry(proposal,normalized,factor,mean_contraction):
    rhs=(normalized@proposal[...,None])
    solved=torch.cholesky_solve(rhs,factor)
    geometric=proposal-BETA*(normalized.transpose(-2,-1)@solved).squeeze(-1)
    with torch.no_grad():
        proposed_norm=torch.linalg.vector_norm(proposal,dim=-1)
        geometric_norm=torch.linalg.vector_norm(geometric,dim=-1)
        rho=torch.where(proposed_norm>1e-12,geometric_norm/proposed_norm.clamp_min(1e-12),mean_contraction)
    return geometric,rho,rho[:,None]*proposal


class PredictiveGeometryRefiner(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.proposal=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,48))
        nn.init.zeros_(self.proposal[-1].weight)
        nn.init.zeros_(self.proposal[-1].bias)
        self.register_buffer('probe_indices',torch.tensor(PROBE_INDICES,dtype=torch.int64))

    def forward(self,summary,raw_state,raw_mean,rate,decoder,full_queries,cutoff,*,details=False):
        state=raw_state.tanh();mean=raw_mean.tanh()
        u=self.proposal(summary)
        proposed=RADIUS*u/torch.sqrt(1+u.square().sum(-1,keepdim=True))
        timing=None
        if details and summary.is_cuda:
            timing=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            timing[0].record()
        with torch.no_grad():
            records=full_queries[self.probe_indices]
            tau=(records.to(state.dtype)-cutoff)/1000.
            jacobian=analytic_jacobian(decoder,state,mean,rate,tau)
        if timing:timing[1].record()
        normalized,factor,mean_contraction=metric_factor(jacobian)
        geometric,rho,isotropic=apply_geometry(proposed,normalized,factor,mean_contraction)
        if timing:timing[2].record()
        delta={'PG-RAW':proposed,'PG-ISO':isotropic,'PG-GEOM':geometric}[self.mode]
        ds,dm,dl=delta.split(16,-1)
        result=(torch.tanh(raw_state+ds),torch.tanh(raw_mean+dm),rate*torch.exp(dl))
        info=dict(proposed=proposed,geometric=geometric,isotropic=isotropic,delta=delta,rho=rho,
            raw_state=raw_state,raw_mean=raw_mean,base_rate=rate,base_state=state,base_mean=mean,
            jacobian=jacobian,normalized_jacobian=normalized,metric_factor=factor,
            mean_contraction=mean_contraction,probe_records=records)
        if timing:info['component_timing_events']=timing
        return result,info if details else None
