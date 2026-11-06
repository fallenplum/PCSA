"""Exact normalized clock and capacity-matched time-constant rate control."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
TAG='pcsa_normalized_clock_flow_v1_controller'

def parameters_from_raw(raw):
    offsets=raw.new_tensor([math.log(.2/.8),math.log((1.-.05)/(4.9-1.)),math.log((.25-.05)/(2.-.25))])
    sigmoid=(raw+offsets).sigmoid()
    gamma=3.75*(sigmoid[...,0]-offsets[0].sigmoid())
    return gamma,.05+4.85*sigmoid[...,1],.05+1.95*sigmoid[...,2]

def normalized_clock(tau,raw):
    gamma,onset,width=parameters_from_raw(raw)
    gamma,onset,width=[x[...,None] for x in (gamma,onset,width)]
    p0=torch.sigmoid(-onset/width)
    argument=(tau-onset)/width
    integral=width*(F.softplus(argument)-F.softplus(-onset/width))
    denominator=1+gamma*p0
    T=tau+gamma*(integral-p0*tau)/denominator
    speed=(1+gamma*argument.sigmoid())/denominator
    return T,speed

def rate_basis(initial_rate):
    logs=initial_rate.log();left,right=logs.min(),logs.max()
    assert bool(right>left)
    x=2*(logs-left)/(right-left)-1
    return torch.stack((torch.ones_like(x),x,(3*x.square()-1)/2),-1)

def rate_multiplier(raw,basis):
    return torch.exp((math.log(4)/3)*(raw.tanh()@basis.T))

class ClockController(nn.Module):
    def __init__(self,arm,seed,initial_rate):
        super().__init__();assert arm in ('NC-RATE','NC-GLOBAL','NC-COND');self.arm=arm
        if arm=='NC-GLOBAL':self.raw=nn.Parameter(torch.zeros(3))
        else:
            with isolated_cpu_seed(_seed(seed,TAG)):
                self.net=nn.Sequential(nn.Linear(16,16),nn.GELU(),nn.Linear(16,3))
                nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('basis',rate_basis(initial_rate.detach().clone()))
        assert sum(p.numel() for p in self.parameters())==(3 if arm=='NC-GLOBAL' else 323)
    def forward(self,condition):
        return self.raw[None].expand(len(condition),-1) if self.arm=='NC-GLOBAL' else self.net(condition)
