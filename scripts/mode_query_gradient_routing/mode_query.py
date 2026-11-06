"""Exactly 5136 active parameters; only the query's rate dependence differs."""
import math
import torch
from torch import nn
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

TAG='pcsa_mode_query_flow_v1_reader'
class ModeReader(nn.Module):
    def __init__(self,arm,seed,lambda_init):
        super().__init__()
        assert arm in ('MQ-STATIC','MQ-FLOW','MQ-SG')
        self.arm=arm
        with isolated_cpu_seed(_seed(seed,TAG)):
            self.key=nn.Linear(64,32,bias=False)
            self.value=nn.Linear(64,32,bias=False)
            self.query=nn.Parameter(torch.empty(16,32))
            self.readout=nn.Parameter(torch.empty(16,32))
            self.bias=nn.Parameter(torch.zeros(16))
            nn.init.xavier_uniform_(self.key.weight);nn.init.xavier_uniform_(self.value.weight)
            nn.init.normal_(self.query);nn.init.normal_(self.readout,std=1/math.sqrt(32))
        self.register_buffer('lambda_init',lambda_init.detach().clone())
        self.register_buffer('omega',2.**(-torch.arange(16,dtype=torch.float32)/4))
        assert sum(p.numel() for p in self.parameters())==5136

    def phi(self,log_rate):
        angle=log_rate[...,None]*self.omega
        return torch.cat((angle.sin(),angle.cos()),-1)

    def forward(self,H,valid,rate):
        if H.shape[-1]!=64 or valid.dtype!=torch.bool or valid.shape!=H.shape[:2] or rate.shape!=(len(H),16):
            raise ValueError('READER_GEOMETRY')
        if not bool(torch.isfinite(H[valid]).all()) or not bool(torch.isfinite(rate).all() and (rate>0).all()):
            raise ValueError('NONFINITE_VISIBLE_HISTORY_OR_RATE')
        clean=torch.where(valid[...,None],H,0.)
        key,value=self.key(clean),self.value(clean)
        delta=self.phi(rate.log())-self.phi(self.lambda_init.log())[None] if self.arm in ('MQ-FLOW','MQ-SG') else torch.zeros_like(rate[...,None].expand(-1,-1,32))
        query=self.query[None]+delta
        logits=torch.einsum('bjd,btd->bjt',query,key)/math.sqrt(32)
        empty=~valid.any(-1)
        safe=valid.clone();safe[:,0]|=empty
        attention=logits.masked_fill(~safe[:,None],float('-inf')).softmax(-1)
        attention=torch.where(valid[:,None],attention,0.)
        memory=torch.einsum('bjt,btd->bjd',attention,value)
        state=(memory*self.readout[None]).sum(-1)+self.bias
        state=torch.where(empty[:,None],0.,state.tanh())
        return state,dict(attention=attention,query=query,rate_query_delta=delta,memory=memory)
