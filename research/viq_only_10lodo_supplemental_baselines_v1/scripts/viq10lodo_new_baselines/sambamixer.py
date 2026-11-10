"""SambaMixer-inspired VIQ adaptation with the repository's audited pure-PyTorch SSD backend.

The public SambaMixer source is pinned in TASK_SPEC. Its optional mamba_ssm
dependency is unavailable in this environment, so the token mixer uses the
audited DenseMamba2 implementation. This is a task adaptation, not a native
SambaMixer reproduction.
"""
import torch
from torch import nn
from src.models.battery_mamba_prefix_future.model import DenseMamba2

class SambaMixerBlock(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.token_norm=nn.LayerNorm(width)
        self.token_mixer=DenseMamba2(d_model=width,d_state=16,d_conv=4,expand=2,headdim=16)
        self.channel_norm=nn.LayerNorm(width)
        self.channel=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
        self.drop=nn.Dropout(0.1)
    def forward(self,x):
        x=x+self.drop(self.token_mixer(self.token_norm(x)))
        x=x+self.drop(self.channel(self.channel_norm(x)))
        return x

class SambaMixerVIQ(nn.Module):
    native_output=True
    def __init__(self):
        super().__init__()
        self.width=64
        self.input_projection=nn.Sequential(nn.Linear(1200,64),nn.GELU(),nn.LayerNorm(64))
        self.position=nn.Parameter(torch.zeros(1,100,64))
        nn.init.normal_(self.position,std=0.02)
        self.blocks=nn.ModuleList([SambaMixerBlock(64) for _ in range(3)])
        self.norm=nn.LayerNorm(64)
        self.state=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.LayerNorm(64))
        self.anchor=nn.Linear(64,1)
        self.readout=nn.Sequential(nn.Linear(64+2,128),nn.GELU(),nn.Linear(128,128))
        self.config={"source":"SambaMixer@c4859fb8e2d079b31efe9a60e73d009ebafa071",
                     "backend":"DenseMamba2_pure_PyTorch_SSD",
                     "layers":3,"width":64,"input":"VIQ+point_mask_1200",
                     "output":"native_anchor_plus_128_query"}
    def _features(self,raw,mask,cutoff):
        b=raw.shape[0]
        raw=torch.where(mask[...,None],raw,torch.zeros_like(raw))
        value=torch.cat((raw.reshape(b,100,-1),mask.reshape(b,100,-1).to(raw.dtype)),dim=-1)
        value=self.input_projection(value)+self.position
        valid=(mask.reshape(b,100,-1).any(-1))
        value=torch.where(valid[...,None],value,torch.zeros_like(value))
        value=value[:,:cutoff]
        for block in self.blocks: value=block(value)
        valid=valid[:,:cutoff]
        denom=valid.sum(1,keepdim=True).clamp_min(1)
        mean=(value*valid[...,None]).sum(1)/denom
        idx=torch.where(valid,torch.arange(cutoff,device=value.device)[None],-1).max(-1).values.clamp_min(0)
        last=value[torch.arange(b,device=value.device),idx]
        return self.state(torch.cat((mean,last),-1))
    def forward(self,raw,point_mask,query_records=None,cutoff=100,**kwargs):
        state=self._features(raw,point_mask,cutoff)
        anchor=self.anchor(state).squeeze(-1)
        q=torch.as_tensor(query_records if query_records is not None else torch.arange(101,5001,round((5000-101)/127),device=raw.device),device=raw.device)
        tau=(q.to(raw.dtype)-float(cutoff))/1000.
        query_features=torch.cat((state[:,None,:].expand(-1,len(q),-1),tau[None,:,None].expand(len(state),-1,-1),torch.log1p(tau.clamp_min(0))[None,:,None].expand(len(state),-1,-1)),-1)
        queries=anchor[:,None]+self.readout(query_features).mean(-1)
        queries=torch.where(q[None,:]==cutoff,anchor[:,None],queries)
        return {"queries":queries,"anchor":anchor}
    def training_auxiliary(self,output,supervision):
        return {}

