"""Full BatteryMFormer interventions; no replacement of its forecasting decoder."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class StatisticalPatchInterface(nn.Module):
    def __init__(self,base,mode):
        super().__init__();self.base=base;self.mode=mode;d=base.d_model
        self.restore=nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,d))
        nn.init.zeros_(self.restore[-1].weight);nn.init.zeros_(self.restore[-1].bias)
        gen=torch.Generator().manual_seed(440116)
        q,_=torch.linalg.qr(torch.randn(d,2,generator=gen))
        self.register_buffer('generic_projection',q)
        self.register_buffer('permutation',torch.randperm(100,generator=gen))

    def forward(self,x,mask):
        b,k,c,l=x.shape;p=self.base.num_patches;d=self.base.d_model
        z=self.base.patch_embedding(x.reshape(b*k,c,l)).view(b,k,d,p).permute(0,3,1,2)
        norm=self.base.patch_norm(z)
        with torch.autocast(device_type=x.device.type,enabled=False):
            mu=z.float().mean(-1,keepdim=True)
            sd=(z.float().var(-1,unbiased=False,keepdim=True)+self.base.patch_norm.eps).sqrt()
            stat=torch.cat([mu,sd.log()],-1)
        if self.mode=='generic':stat=norm@self.generic_projection.to(norm.dtype)
        elif self.mode=='shuffle':stat=stat[:,:,self.permutation[:k]]
        norm=norm+self.restore(stat.to(norm.dtype))
        norm=norm*mask[:,None,:,None]
        return self.base.temporal_encoder(norm.permute(0,1,3,2).reshape(b*p,d,k)).reshape(b,p,d)


class BMFIntervention(nn.Module):
    def __init__(self,native,cell):
        super().__init__();self.native=native;self.cell=cell
        self.no_soc=cell in ('M1','M3','M5')
        self.no_temporal_raw=cell in ('M2','M3')
        self.no_memory=cell in ('M4','M5')
        self.alignment=cell not in ('M4','M5','M6','M7')
        self.recovery=cell!='M7'
        if cell in ('C0','C1','C2'):
            state=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
            torch.manual_seed(440116)
            self.native.soc_patch_encoder=StatisticalPatchInterface(native.soc_patch_encoder,
                {'C0':'statistics','C1':'generic','C2':'shuffle'}[cell])
            torch.set_rng_state(state);torch.cuda.set_rng_state_all(cuda)
        self.last={}

    def forward(self,curves,physical,mask,anchor,target=None,target_mask=None):
        n=self.native;b=curves.shape[0]
        cond=n.aging_condition_embed(torch.zeros(b,1,n.d_llm,device=curves.device))
        soc=n.soc_patch_encoder(curves,mask) if not self.no_soc else curves.new_empty(b,0,n.d_model)
        x=n.intra_embed(n.intra_flatten(curves))
        for layer in n.intra_MLP:x=layer(x)
        if self.no_temporal_raw:x=torch.zeros_like(x)
        x=x+n.feature_embed(physical)
        source=torch.cat([x,soc],1);source=n.source_norm(source+n.pe(source));n.last_source_tokens=source
        cross=n._get_cross_attention_mask(torch.cat([mask,torch.ones_like(soc[:,:,0])],-1),n.num_query)
        query=n.learnable_queries[None].expand(b,-1,-1)+n.aging_condition_query_linear(cond)
        h=n.decoder(query,source,condition_embed=cond,cross_mask=cross)
        q=n._unit_norm_keep_dir(n.query_generator(h));memory=n._unit_norm_keep_dir(n.M_val)
        weights=n.compute_sparse_attention(q,memory,k=n.top_k);retrieved=weights@memory
        direct=n.output_projection(h.reshape(b,-1))
        gate=n.gating_network(torch.cat([direct,retrieved],-1))
        hidden=direct if self.no_memory else direct+gate*retrieved
        output=n.output_extrapolation(hidden).float()+anchor.float()[:,None]
        aux={'recovery':output.new_zeros(()),'alignment':output.new_zeros(())}
        if self.training and (self.recovery or self.alignment):
            assert target is not None and target_mask is not None
            te=n._unit_norm_keep_dir(n.trajectory_encoder(target))
            if self.alignment:
                aux['alignment']=(1-(F.normalize(retrieved.float(),dim=-1,eps=1e-8)*F.normalize(te.float(),dim=-1,eps=1e-8)).sum(-1)).mean()
            if self.recovery:aux['recovery']=n.masked_mse_loss(n.trajectory_decoder(te),target,target_mask)
        self.last={'gate_mean':float(gate.detach().float().mean()),
            'memory_entropy':float(-(weights.detach().float()*weights.detach().float().clamp_min(1e-12).log()).sum(-1).mean()),
            'soc_token_count':soc.shape[1],'source_token_count':source.shape[1]}
        return output,aux


class SADTDense(nn.Module):
    def __init__(self,baseline,interpolate):super().__init__();self.base=baseline;self.interpolate=interpolate
    def forward(self,curves,physical,mask,anchor,**kwargs):
        q,_=self.base(curves,physical,mask,anchor)
        return self.interpolate(q.float(),self.base.query_positions.float(),5000),{}


class SOHOnlyMLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(100,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,128))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('positions',torch.linspace(100,4999,128))
    def forward(self,curves,physical,mask,anchor,**kwargs):
        q=self.net(physical[:,:,0]*mask)+anchor[:,None]
        # Equivalent linear interpolation at fixed physical-cycle coordinates.
        x=torch.arange(5000,device=q.device);right=torch.searchsorted(self.positions,x).clamp(1,127);left=right-1
        w=((x-self.positions[left])/(self.positions[right]-self.positions[left])).clamp(0,1)
        return q[:,left]*(1-w)+q[:,right]*w,{}
