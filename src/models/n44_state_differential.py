"""Source-only state-matched differential history attention.

This is a controlled adaptation, not a reproduction of the complete DIFF model.
The existing attention, residual, FFN, encoder, and decoder are retained.
Only the added map algebra / prefix-state matching differs across controls.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class DifferentialCorrection(nn.Module):
    def __init__(self, original, mode, health_scale, bandwidth=.01):
        super().__init__()
        self.original = original
        self.mode, self.bandwidth = mode, bandwidth
        d = original.embed_dim
        self.reference_q = nn.Linear(d,d)
        self.reference_k = nn.Linear(d,d)
        self.correction = nn.Linear(d,d,bias=False)
        nn.init.zeros_(self.correction.weight)
        self.register_buffer('health_scale',torch.tensor(float(health_scale)))
        generator=torch.Generator().manual_seed(44044)
        self.register_buffer('state_permutation',torch.randperm(100,generator=generator))
        self.health = None
        self.capture = False
        self.last = None

    def components(self, x, key_padding_mask):
        b,k,d=x.shape; heads=self.original.num_heads; width=d//heads
        q,vk,v=F.linear(x,self.original.in_proj_weight,self.original.in_proj_bias).chunk(3,-1)
        def split(a):return a.view(b,k,heads,width).transpose(1,2)
        q,vk,v=map(split,(q,vk,v))
        rq,rk=split(self.reference_q(x)),split(self.reference_k(x))
        # Explicitly disable autocast: .float() alone does not force FP32 matmul.
        with torch.autocast(device_type=x.device.type,enabled=False):
            logits=q.float()@vk.float().transpose(-1,-2)/math.sqrt(width)
            reference=rq.float()@rk.float().transpose(-1,-2)/math.sqrt(width)
            if self.mode in ('state','wrong_state'):
                if self.health is None:raise RuntimeError('PREFIX_STATE_NOT_SET')
                state=self.health.float()*self.health_scale
                if self.mode=='wrong_state':state=state[:,self.state_permutation[:k]]
                distance=(state[:,:,None]-state[:,None,:])/self.bandwidth
                reference=reference-.5*distance.square()[:,None]
            if key_padding_mask is not None:
                invalid=key_padding_mask[:,None,None,:]
                logits=logits.masked_fill(invalid,-torch.inf)
                reference=reference.masked_fill(invalid,-torch.inf)
            a,bmap=logits.softmax(-1),reference.softmax(-1)
            if self.mode=='add':mix=.5*(a+bmap)
            elif self.mode=='unbalanced':mix=a-.5*bmap
            else:mix=a-bmap
            change=(mix@v.float()).transpose(1,2).reshape(b,k,d)
        return change,a,bmap,mix

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, **kwargs):
        output, weights=self.original(query,key,value,key_padding_mask=key_padding_mask,
                                      need_weights=need_weights,**kwargs)
        change,a,b,mix=self.components(query,key_padding_mask)
        correction=self.correction(change.to(query.dtype))
        if self.capture:
            self.last={'a':a.detach(),'reference':b.detach(),'mix':mix.detach(),
                       'correction':correction.detach(),'baseline':output.detach()}
        return output+correction,weights


class StateDifferentialModel(nn.Module):
    def __init__(self, baseline, mode, health_scale):
        super().__init__()
        self.base=baseline.base
        self.mode=mode
        for block in self.base.history_blocks:
            block.attn=DifferentialCorrection(block.attn,mode,health_scale)

    @property
    def query_positions(self):return self.base.query_positions

    def forward(self,curves,physical,mask,anchor):
        h=self.base.cycle_encoder(curves,physical)+self.base.position[:,:curves.shape[1]]
        for block in self.base.history_blocks:
            # The same already-observed SOH sequence is supplied to every cell.
            block.attn.health=physical[:,:,0]
            h,_,_=block(h,~mask.bool())
        h=self.base.history_norm(h)
        w=mask[:,:,None].to(h.dtype)
        pooled=(h*w).sum(1)/w.sum(1).clamp_min(1)
        return self.base.direct_head(pooled)+anchor.float()[:,None],{'history_pooled':pooled}
