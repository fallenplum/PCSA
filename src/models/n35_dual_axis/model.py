"""Fixed SADT history/head with preregistered input/encoder interventions."""
import torch
from torch import nn
from .encoders import LocalEncoder,CyclePatchEncoder

B_CELLS=['B0_EXACT_SADT','B1_SOH_ONLY_SAME_BACKBONE','B2_SHARED_FIXED_CYCLE_SHUFFLE','B3_PER_BATTERY_CYCLE_SHUFFLE','B4_CYCLEPATCH_GLOBAL']
L_CELLS=['L0_PATCH_STATIC','L1_PATCH_K1','L2_PATCH_TEMP_CONV5','L3_PATCH_DILATED_TCN','L4_PATCH_TEMP_MLP','L5_PATCH_TEMP_ATTN','L6_TCN_SHUFFLED_CYCLES','L7_TCN_BROKEN_PATCH_ALIGNMENT','L8_TCN_NO_PATCH_ID','L9_TCN_EARLY_PATCH_MEAN']
F_CELLS=['F0_GLOBAL_NULL_BRANCH','F1_DUAL_TCN_LATE','F2_DUAL_TCN_GATED','F3_GLOBAL_CAPACITY_MATCHED','F4_DUAL_TEMP_MLP','F5_DUAL_ABS_PLUS_DELTA','F6_DUAL_MULTISCALE','F7_CYCLEPATCH_PLUS_LOCAL_TCN','F8_DUAL_CROSS_ATTENTION','F9_DUAL_WRONG_BATTERY_RAW','F10_DUAL_LOCAL_NULL_CONTROL']
EXTRA=['F5C_ABS_DUPLICATE','F5N_DELTA_NULL','F6C_SINGLE_SCALE_DUPLICATE','F11_DUAL_SOH_ONLY','F12_DUAL_CYCLE_SHUFFLE','L3C_LOCAL_CAPACITY_MATCHED']

class N35Model(nn.Module):
    def __init__(self,cell,base):
        super().__init__(); self.cell=cell; self.base=base
        if cell not in B_CELLS+L_CELLS+F_CELLS+EXTRA: raise ValueError(cell)
        if cell in {'B4_CYCLEPATCH_GLOBAL','F7_CYCLEPATCH_PLUS_LOCAL_TCN'}: self.base.cycle_encoder=CyclePatchEncoder()
        if cell.startswith('L'): self.base.cycle_encoder=nn.Identity()
        if cell.startswith('L') or (cell.startswith('F') and cell!='F3_GLOBAL_CAPACITY_MATCHED'):
            kind='mlp' if cell in {'L4_PATCH_TEMP_MLP','F4_DUAL_TEMP_MLP'} else 'attn' if cell=='L5_PATCH_TEMP_ATTN' else 'static' if cell=='L0_PATCH_STATIC' else 'k1' if cell=='L1_PATCH_K1' else 'conv5' if cell=='L2_PATCH_TEMP_CONV5' else 'tcn'
            if cell in {'F6_DUAL_MULTISCALE','F6C_SINGLE_SCALE_DUPLICATE'}:
                sizes=[10,20,60] if cell=='F6_DUAL_MULTISCALE' else [20,20,20]
                self.multiscale=nn.ModuleList([LocalEncoder(kind,p,32,3,96) for p in sizes])
            else:
                self.local=LocalEncoder(kind,channels=6 if cell in {'F5_DUAL_ABS_PLUS_DELTA','F5C_ABS_DUPLICATE','F5N_DELTA_NULL'} else 3)
            if cell.startswith('L'): self.physical=nn.Linear(3,128)
        if cell in {'F3_GLOBAL_CAPACITY_MATCHED','L3C_LOCAL_CAPACITY_MATCHED'}: self.generic=nn.Sequential(nn.Linear(128,315),nn.GELU(),nn.Linear(315,128))
        if cell=='F2_DUAL_TCN_GATED': self.gate=nn.Sequential(nn.Linear(256,32),nn.GELU(),nn.Linear(32,128),nn.Sigmoid())
        if cell=='F8_DUAL_CROSS_ATTENTION': self.cross=nn.MultiheadAttention(128,4,dropout=0.,batch_first=True)

    @property
    def query_positions(self): return self.base.query_positions

    def representations(self,curves,physical,mask,cycle_permutation=None,patch_permutation=None,local_curves=None):
        cell=self.cell
        if cell in {'B1_SOH_ONLY_SAME_BACKBONE','F11_DUAL_SOH_ONLY'}:
            curves=curves.clone(); curves[:,:,:3]=0
        if cell in {'B2_SHARED_FIXED_CYCLE_SHUFFLE','B3_PER_BATTERY_CYCLE_SHUFFLE'}:
            curves=curves.clone()
            if cell=='B2_SHARED_FIXED_CYCLE_SHUFFLE':
                ix=torch.randperm(100,generator=torch.Generator().manual_seed(2024)).to(curves.device)
                curves[:,:,:3]=curves[:,ix,:3]
            else:
                if cycle_permutation is None: raise ValueError('battery-specific permutation required')
                curves[:,:,:3]=curves[:,:,:3].gather(1,cycle_permutation[:,:,None,None].expand_as(curves[:,:,:3]))
        if not cell.startswith('L'): global_tokens=self.base.cycle_encoder(curves,physical)
        else: global_tokens=None
        local_tokens=patch=None
        if hasattr(self,'local') or hasattr(self,'multiscale'):
            raw=curves[:,:,:3] if local_curves is None else local_curves[:,:,:3]
            if cell=='F9_DUAL_WRONG_BATTERY_RAW' and local_curves is None: raise ValueError('within-split donor required')
            if cell=='F0_GLOBAL_NULL_BRANCH': raw=torch.zeros_like(raw)
            if cell=='F10_DUAL_LOCAL_NULL_CONTROL':
                gen=torch.Generator().manual_seed(9345)
                raw=torch.randn((1,100,3,300),generator=gen).to(raw).expand_as(raw)
            if cell in {'L6_TCN_SHUFFLED_CYCLES','F12_DUAL_CYCLE_SHUFFLE'}:
                if cycle_permutation is None: raise ValueError('cycle permutation required')
                raw=raw.gather(1,cycle_permutation[:,:,None,None].expand_as(raw))
            if cell in {'F5_DUAL_ABS_PLUS_DELTA','F5C_ABS_DUPLICATE','F5N_DELTA_NULL'}:
                weights=mask[:,:5,None,None].to(raw.dtype)
                ref=(raw[:,:5]*weights).sum(1,keepdim=True)/weights.sum(1,keepdim=True).clamp_min(1)
                other=raw-ref if cell=='F5_DUAL_ABS_PLUS_DELTA' else raw if cell=='F5C_ABS_DUPLICATE' else torch.zeros_like(raw)
                raw=torch.cat([raw,other],2)
            if hasattr(self,'multiscale'):
                vals=[m(raw,mask) for m in self.multiscale]
                local_tokens=sum(v[0] for v in vals)/len(vals); patch=torch.cat([v[1] for v in vals],1)
            else:
                local_tokens,patch=self.local(raw,mask,no_id=cell=='L8_TCN_NO_PATCH_ID',early_mean=cell=='L9_TCN_EARLY_PATCH_MEAN',permutation=patch_permutation if cell=='L7_TCN_BROKEN_PATCH_ALIGNMENT' else None)
        if cell.startswith('L'):
            fused=local_tokens+self.physical(physical)
            if hasattr(self,'generic'):fused=fused+self.generic(fused)
        elif hasattr(self,'generic'): fused=global_tokens+self.generic(global_tokens)
        elif hasattr(self,'cross'):
            v,_=self.cross(global_tokens,patch,patch,need_weights=False); fused=global_tokens+v
        elif hasattr(self,'gate'): fused=global_tokens+self.gate(torch.cat([global_tokens,local_tokens],-1))*local_tokens
        elif local_tokens is not None: fused=global_tokens+local_tokens
        else: fused=global_tokens
        return {'global_cycle':global_tokens,'local_patch':patch,'fused':fused}

    def forward(self,curves,physical,mask,anchor,cycle_permutation=None,patch_permutation=None,local_curves=None):
        reps=self.representations(curves,physical,mask,cycle_permutation,patch_permutation,local_curves)
        h=reps['fused']+self.base.position[:,:curves.shape[1]]
        for block in self.base.history_blocks: h,_,_=block(h,~mask.bool())
        h=self.base.history_norm(h); w=mask[:,:,None].to(h.dtype); p=(h*w).sum(1)/w.sum(1).clamp_min(1)
        return self.base.direct_head(p)+anchor.float()[:,None],{'nfe':0}
