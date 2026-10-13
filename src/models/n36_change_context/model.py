"""Fixed SADT history/head, observable change/context interventions only."""
import torch
from torch import nn
from src.models.n35_dual_axis.encoders import LocalEncoder
from .encoders import reference_change, descriptors

CELLS = ['A0','A1','A2','A3','A4','A5','A6','A7','A8','A9','A10','A11','A12','A13','A14','A15']
NAMES = ['EXACT_SADT_RAW','SOH_ONLY_MATCHED','SOH_DELTA_ONLY','SOH_CONTEXT_ONLY',
         'SOH_DELTA_CONTEXT_JOINT','JOINT_DELTA_SHUFFLED','JOINT_CONTEXT_SHUFFLED',
         'JOINT_DELTA_NULL','JOINT_CONTEXT_NULL','JOINT_DELTA_DUPLICATE',
         'JOINT_CONTEXT_DUPLICATE','SINGLE_PATH_CONCAT_MATCHED',
         'SINGLE_PATH_STAT_MLP_MATCHED','JOINT_CONTEXT_MEAN',
         'JOINT_DELTA_CYCLE_ORDER_BROKEN','JOINT_DELTA_ALIGNMENT_BROKEN']


class N36Model(nn.Module):
    def __init__(self, cell, base):
        super().__init__()
        if cell not in CELLS: raise ValueError(cell)
        self.cell = cell; self.base = base
        if cell in {'A0','A1'}: return
        self.base.cycle_encoder = nn.Identity()
        self.soh_projection = nn.Linear(3,128)
        if cell == 'A11':
            self.single = LocalEncoder('tcn', width=48, channels=6, hidden=240)
        elif cell == 'A12':
            self.stats_mlp = nn.Sequential(nn.Linear(405,128),nn.GELU(),nn.Linear(128,128))
        else:
            # All interventions instantiate exactly the same two branches.
            self.delta_encoder = LocalEncoder('tcn',width=32,hidden=96)
            self.context_encoder = LocalEncoder('tcn',width=32,hidden=96)
            self.fusion = nn.Linear(256,128)

    @property
    def query_positions(self): return self.base.query_positions

    def representations(self, curves, physical, mask, donor_delta=None, donor_context=None,
                        mean_context=None, cycle_permutation=None, donor_reference=None):
        if self.cell in {'A0','A1'}:
            if self.cell == 'A1':
                curves = curves.clone(); curves[:,:,:3] = 0
            z = self.base.cycle_encoder(curves, physical)
            return {'fused':z,'shared_soh':physical[:,:,0:1]}
        ref, delta = reference_change(curves,mask)
        context = ref.expand(-1,100,-1,-1)
        c = self.cell
        if c == 'A2' or c == 'A8': context = torch.zeros_like(context)
        if c == 'A3' or c == 'A7': delta = torch.zeros_like(delta)
        if c == 'A5':
            if donor_delta is None: raise ValueError('DONOR_REQUIRED')
            delta = donor_delta
        if c == 'A6':
            if donor_context is None: raise ValueError('DONOR_REQUIRED')
            context = donor_context.expand_as(context)
        if c == 'A9': delta = context
        if c == 'A10': context = delta
        if c == 'A13':
            if mean_context is None: raise ValueError('SOURCE_MEAN_REQUIRED')
            context = mean_context.expand_as(context)
        if c == 'A14':
            if cycle_permutation is None: raise ValueError('CYCLE_PERMUTATION_REQUIRED')
            # Shuffle valid slots only; common SOH and mask remain unchanged.
            shuffled = curves.clone()
            shuffled[:,:,:3] = curves[:,:,:3].gather(1,cycle_permutation[:,:,None,None].expand_as(curves[:,:,:3]))
            _,delta = reference_change(shuffled,mask)
        if c == 'A15':
            if donor_reference is None: raise ValueError('DONOR_REQUIRED')
            delta = (curves[:,:,:3].float()-donor_reference)*mask[:,:,None,None].float()
        shared = self.soh_projection(physical)
        if c == 'A11':
            fused,_ = self.single(torch.cat([delta,context],2),mask)
            return {'fused':fused+shared,'shared_soh':shared}
        if c == 'A12':
            d,r,_ = descriptors(curves,mask)
            z = self.stats_mlp(torch.cat([d,r],-1))[:,None].expand(-1,100,-1)
            return {'fused':z+shared,'shared_soh':shared}
        zd,_ = self.delta_encoder(delta,mask)
        zc,_ = self.context_encoder(context,mask)
        return {'z_delta':zd,'z_context':zc,'shared_soh':shared,
                'pre_fusion':torch.cat([zd,zc],-1),'fused':self.fusion(torch.cat([zd,zc],-1))+shared}

    def forward(self, curves, physical, mask, anchor, **kwargs):
        reps = self.representations(curves,physical,mask,**kwargs)
        h = reps['fused'] + self.base.position[:,:100]
        for block in self.base.history_blocks: h,_,_ = block(h,~mask.bool())
        h = self.base.history_norm(h)
        w = mask[:,:,None].to(h.dtype)
        reps['history_pooled'] = (h*w).sum(1)/w.sum(1).clamp_min(1)
        return self.base.direct_head(reps['history_pooled'])+anchor.float()[:,None],reps
