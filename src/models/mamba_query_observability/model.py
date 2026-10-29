"""Query-selective access to real V2 SSD memory; fixed rank/time basis audit.

No old module is edited. The observed encoder and rank-one affine state driver
are exactly V2. B metadata enters only the new U projection. Three contractions
per head suffice: this is at most 384 observable memory values, not all 2048.
"""
from __future__ import annotations
import torch
from torch import nn
from src.models.battery_mamba_prefix_future import model as old
from src.models.mamba_flow_v2 import model as v2

EPSILON=1e-6
QUERY_AMPLITUDE=.25
ARMS=tuple('QSR_'+mode+'_'+budget for budget in ('A','B') for mode in ('FULL','PROJECTED','BYPASS'))


def require(condition,message):
    if not bool(condition):raise ValueError(message)


def C_geometry(C):
    """No epsilon/tiny threshold in C projection, including subnormal C.

    maxabs scaling avoids forming ||C||^2 at its original scale. Exactly-zero
    C has zero direction and norm; positive norm, however small, is retained.
    """
    require(C.ndim==2 and C.shape[-1]==16 and bool(torch.isfinite(C).all()),'FINITE_C_B16_REQUIRED')
    scale=C.abs().amax(-1,keepdim=True)
    safe_scale=torch.where(scale>0,scale,torch.ones_like(scale))
    scaled=C/safe_scale
    squared=scaled.square().sum(-1,keepdim=True)
    # Avoid sqrt(0)'s undefined backward even in an unselected where branch.
    norm_scaled=torch.where(scale>0,squared,torch.ones_like(squared)).sqrt()
    direction=scaled/norm_scaled
    return direction,scale*norm_scaled


def parallel_state(state,C):
    """Strict C projection, retained for full-state mathematical verification."""
    # The scaled dot/denominator form avoids the two sqrt-normalization
    # roundings of reconstructing the same projection from a unit vector.
    scale=C.abs().amax(-1,keepdim=True)
    direction=C/torch.where(scale>0,scale,torch.ones_like(scale))
    denominator=direction.square().sum(-1,keepdim=True)
    denominator=torch.where(scale>0,denominator,torch.ones_like(denominator))
    coefficient=(state*direction[:,None,None,:]).sum(-1,keepdim=True)/denominator[:,None,None,:]
    return coefficient*direction[:,None,None,:]


def orthogonal_query_directions(raw_U,C):
    """Per-head orthogonal U with EPS only in its smooth normalization."""
    require(raw_U.shape==(len(C),2,8,16),'U_B2_H8_N16_REQUIRED')
    unit,norm=C_geometry(C)
    direction=unit[:,None,None,:]
    perp=raw_U-(raw_U*direction).sum(-1,keepdim=True)*direction
    smooth=(perp.square().sum(-1,keepdim=True)+EPSILON**2).sqrt()
    normalized=perp/smooth
    normalized=torch.where((norm>0)[:,None,None,:],normalized,torch.zeros_like(normalized))
    return normalized,norm


def query_C(context,tau,fixed_C=False):
    """Explicit B,Q,H,N construction for tests, never B,Q,H,P,N memory."""
    time=torch.as_tensor(tau,device=context['C100'].device,dtype=context['C100'].dtype)
    if time.ndim==0:time=time[None]
    require(time.ndim==1 and bool(torch.isfinite(time).all()) and bool((time>=0).all()),'FINITE_NONNEGATIVE_SHARED_TAU_REQUIRED')
    C=context['C100'][:,None,None,:].expand(-1,len(time),8,-1)
    if fixed_C:return C
    v=time/(1+time);U=context['U_perp'];norm=context['C_norm']
    delta=v[None,:,None,None]*U[:,None,0]+v.square()[None,:,None,None]*U[:,None,1]
    return C+QUERY_AMPLITUDE*norm.reshape(len(C),1,1,1)*delta


def query_state_increment(context,tau,fixed_C=False):
    """Exact three-basis implementation of S(t)Cq(t)-Sinit C0.

    PROJECTED uses the same S100*C0 tensor as FULL and exactly-zero additional
    actual-memory projections. CFIX therefore shares its entire computed
    value/gradient graph across FULL and PROJECTED, without epsilon artifacts.
    """
    reference=context['z100']
    with torch.autocast(device_type=reference.device.type,enabled=False):
        acc=torch.float64 if reference.dtype==torch.float64 else torch.float32
        time=torch.as_tensor(tau,device=reference.device,dtype=acc)
        if time.ndim==0:time=time[None]
        require(time.ndim==1 and bool(torch.isfinite(time).all()) and bool((time>=0).all()),'FINITE_NONNEGATIVE_SHARED_TAU_REQUIRED')
        rate=context['Lambda'].to(acc)
        decay=torch.exp(-time[None,:,None]*rate[:,None,:])
        weight=-torch.expm1(-time[None,:,None]*rate[:,None,:])
        initial=context['P_basis'].to(acc)+context['memory_basis'].to(acc)
        target=context['Sinf_basis'].to(acc)
        # Shared C0 memory contraction is deliberately not obtained by
        # re-contracting a floating-point reconstructed parallel-state tensor.
        base=weight[...,None]*(target[:,0]-context['P_basis'][:,0].to(acc)-context['memory_basis'][:,0].to(acc))[:,None]
        if fixed_C:return base
        v=time/(1+time)
        one=decay[...,None]*initial[:,None,1]+weight[...,None]*target[:,None,1]
        two=decay[...,None]*initial[:,None,2]+weight[...,None]*target[:,None,2]
        extra=v[None,:,None,None]*one+v.square()[None,:,None,None]*two
        return base+QUERY_AMPLITUDE*context['C_norm'].to(acc).reshape(len(reference),1,1,1)*extra


class QuerySelectiveReadout(v2.SSMContinuation):
    def __init__(self,mode,budget,seed=42,metadata_dim=2):
        require(mode in ('FULL','PROJECTED','BYPASS') and budget in ('A','B'),'REGISTERED_QSR_MODE_AND_BUDGET_REQUIRED')
        super().__init__(mode!='BYPASS',seed,metadata_dim)
        self.mode=mode;self.budget=budget
        with old.isolated_cpu_seed(old._seed(seed,'qsr_orthogonal_query_projection')):
            self.query_projection=nn.Linear(64+metadata_dim,2*8*16,bias=True)
    def make_context(self,pooled,metadata,ssm,U_metadata=None):
        # Inherited observed encoder, driver and original readout context are
        # always the no-metadata A budget. Only U can see legal B metadata.
        zero=torch.zeros_like(metadata)
        context=super().make_context(pooled,zero,ssm)
        U_metadata=zero if U_metadata is None or self.budget=='A' else U_metadata
        with torch.autocast(device_type=pooled.device.type,enabled=False):
            acc=torch.float64 if pooled.dtype==torch.float64 else torch.float32
            raw_U=self.query_projection(torch.cat((pooled.to(acc),U_metadata.to(acc)),-1)).reshape(len(pooled),2,8,16)
            U,norm=orthogonal_query_directions(raw_U,context['C100'].to(acc))
            C=context['C100'].to(acc)[:,None,:].expand(-1,8,-1)
            basis=torch.stack((C,U[:,0],U[:,1]),1)
            P_basis=torch.einsum('bhpn,bkhn->bkhp',context['P'],basis)
            target_basis=torch.einsum('bhpn,bkhn->bkhp',context['Sinf'],basis)
            actual_basis=torch.einsum('bhpn,bkhn->bkhp',context['actual_state100'],basis)
            if self.mode=='FULL':
                memory_basis=actual_basis
            elif self.mode=='PROJECTED':
                memory_basis=torch.cat((actual_basis[:,:1],torch.zeros_like(actual_basis[:,1:])),1)
            else:
                memory_basis=torch.zeros_like(actual_basis)
        # S_init documents the full-state definition for optional verification.
        # The production readout uses the equivalent three contractions above.
        memory=context['actual_state100'] if self.mode=='FULL' else parallel_state(context['actual_state100'],context['C100']) if self.mode=='PROJECTED' else torch.zeros_like(context['actual_state100'])
        return dict(context,S_init=context['P']+memory,U_raw=raw_U,U_perp=U,C_norm=norm,
            U_metadata=U_metadata,basis=basis,P_basis=P_basis,Sinf_basis=target_basis,
            actual_memory_basis=actual_basis,memory_basis=memory_basis)
    def queries_from_context(self,context,anchor,query_cycles,fixed_C=False):
        pooled=context['z100']
        query=torch.as_tensor(query_cycles,device=pooled.device,dtype=torch.float32)
        require(query.ndim==1 and len(query)>0 and bool(torch.isfinite(query).all()) and bool((query>=100).all()),'KNOWN_QUERIES_AT_OR_AFTER_RECORD100_REQUIRED')
        tau=(query-100.)/old.TIME_SCALE
        observed=query_state_increment(context,tau,fixed_C=fixed_C)
        with torch.autocast(device_type=pooled.device.type,enabled=False):
            acc=torch.float64 if pooled.dtype==torch.float64 else torch.float32
            dz=self.base.history[-1].mixer.out_proj(observed.flatten(-2).to(acc))
        state=pooled[:,None,:].to(dz.dtype)+dz
        rc=context['readout_context'];M=context['metadata']
        common=torch.cat((rc['rate'],rc['drift'],M),-1)
        time=torch.stack((tau,torch.log1p(tau)),-1).to(state.dtype)
        features=torch.cat((state,common[:,None,:].expand(-1,len(query),-1),time[None].expand(len(pooled),-1,-1)),-1)
        zero=torch.cat((pooled,common,pooled.new_zeros(len(pooled),2)),-1)
        acc=torch.float64 if pooled.dtype==torch.float64 else torch.float32
        residual=self.base.query_head.readout(features).squeeze(-1).to(acc)-self.base.query_head.readout(zero).squeeze(-1).to(acc)[:,None]
        residual=torch.where((query==100.)[None,:],torch.zeros_like(residual),residual)
        return anchor.to(acc)[:,None]+residual
    def forward(self,RAW,S,soh_mask,point_mask,M,anchor,query_cycles=None,return_context=False,fixed_C=False):
        require(M.shape==(len(RAW),self.metadata_dim) and bool(torch.isfinite(M).all()),'FINITE_REGISTERED_METADATA_INPUT_REQUIRED')
        require(anchor.shape==(len(RAW),) and bool(torch.isfinite(anchor).all()),'FINITE_OWN_ANCHOR_REQUIRED')
        pooled,history,metadata,ssm=self.encode_prefix_state(RAW,S,soh_mask,point_mask,torch.zeros_like(M))
        context=self.make_context(pooled,metadata,ssm,U_metadata=M)
        q=self.queries_from_context(context,anchor,self.query_cycles if query_cycles is None else query_cycles,fixed_C=fixed_C)
        if return_context:return q,dict(context,history=history,observed_ssm=ssm)
        return q


def model_spec(arm,metadata_dim):
    return {'arm':arm,'mode':arm.split('_')[1],'budget':arm.rsplit('_',1)[-1],'metadata_slots':metadata_dim,
        'base':'unchanged_V2_state_exposing_HierMamba_rank1_driver_A_budget',
        'B_metadata_only_enters_U_projection':True,'U_projection_dimensions':[64+metadata_dim,256],
        'U_smooth_norm_epsilon':EPSILON,'U_smooth_norm_definition':'sqrt(sum(perp^2)+eps^2)',
        'C_projection_epsilon':None,'C_zero_branch':'exact_C_norm_zero_only; direction_and_U_and_parallel_state_zero',
        'query_amplitude':QUERY_AMPLITUDE,'query_basis':'v=tau/(1+tau),v^2','time_scale':old.TIME_SCALE,
        'query_state_dimension_upper_bound':3*8*16,'full_memory_dimension':8*16*16,
        'memory_readout':'three_basis_exact_contractions_no_B_Q_H_P_N_tensor',
        'FULL_PROJECTED_CFIX_identical_computed_value_and_gradient_graph':True,
        'CFIX':'frozen_intervention_only; U_branch_inactive_capacity_changes',
        'tiny_C_report_threshold_only':1e-6,'threshold_does_not_change_model_branch':True,
        'dense_SSD_complexity':'O(L^2)','physical_state_or_final_SOH_stability_claim':False,
        'missing_slot_recurrence_skipping_introduced':False}


def build(arm,seed,device='cpu',metadata_dim=2):
    require(arm in ARMS,'UNREGISTERED_QSR_ARM')
    _,mode,budget=arm.split('_')
    model=QuerySelectiveReadout(mode,budget,seed,metadata_dim).to(device);model.arm=arm
    base=model.base;encoder=nn.ModuleList([base.frontend,base.local,base.history,base.history_norm])
    hashes={'initial_state_sha256':old._state_hash(model),'shared_initial_sha256':old._state_hash(encoder),
        'encoder_initial_sha256':old._state_hash(encoder),'head_initial_sha256':old._state_hash(base.query_head),
        'state_driver_initial_sha256':old._state_hash(model.state_driver),'query_projection_initial_sha256':old._state_hash(model.query_projection),
        'registered_parameters':sum(p.numel() for p in model.parameters()),'input_RAW_shape':[100,2,3,150],
        'seed':int(seed),'model_spec':model_spec(arm,metadata_dim)}
    return model,hashes
