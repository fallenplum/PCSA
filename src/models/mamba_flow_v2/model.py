"""A fixed-rank audit of the explicit final observed Mamba2 memory path.

Legacy frontend, mask, observed dense SSD outputs and pooled readout parameters
are retained. Only the last cross-cycle block exposes its actual recurrent
state. Future readout has at most H exponential modes and observes only the
C100-projected H*P memory, not all 2048 entries independently. This is a learned
spectrally linked predictor, not an identified physical degradation process.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.models.battery_mamba_prefix_future import model as old

H=8
P=16
N=16
RANK=1
DRIVER_HIDDEN=32
CALIBRATION_INITIAL_BIAS=-2.
ARMS=('HierGRU_Direct_B','HierGRU_Flow_B','Mamba_SSMCarry_A','Mamba_SSMBypass_A')


def _require(condition,message):
    if not bool(condition):raise ValueError(message)


def _state_inputs(x,dt,A,B):
    _require(x.ndim==4 and dt.shape==x.shape[:3] and A.shape==(x.shape[2],)
        and B.ndim==3 and B.shape[:2]==x.shape[:2],'ACTUAL_SSD_STATE_INPUT_GEOMETRY_REQUIRED')
    acc=torch.float64 if x.dtype==torch.float64 else torch.float32
    return tuple(v.to(acc) for v in (x,dt,A,B))


def final_ssd_state(x,dt,A,B):
    """Exact zero-initial-state causal expansion at the last observed token.

    Uses the same x/delta/A/B tensors that generated the observed output. No
    missing-slot reset or delta masking is introduced here.
    """
    with torch.autocast(device_type=x.device.type,enabled=False):
        x,dt,A,B=_state_inputs(x,dt,A,B)
        cumulative=(dt*A).permute(0,2,1).cumsum(-1)
        decay=torch.exp(cumulative[:,:,-1:]-cumulative).permute(0,2,1)
        return torch.einsum('blh,blhp,bln->bhpn',decay*dt,x,B)


def all_ssd_states(x,dt,A,B):
    """Full observed-state sequence for finite synthetic verification only."""
    with torch.autocast(device_type=x.device.type,enabled=False):
        x,dt,A,B=_state_inputs(x,dt,A,B)
        cumulative=(dt*A).permute(0,2,1).cumsum(-1)
        log_decay=cumulative[:,:,:,None]-cumulative[:,:,None,:]
        causal=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool,device=x.device).tril()
        decay=torch.exp(log_decay.masked_fill(~causal,-torch.inf))
        return torch.einsum('bhij,bjhp,bjn->bihpn',decay,x*dt[...,None],B)


def serial_ssd_states_reference(x,dt,A,B):
    state=x.new_zeros(x.shape[0],x.shape[2],x.shape[3],B.shape[-1]);states=[]
    for i in range(x.shape[1]):
        state=torch.exp(dt[:,i]*A)[...,None,None]*state+dt[:,i,:,None,None]*x[:,i,:,:,None]*B[:,i,None,None,:]
        states.append(state)
    return torch.stack(states,1)


class StateExposingMamba2(old.DenseMamba2):
    """No new weights: the inherited observed-token forward remains unchanged."""
    def forward(self,u,return_state=False):
        if not return_state:return super().forward(u)
        _require(u.ndim==3 and u.shape[-1]==self.d_model,'MAMBA_B_L_D_REQUIRED')
        # These are exactly the legacy forward operations, in the same order.
        z,xbc,dt=torch.split(self.in_proj(u),[self.d_inner,self.d_inner+2*self.d_state,self.nheads],-1)
        xbc=F.silu(self.conv1d(xbc.transpose(1,2))[:,:,:u.shape[1]].transpose(1,2))
        x,B,C=torch.split(xbc,[self.d_inner,self.d_state,self.d_state],-1)
        acc=torch.float64 if x.dtype==torch.float64 else torch.float32
        delta=F.softplus(dt.to(acc)+self.dt_bias.to(acc))
        A=-self.A_log.to(acc).exp()
        xx=x.reshape(*x.shape[:2],self.nheads,self.headdim)
        observed=old.dense_ssd(xx,delta,A,B,C,self.D)
        y=observed.reshape(*x.shape[:2],self.d_inner).to(x.dtype)
        output=self.out_proj(self.norm(y,z))
        # Exposing the actual state is an additional branch, not a replacement
        # for the dense token-output graph or a new forward approximation.
        state=final_ssd_state(xx,delta,A,B)
        context={'state100':state,'C100':C[:,-1].to(acc),'A_log':self.A_log,
            'x':xx,'delta':delta,'A':A,'B':B,'C':C,'z_gate':z,
            'pre_gate_observed_output':observed}
        return output,context


class StateExposingResidualMixer(old.ResidualMixer):
    def forward(self,x,return_state=False):
        if not return_state:return super().forward(x)
        _require(self.kind=='Mamba','ONLY_LAST_MAMBA_BLOCK_EXPOSES_SSD_STATE')
        value,context=self.mixer(self.norm(x),return_state=True)
        return x+self.dropout(value),context


class LowRankStateDriver(nn.Module):
    """19240 parameters: positive calibration + two rank-one state factors."""
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(64,DRIVER_HIDDEN),nn.GELU())
        self.output=nn.Linear(DRIVER_HIDDEN,H+2*H*(P+N))
        with torch.no_grad():self.output.bias[:H].fill_(CALIBRATION_INITIAL_BIAS)
    def forward(self,z100,A_log):
        with torch.autocast(device_type=z100.device.type,enabled=False):
            acc=torch.float64 if z100.dtype==torch.float64 else torch.float32
            raw=self.output(self.body(z100.to(acc)))
            calibration=F.softplus(raw[:,:H])
            spectrum=A_log.to(acc).exp()
            Lambda=calibration*spectrum[None,:]
            _require(bool(torch.isfinite(Lambda).all()) and bool((Lambda>0).all()),'FINITE_STRICTLY_POSITIVE_CALIBRATED_SPECTRUM_REQUIRED')
            factors=raw[:,H:].reshape(len(z100),2,H,P+N)
            left=factors[...,:P];right=factors[...,P:]
            states=left[...,None]*right[...,None,:]/math.sqrt(N)
            return {'Lambda':Lambda,'calibration':calibration,'spectrum':spectrum,
                'P':states[:,0],'Sinf':states[:,1],'left_factors':left,'right_factors':right}


def evolve_state(state,context,tau):
    """Fixed per-battery affine state flow; context is not re-inferred."""
    with torch.autocast(device_type=state.device.type,enabled=False):
        acc=torch.float64 if state.dtype==torch.float64 else torch.float32
        state=state.to(acc);target=context['Sinf'].to(acc);rate=context['Lambda'].to(acc)
        time=torch.as_tensor(tau,device=state.device,dtype=acc)
        if time.ndim==0:time=time[None]
        _require(time.ndim==1 and bool(torch.isfinite(time).all()) and bool((time>=0).all()),'FINITE_NONNEGATIVE_SHARED_TAU_REQUIRED')
        weight=-torch.expm1(-time[None,:,None]*rate[:,None,:])
        return state[:,None]+weight[...,None,None]*(target-state)[:,None]


def contracted_state_increment(state,context,C100,tau):
    """Exact H*P observable contraction; future mode count is at most H."""
    with torch.autocast(device_type=state.device.type,enabled=False):
        acc=torch.float64 if state.dtype==torch.float64 else torch.float32
        state=state.to(acc);target=context['Sinf'].to(acc);rate=context['Lambda'].to(acc);C100=C100.to(acc)
        time=torch.as_tensor(tau,device=state.device,dtype=acc)
        if time.ndim==0:time=time[None]
        _require(time.ndim==1 and bool(torch.isfinite(time).all()) and bool((time>=0).all()),'FINITE_NONNEGATIVE_SHARED_TAU_REQUIRED')
        projected=((target-state)*C100[:,None,None,:]).sum(-1)
        weight=-torch.expm1(-time[None,:,None]*rate[:,None,:])
        return weight[...,None]*projected[:,None]


class SSMContinuation(nn.Module):
    def __init__(self,carry,seed=42,metadata_dim=2):
        super().__init__();self.carry=bool(carry);self.metadata_dim=int(metadata_dim)
        # Direct and the old pooled Flow have identical registered weights and
        # initialization. Only the old readout modules are reused here.
        self.base=old.BatteryPrefixFuture('HierMamba','Direct',seed,metadata_enabled=False,metadata_dim=metadata_dim)
        self.base.history[-1].__class__=StateExposingResidualMixer
        self.base.history[-1].mixer.__class__=StateExposingMamba2
        with old.isolated_cpu_seed(old._seed(seed,'v2_rank1_state_driver')):self.state_driver=LowRankStateDriver()
    @property
    def query_cycles(self):return self.base.query_cycles
    def encode_prefix_state(self,RAW,S,soh_mask,point_mask,M):
        M=torch.zeros_like(M)
        tokens,valid=self.base.frontend.tokenize(RAW,S,soh_mask,point_mask,M)
        shape=tokens.shape;flat=tokens.reshape(-1,15,64);mask=valid.reshape(-1,15)
        flat=self.base.local(flat);flat=torch.where(mask[...,None],flat,0.);tokens=flat.reshape(shape)
        x,cycle_mask=self.base.frontend.fuse(tokens,valid,S,soh_mask,point_mask,M)
        for block in self.base.history[:-1]:x=torch.where(cycle_mask[...,None],block(x),0.)
        x,ssm=self.base.history[-1](x,return_state=True)
        # Preserve the prior missing-slot semantics exactly: masking happens
        # after the residual block, not by silently skipping recurrent updates.
        x=torch.where(cycle_mask[...,None],x,0.)
        history=torch.where(cycle_mask[...,None],self.base.history_norm(x),0.)
        weights=cycle_mask.to(history.dtype)[...,None]
        pooled=(history*weights).sum(1)/weights.sum(1).clamp_min(1)
        return pooled,history,M,ssm
    def make_context(self,pooled,metadata,ssm):
        driver=self.state_driver(pooled,ssm['A_log'])
        init=driver['P']+ssm['state100'] if self.carry else driver['P']
        readout=self.base.query_head.make_context(pooled,metadata)
        return {**driver,'S_init':init,'actual_state100':ssm['state100'],
            'C100':ssm['C100'],'z100':pooled,'metadata':metadata,'readout_context':readout}
    def queries_from_context(self,context,anchor,query_cycles):
        pooled=context['z100']
        query=torch.as_tensor(query_cycles,device=pooled.device,dtype=torch.float32)
        _require(query.ndim==1 and len(query)>0 and bool(torch.isfinite(query).all()) and bool((query>=100).all()),'KNOWN_QUERIES_AT_OR_AFTER_RECORD100_REQUIRED')
        tau=(query-100.)/old.TIME_SCALE
        observed=contracted_state_increment(context['S_init'],context,context['C100'],tau)
        with torch.autocast(device_type=pooled.device.type,enabled=False):
            acc=torch.float64 if pooled.dtype==torch.float64 else torch.float32
            # Linear tied projection only. No future D*x/z/RMSNorm is invented;
            # an RMSNorm on the increment could remove its common time scale.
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
    def forward(self,RAW,S,soh_mask,point_mask,M,anchor,query_cycles=None,return_context=False):
        _require(anchor.shape==(len(RAW),) and bool(torch.isfinite(anchor).all()),'FINITE_OWN_ANCHOR_REQUIRED')
        pooled,history,metadata,ssm=self.encode_prefix_state(RAW,S,soh_mask,point_mask,M)
        context=self.make_context(pooled,metadata,ssm)
        queries=self.queries_from_context(context,anchor,self.query_cycles if query_cycles is None else query_cycles)
        if return_context:return queries,dict(context,history=history,observed_ssm=ssm)
        return queries


def model_spec(arm,metadata_dim=2):
    return {'arm':arm,'budget':'B' if arm.endswith('_B') else 'A','metadata_slots':int(metadata_dim),
        'observed_encoder':'unchanged_HierGRU_v1' if arm.startswith('HierGRU') else 'unchanged_HierMamba_v1_with_last_state_exposure',
        'state_shape':[H,P,N],'factorized_state_rank':RANK,'driver_hidden':DRIVER_HIDDEN,
        'driver_added_parameters':19240,'calibration_initial_bias':CALIBRATION_INITIAL_BIAS,
        'factor_outer_normalization':'sqrt(16)','Lambda':'softplus(g(z100))*exp(last_history_mixer.A_log)',
        'future_readout':'fixed_C100_contraction_then_tied_out_proj_then_unchanged_g_anchor_subtraction',
        'full_state_dimension':H*P*N,'future_observable_state_dimension':H*P,'maximum_future_exponential_modes':H,
        'full_state_null_C_directions_unobservable':True,'positive_scale_can_offset_A_log':True,
        'missing_slot_recurrence_skipping_introduced':False,'dense_SSD_complexity':'O(L^2)',
        'physical_state_or_SOH_semigroup_claim':False,'query_scale':old.TIME_SCALE}


def build(arm,seed,device='cpu',metadata_dim=2):
    _require(arm in ARMS,'UNREGISTERED_V2_ARM')
    if arm.startswith('HierGRU'):
        head='Direct' if '_Direct_' in arm else 'Flow'
        model,hashes=old.build('HierGRU',head,seed,device,metadata_enabled=True,metadata_dim=metadata_dim)
        model.arm=arm
        return model,hashes
    model=SSMContinuation(arm=='Mamba_SSMCarry_A',seed,metadata_dim).to(device);model.arm=arm
    base=model.base
    encoder=nn.ModuleList([base.frontend,base.local,base.history,base.history_norm])
    hashes={'initial_state_sha256':old._state_hash(model),'shared_initial_sha256':old._state_hash(encoder),
        'encoder_initial_sha256':old._state_hash(encoder),'head_initial_sha256':old._state_hash(base.query_head),
        'state_driver_initial_sha256':old._state_hash(model.state_driver),
        'registered_parameters':sum(p.numel() for p in model.parameters()),
        'input_RAW_shape':[100,2,3,150],'seed':int(seed),'model_spec':model_spec(arm,metadata_dim)}
    return model,hashes
