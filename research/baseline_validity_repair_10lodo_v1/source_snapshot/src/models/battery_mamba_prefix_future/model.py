"""Strict-prefix Mamba2/GRU baselines and a matched latent affine-flow audit.

The Mamba2 equations match the restricted official full-SSM, one-group graph.
This implementation materializes a dense causal SSD kernel: O(L^2), not the
official fused/chunked scan. It provides CPU/CUDA parity and is not an efficiency
claim for fused Mamba. Missing observations are explicit mask inputs; they are
never promoted to real VIQ values. All 100 supplied slots remain known positions.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

D_MODEL=64
D_STATE=16
HEAD_DIM=16
EXPAND=2
PATCH_SIZE=10
TIME_SCALE=1000.
FLOW_EPS=1e-4
ARCHITECTURES=('FlatMamba','HierMamba','HierGRU')
HEADS=('Direct','Flow')


def _require(value,message):
    if not bool(value):raise ValueError(message)


def _seed(base,name):
    return int.from_bytes(hashlib.sha256((str(base)+'/'+name).encode()).digest()[:8],'big')%(2**31)


@contextmanager
def isolated_cpu_seed(seed):
    # CPU constructors only. Unlike torch.manual_seed, this does not reset CUDA
    # dropout generators; the parent training RNG is preserved by fork_rng.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        yield


def sinusoid(length,width):
    pos=torch.arange(length,dtype=torch.float32)[:,None]
    freq=torch.exp(torch.arange(0,width,2,dtype=torch.float32)*(-math.log(10000.)/width))
    out=torch.zeros(length,width)
    out[:,0::2]=torch.sin(pos*freq);out[:,1::2]=torch.cos(pos*freq)
    return out


def dense_ssd(x,dt,A,B,C,D):
    """Exact finite causal expansion of h_t=e^(dt*A)h_(t-1)+dt*x_t*B_t.

    x:[B,L,H,P], dt:[B,L,H], A/D:[H], B/C:[B,L,N]. Accumulation
    is FP32 under AMP and FP64 for numerical reference tests. No inverses,
    positive exponentials above the diagonal, clipping or future inputs.
    """
    with torch.autocast(device_type=x.device.type,enabled=False):
        dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
        x,dt,A,B,C,D=(v.to(dtype) for v in (x,dt,A,B,C,D))
        cumulative=(dt*A).permute(0,2,1).cumsum(-1)
        log_decay=cumulative[:,:,:,None]-cumulative[:,:,None,:]
        causal=torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool).tril()
        decay=torch.exp(log_decay.masked_fill(~causal,-torch.inf))
        bc=C@B.transpose(1,2)
        weights=decay*bc[:,None]
        y=(weights@(x*dt[...,None]).permute(0,2,1,3)).permute(0,2,1,3)
        return y+x*D[None,None,:,None]


def serial_ssd_reference(x,dt,A,B,C,D):
    state=x.new_zeros(x.shape[0],x.shape[2],x.shape[3],B.shape[-1]);out=[]
    for t in range(x.shape[1]):
        state=state*torch.exp(dt[:,t]*A)[...,None,None]+dt[:,t,:,None,None]*x[:,t,:,:,None]*B[:,t,None,None,:]
        out.append((state*C[:,t,None,None,:]).sum(-1)+x[:,t]*D[None,:,None])
    return torch.stack(out,1)


class GatedRMSNorm(nn.Module):
    def __init__(self,width,eps=1e-5):
        super().__init__();self.weight=nn.Parameter(torch.ones(width));self.eps=eps
    def forward(self,x,z):
        dtype=x.dtype;acc=torch.float64 if dtype==torch.float64 else torch.float32
        value=x.to(acc)*F.silu(z.to(acc))
        value=value*torch.rsqrt(value.square().mean(-1,keepdim=True)+self.eps)
        return (value*self.weight.to(acc)).to(dtype)


class DenseMamba2(nn.Module):
    """Official-compatible parameter names, restricted Mamba2/SSD equations.

    No partial-SSM MLP, tensor parallelism, incremental cache, seq_idx reset or
    fused kernel is implied. This block processes only observed prefix tokens.
    """
    def __init__(self,d_model=D_MODEL,d_state=D_STATE,d_conv=4,expand=EXPAND,headdim=HEAD_DIM):
        super().__init__()
        self.d_model=d_model;self.d_state=d_state;self.d_conv=d_conv
        self.d_inner=expand*d_model;self.headdim=headdim
        _require(self.d_inner%headdim==0,'INNER_DIMENSION_MUST_DIVIDE_HEAD_DIMENSION')
        self.nheads=self.d_inner//headdim
        self.in_proj=nn.Linear(d_model,2*self.d_inner+2*d_state+self.nheads,bias=False)
        channels=self.d_inner+2*d_state
        self.conv1d=nn.Conv1d(channels,channels,d_conv,padding=d_conv-1,groups=channels,bias=True)
        dt=torch.exp(torch.rand(self.nheads)*(math.log(.1)-math.log(.001))+math.log(.001)).clamp_min(1e-4)
        self.dt_bias=nn.Parameter(dt+torch.log(-torch.expm1(-dt)))
        self.A_log=nn.Parameter(torch.empty(self.nheads,dtype=torch.float32).uniform_(1,16).log())
        self.D=nn.Parameter(torch.ones(self.nheads))
        self.norm=GatedRMSNorm(self.d_inner,eps=1e-5)
        self.out_proj=nn.Linear(self.d_inner,d_model,bias=False)
    def forward(self,u):
        _require(u.ndim==3 and u.shape[-1]==self.d_model,'MAMBA_B_L_D_REQUIRED')
        z,xbc,dt=torch.split(self.in_proj(u),[self.d_inner,self.d_inner+2*self.d_state,self.nheads],-1)
        xbc=F.silu(self.conv1d(xbc.transpose(1,2))[:,:,:u.shape[1]].transpose(1,2))
        x,B,C=torch.split(xbc,[self.d_inner,self.d_state,self.d_state],-1)
        acc=torch.float64 if x.dtype==torch.float64 else torch.float32
        delta=F.softplus(dt.to(acc)+self.dt_bias.to(acc))
        A=-self.A_log.to(acc).exp()
        y=dense_ssd(x.reshape(*x.shape[:2],self.nheads,self.headdim),delta,A,B,C,self.D)
        y=y.reshape(*x.shape[:2],self.d_inner).to(x.dtype)
        return self.out_proj(self.norm(y,z))


class ResidualMixer(nn.Module):
    def __init__(self,kind):
        super().__init__();self.norm=nn.LayerNorm(D_MODEL)
        self.mixer=DenseMamba2() if kind=='Mamba' else nn.GRU(D_MODEL,D_MODEL,num_layers=1,batch_first=True)
        self.kind=kind;self.dropout=nn.Dropout(.1)
    def forward(self,x):
        z=self.mixer(self.norm(x));z=z[0] if self.kind=='GRU' else z
        return x+self.dropout(z)


class PatchFrontend(nn.Module):
    def __init__(self,metadata_dim=2):
        super().__init__();self.metadata_dim=int(metadata_dim)
        self.patch=nn.Sequential(nn.Linear(3*PATCH_SIZE+PATCH_SIZE,D_MODEL),nn.GELU(),nn.LayerNorm(D_MODEL))
        self.phase_embedding=nn.Parameter(torch.zeros(2,D_MODEL))
        nn.init.normal_(self.phase_embedding,std=.02)
        self.register_buffer('patch_position',sinusoid(15,D_MODEL))
        self.register_buffer('cycle_position',sinusoid(100,D_MODEL))
        self.cycle_projection=nn.Sequential(nn.Linear(2*D_MODEL+4+self.metadata_dim,D_MODEL),nn.LayerNorm(D_MODEL),nn.GELU())
    def tokenize(self,RAW,S,soh_mask,point_mask,M):
        _require(RAW.ndim==5 and tuple(RAW.shape[1:])==(100,2,3,150),'RAW_B100_2_3_150_REQUIRED')
        B=len(RAW)
        _require(tuple(point_mask.shape)==(B,100,2,150) and point_mask.dtype==torch.bool,'BOOLEAN_POINT_MASK_REQUIRED')
        _require(tuple(S.shape)==(B,100) and tuple(soh_mask.shape)==(B,100) and soh_mask.dtype==torch.bool,'SOH_PREFIX_AND_BOOLEAN_MASK_REQUIRED')
        _require(bool(soh_mask[:,99].all()),'OBSERVED_SOH100_REQUIRED')
        _require(tuple(M.shape)==(B,self.metadata_dim) and bool(torch.isfinite(M).all()),'FINITE_REGISTERED_METADATA_INPUT_REQUIRED')
        observed=point_mask[:,:,:,None,:].expand_as(RAW)
        _require(bool(torch.isfinite(RAW[observed]).all()) and bool(torch.isfinite(S[soh_mask]).all()),'FINITE_OBSERVED_PREFIX_REQUIRED')
        clean=torch.where(observed,RAW,0.)
        signal=clean.reshape(B,100,2,3,15,PATCH_SIZE).permute(0,1,2,4,3,5).reshape(B,100,2,15,3*PATCH_SIZE)
        mask=point_mask.reshape(B,100,2,15,PATCH_SIZE)
        tokens=self.patch(torch.cat((signal,mask.to(signal.dtype)),-1))
        tokens=tokens+self.phase_embedding[None,None,:,None,:]+self.patch_position[None,None,None]
        valid=mask.any(-1)
        tokens=torch.where(valid[...,None],tokens,0.)
        return tokens,valid
    def fuse(self,tokens,valid,S,soh_mask,point_mask,M):
        weights=valid.to(tokens.dtype)[...,None]
        pooled=(tokens*weights).sum(3)/weights.sum(3).clamp_min(1)
        clean_soh=torch.where(soh_mask,S,0.).to(tokens.dtype)
        coverage=point_mask.to(tokens.dtype).mean(-1)
        x=torch.cat((pooled.flatten(2),clean_soh[...,None],soh_mask[...,None].to(tokens.dtype),coverage,
            M[:,None,:].expand(-1,100,-1).to(tokens.dtype)),-1)
        cycle_mask=soh_mask|point_mask.any((-1,-2))
        return torch.where(cycle_mask[...,None],self.cycle_projection(x)+self.cycle_position[None],0.),cycle_mask


class MatchedQueryHead(nn.Module):
    def __init__(self,mode,metadata_dim=2):
        super().__init__();_require(mode in HEADS,'REGISTERED_HEAD_REQUIRED');self.mode=mode
        self.context=nn.Sequential(nn.Linear(D_MODEL+int(metadata_dim),D_MODEL),nn.GELU(),nn.Linear(D_MODEL,2*D_MODEL))
        with torch.no_grad():self.context[-1].bias[:D_MODEL].fill_(-2.);self.context[-1].bias[D_MODEL:].zero_()
        # A constant final bias would cancel identically in g(t)-g(0); omit it
        # instead of registering a permanently inactive compensation parameter.
        self.readout=nn.Sequential(nn.Linear(3*D_MODEL+2+int(metadata_dim),128),nn.GELU(),nn.Linear(128,1,bias=False))
        nn.init.zeros_(self.readout[-1].weight)
    def make_context(self,z0,M):
        # Fixed per-battery parameters, derived once from the observed prefix.
        # Direct also consumes these as ordinary conditioning features.
        raw_a,b=self.context(torch.cat((z0,M),-1)).chunk(2,-1)
        acc=torch.float64 if raw_a.dtype==torch.float64 else torch.float32
        rate=-(F.softplus(raw_a.to(acc))+FLOW_EPS)
        return {'z0':z0,'rate':rate,'drift':b.to(acc),'metadata':M}
    @staticmethod
    def evolve(state,context,tau):
        """Apply one fixed affine semigroup; do not recompute context from state."""
        dtype=torch.float64 if state.dtype==torch.float64 else torch.float32
        rate=context['rate'].to(dtype);drift=context['drift'].to(dtype);state=state.to(dtype)
        tau=torch.as_tensor(tau,device=state.device,dtype=dtype)
        if tau.ndim==0:tau=tau[None]
        _require(tau.ndim==1 and bool((tau>=0).all()),'NONNEGATIVE_SHARED_TAU_VECTOR_REQUIRED')
        r=rate[:,None,:];time=tau[None,:,None]
        exp=torch.exp(time*r)
        # rate <= -FLOW_EPS, hence division is safe; expm1 is stable near zero.
        result=exp*state[:,None,:]+torch.expm1(time*r)/r*drift[:,None,:]
        return result.to(state.dtype)
    def from_context(self,context,anchor,query_cycles):
        z0=context['z0'];M=context['metadata'];rate=context['rate'];drift=context['drift']
        q=torch.as_tensor(query_cycles,device=z0.device,dtype=torch.float32)
        _require(q.ndim==1 and len(q)>0 and bool(torch.isfinite(q).all()) and bool((q>=100).all()),'KNOWN_QUERIES_AT_OR_AFTER_RECORD100_REQUIRED')
        tau=(q-100.)/TIME_SCALE
        time=torch.stack((tau,torch.log1p(tau)),-1).to(z0.dtype)
        state=self.evolve(z0,context,tau).to(z0.dtype) if self.mode=='Flow' else z0[:,None,:].expand(-1,len(q),-1)
        common=torch.cat((rate,drift,M),-1)
        features=torch.cat((state,common[:,None,:].expand(-1,len(q),-1),time[None].expand(len(z0),-1,-1)),-1)
        zero_features=torch.cat((z0,common,z0.new_zeros(len(z0),2)),-1)
        acc=torch.float64 if z0.dtype==torch.float64 else torch.float32
        residual=self.readout(features).squeeze(-1).to(acc)-self.readout(zero_features).squeeze(-1).to(acc)[:,None]
        # Exact boundary assignment is the declared anchor definition, not a
        # clipping rule. Different GEMM batch layouts need not subtract bitwise.
        residual=torch.where((q==100.)[None,:],torch.zeros_like(residual),residual)
        return anchor.to(acc)[:,None]+residual


class BatteryPrefixFuture(nn.Module):
    def __init__(self,architecture,head,seed=42,metadata_enabled=False,metadata_dim=2):
        super().__init__();_require(architecture in ARCHITECTURES,'REGISTERED_ARCHITECTURE_REQUIRED')
        self.architecture=architecture;self.head_mode=head;self.metadata_enabled=bool(metadata_enabled);self.metadata_dim=int(metadata_dim)
        kind='GRU' if architecture=='HierGRU' else 'Mamba'
        with isolated_cpu_seed(_seed(seed,'shared_patch_frontend')):self.frontend=PatchFrontend(self.metadata_dim)
        with isolated_cpu_seed(_seed(seed,'local_'+kind)):
            self.local=None if architecture=='FlatMamba' else ResidualMixer(kind)
        with isolated_cpu_seed(_seed(seed,'history_'+kind)):
            self.history=nn.ModuleList([ResidualMixer(kind) for _ in range(2)]);self.history_norm=nn.LayerNorm(D_MODEL)
        with isolated_cpu_seed(_seed(seed,'shared_matched_query_head')):self.query_head=MatchedQueryHead(head,self.metadata_dim)
        self.register_buffer('query_cycles',torch.linspace(101.,5000.,128,dtype=torch.float64).round().to(torch.int64))
    def encode_prefix(self,RAW,S,soh_mask,point_mask,M):
        M=M if self.metadata_enabled else torch.zeros_like(M)
        tokens,valid=self.frontend.tokenize(RAW,S,soh_mask,point_mask,M)
        if self.local is not None:
            shape=tokens.shape
            flat=tokens.reshape(-1,15,D_MODEL);mask=valid.reshape(-1,15)
            flat=self.local(flat);flat=torch.where(mask[...,None],flat,0.)
            tokens=flat.reshape(shape)
        x,cycle_mask=self.frontend.fuse(tokens,valid,S,soh_mask,point_mask,M)
        for block in self.history:x=torch.where(cycle_mask[...,None],block(x),0.)
        x=torch.where(cycle_mask[...,None],self.history_norm(x),0.)
        weights=cycle_mask.to(x.dtype)[...,None]
        z0=(x*weights).sum(1)/weights.sum(1).clamp_min(1)
        return z0,x,M
    def forward(self,RAW,S,soh_mask,point_mask,M,anchor,query_cycles=None,return_context=False):
        _require(anchor.shape==(len(RAW),) and bool(torch.isfinite(anchor).all()),'FINITE_OWN_ANCHOR_REQUIRED')
        z0,history,known_M=self.encode_prefix(RAW,S,soh_mask,point_mask,M)
        context=self.query_head.make_context(z0,known_M)
        q=self.query_head.from_context(context,anchor,self.query_cycles if query_cycles is None else query_cycles)
        if return_context:return q,dict(context,history=history)
        return q


def _state_hash(module):
    h=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        a=value.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def model_spec(architecture,head,metadata_enabled=False,metadata_dim=2):
    return {'architecture':architecture,'head':head,'budget':'B_known_M'+str(int(metadata_dim)) if metadata_enabled else 'A_no_M',
        'd_model':D_MODEL,'state':D_STATE,'head_dimension':HEAD_DIM,'expand':EXPAND,'cycle_layers':2,
        'local_phase_layers':0 if architecture=='FlatMamba' else 1,'phase_patches':15,'patch_raw_points':PATCH_SIZE,
        'Mamba_backend':'pure_PyTorch_dense_causal_SSD_O_L_squared' if 'Mamba' in architecture else None,
        'official_fused_efficiency_claim':False,'metadata_slots':int(metadata_dim),'metadata_disabled_by_explicit_zero':not metadata_enabled,
        'query_time_scale':TIME_SCALE,'flow_rate_epsilon':FLOW_EPS,'strict_anchor':True,
        'semigroup_only_for_fixed_latent_flow_context':True,'SOH_output_semigroup_or_monotonicity_claim':False,
        'parameter_inactive_metadata_columns_possible_in_A':True}


def build(architecture,head,seed,device='cpu',metadata_enabled=False,metadata_dim=2):
    model=BatteryPrefixFuture(architecture,head,seed,metadata_enabled,metadata_dim).to(device)
    encoder=nn.ModuleList([model.frontend,*([model.local] if model.local is not None else []),model.history,model.history_norm])
    result={'initial_state_sha256':_state_hash(model),'shared_initial_sha256':_state_hash(encoder),
        'encoder_initial_sha256':_state_hash(encoder),'head_initial_sha256':_state_hash(model.query_head),
        'registered_parameters':sum(p.numel() for p in model.parameters()),
        'input_RAW_shape':[100,2,3,150],'seed':int(seed),'model_spec':model_spec(architecture,head,metadata_enabled,metadata_dim)}
    return model,result
