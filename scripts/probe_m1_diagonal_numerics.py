"""Label-free numerical probe for official reset scan vs analytical diagonal."""
import os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
os.environ['CC']=str(ROOT/'cache/m0_toolchain/cc')
import torch
from torch.nn import functional as F
from einops import rearrange
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from scripts.m1_common import set_seed,read_json,write_json,LOCK
from src.models.m1_state_audit import M1Model
set_seed(2024); torch.set_num_threads(4)
m=M1Model('R2_NO_SSM',read_json(LOCK)['capacity']).cuda().eval().base.mamba.blocks[0].mixer
u=torch.randn(2,100,128,device='cuda')
with torch.no_grad():
    z,xbc,dt=torch.split(m.in_proj(u),[m.d_ssm,m.d_ssm+2*m.d_state,m.nheads],-1)
    xbc=causal_conv1d_fn(xbc.transpose(1,2).contiguous(),rearrange(m.conv1d.weight,'d 1 w -> d w'),bias=m.conv1d.bias,activation='silu').transpose(1,2)
    x,b,c=torch.split(xbc,[m.d_ssm,m.d_state,m.d_state],-1)
    reset=torch.arange(100,device='cuda',dtype=torch.int32)[None].expand(2,-1).contiguous()
    scanned=mamba_chunk_scan_combined(rearrange(x,'b l (h p) -> b l h p',p=m.headdim),dt,-m.A_log.float().exp(),
        b[:,:,None],c[:,:,None],chunk_size=m.chunk_size,D=m.D,z=None,dt_bias=m.dt_bias,dt_softplus=True,seq_idx=reset)
    def analytic(bb,cc):
        factor=(bb*cc).sum(-1,keepdim=True)*F.softplus(dt.float()+m.dt_bias)
        return rearrange(x,'b l (h p) -> b l h p',p=m.headdim)*(factor+m.D)[...,None]
    ref=analytic(b.float(),c.float())
    bfref=analytic(b.bfloat16().float(),c.bfloat16().float())
    def post(y): return m.out_proj(m.norm(rearrange(y,'b l h p -> b l (h p)'),z))
    aa=m(u); rr=post(ref)
    result={'raw_scan_max_abs':float((scanned-ref).abs().max()),'raw_scan_mean_abs':float((scanned-ref).abs().mean()),
        'normalized_max_abs':float((aa-rr).abs().max()),'normalized_mean_abs':float((aa-rr).abs().mean()),
        'scan_vs_bfloat16_dot_max_abs':float((scanned-bfref).abs().max()),
        'count_over_original_tolerance':int(((aa-rr).abs()>1e-5+rr.abs()*1e-5).sum()),'numel':aa.numel()}
    print(result); write_json(ROOT/'audit/M1_DIAGONAL_NUMERICS_PROBE.json',result)
