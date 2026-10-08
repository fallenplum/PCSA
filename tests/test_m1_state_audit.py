import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from einops import rearrange
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_bmm import _bmm_chunk_fwd
from src.models.m1_state_audit import M1Model, trend_features, ResetOnlyMamba2
from src.models.m0_anchored_mamba2 import M0Model
from scripts.m0_common import set_seed, module_hash, array_hash

ROOT = Path(__file__).resolve().parents[1]
CAP = json.loads((ROOT / "configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json").read_text())["capacity"]
VARIANTS = ["R2_SPLIT", "R2_NO_SSM", "TOKEN_MLP", "LOCAL_CONV", "ADD_ZERO", "ADD_FULL", "FILM_ZERO", "FILM_FULL"]


@pytest.fixture(autouse=True)
def seeds():
    torch.set_num_threads(4); set_seed(2024)


def inputs():
    return [torch.randn(2, 100, 4, 300, device="cuda"), torch.randn(2, 100, 3, device="cuda"),
        torch.ones(2, 100, dtype=torch.bool, device="cuda"), torch.randn(2, 100, device="cuda")]


def test_trends_exact_original_n13_math():
    prefix = torch.randn(3, 100)
    def ref(a, b):
        y = prefix[:, a:b].float(); x = torch.arange(b-a, dtype=y.dtype); x -= x.mean()
        return ((y-y.mean(1, keepdim=True))*x.unsqueeze(0)).sum(1)/(x.square().sum()+1e-8)
    expect = torch.stack((ref(80,100)*1000, ref(50,100)*1000, (ref(80,100)-ref(60,80))*1000), -1)
    assert torch.equal(trend_features(prefix), expect)


def test_trends_linear_constant_and_only_visible_values():
    line = torch.arange(100).float()[None] * -.002 + 1
    assert torch.allclose(trend_features(line), torch.tensor([[-2., -2., 0.]]), atol=1e-5)
    assert torch.equal(trend_features(torch.ones(2, 100)), torch.zeros(2,3))
    future = torch.randn(2,5000); before=trend_features(future[:,:100]); future[:,100:]=1e9
    assert torch.equal(before, trend_features(future[:,:100]))


def test_shared_encoder_position_head_and_initial_rng():
    hashes=[]; rng=[]
    for v in VARIANTS:
        set_seed(2024); m=M1Model(v,CAP)
        hashes.append((module_hash(m.base.core.cycle_encoder),module_hash(m.base.core.direct_head),array_hash(m.base.core.position.detach().numpy())))
        rng.append(torch.get_rng_state())
    assert all(h == hashes[0] for h in hashes)
    assert all(torch.equal(r,rng[0]) for r in rng)


@pytest.mark.parametrize("variant", VARIANTS)
def test_shapes_finite_amp_backward_anchor(variant):
    m=M1Model(variant,CAP).cuda(); x=inputs()
    with torch.autocast("cuda",dtype=torch.float16): y=m(*x); loss=y.trajectory_queries.float().square().mean()
    assert y.trajectory_queries.shape==(2,128) and m.full_trajectory(y).shape==(2,5000)
    loss.backward()
    grads=[p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads)>0
    if variant=="R2_NO_SSM":
        assert all(not b.mixer.A_log.requires_grad for b in m.base.mamba.blocks)


@pytest.mark.parametrize("variant", VARIANTS)
def test_padding_invariance_and_gap_fail(variant):
    m=M1Model(variant,CAP).cuda().eval(); x=inputs(); x[2][:,75:]=False
    with torch.no_grad():
        a=m.encode_history(*x[:3])[:,:75]
        x[0][:,75:]=1e5; x[1][:,75:]=-1e5
        b=m.encode_history(*x[:3])[:,:75]
    assert torch.allclose(a,b,atol=1e-6,rtol=0)
    x[2][:,60]=False; x[2][:,70]=True
    with pytest.raises(ValueError): m.encode_history(*x[:3])


def test_official_split_reference_equivalence():
    set_seed(2024); a=M0Model("R2").cuda().eval()
    set_seed(2024); b=M1Model("R2_SPLIT",CAP).cuda().eval(); x=inputs()
    with torch.no_grad(): aa=a(*x).trajectory_queries; bb=b(*x).trajectory_queries
    assert torch.allclose(aa,bb,atol=1e-5,rtol=1e-5)
    assert module_hash(a)==module_hash(b.base)


def test_reset_keeps_conv_and_equals_diagonal_ssd():
    m=M1Model("R2_NO_SSM",CAP).cuda().eval().base.mamba.blocks[0].mixer
    u=torch.randn(2,100,128,device="cuda")
    with torch.no_grad():
        z,xbc,dt=torch.split(m.in_proj(u),[m.d_ssm,m.d_ssm+2*m.d_state,m.nheads],-1)
        xbc=causal_conv1d_fn(xbc.transpose(1,2).contiguous(),rearrange(m.conv1d.weight,"d 1 w -> d w"),bias=m.conv1d.bias,activation="silu").transpose(1,2)
        xx,b,c=torch.split(xbc,[m.d_ssm,m.d_state,m.d_state],-1)
        factor=(b.float()*c.float()).sum(-1,keepdim=True)*F.softplus(dt.float()+m.dt_bias)
        y=rearrange(xx,"b l (h p) -> b l h p",p=m.headdim)*(factor+m.D)[...,None]
        reference=m.out_proj(m.norm(rearrange(y,"b l h p -> b l (h p)"),z))
        actual=m(u)
        # Official tl.dot uses its FP32 tensor-core precision; elementwise
        # PyTorch summation is not bitwise equivalent. Label-free probe logged
        # max 1.0631e-4 after normalization. Also check the official dot matrix
        # has exactly zero off-diagonal entries. The scan's second matrix dot
        # introduces tensor-core rounding even when its CB matrix is diagonal.
        seq=torch.arange(100,device="cuda",dtype=torch.int32)[None].expand(2,-1).contiguous()
        dots=_bmm_chunk_fwd(c[:,:,None],b[:,:,None],m.chunk_size,seq_idx=seq,output_dtype=torch.float32)
        assert torch.equal(dots,torch.diag_embed(dots.diagonal(dim1=-2,dim2=-1)))
        diagonal=dots[:,0,0].diagonal(dim1=-2,dim2=-1)[:,:100,None]
        exact_factor=diagonal*F.softplus(dt.float()+m.dt_bias)
        exact_y=rearrange(xx,"b l (h p) -> b l h p",p=m.headdim)*(exact_factor+m.D)[...,None]
        dot_reference=m.out_proj(m.norm(rearrange(exact_y,"b l h p -> b l (h p)"),z))
    assert torch.allclose(actual,reference,atol=2e-4,rtol=2e-4)
    assert torch.allclose(actual,dot_reference,atol=2e-4,rtol=2e-4)


def test_reset_no_distant_dependency_preserves_local_dependency():
    a=M1Model("R2_NO_SSM",CAP).cuda().eval().base.mamba.blocks[0].mixer
    x=torch.randn(2,100,128,device="cuda")
    with torch.no_grad():
        base=a(x); y=x.clone(); y[:,20]+=20
        distant=a(y); y=x.clone(); y[:,49]+=20; nearby=a(y)
    assert torch.equal(base[:,50],distant[:,50])
    assert not torch.allclose(base[:,50],nearby[:,50],atol=1e-6)


def test_zero_start_readout_matches_reference_and_equal_capacity():
    x=inputs(); out=[]; counts=[]
    for variant in ("R2_SPLIT","ADD_ZERO","ADD_FULL","FILM_ZERO","FILM_FULL"):
        set_seed(2024); m=M1Model(variant,CAP).cuda().eval()
        with torch.no_grad(): out.append(m(*x).trajectory_queries)
        if m.adapter: counts.append(sum(p.numel() for p in m.adapter.parameters()))
    assert all(torch.equal(y,out[0]) for y in out)
    assert len(set(counts))==1 and counts[0]==4416
