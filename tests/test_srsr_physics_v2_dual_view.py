import numpy as np
import torch
from scripts.srsr_physics_v2.features import extract,fit_scaler,transform
from scripts.srsr_physics_v2.dual_view import PhysicalDualViewAdapter
from test_srsr_physics_v2_features import fixture

def test_shape_and_gradient():
    raw,mask=fixture()
    f=extract(raw,mask)
    sc=fit_scaler(np.stack([f,f]))
    vec=torch.tensor(transform(f,sc)[None],dtype=torch.float32)
    module=PhysicalDualViewAdapter()
    out=module(vec)
    for key in ('content','delta','B','C'):
        assert out[key].shape==(1,100,64)
    sum(out[k].square().mean() for k in ('content','delta','B','C')).backward()
    assert module.abs_scale.grad is not None
    assert module.ref_scale.grad is not None
    assert module.innov_scale.grad is not None

def test_causal_invariance_and_all_missing():
    raw,mask=fixture()
    f=extract(raw,mask)
    module=PhysicalDualViewAdapter()
    a=module(torch.tensor(f[None]))
    f2=f.copy();f2[40:]=0
    b=module(torch.tensor(f2[None]))
    for key in ('content','delta','B','C'):
        torch.testing.assert_close(a[key][:,:40],b[key][:,:40],atol=0,rtol=0)
    missing=module(torch.zeros((1,100,48)))
    for key in ('content','delta','B','C'):
        assert torch.count_nonzero(missing[key])==0
