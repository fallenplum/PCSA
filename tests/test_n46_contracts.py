"""Synthetic tests only; this is NOT BatteryLife validation or reproduction."""
from __future__ import annotations
import inspect
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from src.models.n46_prefix_response.model import (N46Config, N46Adapter, ResponseFunctionHead,
    ConditionalBasis, support_incidence, working_covariance, infer_coefficients,
    interpolate_at, training_losses, safe_masked_mse)
from src.models.n46_prefix_response.control_heads import GenericCorrection, DirectResponseCorrection
from src.models.n46_prefix_response.time_fe_baseline import AnchoredTimeFE


torch.set_num_threads(1)

class SyntheticBidirectionalCore(nn.Module):
    """A small test double, explicitly NOT the PCSA forecasting backbone."""
    def __init__(self):
        super().__init__()
        self.use_query = False
        self.projection = nn.Linear(7, 128)
        self.head = nn.Linear(128, 128)
    def forward(self, curves, physical, mask):
        h = self.projection(torch.cat((curves.mean(-1), physical), -1))
        weights = mask[..., None].float()
        p = (h * weights).sum(1) / weights.sum(1)
        h = h + p[:, None]  # Deliberately bidirectional/global mixing.
        p = (h * weights).sum(1) / weights.sum(1)
        return SimpleNamespace(history=h, trajectory_queries=self.head(p))


def sample(b=2):
    torch.manual_seed(9)
    curves = torch.randn(b,100,4,300)
    physical = torch.zeros(b,100,3); physical[:,:,0] = torch.randn(b,100)
    mask = torch.ones(b,100,dtype=torch.bool)
    soh = torch.linspace(1.,.5,100)[None].repeat(b,1)
    return curves, physical, mask, soh


def model():
    return N46Adapter(SyntheticBidirectionalCore()).eval()


def test_incidence_and_covariance():
    cfg=N46Config(); c=support_incidence(cfg); rho=working_covariance(cfg)
    assert c.shape==(12,100)
    assert torch.all(c.sum(-1)==0)
    assert torch.allclose(rho.diag(),torch.ones(12))
    assert rho[0,1].item()==pytest.approx(1/3)
    assert rho[5,6].item()==pytest.approx(-1/3) # label75 then anchor75
    assert torch.linalg.eigvalsh(rho).min()>0


def test_solver_matches_independent_numpy_valid_submatrix():
    torch.manual_seed(1)
    a=torch.randn(3,12,4,dtype=torch.float64)
    r=torch.randn(3,12,dtype=torch.float64)
    mask=torch.rand(3,12)>.3; mask[2]=False
    rho=working_covariance(N46Config(),dtype=torch.float64)
    c,_=infer_coefficients(a,r,mask,rho,.1)
    for i in range(3):
        idx=np.flatnonzero(mask[i].numpy()); aa=a[i,idx].numpy(); rr=r[i,idx].numpy()
        if not len(idx):
            np.testing.assert_array_equal(c[i].numpy(),np.zeros(4)); continue
        rv=rho.numpy()[np.ix_(idx,idx)]
        wa=np.linalg.solve(rv,aa)/len(idx); wr=np.linalg.solve(rv,rr)/len(idx)
        ref=np.linalg.solve(aa.T@wa+.1*np.eye(4),aa.T@wr)
        np.testing.assert_allclose(c[i].numpy(),ref,rtol=1e-10,atol=1e-10)


def test_nan_masked_before_arithmetic():
    a=torch.randn(2,12,4);r=torch.randn(2,12);mask=torch.ones(2,12,dtype=torch.bool)
    mask[:,2]=False;a[:,2]=float('nan');r[:,2]=float('nan')
    c,_=infer_coefficients(a,r,mask,working_covariance(N46Config()),.1)
    assert torch.isfinite(c).all()
    loss=safe_masked_mse(torch.tensor([2.,float('nan')]),torch.tensor([1.,float('nan')]),torch.tensor([1,0]))
    assert loss==1


def test_nonfinite_valid_fails():
    a=torch.ones(1,12,4);r=torch.ones(1,12);r[0,0]=float('nan')
    with pytest.raises(ValueError):
        infer_coefficients(a,r,torch.ones(1,12,dtype=torch.bool),working_covariance(N46Config()),.1)


def test_zero_response_and_empty_support():
    a=torch.randn(2,12,4);m=torch.ones(2,12,dtype=torch.bool)
    c,_=infer_coefficients(a,torch.zeros(2,12),m,working_covariance(N46Config()),.1)
    assert torch.equal(c,torch.zeros_like(c))
    c,_=infer_coefficients(a,torch.randn(2,12),~m,working_covariance(N46Config()),.1)
    assert torch.equal(c,torch.zeros_like(c))


def test_parameter_counts():
    assert sum(p.numel() for p in ResponseFunctionHead(N46Config()).parameters())==7653
    assert sum(p.numel() for p in GenericCorrection().parameters())==7640
    assert sum(p.numel() for p in DirectResponseCorrection().parameters())==7770


def test_head_construction_preserves_cpu_rng():
    base=SyntheticBidirectionalCore();before=torch.get_rng_state().clone()
    N46Adapter(base)
    assert torch.equal(before,torch.get_rng_state())


def test_zero_start_and_shape():
    net=model();out=net(*sample())
    assert torch.equal(out.adapted_queries,out.mean_queries)
    assert out.adapted_queries.shape==(2,128)
    assert out.future_encoded().shape==(2,4900)
    assert out.query_positions[0]==100 and out.query_positions[-1]==4999


def test_actual_prefix_truncation():
    net=model();x,p,m,s=sample();obs=torch.isfinite(s)
    early=net.prefix_summary(x,p,m,s,obs,50)
    xx=x.clone();pp=p.clone();ss=s.clone()
    xx[:,50:]+=1000;pp[:,50:,0]-=1000;ss[:,50:]-=500
    early2=net.prefix_summary(xx,pp,m,ss,obs,50)
    assert torch.equal(early.mean_queries,early2.mean_queries)
    assert torch.equal(early.pooled,early2.pooled)


def test_forward_has_no_future_label_interface():
    forbidden={'target','target_mask','eol','future_soh','dataset_id'}
    assert not (set(inspect.signature(N46Adapter.forward).parameters)&forbidden)
    with pytest.raises(TypeError): model()(*sample(),eol=torch.tensor([500,1000]))


def test_batch_independence():
    net=model();net.head.gamma_raw.data.fill_(.2);data=sample(3)
    joint=net(*data).adapted_queries
    single=torch.cat([net(*(x[i:i+1] for x in data)).adapted_queries for i in range(3)])
    torch.testing.assert_close(joint,single,rtol=2e-5,atol=2e-6)


def test_gradient_separation_and_nonzero_basis_after_gate_moves():
    net=model();net.head.gamma_raw.data.fill_(.2)
    out=net(*sample());loss=training_losses(out,torch.zeros_like(out.mean_queries),torch.ones_like(out.mean_queries,dtype=torch.bool))
    loss['head'].backward()
    assert all(p.grad is None for p in net.base.parameters())
    for name,p in net.head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
        assert p.grad.abs().sum()>0,name
    net.zero_grad(set_to_none=True)
    out=net(*sample());loss=training_losses(out,torch.zeros_like(out.mean_queries),torch.ones_like(out.mean_queries,dtype=torch.bool))
    loss['base'].backward()
    assert all(p.grad is None for p in net.head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.base.parameters())


def test_gamma_first_step_gradient():
    net=model();out=net(*sample())
    out.adapted_queries.square().mean().backward()
    assert net.head.gamma_raw.grad.abs()>0
    assert all(p.grad is not None and p.grad.abs().sum()==0 for p in net.head.basis.parameters())


def test_correspondence_control_preserves_within_block_values():
    net=N46Adapter(SyntheticBidirectionalCore(),shuffle_response=True).eval()
    out=net(*sample())
    for start in (0,6):
        a=out.response[:,start:start+6].sort(-1).values
        b=out.diagnostics['response_used'][:,start:start+6].sort(-1).values
        assert torch.equal(a,b)
    assert not torch.equal(out.response,out.diagnostics['response_used'])


def test_missing_anchor_fails():
    data=list(sample());data[3][:,99]=float('nan')
    with pytest.raises(ValueError):model()(*data)


def test_no_extrapolation_from_k100_grid_to_observed_past():
    with pytest.raises(ValueError):
        interpolate_at(torch.ones(1,128),torch.linspace(100,4999,128),torch.tensor([75.]))


def test_finite_backward_through_rank_deficient_basis():
    a=torch.ones(2,12,4,requires_grad=True);r=torch.randn(2,12)
    c,info=infer_coefficients(a,r,torch.ones(2,12,dtype=torch.bool),working_covariance(N46Config()),.1)
    c.square().sum().backward()
    assert torch.isfinite(a.grad).all()
    assert torch.all(info['effective_df']<1.01)


def test_fe_baseline_observed_only_and_mean_gradient_detached():
    net=AnchoredTimeFE();s=sample()[3];out=net(s,torch.ones_like(s,dtype=torch.bool))
    assert out['adapted_queries'].shape==(2,128)
    out['adapted_queries'].square().mean().backward()
    assert all(p.grad is None for p in net.mean_net.parameters())
    assert any(p.grad is not None for p in net.basis_net.parameters())


def test_solver_disables_autocast():
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
        c,_=infer_coefficients(torch.randn(2,12,4),torch.randn(2,12),torch.ones(2,12,dtype=torch.bool),working_covariance(N46Config()),.1)
    assert c.dtype==torch.float32 and torch.isfinite(c).all()


def test_support_mode_is_eval_fp32_but_keeps_gradients_and_restores_flags():
    class FlagCore(SyntheticBidirectionalCore):
        def __init__(self):
            super().__init__();self.flags=[]
        def forward(self, curves, physical, mask):
            self.flags.append((curves.shape[1],self.training,curves.dtype))
            return super().forward(curves,physical,mask)
    base=FlagCore();net=N46Adapter(base).train()
    out=net(*sample())
    assert base.flags==[(100,True,torch.float32),(50,False,torch.float32),(75,False,torch.float32)]
    assert net.base.training is True
    assert out.support_mean.requires_grad
    out.support_mean.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.base.parameters())

