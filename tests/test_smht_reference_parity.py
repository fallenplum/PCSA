"""Parity against the actual user-supplied SMHT reference package."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"experiment_packages/smht_v0_1")]
import torch
import smht_reference as ref
from src.models.smht import model as impl
from src.models.smht import losses


def models():
    torch.manual_seed(2024)
    parent=impl.FlatSOHMLP()
    reference=ref.FlatSOHMLP()
    reference.net.load_state_dict(parent.net.state_dict())
    return parent,impl.SMHT(parent),ref.SMHT.from_flat(reference)


def test_transfer_exact_reference():
    t,groups=impl.fixed_basis(); b=ref.HierarchicalBasis()
    assert torch.equal(t,b.transfer) and torch.equal(groups,b.levels)


def test_direct_hats_energy_and_support_reference():
    b=ref.HierarchicalBasis()
    mask=torch.ones(35,4900,dtype=torch.bool);mask[:20,700:]=False
    domains=["A"]*20+["B"]*15;ids=list(map(str,range(35)))
    a=impl.support_prior(mask,domains,"source_train",ids,ids)
    r=ref.source_support_prior(mask,domains,b)
    for x,y in ((a["weights"],r["weights"]),(a["energy"],r["energy"]),(a["coverage"],r["coverage"]),(a["support"],r["support_proxy"])):
        assert torch.equal(x,y)


def test_model_and_dense_reference():
    p,h,r=models();h.eval();r.eval();x=torch.randn(4,100);z=torch.randn(4,100)
    a,b=h(x,z),r(x,z)
    assert torch.equal(a.queries,b["queries"])
    assert torch.equal(impl.dense_future(a.queries),b["dense"])


def test_dropout_path_reference():
    p,h,r=models();h.train();r.train();x=torch.randn(4,100);z=torch.randn(4,100)
    rng=torch.get_rng_state();a=h(x,z)
    torch.set_rng_state(rng);b=r(x,z)
    assert torch.equal(a.queries,b["queries"])


def test_local_change_loss_and_gradients_reference():
    x=torch.randn(4,4900);y=torch.randn_like(x);mask=torch.rand_like(x)>.01;y[~mask]=float("nan")
    a=x.clone().requires_grad_();b=x.clone().requires_grad_()
    la,_=losses.local_delta_loss(a,y,mask);lb,_=ref.multiscale_increment_loss(b,y,mask)
    la.backward();lb.backward()
    assert torch.equal(la,lb) and torch.equal(a.grad,b.grad)


def test_detail_energy_loss_reference():
    _,h,r=models();x=torch.randn(4,128,requires_grad=True);w=torch.rand(120)+.1
    energy=ref.HierarchicalBasis().detail_energy
    a=losses.detail_penalty(x,{"weights":w,"energy":energy})
    b=ref.detail_penalty(x,r.basis,w)
    assert torch.equal(a,b)


def test_dense_main_loss_mask_reference():
    x=torch.randn(4,4900);y=torch.randn_like(x);mask=torch.rand_like(x)>.4;y[~mask]=float("nan")
    assert torch.equal(losses.safe_masked_mse(x,y,mask),ref.masked_mse(x,y,mask))


def test_full_loss_reference_and_parameter_gradients():
    p,h,r=models();h.eval();r.eval();x=torch.randn(4,100);z=torch.randn(4,100)
    a,b=h(x,z),r(x,z);y=torch.randn(4,4900);mask=torch.ones_like(y,dtype=torch.bool);mask[:,2000:]=False;y[~mask]=float("nan")
    weights=torch.ones(120);prior={"weights":weights,"energy":r.basis.detail_energy}
    la,_=losses.objective(a,y,mask,"H_FULL",prior);lb=ref.full_loss(b,y,mask,r.basis,weights)["loss"]
    la.backward();lb.backward()
    assert torch.equal(la,lb)
    for aa,bb in zip(h.net.parameters(),r.net.parameters()):
        torch.testing.assert_close(aa.grad,bb.grad,atol=2e-7,rtol=1e-6)


def test_runner_exactly_one_optimizer_update_per_batch():
    from run_smht import train_epoch
    from torch.utils.data import DataLoader
    model=impl.FlatSOHMLP();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    data={"standardized_soh":torch.randn(6,100),"encoded_prefix":torch.randn(6,100),
          "observed":torch.ones(6,100,dtype=torch.bool),"target":torch.randn(6,4900),
          "mask":torch.ones(6,4900,dtype=torch.bool),"source_index":torch.arange(6)}
    calls=[];original=opt.step
    def counted_step(*args,**kwargs):
        calls.append(1);return original(*args,**kwargs)
    opt.step=counted_step
    result=train_epoch(model,data,DataLoader(torch.arange(6),batch_size=2),opt,"F_DENSE",{})
    assert len(calls)==result["optimizer_steps"]==3
    assert all(int(s["step"])==3 for s in opt.state.values())
