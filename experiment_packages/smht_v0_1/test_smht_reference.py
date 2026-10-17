"""Synthetic engineering tests only: no BatteryLife data or forecasting claim."""
import inspect
import pytest
import torch
from smht_reference import (
    SMHTConfig, HierarchicalBasis, FlatSOHMLP, SMHT,
    interpolate_legacy_queries, source_support_prior, permuted_support_weights,
    masked_mse, multiscale_increment_loss, detail_penalty, full_loss,
    local_fredf_control,
)

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def basis():
    return HierarchicalBasis()

@pytest.fixture
def data():
    g = torch.Generator().manual_seed(1234)
    return torch.randn(3,100,generator=g), torch.randn(3,100,generator=g)


def test_hierarchy_dimension(basis):
    assert basis.transfer.shape == (128,128)
    assert basis.dense_basis.shape == (4900,128)
    assert [int((basis.levels==i).sum()) for i in range(5)] == [8,8,16,32,64]


def test_transfer_invertible(basis):
    assert torch.linalg.matrix_rank(basis.transfer).item() == 128
    assert torch.isfinite(torch.linalg.cond(basis.transfer))


def test_anchor_residual_zero(basis):
    assert torch.equal(basis.evaluate(torch.tensor([0.])), torch.zeros(1,128,dtype=torch.float64))


def test_coarse_cardinality(basis):
    t=basis.transfer[torch.arange(15,128,16)]
    assert torch.allclose(t[:,:8],torch.eye(8,dtype=torch.float64),atol=1e-14)
    assert torch.max(t[:,8:].abs())<1e-14


def test_physical_first_interval(basis):
    at=basis.evaluate(torch.tensor([1.],dtype=torch.float64))[0]
    assert torch.allclose(at[0],1/basis.nodes[16],atol=1e-14)
    assert basis.nodes[1].item()==1.
    assert basis.nodes[-1].item()==4900.


def test_query_grid_legacy_exact(basis):
    assert torch.equal(basis.query_indices_float,torch.linspace(100.,4999.,128))
    assert torch.equal(basis.train_query_indices,torch.linspace(100.,4999.,128,dtype=torch.float64).round().long())


def test_dense_interpolation_equivalence(basis):
    c=torch.randn(2,128,dtype=torch.float64)
    queries=basis.residual_queries(c)
    reference=interpolate_legacy_queries(queries,basis.query_indices_float.double())
    direct=c @ basis.evaluate(torch.arange(1,4901,dtype=torch.float64)).T
    assert torch.allclose(reference,direct,atol=2e-13,rtol=1e-12)


def test_invalid_horizons_rejected(basis):
    with pytest.raises(ValueError): basis.evaluate(torch.tensor([-1.]))
    with pytest.raises(ValueError): basis.evaluate(torch.tensor([4901.]))


def test_all_models_same_parameter_count():
    assert sum(p.numel() for p in FlatSOHMLP().parameters())==29440
    assert sum(p.numel() for p in SMHT().parameters())==29440


def test_initial_function_eval(data):
    x,z=data; f=FlatSOHMLP().eval(); h=SMHT.from_flat(f)
    with torch.no_grad(): a=f(x,z); b=h(x,z)
    assert torch.allclose(a['queries'],b['queries'],atol=2e-6,rtol=2e-6)
    assert torch.allclose(a['dense'],b['dense'],atol=2e-6,rtol=2e-6)


def test_initial_function_dropout_rng(data):
    x,z=data; f=FlatSOHMLP().train(); h=SMHT.from_flat(f)
    rng=torch.get_rng_state(); a=f(x,z)
    torch.set_rng_state(rng); b=h(x,z)
    assert torch.allclose(a['queries'],b['queries'],atol=3e-6,rtol=3e-6)


def test_constructing_child_does_not_consume_rng():
    f=FlatSOHMLP(); before=torch.get_rng_state().clone(); SMHT.from_flat(f)
    assert torch.equal(before,torch.get_rng_state())


def test_prefix_only_forward_signature():
    p=list(inspect.signature(SMHT.forward).parameters)
    assert p==['self','standardized_soh','encoded_prefix','observed']


def test_masked_prefix_rejected(data):
    x,z=data; mask=torch.ones_like(x,dtype=torch.bool);mask[:,0]=False
    with pytest.raises(ValueError): SMHT()(x,z,mask)


def test_prefix_nonfinite_rejected(data):
    x,z=data;z[0,99]=float('nan')
    with pytest.raises(ValueError): SMHT()(x,z)


def test_no_batch_coupling(data):
    x,z=data;m=SMHT().eval()
    a=m(x,z)['queries']; b=m(x[:1],z[:1])['queries']
    assert torch.allclose(a[:1],b,atol=2e-6,rtol=2e-6)


def test_soh_anchor_used_once(data):
    x,z=data;m=SMHT().eval();a=m(x,z)['queries'];zz=z.clone();zz[:,99]+=.2
    b=m(x,zz)['queries']
    assert torch.allclose(b-a,torch.full_like(a,.2),atol=2e-6)


def test_all_supported_equal_weights(basis):
    m=torch.ones(6,4900,dtype=torch.bool)
    result=source_support_prior(m,['A']*3+['B']*3,basis)
    assert torch.allclose(result['weights'],torch.ones(120),atol=1e-6)
    assert torch.allclose(result['support_proxy'],torch.full((120,),6.),atol=1e-6)


def test_support_uses_local_coverage(basis):
    m=torch.zeros(20,4900,dtype=torch.bool);m[:,:800]=True
    result=source_support_prior(m,['A']*20,basis)
    s=result['support_proxy'];w=result['weights']
    assert s.max()>s.min()
    assert w[torch.argmin(s)]>=w[torch.argmax(s)]
    assert torch.allclose((w*result['energy']).sum(),result['energy'].sum(),atol=1e-6)


def test_support_domain_saturation(basis):
    m=torch.ones(100,4900,dtype=torch.bool)
    one=source_support_prior(m,['A']*100,basis)
    two=source_support_prior(m,['A']*50+['B']*50,basis)
    assert torch.allclose(one['support_proxy'],torch.full((120,),20.))
    assert torch.allclose(two['support_proxy'],torch.full((120,),40.))


def test_support_order_invariant(basis):
    m=torch.ones(5,4900,dtype=torch.bool);m[1,500:]=False
    names=['A','B','A','B','C'];p=torch.tensor([4,1,3,0,2])
    a=source_support_prior(m,names,basis)
    b=source_support_prior(m[p],[names[i] for i in p],basis)
    assert torch.allclose(a['weights'],b['weights'])


def test_support_empty_and_wrong_shape_rejected(basis):
    with pytest.raises(ValueError):source_support_prior(torch.zeros(0,4900,dtype=torch.bool),[],basis)
    with pytest.raises(ValueError):source_support_prior(torch.zeros(2,5000,dtype=torch.bool),['A','B'],basis)


def test_permuted_prior_energy_scale_preserved(basis):
    w=torch.linspace(.5,2.,120);a=permuted_support_weights(w,basis)
    b=permuted_support_weights(w,basis)
    assert torch.equal(a,b) and not torch.equal(a,w)
    assert torch.allclose((a*basis.detail_energy).sum(),(w*basis.detail_energy).sum(),atol=1e-6)


def test_invalid_labels_do_not_affect_mse():
    p=torch.randn(2,20,requires_grad=True);y=torch.randn(2,20);m=torch.ones(2,20,dtype=torch.bool);m[:,10:]=False
    a=masked_mse(p,y,m);yy=y.clone();yy[:,10:]=float('nan');b=masked_mse(p,yy,m)
    assert torch.equal(a,b);b.backward();assert torch.equal(p.grad[:,10:],torch.zeros_like(p.grad[:,10:]))


def test_valid_nan_is_an_error():
    p=torch.zeros(1,4);y=torch.tensor([[0.,float('nan'),0.,0.]]);m=torch.ones(1,4,dtype=torch.bool)
    with pytest.raises(ValueError):masked_mse(p,y,m)


def test_increment_constant_error_zero():
    y=torch.randn(2,2048);p=y+2.;m=torch.ones_like(y,dtype=torch.bool)
    l,counts=multiscale_increment_loss(p,y,m)
    assert l<1e-12 and counts=={16:128,64:32,256:8,512:4}
    assert masked_mse(p,y,m)>3.99


def test_increment_linear_error_known_value():
    y=torch.zeros(1,32);p=torch.arange(32).float()[None]/10;m=torch.ones_like(y,dtype=torch.bool)
    l,counts=multiscale_increment_loss(p,y,m,widths=(16,))
    assert torch.allclose(l,torch.tensor(1.6**2),atol=1e-6) and counts[16]==1


def test_increment_holes_invalidate_whole_pair():
    y=torch.zeros(1,64);p=torch.ones_like(y);m=torch.ones_like(y,dtype=torch.bool);m[0,0]=False
    _,c=multiscale_increment_loss(p,y,m,widths=(16,))
    assert c[16]==1


def test_increment_missing_fill_invariance():
    y=torch.randn(2,1000);p=torch.randn(2,1000,requires_grad=True);m=torch.ones_like(y,dtype=torch.bool);m[:,700:]=False
    a,c=multiscale_increment_loss(p,y,m);yy=y.clone();yy[:,700:]=float('nan')
    b,d=multiscale_increment_loss(p,yy,m)
    assert torch.equal(a,b) and c==d;b.backward();assert torch.equal(p.grad[:,700:],torch.zeros_like(p.grad[:,700:]))


def test_all_missing_optimization_zero_and_no_support():
    p=torch.randn(2,128,requires_grad=True);y=torch.full_like(p,float('nan'));m=torch.zeros_like(p,dtype=torch.bool)
    l,c=multiscale_increment_loss(p,y,m);l.backward()
    assert l==0 and all(v==0 for v in c.values()) and torch.count_nonzero(p.grad)==0


def test_regularizer_does_not_penalize_coarse(basis):
    c=torch.ones(3,128,requires_grad=True);w=torch.ones(120)
    loss=detail_penalty(c,basis,w);loss.backward()
    assert torch.count_nonzero(c.grad[:,:8])==0
    assert (c.grad[:,8:]>0).all()


def test_denser_mask_not_used_in_forward(data,basis):
    x,z=data;m=SMHT().eval();a=m(x,z)
    mask1=torch.ones(2,4900,dtype=torch.bool);mask2=mask1.clone();mask2[:,300:]=False
    w1=source_support_prior(mask1,['A','B'],basis)['weights']
    w2=source_support_prior(mask2,['A','B'],basis)['weights']
    b=m(x,z)
    assert torch.equal(a['queries'],b['queries']) and not torch.allclose(w1,w2)


def test_full_loss_gradients_finite(data,basis):
    x,z=data;m=SMHT();o=m(x,z);y=torch.randn(3,4900);mask=torch.ones_like(y,dtype=torch.bool);mask[:,2100:]=False
    y[~mask]=float('nan')
    result=full_loss(o,y,mask,m.basis,torch.ones(120));result['loss'].backward()
    for p in m.parameters():assert p.grad is not None and torch.isfinite(p.grad).all()


def test_single_optimizer_step_changes_model(data):
    x,z=data;m=SMHT();opt=torch.optim.AdamW(m.parameters(),lr=3e-4);before=m.net[3].weight.detach().clone()
    out=m(x,z);loss=masked_mse(out['dense'],torch.zeros(3,4900),torch.ones(3,4900,dtype=torch.bool))
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    assert not torch.equal(before,m.net[3].weight)


def test_full_fft_l2_is_time_l2():
    e=torch.randn(2,128,dtype=torch.float64)
    assert torch.allclose(torch.fft.fft(e,norm='ortho').abs().square().sum(-1),e.square().sum(-1),rtol=1e-12,atol=1e-12)


def test_local_frequency_never_uses_padded_missing_labels():
    p=torch.randn(2,256,requires_grad=True);y=torch.randn(2,256);m=torch.ones_like(y,dtype=torch.bool);m[:,192:]=False
    a,n=local_fredf_control(p,y,m);yy=y.clone();yy[~m]=float('nan');b,nn=local_fredf_control(p,yy,m)
    assert n==nn==2 and torch.equal(a,b);b.backward()
    assert torch.count_nonzero(p.grad[:,128:])==0


def test_no_target_dependent_horizon(data):
    x,z=data;m=SMHT().eval();out=m(x,z)
    assert out['dense'].shape==(3,4900)
    assert m.basis.query_indices_float[-1]==4999
