import pytest,torch
from scripts.mode_query_gradient_routing.mode_query import ModeReader

def sample():
 torch.manual_seed(3);H=torch.randn(3,7,64);valid=torch.ones(3,7,dtype=torch.bool);valid[2]=False;rate=torch.ones(3,16);return H,valid,rate
@pytest.mark.parametrize("arm",['MQ-FLOW','MQ-SG'])
def test_reader_forward_same(arm):
 H,v,r=sample();a=ModeReader('MQ-FLOW',3407,torch.ones(16));b=ModeReader(arm,3407,torch.ones(16));b.load_state_dict(a.state_dict());torch.testing.assert_close(a(H,v,r)[0],b(H,v,r)[0],atol=0,rtol=0)
def test_sg_rate_leaf_detach_behavior():
 H,v,r=sample();r.requires_grad_();m=ModeReader('MQ-FLOW',3407,torch.ones(16));s,_=m(H,v,r);g=torch.autograd.grad(s.square().sum(),r)[0];assert g.norm()>0
 H,v,r=sample();r.requires_grad_();m=ModeReader('MQ-FLOW',3407,torch.ones(16));s,_=m(H,v,r.detach());assert torch.autograd.grad(s.square().sum(),r,allow_unused=True)[0] is None
def test_empty_mask():
 H,v,r=sample();v[:]=False;m=ModeReader('MQ-SG',3407,torch.ones(16));s,d=m(H,v,r);assert torch.count_nonzero(s)==0 and torch.isfinite(d['attention']).all()
def test_nonfinite_visible_rejected():
 H,v,r=sample();H[0,0,0]=float('nan');m=ModeReader('MQ-SG',3407,torch.ones(16));
 with pytest.raises(ValueError):m(H,v,r)
