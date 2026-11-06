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

def test_reader_uses_historical_initializer_tag():
 from scripts.mode_query_flow.mode_query import ModeReader as Historical
 old=Historical('MQ-FLOW',2024,torch.ones(16));new=ModeReader('MQ-FLOW',2024,torch.ones(16))
 for name,tensor in old.state_dict().items():assert torch.equal(tensor,new.state_dict()[name])

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-SG'])
def test_legal_loss_route_chain_and_masks(arm):
 from scripts.mode_query_gradient_routing.model import build
 from scripts.mode_query_gradient_routing.diagnostic import route_vjps
 net,_=build(arm,2024);net=net.double().eval()
 H,v,rate=sample();H=H.double();rate=(rate.double()*.7);mean=torch.zeros_like(rate);condition=torch.randn(3,16,dtype=torch.float64)
 ctx=dict(history=H,valid=v,c=condition,theta_f=(rate,mean))
 target=torch.randn(3,128,dtype=torch.float64);mask=torch.ones_like(target,dtype=torch.bool);mask[:,10]=False;target[:,10]=float('nan')
 at=torch.tensor([.1,float('nan'),.3],dtype=torch.float64);am=torch.tensor([True,False,True])
 rows,_=route_vjps(net,ctx,target,mask,at,am,arm)
 assert all(torch.isfinite(torch.tensor(r['loss'])) and r['sum_shared_max_abs_error']<2e-6 for r in rows)
 assert rows[1]['gF_norm']==0 and rows[0]['gF_norm']>0
 if arm=='MQ-SG':assert all(r['gR_norm']==0 for r in rows)
 else:assert rows[1]['gR_norm']>0

def test_primary_contrast_orientation():
 from scripts.mode_query_gradient_routing.report import CONTRASTS
 assert CONTRASTS['FLOW_VS_SG']==('MQ-SG','MQ-FLOW')
 assert CONTRASTS['STATIC_VS_SG']==('MQ-SG','MQ-STATIC')
 assert CONTRASTS['PM16_VS_SG']==('MQ-SG','PM16')
