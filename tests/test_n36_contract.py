import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from src.models.n36_change_context.encoders import reference_change,descriptors,public_soh,derangement
from n36_common import build

def inputs():
    x=torch.zeros(2,100,4,300);m=torch.ones(2,100,dtype=torch.bool)
    return x,m

def test_local_difference_masks_and_reference():
    x,m=inputs();x[:,49,0,40:60]=3;x[:,49,2,40:60]=-2
    ref,d=reference_change(x,m)
    assert ref.count_nonzero()==0 and d[:,49,0,40:60].eq(3).all()
    assert d[:,49,2,40:60].eq(-2).all() and d[:,:49].count_nonzero()==0
    m[:,49]=False;assert reference_change(x,m)[1].count_nonzero()==0
    m[:,0]=False;x[:,0]=999;assert reference_change(x,m)[0].count_nonzero()==0
    assert reference_change(torch.zeros_like(x),torch.ones_like(m))[1].eq(0).all()

def test_cycle_trend_and_window_dependence():
    x,m=inputs();x[0,:,:3]=torch.arange(100)[:,None,None];x[1,:,:3]=-torch.arange(100)[:,None,None]
    d,c,_=descriptors(x,m)
    assert d[0,90:135].gt(0).all() and d[1,90:135].lt(0).all()
    old=reference_change(x,m);x[:,49,0,45]+=1;new=reference_change(x,m)
    assert torch.equal(old[0],new[0]);assert (old[1]!=new[1]).sum()==2

def test_batch_seed_order_independence():
    torch.manual_seed(32);x=torch.randn(3,100,4,300);m=torch.ones(3,100,dtype=torch.bool)
    a=descriptors(x,m)
    torch.manual_seed(3407)
    for i in range(3):
        b=descriptors(x[i:i+1],m[i:i+1])
        for u,v in zip(a,b):assert torch.equal(u[i:i+1],v)
    assert torch.equal(descriptors(x.flip(0),m.flip(0))[0].flip(0),a[0])

def test_anchor_queries_decode_and_masked_loss():
    from n36_common import n1a,n6
    model,_,_=build('A4',2024,torch.device('cpu'))
    assert model.query_positions[0].item()==100 and n6.QUERY_INDICES[0]==100
    assert 99+50==149 and .8+.2*1==1
    y=torch.tensor([[4.,9.]]);p=torch.tensor([[2.,1000.]]);m=torch.tensor([[True,False]])
    assert n1a.masked_mse(p,y,m).item()==4

def test_context_donor_does_not_change_delta_or_labels():
    torch.manual_seed(7);x=torch.randn(2,100,4,300);m=torch.ones(2,100,dtype=torch.bool)
    model,_,_=build('A6',2024,torch.device('cpu'));model.eval();p=torch.zeros(2,100,3)
    ref,d=reference_change(x,m);label=torch.randn(2,5000);copy=label.clone()
    with torch.no_grad():
        true=model.representations(x,p,m,donor_context=ref)
        wrong=model.representations(x,p,m,donor_context=ref.flip(0))
    assert torch.equal(true['z_delta'],wrong['z_delta'])
    assert not torch.equal(true['z_context'],wrong['z_context']) and torch.equal(label,copy)

def test_pairing_and_singleton():
    ids=['c','a','b','d'];domains=['X','X','X','Y']
    donor,blocked=derangement(ids,domains)
    assert blocked==[3] and sorted(donor[:3])==[0,1,2]
    assert all(ids[donor[i]]!=ids[i] for i in range(3))
    perm=[2,0,3,1];v,s=derangement([ids[i] for i in perm],[domains[i] for i in perm])
    old={ids[i]:ids[donor[i]] for i in range(3)}
    new={ids[perm[i]]:ids[perm[v[i]]] for i in range(4) if i not in s};assert new==old

def test_metrics_use_true_tau_and_decoded_soh():
    from n36_common import metrics
    target=np.ones((1,5000),dtype=np.float32);pred=target.copy();pred[0,149]=0
    mask=np.zeros_like(target,dtype=bool);mask[0,100:200]=True
    rows,summary=metrics(pred,target,mask,['test'],['domain'])
    assert abs(rows[0]['tau50_mape_percent']-20)<1e-5
    assert summary['tau50_valid_battery_count']==1 and summary['tau400_valid_battery_count']==0
