import numpy as np
import torch
from scripts.mamba_flow_v2 import p0
from src.models.battery_mamba_prefix_future.model import MatchedQueryHead

def test_nearest_query_ties_use_earlier_and_do_not_read_test_support():
    q=np.asarray([101,201,501]);ix=p0.nearest_query_indices(q)
    assert ix[150]==0 and ix[151]==1 and ix[0]==0 and ix[-1]==2
    train=np.zeros((2,5000),bool);train[0,100]=True
    counts,masks,high=p0.support_masks(train,q)
    assert counts.tolist()==[1,0,0] and high==101
    assert masks['nearest_query_n_train_positive'][150]
    assert masks['nearest_query_n_train_zero'][151]

def test_symmetric_route_decomposition_closes_and_zero_share_is_unknown():
    f00=np.ones((2,3));f10=f00+2;f01=f00-1;f11=f00+6
    e=p0.symmetric_effects(f11,f01,f10,f00)
    assert np.array_equal(e['state']+e['time'],f11-f00)
    assert e['closure_error']==0. and np.all(e['interaction']==5.)
    assert p0.sensitivity_share(np.zeros(2),np.zeros(2))['state_fraction'] is None

def test_support_strata_preserve_original_population_and_group_macro_risk():
    mask=np.zeros((4,5000),bool);mask[:,[100,500]]=True
    truth=np.zeros((4,5000),np.float32);pred=truth.astype(np.float64)
    pred[:3]=5.;pred[3]=15.
    a={'target_mask':mask,'target_encoded':truth,'prediction':pred,'ids':np.asarray(['a','b','c','d']),
        'sources':np.asarray(['toy']*4),'split_groups':np.asarray(['g1']*3+['g2'])}
    train=np.zeros((2,5000),bool);train[:,100]=True
    rows=p0.score_strata(a,train)
    r=next(r for r in rows if r['grid']=='dense' and r['stratum']=='original' and r['window']=='full' and r['population']=='all')
    assert r['mae']==2. and r['registered_batteries']==4 and r['points']==8
    near=next(r for r in rows if r['grid']=='dense' and r['stratum']=='nearest_query_n_train_positive' and r['window']=='far' and r['population']=='all')
    assert near['status']=='NO_OBSERVED_SUPPORT' and near['registered_batteries']==4

def test_four_frozen_routes_keep_context_and_single_anchor():
    torch.manual_seed(1701);head=MatchedQueryHead('Flow',2).eval()
    with torch.no_grad():head.readout[-1].weight.normal_()
    z=torch.randn(3,64);M=torch.randn(3,2);anchor=torch.randn(3)
    context=head.make_context(z,M);copies={k:v.clone() for k,v in context.items()}
    q=torch.tensor([101,500,5000])
    with torch.no_grad():r=p0.frozen_readout_interventions(head,context,anchor,q)
    assert torch.equal(r['F11'],head.from_context(context,anchor,q))
    assert torch.equal(r['F00'],anchor[:,None].expand(3,3))
    assert all(torch.equal(context[k],v) for k,v in copies.items())
    e=p0.symmetric_effects(*(r[k].numpy() for k in ('F11','F01','F10','F00')))
    assert e['closure_error']<1e-12

def test_split_seed_risks_are_averaged_without_point_pooling_or_missing_support():
    rows=[]
    for split,values,points in (('G1',[1.,3.],1000),('G2',[9.,11.],1)):
        for seed,value in zip((42,3407),values):
            rows.append(dict(source='toy',model='toy',budget='A',population='all',grid='dense',stratum='original',window='full',
                split=split,seed=seed,mae=value,rmse=value,bias=value,mse=value,
                registered_batteries=1,population_batteries=1,batteries=1,unsupported_batteries=0,points=points,groups=1,registered_groups=1))
    result=p0.aggregate_risk_rows(rows)[0]
    assert result['mae']==6. and result['points']==1001
    rows[2]['mae']=None
    assert p0.aggregate_risk_rows(rows)[0]['mae'] is None
