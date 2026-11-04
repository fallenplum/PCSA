"""Finite operator tests with no optimizer steps or real-data model training."""
from itertools import combinations
import numpy as np
import pytest
import torch
from scripts.pm16_risk_weighting.weights import coefficients
from scripts.pm16_risk_weighting.losses import terms,microbatch_objective


def fixture():
    domains=np.array(['A','A','A','B','B'])
    mask=np.array([[1,0,0],[1,1,0],[0,0,0],[1,1,1],[1,0,0]],bool)
    anchors=np.array([[1,0,0,1],[0,0,0,0],[1,0,0,1],[0,1,0,0],[1,1,0,1]],bool)
    return domains,mask,anchors,coefficients(domains,mask,anchors)


def population(predictions,anchor_prediction,domains,mask,anchor_valid):
    future=[];anchor=[]
    for domain in sorted(set(domains)):
        cells=[predictions[i][torch.tensor(mask[i])].square().mean()
            for i in range(len(domains)) if domains[i]==domain and mask[i].any()]
        if cells: future.append(torch.stack(cells).mean())
        cells=[anchor_prediction[i].square() for i in range(len(domains))
            if domains[i]==domain and anchor_valid[i]]
        if cells: anchor.append(torch.stack(cells).mean())
    zero=predictions.sum()*0
    return (torch.stack(future).mean() if future else zero)+(torch.stack(anchor).mean() if anchor else zero)


def batch_loss(theta,indices,*,column=3,denominator=None,dtype=torch.float64):
    domains,mask,anchors,weights=fixture()
    indices=np.asarray(indices)
    scale=torch.arange(1,16,dtype=dtype).reshape(5,3)
    anchor_scale=torch.arange(1,6,dtype=dtype)
    output=dict(queries=(theta*scale)[indices],anchor=(theta*anchor_scale)[indices])
    b=len(indices) if denominator is None else denominator
    f,a=terms(output,torch.zeros_like(output['queries']),torch.tensor(mask[indices]),
        torch.zeros(len(indices),dtype=dtype),torch.tensor(anchors[indices,column]),
        torch.tensor(weights['future_query_coefficient'][indices],dtype=dtype),
        torch.tensor(weights['anchor_coefficient'][indices,column],dtype=dtype),b)
    return f+a


def test_hand_calculated_unequal_domains_and_queries():
    domains,mask,anchors,w=fixture()
    n=mask.sum(1)
    np.testing.assert_allclose(w['future_query_coefficient'],[5/4,5/8,0,5/12,5/4])
    np.testing.assert_allclose(w['anchor_coefficient'][:,3],[5/4,0,5/4,0,5/2])
    np.testing.assert_allclose([(w['future_query_coefficient'][domains==d]*n[domains==d]).sum()/5 for d in ['A','B']],[.5,.5])


@pytest.mark.parametrize('size',[1,2,3,4,5])
def test_enumerated_uniform_batches_are_unbiased_for_loss_and_gradient(size):
    theta=torch.tensor(.7,dtype=torch.float64,requires_grad=True)
    domains,mask,anchors,_=fixture()
    q=theta*torch.arange(1,16,dtype=torch.float64).reshape(5,3)
    a=theta*torch.arange(1,6,dtype=torch.float64)
    truth=population(q,a,domains,mask,anchors[:,3])
    estimate=torch.stack([batch_loss(theta,ix) for ix in combinations(range(5),size)]).mean()
    torch.testing.assert_close(estimate,truth,rtol=1e-13,atol=1e-13)
    g1=torch.autograd.grad(estimate,theta,retain_graph=True)[0]
    g2=torch.autograd.grad(truth,theta)[0]
    torch.testing.assert_close(g1,g2,rtol=1e-13,atol=1e-13)


@pytest.mark.parametrize('pieces',[[5],[1,4],[2,2,1],[1,1,1,1,1]])
def test_microbatch_numerators_use_full_actual_batch_denominator(pieces):
    theta=torch.tensor(.4,dtype=torch.float64,requires_grad=True)
    start=0;values=[]
    for size in pieces:
        values.append(batch_loss(theta,list(range(start,start+size)),denominator=5))
        start+=size
    actual=sum(values)
    expected=batch_loss(theta,list(range(5)))
    torch.testing.assert_close(actual,expected,rtol=1e-13,atol=1e-13)
    ga=torch.autograd.grad(actual,theta,retain_graph=True)[0]
    ge=torch.autograd.grad(expected,theta)[0]
    torch.testing.assert_close(ga,ge,rtol=1e-13,atol=1e-13)


def test_anchor_support_is_independent_at_each_cutoff():
    _,_,_,w=fixture()
    assert np.count_nonzero(w['anchor_coefficient'][:,0])==3
    assert np.count_nonzero(w['anchor_coefficient'][:,1])==2
    assert np.count_nonzero(w['anchor_coefficient'][:,2])==0
    assert w['future_query_coefficient'][3]>0 and w['anchor_coefficient'][3,3]==0
    assert w['future_query_coefficient'][2]==0 and w['anchor_coefficient'][2,3]>0


def test_empty_support_nan_and_differentiable_zero():
    prediction=torch.full((2,3),float('nan'),requires_grad=True)
    anchor=torch.full((2,),float('nan'),requires_grad=True)
    f,a=terms(dict(queries=prediction,anchor=anchor),torch.full((2,3),float('nan')),
        torch.zeros((2,3),dtype=torch.bool),torch.full((2,),float('nan')),
        torch.zeros(2,dtype=torch.bool),torch.zeros(2),torch.zeros(2),2)
    assert float(f+a)==0
    (f+a).backward()
    assert torch.equal(prediction.grad,torch.zeros_like(prediction))
    assert torch.equal(anchor.grad,torch.zeros_like(anchor))
    weights=coefficients(['A','B'],np.zeros((2,3),bool),np.zeros((2,4),bool))
    assert np.isfinite(weights['future_query_coefficient']).all()
    assert not weights['future_query_coefficient'].any() and not weights['anchor_coefficient'].any()


def test_fp32_predictions_keep_fp32_loss_with_float64_support_constants():
    q=torch.ones((1,2),requires_grad=True)
    a=torch.ones(1,requires_grad=True)
    f,anchor=terms(dict(queries=q,anchor=a),torch.zeros((1,2),dtype=torch.float64),
        torch.ones((1,2),dtype=torch.bool),torch.zeros(1,dtype=torch.float64),
        torch.ones(1,dtype=torch.bool),torch.tensor([.5],dtype=torch.float64),
        torch.tensor([1.],dtype=torch.float64),1)
    assert f.dtype==anchor.dtype==torch.float32 and float(f+anchor)==2


def test_both_forwards_fixed_future_queries_and_auxiliary_quarter_once():
    calls=[]
    parameter=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
    def model(*,raw,point_mask,cutoff=100):
        calls.append((cutoff,set(('raw','point_mask'))))
        return dict(queries=parameter.expand(2,3),anchor=(parameter if cutoff==100 else parameter*2).expand(2))
    loss,parts=microbatch_objective(model,'PM16-BAL',dict(raw=None,point_mask=None),
        torch.zeros((2,3),dtype=torch.float64),torch.ones((2,3),dtype=torch.bool),
        torch.zeros(2,dtype=torch.float64),torch.ones(2,dtype=torch.bool),6,2,60,
        torch.zeros(2,dtype=torch.float64),torch.ones(2,dtype=torch.bool),2,
        future_query_coefficient=torch.full((2,),1/3,dtype=torch.float64),
        main_anchor_coefficient=torch.ones(2,dtype=torch.float64),
        auxiliary_anchor_coefficient=torch.ones(2,dtype=torch.float64),effective_batch_size=2)
    assert calls==[(100,{'raw','point_mask'}),(60,{'raw','point_mask'})]
    torch.testing.assert_close(loss,parameter.square()*3.25)
    torch.testing.assert_close(torch.autograd.grad(loss,parameter)[0],parameter.detach()*6.5)


def test_partial_batch_uses_actual_size_instead_of_32():
    theta=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
    value=batch_loss(theta,[0,4])
    wrong=batch_loss(theta,[0,4],denominator=32)
    torch.testing.assert_close(value,wrong*16)
