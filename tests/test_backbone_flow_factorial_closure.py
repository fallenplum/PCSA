"""Finite synthetic acceptance for the exact registered time-query decoder."""
import numpy as np
import pytest
import torch
from scripts.backbone_flow_factorial_closure import common as c
from scripts.backbone_flow_factorial_closure.model import build,common_state_hash
from scripts.backbone_flow_factorial_closure.runtime_entry import install
from scripts.backbone_flow_factorial_closure.train import configuration
from scripts.common_flow_state_encoder_factorial.train import configuration as old_configuration


@pytest.fixture(scope='module')
def networks():
    torch.set_num_threads(2)
    install(require_lock=False)
    return {seed:(build('PA16',seed,require_canonical=True)[0],build('PA16-QUERY',seed,require_canonical=True)[0]) for seed in (3407,2024)}


@pytest.mark.parametrize('seed',[3407,2024])
def test_common_initial_tensors_buffers_and_counts(networks,seed):
    flow,query=networks[seed]
    assert common_state_hash(flow)==common_state_hash(query)
    for name,tensor in flow.state_dict().items():
        if not name.startswith('decoder.'):assert torch.equal(tensor,query.state_dict()[name])
    assert sum(p.numel() for p in flow.parameters())==c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json')['initializations']['PA16/'+str(seed)]['parameters']
    assert sum(p.numel() for p in query.parameters())==sum(p.numel() for p in flow.parameters())-8
    assert sum(p.numel() for p in query.decoder.parameters())==1144
    assert list(query.named_children())[0][0]==list(flow.named_children())[0][0]


@pytest.mark.parametrize('cutoff',[40,60,80,100])
def test_formula_anchor_time_origin_and_query_permutation(networks,cutoff):
    query=networks[3407][1]
    rng=torch.Generator().manual_seed(20261105)
    state=torch.randn(3,16,generator=rng);mu=torch.randn(3,16,generator=rng).tanh()
    rate=torch.rand(3,16,generator=rng)+.01;anchor=torch.randn(3,generator=rng)
    records=torch.tensor([cutoff,101,200,5000])
    actual=query.readout(state,anchor,(rate,mu),records,cutoff)
    assert torch.equal(actual[:,0],anchor)
    expected=[]
    for record in records:
        tau=(record.float()-cutoff)/1000
        feature=torch.cat((state,mu,rate.log1p(),tau.expand(3,1),tau.log1p().expand(3,1)),-1)
        zero=torch.cat((state,mu,rate.log1p(),torch.zeros(3,2)),-1)
        expected.append(anchor+query.decoder(feature).flatten()-query.decoder(zero).flatten())
    torch.testing.assert_close(actual,torch.stack(expected,1),rtol=0,atol=2e-6)
    order=torch.tensor([3,1,0,2])
    torch.testing.assert_close(query.readout(state,anchor,(rate,mu),records[order],cutoff),actual[:,order],rtol=0,atol=2e-6)
    split=torch.cat([query.readout(state[i:i+1],anchor[i:i+1],(rate[i:i+1],mu[i:i+1]),records,cutoff) for i in range(3)])
    torch.testing.assert_close(split,actual,rtol=0,atol=2e-6)


def test_latent_rate_mean_anchor_and_decoder_gradients(networks):
    query=networks[3407][1];query.zero_grad(set_to_none=True)
    rng=torch.Generator().manual_seed(8)
    state=torch.randn(2,16,generator=rng,requires_grad=True)
    mean=torch.randn(2,16,generator=rng,requires_grad=True)
    rate=torch.rand(2,16,generator=rng,requires_grad=True)
    anchor=torch.randn(2,generator=rng,requires_grad=True)
    output=query.readout(state,anchor,(rate,mean),torch.tensor([101,500,1000,5000]),100)
    output.square().mean().backward()
    for tensor in (state,mean,rate,anchor):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum()>0
    for parameter in query.decoder.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()>0


def test_original_training_configuration_and_label_grid():
    cfg=configuration('PA16-QUERY');original=old_configuration('PA16')
    for key,value in original.items():
        assert cfg[key]==('PA16-QUERY' if key=='loss_arm' else value)
    assert cfg['risk_balancing_enabled'] is False
    np.testing.assert_array_equal(c.QUERY,np.round(np.linspace(101,5000,128)).astype(np.int64))


def test_query_rejects_nonfinite_and_past_coordinates(networks):
    query=networks[3407][1];state=torch.ones(1,16);anchor=torch.ones(1)
    for records in ([99],[float('nan')],[[100,200]]):
        with pytest.raises(ValueError):query.readout(state,anchor,(state,state),records,100)


def test_query_head_matches_authenticated_mamba_query_untrained_tensors(networks):
    from scripts.backbone_flow_factorial_closure.model import restore_untrained_query
    for seed,(flow,query) in networks.items():
        identity=restore_untrained_query(query,seed)
        assert identity['query_seed_algorithm_matches_archive'] is True
