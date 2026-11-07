"""Specific regressions for physical reference and internal parameter routing."""
import copy
import numpy as np
import pytest
import torch

from scripts.self_reference_selection import common as c
from scripts.self_reference_selection.views import reference_scale, construct_views
from scripts.self_reference_selection.model import build
from scripts.common_flow_state_encoder_factorial.model import build as original_build

torch.set_num_threads(2)


def inputs():
    rng = np.random.default_rng(20261107)
    physical = rng.normal(size=(1, 100, 2, 150, 3)).astype(np.float32) * .05
    physical[..., 0] += 3.6
    physical[..., 1] += 1.5
    physical[..., 2] = np.linspace(0, 2, 150, dtype=np.float32)[None, None, None] * np.linspace(1, .8, 100, dtype=np.float32)[None, :, None, None]
    mask = np.ones(physical.shape[:-1], bool)
    old = dict(schema='CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1', fit_role='source_train_only', mean=[3.5, 0., 0.], scale=[1., 1., 1.])
    ref = dict(mean=[0., 0., 0.], scale=[1., 1., 1.])
    return physical, mask, old, ref


def test_reference_uses_fixed_first_twenty_only():
    physical, mask, _, _ = inputs()
    baseline = reference_scale(physical[0], mask[0])
    physical[:, 20:, ..., 2] *= 700
    assert reference_scale(physical[0], mask[0]) == baseline
    assert baseline['valid'] and baseline['phase'] == 0


def test_phase_priority_support_and_fallback():
    physical, mask, old, ref = inputs()
    mask[:, :20, 0] = False
    info = reference_scale(physical[0], mask[0])
    assert info['valid'] and info['phase'] == 1
    mask[:, :20] = False
    R, N, rows = construct_views(physical, mask, old, ref)
    assert not rows[0]['valid']
    np.testing.assert_array_equal(R, N)


@pytest.mark.parametrize('a', [.5, 2.])
def test_physical_common_scaling_preserves_valid_reference_view(a):
    physical, mask, old, ref = inputs()
    R, N, rows = construct_views(physical, mask, old, ref)
    scaled = physical.copy();scaled[..., 1:3] *= a
    Ra, Na, changed = construct_views(scaled, mask, old, ref)
    assert changed[0]['scale'] == a * rows[0]['scale']
    np.testing.assert_array_equal(Na, N)
    np.testing.assert_array_equal(N[..., 0], R[..., 0])
    assert not np.array_equal(Ra[..., 1:3], R[..., 1:3])


def test_sr000_forward_gradient_and_dropout_rng_restore_original():
    physical, mask, old, ref = inputs()
    R, N, _ = construct_views(physical, mask, old, ref)
    baseline, _ = original_build('PM16', 3407, require_canonical=False)
    wrapped, _ = build('PM16', 3407)
    baseline.load_state_dict(wrapped.state_dict(), strict=True)
    args = dict(raw=torch.tensor(R), point_mask=torch.tensor(mask), cutoff=40)
    baseline.train();wrapped.train()
    rng = torch.get_rng_state()
    original = baseline(**args)
    loss = original['queries'].square().mean() + original['anchor'].square().mean()
    loss.backward()
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    actual = wrapped(**args, reference=torch.tensor(N))
    (actual['queries'].square().mean() + actual['anchor'].square().mean()).backward()
    assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(actual['queries'], original['queries'], rtol=0, atol=0)
    for (name, p), (other, q) in zip(baseline.named_parameters(), wrapped.named_parameters()):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.parametrize('arm', c.NEW_ARMS)
def test_registered_counts_and_normal_gradient_paths(arm):
    physical, mask, old, ref = inputs()
    R, N, _ = construct_views(physical, mask, old, ref)
    network, meta = build(arm, 3407)
    network.eval()
    out = network(torch.tensor(R), torch.tensor(mask), reference=torch.tensor(N), cutoff=40)
    (out['queries'].square().mean() + out['anchor'].square().mean()).backward()
    assert meta['parameters'] == (108781 if arm == 'FUSE' else 100525)
    assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())


@pytest.mark.parametrize('arm', [a for a in c.NEW_ARMS if a.startswith('SR-')])
def test_partial_routing_only_requires_its_registered_invariance(arm):
    physical, mask, old, ref = inputs()
    R, N, _ = construct_views(physical, mask, old, ref)
    scaled = physical.copy();scaled[..., 1:3] *= 2
    Ra, Na, _ = construct_views(scaled, mask, old, ref)
    network, _ = build(arm, 3407)
    network.eval();network.capture_selection = True
    with torch.no_grad():
        network(torch.tensor(R), torch.tensor(mask), reference=torch.tensor(N))
        first = copy.deepcopy(network.selection_details)
        network(torch.tensor(Ra), torch.tensor(mask), reference=torch.tensor(Na))
        second = network.selection_details
    for key, bit in zip(('delta', 'B', 'C'), arm[-3:]):
        if bit == '1':torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    if arm == 'SR-111':
        torch.testing.assert_close(first['kernel'], second['kernel'], rtol=0, atol=0)
    assert not torch.equal(first['content'], second['content'])


def test_fuse_zero_initialization_and_shared_weights():
    physical, mask, old, ref = inputs()
    R, N, _ = construct_views(physical, mask, old, ref)
    baseline, _ = build('PM16', 3407)
    fusion, _ = build('FUSE', 3407)
    baseline.eval();fusion.eval()
    with torch.no_grad():
        left = baseline(torch.tensor(R), torch.tensor(mask))
        right = fusion(torch.tensor(R), torch.tensor(mask), reference=torch.tensor(N))
    torch.testing.assert_close(left['queries'], right['queries'], rtol=0, atol=0)
    assert torch.count_nonzero(fusion.fusion.weight) == 0
    assert all('reference_embedding' not in key for key in fusion.state_dict())


def test_prefix_nan_isolation_and_physical_deployment_entrypoint():
    physical, mask, old, ref = inputs()
    network, _ = build('SR-111', 3407)
    network.eval()
    with torch.no_grad():
        first = network.forward_physical(physical, mask, old, ref, cutoff=40)['queries']
        physical[:, 40:] = np.nan
        second = network.forward_physical(physical, mask, old, ref, cutoff=40)['queries']
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_query_permutation_batching_and_infer_entrypoint():
    physical, mask, old, ref = inputs()
    R, N, _ = construct_views(physical, mask, old, ref)
    network, _ = build('SR-111', 3407)
    network.eval()
    r,n,m=map(torch.tensor,(R,N,mask))
    coordinates=torch.tensor([100,101,200,500,5000])
    with torch.no_grad():
        first=network(r,m,reference=n,query_records=coordinates)
        inverse=network(r,m,reference=n,query_records=coordinates.flip(0))
        batch=network(r.repeat(2,1,1,1,1),m.repeat(2,1,1,1),
                      reference=n.repeat(2,1,1,1,1),query_records=coordinates)
        state,anchor,theta,context=network.infer(r,m,reference=n)
    torch.testing.assert_close(first['queries'],inverse['queries'].flip(-1),atol=0,rtol=0)
    torch.testing.assert_close(first['queries'],batch['queries'][:1],atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(first['anchor'],anchor,atol=0,rtol=0)
    torch.testing.assert_close(first['queries'][:,0],anchor,atol=0,rtol=0)
    assert state.shape==(1,16)


def test_all_missing_nan_inputs_and_zero_supervision_denominators():
    from scripts.mamba_flow_fair_confirmation.train import batch_losses
    physical, mask, old, ref = inputs()
    mask[:]=False;physical[:]=np.nan
    R,N,_=construct_views(physical,mask,old,ref)
    network,_=build('SR-111',3407)
    output=network(torch.tensor(R),torch.tensor(mask),reference=torch.tensor(N))
    assert torch.isfinite(output['queries']).all()
    total,_,_=batch_losses(output,torch.zeros(1,128),torch.zeros(1,128,dtype=torch.bool),
        torch.zeros(1),torch.zeros(1,dtype=torch.bool),0,0)
    assert total.item()==0
