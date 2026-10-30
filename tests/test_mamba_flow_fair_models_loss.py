"""Synthetic model/scale tests; no observed cells or optimizer updates."""
from __future__ import annotations

import gc
import inspect

import pytest
import torch

from scripts.mamba_flow_fair_confirmation import models as m
from scripts.signal_only_4lodo_epo import model as old_mamba
from scripts.viq4lodo_baselines_attribution import adapters as old_baselines


@pytest.fixture(scope='module', params=m.ARMS)
def network(request):
    torch.set_num_threads(2)
    arm = request.param
    original_arm = m.original_arm(arm)
    old_build = old_mamba.build if original_arm == 'B0' else old_baselines.build
    original, old_metadata = old_build(original_arm, seed=42, device='cpu')
    expected = {'state': old_baselines.state_hash(original.state_dict()),
        'class': type(original), 'keys': tuple(original.state_dict()),
        'parameters': sum(p.numel() for p in original.parameters())}
    del original
    gc.collect()
    model, metadata = m.build(arm, seed=42, device='cpu')
    yield model, metadata, expected
    model.zero_grad(set_to_none=True)
    del model
    gc.collect()


def signals():
    random = torch.Generator().manual_seed(20261030)
    raw = torch.randn(1, 100, 2, 150, 3, generator=random)
    mask = torch.ones(raw.shape[:-1], dtype=torch.bool)
    return raw, mask


def test_original_architecture_and_initialization_are_unchanged(network):
    model, metadata, expected = network
    assert type(model) is expected['class']
    assert tuple(model.state_dict()) == expected['keys']
    assert old_baselines.state_hash(model.state_dict()) == expected['state']
    assert metadata['initial_state_sha256'] == expected['state']
    assert metadata['original_initial_state_sha256'] == expected['state']
    assert metadata['parameters'] == expected['parameters']
    assert model.fair_arm == metadata['arm']
    assert not metadata['model_is_wrapper']


def test_forward_exposes_no_labels_or_metadata(network):
    model, metadata, _ = network
    names = set(inspect.signature(model.forward).parameters)
    assert {'raw', 'point_mask'} <= names
    assert not names & {'soh', 'soh100', 'target', 'target_encoded', 'domains',
        'ids', 'nominal_capacity', 'future_length', 'EOL', 'temperature'}
    assert metadata['output_scale'] == 'encoded=(native-0.8)/0.2'
    assert metadata['public_anchor_loss_scale'] == 'encoded'
    assert metadata['future_query_loss_scale'] == 'encoded'
    assert metadata['public_anchor_weight'] == 1.


def test_original_n100_and_query_coordinates(network):
    model, metadata, _ = network
    model.eval()
    raw, mask = signals()
    with torch.no_grad():
        if model.fair_arm == 'B0-FAIR':
            result = model(raw=raw, point_mask=mask,
                query_cycles=torch.tensor([100, 101, 5000]))
            assert torch.equal(result['queries'][:, 0], result['anchor'])
            assert 'prediction' not in result
        else:
            result = model(raw=raw, point_mask=mask)
            query = torch.tensor(old_baselines.QUERY_RECORDS) - 1
            assert torch.equal(result['queries'], result['prediction'][:, query])
            assert torch.equal(result['anchor'], result['prediction'][:, 99])
            assert result['prediction'].shape == (1, 5000)


def test_observed_viq_affects_output_and_has_finite_gradient(network):
    model, _, _ = network
    model.eval()
    raw, mask = signals()
    changed = raw.clone()
    changed[:, 1:7, 0, 20:70, 0] += 2.
    with torch.no_grad():
        before = model(raw=raw, point_mask=mask)['queries']
        after = model(raw=changed, point_mask=mask)['queries']
    assert (before-after).abs().max() > 1e-7
    model.zero_grad(set_to_none=True)
    output = model(raw=raw, point_mask=mask)
    loss = output['queries'].square().mean() + output['anchor'].square().mean()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    model.zero_grad(set_to_none=True)


def test_missing_point_payload_is_not_an_input_signal(network):
    model, _, _ = network
    model.eval()
    raw, mask = signals()
    mask[:, :2] = False
    mask[:, 9, 1, 40:80] = False
    poisoned = raw.clone()
    poisoned[~mask] = float('nan')
    with torch.no_grad():
        normal = model(raw=raw, point_mask=mask)
        missing = model(raw=poisoned, point_mask=mask)
    assert torch.equal(normal['queries'], missing['queries'])
    assert torch.equal(normal['anchor'], missing['anchor'])


def test_only_three_registered_methods():
    for forbidden in ('B1-FAIR', 'B3-FAIR', 'B4-FAIR', 'EPO', 'CPTransformer'):
        with pytest.raises(ValueError, match='ONLY_THREE_REGISTERED'):
            m.build(forbidden)


def losses(*args):
    # Import the runner's actual operator, rather than reimplementing it here.
    from scripts.mamba_flow_fair_confirmation.train import batch_losses
    return batch_losses(*args)


def test_native_error_point02_is_encoded_point1_for_both_loss_terms():
    dtype = torch.float32
    target_native = torch.tensor([[.9]], dtype=dtype)
    predicted_native = torch.tensor([[.92]], dtype=dtype)
    target_encoded = (target_native-.8)/.2
    predicted_encoded = ((predicted_native-.8)/.2).requires_grad_()
    anchor = predicted_encoded[:, 0].detach().clone().requires_grad_()
    target_anchor = target_encoded[:, 0]
    mask = torch.ones_like(target_encoded, dtype=torch.bool)
    loss, qsum, asum = losses({'queries':predicted_encoded, 'anchor':anchor},
        target_encoded, mask, target_anchor, mask[:, 0], 1, 1)
    assert torch.allclose(predicted_encoded-target_encoded, torch.tensor([[.1]]), atol=1e-6)
    assert qsum.item() == pytest.approx(.01, abs=1e-6)
    assert asum.item() == pytest.approx(.01, abs=1e-6)
    assert loss.item() == pytest.approx(.02, abs=2e-6)
    native_sum = (predicted_native-target_native).square().sum()*2
    assert loss.item() == pytest.approx((25*native_sum).item(), abs=2e-6)
    loss.backward()
    assert predicted_encoded.grad.item() == pytest.approx(.2, abs=1e-5)
    assert anchor.grad.item() == pytest.approx(.2, abs=1e-5)


def test_public_anchor_has_equal_encoded_weight_to_future():
    q = torch.tensor([[.1]], requires_grad=True)
    anchor = torch.tensor([.1], requires_grad=True)
    loss, qsum, asum = losses({'queries':q,'anchor':anchor}, torch.zeros_like(q),
        torch.ones_like(q,dtype=torch.bool), torch.zeros_like(anchor),
        torch.ones_like(anchor,dtype=torch.bool), 1, 1)
    assert torch.equal(qsum, asum)
    assert loss.item() == pytest.approx(.02, abs=1e-7)
    loss.backward()
    assert torch.equal(q.grad[:, 0], anchor.grad)


def test_masked_nan_targets_and_predictions_do_not_poison_gradients():
    q = torch.tensor([[.2, float('nan')], [float('nan'), -.1]], requires_grad=True)
    y = torch.tensor([[.1, float('nan')], [float('nan'), -.2]])
    mask = torch.tensor([[True,False],[False,True]])
    anchor = torch.tensor([.3, float('nan')], requires_grad=True)
    anchor_target = torch.tensor([.2,float('nan')])
    anchor_mask = torch.tensor([True,False])
    loss, qs, ass = losses({'queries':q,'anchor':anchor}, y, mask,
        anchor_target, anchor_mask, 2, 1)
    assert torch.isfinite(loss) and loss.item() == pytest.approx(.02, abs=1e-7)
    loss.backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(anchor.grad).all()
    assert not q.grad[~mask].any() and anchor.grad[1] == 0


def test_all_missing_anchor_is_zero_and_does_not_remove_future_supervision():
    q = torch.tensor([[.2]], requires_grad=True)
    anchor = torch.tensor([float('nan')], requires_grad=True)
    loss, qs, ass = losses({'queries':q,'anchor':anchor}, torch.zeros_like(q),
        torch.ones_like(q,dtype=torch.bool), torch.full_like(anchor,float('nan')),
        torch.zeros_like(anchor,dtype=torch.bool),1,0)
    assert loss.item() == pytest.approx(.04, abs=1e-7)
    assert ass.item() == 0
    loss.backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(anchor.grad).all()
    assert not anchor.grad.any()


def test_empty_public_support_gives_finite_differentiable_zero():
    q = torch.full((2,3),float('nan'),requires_grad=True)
    anchor = torch.full((2,),float('nan'),requires_grad=True)
    loss, _, _ = losses({'queries':q,'anchor':anchor}, torch.full_like(q,float('nan')),
        torch.zeros_like(q,dtype=torch.bool),torch.full_like(anchor,float('nan')),
        torch.zeros_like(anchor,dtype=torch.bool),0,0)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(q.grad).all() and not q.grad.any()
    assert torch.isfinite(anchor.grad).all() and not anchor.grad.any()


def test_effective_batch_microbatch_loss_and_gradient_are_equivalent():
    generator = torch.Generator().manual_seed(83)
    q0, y = torch.randn(7,5,generator=generator), torch.randn(7,5,generator=generator)
    a0, ay = torch.randn(7,generator=generator), torch.randn(7,generator=generator)
    qm = torch.rand(7,5,generator=generator) > .35
    am = torch.tensor([True,False,True,False,False,True,False])
    y[~qm], ay[~am] = float('nan'), float('nan')
    qden, aden = int(qm.sum()), int(am.sum())
    q, anchor = q0.clone().requires_grad_(), a0.clone().requires_grad_()
    full, _, _ = losses({'queries':q,'anchor':anchor},y,qm,ay,am,qden,aden)
    full.backward()
    full_q_grad, full_a_grad = q.grad.clone(), anchor.grad.clone()
    mq, ma = q0.clone().requires_grad_(), a0.clone().requires_grad_()
    accumulated = mq.new_zeros(())
    # A 2/2/2/1 split exercises a real, smaller tail microbatch.
    for start in range(0,7,2):
        ix = slice(start,start+2)
        part, _, _ = losses({'queries':mq[ix],'anchor':ma[ix]}, y[ix], qm[ix],
            ay[ix],am[ix],qden,aden)
        accumulated = accumulated + part
    accumulated.backward()
    assert torch.allclose(accumulated,full,atol=1e-6,rtol=1e-6)
    assert torch.allclose(mq.grad,full_q_grad,atol=1e-7,rtol=1e-6)
    assert torch.allclose(ma.grad,full_a_grad,atol=1e-7,rtol=1e-6)
