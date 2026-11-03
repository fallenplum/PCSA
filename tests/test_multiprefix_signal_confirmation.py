"""Finite synthetic acceptance only; no real data or optimizer updates."""
from copy import deepcopy
import inspect

import pytest
import torch

from scripts.multiprefix_signal_confirmation.model import (
    CUTOFFS, PooledPrefixAdapter, build,
)
from scripts.signal_only_4lodo_epo.model import SignalOnlyMamba, parameter_hash
from scripts.state_dynamics_shared_flow.model import build as legacy_build
from scripts.mamba_flow_fair_confirmation.train import batch_losses


@pytest.fixture(scope='module', autouse=True)
def bounded_cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def sample(batch=2):
    generator = torch.Generator().manual_seed(617)
    raw = torch.randn(batch, 100, 2, 150, 3, generator=generator)
    mask = torch.rand(batch, 100, 2, 150, generator=generator) > .15
    mask[:, 26:29] = False
    raw[~mask] = float('nan')
    return raw, mask


def nonzero_pooled_readout(model):
    # The formal constructor's zero readout is retained. Only this synthetic
    # identity test needs a nonzero correction to detect a bad time shift.
    with torch.no_grad():
        generator = torch.Generator().manual_seed(727)
        w = model.query_head.readout[-1].weight
        w.copy_(torch.randn(w.shape, dtype=w.dtype, generator=generator)*.01)


@pytest.mark.parametrize('seed', [42, 3407, 2024])
def test_exact_constructor_state_names_and_parameters(seed):
    pooled, meta = build('P-MULTI', seed)
    original, _ = legacy_build('C0', seed)
    assert list(pooled.state_dict()) == list(original.state_dict())
    assert list(dict(pooled.named_parameters())) == list(dict(original.named_parameters()))
    assert meta['initial_state_sha256'] == parameter_hash(original)
    assert meta['parameters'] == sum(p.numel() for p in original.parameters())
    assert pooled.fair_arm == 'B0-FAIR' and meta['new_trainable_parameters'] == 0
    observer, om = build('O-MULTI', seed)
    old_observer, old_meta = legacy_build('T-MULTI-U', seed, 'M')
    assert om['initial_state_sha256'] == old_meta['initial_state_sha256']
    for name, value in old_observer.state_dict().items():
        assert torch.equal(observer.state_dict()[name], value), name
    assert observer.generator_h is not observer.generator_f
    assert om['parameters'] == old_meta['parameters']


@pytest.mark.parametrize('training', [False, True])
def test_k100_nonzero_forward_input_and_parameter_gradients_equal(training):
    original = SignalOnlyMamba('B0', 42)
    nonzero_pooled_readout(original)
    adapted = PooledPrefixAdapter(42)
    adapted.load_state_dict(original.state_dict(), strict=True)
    original.train(training); adapted.train(training)
    raw, mask = sample()
    x = raw.clone().requires_grad_(); y = raw.clone().requires_grad_()
    torch.manual_seed(521)
    first = original(x, mask, return_context=True)
    torch.manual_seed(521)
    second = adapted(y, mask, cutoff=100, return_context=True)
    for key in ['queries', 'anchor']:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    assert set(first['context']) == set(second['context'])
    for name in first['context']:
        torch.testing.assert_close(first['context'][name], second['context'][name], rtol=0, atol=0)
    objective = lambda out: out['queries'].square().mean()+out['anchor'].square().mean()
    objective(first).backward(); objective(second).backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    for (name, a), (other, b) in zip(original.named_parameters(), adapted.named_parameters()):
        assert name == other
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


@pytest.mark.parametrize('cutoff', CUTOFFS)
def test_pooled_actual_origin_and_internal_query_are_exact(cutoff):
    net = PooledPrefixAdapter(3407).eval()
    nonzero_pooled_readout(net)
    raw, mask = sample(1)
    captured = []
    handle = net.query_head.register_forward_pre_hook(lambda module, args: captured.append(args[1].clone()))
    actual = torch.tensor([cutoff, 101, 5000])
    with torch.no_grad():
        out = net(raw, mask, query_records=actual, cutoff=cutoff)
    handle.remove()
    torch.testing.assert_close(captured[0], actual+100-cutoff, rtol=0, atol=0)
    torch.testing.assert_close(out['queries'][:, 0], out['anchor'], rtol=0, atol=0)
    assert captured[0][-1] == 5000+100-cutoff
    assert int(net.query_cycles[-1]) == 5000
    # Label values are indexed on actual provided records, never on internal
    # head coordinates. The registered future buffer remains unchanged.
    labels = torch.arange(1, 5001.)
    assert torch.equal(labels[net.query_cycles-1], net.query_cycles.float())


@pytest.mark.parametrize('arm', ['P-MULTI', 'O-MULTI'])
def test_permitted_prefix_boundary_and_unsupported_metadata(arm):
    net, _ = build(arm, 42); net.eval()
    if arm == 'P-MULTI': nonzero_pooled_readout(net)
    raw, mask = sample(1)
    with torch.no_grad():
        a = net(raw, mask, cutoff=40)
        changed = raw.clone(); changed[:, 40:] = float('nan')
        support = mask.clone(); support[:, 40:] = True
        b = net(changed, support, cutoff=40)
    torch.testing.assert_close(a['queries'], b['queries'], rtol=0, atol=0)
    torch.testing.assert_close(a['anchor'], b['anchor'], rtol=0, atol=0)
    with pytest.raises(TypeError):
        net(raw, mask, cutoff=40, soh100=torch.ones(1))
    with pytest.raises(TypeError):
        net(raw, mask, cutoff=40, dataset_id=torch.ones(1))


@pytest.mark.parametrize('arm', ['P-MULTI', 'O-MULTI'])
def test_missing_nan_and_invalid_query_contract(arm):
    net, _ = build(arm, 42); net.eval()
    raw, mask = sample(1)
    with torch.no_grad():
        assert torch.isfinite(net(raw, mask, cutoff=60)['queries']).all()
        empty = net(torch.full_like(raw, float('nan')), torch.zeros_like(mask), cutoff=60)
        assert torch.isfinite(empty['queries']).all() and torch.isfinite(empty['anchor']).all()
    bad = raw.clone(); bad[0, 0, 0, 0, 0] = float('nan')
    mask = mask.clone(); mask[0, 0, 0, 0] = True
    with pytest.raises(ValueError, match='FINITE_OBSERVED_PREFIX_VIQ_REQUIRED'):
        net(bad, mask, cutoff=60)
    with pytest.raises(ValueError):net(raw, mask, cutoff=50)
    finite = torch.nan_to_num(raw)
    with pytest.raises(ValueError):net(finite, mask, cutoff=60, query_records=[59, 101])
    with pytest.raises(ValueError):net(finite, mask, cutoff=60, query_records=[float('nan')])


def test_observer_guard_preserves_legacy_forward_and_gradients():
    old, _ = legacy_build('T-MULTI-U', 3407, 'M'); old.eval()
    new, _ = build('O-MULTI', 3407); new.eval()
    raw, mask = sample(1)
    a = old(raw, mask, cutoff=60); b = new(raw, mask, cutoff=60)
    torch.testing.assert_close(a['queries'], b['queries'], rtol=0, atol=0)
    torch.testing.assert_close(a['anchor'], b['anchor'], rtol=0, atol=0)
    a['queries'].square().mean().backward(); b['queries'].square().mean().backward()
    for (name, p), (other, q) in zip(old.named_parameters(), new.named_parameters()):
        assert name == other
        if p.grad is None: assert q.grad is None
        else:torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.parametrize('arm', ['P-MULTI', 'O-MULTI'])
def test_main_and_auxiliary_denominators_and_microbatch_gradients(arm):
    full, _ = build(arm, 2024); full = full.double().eval()
    if arm == 'P-MULTI':nonzero_pooled_readout(full)
    pieces = deepcopy(full)
    raw, mask = sample(); raw = raw.double()
    g = torch.Generator().manual_seed(218)
    target = torch.randn(2, 128, generator=g)
    observed = torch.rand(2, 128, generator=g) > .25
    target[~observed] = float('nan')
    main_mask = torch.tensor([True, False]); aux_mask = torch.tensor([False, True])
    main_y = torch.tensor([.7, float('nan')]); aux_y = torch.tensor([float('nan'), 1.1])
    qden = int(observed.sum()); aden = int(main_mask.sum()); auxden = int(aux_mask.sum())

    def objective(net, ix):
        main = net(raw[ix], mask[ix], cutoff=100)
        aux = net(raw[ix], mask[ix], cutoff=40)
        first = batch_losses(main, target[ix], observed[ix], main_y[ix], main_mask[ix], qden, aden)[0]
        second = batch_losses(aux, target[ix], observed[ix], aux_y[ix], aux_mask[ix], qden, auxden)[0]
        return first+.25*second

    loss = objective(full, slice(None)); loss.backward()
    subloss = sum(objective(pieces, slice(i, i+1)) for i in range(2)); subloss.backward()
    torch.testing.assert_close(loss, subloss, atol=5e-7, rtol=1e-6)
    for (name, p), (other, q) in zip(full.named_parameters(), pieces.named_parameters()):
        assert name == other
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all(), name
            torch.testing.assert_close(p.grad, q.grad, atol=2e-8, rtol=3e-6)


def test_no_metadata_or_parameter_extension_in_pooled_signature():
    signature = inspect.signature(PooledPrefixAdapter.forward)
    assert list(signature.parameters) == ['self', 'raw', 'point_mask', 'query_records', 'cutoff', 'return_context']
    assert set(build('P-MULTI', 42)[0].state_dict()) == set(SignalOnlyMamba('B0', 42).state_dict())
