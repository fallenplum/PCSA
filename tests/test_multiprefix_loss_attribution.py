"""Bounded synthetic acceptance; no dataset read or optimizer update."""
from copy import deepcopy

import pytest
import torch

from scripts.multiprefix_loss_attribution.losses import (
    AUXILIARY_WEIGHT, NEW_ARMS, auxiliary_loss,
)
from scripts.multiprefix_signal_confirmation.model import build
from scripts.state_dynamics_shared_flow.model import build as legacy_build
from scripts.mamba_flow_fair_confirmation.train import batch_losses


@pytest.fixture(scope='module', autouse=True)
def bounded_cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def sample(batch=1):
    generator = torch.Generator().manual_seed(1121)
    raw = torch.randn(batch, 100, 2, 150, 3, generator=generator)
    mask = torch.rand(batch, 100, 2, 150, generator=generator) > .15
    mask[:, 23:25] = False
    raw[~mask] = float('nan')
    return raw, mask


class Forbidden:
    """An inactive argument must not even be inspected for shape/type/content."""
    def __getattribute__(self, name):
        raise AssertionError('INACTIVE_LABEL_OR_MASK_WAS_ACCESSED')


class SelectedOutput(dict):
    def __init__(self, key, tensor):
        super().__init__({key: tensor})
        self.allowed = key

    def __getitem__(self, key):
        if key != self.allowed:
            raise AssertionError('INACTIVE_OUTPUT_WAS_ACCESSED')
        return super().__getitem__(key)


@pytest.mark.parametrize('seed', [3407, 2024])
def test_unchanged_builder_same_seed_initialization_for_all_loss_arms(seed):
    reference, old_meta = legacy_build('T-MULTI-U', seed, 'M')
    original_names = list(reference.state_dict())
    for arm in NEW_ARMS:
        # Arm dispatch selects a loss only; the required network builder keeps
        # its literal O-MULTI identity and the original seed for every arm.
        network, meta = build('O-MULTI', seed)
        assert meta['initial_state_sha256'] == old_meta['initial_state_sha256'], arm
        assert meta['new_trainable_parameters'] == 0
        assert meta['parameters'] == old_meta['parameters'] == 100533
        assert list(network.state_dict()) == original_names
        assert network.r == 16 and network.shared is False
        for name, value in reference.state_dict().items():
            assert torch.equal(network.state_dict()[name], value), (arm, name)


def test_k100_exact_old_forward_and_all_short_cutoffs_exclude_later_input():
    original, _ = legacy_build('T-MULTI-U', 3407, 'M')
    model, _ = build('O-MULTI', 3407)
    original.eval(); model.eval()
    raw, mask = sample()
    with torch.no_grad():
        a, b = original(raw, mask), model(raw, mask, cutoff=100)
        for key in ('queries', 'anchor'):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for cutoff in (40, 60, 80):
            first = model(raw, mask, cutoff=cutoff)
            changed, changed_mask = raw.clone(), mask.clone()
            changed[:, cutoff:] = float('nan')
            changed_mask[:, cutoff:] = True
            second = model(changed, changed_mask, cutoff=cutoff)
            for key in ('queries', 'anchor'):
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
            at_origin = model(raw, mask, cutoff=cutoff, query_records=[cutoff, 101, 5000])
            torch.testing.assert_close(at_origin['queries'][:, 0], at_origin['anchor'], rtol=0, atol=0)
    assert torch.equal(model.query_records, torch.linspace(101., 5000., 128,
                                                           dtype=torch.float64).round().long())


def test_future_only_never_reads_auxiliary_anchor_and_preserves_gradients():
    output = torch.tensor([[.3, .7], [.4, .9]], requires_grad=True)
    future_y = torch.tensor([[.2, .4], [.1, float('nan')]])
    mask = torch.tensor([[True, True], [True, False]])
    common = dict(future_targets=future_y, future_mask=mask, query_denominator=3)
    first, parts = auxiliary_loss('O-AUX-FUTURE', SelectedOutput('queries', output),
        **common, anchor_targets=Forbidden(), anchor_mask=Forbidden(), anchor_denominator=Forbidden())
    gradient = torch.autograd.grad(first, output)[0]
    second, _ = auxiliary_loss('O-AUX-FUTURE', SelectedOutput('queries', output),
        **common, anchor_targets=torch.tensor([1000., -1000.]),
        anchor_mask=torch.tensor([True, True]), anchor_denominator=2)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(gradient, torch.autograd.grad(second, output)[0], rtol=0, atol=0)
    assert parts['anchor'] is parts['anchor_sum'] is None
    assert parts['future_selected'] and not parts['anchor_selected']


def test_anchor_only_never_reads_auxiliary_future_and_preserves_gradients():
    output = torch.tensor([.3, .7], requires_grad=True)
    truth, mask = torch.tensor([.1, float('nan')]), torch.tensor([True, False])
    first, parts = auxiliary_loss('O-AUX-ANCHOR', SelectedOutput('anchor', output),
        anchor_targets=truth, anchor_mask=mask, anchor_denominator=1,
        future_targets=Forbidden(), future_mask=Forbidden(), query_denominator=Forbidden())
    gradient = torch.autograd.grad(first, output)[0]
    second, _ = auxiliary_loss('O-AUX-ANCHOR', SelectedOutput('anchor', output),
        anchor_targets=truth, anchor_mask=mask, anchor_denominator=1,
        future_targets=torch.full((2, 128), 1e6),
        future_mask=torch.ones(2, 128, dtype=torch.bool), query_denominator=256)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(gradient, torch.autograd.grad(second, output)[0], rtol=0, atol=0)
    assert parts['future'] is parts['future_sum'] is None
    assert parts['anchor_selected'] and not parts['future_selected']


def test_main_y100_and_future_supervision_remain_in_both_one_component_arms():
    q = torch.tensor([[.3, .6]], requires_grad=True)
    a = torch.tensor([.2], requires_grad=True)
    out = dict(queries=q, anchor=a)
    y, mask = torch.zeros_like(q), torch.ones_like(q, dtype=torch.bool)
    amask = torch.tensor([True])
    base = batch_losses(out, y, mask, torch.tensor([.5]), amask, 2, 1)[0]
    change_anchor = batch_losses(out, y, mask, torch.tensor([2.]), amask, 2, 1)[0]
    change_future = batch_losses(out, y+2., mask, torch.tensor([.5]), amask, 2, 1)[0]
    f_aux = auxiliary_loss('O-AUX-FUTURE', out, future_targets=y,
                           future_mask=mask, query_denominator=2)[0]
    a_aux = auxiliary_loss('O-AUX-ANCHOR', out, anchor_targets=torch.tensor([.5]),
                           anchor_mask=amask, anchor_denominator=1)[0]
    assert not torch.equal(base+f_aux, change_anchor+f_aux)
    assert not torch.equal(base+a_aux, change_future+a_aux)
    assert torch.autograd.grad(base+f_aux, a, retain_graph=True)[0].abs().sum() > 0
    assert torch.autograd.grad(base+a_aux, q)[0].abs().sum() > 0


def test_real_model_future_path_still_trains_anchor_without_auxiliary_yk():
    model, _ = build('O-MULTI', 2024); model.eval()
    raw, mask = sample()
    output = model(raw, mask, cutoff=40)
    loss, _ = auxiliary_loss('O-AUX-FUTURE', output,
        future_targets=torch.ones_like(output['queries']),
        future_mask=torch.ones_like(output['queries'], dtype=torch.bool), query_denominator=128,
        anchor_targets=Forbidden(), anchor_mask=Forbidden(), anchor_denominator=Forbidden())
    gradient = torch.autograd.grad(loss, model.anchor_head[-1].bias)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_real_model_anchor_loss_reaches_state_encoder_and_gain():
    model, _ = build('O-MULTI', 2024); model.eval()
    raw, mask = sample()
    output = model(raw, mask, cutoff=60)
    loss, _ = auxiliary_loss('O-AUX-ANCHOR', output,
        anchor_targets=torch.ones_like(output['anchor']),
        anchor_mask=torch.ones_like(output['anchor'], dtype=torch.bool), anchor_denominator=1,
        future_targets=Forbidden(), future_mask=Forbidden(), query_denominator=Forbidden())
    loss.backward()
    groups = (model.measurement.parameters(), model.gain.parameters(),
              model.condition_pool.parameters(), model.generator_h.parameters(),
              model.cycle_projection.parameters())
    for parameters in groups:
        gradients = [p.grad for p in parameters if p.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0
    assert all(p.grad is None for p in model.generator_f.parameters())


def test_repeat100_is_second_stochastic_forward_and_eval_is_identical():
    model, _ = build('O-MULTI', 3407)
    raw, mask = sample()
    calls = []
    handle = model.register_forward_hook(lambda *args: calls.append(1))
    model.train(); torch.manual_seed(728)
    main, repeat = model(raw, mask, cutoff=100), model(raw, mask, cutoff=100)
    assert len(calls) == 2 and main['queries'] is not repeat['queries']
    assert not torch.equal(main['queries'], repeat['queries'])
    target, valid = torch.ones_like(main['queries']), torch.ones_like(main['queries'], dtype=torch.bool)
    atarget, amask = torch.ones_like(main['anchor']), torch.ones_like(main['anchor'], dtype=torch.bool)
    common = dict(future_targets=target, future_mask=valid, anchor_targets=atarget,
                  anchor_mask=amask, query_denominator=128, anchor_denominator=1)
    auxiliary, _ = auxiliary_loss('O-REPEAT100', repeat, **common)
    shortcut, _ = auxiliary_loss('O-REPEAT100', main, **common)
    assert not torch.equal(auxiliary, shortcut)
    model.eval()
    with torch.no_grad():
        first, second = model(raw, mask, cutoff=100), model(raw, mask, cutoff=100)
    for key in ('queries', 'anchor'):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    handle.remove()


@pytest.mark.parametrize('arm', ['O-BOTH', 'O-REPEAT100'])
def test_both_components_exactly_match_existing_encoded_objective(arm):
    generator = torch.Generator().manual_seed(143)
    q, a = torch.randn(3, 128, generator=generator), torch.randn(3, generator=generator)
    qm = torch.rand(3, 128, generator=generator) > .3
    am = torch.tensor([True, False, True])
    y, ay = torch.randn(3, 128, generator=generator), torch.tensor([.1, float('nan'), .9])
    q[~qm] = y[~qm] = float('nan'); a[~am] = float('nan')
    out = dict(queries=q, anchor=a)
    expected, qsum, asum = batch_losses(out, y, qm, ay, am, int(qm.sum()), 2)
    actual, parts = auxiliary_loss(arm, out, future_targets=y, future_mask=qm,
        anchor_targets=ay, anchor_mask=am, query_denominator=int(qm.sum()), anchor_denominator=2)
    torch.testing.assert_close(actual, AUXILIARY_WEIGHT*expected, rtol=0, atol=0)
    torch.testing.assert_close(parts['future_sum'], qsum, rtol=0, atol=0)
    torch.testing.assert_close(parts['anchor_sum'], asum, rtol=0, atol=0)


@pytest.mark.parametrize('arm,key,shape', [
    ('O-AUX-FUTURE', 'queries', (2, 128)), ('O-AUX-ANCHOR', 'anchor', (2,))])
def test_all_missing_component_is_differentiable_zero(arm, key, shape):
    prediction = torch.full(shape, float('nan'), requires_grad=True)
    truth, mask = torch.full(shape, float('nan')), torch.zeros(shape, dtype=torch.bool)
    args = (dict(future_targets=truth, future_mask=mask, query_denominator=0)
            if key == 'queries' else dict(anchor_targets=truth, anchor_mask=mask, anchor_denominator=0))
    loss, _ = auxiliary_loss(arm, SelectedOutput(key, prediction), **args)
    assert loss.requires_grad and float(loss) == 0.
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction), rtol=0, atol=0)


@pytest.mark.parametrize('arm', NEW_ARMS)
def test_effective_batch_denominators_and_microbatch_gradients(arm):
    generator = torch.Generator().manual_seed(671)
    whole = torch.nn.Linear(3, 129).double()
    with torch.no_grad():
        for p in whole.parameters():
            p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype)*.1)
    pieces = deepcopy(whole)
    x = torch.randn(4, 3, generator=generator, dtype=torch.float64)
    future = torch.randn(4, 128, generator=generator)
    qmask = torch.rand(4, 128, generator=generator) > .35
    amask = torch.tensor([False, True, False, True])
    anchor = torch.tensor([float('nan'), .1, float('nan'), .8])
    future[~qmask] = float('nan')
    qden, aden = int(qmask.sum()), int(amask.sum())

    def objective(model, ix):
        output = model(x[ix])
        return auxiliary_loss(arm, dict(queries=output[:, :128], anchor=output[:, 128]),
            future_targets=future[ix], future_mask=qmask[ix], anchor_targets=anchor[ix],
            anchor_mask=amask[ix], query_denominator=qden, anchor_denominator=aden)[0]

    full_loss = objective(whole, slice(None)); full_loss.backward()
    split_loss = sum(objective(pieces, slice(i, i+1)) for i in range(4)); split_loss.backward()
    torch.testing.assert_close(full_loss, split_loss, rtol=2e-7, atol=2e-8)
    for p, q in zip(whole.parameters(), pieces.parameters()):
        assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-7, atol=2e-8)


def test_invalid_arm_mask_or_denominator_fail_closed():
    output = dict(anchor=torch.ones(1, requires_grad=True))
    with pytest.raises(ValueError, match='REGISTERED_AUXILIARY_LOSS_ARM_REQUIRED'):
        auxiliary_loss('O-NONE', output)
    with pytest.raises(TypeError, match='BOOLEAN_MASK'):
        auxiliary_loss('O-AUX-ANCHOR', output, anchor_targets=torch.ones(1),
                       anchor_mask=torch.ones(1), anchor_denominator=1)
    with pytest.raises(ValueError, match='NONNEGATIVE'):
        auxiliary_loss('O-AUX-ANCHOR', output, anchor_targets=torch.ones(1),
                       anchor_mask=torch.ones(1, dtype=torch.bool), anchor_denominator=-1)


def test_observed_nan_remains_nonfinite_for_common_training_guard():
    loss, _ = auxiliary_loss('O-AUX-ANCHOR', dict(anchor=torch.tensor([.1])),
        anchor_targets=torch.tensor([float('nan')]), anchor_mask=torch.tensor([True]), anchor_denominator=1)
    assert not torch.isfinite(loss)


def test_training_initializer_three_arms_same_seed_exactly_equal(monkeypatch):
    from scripts.multiprefix_loss_attribution import train
    # This checks the actual initializer across arms in the current runtime.
    # Server initialization authentication is a separate frozen-lock P0 check.
    synthetic_report = train.c.REPORT/'SYNTHETIC_INITIALIZER_NO_LOCK'
    assert not (synthetic_report/'EXPERIMENT_LOCK.json').exists()
    monkeypatch.setattr(train.c, 'REPORT', synthetic_report)
    for seed in (3407, 2024):
        reference, reference_meta = train.initialized_model(dict(arm=NEW_ARMS[0], seed=seed))
        for arm in NEW_ARMS[1:]:
            network, meta = train.initialized_model(dict(arm=arm, seed=seed))
            assert meta['loss_arm'] == arm and meta['builder_arm'] == 'O-MULTI'
            assert meta['new_parameters'] == 0
            assert meta['initial_state_sha256'] == reference_meta['initial_state_sha256']
            assert list(network.state_dict()) == list(reference.state_dict())
            for name, value in reference.state_dict().items():
                assert torch.equal(network.state_dict()[name], value), (seed, arm, name)


def test_training_microbatch_future_and_anchor_call_order_and_accumulated_gradient():
    from scripts.multiprefix_loss_attribution.train import microbatch_objective
    raw, mask = sample()
    truth, valid = torch.ones(1, 128), torch.ones(1, 128, dtype=torch.bool)
    anchor, anchor_mask = torch.ones(1), torch.ones(1, dtype=torch.bool)
    for arm in ('O-AUX-FUTURE', 'O-AUX-ANCHOR'):
        model, _ = build('O-MULTI', 2024); model.train()
        cutoffs, outputs = [], []
        before = model.register_forward_pre_hook(
            lambda module, args, kwargs: cutoffs.append(kwargs.get('cutoff', 100)), with_kwargs=True)
        after = model.register_forward_hook(lambda module, args, output: outputs.append(output))
        extra_anchor = (dict(auxiliary_anchor_targets=Forbidden(), auxiliary_anchor_mask=Forbidden(),
                             auxiliary_anchor_denominator=Forbidden()) if arm == 'O-AUX-FUTURE' else
                        dict(auxiliary_anchor_targets=torch.tensor([.7]), auxiliary_anchor_mask=anchor_mask,
                             auxiliary_anchor_denominator=1))
        try:
            torch.manual_seed(411)
            actual, parts = microbatch_objective(model, arm, dict(raw=raw, point_mask=mask),
                truth, valid, anchor, anchor_mask, 128, 1, 60, **extra_anchor)
        finally:
            before.remove(); after.remove()
        assert cutoffs == [100, 60] and len(outputs) == 2
        assert outputs[0]['queries'] is not outputs[1]['queries']
        main = batch_losses(outputs[0], truth, valid, anchor, anchor_mask, 128, 1)[0]
        if arm == 'O-AUX-FUTURE':
            extra = auxiliary_loss(arm, outputs[1], future_targets=truth,
                                   future_mask=valid, query_denominator=128)[0]
            assert parts['auxiliary_anchor'] is None and parts['auxiliary_future'] is not None
        else:
            extra = auxiliary_loss(arm, outputs[1], anchor_targets=torch.tensor([.7]),
                                   anchor_mask=anchor_mask, anchor_denominator=1)[0]
            assert parts['auxiliary_future'] is None and parts['auxiliary_anchor'] is not None
        torch.testing.assert_close(actual, main+extra, rtol=0, atol=0)
        parameter = model.anchor_head[-1].bias
        main_gradient = torch.autograd.grad(main, parameter, retain_graph=True)[0]
        extra_gradient = torch.autograd.grad(extra, parameter, retain_graph=True)[0]
        actual_gradient = torch.autograd.grad(actual, parameter)[0]
        assert main_gradient.abs().sum() > 0 and extra_gradient.abs().sum() > 0
        torch.testing.assert_close(actual_gradient, main_gradient+extra_gradient, rtol=1e-6, atol=1e-7)


def test_training_microbatch_repeat100_uses_independent_forward_not_rescaled_main():
    from scripts.multiprefix_loss_attribution.train import microbatch_objective
    model, _ = build('O-MULTI', 3407); model.train()
    raw, mask = sample()
    truth, valid = torch.ones(1, 128), torch.ones(1, 128, dtype=torch.bool)
    anchor, anchor_mask = torch.ones(1), torch.ones(1, dtype=torch.bool)
    cutoffs, outputs = [], []
    before = model.register_forward_pre_hook(
        lambda module, args, kwargs: cutoffs.append(kwargs.get('cutoff', 100)), with_kwargs=True)
    after = model.register_forward_hook(lambda module, args, output: outputs.append(output))
    try:
        torch.manual_seed(728)
        actual, parts = microbatch_objective(model, 'O-REPEAT100', dict(raw=raw, point_mask=mask),
            truth, valid, anchor, anchor_mask, 128, 1, 100,
            auxiliary_anchor_targets=Forbidden(), auxiliary_anchor_mask=Forbidden(),
            auxiliary_anchor_denominator=Forbidden())
    finally:
        before.remove(); after.remove()
    assert cutoffs == [100, 100] and len(outputs) == 2
    assert outputs[0]['queries'] is not outputs[1]['queries']
    assert not torch.equal(outputs[0]['queries'], outputs[1]['queries'])
    main = batch_losses(outputs[0], truth, valid, anchor, anchor_mask, 128, 1)[0]
    extra = .25*batch_losses(outputs[1], truth, valid, anchor, anchor_mask, 128, 1)[0]
    torch.testing.assert_close(actual, main+extra, rtol=0, atol=0)
    torch.testing.assert_close(parts['auxiliary'], extra, rtol=0, atol=0)
    assert not torch.equal(actual, 1.25*main)
    parameter = model.anchor_head[-1].bias
    main_gradient = torch.autograd.grad(main, parameter, retain_graph=True)[0]
    extra_gradient = torch.autograd.grad(extra, parameter, retain_graph=True)[0]
    actual_gradient = torch.autograd.grad(actual, parameter)[0]
    torch.testing.assert_close(actual_gradient, main_gradient+extra_gradient, rtol=1e-6, atol=1e-7)
    assert not torch.allclose(actual_gradient, 1.25*main_gradient, rtol=1e-6, atol=1e-7)
