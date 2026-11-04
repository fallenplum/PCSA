"""Finite synthetic interface acceptance with zero optimizer updates."""
from copy import deepcopy
from pathlib import Path
import inspect
import json
import tempfile

import pytest
import torch

from scripts.common_flow_state_encoder_factorial.losses import both_auxiliary
from scripts.common_flow_state_encoder_factorial import model as registered_model
from scripts.common_flow_state_encoder_factorial.model import ARMS, PooledStateDynamicsFlow, build, flow
from scripts.mamba_flow_fair_confirmation.train import batch_losses
from scripts.multiprefix_signal_confirmation.model import build as original_build
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.state_dynamics_shared_flow.model import AttentionBlock, StateDynamicsFlow


@pytest.fixture(scope='module', autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def sample(batch=1):
    generator = torch.Generator().manual_seed(249)
    raw = .03*torch.randn(batch, 100, 2, 150, 3, generator=generator)
    mask = torch.rand(batch, 100, 2, 150, generator=generator) > .1
    mask[:, 13:16] = False
    raw[~mask] = float('nan')
    return raw, mask


def observer_reference(arm, seed):
    if arm == 'OM16':
        model = original_build('O-MULTI', seed)[0]
    else:
        model = StateDynamicsFlow(backbone='A', shared=False, r=16, seed=seed)
    registered_model.restore_canonical_initializer(model, arm[1], seed)
    return model


@pytest.fixture
def synthetic_canonical(monkeypatch):
    scratch = registered_model.ROOT/'.cache/common_flow_state_encoder_factorial_synthetic_initializers'
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='case_', dir=scratch) as temporary:
        directory = Path(temporary).resolve()
        assert directory.is_relative_to(scratch.resolve())
        entries = {}
        source_hashes = {relative: registered_model._sha256(registered_model.ROOT/relative)
                         for relative in registered_model.REQUIRED_SOURCE_FILES}
        for backbone in ('M', 'A'):
            for seed in (3407, 2024):
                literal = StateDynamicsFlow(backbone=backbone, shared=False, r=16, seed=seed)
                path = directory/f'{backbone}_seed{seed}.pt'
                torch.save(dict(format='pcsa_untrained_state_dynamics_v1', model=literal.state_dict(),
                    backbone=backbone, seed=seed, shared=False, r=16, untrained=True), path)
                entries[f'{backbone}/{seed}'] = dict(file=path.name,
                    archive_sha256=registered_model._sha256(path), parameter_hash=parameter_hash(literal),
                    source_code_sha256=source_hashes,
                    source_environment=dict(torch=str(torch.__version__), platform='synthetic', device='cpu'))
        manifest = dict(format=registered_model.CANONICAL_FORMAT,
            status='AUTHENTICATED_UNTRAINED_CPU_INITIALIZERS', entries=entries)
        (directory/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        monkeypatch.setattr(registered_model, 'CANONICAL_DIRECTORY', directory)
        yield directory, manifest


@pytest.mark.parametrize('arm', ['OM16', 'OA16'])
def test_observer_parameters_buffers_and_parent_implementation_match_original(arm):
    for seed in (3407, 2024):
        model, metadata = build(arm, seed)
        reference = observer_reference(arm, seed)
        assert type(model) is StateDynamicsFlow
        assert model.forward.__func__ is reference.forward.__func__
        assert model.infer.__func__ is reference.infer.__func__
        assert list(model.state_dict()) == list(reference.state_dict())
        for name, value in reference.state_dict().items():
            assert torch.equal(model.state_dict()[name], value), (arm, seed, name)
        assert metadata['initial_state_sha256'] == parameter_hash(reference)
        assert model.generator_h is not model.generator_f
        for name, value in model.generator_h.state_dict().items():
            assert torch.equal(model.generator_f.state_dict()[name], value)
        json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize('observer,pooled', [('OM16', 'PM16'), ('OA16', 'PA16')])
def test_pooled_removes_observer_modules_and_preserves_all_common_initial_values(observer, pooled):
    removed = ('generator_h.', 'measurement.', 'gain.')
    for seed in (3407, 2024):
        original, om = build(observer, seed)
        model, pm = build(pooled, seed)
        assert isinstance(model, PooledStateDynamicsFlow)
        assert model.forward.__func__ is StateDynamicsFlow.forward
        assert not any(hasattr(model, name) for name in ('generator_h', 'measurement', 'gain'))
        common = {name: value for name, value in original.state_dict().items()
                  if not name.startswith(removed)}
        assert set(model.state_dict()) == set(common) | {
            'state_projection.0.weight', 'state_projection.0.bias',
            'state_projection.2.weight', 'state_projection.2.bias'}
        for name, value in common.items():
            assert torch.equal(model.state_dict()[name], value), (pooled, seed, name)
        assert om['state_estimator_parameters'] == 5824
        assert pm['state_estimator_parameters'] == 5816
        assert pm['parameters'] == om['parameters']-8
        assert pm['active_parameters'] == pm['parameters']
        assert model.state_projection[0].in_features == 128
        assert model.state_projection[0].out_features == model.state_projection[2].in_features == 40
        assert model.state_projection[2].out_features == 16
        assert model.decoder[0].in_features == 16 and model.anchor_head[0].in_features == 32


def test_all_builders_preserve_global_rng_and_same_local_and_common_initial_values():
    for seed in (3407, 2024):
        networks = []
        for arm in ARMS:
            torch.manual_seed(714)
            before = torch.random.get_rng_state().clone()
            model, metadata = build(arm, seed)
            assert torch.equal(before, torch.random.get_rng_state()), arm
            json.dumps(metadata, allow_nan=False)
            networks.append(model)
        first = networks[0].state_dict()
        prefixes = ('frontend.', 'local.', 'cycle_projection.', 'condition_norm.',
                    'condition_pool.', 'generator_f.', 'anchor_head.', 'decoder.')
        for model in networks[1:]:
            for name, value in first.items():
                if name.startswith(prefixes):
                    assert torch.equal(model.state_dict()[name], value), name
            assert type(model.local) is type(networks[0].local)
        assert not isinstance(networks[0].condition_blocks[0], AttentionBlock)
        assert isinstance(networks[2].condition_blocks[0], AttentionBlock)
        for name, value in networks[1].state_projection.state_dict().items():
            assert torch.equal(networks[3].state_projection.state_dict()[name], value)


@pytest.mark.parametrize('arm', ['OM16', 'OA16'])
def test_original_observer_forward_all_cutoffs_and_training_gradients_identical(arm):
    model, _ = build(arm, 2024)
    reference = observer_reference(arm, 2024)
    raw, mask = sample()
    model.eval(); reference.eval()
    with torch.no_grad():
        for cutoff in (40, 60, 80, 100):
            a = model(raw, mask, cutoff=cutoff, return_context=True)
            b = reference(raw, mask, cutoff=cutoff, return_context=True)
            assert set(a['context']) == set(b['context'])
            for key in ('queries', 'anchor'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            for key in ('c', 'state', 'future', 'valid'):
                torch.testing.assert_close(a['context'][key], b['context'][key], rtol=0, atol=0)
    model.train(); reference.train()
    x, y = raw.clone().requires_grad_(), raw.clone().requires_grad_()
    torch.manual_seed(938)
    a = model(x, mask, cutoff=60)
    torch.manual_seed(938)
    b = reference(y, mask, cutoff=60)
    objective = lambda output: output['queries'].square().mean()+output['anchor'].square().mean()
    objective(a).backward(); objective(b).backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    for (name, p), (other, q) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == other and (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.parametrize('arm', ['PM16', 'PA16'])
def test_pooled_state_reads_same_conditioned_mean_and_last_summary(arm):
    model, _ = build(arm, 3407); model.eval()
    raw, mask = sample(2)
    mask[0, 54:] = False
    normalized, condition_input, state_input = [], [], []
    handles = [model.condition_norm.register_forward_hook(
        lambda module, args, output: normalized.append(output)),
        model.condition_pool.register_forward_pre_hook(
            lambda module, args: condition_input.append(args[0])),
        model.state_projection.register_forward_pre_hook(
            lambda module, args: state_input.append(args[0]))]
    with torch.no_grad():
        output = model(raw, mask, cutoff=60, return_context=True)
    for handle in handles:
        handle.remove()
    valid = output['context']['valid']
    h = torch.where(valid[..., None], normalized[0], 0.)
    mean = h.sum(1)/valid.sum(1).clamp_min(1)[:, None]
    last_indices = torch.where(valid, torch.arange(60)[None], -1).max(-1).values
    last = h[torch.arange(len(h)), last_indices.clamp_min(0)]
    last = torch.where((last_indices >= 0)[:, None], last, 0.)
    expected = torch.cat((mean, last), -1)
    torch.testing.assert_close(state_input[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(condition_input[0], expected, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(output['context']['state'], model.state_projection(expected).tanh(), rtol=0, atol=0)


@pytest.mark.parametrize('arm', ARMS)
def test_query_origin_and_permutation_preserve_corresponding_predictions(arm):
    model, _ = build(arm, 3407); model.eval()
    raw, mask = sample()
    query = torch.cat((torch.tensor([60]), model.query_records[[0, 20, 90]]))
    order = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        original = model(raw, mask, cutoff=60, query_records=query)
        reordered = model(raw, mask, cutoff=60, query_records=query[order])
    torch.testing.assert_close(original['queries'][:, 0], original['anchor'], rtol=0, atol=0)
    torch.testing.assert_close(reordered['queries'], original['queries'][:, order], rtol=0, atol=0)
    torch.testing.assert_close(reordered['anchor'], original['anchor'], rtol=0, atol=0)


@pytest.mark.parametrize('arm', ARMS)
def test_future_slots_do_not_change_outputs_input_or_parameter_gradients(arm):
    model, _ = build(arm, 2024); other = deepcopy(model)
    model.train(); other.train()
    raw, mask = sample()
    first = raw.clone().requires_grad_()
    changed = raw.clone(); changed[:, 60:] = float('nan'); changed.requires_grad_()
    changed_mask = mask.clone(); changed_mask[:, 60:] = True
    torch.manual_seed(624)
    a = model(first, mask, cutoff=60, query_records=[60, 101, 5000])
    torch.manual_seed(624)
    b = other(changed, changed_mask, cutoff=60, query_records=[60, 101, 5000])
    for key in ('queries', 'anchor'):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    objective = lambda output: output['queries'].square().mean()+output['anchor'].square().mean()
    objective(a).backward(); objective(b).backward()
    torch.testing.assert_close(first.grad, changed.grad, rtol=0, atol=0)
    torch.testing.assert_close(first.grad[:, 60:], torch.zeros_like(first.grad[:, 60:]), rtol=0, atol=0)
    for (name, p), (other_name, q) in zip(model.named_parameters(), other.named_parameters()):
        assert name == other_name and (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


@pytest.mark.parametrize('arm', ARMS)
def test_missing_observations_are_finite_and_forbidden_inputs_rejected(arm):
    model, _ = build(arm, 3407); model.eval()
    raw, mask = sample()
    with torch.no_grad():
        for value, support in ((raw, mask), (torch.full_like(raw, float('nan')), torch.zeros_like(mask))):
            output = model(value, support, cutoff=40, return_context=True)
            assert torch.isfinite(output['queries']).all() and torch.isfinite(output['anchor']).all()
            if not support.any():
                assert not output['context']['valid'].any()
    invalid, support = raw.clone(), mask.clone()
    support[0, 0, 0, 0] = True; invalid[0, 0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='FINITE_OBSERVED_PREFIX_VIQ_REQUIRED'):
        model(invalid, support, cutoff=40)
    with pytest.raises(TypeError):
        model(raw, mask, cutoff=40, soh100=torch.ones(1))
    with pytest.raises(TypeError):
        model(raw, mask, cutoff=40, dataset_id=torch.zeros(1))
    signature = inspect.signature(model.forward)
    assert list(signature.parameters) == ['raw', 'point_mask', 'query_records', 'cutoff', 'return_context',
                                         'future_identity', 'history_identity', 'theta_override']


@pytest.mark.parametrize('arm', ARMS)
def test_registered_active_parameters_have_finite_gradient_paths(arm):
    model, metadata = build(arm, 2024); model.eval()
    raw, mask = sample(2)
    output = model(raw, mask, cutoff=40)
    target = torch.ones_like(output['queries'])
    amask = torch.ones_like(output['anchor'], dtype=torch.bool)
    loss, _ = both_auxiliary(output, target, torch.ones_like(target, dtype=torch.bool),
                              torch.ones_like(output['anchor']), amask, target.numel(), 2)
    loss.backward()
    assert metadata['active_parameters'] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, (arm, name)
        assert torch.isfinite(parameter.grad).all(), (arm, name)
    if arm.startswith('P'):
        assert sum(p.numel() for p in model.state_projection.parameters()) == 5816
        assert all(parameter.grad.detach().abs().sum() > 0 for parameter in model.state_projection.parameters())


def test_original_both_loss_and_gradients_are_exact_with_masked_nans():
    generator = torch.Generator().manual_seed(171)
    q = torch.randn(3, 128, generator=generator, requires_grad=True)
    a = torch.randn(3, generator=generator, requires_grad=True)
    qm = torch.rand(3, 128, generator=generator) > .25
    am = torch.tensor([True, False, True])
    y = torch.randn(3, 128, generator=generator); y[~qm] = float('nan')
    ak = torch.tensor([.1, float('nan'), .8])
    output = dict(queries=torch.where(qm, q, torch.full_like(q, float('nan'))),
                  anchor=torch.where(am, a, torch.full_like(a, float('nan'))))
    expected, qsum, asum = batch_losses(output, y, qm, ak, am, int(qm.sum()), 2)
    actual, components = both_auxiliary(output, y, qm, ak, am, int(qm.sum()), 2)
    torch.testing.assert_close(actual, .25*expected, rtol=0, atol=0)
    torch.testing.assert_close(components['future_sum'], qsum, rtol=0, atol=0)
    torch.testing.assert_close(components['anchor_sum'], asum, rtol=0, atol=0)
    first = torch.autograd.grad(actual, (q, a), retain_graph=True)
    second = torch.autograd.grad(.25*expected, (q, a))
    for p, r in zip(first, second):
        torch.testing.assert_close(p, r, rtol=0, atol=0)
    qempty = torch.full((1, 128), float('nan'), requires_grad=True)
    aempty = torch.full((1,), float('nan'), requires_grad=True)
    zero, _ = both_auxiliary(dict(queries=qempty, anchor=aempty), torch.full_like(qempty, float('nan')),
        torch.zeros_like(qempty, dtype=torch.bool), torch.full_like(aempty, float('nan')),
        torch.zeros_like(aempty, dtype=torch.bool), 0, 0)
    assert zero.requires_grad and zero.detach().item() == 0
    zero.backward()
    assert torch.equal(qempty.grad, torch.zeros_like(qempty)) and torch.equal(aempty.grad, torch.zeros_like(aempty))


def test_both_microbatch_gradients_preserve_full_batch_denominators():
    generator = torch.Generator().manual_seed(1231)
    whole = torch.nn.Linear(3, 129).double()
    with torch.no_grad():
        for parameter in whole.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)*.1)
    pieces = deepcopy(whole)
    x = torch.randn(4, 3, generator=generator, dtype=torch.float64)
    y = torch.randn(4, 128, generator=generator)
    qm = torch.rand(4, 128, generator=generator) > .2
    am = torch.tensor([False, True, False, True])
    y[~qm] = float('nan')
    ak = torch.tensor([float('nan'), .4, float('nan'), .8])
    nq, na = int(qm.sum()), int(am.sum())
    def objective(network, ix):
        output = network(x[ix])
        return both_auxiliary(dict(queries=output[:, :128], anchor=output[:, 128]),
                              y[ix], qm[ix], ak[ix], am[ix], nq, na)[0]
    first = objective(whole, slice(None)); first.backward()
    second = sum(objective(pieces, slice(i, i+1)) for i in range(4)); second.backward()
    torch.testing.assert_close(first, second, rtol=3e-7, atol=3e-8)
    for p, q in zip(whole.parameters(), pieces.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=3e-7, atol=3e-8)


def test_original_flow_function_analytic_zero_span_and_semigroup_identity():
    generator = torch.Generator().manual_seed(343)
    state = torch.randn(2, 16, generator=generator, dtype=torch.float64)
    rate = torch.rand(2, 16, generator=generator, dtype=torch.float64)+.1
    mean = torch.randn(2, 16, generator=generator, dtype=torch.float64).tanh()
    torch.testing.assert_close(flow(state, 0., (rate, mean)), state, rtol=0, atol=0)
    expected = mean+torch.exp(-rate*.7)*(state-mean)
    torch.testing.assert_close(flow(state, .7, (rate, mean)), expected, rtol=1e-14, atol=1e-14)
    combined = flow(flow(state, .2, (rate, mean)), .5, (rate, mean))
    torch.testing.assert_close(combined, flow(state, .7, (rate, mean)), rtol=1e-14, atol=1e-14)


def test_actual_training_microbatch_interleaving_matches_original_both_and_zero_anchor_support(monkeypatch):
    from scripts.common_flow_state_encoder_factorial import train
    synthetic_report = train.c.REPORT/'SYNTHETIC_INITIALIZER_NO_LOCK'
    assert not (synthetic_report/'EXPERIMENT_LOCK.json').exists()
    monkeypatch.setattr(train.c, 'REPORT', synthetic_report)
    canonical_available = (registered_model.CANONICAL_DIRECTORY/'manifest.json').exists()
    if not canonical_available:
        original_builder = train.build
        def synthetic_builder(arm, seed, **kwargs):
            return original_builder(arm, seed, require_canonical=False)
        monkeypatch.setattr(train, 'build', synthetic_builder)
    raw, mask = sample()
    future = torch.ones(1, 128)
    future_mask = torch.ones(1, 128, dtype=torch.bool)
    future_mask[:, 17::5] = False
    future[~future_mask] = float('nan')
    main_anchor, main_mask = torch.tensor([1.2]), torch.tensor([True])
    qden, aden = int(future_mask.sum())+7, 3
    for arm in ARMS:
        model, metadata = train.initialized_model(dict(arm=arm, seed=2024))
        assert metadata['canonical_initializer_restored'] is canonical_available
        reference, _ = build(arm, 2024)
        assert metadata['initial_state_sha256'] == parameter_hash(reference)
        model.train()
        for observed_anchor in (False, True):
            extra_anchor = torch.tensor([.4 if observed_anchor else float('nan')])
            extra_mask = torch.tensor([observed_anchor])
            extra_den = 2 if observed_anchor else 0
            cutoffs, outputs, random_states = [], [], []
            def before_forward(module, args, kwargs):
                assert set(kwargs) <= {'raw', 'point_mask', 'cutoff'}
                cutoffs.append(kwargs.get('cutoff', 100))
                random_states.append(torch.random.get_rng_state().clone())
            before = model.register_forward_pre_hook(before_forward, with_kwargs=True)
            after = model.register_forward_hook(lambda module, args, output: outputs.append(output))
            try:
                torch.manual_seed(772)
                actual, components = train.microbatch_objective(model, arm,
                    dict(raw=raw, point_mask=mask), future, future_mask, main_anchor,
                    main_mask, qden, aden, 60, extra_anchor, extra_mask, extra_den)
            finally:
                before.remove(); after.remove()
            assert cutoffs == [100, 60] and len(outputs) == 2
            assert outputs[0]['queries'] is not outputs[1]['queries']
            assert not torch.equal(random_states[0], random_states[1])
            main = batch_losses(outputs[0], future, future_mask, main_anchor, main_mask, qden, aden)[0]
            auxiliary, qsum, asum = batch_losses(outputs[1], future, future_mask,
                                                 extra_anchor, extra_mask, qden, extra_den)
            torch.testing.assert_close(actual, main+.25*auxiliary, rtol=0, atol=0)
            torch.testing.assert_close(components['auxiliary'], .25*auxiliary, rtol=0, atol=0)
            torch.testing.assert_close(components['auxiliary_future'], .25*qsum/qden, rtol=0, atol=0)
            torch.testing.assert_close(components['auxiliary_anchor'], .25*asum/max(extra_den, 1), rtol=0, atol=0)
            if not observed_anchor:
                assert components['auxiliary_anchor'].detach().item() == 0
                assert components['auxiliary_future'].detach().item() > 0
            parameter = model.anchor_head[-1].bias
            main_gradient = torch.autograd.grad(main, parameter, retain_graph=True)[0]
            extra_gradient = torch.autograd.grad(.25*auxiliary, parameter, retain_graph=True)[0]
            actual_gradient = torch.autograd.grad(actual, parameter)[0]
            assert main_gradient.abs().sum() > 0 and extra_gradient.abs().sum() > 0
            torch.testing.assert_close(actual_gradient, main_gradient+extra_gradient, rtol=1e-6, atol=1e-6)


def test_missing_manifest_preserves_optional_constructor_and_rejects_required_restore(monkeypatch):
    absent = registered_model.CANONICAL_DIRECTORY/'SYNTHETIC_NO_MANIFEST'
    assert not (absent/'manifest.json').exists()
    monkeypatch.setattr(registered_model, 'CANONICAL_DIRECTORY', absent)
    model, metadata = build('OM16', 3407)
    original, _ = original_build('O-MULTI', 3407)
    assert metadata['initialization_mode'] == 'local_constructor'
    assert metadata['canonical_initializer_restored'] is False
    assert parameter_hash(model) == parameter_hash(original)
    with pytest.raises(RuntimeError, match='CANONICAL_UNTRAINED_INITIALIZER_REQUIRED'):
        build('PM16', 3407, require_canonical=True)


def test_authenticated_restore_replaces_synthetic_constructor_differences(synthetic_canonical):
    directory, manifest = synthetic_canonical
    network = StateDynamicsFlow(backbone='M', shared=False, r=16, seed=3407)
    with torch.no_grad():
        network.record_position[0, 0].add_(.125)
        network.decoder[0].bias.add_(.125)
    before = parameter_hash(network)
    metadata = registered_model.restore_canonical_initializer(network, 'M', 3407, required=True)
    expected = manifest['entries']['M/3407']['parameter_hash']
    assert before != expected and parameter_hash(network) == expected
    assert metadata['original_constructor_state_sha256'] == before
    assert metadata['original_constructor_matches_canonical'] is False
    assert metadata['canonical_initializer_restored'] is True
    assert metadata['canonical_manifest_sha256'] == registered_model._sha256(directory/'manifest.json')
    assert metadata['canonical_archive_filename'] == 'M_seed3407.pt'
    observer, _ = build('OM16', 3407, require_canonical=True)
    pooled, _ = build('PM16', 3407, require_canonical=True)
    for name, value in observer.state_dict().items():
        if not name.startswith(('generator_h.', 'measurement.', 'gain.')):
            assert torch.equal(pooled.state_dict()[name], value)


@pytest.mark.parametrize('corruption', ['shape', 'dtype', 'nonfinite'])
def test_canonical_restore_rejects_bad_tensor_schema(synthetic_canonical, corruption):
    directory, manifest = synthetic_canonical
    path = directory/'M_seed3407.pt'
    archive = torch.load(path, map_location='cpu', weights_only=True)
    value = archive['model']['record_position']
    if corruption == 'shape':
        archive['model']['record_position'] = value[:-1].clone()
    elif corruption == 'dtype':
        archive['model']['record_position'] = value.double()
    else:
        value[0, 0] = float('nan')
    torch.save(archive, path)
    manifest['entries']['M/3407']['archive_sha256'] = registered_model._sha256(path)
    (directory/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='CANONICAL_STATE_SHAPE_DTYPE_OR_FINITE_MISMATCH'):
        build('OM16', 3407, require_canonical=True)


@pytest.mark.parametrize('corruption', ['archive_sha', 'parameter_hash', 'source_sha'])
def test_canonical_restore_rejects_integrity_mismatch(synthetic_canonical, corruption):
    directory, manifest = synthetic_canonical
    entry = manifest['entries']['M/3407']
    if corruption == 'archive_sha':
        entry['archive_sha256'] = '0'*64
        expected = 'CANONICAL_UNTRAINED_ARCHIVE_SHA_MISMATCH'
    elif corruption == 'parameter_hash':
        entry['parameter_hash'] = '0'*64
        expected = 'CANONICAL_UNTRAINED_MODEL_PARAMETER_HASH_MISMATCH'
    else:
        entry['source_code_sha256']['scripts/state_dynamics_shared_flow/model.py'] = '0'*64
        expected = 'CANONICAL_ORIGINAL_SOURCE_CODE_SHA_MISMATCH'
    (directory/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match=expected):
        build('OM16', 3407, require_canonical=True)
