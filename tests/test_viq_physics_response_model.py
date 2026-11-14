"""Synthetic, zero-update acceptance of the staged response architectures."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
import torch


def config(**changes):
    value = dict(feature_set='F1', view='ROUTE', route_bits='111', local='MAMBA', cross='MAMBA', decoder='FLOW')
    value.update(changes)
    return value


@pytest.fixture(scope='module')
def builder():
    archive_root = os.environ.get('PCSA_PM16_INITIALIZER_DIR')
    if archive_root is None:
        pytest.skip('Authenticated original PM16 initializer is required for full-model tests')
    runtime = os.environ.get('PCSA_AUTHENTICATED_RUNTIME_ROOT')
    if runtime:
        import scripts
        scripts.__path__.append(str(Path(runtime) / 'scripts'))
        sys.path.insert(0, str(runtime))
        import src
        src.__path__ = [str(Path(runtime) / 'src'), *list(src.__path__)]
        import src.models
        src.models.__path__ = [str(Path(runtime) / 'src/models'), *list(src.models.__path__)]
    from scripts.viq_physics_response.model import build_for_runtime
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def build(**changes):
        return build_for_runtime(config(**changes), 2024, Path(archive_root) / 'PM16_seed2024.pt')

    yield build
    torch.set_num_threads(threads)


def inputs():
    generator = torch.Generator().manual_seed(731)
    raw = .2 * torch.randn(1, 100, 2, 150, 3, generator=generator)
    point_mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)
    point_mask[:, 7] = False
    point_mask[..., 40:45] = False
    progress = torch.linspace(0, 1, 150)[None, None, None, :].expand(1, 100, 2, -1)
    shape = torch.stack((progress.square(), torch.ones_like(progress), progress), dim=-1)
    shape_mask = torch.ones_like(point_mask)
    shape_mask[:, 7] = False
    shape_mask[:, 20:25, 1] = False
    features = .1 * torch.randn(1, 100, 26, generator=generator)
    available = torch.ones_like(features, dtype=torch.bool)
    available[:, 3, 0] = False
    return dict(raw=raw, point_mask=point_mask, reference=raw * .7,
                shape_viq=shape, shape_mask=shape_mask, features=features, feature_mask=available)


def backward(model, values):
    model.eval()
    model.zero_grad(set_to_none=True)
    result = model(**values)
    objective = result['queries'].square().mean() + result['anchor'].square().mean()
    objective.backward()
    assert torch.isfinite(result['queries']).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    for encoder in model.response_adapter.encoders.values():
        assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in encoder.parameters())
    return result


def test_dynamic_bank_indices_and_protocol_identity(builder):
    from scripts.viq_physics_response import protocol
    expected = {'F1': list(range(12)), 'F2': list(range(14)),
                'F3': list(range(12)) + list(range(14, 20)),
                'F4': list(range(12)) + list(range(14, 26))}
    common = None
    for feature_set, indices in expected.items():
        model, metadata = builder(feature_set=feature_set)
        assert metadata['response_feature_indices'] == indices
        assert metadata['config_sha256'] == protocol.config_sha256(config(feature_set=feature_set))
        assert metadata['arm'] == 'CFG_' + metadata['config_sha256'][:12]
        assert metadata['response_adapter_parameters'] == 128 * len(indices) + 4420
        assert metadata['parameters'] == 100525 + metadata['response_adapter_parameters']
        assert not any('G3' in name for name in model.state_dict())
        if common is None:
            common = model.frontend.state_dict()
        else:
            assert all(torch.equal(value, common[name]) for name, value in model.frontend.state_dict().items())


def test_previous_valid_gap_and_strict_second_difference(builder):
    from scripts.viq_physics_response.model import ResponseAdapter
    value = torch.arange(100.)[None, :, None]
    observed = torch.ones_like(value, dtype=torch.bool)
    observed[:, 3] = False
    result = ResponseAdapter.evolution(value, observed)
    assert result['innovation'][0][0, 4, 0] == 2
    assert result['previous_valid_gap'][0, 4, 0] == 2
    assert not result['second'][1][0, 4, 0]
    assert not result['second'][1][0, 5, 0]
    assert result['second'][1][0, 6, 0]
    assert not result['innovation'][1][0, 0, 0]


def test_all_views_and_factorial_share_complete_initialization(builder):
    hashes = []
    for view in ('LEGACY_FUSION', 'R_ONLY', 'N_ONLY', 'FUSION'):
        _, metadata = builder(view=view, route_bits='000')
        hashes.append(metadata['initial_state_sha256'])
    for bits in (f'{index:03b}' for index in range(8)):
        _, metadata = builder(route_bits=bits)
        hashes.append(metadata['initial_state_sha256'])
    assert len(set(hashes)) == 1


@pytest.mark.parametrize('bits', ['000', '100', '010', '001', '110', '101', '011', '111'])
def test_factorial_actual_gradient_paths(builder, bits):
    model, _ = builder(route_bits=bits)
    model.capture_selection = model.capture_operator_grad = True
    backward(model, inputs())
    for name in ('delta', 'B', 'C'):
        gradient = model.selection_full[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize('view', ['LEGACY_FUSION', 'R_ONLY', 'N_ONLY', 'FUSION'])
def test_view_adapter_paths(builder, view):
    model, _ = builder(view=view, route_bits='000')
    backward(model, inputs())


@pytest.mark.parametrize('decoder', ['FLOW', 'QUERY_MLP', 'ODE'])
def test_prefix_nan_isolation_and_anchor_boundary(builder, decoder):
    model, _ = builder(decoder=decoder)
    model.eval()
    values = inputs()
    for cutoff in (40, 60, 80, 100):
        query = [cutoff, cutoff + 1, 5000]
        changed = {name: value.clone() for name, value in values.items()}
        changed['feature_mask'] = changed['feature_mask'].float()
        for name in ('raw', 'reference', 'shape_viq', 'features', 'feature_mask'):
            changed[name][:, cutoff:] = float('nan')
        for name, mask in (('raw', 'point_mask'), ('reference', 'point_mask'), ('shape_viq', 'shape_mask')):
            changed[name][~values[mask]] = float('nan')
        with torch.no_grad():
            expected = model(**values, cutoff=cutoff, query_records=query)
            actual = model(**changed, cutoff=cutoff, query_records=query)
        for name in ('queries', 'anchor'):
            torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
        assert torch.equal(actual['queries'][:, 0], actual['anchor'])


def test_shape_only_has_no_hidden_raw_fallback(builder):
    model, _ = builder(view='N_ONLY', route_bits='000')
    model.eval()
    values = inputs()
    changed = dict(values, raw=torch.full_like(values['raw'], float('nan')),
                   reference=torch.full_like(values['reference'], float('nan')),
                   point_mask=torch.zeros_like(values['point_mask']))
    with torch.no_grad():
        expected = model(**values)['queries']
        actual = model(**changed)['queries']
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    changed = dict(changed, shape_mask=torch.zeros_like(values['shape_mask']),
                   shape_viq=torch.full_like(values['shape_viq'], float('nan')),
                   features=torch.full_like(values['features'], float('nan')))
    with torch.no_grad():
        output = model(**changed, return_context=True)
    assert not output['context']['valid'].any() and torch.isfinite(output['queries']).all()


def test_missing_shape_routing_falls_back_to_ordinary_selector(builder):
    ordinary, _ = builder(route_bits='000')
    routed, _ = builder(route_bits='111')
    ordinary.eval()
    routed.eval()
    values = inputs()
    values['shape_mask'] = torch.zeros_like(values['shape_mask'])
    values['shape_viq'] = torch.full_like(values['shape_viq'], float('nan'))
    with torch.no_grad():
        expected = ordinary(**values)['queries']
        actual = routed(**values)['queries']
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)


@pytest.mark.parametrize('local', ['TCN', 'TCN_MAMBA'])
def test_local_family_parameters_are_used(builder, local):
    changes = dict(local=local)
    if local == 'TCN':
        changes.update(view='FUSION', route_bits='000')
    model, metadata = builder(**changes)
    backward(model, inputs())
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in model.response_tcn.parameters())
    assert hasattr(model, 'local') == (local != 'TCN')
    assert metadata['local_ssm_present'] == (local != 'TCN')


@pytest.mark.parametrize('cross', ['GRU', 'TRANSFORMER', 'MLP'])
def test_cross_record_family_gradient(builder, cross):
    model, _ = builder(cross=cross)
    backward(model, inputs())
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in model.condition_blocks.parameters())


@pytest.mark.parametrize('decoder', ['QUERY_MLP', 'ODE'])
def test_decoder_parameters_query_batching_and_solver_budget(builder, decoder):
    model, metadata = builder(decoder=decoder)
    values = inputs()
    backward(model, values)
    assert not hasattr(model, 'generator_f')
    calls = []
    if decoder == 'QUERY_MLP':
        assert not hasattr(model, 'decoder')
        module = model.response_query
    else:
        assert hasattr(model, 'decoder')
        module = model.response_ode
        assert metadata['ode_nodes'] == 16 and metadata['ode_function_evaluations'] == 60
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in module.parameters())
    handle = module.register_forward_hook(lambda *args: calls.append(1)) if decoder == 'ODE' else None
    with torch.no_grad():
        expected = model(**values)['queries']
        if decoder == 'ODE':
            assert len(calls) == 60
        actual = model(**values, query_records=model.query_records.flip(0))['queries'].flip(1)
        chosen = torch.tensor([0, 25, 80, 127])
        subset = model(**values, query_records=model.query_records[chosen])['queries']
    if handle is not None:
        handle.remove()
    torch.testing.assert_close(expected, actual, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(expected[:, chosen], subset, atol=2e-6, rtol=1e-5)
