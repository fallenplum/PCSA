"""Causal adapter regressions and optional authenticated-PM16 integration tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

from scripts.srsr_physics_v2.dual_view import PhysicalDualViewAdapter


def observed_features():
    generator = torch.Generator().manual_seed(1801)
    features = torch.zeros(1, 100, 4, 12)
    features[:, :, :3, :6] = torch.randn(1, 100, 3, 6, generator=generator)
    features[:, :, :3, 6:] = 1.
    return features.reshape(1, 100, 48)


def test_featurewise_first_and_previous_observation():
    values = torch.zeros(1, 100, 4, 6)
    available = torch.zeros_like(values, dtype=torch.bool)
    for position, value in ((9, 2.), (19, 3.), (29, 5.)):
        available[:, position, 0, 0] = True
        values[:, position, 0, 0] = value
    reference, reference_mask, innovation, innovation_mask = PhysicalDualViewAdapter._relative(values, available)
    assert reference[0, [9, 19, 29], 0, 0].tolist() == [0., 1., 3.]
    assert innovation[0, [9, 19, 29], 0, 0].tolist() == [0., 1., 2.]
    assert reference_mask[0, [9, 19, 29], 0, 0].all()
    assert innovation_mask[0, [9, 19, 29], 0, 0].tolist() == [False, True, True]
    assert not reference_mask[:, :9].any()
    assert not innovation_mask[:, :19].any()


def test_prefix_future_nan_and_masked_values_invariance():
    module = PhysicalDualViewAdapter().eval()
    features = observed_features()
    expected = module(features, cutoff=40)
    changed = features.clone()
    changed[:, 40:] = float('nan')
    changed.reshape(1, 100, 4, 12)[:, :40, 3, :6] = float('nan')
    actual = module(changed, cutoff=40)
    for name in ('content', 'delta', 'B', 'C'):
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
        assert torch.count_nonzero(actual[name][:, 40:]) == 0


def test_missing_innovation_has_no_projection_bias():
    module = PhysicalDualViewAdapter().eval()
    features = observed_features()
    additions = module(features)
    assert torch.count_nonzero(additions['B'][:, 0]) == 0
    assert torch.count_nonzero(additions['B'][:, 1:]) > 0
    missing = module(torch.zeros_like(features))
    for name in ('content', 'delta', 'B', 'C'):
        assert torch.count_nonzero(missing[name]) == 0


def test_invalid_observed_feature_and_nonbinary_availability_rejected():
    features = observed_features()
    module = PhysicalDualViewAdapter()
    features[0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='NONFINITE_OBSERVED'):
        module(features)
    features = observed_features()
    features.reshape(1, 100, 4, 12)[0, 0, 0, 6] = .5
    with pytest.raises(ValueError, match='MASK_MUST_BE_BINARY'):
        module(features)


@pytest.fixture(scope='module')
def initialized_models():
    directory = os.environ.get('PCSA_PM16_INITIALIZER_DIR')
    if directory is None:
        pytest.skip('Set PCSA_PM16_INITIALIZER_DIR to run authenticated-original-PM16 integration acceptance')
    runtime = os.environ.get('PCSA_AUTHENTICATED_RUNTIME_ROOT')
    if runtime is not None:
        import scripts
        runtime = Path(runtime).resolve()
        sys.path.insert(0, str(runtime))
        scripts.__path__.append(str(runtime / 'scripts'))
        import src
        src.__path__ = [str(runtime / 'src'), *list(src.__path__)]
        import src.models
        src.models.__path__ = [str(runtime / 'src' / 'models'), *list(src.models.__path__)]
    from scripts.srsr_physics_v2.model import build_for_runtime
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    archive = Path(directory) / 'PM16_seed2024.pt'
    fused, fused_metadata = build_for_runtime('V1', 2024, archive)
    routed, routed_metadata = build_for_runtime('V2', 2024, archive)
    yield fused.eval(), routed.eval(), fused_metadata, routed_metadata, archive
    torch.set_num_threads(old_threads)


def model_inputs():
    generator = torch.Generator().manual_seed(8128)
    raw = torch.randn(1, 100, 2, 150, 3, generator=generator)
    reference = raw * .7
    mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)
    mask[:, :, :, 15:21] = False
    return raw, mask, reference, observed_features()


def test_authentic_initializer_capacity_and_matching_state(initialized_models):
    fused, routed, fused_metadata, routed_metadata, archive = initialized_models
    from scripts.srsr_physics_v2.model import build_for_runtime
    assert fused_metadata['parameters'] == routed_metadata['parameters'] == 127089
    assert fused_metadata['adapter_parameters'] == routed_metadata['adapter_parameters'] == 26564
    assert fused_metadata['initial_state_sha256'] == routed_metadata['initial_state_sha256']
    assert set(fused.state_dict()) == set(routed.state_dict())
    for name, value in fused.state_dict().items():
        assert torch.equal(value, routed.state_dict()[name])
    for arm in ('V3', 'V4', 'V5', 'V6'):
        _, metadata = build_for_runtime(arm, 2024, archive)
        assert metadata['initial_state_sha256'] == routed_metadata['initial_state_sha256']
        assert metadata['arm'] == arm


def test_full_model_prefix_and_invalid_point_nan_isolation(initialized_models):
    fused, routed, _, _, _ = initialized_models
    raw, mask, reference, features = model_inputs()
    for model in (fused, routed):
        for cutoff in (40, 60, 80, 100):
            query = torch.tensor([cutoff, cutoff + 1, 5000])
            with torch.no_grad():
                expected = model(raw, mask, reference, features, query_records=query, cutoff=cutoff)
                altered_raw = raw.clone()
                altered_reference = reference.clone()
                altered_features = features.clone()
                altered_raw[:, cutoff:] = float('nan')
                altered_reference[:, cutoff:] = float('nan')
                altered_features[:, cutoff:] = float('nan')
                altered_raw[~mask] = float('nan')
                altered_reference[~mask] = float('nan')
                actual = model(altered_raw, mask, altered_reference, altered_features,
                               query_records=query, cutoff=cutoff)
            for name in ('queries', 'anchor'):
                torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
                assert torch.isfinite(actual[name]).all()
            torch.testing.assert_close(expected['queries'][:, 0], expected['anchor'], atol=0, rtol=0)


def test_real_backward_operators_and_dormant_unavailable_group(initialized_models):
    fused, routed, _, _, _ = initialized_models
    raw, mask, reference, features = model_inputs()
    for model in (fused, routed):
        model.zero_grad(set_to_none=True)
        model.capture_selection = model.capture_operator_grad = True
        result = model(raw, mask, reference, features, return_context=True)
        loss = result['queries'].square().mean() + result['anchor'].square().mean()
        loss.backward()
        for name in ('delta', 'B', 'C'):
            gradient = model.selection_full[name].grad
            assert gradient is not None and torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0
        adapter = model.physical_v2_adapter
        for encoder_group in (adapter.absolute_encoder, adapter.reference_encoder, adapter.innovation_encoder):
            for encoder in encoder_group[:3]:
                assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
                           for parameter in encoder.parameters())
            for parameter in encoder_group[3].parameters():
                assert parameter.grad is None or torch.count_nonzero(parameter.grad) == 0
        for scale in (adapter.abs_scale, adapter.ref_scale, adapter.innov_scale, adapter.read_scale):
            assert scale.grad is not None and torch.isfinite(scale.grad) and scale.grad != 0
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        model.capture_selection = model.capture_operator_grad = False


def test_selected_state_restore_and_query_permutation(initialized_models, tmp_path):
    fused, routed, _, _, archive = initialized_models
    from scripts.srsr_physics_v2.model import build_for_runtime
    raw, mask, reference, features = model_inputs()
    queries = torch.tensor([101, 250, 1000, 5000])
    for arm, model in (('V1', fused), ('V2', routed)):
        path = tmp_path / (arm + '.pt')
        torch.save({'model': model.state_dict()}, path)
        recovered, _ = build_for_runtime(arm, 2024, archive)
        recovered.load_state_dict(torch.load(path, weights_only=True)['model'], strict=True)
        recovered.eval()
        with torch.no_grad():
            expected = model(raw, mask, reference, features, query_records=queries)['queries']
            actual = recovered(raw, mask, reference, features, query_records=queries)['queries']
            reversed_queries = recovered(raw, mask, reference, features,
                                         query_records=queries.flip(0))['queries'].flip(1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(reversed_queries, expected, atol=0, rtol=0)
