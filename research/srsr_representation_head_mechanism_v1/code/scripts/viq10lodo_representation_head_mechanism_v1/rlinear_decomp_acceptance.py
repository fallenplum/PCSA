"""Finite source-free checks of RLinear coordinate/temporal decomposition."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from . import rlinear_decomp as model_code


def exact(first, second):
    torch.testing.assert_close(first, second, atol=0.0, rtol=0.0)


def same_outputs(first, second):
    exact(first['anchor'], second['anchor'])
    exact(first['queries'], second['queries'])


def run_acceptance(source_root=None):
    caller_rng = torch.random.get_rng_state().clone()
    caller_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        generator = torch.Generator(device='cpu').manual_seed(761119)
        raw = torch.randn(2, 100, 2, 150, 3, generator=generator)
        mask = torch.rand(2, 100, 2, 150, generator=generator) > 0.12
        initializer_checks = []
        for seed in model_code.SEEDS:
            original = model_code.original.build(seed, source_root=source_root)
            original_hash = model_code.parameter_hash(original)
            for arm in model_code.ARMS:
                network, metadata = model_code.build(arm, seed, source_root,
                    expected_base_initial_state_sha256=original_hash)
                assert torch.equal(torch.random.get_rng_state(), caller_rng)
                assert metadata['canonical_initializer_hash_compared']
                assert metadata['authenticated_untrained_base_hash'] == original_hash
                assert metadata['parameters'] == model_code.PARAMETERS[arm]
                assert metadata['active_parameters'] == metadata['parameters']
                assert network.fair_arm == 'B0-FAIR' and network.native_output is False
                old_common = {name: value for name, value in original.state_dict().items()
                              if not name.startswith('core.Linear.')}
                new_common = {name: value for name, value in network.state_dict().items()
                              if not name.startswith('core.Linear.')}
                assert old_common.keys() == new_common.keys()
                for name in old_common:
                    exact(old_common[name], new_common[name])
                if arm != 'D-FULL-MLP':
                    assert model_code.parameter_hash(network) == original_hash
                twin, _ = model_code.build(arm, seed, source_root,
                    expected_base_initial_state_sha256=original_hash)
                assert model_code.parameter_hash(network) == model_code.parameter_hash(twin)
                initializer_checks.append(dict(arm=arm, seed=seed, parameters=metadata['parameters'],
                    original_state_sha256=original_hash,
                    initial_state_sha256=metadata['initial_state_sha256'],
                    common_parameters_bitwise_equal=True, CPU_RNG_preserved=True))
        try:
            model_code.build('D-RAW-LINEAR', 31415, source_root,
                             expected_base_initial_state_sha256='0' * 64)
        except ValueError as error:
            assert str(error) == 'CERTIFIED_RLINEAR_UNTRAINED_INITIALIZER_HASH_MISMATCH'
        else:
            raise AssertionError('MISMATCHED_CANONICAL_INITIALIZER_ACCEPTED')

        original = model_code.original.build(31415, source_root=source_root).eval()
        with torch.no_grad():
            original.core.rev.affine_weight.copy_(torch.rand(1200, generator=generator) + 0.5)
            original.core.rev.affine_bias.copy_(torch.randn(1200, generator=generator) * 0.2)
        features = model_code.original.prefix_features(raw, mask, 100)
        with torch.no_grad():
            baseline = original.feature_prediction(features)
            restored = model_code.feature_prediction(original, features, 'full')
            exact(baseline, restored)
            official, _ = original.core(features, torch.zeros(2, 129, 1200))
            exact(baseline, official)

        forward_checks, gradients = [], []
        for arm in model_code.ARMS:
            network, metadata = model_code.build(arm, 31415, source_root)
            network.eval()
            with torch.no_grad():
                base = network(raw, mask)
                assert base['anchor'].shape == (2,) and base['queries'].shape == (2, 128)
                cutoff_checks = []
                for cutoff in (40, 60, 80, 100):
                    current = network(raw, mask, cutoff=cutoff)
                    perturbed = raw.clone()
                    perturbed[~mask] = float('nan')
                    perturbed[:, cutoff:] = float('nan')
                    changed_mask = mask.clone()
                    changed_mask[:, cutoff:] = ~changed_mask[:, cutoff:]
                    changed = network(perturbed, changed_mask, cutoff=cutoff)
                    same_outputs(current, changed)
                    clean = model_code.original.prefix_features(raw, mask, cutoff)
                    if arm != 'D-RAW-LINEAR':
                        exact(network.core.rev.mean, clean.mean(dim=1, keepdim=True))
                        exact(network.core.rev.stdev,
                              torch.sqrt(clean.var(dim=1, keepdim=True, unbiased=False) + 1e-5))
                    cutoff_checks.append(dict(cutoff=cutoff, invalid_and_future_nan_max_abs=0.0,
                                              future_mask_flip_max_abs=0.0))
                constant = network(torch.full_like(raw, 2.0), torch.ones_like(mask))
                missing = network(torch.full_like(raw, float('nan')), torch.zeros_like(mask))
                for output in (constant, missing):
                    assert all(bool(torch.isfinite(output[key]).all()) for key in ('anchor', 'queries'))
                changed_raw = raw.clone()
                changed_raw[:, :20] = torch.where(mask[:, :20, ..., None],
                    changed_raw[:, :20] + 0.6, changed_raw[:, :20])
                changed = network(changed_raw, mask)
                input_effect = float((base['queries'] - changed['queries']).abs().max())
                assert input_effect > 0
                coordinates = torch.cat((network.query_records[torch.tensor([127, 0, 21, 21])],
                                         torch.tensor([100])))
                permuted = network(raw, mask, query_records=coordinates)
                expected = torch.cat((base['queries'][:, [127, 0, 21, 21]], base['anchor'][:, None]), 1)
                exact(permuted['queries'], expected)
                divided = [network(raw[index:index + 1], mask[index:index + 1])
                           for index in range(len(raw))]
                recombined = torch.cat([row['queries'] for row in divided])
                batch_error = float((base['queries'] - recombined).abs().max())
                torch.testing.assert_close(base['queries'], recombined, atol=1e-6, rtol=1e-5)

                local_features = model_code.original.prefix_features(raw, mask, 100)
                if arm == 'D-RAW-LINEAR':
                    normalized = (local_features * network.core.rev.affine_weight
                                  + network.core.rev.affine_bias)
                else:
                    normalized = network.core.rev(local_features, 'norm')
                temporal = network.core.Linear(normalized.transpose(1, 2)).transpose(1, 2)
                unwrapped = ((temporal - network.core.rev.affine_bias)
                             / (network.core.rev.affine_weight + network.core.rev.eps ** 2))
                expected_features = unwrapped
                if arm == 'D-FULL-MLP':
                    expected_features = unwrapped * network.core.rev.stdev + network.core.rev.mean
                expected_encoded = network.soh_readout(expected_features).squeeze(-1)
                exact(base['anchor'], expected_encoded[:, 0])
                exact(base['queries'], expected_encoded[:, 1:])

                saved_state = copy.deepcopy(network.state_dict())
                restored_model, _ = model_code.build(arm, 2024, source_root)
                restored_model.load_state_dict(saved_state, strict=True)
                same_outputs(base, restored_model.eval()(raw, mask))
            supported_nan, supported_mask = raw.clone(), mask.clone()
            supported_nan[0, 0, 0, 0, 0] = float('nan')
            supported_mask[0, 0, 0, 0] = True
            try:
                network(supported_nan, supported_mask)
            except ValueError as error:
                assert str(error) == 'RLINEAR_FINITE_SUPPORTED_PREFIX_VIQ_REQUIRED'
            else:
                raise AssertionError('SUPPORTED_NAN_ACCEPTED')
            network.train()
            prediction = network(raw, mask)
            loss = prediction['anchor'].square().mean() + prediction['queries'].square().mean()
            loss.backward()
            gradient = model_code.gradient_diagnostics(network)
            assert gradient['all_present'] and gradient['all_finite'] and gradient['all_tensors_nonzero']
            gradients.append(gradient)
            forward_checks.append(dict(arm=arm, cutoffs=cutoff_checks,
                ordinary_padding_statistics=arm != 'D-RAW-LINEAR',
                constant_and_all_missing_finite=True, supported_nan_rejected=True,
                manual_coordinate_formula_max_abs=0.0, query_permutation_and_duplicate_max_abs=0.0,
                state_restore_max_abs=0.0, batch_partition_max_abs=batch_error,
                supported_input_effect_max_abs=input_effect))
        return dict(status='PASS_SOURCE_FREE_RLINEAR_DECOMPOSITION_ACCEPTANCE',
            initializer_checks=initializer_checks, forward_checks=forward_checks,
            original_FULL_operator_restoration_max_abs=0.0,
            original_FULL_nonidentity_affine_checked=True,
            malformed_canonical_initializer_rejected=True,
            gradient_checks=gradients, backward_calls=3,
            parameter_counts=model_code.PARAMETERS,
            temporal_MLP_parameter_difference_from_Linear=-20,
            source_or_target_battery_arrays_read=0, labels_read=0,
            optimizer_constructed=False, optimizer_updates=0,
            original_source_files_modified=False,
            torch_version=str(torch.__version__), device='cpu',
            module_sha256=hashlib.sha256(Path(model_code.__file__).read_bytes()).hexdigest(),
            acceptance_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    finally:
        torch.random.set_rng_state(caller_rng)
        torch.set_num_threads(caller_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-source-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    result = run_acceptance(arguments.official_source_root)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('status', 'parameter_counts',
        'original_FULL_operator_restoration_max_abs', 'optimizer_updates', 'module_sha256',
        'source_or_target_battery_arrays_read', 'backward_calls')}))
