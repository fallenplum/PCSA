"""Bounded real-source acceptance using authenticated untrained PM16 weights."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from scripts.srsr_physics_v1 import model as original_model
from scripts.signal_only_4lodo_epo.model import parameter_hash

from . import data, runtime
from .mechanism import INPUTS, _subset, _tensor_inputs, gradient_diagnostics
from .model import build_for_runtime


def _comparison(actual, expected):
    actual = actual.detach().double().cpu().numpy()
    expected = expected.detach().double().cpu().numpy()
    difference = np.abs(actual - expected)
    return dict(maximum_absolute_difference=float(difference.max(initial=0.)),
                bitwise_equal=bool(np.array_equal(actual, expected)),
                registered_tolerance_passed=bool(np.allclose(actual, expected, atol=2e-6, rtol=1e-5)))


def run(binding, spec, device='cuda'):
    runtime.initialize_environment()
    started = time.perf_counter()
    context = spec['source_inner_contexts'][0]
    train = data.load(binding, context['name'], context['outer'], 'train')
    positions = sorted(range(len(train['ids'])), key=lambda index: hashlib.sha256(str(train['ids'][index]).encode()).hexdigest())[:8]
    pack = _subset(train, positions)
    seed = 2024
    initializer = runtime.initializer(binding, seed)
    old, old_metadata = original_model.build('R0', seed, initializer)
    old.to(device).eval()
    inputs = _tensor_inputs(pack, slice(None), device)
    old_inputs = {key: inputs[key] for key in ('raw', 'point_mask', 'reference')}
    with torch.no_grad():
        original_output = old(**old_inputs)
    original_state = old.state_dict()
    rows, initial_states = [], []
    directory = Path(binding['private_root']) / 'model_engineering'
    directory.mkdir(parents=True, exist_ok=True)
    for arm in ('V1', 'V2'):
        model, metadata = build_for_runtime(arm, seed, initializer)
        initial_states.append(parameter_hash(model))
        assert metadata['original_PM16_initial_state_sha256'] == old_metadata['original_PM16_initial_state_sha256']
        for name, value in original_state.items():
            assert torch.equal(model.state_dict()[name], value.detach().cpu()), 'ORIGINAL_PM16_WEIGHT_OR_BUFFER_CHANGED'
        model.to(device).eval()
        before = parameter_hash(model)
        checks = []
        with torch.no_grad():
            original = model(**inputs)
            missing_inputs = dict(inputs, features=torch.zeros_like(inputs['features']))
            physical_missing = model(**missing_inputs)
            all_missing_difference = {name: _comparison(physical_missing[name], original_output[name])
                                      for name in ('queries', 'anchor')}
            for cutoff in (40, 60, 80, 100):
                query = [cutoff, cutoff + 1, 5000]
                expected = model(**inputs, cutoff=cutoff, query_records=query)
                changed = {key: value.clone() for key, value in inputs.items()}
                for key in ('raw', 'reference', 'features'):
                    changed[key][:, cutoff:] = float('nan')
                for key in ('raw', 'reference'):
                    changed[key][~inputs['point_mask']] = float('nan')
                actual = model(**changed, cutoff=cutoff, query_records=query)
                for name in ('queries', 'anchor'):
                    compare = _comparison(actual[name], expected[name])
                    assert compare['bitwise_equal'], 'REAL_SOURCE_PREFIX_OR_MASK_ISOLATION_FAILED'
                    checks.append(dict(cutoff=cutoff, output=name, **compare))
                assert torch.equal(expected['queries'][:, 0], expected['anchor']), 'ANCHOR_ADDED_MORE_THAN_ONCE'

            queries = model.query_records
            permuted = model(**inputs, query_records=queries.flip(0))['queries'].flip(1)
            query_order = _comparison(permuted, original['queries'])
            assert query_order['registered_tolerance_passed'], 'QUERY_PERMUTATION_INCONSISTENT'
            query_chunks = torch.cat([model(**inputs, query_records=part)['queries']
                                      for part in queries.split(32)], dim=1)
            query_batch = _comparison(query_chunks, original['queries'])
            assert query_batch['registered_tolerance_passed'], 'QUERY_CHUNKING_INCONSISTENT'
            sample_chunks = torch.cat([model(**{key: value[start:start + 2] for key, value in inputs.items()})['queries']
                                       for start in range(0, len(pack['ids']), 2)], dim=0)
            sample_batch = _comparison(sample_chunks, original['queries'])
            assert sample_batch['registered_tolerance_passed'], 'SAMPLE_MICROBATCH_INCONSISTENT'

        gradients = gradient_diagnostics(model, pack, device)
        path = directory / (arm + '_initial_state_restore.pt')
        runtime.save(path, dict(model=model.state_dict(), source_test_only=True, optimizer_updates=0))
        recovered, _ = build_for_runtime(arm, seed, initializer)
        recovered.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'], strict=True)
        recovered.to(device).eval()
        with torch.no_grad():
            restored = recovered(**inputs)
        recovery = {name: _comparison(restored[name], original[name]) for name in ('queries', 'anchor')}
        assert all(value['bitwise_equal'] for value in recovery.values()), 'REAL_SOURCE_CHECKPOINT_RESTORE_CHANGED_OUTPUT'
        after = parameter_hash(model)
        assert before == after, 'ENGINEERING_ACCEPTANCE_CHANGED_WEIGHTS_OR_BUFFERS'
        rows.append(dict(arm=arm, seed=seed, metadata=metadata, prefix_checks=checks,
                         original_PM16_weights_buffers_exactly_preserved=True,
                         full_physical_mask_difference_against_original_R0=all_missing_difference,
                         all_missing_interpretation='V1 retains raw-plus-reference ordinary fusion; V2 retains original SR111 routing',
                         query_order=query_order, query_chunking=query_batch, sample_microbatching=sample_batch,
                         gradients=gradients, checkpoint_restore=recovery, checkpoint_archive_sha256=data.sha(path),
                         model_state_before=before, model_state_after=after))
        del model, recovered
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
    assert len(set(initial_states)) == 1, 'V1_V2_FULL_INITIALIZATION_DIFFERS'
    summary = dict(status='PASS', source_only=True, actual_source_cells=len(pack['ids']),
                   source_role='source_train', source_context=context['name'],
                   source_subset_sha256=hashlib.sha256('\n'.join(str(value) for value in pack['ids']).encode()).hexdigest(),
                   authenticated_original_PM16_initializer_sha256=data.sha(initializer),
                   original_PM16_initial_state_sha256=old_metadata['original_PM16_initial_state_sha256'],
                   common_full_initial_state_sha256=initial_states[0], parameters=127089,
                   adapter_parameters=26564, new_optimizer_updates=0, target_label_reads=0,
                   implementation_sha256=data.sha(__file__), model_code_sha256=data.sha(Path(__file__).with_name('model.py')),
                   adapter_code_sha256=data.sha(Path(__file__).with_name('dual_view.py')),
                   mechanism_code_sha256=data.sha(Path(__file__).with_name('mechanism.py')),
                   units=rows, seconds=time.perf_counter() - started,
                   input_feature_qualification='new_Physics48_cache_and_source_train_scaler_required',
                   finite_gradient_evidence_is_real_source=True,
                   private_identifiers_and_arrays_in_public=False)
    data.write(Path(binding['public_root']) / 'ENGINEERING_ACCEPTANCE.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', required=True)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    summary = run(data.read(args.binding), data.read(args.spec), args.device)
    print(summary['status'], summary['actual_source_cells'], summary['new_optimizer_updates'], flush=True)


if __name__ == '__main__':
    main()
