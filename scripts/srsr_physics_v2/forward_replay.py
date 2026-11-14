"""Actual source-only forward restoration of V2's 84 selected new models."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time
import traceback

import numpy as np
import torch

from . import data, runtime
from scripts.srsr_physics_v1.independent_replay import dense_prediction, replay_archive
from .model import build_for_runtime as build
from scripts.signal_only_4lodo_epo.model import parameter_hash


REGISTERED_ATOL = 2e-6
REGISTERED_RTOL = 1e-5
TIGHT_ABSOLUTE_TOLERANCE = 1e-10


def _require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _array_sha(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _comparison(restored, stored, absolute_limit=None):
    left, right = np.asarray(restored), np.asarray(stored)
    _require(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(),
             'SOURCE_FORWARD_COMPARISON_GEOMETRY_OR_NONFINITE')
    difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
    pointwise_limit = REGISTERED_ATOL + REGISTERED_RTOL * np.abs(right.astype(np.float64))
    limit = pointwise_limit if absolute_limit is None else np.asarray(absolute_limit, dtype=np.float64)
    _require(limit.shape == right.shape and np.isfinite(limit).all() and (limit >= 0).all(),
             'FINITE_MATCHED_REGISTERED_REPLAY_ERROR_BOUND_REQUIRED')
    nonzero = np.abs(right.astype(np.float64)) > 0
    relative = difference[nonzero] / np.abs(right.astype(np.float64))[nonzero]
    bitwise = left.dtype == right.dtype and np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes()
    return dict(shape=list(left.shape), bitwise_array_equal=bitwise,
                maximum_absolute_difference=float(difference.max(initial=0.)),
                maximum_relative_difference_on_nonzero_reference=float(relative.max()) if relative.size else None,
                registered_tolerance_passed=bool((difference <= limit).all()),
                registered_tolerance_exceeding_values=int((difference > limit).sum()),
                registered_limit_source='pointwise_original_tolerance' if absolute_limit is None else 'linear_interpolation_of_original_query_error_bounds',
                pointwise_original_tolerance_passed=bool((difference <= pointwise_limit).all()),
                tight_1e10_absolute_passed=bool((difference <= TIGHT_ABSOLUTE_TOLERANCE).all()),
                tight_1e10_exceeding_values=int((difference > TIGHT_ABSOLUTE_TOLERANCE).sum()),
                values=int(difference.size))


def _archive_identity(archive, pack):
    keys = ('ids', 'domains', 'target_encoded', 'score_mask')
    identity = {}
    for key in keys:
        _require(key in archive.files, 'SELECTED_SOURCE_ARCHIVE_MISSING_' + key.upper())
        stored, current = np.asarray(archive[key]), np.asarray(pack[key])
        if key in ('ids', 'domains'):
            identical = np.array_equal(stored.astype(str), current.astype(str))
        else:
            identical = np.array_equal(stored, current, equal_nan=True)
        _require(identical, 'SOURCE_FROZEN_ARRAY_IDENTITY_MISMATCH_' + key.upper())
        identity[key] = dict(exactly_equal=True, sha256=_array_sha(current))
    for key in ('loss_mask', 'legacy_score_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'capacity_state'):
        if key in archive.files:
            _require(np.array_equal(archive[key], pack[key], equal_nan=True),
                     'OPTIONAL_SOURCE_FROZEN_ARRAY_IDENTITY_MISMATCH_' + key.upper())
            identity[key] = dict(exactly_equal=True, sha256=_array_sha(pack[key]))
        else:
            identity[key] = dict(status='NOT_SAVED_IN_ORIGINAL_SELECTED_ARCHIVE')
    if 'query_records' in archive.files:
        _require(np.array_equal(archive['query_records'], data.QUERY), 'SAVED_SOURCE_QUERY_GRID_CHANGED')
    return identity


def _unit(binding, spec, unit, lock, lock_sha, scorer_sha, device):
    runtime.assert_registered_unit(binding, spec, unit)
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    directory = private / 'fits' / unit['name']
    receipt_path = public / 'fits' / (unit['name'] + '.json')
    receipt = data.read(receipt_path)
    _require(receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['unit'] == unit and
             receipt['lock_sha256'] == lock_sha and receipt['target_used_for_selection'] is False,
             'SELECTED_SOURCE_FIT_IDENTITY_OR_SELECTION_CHANGED')
    expected_initial = lock['initializations'][unit['arm'] + '/' + str(unit['seed'])]['initial_state_sha256']
    _require(receipt['build']['initial_state_sha256'] == expected_initial, 'SELECTED_FIT_INITIALIZER_DIFFERS_FROM_PRIMARY_LOCK')
    selected_path, archive_path = directory / 'selected.pt', directory / 'source_validation.npz'
    selected_sha, archive_sha = data.sha(selected_path), data.sha(archive_path)
    _require(selected_sha == receipt['selected_checkpoint_sha256'], 'SELECTED_SOURCE_CHECKPOINT_SHA_CHANGED')
    _require(archive_sha == receipt['validation_archive_sha256'], 'SELECTED_SOURCE_ARCHIVE_SHA_CHANGED')
    old_replay = replay_archive(archive_path, receipt_path, tolerance=TIGHT_ABSOLUTE_TOLERANCE)
    _require(old_replay['status'] == 'PASS', 'ORIGINAL_SOURCE_ARCHIVE_SCORER_REPLAY_FAILED')

    # Both roles are authenticated from the same frozen fold/context as fit().
    train = data.load(binding, unit['context'], unit['fold'], 'train')
    val = data.load(binding, unit['context'], unit['fold'], 'val')
    original_train = train
    val, negative_control = data.negative_features(val, original_train, unit['arm'])
    with np.load(archive_path, allow_pickle=False) as archive:
        source_identity = _archive_identity(archive, val)
        _require(all(key in archive.files for key in ('queries', 'learned_anchor', 'prediction')),
                 'SELECTED_SOURCE_PREDICTION_COMPONENTS_REQUIRED')
        stored = {key: np.array(archive[key], copy=True) for key in ('queries', 'learned_anchor', 'prediction')}
    _require(np.array_equal(val['query_records'], data.QUERY), 'FROZEN_VALIDATION_QUERY_GRID_CHANGED')

    model, metadata = build(unit['arm'], unit['seed'], runtime.initializer(binding, unit['seed']))
    checkpoint = torch.load(selected_path, map_location='cpu', weights_only=False)
    _require(checkpoint['unit'] == unit and checkpoint['lock_sha256'] == lock_sha and
             checkpoint['state']['update'] == receipt['selected_update'], 'SELECTED_SOURCE_CHECKPOINT_METADATA_CHANGED')
    _require(checkpoint['initial_state_sha256'] == expected_initial, 'CHECKPOINT_REGISTERED_INITIALIZER_CHANGED')
    model.load_state_dict(checkpoint['model'], strict=True)
    _require(np.array_equal(model.query_records.detach().cpu().numpy(), data.QUERY),
             'RESTORED_MODEL_QUERY_BUFFER_CHANGED')
    model.to(device).eval()
    before = parameter_hash(model)
    started = time.perf_counter()
    restored = runtime.predict(model, runtime.tensor_pack(val, device), microbatch=8)
    forward_seconds = time.perf_counter() - started
    after = parameter_hash(model)
    _require(before == after, 'SOURCE_RESTORATION_FORWARD_UPDATED_PARAMETERS_OR_BUFFERS')
    dense_internal = _comparison(restored['prediction'], dense_prediction(restored['queries']))
    _require(dense_internal['registered_tolerance_passed'], 'RESTORED_FORWARD_DENSE_INTERPOLATION_IDENTITY_CHANGED')
    dense_limit = dense_prediction(REGISTERED_ATOL + REGISTERED_RTOL * np.abs(stored['queries']))
    interpolation_scale = dense_prediction(np.abs(stored['queries']) + np.abs(restored['queries']))
    dense_limit += 8 * np.finfo(np.float64).eps * np.maximum(interpolation_scale, 1.)
    comparisons = {name: _comparison(restored[name], stored[name]) for name in ('queries', 'learned_anchor')}
    comparisons['prediction'] = _comparison(restored['prediction'], stored['prediction'], absolute_limit=dense_limit)
    passed = all(row['registered_tolerance_passed'] for row in comparisons.values())
    _require(data.sha(selected_path) == selected_sha and data.sha(archive_path) == archive_sha,
             'SELECTED_SOURCE_ARTIFACT_CHANGED_DURING_FORWARD_REPLAY')
    result = dict(status='DONE_WITH_EVIDENCE' if passed else 'REGISTERED_FORWARD_TOLERANCE_FAILED', unit=unit,
                  lock_sha256=lock_sha, selected_checkpoint_sha256=selected_sha,
                  source_fit_receipt_sha256=data.sha(receipt_path),
                  selected_source_archive_sha256=archive_sha, selected_update=receipt['selected_update'],
                  registered_initial_state_sha256=expected_initial,
                  constructor_initial_state_sha256=metadata['initial_state_sha256'],
                  selected_state_before=before, selected_state_after=after, model_state_unchanged=before == after,
                  nominal_trainable_parameters=metadata['nominal_trainable_parameters'], source_cells=len(val['ids']),
                  source_frozen_array_identity=source_identity,
                  source_manifest_sha256=data.sha(private / 'data' / unit['context'] / 'MANIFEST.json'),
                  scorer_implementation_sha256=scorer_sha,
                  stored_array_metric_replay=dict(status=old_replay['status'], tolerance=TIGHT_ABSOLUTE_TOLERANCE,
                                                  maximum_dense_difference=old_replay['dense_maximum_absolute_error']),
                  prediction_comparisons=comparisons, registered_tolerance_passed=passed,
                  restored_dense_internal_comparison=dense_internal,
                  tight_1e10_absolute_passed=all(row['tight_1e10_absolute_passed'] for row in comparisons.values()),
                  bitwise_array_equal=all(row['bitwise_array_equal'] for row in comparisons.values()),
                  negative_feature_control=negative_control, source_role='source_validation_only',
                  target_array_reads=0, optimizer_updates=0, model_restore_prediction_calls=1,
                  encoder_forward_microbatches=(len(val['ids']) + 7) // 8,
                  forward_seconds=forward_seconds, device=str(device), new_large_prediction_archive_saved=False,
                  forward_replay_implementation_sha256=data.sha(__file__))
    data.write(public / 'selected_forward_replay' / (unit['name'] + '.json'), result)
    del model, checkpoint, restored, train, val, stored
    return result


def run(binding, spec, units, device='cuda'):
    """Restore every selected source model before target access, without updates."""
    runtime.initialize_environment()
    expected = spec['development_units'] + spec['fixed_confirmation_units']
    assert len(units) == 84 and units == expected
    root, public = Path(binding['runtime_root']), Path(binding['public_root'])
    lock_sha = runtime.authenticate(binding, root/'SPEC.json')
    lock = data.read(binding['execution_lock'])
    scorer_sha = data.sha(runtime.metrics.__file__)
    assert scorer_sha == lock['code_sha256']['scripts/signal_only_4lodo_epo/metrics.py']
    records = []
    for unit in units:
        path = public/'selected_forward_replay'/(unit['name']+'.json')
        if path.exists():
            previous = data.read(path)
            receipt = data.read(public/'fits'/(unit['name']+'.json'))
            assert previous['lock_sha256'] == lock_sha
            assert previous['selected_checkpoint_sha256'] == receipt['selected_checkpoint_sha256']
            assert previous['registered_tolerance_passed'] and previous['optimizer_updates'] == 0
            assert previous['forward_replay_implementation_sha256'] == data.sha(__file__)
            records.append(previous)
        else:
            record = _unit(binding, spec, unit, lock, lock_sha, scorer_sha, device)
            assert record['registered_tolerance_passed']
            records.append(record)
        print('SELECTED_SOURCE_REPLAY', unit['name'], len(records), flush=True)
        gc.collect()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
    result = dict(status='DONE_WITH_EVIDENCE', expected_units=84, accepted_units=len(records),
                  bitwise_array_equal_units=sum(row['bitwise_array_equal'] for row in records),
                  failed_units=0, source_only=True, target_array_reads=0, optimizer_updates=0,
                  before_target_evaluation=True, lock_sha256=lock_sha,
                  implementation_sha256=data.sha(__file__), records=records)
    data.write(public/'SELECTED_FORWARD_REPLAY.json', result)
    return result
