"""Actual source-only forward restoration of all 108 selected new models."""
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
from .independent_replay import dense_prediction, replay_archive
from .model import build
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


def _identity_context(binding, spec, units):
    root, public, private = Path(binding['runtime_root']), Path(binding['public_root']), Path(binding['private_root'])
    spec_path = root / 'SPEC.json'
    lock_sha = runtime.authenticate(binding, spec_path)
    lock = data.read(binding['execution_lock'])
    _require(spec == data.read(spec_path), 'FORWARD_REPLAY_SPEC_ARGUMENT_DIFFERS_FROM_FROZEN_FILE')
    candidate = data.read(public / 'P3_CANDIDATE_LOCK.json')
    expected = spec['development_units'] + spec['fixed_confirmation_units'] + candidate['confirmation_units']
    _require(len(units) == len({unit['name'] for unit in units}) == 108 and
             {unit['name']: unit for unit in units} == {unit['name']: unit for unit in expected},
             'FORWARD_REPLAY_REQUIRES_THE_COMPLETE108_NEW_SOURCE_SELECTIONS')
    scorer_relative = 'scripts/signal_only_4lodo_epo/metrics.py'
    scorer_sha = data.sha(runtime.metrics.__file__)
    _require(scorer_sha == lock['code_sha256'][scorer_relative], 'IMPORTED_SOURCE_SCORER_IDENTITY_CHANGED')
    return lock, lock_sha, scorer_sha


def verify_completed(binding, spec, units):
    """Verify an existing proof without changing its bytes or running encoders."""
    lock, lock_sha, scorer_sha = _identity_context(binding, spec, units)
    root, public, private = Path(binding['runtime_root']), Path(binding['public_root']), Path(binding['private_root'])
    path = public / 'SELECTED_FORWARD_REPLAY.json'
    summary_sha = data.sha(path)
    summary = data.read(path)
    _require(summary['status'] == 'DONE_WITH_EVIDENCE' and summary['accepted_units'] == 108 and
             summary['expected_units'] == 108 and summary['failed_units'] == 0, 'COMPLETED_SOURCE_FORWARD_PROOF_INCOMPLETE')
    _require(summary['implementation_sha256'] == data.sha(__file__) and summary['lock_sha256'] == lock_sha and
             summary['scorer_implementation_sha256'] == scorer_sha, 'COMPLETED_SOURCE_FORWARD_PROOF_CODE_OR_LOCK_CHANGED')
    _require(summary['initialization_restore_amendment_sha256'] == data.sha(root / 'INITIALIZATION_RESTORE_AMENDMENT.json'),
             'COMPLETED_SOURCE_FORWARD_PROOF_INITIALIZATION_AMENDMENT_CHANGED')
    _require(summary['source_only'] is True and summary['target_array_reads'] == 0 and summary['optimizer_updates'] == 0,
             'COMPLETED_FORWARD_PROOF_INFORMATION_BUDGET_CHANGED')
    protocol_path = root / 'ANALYSIS_PROTOCOL_SUPPLEMENT.json'
    protocol_sha = data.sha(protocol_path) if protocol_path.exists() else None
    _require(summary.get('analysis_protocol_supplement_sha256') == protocol_sha,
             'COMPLETED_SOURCE_FORWARD_PROOF_ANALYSIS_PROTOCOL_CHANGED')
    expected = {unit['name']: unit for unit in units}
    records = summary['records']
    _require(len(records) == 108 and {row['unit']['name']: row['unit'] for row in records} == expected,
             'COMPLETED_SOURCE_FORWARD_PROOF_UNIT_MATRIX_CHANGED')
    for row in records:
        unit = row['unit']
        directory = private / 'fits' / unit['name']
        receipt_path = public / 'fits' / (unit['name'] + '.json')
        receipt = data.read(receipt_path)
        _require(data.sha(receipt_path) == row['source_fit_receipt_sha256'] and receipt['unit'] == unit and
                 receipt['lock_sha256'] == lock_sha and receipt['target_used_for_selection'] is False,
                 'COMPLETED_SOURCE_FORWARD_PROOF_FIT_RECEIPT_CHANGED')
        initial = lock['initializations'][unit['arm'] + '/' + str(unit['seed'])]['initial_state_sha256']
        _require(row['registered_initial_state_sha256'] == receipt['build']['initial_state_sha256'] == initial,
                 'COMPLETED_SOURCE_FORWARD_PROOF_INITIAL_STATE_CHANGED')
        _require(data.sha(directory / 'selected.pt') == row['selected_checkpoint_sha256'] == receipt['selected_checkpoint_sha256'] and
                 data.sha(directory / 'source_validation.npz') == row['selected_source_archive_sha256'] == receipt['validation_archive_sha256'],
                 'COMPLETED_SOURCE_FORWARD_PROOF_SELECTED_ARTIFACT_CHANGED')
        _require(row['source_manifest_sha256'] == data.sha(private / 'data' / unit['context'] / 'MANIFEST.json'),
                 'COMPLETED_SOURCE_FORWARD_PROOF_DATA_MANIFEST_CHANGED')
        _require(row['model_state_unchanged'] and row['selected_state_before'] == row['selected_state_after'] and
                 row['registered_tolerance_passed'], 'COMPLETED_SOURCE_FORWARD_PROOF_STATE_OR_PREDICTION_FAILED')
        _require(data.read(public / 'selected_forward_replay' / (unit['name'] + '.json')) == row,
                 'COMPLETED_SOURCE_FORWARD_UNIT_PROOF_CHANGED')
    _require(data.sha(path) == summary_sha, 'COMPLETED_SOURCE_FORWARD_PROOF_CHANGED_DURING_VERIFICATION')
    return summary


def run(binding, spec, units, device='cuda'):
    """Restore selected source artifacts after unified scoring without reselection."""
    runtime.initialize_environment()
    lock, lock_sha, scorer_sha = _identity_context(binding, spec, units)
    root, public, private = Path(binding['runtime_root']), Path(binding['public_root']), Path(binding['private_root'])
    previous_path = public / 'SELECTED_FORWARD_REPLAY.json'
    if previous_path.exists():
        previous = data.read(previous_path)
        if previous.get('status') == 'DONE_WITH_EVIDENCE' and previous.get('implementation_sha256') == data.sha(__file__):
            return verify_completed(binding, spec, units)
        history = private / 'selected_forward_replay_history' / (data.sha(previous_path) + '.json')
        if not history.exists():
            data.write(history, previous)
    records, failures = [], []
    started = time.perf_counter()
    for unit in units:
        try:
            result = _unit(binding, spec, unit, lock, lock_sha, scorer_sha, device)
            records.append(result)
            print('SELECTED_SOURCE_FORWARD_REPLAY', unit['name'], result['status'],
                  result['prediction_comparisons']['queries']['maximum_absolute_difference'], flush=True)
        except Exception as error:
            message = str(error)
            failure = dict(status='ENGINEERING_FAILURE_RETAINED', unit=unit, type=type(error).__name__,
                           message=message, traceback=traceback.format_exc(), target_array_reads=0, optimizer_updates=0)
            data.write(private / 'selected_forward_replay' / unit['name'] / 'FAILURE.json', failure)
            failures.append(dict(status='ENGINEERING_FAILURE_RETAINED', unit=unit, type=type(error).__name__,
                                 error_code=message if re.fullmatch(r'[A-Z0-9_]+', message) else type(error).__name__,
                                 private_failure_details_retained=True))
        finally:
            gc.collect()
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
    accepted = sum(record['registered_tolerance_passed'] for record in records)
    summary = dict(status='DONE_WITH_EVIDENCE' if accepted == 108 else 'PARTIAL_WITH_RETAINED_FAILURES',
                   expected_units=108, evaluated_units=len(records), accepted_units=accepted,
                   failed_units=108 - accepted, engineering_failed_units=len(failures), records=records, failures=failures,
                   registered_prediction_tolerance=dict(atol=REGISTERED_ATOL, rtol=REGISTERED_RTOL,
                                                        reference='saved_selected_source_validation_arrays'),
                   tight_absolute_tolerance=TIGHT_ABSOLUTE_TOLERANCE,
                   tight_1e10_units=sum(record['tight_1e10_absolute_passed'] for record in records),
                   bitwise_equal_units=sum(record['bitwise_array_equal'] for record in records),
                   tight_tolerance_is_not_an_engineering_acceptance_requirement=True,
                   lock_sha256=lock_sha, initialization_restore_amendment_sha256=data.sha(root / 'INITIALIZATION_RESTORE_AMENDMENT.json'),
                   analysis_protocol_supplement_sha256=data.sha(root / 'ANALYSIS_PROTOCOL_SUPPLEMENT.json') if (root / 'ANALYSIS_PROTOCOL_SUPPLEMENT.json').exists() else None,
                   dense_error_bound='convex_interpolation_of_query_tolerance_plus_eight_FP64_eps_roundoff',
                   implementation_sha256=data.sha(__file__), scorer_implementation_sha256=scorer_sha,
                   audit_stage='source_validation_final_artifact_audit_after_unified_scoring',
                   source_audit_reselects_checkpoints=False, target_inputs_used_for_audit=False,
                   source_only=True, target_array_reads=0, optimizer_updates=0,
                   new_large_prediction_archives_saved=False, seconds=time.perf_counter() - started)
    data.write(public / 'SELECTED_FORWARD_REPLAY.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', required=True)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--units', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    result = run(data.read(args.binding), data.read(args.spec), data.read(args.units), args.device)
    print(json.dumps(dict(status=result['status'], accepted_units=result['accepted_units'], failed_units=result['failed_units'])))
    if result['status'] != 'DONE_WITH_EVIDENCE':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
