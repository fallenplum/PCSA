"""Read-only local verification of 20 new fits and 96 core prediction archives.

No model is constructed or forwarded, and no optimizer is instantiated or run.
Run after starting the ordinary result bridge; finished fit markers are audited
incrementally. All public output contains only unit names, counts and hashes.
"""
from pathlib import Path
import argparse
import hashlib
import math
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_signal_confirmation import common as c

torch.set_num_threads(2)
SUPPORT_KEYS = ('target_encoded', 'score_mask', 'loss_mask', 'ids', 'domains',
                'legacy_score_mask', 'anchor_label_encoded', 'anchor_capacity_state')
_TRAIN = {}
_REFERENCES = {}


def _training_support(fold):
    if fold not in _TRAIN:
        # common.load_data authenticates the frozen cache, local fallback and
        # old auxiliary support hash. RAW arrays are immediately discarded.
        pack = c.load_data(fold, 'train')
        cap = pack['capacity_state']
        assert pack['loss_mask'].dtype == np.bool_
        assert cap.shape[0] == len(pack['raw'])
        _TRAIN[fold] = dict(
            query=pack['loss_mask'][:, c.QUERY-1].copy(),
            anchor=(pack['anchor_capacity_state'] == 1).copy(),
            auxiliary={k: (cap[:, k-1] == 1).copy() for k in (40, 60, 80)})
        del pack, cap
    return _TRAIN[fold]


def _reference(fold, role):
    key = (fold, role)
    if key not in _REFERENCES:
        pack = c.load_data(fold, 'val' if role == 'source' else 'test')
        _REFERENCES[key] = {name: pack[name] for name in SUPPORT_KEYS}
        del pack
    return _REFERENCES[key]


def _same_support(archive, reference):
    for key in SUPPORT_KEYS:
        np.testing.assert_array_equal(archive[key], reference[key])
    assert archive['score_mask'].dtype == np.bool_
    assert archive['loss_mask'].dtype == np.bool_


def _point_mape(archive):
    """Independent full-future point weighting with the frozen FP32 conversion."""
    p = (np.float32(.8)+np.float32(.2)*archive['prediction'].astype(np.float32)).astype(np.float64)
    y = (np.float32(.8)+np.float32(.2)*archive['target_encoded'].astype(np.float32)).astype(np.float64)
    mask = archive['score_mask'].copy()
    mask[:, :100] = False
    mask &= y > .01
    weighted, points = 0., 0
    for i in range(len(p)):
        keep = mask[i]
        count = int(keep.sum())
        if not count:
            continue
        assert np.isfinite(p[i, keep]).all() and np.isfinite(y[i, keep]).all()
        cell = float(100*np.mean(np.abs(p[i, keep]-y[i, keep])/y[i, keep]))
        weighted += cell*count
        points += count
    assert points > 0
    return weighted/points, points


def _finite_tensors(value):
    if torch.is_tensor(value):
        assert bool(torch.isfinite(value).all())
    elif isinstance(value, dict):
        for child in value.values():
            _finite_tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _finite_tensors(child)


def _new_units():
    rows = {u['name']: u for u in c.units() if u['action'] == 'new_train'}
    assert len(rows) == 20
    return rows


def audit_one(name):
    """Audit one completed, fully downloaded source trajectory, without inference."""
    expected = _new_units()
    assert name in expected and Path(name).name == name
    marker = c.read(c.PRIVATE/'bridge_receipts'/('fits_'+name+'.json'))
    assert marker['status'] == 'DOWNLOADED_HASH_VERIFIED'
    assert marker['unit'] == name and marker['kind'] == 'fits'
    root = c.PRIVATE/'fits'/name
    receipt = c.read(c.PUBLIC/'fits'/(name+'.json'))
    unit = receipt['unit']
    lock = c.read(c.REPORT/'EXPERIMENT_LOCK.json')
    cfg = receipt['configuration']
    assert receipt['status'] == 'COMPLETE' and unit == expected[name]
    assert receipt['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    assert cfg == lock['configurations'][unit['arm']]
    assert cfg['precision'] == 'FP32' and cfg['batch_size'] == 32
    assert cfg['auxiliary_cutoffs'] == [40, 60, 80] and cfg['auxiliary_cutoff_weight'] == .25
    initial = lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
    assert receipt['build']['initial_state_sha256'] == initial
    for filename, field in (('selected.pt', 'selected_checkpoint_sha256'),
                            ('last.pt', 'resume_checkpoint_sha256'),
                            ('history.json', 'history_sha256'),
                            ('source_validation.npz', 'validation_archive_sha256')):
        assert c.sha(root/filename) == receipt[field], filename

    support = _training_support(unit['fold'])
    query, anchor = support['query'], support['anchor']
    epoch, cursor, update, samples, successful_samples, skips = 1, 0, 0, 0, 0, 0
    order, order_epoch = None, None
    cutoff_counts = {str(k): 0 for k in (40, 60, 80)}
    totals = dict(main_future_label_presentations=0, main_anchor_label_presentations=0,
                  auxiliary_future_label_presentations=0, auxiliary_anchor_label_presentations=0,
                  training_main_forward_microbatches=0, training_auxiliary_forward_microbatches=0)
    cuda_seconds = 0.
    steps = sorted((root/'steps').glob('*.json'))
    for attempt, path in enumerate(steps, 1):
        row = c.read(path)
        assert path.stem == f'{attempt:07}'
        if order_epoch != epoch:
            generator = np.random.default_rng(np.random.SeedSequence([int(unit['seed']), epoch, 20261030]))
            order = generator.permutation(len(query)).astype(np.int64)
            order_epoch = epoch
        ix = order[cursor:cursor+32]
        assert row['attempt'] == attempt and row['epoch'] == epoch
        assert row['samples'] == len(ix)
        assert row['batch_indices_sha256'] == hashlib.sha256(ix.astype(np.int64).tobytes()).hexdigest()
        qden, aden = int(query[ix].sum()), int(anchor[ix].sum())
        cutoff = (40, 60, 80)[update % 3]
        auxden = int(support['auxiliary'][cutoff][ix].sum())
        assert row['query_denominator'] == qden and row['anchor_denominator'] == aden
        assert row['auxiliary_cutoff'] == cutoff
        assert row['auxiliary_query_denominator'] == qden
        assert row['auxiliary_anchor_denominator'] == auxden
        assert row['recovery_denominator'] == row['alignment_denominator'] == 0
        loss = row['losses']
        assert all(math.isfinite(v) and v >= 0 for v in loss.values())
        assert math.isclose(loss['public'], loss['future_query']+loss['anchor'], rel_tol=1e-5, abs_tol=1e-7)
        assert loss['recovery'] == loss['alignment'] == 0
        assert qden or loss['future_query'] == 0
        assert aden or loss['anchor'] == 0
        if not qden and not auxden:
            assert loss['auxiliary'] == 0
        finite = row['gradient_finite']
        assert type(finite) is bool and finite, 'COMPLETED_FP32_FIT_CANNOT_HAVE_SKIPPED_NONFINITE_GRADIENT'
        update += int(finite)
        skips += int(not finite)
        samples += len(ix)
        successful_samples += len(ix)*int(finite)
        cursor += len(ix)
        if cursor == len(query):
            epoch, cursor = epoch+1, 0
        assert row['update'] == update and row['next_epoch'] == epoch and row['next_cursor'] == cursor
        assert len(row['gradient_intent_sha256']) == 64
        int(row['gradient_intent_sha256'], 16)
        cutoff_counts[str(cutoff)] += 1
        totals['main_future_label_presentations'] += qden
        totals['main_anchor_label_presentations'] += aden
        totals['auxiliary_future_label_presentations'] += qden
        totals['auxiliary_anchor_label_presentations'] += auxden
        batches = (len(ix)+cfg['microbatch']-1)//cfg['microbatch']
        totals['training_main_forward_microbatches'] += batches
        totals['training_auxiliary_forward_microbatches'] += batches
        seconds = row['cuda_event_seconds']
        assert math.isfinite(seconds) and seconds >= 0
        cuda_seconds += seconds
    assert 2500 <= update <= 4000 and update % 100 == 0
    assert len(steps) == receipt['attempts'] and update == receipt['successful_updates']
    assert skips == receipt['amp_skips'] == 0
    assert samples == receipt['sample_presentations'] == receipt['auxiliary_input_presentations']
    assert successful_samples == receipt['successful_sample_presentations']
    assert receipt['auxiliary_cutoff_counts'] == cutoff_counts
    for key, value in totals.items():
        assert receipt[key] == value, key
    assert math.isclose(cuda_seconds, receipt['cuda_event_seconds'], rel_tol=1e-10, abs_tol=1e-6)

    history = c.read(root/'history.json')
    assert len(history) == receipt['validation_count'] == update//100
    best, best_update, stale, max_point_difference = float('inf'), None, 0, 0.
    reference = _reference(unit['fold'], 'source')
    for number, row in enumerate(history, 1):
        assert row['update'] == number*100 and row['attempt'] == number*100
        path = (root/row['validation_archive_path']).resolve()
        assert path.is_relative_to(root.resolve()) and c.sha(path) == row['validation_archive_sha256']
        cp = (root/row['cell_archive_path']).resolve()
        assert cp.is_relative_to(root.resolve()) and c.sha(cp) == row['cell_archive_sha256']
        with np.load(path, allow_pickle=False) as archive:
            _same_support(archive, reference)
            score, points = _point_mape(archive)
        saved = row['source_validation']['full']['point_MAPE']
        difference = abs(score-saved)
        max_point_difference = max(max_point_difference, difference)
        assert difference <= 1e-11*max(1., abs(saved))
        assert row['source_validation']['full']['points'] == points
        # Replay the exact stored selection scalar after independent arithmetic
        # verification; do not reselect on cross-runtime summation roundoff.
        improved = saved < best-1e-12
        if improved:
            best, best_update = saved, row['update']
        stale = 0 if row['update'] <= 1500 or improved else stale+1
        assert row['selected'] == improved and row['stale'] == stale
        assert number == len(history) or not(row['update'] == 4000 or stale >= 10)
    assert best_update == receipt['selected_update'] and (update == 4000 or stale >= 10)
    assert receipt['cap_reached'] == (update == 4000)
    assert receipt['patience_reached'] == (stale >= 10)
    with np.load(root/'source_validation.npz', allow_pickle=False) as archive:
        _same_support(archive, reference)
        selected_score, _ = _point_mape(archive)
    assert abs(selected_score-best) <= 1e-11*max(1., abs(best))
    assert receipt['source_validation'] == next(row['source_validation'] for row in history if row['update'] == best_update)

    schema = None
    for filename, expected_update in (('selected.pt', best_update), ('last.pt', update)):
        checkpoint = torch.load(root/filename, map_location='cpu', weights_only=False)
        state = checkpoint['state']
        assert checkpoint['unit'] == unit and checkpoint['lock_sha256'] == receipt['lock_sha256']
        assert checkpoint['initial_state_sha256'] == initial
        assert state['update'] == state['attempt'] == expected_update
        assert state['last_validated'] == expected_update and state['best_update'] == best_update
        assert len(state['history']) == expected_update//100
        assert checkpoint['scaler'] == {}
        assert set(checkpoint['rng']) == {'python', 'numpy', 'torch', 'cuda'}
        optimizer = checkpoint['optimizer']
        steps_in_optimizer = [float(v['step']) for v in optimizer['state'].values() if 'step' in v]
        assert steps_in_optimizer and max(steps_in_optimizer) == expected_update
        assert all(0 <= value <= expected_update for value in steps_in_optimizer)
        for group in optimizer['param_groups']:
            assert group['lr'] == cfg['learning_rate'] and group['weight_decay'] == cfg['weight_decay']
            assert tuple(group['betas']) == tuple(cfg['betas']) and group['eps'] == cfg['eps']
            assert group['amsgrad'] == cfg['amsgrad']
        _finite_tensors(checkpoint['model'])
        _finite_tensors(optimizer['state'])
        current = [(key, tuple(value.shape), str(value.dtype)) for key, value in checkpoint['model'].items()]
        if schema is None:
            schema = current
        else:
            assert current == schema
            assert state['epoch'] == epoch and state['cursor'] == cursor
            assert state['samples'] == samples and state['successful_samples'] == successful_samples
            assert state['aux_input_presentations'] == samples
        del checkpoint, optimizer, state
    return dict(status='PASS', unit=name, successful_updates=update, attempts=len(steps),
                AMP_skips=skips, sample_presentations=samples, selected_update=best_update,
                step_records_verified=len(steps), validation_snapshots_recomputed=len(history),
                maximum_independent_point_MAPE_difference=max_point_difference,
                checkpoint_restores=2, input_index_hash_dtype='explicit_numpy_int64',
                source_receipt_sha256=c.sha(c.PUBLIC/'fits'/(name+'.json')),
                model_forwards=0, optimizer_calls=0, target_arrays_read=0)


def verify_local_evaluations():
    """Check only this round's 48 units / 96 archives against frozen support."""
    c.verify_source_seal()
    units = c.units()
    expected = {u['name']: u for u in units}
    assert len(expected) == 48
    actual = {p.stem for p in (c.PUBLIC/'evaluation_receipts').glob('*.json')}
    assert actual == set(expected)
    archive_count, comparisons, max_interpolation_difference = 0, 0, 0.
    for name, unit in expected.items():
        marker = c.read(c.PRIVATE/'bridge_receipts'/('evaluations_'+name+'.json'))
        assert marker['status'] == 'DOWNLOADED_HASH_VERIFIED' and marker['unit'] == name
        receipt = c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'))
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        assert receipt['source_selection_seal_sha256'] == c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
        assert receipt['target_used_for_selection'] is False and receipt['new_optimizer_updates'] == 0
        assert receipt['reused_archives'] == (unit['action'] == 'reuse')
        for role in ('source', 'target'):
            path = c.PRIVATE/'evaluations'/name/(role+'.npz')
            assert c.sha(path) == receipt['outputs'][role]['archive_sha256']
            reference = _reference(unit['fold'], role)
            with np.load(path, allow_pickle=False) as archive:
                _same_support(archive, reference)
                q = archive['queries']
                assert q.shape == (len(reference['ids']), 128) and np.isfinite(q).all()
                assert archive['learned_anchor'].shape == (len(q),) and np.isfinite(archive['learned_anchor']).all()
                prediction = archive['prediction']
                assert prediction.shape == (len(q), 5000) and np.isfinite(prediction).all()
                interpolated = np.stack([np.interp(np.arange(1, 5001), c.QUERY, row) for row in q])
                difference = float(np.max(np.abs(prediction-interpolated)))
                max_interpolation_difference = max(max_interpolation_difference, difference)
                assert difference <= 1e-12
            archive_count += 1
            comparisons += len(SUPPORT_KEYS)
    assert archive_count == 96
    output = dict(status='PASS', new_training_units=20, reused_units=28, core_evaluation_units=48,
                  local_prediction_archives_SHA_verified=96, support_arrays_checked=comparisons,
                  identical_support_across_models_within_each_fold_role=True,
                  original_frozen_cache_support_verified=True,
                  maximum_query_to_dense_interpolation_difference=max_interpolation_difference,
                  interpolation_arithmetic_tolerance=1e-12,
                  exact_archived_bytes_authenticated_separately_by_SHA=True,
                  frozen_target_reference_archives_decoded=4,
                  target_prediction_archives_decoded_after_source_seal=48,
                  old_200_prediction_archives_reaudited=False,
                  new_model_forwards=0, new_optimizer_calls=0,
                  verifier_sha256=c.sha(Path(__file__)))
    c.write(c.PUBLIC/'LOCAL_FINAL_IDENTITY_AND_SUPPORT_VERIFICATION.json', output)
    return output


def main(once=False):
    c.verify_lock()
    expected = _new_units()
    path = c.PUBLIC/'SOURCE_LEDGER_INDEPENDENT_AUDIT.json'
    checked = {}
    if path.exists():
        old = c.read(path)
        assert old['verifier_sha256'] == c.sha(Path(__file__))
        checked = old.get('units', {})
        assert set(checked) <= set(expected)
        for name, row in checked.items():
            assert row['source_receipt_sha256'] == c.sha(c.PUBLIC/'fits'/(name+'.json'))
    while True:
        for name in expected:
            marker = c.PRIVATE/'bridge_receipts'/('fits_'+name+'.json')
            if name in checked or not marker.exists():
                continue
            try:
                checked[name] = audit_one(name)
            except BaseException as error:
                c.write(c.PUBLIC/'LOCAL_ARTIFACT_AUDIT_FAILURE.json', dict(
                    status='FAILED_RETAINED', unit=name, exception_type=type(error).__name__,
                    new_model_forwards=0, new_optimizer_calls=0, verifier_sha256=c.sha(Path(__file__))))
                raise
            print('LOCAL_SOURCE_AUDIT_PASS', name, len(checked), flush=True)
        source_done = len(checked) == 20
        total_updates = sum(row['successful_updates'] for row in checked.values())
        assert total_updates <= 80000
        c.write(path, dict(status='PASS_ALL_NEW_SOURCE_UNITS' if source_done else 'PASS_AVAILABLE_UNITS_REMAINDER_PENDING',
                          units=checked, new_training_units_verified=len(checked),
                          successful_updates=total_updates,
                          step_records_verified=sum(row['step_records_verified'] for row in checked.values()),
                          validation_snapshots_recomputed=sum(row['validation_snapshots_recomputed'] for row in checked.values()),
                          new_model_forwards=0, new_optimizer_calls=0, target_arrays_read=0,
                          verifier_sha256=c.sha(Path(__file__))))
        evaluations_ready = all((c.PRIVATE/'bridge_receipts'/('evaluations_'+u['name']+'.json')).exists() for u in c.units())
        if source_done and (c.PUBLIC/'COMPLETE.json').exists() and evaluations_ready:
            verify_local_evaluations()
            print('LOCAL_ALL_20_SOURCE_AND_96_ARCHIVES_PASS', flush=True)
            return
        if once:
            print('LOCAL_AUDIT_PARTIAL', len(checked), 'OF_20; EVALUATION_READY', evaluations_ready, flush=True)
            return
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true', help='Check only artifacts available now, then return.')
    main(parser.parse_args().once)
