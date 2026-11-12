"""Independent native arithmetic, selection-ledger and checkpoint replay.

This reference does not call the production scoring or interpolation functions.
It makes no optimizer update and does not select a new model.
"""
from __future__ import annotations

import gc
import hashlib
from pathlib import Path

import numpy as np

from . import common as c


WINDOWS = {'full': (101, 5000), 'near': (101, 200), 'mid': (201, 500),
    'far800': (501, 800), 'far1000': (501, 1000), 'tail': (1001, 5000)}


class Checks:
    def __init__(self):
        self.count, self.maximum_absolute_difference = 0, 0.

    def compare(self, actual, expected, label=''):
        if isinstance(expected, dict):
            c.require(isinstance(actual, dict) and set(actual) == set(expected),
                'REPLAY_KEYS_'+label)
            for key in expected:
                self.compare(actual[key], expected[key], label+'/'+key)
        elif isinstance(expected, (list, tuple)):
            c.require(isinstance(actual, (list, tuple)) and len(actual) == len(expected),
                'REPLAY_LENGTH_'+label)
            for index, (a, e) in enumerate(zip(actual, expected)):
                self.compare(a, e, label+'/'+str(index))
        elif isinstance(expected, (float, int, np.number)) and not isinstance(expected, (bool, np.bool_)):
            difference = abs(float(actual)-float(expected))
            self.maximum_absolute_difference = max(self.maximum_absolute_difference, difference)
            c.require(np.isfinite(difference)
                and difference <= 1e-11*max(1., abs(float(expected))), 'REPLAY_NUMBER_'+label)
            self.count += 1
        else:
            c.require(actual == expected, 'REPLAY_VALUE_'+label)
            self.count += 1


def interpolate(queries):
    values = np.asarray(queries, np.float64)
    c.require(values.ndim == 2 and values.shape[1] == 128 and np.isfinite(values).all(),
        'REFERENCE_FINITE_128_QUERIES_REQUIRED')
    return np.stack([np.interp(np.arange(1, 5001), c.queries(), row) for row in values])


def independent_scores(archive, mask_key='score_mask', return_cells=False):
    prediction = np.asarray(archive['prediction'], np.float32)
    target = np.asarray(archive['target_encoded'], np.float32)
    mask = np.array(archive[mask_key], dtype=bool, copy=True)
    domains = np.asarray(archive['domains']).astype(str)
    c.require(prediction.shape == target.shape == mask.shape
        and prediction.ndim == 2 and prediction.shape[1] == 5000
        and domains.shape == (len(prediction),) and np.isfinite(prediction).all()
        and np.isfinite(target[mask]).all(), 'REFERENCE_SCORE_GEOMETRY_OR_FINITE')
    p = (np.float32(.8)+np.float32(.2)*prediction).astype(np.float64)
    y = (np.float32(.8)+np.float32(.2)*target).astype(np.float64)
    mask[:, :100] = False
    mask &= y > .01
    answer, all_cells = {}, []
    for window, (left, right) in WINDOWS.items():
        cells = []
        for index, domain in enumerate(domains):
            valid = mask[index, left-1:right]
            if not np.any(valid):
                continue
            error = p[index, left-1:right][valid]-y[index, left-1:right][valid]
            truth = y[index, left-1:right][valid]
            bias = float(np.mean(error))
            row = {'domain': str(domain), 'points': int(np.count_nonzero(valid)),
                'MAPE': float(100.*np.mean(np.abs(error)/truth)),
                'MAE': float(np.mean(np.abs(error))),
                'RMSE': float(np.sqrt(np.mean(error*error))),
                'signed_bias': bias, 'level_MSE': bias*bias,
                'centered_MSE': float(np.mean((error-bias)**2))}
            cells.append(row)
            if return_cells:
                c.require('ids' in archive, 'REFERENCE_CELL_METRICS_REQUIRE_IDS')
                all_cells.append(dict(window=window, battery_id=str(archive['ids'][index]), **row))
        names = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
        sources = {}
        for domain in sorted({row['domain'] for row in cells}):
            rows = [row for row in cells if row['domain'] == domain]
            sources[domain] = {'cells': len(rows), 'points': sum(row['points'] for row in rows),
                **{key: float(np.mean([row[key] for row in rows])) for key in names}}
        points = sum(row['points'] for row in cells)
        answer[window] = {'cells': len(cells), 'points': points,
            'sources': sources, 'source_count': len(sources),
            'point_MAPE': sum(row['points']*row['MAPE'] for row in cells)/points if points else None,
            **{key: float(np.mean([row[key] for row in sources.values()]))
                if sources else None for key in names}}
    return (answer, all_cells) if return_cells else answer


def selection_replay(history):
    """The prespecified 1500 reset; count stale validations starting at1600."""
    c.require(bool(history), 'EMPTY_FAIR_VALIDATION_HISTORY')
    best, best_update, stale, stop_at = float('inf'), None, 0, None
    previous_attempts = previous_presentations = 0
    decisions = []
    for index, row in enumerate(history, 1):
        update = int(row['optimizer_updates'])
        c.require(update == index*100 and update <= 4000
            and int(row['update']) == update, 'FAIR_VALIDATION_CADENCE_CHANGED')
        attempts, skipped = int(row['optimizer_attempts']), int(row['amp_overflow_skipped_updates'])
        c.require(attempts == update+skipped and attempts >= previous_attempts,
            'FAIR_VALIDATION_UPDATE_ACCOUNTING_CHANGED')
        presentations = int(row['sample_presentations'])
        c.require(presentations > previous_presentations and presentations >= attempts
            and presentations <= 32*attempts, 'FAIR_SAMPLE_PRESENTATION_BOUNDS')
        value = float(row['source_validation']['full']['point_MAPE'])
        c.require(np.isfinite(value), 'FAIR_VALIDATION_SCORE_NONFINITE')
        improved = value < best-1e-12
        if improved:
            best, best_update = value, update
        if update <= 1500 or improved:
            stale = 0
        else:
            stale += 1
        c.require(stop_at is None, 'FAIR_CONTINUED_AFTER_PRESPECIFIED_STOP')
        if update == 4000 or stale >= 10:
            stop_at = update
        decisions.append({'update': update, 'selected': improved, 'best_update': best_update,
            'best_score': best, 'early_stopping_stale': stale})
        previous_attempts, previous_presentations = attempts, presentations
    return {'selected_update': best_update, 'best_score': best,
        'early_stopping_stale': stale, 'last_update': int(history[-1]['optimizer_updates']),
        'stop_update': stop_at,
        'stop_reason': 'PATIENCE10_AFTER1500' if stale >= 10 else
            'UPDATE_CAP' if stop_at == 4000 else None,
        'decisions': decisions}


def _archive_checks(archive, pack, arm, checks, label):
    for key in ('target_encoded', 'score_mask', 'ids', 'domains'):
        expected = pack[key]
        actual = archive[key]
        equal = np.array_equal(actual, expected, equal_nan=True) if expected.dtype.kind in 'fc' \
            else np.array_equal(actual, expected)
        c.require(equal, 'FAIR_ARCHIVE_SCORING_COHORT_CHANGED_'+label+'/'+key)
        checks.count += 1
    c.require(np.array_equal(interpolate(archive['queries']), archive['prediction']),
        'FAIR_QUERY_INTERPOLATION_CHANGED_'+label)
    checks.count += 1
    if arm != 'B0-FAIR':
        c.require(np.array_equal(archive['raw_dense'][:, c.queries()-1], archive['queries'])
            and np.array_equal(archive['raw_dense'][:, 99], archive['learned_anchor']),
            'FAIR_DIRECT_HEAD_COORDINATES_CHANGED_'+label)
        checks.count += 2


def verify_step_ledger(unit, root, pack, receipt, history, checks):
    """Replay shuffled sample coordinates and denominators, without a model."""
    expected_attempts = int(receipt['optimizer_attempts'])
    files = sorted((root/'steps').glob('attempt_*.json'))
    c.require(len(files) == expected_attempts, 'FAIR_STEP_RECEIPT_COUNT_CHANGED')
    n = len(pack['raw'])
    query_support = pack['loss_mask'][:, c.queries()-1]
    anchor_support = pack['anchor_capacity_state'] == 1
    auxiliary = unit['arm'] == 'BatteryMFormer-VIQ-FAIR'
    epoch, cursor, updates, skipped, samples, successful_samples = 1, 0, 0, 0, 0, 0
    order = None
    interval = {'query_count': 0, 'anchor_count': 0, 'recovery_count': 0,
        'alignment_count': 0, 'sample_presentations': 0,
        'successful_sample_presentations': 0, 'batch_attempts': 0,
        'finite_gradient_attempts': 0, 'nonfinite_gradient_attempts': 0}
    by_attempt = {int(row['optimizer_attempts']): row for row in history}
    for attempt, path in enumerate(files, 1):
        c.require(path.name == f'attempt_{attempt:06d}.json', 'FAIR_STEP_SEQUENCE_GAP')
        row = c.read(path)
        if cursor == 0:
            order = np.random.default_rng(np.random.SeedSequence(
                [int(unit['seed']), epoch, 20261030])).permutation(n)
        batch = order[cursor:cursor+32]
        qden, aden = int(query_support[batch].sum()), int(anchor_support[batch].sum())
        rden = int(pack['loss_mask'][batch].sum()) if auxiliary else 0
        mden = int(pack['loss_mask'][batch].any(-1).sum()) if auxiliary else 0
        finite = bool(row['gradient_finite'])
        updates += int(finite)
        skipped += int(not finite)
        samples += len(batch)
        successful_samples += len(batch) if finite else 0
        next_cursor, next_epoch = cursor+len(batch), epoch
        if next_cursor == n:
            next_cursor, next_epoch = 0, epoch+1
        expected = dict(attempt=attempt, optimizer_updates=updates,
            amp_overflow_skipped_updates=skipped, epoch=epoch, next_epoch=next_epoch,
            next_cursor=next_cursor, samples=len(batch),
            batch_indices_sha256=hashlib.sha256(np.ascontiguousarray(batch).tobytes()).hexdigest(),
            query_denominator=qden, anchor_denominator=aden,
            recovery_denominator=rden, alignment_denominator=mden,
            sample_presentations=samples, successful_sample_presentations=successful_samples)
        checks.compare({key: row[key] for key in expected}, expected,
            unit['name']+'/attempt'+str(attempt))
        commit_file = root/'journal'/f'commit_{attempt:06d}.json'
        c.require(c.sha(commit_file) == row['commit_sha256'], 'FAIR_STEP_COMMIT_IDENTITY_CHANGED')
        commit = c.read(commit_file)
        c.require(commit['attempt'] == attempt and commit['gradient_finite'] == finite
            and commit['logical_optimizer_step'] == finite, 'FAIR_STEP_COMMIT_ACCOUNTING_CHANGED')
        checks.count += 4
        increments = dict(query_count=qden, anchor_count=aden, recovery_count=rden,
            alignment_count=mden, sample_presentations=len(batch),
            successful_sample_presentations=len(batch) if finite else 0, batch_attempts=1,
            finite_gradient_attempts=int(finite), nonfinite_gradient_attempts=int(not finite))
        for key, value in increments.items():
            interval[key] += value
        if attempt in by_attempt:
            validation = by_attempt[attempt]
            checks.compare({key: validation['interval'][key] for key in interval}, interval,
                unit['name']+'/validation_interval'+str(updates))
            checks.compare(validation['successful_sample_presentations'], successful_samples,
                unit['name']+'/successful_samples'+str(updates))
            interval = dict.fromkeys(interval, 0)
        cursor, epoch = next_cursor, next_epoch
    c.require(updates == receipt['optimizer_updates']
        and skipped == receipt['amp_overflow_skipped_updates']
        and samples == receipt['sample_presentations']
        and successful_samples == receipt['successful_sample_presentations']
        and epoch-1 == receipt['epochs_completed'], 'FAIR_FINAL_STEP_TOTAL_CHANGED')
    return {'name': unit['name'], 'attempts_verified': expected_attempts,
        'successful_updates_verified': updates, 'amp_skips_verified': skipped,
        'sample_presentations_verified': samples,
        'successful_sample_presentations_verified': successful_samples,
        'completed_epochs_verified': epoch-1, 'next_cursor_verified': cursor,
        'new_model_forwards': 0, 'recovery_materialization_is_new_training': False}


def run():
    import torch
    from . import data, driver, models, train
    driver.verify_lock()
    seal_file = c.PUBLIC/'SOURCE_SELECTION_SEAL.json'
    data.verify_source_seal(seal_file)
    checks = Checks()
    identities, restorations, ledger, step_ledgers = [], [], [], []
    for fold in c.FOLDS:
        training_pack = data.load(fold, 'train')
        source_pack = data.load(fold, 'val')
        target_pack = data.load(fold, 'test', source_selection_seal=seal_file)
        for unit in [u for u in c.units() if u['fold'] == fold]:
            name, arm = unit['name'], unit['arm']
            root = c.PRIVATE/'fits'/name
            receipt = c.read(c.PUBLIC/'fits'/(name+'.json'))
            c.require(receipt['status'] == 'COMPLETE'
                and receipt['lock_sha256'] == c.sha(c.LOCK)
                and c.sha(root/'history.json') == receipt['history_sha256'],
                'FAIR_REPLAY_SOURCE_RECEIPT_OR_HISTORY_CHANGED')
            history = c.read(root/'history.json')
            step_ledgers.append(verify_step_ledger(unit, root, training_pack, receipt, history, checks))
            selected = selection_replay(history)
            c.require(selected['stop_update'] is not None
                and selected['selected_update'] == receipt['selected_update']
                and selected['last_update'] == receipt['optimizer_updates']
                and history[-1]['optimizer_attempts'] == receipt['optimizer_attempts']
                and history[-1]['amp_overflow_skipped_updates'] == receipt['amp_overflow_skipped_updates']
                and history[-1]['sample_presentations'] == receipt['sample_presentations']
                and selected['stop_reason'] == receipt['stop_reason']
                and selected['early_stopping_stale'] == receipt['trailing_nonimproving_validations']
                and len(history) == receipt['validation_count'],
                'FAIR_REPLAY_SELECTION_OR_OPTIMIZER_LEDGER_CHANGED')
            for row, decision in zip(history, selected['decisions']):
                checks.compare({key: row[key] for key in decision}, decision, name+'/selection')
                path = (root/row['validation_archive_path']).resolve()
                c.require(path.is_relative_to(root.resolve())
                    and c.sha(path) == row['validation_archive_sha256'],
                    'FAIR_VALIDATION_SNAPSHOT_CHANGED')
                archive = c.load_npz(path)
                _archive_checks(archive, source_pack, arm, checks, name+'/validation')
                scores, cells = independent_scores(archive, return_cells=True)
                checks.compare(scores, row['source_validation'],
                    name+'/validation'+str(row['update']))
                cell_path = (root/row['per_cell_archive_path']).resolve()
                c.require(cell_path.is_relative_to(root.resolve())
                    and c.sha(cell_path) == row['per_cell_archive_sha256'],
                    'FAIR_VALIDATION_CELL_SNAPSHOT_CHANGED')
                checks.compare(cells, c.read(cell_path), name+'/validation_cells'+str(row['update']))
                del archive
            for role, pack in (('val', source_pack), ('test', target_pack)):
                if role == 'val':
                    file = root/'source_validation.npz'
                    digest, expected = receipt['validation_archive_sha256'], receipt['source_validation']
                else:
                    target_receipt = c.read(c.PUBLIC/'target_receipts'/(name+'.json'))
                    c.require(target_receipt['status'] == 'COMPLETE'
                        and target_receipt['source_seal_sha256'] == c.sha(seal_file),
                        'FAIR_TARGET_BEFORE_SOURCE_SEAL')
                    file = c.PRIVATE/'target'/(name+'.npz')
                    digest, expected = target_receipt['archive_sha256'], target_receipt['scores']
                c.require(c.sha(file) == digest, 'FAIR_REPLAY_PREDICTION_ARCHIVE_CHANGED')
                archive = c.load_npz(file)
                _archive_checks(archive, pack, arm, checks, name+'/'+role)
                scores, cells = independent_scores(archive, return_cells=True)
                checks.compare(scores, expected, name+'/'+role)
                cell_path = root/'per_cell_source_validation.json' if role == 'val' \
                    else c.PRIVATE/'target'/(name+'_per_cell.json')
                checks.compare(cells, c.read(cell_path), name+'/'+role+'_cells')
                if role == 'test' and 'legacy_scores' in target_receipt:
                    checks.compare(independent_scores(archive, 'legacy_score_mask'),
                        target_receipt['legacy_scores'], name+'/legacy')
                identities.append({'name': name, 'role': role, 'archive_sha256': digest})
                del archive
            weight = root/'selected.pt'
            c.require(c.sha(weight) == receipt['selected_checkpoint_sha256'],
                'FAIR_REPLAY_SELECTED_CHECKPOINT_CHANGED')
            c.require(c.sha(root/'last.pt') == receipt['resume_checkpoint_sha256'],
                'FAIR_REPLAY_FINAL_RESUME_CHECKPOINT_CHANGED')
            network, _ = models.build(arm, unit['seed'], device='cuda')
            c.require(train.state_hash(network.state_dict()) == receipt['initial_sha256'],
                'FAIR_REPLAY_INITIALIZATION_CHANGED')
            state = torch.load(weight, map_location='cuda', weights_only=False)
            c.require(state['unit'] == unit and state['lock_sha256'] == c.sha(c.LOCK)
                and state['update'] == receipt['selected_update']
                and state['initial_sha256'] == receipt['initial_sha256'],
                'FAIR_REPLAY_SELECTED_STATE_IDENTITY_CHANGED')
            steps = [float(value['step']) for value in state['optimizer']['state'].values()
                if 'step' in value]
            c.require(bool(steps) and max(steps) == receipt['selected_update']
                and all(0 <= value <= receipt['selected_update'] for value in steps),
                'FAIR_REPLAY_SELECTED_OPTIMIZER_STEPS_CHANGED')
            network.load_state_dict(state['model'], strict=True)
            outputs = train.predict(network, source_pack)
            saved = c.load_npz(root/'source_validation.npz')
            for key in outputs:
                difference = float(np.max(np.abs(outputs[key]-saved[key])))
                c.require(difference <= 1e-10, 'FAIR_RESTORED_CHECKPOINT_OUTPUT_MISMATCH_'+key)
                restorations.append({'name': name, 'field': key,
                    'maximum_absolute_difference': difference})
            ledger.append({'name': name, 'validation_snapshots': len(history),
                **{key: selected[key] for key in ('selected_update', 'last_update',
                    'early_stopping_stale', 'stop_update', 'stop_reason')}})
            del network, state, outputs, saved
            gc.collect()
            torch.cuda.empty_cache()
        del training_pack, source_pack, target_pack
        gc.collect()
    value = {'status': 'PASS', 'checks': checks.count,
        'lock_sha256': c.sha(c.LOCK), 'source_seal_sha256': c.sha(seal_file),
        'target_results_sha256': c.sha(c.PUBLIC/'TARGET_RESULTS.json'),
        'maximum_numeric_difference': checks.maximum_absolute_difference,
        'tolerance': '1e-11*max(1,abs(expected));restored_output_abs<=1e-10',
        'archives': identities, 'checkpoint_restoration': restorations,
        'selection_and_update_ledger': ledger,
        'independent_sample_and_supervision_step_ledgers': step_ledgers,
        'validation_snapshots_recomputed': sum(row['validation_snapshots'] for row in ledger),
        'new_optimizer_updates': 0, 'new_model_selections': 0,
        'production_scorer_or_interpolator_called': False}
    c.write(c.PUBLIC/'INDEPENDENT_REPLAY.json', value)
    return value
