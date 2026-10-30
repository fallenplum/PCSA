"""Independent saved-prediction arithmetic and checkpoint restoration checks."""
from __future__ import annotations
import gc
import numpy as np
import torch
from . import common as c

WINDOWS = {'full': (101, 5000), 'near': (101, 200), 'mid': (201, 500),
    'far800': (501, 800), 'far1000': (501, 1000), 'tail': (1001, 5000)}

class Checks:
    def __init__(self):
        self.count, self.maximum_absolute_difference = 0, 0.

    def compare(self, actual, expected, label):
        if isinstance(expected, dict):
            c.require(isinstance(actual, dict) and set(actual) == set(expected), 'REPLAY_KEYS_' + label)
            for key in expected:
                self.compare(actual[key], expected[key], label + '/' + key)
        elif isinstance(expected, (list, tuple)):
            c.require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), 'REPLAY_LENGTH_' + label)
            for index, (a, e) in enumerate(zip(actual, expected)):
                self.compare(a, e, label + '/' + str(index))
        elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
            difference = abs(float(actual) - float(expected))
            self.maximum_absolute_difference = max(self.maximum_absolute_difference, difference)
            c.require(np.isfinite(difference) and difference <= 1e-11 * max(1., abs(expected)),
                'REPLAY_NUMBER_' + label)
            self.count += 1
        else:
            c.require(actual == expected, 'REPLAY_VALUE_' + label)
            self.count += 1

def independent_scores(archive, mask_key='score_mask'):
    """Direct per-cell reference, independent of the production score function."""
    prediction = np.asarray(archive['prediction'], dtype=np.float32)
    target = np.asarray(archive['target_encoded'], dtype=np.float32)
    p = (np.float32(.8) + np.float32(.2) * prediction).astype(np.float64)
    y = (np.float32(.8) + np.float32(.2) * target).astype(np.float64)
    mask = np.array(archive[mask_key], dtype=bool, copy=True)
    mask[:, :100] = False
    mask &= y > .01
    domains = archive['domains'].astype(str)
    answer = {}
    for window, (left, right) in WINDOWS.items():
        cells = []
        for index, domain in enumerate(domains):
            mm = mask[index, left - 1:right]
            if not np.any(mm):
                continue
            actual, truth = p[index, left - 1:right][mm], y[index, left - 1:right][mm]
            error = actual - truth
            bias = np.mean(error)
            cells.append({'domain': domain, 'points': int(np.count_nonzero(mm)),
                'MAPE': float(100. * np.mean(np.abs(error) / truth)),
                'MAE': float(np.mean(np.abs(error))),
                'RMSE': float(np.sqrt(np.mean(error * error))),
                'signed_bias': float(bias), 'level_MSE': float(bias * bias),
                'centered_MSE': float(np.mean((error - bias) ** 2))})
        keys = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
        source = {}
        for domain in sorted({row['domain'] for row in cells}):
            rr = [row for row in cells if row['domain'] == domain]
            source[domain] = {'cells': len(rr), 'points': sum(row['points'] for row in rr),
                **{key: float(np.mean([row[key] for row in rr])) for key in keys}}
        total_points = sum(row['points'] for row in cells)
        answer[window] = {'cells': len(cells), 'points': total_points,
            'sources': source, 'source_count': len(source),
            'point_MAPE': sum(row['points'] * row['MAPE'] for row in cells) / total_points if cells else None,
            **{key: float(np.mean([row[key] for row in source.values()])) if source else None for key in keys}}
    return answer

def run():
    from . import data, train, driver
    from .adapters import build
    driver.verify_lock()
    checks = Checks()
    identities, restoration = [], []
    for fold in c.FOLDS:
        for arm in c.OLD_ARMS + c.ARMS:
            old = arm in c.OLD_ARMS
            neural = arm.startswith('B') or not old
            name = fold + '_' + arm + ('_seed42' if neural else '')
            for role in ('val', 'test'):
                if role == 'val':
                    public = c.PRIOR_PUBLIC if old else c.PUBLIC
                    private = c.PRIOR_PRIVATE if old else c.PRIVATE
                    family = 'fits' if neural else 'ridge'
                    receipt = c.read(public / family / (name + '.json'))
                    file = private / family / name / 'source_validation.npz'
                    digest = receipt['validation_archive_sha256']
                    expected = receipt['source_validation']
                else:
                    public = c.PRIOR_PUBLIC if old else c.PUBLIC
                    private = c.PRIOR_PRIVATE if old else c.PRIVATE
                    receipt = c.read(public / 'target_receipts' / (name + '.json'))
                    file = private / 'target' / (name + '.npz')
                    digest, expected = receipt['archive_sha256'], receipt['scores']
                c.require(c.sha(file) == digest, 'REPLAY_ARCHIVE_IDENTITY_CHANGED')
                archive = c.load_npz(file)
                checks.compare(independent_scores(archive), expected, name + '/' + role)
                if role == 'test':
                    checks.compare(independent_scores(archive, 'legacy_score_mask'),
                        receipt['legacy_scores'], name + '/legacy')
                if not old:
                    expected_prediction = np.stack([np.interp(np.arange(1, 5001), c.queries(), row)
                        for row in archive['queries']])
                    c.require(np.array_equal(expected_prediction, archive['prediction'])
                        and np.array_equal(archive['raw_dense'][:, c.queries() - 1], archive['queries'])
                        and np.array_equal(archive['raw_dense'][:, 99], archive['learned_anchor']),
                        'NEW_BASELINE_QUERY_OR_ANCHOR_INDEX_CHANGED')
                identities.append({'name': name, 'role': role, 'archive_sha256': digest})
                del archive
        # Independent weight load and complete source-val forward replay of each new model.
        pack = data.load_for_new_model(fold, 'val')
        for arm in c.ARMS:
            name = f'{fold}_{arm}_seed42'
            weight = c.PRIVATE / 'fits' / name / 'selected.pt'
            receipt = c.read(c.PUBLIC / 'fits' / (name + '.json'))
            c.require(c.sha(weight) == receipt['selected_checkpoint_sha256'], 'REPLAY_SELECTED_WEIGHT_CHANGED')
            model, meta = build(arm, 42, 'cuda')
            c.require(train.state_hash(model.state_dict()) == receipt['initial_sha256'], 'REPLAY_INITIALIZATION_CHANGED')
            state = torch.load(weight, map_location='cuda', weights_only=False)
            model.load_state_dict(state['model'], strict=True)
            outputs = train.predict(model, pack)
            saved = c.load_npz(c.PRIVATE / 'fits' / name / 'source_validation.npz')
            for key in ('prediction', 'raw_dense', 'queries', 'learned_anchor'):
                diff = float(np.max(np.abs(outputs[key] - saved[key])))
                c.require(diff <= 1e-10, 'RESTORED_CHECKPOINT_FORWARD_MISMATCH_' + key)
                restoration.append({'name': name, 'field': key, 'maximum_absolute_difference': diff})
            history = c.read(c.PRIVATE / 'fits' / name / 'history.json')
            values = [r['source_validation']['full']['point_MAPE'] for r in history]
            chosen, best, stale = 0, float('inf'), 0
            for epoch, value in enumerate(values, 1):
                if value < best - 1e-12:
                    chosen, best, stale = epoch, value, 0
                else:
                    stale += 1
            c.require(chosen == receipt['selected_epoch'] and len(history) == receipt['epochs_completed']
                and stale == receipt['trailing_nonimproving_epochs'], 'SOURCE_SELECTION_LEDGER_MISMATCH')
            attempts = len(history) * int(np.ceil(c.COUNTS[fold][0] / receipt['config']['batch_size']))
            c.require(attempts == receipt['optimizer_attempts']
                and receipt['optimizer_updates'] + receipt['amp_overflow_skipped_updates'] == attempts,
                'ACTUAL_OPTIMIZER_UPDATE_LEDGER_MISMATCH')
            del model, state, outputs, saved
            gc.collect()
            torch.cuda.empty_cache()
        del pack
        gc.collect()
    value = {'status': 'PASS', 'checks': checks.count,
        'lock_sha256': c.sha(c.LOCK),
        'source_seal_sha256': c.sha(c.PUBLIC / 'SOURCE_SELECTION_SEAL.json'),
        'target_results_sha256': c.sha(c.PUBLIC / 'TARGET_RESULTS.json'),
        'maximum_numeric_difference': checks.maximum_absolute_difference,
        'tolerance': '1e-11*max(1,abs(expected)); recursive_container_numeric_leaves',
        'archives': identities, 'checkpoint_restoration': restoration,
        'new_training_in_replay': 0, 'new_selection_in_replay': 0,
        'source_selection_and_optimizer_ledger_verified': True}
    c.write(c.PUBLIC / 'INDEPENDENT_REPLAY.json', value)
    return value
