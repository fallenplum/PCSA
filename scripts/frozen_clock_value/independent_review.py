"""Recompute saved-array risks and review frozen-adapter execution identities."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from . import common as c


WINDOWS = {
    'full': (101, 5000), 'near': (101, 200), 'mid': (201, 500),
    'far800': (501, 800), 'far1000': (501, 1000), 'tail': (1001, 5000),
}
FIELDS = ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')
CONTRASTS = {
    'RATE_VS_CLOCK': ('FNC-CLOCK', 'FNC-RATE'),
    'PM16_VS_CLOCK': ('FNC-CLOCK', 'PM16'),
    'PM16_VS_RATE': ('FNC-RATE', 'PM16'),
}


class Review:
    def __init__(self):
        self.checks = 0
        self.maximum = 0.

    def compare(self, actual, expected):
        if isinstance(expected, dict):
            assert isinstance(actual, dict) and set(actual) == set(expected)
            for key in expected:
                self.compare(actual[key], expected[key])
        elif isinstance(expected, list):
            assert isinstance(actual, list) and len(actual) == len(expected)
            for first, second in zip(actual, expected):
                self.compare(first, second)
        elif isinstance(expected, (int, float, np.number)) and not isinstance(expected, (bool, np.bool_)):
            delta = abs(float(actual) - float(expected))
            assert np.isfinite(delta) and delta < 1e-10
            self.maximum = max(self.maximum, delta)
            self.checks += 1
        else:
            assert actual == expected
            self.checks += 1


def load_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def score_arrays(archive):
    """Independent interpolation and canonical FP32-native transformation."""
    query = np.asarray(archive['queries'], dtype=np.float64)
    coordinates = archive['query_records']
    dense = np.stack([np.interp(np.arange(1, 5001), coordinates, row) for row in query])
    np.testing.assert_array_equal(dense, archive['prediction'])
    prediction = (np.float32(.8) + np.float32(.2) * dense.astype(np.float32)).astype(np.float64)
    target = (
        np.float32(.8) + np.float32(.2) * archive['target_encoded'].astype(np.float32)
    ).astype(np.float64)
    legal = archive['score_mask'].astype(bool) & (target > .01)
    legal[:, :100] = False
    assert np.isfinite(prediction).all() and np.isfinite(target[legal]).all()
    domains, ids = archive['domains'].astype(str), archive['ids'].astype(str)
    scores, cells = {}, []
    for window, (left, right) in WINDOWS.items():
        rows = []
        for index, name in enumerate(ids):
            support = legal[index, left - 1:right]
            if not support.any():
                continue
            truth = target[index, left - 1:right][support]
            error = prediction[index, left - 1:right][support] - truth
            bias = float(error.mean())
            row = dict(
                domain=str(domains[index]), points=int(support.sum()),
                MAPE=float(100 * np.mean(np.abs(error) / truth)),
                MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.mean(error * error))),
                signed_bias=bias, level_MSE=bias * bias,
                centered_MSE=float(np.mean(np.square(error - bias))),
            )
            rows.append(row)
            cells.append(dict(window=window, battery_id=str(name), **row))
        sources = {}
        for domain in sorted(set(row['domain'] for row in rows)):
            group = [row for row in rows if row['domain'] == domain]
            sources[domain] = dict(
                cells=len(group), points=sum(row['points'] for row in group),
                **{field: float(np.mean([row[field] for row in group])) for field in FIELDS},
            )
        points = sum(row['points'] for row in rows)
        scores[window] = dict(
            cells=len(rows), points=points, sources=sources, source_count=len(sources),
            point_MAPE=sum(row['points'] * row['MAPE'] for row in rows) / points if points else None,
            **{field: float(np.mean([row[field] for row in sources.values()])) if sources else None for field in FIELDS},
        )
    return scores, cells


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _bootstrap(cell_cache, review):
    rng = np.random.default_rng(20261107)
    domain_means, resamples = [], []
    for fold in c.FOLDS:
        reference = cell_cache[(c.ARMS[0], fold, c.SEEDS[0], 'target')]
        names = sorted(name for window, name in reference if window == 'full')
        values = np.empty((len(names), 3, 3))
        for arm_index, arm in enumerate(c.ARMS):
            for seed in c.SEEDS:
                assert set(names) == {name for window, name in cell_cache[(arm, fold, seed, 'target')] if window == 'full'}
            for index, name in enumerate(names):
                for field_index, field in enumerate(('MAPE', 'MAE', 'RMSE')):
                    values[index, arm_index, field_index] = np.mean([
                        cell_cache[(arm, fold, seed, 'target')][('full', name)][field]
                        for seed in c.SEEDS
                    ])
        sampled_indices = rng.integers(len(names), size=(10000, len(names)))
        draws = np.empty((10000, 3, 3))
        for arm_index in range(3):
            for field_index in range(3):
                draws[:, arm_index, field_index] = values[:, arm_index, field_index][sampled_indices].mean(1)
        domain_means.append(values.mean(0))
        resamples.append(draws)
    mean, draws = np.mean(domain_means, axis=0), np.mean(resamples, axis=0)
    expected = c.read(c.PUBLIC / 'PRIMARY_COMPARISON.json')['intervals']
    actual = {}
    for name, (candidate, control) in CONTRASTS.items():
        a, b = c.ARMS.index(candidate), c.ARMS.index(control)
        actual[name] = {}
        for field_index, field in enumerate(('MAPE', 'MAE', 'RMSE')):
            low, high = np.quantile(draws[:, b, field_index] - draws[:, a, field_index], [.025, .975])
            block = dict(estimate=float(mean[b, field_index] - mean[a, field_index]),
                         lower=float(low), upper=float(high))
            review.compare(block, {key: expected[name][field][key] for key in block})
            actual[name][field] = block
    return actual


def _review_training(unit, review):
    root = c.PRIVATE / 'fits' / unit['name']
    fit = c.read(c.PUBLIC / 'fits' / (unit['name'] + '.json'))
    assert fit['status'] == 'COMPLETE' and fit['unit'] == unit
    assert 2500 <= fit['successful_updates'] <= 4000
    binding = c.base_binding(unit)
    assert c.sha(binding['selected_path']) == binding['selected_checkpoint_sha256']
    base = torch.load(binding['selected_path'], map_location='cpu', weights_only=False)['model']
    assert state_hash(base) == binding['base_state_sha256']
    for filename, hash_key in (
        ('selected.pt', 'selected_checkpoint_sha256'), ('last.pt', 'resume_checkpoint_sha256'),
        ('history.json', 'history_sha256'), ('source_validation.npz', 'validation_archive_sha256'),
    ):
        assert c.sha(root / filename) == fit[hash_key]
    selected = torch.load(root / 'selected.pt', map_location='cpu', weights_only=False)
    last = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
    for checkpoint in (selected, last):
        assert checkpoint['unit'] == unit
        assert checkpoint['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
        assert checkpoint['frozen_base_state_sha256'] == binding['base_state_sha256']
        assert checkpoint['base_selected_checkpoint_sha256'] == binding['selected_checkpoint_sha256']
    assert last['state']['update'] == fit['successful_updates']
    assert selected['state']['update'] == fit['selected_update']
    frozen = {name[len('base.'):]: value for name, value in selected['model'].items() if name.startswith('base.')}
    assert set(frozen) == set(base)
    for name in base:
        assert torch.equal(frozen[name], base[name])
    assert state_hash(frozen) == fit['frozen_base_state_before_sha256'] == fit['frozen_base_state_after_sha256']
    assert state_hash(last['controller']) == fit['final_controller_state_sha256']
    assert all(not tensor.is_floating_point() or tensor.dtype == torch.float32 for tensor in selected['model'].values())
    optimizer = last['optimizer']
    assert sum(value['exp_avg'].numel() for value in optimizer['state'].values()) == 323
    for group in optimizer['param_groups']:
        assert (group['lr'], group['weight_decay'], group['betas'], group['eps']) == (3e-4, .01, (.9, .999), 1e-8)
    assert len(optimizer['param_groups']) == 1 and len(optimizer['param_groups'][0]['params']) == 4
    initializer = c.initializer_binding(unit['seed'])
    assert c.sha(initializer['archive_path']) == initializer['archive_sha256']
    initial_model = torch.load(initializer['archive_path'], map_location='cpu', weights_only=True)['model']
    prefix = 'clock_controller.'
    initial_controller = {name[len(prefix):]: value for name, value in initial_model.items() if name.startswith(prefix)}
    assert state_hash(initial_controller) == fit['controller_initialization_sha256']
    assert torch.equal(selected['controller']['basis'], initial_controller['basis'])
    if fit['selected_update'] == 0:
        for name in initial_controller:
            assert torch.equal(selected['controller'][name], initial_controller[name])

    history = c.read(root / 'history.json')
    assert [row['update'] for row in history] == list(range(0, fit['successful_updates'] + 1, 100))
    best, selected_update, stale = float('inf'), None, 0
    for row in history:
        archive_path = root / row['validation_archive_path']
        assert c.sha(archive_path) == row['validation_archive_sha256']
        scores, cells = score_arrays(load_archive(archive_path))
        review.compare(scores, row['source_validation'])
        cell_path = root / row['cell_archive_path']
        assert c.sha(cell_path) == row['cell_archive_sha256']
        review.compare(cells, c.read(cell_path))
        value = scores['full']['point_MAPE']
        improve = value < best - 1e-12
        if improve:
            best, selected_update = value, row['update']
        stale = 0 if row['update'] <= 1500 or improve else stale + 1
        assert row['selected'] == improve and row['stale'] == stale
        assert row is history[-1] or (row['update'] < 4000 and stale < 10)
    assert selected_update == fit['selected_update']
    assert history[-1]['update'] == 4000 or stale >= 10

    rows = [c.read(path) for path in sorted((root / 'steps').glob('*.json'))]
    assert len(rows) == fit['successful_updates'] == fit['attempts']
    assert [row['update'] for row in rows] == list(range(1, fit['successful_updates'] + 1))
    assert sum(row['samples'] for row in rows) == fit['sample_presentations']
    for field, denominator in (
        ('main_future_label_presentations', 'query_denominator'),
        ('main_anchor_label_presentations', 'anchor_denominator'),
        ('auxiliary_future_label_presentations', 'auxiliary_query_denominator'),
        ('auxiliary_anchor_label_presentations', 'auxiliary_anchor_denominator'),
    ):
        assert sum(row[denominator] for row in rows) == fit[field]
    targets = c.load_targets(unit['fold'], 'train', include_aux_anchors=True)
    size = len(targets['ids'])
    epoch, cursor, batch_cache = 1, 0, {}
    thin = {}
    for row in rows:
        if epoch not in batch_cache:
            batch_cache[epoch] = np.random.default_rng(np.random.SeedSequence([unit['seed'], epoch, 20261030])).permutation(size)
        batch = batch_cache[epoch][cursor:cursor + 32]
        assert hashlib.sha256(batch.tobytes()).hexdigest() == row['batch_indices_sha256']
        cutoff = (40, 60, 80)[(row['update'] - 1) % 3]
        assert row['auxiliary_cutoff'] == cutoff
        assert row['query_denominator'] == int(targets['loss_mask'][batch][:, c.QUERY - 1].sum())
        assert row['auxiliary_query_denominator'] == row['query_denominator']
        assert row['anchor_denominator'] == int((targets['anchor_capacity_state'][batch] == 1).sum())
        assert row['auxiliary_anchor_denominator'] == int((targets['capacity_state'][batch, cutoff - 1] == 1).sum())
        assert row['base_encoder_forward_calls'] == 0 and row['frozen_anchor_controller_gradient_zero']
        losses = row['losses']
        np.testing.assert_allclose(losses['public'], losses['future_query'] + losses['anchor'], atol=1e-7, rtol=2e-6)
        np.testing.assert_allclose(losses['auxiliary'], losses['auxiliary_future'] + losses['auxiliary_anchor'], atol=1e-7, rtol=2e-6)
        thin[row['update']] = tuple(row[key] for key in ('batch_indices_sha256', 'samples', 'query_denominator', 'anchor_denominator',
                                                        'auxiliary_cutoff', 'auxiliary_query_denominator', 'auxiliary_anchor_denominator'))
        cursor += len(batch)
        if cursor == size:
            epoch, cursor = epoch + 1, 0
    gradient_rows = [row['clock_gradient_diagnostic'] for row in rows if row['clock_gradient_diagnostic']]
    assert gradient_rows == fit['clock_gradient_diagnostics']
    assert [row['optimizer_update'] for row in gradient_rows] == [1, 2] + list(range(100, fit['successful_updates'] + 1, 100))
    assert all(row['norms']['frozen_base'] == 0 and not row['frozen_base_has_gradients'] for row in gradient_rows)
    peaks = np.max(np.asarray([row['controller_output_row_gradient_norms'] for row in gradient_rows]), axis=0)
    assert np.isfinite(peaks).all()
    return fit, thin, dict(unit=unit['name'], gradient_records=len(gradient_rows),
                           output_gradient_peaks=peaks.tolist(),
                           all_three_outputs_observed_nonzero=bool((peaks > 0).all()))


def _analytic_clock(raw, tau):
    probabilities = np.asarray([.2, .95 / 4.85, .2 / 1.95])
    offsets = np.log(probabilities / (1 - probabilities))
    transformed = expit(raw.astype(np.float64) + offsets)
    gamma = 3.75 * (transformed[:, 0] - expit(offsets[0]))
    onset, width = .05 + 4.85 * transformed[:, 1], .05 + 1.95 * transformed[:, 2]
    g, b, w = gamma[:, None], onset[:, None], width[:, None]
    p0 = expit(-b / w)
    integral = w * (np.logaddexp(0, (tau[None] - b) / w) - np.logaddexp(0, -b / w))
    T = tau[None] + g * (integral - p0 * tau[None]) / (1 + g * p0)
    speed = (1 + g * expit((tau[None] - b) / w)) / (1 + g * p0)
    return T, speed


def run():
    assert c.read(c.PUBLIC / 'COMPLETE.json')['status'] == 'COMPLETE_VERIFIED'
    c.verify_lock()
    c.verify_source_seal()
    c.verify_diagnostic_seal()
    review = Review()
    cell_cache, archive_count = {}, 0
    for unit in c.units():
        receipt = c.read(c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json'))
        assert receipt['unit'] == unit and not receipt['target_used_for_selection']
        assert receipt['target_interventions'] == receipt['new_optimizer_updates'] == 0
        for role in ('source', 'target'):
            root = c.PRIVATE / 'evaluations' / unit['name']
            path = root / (role + '.npz')
            assert c.sha(path) == receipt['outputs'][role]['archive_sha256']
            scores, cells = score_arrays(load_archive(path))
            review.compare(scores, receipt['outputs'][role]['scoring'])
            review.compare(cells, c.read(root / (role + '_cells.json')))
            cell_cache[(unit['arm'], unit['fold'], unit['seed'], role)] = {(row['window'], row['battery_id']): row for row in cells}
            archive_count += 1
    intervals = _bootstrap(cell_cache, review)
    fits, paired, gradients = [], {}, []
    for unit in c.units():
        if unit['action'] == 'new_train':
            fit, thin, gradient = _review_training(unit, review)
            fits.append(fit)
            paired[(unit['fold'], unit['seed'], unit['arm'])] = thin
            gradients.append(gradient)
        else:
            binding = c.base_binding(unit)
            for path, digest in (
                ('selected_path', 'selected_checkpoint_sha256'), ('source_archive', 'source_archive_sha256'),
                ('target_archive', 'target_archive_sha256'), ('fit_receipt_path', 'fit_receipt_sha256'),
            ):
                assert c.sha(binding[path]) == binding[digest]
    pair_checks = 0
    for fold, seed in [(fold, seed) for fold in c.FOLDS for seed in c.SEEDS]:
        first, second = [paired[(fold, seed, arm)] for arm in c.NEW_ARMS]
        for update in range(1, min(len(first), len(second)) + 1):
            assert first[update] == second[update]
            pair_checks += 1
    assert len(fits) == 16 and sum(fit['successful_updates'] for fit in fits) <= 64000

    diagnostic_archives = 0
    tau = (c.QUERY - 100) / 1000.
    for unit in c.units():
        if unit['action'] != 'new_train':
            continue
        receipt = c.read(c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json'))
        root = c.PRIVATE / 'source_clock_diagnostics' / unit['name']
        assert c.sha(root / 'details.npz') == receipt['detail_archive_sha256']
        details = load_archive(root / 'details.npz')
        cache = c.load_cache(unit['fold'], unit['seed'], 'val', cutoff=100)
        for field in c.CACHE_FIELDS:
            np.testing.assert_array_equal(details[field], cache[field])
        T = details['T'].astype(np.float64)
        if unit['arm'] == 'FNC-CLOCK':
            expected, speed = _analytic_clock(details['clock_raw'], tau)
            np.testing.assert_allclose(T, expected, atol=2e-6, rtol=1e-5)
            np.testing.assert_allclose(details['speed'], speed, atol=2e-6, rtol=1e-5)
            assert set(receipt['interventions']) == {'ORIGINAL', 'IDENTITY', 'AFFINE'}
        else:
            np.testing.assert_allclose(T, np.broadcast_to(tau[None], T.shape), atol=2e-6, rtol=1e-5)
            initialization = c.initializer_binding(unit['seed'])
            initial = torch.load(initialization['archive_path'], map_location='cpu', weights_only=True)
            basis = initial['model']['clock_controller.basis'].numpy().astype(np.float64)
            multiplier = np.exp((np.log(4) / 3) * (np.tanh(details['clock_raw'].astype(np.float64)) @ basis.T))
            np.testing.assert_allclose(details['rate_multipliers'], multiplier, atol=2e-6, rtol=1e-5)
            np.testing.assert_allclose(details['effective_rate'], details['rate'] * multiplier, atol=2e-6, rtol=1e-5)
            assert set(receipt['interventions']) == {'ORIGINAL'}
        k = (T * tau[None]).sum(-1) / np.square(tau).sum()
        nonaffinity = np.linalg.norm(T - k[:, None] * tau[None], axis=1) / np.maximum(np.linalg.norm(T, axis=1), 1e-12)
        np.testing.assert_allclose(k, details['affine_k'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(nonaffinity, details['nonaffinity'], atol=1e-12, rtol=0)
        original = load_archive(root / 'ORIGINAL.npz')
        base_binding = c.base_binding(unit)
        base = load_archive(base_binding['source_archive'])
        native_original = (np.float32(.8) + np.float32(.2) * original['prediction'].astype(np.float32)).astype(np.float64)
        native_base = (np.float32(.8) + np.float32(.2) * base['prediction'].astype(np.float32)).astype(np.float64)
        native_target = (np.float32(.8) + np.float32(.2) * original['target_encoded'].astype(np.float32)).astype(np.float64)
        support = original['score_mask'].astype(bool) & (native_target > .01)
        support[:, :100] = False
        expected_change = dict(
            fixed_query_encoded_MAE=float(np.abs(original['queries'] - base['queries']).mean()),
            legal_native_MAE=float(np.abs(native_original[support] - native_base[support]).mean()),
            queries_within_original_restore_tolerance=bool(np.allclose(original['queries'], base['queries'], atol=2e-6, rtol=1e-5)),
            numeric_comparison_atol=2e-6, numeric_comparison_rtol=1e-5,
        )
        review.compare(expected_change, receipt['base_prediction_change'])
        for mode, block in receipt['interventions'].items():
            path = root / (mode + '.npz')
            assert c.sha(path) == block['archive_sha256']
            archive = load_archive(path)
            np.testing.assert_array_equal(archive['learned_anchor'], details['anchor'].astype(np.float64))
            scores, cells = score_arrays(archive)
            review.compare(scores, block['scoring'])
            review.compare(cells, c.read(path.with_name(mode + '_cells.json')))
            diagnostic_archives += 1
    assert diagnostic_archives == 32

    cache_rows = []
    for fold in c.FOLDS:
        for seed in c.SEEDS:
            for role in ('train', 'val', 'test'):
                for cutoff in ((40, 60, 80, 100) if role == 'train' else (100,)):
                    directory = c.cache_directory(fold, seed, role, cutoff)
                    manifest = c.read(directory / 'manifest.json')
                    assert not manifest['contains_future_supervision'] and manifest['dtype'] == 'float32'
                    assert manifest['base_state_sha256'] == manifest['frozen_state_sha256_after']
                    assert manifest['selected_checkpoint_sha256'] == c.base_binding(dict(fold=fold, seed=seed))['selected_checkpoint_sha256']
                    assert c.sha(directory / 'states.npz') == manifest['archive_sha256']
                    with np.load(directory / 'states.npz', allow_pickle=False) as archive:
                        assert set(archive.files) == set(c.CACHE_FIELDS)
                        assert all(archive[key].dtype == np.float32 and np.isfinite(archive[key]).all() for key in archive.files)
                    targets = c.load_targets(fold, role, include_aux_anchors=False)
                    assert manifest['input_cell_order_sha256'] == c.array_hash(targets['ids'])
                    cache_rows.append(dict(fold=fold, seed=seed, role=role, cutoff=cutoff,
                                           cells=manifest['cells'], encoder_forward_calls=manifest['total_encoder_forward_calls'],
                                           cell_encoding_presentations=manifest['cell_encoding_presentations'],
                                           supervision_fields_in_cache=0, cache_optimizer_updates=0,
                                           seconds=manifest['seconds']))
    assert len(cache_rows) == 48
    from .report import csv_write
    csv_write('CACHE_COST', cache_rows)
    selected0 = {arm: sum(fit['selected_update'] == 0 for fit in fits if fit['unit']['arm'] == arm) for arm in c.NEW_ARMS}
    review.compare(selected0, c.read(c.PUBLIC / 'EXECUTION_STATUS.json')['selected_update0'])
    result = dict(
        status='PASS', review_script_sha256=c.sha(Path(__file__)),
        saved_array_metric_checks=review.checks, maximum_metric_difference=review.maximum,
        main_archives_verified=archive_count, source_readout_archives_verified=diagnostic_archives,
        new_fit_protocol_checks=16, fixed_PM16_identities_verified=8,
        independently_recomputed_intervals=intervals,
        common_three_arm_draws_verified=True,
        common_batch_and_denominator_checks=pair_checks,
        new_successful_updates=sum(fit['successful_updates'] for fit in fits),
        optimizer_trainable_parameter_checks=16, trainable_parameters_per_adapter=323,
        frozen_base_tensor_and_buffer_checks=16, source_validation_snapshots_verified=sum(fit['validation_count'] for fit in fits),
        selected_update0=selected0, gradient_records=gradients,
        source_cache_manifests_verified=40, target_cache_manifests_verified=8,
        review_neural_forward_calls=0, review_optimizer_updates=0,
    )
    c.write(c.PUBLIC / 'FINAL_INDEPENDENT_ARRAY_REVIEW.json', result)
    print('FROZEN_CLOCK_INDEPENDENT_ARRAY_REVIEW_PASS', review.checks, flush=True)
    return result


if __name__ == '__main__':
    run()
