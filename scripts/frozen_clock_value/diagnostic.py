"""Source-only readouts of the selected adapters on shared frozen states."""
import numpy as np
import torch

from . import common as c
from .evaluate import (
    archive_prediction, load_archive, load_selected, output_receipt, predict_cached,
)
from scripts.mamba_flow_fair_confirmation.replay import Checks
from scripts.normalized_clock_flow.clock import normalized_clock, parameters_from_raw


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(count=0, min=None, q25=None, median=None, mean=None, q75=None, max=None)
    return dict(
        count=int(len(values)), min=float(values.min()),
        q25=float(np.quantile(values, .25)), median=float(np.median(values)),
        mean=float(values.mean()), q75=float(np.quantile(values, .75)),
        max=float(values.max()),
    )


def clock_geometry(T, tau):
    T = np.asarray(T, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    assert T.ndim == 2 and T.shape[1] == len(tau)
    assert np.isfinite(T).all() and np.isfinite(tau).all()
    denominator = float(np.square(tau).sum())
    assert denominator > 0
    k = (T * tau[None]).sum(-1) / denominator
    residual = T - k[:, None] * tau[None]
    nonaffinity = np.linalg.norm(residual, axis=1) / np.maximum(np.linalg.norm(T, axis=1), 1e-12)
    return k, nonaffinity


def legal_support(targets):
    truth = (
        np.float32(.8) + np.float32(.2) * targets['target_encoded'].astype(np.float32)
    ).astype(np.float64)
    return (
        targets['score_mask'].astype(bool)
        & (np.arange(truth.shape[1])[None] >= 100)
        & (truth > .01)
    )


def _geometry(unit, details, targets):
    tau = (c.QUERY - 100) / 1000.
    k, nonaffinity = clock_geometry(details['T'], tau)
    raw = torch.from_numpy(details['clock_raw']).double()
    gamma, onset, width = [value.numpy() for value in parameters_from_raw(raw)]
    dense_tau = (np.arange(101, 5001) - 100) / 1000.
    if unit['arm'] == 'FNC-CLOCK':
        dense_T, dense_speed = normalized_clock(torch.from_numpy(dense_tau)[None], raw)
        dense_T, dense_speed = dense_T.numpy(), dense_speed.numpy()
    else:
        dense_T = np.broadcast_to(dense_tau[None], (len(raw), len(dense_tau)))
        dense_speed = np.ones_like(dense_T)
    support = legal_support(targets)[:, 100:]
    affine = k[:, None] * dense_tau[None]
    deviation = np.abs(dense_T - affine) > (2e-6 + 1e-5 * np.abs(dense_T))
    supported_speed, supported_ratio = [], []
    nonaffine_fraction = np.full(len(raw), np.nan)
    band_fraction = np.full(len(raw), np.nan)
    onset_in_span = np.zeros(len(raw), dtype=bool)
    for index, valid in enumerate(support):
        if not valid.any():
            continue
        supported_speed.extend(dense_speed[index, valid])
        supported_ratio.extend(dense_T[index, valid] / dense_tau[valid])
        nonaffine_fraction[index] = deviation[index, valid].mean()
        if unit['arm'] == 'FNC-CLOCK':
            band_fraction[index] = (np.abs(dense_tau[valid] - onset[index]) <= width[index]).mean()
            onset_in_span[index] = dense_tau[valid].min() <= onset[index] <= dense_tau[valid].max()
    extra = dict(
        ids=targets['ids'], domains=targets['domains'], affine_k=k,
        nonaffinity=nonaffinity, gamma=gamma, onset=onset, width=width,
        legal_positions=support.sum(-1), legal_nonaffine_fraction=nonaffine_fraction,
        legal_transition_band_fraction=band_fraction, onset_within_legal_span=onset_in_span,
    )
    clock = unit['arm'] == 'FNC-CLOCK'
    activation = dict(
        nonlinear_clock_parameterization=clock,
        raw_coordinates=[summarize(details['clock_raw'][:, j]) for j in range(3)],
        gamma=summarize(gamma) if clock else None,
        onset=summarize(onset) if clock else None,
        width=summarize(width) if clock else None,
        fixed_grid_nonaffinity=summarize(nonaffinity),
        fixed_grid_affine_k=summarize(k),
        fixed_grid_speed=summarize(details['speed'].ravel()),
        fixed_grid_T_over_tau=summarize((details['T'] / tau[None]).ravel()),
        legal_speed=summarize(supported_speed), legal_T_over_tau=summarize(supported_ratio),
        legal_nonaffine_fraction=summarize(nonaffine_fraction),
        onset_within_legal_span_cells=int(onset_in_span.sum()) if clock else None,
        legal_transition_band_fraction=summarize(band_fraction) if clock else None,
        rate_multipliers=summarize(details['rate_multipliers'].ravel()),
        source_domain_geometry=[dict(
            source_domain=domain,
            cell_appearances=int((targets['domains'].astype(str) == domain).sum()),
            nonaffinity=summarize(nonaffinity[targets['domains'].astype(str) == domain]),
        ) for domain in sorted(set(targets['domains'].astype(str)))],
    )
    return extra, activation


def run(unit):
    assert unit in c.units() and unit['action'] == 'new_train'
    c.verify_lock()
    c.verify_source_seal()
    receipt_path = c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json')
    root = c.PRIVATE / 'source_clock_diagnostics' / unit['name']
    source_path = c.PRIVATE / 'evaluations' / unit['name'] / 'source.npz'
    lock_sha = c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    selection_sha = c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    if receipt_path.exists():
        prior = c.read(receipt_path)
        assert prior['status'] == 'COMPLETE' and prior['unit'] == unit
        assert prior['lock_sha256'] == lock_sha
        assert prior['source_selection_seal_sha256'] == selection_sha
        assert c.sha(source_path) == prior['source_archive_sha256']
        assert c.sha(root / 'details.npz') == prior['detail_archive_sha256']
        return prior

    network, fit, metadata = load_selected(unit)
    cache = c.load_cache(unit['fold'], unit['seed'], 'val', cutoff=100)
    targets = c.load_targets(unit['fold'], 'val', include_aux_anchors=False)
    original, details, calls = predict_cached(network, cache, collect_context=True)
    archive_prediction(source_path, original, targets)
    reference_path = c.PRIVATE / 'fits' / unit['name'] / 'source_validation.npz'
    assert c.sha(reference_path) == fit['validation_archive_sha256']
    reference = load_archive(reference_path)
    np.testing.assert_allclose(original['queries'], reference['queries'], atol=2e-6, rtol=1e-5)
    np.testing.assert_array_equal(original['learned_anchor'], reference['learned_anchor'])
    base_binding = c.base_binding(unit)
    assert c.sha(base_binding['source_archive']) == base_binding['source_archive_sha256']
    base_prediction = load_archive(base_binding['source_archive'])
    for key in ('ids', 'domains', 'target_encoded', 'score_mask'):
        np.testing.assert_array_equal(base_prediction[key], reference[key])
    np.testing.assert_allclose(original['learned_anchor'], base_prediction['learned_anchor'], atol=2e-6, rtol=1e-5)
    extra, activation = _geometry(unit, details, targets)
    c.save_npz(root / 'details.npz', **details, **extra)
    checks = Checks()
    source_block = output_receipt(source_path, targets, checks, unit['name'] + '/source')
    modes = ('ORIGINAL', 'IDENTITY', 'AFFINE') if unit['arm'] == 'FNC-CLOCK' else ('ORIGINAL',)
    interventions = {}
    native_original = (
        np.float32(.8) + np.float32(.2) * original['prediction'].astype(np.float32)
    ).astype(np.float64)
    support = legal_support(targets)
    base_native = (
        np.float32(.8) + np.float32(.2) * base_prediction['prediction'].astype(np.float32)
    ).astype(np.float64)
    base_change = dict(
        fixed_query_encoded_MAE=float(np.abs(original['queries'] - base_prediction['queries']).mean()),
        legal_native_MAE=float(np.abs(native_original[support] - base_native[support]).mean()),
        queries_within_original_restore_tolerance=bool(np.allclose(
            original['queries'], base_prediction['queries'], atol=2e-6, rtol=1e-5)),
        numeric_comparison_atol=2e-6, numeric_comparison_rtol=1e-5,
    )
    if fit['selected_update'] == 0:
        assert base_change['queries_within_original_restore_tolerance']
    readout_calls = calls
    for mode in modes:
        if mode == 'ORIGINAL':
            output = original
        else:
            output, _, mode_calls = predict_cached(network, cache, mode=mode)
            readout_calls += mode_calls
        if mode == 'IDENTITY':
            np.testing.assert_allclose(output['queries'], base_prediction['queries'], atol=2e-6, rtol=1e-5)
        np.testing.assert_array_equal(output['learned_anchor'], original['learned_anchor'])
        path = root / (mode + '.npz')
        archive_prediction(path, output, targets)
        block = output_receipt(path, targets, checks, unit['name'] + '/' + mode)
        native = (
            np.float32(.8) + np.float32(.2) * output['prediction'].astype(np.float32)
        ).astype(np.float64)
        query_delta = output['queries'] - original['queries']
        legal_delta = native[support] - native_original[support]
        interventions[mode] = dict(
            **block,
            all_fixed_query_encoded_MAE=float(np.abs(query_delta).mean()),
            all_fixed_query_encoded_max=float(np.abs(query_delta).max()),
            legal_native_output_MAE=float(np.abs(legal_delta).mean()) if len(legal_delta) else None,
            legal_native_output_RMSE=float(np.sqrt(np.square(legal_delta).mean())) if len(legal_delta) else None,
            legal_native_output_max=float(np.abs(legal_delta).max()) if len(legal_delta) else None,
            scored_positions=int(support.sum()),
        )
    network.assert_frozen()
    result = dict(
        status='COMPLETE', unit=unit, lock_sha256=lock_sha,
        source_selection_seal_sha256=selection_sha,
        selected_checkpoint_sha256=fit['selected_checkpoint_sha256'],
        frozen_base_checkpoint_sha256=c.base_binding(unit)['selected_checkpoint_sha256'],
        frozen_base_state_sha256=network.frozen_base_state_hash(),
        selected_update=fit['selected_update'], selected_update0=fit['selected_update'] == 0,
        source_cells=len(targets['ids']), source_archive_sha256=source_block['archive_sha256'],
        source_cache_manifest_sha256=c.sha(c.cache_directory(unit['fold'], unit['seed'], 'val', 100) / 'manifest.json'),
        encoder_forward_calls=0, cached_readout_microbatches=readout_calls,
        original_cached_readout_microbatches=calls, additional_diagnostic_encoder_calls=0,
        optimizer_updates=0, target_arrays_read=0,
        activation=activation, interventions=interventions,
        base_prediction_change=base_change,
        detail_archive_sha256=c.sha(root / 'details.npz'),
        affine_k_uses_labels_or_future_support=False,
        nonaffine_numeric_comparison_atol=2e-6,
        nonaffine_numeric_comparison_rtol=1e-5,
        dense_clock_geometry_evaluation_dtype='float64_from_saved_FP32_raw',
        prediction_evaluation_dtype='original_FP32_readout_and_fixed_query_interpolation',
        independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
    )
    c.write(receipt_path, result)
    print('FROZEN_CLOCK_SOURCE_DIAGNOSTIC_COMPLETE', unit['name'], flush=True)
    return result


def seal():
    c.verify_lock()
    c.verify_source_seal()
    seal_path = c.PUBLIC / 'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json'
    if seal_path.exists():
        return c.verify_diagnostic_seal()
    assert not list((c.PUBLIC / 'evaluation_receipts').glob('*.json'))
    assert not list((c.PRIVATE / 'evaluations').glob('*/target.npz'))
    receipts, rows = {}, []
    for unit in c.units():
        if unit['action'] != 'new_train':
            continue
        path = c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json')
        row = c.read(path)
        assert row['unit'] == unit and row['status'] == 'COMPLETE'
        assert row['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
        assert row['source_selection_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
        assert row['target_arrays_read'] == 0 and row['optimizer_updates'] == 0
        assert row['encoder_forward_calls'] == row['additional_diagnostic_encoder_calls'] == 0
        receipts[unit['name']] = c.sha(path)
        rows.append(row)
    assert len(receipts) == 16
    c.write(c.PUBLIC / 'CLOCK_MECHANISM_DIAGNOSTICS.json', dict(
        status='ALL_16_SOURCE_DIAGNOSTICS_COMPLETE', rows=rows,
        target_interventions=0, diagnostic_encoder_forwards=0,
        diagnostic_optimizer_updates=0,
    ))
    c.write(seal_path, dict(
        status='ALL_16_SOURCE_DIAGNOSTICS_SEALED',
        lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
        source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
        receipt_sha256=receipts, new_target_evaluations_at_seal=0,
    ))
    return c.verify_diagnostic_seal()
