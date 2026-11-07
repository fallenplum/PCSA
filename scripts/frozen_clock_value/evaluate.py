"""Score the frozen PM16 adapters after all source selections are sealed."""
from pathlib import Path
import hashlib
import time

import numpy as np
import torch

from . import common as c
from scripts.common_flow_state_encoder_factorial.evaluate import (
    copy_authenticated, load_archive, score_archive,
)
from scripts.mamba_flow_fair_confirmation.replay import Checks
from scripts.signal_only_4lodo_epo import metrics


CACHE_FIELDS = ('state', 'condition', 'rate', 'mean', 'anchor')
ARCHIVE_FIELDS = (
    'target_encoded', 'score_mask', 'legacy_score_mask', 'ids', 'domains',
    'loss_mask', 'anchor_label_encoded', 'anchor_capacity_state',
    'scaler_sha256', 'query_records',
)
RESTORE_ATOL = 2e-6
RESTORE_RTOL = 1e-5


def archive_prediction(path, output, targets):
    c.save_npz(path, **output, **{key: targets[key] for key in ARCHIVE_FIELDS})


def check_cohort(archive, targets):
    for key in ARCHIVE_FIELDS:
        np.testing.assert_array_equal(archive[key], targets[key])
    expected = metrics.dense_from_queries(archive['queries'])
    np.testing.assert_array_equal(archive['prediction'], expected)
    assert archive['learned_anchor'].shape == (len(targets['ids']),)
    assert np.isfinite(archive['learned_anchor']).all()


def cache_slice(cache, selection, device):
    assert set(cache) == set(CACHE_FIELDS)
    return {
        key: torch.as_tensor(cache[key][selection], dtype=torch.float32, device=device)
        for key in CACHE_FIELDS
    }


@torch.no_grad()
def predict_cached(network, cache, *, mode='ORIGINAL', collect_context=False):
    """Read the stored FP32 state without executing a VIQ encoder."""
    network.eval()
    device = next(network.parameters()).device
    queries, anchors, context_parts = [], [], {}
    samples = len(cache['anchor'])
    for start in range(0, samples, 8):
        context = cache_slice(cache, slice(start, start + 8), device)
        result = network.forward_cached(
            context, cutoff=100, mode=mode, return_context=collect_context,
        )
        queries.append(result['queries'].float().cpu().numpy().astype(np.float64))
        anchors.append(result['anchor'].float().cpu().numpy().astype(np.float64))
        if collect_context:
            for key, value in result['context'].items():
                if isinstance(value, torch.Tensor):
                    context_parts.setdefault(key, []).append(value.float().cpu().numpy())
    query_values = np.concatenate(queries)
    anchor_values = np.concatenate(anchors)
    assert query_values.shape == (samples, 128)
    assert anchor_values.shape == (samples,)
    assert np.isfinite(query_values).all() and np.isfinite(anchor_values).all()
    np.testing.assert_array_equal(anchor_values, cache['anchor'].astype(np.float64))
    output = dict(
        queries=query_values,
        learned_anchor=anchor_values,
        prediction=metrics.dense_from_queries(query_values),
    )
    details = {key: np.concatenate(parts) for key, parts in context_parts.items()}
    return output, details, (samples + 7) // 8


def load_selected(unit, device='cuda'):
    from .model import build

    fit = c.read(c.PUBLIC / 'fits' / (unit['name'] + '.json'))
    assert fit['status'] == 'COMPLETE' and fit['unit'] == unit
    assert fit['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    path = c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
    assert c.sha(path) == fit['selected_checkpoint_sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert checkpoint['unit'] == unit
    assert checkpoint['state']['update'] == fit['selected_update']
    network, metadata = build(unit, require_canonical=True)
    network.load_state_dict(checkpoint['model'], strict=True)
    network.assert_frozen()
    assert checkpoint['frozen_base_state_sha256'] == metadata['frozen_base_state_sha256']
    assert sum(p.numel() for p in network.parameters()) == 100848
    assert sum(p.numel() for p in network.parameters() if p.requires_grad) == 323
    network = network.to(device).eval()
    return network, fit, metadata


def output_receipt(path, targets, checks, label):
    archive = load_archive(path)
    check_cohort(archive, targets)
    scoring, cells = score_archive(archive, checks, label)
    c.write(path.with_name(path.stem + '_cells.json'), cells)
    return dict(
        scoring=scoring,
        cells=len(targets['ids']),
        archive_sha256=c.sha(path),
        scaler_sha256=str(targets['scaler_sha256']),
        query_records_sha256=hashlib.sha256(
            np.ascontiguousarray(targets['query_records']).tobytes()
        ).hexdigest(),
    )


def prediction_difference(reference, prediction):
    for key in ('ids', 'domains', 'score_mask', 'target_encoded'):
        np.testing.assert_array_equal(reference[key], prediction[key])
    return {
        key + '_maximum_encoded_difference': float(np.max(np.abs(reference[key] - prediction[key])))
        for key in ('queries', 'learned_anchor', 'prediction')
    }


def _authenticated_base(unit):
    binding = c.base_binding(unit)
    for path_key, hash_key in (
        ('selected_path', 'selected_checkpoint_sha256'),
        ('fit_receipt_path', 'fit_receipt_sha256'),
        ('source_archive', 'source_archive_sha256'),
    ):
        assert c.sha(binding[path_key]) == binding[hash_key]
    return binding


def eval_one(unit):
    assert unit in c.units()
    c.verify_lock()
    c.verify_source_seal()
    c.verify_diagnostic_seal()
    lock_sha = c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    selection_sha = c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    diagnostic_sha = c.sha(c.PUBLIC / 'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json')
    receipt_path = c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
    root = c.PRIVATE / 'evaluations' / unit['name']
    if receipt_path.exists():
        receipt = c.read(receipt_path)
        assert receipt['unit'] == unit and receipt['status'] == 'COMPLETE'
        assert receipt['lock_sha256'] == lock_sha
        assert receipt['source_selection_seal_sha256'] == selection_sha
        assert receipt['source_diagnostic_seal_sha256'] == diagnostic_sha
        for role, block in receipt['outputs'].items():
            assert c.sha(root / (role + '.npz')) == block['archive_sha256']
        return receipt

    started = time.perf_counter()
    checks = Checks()
    binding = _authenticated_base(unit)
    source_targets = c.load_targets(unit['fold'], 'val', include_aux_anchors=False)
    target_targets = c.load_targets(unit['fold'], 'test', include_aux_anchors=False)
    source_path, target_path = root / 'source.npz', root / 'target.npz'
    frozen_base_sha = binding['selected_checkpoint_sha256']
    restore = None
    calls = 0
    if unit['action'] == 'reuse':
        assert unit['arm'] == 'PM16'
        assert c.sha(binding['target_archive']) == binding['target_archive_sha256']
        copy_authenticated(binding['source_archive'], source_path, binding['source_archive_sha256'])
        copy_authenticated(binding['target_archive'], target_path, binding['target_archive_sha256'])
        selected_sha = frozen_base_sha
        selected_update = c.read(binding['fit_receipt_path'])['selected_update']
    else:
        from .cache import ensure

        diagnostic = c.read(c.PUBLIC / 'source_diagnostic_receipts' / (unit['name'] + '.json'))
        assert diagnostic['status'] == 'COMPLETE'
        assert c.sha(source_path) == diagnostic['source_archive_sha256']
        ensure(unit['fold'], unit['seed'], 'test')
        cache = c.load_cache(unit['fold'], unit['seed'], 'test', cutoff=100)
        network, fit, metadata = load_selected(unit)
        prediction, _, calls = predict_cached(network, cache)
        archive_prediction(target_path, prediction, target_targets)
        selected_sha = fit['selected_checkpoint_sha256']
        selected_update = fit['selected_update']
        if selected_update == 0:
            reference = load_archive(binding['target_archive'])
            check_cohort(reference, target_targets)
            actual = load_archive(target_path)
            restore = prediction_difference(reference, actual)
            for key in ('queries', 'learned_anchor'):
                np.testing.assert_allclose(
                    actual[key], reference[key], atol=RESTORE_ATOL, rtol=RESTORE_RTOL,
                )
        del network
        torch.cuda.empty_cache()

    outputs = {
        'source': output_receipt(source_path, source_targets, checks, unit['name'] + '/source'),
        'target': output_receipt(target_path, target_targets, checks, unit['name'] + '/target'),
    }
    result = dict(
        status='COMPLETE', unit=unit, lock_sha256=lock_sha,
        source_selection_seal_sha256=selection_sha,
        source_diagnostic_seal_sha256=diagnostic_sha,
        selected_checkpoint_sha256=selected_sha,
        frozen_base_checkpoint_sha256=frozen_base_sha,
        selected_update=selected_update,
        selected_update0=unit['action'] != 'reuse' and selected_update == 0,
        reused_selected_checkpoint=unit['action'] == 'reuse',
        outputs=outputs,
        independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
        target_cached_readout_microbatches=calls,
        evaluation_encoder_forward_calls=0,
        target_interventions=0, new_optimizer_updates=0,
        target_used_for_selection=False,
        update0_base_prediction_difference=restore,
        seconds=time.perf_counter() - started,
    )
    c.write(receipt_path, result)
    print('FROZEN_CLOCK_EVALUATION_COMPLETE', unit['name'], flush=True)
    return result
