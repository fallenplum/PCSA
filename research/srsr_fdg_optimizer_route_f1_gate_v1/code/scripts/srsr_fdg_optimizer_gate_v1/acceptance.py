"""Finite source-only acceptance before the formal execution lock is created."""
from __future__ import annotations

import argparse
import hashlib
import time
import numpy as np
import torch

from . import common as c
from . import train as tr
from .data import load_context
from .diagnostics import state_hash


def manual_full_gradient(model, pack, index, device, *, cutoff=40):
    """Independent full-batch BOTH calculation for a two-cell eval probe."""
    model.eval()
    model.zero_grad(set_to_none=True)
    query_index = c.QUERY - 1
    data = c.inputs(pack, index, device)
    target = torch.as_tensor(pack['target_encoded'][index][:, query_index], device=device)
    mask = torch.as_tensor(pack['loss_mask'][index][:, query_index], device=device)
    anchor = torch.as_tensor(pack['anchor_label_encoded'][index], device=device)
    anchor_mask = torch.as_tensor(pack['anchor_capacity_state'][index] == 1, device=device)
    auxiliary = torch.as_tensor(pack['target_encoded'][index, cutoff - 1], device=device)
    auxiliary_mask = torch.as_tensor(pack['capacity_state'][index, cutoff - 1] == 1, device=device)
    future_denominator = int(mask.sum())
    anchor_denominator = int(anchor_mask.sum())
    auxiliary_denominator = int(auxiliary_mask.sum())
    main, _, _ = tr.batch_losses(model(**data), target, mask, anchor, anchor_mask,
                                  future_denominator, anchor_denominator)
    extra, _, _ = tr.batch_losses(model(**data, cutoff=cutoff), target, mask, auxiliary,
                                   auxiliary_mask, future_denominator, auxiliary_denominator)
    loss = main + .25 * extra
    loss.backward()
    gradients = {name: value.grad.detach().clone() for name, value in model.named_parameters()}
    return gradients, float(loss.detach()), dict(main_query_labels=future_denominator,
        main_anchor_labels=anchor_denominator, auxiliary_query_labels=future_denominator,
        auxiliary_anchor_labels=auxiliary_denominator, auxiliary_cutoff=cutoff,
        sample_presentations=len(index))


def maximum_difference(first, second):
    return max(float((first[name].detach() - second[name].detach()).abs().max()) for name in first)


def deterministic_source_pair(pack):
    query_index = c.QUERY - 1
    eligible = np.flatnonzero(pack['point_mask'].reshape(len(pack['ids']), -1).any(-1)
        & pack['loss_mask'][:, query_index].any(-1) & (pack['anchor_capacity_state'] == 1))
    ordered = sorted(eligible.tolist(), key=lambda index: hashlib.sha256(str(pack['ids'][index]).encode()).digest())
    if len(ordered) < 2:
        raise ValueError('TWO_SOURCE_CELLS_WITH_LEGAL_QUERY_AND_ANCHOR_SUPPORT_REQUIRED')
    return np.asarray(ordered[:2], dtype=np.int64)


def masked_summary_check(model, data):
    altered = {name: value.clone() for name, value in data.items()}
    altered['point_mask'][:, [1, 5, 19, 99]] = False
    altered['raw'][~altered['point_mask']] = float('nan')
    altered['reference'][~altered['point_mask']] = float('nan')
    features, valid = model.local_encode_views(altered['raw'], altered['reference'], altered['point_mask'], 100)
    value = torch.where(valid[..., None], features + model.record_position[None], 0.)
    for block in model.condition_blocks:
        value = block(value, valid)
    value = torch.where(valid[..., None], model.condition_norm(value), 0.)
    mean = value.sum(1) / valid.sum(1).clamp_min(1)[:, None]
    last_indices = torch.where(valid, torch.arange(100, device=value.device)[None], -1).max(-1).values
    last = value[torch.arange(len(value), device=value.device), last_indices.clamp_min(0)]
    last = torch.where((last_indices >= 0)[:, None], last, 0.)
    expected = torch.cat((mean, last), -1)
    captured = []
    handle = model.condition_pool.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
    try:
        model(**altered)
    finally:
        handle.remove()
    torch.testing.assert_close(captured[0], expected, rtol=1e-6, atol=1e-6)
    masked_error = float((captured[0] - expected).abs().max())
    empty = {name: value.clone() for name, value in data.items()}
    empty['point_mask'].zero_()
    empty['raw'].fill_(float('nan'))
    empty['reference'].fill_(float('nan'))
    captured = []
    handle = model.condition_pool.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
    try:
        output = model(**empty)
    finally:
        handle.remove()
    assert torch.equal(captured[0], torch.zeros_like(captured[0]))
    assert bool(torch.isfinite(output['queries']).all() and torch.isfinite(output['anchor']).all())
    return dict(masked_mean_last_max_absolute_error=masked_error,
                last_record_invalid_exercised=True, all_missing_summary_exact_zero=True,
                all_missing_predictions_finite=True)


def run(device='cuda'):
    """Run finite forward/backward checks using source roles, with zero updates."""
    c.math_flags()
    started = time.perf_counter()
    full = load_context('RWTH', 'full', 'train')
    proxy = load_context('RWTH', 'proxy', 'train')
    unseen = load_context('RWTH', 'proxy', 'val')
    assert len(c.clients(full)) == 9 and len(c.clients(proxy)) == 5
    assert set(c.clients(proxy)).isdisjoint(c.HOLDOUT)
    assert set(c.clients(unseen)) == set(c.HOLDOUT)
    assert all(not bool((pack['domains'].astype(str) == 'RWTH').any()) for pack in (full, proxy, unseen))
    assert set(proxy['ids'].astype(str)).isdisjoint(unseen['ids'].astype(str))
    models, initializations = {}, {}
    for seed in c.SEEDS:
        hashes = {}
        for architecture in ('SR-000', 'SR-111'):
            model, metadata = c.build(architecture, seed, device)
            assert sum(value.numel() for value in model.parameters()) == 100525
            assert not any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())
            model.eval()
            hashes[architecture] = state_hash(model)
            initializations[f'{architecture}/seed{seed}'] = dict(state_sha256=hashes[architecture], metadata=metadata)
            if seed == c.SEEDS[0]:
                models[architecture] = model
        assert hashes['SR-000'] == hashes['SR-111']
    records, backward_counts = [], []
    for architecture, model in models.items():
        before = state_hash(model)
        index = deterministic_source_pair(full)
        original = c.inputs(full, index, device)
        with torch.no_grad():
            baseline = model(**original)
            repeated = model(**original)
            torch.testing.assert_close(baseline['queries'], repeated['queries'], rtol=0, atol=0)
            for cutoff in (40, 60, 80):
                expected = model(**original, cutoff=cutoff)['queries']
                changed = {name: value.clone() for name, value in original.items()}
                changed['raw'][:, cutoff:] = float('nan')
                changed['reference'][:, cutoff:] = float('nan')
                torch.testing.assert_close(expected, model(**changed, cutoff=cutoff)['queries'], rtol=0, atol=0)
            invalid = {name: value.clone() for name, value in original.items()}
            invalid['raw'][~original['point_mask']] = float('nan')
            invalid['reference'][~original['point_mask']] = float('nan')
            torch.testing.assert_close(baseline['queries'], model(**invalid)['queries'], rtol=0, atol=0)
            reverse = model(**original, query_records=c.QUERY[::-1].copy())['queries']
            torch.testing.assert_close(baseline['queries'].flip(-1), reverse, rtol=1e-6, atol=1e-6)
            parts = [model(**original, query_records=query)['queries'] for query in np.array_split(c.QUERY, 2)]
            torch.testing.assert_close(baseline['queries'], torch.cat(parts, -1), rtol=1e-6, atol=1e-6)
            origin = model(**original, query_records=np.asarray([100]))
            torch.testing.assert_close(origin['queries'][:, 0], origin['anchor'], rtol=0, atol=0)
            mean_mask = masked_summary_check(model, original)
            poisoned = dict(full)
            for name in ('target_encoded', 'anchor_label_encoded'):
                poisoned[name] = np.full_like(full[name], np.nan)
            for name in ('loss_mask', 'score_mask', 'capacity_state', 'anchor_capacity_state'):
                poisoned[name] = np.zeros_like(full[name])
            isolated = c.inputs(poisoned, index, device)
            assert set(isolated) == {'raw', 'reference', 'point_mask'}
            assert all(torch.equal(original[name], isolated[name]) for name in original)
            torch.testing.assert_close(baseline['queries'], model(**isolated)['queries'], rtol=0, atol=0)
            proxy_input = c.inputs(proxy, deterministic_source_pair(proxy), device)
            assert bool(torch.isfinite(model(**proxy_input)['queries']).all())
        gradients, loss, counts = tr.objective_gradient(model, full, index, c.SEEDS[0], 'RWTH',
            'full', 'acceptance', 0, 0, device, training=False, auxiliary_cutoff=40)
        reference_gradient, reference_loss, manual_counts = manual_full_gradient(model, full, index, device, cutoff=40)
        for name in gradients:
            torch.testing.assert_close(gradients[name], reference_gradient[name], rtol=2e-5, atol=2e-6)
        assert counts == manual_counts
        saved_microbatch = c.MICROBATCH
        try:
            c.MICROBATCH = 1
            split_gradient, split_loss, split_counts = tr.objective_gradient(model, full, index, c.SEEDS[0],
                'RWTH', 'full', 'acceptance', 0, 0, device, training=False, auxiliary_cutoff=40)
        finally:
            c.MICROBATCH = saved_microbatch
        for name in gradients:
            torch.testing.assert_close(gradients[name], split_gradient[name], rtol=2e-4, atol=2e-5)
        assert counts == split_counts and not model.training
        assert all(bool(torch.isfinite(value).all()) for value in gradients.values())
        assert sum(float(value.double().square().sum()) for value in gradients.values()) > 0
        assert state_hash(model) == before
        model.zero_grad(set_to_none=True)
        backward_counts.extend([counts, manual_counts, split_counts])
        records.append(dict(architecture=architecture, full_source_pair_size=2,
            microbatch_8_vs_full_max_gradient_error=maximum_difference(gradients, reference_gradient),
            microbatch_8_vs_1_max_gradient_error=maximum_difference(gradients, split_gradient),
            loss=loss, full_batch_loss=reference_loss, microbatch1_loss=split_loss,
            legal_denominators=counts, deterministic_eval=True, prefix_nan_isolation=True,
            invalid_point_nan_isolation=True, query_permutation=True, query_splitting=True,
            anchor_at_cutoff_exact=True, labels_and_future_masks_excluded_from_inputs=True,
            proxy_source_forward_finite=True, parameters_and_buffers_unchanged=True, **mean_mask))
    with torch.no_grad():
        same_view = dict(original, reference=original['raw'])
        first, second = (models[arm](**same_view) for arm in ('SR-000', 'SR-111'))
        torch.testing.assert_close(first['queries'], second['queries'], rtol=1e-6, atol=1e-6)
    record = dict(status='PASS_FINITE_SOURCE_ONLY_PRELOCK_ACCEPTANCE', optimizer_updates=0,
        target_archive_reads=0, source_contexts_read=['RWTH/full/train', 'RWTH/proxy/train', 'RWTH/proxy/val'],
        full_train_clients=9, proxy_train_clients=5, proxy_unseen_sources=list(c.HOLDOUT),
        proxy_sources_excluded_from_training=True, full_and_proxy_outer_source_excluded=True,
        initialized_parameter_and_buffer_hashes=initializations, common_initialization_between_routes=True,
        same_view_SR000_SR111_forward_matches=True, checks=records, actual_backward_batches=len(backward_counts),
        source_backward_sample_presentations=sum(row['sample_presentations'] for row in backward_counts),
        microbatch_setting_restored=c.MICROBATCH == 8, source_backward_supports=backward_counts,
        forward_input_audit_scope='model_input_interface_and_current_cached_source_prefix_only',
        upstream_physical_cycle_or_phase_mask_origin_reaudited=False,
        seconds=time.perf_counter() - started,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None)
    c.write(c.REPORT / 'ENGINEERING_ACCEPTANCE.json', record)
    print(record['status'], record['seconds'], flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.device)
