"""Eight source-only fits with original model budgets and durable recovery."""
from __future__ import annotations
import gc
import math
import time
import numpy as np
import torch
from . import common as c
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import (atomic_torch_save, state_hash,
    seed_training, rng_state, restore_rng)

MICROBATCH = 8

def configuration(arm):
    table = c.read(c.ROOT / 'configs/baselines.json')
    original = arm.removesuffix('-VIQ')
    c.require(original in ('CPTransformer', 'BatteryMFormer'), 'UNREGISTERED_BASELINE')
    value = {**table['common'], **table[original]}
    value.setdefault('dropout', .1)
    value.update(optimizer='AdamW', betas=[.9, .999], eps=1e-8,
        amsgrad=False, scheduler='constant', precision='fp16_autocast_GradScaler',
        microbatch=MICROBATCH, gradient_clip=None, query_loss_scale='encoded',
        common_anchor_loss_scale='native', common_anchor_weight=1.,
        source_selection='K100_full_native_point_weighted_MAPE',
        inference='original_5000_head; fixed128_query_interpolation_for_scoring')
    return value

def inputs(pack, index, device):
    # No SOH, IDs, metadata, labels or future lengths are forwarded.
    return {'raw': torch.as_tensor(np.ascontiguousarray(pack['raw'][index]),
            device=device, dtype=torch.float32),
        'point_mask': torch.as_tensor(np.ascontiguousarray(pack['point_mask'][index]),
            device=device, dtype=torch.bool)}

@torch.no_grad()
def predict(model, pack, device='cuda', microbatch=MICROBATCH):
    model.eval()
    raw, queries, anchor = [], [], []
    for start in range(0, len(pack['raw']), microbatch):
        with torch.autocast(device_type=device.split(':')[0], dtype=torch.float16,
                enabled=device.startswith('cuda')):
            output = model(**inputs(pack, slice(start, start + microbatch), device))
        raw.append(output['prediction'].float().cpu().numpy().astype(np.float64))
        queries.append(output['queries'].float().cpu().numpy().astype(np.float64))
        anchor.append(output['anchor'].float().cpu().numpy().astype(np.float64))
    rr, qq, aa = np.concatenate(raw), np.concatenate(queries), np.concatenate(anchor)
    c.require(rr.shape == (len(pack['raw']), 5000) and qq.shape == (len(rr), 128)
        and aa.shape == (len(rr),) and np.isfinite(rr).all(), 'FINITE_BASELINE_OUTPUT_REQUIRED')
    c.require(np.array_equal(qq, rr[:, c.queries() - 1]) and np.array_equal(aa, rr[:, 99]),
        'ORIGINAL_OUTPUT_COORDINATES_MISMATCH')
    return {'raw_dense': rr, 'queries': qq, 'learned_anchor': aa,
        'prediction': metrics.dense_from_queries(qq)}

def score_model(model, pack, device='cuda'):
    outputs = predict(model, pack, device)
    scores, cells = metrics.score(outputs['prediction'], pack['target_encoded'],
        pack['score_mask'], pack['domains'], pack['ids'])
    return scores, cells, outputs

def batch_losses(output, target, mask, anchor_target, anchor_mask,
        query_denominator, anchor_denominator):
    """Query encoded MSE; explicitly native (.2*error)^2 anchor MSE."""
    diff = output['queries'].float() - target
    qsum = torch.where(mask, diff.square(), 0.).sum()
    adiff = .2 * (output['anchor'].float() - anchor_target)
    asum = torch.where(anchor_mask, adiff.square(), 0.).sum()
    return (qsum / max(query_denominator, 1) + asum / max(anchor_denominator, 1),
        qsum, asum)

def fit(unit, train_pack, val, lock_sha, on_epoch=None, device='cuda'):
    from .adapters import build
    cfg = configuration(unit['arm'])
    root = c.PRIVATE / 'fits' / unit['name']
    receipt_path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
    if receipt_path.exists():
        old = c.read(receipt_path)
        c.require(old['status'] == 'COMPLETE' and old['lock_sha256'] == lock_sha
            and c.sha(root / 'selected.pt') == old['selected_checkpoint_sha256']
            and c.sha(root / 'source_validation.npz') == old['validation_archive_sha256'],
            'COMPLETED_BASELINE_IDENTITY_CHANGED')
        return old
    root.mkdir(parents=True, exist_ok=True)
    model, buildmeta = build(unit['arm'], unit['seed'], device=device)
    initial_sha = state_hash(model.state_dict())
    seed_training(unit['seed'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
        weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.startswith('cuda'))
    actual_groups = [{k: v for k, v in group.items() if k != 'params'} for group in optimizer.param_groups]
    history, best, best_epoch, stale = [], float('inf'), 0, 0
    updates, attempts, skipped, epoch0, resumed = 0, 0, 0, 1, None
    last, selected = root / 'last.pt', root / 'selected.pt'
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        c.require(saved['lock_sha256'] == lock_sha and saved['unit'] == unit
            and saved['initial_sha256'] == initial_sha, 'BASELINE_RESUME_IDENTITY_CHANGED')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['amp_scaler'])
        history, best, best_epoch, stale = [saved[k] for k in ('history', 'best_score', 'best_epoch', 'stale')]
        updates, attempts, skipped = [saved[k] for k in ('updates', 'attempts', 'skipped')]
        if saved['phase'] == 'BATCH_COMPLETE':
            epoch0, resumed = saved['epoch'], saved
        else:
            epoch0 = saved['epoch'] + 1
        restore_rng(saved['rng'])
        del saved
    elif (root / 'BEGIN.json').exists():
        raise RuntimeError('STARTED_BASELINE_WITHOUT_DURABLE_STATE_' + unit['name'])
    else:
        c.write(root / 'BEGIN.json', {'status': 'BEGIN', 'unit': unit, 'lock_sha256': lock_sha,
            'initial_sha256': initial_sha, 'build': buildmeta, 'config': cfg,
            'actual_optimizer_groups': actual_groups, 'started_unix': c.now()}, exclusive=True)
    qi = c.queries() - 1
    target = np.asarray(train_pack['target_encoded'][:, qi], np.float32)
    valid = np.asarray(train_pack['loss_mask'][:, qi], bool)
    alabel = np.asarray(train_pack['anchor_label_encoded'], np.float32)
    avalid = np.asarray(train_pack['anchor_capacity_state']) == 1
    c.require(np.isfinite(target[valid]).all() and np.isfinite(alabel[avalid]).all(), 'SOURCE_SUPERVISION_NONFINITE')
    started = time.perf_counter()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    effective_batch = int(cfg['batch_size'])
    for epoch in range(epoch0, int(cfg['train_epochs']) + 1):
        if stale >= int(cfg['patience']):
            break
        epoch_start = time.perf_counter()
        model.train()
        order = np.random.default_rng(np.random.SeedSequence([unit['seed'], epoch, 20261030])).permutation(len(target))
        counters = dict(query_sum=0., query_count=0, anchor_sum=0.,
            recovery_sum=0., recovery_count=0, alignment_sum=0., alignment_count=0)
        cursor = 0
        if resumed is not None:
            counters, cursor = resumed['counters'], resumed['next_cursor']
            resumed = None
        def save_state(phase, next_cursor):
            atomic_torch_save(last, {'unit': unit, 'lock_sha256': lock_sha,
                'initial_sha256': initial_sha, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'amp_scaler': scaler.state_dict(),
                'rng': rng_state(), 'history': history, 'best_score': best,
                'best_epoch': best_epoch, 'stale': stale, 'updates': updates,
                'attempts': attempts, 'skipped': skipped, 'epoch': epoch,
                'phase': phase, 'next_cursor': next_cursor, 'counters': counters})
        for start in range(cursor, len(order), effective_batch):
            batch = order[start:start + effective_batch]
            qden, aden = int(valid[batch].sum()), int(avalid[batch].sum())
            rden = int(train_pack['loss_mask'][batch].sum())
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(batch), MICROBATCH):
                ix = batch[begin:begin + MICROBATCH]
                tt = torch.as_tensor(np.where(valid[ix], target[ix], 0.), device=device)
                mm = torch.as_tensor(valid[ix], device=device)
                aa = torch.as_tensor(np.where(avalid[ix], alabel[ix], 0.), device=device)
                am = torch.as_tensor(avalid[ix], device=device)
                with torch.autocast(device_type=device.split(':')[0], dtype=torch.float16,
                        enabled=device.startswith('cuda')):
                    output = model(**inputs(train_pack, ix, device))
                    loss, qsum, asum = batch_losses(output, tt, mm, aa, am, qden, aden)
                    dense_mask = torch.as_tensor(train_pack['loss_mask'][ix], device=device)
                    dense_target = torch.as_tensor(np.where(train_pack['loss_mask'][ix],
                        train_pack['target_encoded'][ix], 0.).astype(np.float32), device=device)
                    aux = model.training_auxiliary(output, dense_target, dense_mask)
                    loss = loss + cfg.get('lambda_recovery', 0.) * aux['recovery_sum'] / max(rden, 1)
                    loss = loss + cfg.get('lambda_mem', 0.) * aux['alignment_sum'] / len(batch)
                c.require(bool(torch.isfinite(loss)), 'NONFINITE_BASELINE_LOSS')
                scaler.scale(loss).backward()
                counters['query_sum'] += float(qsum.detach().cpu())
                counters['query_count'] += int(mm.sum().cpu())
                counters['anchor_sum'] += float(asum.detach().cpu())
                for key in ('recovery_sum', 'recovery_count', 'alignment_sum', 'alignment_count'):
                    value = aux[key]
                    counters[key] += float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
            # The original runner parses clip flags but never applies clipping.
            # Preserve its actual rule. GradScaler skips overflowed optimizer steps.
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            attempts += 1
            if scaler.get_scale() < scale_before:
                skipped += 1
            else:
                updates += 1
            save_state('BATCH_COMPLETE', min(start + effective_batch, len(order)))
        scores, _, _ = score_model(model, val, device)
        value = scores['full']['point_MAPE']
        c.require(value is not None and math.isfinite(value), 'NONFINITE_SOURCE_SELECTION')
        improved = value < best - 1e-12
        if improved:
            best, best_epoch, stale = value, epoch, 0
            atomic_torch_save(selected, {'unit': unit, 'lock_sha256': lock_sha,
                'initial_sha256': initial_sha, 'epoch': epoch, 'model': model.state_dict(),
                'source_validation': scores})
        else:
            stale += 1
        row = {'epoch': epoch, 'optimizer_updates': updates, 'optimizer_attempts': attempts,
            'amp_overflow_skipped_updates': skipped, **counters,
            'future_query_MSE_encoded': counters['query_sum'] / max(counters['query_count'], 1),
            'common_anchor_MSE_native': counters['anchor_sum'] / max(int(avalid.sum()), 1),
            'source_validation': scores, 'selected': improved, 'best_epoch': best_epoch,
            'seconds': time.perf_counter() - epoch_start}
        history.append(row)
        save_state('EPOCH_COMPLETE', len(order))
        c.write(root / 'history.json', history)
        print('EPOCH', unit['name'], epoch, 'val_point_MAPE', round(value, 7),
            'best', best_epoch, 'updates', updates, 'seconds', round(row['seconds'], 2), flush=True)
        if on_epoch is not None:
            on_epoch(unit, row)
    selected_state = torch.load(selected, map_location=device, weights_only=False)
    c.require(selected_state['lock_sha256'] == lock_sha, 'SELECTED_BASELINE_CHANGED')
    model.load_state_dict(selected_state['model'], strict=True)
    scores, rows, outputs = score_model(model, val, device)
    c.require(abs(scores['full']['point_MAPE'] - best) <= 1e-10, 'SELECTED_BASELINE_REPLAY_MISMATCH')
    c.save_npz(root / 'source_validation.npz', **outputs,
        target_encoded=val['target_encoded'], score_mask=val['score_mask'],
        loss_mask=val['loss_mask'], ids=val['ids'], domains=val['domains'])
    c.write(root / 'per_cell_source_validation.json', rows)
    receipt = {'status': 'COMPLETE', 'unit': unit, 'lock_sha256': lock_sha,
        'initial_sha256': initial_sha, 'build': buildmeta, 'config': cfg,
        'actual_optimizer_groups': actual_groups, 'source_validation': scores,
        'selected_checkpoint_sha256': c.sha(selected),
        'validation_archive_sha256': c.sha(root / 'source_validation.npz'),
        'history_sha256': c.sha(root / 'history.json'), 'epochs_completed': len(history),
        'selected_epoch': best_epoch, 'optimizer_updates': updates,
        'optimizer_attempts': attempts, 'amp_overflow_skipped_updates': skipped,
        'stop_reason': 'PATIENCE' if stale >= cfg['patience'] else 'EPOCH_CAP',
        'trailing_nonimproving_epochs': stale,
        'seconds_this_invocation': time.perf_counter() - started,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved() if device.startswith('cuda') else 0,
        'new_fit': True, 'target_scored': False}
    c.write(receipt_path, receipt, exclusive=True)
    del model, optimizer, selected_state
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return receipt
