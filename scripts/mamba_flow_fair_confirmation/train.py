"""Successful-update-budgeted FAIR training; no target data in selection.

The three inherited models already emit encoded values. In particular the
original B0 has no native conversion in its forward graph.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import (
    atomic_torch_save, state_hash, seed_training, rng_state, restore_rng)

MICROBATCH = 8
EFFECTIVE_BATCH = 32
MAX_UPDATES = 4000
VALIDATE_EVERY = 100
MINIMUM_UPDATES = 1500
PATIENCE = 10


def configuration(arm):
    c.require(arm in c.ARMS, 'ONLY_REGISTERED_FAIR_MODELS')
    b0 = arm == 'B0-FAIR'
    bmf = arm == 'BatteryMFormer-VIQ-FAIR'
    return dict(optimizer='AdamW', learning_rate=3e-4 if b0 else (1.5e-4 if bmf else 5e-5),
        weight_decay=0. if bmf else .01, betas=[.9, .999], eps=1e-8, amsgrad=False,
        scheduler='none', dropout=.2 if arm == 'CPTransformer-VIQ-FAIR' else .1,
        gradient_clip=1. if b0 else None,
        precision='FP32' if b0 else 'FP16_autocast_GradScaler_FP32_loss',
        batch_size=EFFECTIVE_BATCH, microbatch=MICROBATCH,
        max_successful_updates=MAX_UPDATES, validation_every_successful_updates=VALIDATE_EVERY,
        minimum_successful_updates=MINIMUM_UPDATES, patience_validations=PATIENCE,
        early_stopping='reset_at1500;count_nonimproving_validations_from1600;earliest_stop2500',
        checkpoint_tie_tolerance=1e-12, shuffle_seed_tag=20261030,
        public_future_weight=1., public_anchor_weight=1.,
        query_loss_scale='encoded', anchor_loss_scale='encoded',
        lambda_recovery=100. if bmf else 0., lambda_mem=10. if bmf else 0.,
        source_selection='full_K100_native_point_weighted_MAPE',
        initial_state_eligible_for_selection=False,
        training_rng_seed_placement='after_original_model_and_AdamW_GradScaler_constructors;before_initial_snapshot_or_batch',
        amp_initial_scale=65536., amp_growth_factor=2., amp_backoff_factor=.5,
        amp_growth_interval=2000,
        successful_update_guard='unscaled_gradients_finite_equals_GradScaler_actual_found_inf_skip_decision',
        inference='fixed128_query_interpolation;original_Direct_outputs_also_saved',
        recovery_storage='full_resume_each100success;lossless_gradient_intent_per_attempt',
        recovery_step_checksum='noncryptographic_bit_sums_weighted_sums_and17samples;full_checkpoint_SHA256')


def inputs(pack, index, device):
    return {'raw': torch.as_tensor(np.ascontiguousarray(pack['raw'][index]),
                dtype=torch.float32, device=device),
            'point_mask': torch.as_tensor(np.ascontiguousarray(pack['point_mask'][index]),
                dtype=torch.bool, device=device)}


def _amp_enabled(model, device):
    return str(device).startswith('cuda') and model.fair_arm != 'B0-FAIR'


def _autocast(model, device):
    return torch.autocast(device_type=str(device).split(':')[0], dtype=torch.float16,
        enabled=_amp_enabled(model, device))


@torch.no_grad()
def predict(model, pack, device='cuda', microbatch=MICROBATCH):
    model.eval()
    queries, anchors, raw = [], [], []
    for start in range(0, len(pack['raw']), microbatch):
        with _autocast(model, device):
            output = model(**inputs(pack, slice(start, start+microbatch), device))
        queries.append(output['queries'].float().cpu().numpy().astype(np.float64))
        anchors.append(output['anchor'].float().cpu().numpy().astype(np.float64))
        if 'prediction' in output:
            raw.append(output['prediction'].float().cpu().numpy().astype(np.float64))
    q, a = np.concatenate(queries), np.concatenate(anchors)
    c.require(q.shape == (len(pack['raw']), 128) and a.shape == (len(q),)
        and np.isfinite(q).all() and np.isfinite(a).all(), 'FINITE_FAIR_QUERY_ANCHOR_REQUIRED')
    result = dict(queries=q, learned_anchor=a, prediction=metrics.dense_from_queries(q))
    if raw:
        dense = np.concatenate(raw)
        c.require(dense.shape == (len(q), 5000) and np.isfinite(dense).all()
            and np.array_equal(dense[:, c.queries()-1], q)
            and np.array_equal(dense[:, 99], a), 'FAIR_ORIGINAL_DIRECT_COORDINATES_CHANGED')
        result['raw_dense'] = dense
    return result


def score_model(model, pack, device='cuda'):
    outputs = predict(model, pack, device)
    scores, cells = metrics.score(outputs['prediction'], pack['target_encoded'],
        pack['score_mask'], pack['domains'], pack['ids'])
    return scores, cells, outputs


def batch_losses(output, target, mask, anchor_target, anchor_mask,
        query_denominator, anchor_denominator):
    """Both public terms use encoded MSE and effective-batch denominators."""
    # Mask before subtraction, rather than multiplying a NaN loss by zero.
    truth = torch.where(mask, target.float(), 0.)
    pred = torch.where(mask, output['queries'].float(), 0.)
    atruth = torch.where(anchor_mask, anchor_target.float(), 0.)
    apred = torch.where(anchor_mask, output['anchor'].float(), 0.)
    qsum = (pred-truth).square().sum()
    asum = (apred-atruth).square().sum()
    return (qsum / max(int(query_denominator), 1)
        + asum / max(int(anchor_denominator), 1), qsum, asum)


def update_selection(value, update, best_score, best_update, stale, cfg):
    """Minimum-update warm phase does not consume post-minimum patience."""
    c.require(math.isfinite(value), 'NONFINITE_FAIR_SOURCE_SELECTION')
    improved = value < best_score - cfg['checkpoint_tie_tolerance']
    if improved:
        best_score, best_update = float(value), int(update)
    if update <= cfg['minimum_successful_updates'] or improved:
        stale = 0
    else:
        stale += 1
    return best_score, best_update, stale, improved


def epoch_order(size, seed, epoch, tag=20261030):
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), int(tag)])).permutation(size)


def finite_gradients(model):
    flags = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    return bool(torch.stack(flags).all()) if flags else True


def _empty_interval():
    return dict(query_sum=0., query_count=0, anchor_sum=0., anchor_count=0,
        recovery_sum=0., recovery_count=0, alignment_sum=0., alignment_count=0,
        public_batch_loss_sum=0., recovery_weighted_batch_loss_sum=0.,
        alignment_weighted_batch_loss_sum=0., total_batch_loss_sum=0.,
        batch_attempts=0, sample_presentations=0, successful_sample_presentations=0,
        finite_gradient_attempts=0, nonfinite_gradient_attempts=0)


def _interval_metrics(v, cfg):
    return dict(future_query_MSE_encoded=v['query_sum']/max(v['query_count'], 1),
        common_anchor_MSE_encoded=v['anchor_sum']/max(v['anchor_count'], 1),
        recovery_MSE_encoded=v['recovery_sum']/max(v['recovery_count'], 1),
        alignment_mean=v['alignment_sum']/max(v['alignment_count'], 1),
        recovery_MSE_weighted=cfg['lambda_recovery']*v['recovery_sum']/max(v['recovery_count'], 1),
        alignment_mean_weighted=cfg['lambda_mem']*v['alignment_sum']/max(v['alignment_count'], 1),
        mean_effective_batch_public_loss=v['public_batch_loss_sum']/max(v['batch_attempts'], 1),
        mean_effective_batch_total_loss=v['total_batch_loss_sum']/max(v['batch_attempts'], 1))


def fit(unit, train_pack, val, lock_sha, on_validation=None, device='cuda', on_step=None):
    from .models import build
    from . import journal
    cfg = configuration(unit['arm'])
    root = c.PRIVATE/'fits'/unit['name']
    receipt_path = c.PUBLIC/'fits'/(unit['name']+'.json')
    if receipt_path.exists():
        old = c.read(receipt_path)
        c.require(old['status'] == 'COMPLETE' and old['lock_sha256'] == lock_sha
            and c.sha(root/'selected.pt') == old['selected_checkpoint_sha256']
            and c.sha(root/'source_validation.npz') == old['validation_archive_sha256']
            and c.sha(root/'history.json') == old['history_sha256'], 'COMPLETED_FAIR_IDENTITY_CHANGED')
        return old
    root.mkdir(parents=True, exist_ok=True)
    model, buildmeta = build(unit['arm'], unit['seed'], device=device)
    initial_sha = state_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
        weight_decay=cfg['weight_decay'], betas=tuple(cfg['betas']), eps=cfg['eps'], amsgrad=cfg['amsgrad'])
    scaler = torch.amp.GradScaler('cuda', enabled=_amp_enabled(model, device))
    # Lazy optimizer imports may consume Python's process RNG. Establish the
    # recorded training RNG only after all constructors, before any batch.
    seed_training(unit['seed'])
    actual_groups = [{k: v for k, v in group.items() if k != 'params'} for group in optimizer.param_groups]
    state = dict(updates=0, attempts=0, skipped=0, epoch=1, cursor=0, completed_epochs=0,
        last_batch_epoch=0, sample_presentations=0, successful_sample_presentations=0,
        best_score=float('inf'), best_update=0, best_epoch=0, stale=0,
        history=[], interval=_empty_interval(), gradient_finite_attempts=0,
        nonfinite_gradient_attempts=0, training_seconds=0., validation_seconds=0.,
        snapshot_seconds=0., journal_seconds=0.)
    recovery = dict(recovery_materialization_steps=0, uncommitted_intents_materialized=0,
        new_logical_optimizer_updates=0, new_model_forwards=0, new_sample_presentations=0)
    last, selected, directory = root/'last.pt', root/'selected.pt', root/'journal'
    directory.mkdir(parents=True, exist_ok=True)

    def snapshot(path):
        stamp = time.perf_counter()
        atomic_torch_save(path, dict(unit=unit, lock_sha256=lock_sha, initial_sha256=initial_sha,
            model=model.state_dict(), optimizer=optimizer.state_dict(), amp_scaler=scaler.state_dict(),
            rng=rng_state(), state=state, history=state['history'],
            epoch=state['last_batch_epoch'], update=state['updates'], updates=state['updates'],
            attempts=state['attempts'], skipped=state['skipped'], next_cursor=state['cursor'],
            best_update=state['best_update'], best_score=state['best_score'],
            phase='COMPLETE_SNAPSHOT', recovery_accounting=recovery))
        state['snapshot_seconds'] += time.perf_counter()-stamp

    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        c.require(saved['unit'] == unit and saved['lock_sha256'] == lock_sha
            and saved['initial_sha256'] == initial_sha, 'FAIR_RESUME_IDENTITY_CHANGED')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['amp_scaler'])
        restore_rng(saved['rng'])
        state = saved['state']
        prior_recovery = saved.get('recovery_accounting', recovery)
        del saved
        state, current_recovery = journal.recover(directory, model, optimizer, scaler, state)
        recovery = {key: prior_recovery.get(key, 0)+current_recovery.get(key, 0) for key in recovery}
        c.write(root/'RECOVERY_ACCOUNTING.json', recovery)
    else:
        c.require(not (root/'BEGIN.json').exists(), 'STARTED_FAIR_WITHOUT_DURABLE_STATE')
        c.write(root/'BEGIN.json', dict(status='BEGIN', unit=unit, lock_sha256=lock_sha,
            initial_sha256=initial_sha, build=buildmeta, config=cfg,
            actual_optimizer_groups=actual_groups, started_unix=c.now()), exclusive=True)
        snapshot(last)

    qi = c.queries()-1
    target = np.asarray(train_pack['target_encoded'][:, qi], np.float32)
    valid = np.asarray(train_pack['loss_mask'][:, qi], bool)
    alabel = np.asarray(train_pack['anchor_label_encoded'], np.float32)
    avalid = np.asarray(train_pack['anchor_capacity_state']) == 1
    c.require(len(target) > 0 and np.isfinite(target[valid]).all()
        and np.isfinite(alabel[avalid]).all(), 'FAIR_SOURCE_SUPERVISION_INVALID')
    started = time.perf_counter()
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    def validation():
        stamp = time.perf_counter()
        scores, cells, outputs = score_model(model, val, device)
        value = scores['full']['point_MAPE']
        c.require(value is not None and math.isfinite(value), 'FAIR_SOURCE_SELECTION_INVALID')
        state['best_score'], state['best_update'], state['stale'], improved = update_selection(
            value, state['updates'], state['best_score'], state['best_update'], state['stale'], cfg)
        if improved:
            state['best_epoch'] = state['last_batch_epoch']
        key = f"update_{state['updates']:06d}"
        archive = root/'validations'/(key+'.npz')
        cells_file = root/'validations'/(key+'_per_cell.json')
        c.save_npz(archive, **outputs, target_encoded=val['target_encoded'], score_mask=val['score_mask'],
            loss_mask=val['loss_mask'], ids=val['ids'], domains=val['domains'])
        c.write(cells_file, cells)
        state['validation_seconds'] += time.perf_counter()-stamp
        row = dict(update=state['updates'], optimizer_updates=state['updates'],
            optimizer_attempts=state['attempts'], amp_overflow_skipped_updates=state['skipped'],
            sample_presentations=state['sample_presentations'],
            successful_sample_presentations=state['successful_sample_presentations'],
            epoch=state['last_batch_epoch'], completed_epochs=state['completed_epochs'],
            selected=improved, best_update=state['best_update'], best_score=state['best_score'],
            early_stopping_stale=state['stale'], source_validation=scores,
            validation_archive_path=archive.relative_to(root).as_posix(),
            validation_archive_sha256=c.sha(archive), per_cell_archive_path=cells_file.relative_to(root).as_posix(),
            per_cell_archive_sha256=c.sha(cells_file), interval=dict(state['interval']),
            training_seconds=state['training_seconds'], validation_seconds=state['validation_seconds'],
            snapshot_seconds=state['snapshot_seconds'], journal_seconds=state['journal_seconds'],
            seconds_this_invocation=time.perf_counter()-started,
            **_interval_metrics(state['interval'], cfg))
        state['history'].append(row)
        state['interval'] = _empty_interval()
        c.write(root/'history.json', state['history'])
        if improved:
            snapshot(selected)
        snapshot(last)
        removed = journal.prune_completed_gradients(directory, state['attempts'])
        c.write(root/'journal_segments'/(key+'.json'), dict(snapshot_update=state['updates'],
            snapshot_attempt=state['attempts'], snapshot_sha256=c.sha(last),
            purged_gradient_intents=removed, step_commit_records_retained=True))
        print('VALIDATION', unit['name'], state['updates'], 'val_point_MAPE', round(value, 7),
            'best_update', state['best_update'], 'stale', state['stale'],
            'samples', state['sample_presentations'], flush=True)
        if on_validation is not None:
            on_validation(unit, row)

    while True:
        last_validated = state['history'][-1]['update'] if state['history'] else 0
        # A recovered committed batch at update100 must validate before update101.
        if state['updates'] > last_validated and state['updates'] % cfg['validation_every_successful_updates'] == 0:
            validation()
        if state['updates'] >= cfg['max_successful_updates'] or (
                state['updates'] > cfg['minimum_successful_updates']
                and state['stale'] >= cfg['patience_validations']):
            break
        stamp = time.perf_counter()
        model.train()
        order = epoch_order(len(target), unit['seed'], state['epoch'], cfg['shuffle_seed_tag'])
        batch = order[state['cursor']:state['cursor']+cfg['batch_size']]
        c.require(len(batch) > 0, 'EMPTY_FAIR_EFFECTIVE_BATCH')
        qden, aden = int(valid[batch].sum()), int(avalid[batch].sum())
        rden = int(train_pack['loss_mask'][batch].sum())
        mden = int(np.asarray(train_pack['loss_mask'][batch], bool).any(-1).sum())
        optimizer.zero_grad(set_to_none=True)
        batch_stats = _empty_interval()
        batch_stats.update(query_count=qden, anchor_count=aden, batch_attempts=1,
            sample_presentations=len(batch))
        for start in range(0, len(batch), cfg['microbatch']):
            index = batch[start:start+cfg['microbatch']]
            tt = torch.as_tensor(np.where(valid[index], target[index], 0.), device=device)
            mm = torch.as_tensor(valid[index], device=device)
            aa = torch.as_tensor(np.where(avalid[index], alabel[index], 0.), device=device)
            am = torch.as_tensor(avalid[index], device=device)
            with _autocast(model, device):
                output = model(**inputs(train_pack, index, device))
                public, qsum, asum = batch_losses(output, tt, mm, aa, am, qden, aden)
                zero = public * 0.
                aux = dict(recovery_sum=zero, recovery_count=0, alignment_sum=zero, alignment_count=0)
                if cfg['lambda_recovery'] or cfg['lambda_mem']:
                    dense_mask = torch.as_tensor(train_pack['loss_mask'][index], device=device)
                    dense_target = torch.as_tensor(np.where(train_pack['loss_mask'][index],
                        train_pack['target_encoded'][index], 0.).astype(np.float32), device=device)
                    aux = model.training_auxiliary(output, dense_target, dense_mask)
                recovery_loss = cfg['lambda_recovery']*aux['recovery_sum']/max(rden, 1)
                alignment_loss = cfg['lambda_mem']*aux['alignment_sum']/max(mden, 1)
                loss = public+recovery_loss+alignment_loss
            c.require(bool(torch.isfinite(loss)), 'NONFINITE_FAIR_TRAINING_LOSS')
            scaler.scale(loss).backward()
            batch_stats['query_sum'] += float(qsum.detach())
            batch_stats['anchor_sum'] += float(asum.detach())
            for key in ('recovery_sum', 'recovery_count', 'alignment_sum', 'alignment_count'):
                batch_stats[key] += float(aux[key].detach()) if torch.is_tensor(aux[key]) else float(aux[key])
            batch_stats['public_batch_loss_sum'] += float(public.detach())
            batch_stats['recovery_weighted_batch_loss_sum'] += float(recovery_loss.detach())
            batch_stats['alignment_weighted_batch_loss_sum'] += float(alignment_loss.detach())
            batch_stats['total_batch_loss_sum'] += float(loss.detach())
        scaler.unscale_(optimizer)
        finite = finite_gradients(model)
        amp_found_inf = (any(bool(value.item()) for value in
            scaler._found_inf_per_device(optimizer).values()) if scaler.is_enabled() else False)
        c.require(finite == (not amp_found_inf), 'GRADIENT_FINITE_AND_ACTUAL_AMP_SKIP_DISAGREE')
        c.require(finite or scaler.is_enabled(), 'NONFINITE_FAIR_FP32_GRADIENT')
        norm = None
        if finite and cfg['gradient_clip'] is not None:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip']))
            c.require(math.isfinite(norm), 'NONFINITE_FAIR_GRADIENT_NORM')
        batch_stats['finite_gradient_attempts' if finite else 'nonfinite_gradient_attempts'] = 1
        batch_stats['successful_sample_presentations'] = len(batch) if finite else 0
        state['training_seconds'] += time.perf_counter()-stamp
        state['attempts'] += 1
        state['updates'] += int(finite)
        state['skipped'] += int(not finite)
        state['sample_presentations'] += len(batch)
        state['successful_sample_presentations'] += len(batch) if finite else 0
        state['gradient_finite_attempts'] += int(finite)
        state['nonfinite_gradient_attempts'] += int(not finite)
        state['last_batch_epoch'] = state['epoch']
        state['cursor'] += len(batch)
        if state['cursor'] == len(target):
            state['completed_epochs'] = state['epoch']
            state['epoch'] += 1
            state['cursor'] = 0
        for key, value in batch_stats.items():
            state['interval'][key] += value
        step_record = dict(attempt=state['attempts'], optimizer_updates=state['updates'],
            amp_overflow_skipped_updates=state['skipped'], epoch=state['last_batch_epoch'],
            next_epoch=state['epoch'], next_cursor=state['cursor'], samples=len(batch),
            batch_indices_sha256=hashlib.sha256(np.ascontiguousarray(batch).tobytes()).hexdigest(),
            query_denominator=qden, anchor_denominator=aden,
            recovery_denominator=rden if cfg['lambda_recovery'] else 0,
            alignment_denominator=mden if cfg['lambda_mem'] else 0,
            gradient_finite=finite, gradient_norm_before_clip=norm,
            amp_found_inf=amp_found_inf,
            public_loss=batch_stats['public_batch_loss_sum'],
            total_loss=batch_stats['total_batch_loss_sum'],
            recovery_loss_weighted=batch_stats['recovery_weighted_batch_loss_sum'],
            alignment_loss_weighted=batch_stats['alignment_weighted_batch_loss_sum'],
            sample_presentations=state['sample_presentations'],
            successful_sample_presentations=state['successful_sample_presentations'])
        stamp = time.perf_counter()
        _, intent = journal.write_intent(directory, model, state, rng_state(), scaler.state_dict(), finite, step_record)
        scaler.step(optimizer)
        scaler.update()
        committed = journal.commit(directory, intent, model, optimizer, scaler.state_dict())
        state['journal_seconds'] += time.perf_counter()-stamp
        step_record['commit_sha256'] = c.sha(directory/f"commit_{state['attempts']:06d}.json")
        c.write(root/'steps'/f"attempt_{state['attempts']:06d}.json", step_record)
        del intent, committed
        if on_step is not None:
            on_step(unit, step_record)

    selected_state = torch.load(selected, map_location=device, weights_only=False)
    c.require(selected_state['lock_sha256'] == lock_sha and selected_state['initial_sha256'] == initial_sha
        and selected_state['update'] == state['best_update'], 'FAIR_SELECTED_CHECKPOINT_CHANGED')
    model.load_state_dict(selected_state['model'], strict=True)
    scores, cells, outputs = score_model(model, val, device)
    c.require(abs(scores['full']['point_MAPE']-state['best_score']) <= 1e-10,
        'FAIR_SELECTED_RESTORATION_MISMATCH')
    c.save_npz(root/'source_validation.npz', **outputs, target_encoded=val['target_encoded'],
        score_mask=val['score_mask'], loss_mask=val['loss_mask'], ids=val['ids'], domains=val['domains'])
    c.write(root/'per_cell_source_validation.json', cells)
    receipt = dict(status='COMPLETE', unit=unit, lock_sha256=lock_sha,
        initial_sha256=initial_sha, build=buildmeta, config=cfg, actual_optimizer_groups=actual_groups,
        source_validation=scores, selected_checkpoint_sha256=c.sha(selected),
        resume_checkpoint_sha256=c.sha(last), validation_archive_sha256=c.sha(root/'source_validation.npz'),
        history_sha256=c.sha(root/'history.json'), epochs_completed=state['completed_epochs'],
        epochs_started=state['last_batch_epoch'], selected_epoch=state['best_epoch'],
        selected_update=state['best_update'], optimizer_updates=state['updates'],
        optimizer_attempts=state['attempts'], amp_overflow_skipped_updates=state['skipped'],
        sample_presentations=state['sample_presentations'],
        successful_sample_presentations=state['successful_sample_presentations'],
        stop_reason='PATIENCE10_AFTER1500' if state['stale'] >= cfg['patience_validations'] else 'UPDATE_CAP',
        trailing_nonimproving_validations=state['stale'], validation_count=len(state['history']),
        gradient_finite_attempts=state['gradient_finite_attempts'],
        nonfinite_gradient_attempts=state['nonfinite_gradient_attempts'],
        training_seconds=state['training_seconds'], validation_seconds=state['validation_seconds'],
        snapshot_seconds=state['snapshot_seconds'], journal_seconds=state['journal_seconds'],
        seconds_this_invocation=time.perf_counter()-started,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if str(device).startswith('cuda') else 0,
        recovery_accounting=recovery, new_fit=True, target_scored=False)
    c.write(receipt_path, receipt, exclusive=True)
    del model, optimizer, selected_state
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return receipt
