"""Durable source-only fits; selected predictions are sealed before target scoring."""
from __future__ import annotations
import copy
import gc
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from . import common as c, metrics

EPOCHS = 250
PATIENCE = 50
EFFECTIVE_BATCH = 32
MICROBATCH = 16
LR = .0003
WEIGHT_DECAY = .01
CLIP = 1.

def state_hash(state):
    import hashlib
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def atomic_torch_save(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.tmp')
    torch.save(value, temp)
    os.replace(temp, p)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch': torch.random.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.random.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])

def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_tensors(pack, index, device):
    # Explicit whitelist: IDs, domains, labels and valid future length never enter forward.
    take = lambda name, dtype=None: torch.as_tensor(np.ascontiguousarray(pack[name][index]),
        dtype=dtype, device=device)
    # Path tokens are packed in original order before trailing padding. Remove
    # only padding after the last observed token in this effective microbatch.
    valid = np.asarray(pack['path_mask'][index])
    width = int(np.where(valid, np.arange(valid.shape[-1]) + 1, 0).max(initial=1))
    return {'raw': take('raw', torch.float32), 'point_mask': take('point_mask', torch.bool),
        'path_features': torch.as_tensor(np.ascontiguousarray(pack['path_features'][index][..., :width, :]),
            dtype=torch.float32, device=device),
        'path_mask': torch.as_tensor(np.ascontiguousarray(valid[..., :width]), dtype=torch.bool, device=device)}

@torch.no_grad()
def predict(model, pack, device, microbatch=MICROBATCH):
    model.eval()
    outputs, anchors = [], []
    for start in range(0, len(pack['raw']), microbatch):
        result = model(**make_tensors(pack, slice(start, start + microbatch), device))
        outputs.append(result['queries'].detach().cpu().numpy().astype(np.float64))
        anchors.append(result['anchor'].detach().cpu().numpy().astype(np.float64))
    q, a = np.concatenate(outputs), np.concatenate(anchors)
    c.require(q.shape == (len(pack['raw']), 128) and a.shape == (len(pack['raw']),)
        and np.isfinite(q).all() and np.isfinite(a).all(), 'FINITE_MODEL_QUERIES_AND_LEARNED_ANCHOR_REQUIRED')
    return q, a

def score_model(model, pack, device):
    q, a = predict(model, pack, device)
    result, rows = metrics.score(metrics.dense_from_queries(q), pack['target_encoded'],
        pack['score_mask'], pack['domains'], pack['ids'])
    return result, rows, q, a

def fit(unit, train, val, lock_sha, device='cuda', on_epoch=None):
    from .model import build
    name = unit['name']
    root = c.PRIVATE / 'fits' / name
    receipt_path = c.PUBLIC / 'fits' / (name + '.json')
    if receipt_path.exists():
        old = c.read(receipt_path)
        c.require(old['status'] == 'COMPLETE' and old['lock_sha256'] == lock_sha,
            'INVALID_COMPLETED_UNIT_RECEIPT')
        c.require(c.sha(root / 'selected.pt') == old['selected_checkpoint_sha256']
            and c.sha(root / 'source_validation.npz') == old['validation_archive_sha256'],
            'COMPLETED_UNIT_ARTIFACT_CHANGED')
        return old
    c.require(len(train['raw']) > 0 and len(val['raw']) > 0, 'NONEMPTY_TRAIN_VALIDATION')
    root.mkdir(parents=True, exist_ok=True)
    model, buildmeta = build(unit['arm'], unit['seed'], device=device)
    initial_sha = state_hash(model.state_dict())
    seed_training(unit['seed'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history, best_score, best_epoch, stale, updates, epoch0 = [], float('inf'), 0, 0, 0, 1
    resumed_batch = None
    last_path, selected_path = root / 'last.pt', root / 'selected.pt'
    if last_path.exists():
        saved = torch.load(last_path, map_location=device, weights_only=False)
        c.require(saved['lock_sha256'] == lock_sha and saved['unit'] == unit
            and saved['initial_sha256'] == initial_sha, 'RESUME_IDENTITY_CHANGED')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        history, best_score = saved['history'], saved['best_score']
        best_epoch, stale, updates = saved['best_epoch'], saved['stale'], saved['updates']
        if saved.get('phase') == 'BATCH_COMPLETE':
            epoch0, resumed_batch = saved['epoch'], saved
        else:
            epoch0 = saved['epoch'] + 1
        restore_rng(saved['rng'])
    elif (root / 'BEGIN.json').exists():
        # A started unit without a durable epoch checkpoint must be investigated.
        raise RuntimeError('INCOMPLETE_STARTED_UNIT_WITHOUT_RESUME_STATE_' + name)
    else:
        c.write(root / 'BEGIN.json', {'status': 'BEGIN', 'unit': unit, 'lock_sha256': lock_sha,
            'initial_sha256': initial_sha, 'started_unix': c.now(), 'build': buildmeta}, exclusive=True)
    qi = c.queries() - 1
    target = np.asarray(train['target_encoded'][:, qi], np.float32)
    valid = np.asarray(train['loss_mask'][:, qi], bool)
    anchor = np.asarray(train['anchor_label_encoded'], np.float32)
    anchor_valid = np.asarray(train['anchor_capacity_state']) == 1
    c.require(np.isfinite(target[valid]).all() and np.isfinite(anchor[anchor_valid]).all(), 'FINITE_SOURCE_SUPERVISION')
    started = time.perf_counter()
    for epoch in range(epoch0, EPOCHS + 1):
        if stale >= PATIENCE:
            break
        epoch_start = time.perf_counter()
        model.train()
        # Independent epoch shuffle, identical across arms and insensitive to dropout RNG consumption.
        order = np.random.default_rng(np.random.SeedSequence([unit['seed'], epoch, 20261030])).permutation(len(target))
        future_sum, future_count, anchor_sum, cursor = 0., 0, 0., 0
        if resumed_batch is not None and resumed_batch['epoch'] == epoch:
            future_sum, future_count, anchor_sum = (resumed_batch[k] for k in ('future_sum', 'future_count', 'anchor_sum'))
            cursor = resumed_batch['next_cursor']
            resumed_batch = None
        for start in range(cursor, len(order), EFFECTIVE_BATCH):
            batch = order[start:start + EFFECTIVE_BATCH]
            denominator = int(valid[batch].sum())
            anchor_denominator = int(anchor_valid[batch].sum())
            optimizer.zero_grad(set_to_none=True)
            for ms in range(0, len(batch), MICROBATCH):
                ix = batch[ms:ms + MICROBATCH]
                result = model(**make_tensors(train, ix, device))
                tt = torch.as_tensor(np.where(valid[ix], target[ix], 0), device=device)
                mm = torch.as_tensor(valid[ix], device=device)
                aa = torch.as_tensor(np.where(anchor_valid[ix], anchor[ix], 0), device=device)
                am = torch.as_tensor(anchor_valid[ix], device=device)
                terms = torch.where(mm, (result['queries'] - tt).square(), 0.).sum()
                auxiliary = torch.where(am, (result['anchor'] - aa).square(), 0.).sum()
                loss = terms / max(denominator, 1) + auxiliary / max(anchor_denominator, 1)
                c.require(bool(torch.isfinite(loss)), 'NONFINITE_TRAIN_LOSS')
                loss.backward()
                future_sum += float(terms.detach().cpu())
                future_count += int(mm.sum().detach().cpu())
                anchor_sum += float(auxiliary.detach().cpu())
            gradnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            # Each complete effective batch is durable. Resume does not repeat
            # known optimizer steps or discard an interrupted first epoch.
            atomic_torch_save(last_path, {'unit': unit, 'lock_sha256': lock_sha, 'initial_sha256': initial_sha,
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
                'history': history, 'epoch': epoch, 'best_score': best_score, 'best_epoch': best_epoch,
                'stale': stale, 'updates': updates, 'phase': 'BATCH_COMPLETE',
                'next_cursor': min(start + EFFECTIVE_BATCH, len(order)),
                'future_sum': future_sum, 'future_count': future_count, 'anchor_sum': anchor_sum})
        validation, _, _, _ = score_model(model, val, device)
        selected_score = validation['full']['point_MAPE']
        c.require(selected_score is not None and np.isfinite(selected_score), 'FINITE_SOURCE_SELECTION_METRIC')
        improved = selected_score < best_score - 1e-12
        if improved:
            best_score, best_epoch, stale = selected_score, epoch, 0
            atomic_torch_save(selected_path, {'unit': unit, 'lock_sha256': lock_sha,
                'initial_sha256': initial_sha, 'epoch': epoch, 'model': model.state_dict(),
                'source_validation': validation})
        else:
            stale += 1
        row = {'epoch': epoch, 'optimizer_updates': updates, 'future_query_MSE_encoded': future_sum / max(future_count, 1),
            'anchor_MSE_encoded': anchor_sum / max(int(anchor_valid.sum()), 1),
            'anchor_observations': int(anchor_valid.sum()), 'query_observations': future_count,
            'source_validation': validation, 'selected': improved, 'best_epoch': best_epoch,
            'seconds': time.perf_counter() - epoch_start}
        history.append(row)
        atomic_torch_save(last_path, {'unit': unit, 'lock_sha256': lock_sha, 'initial_sha256': initial_sha,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
            'history': history, 'epoch': epoch, 'best_score': best_score, 'best_epoch': best_epoch,
            'stale': stale, 'updates': updates, 'phase': 'EPOCH_COMPLETE'})
        c.write(root / 'history.json', history)
        print('EPOCH', name, epoch, 'val_point_MAPE', round(selected_score, 7),
            'best', best_epoch, 'seconds', round(row['seconds'], 2), flush=True)
        if on_epoch is not None:
            on_epoch(unit, row)
    saved = torch.load(selected_path, map_location=device, weights_only=False)
    c.require(saved['lock_sha256'] == lock_sha and saved['initial_sha256'] == initial_sha, 'SELECTED_IDENTITY_CHANGED')
    model.load_state_dict(saved['model'], strict=True)
    validation, per_cell, q, a = score_model(model, val, device)
    c.require(abs(validation['full']['point_MAPE'] - best_score) <= 1e-10, 'SELECTED_REPLAY_MISMATCH')
    c.save_npz(root / 'source_validation.npz', queries=q, prediction=metrics.dense_from_queries(q),
        learned_anchor=a, target_encoded=val['target_encoded'], score_mask=val['score_mask'],
        loss_mask=val['loss_mask'], ids=val['ids'], domains=val['domains'])
    c.write(root / 'per_cell_source_validation.json', per_cell)
    receipt = {'status': 'COMPLETE', 'unit': unit, 'lock_sha256': lock_sha,
        'initial_sha256': initial_sha, 'selected_checkpoint_sha256': c.sha(selected_path),
        'validation_archive_sha256': c.sha(root / 'source_validation.npz'),
        'history_sha256': c.sha(root / 'history.json'), 'build': buildmeta,
        'epochs_completed': len(history), 'selected_epoch': best_epoch, 'optimizer_updates': updates,
        'source_validation': validation, 'target_scored': False, 'new_fit': True,
        'seconds_this_invocation': time.perf_counter() - started,
        'selection_metric': 'K100_full_native_point_weighted_MAPE_source_validation_only',
        'early_stopping': 'strict_improvement_gt_1e-12; earliest_tie; patience50; max250'}
    c.write(receipt_path, receipt, exclusive=True)
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return receipt
