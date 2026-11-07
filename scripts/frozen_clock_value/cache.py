"""One deterministic frozen encoder pass per cell, cutoff and selected base."""
from pathlib import Path
import os
import time

import numpy as np
import torch

from . import common as c
from .model import load_base
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.multiprefix_signal_confirmation.model import prefix_support


def _inputs(fold, role):
    with np.load(c.data_path(fold, role), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in ('raw', 'point_mask', 'ids', 'scaler_sha256')}


def ensure(fold, seed, role, device='cuda'):
    """Serialize the two arms sharing one target cache, including retries."""
    lock_path = c.PRIVATE / 'cache_locks' / f'{fold}_PM16_seed{seed}_{role}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.write(b'0')
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            return _ensure_unlocked(fold, seed, role, device)
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@torch.no_grad()
def _ensure_unlocked(fold, seed, role, device='cuda'):
    """Create all registered cutoffs for one base and role, or verify reuse."""
    assert role in ('train', 'val', 'test')
    if role == 'test':
        c.verify_diagnostic_seal()
    cutoffs = (40, 60, 80, 100) if role == 'train' else (100,)
    manifests = []
    if all((c.cache_directory(fold, seed, role, k) / 'manifest.json').exists() for k in cutoffs):
        for cutoff in cutoffs:
            c.load_cache(fold, seed, role, cutoff)
            manifests.append(c.read(c.cache_directory(fold, seed, role, cutoff) / 'manifest.json'))
        return manifests
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = _inputs(fold, role)
    unit = dict(arm='PM16', fold=fold, seed=seed)
    binding = c.base_binding(unit)
    base, _ = load_base(unit)
    base = base.to(device).eval()
    before = parameter_hash(base)
    assert before == binding['base_state_sha256']
    source_identity = c.read(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold + '/' + role]['sha256']
    for cutoff in cutoffs:
        directory = c.cache_directory(fold, seed, role, cutoff)
        manifest_path = directory / 'manifest.json'
        if manifest_path.exists():
            c.load_cache(fold, seed, role, cutoff)
            manifests.append(c.read(manifest_path))
            continue
        began = time.perf_counter()
        directory.mkdir(parents=True, exist_ok=True)
        chunks = {key: [] for key in c.CACHE_FIELDS}
        batch_hashes = {}
        calls = 0
        for start in range(0, len(pack['raw']), 8):
            end = min(start + 8, len(pack['raw']))
            path = directory / 'batches' / f'{start:06d}.npz'
            identity = dict(fold=fold, seed=seed, role=role, cutoff=cutoff, start=start, end=end,
                selected_checkpoint_sha256=binding['selected_checkpoint_sha256'], input_archive_sha256=source_identity)
            marker = path.with_suffix('.json')
            if path.exists():
                record = c.read(marker)
                assert record['identity'] == identity and record['status'] == 'COMPLETE'
                assert c.sha(path) == record['sha256']
                with np.load(path, allow_pickle=False) as archive:
                    values = {key: archive[key].copy() for key in c.CACHE_FIELDS}
            else:
                assert not marker.exists(), 'ENCODER_CALL_REQUIRES_RECOVERY_WITHOUT_SILENT_REENCODING'
                c.write(marker, dict(status='ENCODING_STARTED', identity=identity, encoder_calls=1))
                raw = torch.as_tensor(np.ascontiguousarray(pack['raw'][start:end]), dtype=torch.float32, device=device)
                mask = torch.as_tensor(np.ascontiguousarray(pack['point_mask'][start:end]), dtype=torch.bool, device=device)
                prefix_support(raw, mask, cutoff)
                state, anchor, (rate, mean), context = base.infer(raw, mask, cutoff=cutoff)
                result = dict(state=state, condition=context['c'], rate=rate, mean=mean, anchor=anchor)
                values = {key: value.detach().cpu().numpy().astype(np.float32) for key, value in result.items()}
                assert all(np.isfinite(value).all() for value in values.values())
                c.save_npz(path, **values)
                c.write(marker, dict(status='COMPLETE', identity=identity, encoder_calls=1, sha256=c.sha(path)))
                calls += 1
            for key in c.CACHE_FIELDS:
                chunks[key].append(values[key])
            batch_hashes[path.name] = c.sha(path)
        combined = {key: np.concatenate(values) for key, values in chunks.items()}
        assert parameter_hash(base) == before
        assert all(not p.requires_grad and p.grad is None for p in base.parameters())
        c.save_npz(directory / 'states.npz', **combined)
        manifest = dict(status='COMPLETE', fold=fold, seed=seed, role=role, cutoff=cutoff,
            selected_checkpoint_sha256=binding['selected_checkpoint_sha256'], base_state_sha256=before,
            frozen_state_sha256_after=parameter_hash(base), input_archive_sha256=source_identity,
            scaler_sha256=str(pack['scaler_sha256']), cells=len(pack['raw']),
            input_cell_order_sha256=c.array_hash(pack['ids']), query_records_sha256=c.array_hash(c.QUERY),
            cached_fields=list(c.CACHE_FIELDS), contains_future_supervision=False, dtype='float32',
            archive_sha256=c.sha(directory / 'states.npz'), batch_sha256=batch_hashes,
            total_encoder_forward_calls=len(batch_hashes), encoder_forward_calls_this_invocation=calls,
            cell_encoding_presentations=len(pack['raw']), optimizer_updates=0, deterministic_eval=True,
            microbatch=8, seconds=time.perf_counter() - began)
        c.write(manifest_path, manifest)
        c.load_cache(fold, seed, role, cutoff)
        manifests.append(manifest)
    receipt = dict(status='COMPLETE', fold=fold, seed=seed, role=role,
        selected_checkpoint_sha256=binding['selected_checkpoint_sha256'],
        cache_manifest_sha256={f'K{m["cutoff"]}': c.sha(c.cache_directory(fold, seed, role, m['cutoff']) / 'manifest.json') for m in manifests},
        cutoffs=list(cutoffs), cells=manifests[0]['cells'],
        encoder_forward_calls=sum(m['total_encoder_forward_calls'] for m in manifests),
        optimizer_updates=0, frozen_parameters=100525, frozen_base_state_sha256_before=before,
        frozen_base_state_sha256_after=parameter_hash(base), fp32=True, no_future_supervision_in_cache=True)
    c.write(c.PUBLIC / 'cache_receipts' / f'{fold}_PM16_seed{seed}_{role}.json', receipt)
    del base, pack
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return manifests


def seal_source_caches():
    manifests = {}
    for fold in c.FOLDS:
        for seed in c.SEEDS:
            for role in ('train', 'val'):
                for cutoff in ((40, 60, 80, 100) if role == 'train' else (100,)):
                    c.load_cache(fold, seed, role, cutoff)
                    path = c.cache_directory(fold, seed, role, cutoff) / 'manifest.json'
                    manifests[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    assert len(manifests) == 40
    result = dict(status='ALL_40_SOURCE_CACHES_AUTHENTICATED', manifests=manifests,
        base_models=8, cache_precision='FP32', cached_supervision_fields=0, optimizer_updates=0,
        target_cache_created=False)
    c.write(c.PUBLIC / 'SOURCE_CACHE_AUTHENTICATION.json', result)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', choices=c.FOLDS, required=True)
    parser.add_argument('--seed', type=int, choices=c.SEEDS, required=True)
    parser.add_argument('--role', choices=('train', 'val', 'test'), required=True)
    args = parser.parse_args()
    ensure(args.fold, args.seed, args.role)
