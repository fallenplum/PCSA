"""Explicit historical roots and authenticated read-only artifact access."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from scripts.causal_delta_bridge.common import public_guard, canonical_sha, array_sha

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'source_transfer_failure_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
LOCK = REPORT / 'EXPERIMENT_LOCK.json'
PREANALYSIS_LOCK = REPORT / 'PREANALYSIS_RULES.json'
CONFIG = ROOT / 'configs/SOURCE_TRANSFER_FAILURE_V1.json'
BASE = '2aa20b4a10af6811e56bc36b5b38973b4372d189'
BRANCH = 'codex/source-transfer-failure-diagnosis-v1-20261029'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
SPLITS = ('G1', 'G2')
ALL_SPLITS = ('G1', 'G2', 'MG1', 'MG2')
SEEDS = (19, 41, 73, 103)
ALPHAS = (.0001, .001, .01, .1, 1., 10., 100., 1000., 10000.)

QSR_ROOT = ROOT.parent / '_mamba_query_observability_worktree'
V2_ROOT = ROOT.parent / '_mamba_flow_v2_worktree'
V1_ROOT = ROOT.parent / '_battery_mamba_prefix_future_worktree'
COND_ROOT = ROOT.parent / '_condition_generalization_worktree'
BRIDGE_ROOT = ROOT.parent / '_causal_delta_bridge_20261028_worktree'
KERNEL_ROOT = ROOT.parent / '_regularized_nonlinear_matr_worktree'
OLD_ROOT = ROOT.parent / '_raw_signal_strong_baseline_worktree'
REPAIR_ROOT = ROOT.parent / '_train_zero_column_repair_worktree'
QSR_PRIVATE = QSR_ROOT / '.cache/mamba_query_observability_20261029'
V2_PRIVATE = V2_ROOT / '.cache/mamba_flow_v2'
V1_PRIVATE = V1_ROOT / '.cache/battery_mamba_prefix_future_v1'
COND_PRIVATE = COND_ROOT / '.cache/condition_generalization_20261028'
BRIDGE_PRIVATE = BRIDGE_ROOT / '.cache/causal_delta_bridge_20261028'
KERNEL_PRIVATE = KERNEL_ROOT / '.cache/regularized_nonlinear_matr_v1'
OLD_PRIVATE = OLD_ROOT / '.cache/raw_signal_strong_baseline_v1'
REPAIR_PRIVATE = REPAIR_ROOT / '.cache/train_zero_column_repair_v1'
for _prefix in ('QSR', 'V2', 'V1', 'COND', 'BRIDGE', 'KERNEL', 'OLD', 'REPAIR'):
    _root = globals()[_prefix + '_ROOT']
    _stage = globals()[_prefix + '_PRIVATE'].name
    globals()[_prefix + '_PUBLIC'] = _root / 'results' / _stage
    globals()[_prefix + '_REPORT'] = _root / 'report' / _stage


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value, *, exclusive=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    require(not exclusive or not p.exists(), 'EXCLUSIVE_ARTIFACT_EXISTS')
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    for attempt in range(8):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.25)


def save_npz(path, **arrays):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(p)


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as values:
        require(keys is None or set(keys) <= set(values.files), 'MISSING_NPZ_FIELDS')
        return {k: values[k].copy() for k in (values.files if keys is None else keys)}


def query_cycles():
    return np.rint(np.linspace(101., 5000., 128, dtype=np.float64)).astype(np.int64)


def query_indices():
    return query_cycles() - 1


def authenticated(root, item):
    root = Path(root).resolve()
    p = (root / item['path']).resolve()
    require(p.is_relative_to(root) and sha(p) == item['sha256'], 'ARTIFACT_HASH_OR_ROOT_CHANGED')
    return p


def resolve_ref(item):
    names = tuple(prefix + '_PRIVATE' for prefix in ('QSR', 'V2', 'V1', 'COND', 'BRIDGE', 'KERNEL', 'OLD', 'REPAIR'))
    require(item.get('root') in names, 'UNREGISTERED_ARTIFACT_ROOT')
    return authenticated(globals()[item['root']], item)


def data_manifest():
    lock = read(QSR_REPORT / 'EXPERIMENT_LOCK.json')
    require(sha(QSR_REPORT / 'EXPERIMENT_LOCK.json') == sha(ROOT / 'report/mamba_query_observability_20261029/EXPERIMENT_LOCK.json'),
            'QSR_LOCK_DIFFERS_FROM_BASE_COMMIT')
    p = QSR_PRIVATE / 'DATA_MANIFEST.json'
    require(sha(p) == lock['data_manifest_sha256'], 'QSR_DATA_MANIFEST_CHANGED')
    return read(p)


def load_role(split, role, *, include_test_targets=True):
    require(split in ALL_SPLITS and role in ('train', 'val', 'test'), 'FIXED_SOURCE_ROLE_REQUIRED')
    entry = data_manifest()['splits'][split]
    pack = load_npz(resolve_ref(entry['roles']['test_prefix' if role == 'test' else role]))
    if role == 'test' and include_test_targets:
        require(PREANALYSIS_LOCK.exists(), 'PREANALYSIS_RULES_REQUIRED_BEFORE_OLD_TEST_REVIEW')
        old = load_npz(resolve_ref(entry['test_target_archive']),
                       ('ids', 'sources', 'split_groups', 'anchor', 'target_encoded', 'target_mask'))
        for key in ('ids', 'sources', 'split_groups', 'anchor'):
            require(np.array_equal(pack[key], old[key]), 'PREFIX_TARGET_IDENTITY_CHANGED_' + key)
        pack.update({k: old[k] for k in ('target_encoded', 'target_mask')})
    pack['query_cycles'], pack['query_indices'] = query_cycles(), query_indices()
    if 'target_mask' in pack:
        require(pack['target_mask'].dtype == np.bool_ and not pack['target_mask'][:, :100].any(), 'V1_1_MASK_REQUIRED')
    return pack


def native_manifest():
    old_lock = read(BRIDGE_REPORT / 'EXECUTION_LOCK.json')
    require(sha(BRIDGE_REPORT / 'EXECUTION_LOCK.json') == sha(ROOT / 'report/causal_delta_bridge_20261028/EXECUTION_LOCK.json'),
            'BRIDGE_LOCK_DIFFERS_FROM_BASE')
    p = BRIDGE_PRIVATE / 'P0_DATA_MANIFEST.json'
    require(sha(p) == old_lock['P0_data_manifest_sha256'], 'NATIVE_PREFIX_MANIFEST_CHANGED')
    return read(p)


def load_native(cell_id):
    entry = native_manifest()['cells'][str(cell_id)]
    receipt = read(authenticated(BRIDGE_PRIVATE, entry['receipt']))
    arrays = load_npz(authenticated(BRIDGE_PRIVATE, entry['prefix']))
    return {'arrays': arrays, 'metadata': receipt['prefix'], 'receipt': receipt,
            'source': entry['domain']}


def item(path, root=PRIVATE):
    return {'path': Path(path).relative_to(root).as_posix(), 'sha256': sha(path)}
