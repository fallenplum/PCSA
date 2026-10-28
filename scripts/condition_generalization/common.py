"""Local artifact identities for the preregistered condition generalization study."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.causal_delta_bridge.common import public_guard, array_sha, canonical_sha

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'condition_generalization_20261028'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs/CONDITION_GENERALIZATION_20261028.json'
LOCK = REPORT / 'EXECUTION_LOCK.json'
OLD_ROOT = ROOT.parent / '_causal_delta_bridge_20261028_worktree'
OLD_PRIVATE = OLD_ROOT / '.cache/causal_delta_bridge_20261028'
AUDIT_ROOT = ROOT.parent / '_target_validity_worktree'
AUDIT_PRIVATE = AUDIT_ROOT / '.cache/target_observation_validity_20261028'
BASE = '2d77f539c22071e9aee275e20057f1c660204ec3'
BRANCH = 'codex/condition-generalization-20261028'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
SEEDS = (42, 3407)

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not exclusive or not path.exists(), 'EXCLUSIVE_ARTIFACT_EXISTS')
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
    tmp.replace(path)

def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)

def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as z:
        require(keys is None or set(keys) <= set(z.files), 'MISSING_NPZ_FIELDS')
        return {k: z[k].copy() for k in (z.files if keys is None else keys)}

def query_cycles():
    return np.rint(np.linspace(101., 5000., 128, dtype=np.float64)).astype(np.int64)

def query_indices():
    return query_cycles() - 1

def authenticated(root, item):
    root = Path(root).resolve()
    path = (root / item['path']).resolve()
    require(path.is_relative_to(root) and sha(path) == item['sha256'], 'ARTIFACT_HASH_OR_ROOT_CHANGED')
    return path
