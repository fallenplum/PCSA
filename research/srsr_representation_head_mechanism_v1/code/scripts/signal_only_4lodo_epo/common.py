"""Run identities, immutable artifacts and publication boundaries."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'signal_only_4lodo_epo_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
BASE = '6bf3ba4af31bea710eb42068e5286a00665486a3'
BRANCH = 'codex/signal-only-4lodo-epo-mamba-v1'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
ARMS = ('B0', 'B1', 'B2', 'B3', 'B4')
ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1., 10., 100., 1000., 10000.)
CONFIG = ROOT / 'configs' / 'SIGNAL_ONLY_4LODO_EPO_V1.json'
LOCK = REPORT / 'EXPERIMENT_LOCK.json'

def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()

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
    os.replace(tmp, p)

def save_npz(path, **arrays):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, p)

def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}

def queries():
    return np.rint(np.linspace(101., 5000., 128)).astype(np.int64)

def units(confirmation=False):
    seeds, arms = ((2024, 3407), ('B3', 'B1', 'B4')) if confirmation else ((42,), ARMS)
    return [{'name': f'{fold}_{arm}_seed{seed}', 'fold': fold, 'arm': arm, 'seed': seed}
        for seed in seeds for fold in FOLDS for arm in arms]

def now():
    return time.time()
