"""Fixed cohort access and identities for the bounded F0 screening study."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'srsr_federated_domain_generalization_f0_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
FOLDS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
ARMS = ('CENTRAL', 'LOCAL', 'FEDAVG', 'FEDPROX', 'SCAFFOLD')
SEED = 2024
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
ROUNDS = 22
LOCAL_STEPS = 20
BATCH = 32
MICROBATCH = 8


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def stable_seed(*parts):
    payload = '|'.join(map(str, (SEED, *parts))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little') % (2**31)


def load_role(fold, role):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
        assert seal['status'] == 'ALL15_FORMAL_SOURCE_SELECTIONS_SEALED'
        assert seal['target_used_for_selection'] is False
        for name, digest in seal['receipts'].items():
            assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    folder = ROOT / '.cache/viq_only_10lodo_v1/data/folds' / fold
    receipt = read(folder / (role + '.json'))
    path = folder / (role + '.npz')
    assert sha(path) == receipt['archive']['sha256']
    names = ('raw', 'reference', 'point_mask', 'ids', 'domains', 'target_encoded',
             'loss_mask', 'score_mask', 'anchor_label_encoded', 'anchor_capacity_state')
    with np.load(path, allow_pickle=False) as archive:
        pack = {key: archive[key] for key in names}
        if role == 'train':
            pack['capacity_state'] = archive['capacity_state']
    assert len(pack['ids']) == len(set(pack['ids'].astype(str)))
    assert ((pack['domains'].astype(str) == fold).all() if role == 'test'
            else (pack['domains'].astype(str) != fold).all())
    assert np.isfinite(pack['raw']).all() and np.isfinite(pack['reference']).all()
    pack['archive_sha256'] = receipt['archive']['sha256']
    return pack


def clients(pack):
    domains = pack['domains'].astype(str)
    return {name: np.flatnonzero(domains == name) for name in sorted(set(domains))}


def inputs(pack, index, device):
    return {key: torch.as_tensor(np.ascontiguousarray(pack[key][index]), device=device,
                                dtype=torch.bool if key == 'point_mask' else torch.float32)
            for key in ('raw', 'reference', 'point_mask')}


def build(device):
    from scripts.viq10lodo_factorial_extension.model import build as original
    model, metadata = original('SR-111', SEED, require_canonical=True)
    assert sum(p.numel() for p in model.parameters()) == 100525
    return model.to(device), metadata


def math_flags():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    for name, digest in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / name) == digest, name
    assert lock['target_used_for_design'] is False
    return sha(REPORT / 'EXPERIMENT_LOCK.json')
