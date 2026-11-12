"""Fixed scope and reusable identities for the optimizer-routing experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
FOLDS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
SEEDS = (2024, 3407)
HOLDOUT = ('MICH', 'HUST', 'SNL', 'Stanford_2')
ROUNDS = 200
LOCAL_STEPS = 20
BATCH = 32
MICROBATCH = 8
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
ARMS = ('CENT_SGD', 'CENT_ADAM0', 'FEDAVG', 'FEDADAM')
MAIN_CELLS = tuple((arm, 'SR-111') for arm in ARMS) + (('CENT_SGD', 'SR-000'), ('FEDAVG', 'SR-000'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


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


def stable_seed(seed, *parts):
    payload = '|'.join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little') % (2**31)


def inputs(pack, index, device):
    return {key: torch.as_tensor(np.ascontiguousarray(pack[key][index]), device=device,
                                dtype=torch.bool if key == 'point_mask' else torch.float32)
            for key in ('raw', 'reference', 'point_mask')}


def clients(pack):
    domains = pack['domains'].astype(str)
    return {name: np.flatnonzero(domains == name) for name in sorted(set(domains))}


def build(architecture, seed, device):
    from scripts.viq10lodo_factorial_extension import model as routing
    from scripts.viq10lodo.common import initializer
    from scripts.signal_only_4lodo_epo.model import parameter_hash
    assert architecture in ('SR-000', 'SR-111') and seed in SEEDS
    model, identity = routing.original.build('PM16', seed, require_canonical=False)
    path, receipt = initializer(seed)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['untrained'] is True and saved['arm'] == 'PM16' and saved['seed'] == seed
    model.load_state_dict(saved['model'], strict=True)
    assert parameter_hash(model) == receipt['initial_state_sha256']
    model.__class__ = routing.SelfReferenceFlow
    model._forward_pre_hooks.clear()
    model._forward_pre_hooks_with_kwargs.clear()
    model.sr_arm, model.capture_selection = architecture, False
    identity.update(arm=architecture, builder_arm=architecture, loss_arm=architecture,
                    initial_state_sha256=parameter_hash(model),
                    original_PM16_initial_state_sha256=receipt['initial_state_sha256'],
                    original_PM16_archive_sha256=receipt['sha256'],
                    initializer_registry='original_two_seed_base_archives',
                    shared_embedding_and_local_norm=True,
                    routing_location='local_Mamba_pre_depthwise_projection_slices',
                    no_observed_SOH_or_metadata_input=True)
    assert sum(parameter.numel() for parameter in model.parameters()) == 100525
    return model.to(device), identity


def math_flags():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def verify_lock():
    path = REPORT / 'EXPERIMENT_LOCK.json'
    lock = read(path)
    for name, digest in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / name) == digest, name
    assert lock['target_used_for_design'] is False
    return sha(path)


def unit_name(row):
    return (f"{row['phase']}__{row['fold']}__seed{row['seed']}__{row['architecture']}__"
            f"{row['arm']}__lr{row['lr']:g}__slr{row.get('server_lr', 0.):g}__mu{row.get('mu', 0.):g}")


def fit_path(row):
    return PUBLIC / ('fits' if row['phase'] == 'formal' else 'proxies') / (unit_name(row) + '.json')


def verify_source_seal():
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL36_FORMAL_AND_REQUIRED_SOURCE_ANALYSES_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert len(seal['formal_receipts']) == 36 and seal['target_used_for_selection'] is False
    for name, digest in seal['formal_receipts'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    for name, digest in seal['source_analysis_files'].items():
        assert sha(PUBLIC / name) == digest
    return seal
