"""Read-only adapters over frozen PCSA model and data artifacts."""
import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np
import torch

FOLDS = ('CALCE', 'HUST', 'ISU_ILCC', 'MATR', 'MICH', 'RWTH', 'SNL', 'Stanford_2', 'Tongji', 'UL_PUR')
SEEDS = (31415, 2024, 1234)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flow_checkpoint(root, arm, fold, seed):
    name = f'{arm.replace("-", "_")}__outer_{fold}__seed_{seed}'
    stage = 'viq_only_10lodo_v1' if seed in (2024, 3407) else 'viq_only_10lodo_flow_seed_extension_v1'
    receipt = root / 'results' / stage / 'fits' / (name + '.json')
    checkpoint = root / '.cache' / stage / 'fits' / name / 'selected.pt'
    if checkpoint.exists() and receipt.exists():
        expected = read(receipt)['selected_checkpoint_sha256']
    else:
        bindings = read(root / '.cache/viq_only_10lodo_v1/REUSE_BINDINGS.json')
        binding = bindings.get(name)
        if binding is None:
            raise FileNotFoundError(name)
        checkpoint = root / binding['selected_path']
        receipt = root / binding['fit_receipt_path']
        expected = binding['selected_checkpoint_sha256']
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    assert sha(checkpoint) == expected
    return checkpoint, receipt, expected


def flow_model(root, arm, fold, seed):
    from scripts.common_flow_state_encoder_factorial.model import build
    from scripts.self_reference_selection.model import SelfReferenceFlow
    checkpoint, receipt, digest = flow_checkpoint(root, arm, fold, seed)
    network, _ = build('PM16', seed, require_canonical=False)
    network.__class__ = SelfReferenceFlow
    network._forward_pre_hooks.clear()
    network._forward_pre_hooks_with_kwargs.clear()
    network.sr_arm = 'SR-111' if arm == 'SR-111' else 'PM16'
    network.arm = arm
    network.capture_selection = False
    network.native_output = False
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    network.load_state_dict(saved['model'], strict=True)
    assert sum(p.numel() for p in network.parameters()) == 100525
    return network.eval(), dict(model=arm, fold=fold, seed=seed,
        checkpoint_sha256=digest, fit_receipt_sha256=sha(receipt),
        checkpoint_path=str(checkpoint), source_selection_status='FROZEN_ORIGINAL')


def source_pack(root, fold):
    from scripts.viq10lodo import common as base
    return base.load_data(fold, 'val', include_reference=True)


def scalers(root, fold):
    folder = root / '.cache/viq_only_10lodo_v1/data/folds' / fold
    return read(folder / 'scaler.json'), read(folder / 'reference_scaler.json')


def physical_cells(root, names):
    folder = root / '.cache/viq_only_10lodo_v1/data/physical_cells'
    arrays, masks = [], []
    for name in names:
        key = hashlib.sha256(str(name).encode()).hexdigest()
        with np.load(folder / (key + '.npz'), allow_pickle=False) as archive:
            arrays.append(archive['physical_viq'])
            masks.append(archive['point_mask'])
    return np.stack(arrays), np.stack(masks)


def subset_indices(ids, count=32):
    return np.asarray(sorted(range(len(ids)), key=lambda i:
        hashlib.sha256(('srsr_evidence_v1/' + str(ids[i])).encode()).hexdigest())[:count])


def arguments(raw, mask, reference, model, device):
    result = dict(raw=torch.as_tensor(np.ascontiguousarray(raw), dtype=torch.float32, device=device),
                  point_mask=torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.bool, device=device))
    if getattr(model, 'sr_arm', None) in ('SR-111', 'NORM', 'FUSE'):
        result['reference'] = torch.as_tensor(np.ascontiguousarray(reference), dtype=torch.float32, device=device)
    return result


def benchmark_model(root, label, fold='HUST', seed=31415):
    """Construct registered architecture and load selected weights when present."""
    if label in ('SR-111', 'Vanilla-Mamba2-Flow'):
        return flow_model(root, label, fold, seed)
    if label in ('NORM', 'FUSE'):
        module = importlib.import_module('scripts.viq10lodo_norm_fuse.model')
        network, meta = module.build(label, seed)
        folder = Path(os.environ.get('PCSA_NORM_FUSE_PRIVATE_ROOT', str(root / '.cache/viq_only_10lodo_norm_fuse_v1')))
        name = f'{label}__outer_{fold}__seed_{seed}'
        receipt = root / 'results/viq_only_10lodo_norm_fuse_v1/fits' / (name + '.json')
        checkpoint = folder / 'fits' / name / 'selected.pt'
    elif label in ('BatteryMFormer-VIQ', 'IC2ML-VIQ'):
        module = importlib.import_module('scripts.viq10lodo_top3_native.model')
        unit = next(u for u in module.c.units() if (u['arm'], u['fold'], u['seed']) == (label, fold, seed))
        network, meta = module._native_constructor(unit, module.c.configurations()[label])
        checkpoint = module.c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
        receipt = module.c.PUBLIC / 'fits' / (unit['name'] + '.json')
    elif label in ('PatchTST-VIQ', 'iTransformer-VIQ', 'CPMLP-VIQ', 'TimeMixerPP-VIQ'):
        module = importlib.import_module('scripts.viq10lodo_extension.model')
        unit = next(u for u in module.c.units() if (u['arm'], u['fold'], u['seed']) == (label, fold, 2024))
        network, meta = module._native_constructor(unit, module.c.configurations()[label])
        checkpoint = module.c.PRIVATE / 'fits' / unit['name'] / 'selected.pt'
        receipt = module.c.PUBLIC / 'fits' / (unit['name'] + '.json')
    elif label == 'CPTransformer-VIQ':
        from scripts.viq10lodo.cp_transformer import build
        network = build()
        meta = dict(model=label)
        name = f'CPTransformer_VIQ__outer_{fold}__seed_2024'
        checkpoint = root / '.cache/viq_only_10lodo_v1/fits' / name / 'selected.pt'
        receipt = root / 'results/viq_only_10lodo_v1/fits' / (name + '.json')
    elif label in ('MambaSL-VIQ', 'Mamba3-Flow'):
        module = importlib.import_module('scripts.viq10lodo_official_mamba.model')
        if label == 'MambaSL-VIQ':
            network = module.MambaSLTrajectory()
        else:
            network, _ = module.build(label, seed)
        meta = dict(model=label)
        name = f'{label}__{fold}__seed{seed}'
        checkpoint = module.c.PRIVATE / 'fits' / name / 'selected.pt'
        receipt = module.c.PUBLIC / 'fits' / (name + '.json')
    else:
        raise ValueError(label)
    meta = dict(meta, model=label)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        digest = sha(checkpoint)
        if receipt.exists():
            assert digest == read(receipt)['selected_checkpoint_sha256']
        network.load_state_dict(saved['model'], strict=True)
        meta.update(checkpoint_sha256=digest, weights_status='SELECTED_LOADED',
                    source_selection_status='FROZEN_EXISTING')
    else:
        meta.update(checkpoint_sha256=None, weights_status='ARCHITECTURE_ONLY_CHECKPOINT_UNAVAILABLE',
                    source_selection_status='COST_ONLY_NO_ACCURACY_COMPARISON')
    return network.eval(), meta
