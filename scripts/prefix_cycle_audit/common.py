"""Paths and atomic, private-by-default audit storage."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'prefix_cycle_coordinate_audit_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
SOURCE = ROOT.parent / '_self_reference_selection_worktree'
SIGNAL = ROOT.parent / '_signal_only_4lodo_epo_worktree'
C_ROOT = ROOT.parent / '_hcld_observation_dynamics_worktree'
BATTERYLIFE = ROOT.parent.parent / 'BatteryLife'
BASE = '87858b1e88f1f7a9c8bcec5882594176253f6fcf'
BRANCH = 'codex/prefix-cycle-coordinate-audit-v1'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
CUTOFFS = (20, 40, 60, 80, 100)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def save_npz(path, **arrays):
    import numpy as np
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name+'.tmp').open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    path.with_name(path.name+'.tmp').replace(path)
