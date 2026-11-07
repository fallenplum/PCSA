"""Isolated outputs for the fixed-cohort physical-cycle reconstruction."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STAGE = 'physical_cycle100_pm16_sr111_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SIGNAL = ROOT.parent / '_signal_only_4lodo_epo_worktree'
PREVIOUS = ROOT.parent / '_self_reference_selection_worktree'
AUDIT = ROOT.parent / '_prefix_cycle_coordinate_audit_worktree'
BASE = '5c35c9ff2360f3d76704b36dd399c496e52dde66'
ORIGINAL_SIGNAL_MANIFEST_SHA256 = '0df7371ca38551815bf75c479bf48253d251f196410501853696f7ff052d90ae'
BRANCH = 'codex/physical-cycle100-pm16-sr111-v1'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
SEEDS = (3407, 2024)
ARMS = ('PM16', 'SR-111')
CUTOFFS = (40, 60, 80, 100)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   sort_keys=True, allow_nan=False) + '\n',
                         encoding='utf-8', newline='\n')
    temporary.replace(path)


def names_sha(names):
    text = '\n'.join(sorted(str(name) for name in names)) + '\n'
    return hashlib.sha256(text.encode('utf-8')).hexdigest()
