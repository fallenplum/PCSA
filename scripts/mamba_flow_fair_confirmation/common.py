"""Explicit identities and deterministic artifact helpers for this study."""
from pathlib import Path
import csv
from scripts.signal_only_4lodo_epo.common import (require, sha, canonical_sha,
    read, write, load_npz, save_npz, queries, now)

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'mamba_flow_fair_confirmation_v1'
BASE = '73526e1a2e61368f148e63697e28257a56600e19'
BRANCH = 'codex/mamba-flow-fair-confirmation-v1'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs/MAMBA_FLOW_FAIR_CONFIRMATION_V1.json'
LOCK = REPORT / 'FAIR_COMPARISON_LOCK.json'
ATTR_ROOT = ROOT.parent / '_viq4lodo_baselines_attribution_worktree'
ATTR_PRIVATE = ATTR_ROOT / '.cache/viq4lodo_baselines_attribution_v1'
ATTR_PUBLIC = ATTR_ROOT / 'results/viq4lodo_baselines_attribution_v1'
ATTR_REPORT = ATTR_ROOT / 'report/viq4lodo_baselines_attribution_v1'
EPO_ROOT = ROOT.parent / '_signal_only_4lodo_epo_worktree'
EPO_PRIVATE = EPO_ROOT / '.cache/signal_only_4lodo_epo_v1'
EPO_PUBLIC = EPO_ROOT / 'results/signal_only_4lodo_epo_v1'
EPO_REPORT = EPO_ROOT / 'report/signal_only_4lodo_epo_v1'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
ARMS = ('B0-FAIR', 'CPTransformer-VIQ-FAIR', 'BatteryMFormer-VIQ-FAIR')
COUNTS = {'HUST': (480, 52, 44), 'RWTH': (477, 51, 48),
    'ISU_ILCC': (392, 42, 142), 'MATR': (427, 46, 103)}


def units():
    return [{'name': f'{fold}_{arm}_seed42', 'fold': fold, 'arm': arm, 'seed': 42}
        for fold in FOLDS for arm in ARMS]


def csv_write(path, rows):
    rows = list(rows)
    require(bool(rows), 'NONEMPTY_CSV_REQUIRED')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
