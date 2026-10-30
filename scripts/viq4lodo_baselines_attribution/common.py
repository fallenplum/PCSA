"""Explicit current-study identities; prior private artifacts stay in place."""
from pathlib import Path
import csv
from scripts.signal_only_4lodo_epo.common import (require, sha, canonical_sha,
    read, write, load_npz, save_npz, queries, now)

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq4lodo_baselines_attribution_v1'
BASE = '27d8ad057d5b92a10103f96ea3d6f48a2609e4ee'
BRANCH = 'codex/viq4lodo-baselines-attribution-v1'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs/VIQ4LODO_BASELINES_ATTRIBUTION_V1.json'
LOCK = REPORT / 'EXPERIMENT_LOCK.json'
PRIOR_ROOT = ROOT.parent / '_signal_only_4lodo_epo_worktree'
PRIOR_PRIVATE = PRIOR_ROOT / '.cache/signal_only_4lodo_epo_v1'
PRIOR_PUBLIC = PRIOR_ROOT / 'results/signal_only_4lodo_epo_v1'
PRIOR_REPORT = PRIOR_ROOT / 'report/signal_only_4lodo_epo_v1'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
ARMS = ('CPTransformer-VIQ', 'BatteryMFormer-VIQ')
OLD_ARMS = ('B0', 'B1', 'B3', 'B4', 'RAW_SUMMARY', 'PATH_SUMMARY')
COUNTS = {'HUST': (480, 52, 44), 'RWTH': (477, 51, 48),
    'ISU_ILCC': (392, 42, 142), 'MATR': (427, 46, 103)}

def units():
    return [{'name': f'{fold}_{arm}_seed42', 'fold': fold, 'arm': arm, 'seed': 42}
        for fold in FOLDS for arm in ARMS]

def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    require(bool(rows), 'NONEMPTY_CSV_REQUIRED')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
