"""M2 evidence contracts; immutable M0 data/metrics and M1 backbone."""
import csv
from pathlib import Path
from m1_common import (FOLDS, SourceDataset, batch_device, load_fold, metric_rows, module_hash,
    read_json, set_seed, sha, summarize, write_csv, write_json, code_hashes as m1_hashes)
from m0_common import ids_hash
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/m2_trend_horizon_transfer'
LOCK = ROOT/'configs/M2_TREND_HORIZON_TRANSFER_LOCK.json'
ORIGINAL = ROOT.parent/'_m1_selective_state_audit_worktree'
SOURCES = ('src/models/m2_trend_horizon/model.py', 'src/models/m2_trend_horizon/__init__.py',
    'scripts/m2_common.py', 'scripts/run_m2_trend_horizon.py', 'scripts/audit_m2_trend_horizon.py',
    'tests/test_m2_trend_horizon.py', 'scripts/run_n13_trend_conditioned_correction.py',
    'configs/N13_TREND_CONDITIONED_CORRECTION_LOCK.json')
PROTOCOL_KEYS = ('lr', 'weight_decay', 'batch_size', 'max_epochs', 'patience', 'gradient_clip', 'precision')
def code_hashes(): return {**m1_hashes(), **{p:sha(ROOT/p) for p in SOURCES}}
def run_path(stage, variant, fold, seed): return OUT/stage/variant/fold/f'seed{seed}'
def cell_path(variant, fold, seed):
    return run_path('BASELINES' if variant in ('B0', 'R2_DIRECT_CONTEXT') else ('M20' if seed == 2024 else 'M21'), variant, fold, seed)
def csv_rows(path):
    with path.open(encoding='utf-8') as f: return list(csv.DictReader(f))
def verify(run, weights=True):
    marker = read_json(run/'COMPLETE.json'); m = read_json(run/'run_manifest.json')
    assert marker['status'] == m['status'] and marker['status'] in ('COMPLETE', 'REUSED_BASELINE')
    assert not m['outer_test_accessed'] and m['scope'] == 'development_source_validation'
    assert m['source_sha256'] == code_hashes() and m['lock_sha256'] == sha(LOCK)
    for name, h in marker['artifacts'].items(): assert sha(run/name) == h, name
    if weights:
        p = Path(m['original_run'])/'selected_model.pt' if m['status'] == 'REUSED_BASELINE' else run/'selected_model.pt'
        assert sha(p) == marker['selected_checkpoint_sha256']
    assert m['lineage'] == read_json(ROOT/'audit/M2_PREFLIGHT.json')['lineage'][m['fold']]
    rows = csv_rows(run/'validation_per_battery.csv')
    assert len({r['battery_id'] for r in rows}) == len(rows)
    assert ids_hash(r['battery_id'] for r in rows) == m['lineage']['split_id_hashes']['val']
    assert all(r['dataset'] != m['fold'] and r['scope'] == m['scope'] for r in rows)
    metrics = read_json(run/'validation_metrics.json')
    import statistics
    domains = {r['dataset'] for r in rows}
    score = statistics.fmean(statistics.fmean(float(r['mape_percent']) for r in rows if r['dataset'] == d) for d in domains)
    assert abs(score - metrics['dataset_macro_mape_percent']) < 1e-9
    return m, metrics
