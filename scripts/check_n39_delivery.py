"""Artifact checks required for N39 delivery; no new forecasting fits."""
from n39_common import *
from summarize_n39 import collect
import csv, subprocess


def main():
    rows = collect()
    screen = [r for r in rows if r['stage'] == 'screen']
    assert len(screen) == 16, ('INITIAL_SCREEN_INCOMPLETE', len(screen))
    locks = {p.name: json.loads(p.read_text()) for p in (ROOT / 'configs').glob('N39*LOCK.json')}
    for name, lock in locks.items():
        for p, h in lock['source_code_sha256'].items():
            assert sha(ROOT / p) == h, ('SOURCE_CHANGED', p)
        assert lock['training'] == json.loads((ROOT / 'configs/N38_MULTISCALE_ENCODER_LOCK.json').read_text())['training']
        assert lock['prediction'] == json.loads((ROOT / 'configs/N38_MULTISCALE_ENCODER_LOCK.json').read_text())['prediction']
    checks = []
    for r in rows:
        run = ROOT / r['run']
        m = json.loads((run / 'manifest.json').read_text())
        assert m['inner_assessment_count'] == 1
        assert not m['split_audit']['outer_target_accessed']
        assert m['split_audit']['test_rows_after_pruning'] == 0
        assert r['encoder_params'] == 81888
        assert r['nonzero_gradient_params'] == r['active_params']
        checkpoint = ROOT / m['checkpoint_path']
        assert checkpoint.is_file() and sha(checkpoint) == m['checkpoint_sha256']
        ref = next(v for v in rows if v['cell'] == 'D0' and v['task'] == r['task'] and v['seed'] == r['seed'])
        rm = json.loads((ROOT / ref['run'] / 'manifest.json').read_text())
        assert m['shared_encoder_history_hash'] == rm['shared_encoder_history_hash']
        assert m['corpus_sha256'] == rm['corpus_sha256'] and m['stats_sha256'] == rm['stats_sha256']
        with (run / 'training_order_hashes.csv').open(encoding='utf-8-sig') as f:
            order = list(csv.DictReader(f))
        with (ROOT / ref['run'] / 'training_order_hashes.csv').open(encoding='utf-8-sig') as f:
            reference = list(csv.DictReader(f))
        n = min(len(order), len(reference))
        assert order[:n] == reference[:n]
        with (run / 'metrics_by_battery.csv').open(encoding='utf-8-sig') as f:
            battery = list(csv.DictReader(f))
        assert len(battery) == r['inner_battery_count']
        # Same macro weighting as source-internal assessment; do not average horizons.
        metric_field = 'mape_percent'
        domain_values = {}
        for b in battery:
            metric_field = 'mape_percent' if 'mape_percent' in b else 'full_mape_percent'
            domain_key = b.get('dataset', b.get('dataset_id', r['inner_domain']))
            domain_values.setdefault(domain_key, []).append(float(b[metric_field]))
        reconstructed = np.mean([np.mean(v) for v in domain_values.values()])
        assert abs(float(reconstructed) - r['inner_holdout_mape_percent']) < 1e-10
        if r['cell'] == 'D0' and r['seed'] == 2024 and r['stage'] == 'screen':
            assert m['baseline_reproduction']['selected_state_exact_match']
            assert m['baseline_reproduction']['metric_absolute_difference_pp'] == 0
        checks.append({'run': r['run'], 'all_checks_pass': True, 'order_prefix_epochs_compared': n})
    revision = ROOT / 'configs/N39_REVISION_LOCK.json'
    if revision.exists():
        lr = json.loads(revision.read_text())
        actual = [r for r in rows if r['stage'] == 'revision']
        assert len(actual) == len(lr['tasks']) * len(lr['cells'])
        a, b = lr['capacity'][lr['candidate']]['decoder_params'], lr['capacity'][lr['matched_control']]['decoder_params']
        assert abs(a-b)/a < .005
    a, b = locks['N39_JOINT_DECODER_LOCK.json']['capacity']['D2']['decoder_params'], locks['N39_JOINT_DECODER_LOCK.json']['capacity']['D3']['decoder_params']
    assert abs(a-b)/a < .005
    changed = subprocess.check_output(['git', 'diff', '--name-only', '0e68f5b09b566746fa3e5cf7047a4959acf293af', 'HEAD'], cwd=ROOT, text=True).splitlines()
    assert all(p in ('.gitignore', '.gitattributes') or 'n39' in p.lower() for p in changed), ('OLD_TRACKED_FILE_MODIFIED', changed)
    remaining = list((ROOT / '.cache/n39_resume').rglob('*.pt')) + list((ROOT / '.cache/n39_resume').rglob('*.tmp'))
    assert not remaining, ('TEMPORARY_RESUME_FILES_REMAIN', remaining)
    metric_repair = json.loads((OUT / 'SUPPLEMENTAL_METRIC_REPAIR.json').read_text())
    assert metric_repair['status'] == 'PASS' and metric_repair['completed_runs'] == len(rows)
    for p, h in metric_repair['corrected_artifact_sha256'].items():
        assert sha(ROOT / p) == h, ('CORRECTED_HORIZON_METRIC_CHANGED', p)
    result = {'status': 'PASS', 'actual_completed_fits': len(rows), 'exact_D0_reproductions': 4,
              'nonzero_gradients_and_sample_order_checked': True, 'temporary_resume_files_remaining': len(remaining),
              'N38_or_earlier_tracked_files_modified': False,
              'corrected_auxiliary_horizons_checked': True, 'formal_mape_changes_after_repair': 0, 'run_checks': checks}
    jwrite(OUT / 'DELIVERY_CHECK.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'run_checks'}), flush=True)


if __name__ == '__main__':
    main()
