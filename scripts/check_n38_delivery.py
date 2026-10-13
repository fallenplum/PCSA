"""Post-training artifact checks; never refit models or touch raw data."""
from n38_common import *
import csv, subprocess


def main():
    lock = json.loads(LOCK.read_text())
    checks = []
    for p, h in lock['source_code_sha256'].items():
        assert sha(ROOT / p) == h, p
        checks.append('frozen_source:' + p)
    revpath = ROOT / 'configs/N38_REVISION_LOCK.json'
    if revpath.exists():
        rev = json.loads(revpath.read_text())
        assert rev['original_lock_sha256'] == sha(LOCK)
        for p, h in rev['new_source_code_sha256'].items():
            assert sha(ROOT / p) == h, p
            checks.append('frozen_revision_source:' + p)
        assert all(v['exact_A0_initial_predictions'] for v in rev['capacity'].values())
        assert abs(rev['capacity']['A2R']['encoder_params'] - rev['capacity']['A3R']['encoder_params']) / rev['capacity']['A2R']['encoder_params'] < .005
        checks.append('revision_zero_start_and_capacity_contract')
    history_by_task = {}
    original_counts = 0
    all_manifests = sorted(OUT.glob('*/*/*/seed*/manifest.json'))
    for path in all_manifests:
        m = json.loads(path.read_text())
        assert m['status'] == 'COMPLETE', path
        assert m['lock_sha256'] == sha(LOCK)
        assert m['inner_assessment_count'] == 1
        assert m['training_contract'] == lock['training']
        audit = m['split_audit']
        assert not audit['outer_target_accessed'] and audit['test_rows_after_pruning'] == 0
        assert audit['outer_domain_rows_after_pruning'] == 0
        for name, h in m['artifact_sha256'].items():
            assert sha(path.parent / name) == h, (path, name)
        checkpoint = ROOT / m['checkpoint_path']
        assert sha(checkpoint) == m['checkpoint_sha256']
        save = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert thash(save['state_dict']) == m['selected_state_hash']
        rows = list(csv.DictReader((path.parent / 'metrics_by_battery.csv').open(encoding='utf-8-sig')))
        assert len(rows) == m['summary_row']['inner_battery_count']
        assert set(r['dataset'] for r in rows) == {m['task']['inner_holdout']}
        metric = float(np.mean([float(r['mape_percent']) for r in rows]))
        assert abs(metric - m['summary_row']['inner_holdout_mape_percent']) < 1e-10
        history = list(csv.DictReader((path.parent / 'training_history.csv').open(encoding='utf-8-sig')))
        selected = min(history, key=lambda r: float(r['source_val_mape_percent']))
        assert int(selected['epoch']) == m['summary_row']['best_epoch']
        assert len(history) <= 40 and len(history) == m['summary_row']['epochs_ran']
        order = list(csv.DictReader((path.parent / 'training_order_hashes.csv').open(encoding='utf-8-sig')))
        key = (taskname(m['task']), m['seed'])
        if key in history_by_task:
            prior_order, prior_common = history_by_task[key]
            for a, b in zip(prior_order, order):
                assert a['source_order_sha256'] == b['source_order_sha256']
            assert prior_common == m['shared_history_head_hash']
        else:
            history_by_task[key] = order, m['shared_history_head_hash']
        assert m['summary_row']['active_params'] == m['summary_row']['nonzero_gradient_params']
        if m['cell'] == 'A0' and m['seed'] == 2024 and m['task'] in TASKS:
            oldpath = ROOT / 'results/n36/P2/A0' / taskname(m['task']) / 'seed2024/manifest.json'
            old = json.loads(oldpath.read_text())
            assert old['selected_state_hash'] == m['selected_state_hash']
            assert old['full_initial_hash'] == m['full_initial_hash']
            original_counts += 1
        if m['cell'] in ('A2R', 'A3R'):
            assert m['source_code_sha256'] == {**lock['source_code_sha256'], **rev['new_source_code_sha256']}
        checks.append('complete_fair_run:' + str(path.relative_to(ROOT)))
    assert original_counts == 4
    changed = subprocess.check_output(['git', 'diff', '--name-only', lock['parent_pcsa_head']],
                                     cwd=ROOT, text=True).splitlines()
    assert not any(p.startswith(('results/n37/', 'results/n36/', 'results/n35/', 'data/')) for p in changed)
    allowed_old = {'.gitattributes', '.gitignore'}
    assert all(p in allowed_old or 'n38' in p.lower() for p in changed), changed
    checks.append('previous_experiments_unchanged')
    assert abs(lock['capacity']['A2']['encoder_params'] - lock['capacity']['A3']['encoder_params']) / lock['capacity']['A2']['encoder_params'] < .005
    checks.append('A2_A3_active_encoder_capacity_matched')
    jwrite(OUT / 'DELIVERY_CHECK.json', {'status': 'PASS', 'checks': checks,
        'completed_actual_fits': len(all_manifests), 'A0_exact_selected_states_reproduced': original_counts,
        'outer_test_evaluated': False, 'old_results_modified': False,
        'training_order_shared_per_task_seed': True, 'no_additional_fits_for_delivery_checks': True})
    print(json.dumps({'status': 'PASS', 'completed_actual_fits': len(all_manifests),
                      'A0_exact_selected_states_reproduced': original_counts}))


if __name__ == '__main__':
    main()
