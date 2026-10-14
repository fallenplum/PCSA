"""Integrity-check and summarize the N40 three-seed/six-domain matrix."""
import csv
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from n40_common import ROOT, sha, cwrite, jwrite, taskname


LOCK_PATH = ROOT / 'configs/N40_E3_CONFIRMATION_LOCK.json'
OUT = ROOT / 'results/n40_confirmation'
CELLS = ['SADT', 'N39_D1R', 'N39_D3R', 'N40_E3']
SEEDS = [42, 2024, 3407]


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def main():
    lock = json.loads(LOCK_PATH.read_text(encoding='utf-8-sig'))
    lock_hash = sha(LOCK_PATH)
    assert lock['protocol'] == 'N40_E3_SEED_AND_NEW_DOMAIN_CONFIRMATION_V1'
    for path, expected in lock['source_code_sha256'].items():
        assert sha(ROOT / path) == expected, ('SOURCE_HASH', path)
    for fold in lock['fold_arrays']:
        path = ROOT / 'cache/fold_corpora' / f"{fold['outer']}.npz"
        assert path.exists() and sha(path) == fold['sha256'], ('CORPUS_HASH', str(path))

    matrix = read_rows(OUT / 'PARTIAL_RESULTS.csv')
    expected_keys = {
        (i, cell, seed)
        for i in range(6) for cell in CELLS for seed in SEEDS
    }
    keys = {(int(r['task_index']), r['cell_label'], int(r['seed'])) for r in matrix}
    assert len(matrix) == 72 and keys == expected_keys
    reuse_index = {
        (item['task'], item['cell'], item['seed']): item
        for item in lock['reuse_manifest_index']
    }
    assert len(reuse_index) == 16
    training_orders = {}
    battery_rows = []
    result_rows = []
    artifact_count = checkpoint_count = actual_fits = reused_fits = 0
    time_rows = []
    for row in matrix:
        task_i = int(row['task_index'])
        seed = int(row['seed'])
        cell = row['cell_label']
        engine_cell = row['engine_cell']
        task = lock['tasks'][task_i]
        task_id = taskname(task)
        contract = lock['source_contracts'][task_id]
        is_reused = row['result_reused'].lower() == 'true'
        reuse_key = (task_id, engine_cell, seed)
        if is_reused:
            assert reuse_key in reuse_index
            item = reuse_index[reuse_key]
            manifest_path = ROOT / item['source_manifest']
            assert sha(manifest_path) == item['manifest_sha256']
            reused_fits += 1
        else:
            manifest_path = (OUT / 'confirmation' / cell / task_id /
                             f'seed{seed}/manifest.json')
            actual_fits += 1
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        assert manifest['status'] == 'COMPLETE'
        assert manifest['cell'] == (engine_cell if is_reused else cell)
        assert manifest['seed'] == seed
        assert manifest['split_audit'] == contract['split_audit']
        assert manifest['corpus_sha256'] == contract['corpus_sha256']
        assert manifest['stats_sha256'] == contract['stats_sha256']
        assert manifest['inner_assessment_count'] == 1
        assert not manifest['split_audit']['outer_target_accessed']
        assert manifest['split_audit']['test_rows_after_pruning'] == 0
        assert manifest['split_audit']['outer_domain_rows_after_pruning'] == 0
        summary = manifest['summary_row']
        value = float(row['inner_holdout_mape_percent'])
        assert abs(value - float(summary['inner_holdout_mape_percent'])) < 1e-12
        assert int(row['inner_battery_count']) == int(contract['split_audit']['counts']['inner'])
        assert math.isfinite(value)
        for name, digest in manifest['artifact_sha256'].items():
            assert sha(manifest_path.parent / name) == digest, ('ARTIFACT_SHA', str(manifest_path.parent / name))
            artifact_count += 1
        checkpoint = ROOT / manifest['checkpoint_path']
        assert checkpoint.exists() and sha(checkpoint) == manifest['checkpoint_sha256']
        checkpoint_count += 1

        if not is_reused:
            assert manifest['lock_sha256'] == lock_hash
            history = read_rows(manifest_path.parent / 'training_history.csv')
            assert len(history) == int(summary['epochs_ran'])
            best = min(history, key=lambda x: float(x['source_val_mape_percent']))
            assert int(best['epoch']) == int(summary['best_epoch'])
            assert abs(float(best['source_val_mape_percent']) - float(summary['source_val_mape_percent'])) < 1e-10
            order_rows = read_rows(manifest_path.parent / 'training_order_hashes.csv')
            for item in order_rows:
                order_key = (task_id, seed, int(item['epoch']))
                prior = training_orders.setdefault(order_key, item['source_order_sha256'])
                assert prior == item['source_order_sha256'], ('TRAIN_ORDER_MISMATCH', order_key)
            metrics_path = manifest_path.parent / 'metrics_by_battery.csv'
            time_rows.append({'cell': cell, 'task': task_id,
                              'inner_domain': task['inner_holdout'], 'seed': seed,
                              'fit_seconds': float(summary['wall_time_seconds']),
                              'epochs_ran': int(summary['epochs_ran']),
                              'total_params': int(summary['total_params']),
                              'active_params': int(summary['active_params']),
                              'peak_vram_mib': float(summary['peak_vram_bytes']) / (1024**2)})
        else:
            order_rows = read_rows(manifest_path.parent / 'training_order_hashes.csv')
            for item in order_rows:
                order_key = (task_id, seed, int(item['epoch']))
                prior = training_orders.setdefault(order_key, item['source_order_sha256'])
                assert prior == item['source_order_sha256'], ('TRAIN_ORDER_MISMATCH', order_key)
            metrics_path = manifest_path.parent / 'metrics_by_battery.csv'
            if engine_cell in ('E0', 'E1', 'E2'):
                assert manifest['baseline_reproduction']['selected_state_exact_match']
                assert manifest['baseline_reproduction']['metric_absolute_difference_pp'] == 0

        per_battery = read_rows(metrics_path)
        assert len(per_battery) == int(contract['split_audit']['counts']['inner'])
        mape_mean = statistics.mean(float(x['mape_percent']) for x in per_battery)
        assert abs(mape_mean - value) < 1e-8, ('BATTERY_MACRO_MISMATCH', task_id, cell, seed, mape_mean, value)
        if task['inner_holdout'] == 'CALCE':
            for item in per_battery:
                battery_rows.append({'cell': cell, 'seed': seed,
                                     'battery_id': item['battery_id'],
                                     'mape_percent': float(item['mape_percent']),
                                     'valid_future_points': int(item['valid_points']),
                                     'task': task_id})
        result_rows.append({
            'task_index': task_i, 'task': task_id,
            'outer_fold': task['outer_fold'], 'inner_domain': task['inner_holdout'],
            'inner_battery_count': len(per_battery), 'cell': cell,
            'seed': seed, 'mape_percent': value,
            'source_val_mape_percent': float(summary['source_val_mape_percent']),
            'best_epoch': int(summary['best_epoch']), 'epochs_ran': int(summary['epochs_ran']),
            'total_params': int(summary['total_params']),
            'active_params': int(summary['active_params']),
            'fit_seconds': float(summary['wall_time_seconds']),
            'selected_state_sha256': manifest['selected_state_hash'],
            'result_reused': is_reused,
            'manifest_path': str(manifest_path.relative_to(ROOT)).replace('\\', '/'),
            'manifest_sha256': sha(manifest_path),
        })

    assert actual_fits == 56 and reused_fits == 16
    assert len(training_orders) > 0
    cwrite(OUT / 'DOMAIN_SEED_RESULTS.csv', result_rows)
    cwrite(OUT / 'CALCE_BATTERY_RESULTS.csv', battery_rows)

    by_domain = defaultdict(list)
    by_cell = defaultdict(list)
    for row in result_rows:
        by_domain[(row['task'], row['inner_domain'], row['cell'])].append(row)
        by_cell[row['cell']].append(row)
    domain_rows = []
    for (task_id, domain, cell), values in sorted(by_domain.items()):
        ordered = {int(x['seed']): float(x['mape_percent']) for x in values}
        domain_rows.append({
            'task': task_id, 'inner_domain': domain,
            'inner_battery_count': values[0]['inner_battery_count'], 'cell': cell,
            'seed_count': len(values),
            'seed42_mape_percent': ordered[42],
            'seed2024_mape_percent': ordered[2024],
            'seed3407_mape_percent': ordered[3407],
            'mean_mape_percent': statistics.mean(ordered.values()),
            'sd_across_seeds_pp': statistics.stdev(ordered.values()),
        })
    cwrite(OUT / 'DOMAIN_SUMMARY.csv', domain_rows)

    cell_rows = []
    for cell in CELLS:
        values = by_cell[cell]
        by_seed = {seed: [x['mape_percent'] for x in values if x['seed'] == seed]
                   for seed in SEEDS}
        by_group = {
            'original_four_task_macro': [x['mape_percent'] for x in values if x['task_index'] < 4],
            'new_HUST_macro': [x['mape_percent'] for x in values if x['inner_domain'] == 'HUST'],
            'new_CALCE_macro': [x['mape_percent'] for x in values if x['inner_domain'] == 'CALCE'],
        }
        cell_rows.append({
            'cell': cell, 'mean_all_six_domains_three_seeds': statistics.mean(x['mape_percent'] for x in values),
            'mean_original_four_domains': statistics.mean(by_group['original_four_task_macro']),
            'mean_new_HUST_domain': statistics.mean(by_group['new_HUST_macro']),
            'mean_new_CALCE_domain': statistics.mean(by_group['new_CALCE_macro']),
            'mean_seed42_six_domain_macro': statistics.mean(by_seed[42]),
            'mean_seed2024_six_domain_macro': statistics.mean(by_seed[2024]),
            'mean_seed3407_six_domain_macro': statistics.mean(by_seed[3407]),
            'sd_all_18_task_seed_scores_pp': statistics.stdev(x['mape_percent'] for x in values),
            'total_params': statistics.median(x['total_params'] for x in values),
            'active_params': statistics.median(x['active_params'] for x in values),
            'actual_new_fits': sum(not x['result_reused'] for x in values),
            'reused_seed2024_original_task_fits': sum(x['result_reused'] for x in values),
        })
    cwrite(OUT / 'CELL_SUMMARY.csv', cell_rows)

    lookup = {(int(x['task_index']), x['cell'], int(x['seed'])): x for x in result_rows}
    comparisons = []
    for control in CELLS[:3]:
        differences = []
        task_gains = defaultdict(list)
        seed_gains = defaultdict(list)
        for task_i in range(6):
            for seed in SEEDS:
                gain = (lookup[(task_i, control, seed)]['mape_percent'] -
                        lookup[(task_i, 'N40_E3', seed)]['mape_percent'])
                differences.append(gain)
                task_gains[task_i].append(gain)
                seed_gains[seed].append(gain)
        domain_gains = []
        for task_i in range(6):
            task = lock['tasks'][task_i]
            domain_gains.append({
                'task': taskname(task), 'inner_domain': task['inner_holdout'],
                'inner_battery_count': lock['source_contracts'][taskname(task)]['split_audit']['counts']['inner'],
                'mean_gain_pp': statistics.mean(task_gains[task_i]),
                'seed42_gain_pp': task_gains[task_i][0],
                'seed2024_gain_pp': task_gains[task_i][1],
                'seed3407_gain_pp': task_gains[task_i][2],
            })
        comparisons.append({
            'candidate': 'N40_E3', 'control': control,
            'paired_task_seed_comparisons': len(differences),
            'mean_gain_pp': statistics.mean(differences),
            'positive_task_means': sum(statistics.mean(task_gains[i]) > 0 for i in range(6)),
            'positive_seed_means': sum(statistics.mean(seed_gains[s]) > 0 for s in SEEDS),
            'original_four_domain_mean_gain_pp': statistics.mean(differences[:12]),
            'new_HUST_gain_pp': statistics.mean(task_gains[4]),
            'new_CALCE_gain_pp': statistics.mean(task_gains[5]),
            'task_gains': domain_gains,
        })
    jwrite(OUT / 'PAIRED_COMPARISONS.json', comparisons)
    cwrite(OUT / 'PAIRED_COMPARISONS.csv', [
        {k: v for k, v in x.items() if k != 'task_gains'} for x in comparisons
    ])
    cwrite(OUT / 'FIT_RESOURCE_SUMMARY.csv', time_rows)

    status_path = OUT / 'RUN_STATUS.json'
    status = json.loads(status_path.read_text(encoding='utf-8-sig'))
    status['runner_reported_completed_matrix_entries'] = status.get(
        'runner_reported_completed_matrix_entries', status.get('completed_fits'))
    status['completed_fits'] = actual_fits
    status['completed_matrix_entries'] = len(result_rows)
    status['reused_prior_fits'] = reused_fits
    status['selected_checkpoints_verified'] = checkpoint_count
    status['training_artifacts_verified'] = artifact_count
    status['all_domains_macro_averaged_equally'] = True
    status['CALCE_battery_count'] = 5
    jwrite(status_path, status)

    decision = {
        'status': 'COMPLETE', 'protocol': lock['protocol'], 'lock_sha256': lock_hash,
        'planned_matrix_entries': 72, 'new_training_fits': actual_fits,
        'reused_existing_fits': reused_fits,
        'seeds': SEEDS, 'task_count': 6, 'cell_count': 4,
        'outer_test_assessments': 0, 'source_validation_and_inner_audits_passed': True,
        'CALCE_inner_battery_count': 5,
        'CALCE_is_low_n_descriptive_evidence_only': True,
        'selected_checkpoints_verified': checkpoint_count,
        'hashed_training_artifacts_verified': artifact_count,
        'training_order_hashes_verified': len(training_orders),
        'cell_summary': cell_rows, 'paired_comparisons': comparisons,
        'timestamp_unix': time.time(),
    }
    jwrite(OUT / 'FINAL_DECISION.json', decision)
    print(json.dumps({'status': 'PASS', 'matrix_entries': 72,
                      'new_training_fits': actual_fits, 'reused_fits': reused_fits,
                      'verified_artifacts': artifact_count,
                      'verified_checkpoints': checkpoint_count,
                      'summary': cell_rows,
                      'comparisons': [{k: v for k, v in x.items() if k != 'task_gains'}
                                      for x in comparisons]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
