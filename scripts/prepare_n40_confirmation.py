"""Freeze the seed/domain confirmation matrix before any new fit."""
import json
from n40_common import ROOT, sha


def main():
    base_path = ROOT / 'configs/N40_ADAPTIVE_REFINEMENT_LOCK.json'
    base = json.loads(base_path.read_text(encoding='utf-8-sig'))
    parent = __import__('subprocess').check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    tasks = base['tasks'] + base['extra_source_internal_tasks']
    cells = [
        {'label': 'SADT', 'engine_cell': 'E0', 'reference': 'N40/N39 D0'},
        {'label': 'N39 D1R', 'engine_cell': 'E1', 'reference': 'N39 D1R'},
        {'label': 'N39 D3R (enhanced MLP D3)', 'engine_cell': 'E2', 'reference': 'N39 D3R'},
        {'label': 'N40 E3', 'engine_cell': 'E3', 'reference': 'static dual-refinement'},
    ]
    reuse = []
    for task in tasks[:4]:
        task_id = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        for cell in cells:
            for seed in (42, 2024, 3407):
                if seed != 2024:
                    continue
                manifest_path = ROOT / 'results/n40/screen' / cell['engine_cell'] / task_id / 'seed2024/manifest.json'
                if not manifest_path.exists():
                    raise FileNotFoundError(manifest_path)
                manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
                assert manifest['status'] == 'COMPLETE'
                assert manifest['seed'] == seed and manifest['cell'] == cell['engine_cell']
                for name, digest in manifest['artifact_sha256'].items():
                    assert sha(manifest_path.parent / name) == digest
                reuse.append({
                    'task': task_id, 'cell': cell['engine_cell'], 'seed': seed,
                    'source_manifest': str(manifest_path.relative_to(ROOT)).replace('\\', '/'),
                    'manifest_sha256': sha(manifest_path),
                    'selected_state_sha256': manifest['selected_state_hash'],
                    'inner_holdout_mape_percent': manifest['summary_row']['inner_holdout_mape_percent'],
                })

    assert len(reuse) == 16
    sources = dict(base['source_code_sha256'])
    sources['configs/N40_ADAPTIVE_REFINEMENT_LOCK.json'] = sha(base_path)
    sources['scripts/run_n40_confirmation.py'] = sha(ROOT / 'scripts/run_n40_confirmation.py')
    lock = {
        'protocol': 'N40_E3_SEED_AND_NEW_DOMAIN_CONFIRMATION_V1',
        'parent_n40_commit': parent,
        'base_n40_lock_sha256': sha(base_path),
        'tasks': tasks,
        'task_order': [f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}" for t in tasks],
        'seeds': [42, 2024, 3407],
        'cells': cells,
        'training': base['training'],
        'prediction': base['prediction'],
        'source_contracts': base['source_contracts'],
        'fold_arrays': base['fold_arrays'],
        'source_code_sha256': sources,
        'matrix': {
            'planned_combinations': len(tasks) * len(cells) * 3,
            'reused_prior_seed2024_fits': len(reuse),
            'new_fits': len(tasks) * len(cells) * 3 - len(reuse),
            'reused_results_are_immutable_references': True,
        },
        'reuse_manifest_index': reuse,
        'interpretation_limits': {
            'CALCE_inner_battery_count': base['source_contracts']['outer_UL_PUR__inner_CALCE']['split_audit']['counts']['inner'],
            'CALCE_is_descriptive_not_stable_domain_level_evidence': True,
            'original_four_task_seed2024_results_were_already_screened': True,
            'new_validation_results_do_not_change_outer_LODO_or_paper_baseline_protocol': True,
        },
    }
    out = ROOT / 'configs/N40_E3_CONFIRMATION_LOCK.json'
    out.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'lock': str(out), 'lock_sha256': sha(out),
                      'new_fits': lock['matrix']['new_fits'],
                      'reused_fits': lock['matrix']['reused_prior_seed2024_fits'],
                      'tasks': lock['task_order'], 'seeds': lock['seeds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
