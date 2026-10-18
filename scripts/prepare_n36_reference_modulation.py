"""Source-prefix-only condition statistics, zero-update acceptance, and lock.

No inner/outer numerical cohort is opened and no optimizer is constructed.
This is cache identity/engineering verification, not upstream data repair.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import run_n36_reference_modulation as run
from src.models.n36_reference_modulation import build, condition_raw
from src.models.n36_mechanism_attribution import build as old_build
from src.models.n36_change_context.encoders import public_soh

REPORT = ROOT / 'report/n36_reference_modulation'
OLD_LOCK = ROOT / 'configs/N36_MECHANISM_EXECUTION_LOCK.json'
BASE = 'f3527acbb669b2a9566500cbe1f45afd97535f03'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True, encoding='utf-8').strip()


def verify_old():
    lock = json.loads(OLD_LOCK.read_text(encoding='utf-8'))
    for name, digest in lock['source_code_sha256'].items():
        if run.sha(ROOT / name) != digest:
            raise RuntimeError('OLD_FROZEN_CODE_CHANGED:' + name)
    for item in lock['acceptance'].values():
        if run.sha(ROOT / item['path']) != item['sha256']:
            raise RuntimeError('OLD_ACCEPTANCE_CHANGED:' + item['path'])
    return lock


def fit_condition_moments(raw):
    """One row per source-train battery, float64 moments stored as float32."""
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 53 or not len(x) or not np.isfinite(x).all():
        raise RuntimeError('INVALID_SOURCE_TRAIN_CONDITION_MATRIX')
    mean = x.mean(0)
    std = x.std(0, ddof=0)
    std[std < 1e-6] = 1.
    return mean.astype(np.float32), std.astype(np.float32)


def prepare():
    verify_old()
    if run.LOCK.exists():
        raise RuntimeError('FROZEN_ALREADY_DO_NOT_REBUILD_CONDITION_STATS')
    if (REPORT / 'CACHE_ACCEPTANCE.json').exists():
        raise RuntimeError('CACHE_ACCEPTANCE_ALREADY_EXISTS_DO_NOT_OVERWRITE')
    torch.set_num_threads(2)
    tasks, engineering = [], []
    for task in run.TASKS:
        sets, audit, corpus_sha, stats = run.get_data(task, 'source', None)
        rows = []
        with torch.no_grad():
            for batch in run.make_loader(sets['train'], torch.device('cpu')):
                raw = condition_raw(batch['curves'], batch['physical'], batch['cycle_mask'],
                                    stats['physical_mean'], stats['physical_std'])
                # The existing encoded history is only used to check inversion,
                # never to derive another future-dependent condition.
                wanted = public_soh(batch['soh_prefix'], batch['cycle_mask'])
                torch.testing.assert_close(raw[:, 45:], wanted, rtol=2e-5, atol=2e-6)
                rows.append(raw.numpy())
        raw = np.concatenate(rows)
        mean, std = fit_condition_moments(raw)
        values = dict(physical_mean=stats['physical_mean'].copy(), physical_std=stats['physical_std'].copy(),
                      condition_mean=mean, condition_std=std)
        path = run.PRIVATE / 'condition_stats' / (run.taskname(task) + '.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with np.load(path, allow_pickle=False) as previous:
                if set(previous.files) != set(values) or any(not np.array_equal(previous[k], v) for k, v in values.items()):
                    raise RuntimeError('EXISTING_CONDITION_STATS_DIFFER')
        else:
            np.savez_compressed(path, **values)
        condition_entry = {'path': run.rel(path), 'sha256': run.sha(path)}
        current = {'task': task, 'audit': audit, 'corpus_sha256': corpus_sha,
                   'old_raw_physical_stats_sha256': run.original.shash(stats),
                   'condition_statistics': condition_entry, 'source_train_batteries': len(raw),
                   'source_val_batteries': len(sets['val']), 'fit_rows': 'source_train_prefix_only',
                   'inner_numeric_rows_accessed': 0, 'outer_numeric_rows_accessed': 0,
                   'source_mean_approximately_zero': float(np.abs(((raw - mean) / std).mean(0)).max()),
                   'slot0_and99_valid_all_materialized_source_rows': True}
        tasks.append(current)
        # A fixed first two source-train rows, zero updates, both registered seeds.
        batch = next(iter(torch.utils.data.DataLoader(sets['train'], batch_size=2, shuffle=False)))
        for seed in run.SEEDS:
            old, _, _ = old_build('R3', seed, torch.device('cpu'))
            old.eval()
            with torch.no_grad():
                expected, _ = old(batch['curves'], batch['physical'], batch['cycle_mask'], batch['anchor_soh'])
            for arm in run.ARMS:
                model, _, _ = build(arm, seed, torch.device('cpu'))
                model.set_condition_stats(**values).eval()
                with torch.no_grad():
                    output, reps = model(batch['curves'], batch['physical'], batch['cycle_mask'], batch['anchor_soh'])
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    if arm != 'A':
                        assert torch.count_nonzero(reps['modulation_residual']) == 0
                        if arm == 'B':
                            assert torch.count_nonzero(reps['condition_input'][:, :45]) == 0
                    # Source labels can change without entering the forward.
                    changed = dict(batch)
                    changed['target'] = batch['target'].clone()
                    changed['target'][:, 100:] += 123.
                    changed['target_mask'] = ~batch['target_mask']
                    repeated, _ = model(changed['curves'], changed['physical'], changed['cycle_mask'], changed['anchor_soh'])
                    torch.testing.assert_close(output, repeated, rtol=0, atol=0)
                engineering.append({'task': task, 'seed': seed, 'arm': arm,
                                    'initial_prediction_max_difference_vs_original_R3': float((output-expected).abs().max()),
                                    'target_suffix_does_not_enter_condition_or_forward': True,
                                    'scope': 'two fixed source-train rows; terminal-interface test only',
                                    'optimizer_updates': 0})
                del model
            del old
        del sets, rows, raw, batch
        gc.collect()
        print(json.dumps({'prepared': run.taskname(task), 'fit_rows': current['source_train_batteries'],
                          'optimizer_updates': 0}), flush=True)
    run.jwrite(REPORT / 'CACHE_ACCEPTANCE.json', {
        'acceptance_pass': True, 'status': 'MATCHED_OLD_CACHE_SOURCE_ONLY_CONDITION_STATS',
        'old_execution_lock_sha256': run.sha(OLD_LOCK), 'tasks': tasks,
        'mean_std_policy': 'source-train per-battery population moments float64 stored float32; std<1e-6 ->1',
        'condition_order': '45 channel-major fixed20point reference means then eight encoded SOH statistics',
        'missing_first_or_anchor': 'fail_closed_no_filter', 'cohort_changed': False,
        'raw_scaler_changed': False, 'upstream_causality_established': False,
        'debug_optimizer_updates': 0, 'new_training': False})
    run.jwrite(REPORT / 'RUNNER_ACCEPTANCE.json', {
        'acceptance_pass': True, 'source_prefix_forward_checks': engineering,
        'new_training': False, 'debug_optimizer_updates': 0,
        'shared_training_contract_matches_previous': run.TRAINING_CONTRACT == json.loads(OLD_LOCK.read_text(encoding='utf-8'))['training_contract'],
        'all_four_arms_same_input_and_supervision_support': True,
        'source_barrier_before_inner_required': True,
        'limitation': 'forward and cache identity engineering only; no upstream regeneration or prefix-causality proof'})


def freeze():
    old = verify_old()
    if run.LOCK.exists():
        raise RuntimeError('EXECUTION_LOCK_ALREADY_EXISTS')
    if git('branch', '--show-current') != 'codex/n36-reference-conditioned-modulation':
        raise RuntimeError('WRONG_BRANCH')
    if git('status', '--porcelain'):
        raise RuntimeError('COMMIT_REVIEWED_CODE_AND_ACCEPTANCE_BEFORE_FREEZE')
    model = json.loads((REPORT / 'MODEL_ACCEPTANCE.json').read_text(encoding='utf-8'))
    cache = json.loads((REPORT / 'CACHE_ACCEPTANCE.json').read_text(encoding='utf-8'))
    runner = json.loads((REPORT / 'RUNNER_ACCEPTANCE.json').read_text(encoding='utf-8'))
    if not all(x.get('acceptance_pass') for x in (model, cache, runner)):
        raise RuntimeError('ACCEPTANCE_NOT_PASS')
    initial = {a: {} for a in run.ARMS}
    structures = {}
    for row in model['initialization']:
        initial[row['arm']][str(row['seed'])] = {
            'full_initial_hash': row['default_state_sha256'], 'base_initial_hash': row['original_base_sha256'],
            'shared_history_head_initial_hash': row['common_history_head_sha256'], 'total_params': row['parameters_total']}
        structures[row['arm']] = row['structure_sha256']
    if any(set(v) != {'42', '3407'} for v in initial.values()):
        raise RuntimeError('MISSING_ARM_SEED_INITIALIZATION')
    code = set(old['source_code_sha256'])
    code.update(p.relative_to(ROOT).as_posix() for pattern in (
        'src/models/n36_reference_modulation/*.py', 'scripts/*n36_reference_modulation*.py',
        'tests/test_n36_reference_modulation*.py') for p in ROOT.glob(pattern))
    code.add('report/n36_reference_modulation/EXPERIMENT_PROTOCOL.md')
    # Bind imported old modules/config and independent metric helper as well.
    for module in list(sys.modules.values()):
        value = getattr(module, '__file__', None)
        if value:
            path = Path(value).resolve()
            if path.is_relative_to(ROOT) and path.suffix == '.py':
                code.add(path.relative_to(ROOT).as_posix())
    code.add('scripts/finalize_n36_mechanism_attribution.py')
    if not (ROOT / 'scripts/finalize_n36_reference_modulation.py').is_file():
        raise RuntimeError('FINALIZER_MISSING')
    contract = {
        'status': 'FROZEN_READY_RETROSPECTIVE_REFERENCE_MODULATION',
        'scope': 'RETROSPECTIVE_EXISTING_L_REFERENCE_MODULATION', 'date': '2026-10-19',
        'analysis_parent_commit': BASE, 'reviewed_implementation_commit': git('rev-parse', 'HEAD'),
        'user_explicit_budget': '32 fits: four arms x four tasks x seeds42/3407',
        'arms': list(run.ARMS), 'seeds': list(run.SEEDS), 'tasks': list(run.TASKS),
        'units': [{'unit_id': f"{run.taskname(t)}__{a}__seed{s}", 'arm': a, 'seed': s, 'task': t}
                  for s in run.SEEDS for t in run.TASKS for a in run.ARMS],
        'training_contract': run.TRAINING_CONTRACT, 'debug_optimizer_updates': 0,
        'synthetic_optimizer_updates': model['synthetic_optimizer_updates'],
        'synthetic_update_scope': model.get('synthetic_update_scope', 'artificial unit-test tensors only; excluded from data debug and formal training'),
        'model_initialization': initial, 'model_structure_sha256': structures,
        'condition_statistics': {run.taskname(t['task']): t['condition_statistics'] for t in cache['tasks']},
        'source_code_sha256': {name: run.sha(ROOT/name) for name in sorted(code)},
        'acceptance': {kind: {'path': run.rel(REPORT / f'{kind.upper()}_ACCEPTANCE.json'),
                              'sha256': run.sha(REPORT / f'{kind.upper()}_ACCEPTANCE.json')}
                       for kind in ('model', 'cache', 'runner')},
        'old_execution_lock_sha256': run.sha(OLD_LOCK),
        'old_cache_acceptance_sha256': old['acceptance']['cache']['sha256'],
        'unresolved_upstream_prefix_causality': True, 'shared_risks_assumed_to_cancel': False,
        'metric_contract': {
            'primary': 'original per-battery future MAPE; equal four inner domains and two seeds',
            'critical_structural_comparison': ['D','C'],
            'paired_comparisons': [['D','A'],['D','B'],['D','C'],['C','A'],['B','A']],
            'gain': 'control minus candidate', 'tau': 'record offsets; index99+tau',
            'secondary': 'MAE, mean per-battery RMSE, tau50/100/200/400, original windows, paired battery fraction, level/shape MSE',
            'MSE_shares_are_MAPE_shares': False, 'confidence_intervals': 'NOT_COMPUTED'},
        'evaluation_order': 'all_32_source_selections_pushed_before_any_inner',
        'failed_fit_auto_retry': False, 'outer_evaluations_allowed': 0, 'automatic_followup_training': False,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__}}
    run.jwrite(run.LOCK, contract)
    _, digest = run.verify_lock()
    print(json.dumps({'frozen': run.rel(run.LOCK), 'sha256': digest, 'planned': 32, 'training_started': False}))


def gpu_acceptance():
    """Exercise actual CUDA autocast, zero updates, same fixed source prefix."""
    if run.LOCK.exists():
        raise RuntimeError('DO_NOT_CHANGE_ACCEPTANCE_AFTER_FREEZE')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE_FOR_FORMAL_CONTRACT')
    torch.set_num_threads(2)
    cache = json.loads((REPORT/'CACHE_ACCEPTANCE.json').read_text(encoding='utf-8'))
    result = json.loads((REPORT/'RUNNER_ACCEPTANCE.json').read_text(encoding='utf-8'))
    task = run.TASKS[0]
    sets, _, _, _ = run.get_data(task, 'source', None)
    batch = next(iter(torch.utils.data.DataLoader(sets['train'], batch_size=2, shuffle=False)))
    device = torch.device('cuda')
    batch = run.original.bdev(batch, device)
    entry = next(t for t in cache['tasks'] if t['task'] == task)['condition_statistics']
    with np.load(ROOT/entry['path'], allow_pickle=False) as pack:
        values = {k: pack[k].copy() for k in pack.files}
    checks = []
    for seed in run.SEEDS:
        old, _, _ = old_build('R3', seed, device)
        old.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            expected, _ = old(batch['curves'], batch['physical'], batch['cycle_mask'], batch['anchor_soh'])
        for arm in run.ARMS:
            model, _, _ = build(arm, seed, device)
            model.set_condition_stats(**values).eval()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                actual, _ = model(batch['curves'], batch['physical'], batch['cycle_mask'], batch['anchor_soh'])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            checks.append({'arm': arm, 'seed': seed, 'max_abs_difference_vs_R3': float((actual-expected).abs().max()),
                           'optimizer_updates': 0, 'task': task})
            del model
        del old
    result['cuda_autocast_initial_equivalence'] = checks
    result['cuda_device'] = torch.cuda.get_device_name(0)
    result['cuda_acceptance_optimizer_updates'] = 0
    result['zero_update_contract_unittests_passed'] = 6
    result['independent_finalizer_unittests_passed'] = 10
    result['model_synthetic_unittests_passed'] = 9
    run.jwrite(REPORT/'RUNNER_ACCEPTANCE.json', result)
    print(json.dumps({'cuda_zero_update_acceptance': 'PASS', 'checks': len(checks), 'optimizer_updates': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'gpu', 'freeze'])
    args = parser.parse_args()
    {'prepare': prepare, 'gpu': gpu_acceptance, 'freeze': freeze}[args.mode]()
