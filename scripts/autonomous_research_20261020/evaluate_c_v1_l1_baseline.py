"""Eight frozen L1 inner predictions, published barrier, then fixed risk scoring.

No fitting, optimizers, inner selection, or outer access. Metrics reuse the
frozen source finalizer's independent NumPy implementation; not a third scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(ROOT / 'scripts'), str(ROOT)]
import run_c_v1_l1_baseline as l1
import run_autonomous_capacity_baseline_inner as legacy
import finalize_autonomous_capacity_baselines as metrics

base = l1.base
PRIVATE = l1.PRIVATE / 'evaluation'
PUBLIC = l1.PUBLIC / 'evaluation'
SELF = Path(__file__).resolve()
TEST = ROOT / 'tests/test_evaluate_c_v1_l1_baseline.py'
PROTOCOL = l1.PROTOCOL
SCOPE = 'C_V1_QUERY_L1_VS_MSE_FIXED_SOURCE_AND_EXPOSED_INNER_DESCRIPTION'
LOCK_STATUS = 'FROZEN_EIGHT_SOURCE_SELECTED_L1_INNER_PREDICTIONS'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
sha, read, write = base.sha, metrics.read, base.jwrite


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def identity():
    paths = (SELF, TEST, PROTOCOL, ROOT / 'scripts/run_autonomous_capacity_baseline_inner.py',
             ROOT / 'scripts/finalize_autonomous_capacity_baselines.py')
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def check_locations(private_root, public_root):
    require(Path(private_root).resolve().is_relative_to((ROOT / '.cache').resolve()), 'PRIVATE_EVALUATION_NAMESPACE')
    require(Path(public_root).resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()),
            'PUBLIC_EVALUATION_NAMESPACE')


def safe_unit(identifier):
    require(Path(identifier).name == identifier and not any(c in identifier for c in '/\\:'), 'UNSAFE_UNIT_ID')
    return identifier


def source_gate(source_sha, source_private=l1.PRIVATE, source_public=l1.PUBLIC):
    """All eight source fits, old source/inner identity; hashes only on NPZs."""
    source_private, source_public = Path(source_private), Path(source_public)
    source_lock, source_plan, old = l1.verify_lock(source_sha, source_private, source_public)
    completion_path = source_public / 'SOURCE_COMPLETION.json'
    completed = read(completion_path)
    require(completed.get('status') == 'COMPLETE_SOURCE_ONLY_STOP'
            and completed.get('lock_sha256') == source_sha and completed.get('neural_fits') == 8
            and completed.get('inner_evaluations') == 0 and completed.get('outer_evaluations') == 0,
            'ALL_EIGHT_SOURCE_FITS_REQUIRED_BEFORE_EVALUATION')
    units = l1.units()
    require(len(units) == 8 and set(completed['source_receipt_sha256']) == {u['unit_id'] for u in units},
            'SOURCE_COMPLETION_REGISTRY_CHANGED')
    data_root = Path(source_plan['data_root'])
    inner_lock, inner_sha = legacy.verify_lock(data_root)
    old_completion = read(legacy.PUBLIC / 'INNER_COMPLETION.json')
    require(old_completion.get('status') == 'COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP'
            and old_completion.get('lock_sha256') == inner_sha, 'OLD_INNER_COMPLETION_REQUIRED')
    require(inner_lock['source_bindings']['source_lock']['sha256'] == source_lock['old_bindings']['source_lock_sha256'],
            'OLD_SOURCE_INNER_LINEAGE_CHANGED')
    bindings = {}
    inner_units = {}
    for unit in units:
        identifier = safe_unit(unit['unit_id'])
        current = l1.checked_receipt(identifier, source_sha, source_private, source_public)
        require(sha(source_public / identifier / 'source_receipt.json') == completed['source_receipt_sha256'][identifier],
                'L1_COMPLETION_RECEIPT_CHANGED')
        require(all(current[k] == unit[k] for k in ('task', 'seed', 'arm', 'unit_id')), 'L1_SOURCE_UNIT_CHANGED')
        matches = [u for u in inner_lock['units'] if u['unit_id'] == identifier]
        require(len(matches) == 1 and matches[0]['kind'] == 'NEURAL' and matches[0]['arm'] == 'BS_MLP',
                'OLD_MSE_INNER_UNIT_CHANGED')
        old_unit = matches[0]
        old_prediction = legacy.checked_prediction(old_unit, inner_sha)
        old_source = base.checked_receipt(identifier, source_lock['old_bindings']['source_lock_sha256'])
        scored_path = legacy.pack_path(old_unit).parent / 'scored_predictions_labels_masks.npz'
        require(sha(scored_path) == old_completion['scored_prediction_pack_sha256'][identifier],
                'OLD_MSE_SCORED_PACK_CHANGED')
        required = 'selected_source_val_predictions_labels_masks.npz'
        bindings[identifier] = dict(
            l1_source_receipt_sha256=sha(source_public / identifier / 'source_receipt.json'),
            l1_checkpoint_sha256=current['private_artifact_sha256']['selected.pt'],
            l1_source_val_pack_sha256=current['private_artifact_sha256'][required],
            mse_source_receipt_sha256=sha(base.PUBLIC / identifier / 'source_receipt.json'),
            mse_source_val_pack_sha256=old_source['private_artifact_sha256'][required],
            mse_inner_receipt_sha256=sha(legacy.PUBLIC / identifier / 'prediction_receipt.json'),
            mse_inner_prefix_pack_sha256=old_prediction['prediction_pack_sha256'],
            mse_inner_scored_pack_sha256=sha(scored_path))
        inner_units[identifier] = old_unit
    require([t['name'] for t in inner_lock['tasks']] == list(base.TASKS), 'ALL_FOUR_TASKS_REQUIRED')
    for task in inner_lock['tasks']:
        for key in ('future', 'future_receipt'):
            legacy.bound_file(data_root, task[key])  # opaque SHA; never np.load here
        legacy.bound_file(legacy.PRIVATE, task['private_prefix_projection'])
    public = dict(source_lock_sha256=source_sha, source_completion_sha256=sha(completion_path),
                  old_source_lock_sha256=source_lock['old_bindings']['source_lock_sha256'],
                  old_inner_lock_sha256=inner_sha, old_inner_completion_sha256=sha(legacy.PUBLIC / 'INNER_COMPLETION.json'),
                  units=units, unit_bindings=bindings,
                  tasks=[dict(name=t['name'], count=t['count'], prefix_sha256=t['private_prefix_projection']['sha256'],
                              future_sha256=t['future']['sha256']) for t in inner_lock['tasks']],
                  query_positions=inner_lock['query_positions'])
    private = dict(data_root=str(data_root.resolve()), source_private_root=str(source_private.resolve()),
                   source_public_root=str(source_public.resolve()), tasks=inner_lock['tasks'], old_inner_units=inner_units)
    return public, private, old


def prepare(source_sha, private_root=PRIVATE, public_root=PUBLIC,
            source_private=l1.PRIVATE, source_public=l1.PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    check_locations(private_root, public_root)
    binding, locations, _ = source_gate(source_sha, source_private, source_public)
    require(not private_root.exists() and not public_root.exists(), 'EVALUATION_PREPARATION_ALREADY_ATTEMPTED')
    private_root.mkdir(parents=True); public_root.mkdir(parents=True)
    private = dict(status=LOCK_STATUS, scope=SCOPE, identity=identity(), bindings=binding, **locations)
    write(private_root / 'LOCK.json', private)
    public = dict(status=LOCK_STATUS, scope=SCOPE, identity=identity(), bindings=binding,
                  private_lock_sha256=sha(private_root / 'LOCK.json'), prediction_packs=8,
                  source_l1_fits_already_completed=8, old_mse_reused=8,
                  new_fits=0, optimizer_updates=0, future_decodes_before_published_barrier=0,
                  outer_evaluations=0, metric_implementation='reuse_frozen_source_finalizer.independent_metrics')
    write(public_root / 'EXECUTION_LOCK.json', public)
    return dict(status=LOCK_STATUS, lock_sha256=sha(public_root / 'EXECUTION_LOCK.json'),
                new_fits=0, optimizer_updates=0, prefix_arrays_decoded=0, future_arrays_decoded=0)


def verify_lock(expected_sha, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    check_locations(private_root, public_root)
    require(expected_sha and sha(public_root / 'EXECUTION_LOCK.json') == expected_sha, 'EXPECTED_EVALUATION_LOCK_REQUIRED')
    public, private = read(public_root / 'EXECUTION_LOCK.json'), read(private_root / 'LOCK.json')
    require(public['status'] == private['status'] == LOCK_STATUS and public['scope'] == private['scope'] == SCOPE,
            'EVALUATION_SCOPE_CHANGED')
    require(sha(private_root / 'LOCK.json') == public['private_lock_sha256'], 'PRIVATE_EVALUATION_LOCK_CHANGED')
    require(public['identity'] == private['identity'] == identity(), 'EVALUATION_CODE_TEST_PROTOCOL_CHANGED')
    binding, locations, old = source_gate(public['bindings']['source_lock_sha256'],
                                         Path(private['source_private_root']), Path(private['source_public_root']))
    require(binding == public['bindings'] == private['bindings'], 'BOUND_SOURCE_OR_OLD_INNER_CHANGED')
    require(all(private[k] == value for k, value in locations.items()), 'EVALUATION_PATH_OR_PREFIX_PLAN_CHANGED')
    return public, private, old


def checked_prediction(unit, digest, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    identifier = safe_unit(unit['unit_id'])
    receipt = read(public_root / identifier / 'prediction_receipt.json')
    require(receipt.get('status') == 'COMPLETE' and receipt.get('unit') == unit and receipt.get('lock_sha256') == digest
            and all(receipt.get(k) == 0 for k in ('predictor_fits', 'optimizer_updates', 'future_arrays_decoded', 'outer_evaluations')),
            'INCOMPLETE_OR_CHANGED_PREFIX_PREDICTION')
    require(type(receipt.get('prediction_batteries')) is int and receipt['prediction_batteries'] > 0
            and receipt.get('model_forward_calls') == (receipt['prediction_batteries'] + 31) // 32,
            'PREFIX_FORWARD_ACCOUNTING_CHANGED')
    require(sha(private_root / identifier / 'prefix_predictions.npz') == receipt['prediction_pack_sha256'],
            'PREFIX_PREDICTION_PACK_CHANGED')
    attempt = read(private_root / identifier / 'attempt.json')
    require(attempt.get('status') == 'COMPLETE' and attempt.get('lock_sha256') == digest, 'FAILED_OR_INTERRUPTED_NO_RETRY')
    return receipt


def seal_predictions(lock, digest, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    units = lock['bindings']['units']
    paths = [public_root / u['unit_id'] / 'prediction_receipt.json' for u in units]
    if not all(path.is_file() for path in paths):
        return False
    receipts = [checked_prediction(u, digest, private_root, public_root) for u in units]
    require(len(receipts) == 8, 'EXACTLY_EIGHT_PREDICTIONS_REQUIRED')
    payload = dict(status='ALL_8_PREFIX_PREDICTIONS_FROZEN', scope=SCOPE, lock_sha256=digest,
                   prediction_packs=8, predictor_fits=0, optimizer_updates=0, future_arrays_decoded=0, outer_evaluations=0,
                   receipt_sha256={u['unit_id']: sha(p) for u, p in zip(units, paths)},
                   prediction_pack_sha256={u['unit_id']: r['prediction_pack_sha256'] for u, r in zip(units, receipts)},
                   source_completion_sha256=lock['bindings']['source_completion_sha256'])
    path = public_root / 'PREDICTION_COMPLETION.json'
    require(not path.exists() or read(path) == payload, 'PREDICTION_BARRIER_CHANGED')
    if not path.exists():
        write(path, payload)
    return True


def restore_model(unit, plan, old):
    identifier = unit['unit_id']; path = Path(plan['source_private_root']) / identifier / 'selected.pt'
    require(sha(path) == plan['bindings']['unit_bindings'][identifier]['l1_checkpoint_sha256'], 'SELECTED_CHECKPOINT_SHA_CHANGED')
    receipt = l1.checked_receipt(identifier, plan['bindings']['source_lock_sha256'],
                                 Path(plan['source_private_root']), Path(plan['source_public_root']))
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    expected = dict(lock_sha256=plan['bindings']['source_lock_sha256'], unit=unit, epoch=receipt['selected_epoch'],
                    model_state_sha256=receipt['selected_state_sha256'], initial_state_sha256=receipt['initial_state_sha256'],
                    loss=l1.TRAINING_CONTRACT['loss'], scaler_sha256=receipt['source_scaler_sha256'])
    require(all(checkpoint.get(k) == value for k, value in expected.items()), 'SOURCE_CHECKPOINT_METADATA_CHANGED')
    old_task = base.task_entry(old, unit['task'])
    require(checkpoint['source_train_sha256'] == old_task['train']['sha256']
            and checkpoint['source_val_sha256'] == old_task['val']['sha256'], 'CHECKPOINT_SOURCE_DATA_CHANGED')
    require(base.state_sha(checkpoint['model_state']) == receipt['selected_state_sha256'], 'CHECKPOINT_STATE_CHANGED')
    std = base.load_soh_std(old, unit['task'], Path(plan['data_root']))
    model = base.build_model('BS_MLP', unit['seed'], std)
    require(base.state_sha(model) == receipt['initial_state_sha256'], 'MODEL_INITIAL_STATE_CHANGED')
    model.load_state_dict(checkpoint['model_state'], strict=True)
    require(base.state_sha(model) == receipt['selected_state_sha256'], 'RESTORED_MODEL_STATE_CHANGED')
    return model.eval(), receipt['selected_state_sha256']


def predict_queries(model, prefix):
    output = []
    with torch.no_grad():
        for start in range(0, len(prefix['S']), 32):
            output.append(model(torch.from_numpy(prefix['S'][start:start + 32]),
                                torch.from_numpy(prefix['z100'][start:start + 32])).numpy())
    return np.concatenate(output), len(output)


def predict_one(identifier, expected_sha, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    lock, plan, old = verify_lock(expected_sha, private_root, public_root)
    matches = [u for u in lock['bindings']['units'] if u['unit_id'] == identifier]
    require(len(matches) == 1, 'UNREGISTERED_L1_INNER_UNIT')
    unit = matches[0]; safe_unit(identifier)
    directory = private_root / identifier
    if (public_root / identifier / 'prediction_receipt.json').exists():
        return checked_prediction(unit, expected_sha, private_root, public_root)
    require(not directory.exists(), 'FAILED_OR_INTERRUPTED_PREDICTION_NO_AUTOMATIC_RETRY')
    directory.mkdir(parents=True)
    write(directory / 'attempt.json', dict(status='RUNNING', lock_sha256=expected_sha, optimizer_updates=0))
    started = time.monotonic()
    try:
        task = legacy.task_entry(plan, unit['task'])
        entry = task['private_prefix_projection']
        prefix = legacy.prefix_only(legacy.bound_file(legacy.PRIVATE, entry), entry['sha256'], task['count'])
        require(legacy.prefix_signature(prefix) == task['prefix_decoded_sha256'], 'PREFIX_PROJECTION_CHANGED')
        model, state = restore_model(unit, plan, old)
        queries, calls = predict_queries(model, prefix)
        require(base.state_sha(model) == state, 'PREDICTION_MUTATED_SOURCE_MODEL')
        pack = dict(queries=queries, prediction=base.dense_from_queries(queries, prefix['soh_encoded']),
                    ids=prefix['ids'], domains=prefix['domains'], anchor_encoded=prefix['z100'],
                    query_positions=np.asarray(lock['bindings']['query_positions'], np.float32))
        legacy.validate_pack(pack, prefix, lock['bindings']['query_positions'])
        base.save_npz(directory / 'prefix_predictions.npz', **pack)
        write(directory / 'attempt.json', dict(status='COMPLETE', lock_sha256=expected_sha, optimizer_updates=0))
        receipt = dict(status='COMPLETE', scope=SCOPE, unit=unit, lock_sha256=expected_sha,
                       prediction_pack_sha256=sha(directory / 'prefix_predictions.npz'),
                       prefix_decoded_sha256=legacy.prefix_signature(prefix), prediction_batteries=task['count'],
                       model_forward_calls=calls, predictor_fits=0, optimizer_updates=0, future_arrays_decoded=0,
                       outer_evaluations=0, seconds=time.monotonic() - started)
        write(public_root / identifier / 'prediction_receipt.json', receipt)
        seal_predictions(lock, expected_sha, private_root, public_root)
        return receipt
    except BaseException as error:
        write(directory / 'attempt.json', dict(status='FAILED', lock_sha256=expected_sha, error_type=type(error).__name__,
                                               message=str(error), optimizer_updates=0, automatic_retries=0))
        write(public_root / identifier / 'prediction_receipt.json', dict(status='FAILED', unit=unit,
              lock_sha256=expected_sha, error_type=type(error).__name__, predictor_fits=0,
              optimizer_updates=0, future_arrays_decoded=0, outer_evaluations=0))
        raise


def verify_publication(commit, public_root):
    require(isinstance(commit, str) and len(commit) == 40 and all(c in '0123456789abcdef' for c in commit),
            'FULL_PUBLISHED_BARRIER_COMMIT_REQUIRED')
    public_root = Path(public_root)
    files = [public_root / name for name in ('EXECUTION_LOCK.json', 'PREDICTION_COMPLETION.json')]
    files += [public_root / u['unit_id'] / 'prediction_receipt.json' for u in l1.units()]
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        require(hashlib.sha256(legacy.git_bytes('show', f'{commit}:{relative}')).hexdigest() == sha(path),
                'CURRENT_BARRIER_LOCK_OR_RECEIPTS_NOT_IN_PUBLISHED_COMMIT')
    branch = legacy.git_bytes('branch', '--show-current').decode().strip()
    require(branch == 'codex/autonomous-research-20261020', 'DEDICATED_RESEARCH_BRANCH_REQUIRED')
    line = legacy.git_bytes('ls-remote', '--heads', REMOTE, f'refs/heads/{branch}').decode().strip().split()
    require(len(line) == 2 and line[1] == f'refs/heads/{branch}', 'EXPLICIT_PCSA_REMOTE_BARRIER_NOT_VERIFIED')
    remote_head = line[0]
    if remote_head != commit:
        legacy.git_bytes('merge-base', '--is-ancestor', commit, remote_head)
    return dict(barrier_publication_commit=commit, verified_remote_head=remote_head, publication_remote=REMOTE,
                barrier_sha256=sha(public_root / 'PREDICTION_COMPLETION.json'))


def score_gate(lock, digest, commit, private_root=PRIVATE, public_root=PUBLIC):
    require(seal_predictions(lock, digest, private_root, public_root), 'ALL_EIGHT_PREFIX_PACKS_REQUIRED_BEFORE_FUTURE')
    require(read(Path(public_root) / 'PREDICTION_COMPLETION.json')['lock_sha256'] == digest, 'WRONG_PREFIX_BARRIER')
    return verify_publication(commit, public_root)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def paired_improvements(rows):
    """Same task/battery, seeds first; no pooling overlapping tasks as independent."""
    groups = {}
    for row in rows:
        key = (row['phase'], row['task'], row['horizon'], row['battery_id'])
        values = groups.setdefault(key, {})
        require((row['arm'], row['seed']) not in values, 'DUPLICATED_BATTERY_SEED_RISK')
        values[(row['arm'], row['seed'])] = row
    tasks = {}
    for key, cells in groups.items():
        require(set(cells) == {(arm, seed) for arm in ('MSE', 'L1') for seed in (42, 3407)}, 'PAIRED_SEED_SET_CHANGED')
        records = list(cells.values())
        require(len({r['support'] for r in records}) == 1 and len({r['domain'] for r in records}) == 1,
                'PAIRED_BATTERY_SUPPORT_OR_DOMAIN_CHANGED')
        phase, task, window, _ = key
        bucket = tasks.setdefault((phase, task, window), [])
        support = records[0]['support']
        bucket.append(dict(domain=records[0]['domain'], support=support,
                           gain=(sum(cells[('MSE', s)]['mae'] - cells[('L1', s)]['mae'] for s in (42, 3407)) / 2)
                           if support else None))
    output = []
    for (phase, task, window), cells in tasks.items():
        supported = [r for r in cells if r['support']]
        domains = sorted({r['domain'] for r in supported})
        gains = [np.mean([r['gain'] for r in supported if r['domain'] == d]) for d in domains]
        output.append(dict(phase=phase, task=task, horizon=window, registered_batteries=len(cells),
                           paired_batteries=len(supported), unsupported_batteries=len(cells) - len(supported),
                           domains=len(domains), points=sum(r['support'] for r in cells),
                           improved_batteries=sum(r['gain'] > 0 for r in supported),
                           worsened_batteries=sum(r['gain'] < 0 for r in supported),
                           tied_batteries=sum(r['gain'] == 0 for r in supported),
                           improved_fraction=sum(r['gain'] > 0 for r in supported) / len(supported) if supported else None,
                           equal_domain_mae_reduction=float(np.mean(gains)) if gains else None))
    return output


def aggregate_records(records):
    task_rows, seed_rows, overall = [], [], []
    for phase in ('source_validation', 'exposed_inner'):
        for arm in ('MSE', 'L1'):
            group = [r for r in records if r['phase'] == phase and r['arm'] == arm]
            require(len(group) == 8, 'EXACTLY_FOUR_TASKS_TWO_SEEDS_PER_ARM')
            for window in metrics.WINDOWS:
                for task in base.TASKS:
                    selected = [r for r in group if r['task'] == task]
                    require(len(selected) == 2 and {r['seed'] for r in selected} == {42, 3407}, 'SEED_TASK_MATRIX_CHANGED')
                    a, b = [r['summary'][window] for r in selected]
                    for key in ('batteries', 'unsupported_batteries', 'points', 'domains'):
                        require(a[key] == b[key], 'SEED_SUMMARY_SUPPORT_CHANGED')
                    task_rows.append(dict(phase=phase, arm=arm, task=task, horizon=window, seed_replicates=2,
                                          **{k: a[k] for k in ('batteries', 'unsupported_batteries', 'points', 'domains')},
                                          **{k: float(np.mean([a[k], b[k]])) if a[k] is not None and b[k] is not None else None
                                             for k in metrics.METRICS}))
                selected_tasks = [r for r in task_rows if r['phase'] == phase and r['arm'] == arm
                                  and r['horizon'] == window and r['mae'] is not None]
                overall.append(dict(phase=phase, arm=arm, horizon=window, tasks=4, supported_tasks=len(selected_tasks),
                                    **{k: float(np.mean([r[k] for r in selected_tasks])) if selected_tasks else None
                                       for k in metrics.METRICS}))
                for seed in (42, 3407):
                    selected = [r['summary'][window] for r in group if r['seed'] == seed]
                    supported = [r for r in selected if r['mae'] is not None]
                    seed_rows.append(dict(phase=phase, arm=arm, seed=seed, horizon=window, tasks=4,
                                          supported_tasks=len(supported),
                                          **{k: float(np.mean([r[k] for r in supported])) if supported else None
                                             for k in metrics.METRICS}))
    return overall, task_rows, seed_rows


def comparison_summary(overall, paired):
    output = []
    for phase in ('source_validation', 'exposed_inner'):
        for window in metrics.WINDOWS:
            values = {r['arm']: r for r in overall if r['phase'] == phase and r['horizon'] == window}
            require(set(values) == {'MSE', 'L1'}, 'OVERALL_PAIR_REQUIRED')
            base_risk, new_risk = values['MSE']['mae'], values['L1']['mae']
            tasks = [r for r in paired if r['phase'] == phase and r['horizon'] == window]
            require(len(tasks) == 4 and {r['task'] for r in tasks} == set(base.TASKS), 'ALL_PAIRED_TASKS_REQUIRED')
            supported = [r for r in tasks if r['improved_fraction'] is not None]
            output.append(dict(phase=phase, horizon=window, mse_mae=base_risk, l1_mae=new_risk,
                               equal_task_equal_domain_mae_reduction=base_risk - new_risk
                               if base_risk is not None and new_risk is not None else None,
                               relative_mae_reduction=(base_risk - new_risk) / base_risk
                               if base_risk is not None and base_risk > 0 and new_risk is not None else None,
                               task_mean_improved_fraction=float(np.mean([r['improved_fraction'] for r in supported]))
                               if supported else None, supported_tasks=len(supported),
                               registered_battery_appearances=sum(r['registered_batteries'] for r in tasks),
                               paired_battery_appearances=sum(r['paired_batteries'] for r in tasks),
                               note='appearances_can_overlap_across_tasks_not_independent_samples_no_CI'))
    return output


def score_all(expected_sha, published_commit, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    lock, plan, _ = verify_lock(expected_sha, private_root, public_root)
    publication = score_gate(lock, expected_sha, published_commit, private_root, public_root)
    claim = private_root / 'SCORE_CLAIM.json'
    require(not claim.exists(), 'SCORE_ALREADY_ATTEMPTED_NO_RETRY_OR_OVERWRITE')
    with claim.open('x', encoding='utf-8') as stream:
        json.dump(dict(status='SCORING_AFTER_EIGHT_PUBLISHED_PREFIX_PACKS', lock_sha256=expected_sha), stream)
    try:
        prefixes, futures = {}, {}
        for task in plan['tasks']:
            entry = task['private_prefix_projection']
            prefixes[task['name']] = legacy.prefix_only(legacy.bound_file(legacy.PRIVATE, entry), entry['sha256'], task['count'])
            futures[task['name']] = legacy.load_future_after_gate(task, prefixes[task['name']], Path(plan['data_root']))
        records, per_cell, domain_rows, unit_rows, scored_sha = [], [], [], [], {}
        identities, max_error, max_interpolation = {}, 0., 0.
        for unit in lock['bindings']['units']:
            identifier, task = unit['unit_id'], unit['task']
            old_unit = plan['old_inner_units'][identifier]
            new_pack = load_npz(private_root / identifier / 'prefix_predictions.npz')
            prefix, future = prefixes[task], futures[task]
            legacy.validate_pack(new_pack, prefix, lock['bindings']['query_positions'])
            mask = future['mask'] & (future['target'].astype(np.float64) * .2 + .8 > .01)
            mask[:, :100] = False
            inner_values = dict(new_pack, target=future['target'], original_target_mask=future['mask'], mask=mask)
            old_inner_values = load_npz(legacy.pack_path(old_unit).parent / 'scored_predictions_labels_masks.npz')
            old_prefix_pack = load_npz(legacy.pack_path(old_unit))
            legacy.validate_pack(old_prefix_pack, prefix, lock['bindings']['query_positions'])
            for key in legacy.PACK_KEYS:
                require(np.array_equal(old_inner_values[key], old_prefix_pack[key]), 'OLD_SCORED_PREDICTION_DIFFERS_FROM_FROZEN_PREFIX')
            source_filename = 'selected_source_val_predictions_labels_masks.npz'
            source_values = {
                'MSE': load_npz(base.PRIVATE / identifier / source_filename),
                'L1': load_npz(Path(plan['source_private_root']) / identifier / source_filename)}
            for phase, arms in (('source_validation', source_values), ('exposed_inner', {'MSE': old_inner_values, 'L1': inner_values})):
                signatures = []
                for arm, values in arms.items():
                    count = len(values['ids'])
                    max_interpolation = max(max_interpolation, metrics.verify_prediction_archive(values, lock['bindings']['query_positions'], count))
                    signatures.append(metrics.cohort_hash(values))
                    summary, rows, _, error = metrics.independent_metrics(values)
                    max_error = max(max_error, error)
                    if phase == 'source_validation':
                        source_public = base.PUBLIC if arm == 'MSE' else Path(plan['source_public_root'])
                        receipt = read(source_public / identifier / 'source_receipt.json')
                        metrics.assert_same(summary, receipt['source_validation'], f'{phase}.{arm}.{identifier}')
                    meta = dict(phase=phase, arm=arm, task=task, seed=unit['seed'], unit_id=identifier)
                    records.append(dict(**meta, summary=summary))
                    per_cell.extend({**meta, **row} for row in rows)
                    for window, item in summary.items():
                        unit_rows.append(dict(**meta, horizon=window, **{k: v for k, v in item.items() if k != 'by_domain'}))
                        domain_rows.extend(dict(**meta, horizon=window, domain=domain, **item_d)
                                           for domain, item_d in item['by_domain'].items())
                require(signatures[0] == signatures[1], 'MSE_L1_COHORT_TARGET_MASK_OR_ANCHOR_CHANGED')
                key = phase + '/' + task
                require(key not in identities or identities[key] == signatures[0], 'SEED_COHORT_OR_SUPPORT_CHANGED')
                identities[key] = signatures[0]
            output_path = private_root / identifier / 'scored_predictions_labels_masks.npz'
            base.save_npz(output_path, **inner_values); scored_sha[identifier] = sha(output_path)
        overall, tasks, seeds = aggregate_records(records)
        paired = paired_improvements(per_cell)
        comparisons = comparison_summary(overall, paired)
        outputs = {'OVERALL.csv': overall, 'TASKS.csv': tasks, 'SEEDS.csv': seeds,
                   'DOMAINS.csv': domain_rows, 'UNITS.csv': unit_rows, 'PAIRED_L1_VS_MSE.csv': paired,
                   'COMPARISONS.csv': comparisons}
        for name, rows in outputs.items():
            metrics.csvwrite(public_root / name, rows)
        metrics.csvwrite(private_root / 'PER_BATTERY_METRICS.csv', per_cell)
        source_completed = read(Path(plan['source_public_root']) / 'SOURCE_COMPLETION.json')
        prefix_calls = sum(checked_prediction(u, expected_sha, private_root, public_root)['model_forward_calls']
                           for u in lock['bindings']['units'])
        report = ['# C-v1 BS_MLP固定损失敏感性结果', '',
                  '只比较既定query MSE与L1，不是新架构、RAW归因或独立域外确认。源验证用于既定选模，已暴露inner只作描述；两个队列分别报告。', '',
                  '|队列|MSE容量比例MAE|L1容量比例MAE|MSE减L1|任务平均逐电池改善比例|',
                  '|---|---:|---:|---:|---:|']
        for row in comparisons:
            if row['horizon'] == 'full':
                display = lambda key: 'NA' if row[key] is None else f"{row[key]:.8f}"
                report.append('|{}|{}|{}|{}|{}|'.format(row['phase'], display('mse_mae'), display('l1_mae'),
                              display('equal_task_equal_domain_mae_reduction'), display('task_mean_improved_fraction')))
        report += ['', '全部8次L1源训练后才生成8个inner前缀预测；8包及远端PCSA屏障核验后统一读未来标签。旧8个MSE模型及已保存inner预测复用，无新增旧臂推理。',
                   '容量为C-v1提供记录代理，非认证RPT健康。τ是记录偏移。全窗口、分任务/域/种子、负预测、支持和水平/残余/交叉项全部保留；RMSE按原逐电池平均。',
                   '种子先同任务内平均风险，不平均预测；电池跨任务重复，改善数不当独立样本，不计算CI或显著性。点query L1也不等于dense等域MAE。',
                   '收益仅支持本预算下的损失敏感性；无收益不证明无信息或需要高级网络。本轮到此停止，不追加loss、seed、网络、outer或恢复旧STOP。', '']
        (public_root / 'RESULTS_REPORT.md').write_text('\n'.join(report), encoding='utf-8', newline='\n')
        result = dict(status='COMPLETE_FIXED_LOSS_SENSITIVITY_DESCRIPTION_STOP', scope=SCOPE, lock_sha256=expected_sha,
                      **publication, overall=overall, comparisons=comparisons,
                      source_validation_packs_recomputed=16, exposed_inner_packs_recomputed=16,
                      new_prefix_prediction_packs=8, reused_mse_inner_packs=8,
                      source_l1_fits_completed=8, reused_mse_source_models=8,
                      source_optimizer_updates=source_completed['optimizer_updates'],
                      source_completed_epochs=source_completed['completed_epochs'],
                      new_inner_model_forward_calls=prefix_calls,
                      new_fits=0, optimizer_updates=0, scoring_model_forward_calls=0, outer_evaluations=0,
                      maximum_window_MSE_identity_error=max_error,
                      maximum_independent_interpolation_absolute_difference=max_interpolation,
                      aggregation='battery_then_domain_then_seed_within_task_then_equal_tasks_no_ensemble_or_CI',
                      metric_implementation='reuse_frozen_source_finalizer.independent_metrics_not_third_independent_scorer',
                      labels='existing_C_v1_capacity_proxy_not_RPT_SOH',
                      cohort_and_support_sha256=identities, scored_prediction_pack_sha256=scored_sha,
                      private_per_battery_sha256=sha(private_root / 'PER_BATTERY_METRICS.csv'),
                      public_output_sha256={name: sha(public_root / name) for name in (*outputs, 'RESULTS_REPORT.md')},
                      interpretation='fixed_query_loss_sensitivity_not_architecture_or_RAW_or_causal_proof', next_training_authorized=False)
        write(public_root / 'RESULTS.json', result)
        write(public_root / 'RECOMPUTATION.json', dict(status='PASS', scope=SCOPE, lock_sha256=expected_sha,
              scored_result_sha256=sha(public_root / 'RESULTS.json'), saved_prediction_packs_recomputed=32,
              new_fits=0, new_model_forwards=0, optimizer_updates=0, outer_evaluations=0,
              independent_algorithm='frozen_source_finalizer_NumPy_formulas_not_independent_label_generation'))
        write(private_root / 'SCORING_DONE.json', dict(status=result['status'], result_sha256=sha(public_root / 'RESULTS.json'),
              recomputation_sha256=sha(public_root / 'RECOMPUTATION.json')))
        return dict(status=result['status'], new_fits=0, optimizer_updates=0, scoring_model_forward_calls=0)
    except BaseException as error:
        write(private_root / 'SCORING_FAILED.json', dict(status='FAILED_NO_RETRY', error_type=type(error).__name__, message=str(error)))
        write(public_root / 'SCORING_FAILED.json', dict(status='FAILED_NO_RETRY', error_type=type(error).__name__,
              new_fits=0, optimizer_updates=0, outer_evaluations=0))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'predict-one', 'verify-prefix-complete', 'score-all'))
    parser.add_argument('--source-lock-sha'); parser.add_argument('--expected-lock-sha')
    parser.add_argument('--unit'); parser.add_argument('--barrier-published-sha')
    parser.add_argument('--private-root', type=Path, default=PRIVATE); parser.add_argument('--public-root', type=Path, default=PUBLIC)
    args = parser.parse_args(); torch.set_num_threads(1)
    if args.command == 'prepare':
        result = prepare(args.source_lock_sha, args.private_root, args.public_root)
    elif args.command == 'predict-one':
        result = predict_one(args.unit, args.expected_lock_sha, args.private_root, args.public_root)
    elif args.command == 'verify-prefix-complete':
        lock, _, _ = verify_lock(args.expected_lock_sha, args.private_root, args.public_root)
        require(seal_predictions(lock, args.expected_lock_sha, args.private_root, args.public_root), 'EIGHT_PREFIX_PACKS_NOT_COMPLETE')
        result = read(args.public_root / 'PREDICTION_COMPLETION.json')
    else:
        result = score_all(args.expected_lock_sha, args.barrier_published_sha, args.private_root, args.public_root)
    print(json.dumps(base.clean(result), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
