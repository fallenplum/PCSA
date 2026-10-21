"""Locked calendar strong baselines; no test access or architecture claim."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Process-local settings precede numeric-library imports for direct CLI launches.
for _thread_variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_variable] = '1'
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info

# Also cover callers that imported BLAS before this module.
_THREAD_LIMITER = threadpool_limits(limits=1)
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.autonomous_research_20261020 import calendar_baseline_data as data
from scripts.autonomous_research_20261020 import calendar_baseline_models as models
PRIVATE = ROOT / '.cache/autonomous_research_20261020/calendar_strong_baseline_v1'
PUBLIC = ROOT / 'results/autonomous_research_20261020/calendar_strong_baseline_v1'
PROTOCOL = ROOT / 'report/autonomous_research_20261020/calendar_strong_baseline_v1/PROTOCOL.md'
METHOD = ROOT / 'report/autonomous_research_20261020/calendar_provided_product_v1/BASELINE_METHOD_CONTRACT_DRAFT.md'
SELF = Path(__file__).resolve()
TEST = ROOT / 'tests/test_calendar_baseline_execution.py'
LOCAL = ('HOLD', 'LINEAR', 'SQRT', 'POWER')
SCOPE = 'CALENDAR_FOUR_PROVIDED_RATIOS_SAME_CONDITION_STRONG_BASELINES_V1'
ENVIRONMENT = {'python': '3.11.14', 'numpy': '1.26.4', 'scipy': '1.11.4',
               'scikit-learn': '1.7.2', 'torch': '2.4.1+cu121', 'threadpoolctl': '3.6.0'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def sha(path):
    return data.sha(path)


def units():
    rows = [dict(unit_id=arm, arm=arm, seed=None, kind='LOCAL') for arm in LOCAL]
    rows += [dict(unit_id=arm, arm=arm, seed=None, kind='SHARED') for arm in ('POOLED_TREND', 'BLOCK_GP')]
    rows += [dict(unit_id=f'{arm}__seed{seed}', arm=arm, seed=seed, kind='SHARED')
             for arm in ('ET', 'MLP') for seed in (42, 3407)]
    return rows


def spec(identifier):
    matches = [u for u in units() if u['unit_id'] == identifier]
    require(len(matches) == 1, 'EXACT_REGISTERED_BASELINE_UNIT_REQUIRED')
    return matches[0]


def identity():
    paths = [SELF, TEST, HERE / 'calendar_baseline_data.py', HERE / 'calendar_baseline_metrics.py',
             HERE / 'calendar_baseline_models.py', ROOT / 'tests/test_calendar_baseline_data_metrics.py',
             ROOT / 'tests/test_calendar_baseline_models.py', HERE / 'score_calendar_strong_baselines.py',
             ROOT / 'tests/test_score_calendar_strong_baselines.py', PROTOCOL, METHOD]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def runtime():
    return {'python': platform.python_version(), **{p: importlib.metadata.version(p) for p in ENVIRONMENT if p != 'python'}}


def thread_receipt():
    pools = threadpool_info()
    require(torch.get_num_threads() == 1 and all(p['num_threads'] == 1 for p in pools), 'SINGLE_NUMERIC_THREAD_REQUIRED')
    return [dict(internal_api=p.get('internal_api'), prefix=p.get('prefix'), num_threads=p['num_threads']) for p in pools]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def reviewed_commit():
    commit = git('rev-parse', 'HEAD').decode().strip()
    for name in identity():
        require(git('rev-parse', f'{commit}:{name}').strip() == git('hash-object', '--path', name, name).strip(),
                'COMMIT_REVIEWED_BASELINE_IMPLEMENTATION_BEFORE_PREPARE')
    return commit


def locations(private_root, public_root):
    require(Path(private_root).resolve().is_relative_to((ROOT / '.cache').resolve()), 'PRIVATE_BASELINE_NAMESPACE')
    require(Path(public_root).resolve().is_relative_to((ROOT / 'results/autonomous_research_20261020').resolve()),
            'PUBLIC_BASELINE_NAMESPACE')


def cache_prefixes(path, prefixes):
    np.savez_compressed(path, uid=np.asarray([p.uid for p in prefixes]),
                        role=np.asarray([p.role for p in prefixes]), q=np.stack([p.q_ratio for p in prefixes]),
                        days=np.stack([p.elapsed_days for p in prefixes]),
                        condition=np.asarray([p.condition for p in prefixes]),
                        cell_type=np.asarray([p.cell_type for p in prefixes]),
                        soc=np.asarray([p.soc for p in prefixes]), temperature=np.asarray([p.temperature for p in prefixes]))


def load_prefix_cache(path):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {'uid', 'role', 'q', 'days', 'condition', 'cell_type', 'soc', 'temperature'},
                'PREFIX_CACHE_EXACT_KEYS')
        rows = [data.PrefixRecord(str(uid), tuple(z['condition'][i]), str(z['role'][i]), z['q'][i].copy(),
                                  z['days'][i].copy(), str(z['cell_type'][i]), float(z['soc'][i]),
                                  float(z['temperature'][i])) for i, uid in enumerate(z['uid'])]
    for row in rows:
        data.validate_prefix(row)
    require(len({p.uid for p in rows}) == len(rows), 'DUPLICATE_PREFIX_CACHE')
    return rows


def prepare(private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    locations(private_root, public_root)
    require(not private_root.exists() and not public_root.exists(), 'BASELINE_PREPARATION_ALREADY_ATTEMPTED')
    require(runtime() == ENVIRONMENT, 'FROZEN_BASELINE_RUNTIME_REQUIRED')
    pools = thread_receipt()
    commit, code = reviewed_commit(), identity()
    source = data.bind_source()
    train, validation = data.load_prefixes(source, 'train'), data.load_prefixes(source, 'val')
    require((len(train), len(validation)) == (120, 41), 'ALL_161_ELIGIBLE_PREFIXES_REQUIRED')
    scaler = data.fit_prefix_scaler(train)
    require(scaler.fitted_prefixes == 120, 'ALL_120_TRAIN_PREFIXES_SCALE_WITHOUT_FUTURE_FILTER')
    require(all(e['decoded_artifact'] == 'INPUT.json' for e in source.access_log), 'PREPARE_MUST_NOT_DECODE_TARGETS')
    private_root.mkdir(parents=True); public_root.mkdir(parents=True)
    write(private_root / 'PREPARE_CLAIM.json', {'status': 'PREFIX_ONLY_PREPARATION_ONCE', 'fits': 0})
    cache_prefixes(private_root / 'prefixes.npz', train + validation)
    write(private_root / 'scaler.json', scaler.to_dict())
    write(private_root / 'PREPARE_ACCESS.json', source.access_log)
    common = dict(status='FROZEN_READY_CALENDAR_BASELINES', scope=SCOPE, units=units(), code_sha256=code,
                  reviewed_implementation_commit=commit, environment=ENVIRONMENT, source_binding=source.source_binding,
                  numeric_thread_pools=pools,
                  prefix_pack_sha256=sha(private_root / 'prefixes.npz'), scaler_sha256=sha(private_root / 'scaler.json'),
                  eligible_train_prefixes=120, eligible_validation_prefixes=41, fixed_grid_days=[0, 7305],
                  budget=dict(local_parameter_estimates=483, hold_contexts=161, shared_parameter_fits=6,
                              GP_posterior_blocks=36, neural_fits=2, tree_fits=2,
                              debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_fit_retries=0),
                  checkpoint_roundtrip_tolerance=dict(MLP=1e-5, other=1e-10), test_accesses=0,
                  qualification_is_not_online_clock_certification=True,
                  validation_labels_used_for_neural_checkpoint_selection=True,
                  prediction_barrier_is_not_label_blinding=True)
    private = dict(common, canonical_condition_aliases={p.uid: f"G{source.registry[p.uid]['condition_index']:03d}"
                                                       for p in train + validation})
    write(private_root / 'LOCK.json', private)
    write(public_root / 'EXECUTION_LOCK.json', dict(common, private_lock_sha256=sha(private_root / 'LOCK.json')))
    return dict(status=common['status'], lock_sha256=sha(public_root / 'EXECUTION_LOCK.json'),
                prefix_decodes=161, target_decodes=0, model_fits=0, optimizer_updates=0)


def verify_lock(expected_sha, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    locations(private_root, public_root)
    require(expected_sha and sha(public_root / 'EXECUTION_LOCK.json') == expected_sha, 'EXPECTED_PUBLISHED_BASELINE_LOCK_REQUIRED')
    public, private = read(public_root / 'EXECUTION_LOCK.json'), read(private_root / 'LOCK.json')
    require(public['scope'] == private['scope'] == SCOPE and public['status'] == 'FROZEN_READY_CALENDAR_BASELINES', 'BASELINE_SCOPE_CHANGED')
    require(public['private_lock_sha256'] == sha(private_root / 'LOCK.json'), 'PRIVATE_BASELINE_LOCK_CHANGED')
    require(all(public[k] == v for k, v in private.items() if k != 'canonical_condition_aliases'), 'PUBLIC_PRIVATE_BASELINE_LOCK_CHANGED')
    require(public['units'] == units() and public['code_sha256'] == identity() and runtime() == ENVIRONMENT,
            'FROZEN_BASELINE_CODE_MATRIX_OR_RUNTIME_CHANGED')
    require(public['numeric_thread_pools'] == thread_receipt(), 'FROZEN_NUMERIC_THREAD_POOLS_CHANGED')
    require(sha(private_root / 'prefixes.npz') == public['prefix_pack_sha256']
            and sha(private_root / 'scaler.json') == public['scaler_sha256'], 'PREFIX_CACHE_OR_SCALER_CHANGED')
    source = data.bind_source()
    require(source.source_binding == public['source_binding'], 'QUALIFIED_SOURCE_BINDING_CHANGED')
    prefixes = load_prefix_cache(private_root / 'prefixes.npz')
    require(sum(p.role == 'train' for p in prefixes) == 120 and sum(p.role == 'val' for p in prefixes) == 41,
            'PREFIX_CACHE_ROLES_CHANGED')
    return public, private, source, prefixes, data.PrefixScaler.from_dict(read(private_root / 'scaler.json'))


def artifact_manifest(directory):
    return {p.relative_to(directory).as_posix(): sha(p) for p in sorted(Path(directory).rglob('*'))
            if p.is_file() and p.name != 'ARTIFACTS.json'}


def checked_receipt(identifier, lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    unit = spec(identifier); directory = Path(private_root) / identifier
    receipt = read(Path(public_root) / identifier / 'receipt.json')
    require(receipt.get('status') == 'COMPLETE' and receipt.get('unit') == unit
            and receipt.get('lock_sha256') == lock_sha, 'INCOMPLETE_STALE_OR_FAILED_UNIT_NO_RETRY')
    manifest = read(directory / 'ARTIFACTS.json')
    require(sha(directory / 'ARTIFACTS.json') == receipt['private_artifact_manifest_sha256'], 'PRIVATE_MANIFEST_CHANGED')
    require(manifest == artifact_manifest(directory), 'PRIVATE_BASELINE_ARTIFACT_CHANGED')
    required = {'CLAIM.json', 'CONSUMPTION.json', 'PROGRESS.json', 'RESTORATION.json',
                'ACCESS_LOG.json', 'prefix_grid_predictions.npz'}
    if unit['kind'] == 'SHARED':
        required.add('HISTORY.json')
    require(required.issubset(manifest) and any(n.startswith('model/') for n in manifest), 'COMPLETE_MODEL_GRID_ARTIFACTS_REQUIRED')
    require(manifest['prefix_grid_predictions.npz'] == receipt['prediction_pack_sha256'], 'PREDICTION_RECEIPT_CHANGED')
    replay = read(directory / 'RESTORATION.json')
    require(replay['status'] == 'PASS' and replay['max_absolute_difference'] <= replay['tolerance']
            and replay['max_absolute_difference'] == receipt['checkpoint_restoration_max_absolute_difference'],
            'COMPLETE_CHECKPOINT_RESTORATION_REQUIRED')
    return receipt


def begin_unit(unit, lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    if (public_root / unit['unit_id'] / 'receipt.json').exists():
        return private_root / unit['unit_id'], checked_receipt(unit['unit_id'], lock_sha, private_root, public_root)
    directory = private_root / unit['unit_id']
    require(not directory.exists(), 'INTERRUPTED_FORMAL_BASELINE_NO_RETRY')
    directory.mkdir(parents=True)
    with (directory / 'CLAIM.json').open('x', encoding='utf-8') as stream:
        json.dump({'unit': unit, 'lock_sha256': lock_sha, 'formal_execution_attempts': 1}, stream)
    write(public_root / unit['unit_id'] / 'receipt.json', dict(status='RUNNING', unit=unit, lock_sha256=lock_sha))
    return directory, None


def train_one(identifier, lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    lock, _, source, prefixes, scaler = verify_lock(lock_sha, private_root, public_root)
    unit = spec(identifier); directory, prior = begin_unit(unit, lock_sha, private_root, public_root)
    if prior:
        return prior
    torch.set_num_threads(1)
    began = time.monotonic()
    train, validation = [p for p in prefixes if p.role == 'train'], [p for p in prefixes if p.role == 'val']
    progress = dict(formal_execution_attempts=1, local_calls_started=0, local_calls_completed=0, shared_calls_started=0)

    def callback(payload):
        event = payload.get('event', 'UNSPECIFIED')
        if 'consumption' in payload:
            progress['model_consumption'] = clean(payload['consumption'])
        progress['last_event'] = event
        write(directory / 'PROGRESS.json', progress)
        if event == 'checkpoint' or any(k in payload for k in ('state', 'optimizer', 'selected', 'rng', 'RNG')):
            torch.save(payload, directory / 'training_checkpoint.pt')

    try:
        if unit['kind'] == 'LOCAL':
            prediction_rows, restored_rows = [], []
            consumptions = []
            for prefix in prefixes:
                progress['local_calls_started'] += 1; callback({'event': 'local_start'})
                fitted = models.fit_local(unit['arm'], prefix, progress_callback=callback)
                state_dir = directory / 'model' / prefix.uid
                models.save_model(fitted, state_dir, scaler_sha256=lock['scaler_sha256'])
                prediction_rows.append(models.predict_grid(fitted, [prefix], scaler)[0])
                fresh = models.load_model(state_dir)
                restored_rows.append(models.predict_grid(fresh, [prefix], scaler)[0])
                consumptions.append(clean(fitted.consumption))
                progress['local_calls_completed'] += 1; callback({'event': 'local_complete'})
            prediction, restored = np.stack(prediction_rows), np.stack(restored_rows)
            require(sum(c['fits_completed'] for c in consumptions) == (0 if unit['arm'] == 'HOLD' else 161)
                    and all(c['completed_updates'] == 0 for c in consumptions), 'LOCAL_PARAMETER_FIT_BUDGET_OR_UPDATE_CHANGED')
            write(directory / 'CONSUMPTION.json', consumptions)
            consumption = dict(local_contexts=161, local_parameter_estimates=0 if unit['arm'] == 'HOLD' else 161,
                               shared_parameter_fits=0, optimizer_updates=0)
        else:
            train_targets = data.load_train_targets(source, train)
            val_data = None
            if unit['arm'] == 'MLP':
                val_targets = data.load_validation_targets(source, validation, purpose='source_validation_checkpoint_selection')
                val_data = validation, val_targets
            mean = None
            if unit['arm'] == 'BLOCK_GP':
                checked_receipt('POOLED_TREND', lock_sha, private_root, public_root)
                mean = models.load_model(Path(private_root) / 'POOLED_TREND' / 'model')
            progress['shared_calls_started'] += 1; callback({'event': 'shared_start'})
            fitted = models.fit_shared(unit['arm'], unit['seed'], train, train_targets, scaler,
                                       validation=val_data, mean_state=mean, progress_callback=callback)
            require(fitted.consumption['fits_completed'] == 1, 'ONE_COMPLETED_SHARED_FIT_REQUIRED')
            if unit['arm'] == 'BLOCK_GP':
                require(fitted.consumption['posterior_blocks'] == 36, 'ALL_36_EXACT_GP_BLOCKS_REQUIRED')
            models.save_model(fitted, directory / 'model', scaler_sha256=lock['scaler_sha256'])
            write(directory / 'HISTORY.json', fitted.history)
            write(directory / 'CONSUMPTION.json', fitted.consumption)
            prediction = models.predict_grid(fitted, prefixes, scaler)
            fresh = models.load_model(directory / 'model')
            restored = models.predict_grid(fresh, prefixes, scaler)
            consumption = clean(fitted.consumption)
        prediction, restored = np.asarray(prediction, np.float64), np.asarray(restored, np.float64)
        require(prediction.shape == restored.shape == (161, 7306), 'ALL_161_FIXED_GRID_PREDICTIONS_REQUIRED')
        require(np.isfinite(prediction).all() and np.isfinite(restored).all(), 'NONFINITE_FIXED_GRID_PREDICTION')
        require(np.array_equal(prediction[:, 0], np.asarray([p.q_ratio[-1] for p in prefixes])), 'ANCHOR_MUST_BE_EXACTLY_ONCE')
        difference = float(np.max(np.abs(prediction - restored)))
        tolerance = lock['checkpoint_roundtrip_tolerance']['MLP' if unit['arm'] == 'MLP' else 'other']
        require(difference <= tolerance, 'SAVED_MODEL_RESTORATION_DIFFERS')
        np.savez_compressed(directory / 'prefix_grid_predictions.npz', prediction=prediction,
                            uids=np.asarray([p.uid for p in prefixes]), roles=np.asarray([p.role for p in prefixes]),
                            grid_days=data.GRID_DAYS, anchors=np.asarray([p.q_ratio[-1] for p in prefixes]))
        write(directory / 'RESTORATION.json', dict(status='PASS', max_absolute_difference=difference,
              tolerance=tolerance, limitation='same_model_implementation_saved_state_replay_not_independent_algorithm'))
        write(directory / 'ACCESS_LOG.json', source.access_log)
        callback({'event': 'complete'})
        write(directory / 'ARTIFACTS.json', artifact_manifest(directory))
        receipt = dict(status='COMPLETE', scope=SCOPE, unit=unit, lock_sha256=lock_sha,
                       formal_execution_attempts=1, consumption=consumption, prefix_prediction_cells=161,
                       train_prefix_cells=120, validation_prefix_cells=41, grid_points_per_cell=7306,
                       prediction_pack_sha256=sha(directory / 'prefix_grid_predictions.npz'),
                       private_artifact_manifest_sha256=sha(directory / 'ARTIFACTS.json'),
                       checkpoint_restoration_max_absolute_difference=difference,
                       checkpoint_restoration_tolerance=tolerance, test_or_pending_accesses=0,
                       saved_state_prediction_api_calls=322 if unit['kind'] == 'LOCAL' else 2,
                       final_comparative_scoring_calls=0, automatic_fit_retries=0,
                       validation_label_accesses=sum(e['role'] == 'val' and e['decoded_artifact'] == 'TARGETS.json' for e in source.access_log),
                       seconds=time.monotonic() - began)
        write(Path(public_root) / identifier / 'receipt.json', receipt)
        return checked_receipt(identifier, lock_sha, private_root, public_root)
    except BaseException as error:
        write(directory / 'FAILURE.json', dict(error_type=type(error).__name__, message=str(error), progress=progress))
        write(Path(public_root) / identifier / 'receipt.json', dict(status='FAILED_NO_RETRY', unit=unit,
              lock_sha256=lock_sha, error_type=type(error).__name__, progress=progress,
              automatic_fit_retries=0, test_or_pending_accesses=0))
        raise


def complete(lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    verify_lock(lock_sha, private_root, public_root)
    receipts = [checked_receipt(u['unit_id'], lock_sha, private_root, public_root) for u in units()]
    out = dict(status='ALL_TEN_BASELINE_UNITS_AND_FIXED_GRIDS_FROZEN', scope=SCOPE, lock_sha256=lock_sha,
               units=10, parameter_fit_budget=dict(local=483, shared=6), test_or_pending_accesses=0,
               final_comparative_scoring_calls=0, validation_labels_already_used_for_neural_selection=True,
               barrier_does_not_mean_label_blind=True,
               receipt_sha256={r['unit']['unit_id']: sha(Path(public_root) / r['unit']['unit_id'] / 'receipt.json') for r in receipts},
               prediction_pack_sha256={r['unit']['unit_id']: r['prediction_pack_sha256'] for r in receipts})
    path = Path(public_root) / 'PREDICTION_COMPLETION.json'
    require(not path.exists() or read(path) == out, 'FROZEN_BASELINE_BARRIER_CHANGED')
    write(path, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare', action='store_true'); g.add_argument('--train-one', choices=[u['unit_id'] for u in units()])
    g.add_argument('--verify-complete', action='store_true')
    p.add_argument('--expected-lock-sha'); a = p.parse_args()
    if a.prepare:
        out = prepare()
    elif a.train_one:
        out = train_one(a.train_one, a.expected_lock_sha)
    else:
        out = complete(a.expected_lock_sha)
    print(json.dumps(clean(out), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
