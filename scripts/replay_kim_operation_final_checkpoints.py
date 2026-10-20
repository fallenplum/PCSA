"""Persisted-scaler + persisted-final-model replay after the 36-grid barrier.

No fitting/scaler fitting/optimizer and no TARGETS file access. This is an
end-to-end saved-artifact replay using the frozen feature/model implementation,
not an independent implementation of those architectures or training process.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ATOL, RTOL = 1e-10, 1e-9
INPUT_KEYS = ('q_history', 'q_mask', 'di', 'di_mask', 'past_plan', 'future_plan')
REMOTE, BRANCH = 'https://github.com/fallenplum/PCSA.git', 'codex/autonomous-research-20261020'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def safe(root, relative):
    root, p = Path(root).resolve(), Path(relative)
    if p.is_absolute() or not relative or '..' in p.parts or any(':' in part for part in p.parts):
        raise ValueError('UNSAFE_ARTIFACT_RELATIVE_PATH')
    if any(part.upper().startswith('TARGET') for part in p.parts):
        raise ValueError('TARGET_FILE_ACCESS_FORBIDDEN')
    result = (root/p).resolve()
    if not result.is_relative_to(root):
        raise ValueError('ARTIFACT_ESCAPES_ROOT')
    return result


def registered_units():
    settings = [('RIDGE',2024),('ET',2024),('MLP',42),('MLP',3407),('GRU',42),('GRU',3407)]
    result = []
    for fold in range(3):
        for information in ('H','HDI'):
            for family, seed in settings:
                result.append(dict(unit=f'U{len(result)+1:03d}', fold=fold, information=information,
                    family=family, seed=seed, expected_fits={'RIDGE':7,'ET':5,'MLP':3,'GRU':3}[family]))
    return result


def audit_barrier(private_root, public_root):
    """Metadata/hash gate for all 36 units. Never use runner.verified_lock (TARGETS)."""
    private_root, public_root = Path(private_root), Path(public_root)
    lock_path, public_lock_path = private_root/'LOCK.json', public_root/'EXECUTION_LOCK.json'
    freeze_path, attest_path = public_root/'PREDICTION_FREEZE.json', public_root/'PUBLICATION_ATTESTATION.json'
    lock, public_lock, freeze, attest = map(read, (lock_path, public_lock_path, freeze_path, attest_path))
    if (public_lock.get('private_lock_sha256') != sha(lock_path)
            or freeze.get('private_lock_sha256') != sha(lock_path)
            or freeze.get('public_execution_lock_sha256') != sha(public_lock_path)
            or freeze.get('status') != 'ALL_36_GRIDS_FROZEN_NOT_SCORED'
            or freeze.get('completed_final_units') != 36 or freeze.get('completed_shared_fits') != 144):
        raise ValueError('ALL_36_FROZEN_UNITS_REQUIRED')
    commit = attest.get('barrier_commit')
    if (attest.get('schema') != 'KIM_SOURCE_PREDICTION_PUBLICATION_V1'
            or attest.get('status') != 'VERIFIED_BARRIER_PUBLICATION'
            or attest.get('remote_url') != REMOTE or attest.get('branch') != BRANCH
            or not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}', commit)
            or attest.get('verified_remote_head_at_barrier') != commit
            or attest.get('prediction_freeze_sha256') != sha(freeze_path)
            or attest.get('execution_lock_sha256') != sha(public_lock_path)):
        raise ValueError('PUBLISHED_BARRIER_ATTESTATION_MISMATCH')
    units = registered_units()
    if lock.get('units') != units or public_lock.get('units') != units:
        raise ValueError('REGISTERED_36_UNIT_LIST_DRIFT')
    identity = lock.get('identity', {})
    if not {'scripts/kim_operation_baseline_core.py','scripts/kim_operation_training.py'}.issubset(identity):
        raise ValueError('FROZEN_CORE_IDENTITY_MISSING')
    for relative, expected in identity.items():
        if sha(safe(REPO, relative)) != expected:
            raise ValueError('FROZEN_EXECUTION_IMPLEMENTATION_DRIFT')
    cases = lock['cases']
    if (len(cases) != 72 or len({c['uid'] for c in cases}) != 72
            or Counter(c['fold'] for c in cases) != {0:24,1:24,2:24}):
        raise ValueError('SOURCE_CASE_ROLE_METADATA_DRIFT')
    product_root = Path(lock['product_root'])
    if (sha(product_root/'CASES.json') != lock['cases_sha256']
            or sha(product_root/'PRODUCTS_COMPLETION.json') != lock['completion_sha256']):
        raise ValueError('SOURCE_PRODUCT_METADATA_DRIFT')
    contexts = []
    for unit in units:
        name = unit['unit']
        directory = private_root/'units'/name
        done_path, receipt_path = directory/'DONE.json', public_root/'units'/(name+'.json')
        done, receipt = read(done_path), read(receipt_path)
        if (done.get('status') != 'COMPLETE' or receipt.get('status') != 'COMPLETE'
                or done.get('unit_spec') != unit or receipt.get('unit_spec') != unit
                or done.get('private_lock_sha256') != sha(lock_path)
                or receipt.get('private_done_sha256') != sha(done_path)
                or done.get('completed_shared_fits') != unit['expected_fits']
                or done.get('heldout_target_decodes') != 0
                or freeze['unit_receipt_sha256'].get(name) != sha(receipt_path)):
            raise ValueError('FINAL_UNIT_RECEIPT_IDENTITY')
        model_file = 'MODEL.pt' if unit['family'] in ('MLP','GRU') else 'MODEL.joblib'
        required = ['HELDOUT_CASES.json','PREDICTIONS.npz','fits/FINAL/FIT_DONE.json',
                    'fits/FINAL/SCALER.json','fits/FINAL/PREDICTIONS.npz','fits/FINAL/'+model_file]
        artifacts = {}
        for relative in required:
            path = safe(directory, relative)
            actual = sha(path)
            if done.get('artifacts', {}).get(relative) != actual:
                raise ValueError('FINAL_ARTIFACT_HASH_MISMATCH')
            artifacts[relative] = actual
        if (receipt.get('predictions_sha256') != artifacts['PREDICTIONS.npz']
                or freeze['grid_sha256'].get(name) != artifacts['PREDICTIONS.npz']):
            raise ValueError('PUBLISHED_GRID_HASH_MISMATCH')
        final_done = read(directory/'fits/FINAL/FIT_DONE.json')
        if (any(final_done.get(k) != unit[k] for k in ('family','information','seed'))
                or final_done.get('fitting_cells') != 48
                or any(final_done.get(k) != 1 for k in ('scaler_fits','shared_predictor_fit_attempts','completed_shared_predictor_fits'))):
            raise ValueError('FINAL_FIT_METADATA_IDENTITY')
        for filename in ('SCALER.json','PREDICTIONS.npz',model_file):
            if final_done.get('artifacts', {}).get(filename) != artifacts['fits/FINAL/'+filename]:
                raise ValueError('FINAL_FIT_ARTIFACT_BINDING')
        held = [c for c in cases if c['fold'] == unit['fold']]
        expected_held = [{k:c[k] for k in ('uid','group','first_category','fold','rep','order')} for c in held]
        if read(directory/'HELDOUT_CASES.json') != expected_held:
            raise ValueError('HELDOUT_INPUT_IDENTITY_OR_ORDER_DRIFT')
        # Verify only input bytes. target_path/target_sha256 are never dereferenced.
        for case in held:
            if sha(safe(product_root, case['prefix_input_path'])) != case['input_sha256']:
                raise ValueError('HELDOUT_INPUT_PRODUCT_HASH_MISMATCH')
        contexts.append(dict(unit=unit, directory=directory, model_file=model_file,
            held=held, fitting_ids=[c['uid'] for c in cases if c['fold'] != unit['fold']],
            artifacts=artifacts, done_sha256=sha(done_path), receipt_sha256=sha(receipt_path),
            selected_epoch=final_done.get('best_epoch')))
    binding = dict(private_lock_sha256=sha(lock_path), public_execution_lock_sha256=sha(public_lock_path),
        prediction_freeze_sha256=sha(freeze_path), publication_attestation_sha256=sha(attest_path),
        barrier_commit=commit)
    return product_root, contexts, binding


def load_cached_inputs(cases, product_root):
    import kim_operation_baseline_core as core
    arrays = {k:[] for k in INPUT_KEYS}
    for case in cases:
        path = safe(product_root, case['prefix_input_path'])
        if sha(path) != case['input_sha256']:
            raise ValueError('INPUT_HASH_DRIFT_AT_REPLAY')
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(INPUT_KEYS):
                raise ValueError('INPUTS_MUST_EXCLUDE_TARGETS')
            for key in INPUT_KEYS:
                value = np.asarray(saved[key])
                if value.shape[:1] != (1,):
                    raise ValueError('EXPECTED_ONE_CELL_PER_INPUT_PRODUCT')
                arrays[key].append(value)
    return core.PrefixInputs(**{k:np.concatenate(v) for k,v in arrays.items()})


def restore_predict(context, inputs):
    """Exactly one predictor call, with a fresh persisted scaler and model."""
    import joblib
    import torch
    from threadpoolctl import threadpool_limits
    import kim_operation_baseline_core as core
    unit, directory = context['unit'], context['directory']/'fits/FINAL'
    torch.set_num_threads(1)
    scaler = core.PrefixScaler.from_dict(read(directory/'SCALER.json'))
    membership = hashlib.sha256(json.dumps(sorted(context['fitting_ids']), ensure_ascii=False,
        separators=(',',':')).encode('utf-8')).hexdigest()
    if scaler.n_fit_cells_ != 48 or scaler.fit_cell_ids_sha256_ != membership:
        raise ValueError('RESTORED_SCALER_FITTING_MEMBERSHIP_DRIFT')
    static = scaler.transform_static(inputs, information=unit['information'])
    anchor = core.anchor_scaled(inputs)
    with threadpool_limits(limits=1):
        if unit['family'] in ('MLP','GRU'):
            checkpoint = torch.load(directory/'MODEL.pt', map_location='cpu', weights_only=True)
            if (checkpoint.get('family') != unit['family'] or checkpoint.get('seed') != unit['seed']
                    or checkpoint.get('epoch') != context['selected_epoch']):
                raise ValueError('RESTORED_NEURAL_CHECKPOINT_METADATA')
            model = core.build_model(unit['family'], seed=unit['seed']).cpu()
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            model.eval()
            with torch.inference_mode():
                output = model(torch.tensor(static, dtype=torch.float32),
                    torch.tensor(inputs.future_plan, dtype=torch.long), torch.tensor(anchor, dtype=torch.float32))
            # Match training: cast the float32 output before the Ah multiplication.
            prediction = output.detach().cpu().numpy().astype(np.float64)*3.2
        else:
            builder = core.build_ridge_features if unit['family'] == 'RIDGE' else core.build_query_features
            features = np.asarray(builder(static, inputs.future_plan), dtype=np.float64)
            model = joblib.load(directory/'MODEL.joblib')
            residual = model.predict(features.reshape(-1,features.shape[-1])).reshape(24,20)
            prediction = (np.asarray(anchor,dtype=np.float64)[:,None]+residual)*3.2
    if prediction.shape != (24,20) or not np.isfinite(prediction).all():
        raise ValueError('RESTORED_PREDICTION_SHAPE_OR_VALUE')
    return prediction


def load_grid(path):
    with np.load(path, allow_pickle=False) as grid:
        if set(grid.files) != {'prediction_Ah'}:
            raise ValueError('PREDICTION_FILE_MUST_EXCLUDE_TARGETS')
        result = np.asarray(grid['prediction_Ah'],dtype=np.float64)
    if result.shape != (24,20) or not np.isfinite(result).all():
        raise ValueError('PREDICTION_GRID_SHAPE_OR_VALUE')
    return result


def compare(prediction, reference):
    if prediction.shape != reference.shape or not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise ValueError('NONFINITE_OR_INCOMPATIBLE_REPLAY_GRID')
    difference = np.abs(prediction-reference)
    return dict(passed=bool(np.allclose(prediction,reference,atol=ATOL,rtol=RTOL,equal_nan=False)),
        exact_equal=bool(np.array_equal(prediction,reference)), maximum_absolute_difference=float(difference.max()),
        maximum_tolerance_ratio=float(np.max(difference/(ATOL+RTOL*np.abs(reference)))))


def run_replay(private_root, public_root, replay_private, replay_public):
    # This gate completes before any INPUTS decoding, checkpoint load or predict.
    product_root, contexts, binding = audit_barrier(private_root, public_root)
    replay_private, replay_public = Path(replay_private), Path(replay_public)
    if replay_public.exists():
        raise FileExistsError('REPLAY_PUBLIC_OUTPUT_ALREADY_EXISTS')
    replay_private.mkdir(parents=True,exist_ok=True)
    replay_public.parent.mkdir(parents=True,exist_ok=True)
    write_new(replay_private/'CLAIM.json', dict(single_attempt=True,script_sha256=sha(__file__),**binding))
    rows = []
    restore_attempts = successful_predictor_calls = 0
    name, stage = None, 'BEFORE_FIRST_UNIT'
    try:
        for context in contexts:
            name = context['unit']['unit']
            stage = 'LOAD_CACHED_INPUTS'
            destination = replay_private/name
            destination.mkdir()
            inputs = load_cached_inputs(context['held'],product_root)
            stage = 'RESTORE_PERSISTED_SCALER_AND_MODEL'
            restore_attempts += 1
            prediction = restore_predict(context,inputs)
            successful_predictor_calls += 1
            stage = 'COMPARE_BOTH_FROZEN_GRIDS'
            final_reference = load_grid(context['directory']/'fits/FINAL/PREDICTIONS.npz')
            unit_reference = load_grid(context['directory']/'PREDICTIONS.npz')
            final_check, unit_check = compare(prediction,final_reference), compare(prediction,unit_reference)
            if not np.array_equal(final_reference,unit_reference):
                raise ValueError('FINAL_AND_UNIT_FROZEN_GRIDS_DISAGREE')
            np.savez_compressed(destination/'REPLAY_PREDICTIONS.npz',prediction_Ah=prediction)
            receipt = dict(unit_spec=context['unit'],final_grid_comparison=final_check,
                unit_grid_comparison=unit_check,artifact_sha256=context['artifacts'],
                unit_done_sha256=context['done_sha256'],public_unit_receipt_sha256=context['receipt_sha256'],
                heldout_case_uids=[c['uid'] for c in context['held']],
                input_product_sha256={c['uid']:c['input_sha256'] for c in context['held']},
                replay_grid_sha256=sha(destination/'REPLAY_PREDICTIONS.npz'),
                persisted_scaler_restores=1,predictor_calls=1,scaler_fits=0,shared_fits=0,optimizer_updates=0)
            write_new(destination/'REPLAY.json',receipt)
            rows.append(dict(unit=name,family=context['unit']['family'],
                exact_equal=unit_check['exact_equal'] and final_check['exact_equal'],
                maximum_absolute_difference=max(unit_check['maximum_absolute_difference'],final_check['maximum_absolute_difference']),
                passed=unit_check['passed'] and final_check['passed'],private_receipt_sha256=sha(destination/'REPLAY.json')))
            if not rows[-1]['passed']:
                raise ValueError('PERSISTED_END_TO_END_REPLAY_TOLERANCE_MISMATCH')
        families = Counter(r['family'] for r in rows)
        if len(rows) != 36 or families != {'RIDGE':6,'ET':6,'MLP':12,'GRU':12}:
            raise ValueError('REPLAY_PREDICTOR_CALL_ACCOUNTING')
        write_new(replay_private/'COMPLETE.json',dict(status='PASS',units=rows,**binding))
        public = dict(status='PASS_PERSISTED_FINAL_CHECKPOINT_REPLAY',final_models_replayed=36,
            persisted_scalers_restored=36,predictor_calls=36,neural_forward_calls=24,sklearn_predict_calls=12,
            exact_equal_units=sum(r['exact_equal'] for r in rows),
            maximum_absolute_difference=max(r['maximum_absolute_difference'] for r in rows),atol=ATOL,rtol=RTOL,
            scaler_fits=0,shared_fits=0,optimizer_updates=0,target_files_opened=0,
            private_unit_receipt_sha256={r['unit']:r['private_receipt_sha256'] for r in rows},
            private_completion_sha256=sha(replay_private/'COMPLETE.json'),script_sha256=sha(__file__),
            scope='same frozen feature/model algorithms, persisted scaler+weights+cached inputs; not training reproduction',
            **binding)
        write_new(replay_public,public)
        return public
    except Exception as exc:
        write_new(replay_private/'FAILURE.json',dict(error_class=type(exc).__name__,error=str(exc),
            unit=name,stage=stage,saved_replay_receipts=len(rows),completed_units=rows,
            persisted_restore_function_attempts=restore_attempts,successful_predictor_calls=successful_predictor_calls,
            scaler_fits=0,shared_fits=0,optimizer_updates=0))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--private-root',required=True)
    parser.add_argument('--public-root',required=True)
    parser.add_argument('--replay-private',required=True)
    parser.add_argument('--replay-public',required=True)
    args = parser.parse_args()
    print(json.dumps(run_replay(args.private_root,args.public_root,args.replay_private,args.replay_public)))
