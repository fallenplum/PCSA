"""Frozen source-only calendar information OOF; no validation or sealed inference."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info
_LIMITER = threadpool_limits(limits=1)
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.autonomous_research_20261020 import calendar_within_information_data as data
from scripts.autonomous_research_20261020 import calendar_within_information_models as models
from scripts.autonomous_research_20261020 import score_calendar_within_information_oof as scoring

STAGE = 'calendar_within_diagnostic_information_oof_v1'
PRIVATE = ROOT / '.cache/autonomous_research_20261020' / STAGE
PUBLIC = ROOT / 'results/autonomous_research_20261020' / STAGE
REPORT = ROOT / 'report/autonomous_research_20261020' / STAGE
SCOPE = data.SCOPE
REMOTE = 'https://github.com/fallenplum/PCSA.git'
REF = 'refs/heads/codex/autonomous-research-20261020'
ENVIRONMENT = {'python':'3.11.14','numpy':'1.26.4','scipy':'1.11.4',
               'scikit-learn':'1.7.2','torch':'2.4.1+cu121','threadpoolctl':'3.6.0'}


def require(ok, reason):
    if not ok: raise RuntimeError(reason)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    return x


def write(path, content):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(content),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


sha = data.old.sha


def units(phase=None):
    out=[]
    for fold in range(5):
        for model,kind,arm,seed in (
            ('POOLED_TREND','POOLED_TREND','H',None),('BLOCK_GP','BLOCK_GP','H',None),
            ('RIDGE_H','RIDGE','H',None),('RIDGE_HR','RIDGE','HR',None),
            ('MLP_H__seed42','MLP','H',42),('MLP_HR__seed42','MLP','HR',42),
            ('MLP_H__seed3407','MLP','H',3407),('MLP_HR__seed3407','MLP','HR',3407)):
            p='P1' if seed==3407 else 'P0'
            if phase is None or phase==p:
                out.append(dict(unit_id=f'fold{fold}__{model}',model_key=model,kind=kind,arm=arm,seed=seed,fold=fold,phase=p))
    return out


def spec(identifier):
    matches=[u for u in units() if u['unit_id']==identifier]
    require(len(matches)==1,'EXACT_FROZEN_UNIT_REQUIRED'); return matches[0]


def identity():
    names=[
        'scripts/autonomous_research_20261020/run_calendar_within_information_oof.py',
        'scripts/autonomous_research_20261020/calendar_within_information_data.py',
        'scripts/autonomous_research_20261020/calendar_within_information_models.py',
        'scripts/autonomous_research_20261020/score_calendar_within_information_oof.py',
        'tests/test_calendar_within_information_execution.py',
        'tests/test_calendar_within_information_data.py',
        'tests/test_calendar_within_information_models.py',
        'tests/test_score_calendar_within_information_oof.py',
        'scripts/autonomous_research_20261020/calendar_baseline_data.py',
        'scripts/autonomous_research_20261020/calendar_baseline_metrics.py',
        'scripts/autonomous_research_20261020/calendar_baseline_models.py',
        'scripts/autonomous_research_20261020/qualify_calendar_within_diagnostic.py',
        'scripts/autonomous_research_20261020/qualify_calendar_provided_product.py',
        f'report/autonomous_research_20261020/{STAGE}/PROTOCOL.md']
    return {n:sha(ROOT/n) for n in names}


def runtime():
    return {'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in ENVIRONMENT if k!='python'}}


def threads():
    pools=threadpool_info()
    require(torch.get_num_threads()==1 and all(p['num_threads']==1 for p in pools),'SINGLE_CPU_THREAD_REQUIRED')
    return [dict(internal_api=p.get('internal_api'),prefix=p.get('prefix'),num_threads=p['num_threads']) for p in pools]


def git(*args): return subprocess.check_output(['git','-c','http.version=HTTP/1.1',*args],cwd=ROOT)


def reviewed_commit():
    commit=git('rev-parse','HEAD').decode().strip()
    for n in identity():
        require(hashlib.sha256(git('show',f'{commit}:{n}')).hexdigest()==sha(ROOT/n),'ALL_FROZEN_FILES_COMMITTED_EXACT_LF_REQUIRED')
    return commit


def verify_publication(commit, paths):
    require(isinstance(commit,str) and re.fullmatch(r'[0-9a-f]{40}',commit),'EXACT_PUBLISHED_COMMIT_REQUIRED')
    checks={}
    for p in paths:
        p=Path(p); name=p.resolve().relative_to(ROOT.resolve()).as_posix()
        digest=hashlib.sha256(git('show',f'{commit}:{name}')).hexdigest()
        require(digest==sha(p),'PUBLISHED_RAW_BYTES_CHANGED'); checks[name]=digest
    remote=git('ls-remote',REMOTE,REF).decode().strip().splitlines()
    require(len(remote)==1,'EXPLICIT_PCSA_REF_REQUIRED')
    fields=remote[0].split()
    require(len(fields)==2 and fields[1]==REF and re.fullmatch(r'[0-9a-f]{40}',fields[0]),'EXACT_REMOTE_SHA_REQUIRED')
    git('merge-base','--is-ancestor',commit,fields[0])
    return dict(status='PASS_EXPLICIT_PCSA_PUBLISHED_RAW_BYTES',published_commit=commit,remote_head=fields[0],
                repository=REMOTE,reference=REF,files_sha256=checks)


def locations(private_root,public_root):
    require(Path(private_root).resolve().is_relative_to((ROOT/'.cache').resolve()),'PRIVATE_ROOT_MUST_STAY_IGNORED')
    require(Path(public_root).resolve().is_relative_to((ROOT/'results').resolve()),'PUBLIC_AGGREGATE_ROOT_REQUIRED')


def manifest(directory):
    return {p.relative_to(directory).as_posix():sha(p) for p in sorted(Path(directory).rglob('*'))
            if p.is_file() and p.name!='ARTIFACTS.json'}


def prefix_snapshot(source):
    return dict(uids=np.asarray([p.uid for p in source.prefixes]),
        q_ratio=np.stack([p.q_ratio for p in source.prefixes]),elapsed_days=np.stack([p.elapsed_days for p in source.prefixes]),
        responses=np.stack([source.feature_response_by_uid[p.uid] for p in source.prefixes]),
        masks=np.stack([source.feature_mask_by_uid[p.uid] for p in source.prefixes]),
        fold=np.asarray([source.uidfold[p.uid] for p in source.prefixes]))


def prepare(private_root=PRIVATE,public_root=PUBLIC):
    private_root,public_root=Path(private_root),Path(public_root); locations(private_root,public_root)
    require(not private_root.exists() and not public_root.exists(),'FRESH_INFORMATION_LOCK_ONLY')
    commit=reviewed_commit(); require(runtime()==ENVIRONMENT,'REGISTERED_ENVIRONMENT_CHANGED'); pools=threads()
    source=data.build_source_features()
    require(len(source.prefixes)==120 and all(p.role=='train' for p in source.prefixes),'EXACT_SOURCE_PREFIXES_REQUIRED')
    private_root.mkdir(parents=True); public_root.mkdir(parents=True)
    np.savez_compressed(private_root/'PREFIX_SNAPSHOT.npz',**prefix_snapshot(source))
    write(private_root/'FOLDS.json',source.uidfold)
    scaler_sha,initials,support={},{},{}
    for fold in range(5):
        train=data.fold_training_prefixes(source,fold); held=[p for p in source.prefixes if source.uidfold[p.uid]==fold]
        require(train and held,'EMPTY_OOF_TRAIN_OR_HELD_FOLD')
        scaler=data.fit_fold_scaler(train,source,fold=fold)
        path=private_root/f'fold{fold}_scaler.json'; write(path,scaler.to_dict()); scaler_sha[str(fold)]=sha(path)
        support[str(fold)]=dict(train_prefixes=len(train),held_prefixes=len(held),
            train_prefix_conditions=len({p.condition for p in train}),held_prefix_conditions=len({p.condition for p in held}),
            held_prefix_unknown_conditions=sum(p.condition not in scaler.condition_vocab for p in held),
            static_dimension=scaler.static_dimension)
        for unit in [u for u in units() if u['fold']==fold]:
            initials[unit['unit_id']]=models.initialization_signature(unit['kind'],unit['arm'],unit['seed'],fold,scaler)
        for seed in (42,3407):
            a=initials[f'fold{fold}__MLP_H__seed{seed}']; b=initials[f'fold{fold}__MLP_HR__seed{seed}']
            require(a==b,'PAIRED_ARMS_INITIALIZATION_MUST_MATCH')
    require(not any(e.get('decoded_artifact')=='TARGETS.json' for e in source.access_log),'PREPARE_TARGET_DECODING_FORBIDDEN')
    write(private_root/'ACCESS_LOG.json',source.access_log)
    common=dict(status='FROZEN_READY_SOURCE_INFORMATION_OOF',scope=SCOPE,reviewed_implementation_commit=commit,
        code_sha256=identity(),environment=ENVIRONMENT,numeric_thread_pools=pools,units=units(),
        qualification_binding=source.qualification_binding,cohort_sha256=source.cohort_sha256,
        prefix_snapshot_sha256=sha(private_root/'PREFIX_SNAPSHOT.npz'),fold_assignment_sha256=sha(private_root/'FOLDS.json'),
        scaler_sha256=scaler_sha,initialization_signatures=initials,fold_support=support,
        budget=dict(P0_fits=30,conditional_P1_fits=10,maximum_fits=40,debug_optimizer_updates=0,
                    synthetic_optimizer_updates=0,automatic_fit_retries=0),
        target_decodes_in_preparation=0,validation_test_pending_numeric_decodes=0,
        fixed_grid_days=[0,7305],MLP_fixed_epochs=100,MLP_selection='final_epoch_no_held_or_val_selection',
        historical_development_exposure_not_erased_by_OOF=True)
    write(private_root/'LOCK.json',common)
    write(public_root/'EXECUTION_LOCK.json',dict(common,private_lock_sha256=sha(private_root/'LOCK.json')))
    return dict(status=common['status'],lock_sha256=sha(public_root/'EXECUTION_LOCK.json'),source_prefixes=120,
                target_decodes=0,parameter_fits=0,optimizer_updates=0,fold_support=support)


def verify_lock(expected_sha,private_root=PRIVATE,public_root=PUBLIC):
    private_root,public_root=Path(private_root),Path(public_root); locations(private_root,public_root)
    require(expected_sha and sha(public_root/'EXECUTION_LOCK.json')==expected_sha,'EXPECTED_INFORMATION_LOCK_SHA_REQUIRED')
    public,private=read(public_root/'EXECUTION_LOCK.json'),read(private_root/'LOCK.json')
    require(public['scope']==private['scope']==SCOPE and public['status']=='FROZEN_READY_SOURCE_INFORMATION_OOF','SCOPE_CHANGED')
    require(public['private_lock_sha256']==sha(private_root/'LOCK.json') and all(public[k]==v for k,v in private.items()),'PRIVATE_LOCK_CHANGED')
    require(public['code_sha256']==identity() and public['units']==units() and runtime()==ENVIRONMENT,'FROZEN_CODE_MATRIX_RUNTIME_CHANGED')
    require(public['numeric_thread_pools']==threads(),'THREAD_POOL_CHANGED')
    require(sha(private_root/'FOLDS.json')==public['fold_assignment_sha256']
        and sha(private_root/'PREFIX_SNAPSHOT.npz')==public['prefix_snapshot_sha256'],'FROZEN_INPUT_SNAPSHOT_CHANGED')
    source=data.build_source_features()
    require(source.qualification_binding==public['qualification_binding'] and source.cohort_sha256==public['cohort_sha256']
        and source.uidfold==read(private_root/'FOLDS.json'),'SOURCE_OR_FOLDS_CHANGED')
    with np.load(private_root/'PREFIX_SNAPSHOT.npz',allow_pickle=False) as saved:
        expected=prefix_snapshot(source)
        require(set(saved.files)==set(expected) and all(np.array_equal(saved[k],v) for k,v in expected.items()),'PREFIX_RESPONSE_VALUES_CHANGED')
    scalers={}
    for fold in range(5):
        path=private_root/f'fold{fold}_scaler.json'
        require(sha(path)==public['scaler_sha256'][str(fold)],'FOLD_SCALER_CHANGED')
        scaler=data.FoldScaler.from_dict(read(path)); scalers[fold]=scaler
        require(list(scaler.fitted_uids)==[p.uid for p in data.fold_training_prefixes(source,fold)],'FOLD_SCALER_FITTING_COHORT_CHANGED')
    return public,source,scalers


def checked_receipt(identifier,lock_sha,private_root=PRIVATE,public_root=PUBLIC):
    unit=spec(identifier); directory=Path(private_root)/identifier
    receipt=read(Path(public_root)/identifier/'receipt.json')
    require(receipt.get('status')=='COMPLETE' and receipt['unit']==unit and receipt['lock_sha256']==lock_sha,'COMPLETE_UNIT_NO_RETRY_REQUIRED')
    require(sha(directory/'ARTIFACTS.json')==receipt['private_manifest_sha256']
        and read(directory/'ARTIFACTS.json')==manifest(directory),'SAVED_UNIT_ARTIFACT_CHANGED')
    required={'CLAIM.json','CONSUMPTION.json','HISTORY.json','PROGRESS.json','ACCESS_LOG.json','RESTORATION.json','prefix_grid_predictions.npz'}
    contents=read(directory/'ARTIFACTS.json')
    require(required.issubset(contents) and any(n.startswith('model/') for n in contents),'FULL_SAVED_UNIT_REQUIRED')
    require(sha(directory/'prefix_grid_predictions.npz')==receipt['prediction_pack_sha256'],'GRID_HASH_CHANGED')
    restoration=read(directory/'RESTORATION.json')
    tolerance=1e-5 if unit['kind']=='MLP' else 1e-10
    require(restoration['status']=='PASS' and restoration['tolerance']==receipt['checkpoint_restoration_tolerance']==tolerance
        and restoration['max_absolute_difference']==receipt['checkpoint_restoration_max_absolute_difference']
        and np.isfinite(restoration['max_absolute_difference']) and 0<=restoration['max_absolute_difference']<=tolerance,'RESTORATION_FAILED')
    require(receipt['consumption']['fit_attempts']==receipt['consumption']['fits_completed']==1
        and receipt['formal_execution_attempts']==1,'ONE_FORMAL_FIT_REQUIRED')
    require(all(receipt[k]==0 for k in ('validation_test_pending_numeric_decodes','source_held_targets_decoded_for_training',
        'comparative_scoring_calls','automatic_fit_retries')),'UNIT_SCOPE_OR_RETRY_VIOLATION')
    require(read(directory/'CONSUMPTION.json')==receipt['consumption'],'UNIT_CONSUMPTION_RECEIPT_MISMATCH')
    if unit['kind']=='MLP':
        require(receipt['consumption']['completed_epochs']==100 and receipt['consumption']['validation_evaluations']==0
            and receipt['consumption']['heldout_label_accesses']==0,'FIXED_MLP_TRAINING_CONTRACT_CHANGED')
    return receipt


def phase_paths(phase,public_root):
    return [Path(public_root)/'EXECUTION_LOCK.json',Path(public_root)/phase/'PREDICTION_COMPLETION.json']+[
        Path(public_root)/u['unit_id']/'receipt.json' for u in units(phase)]


def checked_barrier(phase,lock_sha,source,private_root,public_root):
    barrier=read(Path(public_root)/phase/'PREDICTION_COMPLETION.json')
    require(barrier.get('status')=='ALL_PHASE_PREDICTIONS_FROZEN' and barrier.get('phase')==phase
        and barrier.get('lock_sha256')==lock_sha and barrier.get('cohort_sha256')==source.cohort_sha256,'EXACT_PHASE_BARRIER_REQUIRED')
    require(set(barrier['receipt_sha256'])==set(barrier['prediction_pack_sha256'])==data.expected_phase_units(phase)
        and barrier['completed_folds']==list(range(5)),'EXACT_PHASE_UNITS_REQUIRED')
    for unit in units(phase):
        name=unit['unit_id']; r=checked_receipt(name,lock_sha,private_root,public_root)
        require(barrier['receipt_sha256'][name]==sha(Path(public_root)/name/'receipt.json')
            and barrier['prediction_pack_sha256'][name]==r['prediction_pack_sha256'],'PHASE_FROZEN_RECEIPT_CHANGED')
    return barrier


def checked_scoring(phase,lock_sha,private_root,public_root):
    directory=Path(private_root)/phase/'scoring'; result_path=Path(public_root)/phase/'RESULTS.json'
    done=read(directory/'DONE.json'); result=read(result_path)
    require(done['status']=='COMPLETE_SOURCE_INFORMATION_OOF_SCORING' and done['lock_sha256']==lock_sha
        and done['results_sha256']==sha(result_path) and done['phase']==phase,'COMPLETE_PHASE_SCORING_REQUIRED')
    require(sha(directory/'ARTIFACTS.json')==done['artifacts_sha256']
        and read(directory/'ARTIFACTS.json')=={k:v for k,v in manifest(directory).items() if k!='DONE.json'},'SCORING_PRIVATE_ARTIFACT_CHANGED')
    require(result['independent_recomputation']['status']=='PASS','INDEPENDENT_SCORING_RECOMPUTATION_REQUIRED')
    return result


def require_P1(lock_sha,source,published_P0_score_commit,private_root,public_root):
    checked_barrier('P0',lock_sha,source,private_root,public_root)
    result=checked_scoring('P0',lock_sha,private_root,public_root)
    require(result['evaluation']['gate']['passed'] is True,'P0_GATE_FAILED_NO_P1')
    return verify_publication(published_P0_score_commit,phase_paths('P0',public_root)+[Path(public_root)/'P0'/'RESULTS.json'])


def train_one(identifier,lock_sha,published_lock_commit,published_P0_score_commit=None,private_root=PRIVATE,public_root=PUBLIC):
    lock,source,scalers=verify_lock(lock_sha,private_root,public_root); unit=spec(identifier)
    if (Path(public_root)/identifier/'receipt.json').exists():
        return checked_receipt(identifier,lock_sha,private_root,public_root)
    publication=verify_publication(published_lock_commit,[Path(public_root)/'EXECUTION_LOCK.json'])
    if unit['phase']=='P1': require_P1(lock_sha,source,published_P0_score_commit,private_root,public_root)
    directory=Path(private_root)/identifier; require(not directory.exists(),'INTERRUPTED_FIT_NO_AUTOMATIC_RETRY')
    directory.mkdir(parents=True); write(directory/'CLAIM.json',dict(unit=unit,lock_sha256=lock_sha,formal_execution_attempts=1))
    write(Path(public_root)/identifier/'receipt.json',dict(status='RUNNING',unit=unit,lock_sha256=lock_sha))
    began=time.monotonic(); progress=dict(formal_execution_attempts=1,parameter_fit_calls_started=0)
    def callback(payload):
        progress['last_event']=payload.get('event','UNSPECIFIED')
        if 'consumption' in payload: progress['model_consumption']=clean(payload['consumption'])
        write(directory/'PROGRESS.json',progress)
        if any(k in payload for k in ('state','optimizer','rng','RNG','last_checkpoint')):
            torch.save(payload,directory/'training_checkpoint.pt')
    try:
        fold=unit['fold']; scaler=scalers[fold]; train=data.fold_training_prefixes(source,fold)
        held=[p for p in source.prefixes if source.uidfold[p.uid]==fold]
        targets=data.target_loader_for_training(source,fold,[p.uid for p in train])
        require(not any(e.get('decoded_artifact')=='TARGETS.json' and source.uidfold[e['uid']]==fold for e in source.access_log),
                'HELD_LABEL_ACCESS_DURING_TRAINING')
        mean=None
        if unit['kind']=='BLOCK_GP':
            mean_id=f'fold{fold}__POOLED_TREND'; checked_receipt(mean_id,lock_sha,private_root,public_root)
            mean=models.load_model(Path(private_root)/mean_id/'model')
        progress['parameter_fit_calls_started']=1; callback({'event':'fit_start'})
        fitted=models.fit_model(unit['kind'],unit['arm'],unit['seed'],fold,train,targets,scaler,source,mean_state=mean,callback=callback)
        require(fitted.consumption['fits_completed']==1,'ONE_COMPLETED_FIT_REQUIRED')
        require(fitted.config['initialization_signature']==lock['initialization_signatures'][identifier],
                'ACTUAL_FIT_INITIALIZATION_DIFFERS_FROM_LOCK')
        if unit['kind']=='MLP':
            actual=fitted.state['initialization']; frozen=lock['initialization_signatures'][identifier]
            require(all(actual[k]==frozen[k] for k in ('initial_state_sha256','actual_initialization_seed','actual_shuffle_seed',
                'parameter_count','static_dimension','input_dimension')),'ACTUAL_NEURAL_INITIAL_STATE_OR_SEED_CHANGED')
        models.save_model(fitted,directory/'model',scaler_sha256=lock['scaler_sha256'][str(fold)])
        write(directory/'CONSUMPTION.json',fitted.consumption); write(directory/'HISTORY.json',fitted.history)
        predicted=np.asarray(models.predict_grid(fitted,held,scaler,source),np.float64)
        restored_model=models.load_model(directory/'model')
        restored=np.asarray(models.predict_grid(restored_model,held,scaler,source),np.float64)
        require(predicted.shape==restored.shape==(len(held),7306) and np.isfinite(predicted).all() and np.isfinite(restored).all(),
                'ALL_HELD_FIXED_GRID_PREDICTIONS_REQUIRED')
        anchors=np.asarray([p.q_ratio[-1] for p in held]); require(np.array_equal(predicted[:,0],anchors),'ANCHOR_ONCE_EXACT')
        difference=float(np.max(np.abs(predicted-restored))); tolerance=1e-5 if unit['kind']=='MLP' else 1e-10
        require(difference<=tolerance,'SAVED_CHECKPOINT_RESTORE_FAILED')
        np.savez_compressed(directory/'prefix_grid_predictions.npz',prediction=predicted,uids=np.asarray([p.uid for p in held]),
            grid_days=np.arange(7306,dtype=np.int64),anchors=anchors,fold=np.full(len(held),fold,dtype=np.int64))
        write(directory/'RESTORATION.json',dict(status='PASS',max_absolute_difference=difference,tolerance=tolerance,
            limitation='saved_state_same_implementation_not_independent_label_or_model_reconstruction'))
        write(directory/'ACCESS_LOG.json',source.access_log); callback({'event':'complete'})
        write(directory/'ARTIFACTS.json',manifest(directory))
        receipt=dict(status='COMPLETE',scope=SCOPE,unit=unit,lock_sha256=lock_sha,formal_execution_attempts=1,
            consumption=fitted.consumption,held_prefix_cells=len(held),train_prefix_cells=len(train),
            grid_points_per_cell=7306,prediction_pack_sha256=sha(directory/'prefix_grid_predictions.npz'),
            private_manifest_sha256=sha(directory/'ARTIFACTS.json'),checkpoint_restoration_max_absolute_difference=difference,
            checkpoint_restoration_tolerance=tolerance,validation_test_pending_numeric_decodes=0,
            source_held_targets_decoded_for_training=0,model_prediction_api_calls=2,comparative_scoring_calls=0,
            automatic_fit_retries=0,published_lock_commit=publication['published_commit'],seconds=time.monotonic()-began)
        write(Path(public_root)/identifier/'receipt.json',receipt)
        return checked_receipt(identifier,lock_sha,private_root,public_root)
    except BaseException as error:
        write(directory/'FAILURE.json',dict(error_type=type(error).__name__,message=str(error),progress=progress))
        write(Path(public_root)/identifier/'receipt.json',dict(status='FAILED_NO_RETRY',unit=unit,lock_sha256=lock_sha,
            error_type=type(error).__name__,progress=progress,automatic_fit_retries=0))
        raise


def load_phase_grids(phase,source,private_root):
    result={}
    for unit in units(phase):
        fold=unit['fold']; held=[p for p in source.prefixes if source.uidfold[p.uid]==fold]
        with np.load(Path(private_root)/unit['unit_id']/'prefix_grid_predictions.npz',allow_pickle=False) as pack:
            require(set(pack.files)=={'prediction','uids','grid_days','anchors','fold'},'EXACT_GRID_PACK_KEYS_REQUIRED')
            require(np.array_equal(pack['uids'],[p.uid for p in held]) and np.array_equal(pack['fold'],np.full(len(held),fold))
                and np.array_equal(pack['grid_days'],np.arange(7306)),'FROZEN_HELD_COHORT_FOLD_GRID_CHANGED')
            anchors=np.asarray([p.q_ratio[-1] for p in held]); values=pack['prediction'].copy()
            require(values.shape==(len(held),7306) and np.isfinite(values).all() and np.array_equal(pack['anchors'],anchors)
                and np.array_equal(values[:,0],anchors),'FINITE_ANCHORED_HELD_PREDICTIONS_REQUIRED')
        by_uid=result.setdefault(unit['model_key'],{})
        for prefix,value in zip(held,values):
            require(prefix.uid not in by_uid,'DUPLICATE_HELD_CELL_ACROSS_FOLDS'); by_uid[prefix.uid]=value
    require(all(set(rows)=={p.uid for p in source.prefixes} for rows in result.values()),'COMPLETE_UNIQUE_OOF_COVERAGE_REQUIRED')
    return result


def complete(phase,lock_sha,published_P0_score_commit=None,private_root=PRIVATE,public_root=PUBLIC):
    lock,source,scalers=verify_lock(lock_sha,private_root,public_root)
    if phase=='P1': require_P1(lock_sha,source,published_P0_score_commit,private_root,public_root)
    receipts=[checked_receipt(u['unit_id'],lock_sha,private_root,public_root) for u in units(phase)]
    load_phase_grids(phase,source,private_root)
    seeds=(42,) if phase=='P0' else (3407,)
    for fold in range(5):
        for seed in seeds:
            a,b=[read(Path(private_root)/f'fold{fold}__MLP_{arm}__seed{seed}'/'HISTORY.json') for arm in ('H','HR')]
            require(len(a)==len(b)==100,'EXACT_100_EPOCHS_REQUIRED')
            # No fit/selection is performed here; each saved epoch carries its permutation hash.
            require([r['shuffle_order_sha256'] for r in a]==[r['shuffle_order_sha256'] for r in b],'H_HR_TRAIN_ORDER_MISMATCH')
    out=dict(status='ALL_PHASE_PREDICTIONS_FROZEN',scope=SCOPE,phase=phase,lock_sha256=lock_sha,
        cohort_sha256=source.cohort_sha256,completed_folds=list(range(5)),completed_parameter_fits=len(receipts),
        receipt_sha256={r['unit']['unit_id']:sha(Path(public_root)/r['unit']['unit_id']/'receipt.json') for r in receipts},
        prediction_pack_sha256={r['unit']['unit_id']:r['prediction_pack_sha256'] for r in receipts},
        comparative_scoring_calls=0,held_checkpoint_selection=False,validation_test_pending_numeric_decodes=0,
        barrier_does_not_erase_prior_source_development_exposure=True)
    path=Path(public_root)/phase/'PREDICTION_COMPLETION.json'
    require(not path.exists() or read(path)==out,'FROZEN_PHASE_BARRIER_CHANGED'); write(path,out); return out


def score(phase,lock_sha,published_barrier_commit,published_P0_score_commit=None,private_root=PRIVATE,public_root=PUBLIC):
    lock,source,scalers=verify_lock(lock_sha,private_root,public_root)
    barrier=checked_barrier(phase,lock_sha,source,private_root,public_root)
    publication=verify_publication(published_barrier_commit,phase_paths(phase,public_root))
    if phase=='P1': require_P1(lock_sha,source,published_P0_score_commit,private_root,public_root)
    directory=Path(private_root)/phase/'scoring'; require(not directory.exists(),'ONE_SHOT_SCORING_NO_RETRY')
    directory.mkdir(parents=True); write(directory/'CLAIM.json',dict(phase=phase,lock_sha256=lock_sha,scoring_attempts=1))
    try:
        predictions=load_phase_grids('P0',source,private_root)
        if phase=='P1': predictions.update(load_phase_grids('P1',source,private_root))
        targets=data.load_scoring_targets(source,barrier)
        aliases={tuple(p.condition):source.condition_alias_by_uid[p.uid] for p in source.prefixes}
        aggregate,pack,first_check=scoring.evaluate_models(predictions,targets,source.prefixes,aliases,phase)
        np.savez_compressed(directory/'scored_arrays.npz',**pack['arrays'])
        write(directory/'scored_metadata.json',{k:v for k,v in pack.items() if k!='arrays'})
        with np.load(directory/'scored_arrays.npz',allow_pickle=False) as saved:
            reloaded=dict(read(directory/'scored_metadata.json'),arrays={k:saved[k].copy() for k in saved.files})
        check=scoring.independent_recompute(reloaded,aggregate,aliases,phase)
        require(check['status']=='PASS','SAVED_ARRAY_INDEPENDENT_RECOMPUTATION_FAILED')
        write(directory/'RECOMPUTATION.json',check); write(directory/'ACCESS_LOG.json',source.access_log)
        result=dict(status='COMPLETE_SOURCE_INFORMATION_OOF_SCORING',scope=SCOPE,phase=phase,
            lock_sha256=lock_sha,prediction_barrier_sha256=sha(Path(public_root)/phase/'PREDICTION_COMPLETION.json'),
            publication=publication,evaluation=aggregate,independent_recomputation=check,
            in_memory_independent_check=first_check,consumption=dict(parameter_fits=0,optimizer_updates=0,
            model_forward_calls=0,validation_test_pending_numeric_decodes=0),
            private_scored_array_sha256=sha(directory/'scored_arrays.npz'),
            limitations=['source internal OOF with historical development exposure',
                'same-condition population forecasting, not sealed new-domain confirmation',
                'provided complete RPT product, not certified diagnostic-start online availability',
                'predictive information audit, not a novel network or electrochemical causality'])
        write(Path(public_root)/phase/'RESULTS.json',result)
        write(directory/'ARTIFACTS.json',manifest(directory))
        write(directory/'DONE.json',dict(status=result['status'],phase=phase,lock_sha256=lock_sha,
            results_sha256=sha(Path(public_root)/phase/'RESULTS.json'),artifacts_sha256=sha(directory/'ARTIFACTS.json')))
        return dict(status=result['status'],phase=phase,gate=aggregate['gate'],independent_recomputation=check,
            results_sha256=sha(Path(public_root)/phase/'RESULTS.json'))
    except BaseException as error:
        write(directory/'FAILURE.json',dict(error_type=type(error).__name__,message=str(error))); raise


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--train-one',choices=[u['unit_id'] for u in units()])
    g.add_argument('--verify-complete',choices=('P0','P1'));g.add_argument('--score',choices=('P0','P1'))
    p.add_argument('--expected-lock-sha');p.add_argument('--published-lock-commit')
    p.add_argument('--published-barrier-commit');p.add_argument('--published-p0-score-commit');a=p.parse_args()
    if a.prepare: out=prepare()
    elif a.train_one: out=train_one(a.train_one,a.expected_lock_sha,a.published_lock_commit,a.published_p0_score_commit)
    elif a.verify_complete: out=complete(a.verify_complete,a.expected_lock_sha,a.published_p0_score_commit)
    else: out=score(a.score,a.expected_lock_sha,a.published_barrier_commit,a.published_p0_score_commit)
    print(json.dumps(clean(out),ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__': main()
