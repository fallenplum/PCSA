"""Seal 56 source selections before delayed inner scoring and paired reports.

No training starts here. Raw identities/predictions stay private. Every future
loader requires the execution registration and an immutable all-source barrier.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from hcld_common import ROOT, TASKS, VARIANTS, SEEDS, read_json, sha, write_json, replace_retry, state_sha, require_execution_ready
from hcld_scoring import HORIZONS, score_queries, future_arrays, dense_prediction
from run_hcld import task_key, configuration, build_model, load_selected

ENSEMBLE_WEIGHTS = (0., .25, .5, .75, 1.)
METRICS = ("mape", "mae", "bias", "rmse")
COMPARISONS = (("H_FULL", "B_S"), ("H_FULL", "B_CAT"), ("H_FULL", "B_BMF"),
               ("H_FULL", "B_ENS"), ("H_FULL", "H_ALIGN"), ("H_ALIGN", "H_FIXED"))

def paths(root=ROOT):
    root = Path(root).resolve()
    return dict(root=root, report=root/'report/hcld_v1', results=root/'results/hcld_v1',
                state=root/'.cache/hcld_v1', data=root/'dataset/hcld_causal_v1', lock=root/'configs/HCLD_EXECUTION_LOCK.json')

def cell_paths(root, task, variant, sd):
    p=paths(root); suffix=Path('P1')/task/variant/f'seed_{sd}'
    return p['results']/suffix,p['state']/suffix

def relative(root,path):return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()

def owned(root,name):
    path=(Path(root)/name).resolve()
    if not path.is_relative_to(Path(root).resolve()):raise PermissionError('Artifact escapes HCLD checkout')
    return path

def digest_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def pseudonym(battery_id):return hashlib.sha256(str(battery_id).encode('utf-8')).hexdigest()[:12]
def finite(value):return float(value) if value is not None and np.isfinite(value) else None

def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays);replace_retry(tmp,path)

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Empty table is not a completed result')
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    replace_retry(tmp,path)

def expected_cells():return [(task_key(t),v,int(s)) for t,v,s in itertools.product(TASKS,VARIANTS,SEEDS)]

def load_npz(path,names):
    with np.load(path,allow_pickle=False) as archive:
        if not set(names).issubset(archive.files):raise ValueError('Required prediction/cohort fields absent')
        return {name:archive[name] for name in names}

def check_ids(ids,domains):
    ids=np.asarray(ids).astype(str);domains=np.asarray(domains).astype(str)
    if ids.ndim!=1 or domains.shape!=ids.shape or not len(ids) or len(set(ids.tolist()))!=len(ids):
        raise ValueError('Empty, duplicate or malformed cohort identity')
    return ids,domains

def in_order(value,ids,domains):
    observed,observed_domains=check_ids(value['ids'],value['domains'])
    if set(observed)!=set(ids):raise ValueError('Prediction differs from the complete registered cohort')
    locations={name:i for i,name in enumerate(observed)};order=np.asarray([locations[name] for name in ids])
    if not np.array_equal(observed_domains[order],domains):raise ValueError('Prediction cohort domain mismatch')
    return order

def score_complete(queries,target,mask,domains,ids):
    """Common full-future scorer, retaining unsupported cells/domains explicitly."""
    ids,domains=check_ids(ids,domains);dense_prediction(queries)
    _,valid=future_arrays(target,mask)
    if valid.shape!=(len(ids),4900):raise ValueError('Full future cohort shape mismatch')
    if valid.any():summary,private=score_queries(queries,target,mask,domains,ids)
    else:
        private=dict(ids=ids,domains=domains,support=np.zeros(len(ids),dtype=np.int64),**{k:np.full(len(ids),np.nan) for k in METRICS})
        for horizon,_,_ in HORIZONS:
            private['horizon_'+horizon+'_support']=np.zeros(len(ids),dtype=np.int64)
            private.update({'horizon_'+horizon+'_'+k:np.full(len(ids),np.nan) for k in METRICS})
        summary=dict(domain_macro_mape=None,supported_batteries=0,total_batteries=len(ids),unsupported_batteries=len(ids),
                     supported_points=0,by_domain={},query_valid_points=0,query_mse_encoded=None,
                     horizons={h:dict(domain_macro_mape=None,supported_batteries=0,supported_points=0,by_domain={}) for h,_,_ in HORIZONS})
    for horizon,block in [('full',summary)]+[(h,summary['horizons'][h]) for h,_,_ in HORIZONS]:
        support=private['support' if horizon=='full' else 'horizon_'+horizon+'_support']
        block.update(total_batteries=len(ids),unsupported_batteries=int((support==0).sum()))
        for domain in sorted(set(domains.tolist())):
            selected=domains==domain;good=selected&(support>0)
            item=block['by_domain'].setdefault(domain,dict(batteries=0,points=0,**{k:None for k in METRICS}))
            item.update(total_batteries=int(selected.sum()),supported_batteries=int(good.sum()),unsupported_batteries=int((selected&~good).sum()))
        block['unsupported_domains']=[d for d,item in block['by_domain'].items() if not item['supported_batteries']]
        block['supported_domain_macro_mape']=block['domain_macro_mape']
        if block['unsupported_domains']:block['domain_macro_mape']=None
    return summary,private

def validate_source_cell(root,task,variant,sd,execution):
    p=paths(root);public,private=cell_paths(root,task,variant,sd)
    selected_path=public/'SELECTED.json';done_path=public/'SOURCE_DONE.json'
    selected,done=read_json(selected_path),read_json(done_path)
    if selected.get('status')!='SOURCE_SELECTED_INNER_UNSCORED' or done.get('status')!='SOURCE_COMPLETE_INNER_UNSCORED':
        raise RuntimeError('Source selection or independent replay is incomplete')
    identity=selected.get('execution_identity',{});manifest_path=p['data']/task/'manifest.json';manifest=read_json(manifest_path)
    required=dict(study='HCLD_P1_C_V1',task=task,variant=variant,seed=sd,execution_lock_sha256=sha(p['lock']),
        data_contract_sha256=sha(p['report']/'DATA_CONTRACT.json'),task_manifest_sha256=sha(manifest_path),
        train_cache_sha256=sha(manifest_path.parent/'train.npz'),val_cache_sha256=sha(manifest_path.parent/'val.npz'),
        scaler_sha256=sha(manifest_path.parent/'scaler.json'),cohort_identity_sha256=manifest.get('cohort_identity_sha256'))
    if not required['cohort_identity_sha256'] or any(identity.get(k)!=v for k,v in required.items()) or done.get('execution_identity')!=identity:
        raise RuntimeError('Source cell execution/data/role identity mismatch')
    from dataclasses import asdict
    if identity.get('training')!=asdict(configuration(execution,variant,identity.get('training',{}).get('device','cuda'))):
        raise RuntimeError('Source training differs from registration')
    artifacts=dict(selected_record=selected_path,source_done=done_path,selected_weight=private/'selected.pt',
        source_predictions=private/'selected_source_val_predictions.npz',history=public/'HISTORY.json',resume=private/'resume.pt')
    if 'full_private_history_sha256' in done:artifacts['full_private_history']=private/'history_full.json'
    checks=((artifacts['selected_weight'],selected.get('weight_sha256')),(artifacts['selected_weight'],done.get('selected_weight_sha256')),
        (artifacts['source_predictions'],selected.get('predictions_sha256')),(artifacts['history'],done.get('history_sha256')),
        (artifacts['resume'],done.get('resume_sha256')))
    for path,expected in checks:
        if expected is None or not path.is_file() or sha(path)!=expected:raise RuntimeError('Source artifact hash mismatch')
    if 'full_private_history' in artifacts and sha(artifacts['full_private_history'])!=done['full_private_history_sha256']:
        raise RuntimeError('Full private source history hash mismatch')
    history=read_json(artifacts['history'])
    completed=int(done.get('epochs_completed',0))
    if completed<80 or completed>300 or [row.get('epoch') for row in history]!=list(range(1,completed+1)):
        raise RuntimeError('Source training history does not establish its complete registered budget')
    eligible=[row for row in history if variant!='H_FULL' or row['epoch']>=31]
    best=min(eligible,key=lambda row:row['source_validation']['metrics']['joint']['domain_macro_mape'])
    if best['epoch']!=selected.get('epoch'):raise RuntimeError('Selected checkpoint violates the source-only earliest-best rule')
    if not done.get('budget40_present'):raise RuntimeError('Budget40 diagnostic checkpoint is absent')
    budget=read_json(public/'BUDGET40.json')
    if budget.get('epoch')!=40 or budget.get('selection_use') is not False or budget.get('weight_sha256')!=sha(private/'budget40.pt'):
        raise RuntimeError('Budget40 diagnostic weight identity mismatch')
    artifacts.update(budget40_record=public/'BUDGET40.json',budget40_weight=private/'budget40.pt')
    if Path(selected.get('private_weight_path','')).resolve()!=artifacts['selected_weight'].resolve():raise RuntimeError('Selected private path mismatch')
    checkpoint=torch.load(artifacts['selected_weight'],map_location='cpu',weights_only=False);digest=state_sha(checkpoint['model'])
    if checkpoint.get('execution_identity')!=identity or digest!=checkpoint.get('state_sha256') or digest!=selected.get('state_sha256') or digest!=done.get('selected_state_sha256'):
        raise RuntimeError('Selected tensor state identity mismatch')
    if checkpoint.get('epoch')!=selected.get('epoch') or selected.get('epoch')!=done.get('selected_epoch'):raise RuntimeError('Selected epoch mismatch')
    if variant=='H_FULL' and selected['epoch']<31:raise RuntimeError('H_FULL selected during branch-only warmup')
    if done.get('new_neural_fits')!=1 or done.get('inner_evaluations')!=0 or done.get('outer_evaluations')!=0:raise RuntimeError('Source execution exposure/count violation')
    replay=done.get('replay',{});differences=replay.get('max_query_absolute_differences',{})
    if replay.get('status')!='PASS' or not differences or any(not math.isfinite(float(v)) or float(v)>1e-6 for v in differences.values()):
        raise RuntimeError('Independent source replay absent or failed')
    val=load_npz(manifest_path.parent/'val.npz',('ids','domains','target','mask'));ids,domains=check_ids(val['ids'],val['domains'])
    prediction=load_npz(artifacts['source_predictions'],('ids','domains','joint_queries_encoded'));order=in_order(prediction,ids,domains)
    measured,_=score_complete(prediction['joint_queries_encoded'][order],val['target'],val['mask'],domains,ids);score=measured['domain_macro_mape']
    recorded=[selected.get('source_validation_mape'),done.get('source_validation_mape'),checkpoint.get('source_validation_mape'),
              replay.get('source_validation',{}).get('metrics',{}).get('joint',{}).get('domain_macro_mape')]
    if score is None or any(v is None or not math.isfinite(float(v)) or abs(score-float(v))>1e-6 for v in recorded):
        raise RuntimeError('Sealed source predictions do not reproduce the selected/replayed score')
    return dict(task=task,variant=variant,seed=sd,selected_path=relative(root,artifacts['selected_weight']),selected_sha256=sha(artifacts['selected_weight']),
                state_sha256=digest,execution_identity=identity,source_validation_mape=score,
                artifacts={k:dict(path=relative(root,path),sha256=sha(path)) for k,path in artifacts.items()})

def choose_ensemble(root,task):
    p=paths(root);val=load_npz(p['data']/task/'val.npz',('ids','domains','target','mask'));ids,domains=check_ids(val['ids'],val['domains'])
    source={};provenance=[]
    for variant,sd in itertools.product(('B_S','B_R'),SEEDS):
        _,private=cell_paths(root,task,variant,sd);path=private/'selected_source_val_predictions.npz'
        value=load_npz(path,('ids','domains','joint_queries_encoded'));source[variant,sd]=value['joint_queries_encoded'][in_order(value,ids,domains)]
        provenance.append(dict(variant=variant,seed=int(sd),path=relative(root,path),sha256=sha(path)))
    choices=[]
    for a in ENSEMBLE_WEIGHTS:
        seed_scores=[]
        for sd in SEEDS:
            q=a*source['B_S',sd]+(1-a)*source['B_R',sd]
            _,metrics=score_complete(q,val['target'],val['mask'],domains,ids);seed_scores.append(metrics['mape'])
        averaged=np.mean(np.stack(seed_scores),axis=0);supported=np.isfinite(averaged)
        by_domain={d:float(np.mean(averaged[(domains==d)&supported])) if ((domains==d)&supported).any() else None for d in sorted(set(domains.tolist()))}
        if any(value is None for value in by_domain.values()):raise RuntimeError('Source ensemble selection has a domain with zero future support')
        choices.append(dict(a=a,domain_macro_mape=float(np.mean(list(by_domain.values()))),by_domain=by_domain,
            supported_batteries=int(supported.sum()),unsupported_batteries=int((~supported).sum())))
    winner=min(choices,key=lambda row:(row['domain_macro_mape'],row['a']))
    return dict(task=task,selected_a=winner['a'],selected_source_validation_mape=winner['domain_macro_mape'],choices=choices,
        source_predictions=provenance,val_cache_sha256=sha(p['data']/task/'val.npz'),
        pooling='mean seeds per matched battery, mean batteries per domain, equal source domains',tie_rule='smallest a',
        neural_fits=0,searched_weights=5,inference_models=2,inference_components=['B_S','B_R'],selection_uses_inner=False)

def build_barrier(root=ROOT):
    execution=require_execution_ready();p=paths(root);path=p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json'
    if path.exists():return verify_barrier(root)
    cells=expected_cells()
    if len(cells)!=56 or len(set(cells))!=56:raise RuntimeError('Barrier requires the exact 56-cell matrix')
    entries=[validate_source_cell(root,*cell,execution) for cell in cells]
    ensemble=dict(status='SOURCE_ONLY_SELECTION_COMPLETE_BEFORE_INNER',execution_lock_sha256=sha(p['lock']),source_cells_sha256=digest_json(entries),
        tasks=[choose_ensemble(root,task_key(t)) for t in TASKS],new_neural_fits=0,weights_searched_per_task=5,
        inference_models_per_prediction=2,inner_evaluations_at_selection=0,outer_evaluations=0)
    ensemble_path=p['report']/'ENSEMBLE_SELECTION.json';write_json(ensemble_path,ensemble)
    receipt=dict(status='PASS',selected_count=56,source_complete_count=56,source_independent_replays=56,cells=entries,
        execution_lock_sha256=sha(p['lock']),data_contract_sha256=sha(p['report']/'DATA_CONTRACT.json'),
        ensemble_path=relative(root,ensemble_path),ensemble_sha256=sha(ensemble_path),source_cells_sha256=digest_json(entries),
        inner_evaluations_at_seal=0,outer_evaluations=0)
    write_json(path,receipt);return verify_barrier(root)

def verify_barrier(root=ROOT):
    require_execution_ready();p=paths(root);receipt=read_json(p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json');entries=receipt.get('cells',[])
    actual=[(e.get('task'),e.get('variant'),int(e.get('seed',-1))) for e in entries]
    if receipt.get('status')!='PASS' or receipt.get('selected_count')!=56 or len(actual)!=56 or set(actual)!=set(expected_cells()):
        raise PermissionError('Inner sealed: incomplete or duplicate source identities')
    if receipt.get('execution_lock_sha256')!=sha(p['lock']) or receipt.get('data_contract_sha256')!=sha(p['report']/'DATA_CONTRACT.json'):
        raise PermissionError('Inner sealed: execution/data identity changed')
    if receipt.get('source_cells_sha256')!=digest_json(entries) or receipt.get('source_independent_replays')!=56:
        raise PermissionError('Inner sealed: inconsistent source replay seal')
    for entry in entries:
        if sha(owned(root,entry['selected_path']))!=entry['selected_sha256']:raise PermissionError('Inner sealed: selected weight changed')
        for artifact in entry.get('artifacts',{}).values():
            if sha(owned(root,artifact['path']))!=artifact['sha256']:raise PermissionError('Inner sealed: source evidence changed')
        identity=entry['execution_identity'];manifest=p['data']/entry['task']/'manifest.json'
        if sha(manifest)!=identity['task_manifest_sha256']:raise PermissionError('Inner sealed: cohort manifest changed')
        for key,name in (('train_cache_sha256','train.npz'),('val_cache_sha256','val.npz'),('scaler_sha256','scaler.json')):
            if sha(manifest.parent/name)!=identity[key]:raise PermissionError('Inner sealed: source cache/scaler changed')
    ensemble_path=owned(root,receipt['ensemble_path'])
    if sha(ensemble_path)!=receipt.get('ensemble_sha256'):raise PermissionError('Inner sealed: ensemble choice changed')
    ensemble=read_json(ensemble_path)
    if ensemble.get('source_cells_sha256')!=receipt['source_cells_sha256'] or ensemble.get('execution_lock_sha256')!=receipt['execution_lock_sha256'] or ensemble.get('inner_evaluations_at_selection')!=0:
        raise PermissionError('Inner sealed: ensemble selection identity mismatch')
    choices=ensemble.get('tasks',[])
    if len(choices)!=len(TASKS) or {e.get('task') for e in choices}!={task_key(t) for t in TASKS}:raise PermissionError('Inner sealed: ensemble tasks incomplete')
    for item in choices:
        if [x.get('a') for x in item.get('choices',[])]!=list(ENSEMBLE_WEIGHTS) or item.get('selected_a') not in ENSEMBLE_WEIGHTS or item.get('searched_weights')!=5:
            raise PermissionError('Inner sealed: invalid ensemble search ledger')
        if min(item['choices'],key=lambda v:(v['domain_macro_mape'],v['a']))['a']!=item['selected_a']:raise PermissionError('Inner sealed: ensemble is not source-selected')
    return receipt

def public_battery_rows(private,task,variant,sd):
    ids,domains=check_ids(private['ids'],private['domains']);anonymous=[pseudonym(x) for x in ids]
    if len(set(anonymous))!=len(anonymous):raise RuntimeError('Pseudonym collision requires a versioned longer ID')
    rows=[]
    for i,name in enumerate(anonymous):
        for horizon in ['full']+[h for h,_,_ in HORIZONS]:
            prefix='' if horizon=='full' else 'horizon_'+horizon+'_';support=int(private[prefix+'support'][i])
            rows.append(dict(task=task,variant=variant,seed=int(sd),battery=name,domain=domains[i],horizon=horizon,
                support=support,supported=bool(support),**{k:finite(private[prefix+k][i]) for k in METRICS}))
    return rows

def load_inner_prefix(root,task):
    p=paths(root);path=p['data']/task/'inner_prefix.npz';manifest=read_json(path.parent/'manifest.json')
    if manifest.get('files',{}).get('inner_prefix',{}).get('sha256')!=sha(path):raise RuntimeError('Inner prefix manifest identity mismatch')
    value=load_npz(path,('ids','domains','S','z100','RAW','observed'));ids,domains=check_ids(value['ids'],value['domains']);n=len(ids)
    for key,shape in dict(S=(n,100),z100=(n,),RAW=(n,100,2,3,150),observed=(n,100,2,3,150)).items():
        if value[key].shape!=shape:raise ValueError('Inner prefix shape mismatch')
    if value['observed'].dtype!=bool or any(value[k].dtype!=np.float32 for k in ('S','z100','RAW')):raise ValueError('Inner prefix FP32/mask mismatch')
    if not np.isfinite(value['S']).all() or not np.isfinite(value['z100']).all() or not np.isfinite(value['RAW'][value['observed']]).all():
        raise ValueError('Nonfinite observed inner prefix')
    with np.load(path,allow_pickle=False) as archive:
        if 'target' in archive.files or 'mask' in archive.files:raise PermissionError('Inner prefix contains future labels')
        if 'point_valid' not in archive.files:raise ValueError('Inner canonical point-valid lineage missing')
        point=archive['point_valid']
        if point.dtype!=bool or not np.array_equal(np.broadcast_to(point[:,:,:,None,:],value['observed'].shape),value['observed']):
            raise ValueError('Inner point-valid/channel-observed lineage mismatch')
    value['ids'],value['domains']=ids,domains
    return value,path

def predict(model,inputs,device,batch_size):
    model.eval();predictions=[]
    with torch.inference_mode():
        for start in range(0,len(inputs['ids']),batch_size):
            end=min(start+batch_size,len(inputs['ids']));raw=np.where(inputs['observed'][start:end],inputs['RAW'][start:end],0.).astype(np.float32)
            args=(torch.as_tensor(inputs['S'][start:end],device=device),torch.as_tensor(inputs['z100'][start:end],device=device),
                  torch.as_tensor(raw,device=device),torch.as_tensor(inputs['observed'][start:end],device=device))
            result=model(*args)
            if result.shape!=(end-start,128) or not torch.isfinite(result).all():raise RuntimeError('Inner prediction failed; no case will be dropped')
            predictions.append(result.detach().cpu().numpy())
    return np.concatenate(predictions)

def verify_inner_done(root,public,private,seal_sha):
    require_execution_ready();p=paths(root);public=Path(public);private=Path(private)
    parts=public.resolve().relative_to((p['results']/'P1').resolve()).parts
    if len(parts)!=3 or not parts[2].startswith('seed_'):raise RuntimeError('Inner DONE path is not a registered cell')
    task,variant,sd=parts[0],parts[1],int(parts[2].removeprefix('seed_'))
    if task not in {task_key(t) for t in TASKS} or variant not in tuple(VARIANTS)+('B_ENS',) or sd not in SEEDS:
        raise RuntimeError('Inner DONE path is outside the registered matrix')
    if private.resolve()!=cell_paths(root,task,variant,sd)[1].resolve():raise RuntimeError('Inner private cell path identity mismatch')
    barrier_path=p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json'
    if sha(barrier_path)!=seal_sha:raise RuntimeError('Inner DONE source barrier content changed')
    seal=read_json(barrier_path);entries={(e['task'],e['variant'],int(e['seed'])):e for e in seal['cells']}
    value=read_json(public/'DONE.json')
    if value.get('status')!='INNER_COMPLETE_REPLAYED_SOURCE_SELECTED_WEIGHTS' or value.get('source_barrier_sha256')!=seal_sha:
        raise RuntimeError('Inner DONE identity/seal mismatch')
    if (value.get('task'),value.get('variant'),value.get('seed'))!=(task,variant,sd) or value.get('execution_lock_sha256')!=seal['execution_lock_sha256']:
        raise RuntimeError('Inner DONE task/model/seed execution identity mismatch')
    if value.get('inner_evaluations')!=1 or value.get('outer_evaluations')!=0 or value.get('new_neural_fits')!=0 or value.get('failed_predictions')!=0:
        raise RuntimeError('Inner DONE exposure/failure ledger mismatch')
    components=('B_S','B_R') if variant=='B_ENS' else (variant,)
    expected_weights=[dict(path=entries[task,v,sd]['selected_path'],sha256=entries[task,v,sd]['selected_sha256']) for v in components]
    if value.get('selected_weight_artifacts')!=expected_weights:raise RuntimeError('Inner DONE weights do not match this source-selected cell')
    if variant=='B_ENS':
        ensemble_path=owned(root,seal['ensemble_path']);ensemble=read_json(ensemble_path)
        selected=next(item for item in ensemble['tasks'] if item['task']==task)
        if (sha(ensemble_path)!=seal['ensemble_sha256'] or value.get('ensemble_selection_sha256')!=seal['ensemble_sha256']
                or value.get('ensemble_a')!=selected['selected_a'] or value.get('inference_models')!=2):
            raise RuntimeError('Inner ensemble weight/a/source-selection identity mismatch')
    for path,key in ((private/'inner_predictions.npz','private_predictions_sha256'),(public/'PER_BATTERY.csv','public_per_battery_sha256'),
                     (public/'INNER_METRICS.json','metrics_sha256')):
        if not path.is_file() or sha(path)!=value.get(key):raise RuntimeError('Inner DONE artifact hash mismatch')
    selected=value.get('selected_weight_artifacts',[]);data=value.get('data_artifacts',[])
    expected_data=[relative(root,p['data']/task/name) for name in ('inner_prefix.npz','inner_future_after_barrier.npz')]
    if [item.get('path') for item in data]!=expected_data or any(sha(owned(root,item['path']))!=item['sha256'] for item in selected+data):
        raise RuntimeError('Inner DONE weight/data content changed')
    prefix=load_npz(p['data']/task/'inner_prefix.npz',('ids','domains'));ids,domains=check_ids(prefix['ids'],prefix['domains'])
    prediction=load_npz(private/'inner_predictions.npz',('ids','domains','queries_encoded','support')+METRICS+
        tuple('horizon_'+h+'_'+key for h,_,_ in HORIZONS for key in ('support',)+METRICS))
    order=in_order(prediction,ids,domains)
    if not np.array_equal(order,np.arange(len(ids))):raise RuntimeError('Inner prediction order differs from the frozen prefix cohort')
    if value.get('cohort_ids_sha256')!=digest_json(ids.tolist()) or value.get('cohort_batteries')!=len(ids):
        raise RuntimeError('Inner DONE differs from the actual registered prefix identities')
    future=load_npz(p['data']/task/'inner_future_after_barrier.npz',('ids','domains','target','mask'));order=in_order(future,ids,domains)
    replay,replayed_private=score_complete(prediction['queries_encoded'],future['target'][order],future['mask'][order],domains,ids)
    if digest_json(replay)!=digest_json(read_json(public/'INNER_METRICS.json')):raise RuntimeError('Inner metrics do not replay from the sealed prediction/labels')
    for key,expected in replayed_private.items():
        if key in ('ids','domains'):continue
        if key not in prediction or not np.array_equal(prediction[key],expected,equal_nan=True):
            raise RuntimeError('Private per-battery metrics do not replay from the sealed predictions')
    if value.get('supported_batteries')!=replay['supported_batteries'] or value.get('unsupported_batteries')!=replay['unsupported_batteries']:
        raise RuntimeError('Inner DONE support ledger differs from the actual target support')
    return value

def evaluate_inner(root=ROOT,device='cuda',batch_size=32):
    """Only root invokes this after the actual 56-source seal is registered."""
    require_execution_ready();seal=verify_barrier(root);p=paths(root);barrier_path=p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json';seal_sha=sha(barrier_path)
    entries={(e['task'],e['variant'],e['seed']):e for e in seal['cells']}
    ensemble=read_json(p['report']/'ENSEMBLE_SELECTION.json');selected_a={e['task']:e['selected_a'] for e in ensemble['tasks']}
    from prepare_hcld import materialize_inner_future
    for spec in TASKS:
        task=task_key(spec);verify_barrier(root);inputs,prefix_path=load_inner_prefix(root,task)
        future_path=Path(materialize_inner_future(task,barrier_path))
        if future_path.resolve()!=(p['data']/task/'inner_future_after_barrier.npz').resolve():raise PermissionError('Delayed inner future is not the registered task cache')
        future=load_npz(future_path,('ids','domains','target','mask'));order=in_order(future,inputs['ids'],inputs['domains'])
        target,mask=future['target'][order],future['mask'][order]
        for sd in SEEDS:
            predictions={}
            for variant in tuple(VARIANTS)+('B_ENS',):
                public,private=cell_paths(root,task,variant,sd);public.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
                if (public/'DONE.json').exists():
                    verify_inner_done(root,public,private,seal_sha)
                    saved=load_npz(private/'inner_predictions.npz',('ids','domains','queries_encoded'))
                    predictions[variant]=saved['queries_encoded'][in_order(saved,inputs['ids'],inputs['domains'])];continue
                started=time.perf_counter()
                try:
                    if variant=='B_ENS':
                        a=selected_a[task];queries=a*predictions['B_S']+(1-a)*predictions['B_R']
                        weights=[dict(path=entries[task,v,sd]['selected_path'],sha256=entries[task,v,sd]['selected_sha256']) for v in ('B_S','B_R')]
                    else:
                        entry=entries[task,variant,sd];model=build_model(variant,sd=sd).to(device)
                        load_selected(owned(root,entry['selected_path']),model,entry['execution_identity'])
                        queries=predict(model,inputs,device,batch_size);del model
                        weights=[dict(path=entry['selected_path'],sha256=entry['selected_sha256'])]
                    summary,metrics=score_complete(queries,target,mask,inputs['domains'],inputs['ids'])
                    save_npz(private/'inner_predictions.npz',queries_encoded=queries,**metrics)
                    write_csv(public/'PER_BATTERY.csv',public_battery_rows(metrics,task,variant,sd));write_json(public/'INNER_METRICS.json',summary)
                    done=dict(status='INNER_COMPLETE_REPLAYED_SOURCE_SELECTED_WEIGHTS',task=task,variant=variant,seed=int(sd),source_barrier_sha256=seal_sha,
                        execution_lock_sha256=sha(p['lock']),selected_weight_artifacts=weights,
                        data_artifacts=[dict(path=relative(root,path),sha256=sha(path)) for path in (prefix_path,future_path)],
                        private_predictions_sha256=sha(private/'inner_predictions.npz'),public_per_battery_sha256=sha(public/'PER_BATTERY.csv'),
                        metrics_sha256=sha(public/'INNER_METRICS.json'),cohort_ids_sha256=digest_json(inputs['ids'].tolist()),cohort_batteries=len(inputs['ids']),
                        failed_predictions=0,supported_batteries=summary['supported_batteries'],unsupported_batteries=summary['unsupported_batteries'],
                        seconds=time.perf_counter()-started,inner_evaluations=1,outer_evaluations=0,new_neural_fits=0)
                    if variant=='B_ENS':done.update(ensemble_a=selected_a[task],inference_models=2,ensemble_selection_sha256=seal['ensemble_sha256'])
                    write_json(public/'DONE.json',done);predictions[variant]=queries
                except BaseException as error:
                    write_json(public/'INNER_FAILURE.json',dict(status='ENGINEERING_BLOCKED_NO_CASE_DROPPED',exception_type=type(error).__name__,message=str(error),
                        cohort_batteries=len(inputs['ids']),source_barrier_sha256=seal_sha,outer_evaluations=0));raise
    return summarize(root)

def paired_bootstrap(rows,replicates=2000,sd=20261018):
    """Mean seeds first; paired domain/battery draws shared by all models."""
    variants=tuple(VARIANTS)+('B_ENS',);grouped={}
    for row in rows:
        if row['horizon']!='full':continue
        group=grouped.setdefault((row['domain'],row['battery']),{});pair=(row['variant'],int(row['seed']))
        if pair in group:raise ValueError('Duplicated physical battery/model/seed observation')
        group[pair]=row
    required=set(itertools.product(variants,SEEDS))
    for group in grouped.values():
        if set(group)!=required:raise ValueError('Comparisons require the complete matched cohort and all seeds')
        if len({int(r['support']) for r in group.values()})!=1:raise ValueError('Prediction support differs between models/seeds')
    domains=sorted({key[0] for key in grouped});keys=sorted(grouped)
    if len(domains)!=len(TASKS):raise ValueError('All four inner domains, including unsupported domains, must be present')
    values=np.full((len(variants),len(keys)),np.nan);supported=np.zeros(len(keys),dtype=bool)
    for i,key in enumerate(keys):
        group=grouped[key];supported[i]=all(int(r['support'])>0 for r in group.values())
        for j,variant in enumerate(variants):
            scores=[group[variant,seed]['mape'] for seed in SEEDS]
            if supported[i]:
                if any(v is None or not math.isfinite(float(v)) for v in scores):raise ValueError('Nonfinite error on supported prediction')
                values[j,i]=np.mean(scores)
    pools={d:np.asarray([i for i,key in enumerate(keys) if key[0]==d and supported[i]],dtype=np.int64) for d in domains}
    missing=[d for d,pool in pools.items() if not len(pool)];available=[pool for pool in pools.values() if len(pool)]
    point=np.mean(np.stack([values[:,pool].mean(1) for pool in available]),axis=0) if available else np.full(len(variants),np.nan)
    draws=None
    if not missing:
        rng=np.random.default_rng(sd);draws=np.zeros((replicates,len(variants)))
        for rep in range(replicates):
            means=[]
            for domain_index in rng.integers(0,len(domains),size=len(domains)):
                pool=pools[domains[domain_index]];indices=rng.choice(pool,size=len(pool),replace=True);means.append(values[:,indices].mean(1))
            draws[rep]=np.mean(means,axis=0)
    comparisons=[]
    for candidate,control in COMPARISONS:
        ci,co=variants.index(candidate),variants.index(control);delta=values[co]-values[ci];eligible=delta[supported]
        interval=np.quantile(draws[:,co]-draws[:,ci],[.025,.975]).tolist() if draws is not None else [None,None]
        comparisons.append(dict(candidate=candidate,control=control,gain_pp=finite(point[co]-point[ci]) if not missing else None,
            supported_domain_gain_pp=finite(point[co]-point[ci]),bootstrap_ci95_low_pp=interval[0],bootstrap_ci95_high_pp=interval[1],
            per_domain_gain_pp={d:finite(np.mean(delta[pool])) if len(pool) else None for d,pool in pools.items()},
            total_batteries=len(keys),supported_batteries=int(supported.sum()),unsupported_batteries=int((~supported).sum()),unsupported_domains=missing,
            improved_battery_fraction=float(np.mean(eligible>0)) if len(eligible) else None,worsened_battery_fraction=float(np.mean(eligible<0)) if len(eligible) else None,
            tied_battery_fraction=float(np.mean(eligible==0)) if len(eligible) else None,bootstrap_replicates=replicates if draws is not None else 0,
            bootstrap_seed=sd,seed_count=len(SEEDS),domain_count=len(domains),
            inference_scope='seed mean per battery; equal domains; paired domain/battery resampling; historical development domains'))
    return comparisons

def domain_rows(rows):
    groups={}
    for row in rows:groups.setdefault((row['variant'],row['domain'],row['horizon'],int(row['seed'])),[]).append(row)
    result=[]
    for (variant,domain,horizon,sd),items in sorted(groups.items()):
        selected=[r for r in items if r['support']>0]
        result.append(dict(variant=variant,domain=domain,horizon=horizon,seed=sd,total_batteries=len(items),supported_batteries=len(selected),
            unsupported_batteries=len(items)-len(selected),supported_points=sum(r['support'] for r in items),
            **{name:float(np.mean([r[name] for r in selected])) if selected else None for name in METRICS}))
    return result

def summarize(root=ROOT):
    require_execution_ready();verify_barrier(root);p=paths(root);seal_sha=sha(p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json')
    rows=[];cells=[];cohorts={}
    for task,variant,sd in [(task_key(t),v,int(s)) for t,v,s in itertools.product(TASKS,tuple(VARIANTS)+('B_ENS',),SEEDS)]:
        public,private=cell_paths(root,task,variant,sd);done=verify_inner_done(root,public,private,seal_sha)
        names=('ids','domains','queries_encoded','support')+METRICS+tuple('horizon_'+h+'_'+key for h,_,_ in HORIZONS for key in ('support',)+METRICS)
        value=load_npz(private/'inner_predictions.npz',names);ids,domains=check_ids(value['ids'],value['domains']);cohort=tuple(zip(ids.tolist(),domains.tolist()))
        if task in cohorts and cohorts[task]!=cohort:raise RuntimeError('Inner models/seeds do not use exactly the same ordered cohort')
        cohorts[task]=cohort
        if done.get('cohort_ids_sha256')!=digest_json(ids.tolist()) or done.get('cohort_batteries')!=len(ids):raise RuntimeError('DONE cohort identity mismatch')
        rows.extend(public_battery_rows(value,task,variant,sd));metrics=read_json(public/'INNER_METRICS.json')
        cells.append(dict(task=task,variant=variant,seed=sd,total_batteries=len(ids),domain_macro_mape=metrics['domain_macro_mape'],
            supported_domain_macro_mape=metrics['supported_domain_macro_mape'],supported_batteries=metrics['supported_batteries'],
            unsupported_batteries=metrics['unsupported_batteries'],supported_points=metrics['supported_points'],failed_predictions=done['failed_predictions'],
            selected_weight_sha256=[item['sha256'] for item in done['selected_weight_artifacts']]))
    comparisons=paired_bootstrap(rows);domains=domain_rows(rows)
    write_csv(p['results']/'PER_BATTERY_SEED.csv',rows);write_csv(p['results']/'DOMAIN_HORIZON_SEED.csv',domains)
    write_csv(p['results']/'COMPARISONS.csv',[{**{k:v for k,v in r.items() if k not in ('per_domain_gain_pp','unsupported_domains')},
        'per_domain_gain_pp':json.dumps(r['per_domain_gain_pp'],sort_keys=True),'unsupported_domains':json.dumps(r['unsupported_domains'])} for r in comparisons])
    write_json(p['results']/'COMPARISONS.json',comparisons);models=[]
    for variant in tuple(VARIANTS)+('B_ENS',):
        selected=[r for r in domains if r['variant']==variant and r['horizon']=='full']
        per_domain={d:[r['mape'] for r in selected if r['domain']==d] for d in sorted({r['domain'] for r in selected})}
        means={d:float(np.mean(v)) if all(x is not None for x in v) else None for d,v in per_domain.items()}
        models.append(dict(variant=variant,domain_macro_mape=float(np.mean(list(means.values()))) if all(v is not None for v in means.values()) else None,
            per_domain_mape=means,source_fits=0 if variant=='B_ENS' else 8,seed_count=len(SEEDS),domain_count=len(means)))
    summary=dict(status='REPORT_READY_NEEDS_INTERPRETATION',source_barrier_sha256=seal_sha,expected_neural_fits=56,verified_source_fits=56,
        verified_inner_neural_cells=56,verified_inner_ensemble_cells=8,new_neural_fits_in_finalizer=0,source_only_ensemble_searches=20,
        ensemble_inference_models=2,outer_evaluations=0,historical_domains_remain_development_exposed=True,
        aggregation='mean seed per matched battery, then equal domains',models=models,cells=cells,practical_gain_reference_pp=.05,
        worst_domain_harm_reference_pp=.20,research_recommendation='REPORT_READY_NEEDS_INTERPRETATION',automatic_followup_authorized=False)
    write_json(p['results']/'SUMMARY.json',summary)
    write_csv(p['results']/'SUMMARY.csv',[dict(variant=r['variant'],domain_macro_mape=r['domain_macro_mape'],per_domain_mape=json.dumps(r['per_domain_mape'],sort_keys=True),
        source_fits=r['source_fits'],seed_count=r['seed_count'],domain_count=r['domain_count']) for r in models])
    names=('PER_BATTERY_SEED.csv','DOMAIN_HORIZON_SEED.csv','COMPARISONS.csv','COMPARISONS.json','SUMMARY.json','SUMMARY.csv')
    result=dict(status='REPORT_READY_NEEDS_INTERPRETATION',source_barrier_sha256=seal_sha,source_selected=56,verified_source_completions=56,
        verified_inner_neural_completions=56,verified_inner_ensemble_completions=8,outer_evaluations=0,
        research_recommendation='REPORT_READY_NEEDS_INTERPRETATION',public_artifacts={name:sha(p['results']/name) for name in names})
    write_json(p['report']/'FINALIZE_STATUS.json',result);return result

def status(root=ROOT):
    p=paths(root);cells=expected_cells()
    return dict(expected_P1_units=56,selected_markers=sum((cell_paths(root,*c)[0]/'SELECTED.json').exists() for c in cells),
        source_completion_markers=sum((cell_paths(root,*c)[0]/'SOURCE_DONE.json').exists() for c in cells),
        inner_completion_markers=sum((cell_paths(root,*c)[0]/'DONE.json').exists() for c in cells),markers_are_not_verified_completions=True,
        barrier_present=(p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json').exists(),outer_evaluations_by_finalizer=0,
        final_status=read_json(p['report']/'FINALIZE_STATUS.json') if (p['report']/'FINALIZE_STATUS.json').exists() else None)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('barrier','inner','summary','status'));parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=32);args=parser.parse_args()
    if args.batch_size<1:parser.error('batch-size must be positive')
    if args.action=='status':value=status()
    elif args.action=='barrier':value=build_barrier()
    elif args.action=='inner':value=evaluate_inner(device=args.device,batch_size=args.batch_size)
    else:value=summarize()
    safe={key:value[key] for key in ('status','selected_count','source_selected','verified_inner_neural_completions') if key in value}
    print(json.dumps(value if args.action=='status' else safe,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
