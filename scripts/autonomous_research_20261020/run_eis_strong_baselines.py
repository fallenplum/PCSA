"""Locked 24 source units / 108 fits; OOF prediction starts after all final fits."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import sklearn
import torch

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PROTOCOL=ROOT/'report/autonomous_research_20261020/EIS_STRONG_BASELINE_PROTOCOL.md'


def module(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value)
    return value


f=module('eis_strong_baseline_features')
t=module('eis_strong_baseline_training')
m=module('eis_strong_baseline_metrics')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,obj):
    with Path(path).open('w',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def array_sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def identity():
    files=[Path(__file__),HERE/'eis_strong_baseline_features.py',HERE/'eis_strong_baseline_training.py',
           HERE/'eis_strong_baseline_metrics.py',PROTOCOL,
           ROOT/'report/autonomous_research_20261020/EIS_SOURCE_PRODUCT_CLOCK_TIE_PROTOCOL.md',
           ROOT/'report/autonomous_research_20261020/EIS_STRONG_BASELINE_TRAINING_CORE_ACCEPTANCE.json',
           ROOT/'report/autonomous_research_20261020/EIS_STRONG_BASELINE_ENGINEERING_ACCEPTANCE.md']
    files += [ROOT/'tests'/name for name in ('test_eis_strong_baseline_features.py',
              'test_eis_strong_baseline_training.py','test_eis_strong_baseline_metrics.py','test_run_eis_strong_baselines.py')]
    return {p.name:sha(p) for p in files}


def environment():
    return dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,torch=str(torch.__version__))


def verify_runtime(lock):
    if environment()!=lock['environment']:
        raise ValueError('FROZEN_RUNTIME_VERSION_CHANGED')
    actual={str(seed):t.state_dict_sha256(t.make_mlp(683,seed)) for seed in (42,3407)}
    if actual!=lock['initial_MLP_sha256']:
        raise ValueError('FROZEN_INITIAL_STATE_CHANGED')


def parameter_contract():
    return dict(
        Ridge_candidates=[t.Ridge(alpha=a,fit_intercept=True,solver='cholesky').get_params() for a in (.1,10.,1000.)],
        ET_candidates=[t.ExtraTreesRegressor(n_estimators=300,max_features=1.0,min_samples_leaf=leaf,
                        n_jobs=1,random_state=2024).get_params() for leaf in (1,3)],
        MLP=dict(layers=[683,128,64,1],activation='GELU_approximate_none',dropout=0,
                 last_weight_and_bias='zero',seeds=[42,3407],learning_rate=.001,weight_decay=.0001,
                 betas=[.9,.999],eps=1e-8,amsgrad=False,batch_size=256,max_epochs=100,patience=10,
                 loss='globally_mean_one_cell_weighted_batch_MSE',final_epochs='ceil_median_two_inner_best',device='cpu'),
        artificial_debug=dict(Ridge_fits=1,ET_fits=1,MLP_fits=1,MLP_optimizer_updates=2,formal_fits=0))


def plans():
    units=[];fit_manifest=[]
    for family in ('RIDGE','ET','MLP'):
        for arm in ('H','HEIS'):
            for fold in range(3):
                for seed in ((42,3407) if family=='MLP' else (2024,)):
                    uid=f'{family}_{arm}_F{fold}_S{seed}'
                    params=([dict(alpha=x) for x in (.1,10.,1000.)] if family=='RIDGE' else
                            [dict(min_leaf=x) for x in (1,3)] if family=='ET' else [dict()])
                    units.append(dict(index=len(units),uid=uid,family=family,arm=arm,fold=fold,seed=seed,
                                      parameters=params,expected_fits=len(params)*2+1))
                    for candidate,param in enumerate(params):
                        for inner in range(2):
                            fit_manifest.append(dict(unit=uid,fit=f'C{candidate}_I{inner}',role='inner',**param))
                    fit_manifest.append(dict(unit=uid,fit='FINAL',role='final'))
    assert len(units)==24 and len(fit_manifest)==108
    return units,fit_manifest


def check_locations(private,public):
    if not private.resolve().is_relative_to((ROOT/'.cache').resolve()):
        raise ValueError('PRIVATE_CACHE_NAMESPACE')
    if not public.resolve().is_relative_to((ROOT/'results/autonomous_research_20261020').resolve()):
        raise ValueError('PUBLIC_NAMESPACE')


def load_product(directory):
    receipt=json.loads((directory/'PRIVATE_PRODUCT_RECEIPT.json').read_bytes())
    if receipt['status']!='PASS_FIXED_SOURCE_DATA_PRODUCT' or receipt['all_source_cells_qualified'] is not True or receipt['source_cells']!=24:
        raise ValueError('SOURCE_PRODUCT_NOT_QUALIFIED')
    if receipt['expected_roles']!=5616:
        raise ValueError('SOURCE_PRODUCT_ROLE_CONTRACT_CHANGED')
    if sha(directory/'PRODUCT.npz')!=receipt['product_sha256'] or sha(directory/'CELL_METADATA.json')!=receipt['cell_metadata_sha256']:
        raise ValueError('PRODUCT_IDENTITY_CHANGED')
    with np.load(directory/'PRODUCT.npz',allow_pickle=False) as archive:
        product={k:archive[k] for k in archive.files}
    metadata=json.loads((directory/'CELL_METADATA.json').read_bytes())
    if len(metadata)!=24 or [x['index'] for x in metadata]!=list(range(24)) or not product['cell_qualification'].all():
        raise ValueError('PRODUCT_COHORT_OR_QUALIFICATION')
    if not np.array_equal(product['conditional_query_mask'],np.stack([f.evaluation_support(product,i) for i in range(24)])):
        raise ValueError('SOURCE_PRODUCT_SUPPORT_DISAGREEMENT')
    return product,metadata,receipt


def prepare(product_root,private,public):
    check_locations(private,public)
    private.mkdir(parents=True,exist_ok=False);public.mkdir(parents=True,exist_ok=False)
    product,metadata,receipt=load_product(product_root)
    channels=[x['channel'] for x in metadata];folds=f.fixed_folds(channels)
    units,manifest=plans()
    np.savez_compressed(private/'SPLIT.npz',folds=folds)
    dump(private/'UNITS.json',units);dump(private/'FIT_MANIFEST.json',manifest)
    initial={str(seed):t.state_dict_sha256(t.make_mlp(683,seed)) for seed in (42,3407)}
    binding={name:sha(product_root/name) for name in ('PRODUCT.npz','PRIVATE_PRODUCT_RECEIPT.json','CELL_METADATA.json')}
    lock=dict(schema='EIS_STRONG_BASELINE_EXECUTION_LOCK_V1',identity=identity(),product_root=str(product_root.resolve()),
              product_binding=binding,split_sha256=sha(private/'SPLIT.npz'),units_sha256=sha(private/'UNITS.json'),
              fit_manifest_sha256=sha(private/'FIT_MANIFEST.json'),initial_MLP_sha256=initial,
              environment=environment(),public_root=str(public.resolve()),
              device='cpu',torch_threads=2,OMP_NUM_THREADS=2,MKL_NUM_THREADS=2,expected_fits=108,expected_units=24,
              parameters=parameter_contract(),source_assumption='V2_nondecreasing_GCPL_data_observed_revision_V1_STOP_retained')
    dump(private/'LOCK.json',lock)
    result=dict(status='PREPARED_BEFORE_FITTING',formal_fits=0,units=24,planned_fits=108,inner_fits=84,final_fits=24,
                identity=identity(),product_binding=binding,private_lock_sha256=sha(private/'LOCK.json'),
                split_sha256=lock['split_sha256'],initial_MLP_sha256=initial,environment=lock['environment'],
                device='cpu',threads=2,primary_pair='ET_HEIS_vs_ET_H',source_cells=24,source_channels=8,
                parameters=lock['parameters'],source_assumption=lock['source_assumption'])
    dump(public/'EXECUTION_PREPARE.json',result)
    return result


def bound_inputs(private):
    lock=json.loads((private/'LOCK.json').read_bytes())
    if lock['identity']!=identity() or lock['expected_fits']!=108 or lock['expected_units']!=24:
        raise ValueError('FROZEN_EXECUTION_IDENTITY_CHANGED')
    public_prepare=json.loads((Path(lock['public_root'])/'EXECUTION_PREPARE.json').read_bytes())
    if public_prepare['private_lock_sha256']!=sha(private/'LOCK.json'):
        raise ValueError('PUBLISHED_EXECUTION_LOCK_CHANGED')
    verify_runtime(lock)
    for name,key in [('SPLIT.npz','split_sha256'),('UNITS.json','units_sha256'),('FIT_MANIFEST.json','fit_manifest_sha256')]:
        if sha(private/name)!=lock[key]:
            raise ValueError('FROZEN_MANIFEST_CHANGED')
    root=Path(lock['product_root'])
    if any(sha(root/name)!=digest for name,digest in lock['product_binding'].items()):
        raise ValueError('BOUND_PRODUCT_CHANGED')
    product,metadata,_=load_product(root)
    with np.load(private/'SPLIT.npz',allow_pickle=False) as z:
        folds=z['folds']
    return lock,product,metadata,folds,json.loads((private/'UNITS.json').read_bytes())


def one_fit(unit,tag,param,fit_cells,val_cells,product,unit_root,fixed_epochs=None):
    directory=unit_root/tag;directory.mkdir(exist_ok=False)
    with (directory/'CLAIM.json').open('x') as stream:
        json.dump(dict(status='CLAIMED_ONCE'),stream)
    scaler=f.fit_scaler(product,fit_cells)
    np.savez_compressed(directory/'SCALER.npz',**scaler)
    train=f.rows(product,fit_cells,unit['arm'],scaler)
    val=None if val_cells is None else f.rows(product,val_cells,unit['arm'],scaler)
    spec=t.FitSpec(family=unit['family'],seed=unit['seed'],device='cpu',**param)
    started=time.time()
    fitted=t.fit_model(spec,train['X'],train['y'],train['cells'],
                       validation=None if val is None else t.ValidationData(val['X'],val['y'],val['cells']),
                       fixed_epochs=fixed_epochs)
    if unit['family']=='MLP':
        expected=t.state_dict_sha256(t.make_mlp(683,unit['seed']))
        if fitted.metadata['initial_state_sha256']!=expected:
            raise ValueError('INITIALIZATION_CHANGED')
    checkpoint=t.save_model(fitted,directory/'MODEL')
    replay=t.load_model(directory/'MODEL',device='cpu')
    check=train if val is None else val
    p1=t.predict_model(fitted,check['X']);p2=t.predict_model(replay,check['X'])
    maximum=float(np.max(np.abs(p1-p2))*35)
    if maximum>1e-5:
        raise ValueError('CHECKPOINT_RESTORE_DISAGREEMENT')
    record=dict(status='COMPLETE',tag=tag,parameter=param,spec=asdict(spec),fit_cells=fit_cells,val_cells=val_cells,
                supervised_rows=len(train['y']),input_sha256=array_sha(train['X']),target_sha256=array_sha(train['y']),
                scaler_sha256=sha(directory/'SCALER.npz'),checkpoint=checkpoint,
                metadata=fitted.metadata,restoration_max_abs_mAh=maximum,seconds=time.time()-started)
    dump(directory/'DONE.json',record)
    return record


def run_unit(private,public,index):
    check_locations(private,public)
    lock,p,metadata,folds,units=bound_inputs(private)
    if not 0<=index<len(units):
        raise ValueError('UNKNOWN_UNIT_INDEX')
    if any(not (private/u['uid']/'DONE.json').exists() for u in units[:index]):
        raise ValueError('SERIAL_ORDER_PREDECESSOR_INCOMPLETE')
    unit=units[index];directory=private/unit['uid'];directory.mkdir(exist_ok=False)
    ledger=dict(status='RUNNING',unit=unit,fits=[],private_lock_sha256=sha(private/'LOCK.json'))
    dump(directory/'CLAIM.json',dict(status='CLAIMED_ONCE_NO_RETRY'))
    try:
        outer_train=np.flatnonzero(folds!=unit['fold']).tolist()
        inner_folds=sorted(set(folds[outer_train].tolist()))
        scores=[]
        for candidate,param in enumerate(unit['parameters']):
            group=[]
            for inner,val_fold in enumerate(inner_folds):
                fit_cells=[i for i in outer_train if folds[i]!=val_fold]
                val_cells=[i for i in outer_train if folds[i]==val_fold]
                record=one_fit(unit,f'C{candidate}_I{inner}',param,fit_cells,val_cells,p,directory)
                ledger['fits'].append(record);group.append(record)
                dump(directory/'PROGRESS.json',ledger)
            scores.append(float(np.mean([x['metadata']['validation_mae_mAh'] for x in group])))
        selected=int(np.argmin(scores))
        selected_param=unit['parameters'][selected]
        final_epochs=None
        if unit['family']=='MLP':
            final_epochs=t.ceil_median_epoch([r['metadata']['selected_epoch'] for r in ledger['fits']])
        final=one_fit(unit,'FINAL',selected_param,outer_train,None,p,directory,fixed_epochs=final_epochs)
        ledger['fits'].append(final)
        if len(ledger['fits'])!=unit['expected_fits']:
            raise ValueError('UNIT_FIT_COUNT_CHANGED')
        ledger.update(status='COMPLETE',selected_candidate=selected,inner_candidate_macro_mae_mAh=scores,
                      final_epochs=final_epochs,completed_fits=len(ledger['fits']))
        dump(directory/'DONE.json',ledger)
        result=dict(status='COMPLETE_SOURCE_TRAINING_UNIT',unit_id=unit['uid'],unit_index=index,
                    completed_fits=len(ledger['fits']),inner_fits=len(ledger['fits'])-1,final_fits=1,
                    optimizer_updates=sum(x['metadata']['optimizer_updates'] for x in ledger['fits']),
                    selected_parameter=selected_param,final_epochs=final_epochs,OOF_predictions=0,
                    checkpoint_restore_max_abs_mAh=max(x['restoration_max_abs_mAh'] for x in ledger['fits']),
                    private_unit_receipt_sha256=sha(directory/'DONE.json'),private_lock_sha256=sha(private/'LOCK.json'),
                    final_scaler_sha256=final['scaler_sha256'])
        dump(public/f'UNIT_{index:02d}.json',result)
        return result
    except Exception as error:
        ledger.update(status='FAILED_NO_RETRY',error_type=type(error).__name__,error=str(error))
        dump(directory/'FAILED.json',ledger)
        dump(public/f'UNIT_{index:02d}_FAILED.json',dict(status='FAILED_SOURCE_UNIT_NO_RETRY',unit_index=index,
             completed_fits=len(ledger['fits']),error_type=type(error).__name__,OOF_predictions=0))
        raise


def evaluate(private,public):
    check_locations(private,public)
    lock,p,metadata,folds,units=bound_inputs(private)
    completed=[json.loads((private/u['uid']/'DONE.json').read_bytes()) for u in units]
    if sum(x['completed_fits'] for x in completed)!=108 or any(x['status']!='COMPLETE' for x in completed):
        raise ValueError('ALL_TRAINING_REQUIRED_BEFORE_OOF')
    artifact_checks=verify_artifacts(private,public,units,completed)
    with (private/'EVALUATION_CLAIM.json').open('x') as stream:
        json.dump(dict(status='CLAIMED_ONCE_AFTER_ALL_FITS'),stream)
    predictions={};inference_records=[]
    for unit in units:
        final=private/unit['uid']/'FINAL'
        with np.load(final/'SCALER.npz',allow_pickle=False) as z:
            scaler={k:z[k] for k in z.files}
        model=t.load_model(final/'MODEL',device='cpu')
        held=np.flatnonzero(folds==unit['fold']).tolist()
        data=f.prediction_rows(p,held,unit['arm'],scaler)
        output=data['anchor']+35*t.predict_model(model,data['X'])
        key=f"{unit['family']}_{unit['arm']}_S{unit['seed']}"
        if key not in predictions:
            predictions[key]=np.full((24,96),np.nan)
        predictions[key][data['cells'],data['h']-1]=output
        inference_records.append(dict(unit=unit['uid'],queries=len(output),held_cells=held,
                                      input_sha256=array_sha(data['X'])))
    predictions.update(f.direct_predictions(p))
    support=np.stack([f.evaluation_support(p,i) for i in range(24)])
    np.savez_compressed(private/'OOF_PREDICTIONS.npz',**predictions,targets=p['targets'],mask=support,
                        input_support=p['future_actions_mask'].all(axis=2).cumprod(axis=1).astype(bool))
    detailed={key:{w:m.cell_risks(pred,p['targets'],support,w) for w in m.WINDOWS} for key,pred in predictions.items()}
    records={}
    for family in ('RIDGE','ET','MLP'):
        for arm in ('H','HEIS'):
            key=f"{'Ridge' if family=='RIDGE' else family}_{arm}"
            seeds=(42,3407) if family=='MLP' else (2024,)
            records[key]={w:m.mean_seed_risks([detailed[f'{family}_{arm}_S{s}'][w] for s in seeds]) for w in m.WINDOWS}
    channels=[x['channel'] for x in metadata]
    rate_records={}
    for name,mask in m.rate_strata(p['future_actions'],support).items():
        rate_records[name]=dict(control=m.cell_risks(predictions['ET_H_S2024'],p['targets'],mask,'far'),
                               candidate=m.cell_risks(predictions['ET_HEIS_S2024'],p['targets'],mask,'far'))
    gate=m.gate(records,channels,rate_records)
    dump(private/'CELL_METRICS.json',dict(by_seed=detailed,mean_seed_risks=records,rate_records=rate_records,
                                         inference=inference_records,gate=gate))
    aggregates={key:{w:m.aggregate(r) for w,r in windows.items()} for key,windows in records.items()}
    direct={key:{w:m.aggregate(detailed[key][w]) for w in m.WINDOWS} for key in ('persistence','prefix_OLS')}
    by_seed={key:{w:m.aggregate(r) for w,r in windows.items()} for key,windows in detailed.items() if '_S' in key}
    comparisons={family:{w:m.comparison(records[family+'_H'][w],records[family+'_HEIS'][w],channels) for w in m.WINDOWS}
                 for family in ('Ridge','ET','MLP')}
    fold_groups={};channel_groups={};prefix_groups={}
    channel_names=sorted(set(channels))
    for key,windows in records.items():
        fold_groups[key]={str(fold):{w:m.aggregate([r for r in rows if folds[r['cell']]==fold]) for w,rows in windows.items()} for fold in range(3)}
        channel_groups[key]={f'G{i:02d}':{w:m.aggregate([r for r in rows if channels[r['cell']]==group])
                                         for w,rows in windows.items()} for i,group in enumerate(channel_names)}
        prefix_groups[key]={name:{w:m.aggregate([r for r in rows if bool(p['prefix_q_mask'][r['cell'],1:].all())==complete])
                                  for w,rows in windows.items()} for name,complete in [('all_20_slots',True),('missing_early_slots',False)]}
    per_h={}
    for key,pred in predictions.items():
        per_h[key]=[dict(h=j+1,support=int(support[:,j].sum()),
                        mae_mAh=float(np.abs(pred[:,j][support[:,j]]-p['targets'][:,j][support[:,j]]).mean()) if support[:,j].any() else None) for j in range(96)]
    result=dict(status='COMPLETE_FIXED_SOURCE_STRONG_BASELINES',formal_fits_completed=108,failed_fits=0,
                unstarted_fits=0,source_units_completed=24,OOF_model_inferences=24,source_cells=24,source_channels=8,
                optimizer_updates=sum(r['metadata']['optimizer_updates'] for c in completed for r in c['fits']),
                checkpoint_restore_checks=108,checkpoint_restore_max_abs_mAh=max(r['restoration_max_abs_mAh'] for c in completed for r in c['fits']),
                pre_OOF_artifact_checks=artifact_checks,
                aggregates=aggregates,by_seed=by_seed,direct_functions=direct,comparisons=comparisons,
                by_source_fold=fold_groups,by_anonymous_channel=channel_groups,by_prefix_support=prefix_groups,per_h=per_h,gate=gate,
                private_prediction_sha256=sha(private/'OOF_PREDICTIONS.npz'),private_cell_metrics_sha256=sha(private/'CELL_METRICS.json'),
                private_lock_sha256=sha(private/'LOCK.json'),sealed_evaluations=0,
                scope='offline_realized_current_conditional_source_OOF_not_online_or_intrinsic_SOH_or_new_architecture')
    dump(public/'FINAL_RESULTS.json',result)
    dump(private/'EVALUATION_DONE.json',dict(status=result['status'],public_result_sha256=sha(public/'FINAL_RESULTS.json'),
                                           predictions_sha256=result['private_prediction_sha256']))
    return dict(status=result['status'],fits=108,units=24,gate=gate,
                aggregates={k:{w:v['mae'] for w,v in x.items()} for k,x in aggregates.items()})


def verify_artifacts(private,public,units,completed):
    """Check every bound fit/scaler/weight before any held-out model call."""
    checked=0
    for unit,receipt in zip(units,completed):
        directory=private/unit['uid']
        published=json.loads((public/f"UNIT_{unit['index']:02d}.json").read_bytes())
        if published['private_unit_receipt_sha256']!=sha(directory/'DONE.json') or published['private_lock_sha256']!=sha(private/'LOCK.json'):
            raise ValueError('PUBLISHED_UNIT_RECEIPT_BINDING_CHANGED')
        if receipt['unit']!=unit or receipt['completed_fits']!=unit['expected_fits']:
            raise ValueError('UNIT_PLAN_CHANGED')
        expected={f'C{candidate}_I{inner}' for candidate in range(len(unit['parameters'])) for inner in range(2)} | {'FINAL'}
        if {r['tag'] for r in receipt['fits']}!=expected or len(receipt['fits'])!=len(expected):
            raise ValueError('FIT_LIST_CHANGED')
        for fit in receipt['fits']:
            path=directory/fit['tag']
            if json.loads((path/'DONE.json').read_bytes())!=fit or fit['status']!='COMPLETE':
                raise ValueError('FIT_RECEIPT_CHANGED')
            if sha(path/'SCALER.npz')!=fit['scaler_sha256']:
                raise ValueError('SAVED_SCALER_CHANGED')
            manifest=json.loads((path/'MODEL/MODEL_MANIFEST.json').read_bytes())
            if manifest!=fit['checkpoint'] or manifest['model_file'] not in ('MODEL.pt','MODEL.joblib'):
                raise ValueError('CHECKPOINT_MANIFEST_CHANGED')
            if sha(path/'MODEL'/manifest['model_file'])!=manifest['model_sha256'] or sha(path/'MODEL/MODEL_METADATA.json')!=manifest['metadata_sha256']:
                raise ValueError('CHECKPOINT_BYTES_CHANGED')
            if json.loads((path/'MODEL/MODEL_METADATA.json').read_bytes())!=fit['metadata']:
                raise ValueError('FIT_CHECKPOINT_METADATA_CHANGED')
            checked+=1
    if checked!=108:
        raise ValueError('ARTIFACT_FIT_COUNT')
    return dict(status='PASS_BEFORE_OOF',fits=checked,scalers=checked,checkpoints=checked,units=24)


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    for command in ('prepare','run-unit','evaluate'):
        p=sub.add_parser(command);p.add_argument('--private-root',type=Path,required=True);p.add_argument('--public-root',type=Path,required=True)
        if command=='prepare':p.add_argument('--product-root',type=Path,required=True)
        if command=='run-unit':p.add_argument('--index',type=int,required=True)
    args=parser.parse_args();torch.set_num_threads(2)
    if os.environ.get('OMP_NUM_THREADS')!='2' or os.environ.get('MKL_NUM_THREADS')!='2':
        raise ValueError('EXPLICIT_THREAD_ENV_REQUIRED')
    if args.command=='prepare':result=prepare(args.product_root,args.private_root,args.public_root)
    elif args.command=='run-unit':result=run_unit(args.private_root,args.public_root,args.index)
    else:result=evaluate(args.private_root,args.public_root)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
