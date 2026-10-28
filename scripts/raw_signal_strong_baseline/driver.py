"""Run the entire fixed RAW-content and same-feature baseline contract."""
from __future__ import annotations
import json,time,traceback
import torch
from . import common as c,data,features,ridge,train,readout
from .model import build,ARMS
from .publication import publish

TRAINING={'max_successful_updates':800,'max_attempts':1000,'eval_every':25,'patience':6,
    'minimum_updates':200,'lr':.0003,'weight_decay':.0001,'batch_size':32,'clip_norm':1.,
    'precision':'CUDA_FP16_training_FP32_evaluation','loss':'original_masked_query_MSE_encoded_V1.1',
    'selection':'full_native_group_macro_MAE_cell_pair_source','effective_total':6400,
    'physical_total_including_recovery':6600,'max_epochs_is_budget':False}

def frozen_paths():
    paths=[p for p in (c.ROOT/'scripts/raw_signal_strong_baseline').glob('*.py') if p.name!='metadata_recovery.py']
    paths.extend((c.ROOT/'tests').glob('test_raw_signal*.py'))
    paths.append(c.ROOT/'scripts/run_raw_signal_strong_baseline.py')
    old=c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')
    paths.extend(c.ROOT/p for p in old['code_sha256'])
    return sorted(set(paths))

def prepare():
    if c.LOCK.exists():
        lock=c.read(c.LOCK)
        for p,h in lock['code_sha256'].items():c.require(c.sha(c.ROOT/p)==h,'FROZEN_CODE_CHANGED_'+p)
        c.require(c.sha(c.CONFIG)==lock['config_sha256'] and c.sha(c.PRIVATE/'DATA_MANIFEST.json')==lock['data_manifest_sha256'],'FROZEN_CONFIG_OR_DATA_CHANGED')
        return lock
    torch.set_num_threads(4)
    if not (c.PRIVATE/'DATA_MANIFEST.json').exists():data.prepare()
    acceptance={}
    for split in c.SPLITS:
        a,b=data.load_pack(split,'train'),data.load_pack(split,'val')
        acceptance[split]=ridge.replay_selected_baseline(split,a,b)
    c.write(c.PUBLIC/'BASELINE_REPLAY.json',acceptance)
    units=[];hashes={}
    for seed in c.SEEDS:
        for arm in ARMS:
            model,h=build(arm,seed,'cpu');hashes[(arm,seed)]=h;del model
        c.require(hashes[(ARMS[0],seed)]==hashes[(ARMS[1],seed)],'PAIRED_FULL_INITIALIZATION_CHANGED')
    for split in c.SPLITS:
        for seed in c.SEEDS:
            for arm in ARMS:
                units.append(dict(unit_id=split+'__'+arm+'__seed'+str(seed),split=split,arm=arm,model=arm,seed=seed,**hashes[(arm,seed)]))
    ru=[dict(unit_id=s+'__Ridge-'+v,split=s,variant=v,model='Ridge-'+v,seed=None) for s in c.SPLITS for v in features.VARIANTS]
    config={'task_id':'PCSA_RAW_SIGNAL_AND_STRONG_BASELINE_V1','base':c.BASE,'branch':c.BRANCH,
        'splits':list(c.SPLITS),'seeds':list(c.SEEDS),'training':TRAINING,'units':units,'ridge_units':ru,
        'ridge_alpha_grid':list(ridge.ALPHAS),'tie_rule':'within_1e-12_larger_alpha',
        'features':features.schema(),'primary_comparison':['Summary-MLP-AM','Ridge-A+M'],
        'bootstrap':{'resamples':2000,'seed':20261028,'sampling_unit':'protocol_pair_within_G','CI_is_gate':False},
        'new_data_backed_debug_updates':0,'reused_models':26,'new_Ridge_grids':16,'new_MLP_configurations':8,
        'test_exposure':'historically_exposed_development_new_selection_barrier','no_new_split_label_or_future_metadata':True}
    c.write(c.CONFIG,config)
    lock={**config,'status':'FROZEN_BEFORE_FORMAL_FITS','device':'cuda','code_sha256':{
        p.relative_to(c.ROOT).as_posix():c.sha(p) for p in frozen_paths()},
        'config_sha256':c.sha(c.CONFIG),'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),
        'old_lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),'old_split_sha256':c.sha(c.OLD_PRIVATE/'SPLITS.json'),
        'task_contract_sha256':c.sha(c.ROOT.parent/'CODEX_TASK_PCSA_RAW_SIGNAL_AND_STRONG_BASELINE_V1.md'),
        'train_val_scale_diagnostics_sha256':c.sha(c.PUBLIC/'TRAIN_VAL_FEATURE_SCALE_DIAGNOSTICS.json'),
        'initialization_shared_and_complete':True,'debug_optimizer_updates':0,'freeze_time_unix':time.time(),
        'metadata_recovery_affects_current_cohort_or_features':False}
    c.write(c.LOCK,lock,exclusive=True)
    return lock

def write_ledgers(nn,rr):
    for r in nn+rr:c.public_guard(r)
    c.write(c.PUBLIC/'TRAINING_LEDGER.json',{'expected':8,'units':nn,'complete':sum(r['status']=='COMPLETE' for r in nn),
        'failed':sum(r['status']=='FAILED' for r in nn),'not_started':8-len(nn),'debug_optimizer_updates':0})
    c.write(c.PUBLIC/'RIDGE_LEDGER.json',{'expected':16,'units':rr,'complete':sum(r['status']=='COMPLETE' for r in rr),
        'failed':sum(r['status']=='FAILED' for r in rr),'not_started':16-len(rr),'old_controls_refitted':0})
    readout.csv_write(c.PUBLIC/'TRAINING_LEDGER.csv',nn)
    readout.csv_write(c.PUBLIC/'RIDGE_LEDGER.csv',rr)

def failure(unit,error,budget=None):
    c.write(c.PRIVATE/'failures'/(unit['unit_id']+'.json'),{'error':str(error),'traceback':traceback.format_exc()})
    result={k:unit[k] for k in ('unit_id','split','model','seed')}
    result.update(status='FAILED',error_type=type(error).__name__,lock_sha256=c.sha(c.LOCK))
    if 'arm' in unit:result['arm']=unit['arm']
    if 'variant' in unit:result['variant']=unit['variant']
    if budget:
        b=budget.unit_counts(unit['unit_id']);result.update(physical_successful_updates=b['successful'],
            physical_step_attempts=b['attempted'],physical_amp_skips=b['amp_skipped'],
            physical_charged_updates=b['charged_updates'],physical_uncertain_or_abandoned_updates=b['uncertain_or_abandoned'])
    return result

def run_all():
    torch.set_num_threads(4);lock=prepare()
    budget=train.UpdateBudget(c.PRIVATE/'optimizer_updates.jsonl',c.sha(c.LOCK),[u['unit_id'] for u in lock['units']])
    if (c.PUBLIC/'SELECTION_COMPLETE.json').exists():
        return finish(lock,c.read(c.PUBLIC/'TRAINING_LEDGER.json')['units'],c.read(c.PUBLIC/'RIDGE_LEDGER.json')['units'],budget)
    publish('freeze RAW signal and strong baseline contract')
    rr=[];nn=[]
    for unit in lock['ridge_units']:
        try:r=ridge.fit_unit(unit,lock)
        except Exception as e:r=failure(unit,e)
        rr.append(r);write_ledgers(nn,rr);publish('save RAW Ridge '+unit['unit_id'])
        print('RIDGE_UNIT',len(rr),'/16',unit['unit_id'],r['status'],flush=True)
    for unit in lock['units']:
        try:r=train.fit(unit,lock,resume=True,budget=budget)
        except Exception as e:r=failure(unit,e,budget)
        nn.append(r);write_ledgers(nn,rr);publish('save summary MLP '+unit['unit_id'])
        print('MLP_UNIT',len(nn),'/8',unit['unit_id'],r['status'],flush=True)
    reused=c.read(c.PRIVATE/'DATA_MANIFEST.json')['reused_units']
    new=[dict(split=r['split'],model=r.get('model',r.get('arm')),seed=r['seed'],status=r['status'],
        selected_checkpoint_sha256=r.get('selected_checkpoint_sha256'),coefficient_sha256=r.get('coefficient_sha256'),
        selected_alpha=r.get('selected_alpha')) for r in nn+rr]
    c.write(c.PUBLIC/'SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'units':new,
        'reused_units':reused,'new_test_values_decoded_before_seal':False,'all_new_units_terminal':True,
        'source_selection_only':True,'sealed_time_unix':time.time()},exclusive=True)
    publish('seal all RAW Ridge and summary MLP selections')
    return finish(lock,nn,rr,budget)

def finish(lock,nn,rr,budget):
    sealpath=c.PUBLIC/'SELECTION_COMPLETE.json';seal=c.read(sealpath)
    c.require(seal['lock_sha256']==c.sha(c.LOCK),'SELECTION_LOCK_CHANGED')
    specs=[]
    for old in data.old_test_specs():
        c.require(c.sha(old['path'])==old['sha256'],'REUSED_PREDICTION_CHANGED')
        specs.append({**old,'reused':True})
    for split in c.SPLITS:
        pack=data.load_pack(split,'test')
        for selected in [u for u in seal['units'] if u['split']==split and u['status']=='COMPLETE']:
            model,seed=selected['model'],selected['seed']
            path=c.PRIVATE/'test_predictions'/split/(model+'__'+str(seed)+'.npz')
            side=path.with_suffix('.identity.json')
            identity={'lock_sha256':c.sha(c.LOCK),'selection_sha256':c.sha(sealpath),'unit':selected,
                'feature_manifest_sha256':c.read(c.PRIVATE/'DATA_MANIFEST.json')['splits'][split]['sha256']}
            try:
                if not path.exists():
                    if model.startswith('Ridge-'):
                        u=next(u for u in lock['ridge_units'] if u['split']==split and u['model']==model)
                        q=ridge.predict(u,lock,pack)
                    else:
                        u=next(u for u in lock['units'] if u['split']==split and u['model']==model and u['seed']==seed)
                        net,_=train.load_selected(u,lock)
                        q,_,_,_=train.evaluate_model(net,pack,torch.device(lock['device']));del net
                    from scripts.condition_generalization.metrics import dense_from_queries
                    train.save_evaluation(path,q,dense_from_queries(q),pack)
                    c.write(side,{'identity':identity,'sha256':c.sha(path)})
                saved=c.read(side);c.require(saved['identity']==identity and saved['sha256']==c.sha(path),'PREDICTION_CACHE_IDENTITY_CHANGED')
                specs.append(dict(split=split,model=model,seed=seed,path=str(path),sha256=c.sha(path),target_support='V1.1',reused=False))
            except Exception as e:
                c.write(c.PRIVATE/'failures'/('readout_'+split+'_'+model+'_'+str(seed)+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
                specs.append(dict(split=split,model=model,seed=seed,status='READOUT_FAILED',failure_reason=type(e).__name__,reused=False))
    c.write(c.PRIVATE/'TEST_ARCHIVE_MANIFEST.json',specs)
    rows=c.read(c.OLD_PRIVATE/'CONDITION_CENSUS.json')
    original={r['battery_id']:r['original_experiment_group'] for r in rows if r['source_dataset']=='ISU_ILCC'}
    flags={'effective_successful_updates':sum(r.get('effective_successful_updates',0) for r in nn),
        'physical_charged_updates':budget.charged_updates,'late_best_at_budget_units':[r['unit_id'] for r in nn if r.get('late_best_at_budget')],
        'failed_neural_units':[r['unit_id'] for r in nn if r['status']!='COMPLETE'],
        'failed_ridge_units':[r['unit_id'] for r in rr if r['status']!='COMPLETE'],'new_data_backed_debug_updates':0}
    result=readout.run_readout(specs,selection_path=sealpath,selection_sha256=c.sha(sealpath),output_dir=c.PUBLIC,
        private_dir=c.PRIVATE/'readout',original_groups=original,execution_flags=flags,
        scope={'same_old_G1_G2':True,'same_V1_1_targets_scalers_and_support':True,'MATR_added':False})
    from .report import generate
    recovery=c.read(c.PUBLIC/'METADATA_RECOVERY_STATUS.json') if (c.PUBLIC/'METADATA_RECOVERY_STATUS.json').exists() else {'status':'IN_PROGRESS_NONBLOCKING','used_in_current_training':False}
    generate(lock,result,c.read(c.PUBLIC/'RESEARCH_DECISION.json'),nn,rr,metadata_recovery=recovery)
    c.write(c.PUBLIC/'COMPLETE.json',dict(status='COMPLETE',lock_sha256=c.sha(c.LOCK),selection_sha256=c.sha(sealpath),
        readout_sha256=c.sha(c.PUBLIC/'READOUT_COMPLETE.json'),neural_complete=sum(r['status']=='COMPLETE' for r in nn),
        ridge_grids_complete=sum(r['status']=='COMPLETE' for r in rr),execution=flags,scientific_report_complete=True,
        additional_training_started=False))
    publish('complete RAW attribution and strong baseline research report')
    print('STUDY_COMPLETE',c.read(c.PUBLIC/'RESEARCH_DECISION.json')['research_exit'],flush=True)
