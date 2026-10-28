"""Continuous matched training -> source controls -> one sealed inner readout."""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
for _thread_name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_name]='1'
from . import common as c

def now(): return datetime.now(timezone.utc).isoformat()

def source_files():
    paths=list((c.ROOT/'scripts/valid_support_horizon').glob('*.py'))
    paths+=list((c.ROOT/'tests').glob('test_valid_support_horizon*.py'))
    paths+=[c.ROOT/'scripts/run_valid_support_horizon.py',c.CONFIG]
    for folder in ('src/models/causal_delta_bridge','src/models/n1_history_query','src/models/n36_change_context','src/models/n35_dual_axis'):
        paths+=list((c.ROOT/folder).glob('*.py'))
    paths += [c.ROOT/'scripts/causal_delta_bridge/ridge.py',c.ROOT/'scripts/causal_delta_bridge/metrics.py',
              c.ROOT/'scripts/target_observation_validity/scoring.py']
    return sorted({p.relative_to(c.ROOT).as_posix() for p in paths if p.is_file()})

def checked_lock():
    lock=c.read(c.LOCK)
    c.require(lock['plan_id']=='PCSA_VALID_SUPPORT_HORIZON_STUDY_20261028' and len(lock['units'])==24,'EXACT_NEW_24_FIT_PLAN_REQUIRED')
    c.require(c.sha(c.CONFIG)==lock['config_sha256'] and c.sha(c.PRIVATE/'DATA_MANIFEST.json')==lock['data_manifest_sha256'],'CONFIG_OR_DATA_CHANGED')
    for p,digest in lock['code_sha256'].items(): c.require(c.sha(c.ROOT/p)==digest,'FROZEN_CODE_CHANGED:'+p)
    return lock

def freeze():
    import numpy as np
    import torch
    from src.models.causal_delta_bridge.model import build,state_hash
    from .data import prepare_data
    c.require(not c.LOCK.exists(),'EXECUTION_LOCK_ALREADY_EXISTS')
    c.require(torch.cuda.is_available(),'ORIGINAL_CUDA_FP16_PATH_UNAVAILABLE')
    torch.set_num_threads(1)
    config={'plan_id':'PCSA_VALID_SUPPORT_HORIZON_STUDY_20261028','base_commit':c.BASE,'branch':c.BRANCH,
        'target_support':'V1.1','retain_original_processed_values':True,'add_post_stop_targets':False,
        'seeds':list(c.SEEDS),'arms':list(c.ARMS),'tasks':list(c.TASKS),'max_neural_fits':24,
        'training':{'optimizer':'AdamW','lr':.0003,'weight_decay':.0001,'batch_size':32,'clip_norm':1.,
                    'max_epochs':80,'patience':10,'precision':'CUDA_FP16_GradScaler','loss':'masked_query_MSE_encoded',
                    'selection':'source_validation_full_native_MAE_battery_then_equal_domain_strict_less'},
        'ridge':{'reselect_groups':6,'refit_groups':6,'alpha_grid':[10.**i for i in range(-4,5)]},
        'controls':{'offset':'equal_seed_domain_battery_point_weighted_median_interval_midpoint',
            'lambda_grid':[0.,.25,.5,.75,1.],'H_transition_cycles':[200,500],
            'H_Gram_min_max_ratio_strict_min':1e-8,'H_tie_native_MAE_tolerance':1e-12,
            'order':'query_combination_then_original_FP64_dense_interpolation','seed_prediction_ensemble':False},
        'exit_A':{'D_vs_N_full_gain_min':.02,'both_seeds_better':True,'domains_better_min':3,'near_worsening_max':.05},
        'exit_B':{'H_vs_G_full_gain_min':.01,'both_seeds_better':True,'domains_better_min':3,'H_vs_N_near_worsening_max':.02},
        'bootstrap':{'seed':3407,'resamples':2000,'unit':'domain_stratified_paired_unique_battery_seed_risks_first'},
        'outer_evaluations':0,'P2_started':False,'extra_seed_allowed':False,'new_architecture_allowed':False,
        'legacy_development':True,'source_validation_reused_for_epoch_and_parameter_selection':True}
    c.write(c.CONFIG,config,exclusive=True)
    prepare_data()
    initials={}
    for seed in c.SEEDS:
        values=[]
        for arm in c.ARMS:
            model,base,shared=build(arm,seed,'cuda')
            values.append({'arm':arm,'initial':state_hash(model),'base':base,'shared':shared});del model
        c.require(len({v['initial'] for v in values})==len({v['shared'] for v in values})==1,'MATCHED_INITIALIZATION_FAILED')
        initials[str(seed)]=values
    units=[]
    for task in c.TASKS:
        for seed in c.SEEDS:
            for arm in c.ARMS:
                init=next(v for v in initials[str(seed)] if v['arm']==arm)
                units.append({'unit_id':f'{task}__{arm}__seed{seed}','task':task,'arm':arm,'seed':seed,
                    'initial_state_sha256':init['initial'],'shared_initial_sha256':init['shared']})
    lock={'status':'FROZEN_24_MATCHED_FITS_AND_SOURCE_ONLY_CONTROLS','plan_id':config['plan_id'],'base_commit':c.BASE,
        'branch':c.BRANCH,'device':'cuda','training':config['training'],'units':units,'initializations':initials,
        'config_sha256':c.sha(c.CONFIG),'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),
        'code_sha256':{p:c.sha(c.ROOT/p) for p in source_files()},'query_cycles':c.query_cycles().tolist(),
        'query_indices_sha256':c.array_sha({'query_indices':c.query_indices()}),'created_at_utc':now(),
        'environment':{'torch':str(torch.__version__),'numpy':np.__version__,'python':sys.version.split()[0],
                       'cuda_device':torch.cuda.get_device_name(0)},'debug_optimizer_updates':0,
        'max_neural_fits':24,'old_P1_NO_GO_unchanged':True,'outer_evaluations':0}
    c.public_guard(lock);c.write(c.LOCK,lock,exclusive=True)
    protocol=c.REPORT/'PROTOCOL.md';protocol.parent.mkdir(parents=True,exist_ok=True)
    protocol.write_text('# V1.1匹配基线与跨度利用研究\n\n本轮已授权24个从头训练配置，四context×两seed×N/A/D，统一80epoch/patience10及source-val native MAE选择。原P1 NO-GO不变。\n\n先完成所有NN、Ridge、偏移与G/H选择并封存，再统一一次inner开发readout；无outer、第三seed、P2或新增架构。V1.1支持复用，原输入/标签/scaler/anchor/query不变，无旧终点后新增标签。\n\nRidge为6重选和6重拟合，校准8个标量、G/H各4个context，参数仅source验证，二seed共享参数但不平均预测。完整配置、Gram保护、平局和A/B/C出口均在执行配置与代码中预先固定。\n\n源码与工件逐字节校验；每个神经单元完成后保存并推送匿名receipt，完整权重/训练历史/逐电池预测仅本地。失败保留身份和成本，允许同配置断点恢复，不以新增配置救线。\n',encoding='utf-8',newline='\n')
    torch.cuda.empty_cache()
    return lock

def registration_paths():
    files=['.gitignore',c.CONFIG.relative_to(c.ROOT).as_posix(),c.LOCK.relative_to(c.ROOT).as_posix(),
           f'results/{c.STAGE}/DATA_SUPPORT.json',f'report/{c.STAGE}/PROTOCOL.md','scripts/run_valid_support_horizon.py']
    files += [p.relative_to(c.ROOT).as_posix() for p in (c.ROOT/'scripts/valid_support_horizon').glob('*.py')]
    files += [p.relative_to(c.ROOT).as_posix() for p in (c.ROOT/'tests').glob('test_valid_support_horizon*.py')]
    return sorted(set(files))

def source_receipt(unit):
    directory=c.PRIVATE/'runs'/unit['unit_id'];r=c.read(directory/'receipt.json')
    external=c.read(c.PRIVATE/'external'/(unit['unit_id']+'.json'))
    c.require(r['status']=='COMPLETE' and r['lock_sha256']==c.sha(c.LOCK) and external['actual_process_returncode']==0
              and external['receipt_sha256']==c.sha(directory/'receipt.json'),'SOURCE_RECEIPT_OR_PROCESS_IDENTITY_CHANGED')
    for name,digest in r['private_artifact_sha256'].items():c.require(c.sha(directory/name)==digest,'SOURCE_ARTIFACT_CHANGED')
    return r

def run_unit(unit):
    uid=unit['unit_id'];directory=c.PRIVATE/'runs'/uid;receipt=directory/'receipt.json'
    external=c.PRIVATE/'external'/(uid+'.json')
    if not(receipt.exists() and external.exists() and c.read(external).get('actual_process_returncode')==0):
        logs=c.PRIVATE/'logs';logs.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-B','-m','scripts.valid_support_horizon.execution','worker','--unit',uid]
        if (directory/'resume.pt').exists():command.append('--resume')
        started=time.monotonic()
        with (logs/(uid+'.stdout.txt')).open('a',encoding='utf-8') as out,(logs/(uid+'.stderr.txt')).open('a',encoding='utf-8') as err:
            proc=subprocess.run(command,cwd=c.ROOT,stdout=out,stderr=err,env=dict(os.environ,PYTHONUNBUFFERED='1'))
        if external.exists():c.write(c.PRIVATE/'external_history'/(uid+'__'+str(time.time_ns())+'.json'),c.read(external))
        c.write(external,{'unit_id':uid,'actual_process_returncode':proc.returncode,
                         'receipt_sha256':c.sha(receipt) if receipt.exists() else None,'elapsed_seconds':time.monotonic()-started})
        c.require(proc.returncode==0,'SOURCE_WORKER_FAILED:'+uid)
    r=source_receipt(unit)
    public=c.PUBLIC/'units'/(uid+'.json');c.write(public,r)
    c.publish([public.relative_to(c.ROOT).as_posix()],'unit_'+uid,'research: save matched V1.1 MAE fit '+uid)
    return r

def fit_controls(lock):
    import numpy as np
    from .controls import fit_source_controls,apply_controls
    from .train import save_evaluation
    from .metrics import dense_from_queries
    selections={}
    for task in c.TASKS:
        saved={arm:[c.load_npz(c.PRIVATE/'runs'/f'{task}__{arm}__seed{seed}'/'source_val.npz') for seed in c.SEEDS] for arm in ('N','D')}
        reference=saved['N'][0]
        for group in saved.values():
            for a in group:
                c.require(all(np.array_equal(a[k],reference[k]) for k in ('ids','domains','target_encoded','target_mask','anchor')),'SOURCE_CONTROL_SUPPORT_CHANGED')
        path=c.PRIVATE/'controls'/task/'selection.json'
        if path.exists():selection=c.read(path)
        else:
            selection=fit_source_controls(np.stack([x['queries'] for x in saved['N']]),
                np.stack([x['queries'] for x in saved['D']]),reference['target_encoded'],reference['target_mask'],reference['domains'],role='source_val')
            selection.update(task=task,lock_sha256=c.sha(c.LOCK),selected_at_utc=now(),
                source_prediction_sha256={f'{arm}_{seed}':c.sha(c.PRIVATE/'runs'/f'{task}__{arm}__seed{seed}'/'source_val.npz') for arm in ('N','D') for seed in c.SEEDS})
            c.write(path,selection,exclusive=True)
        c.require(selection['lock_sha256']==c.sha(c.LOCK),'CONTROL_LOCK_CHANGED')
        for j,seed in enumerate(c.SEEDS):
            for name,queries in apply_controls(saved['N'][j]['queries'],saved['D'][j]['queries'],selection).items():
                out=c.PRIVATE/'controls'/task/f'{name}__seed{seed}__source_val.npz'
                save_evaluation(out,queries,dense_from_queries(queries),reference)
        public=c.PUBLIC/'controls'/(task+'.json');c.write(public,selection)
        c.publish([public.relative_to(c.ROOT).as_posix()],'controls_'+task,'research: seal source-only offset and horizon controls '+task)
        selections[task]=selection
    return selections

def seal_source(lock,selections):
    path=c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json'
    if path.exists():return verify_barrier()
    orders={};units=[];artifacts={}
    for unit in lock['units']:
        r=source_receipt(unit);uid=unit['unit_id'];directory=c.PRIVATE/'runs'/uid
        for row in c.read(directory/'orders.json'):
            key=(unit['task'],unit['seed'],row['epoch'])
            c.require(key not in orders or orders[key]==row['sample_order_sha256'],'PAIRED_SHUFFLES_CHANGED')
            orders[key]=row['sample_order_sha256']
        units.append({'unit_id':uid,'best_epoch':r['best_epoch'],'completed_epochs':r['completed_epochs'],
                      'selected_checkpoint_sha256':r['selected_checkpoint_sha256']})
        for name in ('selected.pt','receipt.json','source_val.npz'):artifacts[(directory/name).relative_to(c.PRIVATE).as_posix()]=c.sha(directory/name)
    for task in c.TASKS:
        for arm in c.RIDGES:
            directory=c.PRIVATE/'ridges'/task/arm
            for name in ('fit.pkl','receipt.json','source_val.npz','alpha_selection.json'):
                artifacts[(directory/name).relative_to(c.PRIVATE).as_posix()]=c.sha(directory/name)
        p=c.PRIVATE/'controls'/task/'selection.json';artifacts[p.relative_to(c.PRIVATE).as_posix()]=c.sha(p)
    barrier={'status':'COMPLETE','source_selection_complete':True,'lock_sha256':c.sha(c.LOCK),
        'neural_fits':24,'ridge_reselected_groups':6,'ridge_refit_groups':6,'control_contexts':4,
        'units':units,'source_artifact_sha256':artifacts,'sealed_at_utc':now(),'inner_evaluations_before_seal':0,
        'outer_evaluations':0,'source_validation_reused_for_epoch_and_controls':True}
    c.public_guard(barrier);c.write(path,barrier,exclusive=True)
    c.publish([path.relative_to(c.ROOT).as_posix()],'source_barrier','research: seal all source-only selections before inner readout')
    return verify_barrier()

def verify_barrier():
    b=c.read(c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json')
    c.require(b['status']=='COMPLETE' and b['source_selection_complete'] and b['lock_sha256']==c.sha(c.LOCK)
              and (b['neural_fits'],b['ridge_reselected_groups'],b['ridge_refit_groups'],b['control_contexts'])==(24,6,6,4),'SOURCE_BARRIER_INCOMPLETE')
    for name,digest in b['source_artifact_sha256'].items():c.require(c.sha(c.PRIVATE/name)==digest,'SEALED_SOURCE_ARTIFACT_CHANGED')
    return b

def create_readout_specs(lock,selections):
    import numpy as np
    import torch
    from src.models.causal_delta_bridge.model import build,state_hash
    from .data import load_pack
    from .train import to_device,save_evaluation
    from .metrics import dense_from_queries
    from .controls import apply_controls
    from .ridge import predict_inner
    barrier=verify_barrier();barrier_sha=c.sha(c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json')
    specs=[];device=torch.device('cuda');torch.set_num_threads(1)
    def spec(task,method,seed,path,phase):
        specs.append({'task':task,'model':method,'seed':seed,'path':str(path),'sha256':c.sha(path),
                      'phase':phase,'target_support':'V1.1'})
    for task in c.TASKS:
        pack=load_pack(task,'inner',allow_inner=True)
        nn={}
        for seed in c.SEEDS:
            for arm in c.ARMS:
                uid=f'{task}__{arm}__seed{seed}';directory=c.PRIVATE/'inner'/uid
                out=directory/'predictions.npz';receipt=directory/'receipt.json'
                unit=next(u for u in lock['units'] if u['unit_id']==uid);source=source_receipt(unit)
                if receipt.exists():
                    r=c.read(receipt);c.require(r['source_barrier_sha256']==barrier_sha and r['selected_checkpoint_sha256']==source['selected_checkpoint_sha256'] and c.sha(out)==r['prediction_sha256'],'INNER_REUSE_IDENTITY_CHANGED')
                    q=c.load_npz(out,('queries',))['queries']
                else:
                    model,_,_=build(arm,seed,device)
                    selected=torch.load(c.PRIVATE/'runs'/uid/'selected.pt',map_location=device,weights_only=False)
                    c.require(state_hash(selected['model'])==source['selected_state_sha256'],'SELECTED_STATE_CHANGED')
                    model.load_state_dict(selected['model'],strict=True);model.eval();queries=[]
                    with torch.no_grad():
                        for start in range(0,len(pack['ids']),32):
                            value,_=model(*to_device(pack,slice(start,start+32),device))
                            c.require(bool(torch.isfinite(value).all()),'NONFINITE_INNER_QUERY')
                            queries.append(value.float().cpu().numpy())
                    q=np.concatenate(queries);save_evaluation(out,q,dense_from_queries(q),pack)
                    c.write(receipt,{'status':'COMPLETE','source_barrier_sha256':barrier_sha,
                        'selected_checkpoint_sha256':source['selected_checkpoint_sha256'],'prediction_sha256':c.sha(out),
                        'forward_evaluations':1,'inner_prediction_created_at_utc':now()})
                    del model,selected;gc.collect();torch.cuda.empty_cache()
                nn[(arm,seed)]=q;spec(task,arm,seed,out,'inner')
                spec(task,arm,seed,c.PRIVATE/'runs'/uid/'source_val.npz','source_validation')
        rq=predict_inner(task,load_pack(task,'inner_prefix'),source_barrier=c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json')
        for arm,q in rq.items():
            out=c.PRIVATE/'inner'/'ridges'/task/(arm+'.npz')
            if not out.exists():save_evaluation(out,q,dense_from_queries(q),pack)
            spec(task,'Ridge-'+arm,None,out,'inner')
            spec(task,'Ridge-'+arm,None,c.PRIVATE/'ridges'/task/arm/'source_val.npz','source_validation')
        for seed in c.SEEDS:
            for name,q in apply_controls(nn[('N',seed)],nn[('D',seed)],selections[task]).items():
                out=c.PRIVATE/'inner'/'controls'/task/f'{name}__seed{seed}.npz'
                if not out.exists():save_evaluation(out,q,dense_from_queries(q),pack)
                spec(task,name,seed,out,'inner')
                spec(task,name,seed,c.PRIVATE/'controls'/task/f'{name}__seed{seed}__source_val.npz','source_validation')
        print('inner predictions sealed',task,flush=True)
    c.require(len(specs)==136,'EXACT_68_INNER_AND_68_SOURCE_ARCHIVES_REQUIRED')
    c.write(c.PRIVATE/'PREDICTION_SPECS.json',specs)
    return specs

def pipeline():
    from .ridge import run_source
    from .readout import run_readout
    lock=checked_lock()
    c.require(c.read(c.PRIVATE/'publications/registration.json')['status']=='PUSHED_VERIFIED','PUBLISHED_EXECUTION_LOCK_REQUIRED')
    ridge_receipts=[]
    for task in c.TASKS:
        print('Ridge source',task,flush=True);r=run_source(task,lock);ridge_receipts.extend(r)
        c.publish([f'results/{c.STAGE}/ridges/{task}__{arm}.json' for arm in c.RIDGES],
                  'ridges_'+task,'research: retain exact Ridge reselect or refit '+task)
    failures=[]
    for at,unit in enumerate(lock['units']):
        c.write(c.PRIVATE/'PROGRESS.json',{'phase':'MATCHED_SOURCE_TRAINING','queue_position':at+1,'total':24,'unit_id':unit['unit_id']})
        print('source',at+1,'/24',unit['unit_id'],flush=True)
        try:run_unit(unit)
        except Exception as error:
            failures.append(unit);c.write(c.PRIVATE/'failures'/(unit['unit_id']+'.json'),{'error_type':type(error).__name__,'error':str(error),'phase':'source','same_config_resume_only':True})
    for unit in failures:run_unit(unit)
    receipts=[source_receipt(u) for u in lock['units']]
    selections=fit_controls(lock)
    seal_source(lock,selections)
    specs=create_readout_specs(lock,selections)
    result=run_readout(specs,source_barrier_path=c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json',
        source_barrier_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTION_COMPLETE.json'),output_dir=c.PUBLIC,
        report_dir=c.REPORT,private_dir=c.PRIVATE/'readout',neural_receipts=receipts,control_selections=selections)
    c.write(c.PUBLIC/'EXECUTION_ACCOUNTING.json',{'status':'COMPLETE','neural_fits_completed':len(receipts),
        'formal_neural_configurations':24,'neural_epochs':sum(r['completed_epochs'] for r in receipts),
        'effective_optimizer_updates':sum(r['effective_successful_updates'] for r in receipts),
        'physical_optimizer_updates':sum(r['physical_successful_updates'] for r in receipts),
        'AMP_skips':sum(r['physical_amp_skips'] for r in receipts),'source_worker_process_attempts':sum(r['fit_process_attempts'] for r in receipts),
        'ridge_reselected_groups':6,'ridge_refit_groups':6,'calibration_scalars':8,'G_contexts':4,'H_contexts':4,
        'inner_neural_forward_evaluations':24,'inner_readout_rounds':1,'outer_evaluations':0,'P2_started':False,
        'new_target_labels':0,'debug_optimizer_updates':0,'completed_at_utc':now()})
    # Publish only new final text; immutable unit/control/barrier receipts were
    # already transported at completion and remain unchanged.
    candidates=list(c.PUBLIC.rglob('*'))+list(c.REPORT.rglob('*'))
    paths=[p.relative_to(c.ROOT).as_posix() for p in candidates if p.is_file()
           and p.name not in ('DATA_SUPPORT.json','EXECUTION_LOCK.json','PROTOCOL.md')
           and p.parent.name not in ('units','ridges','controls') and p.name!='SOURCE_SELECTION_COMPLETE.json']
    c.publish(sorted(set(paths)),'final_results','research: complete matched support calibration and horizon study')
    c.write(c.PRIVATE/'PIPELINE_DONE.json',{'status':'COMPLETE','new_neural_fits':24,'outer_evaluations':0,
             'P2_started':False,'result_sha256':c.sha(c.PUBLIC/'RESEARCH_DECISION.json')})
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('freeze','register','pipeline','worker'))
    parser.add_argument('--unit');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.action=='freeze':print(freeze()['status'])
    elif args.action=='register':c.publish(registration_paths(),'registration','research: preregister 24 matched V1.1 fits and source-only horizon controls')
    elif args.action=='pipeline':print(pipeline())
    else:
        from .train import fit
        lock=checked_lock();unit=next((u for u in lock['units'] if u['unit_id']==args.unit),None)
        c.require(unit is not None,'UNREGISTERED_FIT');fit(unit,lock,resume=args.resume)

if __name__=='__main__':main()
