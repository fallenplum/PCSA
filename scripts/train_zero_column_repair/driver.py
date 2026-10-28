"""One frozen guard, old-weight intervention, required rebuilding and one readout."""
from __future__ import annotations
import time,traceback
import numpy as np
import torch
from . import common as c,data,guard,train,intervention,ridge,readout
from .model import build
from .publication import publish
from scripts.condition_generalization.metrics import dense_from_queries,score

def frozen_paths():
    paths=list((c.ROOT/'scripts/train_zero_column_repair').glob('*.py'))
    paths.extend((c.ROOT/'tests').glob('test_train_zero_column*.py'))
    paths.append(c.ROOT/'scripts/run_train_zero_column_repair.py')
    paths.extend(c.ROOT/p for p in c.read(c.OLD_REPORT/'EXECUTION_LOCK.json')['code_sha256'])
    return sorted(set(paths))

def prepare():
    if c.LOCK.exists():
        lock=c.read(c.LOCK)
        for p,h in lock['code_sha256'].items():c.require(c.sha(c.ROOT/p)==h,'FROZEN_CODE_CHANGED_'+p)
        for path,key in ((c.CONFIG,'config_sha256'),(c.PRIVATE/'DATA_MANIFEST.json','data_manifest_sha256'),
            (c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json','input_equivalence_sha256')):
            c.require(c.sha(path)==lock[key],'FROZEN_EXECUTION_INPUT_CHANGED')
        data.validate_old()
        return lock
    eq=data.prepare();old=data.validate_old();pipeline=[]
    for previous in old['units']:
        row=next(r for r in eq['units'] if r['old_unit_id']==previous['unit_id'])
        net,init=build(previous['arm'],previous['seed'],'cpu');del net
        c.require(all(init[k]==previous[k] for k in init),'UNCHANGED_OLD_INITIALIZATION_REQUIRED')
        pipeline.append({**previous,'action':row['action'],
            'guard_sha256':c.sha(c.PRIVATE/'guards'/(previous['split']+'.json'))})
    units=[u for u in pipeline if u['action']=='REBUILD'];E=len(units)
    training={**old['training'],'effective_total':800*E,'physical_total_including_recovery':800*E+200,
        'validation_checkpoint_every_eval':True,'recovery_allowance':200}
    config={'task_id':'PCSA_TRAIN_ZERO_COLUMN_REPAIR_V1','base':c.BASE,'branch':c.BRANCH,
        'splits':list(c.SPLITS),'seeds':list(c.SEEDS),'training':training,'units':units,
        'pipeline_units':pipeline,'new_MLP_configurations':E,'reused_MLP_trajectories':8-E,
        'new_Ridge_fits':0,'new_data_backed_debug_updates':0,'target_support':'V1.1',
        'guard_definition':'finite FULL FP64 train columns exactly zero; assignment before FP32 and NM F-zero',
        'guard_is_parameter_free_frozen_preprocessing':True,'old_scalers_labels_masks_split_and_model_unchanged':True,
        'primary_comparison':['Guard-Summary-MLP-AM','Guard-Ridge-A+M'],
        'resource_gates':{'full_relative_gain_min':.02,'full_absolute_gain_min':.0005,
            'both_G_positive':True,'both_seed_overall_positive':True,'near_worsening_max':.05},
        'bootstrap':{'resamples':2000,'seed':20261028,'unit':'pair_stratified_within_G','confidence_interval_is_gate':False},
        'intervention_tolerance':{'atol':1e-6,'rtol':1e-6,'absolute_difference_max':1e-6},
        'test_forward_before_new_training':'prefix-only no targets; all scoring after selection seal',
        'test_exposure':'historically_exposed_development_not_new_blind_test',
        'MATR_training_or_metadata_recovery':False,'stop_after_this_round':True}
    c.write(c.CONFIG,config)
    lock={**config,'status':'FROZEN_BEFORE_FIXED_WEIGHT_INTERVENTION_OR_NEW_TRAINING','device':old['device'],
        'code_sha256':{p.relative_to(c.ROOT).as_posix():c.sha(p) for p in frozen_paths()},
        'config_sha256':c.sha(c.CONFIG),'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),
        'input_equivalence_sha256':c.sha(c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json'),
        'old_lock_sha256':c.sha(c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'old_selection_sha256':c.sha(c.OLD_PUBLIC/'SELECTION_COMPLETE.json'),
        'old_readout_sha256':c.sha(c.OLD_PUBLIC/'READOUT_COMPLETE.json'),
        'task_contract_sha256':c.sha(c.ROOT.parent/'CODEX_TASK_PCSA_TRAIN_ZERO_COLUMN_REPAIR_V1.md'),
        'freeze_time_unix':time.time(),'debug_optimizer_updates':0}
    c.write(c.LOCK,lock,exclusive=True);return lock

def fixed_interventions(lock):
    result=[];affected={}
    for u in lock['pipeline_units']:
        for role in ('train','val','test'):
            directory=c.PRIVATE/'fixed_weight_interventions'/u['unit_id']/role
            receipt_path=directory/'receipt.json'
            pack=data.load_test_input(u['split']) if role=='test' else data.load_pack(u['split'],role)
            if receipt_path.exists():
                receipt=c.read(receipt_path)
                c.require(receipt['lock_sha256']==c.sha(c.LOCK),'INTERVENTION_IDENTITY_CHANGED')
                for item in receipt['artifacts'].values():c.authenticated(c.PRIVATE,item)
            else:receipt=intervention.run_intervention(u,role,pack,lock)
            if role=='train':c.require(receipt['comparisons']['all']['queries']['exact_equal'],'TRAIN_FORWARD_CHANGED')
            if role=='val' and u['action']=='REUSE':c.require(receipt['comparisons']['all']['queries']['exact_equal'],'REUSE_VALIDATION_FORWARD_CHANGED')
            for key in ('queries','dense'):
                c.require(receipt['comparisons']['unaffected_full_fp64'][key]['max_abs_difference']<=1e-6,'UNAFFECTED_ABSOLUTE_TOLERANCE_EXCEEDED')
            # Train/val metrics are permitted; test targets are still inaccessible.
            if role!='test' and 'source_metrics' not in receipt:
                receipt['source_metrics']={}
                for name in ('old','guard'):
                    p=c.load_npz(directory/(name+'_input.npz'),('prediction',))['prediction']
                    metrics,_=score(p,pack['target_encoded'],pack['target_mask'],pack['ids'],pack['sources'],pack['split_groups'])
                    receipt['source_metrics'][name]={w:{k:v for k,v in m.items() if not isinstance(v,(dict,list))} for w,m in metrics.items()}
                c.write(receipt_path,receipt)
            result.append(receipt)
            if role=='test':
                af=guard.affected_rows(pack['features'],data.guard_artifact(u['split']))
                affected[u['split']]={'ids':pack['ids'].tolist(),'affected':af.tolist()}
            print('FIXED_INTERVENTION',u['unit_id'],role,'COMPLETE',flush=True)
    c.write(c.PRIVATE/'AFFECTED_POPULATION.json',affected)
    public={'status':'COMPLETE','units':result,'optimizer_updates':0,'test_scoring_performed':False,
        'all_rules_and_reuse_decisions_frozen_first':True,
        'affected_test_cells':{s:sum(v['affected']) for s,v in affected.items()}}
    c.public_guard(public);c.write(c.PUBLIC/'FIXED_WEIGHT_FORWARD_RECEIPTS.json',public)
    return result

def ridge_revalidation(lock):
    rows=[]
    for split in c.SPLITS:
        result=ridge.revalidate_split(split,data.load_pack(split,'train'),data.load_pack(split,'val'),data.guard_artifact(split))
        rows.extend(result['families'])
    c.write(c.PUBLIC/'RIDGE_LEDGER.json',{'units':rows,'new_fits':0,'revalidated_families':len(rows)})
    return rows

def reused_receipt(u,lock):
    _,_,identity=intervention.load_old_selected(u,lock['device'])
    old=c.read(c.OLD_PRIVATE/'runs'/u['unit_id']/'receipt.json')
    result={**old,'model':u['model'],'status':'COMPLETE','action':'REUSE','old_lock_sha256':old['lock_sha256'],
        'lock_sha256':c.sha(c.LOCK),'old_training_trajectory_reused':True,
        'new_optimizer_updates':0,'effective_successful_updates':0,'physical_successful_updates':0,
        'physical_step_attempts':0,'physical_charged_updates':0,'physical_amp_skips':0,
        'physical_uncertain_or_abandoned_updates':0,'guard_sha256':u['guard_sha256'],
        'old_historical_successful_updates':old['effective_successful_updates'],
        'old_identity':identity,'independent_new_repeat':False}
    # Keep the historical trajectory distinct from new optimizer-bearing
    # receipts. The original count remains explicit above, never charged again.
    for key in ('effective_successful_updates','effective_step_attempts','effective_amp_skips'):
        result.pop(key,None)
    result['input_pipeline']='FULL_FP64_train_zero_assignment_then_FP32_then_NM_F_zero'
    return result

def layered_selection_units(lock,nn,rr):
    """Seal every readout identity using source selection receipts only."""
    rows=[]
    for u in lock['pipeline_units']:
        selected=next(v for v in nn if v['unit_id']==u['unit_id'])
        historical=c.read(c.OLD_PRIVATE/'runs'/u['unit_id']/'receipt.json')
        c.require(historical['status']=='COMPLETE','OLD_READOUT_BASELINE_NOT_COMPLETE')
        identity={k:u[k] for k in ('split','seed')}
        selected_fields=('selected_checkpoint_sha256','selected_state_sha256','best_step','best_validation_event_id')
        old_fields={k:historical.get(k) for k in selected_fields}
        rows.append(dict(identity,model='Old-'+u['model'],status='COMPLETE',action='HISTORICAL',
            selected_checkpoint_role='historical_original_input',**old_fields))
        rows.append(dict(identity,model='Intervention-'+u['model'],status='COMPLETE',action='FIXED_WEIGHT_INTERVENTION',
            selected_checkpoint_role='historical_weights_guarded_input_no_reselection',
            guard_sha256=u['guard_sha256'],**old_fields))
        rows.append(dict(identity,model='Guard-'+u['model'],status=selected['status'],action=u['action'],
            selected_checkpoint_role='source_guard_validation_selected',guard_sha256=u['guard_sha256'],
            **{k:selected.get(k) for k in selected_fields}))
    for r in rr:
        identity={k:r[k] for k in ('split','seed')}
        rows.append(dict(identity,model='Old-'+r['model'],status='COMPLETE',action='HISTORICAL',
            coefficient_sha256=r['coefficient_sha256'],selected_index=r['old_selected_index'],
            selected_alpha=r['old_selected_alpha']))
        rows.append(dict(identity,model='Guard-'+r['model'],status=r['status'],action=r['selection_action'],
            coefficient_sha256=r['coefficient_sha256'],selected_index=r['selected_index'],
            selected_alpha=r['selected_alpha'],FULL_guard_j0_sha256=r['FULL_guard_j0_sha256']))
    c.require(len(rows)==32 and {readout.identity(row) for row in rows}==readout.registered_units(),
        'EXACT_32_LAYERED_SOURCE_SELECTION_IDENTITIES_REQUIRED')
    return rows

def ledger(nn,lock):
    E=len(lock['units'])
    value={'expected_pipeline_units':8,'expected_new_training_units':E,
        'expected_reused_trajectories':8-E,'units':nn,
        'new_complete':sum(r['status']=='COMPLETE' and r['action']=='REBUILD' for r in nn),
        'new_failed':sum(r['status']=='FAILED' and r['action']=='REBUILD' for r in nn),
        'new_not_started':E-sum(r['action']=='REBUILD' for r in nn),
        'reused_complete':sum(r['status']=='COMPLETE' and r['action']=='REUSE' for r in nn),
        'debug_optimizer_updates':0}
    c.public_guard(value);c.write(c.PUBLIC/'TRAINING_LEDGER.json',value)
    readout.csv_write(c.PUBLIC/'TRAINING_LEDGER.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in nn])

def run_all():
    torch.set_num_threads(4);lock=prepare()
    budget=train.UpdateBudget(c.PRIVATE/'optimizer_updates.jsonl',c.sha(c.LOCK),[u['unit_id'] for u in lock['units']])
    if (c.PUBLIC/'SELECTION_COMPLETE.json').exists():
        return finish(lock,c.read(c.PUBLIC/'TRAINING_LEDGER.json')['units'],c.read(c.PUBLIC/'RIDGE_LEDGER.json')['units'],budget)
    publish('freeze train zero column repair and reuse decisions')
    fixed_interventions(lock);rr=ridge_revalidation(lock)
    publish('save frozen weight intervention and Ridge revalidation')
    nn=[]
    for u in lock['pipeline_units']:
        try:
            if u['action']=='REUSE':r=reused_receipt(u,lock)
            else:r={**train.fit(u,lock,resume=True,budget=budget),'model':u['model'],
                'action':'REBUILD','independent_new_repeat':False}
        except Exception as e:
            c.write(c.PRIVATE/'failures'/(u['unit_id']+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
            r={k:u[k] for k in ('unit_id','split','arm','model','seed','action')}
            r.update(status='FAILED',error_type=type(e).__name__,lock_sha256=c.sha(c.LOCK))
        nn.append(r);ledger(nn,lock)
        publish('save guard pipeline '+u['unit_id'])
        print('GUARD_PIPELINE',len(nn),'/8',u['unit_id'],r['status'],r['action'],flush=True)
    seal={'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'units':layered_selection_units(lock,nn,rr),'pipeline_units':[
        {k:r.get(k) for k in ('unit_id','split','model','arm','seed','action','status','selected_checkpoint_sha256','selected_state_sha256','best_step')}
        for r in nn],'ridge_units':rr,'source_selection_only':True,'all_pipeline_units_terminal':True,
        'test_targets_scored_before_seal':False,'fixed_weight_test_forward_prefix_only_before_new_training':True,
        'sealed_time_unix':time.time()}
    c.write(c.PUBLIC/'SELECTION_COMPLETE.json',seal,exclusive=True)
    publish('seal guard pipeline source selections')
    return finish(lock,nn,rr,budget)

def _archive(path,q,pack,identity):
    side=path.with_suffix('.identity.json')
    if path.exists():
        receipt=c.read(side);c.require(receipt['identity']==identity and receipt['sha256']==c.sha(path),'TEST_ARCHIVE_IDENTITY_CHANGED')
        old=c.load_npz(path,('queries',))['queries'];c.require(np.array_equal(old,q),'REPLAYED_QUERIES_CHANGED')
    else:
        train.save_evaluation(path,q,dense_from_queries(q),pack)
        c.write(side,{'identity':identity,'sha256':c.sha(path)})
    return c.sha(path)

def finish(lock,nn,rr,budget):
    sealpath=c.PUBLIC/'SELECTION_COMPLETE.json';seal=c.read(sealpath)
    c.require(seal['lock_sha256']==c.sha(c.LOCK),'SELECTION_LOCK_CHANGED')
    specs=[];ridge_checks=[]
    oldspecs=data.old_test_specs()
    for split in c.SPLITS:
        pack=data.load_pack(split,'test');artifact=data.guard_artifact(split)
        for s in [v for v in oldspecs if v['split']==split]:
            specs.append({**s,'model':'Old-'+s['model'],'reused':True})
        for u in [v for v in lock['pipeline_units'] if v['split']==split]:
            r=next(v for v in nn if v['unit_id']==u['unit_id'])
            base=c.PRIVATE/'fixed_weight_interventions'/u['unit_id']/'test'
            for label in ('Intervention','Guard'):
                if label=='Intervention' or u['action']=='REUSE':
                    q=c.load_npz(base/'guard_input.npz',('queries',))['queries']
                elif r['status']=='COMPLETE':
                    net,_=train.load_selected(u,lock)
                    q,_,_,_=train.evaluate_model(net,pack,torch.device(lock['device']));del net
                else:
                    specs.append({'split':split,'model':label+'-'+u['arm'],'seed':u['seed'],'status':'READOUT_FAILED','failure_reason':'TRAINING_FAILED'});continue
                model=label+'-'+u['arm'];path=c.PRIVATE/'test_predictions'/split/(model+'__'+str(u['seed'])+'.npz')
                identity={'lock_sha256':c.sha(c.LOCK),'selection_sha256':c.sha(sealpath),'model':model,
                    'pipeline_unit':u,'selected_checkpoint_sha256':r.get('selected_checkpoint_sha256'),
                    'input_pipeline':'current_G_train_only_guard','target_support':'V1.1'}
                h=_archive(path,q,pack,identity)
                specs.append({'split':split,'model':model,'seed':u['seed'],'path':str(path),'sha256':h,'target_support':'V1.1','status':'COMPLETE'})
        for r in [v for v in rr if v['split']==split]:
            oldq,q,check=ridge.predict_pair(split,r['family'],pack,artifact,r);ridge_checks.append(check)
            previous=next(s for s in oldspecs if s['split']==split and s['model']==r['model'])
            oq=c.load_npz(previous['path'],('queries',))['queries']
            c.require(np.allclose(oldq,oq,atol=1e-12,rtol=1e-12),'OLD_RIDGE_SELECTED_REPLAY_CHANGED')
            model='Guard-'+r['model'];path=c.PRIVATE/'test_predictions'/split/(model+'.npz')
            h=_archive(path,q,pack,{'lock_sha256':c.sha(c.LOCK),'selection_sha256':c.sha(sealpath),'ridge_selection':r})
            specs.append({'split':split,'model':model,'seed':None,'path':str(path),'sha256':h,'target_support':'V1.1','status':'COMPLETE'})
    c.write(c.PUBLIC/'RIDGE_TEST_EQUIVALENCE.json',ridge_checks)
    c.write(c.PRIVATE/'TEST_ARCHIVE_MANIFEST.json',specs)
    flags={'new_training_configurations':len(lock['units']),'reused_trajectories':8-len(lock['units']),
        'effective_successful_updates':sum(r.get('effective_successful_updates',0) for r in nn),
        'physical_charged_updates':budget.charged_updates,'new_data_backed_debug_updates':0,'new_Ridge_fits':0,
        'late_best_at_budget_units':[r['unit_id'] for r in nn if r['action']=='REBUILD' and r.get('late_best_at_budget')],
        'failed_neural_units':[r['unit_id'] for r in nn if r['status']!='COMPLETE'],
        'fixed_intervention_optimizer_updates':0,'all_57_cells_retained':True}
    result=readout.run_readout(specs,selection_path=sealpath,selection_sha256=c.sha(sealpath),
        output_dir=c.PUBLIC,private_dir=c.PRIVATE/'readout',affected=c.read(c.PRIVATE/'AFFECTED_POPULATION.json'),
        execution_flags=flags,scope={'same_old_G1_G2':True,'same_V1_1_and_population':True,'no_new_model_or_clipping':True})
    from .report import generate
    generate(lock,result,c.read(c.PUBLIC/'RESEARCH_DECISION.json'),nn,rr,
        public_dir=c.PUBLIC,report_dir=c.REPORT,equivalence=c.read(c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json'),
        intervention_receipts=c.read(c.PUBLIC/'FIXED_WEIGHT_FORWARD_RECEIPTS.json')['units'],
        guard_summary=c.read(c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json')['guard_summary'])
    c.write(c.PUBLIC/'COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),
        'selection_sha256':c.sha(sealpath),'readout_sha256':c.sha(c.PUBLIC/'READOUT_COMPLETE.json'),
        'execution':flags,'new_training_complete':sum(r['status']=='COMPLETE' and r['action']=='REBUILD' for r in nn),
        'reused_complete':sum(r['status']=='COMPLETE' and r['action']=='REUSE' for r in nn),
        'scientific_report_complete':True,'additional_training_started':False})
    publish('complete train zero column repair and matched baseline report')
    print('STUDY_COMPLETE',c.read(c.PUBLIC/'RESEARCH_DECISION.json')['research_exit'],flush=True)
