"""P0-qualified fixed P1/P2 matrix, sealed readout, and conditional finite P3."""
from __future__ import annotations
import time,traceback
import numpy as np
import torch
from . import common as c,data,baselines,train,readout
from .model import build
from .publication import publish

TRAINING={'max_successful_updates':800,'max_attempts':1000,'eval_every':25,'minimum_updates':200,
    'patience':6,'batch_size':32,'evaluation_batch_size':32,'lr':.0003,'weight_decay':.0001,'clip_norm':1.,
    'loss':'original_masked_query_MSE_encoded_V1.1','precision':'CUDA_BF16_training_scan_flow_FP32_FP32_evaluation',
    'numerical_backend_policy':{'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':False,'float32_matmul_precision':'highest'},
    'effective_total':22400,'physical_total_including_recovery':22600,'validation_checkpoint_every_eval':True}
BASELINES=('Ridge_RAW_A','Ridge_S_A','Ridge_RAW_B','Ridge_S_B','KRR_RAW_B')

def public_receipt(r):
    # Source validation protocol IDs remain private; only scalar summaries leave.
    out={k:v for k,v in r.items() if k not in ('validation','source_validation')}
    for key in ('validation','source_validation'):
        if isinstance(r.get(key),dict):out[key]={w:{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for w,row in r[key].items()}
    c.public_guard(out);return out

def frozen_paths():
    paths=list((c.ROOT/'scripts/battery_mamba_prefix_future').glob('*.py'))
    paths.extend((c.ROOT/'src/models/battery_mamba_prefix_future').glob('*.py'))
    paths.extend((c.ROOT/'tests').glob('test_battery_mamba*.py'))
    paths.append(c.ROOT/'scripts/run_battery_mamba_prefix_future.py')
    previous=c.read(c.KERNEL_REPORT/'RESEARCH_LOCK.json')
    paths.extend(c.ROOT/p for p in previous['code_sha256'])
    return sorted(set(paths))

def _unit(split,arm,seed,metadata_dim,stage):
    model,h=build(arm,seed,'cpu',metadata_dim=metadata_dim);del model
    return dict({**h,'unit_id':split+'__'+arm+'__seed'+str(seed),'split':split,'arm':arm,'model':arm},
        source='ISU_ILCC' if split in ('G1','G2') else 'MATR',budget=arm.rsplit('_',1)[-1],seed=seed,
        metadata_dim=metadata_dim,stage=stage)

def prepare():
    train.configure_numerics()
    if c.LOCK.exists():
        lock=c.read(c.LOCK)
        for p,h in lock['code_sha256'].items():c.require(c.sha(c.ROOT/p)==h,'FROZEN_CODE_CHANGED_'+p)
        for path,key in ((c.CONFIG,'config_sha256'),(c.PRIVATE/'DATA_MANIFEST.json','data_manifest_sha256'),
            (c.PUBLIC/'MAMBA2_REFERENCE_VERIFICATION.json','reference_acceptance_sha256'),
            (c.PUBLIC/'SYNTHETIC_MODEL_PROFILE.json','model_profile_sha256'),
            (c.PUBLIC/'SOURCE_TRAIN_INTERFACE_CHECK.json','source_interface_sha256'),
            (c.PUBLIC/'HISTORICAL_BASELINES.json','historical_baselines_sha256'),
            (c.PUBLIC/'BASELINE_REPLAY.json','source_baseline_replay_sha256')):
            c.require(c.sha(path)==lock[key],'FROZEN_EXECUTION_ARTIFACT_CHANGED')
        for name,h in lock['prior_art_sha256'].items():c.require(c.sha(c.PRIOR_ART/name)==h,'PRIOR_ART_CONTRACT_CHANGED')
        data.validate_lineage();return lock
    torch.set_num_threads(4);manifest=data.prepare_isu();history=baselines.historical_baselines()
    baseline_receipts=[baselines.ridge_revalidation(s,b) for s in ('G1','G2') for b in ('A','B')]
    c.write(c.PUBLIC/'BASELINE_REPLAY.json',baseline_receipts)
    c.require(c.read(c.PUBLIC/'P0_COMPLETE.json')['status']=='COMPLETE','P0_RESEARCH_NOT_COMPLETE')
    c.require((c.PUBLIC/'MAMBA2_REFERENCE_VERIFICATION.json').exists(),'MODEL_REFERENCE_ACCEPTANCE_NOT_COMPLETE')
    c.require(c.read(c.PUBLIC/'MAMBA2_REFERENCE_VERIFICATION.json').get('status')=='PASS','MODEL_REFERENCE_ACCEPTANCE_NOT_PASS')
    modelsha=c.sha(c.ROOT/'src/models/battery_mamba_prefix_future/model.py')
    profile=c.read(c.PUBLIC/'SYNTHETIC_MODEL_PROFILE.json');interface=c.read(c.PUBLIC/'SOURCE_TRAIN_INTERFACE_CHECK.json')
    c.require(c.read(c.PUBLIC/'MAMBA2_REFERENCE_VERIFICATION.json')['reference_source_sha256']==modelsha
        and profile['identity']['source_sha256']==modelsha and interface['model_source_sha256']==modelsha,
        'MODEL_ACCEPTANCE_OR_PROFILE_SOURCE_VERSION_CHANGED')
    c.require(interface['status']=='PASS' and profile['cumulative_actual_synthetic_optimizer_updates']==4,'MODEL_ACCEPTANCE_NOT_FROZEN')
    direct=('FlatMamba_Direct_A','HierMamba_Direct_A')
    units=[_unit(s,a,k,2,'P1') for a in direct for s in ('G1','G2') for k in c.SEEDS]
    units.extend(_unit(s,a,k,2,'P2') for a in c.ARMS if a not in direct for s in ('G1','G2') for k in c.SEEDS)
    templates=[_unit(s,'HierMamba_'+head+'_'+budget,k,3,'P3')
        for budget in ('A','B') for s in ('MG1','MG2') for head in ('Direct','Flow') for k in c.SEEDS]
    for architecture in ('HierMamba','HierGRU'):
        for k in c.SEEDS:
            matching=[u for u in units if u['arm'].startswith(architecture+'_') and u['seed']==k]
            c.require(len({u['initial_state_sha256'] for u in matching})==1,'MATCHED_DIRECT_FLOW_OR_METADATA_INITIALIZATION_CHANGED')
            c.require(len({u['registered_parameters'] for u in matching})==1,'MATCHED_HEAD_PARAMETER_COUNT_CHANGED')
    for k in c.SEEDS:
        c.require(len({u['head_initial_sha256'] for u in units if u['seed']==k})==1,'CROSS_ENCODER_COMMON_HEAD_INITIALIZATION_CHANGED')
    config={'task_id':'PCSA_BATTERY_MAMBA_PREFIX_FUTURE_V1','base':c.BASE,'branch':c.BRANCH,
        'units':units,'p3_unit_templates':templates,'training':TRAINING,'max_ISU_neural_units':28,'max_P3_neural_units':8,
        'numerical_backend_policy':TRAINING['numerical_backend_policy'],
        'max_total_neural_units':36,'p3_training':{**TRAINING,'effective_total':6400,'physical_total_including_recovery':6600},
        'p3_gate':'ISU_flow_resource_and_matched_direct_consistency; A preferred, else B; never change hyperparameters',
        'P3_external_baselines':'must compare both same-budget Ridge_RAW and Ridge_S; never claim win by only weaker baseline',
        'no_real_data_debug_updates':True,'metadata_budgets_separately_scored':True,
        'primary_A_baseline':'Ridge_RAW_A','primary_B_baseline':'Ridge_RAW_B',
        'resource_gates':{'relative_full_gain_min':.02,'absolute_full_gain_min':.0005,'both_G_positive':True,
            'both_seed_positive':True,'near_max_worsening':.05,'paired_flow_vs_direct_positive_each_G_and_seed':True},
        'bootstrap':{'resamples':2000,'seed':20261029,'unit':'protocol_group_within_split','average_seeds_before_sampling':True,'CI_is_gate':False},
        'P1_P2_all_selections_sealed_before_ISU_test_scoring':True,
        'future_label_barrier':'per model test role; cross split training-role overlap is disclosed',
        'new_innovation_established':False,'candidate_flow_prior':'classical_conditional_affine_LTI_latent_ODE',
        'backend':'dense_exact_Mamba2_SSD_O_L_squared_not_official_fused_efficiency',
        'stop_after_this_matrix_and_approved_P3':True}
    c.write(c.CONFIG,config)
    lock={**config,'status':'FROZEN_BEFORE_FORMAL_NEURAL_TRAINING','device':'cuda','code_sha256':{
        p.relative_to(c.ROOT).as_posix():c.sha(p) for p in frozen_paths()},'config_sha256':c.sha(c.CONFIG),
        'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),
        'prior_art_sha256':{p.name:c.sha(p) for p in c.PRIOR_ART.iterdir() if p.suffix in ('.md','.csv')},
        'reference_acceptance_sha256':c.sha(c.PUBLIC/'MAMBA2_REFERENCE_VERIFICATION.json'),
        'model_profile':profile,'model_profile_sha256':c.sha(c.PUBLIC/'SYNTHETIC_MODEL_PROFILE.json'),
        'source_interface_sha256':c.sha(c.PUBLIC/'SOURCE_TRAIN_INTERFACE_CHECK.json'),
        'historical_baselines_sha256':c.sha(c.PUBLIC/'HISTORICAL_BASELINES.json'),
        'source_baseline_replay_sha256':c.sha(c.PUBLIC/'BASELINE_REPLAY.json'),
        'P3_prior_scope_sha256':c.sha(c.KERNEL_PUBLIC/'MATR_SCOPE.json'),
        'P3_prior_data_manifest_sha256':c.sha(c.KERNEL_PRIVATE/'matr/DATA_MANIFEST.json'),
        'P3_prior_splits_sha256':c.sha(c.KERNEL_PRIVATE/'matr/SPLITS.json'),
        'task_contract_sha256':c.sha(c.ROOT.parent/'PCSA_MAMBA_LITERATURE_AND_RESEARCH_PLAN_20261029 (1).md'),
        'synthetic_full_model_optimizer_updates':4,'real_data_debug_optimizer_updates':0,
        'freeze_time_unix':time.time()}
    c.write(c.LOCK,lock,exclusive=True);return lock

def write_ledgers(receipts,phase='ISU'):
    expected=28 if phase=='ISU' else 8
    c.write(c.PRIVATE/(phase+'_TRAINING_RECEIPTS.json'),receipts)
    pub=[public_receipt(r) for r in receipts]
    c.write(c.PUBLIC/(phase+'_TRAINING_LEDGER.json'),{'expected':expected,'units':pub,
        'complete':sum(r['status']=='COMPLETE' for r in pub),'failed':sum(r['status'] not in ('COMPLETE',) for r in pub),
        'not_started':expected-len(pub),'real_data_debug_updates':0})
    readout.csv_write(c.PUBLIC/(phase+'_TRAINING_LEDGER.csv'),[
        {k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in pub])

def fail(u,e,budget):
    c.write(c.PRIVATE/'failures'/(u['unit_id']+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
    out={k:u[k] for k in ('unit_id','split','arm','model','source','budget','seed','stage','metadata_dim')}
    counts=budget.unit_counts(u['unit_id'])
    return dict(out,status='FAILED',error_type=type(e).__name__,lock_sha256=c.sha(c.LOCK),
        physical_step_attempts=counts['attempted'],physical_charged_updates=counts['charged_updates'],
        physical_successful_updates=counts['successful'],physical_amp_skips=counts['amp_skipped'],
        physical_uncertain_or_abandoned_updates=counts['uncertain_or_abandoned'])

def fit_matrix(lock,units,budget,phase):
    receipts=[]
    for u in units:
        try:r=train.fit(u,lock,resume=True,budget=budget)
        except Exception as e:r=fail(u,e,budget)
        r={**r,'stage':u['stage'],'budget':u['budget'],'source':u['source'],'model':u['model']}
        receipts.append(r);write_ledgers(receipts,phase)
        publish('save Mamba prefix unit '+u['unit_id'])
        print('NEURAL_UNIT',phase,len(receipts),'/',len(units),u['unit_id'],r['status'],flush=True)
        if phase=='ISU' and len(receipts)==8:
            c.write(c.PUBLIC/'P1_COMPLETE.json',{'status':'COMPLETE','all_registered_units_terminal':True,
                'success':sum(v['status']=='COMPLETE' for v in receipts),'failed':sum(v['status']!='COMPLETE' for v in receipts),
                'test_scoring_performed':False,'remaining_P2_matrix_unchanged':True,'lock_sha256':c.sha(c.LOCK)})
            publish('complete P1 prefix only Mamba baseline matrix')
    return receipts

def _phase_selection_units(receipts,phase,baseline_models):
    c.require(phase in ('ISU','MATR'),'REGISTERED_PHASE_REQUIRED')
    splits=('G1','G2') if phase=='ISU' else ('MG1','MG2')
    models=[]
    for r in receipts:
        models.append({k:r.get(k) for k in ('source','split','model','seed','budget','status','unit_id','selected_checkpoint_sha256','selected_state_sha256','best_step')})
    for s in splits:
        for b in baseline_models:
            record={'source':'ISU_ILCC' if phase=='ISU' else 'MATR','split':s,'model':b,'seed':None,
                'budget':b.rsplit('_',1)[-1]}
            if b=='KRR_RAW_B':
                previous=c.read(c.KERNEL_PRIVATE/'fits'/('ISU_ILCC__'+s+'__FULL')/'receipt.json')
                record.update(status=previous['status'],selected_alpha=previous['K']['alpha'],selected_eta=previous['K']['eta'],
                    model_sha256=previous['model_sha256'],old_selection_sha256=c.sha(c.KERNEL_PUBLIC/'SELECTION_COMPLETE.json'))
            else:
                rp=c.PRIVATE/'baselines'/s/(b+'_receipt.json')
                if rp.exists():
                    previous=c.read(rp)
                    record.update({k:previous.get(k) for k in ('status','selected_index','selected_alpha','coefficient_sha256','guard_sha256')})
                    record['source_selection_receipt_sha256']=c.sha(rp)
                else:record.update(status='FAILED',failure_reason='BASELINE_SOURCE_SELECTION_NOT_AVAILABLE')
            models.append(record)
    return models

def _validate_phase_selection(lock,receipts,phase,baseline_models,path):
    seal=c.read(path)
    c.require(seal.get('status')=='COMPLETE' and seal.get('phase')==phase
        and seal.get('lock_sha256')==c.sha(c.LOCK),'PHASE_SELECTION_CHANGED')
    c.require(seal.get('readout_units')==_phase_selection_units(receipts,phase,baseline_models),'SEALED_PHASE_CHECKPOINT_OR_BASELINE_SELECTION_CHANGED')
    return seal

def seal_phase(lock,receipts,phase,arms,baseline_models):
    path=c.PUBLIC/(phase+'_SELECTION_COMPLETE.json')
    splits=('G1','G2') if phase=='ISU' else ('MG1','MG2')
    expected={(s,a,k) for s in splits for a in arms for k in c.SEEDS}
    actual=[(r['split'],r['model'],r['seed']) for r in receipts]
    c.require(len(actual)==len(set(actual)) and set(actual)==expected,'ALL_REGISTERED_PHASE_UNITS_MUST_BE_TERMINAL_BEFORE_SEAL')
    c.require(all(r['status'] in ('COMPLETE','FAILED','EXECUTION_LIMITED','NO_QUERY_SUPERVISION') for r in receipts),'NONTERMINAL_PHASE_TRAINING_SELECTION')
    if path.exists():
        _validate_phase_selection(lock,receipts,phase,baseline_models,path);return path
    models=_phase_selection_units(receipts,phase,baseline_models)
    c.write(path,{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'phase':phase,'readout_units':models,
        'all_registered_selections_terminal':True,'source_validation_only':True,
        'test_role_entrypoint_used_for_future_numeric_targets_before_seal':False,
        'cross_split_training_role_overlap_disclosed':True,'sealed_time_unix':time.time()},exclusive=True)
    publish('seal '+phase+' Mamba selections');return path

def test_specs(lock,units,receipts,phase,baseline_models):
    phase_seal=c.PUBLIC/(phase+'_SELECTION_COMPLETE.json');specs=[]
    seal=_validate_phase_selection(lock,receipts,phase,baseline_models,phase_seal)
    selected={(r['split'],r['model'],r.get('seed')):r for r in seal['readout_units']}
    for u in units:
        r=next(v for v in receipts if v['unit_id']==u['unit_id'])
        base={'source':u['source'],'split':u['split'],'model':u['model'],'seed':u['seed'],'budget':u['budget']}
        if r['status']!='COMPLETE':specs.append(dict(base,status='READOUT_FAILED',failure_reason=r['status']));continue
        path=c.PRIVATE/'test_predictions'/u['split']/(u['model']+'__'+str(u['seed'])+'.npz');side=path.with_suffix('.identity.json')
        identity={'lock_sha256':c.sha(c.LOCK),'phase_selection_sha256':c.sha(phase_seal),'unit':u,
            'selected_checkpoint_sha256':r['selected_checkpoint_sha256']}
        try:
            if path.exists():
                previous=c.read(side);c.require(previous['identity']==identity and previous['sha256']==c.sha(path),'TEST_PREDICTION_CHANGED')
            else:
                pack=data.load_pack(u['split'],'test');net,_=train.load_selected(u,lock)
                q,dense,_,_=train.evaluate_model(net,pack,torch.device(lock['device']));del net
                train.save_evaluation(path,q,dense,pack);c.write(side,{'identity':identity,'sha256':c.sha(path)})
            specs.append(dict(base,path=str(path),sha256=c.sha(path),status='COMPLETE',target_support='V1.1'))
        except Exception as e:
            c.write(c.PRIVATE/'failures'/('readout_'+u['unit_id']+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
            specs.append(dict(base,status='READOUT_FAILED',failure_reason=type(e).__name__))
    for s in ('G1','G2') if phase=='ISU' else ('MG1','MG2'):
        for model in baseline_models:
            baseline=selected[(s,model,None)]
            base={'source':'ISU_ILCC' if phase=='ISU' else 'MATR','split':s,'model':model,'seed':None,'budget':model.rsplit('_',1)[-1]}
            if baseline['status']!='COMPLETE':
                specs.append(dict(base,status='READOUT_FAILED',failure_reason=baseline.get('failure_reason','BASELINE_SELECTION_FAILED')));continue
            try:
                if model=='KRR_RAW_B':specs.append(baselines.kernel_test_spec(s))
                else:
                    _,family,budget=model.split('_');specs.append(baselines.baseline_test_spec(s,budget,family))
            except Exception as e:
                c.write(c.PRIVATE/'failures'/('readout_'+s+'_'+model+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
                specs.append(dict(base,status='READOUT_FAILED',failure_reason=type(e).__name__))
    c.write(c.PRIVATE/(phase+'_TEST_ARCHIVE_MANIFEST.json'),specs);return specs

def run_phase_readout(lock,units,receipts,budget,phase,arms,baseline_models):
    seal=seal_phase(lock,receipts,phase,arms,baseline_models)
    specs=test_specs(lock,units,receipts,phase,baseline_models)
    output=c.PUBLIC if phase=='ISU' else c.PUBLIC/'MATR_P3'
    flags={'phase':phase,'new_neural_units':len(units),'complete_units':sum(r['status']=='COMPLETE' for r in receipts),
        'failed_units':[r['unit_id'] for r in receipts if r['status']!='COMPLETE'],
        'effective_successful_updates':sum(r.get('effective_successful_updates',0) for r in receipts),
        'physical_charged_updates':budget.charged_updates,'real_data_debug_updates':0,
        'late_best_at_budget':[r['unit_id'] for r in receipts if r.get('late_best_at_budget')]}
    return readout.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=output,
        private_dir=c.PRIVATE/'readout'/phase,source='ISU_ILCC' if phase=='ISU' else 'MATR',
        splits=('G1','G2') if phase=='ISU' else ('MG1','MG2'),arms=arms,baseline_models=baseline_models,
        execution_flags=flags,scope={'historically_exposed_development':True,'same_V1_1_and_population':True,
            'future_unknown_budget_A_is_conditional_prediction':True,'sources_fitted_independently':True})

def _validate_p3_gate(lock,gate,main_decision):
    c.require(gate.get('lock_sha256')==c.sha(c.LOCK) and gate.get('status') in ('APPROVED','NOT_APPROVED'),'P3_GATE_PARENT_CHANGED')
    c.require(gate.get('ISU_decision_sha256')==c.sha(c.PUBLIC/'RESEARCH_DECISION.json'),'P3_GATE_SOURCE_DECISION_CHANGED')
    selected=gate.get('selected_units',[])
    c.require(gate.get('selected_units_sha256')==c.canonical_sha(selected),'P3_SELECTED_MATRIX_HASH_CHANGED')
    proposed=main_decision['p3_gate'];approved=proposed.get('status')=='APPROVED'
    c.require((gate['status']=='APPROVED')==approved and gate.get('budget')==proposed.get('budget'),'P3_GATE_DIFFERS_FROM_FROZEN_ISU_DECISION')
    expected=[u for u in lock['p3_unit_templates'] if u['budget']==gate['budget']] if approved else []
    c.require(selected==expected and len(selected)==(8 if approved else 0)
        and len({u['unit_id'] for u in selected})==len(selected),'P3_TEMPLATE_SELECTION_INVALID')
    if approved:c.require(gate['budget'] in ('A','B') and {u['budget'] for u in selected}=={gate['budget']},'P3_INFORMATION_BUDGET_INVALID')
    return gate

def _p3_baseline_registration(budget_name):
    path=c.PUBLIC/'MATR_BASELINE_FIT_LOCK.json'
    expected={'status':'FROZEN','lock_sha256':c.sha(c.LOCK),
        'units':[dict(split=s,budget=budget_name,family=f) for s in ('MG1','MG2') for f in ('RAW','S')],
        'alpha_grid':list(c.ALPHAS),'new_A_grids_if_A':4,'no_test_values_used':True}
    if path.exists():c.require(c.read(path)==expected,'P3_BASELINE_REGISTRATION_CHANGED')
    else:c.write(path,expected,exclusive=True)
    return path

def conditional_p3(lock,main_decision):
    gatepath=c.PUBLIC/'P3_GATE.json'
    if gatepath.exists():
        gate=_validate_p3_gate(lock,c.read(gatepath),main_decision)
    else:
        proposed=main_decision['p3_gate'];budget_name=proposed.get('budget')
        approved=proposed.get('status')=='APPROVED'
        selected=[u for u in lock['p3_unit_templates'] if u['budget']==budget_name] if approved else []
        c.require(len(selected)==(8 if approved else 0),'P3_TEMPLATE_SELECTION_INVALID')
        gate={'status':'APPROVED' if approved else 'NOT_APPROVED','budget':budget_name,'lock_sha256':c.sha(c.LOCK),
            'ISU_decision_sha256':c.sha(c.PUBLIC/'RESEARCH_DECISION.json'),'selected_units':selected,
            'selected_units_sha256':c.canonical_sha(selected),'reasons':proposed.get('reasons',[]),
            'metadata_scope_previously_feasible':True,'no_new_splits_or_hyperparameters':True}
        c.write(gatepath,gate,exclusive=True);publish('record conditional MATR P3 gate')
    _validate_p3_gate(lock,gate,main_decision)
    if gate['status']!='APPROVED':return {'status':'NOT_STARTED_GATE_NOT_MET','new_neural_units':0,'gate':gate}
    data.prepare_matr();bn=gate['budget'];selected=gate['selected_units']
    _p3_baseline_registration(bn)
    baseline_receipts=[]
    for s in ('MG1','MG2'):
        try:baseline_receipts.append(baselines.prepare_matr_ridge(s,bn))
        except Exception as e:
            c.write(c.PRIVATE/'failures'/('baseline_'+s+'_'+bn+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
            baseline_receipts.append({'status':'FAILED','source':'MATR','split':s,'budget':bn,
                'new_fits':None,'error_type':type(e).__name__,'families':[]})
    budget=train.UpdateBudget(c.PRIVATE/'optimizer_updates_MATR_P3.jsonl',c.sha(c.LOCK),[u['unit_id'] for u in selected])
    if (c.PUBLIC/'MATR_SELECTION_COMPLETE.json').exists():
        receipts=c.read(c.PRIVATE/'MATR_TRAINING_RECEIPTS.json')
    else:receipts=fit_matrix(lock,selected,budget,'MATR')
    arms=tuple(dict.fromkeys(u['arm'] for u in selected));base_models=('Ridge_RAW_'+bn,'Ridge_S_'+bn)
    result=run_phase_readout(lock,selected,receipts,budget,'MATR',arms,base_models)
    decision=c.read(c.PUBLIC/'MATR_P3/RESEARCH_DECISION.json')
    from .report import generate
    generate(lock,result,decision,receipts,baseline_receipts,public_dir=c.PUBLIC/'MATR_P3',
        report_dir=c.REPORT/'MATR_P3',p3_status={'status':'COMPLETE','budget':bn})
    return {'status':'COMPLETE','new_neural_units':8,'budget':bn,'readout':result,'decision':decision,
        'effective_successful_updates':sum(r.get('effective_successful_updates',0) for r in receipts),
        'physical_charged_updates':budget.charged_updates}

def run_all():
    train.configure_numerics();torch.set_num_threads(4);lock=prepare()
    budget=train.UpdateBudget(c.PRIVATE/'optimizer_updates_ISU.jsonl',c.sha(c.LOCK),[u['unit_id'] for u in lock['units']])
    if (c.PUBLIC/'ISU_SELECTION_COMPLETE.json').exists():
        receipts=c.read(c.PRIVATE/'ISU_TRAINING_RECEIPTS.json')
    else:
        publish('freeze P1 P2 Mamba controlled matrix')
        receipts=fit_matrix(lock,lock['units'],budget,'ISU')
    result=run_phase_readout(lock,lock['units'],receipts,budget,'ISU',c.ARMS,BASELINES)
    decision=c.read(c.PUBLIC/'RESEARCH_DECISION.json');external=conditional_p3(lock,decision)
    from .report import generate
    baseline_receipts=c.read(c.PUBLIC/'BASELINE_REPLAY.json')
    generate(lock,result,decision,receipts,baseline_receipts,public_dir=c.PUBLIC,report_dir=c.REPORT,p3_status=external)
    c.write(c.PUBLIC/'COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),
        'selection_sha256':c.sha(c.PUBLIC/'ISU_SELECTION_COMPLETE.json'),'readout_sha256':c.sha(c.PUBLIC/'READOUT_COMPLETE.json'),
        'ISU_complete':sum(r['status']=='COMPLETE' for r in receipts),'ISU_failed':sum(r['status']!='COMPLETE' for r in receipts),
        'ISU_effective_successful_updates':sum(r.get('effective_successful_updates',0) for r in receipts),
        'ISU_physical_charged_updates':budget.charged_updates,'P3_status':external['status'],
        'P3_new_neural_units':external['new_neural_units'],'additional_training_started':False,
        'literature_and_implementation_review_complete':True,'scientific_report_complete':True})
    publish('complete battery Mamba baseline and flow attribution research')
    print('STUDY_COMPLETE',decision.get('research_exit'),external['status'],flush=True)
