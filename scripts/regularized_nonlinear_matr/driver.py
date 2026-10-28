"""Execute the fixed two-source kernel contract through sealed uniform scoring."""
from __future__ import annotations
import json,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from . import common as c,data,kernel,equivalence,matr,readout
from .publication import publish
from scripts.condition_generalization import metrics

def csv_write(path,rows):
    import csv
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,sort_keys=True,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})

def flat(summary):
    return {w:{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for w,row in summary.items()}

def score(q,pack):
    out,_=metrics.score(metrics.dense_from_queries(q),pack['target_encoded'],pack['target_mask'],pack['ids'],pack['sources'],pack['split_groups'])
    return out

def frozen_paths():
    paths=list((c.ROOT/'scripts/regularized_nonlinear_matr').glob('*.py'))
    paths.extend((c.ROOT/'tests').glob('test_regularized_nonlinear*.py'))
    paths.append(c.ROOT/'scripts/run_regularized_nonlinear_matr.py')
    paths.extend(c.ROOT/p for p in c.read(c.REPAIR_REPORT/'EXECUTION_LOCK.json')['code_sha256'])
    return sorted(set(paths))

def prepare():
    if c.LOCK.exists():
        lock=c.read(c.LOCK)
        for rel,h in lock['code_sha256'].items():c.require(c.sha(c.ROOT/rel)==h,'FROZEN_CODE_CHANGED_'+rel)
        for path,key in ((c.CONFIG,'config_sha256'),(c.PRIVATE/'DATA_MANIFEST.json','data_manifest_sha256'),
            (c.PUBLIC/'KERNEL_GEOMETRY.json','geometry_sha256'),(c.PUBLIC/'LINEAR_EQUIVALENCE.json','linear_equivalence_sha256'),
            (c.REPORT/'LITERATURE_POSITIONING.md','literature_sha256')):
            c.require(c.sha(path)==lock[key],'FROZEN_ARTIFACT_CHANGED_'+key)
        data.validate_isu();return lock
    isu=data.prepare_isu();ms=matr.prepare();eq=equivalence.run()
    c.require(eq['status']=='PASS','LINEAR_BASELINE_NOT_EQUIVALENT')
    sources={'ISU_ILCC':['G1','G2']}
    if ms['feasible_splits']:sources['MATR']=ms['feasible_splits']
    units=[];geometries={}
    for source,splits in sources.items():
        for split in splits:
            a,b=data.load_pack(source,split,'train'),data.load_pack(source,split,'val')
            if source=='MATR':
                artifact=data.fit_guard(a['features'],source,split)
                c.require(np.array_equal(data.apply_guard(a['features'],artifact),a['features']),'MATR_GUARD_CHANGED_TRAIN')
                c.write(c.PRIVATE/'guards'/(source+'_'+split+'.json'),artifact)
                c.write(c.PUBLIC/'guards'/(source+'_'+split+'.json'),artifact)
            artifact=data.guard_for(source,split)
            for information in ('SM','FULL'):
                uid=source+'__'+split+'__'+information
                X=data.matrix(a,information,artifact)
                if source=='ISU_ILCC':
                    accepted=[r for r in eq['units'] if r['split']==split and r['information']==information]
                    c.require(len(accepted)==1,'EXACT_ACCEPTED_ISU_GEOMETRY_REQUIRED')
                    geometry=accepted[0]['geometry']
                    c.require(geometry['train_features_sha256']==kernel._hash(X),'ACCEPTED_ISU_TRAIN_GEOMETRY_CHANGED')
                else:geometry=kernel.fit_geometry(X)
                units.append({'unit_id':uid,'source':source,'split':split,'information':information,
                    'feature_dimension':X.shape[1],'train_cells':len(a['ids']),'val_cells':len(b['ids']),
                    'guard_sha256':c.sha(c.PRIVATE/'guards'/(source+'_'+split+'.json'))})
                geometries[uid]=geometry
    c.write(c.PUBLIC/'KERNEL_GEOMETRY.json',geometries)
    index={'ISU_manifest_sha256':c.sha(c.PRIVATE/'ISU_DATA_MANIFEST.json'),
        'MATR_manifest_sha256':c.sha(matr.PRIVATE/'DATA_MANIFEST.json'),
        'MATR_cohort_sha256':c.sha(matr.PRIVATE/'COHORT.json'),
        'MATR_splits_sha256':c.sha(matr.PRIVATE/'SPLITS.json'),
        'MATR_candidate_pool_sha256':c.sha(matr.PRIVATE/'CANDIDATES.json'),
        'source_splits':sources,'MATR_scope':ms,'ISU':isu}
    c.write(c.PRIVATE/'DATA_MANIFEST.json',index)
    config={'task_id':'PCSA_REGULARIZED_NONLINEAR_AND_MATR_V1','base':c.BASE,'branch':c.BRANCH,
        'source_splits':sources,'units':units,'alphas':list(c.ALPHAS),'etas':list(c.ETAS),
        'geometry':'train median positive pair squared distances; centered-trace scale',
        'numeric_policy':kernel.numeric_policy(),'tie':'within1e-12 choose smaller_eta then larger_alpha',
        'queries':128,'query_coordinates':'rint(linspace(101,5000,128)); supplied record coordinates',
        'selection':'one eta/alpha pair for whole trajectory; val full group-macro native MAE',
        'resource_gates':{'relative_full_gain_min':.02,'absolute_full_gain_min':.0005,
            'each_split_positive':True,'near_worsening_max':.05,'nonlinear_eta_selected':True},
        'new_neural_training':0,'maximum_grid_units':8,'maximum_unique_candidates':216,
        'bootstrap':{'resamples':2000,'seed':20261029,'unit':'protocol_group_within_source_split','CI_is_gate':False},
        'same_ISU_split_scalers_labels_masks_anchor_and_features':True,'sources_fitted_separately':True,
        'MATR_scope_status':ms['status'],'prior_development_exposure_retained':True,'stop_after_this_round':True}
    c.write(c.CONFIG,config)
    lock={**config,'status':'FROZEN_BEFORE_FORMAL_MIXED_KERNEL_FITS','code_sha256':{
        p.relative_to(c.ROOT).as_posix():c.sha(p) for p in frozen_paths()},'config_sha256':c.sha(c.CONFIG),
        'data_manifest_sha256':c.sha(c.PRIVATE/'DATA_MANIFEST.json'),'geometry_sha256':c.sha(c.PUBLIC/'KERNEL_GEOMETRY.json'),
        'linear_equivalence_sha256':c.sha(c.PUBLIC/'LINEAR_EQUIVALENCE.json'),
        'literature_sha256':c.sha(c.REPORT/'LITERATURE_POSITIONING.md'),
        'task_contract_sha256':c.sha(c.ROOT.parent/'CODEX_TASK_PCSA_REGULARIZED_NONLINEAR_AND_MATR_V1.md'),
        'old_repair_lock_sha256':c.sha(c.REPAIR_REPORT/'EXECUTION_LOCK.json'),
        'MATR_splits_sha256':index['MATR_splits_sha256'],'freeze_time_unix':time.time(),
        'prelock_numerical_acceptance_only':{'eta0_combinations':eq['alpha_combinations_checked'],
            'eigh_factorizations':eq['actual_eigh_factorizations_for_numerical_acceptance'],
            'query_equation_rhs_solves':eq['query_equation_solves_for_numerical_acceptance'],
            'test_values_decoded':False,'neural_updates':0}}
    c.write(c.LOCK,lock,exclusive=True);return lock

def best(candidates,linear=False):
    available=[r for r in candidates if not linear or r['eta']==0]
    c.require(available,'NO_REGISTERED_SELECTION_CANDIDATE')
    at=available[0]
    for r in available[1:]:
        delta=r['validation']['full']['mae']-at['validation']['full']['mae']
        if delta < -1e-12 or abs(delta)<=1e-12 and (r['eta'],-r['alpha'])<(at['eta'],-at['alpha']):at=r
    return at

def _cost_event(value):
    p=c.PRIVATE/'fit_costs.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8',newline='\n') as f:f.write(json.dumps(value,sort_keys=True,allow_nan=False)+'\n');f.flush()

def fit_unit(u,lock):
    directory=c.PRIVATE/'fits'/u['unit_id'];rp=directory/'receipt.json'
    if rp.exists():
        receipt=c.read(rp);c.require(receipt['lock_sha256']==c.sha(c.LOCK),'FIT_LOCK_CHANGED')
        for item in receipt['artifacts']:c.authenticated(c.PRIVATE,item)
        return receipt
    a,b=data.load_pack(u['source'],u['split'],'train'),data.load_pack(u['source'],u['split'],'val')
    artifact=data.guard_for(u['source'],u['split']);X=data.matrix(a,u['information'],artifact);V=data.matrix(b,u['information'],artifact)
    geometry=c.read(c.PUBLIC/'KERNEL_GEOMETRY.json')[u['unit_id']]
    eta_set=tuple(e for e in geometry['allowed_etas'] if u['source']!='ISU_ILCC' or e!=0.)
    model_path=directory/'kernel_model.npz';identity_path=directory/'model_identity.json';model=None
    if eta_set:
        identity={'lock_sha256':c.sha(c.LOCK),'unit':u,'geometry_sha256':c.canonical_sha(geometry),'etas':list(eta_set)}
        if identity_path.exists():
            cache=c.read(identity_path);c.require(cache['identity']==identity and c.sha(model_path)==cache['sha256'],'KERNEL_MODEL_CACHE_CHANGED')
            model=kernel.load_model(model_path)
        else:
            c.require(not model_path.exists(),'ORPHAN_KERNEL_MODEL_REQUIRES_IDENTITY_REPAIR')
            _cost_event({'event':'BEGIN_FIT','unit_id':u['unit_id'],'lock_sha256':c.sha(c.LOCK)})
            model=kernel.fit_grid(X,a['target_encoded'],a['target_mask'],a['anchor'],geometry=geometry,etas=eta_set)
            _cost_event({'event':'FIT_RETURN','unit_id':u['unit_id'],'costs':model['costs']})
            kernel.save_model(model_path,model);c.write(identity_path,{'identity':identity,'sha256':c.sha(model_path)})
    predictions={};cost_rows=[];old_path=None
    if u['source']=='ISU_ILCC':
        saved,previous,old_path=data.old_ridge(u['split'],u['information'])
        for ai,alpha in enumerate(c.ALPHAS):
            predictions[(0.,alpha)]=data.old_queries(u['split'],u['information'],b,ai,artifact)
            cost_rows.append({'eta':0.,'alpha':alpha,'status':'REUSED_ORIGINAL_RIDGE_LINEAR_VERIFIED',
                'new_eigh_factorizations':0,'query_equation_solves':0,'reused_original_coefficients':True})
    if model is not None:
        predictions.update(kernel.predict_grid(model,V,b['anchor']));cost_rows.extend(model['ledger'])
    candidates=[{'eta':e,'alpha':alpha,'validation':flat(score(q,b))} for (e,alpha),q in sorted(predictions.items())]
    L,K=best(candidates,True),best(candidates)
    if u['source']=='ISU_ILCC':c.require(L['alpha']==float(saved['alpha_grid'][int(saved['selected_index'])]),'OLD_RIDGE_LINEAR_SELECTION_CHANGED')
    qpath=directory/'validation_queries.npz'
    pairs=list(predictions);c.save_npz(qpath,queries=np.stack([predictions[p] for p in pairs]),
        etas=np.asarray([p[0] for p in pairs]),alphas=np.asarray([p[1] for p in pairs]),ids=b['ids'])
    artifacts=[c.item(qpath)]+([c.item(model_path),c.item(identity_path)] if model is not None else [])
    for r in candidates:r.update(selected_L=r['eta']==L['eta'] and r['alpha']==L['alpha'],selected_K=r['eta']==K['eta'] and r['alpha']==K['alpha'])
    receipt={**u,'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'L':L,'K':K,'validation_candidates':candidates,
        'fit_ledger':cost_rows,'artifacts':artifacts,'model_sha256':c.sha(model_path) if model is not None else None,
        'old_linear_coefficients_sha256':c.sha(old_path) if old_path else None,
        'costs':model['costs'] if model is not None else {'candidate_combinations':0,'actual_eigh_factorizations':0,'query_equation_solves':0},
        'reused_linear_candidates':9 if u['source']=='ISU_ILCC' else 0,'evaluated_candidates':len(candidates),
        'new_kernel_candidates':len(predictions)-(9 if u['source']=='ISU_ILCC' else 0),
        'source_selection_only':True,'test_values_or_labels_decoded':False,'new_neural_training':0}
    c.write(rp,receipt);return receipt

def ledgers(receipts):
    fits=[];validation=[]
    for r in receipts:
        for row in r.get('fit_ledger',[]):fits.append({k:r[k] for k in ('unit_id','source','split','information')}|row)
        for row in r.get('validation_candidates',[]):validation.append({k:r[k] for k in ('unit_id','source','split','information')}|
            {k:row[k] for k in ('eta','alpha','selected_L','selected_K')}|{'val_full_native_mae':row['validation']['full']['mae'],
                'val_near_native_mae':row['validation']['near']['mae'],'val_far_native_mae':row['validation']['far']['mae']})
    csv_write(c.PUBLIC/'FIT_LEDGER.csv',fits);csv_write(c.PUBLIC/'VALIDATION_SELECTIONS.csv',validation)
    c.write(c.PUBLIC/'FIT_RECEIPTS.json',receipts)

def run_all():
    with threadpool_limits(limits=1):
        lock=prepare()
        if (c.PUBLIC/'SELECTION_COMPLETE.json').exists():return finish(lock,c.read(c.PUBLIC/'FIT_RECEIPTS.json'))
        publish('freeze regularized nonlinear and MATR protocol contract')
        receipts=[]
        for u in lock['units']:
            try:r=fit_unit(u,lock)
            except Exception as e:
                c.write(c.PRIVATE/'failures'/(u['unit_id']+'.json'),{'error':str(e),'traceback':traceback.format_exc()})
                r={**u,'status':'FAILED','error_type':type(e).__name__,'lock_sha256':c.sha(c.LOCK)}
            receipts.append(r);ledgers(receipts)
            publish('save fixed kernel grid '+u['unit_id'])
            print('GRID',len(receipts),'/',len(lock['units']),u['unit_id'],r['status'],
                'L',r.get('L',{}).get('alpha'),'K',(r.get('K',{}).get('eta'),r.get('K',{}).get('alpha')),flush=True)
        selected=[]
        for r in receipts:
            for selector in ('L','K'):
                v=r.get(selector,{})
                selected.append({'source':r['source'],'split':r['split'],'model':selector+'-'+r['information'],
                    'seed':None,'status':r['status'],'selected_eta':v.get('eta'),'selected_alpha':v.get('alpha'),
                    'unit_id':r['unit_id'],'model_sha256':r.get('model_sha256'),
                    'old_linear_coefficients_sha256':r.get('old_linear_coefficients_sha256')})
        c.write(c.PUBLIC/'SELECTION_COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),
            'readout_units':selected,'grid_units':receipts,'source_selection_only':True,
            'all_sources_sealed_before_test_scoring':True,
            'test_role_entrypoint_decoded_future_targets_before_seal':False,
            'cross_split_role_overlap_disclosed':True,
            'sealed_time_unix':time.time()},exclusive=True)
        publish('seal all source kernel selections')
        return finish(lock,receipts)

def finish(lock,receipts):
    sealpath=c.PUBLIC/'SELECTION_COMPLETE.json';seal=c.read(sealpath)
    c.require(seal['lock_sha256']==c.sha(c.LOCK),'SOURCE_SELECTION_LOCK_CHANGED')
    # Fail before loading any holdout targets if the selected grid receipts drift.
    c.require(seal['grid_units']==receipts,'SEALED_FIT_RECEIPTS_CHANGED')
    specs=[]
    for r in receipts:
        if r['status']!='COMPLETE':
            for selector in ('L','K'):
                specs.append({'source':r['source'],'split':r['split'],'model':selector+'-'+r['information'],
                    'seed':None,'status':'READOUT_FAILED','failure_reason':r.get('error_type',r['status']),
                    'selected_eta':None,'selected_alpha':None,'target_support':'V1.1'})
            continue
        pack=data.load_pack(r['source'],r['split'],'test');artifact=data.guard_for(r['source'],r['split'])
        X=data.matrix(pack,r['information'],artifact)
        model=None;directory=c.PRIVATE/'fits'/r['unit_id']
        for selector in ('L','K'):
            selected=r[selector];eta,alpha=selected['eta'],selected['alpha']
            path=c.PRIVATE/'test_predictions'/r['source']/r['split']/(selector+'-'+r['information']+'.npz')
            identity={'lock_sha256':c.sha(c.LOCK),'selection_sha256':c.sha(sealpath),'unit_id':r['unit_id'],
                'selector':selector,'eta':eta,'alpha':alpha,'model_sha256':r.get('model_sha256'),
                'old_linear_coefficients_sha256':r.get('old_linear_coefficients_sha256')}
            side=path.with_suffix('.identity.json')
            if path.exists():
                saved=c.read(side);c.require(saved['identity']==identity and saved['sha256']==c.sha(path),'TEST_ARCHIVE_CHANGED')
            else:
                if r['source']=='ISU_ILCC' and eta==0:
                    q=data.old_queries(r['split'],r['information'],pack,list(c.ALPHAS).index(alpha),artifact)
                else:
                    if model is None:model=kernel.load_model(directory/'kernel_model.npz')
                    q=kernel.predict(model,X,pack['anchor'],eta,alpha)
                prediction=metrics.dense_from_queries(q)
                arrays={k:pack[k] for k in ('target_encoded','target_mask','ids','sources','split_groups','anchor')}
                c.save_npz(path,queries=q,prediction=prediction,**arrays,query_cycles=c.query_cycles(),query_indices=c.query_indices(),
                    target_support=np.asarray('V1.1'))
                c.write(side,{'identity':identity,'sha256':c.sha(path)})
            specs.append({'source':r['source'],'split':r['split'],'model':selector+'-'+r['information'],'seed':None,
                'path':str(path),'sha256':c.sha(path),'selected_eta':eta,'selected_alpha':alpha,'target_support':'V1.1','status':'COMPLETE'})
    c.write(c.PRIVATE/'TEST_ARCHIVE_MANIFEST.json',specs)
    flags={'new_neural_training':0,'grid_units':len(lock['units']),
        'complete_grids':sum(r['status']=='COMPLETE' for r in receipts),'failed_grids':[r['unit_id'] for r in receipts if r['status']!='COMPLETE'],
        'evaluated_candidates':sum(r.get('evaluated_candidates',0) for r in receipts),
        'reused_original_linear_candidates':sum(r.get('reused_linear_candidates',0) for r in receipts),
        'formal_actual_eigh_factorizations':sum(r.get('costs',{}).get('actual_eigh_factorizations',0) for r in receipts),
        'linear_acceptance_actual_eigh_factorizations':lock['prelock_numerical_acceptance_only']['eigh_factorizations'],
        'formal_query_equation_solves':sum(r.get('costs',{}).get('query_equation_solves',0) for r in receipts)}
    scope=c.read(c.PUBLIC/'MATR_SCOPE.json')
    result=readout.run_readout(specs,selection_path=sealpath,selection_sha256=c.sha(sealpath),output_dir=c.PUBLIC,
        private_dir=c.PRIVATE/'readout',source_splits=lock['source_splits'],
        scope={'MATR':scope,'ISU':'historically_exposed_G1_G2','sources_not_pooled':True},execution_flags=flags)
    from .report import generate
    generate(lock,result,c.read(c.PUBLIC/'RESEARCH_DECISION.json'),receipts,public_dir=c.PUBLIC,report_dir=c.REPORT,
        matr_scope=scope,equivalence=c.read(c.PUBLIC/'LINEAR_EQUIVALENCE.json'))
    c.write(c.PUBLIC/'COMPLETE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'selection_sha256':c.sha(sealpath),
        'readout_sha256':c.sha(c.PUBLIC/'READOUT_COMPLETE.json'),'execution':flags,'scientific_report_complete':True,
        'additional_training_started':False})
    publish('complete bounded nonlinear and MATR research report')
    print('STUDY_COMPLETE',c.read(c.PUBLIC/'RESEARCH_DECISION.json').get('research_exit'),flush=True)
