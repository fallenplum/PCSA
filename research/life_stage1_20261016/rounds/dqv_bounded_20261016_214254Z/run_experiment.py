"""One authorized frozen run. All outputs local; real gate is fail-fast."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import traceback
import numpy as np
from dqv_core import (SOURCES,GateFailure,check_units,extract_stage,fixed_roles,make_grid,differences,
 perfect_pairs,check_swap_strength,donor_map,design_matrix,fit_scale,ridge_fit,ridge_predict,
 equal_source_metric,metrics,select_alpha,LabelPermissions,FitCounter,performance_decision)
from prefix_reader import read_prefix

OUT=Path(__file__).resolve().parent
def save(path,value):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=True,indent=2,allow_nan=False);f.write('\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def build_layer(kind,held,train,roles,data,state):
    stage=data['stages'];a=data['A'];q100=data['Q100'];domains=data['domains'];ids=data['ids']
    if kind=='inner':
        fit=[i for d in SOURCES if d!=held for i in roles[d]['fit']]
        val=[i for d in SOURCES if d!=held for i in roles[d]['validation']]
        role_sets={'fit':fit,'validation':val}
    else:
        fit=train;val=[i for i,d in enumerate(domains) if d==held]
        role_sets={'train':fit,'eval':val}
    state['layer_attempts']+=1
    grid=make_grid(stage,fit)
    b,c=differences(stage,q100,grid)
    state['layer_grid_coverage_passes']+=1
    donors={};pair_detail={}
    for role,indices in role_sets.items():
        state['role_matching_attempts']+=1
        pairs=perfect_pairs(indices,a,q100,domains,ids)
        state['role_matching_passes']+=1
        strength=check_swap_strength(pairs,b)
        state['pair_strength_checks_passed']+=len(pairs)
        donors.update(donor_map(pairs,set(indices)))
        pair_detail[role]={'pairs':pairs,'strength':strength}
    return {'grid':grid,'B':b,'C':c,'donors':donors,'fit':fit,'validation':val,'pair_detail':pair_detail}

def scales(layer,a):
    indices=layer['fit'];ma,sa=fit_scale(a[indices]);mb,sb=fit_scale(layer['B'][indices]);mc,sc=fit_scale(layer['C'][indices])
    return {'A':(ma,sa),'B':(np.r_[ma,mb],np.r_[sa,sb]),'C':(np.r_[ma,mc],np.r_[sa,sc]),'D':(np.r_[ma,mb],np.r_[sa,sb])}

def train_all(data,layers,state,plan):
    a=data['A'];domains=data['domains'];predictions={};selection=[]
    counter=FitCounter(60)
    def load_y(index):
        entry=plan['selected'][index]
        path=Path(plan['prior_pilot_dir'])/'local_private'/f"record_{entry['pilot_selection_index']:03d}.json"
        state['candidate_label_file_reads']+=1
        record=json.loads(path.read_text(encoding='utf-8'))
        if record['stable_id']!=entry['stable_id'] or record['domain']!=entry['domain'] or not record['eligible']:
            raise RuntimeError('CACHED_LABEL_ID_OR_ELIGIBILITY_MISMATCH')
        value=float(record['Y'])
        if not np.isfinite(value):raise RuntimeError('NONFINITE_CACHED_LABEL')
        return value
    def fit_model(z,y,alpha):
        counter.start_fit();state['actual_Ridge_fits']=counter.count
        return ridge_fit(z,y,alpha)
    for held in SOURCES:
        inner=layers[held]['inner'];final=layers[held]['final']
        fit=inner['fit'];val=inner['validation'];train=final['fit'];test=final['validation']
        access=LabelPermissions(load_y,{'fit':fit,'validation':val,'train':train})
        yfit=access.get('fit',fit);yval=access.get('validation',val)
        scale_inner=scales(inner,a);scale_final=scales(final,a)
        predictions[held]={}
        for branch in ('A','B','C','D'):
            xf=design_matrix(branch,fit,a,inner['B'],inner['C'],inner['donors'])
            xv=design_matrix(branch,val,a,inner['B'],inner['C'],inner['donors'])
            mean,std=scale_inner[branch];zf=(xf-mean)/std;zv=(xv-mean)/std
            scores={}
            for alpha in (.1,1.,10.,100.):
                model=fit_model(zf,yfit,alpha)
                score=equal_source_metric(yval,ridge_predict(model,zv),[domains[i] for i in val])
                scores[alpha]=score['MAE']
            alpha=select_alpha(scores)
            ytrain=access.get('train',train)
            xt=design_matrix(branch,train,a,final['B'],final['C'],final['donors'])
            xe=design_matrix(branch,test,a,final['B'],final['C'],final['donors'])
            mean,std=scale_final[branch]
            model=fit_model((xt-mean)/std,ytrain,alpha)
            pred=ridge_predict(model,(xe-mean)/std)
            if not np.isfinite(pred).all():raise RuntimeError('NONFINITE_PREDICTION')
            predictions[held][branch]=pred
            selection.append({'held_source':held,'branch':branch,'selected_alpha':alpha,'validation_MAE_by_alpha':scores})
        assert all(domains[i]!=held for item in access.allowlists.values() for i in item)
        state['fold_label_access_counts'][held]=access.calls
    if counter.count!=60:raise RuntimeError('FIT_COUNT_NOT60')
    # Lock all predictions before enabling held-label scoring. Other folds may
    # already have trained on these entities; isolation is fold-local.
    prediction_digest=hashlib.sha256(b''.join(predictions[d][b].astype('<f8').tobytes() for d in SOURCES for b in ('A','B','C','D'))).hexdigest()
    save(OUT/'PREDICTIONS_LOCKED.json',{'status':'LOCKED_BEFORE_HELD_SCORING','public_prediction_integrity_sha256':prediction_digest,'fits':counter.count,'held_scoring_started':False})
    per_source={}
    for held in SOURCES:
        indices=layers[held]['final']['validation']
        access=LabelPermissions(load_y,{'held_score':indices})
        y=access.get('held_score',indices)
        per_source[held]={b:metrics(y,predictions[held][b]) for b in ('A','B','C','D')}
        state['held_scoring_entities']+=len(indices)
    equal,checks,decision=performance_decision(per_source)
    save(OUT/'MODEL_RESULTS.json',{'per_source':per_source,'equal_source':equal,'fixed_GO_checks':checks,'decision':decision,'alpha_selection':selection,'fit_count':counter.count})
    save(OUT/'local_private/PREDICTIONS.json',{d:{b:predictions[d][b].tolist() for b in ('A','B','C','D')} for d in SOURCES})
    return decision

def main():
    freeze=json.loads((OUT/'FREEZE_RECEIPT.json').read_text(encoding='utf-8'))
    for name,sha in freeze['frozen_source_and_protocol_sha256'].items():
        if digest(OUT/name)!=sha:raise RuntimeError('FROZEN_SOURCE_CHANGED')
    tests=json.loads((OUT/'TESTS_DONE.json').read_text(encoding='utf-8'))
    if tests['status']!='PASS':raise RuntimeError('SYNTHETIC_TESTS_NOT_PASS')
    plan=json.loads((OUT/'local_private/INPUT_PLAN.json').read_text(encoding='utf-8'))
    assert len(plan['selected'])==30 and Counter(e['domain'] for e in plan['selected'])==Counter(dict.fromkeys(SOURCES,10))
    raw_root=Path(plan['raw_root']).resolve()
    save(OUT/'RUN_STARTED.json',{'started_utc':datetime.now(timezone.utc).isoformat(),'fixed_entities':30,'CPU_threads':1,'GPU':False,'no_rerun_guard':True})
    started=time.perf_counter();cpu=time.process_time()
    state={'decision':None,'fixed_entities':30,'input_entities_attempted':0,'input_entities_passed':0,
      'raw_files_opened':0,'decoded_retained_records':0,'maximum_decoded_per_entity':0,'serialized_bytes_read':0,
      'curve_observations_attempted':0,'curve_observations_passed':0,'source_stat_changed_entities':0,
      'layer_attempts':0,'layer_grid_coverage_passes':0,'role_matching_attempts':0,'role_matching_passes':0,
      'pair_strength_checks_passed':0,'actual_Ridge_fits':0,'candidate_label_file_reads':0,'held_scoring_entities':0,
      'fold_label_access_counts':{},'failure':None,'failure_source':None,'blocker':None}
    stages=[];avec=[];q100s=[];ids=[];domains=[];private_rows=[]
    action='input_plan';target=None;current_source=None
    try:
        for index,entry in enumerate(plan['selected']):
            current_source=entry['domain'];state['input_entities_attempted']+=1
            if len(entry['raw_candidates'])!=1:raise GateFailure('RAW_NOT_UNIQUE')
            meta=entry['raw_candidates'][0];path=Path(meta['path']).resolve();target=str(path)
            if not path.is_relative_to(raw_root):raise GateFailure('RAW_OUTSIDE_AUTHORIZED_ROOT')
            action='stat authorized raw';before=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(meta['bytes'],meta['mtime_ns']):raise GateFailure('RAW_CHANGED_SINCE_FIXED_SELECTION')
            action='open authorized raw read-only, decode at most first100'
            try:
                with path.open('rb') as f:
                    state['raw_files_opened']+=1;result=read_prefix(f,100)
            finally:
                after=path.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                    state['source_stat_changed_entities']+=1
                    raise GateFailure('SOURCE_CHANGED_DURING_READ')
            rows=result['rows'];header=result['header']
            state['decoded_retained_records']+=len(rows);state['maximum_decoded_per_entity']=max(state['maximum_decoded_per_entity'],len(rows))
            state['serialized_bytes_read']+=result['serialized_bytes_read']
            action='validate X-only first100 and observation10/100'
            if len(rows)!=100:raise GateFailure('FEWER_THAN100_RETAINED_RECORDS')
            check_units(header)
            embedded=header.get('cell_id')
            if isinstance(embedded,bytes):embedded=embedded.decode('utf-8')
            norm=lambda v:v[:-4] if isinstance(v,str) and v.endswith('.pkl') else v
            if norm(embedded)!=norm(entry['battery_id']):raise GateFailure('EMBEDDED_ID_MISMATCH')
            if not all(r['usable'] for r in rows):
                raise GateFailure('INVALID_PREFIX_CAPACITY',{'invalid_rows':sum(not r['usable'] for r in rows)})
            q100=float(rows[99]['Q']);a=np.array([r['Q']/q100 for r in rows])
            if not np.isfinite(a).all():raise GateFailure('NONFINITE_PREFIX_RATIOS')
            curves={}
            for ordinal in (10,100):
                state['curve_observations_attempted']+=1
                capture=rows[ordinal-1].get('curve_capture')
                if capture is None:raise GateFailure('CURVE_CAPTURE_MISSING')
                curves[ordinal]=extract_stage(capture,q100,float(rows[ordinal-1]['Q']))
                state['curve_observations_passed']+=1
            stages.append(curves);avec.append(a);q100s.append(q100);ids.append(entry['stable_id']);domains.append(entry['domain'])
            state['input_entities_passed']+=1
            private_rows.append({'entity_index':index,'domain':entry['domain'],'pass':True,'source_stat_unchanged':True})
            del rows,header,result,capture
            print(json.dumps({'X_entity_passes':state['input_entities_passed'],'fixed30':30,'source':current_source}),flush=True)
        if len(stages)!=30:raise GateFailure('COVERAGE_BELOW30')
        data={'stages':stages,'A':np.asarray(avec),'Q100':np.asarray(q100s),'ids':ids,'domains':domains}
        roles=fixed_roles(ids,domains);layers={}
        for held in SOURCES:
            current_source=held;action='X-only train grid, all-curve support and within-role matching';target=None
            train=[i for i,d in enumerate(domains) if d!=held]
            layers[held]={kind:build_layer(kind,held,train,roles,data,state) for kind in ('inner','final')}
        save(OUT/'INPUT_GATE_PASS.json',{'status':'ALL_X_GATES_PASS','entities':30,'sources':3,'candidate_label_reads_so_far':0,'fits_so_far':0})
        save(OUT/'local_private/FIXED_ROLES_AND_LAYERS.json',{'roles':roles,'layers':{d:{kind:{'grid_V':v['grid'].tolist(),'fit':v['fit'],'validation':v['validation'],'pair_detail':v['pair_detail']} for kind,v in layer.items()} for d,layer in layers.items()}})
        action='authorized <=60 CPU Ridge fits with fold-local cached-label permissions'
        state['decision']=train_all(data,layers,state,plan)
    except GateFailure as exc:
        state.update(decision='INFEASIBLE',failure={'code':exc.code,'details':exc.details},failure_source=current_source)
        if state['actual_Ridge_fits'] or state['candidate_label_file_reads']:
            state['decision']='INVALID_EXECUTION';state['failure']['label_or_fit_before_gate_failure']=True
    except (PermissionError,FileNotFoundError,OSError) as exc:
        state.update(decision='BLOCKED',blocker={'action':action,'target':target,'exception':type(exc).__name__,'reason':str(exc),'execution_outcome':'read denied or unavailable; no retry performed'})
    except Exception as exc:
        state.update(decision='INVALID_EXECUTION',failure={'code':type(exc).__name__,'action':action})
        save(OUT/'local_private/EXCEPTION.json',{'traceback':traceback.format_exc()})
    state.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_time_seconds=time.perf_counter()-started,
      process_CPU_seconds=time.process_time()-cpu,input_entities_not_checked=30-state['input_entities_attempted'],
      CPU_threads=1,GPU=False,models_or_weights_loaded=0,neural_training=0,old_experiments_rerun=0,
      old_data_or_N46_writes=0,source_stat_unchanged_for_opened_files=state['source_stat_changed_entities']==0,
      publication='NOT_ATTEMPTED_LOCAL_REVIEW_ONLY',Python=platform.python_version(),NumPy=np.__version__,
      feasibility_is_not_a_performance_result=state['decision']=='INFEASIBLE',power_or_independent_confirmation_claim=False)
    save(OUT/'RESULTS.json',state)
    save(OUT/'local_private/INPUT_CHECK_PROGRESS.json',private_rows)
    if state['blocker']:save(OUT/'local_private/BLOCKER.json',state['blocker'])
    public={k:v for k,v in state.items() if k not in ('blocker','fold_label_access_counts')}
    if state['blocker']:public['blocker']={'action':state['blocker']['action'],'exception':state['blocker']['exception'],'private_target_details':'local_private/BLOCKER.json','outcome':state['blocker']['execution_outcome']}
    save(OUT/'RUN_DONE.json',public)
    print(json.dumps(public,ensure_ascii=True),flush=True)

if __name__=='__main__':main()
