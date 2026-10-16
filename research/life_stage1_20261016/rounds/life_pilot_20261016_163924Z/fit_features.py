"""Bounded fixed-K development fits; all inputs from the existing prefix cache."""
import json
import sys
import time
import traceback
import numpy as np
from pilot_common import ROOT,load_frozen,load_module,metrics,read_json,save_csv,save_json,sha


def main():
    if (ROOT/'FEATURES_DONE.json').exists():
        print('REUSE_COMPLETED_FEATURE_PHASE');return
    config,cohort,stage=load_frozen();start=time.monotonic()
    sys.path.insert(0,str(stage));baseline=load_module('frozen_stage1_baselines',stage/'baselines.py')
    data=read_json(stage/'local_private/development_features.json')
    lookup={(r['source'],r['budget'],r['cell']):r for r in data}
    rows=[];matched=[];predictions=[];warnings_out=[];failures=[];primary={}
    fits=0;medians=0
    def pack(source,k,names):
        selected=[lookup[source,k,n] for n in sorted(names)]
        return selected,np.array([r['x'] for r in selected]),np.array([r['y'] for r in selected])
    def run(source,k,train_names,eval_groups,scope):
        nonlocal fits,medians
        _,x,y=pack(source,k,train_names)
        evaluations={role:pack(source,k,names) for role,names in eval_groups.items()}
        extra_predictions={role:[] for role in evaluations};extra_logs={role:[] for role in evaluations}
        for name in ['TrainMedian','Ridge','ExtraTrees','MLP']:
            seeds=config['seeds'] if scope=='main' and name in ['ExtraTrees','MLP'] else [42]
            for seed in seeds:
                if time.monotonic()-start>config['limits_seconds']['feature_phase']:
                    raise TimeoutError('Feature phase exceeded frozen wall-clock cap')
                t=time.monotonic()
                try:
                    if name=='TrainMedian':
                        scaler=model=None;warn=[];medians+=1
                    else:
                        scaler,model,warn=baseline.fit_model(name,x,y,seed,normalize_mlp=True);fits+=1
                    row=dict(scope=scope,source=source,budget=k,model=name,seed=seed,n_train=len(y),
                             warning_count=len(warn))
                    for role,(ds,xe,ye) in evaluations.items():
                        p=np.full(len(ye),np.median(y)) if model is None else baseline.predict(scaler,model,xe)
                        assert np.isfinite(p).all()
                        row['n_'+role]=len(ye)
                        row.update({role+'_'+key:value for key,value in metrics(ye,p).items()})
                        predictions.extend(dict(scope=scope,source=source,budget=k,model=name,seed=seed,
                            role=role,cell=d['cell'],y=float(label),prediction=float(value))
                            for d,label,value in zip(ds,ye,p))
                        if name=='ExtraTrees' and scope=='main':
                            extra_predictions[role].append(p)
                            extra_logs[role].append(np.stack([tree.predict(scaler.transform(xe)) for tree in model.estimators_]))
                    row['seconds']=time.monotonic()-t
                    (rows if scope=='main' else matched).append(row)
                    warnings_out.extend(dict(scope=scope,source=source,budget=k,model=name,seed=seed,warning=w) for w in warn)
                except Exception:
                    failures.append(dict(scope=scope,source=source,budget=k,model=name,seed=seed,error=traceback.format_exc()))
        if scope=='main':
            for role,(ds,_,ye) in evaluations.items():
                if len(extra_predictions[role])!=3:raise RuntimeError('Missing primary ExtraTrees seed')
                primary.setdefault(source,{}).setdefault(str(k),{})[role]={
                    'cells':[d['cell'] for d in ds],'y':ye.tolist(),
                    'prediction':np.mean(extra_predictions[role],axis=0).tolist(),
                    'confidence':np.std(np.concatenate(extra_logs[role]),axis=0).tolist()}
    try:
        for source,roles in cohort['roles'].items():
            train=roles['fit']+roles['select']
            for k in config['budgets']:
                run(source,k,train,{r:roles[r] for r in ['calibration','development_val']},'main')
                print(json.dumps({'source':source,'K':k,'main_units_completed':len(rows),'elapsed_s':round(time.monotonic()-start,2)}),flush=True)
            profile=cohort['profile_cohort'][source]
            run(source,100,profile['fit'],{'profile_select':profile['select']},'matched_K100_context')
    except Exception:
        failures.append({'phase':'feature_loop','error':traceback.format_exc()})
    save_csv('feature_metrics.csv',rows)
    if matched:save_csv('matched_K100_feature_metrics.csv',matched)
    save_json('feature_warnings.json',warnings_out);save_json('feature_failures.json',failures)
    save_json('local_private/feature_predictions.json',predictions)
    save_json('local_private/primary_ExtraTrees.json',primary)
    report={'status':'COMPLETE' if not failures else 'COMPLETE_WITH_FAILURES','round_id':config['round_id'],
            'main_units':len(rows),'matched_control_units':len(matched),'actual_fits':fits,'median_units':medians,
            'elapsed_seconds':time.monotonic()-start,'source_feature_cache_reused':True,
            'old_full_train_models_reused':False,'new_calibration_labels_used_for_model_fit':False,
            'official_test_model_evaluations':0,'task':config['task'],'failures':len(failures),
            'cohort_manifest_sha256':sha(ROOT/'cohort_manifest.json'),'execution_lock_sha256':sha(ROOT/'EXECUTION_LOCK.json')}
    save_json('FEATURES_DONE.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
