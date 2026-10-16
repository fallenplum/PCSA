"""Frozen fixed-budget/random-mixture controls. No fitting, no test access."""
import csv
import json
import math
import time
import numpy as np
from pilot_common import ROOT,load_frozen,read_json,save_csv,save_json,sha

K=np.array([10,20,50,100],dtype=float)


def simplex_grid():
    return [(a,b,c,4-a-b-c) for a in range(5) for b in range(5-a) for c in range(5-a-b)]


def policy_metrics(relative_error,accepted,weights):
    errors=np.asarray(relative_error,dtype=float);accepted=np.asarray(accepted,dtype=float)
    p=np.asarray(weights,dtype=float)
    if p.shape!=(4,) or np.any(p<0) or not np.isclose(p.sum(),1):raise ValueError('Invalid mixture')
    n=len(errors);effective=float((accepted@p).sum())
    events=float(((accepted*(errors>.2))@p).sum())
    return {'n_cells':n,'expected_accepted':effective,'coverage':effective/n,
            'risk20':events/effective if effective else None,
            'mape_all_percent':float(100*(errors@p).mean()),
            'mape_accepted_percent':float(100*((accepted*errors)@p).sum()/effective) if effective else None,
            'mean_observed_cycles':float(K@p)}


def choose_best(rows,kind,gate=None):
    eligible=[r for r in rows if r['kind']==kind and (gate is None or r['gate']==gate)
              and r['coverage']>=.8-1e-12 and r['risk20'] is not None and r['risk20']<=.1+1e-12]
    return min(eligible,key=lambda r:(r['mean_observed_cycles'],r['mape_accepted_percent'],r['policy_id'],r['gate'])) if eligible else None


def main():
    if (ROOT/'CONTROLS_DONE.json').exists():print('REUSE_COMPLETED_CONTROLS');return
    config,cohort,_=load_frozen();start=time.monotonic()
    assert read_json(ROOT/'FEATURES_DONE.json')['status']=='COMPLETE'
    assert read_json(ROOT/'ANALYSIS_PLAN.json')['fixed_before_reading_pilot_metrics']
    primary=read_json(ROOT/'local_private/primary_ExtraTrees.json')
    arrays={};thresholds={}
    for source in ('HUST','MATR'):
        thresholds[source]=[];arrays[source]={}
        for j,k in enumerate(config['budgets']):
            cal=primary[source][str(k)]['calibration']
            thresholds[source].append(float(np.quantile(cal['confidence'],.8)))
        for role in ['calibration','development_val']:
            records=[primary[source][str(k)][role] for k in config['budgets']]
            names=records[0]['cells'];y=np.array(records[0]['y'])
            assert set(names)==set(cohort['roles'][source][role])
            for r in records:assert r['cells']==names and np.array_equal(r['y'],y)
            error=np.stack([np.abs(np.array(r['prediction'])-y)/y for r in records],axis=1)
            scores=np.stack([r['confidence'] for r in records],axis=1)
            arrays[source][role]={'error':error,'gate':scores<=np.array(thresholds[source])}
    arrays['pooled']={role:{key:np.concatenate([arrays[s][role][key] for s in ('HUST','MATR')])
                            for key in ['error','gate']} for role in ['calibration','development_val']}
    rows=[]
    for source,parts in arrays.items():
        out=[]
        for role,data in parts.items():
            for counts in simplex_grid():
                weights=np.array(counts)/4
                kind='fixed' if np.count_nonzero(weights)==1 else 'random'
                for mode in ['all','confidence_gate']:
                    accepted=np.ones_like(data['error'],dtype=bool) if mode=='all' else data['gate']
                    row={'source':source,'role':role,'policy_id':'mix_'+'_'.join(map(str,counts)),
                         'kind':kind,'gate':mode,**{f'p{k}':float(p) for k,p in zip(config['budgets'],weights)},
                         **policy_metrics(data['error'],accepted,weights)}
                    rows.append(row)
                    out.append({k:(round(v,6) if isinstance(v,float) else v) for k,v in row.items()})
        save_csv('controls_'+source+'.csv',out)
    cal=[r for r in rows if r['source']=='pooled' and r['role']=='calibration']
    selected={}
    for label,kind,gate in [('best_fixed','fixed',None),('best_random','random',None),
                            ('best_fixed_full_coverage','fixed','all'),('best_random_full_coverage','random','all')]:
        choice=choose_best(cal,kind,gate)
        selected[label]=None if choice is None else {
            'calibration':choice,
            'development_val':next(r for r in rows if r['source']=='pooled' and r['role']=='development_val'
                and r['policy_id']==choice['policy_id'] and r['gate']==choice['gate']),
            'per_source_development_val':[next(r for r in rows if r['source']==s and r['role']=='development_val'
                and r['policy_id']==choice['policy_id'] and r['gate']==choice['gate']) for s in ('HUST','MATR')]}
    best=[selected['best_fixed'],selected['best_random']]
    feasible=all(x is not None for x in best)
    if feasible:
        for item in best:
            for row in [item['development_val']]+item['per_source_development_val']:
                feasible &= row['coverage']>=.8-1e-12 and row['risk20'] is not None and row['risk20']<=.1+1e-12
    strongest_cost=min(x['calibration']['mean_observed_cycles'] for x in best if x) if any(best) else None
    headroom=strongest_cost is not None and strongest_cost>10/.9
    go=bool(feasible and headroom)
    feature_rows=list(csv.DictReader((ROOT/'feature_metrics.csv').open(encoding='utf-8')))
    summaries=[]
    for source in ('HUST','MATR'):
        for k in config['budgets']:
            for model in config['models']:
                group=[r for r in feature_rows if r['source']==source and int(r['budget'])==k and r['model']==model]
                summaries.append({'source':source,'budget':k,'model':model,'seeds':len(group),
                    'n_train':int(group[0]['n_train']),'n_calibration':int(group[0]['n_calibration']),
                    'n_development_val':int(group[0]['n_development_val']),
                    'cal_mape_mean':float(np.mean([float(r['calibration_mape_percent']) for r in group])),
                    'val_mape_mean':float(np.mean([float(r['development_val_mape_percent']) for r in group])),
                    'val_mape_seed_std':float(np.std([float(r['development_val_mape_percent']) for r in group])),
                    'val_risk20_mean':float(np.mean([float(r['development_val_risk20']) for r in group]))})
    save_csv('development_summary.csv',summaries)
    report={'status':'COMPLETE','primary':'three-seed ExtraTrees ensemble','mixture_grid_count':35,
            'nondegenerate_mixtures':31,'acceptance_modes':2,'policy_evaluations':len(rows),
            'selected_using_calibration_only':selected,'confidence_thresholds':thresholds,
            'small_adaptive_feasibility_go':go,'selected_policies_pass_each_source_development_thresholds':bool(feasible),
            'minimum_selected_calibration_cost':strongest_cost,'arithmetic_10percent_cost_headroom':bool(headroom),
            'risk_certification':'NO_GO regardless of empirical pilot: source calibration sizes10/21 and policy selection reuse',
            'best_case_zero_event_one_sided95_upper_if_all_source_calibration_accepted':{
                s:1-.05**(1/len(g['calibration'])) for s,g in cohort['roles'].items()},
            'official_test_model_evaluations':0,'adaptive_policy_trained':False,
            'elapsed_seconds':time.monotonic()-start,'analysis_plan_sha256':sha(ROOT/'ANALYSIS_PLAN.json')}
    save_json('CONTROLS_DONE.json',report)
    print(json.dumps({'status':'COMPLETE','policies':len(rows),'small_adaptive_feasibility_go':go,
                      'selected':{k:(None if v is None else v['calibration']) for k,v in selected.items()},
                      'elapsed_seconds':report['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
