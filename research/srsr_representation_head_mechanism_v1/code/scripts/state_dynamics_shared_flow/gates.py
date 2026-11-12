"""All expansion decisions use source validation only."""
import numpy as np
from . import common as c


def receipt(arm,fold,seed,stage='P1'):
    if arm=='C0' and seed==42:
        r=c.read(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json')[fold]
        return dict(r,unit=dict(arm=arm,fold=fold,seed=seed),reused=True)
    return c.read(c.PUBLIC/'fits'/f'{stage}_{fold}_{arm}_seed{seed}.json')


def joint_window(arm,fold,seed,window):
    root=c.PRIVATE/'fits'/f'P1_{fold}_{arm}_seed{seed}'
    rows=c.read(root/'source_cells.json')
    near={r['battery_id']:r for r in rows if r['window']=='near'}
    far={r['battery_id']:r for r in rows if r['window']=='far1000'}
    common=set(near)&set(far);table=near if window=='near' else far
    groups={}
    for name in common:
        row=table[name];groups.setdefault(row['domain'],[]).append(row['MAE'])
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None


def decide():
    results={};base={}
    for fold in c.FOLDS:
        base[fold]={key:float(np.mean([receipt('C0',fold,seed)['source_validation']['full'][key]
            for seed in [42,3407]])) for key in ['MAPE','MAE']}
    for backbone in ['M','A']:
        s,u='C-'+backbone+'S','C-'+backbone+'U';contexts=[];seeds=[]
        for fold in c.FOLDS:
            sm={k:float(np.mean([receipt(s,fold,seed)['source_validation']['full'][k] for seed in [42,3407]])) for k in ['MAPE','MAE']}
            um={k:float(np.mean([receipt(u,fold,seed)['source_validation']['full'][k] for seed in [42,3407]])) for k in ['MAPE','MAE']}
            contexts.append(dict(context=fold,shared=sm,untied=um,C0=base[fold],
                relative_MAPE_gain=(um['MAPE']-sm['MAPE'])/um['MAPE'],MAE_gain=um['MAE']-sm['MAE']))
        for seed in [42,3407]:
            seeds.append(dict(seed=seed,**{k:float(np.mean([receipt(u,f,seed)['source_validation']['full'][k]-
                receipt(s,f,seed)['source_validation']['full'][k] for f in c.FOLDS])) for k in ['MAPE','MAE']}))
        sm={k:float(np.mean([r['shared'][k] for r in contexts])) for k in ['MAPE','MAE']}
        um={k:float(np.mean([r['untied'][k] for r in contexts])) for k in ['MAPE','MAE']}
        bm={k:float(np.mean([r[k] for r in base.values()])) for k in ['MAPE','MAE']}
        windows={}
        for window in ['near','far1000']:
            sv=[joint_window(s,f,seed,window) for seed in [42,3407] for f in c.FOLDS]
            uv=[joint_window(u,f,seed,window) for seed in [42,3407] for f in c.FOLDS]
            valid=[(a,b) for a,b in zip(sv,uv) if a is not None and b is not None]
            windows[window]=dict(shared=float(np.mean([a for a,b in valid])) if valid else None,
                untied=float(np.mean([b for a,b in valid])) if valid else None,contexts_with_support=len(valid))
        criteria=dict(relative_MAPE=(um['MAPE']-sm['MAPE'])/um['MAPE']>=.02,
            native_MAE=um['MAE']-sm['MAE']>=.0005,
            both_seed_directions=all(r['MAPE']>0 and r['MAE']>0 for r in seeds),
            positive_contexts=sum(r['relative_MAPE_gain']>0 for r in contexts)>=3,
            no_context_worse_than5pct=all(r['relative_MAPE_gain']>=-.05 for r in contexts),
            joint_windows=all(v['shared'] is not None and v['shared']<=1.05*v['untied'] for v in windows.values()),
            competitive_with_C0=sm['MAPE']<=bm['MAPE'] and sm['MAE']<=bm['MAE'],
            P0_acceptance=c.read(c.PUBLIC/'P0_ACCEPTANCE.json')['status']=='PASS')
        param=c.read(c.REPORT/'EXPERIMENT_LOCK.json')['initializations'][s+'/42']['active_parameters']
        results[backbone]=dict(PASS=all(criteria.values()),criteria=criteria,contexts=contexts,seeds=seeds,
            shared_macro=sm,untied_macro=um,C0_macro=bm,joint_windows=windows,active_parameters=param,
            relative_MAPE_gain=(um['MAPE']-sm['MAPE'])/um['MAPE'],native_MAE_gain=um['MAE']-sm['MAE'])
    passed=[b for b in ['M','A'] if results[b]['PASS']]
    selected=None
    if len(passed)==1:selected=passed[0]
    elif len(passed)==2:
        m,a=results['M'],results['A']
        if abs(m['shared_macro']['MAE']-a['shared_macro']['MAE'])>1e-5:
            selected=min(passed,key=lambda b:results[b]['shared_macro']['MAE'])
        elif m['shared_macro']['MAPE']!=a['shared_macro']['MAPE']:
            selected=min(passed,key=lambda b:results[b]['shared_macro']['MAPE'])
        elif m['active_parameters']!=a['active_parameters']:
            selected=min(passed,key=lambda b:results[b]['active_parameters'])
        else:selected='M'
    value=dict(status='TRIGGERED' if selected else 'NOT_TRIGGERED',basis='SOURCE_VAL_ONLY',
        comparisons=results,selected_backbone=selected,selected_shared='C-'+selected+'S' if selected else None,
        selected_untied='C-'+selected+'U' if selected else None,new_target_results_read=False,
        gate_is_resource_rule_not_statistical_significance=True)
    c.write(c.PUBLIC/'P1_SOURCE_DECISION.json',value)
    return value
