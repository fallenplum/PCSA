"""Frozen M2 paired gates and battery/domain/horizon audits, source-only."""
import statistics
from collections import defaultdict
from m2_common import *

def mean(xs): return statistics.fmean(xs)
def battery_gains(paired_rows):
    """One vote per physical battery after equal averaging its appearances."""
    values=defaultdict(list);domains={}
    for candidates,baselines in paired_rows:
        a={r['battery_id']:r for r in candidates};b={r['battery_id']:r for r in baselines}
        assert a.keys()==b.keys()
        for bid in a:
            assert a[bid]['dataset']==b[bid]['dataset']
            domain=a[bid]['dataset'];assert bid not in domains or domains[bid]==domain
            domains[bid]=domain;values[bid].append(float(b[bid]['mape_percent'])-float(a[bid]['mape_percent']))
    return [{'battery_id':bid,'dataset':domains[bid],'gain_pp':mean(v),'appearances':len(v)} for bid,v in sorted(values.items())]

def integrity(seeds):
    for seed in seeds:
        for fold in FOLDS:
            records=[verify(cell_path(v,fold,seed))[0] for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')]
            orders=[read_json(cell_path(v,fold,seed)/'training_order_hashes.json') for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')]
            common=min(map(len,orders));first=records[0]
            for m,o in zip(records,orders):
                assert m['shared_initial_sha256']==first['shared_initial_sha256']
                assert m['initial_backbone_sha256']==first['initial_backbone_sha256']
                assert m['optimizer_protocol']==first['optimizer_protocol'] and m['lineage']==first['lineage']
                assert o[:common]==orders[0][:common],'paired batch order drift'
            assert records[1]['correction_initial_sha256']==records[2]['correction_initial_sha256']==records[3]['correction_initial_sha256']
    return {'status':'PASS','paired_groups':len(seeds)*len(FOLDS),'matching_common_epoch_batch_order':True,'same_correction_initialization':True,
        'baseline_replay':'source-only FP32 all recorded battery metrics within locked 1e-5 absolute tolerance; historical artifacts retained unchanged','outer_test':'SEALED_NOT_RUN'}

def comparison(stage,candidate,baseline,seeds,margin,rules):
    pairs=[];paired_rows=[]
    for seed in seeds:
        for fold in FOLDS:
            a=verify(cell_path(candidate,fold,seed))[1];b=verify(cell_path(baseline,fold,seed))[1]
            pairs.append({'candidate':candidate,'baseline':baseline,'fold':fold,'seed':seed,
                'gain_pp':b['dataset_macro_mape_percent']-a['dataset_macro_mape_percent']})
            paired_rows.append((csv_rows(cell_path(candidate,fold,seed)/'validation_per_battery.csv'),csv_rows(cell_path(baseline,fold,seed)/'validation_per_battery.csv')))
    fg={f:mean(p['gain_pp'] for p in pairs if p['fold']==f) for f in FOLDS}
    sg={str(s):mean(p['gain_pp'] for p in pairs if p['seed']==s) for s in seeds}
    batteries=battery_gains(paired_rows);g=[r['gain_pp'] for r in batteries];tol=rules['tie_tolerance_pp']
    fraction=sum(v>tol for v in g)/len(g);median=statistics.median(g);macro=mean(fg.values())
    checks={'mean_margin':macro>=margin,'positive_folds':sum(v>tol for v in fg.values())>=rules['minimum_positive_fold_means'],
        'worst_fold':max(0,-min(fg.values()))<=rules['maximum_fold_mean_regression_pp'],
        'unique_battery_improvement_ratio':fraction>=rules['minimum_unique_battery_improvement_ratio'],
        'unique_battery_median_positive':median>rules['minimum_unique_battery_median_gain_exclusive_pp']}
    if stage=='M21':
        checks.update(positive_pairs=sum(p['gain_pp']>tol for p in pairs)>=rules['minimum_positive_pairs'],
            positive_seeds=sum(v>tol for v in sg.values())>=rules['minimum_positive_seed_means'])
    positives=sorted((v for v in g if v>tol),reverse=True)
    summary={'unique_batteries':len(g),'improved':sum(v>tol for v in g),'regressed':sum(v<-tol for v in g),'tied':sum(abs(v)<=tol for v in g),
        'improvement_ratio':fraction,'median_gain_pp':median,'mean_battery_gain_pp':mean(g),'minimum_gain_pp':min(g),'maximum_gain_pp':max(g),
        'top5_share_of_sum_positive_gains':sum(positives[:5])/sum(positives) if positives else None,
        'unit':'unique physical battery averaged across available folds and seeds; equal one vote; no independence assumption'}
    write_csv(OUT/f'{stage}_{candidate}_vs_{baseline}_UNIQUE_BATTERY_GAINS.csv',batteries)
    return {'candidate':candidate,'baseline':baseline,'required_mean_gain_pp':margin,'mean_gain_pp':macro,
        'positive_pairs':sum(p['gain_pp']>tol for p in pairs),'pair_count':len(pairs),'fold_gains_pp':fg,'seed_gains_pp':sg,
        'worst_fold_regression_pp':max(0,-min(fg.values())),'unique_battery':summary,'checks':checks,'pass':all(checks.values()),'pairs':pairs}

def supplements(stage,seeds):
    summaries=[];domains=[];horizons=[];context=[]
    for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT'):
        for seed in seeds:
            for fold in FOLDS:
                m,metrics=verify(cell_path(v,fold,seed))
                summaries.append({'variant':v,'fold':fold,'seed':seed,'status':m['status'],'mape_percent':metrics['dataset_macro_mape_percent'],
                    'source_risk_std_percent':metrics['source_domain_risk_std_percent'],'source_risk_max_percent':metrics['source_domain_risk_max_percent'],
                    'selected_epoch':m['selected_epoch'],'epochs_ran':m['epochs_ran'],'active_parameters':m['active_trainable_parameters']})
                for d,value in metrics['per_domain_mape_percent'].items(): domains.append({'variant':v,'fold':fold,'seed':seed,'dataset':d,'mape_percent':value})
                for h in ('h50','h100','h200','h400','long'):
                    horizons.append({'variant':v,'fold':fold,'seed':seed,'horizon':h,'mape_percent':metrics[h+'_mape_percent'],
                        'battery_support':metrics[h+'_mape_percent_battery_support'],'scope':'conditional available future support'})
    for seed in seeds:
        for fold in FOLDS:
            scores={v:next(r['mape_percent'] for r in summaries if r['variant']==v and r['fold']==fold and r['seed']==seed) for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')}
            context.append({'fold':fold,'seed':seed,'B3_vs_B2_gain_pp':scores['B2']-scores['B3'],
                'trend_gain_full_vs_direct_pp':scores['R2_DIRECT_CONTEXT']-scores['B3'],
                'trend_gain_reset_vs_direct_pp':scores['B0']-scores['B2'],
                'descriptive_difference_in_differences_pp':(scores['R2_DIRECT_CONTEXT']-scores['B3'])-(scores['B0']-scores['B2'])})
    for name,rs in (('SUMMARY',summaries),('SOURCE_DOMAIN_RISK',domains),('HORIZON_ERRORS',horizons),('SSM_TREND_CONTEXT',context)): write_csv(OUT/f'{stage}_{name}.csv',rs)
    return summaries

def complete(seeds): return all((cell_path(v,f,s)/'COMPLETE.json').exists() for s in seeds for f in FOLDS for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT'))
def aggregate():
    config=read_json(LOCK);result={'status':'PARTIAL','M20_gate':{'status':'PARTIAL'},'M21_gate':{'status':'NOT_AUTHORIZED'},'M21_authorized':False}
    for stage,seeds in (('M20',[2024]),('M21',[2024,42,3407])):
        if stage=='M21' and not result['M21_authorized']:
            assert not list((OUT/'M21').glob('**/run_manifest.json')),'unauthorized confirmation fits'
            result['M21_gate']={'status':'NOT_RUN_UPSTREAM_GATE_FAILED' if result['M20_gate']['status']=='NO_GO' else 'NOT_AUTHORIZED'}
            break
        if not complete(seeds): break
        proof=integrity(seeds);rules=config[stage+'_gate']
        comparisons=[comparison(stage,a,b,seeds,margin,rules) for a,b,margin in rules['comparisons']]
        gate={'status':'PASS' if all(c['pass'] for c in comparisons) else 'NO_GO','comparisons':comparisons,'integrity':proof,
            'meaning':'frozen development research allocation; not a significance test or independent generalization evidence'}
        write_json(OUT/f'{stage}_GATE.json',gate);result[stage+'_gate']=gate;summaries=supplements(stage,seeds)
        if stage=='M20': result['M21_authorized']=gate['status']=='PASS'
        if stage=='M21' or not result['M21_authorized']:
            result['status']='M2_COMPLETE_CONFIRMATION_'+gate['status'] if stage=='M21' else 'M2_COMPLETE_M20_NO_GO_M21_NOT_RUN'
            fits=36 if stage=='M21' else 12
            paths=[cell_path(v,f,s) for s in seeds for f in FOLDS for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')]
            write_json(OUT/'M2_COMPLETION.json',{'status':'COMPLETE','new_formal_fits':fits,'reused_baseline_cells':len(seeds)*8,
                'M20':result['M20_gate']['status'],'M21':gate['status'] if stage=='M21' else 'NOT_RUN_UPSTREAM_GATE_FAILED',
                'lock_sha256':sha(LOCK),'source_sha256':code_hashes(),'outer_test':'SEALED_NOT_RUN',
                'complete_marker_sha256':{p.relative_to(ROOT).as_posix():sha(p/'COMPLETE.json') for p in paths}})
    if result['M21_authorized'] and result['status']=='PARTIAL': result['status']='M21_AUTHORIZED_PENDING_EXECUTION'
    write_json(OUT/'M21_GATE.json',result['M21_gate']);write_json(OUT/'M2_DECISION.json',result)
    print({'status':result['status'],'M20':result['M20_gate']['status'],'M21':result['M21_gate']['status']},flush=True)
    return result

if __name__=='__main__': aggregate()
