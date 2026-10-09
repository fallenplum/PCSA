import csv,itertools,json,statistics
from m7_common import *
from src.models.m7_local_mixing_oof import VARIANTS
def rd(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def audit():
    cfg=read_json(LOCK);splits=cv_splits();cell={};per={};mans={}
    for o,s,v in itertools.product(cfg['cv_folds'],cfg['seeds'],VARIANTS):
        p=run_path(v,o,s);m=read_json(p/'run_manifest.json');mark=read_json(p/'COMPLETE.json')
        assert m['status']==mark['status']=='COMPLETE' and m['outer_test_accessed'] is False
        assert m['source_sha256']==code_hashes() and m['lock_sha256']==sha(LOCK) and m['lineage']==splits[o]['lineage']
        for n,h in mark['artifacts'].items():assert sha(p/n)==h
        assert sha(p/'selected_model.pt')==mark['selected_checkpoint_sha256']
        hist=rd(p/'training_history.csv');best=min(hist,key=lambda x:(float(x['inner_selection_mape_percent']),int(x['epoch'])))
        assert int(best['epoch'])==m['selected_epoch']
        rr=rd(p/'assessment_per_battery.csv'); ids=[r['battery_id'] for r in rr];assert len(ids)==len(set(ids))==splits[o]['lineage']['assessment_count']
        assert ids_hash(ids)==splits[o]['lineage']['assessment_ids_hash']
        ds=sorted(set(r['dataset'] for r in rr));score=statistics.mean(statistics.mean(float(r['mape_percent']) for r in rr if r['dataset']==d) for d in ds)
        assert abs(score-read_json(p/'assessment_metrics.json')['dataset_macro_mape_percent'])<1e-9
        cell[(o,s,v)]=score;per[(o,s,v)]={r['battery_id']:r for r in rr};mans[(o,s,v)]=m
    contrasts={'LOCAL_GATE_ON':('B','A'),'LOCAL_GATE_OFF':('D','C'),'LOCAL_MAIN':('B','A','D','C'),'GATE_MAIN':('C','A','D','B')}
    # Main effects use half coefficients, preserving the M5 definition.
    effects=[];batteries=[];domains=[];gates={}
    for name,vs in contrasts.items():
        co={vs[0]:-1.,vs[1]:1.} if len(vs)==2 else {vs[0]:-.5,vs[1]:.5,vs[2]:-.5,vs[3]:.5}
        if name=='GATE_MAIN':co={vs[0]:-.5,vs[1]:-.5,vs[2]:.5,vs[3]:.5}
        pairs=[];bat={};dom={}
        for o,s in itertools.product(cfg['cv_folds'],cfg['seeds']):
            pairs.append((o,s,sum(w*cell[(o,s,v)] for v,w in co.items())))
            ref=per[(o,s,'A')]
            for bid in ref:
                g=sum(w*float(per[(o,s,v)][bid]['mape_percent']) for v,w in co.items());bat.setdefault(bid,[]).append(g);dom.setdefault(ref[bid]['dataset'],[]).append(g)
        ub={b:statistics.mean(x) for b,x in bat.items()};dg={d:statistics.mean(x) for d,x in dom.items()};folds={o:statistics.mean(g for oo,s,g in pairs if oo==o) for o in cfg['cv_folds']};seeds={s:statistics.mean(g for o,ss,g in pairs if ss==s) for s in cfg['seeds']}
        r={'contrast':name,'coefficients':co,'mean_gain_pp':statistics.mean(g for o,s,g in pairs),'positive_pairs':sum(g>0 for o,s,g in pairs),'positive_outer_fold_means':sum(g>0 for g in folds.values()),'positive_seed_means':sum(g>0 for g in seeds.values()),'outer_fold_gain_pp':{str(k):v for k,v in folds.items()},'seed_gain_pp':{str(k):v for k,v in seeds.items()},'unique_batteries':len(ub),'unique_battery_improved_fraction':statistics.mean(g>0 for g in ub.values()),'unique_battery_median_gain_pp':statistics.median(ub.values()),'source_domain_gain_pp':dg,'maximum_outer_fold_regression_pp':max(0.,-min(folds.values())),'maximum_source_domain_regression_pp':max(0.,-min(dg.values()))}
        t=cfg['gates'];checks={'margin':r['mean_gain_pp']>=t['minimum_mean_gain_pp'],'outer_consistency':r['positive_outer_fold_means']>=t['minimum_positive_outer_fold_means'],'seed_consistency':r['positive_seed_means']>=t['minimum_positive_seed_means'],'paired_consistency':r['positive_pairs']>=t['minimum_positive_pairs'],'battery_coverage':r['unique_battery_improved_fraction']>=t['minimum_unique_battery_improved_fraction'],'outer_risk':r['maximum_outer_fold_regression_pp']<=t['maximum_outer_fold_regression_pp'],'domain_risk':r['maximum_source_domain_regression_pp']<=t['maximum_source_domain_regression_pp']}
        r['checks']=checks;r['status']='PASS' if all(checks.values()) else 'NO_GO';gates[name]=r;effects.append({k:v for k,v in r.items() if not isinstance(v,(dict,list))})
        for b,g in ub.items():batteries.append({'contrast':name,'battery_id':b,'gain_pp':g,'improved':g>0})
        for d,g in dg.items():domains.append({'contrast':name,'source_domain':d,'gain_pp':g})
    write_csv(OUT/'CELL_METRICS.csv',[{'outer':o,'seed':s,'variant':v,'dataset_macro_mape_percent':cell[(o,s,v)]} for o,s,v in itertools.product(cfg['cv_folds'],cfg['seeds'],VARIANTS)])
    write_csv(OUT/'PAIRED_EFFECTS.csv',[{'contrast':n,'outer':o,'seed':s,'gain_pp':sum(w*cell[(o,s,v)] for v,w in ({vs[0]:-1.,vs[1]:1.} if len(vs)==2 else ({vs[0]:-.5,vs[1]:.5,vs[2]:-.5,vs[3]:.5} if n=='LOCAL_MAIN' else {vs[0]:-.5,vs[1]:-.5,vs[2]:.5,vs[3]:.5})).items())} for n,vs in contrasts.items() for o,s in itertools.product(cfg['cv_folds'],cfg['seeds'])])
    write_csv(OUT/'EFFECT_SUMMARY.csv',effects);write_csv(OUT/'PHYSICAL_BATTERY_EFFECTS.csv',batteries);write_csv(OUT/'SOURCE_DOMAIN_EFFECTS.csv',domains);write_json(OUT/'MECHANISM_GATES.json',gates)
    comp={'status':'DONE','formal_fits':len(cell),'formal_fit_budget':cfg['formal_fit_budget'],'unique_oof_batteries':480,'passed_contrasts':[k for k,v in gates.items() if v['status']=='PASS'],'outer_test':'SEALED_NOT_RUN','source_sha256':code_hashes(),'lock_sha256':sha(LOCK)};write_json(OUT/'M7_COMPLETION.json',comp);print(comp);return comp
if __name__=='__main__':audit()
