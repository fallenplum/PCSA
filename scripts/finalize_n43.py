"""Cutoff-specific, matched-pair and genuine-condition conclusions, all outcomes."""
import csv
from n43_common import *


def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    lock=json.loads(LOCK.read_text());complete=json.loads((OUT/'SIMPLE_MODELS_COMPLETE.json').read_text())
    assert complete['status']=='COMPLETE' and complete['lock_sha256']==sha(LOCK)
    for f,h in lock['source_code_sha256'].items():assert sha(ROOT/f)==h
    for f,h in complete['artifacts'].items():assert sha(OUT/f)==h
    rows=readcsv(OUT/'SIMPLE_RESULTS.csv');assert len(rows)==512
    by={(int(r['task_index']),int(r['K']),r['cell'],r['algorithm'],int(r['seed'])):r for r in rows}
    assert len(by)==512
    summary=[];gates=[]
    for k in lock['cutoffs']:
        for algo,seeds in [('Ridge',[2024]),('MLP',lock['seeds'])]:
            values={cell:np.array([[float(by[i,k,cell,algo,s]['mape_percent']) for s in seeds] for i in range(4)]) for cell in LABELS}
            for cell in LABELS:
                arr=values[cell];gain=values['P1']-arr
                matched=[by[i,k,cell,algo,s] for i in range(4) for s in seeds]
                summary.append({'K':k,'algorithm':algo,'cell':cell,'label':LABELS[cell],
                    'mean_mape_percent':float(arr.mean()),'gain_vs_SOH_history_pp':float(gain.mean()),
                    'positive_task_means':int((gain.mean(1)>0).sum()),'positive_seed_macro_means':int((gain.mean(0)>0).sum()),
                    'seed_macro_sd_pp':float(arr.mean(0).std(ddof=1)) if len(seeds)>1 else None,
                    'mean_common_post100_mape_percent':float(np.mean([float(r['common_post100_mape_percent']) for r in matched])),
                    'matched_pair_gap_mae_soh_pp':float(np.mean([float(r['pair_gap_mae_soh_pp']) for r in matched if r['pair_gap_mae_soh_pp']])),
                    'mean_fit_seconds':float(np.mean([float(r['fit_seconds']) for r in matched]))})
            for comp in ['P1','P3','P5','P6']:
                g=values[comp]-values['P4']
                accepted=bool(g.mean()>=.03 and (g.mean(1)>0).sum()>=3 and (g.mean(0)>0).sum()>=(2 if len(seeds)>1 else 1))
                gates.append({'K':k,'algorithm':algo,'comparator':comp,'P4_mean_gain_pp':float(g.mean()),
                    'positive_tasks':int((g.mean(1)>0).sum()),'positive_seed_macros':int((g.mean(0)>0).sum()),'pass':accepted})
    conditions=readcsv(OUT/'CONDITION_SUBSET_RESULTS.csv');condition_summary=[]
    grouped={}
    for r in conditions:
        if r.get('status')=='COMPLETE':grouped.setdefault((int(r['K']),r['domain'],r['condition'],r['algorithm']),[]).append(r)
    for key,rs in grouped.items():
        by_split={}
        for r in rs:by_split.setdefault((r['signature'],int(r['seed'])),{})[r['cell']]=float(r['mape_percent'])
        keys=[v for v in by_split.values() if set(v)=={'Q0','Q1','Q2','Q3'}]
        if not keys:continue
        gains=np.array([v['Q1']-v['Q2'] for v in keys]);specific=np.array([v['Q3']-v['Q2'] for v in keys])
        condition_summary.append({'K':key[0],'domain':key[1],'condition':key[2],'algorithm':key[3],
            'unique_splits':len(keys),'Q0_soh_history':float(np.mean([v['Q0'] for v in keys])),
            'Q1_curve_OT':float(np.mean([v['Q1'] for v in keys])),'Q2_true_condition':float(np.mean([v['Q2'] for v in keys])),
            'Q3_wrong_condition':float(np.mean([v['Q3'] for v in keys])),
            'condition_gain_pp':float(gains.mean()),'true_vs_wrong_gain_pp':float(specific.mean()),
            'positive_splits_vs_Q1':int((gains>0).sum()),'positive_splits_vs_wrong':int((specific>0).sum())})
    decisions=[]
    for k in lock['cutoffs']:
        g=[r for r in gates if r['K']==k]
        decisions.append({'K':k,'spectral_OT_reference_gate_pass':all(r['pass'] for r in g),
            'failed_comparisons':[(r['algorithm'],r['comparator']) for r in g if not r['pass']],
            'claim':'screen evidence only; matched pair and within-domain support required before architecture'})
    cwrite(OUT/'CUTOFF_SUMMARY.csv',summary);cwrite(OUT/'OT_REFERENCE_GATES.csv',gates)
    cwrite(OUT/'CONDITION_SUBSET_SUMMARY.csv',condition_summary)
    jwrite(OUT/'DECISION.json',{'lock_sha256':sha(LOCK),'cutoffs':decisions,
        'full_DITING_trained':False,'CRDF_modified':False,'six_baseline_protocol_results_changed':False})
    jwrite(OUT/'DONE.json',{'status':'COMPLETE','simple_fit_entries':len(rows),'condition_subsets_completed':True,
        'lock_sha256':sha(LOCK),'no_neural_checkpoints_saved':True,
        'artifacts':{f:sha(OUT/f) for f in ['CUTOFF_SUMMARY.csv','OT_REFERENCE_GATES.csv','CONDITION_SUBSET_SUMMARY.csv','DECISION.json']}})
    print(json.dumps({'decisions':decisions,'condition_summary_entries':len(condition_summary),'simple_fit_entries':len(rows)}))


if __name__=='__main__':main()
