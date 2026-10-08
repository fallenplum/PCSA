"""Post-run descriptive supplements. Does not modify the frozen gates."""
from collections import defaultdict
import statistics
import numpy as np
from verify_m1_delivery import ROOT,OUT,AUDIT,read,rows,write,audit
import csv

def csv_write(path,data):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
def avg(v): return float(np.mean(v))

def main():
    proof=audit(False); config=read(ROOT/'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json')
    metrics=[]; domains=[]; resources=[]; diagnostics=[]; permutations=[]
    keys=('mape_percent','mae','rmse','signed_bias','relative_bias_percent','tau50_mape_percent','tau100_mape_percent',
        'tau200_mape_percent','h50_mape_percent','h100_mape_percent','h200_mape_percent','h400_mape_percent','long_mape_percent')
    for stage in ('P0','P1'):
        for variant in config[stage+'_variants']:
            for fold in config['folds']:
                combined=defaultdict(list)
                for seed in config['seeds']:
                    run=OUT/stage/variant/fold/f'seed{seed}'; bs=rows(run/'validation_per_battery.csv')
                    for b in bs: combined[(b['battery_id'],b['dataset'])].append(b)
                    m=read(run/'run_manifest.json'); hist=rows(run/'training_history.csv'); profile=read(run/'runtime_profile.json')
                    steady=hist[1:] if len(hist)>1 else hist
                    r=dict(stage=stage,variant=variant,fold=fold,seed=seed,epochs=m['epochs_ran'],selected_epoch=m['selected_epoch'],
                        active_parameters=m['active_trainable_parameters'],fit_wall_s=m['train_wall_s'],
                        steady_epoch_median_s=float(np.median([float(h['train_epoch_seconds']) for h in steady])),
                        loader_median_s=float(np.median([float(h['dataloader_seconds']) for h in steady])),
                        forward_backward_median_s=float(np.median([float(h['forward_backward_seconds']) for h in steady])),
                        peak_allocated_GiB=m['peak_allocated_bytes']/1024**3,peak_reserved_GiB=m['peak_reserved_bytes']/1024**3)
                    for batch in (1,16,32):
                        p=next(p for p in profile if p['batch']==batch); r[f'B{batch}_median_ms']=p['median_ms']; r[f'B{batch}_iqr_ms']=p['iqr_ms']
                    r['B32_batteries_per_s']=32000/r['B32_median_ms']; resources.append(r)
                    if stage=='P1':
                        baseline=read(run/'validation_metrics.json')['dataset_macro_mape_percent']
                        for d in read(run/'feature_diagnostics.json'):
                            diagnostics.append(dict(variant=variant,fold=fold,seed=seed,perturbation=d['perturbation'],
                                baseline_mape_percent=baseline,perturbed_mape_percent=d['dataset_macro_mape_percent'],
                                error_increase_pp=d['dataset_macro_mape_percent']-baseline))
                        # Reconstruct the exact ordered batch/domain group sizes
                        # from CSV IDs; no raw labels/features needed.
                        moved=single=0
                        for start in range(0,len(bs),32):
                            groups=defaultdict(list)
                            for b in bs[start:start+32]: groups[b['dataset']].append(b['battery_id'])
                            moved+=sum(len(v) for v in groups.values() if len(v)>1)
                            single+=sum(len(v) for v in groups.values() if len(v)==1)
                        permutations.append(dict(variant=variant,fold=fold,seed=seed,total=len(bs),
                            descriptors_rolled=moved,singleton_unchanged=single,policy='within-domain roll(1), ordered batch32'))
                for key in keys:
                    dd=defaultdict(list); unique=set()
                    for (bid,domain),bs in combined.items():
                        vals=[float(b[key]) for b in bs if b[key]!='']
                        assert len(vals) in (0,3)
                        if vals: dd[domain].append(avg(vals)); unique.add(bid)
                    for d,vv in dd.items(): domains.append(dict(stage=stage,variant=variant,fold=fold,domain=d,metric=key,
                        battery_first_seed_mean=avg(vv),battery_support=len(vv)))
                    metrics.append(dict(stage=stage,variant=variant,fold=fold,metric=key,
                        domain_macro_battery_first_seed_mean=avg([avg(vv) for vv in dd.values()]) if dd else None,
                        battery_support=len(unique),domain_support=len(dd)))
    summary=[]
    for stage in ('P0','P1'):
        for variant in config[stage+'_variants']:
            for key in keys:
                rr=[r for r in metrics if (r['stage'],r['variant'],r['metric'])==(stage,variant,key) and r['domain_macro_battery_first_seed_mean'] is not None]
                summary.append(dict(stage=stage,variant=variant,metric=key,four_fold_battery_first_seed_mean=avg([r['domain_macro_battery_first_seed_mean'] for r in rr]),
                    fold_support=len(rr),fold_battery_appearances=sum(r['battery_support'] for r in rr)))
    diag_summary=[]
    for v in config['P1_variants']:
        for perturb in config['P1_diagnostics']:
            rr=[r for r in diagnostics if r['variant']==v and r['perturbation']==perturb]
            diag_summary.append(dict(variant=v,perturbation=perturb,mean_error_increase_pp=avg([r['error_increase_pp'] for r in rr]),
                positive_pairs=sum(r['error_increase_pp']>0 for r in rr),pairs=len(rr),
                interpretation='inference sensitivity; no feature retraining or strict necessity proof'))
    for name,data in (('M1_METRIC_SUPPLEMENT.csv',summary),('M1_FOLD_METRIC_SUPPLEMENT.csv',metrics),
        ('M1_DOMAIN_METRIC_SUPPLEMENT.csv',domains),('M1_RESOURCE_DECOMPOSITION.csv',resources),
        ('M1_FEATURE_PERTURBATION_CELLS.csv',diagnostics),('M1_FEATURE_PERTURBATION_SUMMARY.csv',diag_summary),
        ('M1_DOMAIN_PERMUTATION_SUPPORT.csv',permutations)): csv_write(OUT/name,data)
    write(AUDIT/'M1_SUPPLEMENT_POLICY.json',{'status':'PASS','post_run_only':True,'gate_thresholds_changed':False,
        'battery_first_then_domain_then_fold':True,'unique_validation_batteries':proof['unique_validation_batteries'],
        'fold_battery_appearances':proof['fold_battery_appearances'],'no_independent_fold_significance':True,
        'ZERO_adapter_input_weights_functionally_inactive':48,
        'P1_capacity_meaning':'4416 instantiated/requires_grad parameters in each adapter; ZERO features make its 48 first-layer input weights inactive',
        'runtime_limit':'one GPU serial profiles, not randomized/crossover; clock/thermal/cache variation not controlled',
        'long_horizon':'available-label conditional subset; counts retained','outer_test':'SEALED_NOT_RUN'})
    print('M1 descriptive supplements generated; frozen gates unchanged')
if __name__=='__main__': main()
