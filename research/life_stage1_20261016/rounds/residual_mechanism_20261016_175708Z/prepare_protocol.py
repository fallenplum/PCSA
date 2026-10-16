"""Freeze one bounded mechanism check, before any new fit or dev score."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import json
import torch
from mechanism_core import ROOT,PREVIOUS,ARMS,read,save,sha,net,permutation

def main():
    if (ROOT/'EXECUTION_LOCK.json').exists():raise RuntimeError('Already frozen')
    old=read(PREVIOUS/'protocol.json');done=read(PREVIOUS/'RUN_DONE.json')
    assert done['status']=='COMPLETE' and done['neural_units']==24
    previous_lock=read(PREVIOUS/'EXECUTION_LOCK.json')
    assert sha(PREVIOUS/'protocol.json')==previous_lock['protocol_sha256']
    assert sha(ROOT/'frozen_wave_core.py')==previous_lock['core_sha256']
    params={arm:sum(p.numel() for p in net(arm).parameters()) for arm in ARMS}
    assert max(params.values())/min(params.values())<1.05
    pool_rows=[]
    with (PREVIOUS/'metrics_by_seed.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            if r['role']=='select' and r['model'] in ('Ridge','ExtraTrees','stats_mlp'):pool_rows.append(r)
    assert len(pool_rows)==14
    save('EXISTING_BASELINE_SELECTION.json',pool_rows)
    cfg={'round_id':ROOT.name,'frozen_utc':datetime.now(timezone.utc).isoformat(),
        'parent_commit':'57597d1b1add94220e0c21ca01e6939135ae6e99',
        'previous_round':str(PREVIOUS),'previous_protocol_sha256':sha(PREVIOUS/'protocol.json'),
        'task':'frozen v10 total-cycle-life scalar regression; one residual mechanism discrimination only',
        'K':100,'seeds':old['seeds'],'roles':old['roles'],'optimization':old['optimization'],
        'normalization':'exact previous FIT-only wave and statistics normalizers reused; no refit',
        'base_predictions':'reuse exact full-FIT ET and FIT-only cell-OOF ET; no forest or Ridge refit',
        'target':'same log(y_fit)-log(ET_OOF(F_fit)), same per-source/seed FIT mean/std as previous residual arm',
        'arms':{'A_stats_residual':'S242 -> residual; matched small MLP',
                'B_stats_real_wave':'S242 and true same-cell W -> residual; previous stats_wave network, new target',
                'C_stats_permuted_wave':'same B network and own S242, donor W permuted within source and role'},
        'new_fits':18,'reused_equivalent_neural_fits':0,
        'equivalence_note':'previous stats_mlp/stats_wave used direct loglife target; previous residual used W-only. None equals A/B/C.',
        'parameter_counts':params,'estimated_MACs_per_cell':{'A_stats_residual':8800,'B_stats_real_wave':3536000,'C_stats_permuted_wave':3536000},
        'compute_fairness':'matched updates, checkpoints and parameter count within5%; CNN compute is much higher, report actual seconds',
        'permutation':{'master_seed':20261016,'same_map_all_model_seeds':True,'unit':'whole visible K100 cell W',
                       'role_and_source_isolation':True,'own_S_unchanged':True,'no_labels_used':True,
                       'self_pairs':'reject entire permutation until no fixed point; rejection only examines identities',
                       'interpretation':'one fixed derangement control; not a permutation significance test or deployable predictor'},
        'baseline_selection':{'pool':['Ridge','ExtraTrees','previous_stats_mlp','A_stats_residual'],
                              'rule':'lowest mean selection MAPE over predeclared seeds; deterministic Ridge once; exact ties lexicographic',
                              'stage':'after A6 complete, before any B/C fit; write BASELINE_SELECTION_LOCK.json',
                              'forbidden':'no development/calibration metric or B/C candidate in baseline selection'},
        'promotion':{'comparisons':['B_vs_A','B_vs_C','B_vs_selection_locked_nonwave'],
                     'sources':['HUST','MATR'],'all_six_required':True,'relative_MAPE_gain_min':.05,
                     'positive_seeds_min':2,'MAE_RMSE_must_not_worsen':True,'all_18_units_complete_120_epochs_19_checks':True,
                     'paired_CI_lower_gain_gt_zero':True,'success':'new locked confirmation eligibility ONLY; not paper evidence',
                     'failure':'INCONCLUSIVE_NO_GO and STOP scalar-wave search; no extra seeds, K, permutation, model or threshold changes'},
        'bootstrap':{'resamples':2000,'seed':20261016,'unit':'paired cell; identical resampled cells across seeds',
                     'report':'unadjusted95% plus Bonferroni simultaneous family95% via individual99.1666667% intervals',
                     'family_size':6,'gate_interval':'Bonferroni individual99.1666667%; conservatively counts duplicate baseline comparisons'},
        'runtime':{'total_compute_seconds':900,'per_neural_fit_seconds':75,'cpu_threads':1,'device':'CPU',
                   'priority':'BELOW_NORMAL','GPU':False,'parallel_fits':1,'no_user_process_interference':True},
        'stability':'report previous relative-loss diagnostic; no posthoc stability rescue and no new stability gate',
        'calibration':'out of training/scaling/checkpoint/baseline choices, report only after all fits',
        'development':'already exposed; exploratory only','official_test':'no read, no score',
        'excluded':['new cache extraction','new ET/Ridge fits','label changes','InvConv','TimeDART','N46','scalar-wave expansion']}
    save('protocol.json',cfg)
    # Freeze identity-only permutation before outcome inspection.
    all_maps=[]
    for source in ('HUST','MATR'):
        cells=sorted(n for names in cfg['roles'][source].values() for n in names)
        _,audit=permutation(cells,cfg['roles'][source],source)
        all_maps.extend(audit)
    save('PERMUTATION_AUDIT.json',all_maps)
    paths=['protocol.json','EXECUTION_LOCK.json','DATA_DONE.json','OOF_AUDIT.json','OOF_FOLDS_HUST.json','OOF_FOLDS_MATR.json','NORMALIZATION_AUDIT.json','metrics_by_seed.csv']
    for source in ('HUST','MATR'):
        paths += [f'local_private/physical_{source}_K100.npz',f'local_private/normalizers_{source}.npz',f'local_private/Ridge_{source}.npz']
        for seed in cfg['seeds']:
            paths += [f'local_private/ExtraTrees_{source}_{seed}.npz',f'local_private/prediction_{source}_stats_mlp_{seed}.npz']
            paths += [f'local_private/OOF_{source}_{seed}_{j}.npz' for j in range(3)]
            paths += [f'units/OOF_{source}_{seed}_{j}.json' for j in range(3)]
    inventory=[{'previous_relative_path':p,'bytes':(PREVIOUS/p).stat().st_size,'sha256':sha(PREVIOUS/p)} for p in paths]
    save('REUSED_INPUTS_MANIFEST.json',inventory)
    lock={'frozen_utc':datetime.now(timezone.utc).isoformat(),'before_any_new_fit':True,
          'hashes':{n:sha(ROOT/n) for n in ('protocol.json','PERMUTATION_AUDIT.json','EXISTING_BASELINE_SELECTION.json','REUSED_INPUTS_MANIFEST.json','frozen_wave_core.py','mechanism_core.py','prepare_protocol.py','run_mechanism.py','evaluate_mechanism.py','test_mechanism.py')}}
    save('EXECUTION_LOCK.json',lock)
    print(json.dumps({'frozen':True,'new_fits':18,'parameters':params,'roles':{s:{r:len(v) for r,v in x.items()} for s,x in cfg['roles'].items()}}))

if __name__=='__main__':main()
