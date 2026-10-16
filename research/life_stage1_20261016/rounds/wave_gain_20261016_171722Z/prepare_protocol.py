"""Freeze the bounded K100 information-gain diagnostic, before data/model fitting."""
from datetime import datetime,timezone
from pathlib import Path
import json
import torch
from wave_core import ROOT,ARMS,SmallModel,sha,read,save

STAGE=Path('C:/Users/23301/Documents/Codex/2026-10-16/task/pcsa-life-stage1/research/life_stage1_20261016')
PREVIOUS=ROOT.parent/'life_pilot_20261016_163924Z'


def main():
    if (ROOT/'EXECUTION_LOCK.json').exists():raise RuntimeError('Protocol already frozen; do not overwrite')
    old=read(PREVIOUS/'cohort_manifest.json')
    assert sha(STAGE/'local_private/development_features.json')=='02c4c5c35a8a6a1162c7454659f0fe5061482138e1d47519d93600b3b68bf128'
    params={arm:sum(p.numel() for p in SmallModel(arm).parameters()) for arm in ARMS}
    assert max(params.values())/min(params.values())<1.1
    protocol={'round_id':ROOT.name,'created_utc':datetime.now(timezone.utc).isoformat(),
        'remote_parent_commit':'c68da35b947e6ff870fd3efc044aa492e3084367',
        'task':'frozen v10 scalar total cycle life; waveform conditional information beyond observed capacity/engineered features',
        'stage1_root':str(STAGE),'previous_round':str(PREVIOUS),'K':100,
        'K20_sensitivity':'DEFERRED BEFORE RESULTS to keep total fits<=50; do not select K from development outcomes',
        'seeds':[42,2024,3407],'roles':old['roles'],
        'training_rule':'Fit cells only (28/61) for every model; selection9/20 chooses neural checkpoints only; no final refit in this screening round',
        'feature_cache_sha256':old['feature_cache_sha256'],'cell_manifest_sha256':old['cell_manifest_sha256'],
        'label_manifest_sha256':old['label_manifest_sha256'],
        'feature_view':'existing62-dimensional F; Ridge alpha10, ExtraTrees100 trees leaf2, frozen hyperparameters',
        'wave_view':{'channels':['voltage_V','current_A','charge_or_discharge_capacity_Ah'],
                     'points':'150 charge +150 discharge, phase-relative retained-record coordinate, not SOC or elapsed time',
                     'phase_rule':'sign current>=0.01*nominal for charge, <=-0.01*nominal for discharge; finite V/I/Q jointly retained',
                     'cycle_coordinate':'first100 retained-list positions; cycle_number logged, not used to choose budget',
                     'normalization':'FIT-only global channel mean/std; no per-cell/per-cycle amplitude centering',
                     'stats':'F62 plus180 phase/cycle summary statistics; no label is input'},
        'arms':list(ARMS),'parameter_counts':params,
        'fit_count':{'ET_full':6,'Ridge':2,'ET_3fold_OOF':18,'neural':24,'total':50},
        'reuse':'F cache reused; prior full-refit scores contextual only. New fit-only ET/Ridge needed to avoid selection contamination. Old normalized voltage cache cannot recover physical amplitude.',
        'residual_rule':'log(y)-log(ET_out_of_fold(F)) on FIT cells only; ET full-fit predictions used on selection/calibration/development',
        'optimization':{'epochs':120,'batch_size':8,'lr':.001,'weight_decay':.0001,
                        'selection_epochs':list(range(30,121,5)),'selection_metric':'MAPE on selection cells',
                        'loss':'MSE of fit-only standardized log target, or OOF log residual',
                        'same_training_order_across_arms':True},
        'budgets_seconds':{'data':300,'baselines':120,'per_neural_fit':75,'neural_total':1800,'total':2700},
        'compute_limits':'CPU2 threads; no user process interruption; parameters matched, actual MACs/wall time are not equal for tabular MLP and CNN, report separately',
        'primary':'stats_wave versus frozen ET and parameter-matched stats_mlp',
        'promotion':{'relative_MAPE_gain_min':.05,'each_source':True,'positive_seeds_per_source_min':2,
                      'paired_cell_bootstrap_lower_gain_gt_zero':True,'MAE_RMSE_must_not_worsen':True,
                      'all_primary_units_complete_120_epochs':True,
                      'stats_mlp_and_stats_wave_stability':'at least2/3 seeds per source have last20 vs previous20 mean train-loss change<=10%; otherwise inconclusive',
                      'residual_is_secondary':'report all seeds, never choose primary from development best result'},
        'bootstrap':{'resamples':2000,'seed':20261016,'unit':'paired cell, same resampled cells across seeds; no cycle/window or seed pseudo-replication'},
        'calibration':'kept out of training, scaling, checkpoint or model choice; report only after all units finish',
        'development':'already exposed exploratory reporting, not confirmation',
        'official_test':'no read, no score','TS_InvConv':'NOT RUN','N46_PRFA':'NOT RUN; different future-SOH-trajectory proposal',
        'weights':'local_private only; never uploaded','GPU_observation':'RTX4060Laptop8188MiB, used1507MiB/util2%; selected CPU2 threads'}
    save('protocol.json',protocol)
    save('EXECUTION_LOCK.json',{'protocol_sha256':sha(ROOT/'protocol.json'),
        'previous_cohort_sha256':sha(PREVIOUS/'cohort_manifest.json'),
        'core_sha256':sha(ROOT/'wave_core.py'),'frozen_before_any_fit':True})
    print(json.dumps({'round':ROOT.name,'params':params,'fits':50,'K':100,
                      'role_counts':{s:{k:len(v) for k,v in g.items()} for s,g in old['roles'].items()}}))


if __name__=='__main__':main()
