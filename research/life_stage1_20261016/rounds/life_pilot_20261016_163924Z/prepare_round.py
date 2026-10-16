"""Freeze this pilot before fitting; reuse existing features, never touch raw data."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STAGE1=Path('C:/Users/23301/Documents/Codex/2026-10-16/task/pcsa-life-stage1/research/life_stage1_20261016')
ROUND='life_pilot_20261016_163924Z'
EXPECTED_FEATURES='02c4c5c35a8a6a1162c7454659f0fe5061482138e1d47519d93600b3b68bf128'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(name,value):
    path=ROOT/name
    data=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    with path.open('xb') as stream:stream.write(data)


def main():
    feature_path=STAGE1/'local_private/development_features.json'
    assert sha(feature_path)==EXPECTED_FEATURES
    features=json.loads(feature_path.read_text(encoding='utf-8'))
    splits=json.loads((STAGE1/'artifacts/development_split.json').read_text(encoding='utf-8'))
    manifest=json.loads((STAGE1/'artifacts/cell_manifest.json').read_text(encoding='utf-8'))
    fingerprints={Path(x['path']).name:x['prefix10_sha256'] for x in manifest}
    roles={};profile={};reuse={};eligibility={}
    for source in ('HUST','MATR'):
        groups=splits['roles'][source]
        train=sorted(groups['train'],key=lambda cell:hashlib.sha256(f'42|{source}|{cell}'.encode()).hexdigest())
        nfit=int(.6*len(train));nselect=int(.2*len(train))
        roles[source]={'fit':train[:nfit],'select':train[nfit:nfit+nselect],
                       'calibration':train[nfit+nselect:],'development_val':sorted(groups['val'])}
        partitions=list(roles[source].values())
        for i,a in enumerate(partitions):
            for b in partitions[i+1:]:
                assert not set(a)&set(b)
                assert not {fingerprints[c] for c in a}&{fingerprints[c] for c in b}
        allnames=set(train)|set(groups['val'])
        for k in (10,20,50,100):
            selected=[x for x in features if x['source']==source and x['budget']==k]
            assert len(selected)==len(allnames) and {x['cell'] for x in selected}==allnames
            assert all(x['part'] in ('train','val') and x['y']>100 for x in selected)
        profile[source]={'fit':roles[source]['fit'][:24],'select':roles[source]['select'][:8]}
        refit=roles[source]['fit']+roles[source]['select']
        reuse[source]={'old_train_n':len(train),'new_refit_n':len(refit),
                       'new_calibration_n':len(roles[source]['calibration']),
                       'old_models_reusable_for_new_calibration':False,
                       'reason':'Old official-train models include the newly held-out calibration cells; no saved compatible weights',
                       'feature_cache_reused':True,'historical_scores_reused_as_reference_only':True}
        eligibility[source]={'official_train':len(train),'development_val':len(groups['val']),
                             'life_le_100':0,'same_cells_all_K':True}
    cohort={'round_id':ROUND,'roles':roles,'profile_cohort':profile,'eligibility':eligibility,
            'partition_rule':"SHA256('42|source|cell_filename') sorted, floor60%/floor20%/remaining within official train",
            'model_refit_roles':['fit','select'],'calibration_never_used_for_model_fitting':True,
            'official_test_included':False,'feature_cache_sha256':EXPECTED_FEATURES,
            'cell_manifest_sha256':sha(STAGE1/'artifacts/cell_manifest.json'),
            'label_manifest_sha256':sha(STAGE1/'artifacts/label_manifest.json')}
    config={'round_id':ROUND,'created_utc':datetime.now(timezone.utc).isoformat(),
            'task':'total cycle-life scalar regression, frozen official v10 labels',
            'source_local_commit':'409c4a70b050e5785e0d5fa001e61b4fa1278e1b',
            'remote_parent_commit':'2f88c5ed13c077a8d99b3543e6880bba20c7dd1e',
            'stage1_root':str(STAGE1),'budgets':[10,20,50,100],'seeds':[42,2024,3407],
            'models':{'TrainMedian':{},'Ridge':{'alpha':10},
                      'ExtraTrees':{'n_estimators':100,'min_samples_leaf':2,'max_features':1.,'n_jobs':2},
                      'MLP':{'hidden_layer_sizes':[64,32],'alpha':.01,'learning_rate_init':.001,
                             'max_iter':1000,'early_stopping':False,'target':'train-only standardized log lifetime'}},
            'primary_model':'ExtraTrees','primary_prediction':'arithmetic mean of three seed predictions',
            'primary_fixed_before_fitting':'Strong existing feature baseline; no new calibration or val selection of model',
            'units':{'main_feature_fits':56,'main_median_predictions':8,
                     'matched_profile_feature_fits':6,'matched_profile_medians':2,'K100_neural_fits':4},
            'matched_control_reason':'24-fit/8-select neural cohort differs from main 37/81 refit cohort; fit six cheap feature controls on the identical profile cells at K100',
            'neural':{'budget':100,'fit_cells_per_source':24,'select_cells_per_source':8,
                      'seed':42,'epochs_max':5,'cost_measurement_epoch':1,'batch_max':8,
                      'models':['H0_encoder_total_life_adapter','Official_CPTransformer'],
                      'continuation_reason':'Record first-epoch cost, then continue the same run up to five epochs within cap; avoids treating random/one-epoch weights as a competitive baseline',
                      'not_convergence_or_published_score_reproduction':True,'lr':.0003,'weight_decay':.0001},
            'controls':{'relative_error_event':.2,'risk_target':.1,'coverage_floor':.8,
                        'fixed_K':[10,20,50,100],'random_mixture_grid_step':.25,
                        'random_mixture_draw':'K selected before observing cell features or labels; exact expected metrics over 35 simplex weights',
                        'acceptance_modes':['all','confidence_gate'],
                        'confidence_score':'std of log-life predictions across the 300 ExtraTrees members',
                        'confidence_gate':'per-source per-K 80th percentile of unlabeled calibration scores; ties accepted',
                        'policy_selection':'Among predeclared fixed or nondegenerate random candidates meeting pooled calibration risk/coverage, choose least expected cost; ties by accepted MAPE then stable id',
                        'abstention_cost':'Every cell pays its selected K, including rejected predictions',
                        'no_risk_certification':True},
            'limits_seconds':{'feature_phase':300,'neural_phase':480,'per_neural_model':120,
                              'per_source_curve_preparation':120,'total_compute':900},
            'device':'CPU','threads':2,'official_test_model_evaluations':0,
            'validation_role':'previously exposed development validation, not an untouched confirmation set',
            'adaptive_policy_training':False,'code_hashes':{name:sha(STAGE1/name) for name in ['baselines.py','prefix.py','neural_smoke.py']},
            'H0_frozen_source_sha256':'532155990787149100f666a6afd47b78e4b14b3bf65e6e8037ba3e1502c0505d'}
    write_new('round_config.json',config);write_new('cohort_manifest.json',cohort);write_new('reuse_audit.json',reuse)
    lock={'round_config_sha256':sha(ROOT/'round_config.json'),'cohort_manifest_sha256':sha(ROOT/'cohort_manifest.json'),
          'reuse_audit_sha256':sha(ROOT/'reuse_audit.json'),'frozen_before_fitting':True}
    write_new('EXECUTION_LOCK.json',lock)
    print(json.dumps({'round_id':ROUND,'roles':{s:{k:len(v) for k,v in g.items()} for s,g in roles.items()},'lock':lock}))


if __name__=='__main__':main()
