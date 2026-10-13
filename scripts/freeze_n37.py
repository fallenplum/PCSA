"""Freeze before label inspection or any probe fitting."""
from n37_common import *
from n37_physical_alignment import VOLTAGE_GRID

if __name__=='__main__':
    assert not LOCK.exists(),'Refuse to overwrite protocol'
    tasks,c=contracts();rows=source_rows()
    converters={d:Path(r'D:/develop/patchtst/BatteryLife/process_scripts')/('preprocess_'+('Stanford' if d=='Stanford_2' else d)+'.py') for d in {r['canonical_dataset_id'] for r in rows}}
    lock={'protocol':'N37_READ_ONLY_PHYSICAL_ALIGNMENT_CONDITIONAL_FULL_TRAJECTORY_PROBE_V1',
        'parent_commit':'d2374de150deecc5230daa8c35f185080827ae47','parent_lock_sha256':sha(PARENT/'configs/N36_LOCK.json'),
        'task':'fixed K100, real full future SOH, unchanged SADT files and existing prediction-head/interpolation contract',
        'tasks':tasks,'source_train_ids':{k:v['ids']['train'] for k,v in c.items()},'source_split_sha256':{k:hashlib.sha256(json.dumps(v['ids'],sort_keys=True).encode()).hexdigest() for k,v in c.items()},
        'raw_source_union_count':len(rows),'raw_selection_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        'feature_contract':{'phase':'longest contiguous negative-current discharge; no charge/rest mixing','axis':'fixed physical voltage in V','voltage_grid_V':VOLTAGE_GRID.tolist(),'early_slots':[6,7,8,9,10],'late_slots':[96,97,98,99,100],
            'min_phase_samples':20,'max_current_cv':.1,'max_Ah_integral_relative_error':.2,'max_voltage_up_fraction':.05,'max_capacity_reverse_fraction':.01,
            'min_valid_cycles_per_window':3,'min_common_voltage_points':5,'max_relative_current_change':.1,'absolute_current_tolerance_C':.02,
            'capacity_scale':'observed discharge Ah increment / nameplate nominal Ah; not measured SOC','no_extrapolation':True,'no_old_cache_for_new_features':True},
        'cells':{'Q0':'SOH100 only','Q1':'full SOH1:100','Q2':'Q1 + early absolute Q(V) + prefix operating conditions + availability','Q3':'Q2 + true physically aligned delta Q(V)','Q4':'Q2 + same-source-domain wrong-battery delta','Q5':'Q2 + seven fixed-seed noise columns'},
        'primary_ridge_alpha':100.,'sensitivity_ridge_alpha':10.,'no_alpha_selection':True,'primary_wrong_noise_seed':2024,
        'CV':'leave-one-dataset-out within each original source-train subset; additional within-dataset battery holdout with dataset fixed effects; same eligible batteries for all cells',
        'min_test_batteries':5,'singleton_domains':'remove from all cells equally, report BLOCKED_SINGLETON_WRONG_CONTROL','min_training_query_labels':5,'query_count':128,'query_positions':'float linspace(100,4999,128), independent of EOL','target':'0.8+0.2*canonical encoded SOH, predict residual from SOH100; all valid future points 100:5000 evaluated',
        'unsupported_queries':'carry last earlier train-supported ridge coefficients; record support and late extrapolation; never truncate evaluation target',
        'probe_is_not_SADT_architecture_gain':True,'forecasting_model_fits':0,'SADT_code_sha256':{p:sha(PARENT/p) for p in ['src/models/n1_history_query/model.py','scripts/run_n7_pretraining_audit.py']},
        'cache_forensics':'reconstruct both legacy capacity/protocol-SOC branches for first/middle/last source-union ID per domain; only prefix values; compare after float16 rounding; no old cache writes',
        'gate':{'min_unique_domains':4,'mean_gain_vs_Q1_and_Q2_pp':.05,'positive_unique_domain_fraction':.7,'worst_domain_gain_vs_Q2_pp':-.15,'mean_gain_vs_Q4_pp':.03,'both_alphas_must_agree':True,'within_dataset_gain_required':True},
        'independence':'Previously exposed source development; physical sibling identity not independently verified; no confirmatory p-value',
        'read_only_limit':'pickle deserialization may read whole raw file; only observed prefix values used; source-role exclusion per task, not global exclusion across all four tasks',
        'converter_paths_and_sha256':{d:{'path':str(p),'sha256':sha(p)} for d,p in converters.items()},
        'source_code_sha256':{p.name:sha(p) for p in (ROOT/'scripts').glob('*n37*.py')}}
    write(LOCK,lock);write(OUT/'SOURCE_TRAIN_SELECTION.json',rows)
    print(json.dumps({'lock_sha256':sha(LOCK),'source_union':len(rows),'fits':0}))
