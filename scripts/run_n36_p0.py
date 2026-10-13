"""No prediction/probe fitting: source-history integrity then lock creation."""
from n36_common import *
import argparse,subprocess,platform,time

def run():
    torch.set_num_threads(4);dest=OUT/'P0';rows=[];numeric=[];phases=[];splits={};identity=[]
    for task in P3TASKS:
        data,tr,va,inner,path,audit=prior.load_task(task)
        key=taskname(task);stats=n1.fit_stats(data,tr)
        historical=json.loads((ROOT/'results/n35/P1/B0_EXACT_SADT'/key/'seed2024/manifest.json').read_text()) if task in TASKS else json.loads((ROOT/'results/n35/P2/B0_EXACT_SADT'/key/'seed2024/manifest.json').read_text())
        assert audit==historical['split_audit'] and sha(path)==historical['corpus_sha256']
        splits[key]={'task':task,'split_audit':audit,'corpus_sha256':sha(path),'stats_sha256':shash(stats),
                     'ids':{name:data['file_name'][ix].tolist() for name,ix in [('train',tr),('val',va),('inner',inner)]},
                     'domains':{name:sorted(set(data['canonical_dataset_id'][ix])) for name,ix in [('train',tr),('val',va),('inner',inner)]}}
        for domain in sorted(set(data['canonical_dataset_id'][tr])):
            ix=tr[data['canonical_dataset_id'][tr]==domain]
            x=torch.from_numpy(data['cycle_curve_data'][ix].astype(np.float32));m=torch.from_numpy(data['cycle_attn_mask'][ix])
            ref,d=reference_change(x,m);early=masked(x,m,0,5);late=masked(x,m,90,100)
            row={'task':key,'domain':domain,'source_train_batteries':len(ix),'visible_cycle_fraction':float(m.float().mean()),
                 'curve_available_fraction':float(np.isfinite(x.numpy()[:,:,:3]).all((1,2,3)).mean()),
                 'grade':'OPERATIONAL_ONLY','stored_dtype':str(data['cycle_curve_data'].dtype),'physical_axis':'BLOCKED_UNVERIFIED_PHYSICAL_AXIS',
                 'within_battery_early_late_rms':float(((early-late)**2).mean().sqrt()),
                 'across_battery_reference_std':float(ref.std(0,unbiased=False).mean()),
                 'soh100_mean':float(np.mean(.8+.2*data['soh_input'][ix,99])),'nan_inf_count':int((~torch.isfinite(x)).sum())}
            assert row['nan_inf_count']==0
            for channel,name in enumerate(['V','I','Q']):
                v=x[:,:,channel];raw=v.numpy();diff=np.diff(raw,-1) if False else np.diff(raw,axis=-1)
                row[name+'_min']=float(v.min());row[name+'_max']=float(v.max());row[name+'_adjacent_repeat_fraction']=float((diff==0).mean())
                row[name+'_negative_fraction']=float((raw<0).mean());row[name+'_positive_adjacent_fraction']=float((diff>0).mean())
                row[name+'_negative_adjacent_fraction']=float((diff<0).mean())
                numeric.append({'task':key,'domain':domain,'channel':name,'delta_exact_zero_fraction':float(d[:,:,channel].eq(0).float().mean()),
                                'mean_abs_delta':float(d[:,:,channel].abs().mean()),
                                'float16_max_rounding_half_ulp':float(np.nanmax(np.abs(np.spacing(data['cycle_curve_data'][ix,:,channel]).astype(np.float32)))/2),
                                'resolution_restored_by_cast':False})
            rows.append(row);phases.append({'task':key,'domain':domain,'phase':'NOT_AVAILABLE','current_units':'NOT_VERIFIED','capacity_units':'NOT_VERIFIED',
                                           'voltage_grid':'NOT_VERIFIED','soc':'NOT_AVAILABLE','ICA_DQ_V':'BLOCKED_UNVERIFIED_PHYSICAL_AXIS','raw_traceable_batteries_verified':0})
        # Exact historical-prefix duplicate check only; not proof of distinct physical cells.
        grouped={}
        for name,ixs in [('train',tr),('val',va),('inner',inner)]:
            for i in ixs:
                h=hashlib.sha256(data['cycle_curve_data'][i].tobytes()+data['soh_input'][i].tobytes()).hexdigest()
                grouped.setdefault(h,[]).append((name,str(data['file_name'][i])))
        dup=[g for g in grouped.values() if len(g)>1]
        if any(len({s for s,_ in g})>1 for g in dup):raise RuntimeError('PREFIX_DUPLICATE_CROSSES_SPLITS')
        identity.append({'task':key,'duplicate_prefix_groups':dup,'identity_status':'IDENTITY_NOT_VERIFIED',
                         'independent_physical_domain_validation_claim_allowed':False})
        n14.DATA_CACHE.clear();gc.collect()
    cwrite(dest/'DOMAIN_INPUT_CONTRACT.csv',rows);cwrite(dest/'P0_DELTA_NUMERICS.csv',numeric);cwrite(dest/'P0_PHASE_AND_AXIS_AUDIT.csv',phases)
    jwrite(dest/'P0_DATA_INTEGRITY.json',{'source_history_finite':True,'splits':splits,'identity':identity,
                                       'outer_test_selection':False,'npz_read_boundary':'arrays read before split pruning, never supplied to input/scaler/selection',
                                       'ce_ee':'Canonical builder copies stored features; generation phase/units unverified. N1A-V4 already zeros CF; preserved for all N36 cells.'})
    jwrite(dest/'P0_FEATURE_ELIGIBILITY.json',{'operational_delta':'ENABLED','early_absolute_context':'ENABLED','soh_summary':'ENABLED',
                                             'CE_EE':'DISABLED_UNVERIFIED_GENERATION','ICA_DQ_V':'BLOCKED_UNVERIFIED_PHYSICAL_AXIS'})
    report=ROOT/'audit/N36_INPUT_OBSERVABILITY.md';report.parent.mkdir(exist_ok=True)
    report.write_text('# N36 input observability\n\nCanonical float16 V/I/Q and synthetic normalized coordinate; operational comparisons only. '
                      'No verified phase/voltage grid/capacity units, no ICA or SOC conversion. Half-ULP bounds cannot recover the lost resolution. '
                      'Current mixes imposed excitation and response. CE/EE copied upstream; omitted by original N1A-V4, unchanged here. '
                      'Source history finite; exact-prefix duplicates checked; physical sibling identity remains IDENTITY_NOT_VERIFIED. '
                      'Data are previously exposed development, never independent external proof.\n',encoding='utf-8')
    capacities={};active={};commonhash={}
    x=torch.randn(2,100,4,300);m=torch.ones(2,100,dtype=torch.bool);p=torch.randn(2,100,3);a=torch.ones(2)
    ref,d=reference_change(x,m)
    batch={'curves':x,'donor_delta':d.flip(0),'donor_context':ref.flip(0),'donor_reference':ref.flip(0),
           'cycle_permutation':torch.arange(99,-1,-1)[None].expand(2,-1)}
    for cell in CELLS:
        model,initial,common=build(cell,2024,torch.device('cpu'));q,_=model(x,p,m,a,**kwargs(batch,cell,ref.mean(0,keepdim=True)))
        q.square().mean().backward()
        capacities[cell]=sum(v.numel() for v in model.parameters());active[cell]=sum(v.numel() for v in model.parameters() if v.grad is not None)
        commonhash[cell]=common
    assert len(set(commonhash.values()))==1 and all(abs(v-active['A0'])/active['A0']<=.05 for v in active.values())
    jwrite(dest/'P0_CAPACITY_AND_INITIALIZATION.json',{'total_params':capacities,'active_touched_tensor_params':active,'common_history_head_hash':commonhash})
    result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_n36_contract.py','tests/test_n36_pairing_and_leakage.py'],cwd=ROOT,capture_output=True,text=True)
    (dest/'pytest.txt').write_text(result.stdout+result.stderr,encoding='utf-8');assert result.returncode==0,result.stdout+result.stderr
    lock={'protocol':'N36_OPERATIONAL_CHANGE_CONTEXT_V1','status':'LOCKED_BEFORE_ANY_PROBE_OR_FORECAST_FIT','parent_actual_remote_head':PARENT,
          'tasks':TASKS,'confirmation_tasks':P3TASKS,'source_contracts':splits,'seeds':[2024,42,3407],
          'cells':dict(zip(CELLS,NAMES)),'p1_positive_cells':CELLS,'p1_negative_minimum_cells':['A0','A1','A2','A4','A5','A11'],
          'p2_slots_supported':64,'p2_slots_no_signal':24,'probe_estimators':{'Ridge':{'alpha':1.},'HistGradientBoosting':{'max_iter':25,'max_leaf_nodes':7,'learning_rate':.05,'random_state':2024}},
          'probe_cv':'3 GroupKFold source-domain groups, per-fold StandardScaler; all per-domain rows, repeated domains aggregated before bootstrap/gates',
          'probe_gate':{'relative_mae_fraction':.02,'distinct_tau':2,'one_tau_at_least':100,'positive_independent_group_folds':3,
                        'aggregation':'domain-equal mean per fold; each of >=2 taus passes all three folds in >=one estimator AND true beats its wrong correspondence control; no posthoc estimator tuning'},
          'minimum_path_mechanism':'Cannot establish H2/H3 without complete necessity controls; no forced P3/P3b.',
          'necessity':{'H1':{'candidate':'A2','paired':[ ['A2','A1'],['A4','A5'],['A4','A7']]},
                       'H2':{'candidate':'A3','paired':[ ['A3','A1'],['A4','A6'],['A4','A8'],['A4','A13']]},
                       'H3':{'candidate':'A4','paired':[['A4',c] for c in ['A2','A3','A5','A6','A7','A8','A9','A10','A11','A12','A13','A14','A15']]}},
          'p2_gates':{'baseline_gain_pp':.05,'positive_tasks':3,'worst_gain_pp':-.15,'necessity_gain_pp':.03,'necessity_positive_tasks':3,
                      'max_active_capacity_difference_fraction':.05,'worst_vs_soh_only_pp':-.15},
          'p3_gates':{'baseline_gain_pp':.05,'positive_domains':5,'positive_seed_means':3,'worst_domain_mean_pp':-.15,'necessity_gain_pp':.03,'necessity_positive_domains':4},
          'p3_max_finalists':2,'p3_common_cells':['A0','A1','A4','A5','A6','A11'],
          'p3_exact_max_new_slots':16*18-16*4,'p3_budget_explanation':'Worst full H3 closure 224 new fits exceeds suggested126; keep complete controls and hard48 wallhour budget rather than incomplete mechanism claim.',
          'p3b_fixed_lambda':.01,'p3b_signal_reconstruction':'parameter-free predict historical branch mean from its latent first3 components; same forward and no new forecast parameters',
          'p3b_new_slots':36,'optional_MI':'BLOCKED_ESTIMATOR_UNRELIABLE','PCGrad':'NOT_REGISTERED_FOR_PRIMARY_RUN',
          'reference':'first5 fixed slots masked 25/75-percentile winsorized mean','delta':'normalized-source history minus own reference, masked missing cycles',
          'encoder':'N35 LocalEncoder tcn width32 hidden96 for two paths; A11 width48 hidden240; A12 statsMLP405x128x128',
          'fusion':'Linear256x128 + common Linear3x128 SOH input; original4Transformer/direct128/anchor',
          'NULL':'zero standardized private curves; biases/position remain, record touched/nonzero gradients; Q7 matched deterministic noise diagnostic',
          'A15':'same-domain same-split donor early reference subtraction, owncontext unchanged; subtraction changes joint distribution, not perfect value-marginal intervention',
          'donor':'sorted battery ids cyclic derangement per domain within each split, singleton entirecontrol blocked',
          'optimizer':{'lr':3e-4,'weight_decay':1e-4,'batch':32,'epochs':40,'patience':10,'clip':1.},
          'context':100,'horizon':5000,'query_count':128,'tau_target_index':'99+tau','tau':[50,100,200,400],
          'forecast_metric':'decoded real SOH, future-only original mask, battery mean then domain-equal mean',
          'total_params':capacities,'active_touched_tensor_params':active,'gpu_wallhours_limit':48,
          'baseline_reproduction_tolerance_pp':1e-7,'source_code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(list((ROOT/'src/models/n36_change_context').glob('*.py'))+[ROOT/'scripts/n36_common.py'])},
          'p0_sha256':{str(p.relative_to(ROOT)):sha(p) for p in dest.iterdir() if p.is_file()},
          'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}}
    if LOCKPATH.exists():raise RuntimeError('REFUSING_TO_REPLACE_FROZEN_LOCK')
    jwrite(LOCKPATH,lock);jwrite(dest/'LOCK_HASH.json',{'lock_sha256':sha(LOCKPATH),'tests_passed':True,'fit_count':0})
    print(json.dumps({'P0':'PASS','lock_sha256':sha(LOCKPATH),'active_params':active}),flush=True)

def masked(x,m,start,stop):
    w=m[:,start:stop,None,None].float();return (x[:,start:stop,:3]*w).sum(1)/w.sum(1).clamp_min(1)
if __name__=='__main__':run()
