"""Independent closed-form Ridge and source-role/artifact audit; no new architecture."""
from n37_common import *
import pandas as pd,time,subprocess


def recompute_sampled_cells(lock):
    original=pd.read_csv(OUT/'PROBE_BY_BATTERY.csv');features=read(OUT/'ALIGNED_PREFIX_FEATURES.json');checked=[];solves=0
    tasks,c=contracts()
    for task in tasks:
        key=name(task);allowed=set(lock['source_train_ids'][key])
        with np.load(PARENT/'cache/fold_corpora'/(task['outer_fold']+'.npz'),allow_pickle=False) as z:
            names=z['file_name'].astype(str);d=z['canonical_dataset_id'].astype(str)
            ix=np.array([i for i,b in enumerate(names) if b in allowed and b in features])
            singles={v for v in d[ix] if np.sum(d[ix]==v)==1};ix=ix[~np.isin(d[ix],list(singles))]
            ids=names[ix];domains=d[ix];soh=(.8+.2*z['soh_input'][ix].astype(float)).reshape(len(ix),100)
            y=.8+.2*z['soh_trajectory'][ix].astype(float);mask=z['trajectory_mask'][ix].astype(bool)
        train=np.flatnonzero(domains!='CALCE');test=np.flatnonzero(domains=='CALCE')
        f=[features[b] for b in ids];static=np.array([r['static'] for r in f],float);delta=np.array([r['delta'] for r in f],float)
        base=np.c_[soh,np.array([r['operating'] for r in f],float),static,np.array([r['availability'] for r in f],float)]
        q=np.linspace(100.,4999.,128);qix=np.rint(q).astype(int)
        for cell,x in [('Q2',base),('Q3',np.c_[base,delta])]:
            n=np.isfinite(x[train]).sum(0);means=np.divide(np.where(np.isfinite(x[train]),x[train],0).sum(0),n,out=np.zeros(x.shape[1]),where=n>0)
            x=np.where(np.isfinite(x),x,means);mu=x[train].mean(0);std=x[train].std(0);std[std==0]=1
            xt=(x[train]-mu)/std;xe=(x[test]-mu)/std;output=np.full((len(test),128),np.nan);last=0
            groups={}
            for j in range(128):groups.setdefault(np.packbits(mask[train,qix[j]]).tobytes(),[]).append(j)
            for js in groups.values():
                valid=mask[train,qix[js[0]]]
                if valid.sum()<5:continue
                a=xt[valid];target=y[train[valid]][:,qix[js]]-soh[train[valid],-1,None]
                am=a.mean(0);ym=target.mean(0);center=a-am
                coef=np.linalg.solve(center.T@center+100*np.eye(a.shape[1]),center.T@(target-ym));solves+=1
                output[:,js]=(xe-am)@coef+ym
            for j in range(128):
                if np.isfinite(output[:,j]).all():last=j
                else:output[:,j]=output[:,last]
            for row,i in zip(output,test):
                full=np.interp(np.arange(5000),q,row+soh[i,-1]);valid=mask[i].copy();valid[:100]=False;valid&=y[i]>.01
                mape=float(np.sum(np.abs(full[valid]-y[i,valid])/y[i,valid])*100/valid.sum())
                ref=original[(original.task==key)&(original.CV=='SOURCE_DOMAIN_LODO')&(original.heldout_domain=='CALCE')&(original.alpha==100)&(original.cell==cell)&(original.battery_id==ids[i])]
                assert len(ref)==1
                difference=abs(mape-float(ref.iloc[0].mape_percent));assert difference<1e-6,(key,cell,ids[i],difference)
                checked.append({'task':key,'cell':cell,'battery_id':ids[i],'independently_recomputed_mape_percent':mape,
                                'original_mape_percent':float(ref.iloc[0].mape_percent),'absolute_difference_pp':difference,'PASS':True})
    csvwrite(OUT/'INDEPENDENT_CLOSED_FORM_METRIC_AUDIT.csv',checked)
    return len(checked),solves,max(r['absolute_difference_pp'] for r in checked)


def run():
    started=time.time();lock=read(LOCK);trace=read(OUT/'TRACE_COMPLETE.json');probe=read(OUT/'PROBE_COMPLETE.json');checks=[]
    def check(name,condition):
        assert condition,name;checks.append(name)
    prefit='996ed6aef062734e01bb3ea1b0c3bcd308a30939'
    locked_blob=subprocess.check_output(['git','show',prefit+':configs/N37_PHYSICAL_CHANGE_PROBE_LOCK.json'],cwd=ROOT)
    check('final_pre_probe_lock_git_blob',hashlib.sha256(locked_blob).hexdigest()==sha(LOCK))
    recovery=read(ROOT/'configs/N37_IMPLEMENTATION_RECOVERY.json');expected={**lock['source_code_sha256'],**recovery['current_code_sha256']}
    for file,digest in expected.items():check('registered_code_'+file,sha(ROOT/'scripts'/file)==digest)
    check('recovery_did_not_change_protocol',recovery['lock_sha256_unchanged']==sha(LOCK))
    for kind,data in [('trace',trace),('probe',probe)]:
        for p,h in data['artifacts'].items():check(kind+'_artifact_'+p,sha(OUT/p)==h)
    for p,h in lock['SADT_code_sha256'].items():
        check('SADT_parent_code_unchanged_'+p,sha(PARENT/p)==h);check('SADT_current_code_unchanged_'+p,sha(ROOT/p)==h)
    selected=[]
    for p in (PARENT/'results/n36/P2/A0').glob('*/*/manifest.json'):
        m=read(p);check('retained_SADT_selected_state_'+m['task']['inner_holdout'],sha(PARENT/m['checkpoint_path'])==m['checkpoint_sha256']);selected.append(m)
    check('four_existing_SADT_states_preserved',len(selected)==4)
    selection=read(OUT/'SOURCE_TRAIN_SELECTION.json');white={r['file_name']:r for r in selection}
    raw=list(csv.DictReader((OUT/'RAW_SOURCE_TRACE.csv').open(encoding='utf-8-sig')))
    check('read_only_trace_covers_source_union',len(raw)==520 and {r['battery_id'] for r in raw}==set(white))
    for r in raw:
        check('raw_path_in_allowed_selection_'+r['battery_id'],r['raw_path']==white[r['battery_id']]['raw_path'])
        stat=Path(r['raw_path']).stat();check('raw_size_mtime_unchanged_'+r['battery_id'],stat.st_size==int(r['raw_bytes']) and stat.st_mtime_ns==int(r['raw_mtime_ns']))
    feature=read(OUT/'ALIGNED_PREFIX_FEATURES.json');check('paired_feature_eligibility_count',len(feature)==trace['eligible_batteries']==221)
    for bid,f in feature.items():check('physical_voltage_support_'+bid,sum(f['availability'])>=5)
    manifests=read(OUT/'PROBE_SPLIT_MANIFESTS.json');tasks,c=contracts()
    for m in manifests:
        tr=set(m['train_ids']);te=set(m['test_ids']);source=set(lock['source_train_ids'][m['task']]);roles=c[m['task']]['ids']
        check('probe_partition_'+m['task']+m['cell']+str(m['alpha'])+m['heldout_domain'],not(tr&te) and (tr|te)<=source and not((tr|te)&set(roles['val']+roles['inner'])))
        if m['CV']=='SOURCE_DOMAIN_LODO':
            testdom={white[b]['canonical_dataset_id'] for b in te};traindom={white[b]['canonical_dataset_id'] for b in tr}
            check('dataset_unseen_'+m['task']+m['heldout_domain']+m['cell'],testdom=={m['heldout_domain']} and not(testdom&traindom))
    b=pd.read_csv(OUT/'PROBE_BY_BATTERY.csv');keys=['task','CV','heldout_domain','alpha','domain','battery_id']
    grouped=b.groupby(keys).cell.agg(set)
    check('six_cells_same_test_battery_support',all(value==set(lock['cells']) for value in grouped))
    summary=pd.read_csv(OUT/'PROBE_METRICS.csv');complete=summary[summary.status=='COMPLETE']
    check('real_cell_and_solver_fit_counts',len(complete)==probe['complete_cell_CV_alpha_fits'] and int(complete.actual_ridge_solver_fits.sum())==probe['ridge_solver_fits'])
    for r in complete.itertuples():
        group=b[(b.task==r.task)&(b.CV==r.CV)&(b.heldout_domain==r.heldout_domain)&(b.alpha==r.alpha)&(b.cell==r.cell)]
        risk=group.groupby('domain').mape_percent.mean().mean();check('risk_aggregate_'+r.task+r.cell+str(r.alpha)+r.heldout_domain,abs(risk-r.domain_equal_mape_percent)<1e-10)
    check('full_future_metric_support',bool((b.valid_future_points>0).all() and (b.late_unsupported_points<=b.valid_future_points).all()))
    # Independently verify the same interpolation boundary used by frozen SADT.
    import torch,sys
    sys.path.insert(0,str(ROOT));from src.models.n1_history_query import interpolate_queries
    q=np.linspace(100.,4999.,128);values=np.random.default_rng(42).normal(size=(2,128))
    direct=interpolate_queries(torch.from_numpy(values),torch.from_numpy(q),5000).numpy()
    independent=np.stack([np.interp(np.arange(5000),q,row) for row in values])
    # SADT extrapolates before query100; NumPy clamps there. Those prefix
    # positions are not forecast targets in the fixed K100 protocol.
    check('existing_SADT_future_interpolation_identical',np.max(np.abs(direct[:,100:]-independent[:,100:]))<1e-12)
    points,solves,diff=recompute_sampled_cells(lock)
    check('independent_closed_form_full_trajectory_metrics',diff<1e-6 and points==40)
    gates=read(OUT/'GATE_STATUS.json');paired=pd.read_csv(OUT/'PAIRED_SUMMARY.csv')
    pivot=b.pivot(index=keys,columns='cell',values='mape_percent').reset_index()
    for row in paired.itertuples():
        sample=pivot[(pivot.CV==row.CV)&(pivot.alpha==row.alpha)].copy()
        sample['gain']=sample[row.control]-sample[row.candidate]
        gain=sample.groupby(['task','domain']).gain.mean().groupby('domain').mean()
        check('independent_paired_domain_gain_'+row.CV+str(row.alpha)+row.control,
              abs(gain.mean()-row.mean_gain_pp)<1e-10 and int((gain>0).sum())==row.positive_domains and len(gain)==row.unique_domains)
    for alpha in [100.,10.]:
        p={r.control:r for r in paired.itertuples() if r.CV=='SOURCE_DOMAIN_LODO' and r.alpha==alpha and r.candidate=='Q3'}
        w={r.control:r for r in paired.itertuples() if r.CV=='WITHIN_DATASET_FIXED_EFFECT' and r.alpha==alpha and r.candidate=='Q3'}
        g=lock['gate']
        actual={'four_unique_domains':all(p[c].unique_domains>=g['min_unique_domains'] for c in ['Q1','Q2','Q4']),
            'beats_full_SOH_history':p['Q1'].mean_gain_pp>=g['mean_gain_vs_Q1_and_Q2_pp'],
            'beats_SOH_operating_static':p['Q2'].mean_gain_pp>=g['mean_gain_vs_Q1_and_Q2_pp'],
            'positive_domain_fraction':p['Q2'].positive_domains/max(p['Q2'].unique_domains,1)>=g['positive_unique_domain_fraction'],
            'worst_domain_bounded':p['Q2'].worst_domain_gain_pp>=g['worst_domain_gain_vs_Q2_pp'],
            'beats_wrong_correspondence':p['Q4'].mean_gain_pp>=g['mean_gain_vs_Q4_pp'],
            'within_dataset_increment':w['Q2'].mean_gain_pp>0 and w['Q4'].mean_gain_pp>0}
        check('gate_computed_from_frozen_thresholds_'+str(alpha),actual==gates['gates'][str(alpha)]['checks'] and all(actual.values())==gates['gates'][str(alpha)]['PASS'])
    check('negative_gate_honestly_reported',gates['status']=='NO_STABLE_CONDITIONAL_INCREMENT_UNDER_LOCKED_ALIGNMENT' and not any(v['PASS'] for v in gates['gates'].values()))
    for p in list(OUT.rglob('*.json'))+list(OUT.rglob('*.csv'))+[ROOT/'report/N37_MAIN_REPORT.md']:
        text=p.read_text(encoding='utf-8-sig');check('UTF8_'+p.name,'\ufffd' not in text and text.encode('utf-8').decode('utf-8')==text)
        if p.suffix=='.json':json.loads(text)
        if p.suffix=='.csv':check('CSV_schema_'+p.name,all(None not in r for r in csv.DictReader(text.splitlines())))
    audit={'status':'PASS','checks_passed':len(checks),'checks':checks,'source_raw_files':len(raw),'paired_eligible_batteries':221,
        'SADT_head_and_selected_states_unchanged':True,'new_architecture_fits':0,'reported_completed_probe_cell_fits':288,
        'reported_completed_probe_solver_fits':5064,'aborted_prior_solver_fits':recovery['aborted_successful_ridge_solver_fits'],
        'independent_audit_recomputed_cells':8,'independent_audit_linear_solves':solves,'independent_metric_rows':points,
        'max_independent_metric_difference_pp':diff,'sensor_accuracy_or_original_acquisition_version_verified':False,
        'raw_physical_sibling_identity':'NOT_INDEPENDENTLY_VERIFIED','lock_sha256':sha(LOCK),'wall_seconds':time.time()-started}
    write(OUT/'DELIVERY_AUDIT.json',audit);status=read(OUT/'STATUS.json');status.update(status='COMPLETE',delivery_audit_status='PASS');write(OUT/'STATUS.json',status)
    print(json.dumps({k:v for k,v in audit.items() if k!='checks'}))

if __name__=='__main__':run()
