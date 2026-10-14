"""Verify the full matrix, preserve all outcomes, evaluate the frozen stop rule."""
import csv
import statistics as st
from collections import defaultdict
from n41_common import *


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def paired(gain,lock):
    rng=np.random.default_rng(lock['gate']['bootstrap']['rng_seed'])
    n=lock['gate']['bootstrap']['replicates']
    ti=rng.integers(0,6,(n,6));si=rng.integers(0,3,(n,3))
    sampled=gain[ti[:,:,None],si[:,None,:]].mean((1,2))
    low,high=np.quantile(sampled,[.025,.975])
    dm=gain.mean(1);sm=gain.mean(0)
    return {'mean_gain_pp':float(gain.mean()),'positive_domain_means':int((dm>0).sum()),
            'positive_seed_macro_means':int((sm>0).sum()),'positive_task_seed_pairs':int((gain>0).sum()),
            'ci95_low_pp':float(low),'ci95_high_pp':float(high),
            'seed42_gain_pp':float(sm[0]),'seed2024_gain_pp':float(sm[1]),'seed3407_gain_pp':float(sm[2]),
            'gate_pass':bool(gain.mean()>0 and (dm>0).sum()>=4 and (sm>0).sum()>=2 and low>0)}


def main():
    lock=json.loads(LOCK.read_text(encoding='utf-8-sig'))
    lockhash=sha(LOCK)
    for name,digest in lock['source_code_sha256'].items():
        assert sha(ROOT/name)==digest,('SOURCE_CHANGED',name)
    for fold in lock['fold_arrays']:
        assert sha(ROOT/'cache/fold_corpora'/f"{fold['outer']}.npz")==fold['sha256']
    rows=read(OUT/'MATRIX.csv')
    keys={(int(r['task_index']),r['cell'],int(r['seed'])) for r in rows}
    assert len(rows)==180 and keys=={(i,c,s) for i in range(6) for c in LABELS for s in lock['seeds']}
    reuse={(e['task'],e['cell'],e['seed']):e for e in lock['reuse']}
    observed_orders={};observed_initial={};batteries=[];verified=0;reused=0;checkpoints=0
    normalized=[]
    by_cell=defaultdict(list)
    for row in rows:
        i=int(row['task_index']);seed=int(row['seed']);cell=row['cell'];task=lock['tasks'][i]
        task_id=taskname(task);key=(task_id,cell,seed)
        path=ROOT/row['manifest']
        m=json.loads(path.read_text(encoding='utf-8-sig'))
        if key in reuse:
            assert sha(path)==reuse[key]['sha256'];reused+=1
        else:
            assert m['lock_sha256']==lockhash
        assert m['status']=='COMPLETE' and m['inner_assessment_count']==1
        initial_pair=(m['base_initial_hash'],m['shared_encoder_history_hash'])
        assert observed_initial.setdefault((task_id,seed),initial_pair)==initial_pair
        contract=lock['source_contracts'][task_id]
        for keyname in ['split_audit','corpus_sha256','stats_sha256']:
            assert m[keyname]==contract[keyname],(cell,task_id,keyname)
        assert not m['split_audit']['outer_target_accessed']
        assert m['split_audit']['test_rows_after_pruning']==0
        assert m['split_audit']['outer_domain_rows_after_pruning']==0
        for filename,digest in m['artifact_sha256'].items():
            assert sha(path.parent/filename)==digest,('ARTIFACT_CHANGED',path,filename)
            verified+=1
        cp=ROOT/m['checkpoint_path'].replace('\\','/')
        assert sha(cp)==m['checkpoint_sha256'];checkpoints+=1
        summary=m['summary_row'];value=float(summary['inner_holdout_mape_percent'])
        assert abs(value-float(row['inner_holdout_mape_percent']))<1e-12
        br=read(path.parent/'metrics_by_battery.csv')
        assert len(br)==contract['split_audit']['counts']['inner']
        assert abs(st.mean(float(b['mape_percent']) for b in br)-value)<1e-8
        for b in br:
            batteries.append(dict(task_index=i,task=task_id,cell=cell,seed=seed,inner_domain=task['inner_holdout'],**b))
        history=read(path.parent/'training_history.csv')
        selected=min(history,key=lambda h:float(h['source_val_mape_percent']))
        assert int(selected['epoch'])==int(summary['best_epoch'])
        assert len(history)==int(summary['epochs_ran'])
        assert abs(float(selected['source_val_mape_percent'])-float(summary['source_val_mape_percent']))<1e-10
        for order in read(path.parent/'training_order_hashes.csv'):
            orderkey=(task_id,seed,int(order['epoch']))
            old=observed_orders.setdefault(orderkey,order['source_order_sha256'])
            assert old==order['source_order_sha256'],('ORDER_MISMATCH',orderkey,cell)
        nr=dict(task_index=i,task=task_id,inner_domain=task['inner_holdout'],cell=cell,seed=seed,
                mape_percent=value,total_params=int(summary['total_params']),
                active_params=int(summary['active_params']),decoder_params=int(summary['decoder_params']),
                nonzero_gradient_params=int(summary['nonzero_gradient_params']),
                fit_seconds=float(summary['wall_time_seconds']),best_epoch=int(summary['best_epoch']),
                epochs_ran=int(summary['epochs_ran']),inner_battery_count=len(br),
                reused=key in reuse,manifest=path.relative_to(ROOT).as_posix(),manifest_sha256=sha(path),
                checkpoint_sha256=m['checkpoint_sha256'],selected_state_sha256=m['selected_state_hash'],
                peak_vram_mib=(float(summary['peak_vram_bytes'])/(1024**2) if summary.get('peak_vram_bytes') else None))
        normalized.append(nr);by_cell[cell].append(nr)
    assert reused==76
    cwrite(OUT/'DOMAIN_SEED_RESULTS.csv',normalized)
    cwrite(OUT/'BATTERY_RESULTS.csv',batteries)
    by_key={(r['task_index'],r['cell'],r['seed']):r for r in normalized}
    arrays={c:np.array([[by_key[(i,c,s)]['mape_percent'] for s in lock['seeds']] for i in range(6)]) for c in LABELS}
    summary=[];domains=[]
    for c in LABELS:
        data=by_cell[c];macros=arrays[c].mean(0)
        summary.append({'cell':c,'label':LABELS[c],'mean_mape_percent':float(arrays[c].mean()),
                        'sd_across_three_seed_macros_pp':float(macros.std(ddof=1)),
                        'seed42_mape_percent':float(macros[0]),'seed2024_mape_percent':float(macros[1]),
                        'seed3407_mape_percent':float(macros[2]),'total_params':data[0]['total_params'],
                        'active_params':data[0]['active_params'],'decoder_params':data[0]['decoder_params'],
                        'mean_fit_seconds':st.mean(r['fit_seconds'] for r in data),
                        'new_fits':sum(not r['reused'] for r in data),'reused_fits':sum(r['reused'] for r in data)})
        for i,task in enumerate(lock['tasks']):
            domains.append({'cell':c,'task_index':i,'task':taskname(task),'inner_domain':task['inner_holdout'],
                            'mean_mape_percent':float(arrays[c][i].mean()),'sd_across_seeds_pp':float(arrays[c][i].std(ddof=1)),
                            'seed42_mape_percent':float(arrays[c][i,0]),'seed2024_mape_percent':float(arrays[c][i,1]),
                            'seed3407_mape_percent':float(arrays[c][i,2]),'gain_vs_SADT_pp':float((arrays['A0'][i]-arrays[c][i]).mean()),
                            'inner_battery_count':by_key[(i,c,42)]['inner_battery_count']})
    cwrite(OUT/'CELL_SUMMARY.csv',summary);cwrite(OUT/'DOMAIN_SUMMARY.csv',domains)
    comparisons=[];pair_rows=[]
    for c in LABELS:
        if c=='A1':continue
        gain=arrays[c]-arrays['A1']
        comparisons.append(dict(candidate='A1',control=c,**paired(gain,lock)))
        for i,t in enumerate(lock['tasks']):
            for j,s in enumerate(lock['seeds']):
                pair_rows.append({'candidate':'A1','control':c,'task':taskname(t),'inner_domain':t['inner_holdout'],
                                  'seed':s,'candidate_mape':float(arrays['A1'][i,j]),'control_mape':float(arrays[c][i,j]),
                                  'gain_pp':float(gain[i,j]),'negative_transfer':bool(gain[i,j]<0)})
    cwrite(OUT/'PAIRED_COMPARISONS.csv',comparisons);cwrite(OUT/'PAIRED_DOMAIN_SEED_GAINS.csv',pair_rows)
    core=[r for r in comparisons if r['control'] in lock['gate']['primary_controls']]
    passed=all(r['gate_pass'] for r in core)
    gate={'status':'PASS' if passed else 'INSUFFICIENT_EVIDENCE_STOP',
          'core_claim':'heterogeneous refinement improves over matched homogeneous and single-branch controls',
          'primary_comparisons':core,'all_primary_controls_passed':passed,'lock_sha256':lockhash,
          'outer_test_assessments':0,'decision':'PROCEED_FROZEN_E3_OUTER_LODO' if passed else 'STOP_E3_EXTENSION',
          'new_fits':104,'reused_fits':76,'matrix_entries':180,
          'uncertainty_scope':'paired two-way resampling of six tasks and three seeds; not an independent-domain guarantee'}
    jwrite(OUT/'MECHANISM_GATE.json',gate)
    jwrite(OUT/'DELIVERY_VERIFICATION.json',{'status':'PASS','entries':180,'new_fits':104,'reused':76,
           'artifact_hashes_verified':verified,'selected_checkpoints_verified':checkpoints,
           'shared_dataloader_order_checks':len(observed_orders),'shared_initial_hash_checks':len(observed_initial),
           'source_hashes_verified':len(lock['source_code_sha256']),
           'corpus_hashes_verified':len(lock['fold_arrays']),'outer_test_assessments':0,
           'diagnostic_failure_recovered_without_retraining':True,'lock_sha256':lockhash})
    jwrite(OUT/'NEXT_STAGE_DECISION.json',gate)
    print(json.dumps({'gate':gate,'cell_summary':summary}))


if __name__=='__main__':
    main()
