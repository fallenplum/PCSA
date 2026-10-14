"""Validate the complete screen and apply the pre-registered all-controls gate."""
import argparse, csv, statistics as st
from collections import defaultdict
import n42_common as c


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='screen',choices=['screen','confirmation'])
    args=p.parse_args();lock=c.json.loads(c.LOCK.read_text());lh=c.sha(c.LOCK)
    for name,digest in lock['source_code_sha256'].items():
        assert c.sha(c.ROOT/name)==digest,('SOURCE_CHANGED',name)
    tasks=lock['tasks'][:4] if args.stage=='screen' else lock['tasks']
    seeds=[2024] if args.stage=='screen' else lock['seeds']
    matrix=read(c.OUT/f'{args.stage.upper()}_MATRIX.csv')
    expected={(i,cell,seed) for i in range(len(tasks)) for cell in c.LABELS for seed in seeds}
    assert len(matrix)==len(expected)
    assert {(int(r['task_index']),r['cell'],int(r['seed'])) for r in matrix}==expected
    reuse={(e['task'],e['cell'],e['seed']):e for e in lock['reuse']}
    orders={};initials={};normalized=[];batteries=[];artifacts=0;new=0
    for row in matrix:
        i,seed,cell=int(row['task_index']),int(row['seed']),row['cell']
        task=tasks[i];tid=c.taskname(task);path=c.ROOT/row['manifest']
        m=c.json.loads(path.read_text());assert m['status']=='COMPLETE' and m['inner_assessment_count']==1
        key=(tid,cell,seed);reused=key in reuse
        if reused:assert c.sha(path)==reuse[key]['sha256']
        else:assert m['lock_sha256']==lh;new+=1
        contract=lock['source_contracts'][tid]
        for k in ['split_audit','corpus_sha256','stats_sha256']:assert m[k]==contract[k],(key,k)
        assert not m['split_audit']['outer_target_accessed']
        assert m['split_audit']['test_rows_after_pruning']==m['split_audit']['outer_domain_rows_after_pruning']==0
        for file,digest in m['artifact_sha256'].items():assert c.sha(path.parent/file)==digest;artifacts+=1
        cp=c.ROOT/m['checkpoint_path'].replace('\\','/');assert c.sha(cp)==m['checkpoint_sha256']
        state=c.torch.load(cp,map_location='cpu',weights_only=False)['state_dict']
        assert c.thash(state)==m['selected_state_hash']
        sr=m['summary_row'];value=float(sr['inner_holdout_mape_percent'])
        assert abs(value-float(row['inner_holdout_mape_percent']))<1e-12
        br=read(path.parent/'metrics_by_battery.csv')
        assert len(br)==contract['split_audit']['counts']['inner']
        assert abs(st.mean(float(b['mape_percent']) for b in br)-value)<1e-8
        batteries.extend(dict(task_index=i,task=tid,cell=cell,seed=seed,**b) for b in br)
        history=read(path.parent/'training_history.csv');selected=min(history,key=lambda h:float(h['source_val_mape_percent']))
        assert int(selected['epoch'])==int(sr['best_epoch']) and len(history)==int(sr['epochs_ran'])
        assert abs(float(selected['source_val_mape_percent'])-float(sr['source_val_mape_percent']))<1e-10
        pair=(m['base_initial_hash'],m['shared_encoder_history_hash'])
        assert initials.setdefault((tid,seed),pair)==pair
        for order in read(path.parent/'training_order_hashes.csv'):
            ok=(tid,seed,int(order['epoch']))
            assert orders.setdefault(ok,order['source_order_sha256'])==order['source_order_sha256'],('ORDER_CHANGED',key)
        frozen=0
        if not reused:
            rp=c.OUT/'reference_pretraining'/tid/'manifest.json';rm=c.json.loads(rp.read_text())
            assert rm['status']=='COMPLETE' and rm['lock_sha256']==lh and not rm['validation_access']
            rs=c.torch.load(c.ROOT/rm['checkpoint_path'],map_location='cpu',weights_only=False)
            for k,v in rs['encoder'].items():assert c.torch.equal(state['condition_encoder.'+k],v)
            frozen=384
            if cell in ('B4','B5','B6'):
                for k,v in rs['unconditional' if cell=='B5' else 'conditional'].items():
                    assert c.torch.equal(state['transport.'+k],v),('REFERENCE_UPDATED',key,k)
                frozen+=1501
            d=c.json.loads((path.parent/'selected_decoder_diagnostics.json').read_text())
            assert d['frozen_reference_gradient']
        normalized.append({'task_index':i,'task':tid,'inner_domain':task['inner_holdout'],
            'cell':cell,'label':c.LABELS[cell],'seed':seed,'mape_percent':value,
            'gain_vs_A8_pp':None,'total_params':int(sr['total_params']),
            'active_params':int(sr['active_params']),'frozen_params':frozen,
            'decoder_params':int(sr['decoder_params']),'fit_seconds':float(sr['wall_time_seconds']),
            'best_epoch':int(sr['best_epoch']),'epochs_ran':int(sr['epochs_ran']),
            'inner_batteries':len(br),'reused':reused,'manifest':row['manifest'],
            'manifest_sha256':c.sha(path),'checkpoint_sha256':m['checkpoint_sha256'],
            'selected_state_hash':m['selected_state_hash']})
        del state
    arrays={cell:c.np.array([[next(r['mape_percent'] for r in normalized if r['cell']==cell and r['task_index']==i and r['seed']==s)
        for s in seeds] for i in range(len(tasks))]) for cell in c.LABELS}
    for r in normalized:r['gain_vs_A8_pp']=float(arrays['B1'][r['task_index'],seeds.index(r['seed'])]-r['mape_percent'])
    summary=[]
    for cell in c.LABELS:
        data=[r for r in normalized if r['cell']==cell];g=arrays['B1']-arrays[cell]
        summary.append({'cell':cell,'label':c.LABELS[cell],'mean_mape_percent':float(arrays[cell].mean()),
            'gain_vs_SADT_pp':float((arrays['B0']-arrays[cell]).mean()),'gain_vs_A8_pp':float(g.mean()),
            'positive_tasks_vs_A8':int((g.mean(1)>0).sum()),'worst_task_harm_vs_A8_pp':float(max(0,-g.mean(1).min())),
            'total_params':data[0]['total_params'],'active_params':data[0]['active_params'],'frozen_params':data[0]['frozen_params'],
            'mean_fit_seconds':st.mean(r['fit_seconds'] for r in data),
            'new_fits':sum(not r['reused'] for r in data),'reused_fits':sum(r['reused'] for r in data),
            'seed_macro_sd_pp':float(arrays[cell].mean(0).std(ddof=1)) if len(seeds)>1 else None})
    comparisons=[]
    for comp in lock['gate']['comparators']:
        g=arrays[comp]-arrays['B4'];means=g.mean(1)
        passed=bool(g.mean()>=lock['gate']['minimum_mean_paired_gain_pp'] and
            (means>0).sum()>=lock['gate']['minimum_positive_tasks'] and
            max(0,-means.min())<=lock['gate']['maximum_single_task_harm_pp'])
        comparisons.append({'comparator':comp,'mean_gain_pp':float(g.mean()),
            'positive_tasks':int((means>0).sum()),'worst_task_harm_pp':float(max(0,-means.min())),
            'paired_task_gains_pp':means.tolist(),'pass':passed})
    gate={'pass':all(r['pass'] for r in comparisons),'stage':args.stage,'lock_sha256':lh,
          'comparisons':comparisons,'seeds':seeds,'tasks':len(tasks),'criteria':lock['gate'],
          'decision':'PROMOTE' if all(r['pass'] for r in comparisons) else 'STOP_CRDF_NO_CONFIRMATION_NO_OUTER_LODO'}
    refs=[]
    for task in tasks:
        tid=c.taskname(task);rp=c.OUT/'reference_pretraining'/tid/'manifest.json'
        rm=c.json.loads(rp.read_text());assert c.sha(c.ROOT/rm['checkpoint_path'])==rm['checkpoint_sha256']
        for f,h in rm['artifact_sha256'].items():assert c.sha(rp.parent/f)==h
        cs=c.json.loads((rp.parent/'condition_normalization.json').read_text())
        assert set(cs['train_ids'])==set(lock['source_contracts'][tid]['ids']['train'])
        fit=c.json.loads((rp.parent/'reference_fit_metrics.json').read_text())
        refs.append({'task':tid,'seconds':rm['wall_seconds'],'ordinary_mse':fit['ordinary_reference_mse'],
            'conditional_mse':fit['conditional_reference_mse'],'unconditional_mse':fit['unconditional_reference_mse'],
            'relative_early_reconstruction_gain':1-fit['conditional_reference_mse']/fit['ordinary_reference_mse'],
            'identity_max_error':fit['identity_max_error'],'condition_change_mean':fit['condition_change_mean'],
            'reference_checkpoint_sha256':rm['checkpoint_sha256']})
    c.cwrite(c.OUT/f'{args.stage.upper()}_DOMAIN_RESULTS.csv',normalized)
    c.cwrite(c.OUT/f'{args.stage.upper()}_SUMMARY.csv',summary)
    c.cwrite(c.OUT/f'{args.stage.upper()}_BATTERY_RESULTS.csv',batteries)
    c.cwrite(c.OUT/'REFERENCE_SUMMARY.csv',refs)
    c.jwrite(c.OUT/f'{args.stage.upper()}_GATE.json',gate)
    verify={'status':'PASS','entries':len(matrix),'new_forecast_fits':new,'reused_forecast_fits':len(matrix)-new,
        'verified_artifacts':artifacts,'verified_selected_checkpoints':len(matrix),
        'same_initial_backbone_per_seed':True,'same_train_order_per_epoch':True,
        'original_splits_stats_metric_selection_preserved':True,'frozen_references_unchanged':True,
        'reference_normalization_ids_match_source_train':True,'outer_target_in_training':False,
        'lock_sha256':lh,'stage':args.stage}
    c.jwrite(c.OUT/f'{args.stage.upper()}_VERIFICATION.json',verify)
    c.jwrite(c.OUT/'DONE.json',{'status':'COMPLETE','completed_stage':args.stage,'screen_entries':len(matrix),
        'gate_pass':gate['pass'],'decision':gate['decision'],'lock_sha256':lh})
    print(c.json.dumps({'summary':summary,'gate':gate,'verification':verify}))


if __name__=='__main__':main()
