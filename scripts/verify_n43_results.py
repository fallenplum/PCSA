"""Numerical and data contracts for the complete N43 evidence package."""
import csv
from n43_common import *


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    lock=json.loads(LOCK.read_text());rows=read(OUT/'SIMPLE_RESULTS.csv');batteries=read(OUT/'SIMPLE_BY_BATTERY.csv')
    assert len(rows)==512
    keys={(int(r['task_index']),int(r['K']),r['cell'],r['algorithm'],int(r['seed'])) for r in rows}
    expected={(i,k,cell,algo,seed) for i in range(4) for k in lock['cutoffs'] for cell in LABELS
              for algo,seeds in [('Ridge',[2024]),('MLP',lock['seeds'])] for seed in seeds}
    assert keys==expected
    lookup={}
    for r in batteries:lookup.setdefault((r['task'],int(r['K']),r['cell'],r['algorithm'],int(r['seed'])),[]).append(r)
    orders={};verified=0;cap=0
    for r in rows:
        key=(r['task'],int(r['K']),r['cell'],r['algorithm'],int(r['seed']))
        bs=lookup[key];assert len(bs)==int(r['inner_batteries'])
        assert abs(np.mean([float(b['mape_percent']) for b in bs])-float(r['mape_percent']))<1e-9
        path=OUT/'fits'/r['task']/f"K{r['K']}"/r['cell']/f"{r['algorithm']}_seed{r['seed']}.json"
        m=json.loads(path.read_text());assert m['status']=='COMPLETE' and m['lock_sha256']==sha(LOCK)
        assert not m['future_raw_inputs'] and not m['checkpoint_saved']
        contract=lock['source_contracts'][r['task']]
        assert set(m['train_ids'])==set(contract['ids']['train']) and set(m['inner_ids'])==set(contract['ids']['inner'])
        assert m['split_audit']==contract['split_audit'];verified+=1
        if r['algorithm']=='MLP':
            history=m['diagnostic']['history'];selected=min(history,key=lambda h:h['source_val_mape_percent'])
            assert selected['epoch']==m['diagnostic']['selected_epoch']
            cap+=m['diagnostic']['epochs_ran']==40
            for ep,digest in enumerate(m['diagnostic']['train_order_sha256']):
                ok=(r['task'],int(r['K']),int(r['seed']),ep)
                assert orders.setdefault(ok,digest)==digest
    meta=json.loads((OUT/'CONDITION_METADATA_COMPLETE.json').read_text())
    assert meta['files']==576 and sha(OUT/'ARCHIVED_METADATA.json')==meta['metadata_sha256']
    cond=json.loads((OUT/'CONDITION_SUBSETS_COMPLETE.json').read_text())
    for f,h in cond['artifacts'].items():assert sha(OUT/f)==h
    efficiency=json.loads((OUT/'EVALUATION_EFFICIENCY_CHECK.json').read_text())
    assert efficiency['status']=='PASS' and efficiency['max_prediction_difference']==0
    subset_fits=list((OUT/'condition_fits').glob('*.json'));assert len(subset_fits)==cond['unique_source_splits']*8
    for path in subset_fits:
        m=json.loads(path.read_text());task=m['row']['task'];allowed=set(lock['source_contracts'][task]['ids']['train'])
        assert set(m['train_ids']+m['val_ids']+m['test_ids'])<=allowed
        assert not (set(m['train_ids'])&set(m['test_ids'])) and not (set(m['val_ids'])&set(m['test_ids']))
        assert m['source_train_only'] and not m['dataset_id_in_forward'] and not m['checkpoint_saved']
    # Prove reused condition cohorts have identical canonical inputs/targets across tasks.
    reused=read(OUT/'CONDITION_SUBSET_RESULTS.csv');tasksets={}
    for task in lock['tasks']:
        d,tr,va,te,_=load_task(task);ids=d['file_name'].astype(str)
        tasksets[taskname(task)]={b:hashlib.sha256(d['cycle_curve_data'][i].tobytes()+d['soh_input'][i].tobytes()+
            d['soh_trajectory'][i].tobytes()+d['trajectory_mask'][i].tobytes()).hexdigest() for i,b in enumerate(ids)}
    for r in reused:
        if r.get('reused')!='True':continue
        original=json.loads((OUT/'condition_fits'/f"{r['signature']}_{r['cell']}_{r['algorithm']}.json").read_text())
        origin=original['row']['task'];ids=original['train_ids']+original['val_ids']+original['test_ids']
        assert all(tasksets[origin][b]==tasksets[r['task']][b] for b in ids),('NONIDENTICAL_REUSE',r)
    checks={'status':'PASS','primary_fits':verified,'primary_MLP_fits':384,'MLP_reached40epoch_cap':cap,
        'condition_unique_fits':len(subset_fits),'condition_result_entries_including_reuse':cond['complete_entries'],
        'raw_metadata_files':576,'source_split_ids_preserved':True,'source_train_condition_subsets_only':True,
        'reused_cohort_inputs_targets_exact_match':True,'same_MLP_train_order_across_cells':True,
        'no_neural_checkpoint_saved':True,'metric_per_battery_recomputed':True,'lock_sha256':sha(LOCK)}
    jwrite(OUT/'VERIFICATION.json',checks);print(json.dumps(checks))


if __name__=='__main__':main()
