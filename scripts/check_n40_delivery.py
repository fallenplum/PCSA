"""Artifact and scope verification requested for the N40 delivery; no fitting."""
from n40_common import *
from summarize_n40 import collect
import csv,subprocess,math,time


def read_csv(path):
    # Revision CSVs were emitted with a UTF-8 BOM; consume it so the first
    # header is consistently named ``epoch`` across both experiment stages.
    with path.open(newline='', encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def main():
    rows=collect();assert len(rows)==32
    locks={stage:json.loads((ROOT/path).read_text()) for stage,path in
        [('screen','configs/N40_ADAPTIVE_REFINEMENT_LOCK.json'),('revision','configs/N40_REVISION_LOCK.json')]}
    for stage,lock in locks.items():
        for path,expected in lock['source_code_sha256'].items():assert sha(ROOT/path)==expected,('SOURCE_HASH',path)
    orders={};exact=0;checkpoints=0;artifacts=0;undefined=[]
    for row in rows:
        path=ROOT/row['manifest_path'];manifest=json.loads(path.read_text());run=path.parent
        stage=row['stage'];lock=locks[stage]
        lockpath=LOCK if stage=='screen' else ROOT/'configs/N40_REVISION_LOCK.json'
        assert manifest['lock_sha256']==sha(lockpath)
        assert manifest['status']=='COMPLETE' and manifest['inner_assessment_count']==1
        assert not manifest['split_audit']['outer_target_accessed']
        assert manifest['split_audit']['test_rows_after_pruning']==0
        assert manifest['split_audit']['outer_domain_rows_after_pruning']==0
        assert manifest['split_audit']==lock['source_contracts'][row['task']]['split_audit']
        assert math.isfinite(row['inner_holdout_mape_percent'])
        for file,expected in manifest['artifact_sha256'].items():
            assert sha(run/file)==expected,('RUN_ARTIFACT_HASH',str(run/file));artifacts+=1
        cp=ROOT/manifest['checkpoint_path']
        assert sha(cp)==manifest['checkpoint_sha256'];checkpoints+=1
        history=read_csv(run/'training_history.csv')
        assert len(history)==row['epochs_ran'] and 1<=len(history)<=40
        best=min(history,key=lambda x:float(x['source_val_mape_percent']))
        assert int(best['epoch'])==row['best_epoch']
        assert abs(float(best['source_val_mape_percent'])-row['source_val_mape_percent'])<1e-10
        assert manifest['started_at']>=lock['created_at_unix']
        assert manifest['finished_at']>=manifest['started_at']
        order=read_csv(run/'training_order_hashes.csv')
        key=row['task'],row['seed']
        for x in order:
            entry=(key,int(x['epoch']))
            previous=orders.setdefault(entry,x['source_order_sha256'])
            assert previous==x['source_order_sha256'],'DATALOADER_ORDER_MISMATCH'
        if row['cell'] in ('E0','E1','E2'):
            assert manifest['baseline_reproduction']['selected_state_exact_match']
            assert manifest['baseline_reproduction']['metric_absolute_difference_pp']==0
            exact+=1
        raw=json.loads((run/'selected_decoder_diagnostics.json').read_text())
        invalid=sum(not math.isfinite(b['gate_horizon_correlation'])
            for b in raw.get('batteries',[]) if b.get('gate_horizon_correlation') is not None)
        if invalid:undefined.append({'path':str((run/'selected_decoder_diagnostics.json').relative_to(ROOT)),
            'undefined_constant_gate_correlations':invalid,'formal_metrics_affected':False,
            'replacement':str((run/'selected_decoder_diagnostics_corrected.json').relative_to(ROOT))})
    assert exact==12
    precision=json.loads((OUT/'ROUTING_PRECISION_RECEIPT.json').read_text())
    assert precision['diagnostic_inferences']==16 and precision['new_training_fits']==0
    for path,expected in precision['source_code_sha256'].items():assert sha(ROOT/path)==expected
    for item in precision['items']:
        path=ROOT/item['path'];assert sha(path)==item['sha256']
        diag=json.loads(path.read_text(),parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
        if not diag['dynamic']:
            assert diag['gate_std']==[0.,0.]
            assert all(b['gate_horizon_correlation'] is None for b in diag['batteries'])
    finals=json.loads((OUT/'FINAL_DECISION.json').read_text())
    assert finals['status']=='COMPLETE_NO_PROMOTION'
    assert not finals['three_seed_expansion_run'] and not finals['outer_LODO_assessments_run']
    for phase,count in [('screen',24),('revision',8)]:
        done=json.loads((OUT/phase/'DONE.json').read_text());assert done['fits']==count
        stdout=(OUT/f'{phase}_stdout_ARCHIVED.txt').read_text()
        assert stdout.count('"completed":')==count
        assert 'Traceback (most recent call last)' not in (OUT/f'{phase}_stderr_ARCHIVED.txt').read_text()
    assert not list((ROOT/'.cache/n40_resume').rglob('*.pt'))
    # Every original corpus remains byte-identical in both sibling and N40.
    for fold in locks['screen']['fold_arrays']:
        assert sha(ROOT/'cache/fold_corpora'/f"{fold['outer']}.npz")==fold['sha256']
        assert sha(PARENT/'cache/fold_corpora'/f"{fold['outer']}.npz")==fold['sha256']
    changed=subprocess.check_output(['git','diff','--name-only',locks['screen']['parent_pcsa_head']],cwd=ROOT,text=True).splitlines()
    def allowed(path):
        return path in ('.gitignore','.gitattributes') or path.startswith(('configs/N40','src/models/n40_adaptive_refinement/',
            'report/n40/','results/n40/','results/n40_reproduction/')) or (path.startswith('scripts/') and 'n40' in Path(path).name and path.endswith('.py'))
    assert all(allowed(p) for p in changed),('OLD_RESULTS_CHANGED',[p for p in changed if not allowed(p)])
    cwrite(OUT/'RAW_DIAGNOSTIC_LIMITATIONS.csv',undefined)
    result={'status':'PASS','complete_fits':32,'checked_run_artifacts':artifacts,
        'selected_local_checkpoints':checkpoints,'exact_N39_reproductions':exact,
        'source_code_hashes_checked':len(set(locks['screen']['source_code_sha256'])|set(locks['revision']['source_code_sha256'])),
        'source_validation_routing_checks':16,'raw_diagnostics_with_undefined_constant_correlation':len(undefined),
        'common_Dataloader_orders_verified':True,'old_experiment_files_modified':False,
        'completed_resume_files_remaining':0,'all_corpora_unchanged':True,'no_additional_forecasting_fits':True,
        'timestamp':time.time()}
    jwrite(OUT/'DELIVERY_CHECK.json',result);print(json.dumps(result))


if __name__=='__main__':main()
