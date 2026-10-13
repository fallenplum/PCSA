"""Independent final evidence verification, including P2 reuse and macro risk."""
from n35_common import *

def run():
    lock=json.loads(LOCKPATH.read_text());expected=sha(LOCKPATH);checks=[];failures=[];pairing={}
    for stage in ['P1','P2']:
        for p in (OUT/stage).glob('*/*/seed*/manifest.json'):
            m=json.loads(p.read_text());ok=m['lock_sha256']==expected
            if m['status'] not in ['COMPLETE','REUSED']:
                checks.append({'stage':stage,'manifest':str(p.relative_to(ROOT)),'status':m['status'],'hash_pass':ok});continue
            ok=ok and m['inner_assessment_count']==1 and m['split_audit']['outer_domain_rows_after_pruning']==0 and m['split_audit']['test_rows_after_pruning']==0
            ok=ok and all((p.parent/f).exists() and sha(p.parent/f)==s for f,s in m['artifact_sha256'].items())
            t=m['task'];outer=t['outer_fold']
            if outer in lock['corpus_sha256']:ok=ok and m['corpus_sha256']==lock['corpus_sha256'][outer]
            group=pairing.setdefault((taskname(t),m['seed']),{'base':set(),'history_head':set(),'stats':set(),'orders':{}})
            group['base'].add(m['base_initial_hash']);group['history_head'].add(m['shared_history_head_hash']);group['stats'].add(m['stats_sha256'])
            for r in csv.DictReader((p.parent/'training_order_hashes.csv').open(encoding='utf-8-sig')):group['orders'].setdefault(int(r['epoch']),set()).add(r['source_order_sha256'])
            metrics=list(csv.DictReader((p.parent/'metrics_by_battery.csv').open(encoding='utf-8-sig')));domains={}
            for r in metrics:domains.setdefault(r['dataset'],[]).append(float(r['mape_percent']))
            macro=float(np.mean([np.mean(v) for v in domains.values()]));saved=m['summary_row']['inner_holdout_mape_percent'];delta=abs(macro-saved)
            ok=ok and delta<1e-12 and set(domains)=={t['inner_holdout']}
            checks.append({'stage':stage,'manifest':str(p.relative_to(ROOT)),'status':m['status'],'hash_pass':ok,'recomputed_macro_mape':macro,'saved_macro_mape':saved,'macro_difference_pp':delta,'inner_datasets':sorted(domains)})
            if not ok:failures.append(str(p.relative_to(ROOT)))
    for (t,s),v in pairing.items():
        if any(len(v[k])!=1 for k in ['base','history_head','stats']) or any(len(z)!=1 for z in v['orders'].values()):failures.append(f'paired initialization/scaler/order mismatch: {t} seed{s}')
    repro=list(csv.DictReader((OUT/'BASELINE_REPRODUCTION.csv').open(encoding='utf-8-sig')))
    if len(repro)!=4 or any(float(r['absolute_difference_pp'])!=0 or r['same_best_epoch']!='True' or r['same_base_initial_hash']!='True' for r in repro):failures.append('baseline reproduction incomplete or failed')
    marker=OUT/'P3/COMPLETE.json'
    if not marker.exists():failures.append('P3 not complete')
    else:
        metadata=json.loads(marker.read_text())
        if metadata['checkpoint_blocks']:failures.append('P3 required checkpoints unavailable')
    figure_count=len(list((ROOT/'report/figures/n35').glob('*.png')))
    if figure_count<10:failures.append('fewer than 10 scientific PNG figures')
    if len(checks)!=224:failures.append('expected224 formal rows')
    if sum(r['status']=='COMPLETE' for r in checks)!=208:failures.append('expected208 actual new fits')
    if sum(r['status']=='REUSED' for r in checks)!=16:failures.append('expected16 reused P1 records')
    for path,expected_sha in (lock['code_sha256'] | lock['source_dependencies_sha256']).items():
        if sha(ROOT/path)!=expected_sha:failures.append('frozen code drift '+path)
    extensions=[]
    for namespace in ['P3_COMPLETION','P3_INTERVAL_RATE']:
        cp=OUT/namespace/'COMPLETE.json'
        if not cp.exists():failures.append('missing supplemental diagnostic '+namespace);continue
        m=json.loads(cp.read_text());ok=m['lock_sha256']==expected and m['forecast_fits']==0 and m['forecast_evaluations']==0
        ok=ok and all(sha(ROOT/p)==s for p,s in m['artifact_sha256'].items())
        script='complete_n35_diagnostics.py' if namespace=='P3_COMPLETION' else 'n35_interval_rate_probe.py'
        ok=ok and sha(ROOT/'scripts'/script)==m['script_sha256']
        extensions.append({'namespace':namespace,'pass':ok,'probe_rows':m['probe_rows']})
        if not ok:failures.append('supplemental diagnostic hash mismatch '+namespace)
    checkpoint_checks=json.loads((OUT/'P3_COMPLETION/CHECKPOINT_VERIFICATION.json').read_text())
    for r in checkpoint_checks:
        p=ROOT/r['checkpoint_path']
        if not p.exists() or sha(p)!=r['checkpoint_sha256']:failures.append('required selected state absent '+str(p))
    if len(checkpoint_checks)!=24:failures.append('expected24 selected states for P3')
    jwrite(OUT/'DELIVERY_AUDIT.json',{'status':'PASS' if not failures else 'FAIL','failures':failures,'formal_rows':len(checks),'figures':figure_count,'baseline_reproductions':len(repro),'checks':checks,'supplemental_diagnostics':extensions,'actual_selected_states':len(checkpoint_checks),'assessment_scope':'source-internal development; labels never enter forward; no OS-level label-read claim'})
    print(json.dumps({'audit':'PASS' if not failures else 'FAIL','formal_rows':len(checks),'figures':figure_count,'failures':failures}),flush=True)
    if failures:raise RuntimeError('delivery audit failed')

if __name__=='__main__':run()
