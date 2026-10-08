"""Independent standard-library M2 evidence verifier and portable package.

Evidence-only mode needs neither torch nor canonical data nor selected weights.
It independently recomputes metrics, paired gates and unique-battery votes.
"""
import argparse,csv,hashlib,json,math,os,statistics,subprocess,zipfile
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/m2_trend_horizon_transfer';AUDIT=ROOT/'audit'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def rows(p):
    with p.open(encoding='utf-8') as f: return list(csv.DictReader(f))
def csv_write(p,rs):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def mean(xs): return statistics.fmean(xs)
def local_path(value):
    if os.name=='nt' and value.startswith('/mnt/'):
        return Path(value[5]+':/'+value[7:])
    return Path(value)
def close(a,b): assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-9,(a,b)
def cell(v,f,s): return OUT/('BASELINES' if v in ('B0','R2_DIRECT_CONTEXT') else ('M20' if s==2024 else 'M21'))/v/f/f'seed{s}'
def snapshot():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(OUT.glob('*/*/*/seed*/*')) if p.is_file() and p.suffix not in ('.pt','.tmp')}

def audit(evidence_only=False,require_exit=True):
    config=read(ROOT/'configs/M2_TREND_HORIZON_TRANSFER_LOCK.json');pre=read(AUDIT/'M2_PREFLIGHT.json');done=read(OUT/'M2_COMPLETION.json');decision=read(OUT/'M2_DECISION.json')
    assert config['status']=='LOCKED_BEFORE_TRAINING' and pre['status']=='PASS' and done['status']=='COMPLETE'
    assert pre['tests']==dict(tests=16,errors=0,failures=0,skipped=0)
    suite=ET.parse(AUDIT/'M2_TEST_RESULTS.xml').getroot().find('testsuite')
    assert int(suite.get('tests'))==16 and all(int(suite.get(k,'0'))==0 for k in ('errors','failures','skipped'))
    assert sha(ROOT/'configs/M2_TREND_HORIZON_TRANSFER_LOCK.json')==pre['lock_sha256']==done['lock_sha256']
    assert pre['source_sha256']==done['source_sha256']
    for name,h in pre['source_sha256'].items(): assert sha(ROOT/name)==h,name
    execution=read(AUDIT/'M2_EXECUTION_SOURCE_COMMIT.json');assert execution['before_new_formal_fits']
    recovery=read(AUDIT/'M2_AMP_NUMERICAL_RECOVERY.json') if (AUDIT/'M2_AMP_NUMERICAL_RECOVERY.json').exists() else None
    if recovery:
        assert recovery['status']=='RECOVERED_FORMAL_COMPLETE'
        assert not recovery['validation_metrics_used_to_choose_scale'] and not recovery['network_loss_optimizer_trend_windows_budgets_gates_changed']
        assert recovery['all_other_checkpoint_fields_exactly_preserved'] and recovery['growth_tracker_reset']
        assert recovery['scale_after']==recovery['scale_before']*recovery['configured_backoff_factor']**recovery['backoff_steps']
        assert recovery['configured_backoff_factor']==.5 and not recovery['original_probe']['all_batches_finite'] and recovery['reduced_probe']['all_batches_finite']
        assert recovery['scientific_source_sha256']==pre['source_sha256'] and recovery['lock_sha256']==pre['lock_sha256']
        assert sha(ROOT/'scripts/recover_m2_amp.py')==recovery['recovery_script_sha256']
        assert sha(ROOT/recovery['run']/'COMPLETE.json')==recovery['completed_marker_sha256']
        if not evidence_only:
            assert sha(ROOT/recovery['checkpoint_backup'])==recovery['checkpoint_before_sha256']
            assert sha(ROOT/recovery['run']/'resume.pt')==recovery['final_resume_sha256']
    if not evidence_only:
        for name,h in {**pre['source_sha256'],'configs/M2_TREND_HORIZON_TRANSFER_LOCK.json':pre['lock_sha256']}.items():
            blob=subprocess.check_output(['git','show',execution['head']+':'+name],cwd=ROOT)
            assert hashlib.sha256(blob).hexdigest()==h,('execution commit differs from scientific source',name)
    seeds=[2024,42,3407] if done['new_formal_fits']==36 else [2024]
    assert done['new_formal_fits'] in (12,36) and done['reused_baseline_cells']==8*len(seeds)
    expected={cell(v,f,s)/'COMPLETE.json' for s in seeds for f in config['folds'] for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')}
    assert set(OUT.glob('*/*/*/seed*/COMPLETE.json'))==expected
    data={};scores={};manifests={};orders={};epochs=0;weights=[];wall=0
    for mp in sorted(expected):
        run=mp.parent;m=read(run/'run_manifest.json');mark=read(mp);key=(m['variant'],m['fold'],m['seed'])
        assert m['status']==mark['status'] and m['status'] in ('COMPLETE','REUSED_BASELINE')
        assert m['source_commit']==execution['head'] and m['source_sha256']==pre['source_sha256'] and m['lock_sha256']==pre['lock_sha256']
        assert m['lineage']==pre['lineage'][m['fold']] and not m['outer_test_accessed'] and m['scope']=='development_source_validation'
        assert m['optimizer_protocol']=={k:config[k] for k in m['optimizer_protocol']}
        if 'exception' in m:
            assert recovery and recovery['run']==run.relative_to(ROOT).as_posix()
            assert m['exception']=="RuntimeError('NONFINITE_GRADIENT epoch=10')"
        for n,h in mark['artifacts'].items(): assert sha(run/n)==h,str(run/n)
        assert sha(mp)==done['complete_marker_sha256'][run.relative_to(ROOT).as_posix()]
        if m['status']=='REUSED_BASELINE':
            original=read(run/'original_run_manifest.json');original_mark=read(run/'original_complete.json')
            assert original['status']==original_mark['status']=='COMPLETE'
            assert sha(run/'original_complete.json')==m['original_complete_sha256']
            assert sha(run/'original_run_manifest.json')==original_mark['artifacts']['run_manifest.json']
            assert original['source_sha256']==m['original_source_sha256'] and original['source_commit']==m['original_source_commit']
            assert original['lock_sha256']==m['original_lock_sha256'] and original['initial_full_state_sha256']==m['initial_backbone_sha256']
            assert m['original_lock_sha256']==sha(ROOT/'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json')
            for name,h in original['source_sha256'].items(): assert pre['source_sha256'][name]==h
            for k in ('lineage','optimizer_protocol','selected_epoch','epochs_ran','active_trainable_parameters'):
                assert original[k]==m[k]
            for n in ('training_history.csv','training_order_hashes.json','validation_per_battery.csv','validation_metrics.json'):
                assert sha(run/n)==original_mark['artifacts'][n]
            assert mark['selected_checkpoint_sha256']==original_mark['selected_checkpoint_sha256']
            reuse=read(run/'reuse_audit.json');assert reuse['status']=='PASS' and reuse['no_new_fit']
            assert reuse['absolute_metric_tolerance']==config['baseline_replay_absolute_metric_tolerance']
            assert reuse['maximum_absolute_metric_difference']<=config['baseline_replay_absolute_metric_tolerance']
            assert {k:v for k,v in original['environment'].items() if k!='CC'}=={k:v for k,v in pre['environment'].items() if k!='CC'}
            weight=local_path(m['original_run'])/'selected_model.pt'
        else:
            assert m['variant'] in ('B1','B2','B3') and m['environment']==pre['environment']
            assert m['started_at']>=execution['recorded_at_epoch']
            assert m['correction_rng_policy']==config['correction']['rng']
            epochs+=m['epochs_ran'];wall+=m['train_wall_s'];weight=run/'selected_model.pt'
        if not evidence_only: assert sha(weight)==mark['selected_checkpoint_sha256']
        weights.append({'run':run.relative_to(ROOT).as_posix(),'sha256':mark['selected_checkpoint_sha256'],'verified_locally':not evidence_only})
        history=rows(run/'training_history.csv');order=read(run/'training_order_hashes.json')
        assert len(history)==len(order)==m['epochs_ran']<=config['max_epochs']
        assert [int(h['epoch']) for h in history]==list(range(1,len(history)+1))
        assert all(math.isfinite(float(h[k])) for h in history for k in ('train_loss','source_val_mape_percent','train_epoch_seconds'))
        best=min(history,key=lambda h:float(h['source_val_mape_percent']));assert int(best['epoch'])==m['selected_epoch']
        bs=rows(run/'validation_per_battery.csv');metrics=read(run/'validation_metrics.json')
        assert len({b['battery_id'] for b in bs})==len(bs)
        bidsha=hashlib.sha256('\n'.join(sorted(b['battery_id'] for b in bs)).encode()).hexdigest()
        assert bidsha==m['lineage']['split_id_hashes']['val']
        assert all(b['dataset']!=m['fold'] and b['scope']==m['scope'] for b in bs)
        domain=defaultdict(list)
        for b in bs: domain[b['dataset']].append(b)
        risks={d:mean(float(b['mape_percent']) for b in bb) for d,bb in domain.items()}
        score=mean(risks.values());close(score,metrics['dataset_macro_mape_percent']);close(score,float(best['source_val_mape_percent']))
        for d in risks: close(risks[d],metrics['per_domain_mape_percent'][d])
        close(statistics.pstdev(risks.values()),metrics['source_domain_risk_std_percent']);close(max(risks.values()),metrics['source_domain_risk_max_percent'])
        for k in ('mae','rmse','signed_bias','relative_bias_percent','h50_mape_percent','h100_mape_percent','h200_mape_percent','h400_mape_percent','long_mape_percent'):
            available={d:[float(b[k]) for b in bb if b[k]!=''] for d,bb in domain.items()};rr=[mean(v) for v in available.values() if v]
            if rr: close(mean(rr),metrics[k])
            else: assert metrics[k] is None
            assert sum(map(len,available.values()))==metrics[k+'_battery_support']
        data[key]=bs;scores[key]=score;manifests[key]=m;orders[key]=order
    for s in seeds:
        for f in config['folds']:
            keys=[(v,f,s) for v in ('B0','B1','B2','B3','R2_DIRECT_CONTEXT')];first=manifests[keys[0]];common=min(len(orders[k]) for k in keys)
            for k in keys:
                assert manifests[k]['shared_initial_sha256']==first['shared_initial_sha256']
                assert manifests[k]['initial_backbone_sha256']==first['initial_backbone_sha256']
                assert orders[k][:common]==orders[keys[0]][:common]
            assert len({manifests[k]['correction_initial_sha256'] for k in keys[1:4]})==1
    recomputed={}
    for stage,ss in (('M20',[2024]),('M21',seeds)):
        if stage=='M21' and len(seeds)==1: break
        gate=read(OUT/f'{stage}_GATE.json');rules=config[stage+'_gate'];passes=[];tol=rules['tie_tolerance_pp']
        assert gate['integrity']['status']=='PASS' and len(gate['comparisons'])==2
        for c,(candidate,baseline,margin) in zip(gate['comparisons'],rules['comparisons']):
            assert c['candidate']==candidate and c['baseline']==baseline and c['required_mean_gain_pp']==margin
            gains={(f,s):scores[(baseline,f,s)]-scores[(candidate,f,s)] for s in ss for f in config['folds']}
            fg={f:mean(v for (ff,s),v in gains.items() if ff==f) for f in config['folds']};sg={str(s):mean(v for (f,sss),v in gains.items() if sss==s) for s in ss}
            for p in c['pairs']: close(p['gain_pp'],gains[(p['fold'],p['seed'])])
            assert c['pair_count']==len(gains) and c['positive_pairs']==sum(v>tol for v in gains.values())
            for f in fg: close(fg[f],c['fold_gains_pp'][f])
            for s in sg: close(sg[s],c['seed_gains_pp'][s])
            macro=mean(fg.values());close(macro,c['mean_gain_pp']);close(max(0,-min(fg.values())),c['worst_fold_regression_pp'])
            bg=defaultdict(list);domains={}
            for s in ss:
                for f in config['folds']:
                    aa={b['battery_id']:b for b in data[(candidate,f,s)]};bb={b['battery_id']:b for b in data[(baseline,f,s)]};assert aa.keys()==bb.keys()
                    for bid in aa:
                        assert aa[bid]['dataset']==bb[bid]['dataset'];domains[bid]=aa[bid]['dataset']
                        bg[bid].append(float(bb[bid]['mape_percent'])-float(aa[bid]['mape_percent']))
            unique={bid:mean(v) for bid,v in bg.items()};values=list(unique.values());ratio=sum(v>tol for v in values)/len(values);median=statistics.median(values)
            u=c['unique_battery'];assert u['unique_batteries']==len(values) and u['improved']==sum(v>tol for v in values) and u['regressed']==sum(v<-tol for v in values)
            close(ratio,u['improvement_ratio']);close(median,u['median_gain_pp']);close(mean(values),u['mean_battery_gain_pp'])
            for r in rows(OUT/f'{stage}_{candidate}_vs_{baseline}_UNIQUE_BATTERY_GAINS.csv'):
                close(float(r['gain_pp']),unique[r['battery_id']]);assert int(r['appearances'])==len(bg[r['battery_id']]) and r['dataset']==domains[r['battery_id']]
            checks={'mean_margin':macro>=margin,'positive_folds':sum(v>tol for v in fg.values())>=rules['minimum_positive_fold_means'],
                'worst_fold':max(0,-min(fg.values()))<=rules['maximum_fold_mean_regression_pp'],'unique_battery_improvement_ratio':ratio>=rules['minimum_unique_battery_improvement_ratio'],
                'unique_battery_median_positive':median>rules['minimum_unique_battery_median_gain_exclusive_pp']}
            if stage=='M21': checks.update(positive_pairs=sum(v>tol for v in gains.values())>=rules['minimum_positive_pairs'],positive_seeds=sum(v>tol for v in sg.values())>=rules['minimum_positive_seed_means'])
            assert checks==c['checks'] and all(checks.values())==c['pass'];passes.append(c['pass'])
        recomputed[stage]='PASS' if all(passes) else 'NO_GO';assert recomputed[stage]==gate['status']==done[stage]
    assert decision['M21_authorized']==(recomputed['M20']=='PASS')
    if len(seeds)==1:
        assert recomputed['M20']=='NO_GO' and done['M21']==decision['M21_gate']['status']=='NOT_RUN_UPSTREAM_GATE_FAILED'
        assert not list((OUT/'M21').glob('**/run_manifest.json'))
    else: assert recomputed['M20']=='PASS' and recomputed['M21']==decision['M21_gate']['status']
    if require_exit:
        process=read(AUDIT/'M2_PROCESS_STATUS.json');assert process['status']=='EXIT_ZERO' and process['attempts'][-1]['exit_code']==0
    smoke=ROOT/'results/m2_trend_horizon_smoke/B2/HUST/seed2024'
    m=read(smoke/'run_manifest.json');assert m['status']=='SMOKE_ONLY' and m['epochs_ran']==1
    assert m['source_sha256']==pre['source_sha256'] and m['lock_sha256']==pre['lock_sha256'] and m['source_commit']==execution['head']
    assert not list((ROOT/'results/m2_trend_horizon_smoke').rglob('COMPLETE.json'))
    unique={b['battery_id'] for f in config['folds'] for b in data[('B0',f,2024)]}
    result={'status':'PASS','mode':'EVIDENCE_ONLY_WEIGHTS_NOT_VERIFIED' if evidence_only else 'FULL_LOCAL_SELECTED_WEIGHTS',
        'new_formal_fits':done['new_formal_fits'],'reused_baseline_cells':done['reused_baseline_cells'],'new_training_epochs':epochs,'new_training_loop_wall_s':wall,
        'unique_validation_batteries':len(unique),'fold_validation_counts':{f:len(data[('B0',f,2024)]) for f in config['folds']},
        'frozen_gates_independently_recomputed':recomputed,'outer_test':'SEALED_NOT_RUN','source_commit':execution['head'],'weights':weights}
    result['AMP_recovery']='RECOVERED_FORMAL_COMPLETE' if recovery else 'NOT_NEEDED'
    if not evidence_only: write(AUDIT/'M2_FINAL_ARTIFACT_AUDIT.json',result)
    return result

def package():
    audit(False);paths=set()
    assert read(ROOT/'report/figures/m2_trend_horizon_transfer/QA.json')['status']=='PASS'
    assert read(AUDIT/'M2_DATA_AND_DEPENDENCY_IMMUTABILITY.json')['status']=='PASS'
    assert read(AUDIT/'M2_RESUME_REPLAY_AUDIT.json')['status']=='PASS'
    for p in AUDIT.glob('M2_*'):
        if p.is_file(): paths.add(p)
    for directory in (OUT,ROOT/'results/m2_trend_horizon_smoke',ROOT/'report/figures/m2_trend_horizon_transfer'):
        paths.update(p for p in directory.rglob('*') if p.is_file() and p.suffix not in ('.pt','.tmp','.pyc'))
    for directory in (ROOT/'results/m2_initial_smoke_before_replay_tolerance',ROOT/'results/m2_smoke_before_metadata_correction',ROOT/'results/m2_initial_baseline_reuse_before_tolerance'):
        paths.update(p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.json','.csv'))
    for pattern in ('scripts/*m2*.py','src/models/m2_trend_horizon/*.py','tests/test_m2_trend_horizon.py','report/M2_*','configs/M2_TREND_HORIZON_TRANSFER_LOCK.json',
        'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json','configs/M0_ANCHORED_MAMBA2_LOCK.json','THIRD_PARTY_M1.md','licenses/MAMBA_APACHE_2_0.txt','.gitattributes','.gitignore'):
        paths.update(p for p in ROOT.glob(pattern) if p.is_file())
    for n in read(AUDIT/'M2_PREFLIGHT.json')['source_sha256']: paths.add(ROOT/n)
    paths.update(ROOT/n for n in ('src/models/n1_history_query/__init__.py','src/models/m0_anchored_mamba2/__init__.py','audit/M1_PREFLIGHT.json','audit/M0_LOCAL_COMPILER_HEADERS.json'))
    entries={p.relative_to(ROOT).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(paths)}
    assert all(not n.startswith(('data/','cache/','.ssh/')) and Path(n).suffix not in ('.pt','.npz','.npy') for n in entries)
    manifest={'status':'LIGHTWEIGHT_EVIDENCE_PACKAGE','files':entries,'weights':'LOCAL_ONLY_NOT_INCLUDED','data':'external read-only canonical corpus',
        'standalone_command':'python -I scripts/verify_m2_delivery.py --evidence-only','git_head_at_packaging':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    dest=ROOT/'deliverables/M2_Anchored_Mamba2_Trend_Horizon_Correction_Transfer_20261008.zip';dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in entries: z.write(ROOT/n,n)
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist())==len(entries)+1
        for n,e in entries.items(): assert len(z.read(n))==e['bytes'] and hashlib.sha256(z.read(n)).hexdigest()==e['sha256']
    info={'status':'PASS','zip_sha256':sha(dest),'bytes':dest.stat().st_size,'entry_count':len(entries)+1,'zip_path':str(dest),'all_entries_reopened_hash_verified':True}
    write(dest.with_suffix('.verification.json'),info);print(json.dumps(info))
def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence-only',action='store_true');p.add_argument('--package',action='store_true');p.add_argument('--snapshot',action='store_true');p.add_argument('--verify-resume',action='store_true');args=p.parse_args()
    if args.snapshot: write(AUDIT/'M2_RESUME_BEFORE_SNAPSHOT.json',snapshot());return
    if args.verify_resume:
        before=read(AUDIT/'M2_RESUME_BEFORE_SNAPSHOT.json');assert before==snapshot()
        write(AUDIT/'M2_RESUME_REPLAY_AUDIT.json',{'status':'PASS','completed_cell_files_unchanged':len(before),'new_training_repeated':False});return
    if args.package: package();return
    r=audit(args.evidence_only);print(json.dumps({k:v for k,v in r.items() if k!='weights'}))
if __name__=='__main__':main()
