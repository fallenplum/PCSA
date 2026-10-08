"""Independent stdlib M1 evidence audit; selected weights optional for handoff."""
import argparse, csv, hashlib, json, math, statistics, subprocess, zipfile
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/m1_selective_state_audit'; AUDIT=ROOT/'audit'

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,sort_keys=True)+'\n',encoding='utf-8')
def rows(p):
    with p.open(encoding='utf-8') as f: return list(csv.DictReader(f))
def mean(values): return statistics.fmean(values)
def close(a,b): assert math.isfinite(a) and abs(a-b)<1e-9,(a,b)
def ids_hash(ids): return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()
def snapshot():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(OUT.glob('P*/*/*/seed*/*'))
        if p.is_file() and p.suffix not in ('.pt','.tmp')}

def audit(evidence_only=False):
    config=read(ROOT/'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json'); p0=read(AUDIT/'M1_PREFLIGHT.json')
    assert config['status']=='LOCKED_BEFORE_TRAINING' and p0['status']=='PASS'
    assert p0['tests']==dict(tests=23,errors=0,failures=0,skipped=0)
    suite=ET.parse(AUDIT/'M1_TEST_RESULTS.xml').getroot().find('testsuite')
    assert int(suite.get('tests'))==23 and all(int(suite.get(k,'0'))==0 for k in ('errors','failures','skipped'))
    assert sha(ROOT/'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json')==p0['lock_sha256']
    for name,h in p0['source_sha256'].items(): assert sha(ROOT/name)==h,name
    source=read(AUDIT/'M1_EXECUTION_SOURCE_COMMIT.json')['head']
    done=read(OUT/'M1_COMPLETION.json'); decision=read(OUT/'M1_DECISION.json')
    assert done['status']=='COMPLETE' and done['formal_fits']==96
    assert done['source_sha256']==p0['source_sha256'] and done['lock_sha256']==p0['lock_sha256']
    manifests={}; scores={}; batteries={}; groups=defaultdict(list); epochs=0; wall=0; weights=[]
    expected={OUT/stage/v/f/f'seed{s}'/'COMPLETE.json' for stage in ('P0','P1')
        for v in config[stage+'_variants'] for f in config['folds'] for s in config['seeds']}
    assert set(OUT.glob('P*/*/*/seed*/COMPLETE.json'))==expected
    for marker_path in sorted(expected):
        run=marker_path.parent; marker=read(marker_path); m=read(run/'run_manifest.json')
        assert marker['status']==m['status']=='COMPLETE'
        assert m['scope']=='development_source_validation' and not m['outer_test_accessed']
        assert m['source_sha256']==p0['source_sha256'] and m['lock_sha256']==p0['lock_sha256'] and m['source_commit']==source
        assert m['lineage']==p0['lineage'][m['fold']]
        assert 'exception' not in m
        assert m['optimizer_protocol']=={k:config[k] for k in m['optimizer_protocol']}
        for name,h in marker['artifacts'].items(): assert sha(run/name)==h,str(run/name)
        if not evidence_only: assert sha(run/'selected_model.pt')==marker['selected_checkpoint_sha256']
        assert sha(marker_path)==done['complete_marker_sha256'][run.relative_to(ROOT).as_posix()]
        history=rows(run/'training_history.csv'); order=read(run/'training_order_hashes.json')
        assert len(history)==len(order)==m['epochs_ran']<=config['max_epochs']
        assert [int(h['epoch']) for h in history]==list(range(1,len(history)+1))
        assert all(math.isfinite(float(h[k])) for h in history for k in ('train_loss','source_val_mape_percent','train_epoch_seconds'))
        best=min(history,key=lambda h:float(h['source_val_mape_percent']))
        assert int(best['epoch'])==m['selected_epoch']
        bs=rows(run/'validation_per_battery.csv'); metrics=read(run/'validation_metrics.json')
        assert len({b['battery_id'] for b in bs})==len(bs)
        assert ids_hash(b['battery_id'] for b in bs)==m['lineage']['split_id_hashes']['val']
        assert all(b['dataset']!=m['fold'] and b['scope']==m['scope'] for b in bs)
        ds=defaultdict(list)
        for b in bs: ds[b['dataset']].append(float(b['mape_percent']))
        score=mean(mean(v) for v in ds.values()); close(score,metrics['dataset_macro_mape_percent'])
        close(score,float(best['source_val_mape_percent']))
        key=(m['stage'],m['variant'],m['fold'],m['seed']); scores[key]=score; batteries[key]=bs; manifests[key]=m
        groups[(m['fold'],m['seed'])].append((m,order))
        epochs+=m['epochs_ran']; wall+=m['train_wall_s']
        weights.append(dict(run=run.relative_to(ROOT).as_posix(),sha256=marker['selected_checkpoint_sha256'],locally_verified=not evidence_only))
    for group in groups.values():
        assert len(group)==8
        m0,o0=group[0]; common=min(len(o) for m,o in group)
        for m,o in group:
            assert m['shared_initial_sha256']==m0['shared_initial_sha256'] and m['lineage']==m0['lineage']
            assert m['optimizer_protocol']==m0['optimizer_protocol'] and o[:common]==o0[:common]
    gate_recomputed={}
    for stage in ('P0','P1'):
        gate=read(OUT/f'{stage}_GATE.json'); rules=config[stage+'_gate']; status=[]
        assert gate['integrity']['status']=='PASS'
        for c in gate['comparisons']:
            gains={(f,s):scores[(stage,c['baseline'],f,s)]-scores[(stage,c['candidate'],f,s)]
                for f in config['folds'] for s in config['seeds']}
            for pair in c['pairs']: close(pair['gain_pp'],gains[(pair['fold'],pair['seed'])])
            fg={f:mean(g for (ff,s),g in gains.items() if ff==f) for f in config['folds']}
            sg={str(s):mean(g for (f,ss),g in gains.items() if ss==s) for s in config['seeds']}
            for f in fg: close(fg[f],c['fold_gains_pp'][f])
            for s in sg: close(sg[s],c['seed_gains_pp'][s])
            macro=mean(fg.values()); close(macro,c['mean_gain_pp'])
            pos=sum(g>0 for g in gains.values()); assert pos==c['positive_pairs']
            checks={'mean_margin':macro>=rules['minimum_mean_gain_pp'],'positive_pairs':pos>=rules['minimum_positive_pairs'],
                'positive_seeds':sum(g>0 for g in sg.values())>=rules['minimum_positive_seed_means'],
                'positive_folds':sum(g>0 for g in fg.values())>=rules['minimum_positive_fold_means'],
                'worst_fold':-min(fg.values())<=rules['maximum_fold_mean_regression_pp']}
            assert checks==c['checks'] and all(checks.values())==c['pass']; status.append(c['pass'])
            # Independently verify equal-seed battery-first averaging too.
            for v in (c['candidate'],c['baseline']):
                for f in config['folds']:
                    bb=defaultdict(list)
                    for s in config['seeds']:
                        for b in batteries[(stage,v,f,s)]: bb[(b['battery_id'],b['dataset'])].append(float(b['mape_percent']))
                    dd=defaultdict(list)
                    for (bid,d),vv in bb.items(): assert len(vv)==3; dd[d].append(mean(vv))
                    close(mean(mean(vv) for vv in dd.values()),mean(scores[(stage,v,f,s)] for s in config['seeds']))
        gate_recomputed[stage]='PASS' if all(status) else 'NO_GO'
        assert gate['status']==gate_recomputed[stage]
    assert not all(v=='PASS' for v in gate_recomputed.values())
    assert not decision['P2_authorized'] and done['P2']=='NOT_RUN_UPSTREAM_GATE_FAILED'
    assert read(OUT/'P2_GATE.json')['status']=='NOT_RUN_UPSTREAM_GATE_FAILED'
    assert not list((OUT/'P2').glob('**/run_manifest.json'))
    process=read(AUDIT/'M1_PROCESS_STATUS.json')
    assert process['status']=='EXIT_ZERO' and process['attempts'][-1]['exit_code']==0
    sm=ROOT/'results/m1_state_audit_smoke/R2_NO_SSM/HUST/seed2024'
    smoke=read(sm/'run_manifest.json')
    assert smoke['status']=='SMOKE_ONLY' and smoke['epochs_ran']==1 and len(rows(sm/'training_history.csv'))==1
    assert not list((ROOT/'results/m1_state_audit_smoke').rglob('COMPLETE.json'))
    coverage={}
    for f in config['folds']: coverage[f]=len(batteries[('P0','R2_SPLIT',f,2024)])
    unique={b['battery_id'] for f in config['folds'] for b in batteries[('P0','R2_SPLIT',f,2024)]}
    result={'status':'PASS','verified_formal_fits':96,'P0':gate_recomputed['P0'],'P1':gate_recomputed['P1'],
        'P2':'NOT_RUN_UPSTREAM_GATE_FAILED','mode':'EVIDENCE_ONLY_WEIGHTS_NOT_VERIFIED' if evidence_only else 'FULL_LOCAL_SELECTED_WEIGHTS',
        'source_commit':source,'total_epochs':epochs,'training_loop_wall_s':wall,'paired_groups_cross_stage':len(groups),
        'unique_validation_batteries':len(unique),'fold_validation_counts':coverage,'fold_battery_appearances':sum(coverage.values()),
        'successful_runner_exit':True,'smoke_isolated_one_epoch':True,'all_frozen_gates_independently_recomputed':True,
        'outer_test':'SEALED_NOT_RUN','weights':weights}
    if not evidence_only: write(AUDIT/'M1_FINAL_ARTIFACT_AUDIT.json',result)
    return result

def package():
    audit(False); paths=set()
    for p in (ROOT/'audit').glob('M1_*'):
        if p.is_file(): paths.add(p)
    for directory in (OUT,ROOT/'results/m1_state_audit_smoke',ROOT/'report/figures/m1_selective_state_audit'):
        paths.update(p for p in directory.rglob('*') if p.is_file() and p.suffix not in ('.pt','.tmp','.pyc'))
    for pattern in ('scripts/*m1*.py','src/models/m1_state_audit/*.py','tests/test_m1_state_audit.py','report/M1_*',
        'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json','THIRD_PARTY_M1.md','licenses/MAMBA_APACHE_2_0.txt','.gitattributes','.gitignore'):
        paths.update(p for p in ROOT.glob(pattern) if p.is_file())
    for name in read(AUDIT/'M1_PREFLIGHT.json')['source_sha256']: paths.add(ROOT/name)
    paths.update((ROOT/'src/models/n1_history_query/__init__.py',ROOT/'src/models/m0_anchored_mamba2/__init__.py',ROOT/'configs/M0_ANCHORED_MAMBA2_LOCK.json'))
    # Exact copy of the successful serial log is tracked as M1 audit evidence.
    paths.add(ROOT/'audit/M1_FORMAL_RUN.log')
    entries={p.relative_to(ROOT).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(paths)}
    assert all(not n.startswith(('data/','cache/','.ssh/')) and Path(n).suffix not in ('.pt','.npz','.npy') for n in entries)
    manifest={'status':'LIGHTWEIGHT_EVIDENCE_PACKAGE','files':entries,'weights':'LOCAL_ONLY_NOT_INCLUDED',
        'data':'external read-only canonical corpus','standalone_command':'python scripts/verify_m1_delivery.py --evidence-only',
        'git_head_at_packaging':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    dest=ROOT/'deliverables/M1_Selective_State_Necessity_and_Degradation_Information_Audit_20261008.zip'
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in entries: z.write(ROOT/n,n)
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist())==len(entries)+1
        for n,e in entries.items(): assert len(z.read(n))==e['bytes'] and hashlib.sha256(z.read(n)).hexdigest()==e['sha256']
    info={'status':'PASS','zip_path':str(dest),'zip_sha256':sha(dest),'bytes':dest.stat().st_size,'entry_count':len(entries)+1,
        'all_entries_reopened_hash_verified':True,'git_head_at_packaging':manifest['git_head_at_packaging']}
    write(dest.with_suffix('.verification.json'),info); print(json.dumps(info))

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--evidence-only',action='store_true'); parser.add_argument('--package',action='store_true')
    parser.add_argument('--snapshot',action='store_true'); parser.add_argument('--verify-resume',action='store_true'); args=parser.parse_args()
    if args.snapshot: write(AUDIT/'M1_RESUME_BEFORE_SNAPSHOT.json',snapshot()); return
    if args.verify_resume:
        before=read(AUDIT/'M1_RESUME_BEFORE_SNAPSHOT.json'); assert before==snapshot()
        write(AUDIT/'M1_RESUME_REPLAY_AUDIT.json',{'status':'PASS','completed_fit_files_unchanged':len(before),
            'command':'python scripts/run_m1_state_audit.py --stage pipeline --resume','formal_training_repeated':False}); return
    if args.package: package(); return
    result=audit(args.evidence_only); print(json.dumps({k:v for k,v in result.items() if k!='weights'}))
if __name__=='__main__': main()
