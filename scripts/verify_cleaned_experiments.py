"""Verify retained N44/N45 evidence, recognizing explicitly retired invalid artifacts."""
import csv,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/cleanup';PARENT='c0c03a1f9ee4951080e4b5cceb727f361e783256'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def replacement(path):
    if path.startswith('results/n7r/'):return 'results/n7rr/'
    if path.startswith('results/n34_batch/'):return 'results/n34_batch/V4_REPAIRED_PROTOCOL/'
    if 'HORIZON_RESULTS_INVALID_SUPPLEMENTAL' in path:return 'results/n39/HORIZON_RESULTS.csv and corrected_horizons/'
    if path.startswith('results/n45/'):
        if path=='results/n45/ALL_SIMILARITY_CORRELATIONS.csv':return 'results/n45/VALID_SIMILARITY_CORRELATIONS.csv'
        task=path.split('/')[2]
        return 'results/n45/diagnostics_corrected/'+task+'/'
    return 'Archive tag / no valid replacement required for temporary artifact'

def main():
    plan=json.loads((OUT/'SEALED_CLEANUP_PLAN.json').read_text());known={}
    tracked=set(subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only',PARENT],text=True).splitlines())
    for r in plan['delete_files']:
        p=Path(r['path'])
        if not p.is_relative_to(ROOT):continue
        name=p.relative_to(ROOT).as_posix()
        if name in tracked:
            assert not p.exists();known[name]={**r,'replacement':replacement(name)}
    rows=[{'removed_path':name,'sha256':r['sha256'],'bytes':r['bytes'],'reason':r['reason'],
        'replacement':r['replacement'],'original_commit':PARENT} for name,r in sorted(known.items())]
    with (OUT/'REMOVED_INVALID_ARTIFACTS.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    counts={'retained_artifact_hashes':0,'explicit_retired_artifact_references':0}
    for receipt in [ROOT/'report/n45/DELIVERY_MANIFEST.json',ROOT/'report/n44_mechanism/DELIVERY_MANIFEST.json']:
        for name,r in json.loads(receipt.read_text())['files'].items():
            if name in ('.gitignore','.gitattributes'):continue
            p=ROOT/name
            if p.exists():assert sha(p)==r['sha256'],name;counts['retained_artifact_hashes']+=1
            else:assert name in known and known[name]['sha256']==r['sha256'],name;counts['explicit_retired_artifact_references']+=1
    for run in (ROOT/'results/n45').glob('outer_*'):
        d=json.loads((run/'DONE.json').read_text())
        for name,h in d['artifact_sha256'].items():
            p=run/name;rel=p.relative_to(ROOT).as_posix()
            if p.exists():assert sha(p)==h,p
            else:assert rel in known and known[rel]['sha256']==h,rel
    assert json.loads((ROOT/'results/n45/GATE_A_DECISION.json').read_text())['status']=='STOP'
    for p in (ROOT/'results/n45/diagnostics_corrected').rglob('*.csv'):assert p.stat().st_size>0
    result={'status':'PASS',**counts,'retired_tracked_files':len(known),'N45_gate_unchanged':'STOP',
        'historical_manifest_semantics':'Original pre-cleanup manifests are immutable historical receipts; retired invalid payloads are explicitly mapped, not silently reclassified as valid.',
        'exact_old_checkout':'Use archived tags or original N45 commit to run old byte-for-byte delivery validators.'}
    (OUT/'CLEANED_EVIDENCE_QA.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
