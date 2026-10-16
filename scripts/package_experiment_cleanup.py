"""Make the cleanup delivery manifest after retention and evidence checks pass."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/cleanup'

def main():
    retention=json.loads((OUT/'RETENTION_AFTER.json').read_text())
    assert retention['status']=='PASS_WITH_BLOCKED_CACHE'
    assert json.loads((OUT/'CLEANED_EVIDENCE_QA.json').read_text())['status']=='PASS'
    assert json.loads((OUT/'REMOTE_BRANCH_CLEANUP.json').read_text())['status']=='COMPLETE'
    plan=json.loads((OUT/'SEALED_CLEANUP_PLAN.json').read_text())
    tracked=set(subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only',plan['parent_commit']],text=True).splitlines())
    deleted={Path(r['path']).relative_to(ROOT).as_posix() for r in plan['delete_files'] if Path(r['path']).is_relative_to(ROOT)}&tracked
    changed=subprocess.check_output(['git','-C',str(ROOT),'diff','--name-only',plan['parent_commit']],text=True).splitlines()
    assert all(p in deleted or p in ('.gitattributes','.gitignore','EXPERIMENTS_INDEX.md') or p.startswith(('report/cleanup/','scripts/')) for p in changed),changed
    files=list(OUT.rglob('*'))+list(ROOT.glob('scripts/*cleanup*.py'))+list(ROOT.glob('scripts/*cleanup*.ps1'))
    files+=[ROOT/'scripts/verify_cleaned_experiments.py',ROOT/'EXPERIMENTS_INDEX.md',ROOT/'.gitattributes']
    files=sorted(set(p for p in files if p.is_file() and p.name!='DELIVERY_MANIFEST.json'))
    entries={p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}
    manifest={'status':'COMPLETE_WITH_MANUAL_CACHE_STEP','parent_N45_commit':plan['parent_commit'],'branch':'codex/cleanup-experiment-artifacts',
        'remaining_manual_cache_paths':retention['blocked_paths'],
        'removed_parent_paths':sorted(deleted),'files':entries,'old_results_reclassified_as_valid':False,
        'raw_data_or_model_weights_in_delivery':False,'total_bytes':sum(r['bytes'] for r in entries.values())}
    (OUT/'DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'files':len(entries),'removed_parent_paths':len(deleted),'bytes':manifest['total_bytes']}))

if __name__=='__main__':main()
