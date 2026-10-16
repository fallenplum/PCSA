"""Verify compact N44 mechanism delivery without mutating prior experiments."""
import json,subprocess
from pathlib import Path
import n44b_common as c

def main():
    root=c.ROOT;res=root/'results/n44_mechanism';report=root/'report/n44_mechanism'
    lock=json.loads((root/'configs/N44M_LOCK.json').read_text())
    done=json.loads((res/'DONE.json').read_text())
    assert done['status']=='COMPLETE' and done['exact_replays']==16
    assert c.sha(report/'N44_MECHANISM_REPORT.md')==done['report_sha256']
    assert c.sha(root/'configs/N44M_LOCK.json')==done['lock_sha256']
    assert c.sha(report/'PROTOCOL.md')==lock['protocol_sha256']
    for p,h in lock['source_code_sha256'].items():assert c.sha(root/p)==h
    for planned in lock['replays']:
        name=c.taskname(planned['task']);run=res/planned['cell']/name
        d=json.loads((run/'DONE.json').read_text());assert d['state_hash_exact_match']
        for p,h in d['artifact_sha256'].items():assert c.sha(run/p)==h,(run,p)
        check=json.loads((run/'REPLAY_VERIFICATION.json').read_text())
        assert check['selected_state_hash']==planned['selected_hash'] and check['source_val_max_abs_delta_pp']==0
        old=c.OUT/'diagnostic'/planned['cell']/name/'seed2024/manifest.json'
        assert c.sha(old)==planned['original_manifest_sha256']
    assert json.loads((report/'figures/QA.json').read_text())['status']=='PASS'
    def allowed(p):return p=='.gitattributes' or p=='configs/N44M_LOCK.json' or p.startswith(('report/n44_mechanism/','results/n44_mechanism/')) or (p.startswith('scripts/') and 'n44m' in p and p.endswith('.py'))
    changed=subprocess.check_output(['git','diff','--name-only',lock['parent_commit']],cwd=root,text=True).splitlines()
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=root,text=True).splitlines()
    assert all(allowed(p) for p in changed+untracked),(changed,untracked)
    paths=list(res.rglob('*'))+list(report.rglob('*'))+list(root.glob('scripts/*n44m*.py'))
    paths+=[root/'configs/N44M_LOCK.json',root/'.gitattributes']
    files=sorted(set(p for p in paths if p.is_file() and p.name!='DELIVERY_MANIFEST.json'))
    assert not any(p.suffix.lower() in ('.pt','.pth','.npz','.npy','.pkl','.safetensors') for p in files)
    assert not list(res.rglob('RUNNING.json'))
    entries={p.relative_to(root).as_posix():{'sha256':c.sha(p),'bytes':p.stat().st_size} for p in files}
    manifest={'status':'COMPLETE','parent_commit':lock['parent_commit'],
        'branch':subprocess.check_output(['git','branch','--show-current'],cwd=root,text=True).strip(),
        'exact_replays':16,'new_forecasting_architectures':0,'old_results_modified':False,
        'neural_checkpoints_included':False,'raw_data_included':False,
        'files':entries,'total_bytes':sum(x['bytes'] for x in entries.values())}
    c.jwrite(report/'DELIVERY_MANIFEST.json',manifest)
    print(json.dumps({'status':'COMPLETE','files':len(files),'bytes':manifest['total_bytes']}))

if __name__=='__main__':main()
