"""Package completed STOP evidence and enforce a new-files-only experiment boundary."""
import json,subprocess
import n44b_common as c

def main():
    root=c.ROOT;out=root/'results/n45';report=root/'report/n45'
    lock=json.loads((root/'configs/N45_RETRIEVAL_LOCK.json').read_text())
    gate=json.loads((out/'GATE_A_DECISION.json').read_text());done=json.loads((out/'GATE_A_DONE.json').read_text())
    assert gate['status']=='STOP' and done['gate_status']=='STOP' and not gate['gate_B_authorized_by_A']
    assert c.sha(report/'N45_RETRIEVAL_REPORT.md')==done['report_sha256']
    assert json.loads((out/'DELIVERY_QA.json').read_text())['status']=='PASS'
    for path,h in lock['source_code_sha256'].items():assert c.sha(root/path)==h
    for task in lock['tasks']:
        run=out/c.taskname(task);d=json.loads((run/'DONE.json').read_text());assert d['status']=='COMPLETE'
        for p,h in d['artifact_sha256'].items():assert c.sha(run/p)==h
    # Verify old N44M and N44 evidence against the committed parent; diff scope forbids changes.
    def allowed(p):return p in ('.gitattributes','.gitignore') or p.startswith(('results/n45/','report/n45/')) or (p.startswith('scripts/') and 'n45' in p and p.endswith('.py')) or (p.startswith('configs/N45') and p.endswith('.json'))
    changed=subprocess.check_output(['git','diff','--name-only',lock['parent_commit']],cwd=root,text=True).splitlines()
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=root,text=True).splitlines()
    assert all(allowed(p) for p in changed+untracked),(changed,untracked)
    files=list(out.rglob('*'))+list(report.rglob('*'))+list(root.glob('scripts/*n45*.py'))+list(root.glob('configs/N45*.json'))
    files+=[root/'.gitattributes',root/'.gitignore']
    files=sorted(set(p for p in files if p.is_file() and p.name!='DELIVERY_MANIFEST.json'))
    assert not any(p.suffix.lower() in ('.pt','.pth','.npz','.npy','.pkl','.safetensors') for p in files)
    assert not list(out.rglob('RUNNING.json'))
    entries={p.relative_to(root).as_posix():{'sha256':c.sha(p),'bytes':p.stat().st_size} for p in files}
    manifest={'status':'COMPLETE','gate_A':'STOP','gate_B_trained':False,'outer_run':False,
        'parent_commit':lock['parent_commit'],'branch':subprocess.check_output(['git','branch','--show-current'],cwd=root,text=True).strip(),
        'old_experiments_modified':False,'exact_successful_replays':4,'additional_failed_analysis_replay':1,
        'checkpoints_raw_data_or_third_party_papers_included':False,'files':entries,'bytes':sum(r['bytes'] for r in entries.values())}
    c.jwrite(report/'DELIVERY_MANIFEST.json',manifest)
    print(json.dumps({'status':'COMPLETE','gate_A':'STOP','files':len(files),'bytes':manifest['bytes']}))

if __name__=='__main__':main()
