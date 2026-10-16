"""Drop only unused local branches whose exact tip is retained by an archive tag."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/cleanup'

def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True)

def main():
    plan=json.loads((OUT/'SEALED_CLEANUP_PLAN.json').read_text());archive=json.loads((OUT/'REMOTE_ARCHIVE_RECEIPT.json').read_text())
    assert json.loads((OUT/'REMOTE_BRANCH_CLEANUP.json').read_text())['status']=='COMPLETE'
    tags=archive['local_tags'];heads={line.split()[0]:line.split()[1] for line in git('for-each-ref','--format=%(refname:short) %(objectname)','refs/heads').splitlines()}
    in_use={line.removeprefix('branch refs/heads/') for line in git('worktree','list','--porcelain').splitlines() if line.startswith('branch refs/heads/')}
    protected={r['branch'] for r in plan['remote_branches'] if r['action']=='keep'}|{'main','codex/cleanup-experiment-artifacts'}
    removed=[];kept=[]
    for row in plan['local_branches']:
        name=row['branch'];h=row['sha']
        if name not in heads:continue
        assert heads[name]==h,(name,heads[name],h)
        if name in protected or name in in_use or h not in tags.values():kept.append(name);continue
        exact=[t for t,x in tags.items() if x==h];assert any(git('rev-parse','refs/tags/'+t).strip()==h for t in exact)
        git('branch','-D',name);removed.append({'branch':name,'sha':h,'archive_tags':exact})
    # Only prune the registration for an already missing old N3 worktree, not its branch history.
    git('worktree','prune')
    # Remove the temporary local tag generated from the remote HEAD shorthand, not a branch.
    mistaken='archive/2026-10-16/pcsa'
    probe=subprocess.run(['git','-C',str(ROOT),'show-ref','--verify','--quiet','refs/tags/'+mistaken])
    if probe.returncode==0:git('tag','-d',mistaken)
    receipt={'status':'COMPLETE','removed':removed,'retained_in_use_or_protected':kept,'exact_archive_tags_preserved':True}
    (OUT/'LOCAL_BRANCH_CLEANUP.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps({'removed_local_branches':len(removed),'kept':len(kept)}),flush=True)

if __name__=='__main__':main()
