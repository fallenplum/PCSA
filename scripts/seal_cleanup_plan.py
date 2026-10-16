"""Seal per-file hashes and remove any targets passing through reparse points."""
import json,stat,subprocess,collections
from pathlib import Path
from plan_experiment_cleanup import ROOT,BASE,OUT,sha,has_reparse_ancestor

def main():
    p=OUT/'CLEANUP_PLAN.json';plan=json.loads(p.read_text());removed=[];deletes=[];moves=[]
    for group,rows in [('delete',plan['delete_files']),('move',plan['preserve_moves'])]:
        for i,row in enumerate(rows):
            path=Path(row['path'] if group=='delete' else row['source'])
            assert path.is_relative_to(BASE) and path!=BASE
            if has_reparse_ancestor(path):removed.append({'path':str(path),'reason':'Reparse ancestor, protected target'});continue
            s=path.stat();assert stat.S_ISREG(s.st_mode) and s.st_size==row['bytes'],path
            row['sha256']=sha(path)
            if group=='move':
                dest=Path(row['destination']);assert dest.is_relative_to(BASE/'_local_research_assets') and not dest.exists()
                moves.append(row)
            else:
                assert not any(part in ('.git','.ssh','.codex','.agents','.aws') for part in path.relative_to(BASE).parts)
                assert not ('outputs' in path.parts and 'checkpoints' in path.parts and 'runtime_benchmark' not in str(path) and 'invalid' not in str(path) and 'failed' not in str(path))
                deletes.append(row)
            if (i+1)%1000==0:print(json.dumps({'hashed':group,'files':i+1}),flush=True)
    plan['delete_files']=deletes;plan['preserve_moves']=moves;plan['protected_reparse_paths']=removed
    plan['sealed']=True;plan['delete_bytes']=sum(r['bytes'] for r in deletes);plan['move_bytes']=sum(r['bytes'] for r in moves)
    plan['deletion_rule_source_sha256']=sha(ROOT/'scripts/plan_experiment_cleanup.py')
    (OUT/'SEALED_CLEANUP_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({'sealed':True,'files_to_delete':len(deletes),'delete_GiB':plan['delete_bytes']/1024**3,
        'preserved_unique_files':len(moves),'move_GiB':plan['move_bytes']/1024**3,'reparse_paths_protected':len(removed)}))

if __name__=='__main__':main()
