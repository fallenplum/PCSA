"""Snapshot protected results before cleanup and verify exact retained bytes afterwards."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;OUT=ROOT/'report/cleanup'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['before','after']);a=parser.parse_args()
    plan=json.loads((OUT/'SEALED_CLEANUP_PLAN.json').read_text());deleted={r['path'] for r in plan['delete_files']}
    if a.stage=='before':
        tracked=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','-l','-z','c0c03a1f'],text=True).split('\0')
        protected=[]
        for entry in tracked:
            if not entry:continue
            meta,name=entry.split('\t',1);parts=meta.split();p=ROOT/name
            if str(p) not in deleted and name not in ('.gitignore','.gitattributes'):
                protected.append({'path':str(p),'bytes':int(parts[3]),'git_blob':parts[2]})
        print(json.dumps({'parent_blobs_indexed':len(protected)}),flush=True)
        formal=[];top=BASE/'battery-tsfm-bdtf-paper/outputs'
        stack=[top]
        while stack:
            directory=stack.pop()
            with os.scandir(directory) as it:
                for e in it:
                    s=e.stat(follow_symlinks=False)
                    if s.st_file_attributes&0x400:continue
                    if e.is_dir(follow_symlinks=False):stack.append(Path(e.path));continue
                    p=Path(e.path)
                    if str(p) in deleted:continue
                    r={'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
                    if p.name in ('DONE.json','test_metrics.json','validation_metrics.json','test_metrics_by_context.csv'):r['sha256']=sha(p)
                    formal.append(r)
        print(json.dumps({'formal_outputs_indexed':len(formal)}),flush=True)
        caches=[]
        for p in (BASE/'_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora').glob('*.npz'):
            caches.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
        snapshot={'protected_tracked':protected,'formal_baseline_outputs':formal,'active_fold_corpora':caches,
            'disk':{d:dict(zip(('total','used','free'),shutil.disk_usage(d))) for d in ('C:/','D:/')}}
        snapshot['tracked_verification']='Parent Git tree plus post-cleanup git diff; corrected artifacts must have no changes outside explicitly authorized deletions.'
        (OUT/'RETENTION_BEFORE.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
        print(json.dumps({'protected_tracked_files':len(protected),'formal_output_files':len(formal),'active_corpora':len(caches)}),flush=True)
    else:
        before=json.loads((OUT/'RETENTION_BEFORE.json').read_text());checked=0
        for kind in ('formal_baseline_outputs','active_fold_corpora'):
            for r in before[kind]:
                p=Path(r['path']);assert p.exists() and p.stat().st_size==r['bytes'],r
                if 'sha256' in r:assert sha(p)==r['sha256'],r
                elif 'mtime_ns' in r:assert p.stat().st_mtime_ns==r['mtime_ns'],r
                checked+=1
        for r in plan['preserve_moves']:
            p=Path(r['destination']);assert p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r
        missing=sum(not Path(r['path']).exists() for r in plan['delete_files'])
        remaining=[r['path'] for r in plan['delete_files'] if Path(r['path']).exists()]
        assert not remaining,remaining[:10]
        remainder=json.loads((OUT/'BLOCKED_CACHE_REMAINDER.json').read_text(encoding='utf-8-sig'))
        remaining_trees=[w['path'] for w in plan['worktrees_to_remove'] if Path(w['path']).exists()]
        assert remaining_trees==[remainder['root']],remaining_trees
        assert [p.name for p in Path(remainder['root']).iterdir()]==['.pytest_cache']
        registered=subprocess.check_output(['git','-C',str(ROOT),'worktree','list','--porcelain'],text=True)
        normalized_registered=registered.replace('\\','/').lower()
        assert all(w['path'].replace('\\','/').lower() not in normalized_registered for w in plan['worktrees_to_remove'])
        diff=subprocess.check_output(['git','-C',str(ROOT),'diff','--name-only','c0c03a1f'],text=True).splitlines()
        allowed={str(Path(r['path']).relative_to(ROOT)).replace('\\','/') for r in plan['delete_files'] if Path(r['path']).is_relative_to(ROOT)}
        assert all(x in allowed or x in ('.gitignore','.gitattributes') or x.startswith(('report/cleanup/','scripts/')) for x in diff),diff
        disk={d:dict(zip(('total','used','free'),shutil.disk_usage(d))) for d in ('C:/','D:/')}
        result={'status':'PASS_WITH_BLOCKED_CACHE','retained_files_checked':checked,'unique_files_preserved':len(plan['preserve_moves']),
            'explicit_files_removed':missing,'worktrees_removed':len(plan['worktrees_to_remove'])-len(remaining_trees),
            'worktrees_deregistered':len(plan['worktrees_to_remove']),'blocked_paths':[remainder['blocked_path']],
            'disk_after':disk,'D_free_increase_bytes':disk['D:/']['free']-before['disk']['D:/']['free'],
            'formal_baseline_arrays_check':'Size and mtime unchanged; all small formal result files SHA256 unchanged.',
            'corrected_results_and_source_code':'No parent Git changes outside authorized cleanup; active fold corpora SHA256 unchanged.'}
        (OUT/'RETENTION_AFTER.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result),flush=True)

if __name__=='__main__':main()
