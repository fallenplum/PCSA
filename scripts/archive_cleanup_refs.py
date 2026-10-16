"""Archive exact PCSA ref tips before pruning obsolete branch names, without rewriting history."""
import argparse,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/cleanup'
ENV=dict(os.environ,SHELL='D:/develop/Git/usr/bin/sh.exe')
SSH='D:/develop/Git/usr/bin/ssh.exe -o ServerAliveInterval=10 -o ServerAliveCountMax=6 -F D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper/ssh_pcsa_anchor_config'

def run(*args):
    r=subprocess.run(['D:/develop/Git/cmd/git.exe','-C',str(ROOT),'-c','core.sshCommand='+SSH,*args],env=ENV,capture_output=True,text=True)
    if r.returncode:raise RuntimeError(r.stdout+'\n'+r.stderr)
    return r.stdout

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['archive','delete']);args=parser.parse_args()
    plan=json.loads((OUT/'SEALED_CLEANUP_PLAN.json').read_text());remote=[r for r in plan['remote_branches'] if r['action']=='archive_tag_then_delete']
    if args.stage=='archive':
        tags={r['archive_tag']:r['sha'] for r in remote}
        current=run('branch','--show-current').strip()
        for r in plan['local_branches']:
            if r['branch']==current:continue
            same=next((x for x in remote if x['branch']==r['branch']),None)
            if same and same['sha']!=r['sha']:tags[r['archive_tag']]=r['sha']
        for w in plan['worktrees_to_remove']:tags[w['archive_tag']]=w['head']
        for tag,sha in tags.items():
            existing=subprocess.run(['git','-C',str(ROOT),'rev-parse','--verify','refs/tags/'+tag],capture_output=True,text=True)
            if existing.returncode==0:assert existing.stdout.strip()==sha,(tag,existing.stdout,sha)
            else:run('tag',tag,sha)
        remote_tags={r['archive_tag']:r['sha'] for r in remote}
        # Remote branch tips already exist on PCSA. Local-only historical tips stay protected
        # by local tags, avoiding an unnecessary upload of superseded binary artifacts.
        run('push','--atomic','pcsa',*['refs/tags/'+t for t in remote_tags])
        live={ref:h for h,ref in (line.split() for line in run('ls-remote','--tags','pcsa').splitlines())}
        assert all(live.get('refs/tags/'+t)==h for t,h in remote_tags.items())
        receipt={'status':'ARCHIVED_AND_REMOTE_VERIFIED','tags':remote_tags,'local_tags':tags,'branch_count_to_remove':len(remote),
            'local_only_commits_uploaded':False,
            'negative_results_retained_in_tags':True,'history_rewritten':False}
        (OUT/'REMOTE_ARCHIVE_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        print(json.dumps({'remote_tags_verified':len(remote_tags),'local_tags_retained':len(tags),'branches_to_prune':len(remote)}),flush=True)
    else:
        archive=json.loads((OUT/'REMOTE_ARCHIVE_RECEIPT.json').read_text());assert archive['status']=='ARCHIVED_AND_REMOTE_VERIFIED'
        live={ref:h for h,ref in (line.split() for line in run('ls-remote','--heads','--tags','pcsa').splitlines())}
        for r in remote:
            assert live.get('refs/tags/'+r['archive_tag'])==r['sha']
            assert live.get('refs/heads/'+r['branch'])==r['sha'],'REMOTE_BRANCH_CHANGED_STOP'
        # Exact lease refuses to delete a branch if another user moved it since inventory.
        leases=['--force-with-lease=refs/heads/'+r['branch']+':'+r['sha'] for r in remote]
        run('push','--atomic',*leases,'pcsa',*[':refs/heads/'+r['branch'] for r in remote])
        after={ref:h for h,ref in (line.split() for line in run('ls-remote','--heads','pcsa').splitlines())}
        assert not any('refs/heads/'+r['branch'] in after for r in remote)
        assert all(after.get('refs/heads/'+r['branch'])==r['sha'] for r in plan['remote_branches'] if r['action']=='keep')
        (OUT/'REMOTE_BRANCH_CLEANUP.json').write_text(json.dumps({'status':'COMPLETE','removed':[r['branch'] for r in remote],
            'remaining':after,'archive_tags_verified':True,'history_rewritten':False},indent=2),encoding='utf-8')
        print(json.dumps({'removed_remote_branches':len(remote),'remaining':len(after)}),flush=True)

if __name__=='__main__':main()
