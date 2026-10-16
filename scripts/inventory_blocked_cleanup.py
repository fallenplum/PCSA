"""Verify accessible leftovers of the retired B6 copy against its archived Git tree."""
import hashlib,json,os,stat,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;OUT=ROOT/'report/cleanup'

def main():
    target=BASE/'pcsa_metric_fix_push_worktree';head='8ecd034993231973b8e6a1da8cd183e168fe834d'
    entries=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','-z',head]).decode().split('\0')
    expected={r.split('\t',1)[1]:r.split('\t',1)[0].split()[2] for r in entries if r}
    pending=[];directories=[];blocked=[];stack=[target]
    while stack:
        directory=stack.pop();directories.append(str(directory))
        try:
            with os.scandir(directory) as it:items=list(it)
        except FileNotFoundError:continue
        except OSError as e:blocked.append({'path':str(directory),'error':str(e)});continue
        for e in items:
            p=Path(e.path);s=e.stat(follow_symlinks=False);assert not s.st_file_attributes&0x400,p
            if stat.S_ISDIR(s.st_mode):stack.append(p);continue
            rel=p.relative_to(target).as_posix();data=p.read_bytes()
            blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            normalized=data.replace(b'\r\n',b'\n')
            text_blob=hashlib.sha1(b'blob '+str(len(normalized)).encode()+b'\0'+normalized).hexdigest()
            assert rel in expected and expected[rel] in (blob,text_blob),('Unexpected unique leftover',p)
            pending.append({'path':str(p),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'archived_git_blob':blob})
    assert all(Path(r['path'])==target/'.pytest_cache' for r in blocked),blocked
    plan={'verified_target_root':str(target),'archived_commit':head,'files':pending,'directories':directories,'blocked':blocked,
        'manual_admin_required_for_cache':True,'takeown_and_icacls_reset_result':'Access is denied'}
    (OUT/'BLOCKED_CACHE_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({'accessible_duplicate_files':len(pending),'blocked':blocked}))

if __name__=='__main__':main()
