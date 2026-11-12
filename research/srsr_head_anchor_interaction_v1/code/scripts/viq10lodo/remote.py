"""Authenticated operations for the isolated ten-domain execution tree."""
import argparse, json, shlex, tarfile, time
from pathlib import Path
from . import common as c
from scripts.common_flow_state_encoder_factorial import migration_bridge as previous
from scripts.state_dynamics_shared_flow.transport import mkdirs
previous.c=c

class Bridge(previous.Bridge):
    def download(self,relative,destination):
        destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        temp=destination.with_name(destination.name+'.downloading')
        self.sftp.get_channel().settimeout(120)
        self.sftp.get(self.remote(relative),str(temp),prefetch=False)
        expected=self.command('sha256sum '+shlex.quote(self.remote(relative))).split()[0]
        assert c.sha(temp)==expected, 'DOWNLOAD_SHA256_MISMATCH'
        c.atomic_replace(temp,destination)

def probe(b):
    root=b.binding['remote_root'];mkdirs(b.sftp,root)
    cmd='nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv,noheader; df -h '+shlex.quote(root)+'; free -h; ps -eo pid,etime,comm,args --sort=-rss | head -18'
    value=b.command(cmd);print(value,flush=True)
    c.write(c.PRIVATE/'REMOTE_INITIAL_RESOURCE_PROBE.json',dict(unix=time.time(),output=value))

def upload(b,code_only=False):
    directories=['scripts','src','tests','configs/viq_only_10lodo_v1','report/viq_only_10lodo_v1','results/viq_only_10lodo_v1']
    if not code_only:
        directories += ['.cache/'+c.STAGE+'/data','.cache/'+c.STAGE+'/initializations','.cache/'+c.STAGE+'/reused','.cache/viq10lodo/source_authentication/bmf_ic2ml']
    files=[]
    for relative in directories:
        base=c.ROOT/relative
        if not base.exists():continue
        files += [p for p in base.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith(('.pyc','.tmp'))]
    if code_only:
        files += list((c.PRIVATE/'data').rglob('*.json'))
        files += list((c.PRIVATE/'initializations').glob('*.pt'))
        files += [p for p in (c.ROOT/'.cache/viq10lodo/source_authentication/bmf_ic2ml').rglob('*') if p.is_file()]
    for name in ('REUSE_BINDINGS.json',):
        p=c.PRIVATE/name
        if p.exists():files.append(p)
    pack=c.PRIVATE/'transport'/('code.tar.gz' if code_only else 'source_bootstrap.tar.gz');pack.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(pack,'w:gz',compresslevel=1) as tar:
        for path in sorted(set(files)):tar.add(path,arcname=path.relative_to(c.ROOT).as_posix(),recursive=False)
    relative='.cache/'+c.STAGE+'/transport/'+pack.name
    print('UPLOAD',len(files),pack.stat().st_size,flush=True);b.upload(pack,relative)
    digest=b.command('sha256sum '+shlex.quote(b.remote(relative))).split()[0];assert digest==c.sha(pack)
    b.command('cd '+shlex.quote(b.binding['remote_root'])+' && tar -xzf '+shlex.quote(b.remote(relative)),600)
    print('UPLOADED',digest,flush=True)
    return digest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['probe','upload','code','initialize','acceptance','run','monitor','collect','session']);args=parser.parse_args()
    b=Bridge()
    try:
        if args.action=='session':
            print('SESSION_READY',flush=True)
            while True:
                try:request=json.loads(input())
                except EOFError:break
                operation=request.pop('operation')
                if operation=='exit':break
                try:
                    if operation=='upload_tree':result=upload(b,request.get('code_only',True))
                    elif operation=='collect':
                        from .controller import collect_remote
                        result=collect_remote(b)
                    else:result=getattr(b,operation)(**request)
                    print('OPERATION_RESULT',json.dumps(result,ensure_ascii=False),flush=True)
                except Exception as error:
                    import traceback
                    traceback.print_exc()
                    print('OPERATION_ERROR',type(error).__name__,flush=True)
        elif args.action=='probe':probe(b)
        elif args.action in ('upload','code'):upload(b,args.action=='code')
        elif args.action=='initialize':
            print(b.command('cd '+shlex.quote(b.binding['remote_root'])+' && OMP_NUM_THREADS=2 '+shlex.quote(b.binding['remote_python'])+' -m scripts.viq10lodo.model --initialize-native',1800),flush=True)
        elif args.action=='acceptance':
            print(b.command('cd '+shlex.quote(b.binding['remote_root'])+' && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 '+shlex.quote(b.binding['remote_python'])+' -m scripts.viq10lodo.accept_native',1800),flush=True)
        elif args.action=='run':
            log=b.remote('.cache/'+c.STAGE+'/controller.log');command='cd '+shlex.quote(b.binding['remote_root'])+' && mkdir -p '+shlex.quote(str(Path(log).parent).replace('\\','/'))+' && nohup '+shlex.quote(b.binding['remote_python'])+' -m scripts.viq10lodo.controller > '+shlex.quote(log)+' 2>&1 < /dev/null &'
            print(b.command(command,30),flush=True)
        elif args.action=='monitor':
            print(b.python("from scripts.viq10lodo.controller import snapshot\nimport json\nprint(json.dumps(snapshot()))",120),flush=True)
        elif args.action=='collect':
            from .controller import collect_remote
            collect_remote(b)
    finally:b.close()

if __name__=='__main__':main()
