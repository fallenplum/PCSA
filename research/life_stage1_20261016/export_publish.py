"""Prepare exact Git blob text for connector publication without exporting data or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE='c0c03a1f9ee4951080e4b5cceb727f361e783256'

def git(*args):return subprocess.run(['git','-C',str(ROOT),*args],capture_output=True,check=True).stdout

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--chunk',type=int);ap.add_argument('--size',type=int,default=30000);args=ap.parse_args()
    p=HERE/'local_private/publish_payload.json'
    if args.prepare:
        paths=git('diff','--name-only',BASE,'HEAD').decode().splitlines()
        files=[]
        for path in paths:
            if not path.startswith('research/life_stage1_20261016/') or '/local_private/' in path:
                raise RuntimeError('Unexpected publication path: '+path)
            if Path(path).suffix.lower() not in {'.py','.json','.csv','.log','.md','.ps1',''} and not path.endswith('/.gitignore'):
                raise RuntimeError('Unapproved extension: '+path)
            blob=git('show','HEAD:'+path)
            content=blob.decode('utf-8')
            expected=hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()
            files.append({'path':path,'mode':'100644','type':'blob','content':content,'expected_blob_sha':expected})
        payload={'local_commit':git('rev-parse','HEAD').decode().strip(),'local_tree':git('rev-parse','HEAD^{tree}').decode().strip(),
            'base_commit':BASE,'base_tree':git('rev-parse',BASE+'^{tree}').decode().strip(),'files':files}
        text=json.dumps(payload,ensure_ascii=True,separators=(',',':'))
        p.write_text(text,encoding='ascii')
        print(json.dumps({'characters':len(text),'chunks':(len(text)+args.size-1)//args.size,'files':len(files),
            'local_commit':payload['local_commit'],'local_tree':payload['local_tree'],'payload_sha256':hashlib.sha256(text.encode()).hexdigest()}))
    elif args.chunk is not None:
        text=p.read_text(encoding='ascii');sys.stdout.write(text[args.chunk*args.size:(args.chunk+1)*args.size])
    else:ap.error('Use --prepare or --chunk')

if __name__=='__main__':main()
