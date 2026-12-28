"""Read-only V5b cache preflight, pinned to PCSA 05e0be5. Python >=3.9.
No CUDA, model training, or raw-data traversal. Print JSON to stdout.
--inspect checks verified e60.pt files with the original NumPy/PyTorch environment.
Exit 0: checked as requested. 2: inputs incomplete. 3: manifest/inspection error.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ARCHIVE = {
    'prepared.json': 'a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f',
    'summaries/receipts.json': 'e650a457a425b803509a582ef20c9b5c35b504001ce7919782a56b4edba009f8',
    'assignment.csv': '2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95',
    'summaries/epochs.csv': '000ec6afbe01601cd4c0782d06f06080d3d79a0f496875231afb70ce54daa592',
}
ARMS=('A0','Local','G7')
SEEDS=(7,42,123,2024,3407)

def digest(stream):
    h=hashlib.sha256()
    for buf in iter(lambda:stream.read(2**20), b''):
        h.update(buf)
    return h.hexdigest()

def manifests(root):
    src={}
    for name,expected in ARCHIVE.items():
        b=(root/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=expected:
            raise ValueError('Unexpected archive bytes: '+name+' (use original archive, including line endings)')
        src[name]=b.decode('utf-8')
    prep=json.loads(src['prepared.json'])
    rec=json.loads(src['summaries/receipts.json'])
    rows=list(csv.DictReader(io.StringIO(src['assignment.csv'])))
    folds=Counter(int(i['fold']) for i in rows)
    expected=set(itertools.product(range(5),SEEDS,ARMS))
    if len(rec)!=75 or {(r['fold'],r['seed'],r['arm']) for r in rec}!=expected:
        raise ValueError('Unexpected jobs')
    if sum(folds.values())!=578 or not prep['train_only']:
        raise ValueError('Unexpected split')
    return prep, rec, folds, src

def epochs(src):
    data={}
    for r in csv.DictReader(io.StringIO(src['summaries/epochs.csv'])):
        if r['split']=='outer' and r['seed']!='mean':
            data[r['scope'],int(r['epoch']),int(r['seed'])]=float(r['A0'])-float(r['G7'])
    out={}
    for e in [10,30,60]:
        full=[data['Train_578',e,s] for s in SEEDS]
        snl=[data['SNL',e,s] for s in SEEDS]
        m=sum(full)/5
        v=sum(snl)/5
        out[e]=dict(all=m,SNL=v,other_544=(578*m-34*v)/544,all_by_seed=full)
    return out

def check(file,expected,inspect_rows=None):
    if not file.is_file():
        return 'missing'
    try:
        with file.open('rb') as f:
            if digest(f)!=expected:
                return 'hash_mismatch'
            if inspect_rows is not None:
                # These exact, pinned files store NumPy arrays. Never load a mismatched file.
                import numpy as np
                import torch
                f.seek(0)
                obj=torch.load(f,map_location='cpu',weights_only=False)
                a=np.asarray(obj['delta'])
                outer=np.asarray(obj['outer'])
                if a.shape!=(inspect_rows,4,5000) or outer.shape!=(inspect_rows,4):
                    return 'bad_shape'
                if not np.isfinite(a).all() or np.isinf(outer).any():
                    return 'nonfinite'
    except OSError as ex:
        return 'io_error_'+type(ex).__name__
    return 'ok'

def audit(root,prep,rec,folds,inspect=False):
    if not root.is_dir():
        return {'status':'root_unavailable','root':str(root)},2
    if inspect:
        import torch, numpy
    data={name:check(root/name,value) for name,value in prep['files'].items()
          if name=='train.pt' or name.startswith('fold')}
    units=[]
    for item in rec:
        k=item['fold']
        name="f{}_s{}_{}".format(k,item['seed'],item['arm'])
        folder=root/name
        hashes=item['files']
        state=check(folder/'e60.pt',hashes['e60.pt'],folds[k] if inspect else None)
        unit={'unit':name,'e60':state}
        if state!='ok':
            resume=check(folder/'resume.pt',hashes['resume.pt'])
            unit['resume']=resume
            unit['replay_candidate']=(resume=='ok' and data['train.pt']=='ok'
                                      and data['fold%d.pt'%k]=='ok')
        units.append(unit)
    gaps=[r for r in units if r['e60']!='ok']
    ready=(not gaps and data['train.pt']=='ok')
    return dict(status=('verified_shapes' if inspect else 'verified_hashes') if ready else 'incomplete',
                matched_e60=75-len(gaps),replay_candidates=sum(r['replay_candidate'] for r in gaps),
                data=data,exceptions=gaps,units=units),0 if ready else 2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('reports/phase_v5b'))
    p.add_argument('--root',type=Path)
    p.add_argument('--inspect',action='store_true')
    args=p.parse_args()
    if args.inspect and not args.root:
        p.error('--inspect requires --root')
    prep,rec,folds,src=manifests(args.archive)
    results={'archive':'05e0be5','seeds':SEEDS,'jobs':len(rec),'A0_minus_G7':epochs(src)}
    status=0
    if args.root is not None:
        results['cache'],status=audit(args.root,prep,rec,folds,args.inspect)
    else:
        results['cache']={'status':'not_checked'}
    print(json.dumps(results,ensure_ascii=False,indent=2))
    return status

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as ex:
        print(json.dumps(dict(status='error',reason=str(ex)),ensure_ascii=False),file=sys.stderr)
        sys.exit(3)
