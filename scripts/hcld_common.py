"""HCLD artifact identity and numerical contracts; no automatic data loading."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
REPORT=ROOT/'report/hcld_v1'
PACKAGE=ROOT/'experiment_packages/hcld_v1'
STATE=ROOT/'.cache/hcld_v1'
RESULTS=ROOT/'results/hcld_v1'
BASE='4693f62003df1e5febeaa036e16e584580de3ae0'
VARIANTS=('B_S','B_R','B_CAT','H_FIXED','H_ALIGN','H_FULL','B_BMF')
SEEDS=(42,2024)
TASKS=[dict(outer_fold=a,inner_holdout=b) for a,b in [('HUST','ISU_ILCC'),('ISU_ILCC','MATR'),('RWTH','Stanford_2'),('MATR','Tongji')]]


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def replace_retry(tmp,path):
    # Windows readers may transiently hold a file: never delete the old target.
    for attempt in range(8):
        try:
            os.replace(tmp,path);return
        except PermissionError:
            if attempt==7:raise
            time.sleep(min(.025*2**attempt,.4))


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    replace_retry(tmp,path)


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);replace_retry(tmp,path)


def seed(sd):
    random.seed(sd);np.random.seed(sd);torch.manual_seed(sd)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(sd)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def state_sha(state):
    if isinstance(state,torch.nn.Module):state=state.state_dict()
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_hashes():
    files=set((ROOT/'src/models/hcld').glob('*.py'))
    files.update((ROOT/'scripts').glob('*hcld*.py'));files.update((ROOT/'tests').glob('test_hcld*.py'))
    files.update(p for p in PACKAGE.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md'))
    files.update(p for p in (ROOT/'configs/HCLD_DESIGN_LOCK.json',ROOT/'configs/HCLD_IMPLEMENTATION_SCOPE.json') if p.exists())
    # The full B_BMF comparator executes these pinned vendored dependencies.
    files.update((ROOT/'baselines/BatteryMFormer').rglob('*.py'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}


def query_grid(device=None):
    return torch.linspace(100.,4999.,128,dtype=torch.float32,device=device)


def query_indices(device=None):
    # Historical labels use numpy FP64 round-to-nearest-even, not FP32 grid round.
    return torch.tensor(np.rint(np.linspace(100,4999,128)).astype(np.int64),device=device)


def interpolate(queries):
    grid=query_grid(queries.device);positions=torch.arange(100,5000,device=queries.device,dtype=torch.float32)
    right=torch.searchsorted(grid,positions).clamp(1,127);left=right-1
    w=(positions-grid[left])/(grid[right]-grid[left])
    return queries[...,left]+w*(queries[...,right]-queries[...,left])


def query_labels(target,valid):
    if valid.dtype!=torch.bool or target.shape!=valid.shape:
        raise ValueError('Target validity shape/dtype mismatch')
    if target.shape[-1]==5000:ix=query_indices(target.device)
    elif target.shape[-1]==4900:ix=query_indices(target.device)-100
    elif target.shape[-1]==128:return target,valid
    else:raise ValueError('Only explicit 5000 / future4900 / query128 label contracts supported')
    return target[...,ix],valid[...,ix]


def masked_sse(pred,target,valid):
    if pred.shape!=target.shape or valid.shape!=target.shape or valid.dtype!=torch.bool:
        raise ValueError('Prediction/target/valid query contract mismatch')
    if not torch.isfinite(pred[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError('Nonfinite value on a valid supervised point')
    p=torch.where(valid,pred.float(),0.);y=torch.where(valid,target.float(),0.)
    return (p-y).square().sum()


def parameter_groups(model,weight_decay=1e-4):
    groups={True:[],False:[]};names={True:[],False:[]}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        apply=(p.ndim>=2 and not name.endswith('.bias') and 'norm' not in name.lower() and not getattr(p,'_no_weight_decay',False))
        groups[apply].append(p);names[apply].append(name)
    return [dict(params=groups[k],weight_decay=weight_decay if k else 0.,parameter_names=names[k]) for k in (True,False) if groups[k]]


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng_state(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['cpu'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


def save_resume(path,model,optimizer,generator,epoch,updates,history,identity):
    atomic_torch(path,dict(model={n:p.detach().cpu().clone() for n,p in model.state_dict().items()},
                optimizer=optimizer.state_dict(),rng=rng_state(),loader_rng=generator.get_state(),
                epoch=epoch,optimizer_updates=updates,history=history,execution_identity=identity,state_sha256=state_sha(model)))


def load_resume(path,model,optimizer,generator,identity):
    value=torch.load(path,map_location='cpu',weights_only=False)
    if value['execution_identity']!=identity or state_sha(value['model'])!=value['state_sha256']:
        raise ValueError('Resume model/registration identity mismatch')
    model.load_state_dict(value['model']);optimizer.load_state_dict(value['optimizer'])
    generator.set_state(value['loader_rng']);set_rng_state(value['rng']);return value


def require_execution_ready():
    """No contract or registration is fabricated merely to make the runner run."""
    contract=REPORT/'DATA_CONTRACT.json';lock=ROOT/'configs/HCLD_EXECUTION_LOCK.json';receipt=REPORT/'EXECUTION_REMOTE_RECEIPT.json'
    missing=[str(p.relative_to(ROOT)) for p in (contract,lock,receipt) if not p.is_file()]
    if missing:raise RuntimeError('BLOCKED_BEFORE_FORMAL_FIT: missing '+', '.join(missing))
    data=read_json(contract);execution=read_json(lock);remote=read_json(receipt)
    if data.get('status')!='PASS' or not data.get('prefix_causality_verified',False):
        raise RuntimeError('BLOCKED_C_DATA_CONTRACT_NOT_PASSED')
    # Hash both the published scientific contract and the actual private cache
    # manifests/scalers it binds; a train loader must not select a replacement
    # manifest which merely happens to be internally self-consistent.
    for task in data.get('tasks',[]):
        manifest_path=ROOT/task['manifest_path']
        if not manifest_path.resolve().is_relative_to(ROOT) or sha(manifest_path)!=task['manifest_sha256']:
            raise RuntimeError('BLOCKED_C_TASK_MANIFEST_CHANGED')
        manifest=read_json(manifest_path)
        scaler=manifest_path.parent/'scaler.json'
        if sha(scaler)!=task['scaler_sha256']:
            raise RuntimeError('BLOCKED_C_SOURCE_SCALER_CHANGED')
    if len(data.get('tasks',[]))!=4:
        raise RuntimeError('BLOCKED_C_FOUR_TASK_CONTRACT_REQUIRED')
    if execution.get('source_sha256')!=source_hashes() or execution.get('data_contract_sha256')!=sha(contract):
        raise RuntimeError('BLOCKED_EXECUTION_IDENTITY_CHANGED')
    if remote.get('remote_verified') is not True or remote.get('execution_lock_sha256')!=sha(lock):
        raise RuntimeError('BLOCKED_REMOTE_PREREGISTRATION_NOT_VERIFIED')
    return execution
