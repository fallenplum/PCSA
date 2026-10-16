"""Read-only inventory and label-provenance audit. Raw arrays stay local and ignored."""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata as im
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from prefix import BUDGETS, finite, prefix_features

HERE = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            h.update(part)
    return h.hexdigest()

def dump(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def git(root, *args):
    p = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, encoding='utf-8', errors='replace')
    return {'returncode':p.returncode, 'stdout':p.stdout.strip(), 'stderr':p.stderr.strip()}

def splits(code):
    tree=ast.parse((code/'data_provider/data_split_recorder.py').read_text(encoding='utf-8'))
    env={}
    # Split recorder contains literal lists and list concatenation only; execute a frozen local source file.
    exec(compile(tree, '<frozen_split_recorder>', 'exec'), env)
    return {k:v for k,v in vars(env['split_recorder']).items() if k.endswith('_files') and isinstance(v,list)}

def snapshot(code):
    out=HERE/'local_private/code_snapshot'
    rows=[]
    paths=[]
    for p in code.rglob('*'):
        if p.is_file() and p.suffix in {'.py','.json','.txt','.sh','.md'} and not any(
            s in p.relative_to(code).parts for s in ['dataset','.git','__pycache__']):
            # Existing untracked experiment code is frozen too, with hashes; generated outputs excluded.
            if p.relative_to(code).parts[0].startswith(('results','figures')):
                continue
            paths.append(p)
    for p in sorted(paths):
        rel=p.relative_to(code)
        dst=out/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p,dst)
        rows.append({'path':rel.as_posix(),'sha256':sha(p),'size':p.stat().st_size})
    return out, rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--code',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    args=ap.parse_args()
    start=time.perf_counter()
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    (HERE/'artifacts').mkdir(exist_ok=True)
    private=HERE/'local_private'
    private.mkdir(exist_ok=True)
    code,code_rows=snapshot(args.code)
    env={'utc':datetime.now(timezone.utc).isoformat(),'hostname':os.environ.get('COMPUTERNAME'),
         'python':sys.version,'executable':sys.executable,'code_head':git(args.code,'rev-parse','HEAD'),
         'code_status':git(args.code,'status','--porcelain=v1','-uall'),
         'code_remote':git(args.code,'remote','-v'),'packages':{},'code_manifest':code_rows}
    for name in ['numpy','pandas','scikit-learn','scipy','torch','pytest','accelerate','batteryml','reformer-pytorch','denseweight','tabm']:
        try: env['packages'][name]=im.version(name)
        except im.PackageNotFoundError: env['packages'][name]=None
    for drive in ['C:/','D:/']:
        u=shutil.disk_usage(drive); env[drive]={'total':u.total,'free':u.free}
    dump(HERE/'artifacts/environment.json',env)
    split=splits(code)
    split_audit={}
    for k,v in split.items():
        if '_train_files' in k:
            stem=k.removesuffix('_train_files')
            groups={s:split.get(f'{stem}_{s}_files',[]) for s in ['train','val','test']}
            split_audit[stem]={'counts':{s:len(v) for s,v in groups.items()},'overlaps':{f'{a}/{b}':sorted(set(groups[a])&set(groups[b])) for a,b in [('train','val'),('train','test'),('val','test')]}}
    dump(HERE/'artifacts/official_split_audit.json',split_audit)
    labels=defaultdict(list)
    label_manifest=[]
    for p in sorted((args.data/'Life labels').glob('*.json')):
        d=json.loads(p.read_text(encoding='utf-8'))
        label_manifest.append({'path':p.relative_to(args.data).as_posix(),'sha256':sha(p),'entries':len(d)})
        for name,value in d.items(): labels[name].append((p.name,value))
    dump(HERE/'artifacts/label_manifest.json',label_manifest)
    # Development is fixed before opening features or running any model. Official test files remain excluded.
    dev={s:{part:split[f'{s}_{part}_files'] for part in ['train','val']} for s in ['HUST','MATR']}
    dev_ids={name for v in dev.values() for names in v.values() for name in names}
    dump(HERE/'artifacts/development_split.json',{'sources':['HUST','MATR'],'roles':dev,
        'outer_evaluation_sources':'all other sources; no model evaluation in stage1',
        'official_test':'not used in smoke fits, selection or metrics',
        'budget_selection':'absolute cycles 10/20/50/100, independent of true life',
        'feature_schema':'10 cycle scalars x [first,last,mean,std,delta,slope] + nominal Ah + K',
        'label_version_manifest_sha256':sha(HERE/'artifacts/label_manifest.json')})
    allfiles=[]
    for p in sorted(args.data.rglob('*')):
        if p.is_file():
            st=p.stat(); allfiles.append({'path':p.relative_to(args.data).as_posix(),'size':st.st_size,'mtime_ns':st.st_mtime_ns})
    dump(HERE/'artifacts/file_inventory.json',allfiles)
    rows=[]; details=[]; features=[]; failures=[]
    pkls=sorted(args.data.rglob('*.pkl'))
    for idx,p in enumerate(pkls):
        st=p.stat(); rel=p.relative_to(args.data).as_posix()
        row={'path':rel,'source_folder':p.relative_to(args.data).parts[0],'size':st.st_size,'mtime_ns':st.st_mtime_ns}
        try:
            # One file in memory at a time. Hash exactly the bytes deserialized.
            blob=p.read_bytes(); row['sha256']=hashlib.sha256(blob).hexdigest()
            raw=pickle.loads(blob); del blob
            cycles=raw['cycle_data']; n=len(cycles)
            row.update(cell_id=str(raw.get('cell_id',p.stem)),cycles=n,
                chemistry=str(raw.get('cathode_material')),anode=str(raw.get('anode_material')),
                protocol_missing=any(not raw.get(k) for k in ['charge_protocol','discharge_protocol']),
                charge_protocol_missing=not bool(raw.get('charge_protocol')),
                discharge_protocol_missing=not bool(raw.get('discharge_protocol')),
                nominal_missing=raw.get('nominal_capacity_in_Ah') is None,
                soc_missing=raw.get('SOC_interval') is None)
            protocol=[raw.get('charge_protocol'),raw.get('discharge_protocol'),raw.get('SOC_interval')]
            row['protocol_sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True,default=str).encode()).hexdigest()
            row['rate_in_C_missing']=any(not pr or any(step.get('rate_in_C') is None for step in pr) for pr in protocol[:2])
            numbers=[c.get('cycle_number') for c in cycles]
            row['cycle_numbers_strictly_increasing']=all(float(a)<float(b) for a,b in zip(numbers,numbers[1:]))
            row['budget_available']={str(k):n>=k for k in BUDGETS}
            lv=labels.get(p.name,[])
            numeric=[float(v) for _,v in lv if v is not None and np.isfinite(float(v)) and float(v)>0]
            row['label_present']=bool(numeric)
            row['label_conflict']=len(set(numeric))>1
            row['label_files']=[name for name,_ in lv]
            nominal=float(raw.get('nominal_capacity_in_Ah') or np.nan)
            if p.name.startswith('RWTH'): nominal=1.85
            if p.name.startswith('SNL_18650_NCA_25C_20-80'): nominal=3.2
            soc=raw.get('SOC_interval') or [0,1]
            span=float(soc[1])-float(soc[0]); span=span if span else 1
            q=np.array([np.max(v) if len(v:=finite(c.get('discharge_capacity_in_Ah'))) else np.nan for c in cycles])
            denom=q[0]*span if p.name.startswith('CALB') else nominal*span
            threshold=.9 if p.name.startswith('CALB') else .8
            soh=q/denom
            hits=np.flatnonzero(soh<=threshold)
            observed=int(hits[0]+1) if len(hits) else None
            last=float(soh[-1]) if len(soh) and np.isfinite(soh[-1]) else None
            eol=numeric[0] if numeric else None
            state='missing_label'
            if eol is not None:
                if eol>n: state='label_beyond_recorded_cycles'
                elif observed is None: state='label_without_observed_threshold_crossing'
                elif abs(eol-observed)<=1: state='observed_crossing_matches_ordinal'
                else: state='label_crossing_mismatch'
            row['eol_audit_status']=state
            row['censoring_metadata_present']=any(k in raw for k in ['censored','event_observed','eol_source'])
            row['last_above_exclusion_threshold']=bool(last is not None and last>=threshold+.025)
            qd=finite(cycles[0].get('discharge_capacity_in_Ah')) if n else np.array([])
            qc=finite(cycles[0].get('charge_capacity_in_Ah')) if n else np.array([])
            row['first_charge_capacity_all_zero']=bool(len(qc) and np.max(np.abs(qc))==0)
            # Candidate duplicate fingerprint, not proof of same physical serial number.
            fingerprint=hashlib.sha256()
            for c in cycles[:10]:
                for key in ['voltage_in_V','current_in_A','charge_capacity_in_Ah','discharge_capacity_in_Ah']:
                    a=finite(c.get(key)); fingerprint.update(np.asarray(a,dtype='<f8').tobytes())
            row['prefix10_sha256']=fingerprint.hexdigest()
            details.append(dict(path=rel,label_candidates=lv,observed_threshold_ordinal=observed,
                final_soh=last,nominal_capacity_Ah=nominal if np.isfinite(nominal) else None,
                cycles=n,cycle_first=numbers[0] if n else None,cycle_last=numbers[-1] if n else None))
            if p.name in dev_ids and eol is not None and not row['label_conflict']:
                for k in BUDGETS:
                    try:
                        x=prefix_features(raw,k)
                        if not np.isfinite(x).all(): raise ValueError('nonfinite prefix feature')
                        part=next(part for part,names in dev[row['source_folder']].items() if p.name in names)
                        features.append({'cell':p.name,'source':row['source_folder'],'part':part,'budget':k,'y':eol,'x':x.tolist()})
                    except Exception as ex:
                        failures.append({'path':rel,'phase':f'feature_K{k}','error':str(ex)})
            st_after=p.stat()
            row['stat_unchanged']=st.st_size==st_after.st_size and st.st_mtime_ns==st_after.st_mtime_ns
            del raw,cycles
        except Exception as ex:
            row['error']=repr(ex); failures.append({'path':rel,'phase':'audit','error':traceback.format_exc()})
        rows.append(row)
        if idx%20==0 or idx==len(pkls)-1:
            print(json.dumps({'progress':idx+1,'total':len(pkls),'elapsed_s':round(time.perf_counter()-start,2),'last':rel}),flush=True)
        if idx%50==0: dump(private/'audit_progress.json',{'complete':idx+1,'rows':rows})
    dump(HERE/'artifacts/cell_manifest.json',rows)
    dump(private/'label_provenance_details.json',details)
    dump(private/'development_features.json',features)
    dump(HERE/'artifacts/audit_failures.json',failures)
    summary={}
    for source in sorted({r['source_folder'] for r in rows}):
        rr=[r for r in rows if r['source_folder']==source and 'error' not in r]
        summary[source]={'files':len(rr),'unique_cell_ids':len({r['cell_id'] for r in rr}),
            'bytes':sum(r['size'] for r in rr),'chemistries':dict(Counter(r['chemistry'] for r in rr)),
            'cycle_min':min([r['cycles'] for r in rr],default=0),'cycle_max':max([r['cycles'] for r in rr],default=0),
            'label_present':sum(r['label_present'] for r in rr),'label_conflicts':sum(r['label_conflict'] for r in rr),
            'eol_status':dict(Counter(r['eol_audit_status'] for r in rr)),
            'missing_protocol':sum(r['protocol_missing'] for r in rr),
            'missing_rate_in_C':sum(r['rate_in_C_missing'] for r in rr),
            'missing_nominal':sum(r['nominal_missing'] for r in rr),'missing_soc':sum(r['soc_missing'] for r in rr),
            'censoring_metadata':sum(r['censoring_metadata_present'] for r in rr),
            'charge_zero_first':sum(r['first_charge_capacity_all_zero'] for r in rr),
            'budgets':{str(k):sum(r['budget_available'][str(k)] for r in rr) for k in BUDGETS}}
    duplicates={}
    for key in ['sha256','cell_id','prefix10_sha256']:
        groups=defaultdict(list)
        for r in rows:
            if key in r: groups[r[key]].append(r['path'])
        duplicates[key]=[v for v in groups.values() if len(v)>1]
    names={Path(r['path']).name for r in rows}
    missing={k:sorted(set(v)-names) for k,v in split.items() if set(v)-names}
    dump(HERE/'artifacts/data_summary.json',{'sources':summary,'files':len(allfiles),
        'all_bytes':sum(r['size'] for r in allfiles),'processed_pkls':len(rows),
        'processed_bytes':sum(r['size'] for r in rows),'load_failures':sum('error' in r for r in rows),
        'duplicate_groups':duplicates,'official_split_missing_files':missing,
        'label_keys_without_local_pkl':sorted(set(labels)-names),
        'stat_unchanged_all':all(r.get('stat_unchanged',False) for r in rows),
        'raw_frozen':'No writes; SHA256 over every processed PKL and label JSON. Other assets stat inventory only.',
        'elapsed_s':time.perf_counter()-start,'feature_rows':len(features)})
    print('AUDIT_COMPLETE',len(rows),len(features),time.perf_counter()-start,flush=True)

if __name__=='__main__': main()
