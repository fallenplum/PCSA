"""Finish immutable inventory, resolve official filename aliases, and record history gates."""
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
from audit import HERE, dump, sha

DATA=Path('D:/develop/patchtst/BatteryLife/dataset')
OLD=Path('D:/develop/patchtst/battery_ai/_n45_retrieval_memory_worktree')

def status(eol,n,observed):
    if eol is None:return 'missing_label'
    if eol>n:return 'label_beyond_recorded_cycles'
    if observed is None:return 'label_without_observed_threshold_crossing'
    if abs(eol-observed)<=1:return 'observed_crossing_matches_ordinal'
    return 'label_crossing_mismatch'

def main():
    start=time.perf_counter();art=HERE/'artifacts';priv=HERE/'local_private'
    rows=json.loads((art/'cell_manifest.json').read_text(encoding='utf-8'))
    details=json.loads((priv/'label_provenance_details.json').read_text(encoding='utf-8'))
    detail={d['path']:d for d in details}
    labels=defaultdict(list)
    for p in (DATA/'Life labels').glob('*.json'):
        for name,val in json.loads(p.read_text(encoding='utf-8')).items():labels[name].append((p.name,val))
    alias=[]
    for row in rows:
        if 'error' in row:continue
        name=Path(row['path']).name
        # This is the explicit rule in frozen official read_cell_data_according_to_prefix.
        lookup=name.replace('--','-#') if name.startswith('Tongji') else name
        if lookup!=name:
            lv=labels.get(lookup,[])
            vals=[float(v) for _,v in lv if v is not None and float(v)>0]
            row['label_present']=bool(vals);row['label_conflict']=len(set(vals))>1
            row['label_files']=[p for p,_ in lv]
            row['label_key_rule']='official_Tongji_double_hyphen_to_hyphen_hash'
            row['eol_audit_status']=status(vals[0] if vals else None,row['cycles'],detail[row['path']]['observed_threshold_ordinal'])
            detail[row['path']]['label_candidates']=lv
            alias.append({'cell':name,'lookup':lookup,'found':bool(vals)})
    dump(art/'cell_manifest.json',rows)
    dump(priv/'label_provenance_details.json',list(detail.values()))
    dump(art/'label_alias_resolution.json',{'rule_source':'local official loader db6b38a lines424-425',
        'reason':'literal filename joins are insufficient for Tongji; no label value changed','resolved':alias})
    summary=json.loads((art/'data_summary.json').read_text(encoding='utf-8'))
    for source,s in summary['sources'].items():
        rr=[r for r in rows if r['source_folder']==source and 'error' not in r]
        s['label_present']=sum(r['label_present'] for r in rr)
        s['label_conflicts']=sum(r['label_conflict'] for r in rr)
        s['eol_status']=dict(Counter(r['eol_audit_status'] for r in rr))
        s['cycle_number_nonmonotonic']=sum(not r['cycle_numbers_strictly_increasing'] for r in rr)
        s['labeled_budgets']={str(k):sum(r['label_present'] and r['budget_available'][str(k)] for r in rr) for k in [10,20,50,100]}
    physical_keys={Path(r['path']).name.replace('--','-#') if Path(r['path']).name.startswith('Tongji') else Path(r['path']).name for r in rows}
    summary['label_keys_without_local_pkl']=sorted(set(labels)-physical_keys)
    dump(art/'data_summary.json',summary)
    # Sanitize enormous original git status to paths/counts/hashes; retain full record locally.
    env=json.loads((art/'environment.json').read_text(encoding='utf-8'))
    full=env['code_status']['stdout']
    if 'full_status_sha256' not in env:
        (priv/'original_git_status.txt').write_text(full,encoding='utf-8')
        lines=full.splitlines()
        env['code_status']['stdout']='\n'.join(l for l in lines if not l.startswith('??'))
        env['code_status']['untracked_file_count']=sum(l.startswith('??') for l in lines)
        env['full_status_sha256']=hashlib.sha256(full.encode()).hexdigest()
        dump(art/'environment.json',env)
    # Freeze other assets including raw spreadsheets/archives. Never deserialize or upload them.
    inventory=json.loads((art/'file_inventory.json').read_text(encoding='utf-8'))
    pkl_by_path={r['path']:r for r in rows}
    changed=[];manifest=[]
    for idx,r in enumerate(inventory):
        p=DATA/r['path'];st=p.stat()
        if st.st_size!=r['size'] or st.st_mtime_ns!=r['mtime_ns']:changed.append(r['path'])
        digest=pkl_by_path.get(r['path'],{}).get('sha256') or sha(p)
        after=p.stat()
        if after.st_size!=r['size'] or after.st_mtime_ns!=r['mtime_ns']:changed.append(r['path'])
        manifest.append({**r,'sha256':digest})
        if idx%100==0: print('freeze',idx+1,len(inventory),round(time.perf_counter()-start,1),flush=True)
    dump(art/'full_data_manifest.json',manifest)
    dump(art/'immutability.json',{'all_file_count':len(manifest),'changed_since_start':sorted(set(changed)),
        'pkl_content_hashed_when_read':len(rows),'all_other_assets_content_hashed':len(manifest)-len(rows),
        'pkl_verification_after_audit':'size/mtime only; no second 80GB read',
        'label_json_rehash_matches':all(sha(DATA/r['path'])==r['sha256'] for r in json.loads((art/'label_manifest.json').read_text())),
        'finalized_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-start})
    # Execute the actual legacy cache key function with only model/alignment branch changed.
    path=OLD/'baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py'
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Dataset_SOH_Forecasting')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_cache_key')
    scope={'Path':Path};exec(compile(ast.Module(body=[f],type_ignores=[]),'<legacy_cache_key>','exec'),scope)
    keys={}
    for model in ['CPTransformer','BatteryMFormer']:
        obj=SimpleNamespace(args=SimpleNamespace(model=model,seed=42),dataset_name='HUST',flag='train',input_mode='current_voltage',
            early_cycle_threshold=100,charge_discharge_len=300,seq_len=1,max_trajectory_len=5000,use_capacity_resample=True,alignment_check=False)
        keys[model]=scope['_get_cache_key'](obj)
    history={}
    for name,rel in [('N30','reports/N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md'),('N22','reports/N22_OUTER_T2R_CORRECTION_REPORT.md'),
        ('N37','report/N37_MAIN_REPORT.md'),('MS01','reports/MS01_ANYTIME_BDTF_REPORT.md'),('N45','report/n45/N45_RETRIEVAL_REPORT.md')]:
        p=OLD/rel;history[name]={'path':str(p),'sha256':sha(p),'remote_base_commit':'c0c03a1f9ee4951080e4b5cceb727f361e783256'}
    p=Path('D:/develop/patchtst/battery_ai/_m8_cross_architecture_worktree/report/M8_CROSS_ARCHITECTURE_OOF_REPORT.md')
    history['M8']={'path':str(p),'sha256':sha(p)}
    dump(art/'history_and_cache_audit.json',{'reports':history,'legacy_loader_sha256':sha(path),
        'legacy_cache_keys':keys,'capacity_protocol_soc_key_collision_reproduced':len(set(keys.values()))==1,
        'fourth_channel':'Derived from per-cycle cumulative-capacity range/protocol interval; not a direct physical SOC measurement',
        'new_stage1_uses_legacy_cache':False,'new_features_dtype':'float32','legacy_canonical_float16':'reported in N37; local n45 corpus.npz absent, not independently reread',
        'C_rate':'official local lifetime loader divides current A by nominal Ah; new features also do so. No double normalization.',
        'history_scope':'N30/N22/N37/MS01/N45 numeric results are SOH trajectory tasks, not this total-life task'})
    # Pin upstream source content hashes and an inspectable diff; no execution of label script.
    upstream={}
    for new,old in [('v11_data_loader.py','data_provider/data_loader.py'),('v11_preprocess_CALB.py','process_scripts/preprocess_CALB.py'),('upstream_v11_Extract_life_labels.py','process_scripts/Extract_life_labels.py')]:
        p=priv/new;before=priv/'code_snapshot'/old
        upstream[old]={'url':'https://github.com/Ruifeng-Tan/BatteryLife/blob/main/'+old,'retrieved_utc':datetime.now(timezone.utc).isoformat(),
            'retrieved_content_sha256':sha(p),'local_snapshot_sha256':sha(before)}
        diff=''.join(difflib.unified_diff(before.read_text(encoding='utf-8').splitlines(True),p.read_text(encoding='utf-8').splitlines(True),fromfile='frozen_v10/'+old,tofile='upstream_v11/'+old))
        (priv/(new+'.diff')).write_text(diff,encoding='utf-8')
    dump(art/'upstream_provenance.json',upstream)
    print('FINALIZE_AUDIT_COMPLETE',len(manifest),round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':main()
