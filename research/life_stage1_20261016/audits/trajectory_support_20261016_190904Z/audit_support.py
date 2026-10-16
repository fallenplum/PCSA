"""Read-only registered-corpus support audit; exports aggregate counts only.

No project modules, torch, weights, prediction files or source datasets are loaded.
Compressed members may be decompressed while seeking, but only registered exposed
row indices are converted to numeric target/mask arrays. Input hashes are checked
in RAM, never exported. All writes go to --out.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import time
import zipfile
import numpy as np

HORIZONS=[101,200,500,1000,1001,1500,2000,3000,4000,5000]
TASKS=[('HUST','ISU_ILCC'),('ISU_ILCC','MATR'),('RWTH','Stanford_2'),('MATR','Tongji')]
MEMBERS=['trajectory_mask','soh_trajectory','eol_index','soh_input','cycle_attn_mask']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write_json(root,name,value):
    with (root/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def write_csv(root,name,rows):
    with (root/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Rows:
    def __init__(self,archive,name,stack):
        self.f=stack.enter_context(archive.open(name+'.npy'))
        version=np.lib.format.read_magic(self.f)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(self.f)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(self.f)
        else:raise ValueError('Unsupported NPY header')
        if fortran or dtype.hasobject or len(shape)==0:raise ValueError('Require C-order non-object rows')
        self.start=self.f.tell();self.shape=shape;self.dtype=dtype
        self.rowshape=shape[1:];self.rowbytes=int(np.prod(self.rowshape,dtype=np.int64))*dtype.itemsize
    def row(self,i):
        if not 0<=i<self.shape[0]:raise IndexError('Row outside member')
        self.f.seek(self.start+i*self.rowbytes)
        b=self.f.read(self.rowbytes)
        if len(b)!=self.rowbytes:raise ValueError('Short NPY row')
        return np.frombuffer(b,dtype=self.dtype).reshape(self.rowshape).copy()

def summarize(records):
    by_domain=defaultdict(list)
    for r in records.values():by_domain[r['domain']].append(r)
    support=[];endpoint=[];patterns=[];exposures=[]
    for domain,rows in sorted(by_domain.items()):
        mask=np.stack([r['trajectory_mask'] for r in rows]).astype(bool)
        target=np.stack([r['soh_trajectory'] for r in rows]).astype(np.float64)
        real=.8+.2*target;valid=mask&(real>.01)
        eol=np.array([float(r['eol_index']) for r in rows]);n=len(rows)
        last=np.where(mask,np.arange(1,5001)[None,:],0).max(1)
        first=np.where(mask,np.arange(1,5001)[None,:],5001).min(1)
        evlast=np.where(valid,np.arange(1,5001)[None,:],0).max(1)
        for H in HORIZONS:
            required=[h-1 for h in HORIZONS if h<=H]
            support.append({'dataset':domain,'records':n,'physical_cycle':H,'steps_after_K100':H-100,
                'mask_supported':int(mask[:,H-1].sum()),'evaluation_supported':int(valid[:,H-1].sum()),
                'evaluation_coverage':float(valid[:,H-1].mean()),
                'same_records_all_fixed_horizons_through_H':int(valid[:,required].all(1).sum()),
                'same_records_every_cycle_101_through_H':int(valid[:,100:H].all(1).sum()),
                'mask_supported_nonfinite_target':int((mask[:,H-1]&~np.isfinite(target[:,H-1])).sum())})
        pattern=Counter(''.join('1' if v else '0' for v in row) for row in valid[:,np.array(HORIZONS)-1])
        patterns += [{'dataset':domain,'fixed_horizon_support_bits':p,'records':v} for p,v in sorted(pattern.items())]
        tail=np.arange(5000)[None,:]>=last[:,None]
        query=np.rint(np.linspace(100,4999,128)).astype(np.int64)
        lastvalues=real[np.arange(n),last-1]
        endpoint.append({'dataset':domain,'records':n,'mask_endpoint_cycle_min':int(last.min()),
            'mask_endpoint_cycle_median':float(np.median(last)),'mask_endpoint_cycle_max':int(last.max()),
            'mask_first_cycle_min':int(first.min()),'mask_first_cycle_max':int(first.max()),
            'eol_index_equals_mask_endpoint':int(np.isclose(eol,last).sum()),
            'evaluation_endpoint_differs_from_mask':int((evlast!=last).sum()),
            'mask_true_nonfinite_target_points':int((mask&~np.isfinite(target)).sum()),
            'evaluation_excluded_mask_true_points':int((mask&~valid).sum()),
            'tail_padding_points':int(tail.sum()),'tail_padding_nonzero_encoded':int(((target!=0)&tail).sum()),
            'last_mask_target_real_SOH_min':float(lastvalues.min()),'last_mask_target_real_SOH_median':float(np.median(lastvalues)),
            'last_mask_target_real_SOH_max':float(lastvalues.max()),'endpoint_at_cycle5000':int((last==5000).sum()),
            'mean_mask_valid_training_queries':float(mask[:,query].sum(1).mean()),
            'visible_SOH100_all':bool(all(bool(r['cycle_attn_mask'][99]) for r in rows)),
            'prefix_target_equals_SOH_input':int(sum(np.array_equal(r['soh_input'].reshape(-1),r['soh_trajectory'][:100],equal_nan=True) for r in rows))})
        exposures.append({'dataset':domain,'unique_record_ids':n,
            'ever_source_train':sum('train' in r['exposure_roles'] for r in rows),
            'ever_source_validation':sum('val' in r['exposure_roles'] for r in rows),
            'ever_inner':sum('inner' in r['exposure_roles'] for r in rows),
            'source_train_and_validation_overlap_across_tasks':sum({'train','val'}<=r['exposure_roles'] for r in rows)})
    return support,endpoint,patterns,exposures

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n46-root',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();root=args.n46_root.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if out==root or root in out.parents:raise ValueError('Output must be outside N46 workspace')
    started=time.monotonic();lock_path=root/'configs/N46_E02_EXECUTION_LOCK.json';lock=read(lock_path)
    protocol=read(out/'AUDIT_PROTOCOL.json');assert protocol['fixed_physical_cycle_horizons']==HORIZONS
    lineage=lock['data_lineage'];canonical_manifest=Path(lineage['canonical_manifest_path'])
    assert digest(canonical_manifest)==lineage['canonical_manifest_sha256'],'Canonical manifest changed'
    manifest=read(canonical_manifest)
    assert manifest['corpus_sha256']==lineage['canonical_corpus_sha256'],'Canonical lineage declaration mismatch'
    checked_code=['scripts/n46_common.py','scripts/run_n14_source_holdout_coordinates.py','scripts/run_n1_candidate_screen.py','src/paper_bdtf/core.py']
    code_checks={p:digest(root/p)==lock['source_sha256'][p] for p in checked_code}
    if not all(code_checks.values()):raise ValueError('Registered target/role code changed')
    records={};task_audits=[];stats_before={};total_appearances=0;duplicate_appearances=0
    for outer,inner in TASKS:
        taskname=f'outer_{outer}__inner_{inner}';contract=lock['source_contracts'][taskname]
        path=Path(contract['corpus_path']);split_path=Path(contract['split_path'])
        stats_before[str(path)]=(path.stat().st_size,path.stat().st_mtime_ns)
        assert digest(path)==contract['corpus_sha256'] and path.stat().st_size==contract['corpus_bytes'],'Locked fold corpus changed'
        assert digest(split_path)==contract['split_sha256'],'Locked split changed'
        sp=read(split_path);role_by_id={n:role for role in ('train','val','test') for n in sp[role]}
        assert len(role_by_id)==sum(len(sp[r]) for r in ('train','val','test')),'Split identity overlap'
        with np.load(path,allow_pickle=False) as z:
            ids=z['battery_id'].astype(str);domains=z['canonical_dataset_id'].astype(str);split=z['split'].astype(str)
            members=set(z.files)
        assert len(set(ids))==len(ids),'Duplicate record ids within corpus'
        assert all(role_by_id[n]==r for n,r in zip(ids,split)),'Split labels disagree with registered JSON'
        keep=np.flatnonzero(np.isin(split,['train','val']))
        assert not np.any(domains[keep]==outer),'Outer domain survived pruning'
        roles={role:np.array([i for i in keep if (domains[i]==inner if role=='inner' else domains[i]!=inner and split[i]==role)],dtype=int) for role in ('train','val','inner')}
        for role,ix in roles.items():assert set(ids[ix])==set(contract['roles'][role]['ids']),'Registered exposed role changed'
        allowed=set(np.concatenate(list(roles.values())).tolist());assert allowed==set(keep.tolist())
        stamp_path=path.with_suffix('.manifest.json');stamp_ok=None
        if stamp_path.exists():
            st=read(stamp_path);stamp_ok=st['source_corpus_sha256']==manifest['corpus_sha256'] and st['split_manifest_sha256']==contract['split_sha256'] and st['materialized_corpus_sha256']==contract['corpus_sha256']
            assert stamp_ok,'Fold materialization stamp mismatch'
        role_for={int(i):r for r,ix in roles.items() for i in ix}
        with ExitStack() as stack:
            archive=stack.enter_context(zipfile.ZipFile(path))
            readers={k:Rows(archive,k,stack) for k in MEMBERS}
            assert readers['trajectory_mask'].shape==(len(ids),5000) and readers['soh_trajectory'].shape==(len(ids),5000)
            for i in sorted(allowed):
                values={k:r.row(i) for k,r in readers.items()};bid=str(ids[i]);domain=str(domains[i]);role=role_for[i]
                total_appearances+=1
                if bid in records:
                    duplicate_appearances+=1;r=records[bid]
                    assert r['domain']==domain and all(np.array_equal(r[k],v,equal_nan=True) for k,v in values.items()),'Cross-fold duplicate record content mismatch'
                    r['exposure_roles'].add(role)
                else:records[bid]={'domain':domain,'exposure_roles':{role},**values}
        task_audits.append({'outer_excluded':outer,'inner_exposed':inner,'registered_corpus_identity_match':True,
            'registered_split_match':True,'fold_stamp_matches_lineage':stamp_ok,
            'role_counts':{r:len(ix) for r,ix in roles.items()},'outer_test_rows_converted_to_numeric_targets':0,
            'additional_data_corpus_opened':False,'members_interpreted':MEMBERS,
            'explicit_event_or_termination_reason_member_present':bool(members&{'event_observed','censored','censoring_reason','stop_reason','termination_reason','observed_label_mask'})})
    support,endpoints,patterns,exposures=summarize(records)
    # Existing N46 window support is reused verbatim, never recomputed or scored.
    existing=[]
    with (root/'report/n46/N46_HORIZON_HARM_REVIEW.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['control']=='B1_AUX_SADT':existing.append({k:row[k] for k in ('dataset','segment','batteries','valid_points')})
    write_csv(out,'fixed_horizon_support.csv',support)
    write_csv(out,'endpoint_and_padding_summary.csv',endpoints)
    write_csv(out,'coverage_patterns.csv',patterns)
    write_csv(out,'role_exposure_summary.csv',exposures)
    write_csv(out,'existing_N46_segment_support_reference.csv',existing)
    for path,stat in stats_before.items():p=Path(path);assert (p.stat().st_size,p.stat().st_mtime_ns)==stat,'Source stat changed during audit'
    result={'status':'COMPLETE','audit_id':protocol['audit_id'],'finished_utc':datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds':time.monotonic()-started,'registered_code_matches':code_checks,
        'canonical_manifest_identity_matches_lock':True,'canonical_corpus_declaration_matches_lock':True,
        'main_canonical_corpus_reopened_or_rehashed':False,'locked_fold_files_read':4,'tasks':task_audits,
        'exposed_role_appearances':total_appearances,'duplicate_appearances_removed':duplicate_appearances,
        'unique_record_ids':len(records),'cross_fold_duplicate_content_consistent':True,
        'physical_serial_independence_verified':False,'fixed_horizons_physical_cycles':HORIZONS,
        'source_file_size_mtime_unchanged':True,'new_training_runs':0,'model_or_weight_loads':0,
        'model_predictions_or_scores_computed':0,'new_corpus_materializations':0,
        'additional_test_sets_opened':False,'numeric_target_rows_selected_only_from_registered_exposed_roles':True,
        'OS_IO_caveat':'Input hash verification reads locked archive bytes; ZIP seeking may decompress skipped rows. No claim that zero outer bytes pass the OS/decompressor. Skipped outer rows are never numeric target arrays or statistics.',
        'identity_exports':False,'private_input_path_or_hash_inventory_exported':False,
        'unknowns':['raw-measurement versus processed/interpolated/extrapolated labels at each valid point','per-cell physical termination cause','verified EOL event/censor status','cross-ID physical-cell duplicates','population risk beyond support/eligibility'],
        'publication':'NOT_REQUESTED; LOCAL_ONLY'}
    write_json(out,'AUDIT_DONE.json',result)
    print(json.dumps({'status':result['status'],'unique_record_ids':len(records),'exposed_role_appearances':total_appearances,'removed_duplicates':duplicate_appearances,'seconds':result['elapsed_seconds'],'cycle5000_supported':sum(r['evaluation_supported'] for r in support if r['physical_cycle']==5000)}))

if __name__=='__main__':main()
