"""Read source-train files only, without future labels or cache mutation."""
from n37_common import *
from n37_physical_alignment import feature,KEYS
import pickle,time,sys,gc,warnings
from collections import Counter


class HashReader:
    def __init__(self,handle):self.handle=handle;self.digest=hashlib.sha256()
    def read(self,n=-1):
        data=self.handle.read(n);self.digest.update(data);return data
    def readline(self,n=-1):
        data=self.handle.readline(n);self.digest.update(data);return data


def run():
    lock=read(LOCK);selection=read(OUT/'SOURCE_TRAIN_SELECTION.json');start=time.time()
    assert len(selection)==lock['raw_source_union_count']
    for filename,digest in lock['source_code_sha256'].items():assert sha(ROOT/'scripts'/filename)==digest
    selected={}
    for d in sorted({r['canonical_dataset_id'] for r in selection}):
        group=[r['file_name'] for r in selection if r['canonical_dataset_id']==d]
        selected[d]={group[k] for k in {0,len(group)//2,len(group)-1}}
    sys.path.insert(0,str(ROOT));from src.paper_bdtf.prefix_curve_reconstruction import PrefixCurveReconstructor
    adapters={k:PrefixCurveReconstructor(k) for k in ['capacity','protocol_soc']}
    # Read existing arrays into memory for sampled source-only branch identity.
    old=np.load(PARENT/'data/paper_canonical_data_v1/corpus.npz',allow_pickle=False)
    lookup={b:i for i,b in enumerate(old['file_name'].astype(str))};stored=old['cycle_curve_data'];old.close()
    rows=[];phases=[];features={};branches=[];precision=[]
    for n,s in enumerate(selection,1):
        p=Path(s['raw_path']);before=p.stat()
        assert before.st_size==s['raw_size_bytes'] and before.st_mtime_ns==s['raw_mtime_ns'],'Historical raw identity drift'
        with p.open('rb') as f:
            reader=HashReader(f);raw=pickle.load(reader)
            while reader.read(2**20):pass
            digest=reader.digest.hexdigest()
        prefix=list(raw.pop('cycle_data')[:100]);assert len(prefix)==100
        nominal=float(raw['nominal_capacity_in_Ah']);assert nominal>0
        result,details,status=feature(prefix,nominal)
        for r in details:phases.append({'battery_id':s['file_name'],'domain':s['canonical_dataset_id'],**r})
        if result is not None:features[s['file_name']]=result
        dtypes={};resolution={};phase_order=[];qmin=[];qmax=[]
        cycle_numbers=[]
        for cycle in prefix:
            cycle_numbers.append(cycle.get('cycle_number'))
            a=np.asarray(cycle.get('current_in_A',[]),dtype=np.float64)
            pos=np.flatnonzero(a/nominal>.01);neg=np.flatnonzero(a/nominal<-.01)
            phase_order.append('CHARGE_FIRST' if len(pos) and len(neg) and pos[0]<neg[0] else 'DISCHARGE_FIRST' if len(pos) and len(neg) else 'MISSING_PHASE')
        for key in KEYS:
            vals=np.asarray(prefix[5].get(key,[]));dtypes[key]=str(vals.dtype)
            finite=np.unique(vals[np.isfinite(vals)])
            steps=np.diff(finite);steps=steps[steps>0]
            resolution[key]={'unique_fraction':len(finite)/max(len(vals),1),'min_positive_spacing':float(steps.min()) if len(steps) else None,
                'median_positive_spacing':float(np.median(steps)) if len(steps) else None,'not_instrument_accuracy':True}
        after=p.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        rows.append({'battery_id':s['file_name'],'domain':s['canonical_dataset_id'],'source_train_tasks':'|'.join(s['source_train_tasks']),
            'raw_path':str(p),'raw_sha256':digest,'raw_bytes':before.st_size,'raw_mtime_ns':before.st_mtime_ns,'read_only_stat_unchanged':True,
            'feature_status':status,'raw_storage_dtype':json.dumps(dtypes),'nominal_Ah':nominal,
            'phase_order_counts':json.dumps(dict(Counter(phase_order))),'observed_slot_first_cycle_number':cycle_numbers[0],
            'observed_slot_100_cycle_number':cycle_numbers[-1],'raw_soc_interval':json.dumps(raw.get('SOC_interval')),
            'unit_evidence':'BatteryLife field contract plus local preprocessing code; not independently checked against instrument acquisition files',
            'new_alignment':'same physical voltage V; negative-current contiguous phase; Ah/nameplate Ah; early-late current-matched',
            'sensor_precision':'NOT_VERIFIED','canonical_storage_dtype':str(stored.dtype),'legacy_cache_used_for_features':False})
        precision.append({'battery_id':s['file_name'],'domain':s['canonical_dataset_id'],'raw_field_resolution':resolution})
        if result:
            delta=np.asarray(result['delta']);q0=np.asarray(result['static']);q1=q0+delta
            error=(q1.astype(np.float16).astype(np.float64)-q0.astype(np.float16).astype(np.float64))-delta
            precision[-1]['float16_change_relative_RMS_error']=float(np.sqrt(np.nanmean(error**2))/max(np.sqrt(np.nanmean(delta**2)),1e-12))
        if s['file_name'] in selected[s['canonical_dataset_id']]:
            raw_prefix={**raw,'cycle_data':prefix}
            for mode,adapter in adapters.items():
                x,meta=adapter.reconstruct(raw_prefix,s['file_name']);x=x[:,:3]
                rounded=x.astype(np.float16);canonical=stored[lookup[s['file_name']],:,:3]
                diff=rounded.astype(np.float32)-canonical.astype(np.float32)
                branches.append({'battery_id':s['file_name'],'domain':s['canonical_dataset_id'],'branch':mode,
                    'exact_fraction_after_float16':float(np.mean(rounded==canonical)),'rms_difference':float(np.sqrt(np.mean(diff**2))),
                    'max_abs_difference':float(np.max(np.abs(diff))),'loader_sha256':adapter.loader_sha256,
                    'new_collision_free_identity':adapter.cache_identity(s['file_name'],digest),'future_values_passed':False})
        if n%10==0 or n==len(selection):
            csvwrite(OUT/'RAW_SOURCE_TRACE.csv',rows);csvwrite(OUT/'PHASE_ALIGNMENT_AUDIT.csv',phases)
            write(OUT/'ALIGNED_PREFIX_FEATURES.json',features);write(OUT/'RAW_PRECISION_AUDIT.json',precision)
            csvwrite(OUT/'CACHE_BRANCH_RECONSTRUCTION.csv',branches)
            print(json.dumps({'stage':'source_trace','read_files':n,'total':len(selection),'eligible':len(features),'wall_sec':time.time()-start}),flush=True)
        del raw,prefix;gc.collect()
    converter=[]
    for domain,c in lock['converter_paths_and_sha256'].items():
        assert sha(c['path'])==c['sha256']
        lines=Path(c['path']).read_text(encoding='utf-8').splitlines()
        snippets=[{'line':i+1,'code':line.strip()} for i,line in enumerate(lines) if any(k in line for k in ['voltage_in_V=','current_in_A=','capacity_in_Ah=','time_in_s=','1000','0.001','* 60','/ 3600'])]
        converter.append({'domain':domain,**c,'unit_conversion_evidence':snippets})
    write(OUT/'UNIT_CONVERSION_CODE_TRACE.json',converter)
    # Explicitly reproduce the cache-key collision without calling its cache IO.
    keys={}
    for mode,adapter in adapters.items():
        a=adapter.adapter;a.dataset_name='Li_ion';a.flag='train';a.max_trajectory_len=5000;a.args.seed=2021;a.alignment_check=True
        keys[mode]=a._get_cache_key()
    write(OUT/'TRACE_COMPLETE.json',{'status':'COMPLETE','raw_files':len(rows),'eligible_batteries':len(features),
        'per_domain_eligible':dict(Counter(next(r['domain'] for r in rows if r['battery_id']==bid) for bid in features)),
        'exclusions':dict(Counter(r['feature_status'] for r in rows)),'sampled_cache_branch_batteries':len(branches)//2,
        'legacy_keys':keys,'key_collision':len(set(keys.values()))==1,'future_labels_used':False,'future_raw_values_used':False,
        'read_only_stat_unchanged':True,'raw_acquisition_units_independently_verified':False,'wall_seconds':time.time()-start,
        'lock_sha256':sha(LOCK),'artifacts':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in {'.csv','.json'} and p.name!='TRACE_COMPLETE.json'}})

if __name__=='__main__':run()
