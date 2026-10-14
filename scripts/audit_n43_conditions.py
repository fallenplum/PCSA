"""Read archived top-level metadata, reuse observed prefix conditions; no inferred labels."""
import csv, pickle, time, gc
from collections import Counter
from n43_common import *


class HashReader:
    def __init__(self,handle):self.handle=handle;self.digest=hashlib.sha256();self.bytes=0
    def read(self,n=-1):
        v=self.handle.read(n);self.digest.update(v);self.bytes+=len(v);return v
    def readline(self,n=-1):
        v=self.handle.readline(n);self.digest.update(v);self.bytes+=len(v);return v


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    return value


def present(v):return v is not None and str(v).strip().lower() not in ('','none','nan','unknown','[]')


def rate(steps):
    found=[]
    for step in steps if isinstance(steps,(list,tuple)) else []:
        try:
            x=float(step.get('rate_in_C'))
            if np.isfinite(x) and x>0:found.append(x)
        except (TypeError,ValueError,AttributeError):pass
    return max(found) if found else None


def main():
    lock=json.loads(LOCK.read_text());start=time.time()
    manifest=json.loads((ROOT.parent/'_n36_change_context_worktree/results/li_prefix_operating_features/MANIFEST.json').read_text())
    assert sha(FEATURES)==lock['features_sha256']
    prior_rows={}
    with (ROOT/'results/n37/RAW_SOURCE_TRACE.csv').open(encoding='utf-8-sig',newline='') as f:
        prior_rows={r['battery_id']:r for r in csv.DictReader(f)}
    receipt=OUT/'CONDITION_METADATA_COMPLETE.json';path=OUT/'ARCHIVED_METADATA.json'
    if receipt.exists():
        old=json.loads(receipt.read_text());assert old['status']=='COMPLETE' and sha(path)==old['metadata_sha256']
        records=json.loads(path.read_text())
    else:
        records=[]
        for i,row in enumerate(manifest['raw_identity']):
            file=Path(row['raw_path']);before=file.stat()
            with file.open('rb') as raw:
                reader=HashReader(raw);obj=pickle.load(reader)
                tail=reader.read();assert not tail
            fields={key:clean(obj.get(key)) for key in ['form_factor','anode_material','cathode_material',
                'electrolyte_material','nominal_capacity_in_Ah','charge_protocol','discharge_protocol','SOC_interval']}
            after=file.stat();digest=reader.digest.hexdigest()
            assert before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns
            if row['file_name'] in prior_rows:assert digest==prior_rows[row['file_name']]['raw_sha256']
            records.append({'battery_id':row['file_name'],'domain':row['canonical_dataset_id'],
                'raw_sha256':digest,'raw_bytes':before.st_size,'read_only_size_mtime_unchanged':True,
                'charge_max_rate_C':rate(fields['charge_protocol']),
                'discharge_max_rate_C':rate(fields['discharge_protocol']),**fields})
            del obj;gc.collect()
            if (i+1)%50==0:print(json.dumps({'metadata_files':i+1,'total':len(manifest['raw_identity']),
                                           'seconds':time.time()-start}),flush=True)
        assert len(records)==576
        jwrite(path,records)
        jwrite(receipt,{'status':'COMPLETE','files':len(records),'metadata_sha256':sha(path),
            'raw_read_only':True,'new_raw_arrays_saved':False,'future_labels_used':False,
            'byte_boundary':'pickle reads complete file; only archived top-level metadata retained',
            'legacy_source_hashes_rechecked':len(set(prior_rows)&{r['battery_id'] for r in records}),
            'seconds':time.time()-start,'lock_sha256':sha(LOCK)})
    by_id={r['battery_id']:r for r in records};coverage=[];support=[];eligible=[];bins=[]
    with np.load(FEATURES,allow_pickle=False) as a:
        ids=a['file_name'].astype(str);domains=a['canonical_dataset_id'].astype(str)
        for k in lock['cutoffs']:
            for d in sorted(set(domains)):
                ix=np.flatnonzero(domains==d);rows=[by_id[ids[i]] for i in ix]
                temperature=np.array([float(np.mean(a['temperature_mean_C'][i,:k][a['temperature_valid'][i,:k]]))
                    if a['temperature_valid'][i,:k].any() else np.nan for i in ix])
                available=np.mean(a['temperature_valid'][ix,:k],1)>=.8
                current=np.nanmean(a['current_p95_abs_C_rate'][ix,:k],1)
                tb=np.floor(temperature/10);cb=np.round(np.log2(np.maximum(current,.125)))
                cats=[str(r['cathode_material']) if present(r['cathode_material']) else '' for r in rows]
                pc=[hashlib.sha256(json.dumps(r['charge_protocol'],sort_keys=True).encode()).hexdigest()[:12]
                    if present(r['charge_protocol']) else '' for r in rows]
                pairs=[(str(tb[j]) if available[j] else '',str(cb[j]),cats[j],pc[j]) for j in range(len(ix))]
                for j,idx in enumerate(ix):
                    bins.append({'battery_id':ids[idx],'domain':d,'K':k,'temperature_available':bool(available[j]),
                        'temperature_mean_C':float(temperature[j]) if np.isfinite(temperature[j]) else None,
                        'temperature_bin':pairs[j][0],'rate_p95_mean_C':float(current[j]),'rate_bin':pairs[j][1],
                        'cathode_bin':cats[j],'protocol_bin':pc[j]})
                coverage.append({'domain':d,'K':k,'batteries':len(ix),'temperature_80pct_complete':int(available.sum()),
                    'temperature_valid_cycle_fraction':float(a['temperature_valid'][ix,:k].mean()),
                    'current_valid_cycle_fraction':float(a['current_valid'][ix,:k].mean()),
                    'duration_valid_cycle_fraction':float(a['duration_valid'][ix,:k].mean()),
                    'cathode_complete':sum(present(r['cathode_material']) for r in rows),
                    'anode_complete':sum(present(r['anode_material']) for r in rows),
                    'charge_protocol_complete':sum(present(r['charge_protocol']) for r in rows),
                    'discharge_protocol_complete':sum(present(r['discharge_protocol']) for r in rows),
                    'distinct_real_cathodes':len(set(cats)-{''}),'distinct_archived_charge_protocols':len(set(pc)-{''})})
    table={(r['battery_id'],r['K']):r for r in bins}
    for task in lock['tasks']:
        tid=taskname(task);contract=lock['source_contracts'][tid]
        for k in lock['cutoffs']:
            for feature in ['temperature_bin','rate_bin','cathode_bin','protocol_bin']:
                counts=Counter(table[(bid,k)][feature] for bid in contract['ids']['train'] if table[(bid,k)][feature]!='')
                target=[table[(bid,k)][feature] for bid in contract['ids']['inner']]
                known=[v for v in target if v!='']
                support.append({'task':tid,'K':k,'feature':feature,'source_complete':sum(counts.values()),
                    'source_distinct_bins':len(counts),'source_supported_bins_min5':sum(n>=5 for n in counts.values()),
                    'inner_complete':len(known),'inner_supported_by_source_min5':sum(counts[v]>=5 for v in known),
                    'inner_missing':len(target)-len(known),'source_bin_counts':json.dumps(counts,sort_keys=True)})
            trids=contract['ids']['train']
            for d in sorted({by_id[b]['domain'] for b in trids}):
                candidates=[b for b in trids if by_id[b]['domain']==d]
                for feature in ['temperature_bin','rate_bin','cathode_bin','protocol_bin']:
                    complete=[b for b in candidates if table[(b,k)][feature]!='']
                    counts=Counter(table[(b,k)][feature] for b in complete)
                    accepted={v for v,n in counts.items() if n>=5}
                    keep=[b for b in complete if table[(b,k)][feature] in accepted]
                    if len(accepted)>=2 and len(keep)>=20 and len(complete)>=.8*len(candidates):
                        eligible.append({'task':tid,'K':k,'domain':d,'condition':feature,'ids':keep,
                            'bins':{b:table[(b,k)][feature] for b in keep},'selection_uses_future_labels':False})
    cwrite(OUT/'CONDITION_COVERAGE.csv',coverage);cwrite(OUT/'CONDITION_SUPPORT.csv',support)
    cwrite(OUT/'OBSERVED_CONDITION_BINS.csv',bins);jwrite(OUT/'ELIGIBLE_SOURCE_CONDITION_SUBSETS.json',eligible)
    print(json.dumps({'metadata_files':len(records),'eligible_subsets':len(eligible),
        'coverage_rows':len(coverage),'support_rows':len(support),'source_only_subset_selection':True}))


if __name__=='__main__':main()
