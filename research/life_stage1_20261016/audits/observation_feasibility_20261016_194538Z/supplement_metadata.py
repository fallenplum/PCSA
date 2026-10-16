"""Same ten frozen identities only: timestamp join and stored anomaly metadata.

Does not repeat capacity checks or generate corrected values. Current-code anchor
bounds are interpretations, not certified historical dependencies.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import pickle
import time
import numpy as np
from feasibility_core import exact_cycle_map,coordinate_audit
from audit_records import scalar_numbers,sha

def bound(anomalies,anchor_points,length,mapping,cutoff=100):
    touches=cross=invalid=0
    for a in anomalies:
        try:start=int(a['start_idx']);end=int(a['end_idx'])
        except (KeyError,ValueError,TypeError):invalid+=1;continue
        if not 0<=start<=end<length:invalid+=1;continue
        affected=[i for i in mapping[start:end+1] if i is not None]
        if any(i<cutoff for i in affected):
            touches+=1
            if isinstance(anchor_points,(int,float)) and anchor_points>0:
                last=min(length-1,end+int(anchor_points));donors=[i for i in mapping[end+1:last+1] if i is not None]
                if any(i>=cutoff for i in donors) or any(i is None for i in mapping[end+1:last+1]):cross+=1
    return {'stored_regions_touching_first100_raw_records':touches,'potential_post_cutoff_anchor_regions_under_current_code':cross,'invalid_region_records':invalid,'actual_producer_dependency_certified':False}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out
    if (out/'METADATA_SUPPLEMENT.json').exists():raise RuntimeError('Supplement already complete')
    # Two synthetic assertions for inclusive region endpoints and cutoff anchors.
    assert bound([{'start_idx':90,'end_idx':98}],5,150,list(range(150)))['potential_post_cutoff_anchor_regions_under_current_code']==1
    assert bound([{'start_idx':110,'end_idx':120}],5,150,list(range(150)))['stored_regions_touching_first100_raw_records']==0
    private=json.loads((out/'local_private/current_input_evidence.json').read_text(encoding='utf-8'))
    assert len(private['records'])==10
    rows=[];start=time.monotonic();raw_reads=soh_reads=0
    for entry in private['records']:
        row={'domain':entry['domain'],'same_frozen_identity':True}
        if 'raw_snapshot' not in entry or 'processed_snapshot' not in entry:
            row['status']='UNKNOWN_INPUT_NOT_AVAILABLE';rows.append(row);continue
        loaded=[]
        for key in ('raw_snapshot','processed_snapshot'):
            snapshot=entry[key];p=Path(snapshot['path']);st=p.stat()
            assert st.st_size==snapshot['bytes'] and st.st_mtime_ns==snapshot['mtime_ns'] and sha(p)==snapshot['sha256'],'Current file changed; stop, no replacement'
            with p.open('rb') as f:loaded.append(pickle.load(f))
            after=p.stat();assert (after.st_size,after.st_mtime_ns)==(st.st_size,st.st_mtime_ns)
        raw,soh=loaded;raw_reads+=1;soh_reads+=1
        numbers,coord=coordinate_audit(raw['cycle_data'])
        mapping=exact_cycle_map(numbers,scalar_numbers(soh['cycle_numbers']))
        times=[]
        for c in raw['cycle_data']:
            a=np.asarray(c.get('time_in_s',[]),dtype=float);times.append(float(a[0]) if a.ndim==1 and len(a) and np.isfinite(a[0]) else float('nan'))
        times=np.array(times);st=np.asarray(soh.get('cycle_start_time_in_s',[]),dtype=float)
        row['raw_first_time_finite_records']=int(np.isfinite(times).sum())
        row['raw_first_time_strictly_increasing']=bool(np.isfinite(times).all() and np.all(np.diff(times)>0))
        row['raw_first_time_restarts_or_nonincreases']=int((np.diff(times)<=0).sum())
        row['SOH_time_vector_matches_coordinate_length']=len(st)==len(mapping)
        pairs=[(i,j) for i,j in enumerate(mapping) if j is not None and i<len(st) and np.isfinite(times[j]) and np.isfinite(st[i])]
        row['metadata_joined_time_pairs']=len(pairs)
        row['stored_time_values_equal_after_metadata_join']=sum(bool(np.isclose(st[i],times[j],rtol=0,atol=1e-6)) for i,j in pairs)
        row['raw_hardware_or_wall_clock_time_certified']=False
        anomalies=soh.get('anomalies',[]);params=soh.get('processing_params',{})
        if entry['domain'] in ('RWTH','SNL'):
            row['anomaly_dependency_bound']=bound(anomalies,params.get('anchor_points'),len(mapping),mapping)
            row['code_rule']='CURRENT RWTH/SNL inclusive anomaly range; up to anchor_points later positions; producer version not bound'
        else:row['anomaly_dependency_bound']='NOT_INFERRED_FROM_OTHER_PROCESSORS'
        row['status']='CURRENT_METADATA_CHECKED; PREFIX_DEPENDENCY_AND_PHYSICAL_TIME_REMAIN_UNKNOWN'
        rows.append(row);del raw,soh,loaded
    obj={'finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-start,
         'unique_selected_identities':10,'new_identities':0,'additional_raw_deserializations_same_identities':raw_reads,
         'additional_SOH_deserializations_same_identities':soh_reads,'capacity_rechecks':0,'synthetic_assertions_passed':2,
         'new_interpolated_values':0,'models_or_scores':0,'source_files_modified':False,'rows':rows}
    with (out/'METADATA_SUPPLEMENT.json').open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2);f.write('\n')
    print(json.dumps({'status':'COMPLETE','same_selected_identities':10,'new_identities':0,'seconds':obj['elapsed_seconds'],'synthetic_assertions':2}))

if __name__=='__main__':main()
