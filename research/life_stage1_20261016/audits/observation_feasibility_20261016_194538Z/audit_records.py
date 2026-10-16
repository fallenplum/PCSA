"""One-shot <=10-record current-data audit. No model, interpolation or corpus build."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pickle
import time
import traceback
import numpy as np
from feasibility_core import id_matches,capacity_record,prefix_capacity_audit,coordinate_audit,exact_cycle_map,rpt_dependency

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(out,name,obj):
    p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def scalar_numbers(values):
    out=[]
    for x in values:
        if isinstance(x,(int,np.integer)):out.append(int(x))
        elif isinstance(x,(float,np.floating)) and np.isfinite(x) and float(x).is_integer():out.append(int(x))
        else:raise ValueError('Invalid numeric coordinate')
    return out
def dimension(source,status,reason):return {'evidence_class':source,'status':status,'reason':reason}

def inspect(raw,soh,expected):
    result={};raw_id=id_matches(expected,raw.get('cell_id'));result['raw_embedded_identity_matches']=raw_id
    cycles=raw.get('cycle_data')
    if not isinstance(cycles,(list,tuple)) or not all(isinstance(c,dict) for c in cycles):raise ValueError('Unsupported raw cycle schema')
    n=len(cycles);result['retained_records']=n
    numbers,coord=coordinate_audit(cycles);result['raw_coordinate_summary']=coord
    prefix=prefix_capacity_audit(cycles,100);result['prefix_capacity_summary']=prefix
    phase=Counter();future_usable=0;all_usable=0
    for i,cycle in enumerate(cycles):
        row=capacity_record(cycle);all_usable+=row['usable']
        if i>=100:future_usable+=row['usable']
        for k in ('current_length_matches','negative_current_present','positive_capacity_at_negative_current','time_array_complete','time_nondecreasing_within_record'):
            phase[k]+=bool(row.get(k,False))
    result['future_positive_finite_capacity_records']=future_usable
    result['all_positive_finite_capacity_records']=all_usable
    result['channel_and_time_summary']=dict(phase)
    nominal=raw.get('nominal_capacity_in_Ah');soc=raw.get('SOC_interval')
    result['nominal_capacity_Ah_present_positive']=bool(isinstance(nominal,(int,float,np.number)) and np.isfinite(nominal) and nominal>0)
    try:a,b=map(float,soc);soc_ok=bool(np.isfinite(a) and np.isfinite(b) and 0<=a<b<=1)
    except (TypeError,ValueError):soc_ok=False
    result['SOC_interval_well_formed']=soc_ok
    starts=raw.get('cycle_start_times',{})
    result['global_cycle_start_time_fields']=sorted(starts.keys()) if isinstance(starts,dict) else []
    result['global_discharge_start_count']=len(starts.get('discharge_start',[])) if isinstance(starts,dict) else 0
    result['explicit_physical_serial_field_present']=any(k in raw for k in ('serial_number','physical_cell_serial','hardware_cell_id'))
    result['explicit_observation_provenance_fields_present']=any(k in raw for k in ('observation_mask','raw_observation_mask','measurement_provenance'))
    if raw_id is False:
        result['raw_record_contract']=dimension('CURRENT_FILE','FAIL','EMBEDDED_ID_CONTRADICTS_SELECTED_ID')
    elif n<=100 or not prefix['complete'] or future_usable==0:
        result['raw_record_contract']=dimension('CURRENT_FILE','FAIL','FIRST100_OR_FUTURE_DIRECT_CAPACITY_CONTRACT_UNSATISFIED')
    elif coord['duplicate_cycle_numbers']:
        result['raw_record_contract']=dimension('CURRENT_FILE','FAIL','DUPLICATE_CYCLE_COORDINATES_NO_UNIQUE_JOIN')
    elif raw_id is None or not coord['strictly_increasing_cycle_numbers'] or not result['nominal_capacity_Ah_present_positive'] or phase['current_length_matches']!=n:
        result['raw_record_contract']=dimension('CURRENT_FILE','UNKNOWN','CAPACITY_RECORDS_EXIST_BUT_ID_COORDINATE_OR_CHANNEL_METADATA_INCOMPLETE')
    else:
        result['raw_record_contract']=dimension('CURRENT_FILE','PASS','CURRENT_RECORD_LEVEL_AH_CONTRACT_ONLY; NOT_SENSOR_OR_PHYSICAL_ID_CERTIFICATION')
    result['processed_SOH_mapping']=dimension('CURRENT_FILE','UNKNOWN','PROCESSED_SOH_NOT_AVAILABLE')
    result['prefix_dependency']=dimension('HISTORICAL_UNKNOWN','UNKNOWN','NO_CERTIFIED_PER_POINT_SOURCE_DEPENDENCY')
    if soh is not None:
        sid=id_matches(expected,soh.get('cell_id'));result['processed_embedded_identity_matches']=sid
        result['processed_file_field_presence']={k:k in soh for k in ('SOH','SOH_original','cycle_numbers','rpt_smoothed_regions','processing_params','cycle_start_time_in_s','cycle_start_datetime','anomalies')}
        params=soh.get('processing_params',{});result['processing_parameter_names']=sorted(params) if isinstance(params,dict) else []
        regions=soh.get('rpt_smoothed_regions',[]);regions=regions if isinstance(regions,list) else []
        anomalies=soh.get('anomalies',[]);anomalies=anomalies if isinstance(anomalies,list) else []
        result['stored_anomaly_count']=len(anomalies)
        result['stored_anomaly_field_names']=sorted({k for r in anomalies if isinstance(r,dict) for k in r})
        y=np.asarray(soh.get('SOH',[]),dtype=float);result['processed_SOH_length']=len(y)
        result['processed_SOH_finite']=bool(y.ndim==1 and np.isfinite(y).all())
        mapping=None
        if sid is False:
            result['processed_SOH_mapping']=dimension('CURRENT_FILE','FAIL','PROCESSED_EMBEDDED_ID_CONTRADICTION')
        elif 'cycle_numbers' not in soh or y.ndim!=1 or len(soh['cycle_numbers'])!=len(y):
            result['processed_SOH_mapping']=dimension('CURRENT_FILE','UNKNOWN','MISSING_OR_INCONSISTENT_COORDINATE_VECTOR')
        elif coord['invalid_cycle_number_records'] or coord['duplicate_cycle_numbers']:
            result['processed_SOH_mapping']=dimension('CURRENT_FILE','FAIL','RAW_COORDINATE_MAPPING_NOT_UNIQUE')
        else:
            try:
                ns=scalar_numbers(soh['cycle_numbers']);mapping=exact_cycle_map(numbers,ns)
                matched=sum(x is not None for x in mapping);prefix_covered={x for x in mapping if x is not None and x<100}
                result['SOH_rows_joined_to_raw_cycle_number']=matched
                result['SOH_rows_without_raw_cycle_number']=len(mapping)-matched
                result['first100_raw_coordinates_covered_by_SOH']=len(prefix_covered)
                result['SOH_mapping_order_increasing']=all(b>a for a,b in zip([x for x in mapping if x is not None],[x for x in mapping if x is not None][1:]))
                result['processed_SOH_mapping']=dimension('CURRENT_FILE','PASS' if matched==len(mapping) and len(prefix_covered)==100 and sid is True else 'UNKNOWN',
                    'EXACT_METADATA_COORDINATE_JOIN; NOT_HISTORICAL_PRODUCER_PROOF' if matched==len(mapping) and len(prefix_covered)==100 and sid is True else 'PARTIAL_COORDINATE_JOIN_OR_UNCERTIFIED_ID')
            except ValueError:
                result['processed_SOH_mapping']=dimension('CURRENT_FILE','FAIL','DUPLICATE_OR_INVALID_SOH_CYCLE_COORDINATE')
        dep=rpt_dependency(regions,params,len(y),mapping,100);result['RPT_dependency_summary']=dep
        if dep['potential_cross_cutoff_by_current_code']:
            result['prefix_dependency']=dimension('CURRENT_CODE_INTERPRETATION','UNKNOWN','STORED_PREFIX_REGION_WOULD_USE_POST_CUTOFF_ANCHORS_UNDER_CURRENT_CODE')
        original=soh.get('SOH_original')
        if original is not None:
            original=np.asarray(original,dtype=float)
            result['SOH_original_length_matches']=original.shape==y.shape
            if original.shape==y.shape:
                selected=[i for i,x in enumerate(mapping) if x is not None and x<100] if mapping is not None else list(range(min(100,len(y))))
                result['processed_prefix_points_differ_from_SOH_original']=int((~np.isclose(y[selected],original[selected],rtol=0,atol=1e-8,equal_nan=True)).sum())
                result['prefix_difference_basis']='exact raw-cycle-number join' if mapping is not None else 'SOH ordinal only; mapping unknown'
        result['processed_time_vector_lengths']={k:len(soh.get(k,[])) for k in ('cycle_start_time_in_s','cycle_start_datetime') if isinstance(soh.get(k,[]),(list,tuple,np.ndarray))}
    result['measurement_provenance']=dimension('HISTORICAL_UNKNOWN','UNKNOWN','PROVIDED_BATTERYLIFE_RECORDS_ARE_NOT_INSTRUMENT_LEVEL_OR_POINT_PROVENANCE_CERTIFICATION')
    result['physical_identity']=dimension('HISTORICAL_UNKNOWN','UNKNOWN','FILENAME_AND_EMBEDDED_ID_DO_NOT_CERTIFY_PHYSICAL_SAME_CELL')
    result['overall_status']='FAIL' if result['raw_record_contract']['status']=='FAIL' or result['processed_SOH_mapping']['status']=='FAIL' else 'UNKNOWN'
    result['new_raw_record_task_contract_candidate']=result['raw_record_contract']['status']=='PASS'
    result['history_recovery_claim']=False
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--raw-root',type=Path,required=True);ap.add_argument('--processed-root',type=Path,required=True);args=ap.parse_args()
    out=args.out.resolve();cfg=read(out/'AUDIT_PROTOCOL.json');plan=read(out/'local_private/located_files.json')
    if (out/'RUN_STARTED.json').exists():raise RuntimeError('One-shot audit already started; inspect saved units, do not repeat')
    assert read(out/'TESTS_DONE.json')['status']=='PASS'
    assert len(plan['records'])==10
    start=time.monotonic();save(out,'RUN_STARTED.json',{'started_utc':datetime.now(timezone.utc).isoformat(),'maximum_identities':10,'CPU_threads':1,'models':0})
    results=[];private=[];opened_raw=0;opened_soh=0
    for r in plan['records']:
        domain=r['domain'];public={'domain':domain};secret={'domain':domain,'battery_id':r['battery_id']}
        try:
            if time.monotonic()-start>cfg['runtime']['max_audit_seconds']:raise TimeoutError('Audit resource cap')
            if len(r['raw'])!=1:
                public.update(overall_status='FAIL',reason='RAW_ID_MISSING_OR_AMBIGUOUS',new_raw_record_task_contract_candidate=False)
            else:
                def load_selected(meta,root,cap):
                    p=Path(meta['path']).resolve()
                    if not p.is_relative_to(root.resolve()):raise ValueError('Selected path escaped declared root')
                    st=p.stat()
                    if st.st_size!=meta['bytes'] or st.st_mtime_ns!=meta['mtime_ns']:raise ValueError('Input changed after location freeze')
                    if st.st_size>cap:raise MemoryError('File exceeds frozen resource cap')
                    fingerprint=sha(p)
                    with p.open('rb') as f:value=pickle.load(f)
                    after=p.stat()
                    if (after.st_size,after.st_mtime_ns)!=(st.st_size,st.st_mtime_ns):raise ValueError('Source changed during read')
                    return value,{'path':str(p),'sha256':fingerprint,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'stat_unchanged':True}
                raw,raw_meta=load_selected(r['raw'][0],args.raw_root,cfg['runtime']['max_raw_file_bytes']);opened_raw+=1;secret['raw_snapshot']=raw_meta
                soh=None
                if len(r['processed_SOH'])==1:
                    soh,soh_meta=load_selected(r['processed_SOH'][0],args.processed_root,cfg['runtime']['max_processed_file_bytes']);opened_soh+=1;secret['processed_snapshot']=soh_meta
                public.update(inspect(raw,soh,r['battery_id']))
                if len(r['processed_SOH'])>1:public['processed_SOH_mapping']=dimension('CURRENT_FILE','FAIL','MULTIPLE_PROCESSED_CANDIDATES');public['overall_status']='FAIL'
                if len(r['processed_SOH'])==0:public['processed_file_location_status']='FAIL_MISSING_FIXED_RECORD_FILE'
                del raw,soh
        except Exception as exc:
            public.update(overall_status='UNKNOWN' if isinstance(exc,(MemoryError,TimeoutError)) else 'FAIL',reason='READ_OR_SCHEMA_'+type(exc).__name__,new_raw_record_task_contract_candidate=False)
            secret['exception']=traceback.format_exc()
        save(out,f'domains/{domain}.json',public);results.append(public);private.append(secret)
        print(json.dumps({'domain':domain,'overall':public['overall_status'],'raw_contract':public.get('raw_record_contract',{}).get('status'),'SOH_mapping':public.get('processed_SOH_mapping',{}).get('status'),'raw_task_candidate':public['new_raw_record_task_contract_candidate']}),flush=True)
    save(out,'local_private/current_input_evidence.json',{'private_do_not_publish':True,'records':private})
    save(out,'DOMAIN_RESULTS.json',results)
    done={'status':'COMPLETE','audit_id':cfg['audit_id'],'selected_identities':10,'replacement_identities':0,
          'raw_records_opened':opened_raw,'processed_records_opened':opened_soh,'elapsed_seconds':time.monotonic()-start,
          'overall_counts':dict(Counter(r['overall_status'] for r in results)),
          'raw_contract_candidate_domains':[r['domain'] for r in results if r['new_raw_record_task_contract_candidate']],
          'historical_lineage_certified':False,'sensor_level_measured_targets_certified':False,
          'new_interpolated_or_extrapolated_values':0,'new_targets_or_corpus_written':0,'new_model_training_or_inference':0,
          'future_labels_used_to_correct_inputs':False,'source_files_modified':False,'identities_or_input_snapshots_exported_publicly':False,'publication':'LOCAL_ONLY'}
    save(out,'AUDIT_DONE.json',done);print(json.dumps(done),flush=True)

if __name__=='__main__':main()
