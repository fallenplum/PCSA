"""One-shot fixed87 condition recurrence coverage gate; no fitted model."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from condition_core import summarize_cycle,make_windows,first_event,selected_capacity_available,gate,capacity_displacement,stable,distribution
from prefix_reader import read_prefix

OUT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=True,allow_nan=False);f.write('\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    frozen=read(OUT/'FREEZE_RECEIPT.json')
    assert all(digest(OUT/n)==h for n,h in frozen['public_contract_sha256'].items())
    tests=read(OUT/'TESTS_DONE.json');assert tests['status']=='PASS' and tests['passed']==22
    assert all(digest(OUT/n)==h for n,h in tests['execution_source_sha256'].items())
    config=read(OUT/'local_private/SOURCE_CONFIG.json')
    prior=Path(config['prior_selection']);plan=read(prior);selected=plan['selected']
    assert len(selected)==87 and len({e['stable_id'] for e in selected})==87
    save(OUT/'local_private/SELECTION_REUSE.json',{'private_do_not_publish':True,'source':str(prior),
         'selection_file_sha256':digest(prior),'exact_selected_order_reused':True,'selected':selected,
         'raw_root':plan['raw_root'],'replacement_allowed':False})
    phase=read(OUT/'PHASE_CONTRACT.json')['domains'];root=Path(plan['raw_root']).resolve()
    save(OUT/'RUN_STARTED.json',{'started_utc':datetime.now(timezone.utc).isoformat(),'fixed_entities':87,
         'maximum_records_per_entity':200,'CPU_threads':1,'GPU':False,'selection_replacements':0,
         'protocol_frozen_before_raw_reads_and_capacity_differences':True,'one_shot_guard':True})
    started=time.monotonic();public=[];condition_events=[];opened=0
    for index,entry in enumerate(selected):
        domain=entry['domain'];verified=phase[domain]['status']=='CURRENT_CODE_VERIFIED'
        summary={'domain':domain,'phase_verified_in_current_code':verified,'records_decoded':0,
          'condition_usable_records':0,'complete_windows':0,'condition_usable_windows':0,'stable_windows':0,
          'stable_adjacent_AB_changes':0,'condition_event':False,'capacity_available':False,
          'temperature_available_records':0,'temperature_missing_or_partial_records':0,'rest_unknown_records':0,
          'irregular_spacing_records':0,'multiple_discharge_segment_records':0,'charge_unknown_records':0,
          'invalid_cycle_number_fields':0,'cycle_number_positive_gaps':0,'condition_missing_reasons':{},
          'no_event_reason':None,'status':'NO_EVENT','source_stat_unchanged':None,
          'event_temperature_unknown':None,'event_rest_unknown':None,'event_C_unstable_flag':None,
          'event_charge_unknown':None,'event_multiple_discharge_segments':None,
          'event_observed_durations_differ':None,'event_observed_temperatures_differ':None}
        private={'private_do_not_publish':True,'stable_id':entry['stable_id'],'battery_id':entry['battery_id'],
                 'domain':domain,'original_selection_index':index,'event':None}
        try:
            if len(entry['raw_candidates'])!=1:
                summary['no_event_reason']='RAW_NOT_FOUND_OR_AMBIGUOUS'
            else:
                meta=entry['raw_candidates'][0];path=Path(meta['path']).resolve();assert path.is_relative_to(root)
                before=path.stat();assert (before.st_size,before.st_mtime_ns)==(meta['bytes'],meta['mtime_ns'])
                with path.open('rb') as f:
                    opened+=1
                    extracted=read_prefix(f,lambda c,i:summarize_cycle(c,i,verified),200)
                after=path.stat();unchanged=(before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
                summary['source_stat_unchanged']=unchanged
                if not unchanged:raise RuntimeError('SOURCE_CHANGED_DURING_READ')
                rows=extracted.pop('rows');header=extracted.pop('header')
                embedded=header.get('cell_id')
                if isinstance(embedded,bytes):embedded=embedded.decode('utf-8')
                stem=lambda value:value[:-4] if value.endswith('.pkl') else value
                if not isinstance(embedded,str) or stem(embedded)!=stem(entry['battery_id']):raise ValueError('EMBEDDED_ID_NOT_CERTIFIED')
                conditions=[r['condition'] for r in rows]
                capacities=[r['capacity'] for r in rows]
                assert len(rows)<=200
                assert [r['ordinal'] for r in conditions]==list(range(1,len(rows)+1))
                windows=make_windows(conditions)
                event,diagnostics=first_event(windows)
                private.update(source={'path':str(path),'bytes':before.st_size,'mtime_ns':before.st_mtime_ns,
                                       'stat_unchanged':unchanged,**extracted},
                     condition_records=conditions,capacity_records=capacities,condition_windows=windows,event=event)
                summary.update(records_decoded=len(rows),**diagnostics)
                summary['condition_usable_records']=sum(c['usable'] for c in conditions)
                summary['temperature_available_records']=sum(c['temperature_available'] for c in conditions)
                summary['temperature_missing_or_partial_records']=sum(not c['temperature_available'] or c['temperature_summary_C']['finite_n']<c['temperature_summary_C']['n'] for c in conditions)
                summary['rest_unknown_records']=len(conditions)
                summary['irregular_spacing_records']=sum(c['irregular_sample_spacing'] is True for c in conditions)
                summary['multiple_discharge_segment_records']=sum(c['multiple_discharge_segments'] for c in conditions)
                summary['charge_unknown_records']=sum(not c['charge_available'] for c in conditions)
                summary['condition_missing_reasons']=dict(collections.Counter(reason for c in conditions for reason in c['reasons']))
                numeric=lambda v:isinstance(v,(int,float)) and np.isfinite(v) and float(v).is_integer()
                summary['invalid_cycle_number_fields']=sum(not numeric(c['cycle_number']) for c in conditions)
                summary['cycle_number_positive_gaps']=sum(b['cycle_number']-a['cycle_number']>1 for a,b in zip(conditions,conditions[1:]) if numeric(a['cycle_number']) and numeric(b['cycle_number']))
                if event is not None:
                    # The condition-only event is fixed before capacity availability is checked.
                    summary['condition_event']=True
                    assert first_event(windows[:event['C']+1])[0]==event
                    event_windows=[windows[event[k]] for k in ('A','B','C')]
                    summary['event_temperature_unknown']=any(w['temperature_unknown_or_partial'] for w in event_windows)
                    summary['event_rest_unknown']=True
                    summary['event_C_unstable_flag']=not stable(windows[event['C']])
                    summary['event_charge_unknown']=any(w['charge_phase_unknown'] for w in event_windows)
                    summary['event_multiple_discharge_segments']=any(w['multiple_discharge_segments'] for w in event_windows)
                    durations=[w['provided_duration_median_s'] for w in event_windows]
                    summary['event_observed_durations_differ']=len(set(durations))>1
                    temp=[w['temperature_median_C'] for w in event_windows]
                    summary['event_observed_temperatures_differ']=None if any(v is None for v in temp) else len(set(temp))>1
                    summary['capacity_available']=selected_capacity_available(event,capacities)
                    summary['status']='EVENT_WITH_CAPACITY' if summary['capacity_available'] else 'EVENT_CAPACITY_MISSING'
                else:
                    if not verified:summary['no_event_reason']='PHASE_CONVENTION_UNKNOWN'
                    elif diagnostics['condition_usable_windows']<3:summary['no_event_reason']='FEWER_THAN_THREE_USABLE_CONDITION_WINDOWS'
                    elif diagnostics['stable_adjacent_AB_changes']==0:summary['no_event_reason']='NO_STABLE_ADJACENT_AB_CHANGE'
                    else:summary['no_event_reason']='NO_RETURN_TO_A_ON_FIXED_GRID'
                del header,rows,conditions,capacities,windows
        except Exception as exc:
            summary.update(status='NO_EVENT',no_event_reason='READ_OR_FORMAT_'+type(exc).__name__)
            private['exception_private']=traceback.format_exc()
        save(OUT/'local_private'/f'entity_{index:03d}.json',private)
        condition_events.append({'stable_id':entry['stable_id'],'domain':domain,'event':private['event'],
                                 'condition_event':summary['condition_event'],'capacity_available':summary['capacity_available'],
                                 'status':summary['status'],'no_event_reason':summary['no_event_reason']})
        public.append(summary)
        print(json.dumps({'completed_entities':index+1,'fixed_entities':87,'domain':domain,
                          'condition_events_so_far':sum(s['condition_event'] for s in public)}),flush=True)
    save(OUT/'local_private/EVENTS_CONDITION_ONLY_AND_CAPACITY_AVAILABILITY.json',condition_events)
    coverage_gate=gate(public)
    by_domain=[]
    aggregate_fields=['records_decoded','condition_usable_records','complete_windows','condition_usable_windows','stable_windows',
       'stable_adjacent_AB_changes','temperature_available_records','temperature_missing_or_partial_records','rest_unknown_records',
       'irregular_spacing_records','multiple_discharge_segment_records','charge_unknown_records','invalid_cycle_number_fields','cycle_number_positive_gaps']
    confound_fields=['event_temperature_unknown','event_rest_unknown','event_C_unstable_flag','event_charge_unknown',
                     'event_multiple_discharge_segments','event_observed_durations_differ','event_observed_temperatures_differ']
    for domain in sorted(phase):
        rows=[s for s in public if s['domain']==domain]
        missing=collections.Counter();event_reasons=collections.Counter()
        for s in rows:
            missing.update(s['condition_missing_reasons'])
            if s['no_event_reason']:event_reasons[s['no_event_reason']]+=1
        by_domain.append({'domain':domain,'selected_entities':len(rows),'phase_contract_status':phase[domain]['status'],
          'condition_event_entities':sum(s['condition_event'] for s in rows),
          'capacity_usable_event_entities':sum(s['condition_event'] and s['capacity_available'] for s in rows),
          'NO_EVENT_entities':sum(not s['condition_event'] for s in rows),
          **{f:sum(s[f] for s in rows) for f in aggregate_fields},
          **{f+'_entities':sum(s[f] is True for s in rows) for f in confound_fields},
          'no_event_reason_counts':dict(event_reasons),'condition_missing_reason_counts':dict(missing)})
    save(OUT/'EVENT_COVERAGE.json',by_domain)
    write_csv(OUT/'EVENT_COVERAGE.csv',[{**r,'no_event_reason_counts':json.dumps(r['no_event_reason_counts'],sort_keys=True),
             'condition_missing_reason_counts':json.dumps(r['condition_missing_reason_counts'],sort_keys=True)} for r in by_domain])
    save(OUT/'COVERAGE_GATE.json',coverage_gate)
    missingness={'by_domain':[{'domain':r['domain'],**{f:r[f] for f in ('selected_entities','phase_contract_status','condition_missing_reason_counts','no_event_reason_counts','temperature_available_records','temperature_missing_or_partial_records','rest_unknown_records','charge_unknown_records')}} for r in by_domain]}
    save(OUT/'MISSINGNESS.json',missingness)
    confounds={'by_domain':[{'domain':r['domain'],'condition_event_entities':r['condition_event_entities'],
                  **{f+'_entities':r[f+'_entities'] for f in confound_fields}} for r in by_domain],
               'always_uncontrolled':['rest','historical producer/time compression binding','physical same-cell aliases','exposed development role'],
               'interpretation':'condition sensitivity only; no identified reversible/irreversible mechanism or causal decomposition'}
    save(OUT/'CONFOUNDS.json',confounds)
    result={'decision':'GO_EVENT_COVERAGE_DESCRIPTIVE_ONLY' if coverage_gate['pass'] else 'NO_GO_EVENT_COVERAGE',
            'coverage_gate':coverage_gate,'capacity_displacement_computed':False,'capacity_displacement_records':0,
            'event_selection_uses_capacity_values':False,'capacity_available_checks_use_validity_only':True,
            'synthetic_tests_passed':22,'source_stat_changed_entities':sum(s['source_stat_unchanged'] is False for s in public),
            'fixed_entities_completed':87,'new_identities_or_replacements':0,'publication':'LOCAL_ONLY_PENDING_REVIEW',
            'automatic_expansion':False,'models_fit':0,'new_horizons':0,'causal_or_mechanism_claim':False}
    if coverage_gate['pass']:
        descriptions=[]
        for index,s in enumerate(public):
            if not (s['condition_event'] and s['capacity_available']):continue
            saved=read(OUT/'local_private'/f'entity_{index:03d}.json')
            desc=capacity_displacement(saved['event'],saved['condition_windows'],saved['capacity_records'])
            descriptions.append({'domain':s['domain'],**desc})
            save(OUT/'local_private'/f'capacity_description_{index:03d}.json',desc)
        groups={}
        for domain in ['ALL']+sorted({s['domain'] for s in descriptions}):
            group=descriptions if domain=='ALL' else [s for s in descriptions if s['domain']==domain]
            groups[domain]={'events':len(group),'opposite_direction_AB_BC_count':sum(s['opposite_direction_AB_BC'] for s in group),
              'C_closer_to_A_than_B_count':sum(s['C_closer_to_A_than_B'] for s in group),
              'distributions':{key:distribution([s[key] for s in group]) for key in ('AB_Ah','BC_Ah','AC_Ah','within_A_MAD_Ah','within_A_range_Ah','return_fraction','same_condition_adjacent_D_fluctuation_Ah')},
              'ratios':{key:{'distribution':distribution([s[key]['value'] for s in group]),'statuses':dict(collections.Counter(s[key]['status'] for s in group))} for key in ('transition_to_within_A_fluctuation','transition_to_same_condition_local_fluctuation')}}
        save(OUT/'CAPACITY_DISPLACEMENT_SUMMARY.json',groups)
        result.update(capacity_displacement_computed=True,capacity_displacement_records=len(descriptions))
    else:
        assert not (OUT/'CAPACITY_DISPLACEMENT_SUMMARY.json').exists()
    save(OUT/'RESULTS.json',result)
    done={'status':'COMPLETE','finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-started,
          'fixed_raw_entities':87,'raw_entities_opened':opened,'entities_completed':len(public),
          'decoded_records_total':sum(s['records_decoded'] for s in public),'maximum_records_per_entity':200,
          'condition_event_entities':sum(s['condition_event'] for s in public),
          'capacity_usable_event_entities':coverage_gate['usable_event_entities'],'event_sources':coverage_gate['usable_event_sources'],
          'decision':result['decision'],'capacity_displacement_computed':result['capacity_displacement_computed'],
          'CPU_threads':1,'GPU':False,'models_fit':0,'weights_loaded':0,'formal_test_scoring':0,
          'new_target_horizons':0,'extra_metadata_collections':0,'source_or_old_workspace_writes':0,
          'selection_replacements':0,'source_stat_changed_entities':result['source_stat_changed_entities'],
          'publication':'NOT_ATTEMPTED','stop':'STOP_AT_FROZEN_GATE_NO_AUTOMATIC_EXPANSION','blockers':[]}
    save(OUT/'GATE_DONE.json',done);print(json.dumps(done),flush=True)

if __name__=='__main__':main()
