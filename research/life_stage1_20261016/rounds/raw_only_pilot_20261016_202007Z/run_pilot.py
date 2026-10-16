"""One-shot bounded pilot; all identities and per-record values stay private."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import traceback
import numpy as np
from pilot_core import extract_inputs, extract_target, unit_status, predictions, metrics, coverage_gate, fixed_pairs, difference_distribution
from prefix_reader import read_prefix

OUT=Path(__file__).resolve().parent

def save(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=True,allow_nan=False);f.write('\n')

def write_csv(path,rows,fields=None):
    fields=fields or list(rows[0])
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    frozen=json.loads((OUT/'FREEZE_RECEIPT.json').read_text(encoding='utf-8'))
    assert digest(OUT/'FROZEN_PROTOCOL.json')==frozen['protocol_sha256']
    tests=json.loads((OUT/'TESTS_DONE.json').read_text(encoding='utf-8'))
    assert tests['status']=='PASS'
    for name,sha in tests['executable_source_sha256'].items():
        assert digest(OUT/name)==sha, 'Source changed since synthetic tests'
    plan=json.loads((OUT/'local_private/SELECTION.json').read_text(encoding='utf-8'))
    selected=plan['selected'];root=Path(plan['raw_root']).resolve()
    assert len(selected)<=100 and len({r['stable_id'] for r in selected})==len(selected)
    save(OUT/'RUN_STARTED.json',{'started_utc':datetime.now(timezone.utc).isoformat(),
         'entities_fixed':len(selected),'max_entities':100,'maximum_decoded_retained_records_per_entity':200,
         'CPU_threads':1,'GPU':False,'Python':platform.python_version(),'NumPy':np.__version__,
         'no_rerun_guard':True})
    start=time.monotonic();usable=[];public=[];private=[];opened=0;invariant_checks=0;invariant_failure=False
    for index,entry in enumerate(selected):
        record={'domain':entry['domain'],'stable_id':entry['stable_id'],'battery_id':entry['battery_id'],
                'selection_index':index,'reasons':[],'eligible':False}
        summary={'domain':entry['domain'],'eligible':False,'retained_records_decoded':0,
                 'cycle_number_positive_gaps':0,'invalid_cycle_number_fields':0,'duplicate_cycle_numbers':0,
                 'cycle_number_nonincreases':0,'invalid_Q_first100':0,'invalid_Q_middle101_199':0,
                 'nonfinite_capacity_samples':0,'invalid_Q_reasons':{},'prefix_invariant_checked':False,
                 'prefix_invariant_pass':None,'source_stat_unchanged':None,
                 'nominal_metadata_present':False,'SOC_metadata_present':False}
        if len(entry['raw_candidates'])!=1:
            record['reasons'].append('RAW_NOT_FOUND' if not entry['raw_candidates'] else 'RAW_AMBIGUOUS')
        else:
            meta=entry['raw_candidates'][0];p=Path(meta['path']).resolve()
            try:
                assert p.is_relative_to(root), 'RAW_OUTSIDE_APPROVED_ROOT'
                before=p.stat()
                assert (before.st_size,before.st_mtime_ns)==(meta['bytes'],meta['mtime_ns']), 'RAW_CHANGED_SINCE_SELECTION'
                with p.open('rb') as f:
                    opened+=1
                    extracted=read_prefix(f,200)
                after=p.stat()
                unchanged=(before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
                summary['source_stat_unchanged']=unchanged
                if not unchanged:
                    record['reasons'].append('SOURCE_STAT_CHANGED_DURING_READ')
                rows=extracted.pop('rows');header=extracted.pop('header')
                record['source']={'path':str(p),'bytes':before.st_size,'mtime_ns':before.st_mtime_ns,
                                  'stat_unchanged':unchanged,**extracted}
                record['retained_index_mapping_and_capacity_summaries']=rows
                record['original_file_metadata_field_names']=sorted(str(k) for k in header)
                summary.update(retained_records_decoded=len(rows),
                               nominal_metadata_present='nominal_capacity_in_Ah' in header,
                               SOC_metadata_present='SOC_interval' in header)
                embedded=header.get('cell_id')
                if isinstance(embedded,bytes):embedded=embedded.decode('utf-8')
                stem=lambda x:x[:-4] if x.endswith('.pkl') else x
                if not isinstance(embedded,str):
                    record['reasons'].append('EMBEDDED_ID_NOT_AVAILABLE_IN_DECODED_HEADER')
                elif stem(embedded)!=stem(entry['battery_id']):
                    record['reasons'].append('EMBEDDED_ID_CONTRADICTION')
                header_units,explicit=unit_status(header)
                record['explicit_header_capacity_units']=explicit
                if not header_units:record['reasons'].append('CONFLICTING_HEADER_CAPACITY_UNITS')
                numbers=[r['cycle_number'] for r in rows if r['cycle_number_numeric_integer']]
                summary['invalid_cycle_number_fields']=sum(not r['cycle_number_numeric_integer'] for r in rows)
                summary['duplicate_cycle_numbers']=len(numbers)-len(set(numbers))
                adjacent=[(a['cycle_number'],b['cycle_number']) for a,b in zip(rows,rows[1:])
                          if a['cycle_number_numeric_integer'] and b['cycle_number_numeric_integer']]
                summary['cycle_number_positive_gaps']=sum(b-a>1 for a,b in adjacent)
                summary['cycle_number_nonincreases']=sum(b<=a for a,b in adjacent)
                summary['invalid_Q_first100']=sum(not r['usable'] for r in rows[:100])
                summary['invalid_Q_middle101_199']=sum(not r['usable'] for r in rows[100:199])
                summary['invalid_Q_reasons']=dict(collections.Counter(r['reason'] for r in rows if not r['usable']))
                summary['nonfinite_capacity_samples']=sum(r.get('nonfinite_samples',0) for r in rows)
                if len(rows)<200:record['reasons'].append('FEWER_THAN_200_RETAINED_RECORDS')
                if len(rows)>=100 and not rows[99]['usable']:record['reasons'].append('INVALID_Q100')
                if summary['invalid_Q_first100']:record['reasons'].append('INVALID_PREFIX_CAPACITY')
                if len(rows)>=200 and not rows[199]['usable']:record['reasons'].append('INVALID_Q200')
                if len(rows)>=100 and summary['invalid_Q_first100']==0:
                    x_truncated=extract_inputs(rows[:100]);x_full=extract_inputs(rows)
                    exact=np.array_equal(x_truncated,x_full)
                    invariant_checks+=1
                    summary.update(prefix_invariant_checked=True,prefix_invariant_pass=bool(exact))
                    record['prefix_invariant']={'exact':bool(exact),'prefix_only_sha256':hashlib.sha256(x_truncated.tobytes()).hexdigest(),
                                                'from_first200_sha256':hashlib.sha256(x_full.tobytes()).hexdigest(),
                                                'input_dependency_ordinals':list(range(1,101))}
                    if not exact:
                        invariant_failure=True;record['reasons'].append('PREFIX_INVARIANT_FAILURE')
                if not record['reasons']:
                    x=extract_inputs(rows);y=extract_target(rows)
                    record.update(eligible=True,X=x.tolist(),Y=y)
                    summary['eligible']=True
                    usable.append({'stable_id':entry['stable_id'],'domain':entry['domain'],'X':x,'Y':y})
                del rows,header
            except Exception as exc:
                record['reasons'].append('READ_OR_FORMAT_'+type(exc).__name__)
                record['exception_private']=traceback.format_exc()
                record['exception_message_private']=str(exc)
        record['reasons']=sorted(set(record['reasons']))
        summary['reasons']=record['reasons']
        save(OUT/'local_private'/f'record_{index:03d}.json',record)
        public.append(summary);private.append({'stable_id':entry['stable_id'],'domain':entry['domain'],
                                               'eligible':record['eligible'],'reasons':record['reasons']})
        print(json.dumps({'completed_entities':index+1,'fixed_entities':len(selected),
                          'domain':entry['domain'],'eligible_so_far':len(usable)}),flush=True)
        if invariant_failure:break
    save(OUT/'local_private/EXCLUSIONS.json',private)
    selected_counts=collections.Counter(r['domain'] for r in selected)
    usable_counts=collections.Counter(r['domain'] for r in usable)
    coverage=[]
    for domain in sorted(selected_counts):
        rows=[r for r in public if r['domain']==domain]
        reasons=collections.Counter(reason for r in rows for reason in r['reasons'])
        coverage.append({'domain':domain,'selected_entities':selected_counts[domain],
            'completed_entities':len(rows),'usable_entities':usable_counts[domain],
            'excluded_entities':sum(not r['eligible'] for r in rows),
            'counted_in_coverage_and_primary_equal_domain':usable_counts[domain]>=5,
            'retained_records_decoded':sum(r['retained_records_decoded'] for r in rows),
            'cycle_number_positive_gaps':sum(r['cycle_number_positive_gaps'] for r in rows),
            'invalid_cycle_number_fields':sum(r['invalid_cycle_number_fields'] for r in rows),
            'duplicate_cycle_numbers':sum(r['duplicate_cycle_numbers'] for r in rows),
            'cycle_number_nonincreases':sum(r['cycle_number_nonincreases'] for r in rows),
            'invalid_Q_first100':sum(r['invalid_Q_first100'] for r in rows),
            'invalid_Q_middle101_199':sum(r['invalid_Q_middle101_199'] for r in rows),
            'nonfinite_capacity_samples':sum(r['nonfinite_capacity_samples'] for r in rows),
            'prefix_invariant_checks':sum(r['prefix_invariant_checked'] for r in rows),
            'prefix_invariant_failures':sum(r['prefix_invariant_pass'] is False for r in rows),
            'exclusion_reason_counts':dict(reasons)})
    write_csv(OUT/'COVERAGE.csv',[{**r,'exclusion_reason_counts':json.dumps(r['exclusion_reason_counts'],sort_keys=True)} for r in coverage])
    save(OUT/'COVERAGE.json',coverage)
    gate=coverage_gate(usable_counts)
    save(OUT/'COVERAGE_GATE.json',gate)
    results={'protocol_id':'raw_only_ratio_r200_k100_20261016_202007Z','coverage_gate':gate,
             'selected_entities':len(selected),'usable_entities':len(usable),'prefix_invariant_checks':invariant_checks,
             'prefix_invariant_failures':int(invariant_failure),'extraction_repairs_after_real_invariant_failure':0,
             'baseline_performance_computed':False,'pair_diagnostic_computed':False}
    if invariant_failure:
        results['decision']='NO_GO_PREFIX_INVARIANT_PENDING_SINGLE_ALLOWED_REPAIR'
    elif not gate['pass']:
        results['decision']='NO_GO_COVERAGE'
    else:
        results.update(decision='GO_BOUNDED_PILOT_VALIDITY',baseline_performance_computed=True,pair_diagnostic_computed=True)
        metric_rows=[];per_domain={}
        for domain in sorted(selected_counts):
            group=[r for r in usable if r['domain']==domain]
            if not group:continue
            per_domain[domain]={}
            for baseline in ('persistence','linear'):
                m=metrics([r['Y'] for r in group],[predictions(r['X'])[baseline] for r in group])
                per_domain[domain][baseline]=m
                metric_rows.append({'domain':domain,'baseline':baseline,'primary_equal_domain_included':domain in gate['counted_domains'],**m})
        equal={}
        for baseline in ('persistence','linear'):
            equal[baseline]={key:float(np.mean([per_domain[d][baseline][key] for d in gate['counted_domains']]))
                             for key in ('MAE','RMSE','signed_bias_pred_minus_Y','MAE_capacity_ratio_percentage_points')}
            equal[baseline]['domain_count']=len(gate['counted_domains'])
            equal[baseline]['usable_records']=gate['usable_records_in_counted_domains']
        results.update(per_domain_metrics=per_domain,primary_equal_domain_metrics=equal,
                       equal_domain_RMSE_definition='arithmetic mean of per-domain RMSE',
                       linear_minus_persistence_equal_domain_MAE=equal['linear']['MAE']-equal['persistence']['MAE'])
        write_csv(OUT/'BASELINE_METRICS.csv',metric_rows)
        save(OUT/'BASELINE_METRICS.json',{'per_domain':per_domain,'primary_equal_domain':equal,
                                        'counted_domains':gate['counted_domains'],
                                        'RMSE_definition':'arithmetic mean of per-domain RMSE'})
        identity_map={r['stable_id']:r for r in usable}
        input_only=[{k:r[k] for k in ('stable_id','domain','X')} for r in usable]
        diagnostic={};pair_private={}
        for group in ('near','far'):
            pairs,n_candidates=fixed_pairs(input_only,group)
            assert len({p[k] for p in pairs for k in ('first','second')})==2*len(pairs)
            for p in pairs:
                p['abs_deltaY']=abs(identity_map[p['first']]['Y']-identity_map[p['second']]['Y'])
            pair_private[group]=pairs
            diagnostic[group]={'candidate_edges':n_candidates,'nonreused_pairs':len(pairs),
               'same_domain_pairs':sum(p['same_domain'] for p in pairs),
               'cross_domain_pairs':sum(not p['same_domain'] for p in pairs),
               'all':difference_distribution([p['abs_deltaY'] for p in pairs]),
               'same_domain':difference_distribution([p['abs_deltaY'] for p in pairs if p['same_domain']]),
               'cross_domain':difference_distribution([p['abs_deltaY'] for p in pairs if not p['same_domain']])}
        diagnostic['near_decision']='INCONCLUSIVE' if diagnostic['near']['nonreused_pairs']<15 else 'DESCRIPTIVE_NEAR_DIAGNOSTIC_MINIMUM_MET'
        diagnostic['claim_boundary']='preset exploratory resolution; not instrument precision, industrial tolerance, irreducible error bound or causality'
        results['near_diagnostic_decision']=diagnostic['near_decision']
        results['pair_diagnostic']=diagnostic
        save(OUT/'PAIR_DIAGNOSTIC.json',diagnostic)
        save(OUT/'local_private/PAIRS.json',pair_private)
    save(OUT/'RESULTS.json',results)
    done={'status':'COMPLETE' if not invariant_failure else 'STOPPED_PREFIX_INVARIANT',
          'finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-start,
          'selected_raw_entities':len(selected),'raw_entities_opened':opened,'entities_completed':len(public),
          'usable_entities':len(usable),'raw_entities_max':100,'retained_records_per_entity_max':200,
          'decoded_retained_records_total':sum(r['retained_records_decoded'] for r in public),
          'prefix_invariant_checks':invariant_checks,'prefix_invariant_failures':int(invariant_failure),
          'source_stat_changed_entities':sum(r['source_stat_unchanged'] is False for r in public),
          'selection_replacements':0,'processed_SOH_files_opened':0,'old183_170_role_files_opened':0,
          'CPU_threads':1,'GPU':False,'models_or_weights_loaded':0,'neural_training':0,
          'formal_test_scoring':0,'full_corpus_reconstruction':0,'new_horizons':0,'random_seeds':0,
          'source_old_corpus_and_N46_writes':0,'remote_publication':'NOT_ATTEMPTED_LOCAL_REVIEW_ONLY',
          'decision':results['decision'],'near_diagnostic_decision':results.get('near_diagnostic_decision'),
          'blockers':[] if not invariant_failure else ['prefix invariant failed; single extraction repair available']}
    save(OUT/'PILOT_DONE.json',done)
    print(json.dumps(done),flush=True)

if __name__=='__main__':
    main()
