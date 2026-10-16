"""Frozen, capacity-blind condition events and gated capacity descriptions."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import math
import numpy as np

def vector(value):
    try:
        a=np.asarray(value,dtype=float)
    except (TypeError,ValueError,OverflowError):return None
    return a if a.ndim==1 and len(a)>0 else None

def numeric_summary(a):
    finite=a[np.isfinite(a)]
    if not len(finite):return None
    q=np.quantile(finite,[0,.1,.5,.9,1],method='linear')
    return dict(n=len(a),finite_n=len(finite),min=float(q[0]),p10=float(q[1]),median=float(q[2]),p90=float(q[3]),max=float(q[4]))

def capacity_summary(cycle):
    out={'usable':False,'Q_Ah':None,'reason':'MISSING_DISCHARGE_CAPACITY_AH'}
    for name in ('capacity_unit','capacity_units','discharge_capacity_unit','discharge_capacity_units'):
        if name in cycle and str(cycle[name]).strip().lower() not in {'ah','a*h','a.h','ampere-hour','ampere-hours','ampere hour','ampere hours'}:
            out['reason']='CONFLICTING_CAPACITY_UNIT';return out
    if 'discharge_capacity_in_Ah' not in cycle:return out
    a=vector(cycle['discharge_capacity_in_Ah'])
    if a is None:out['reason']='INVALID_CAPACITY_VECTOR';return out
    finite=a[np.isfinite(a)]
    if not len(finite):out['reason']='NO_FINITE_CAPACITY';return out
    maximum=float(finite.max())
    out.update(usable=maximum>0,Q_Ah=maximum,reason='OK' if maximum>0 else 'NONPOSITIVE_CAPACITY')
    return out

def summarize_cycle(cycle,ordinal,phase_verified):
    if not isinstance(cycle,dict):raise ValueError('NON_DICTIONARY_RETAINED_RECORD')
    number=cycle.get('cycle_number')
    if isinstance(number,(np.integer,int)) and not isinstance(number,(bool,np.bool_)):number=int(number)
    elif isinstance(number,(np.floating,float)) and np.isfinite(number):number=float(number)
    else:number=None
    c={'ordinal':ordinal,'cycle_number':number,'usable':False,'reasons':[],
       'phase_convention_verified_in_current_code':bool(phase_verified),
       'charge_current_A':None,'discharge_current_A':None,'discharge_start_V':None,'discharge_end_V':None,
       'temperature_available':False,'temperature_summary_C':None,'rest_control':'UNKNOWN',
       'provided_time_coordinate_only':True,'zero_current_dwell_proxy_s':None,
       'multiple_discharge_segments':False,'irregular_sample_spacing':None,
       'charge_available':False,'discharge_available':False}
    current=vector(cycle.get('current_in_A'));voltage=vector(cycle.get('voltage_in_V'));times=vector(cycle.get('time_in_s'))
    if current is not None:c['unphased_current_summary_A']=numeric_summary(current)
    channels_ok=current is not None and voltage is not None and times is not None
    channels_ok=channels_ok and len(current)==len(voltage)==len(times) and len(times)>=2
    channels_ok=channels_ok and np.isfinite(current).all() and np.isfinite(voltage).all() and np.isfinite(times).all()
    if not channels_ok:c['reasons'].append('MISSING_INVALID_OR_UNALIGNED_I_V_T')
    elif not np.all(np.diff(times)>=0):c['reasons'].append('TIME_NONMONOTONIC')
    else:
        dt=np.diff(times)
        c['record_provided_span_s']=float(times[-1]-times[0])
        c['irregular_sample_spacing']=not bool(np.allclose(dt,dt[0],rtol=0,atol=1e-9))
        zero=current==0
        c['zero_current_dwell_proxy_s']=float(dt[zero[:-1]&zero[1:]].sum())
        temp=vector(cycle.get('temperature_in_C'))
        if temp is not None and len(temp)==len(current) and np.isfinite(temp).any():
            c.update(temperature_available=True,temperature_summary_C=numeric_summary(temp))
        if not phase_verified:c['reasons'].append('PHASE_CONVENTION_UNKNOWN')
        else:
            for phase,mask in [('charge',current>0),('discharge',current<0)]:
                indices=np.flatnonzero(mask)
                c[phase+'_samples']=len(indices)
                if len(indices)<2:continue
                c[phase+'_available']=True
                c[phase+'_current_A']=float(np.median(current[mask]))
                c[phase+'_current_summary_A']=numeric_summary(current[mask])
                c[phase+'_provided_span_s']=float(times[indices[-1]]-times[indices[0]])
                c[phase+'_observed_active_adjacent_span_s']=float(dt[mask[:-1]&mask[1:]].sum())
                if phase=='discharge':
                    c['discharge_start_V']=float(voltage[indices[0]])
                    c['discharge_end_V']=float(voltage[indices[-1]])
                    c['multiple_discharge_segments']=bool(np.any(np.diff(indices)>1))
            if not c['discharge_available']:c['reasons'].append('INSUFFICIENT_DISCHARGE_SAMPLES')
            c['usable']=c['discharge_available']
    return {'condition':c,'capacity':capacity_summary(cycle)}

def make_windows(condition_rows):
    """Input schema deliberately contains no capacity values."""
    windows=[]
    for begin in range(0,len(condition_rows)-4,5):
        rows=condition_rows[begin:begin+5]
        w={'index':begin//5,'first_ordinal':begin+1,'last_ordinal':begin+5,'usable':all(r['usable'] for r in rows)}
        w['missing_reasons']=sorted({reason for r in rows for reason in r['reasons']})
        if w['usable']:
            fields=['discharge_current_A','discharge_start_V','discharge_end_V']
            if all(r['charge_available'] for r in rows):fields.append('charge_current_A')
            w['stages']=['discharge']+(['charge'] if 'charge_current_A' in fields else [])
            w['median']={f:float(np.median([r[f] for r in rows])) for f in fields}
            w['max_abs_deviation']={f:float(np.max(np.abs(np.array([r[f] for r in rows])-w['median'][f]))) for f in fields}
            w['temperature_unknown_or_partial']=not all(r['temperature_available'] and r['temperature_summary_C']['finite_n']==r['temperature_summary_C']['n'] for r in rows)
            known=[r['temperature_summary_C']['median'] for r in rows if r['temperature_available']]
            w['temperature_median_C']=float(np.median(known)) if known else None
            w['rest_control_UNKNOWN']=True
            w['charge_phase_unknown']='charge' not in w['stages']
            w['multiple_discharge_segments']=any(r['multiple_discharge_segments'] for r in rows)
            w['irregular_sample_spacing']=any(r['irregular_sample_spacing'] for r in rows)
            w['provided_duration_median_s']=float(np.median([r['record_provided_span_s'] for r in rows]))
        windows.append(w)
    return windows

def stable(w):
    if not w['usable']:return False
    for phase in w['stages']:
        f=phase+'_current_A'
        if w['max_abs_deviation'][f]>.5*max(.05,.20*abs(w['median'][f])):return False
    return w['max_abs_deviation']['discharge_end_V']<=.025

def comparable(a,b):
    return a['usable'] and b['usable'] and a['stages']==b['stages']

def changed(a,b):
    if not comparable(a,b) or not stable(a) or not stable(b):return False
    for phase in a['stages']:
        f=phase+'_current_A'
        if abs(b['median'][f]-a['median'][f])>max(.05,.20*abs(a['median'][f])):return True
    return abs(b['median']['discharge_end_V']-a['median']['discharge_end_V'])>.05

def matches(a,c):
    if not comparable(a,c):return False
    for phase in a['stages']:
        f=phase+'_current_A'
        if abs(c['median'][f]-a['median'][f])>max(.05,.05*abs(a['median'][f])):return False
    return all(abs(c['median'][f]-a['median'][f])<=.02 for f in ('discharge_start_V','discharge_end_V'))

def first_event(windows):
    candidates=[(i,i+1) for i in range(len(windows)-1) if changed(windows[i],windows[i+1])]
    diagnostics={'complete_windows':len(windows),'condition_usable_windows':sum(w['usable'] for w in windows),
                 'stable_windows':sum(stable(w) for w in windows),'stable_adjacent_AB_changes':len(candidates)}
    for c in range(2,len(windows)):
        for a,b in candidates:
            if b<c and matches(windows[a],windows[c]):
                return {'A':a,'B':b,'C':c},diagnostics
    return None,diagnostics

def selected_capacity_available(event,capacities):
    if event is None:return False
    return all(len(capacities[i*5:i*5+5])==5 and all(r['usable'] for r in capacities[i*5:i*5+5]) for i in event.values())

def gate(events):
    available=[e for e in events if e['condition_event'] and e['capacity_available']]
    sources=sorted({e['domain'] for e in available})
    return {'pass':len(available)>=20 and len(sources)>=2,'usable_event_entities':len(available),
            'usable_event_sources':sources,'source_count':len(sources),
            'minimum_entities':20,'minimum_sources':2}

def guarded_ratio(numerator,denominator):
    if denominator==0:return {'value':None,'status':'UNJUDGEABLE_ZERO_FLUCTUATION'}
    return {'value':float(numerator/denominator),'status':'DEFINED'}

def capacity_displacement(event,windows,capacities):
    """Call only after global event coverage gate passes."""
    if not selected_capacity_available(event,capacities):raise ValueError('INVALID_EVENT_CAPACITY')
    q={label:np.array([r['Q_Ah'] for r in capacities[i*5:i*5+5]],dtype=float) for label,i in event.items()}
    qa,qb,qc=(float(np.median(q[label])) for label in ('A','B','C'))
    ab=qb-qa;bc=qc-qb;ac=qc-qa;mad=float(np.median(np.abs(q['A']-qa)))
    out={'AB_Ah':ab,'BC_Ah':bc,'AC_Ah':ac,'within_A_MAD_Ah':mad,'within_A_range_Ah':float(np.ptp(q['A'])),
         'opposite_direction_AB_BC':bool(ab*bc<0),'C_closer_to_A_than_B':bool(abs(ac)<abs(ab)),
         'return_fraction':None if ab==0 else -bc/ab,
         'return_fraction_status':'UNJUDGEABLE_ZERO_AB_SHIFT' if ab==0 else 'DEFINED',
         'transition_to_within_A_fluctuation':guarded_ratio(abs(ab),mad),
         'same_condition_adjacent_D_status':'UNKNOWN_OR_NO_MATCH','same_condition_adjacent_D_fluctuation_Ah':None,
         'transition_to_same_condition_local_fluctuation':{'value':None,'status':'UNKNOWN_OR_NO_MATCH'}}
    d=event['A']-1
    if d>=0 and matches(windows[event['A']],windows[d]):
        values=capacities[d*5:d*5+5]
        if all(r['usable'] for r in values):
            variation=abs(qa-float(np.median([r['Q_Ah'] for r in values])))
            out.update(same_condition_adjacent_D_status='AVAILABLE',same_condition_adjacent_D_fluctuation_Ah=variation,
                       transition_to_same_condition_local_fluctuation=guarded_ratio(abs(ab),variation))
        else:out['same_condition_adjacent_D_status']='UNKNOWN_INVALID_D_CAPACITY'
    return out

def distribution(values):
    a=np.array([v for v in values if v is not None and math.isfinite(v)],dtype=float)
    if not len(a):return {'n':0,'min':None,'p25':None,'median':None,'p75':None,'p95':None,'max':None}
    z=np.quantile(a,[0,.25,.5,.75,.95,1],method='linear')
    return dict(n=len(a),**{k:float(v) for k,v in zip(('min','p25','median','p75','p95','max'),z)})
