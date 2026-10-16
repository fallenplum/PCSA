"""Audit-only helpers. No model imports, target reconstruction or interpolation."""
from collections import Counter
import numpy as np

def safe_basename(name):
    if not isinstance(name,str) or not name.endswith('.pkl') or any(c in name for c in ('/','\\')) or name in ('.','..'):
        raise ValueError('Invalid record basename')
    return name

def id_matches(expected,embedded):
    if embedded is None:return None
    if isinstance(embedded,bytes):embedded=embedded.decode('utf-8')
    if not isinstance(embedded,str):return False
    def stem(x):return x[:-4] if x.endswith('.pkl') else x
    return stem(expected)==stem(embedded)

def exact_cycle_map(raw_numbers,soh_numbers):
    raw=list(raw_numbers);soh=list(soh_numbers)
    if len(set(raw))!=len(raw) or len(set(soh))!=len(soh):raise ValueError('Duplicate cycle coordinate')
    lookup={v:i for i,v in enumerate(raw)}
    return [lookup.get(v) for v in soh]

def capacity_record(cycle):
    """Inspect direct supplied Ah channel only; never substitute SOH/charge data."""
    try:q=np.asarray(cycle['discharge_capacity_in_Ah'],dtype=float)
    except (KeyError,ValueError,TypeError):return {'usable':False,'reason':'MISSING_OR_NONNUMERIC_DISCHARGE_AH'}
    if q.ndim!=1 or len(q)==0:return {'usable':False,'reason':'EMPTY_OR_NONVECTOR_DISCHARGE_AH'}
    finite=q[np.isfinite(q)]
    if not len(finite):return {'usable':False,'reason':'NO_FINITE_DISCHARGE_AH'}
    maximum=float(finite.max())
    try:current=np.asarray(cycle['current_in_A'],dtype=float)
    except (KeyError,ValueError,TypeError):current=np.array([])
    matched=current.shape==q.shape
    negative=matched and bool(np.any(np.isfinite(current)&(current<0)))
    negative_capacity=bool(np.any(np.isfinite(current)&np.isfinite(q)&(current<0)&(q>0))) if matched else False
    try:times=np.asarray(cycle['time_in_s'],dtype=float)
    except (KeyError,ValueError,TypeError):times=np.array([])
    valid_times=times.ndim==1 and len(times)==len(q) and np.isfinite(times).all()
    return {'usable':maximum>0,'reason':'OK' if maximum>0 else 'NONPOSITIVE_DISCHARGE_AH',
            'finite_fraction':float(np.isfinite(q).mean()),'current_length_matches':bool(matched),
            'negative_current_present':bool(negative),'positive_capacity_at_negative_current':negative_capacity,
            'time_array_complete':bool(valid_times),'time_nondecreasing_within_record':bool(valid_times and np.all(np.diff(times)>=0))}

def prefix_capacity_audit(cycles,cutoff=100):
    if len(cycles)<cutoff:return {'records':len(cycles),'usable_capacity_records':0,'complete':False}
    rows=[capacity_record(cycles[i]) for i in range(cutoff)]
    return {'records':cutoff,'usable_capacity_records':sum(r['usable'] for r in rows),
            'complete':all(r['usable'] for r in rows)}

def coordinate_audit(cycles):
    values=[];bad=0
    for c in cycles:
        v=c.get('cycle_number')
        if isinstance(v,(int,np.integer)):values.append(int(v))
        elif isinstance(v,(float,np.floating)) and np.isfinite(v) and float(v).is_integer():values.append(int(v))
        else:bad+=1;values.append(None)
    numeric=[v for v in values if v is not None];duplicates=len(numeric)-len(set(numeric))
    increasing=bad==0 and all(b>a for a,b in zip(values,values[1:]))
    return values,{'numeric_cycle_number_records':len(numeric),'invalid_cycle_number_records':bad,
        'duplicate_cycle_numbers':duplicates,'strictly_increasing_cycle_numbers':increasing,
        'one_based_contiguous_from1':bad==0 and values==list(range(1,len(values)+1)),
        'positive_gaps':sum(b-a>1 for a,b in zip(values,values[1:]) if a is not None and b is not None)}

def rpt_dependency(regions,params,soh_length,raw_mapping=None,cutoff=100):
    """Describe stored regions and implications of CURRENT PCHIP code, not history."""
    anchors=params.get('anchor_count') if isinstance(params,dict) else None
    out={'stored_regions':len(regions),'invalid_regions':0,'regions_intersecting_prefix':0,
         'potential_cross_cutoff_by_current_code':0,'max_dependency_explicitly_recorded':False,
         'current_code_interpretation_only':True,'actual_producer_dependency_certified':False}
    for r in regions:
        try:a=int(r['start_idx']);b=int(r['end_idx'])
        except (KeyError,TypeError,ValueError):out['invalid_regions']+=1;continue
        if not 0<=a<b<=soh_length:out['invalid_regions']+=1;continue
        if raw_mapping is None:intersects=a<cutoff
        else:intersects=any(x is not None and x<cutoff for x in raw_mapping[a:b])
        if intersects:
            out['regions_intersecting_prefix']+=1
            if isinstance(anchors,(int,float)) and anchors>0:
                last=min(soh_length-1,b+int(anchors)-1)
                raw_last=raw_mapping[last] if raw_mapping is not None else last
                if raw_last is None or raw_last>=cutoff:out['potential_cross_cutoff_by_current_code']+=1
    return out
