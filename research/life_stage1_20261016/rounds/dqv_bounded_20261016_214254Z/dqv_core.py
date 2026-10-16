"""Frozen array contracts and CPU Ridge; no raw-file or target-file access here."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from functools import lru_cache
import numpy as np

SOURCES=('HUST','RWTH','Stanford_2')
FIELDS=('current_in_A','voltage_in_V','time_in_s','discharge_capacity_in_Ah')
UNIT_RULES={
 'capacity':{'ah','a*h','a.h','ampere-hour','ampere-hours','ampere hour','ampere hours'},
 'discharge_capacity':{'ah','a*h','a.h','ampere-hour','ampere-hours','ampere hour','ampere hours'},
 'current':{'a','ampere','amperes','amp'},
 'voltage':{'v','volt','volts'},
 'time':{'s','sec','second','seconds'},
}

class GateFailure(Exception):
    def __init__(self, code, details=None):
        super().__init__(code); self.code=code; self.details=details or {}

def check_units(mapping):
    for stem,accepted in UNIT_RULES.items():
        for suffix in ('_unit','_units'):
            name=stem+suffix
            if name in mapping and str(mapping[name]).strip().lower() not in accepted:
                raise GateFailure('CONFLICTING_DECLARED_UNIT',{'field':name})

def vector(value, code='INVALID_VECTOR'):
    try:a=np.asarray(value,dtype=np.float64)
    except (ValueError,TypeError,OverflowError):raise GateFailure(code)
    if a.ndim!=1 or not len(a):raise GateFailure(code)
    return a

def summarize_cycle(cycle, ordinal):
    if not isinstance(cycle,dict):raise GateFailure('NON_DICTIONARY_RETAINED_RECORD')
    row={'retained_ordinal':ordinal,'usable':False,'Q':None,'reason':'INVALID_CAPACITY'}
    try:
        check_units(cycle)
        q=vector(cycle.get('discharge_capacity_in_Ah'))
        finite=q[np.isfinite(q)]
        if not len(finite) or finite.max()<=0:raise GateFailure('NONPOSITIVE_OR_MISSING_Q')
        row.update(usable=True,Q=float(finite.max()),reason='OK')
    except GateFailure as exc:row['reason']=exc.code
    if ordinal in (10,100):
        row['curve_capture']={k:cycle[k] for k in FIELDS if k in cycle}
        for stem in UNIT_RULES:
            for suffix in ('_unit','_units'):
                k=stem+suffix
                if k in cycle:row['curve_capture'][k]=cycle[k]
    return row

def extract_stage(cycle,q100,record_q):
    check_units(cycle)
    a={k:vector(cycle.get(k),'INVALID_'+k.upper()) for k in FIELDS}
    if len({len(x) for x in a.values()})!=1:raise GateFailure('UNALIGNED_CHANNELS')
    if not all(np.isfinite(x).all() for x in a.values()):raise GateFailure('NONFINITE_CHANNELS')
    if np.any(np.diff(a['time_in_s'])<0):raise GateFailure('TIME_NONMONOTONIC')
    mask=a['current_in_A']<0
    ix=np.flatnonzero(mask)
    runs=int(np.sum(mask & ~np.r_[False,mask[:-1]]))
    if runs!=1:raise GateFailure('MULTIPLE_DISCHARGE_RUNS' if runs>1 else 'NO_DISCHARGE_RUN',{'discharge_runs':runs})
    if len(ix)<32:raise GateFailure('DISCHARGE_SAMPLES_BELOW32',{'samples':len(ix)})
    v=a['voltage_in_V'][ix];q=a['discharge_capacity_in_Ah'][ix]
    if np.any(q<0) or np.any(np.diff(q)<0) or not q[-1]>q[0]:
        raise GateFailure('CAPACITY_COUNTER_NONMONOTONE_OR_NO_SPAN')
    if abs(float(q.max())-record_q)>max(1e-8,1e-6*record_q):
        raise GateFailure('PHASE_MAX_DIFFERS_FROM_RECORD_MAX')
    excursion=v-np.minimum.accumulate(v)
    if float(excursion.max())>.010:
        raise GateFailure('NONMONOTONE_EXCURSION',{'maximum_upward_excursion_V':float(excursion.max())})
    duplicate_span=0.
    groups={}
    for vv,qq in zip(v,q):
        lo,hi=groups.get(float(vv),(float(qq),float(qq)))
        groups[float(vv)]=(min(lo,float(qq)),max(hi,float(qq)))
    duplicate_span=max((hi-lo)/q100 for lo,hi in groups.values())
    if duplicate_span>.002:
        raise GateFailure('DUPLICATE_V_CAPACITY_AMBIGUITY',{'maximum_duplicate_span_over_Q100':duplicate_span})
    keep=[0];minimum=v[0]
    for j in range(1,len(v)):
        if v[j]<minimum:keep.append(j);minimum=v[j]
    keep=np.asarray(keep,dtype=int)
    if len(keep)<16:raise GateFailure('UNIQUE_FIRST_DOWNCROSS_POINTS_BELOW16',{'points':len(keep)})
    return {'V':v[keep].copy(),'Q':q[keep].copy(),'j':ix[keep].astype(float),
            'original_discharge_samples':len(ix),'retained_points':len(keep),
            'maximum_upward_excursion_V':float(excursion.max()),
            'maximum_duplicate_span_over_Q100':float(duplicate_span)}

def make_grid(stages,train_indices):
    if not len(train_indices):raise GateFailure('EMPTY_GRID_TRAINING_ROLE')
    curves=[stages[i][r] for i in train_indices for r in (10,100)]
    lower=max(float(c['V'][-1]) for c in curves)
    upper=min(float(c['V'][0]) for c in curves)
    if upper-lower<.300:
        raise GateFailure('TRAIN_COMMON_VOLTAGE_SPAN_BELOW0_300',{'L_V':lower,'U_V':upper,'span_V':upper-lower})
    return np.linspace(lower,upper,16,dtype=np.float64)

def interpolate_checked(x,y,query,gap_coordinate=None):
    x=np.asarray(x);y=np.asarray(y);query=np.asarray(query)
    if np.any(np.diff(x)<=0):raise GateFailure('INTERPOLATION_COORDINATE_NOT_STRICT')
    if np.any(query<x[0]) or np.any(query>x[-1]):raise GateFailure('QUERY_REQUIRES_EXTRAPOLATION')
    gaps=x if gap_coordinate is None else np.asarray(gap_coordinate)
    for value in query:
        j=int(np.searchsorted(x,value,side='left'))
        if j<len(x) and x[j]==value:continue
        if j==0 or j==len(x):raise GateFailure('QUERY_REQUIRES_EXTRAPOLATION')
        if abs(float(gaps[j]-gaps[j-1]))>.100:
            raise GateFailure('QUERY_BRACKETING_VOLTAGE_GAP_ABOVE0_100')
    return np.interp(query,x,y)

def curve_features(curve,grid):
    v,q,j=curve['V'],curve['Q'],curve['j']
    # Physical axis is reversed, never sorted across branches.
    q_voltage=interpolate_checked(v[::-1],q[::-1],grid)
    bounds=np.array([grid[0],grid[-1]])
    q_bounds=interpolate_checked(v[::-1],q[::-1],bounds)
    j_bounds=interpolate_checked(v[::-1],j[::-1],bounds)
    inside=(v<grid[-1]) & (v>grid[0])
    jj=np.r_[j_bounds[1],j[inside],j_bounds[0]]
    qq=np.r_[q_bounds[1],q[inside],q_bounds[0]]
    vv=np.r_[grid[-1],v[inside],grid[0]]
    query_j=np.linspace(jj[0],jj[-1],16)
    q_index=interpolate_checked(jj,qq,query_j,vv)
    return q_voltage,q_index

def differences(stages,q100,grid):
    b=[];c=[]
    for i,curves in enumerate(stages):
        q10,j10=curve_features(curves[10],grid)
        q100v,j100=curve_features(curves[100],grid)
        b.append((q100v-q10)/q100[i]);c.append((j100-j10)/q100[i])
    return np.asarray(b),np.asarray(c)

def fixed_roles(ids,domains):
    roles={}
    for source in SOURCES:
        indices=sorted([i for i,d in enumerate(domains) if d==source],key=lambda i:ids[i])
        if len(indices)!=10:raise GateFailure('FIXED_SOURCE_COUNT_NOT10')
        permutation=np.random.Generator(np.random.PCG64(20261017)).permutation(10)
        ordered=[indices[int(j)] for j in permutation]
        roles[source]={'fit':ordered[:6],'validation':ordered[6:]}
    return roles

def perfect_pairs(indices,a,q100,domains,ids):
    indices=list(indices)
    if len(indices)!=len(set(indices)):raise GateFailure('DUPLICATE_ROLE_ENTITY')
    answer=[]
    for source in sorted({domains[i] for i in indices}):
        group=sorted([i for i in indices if domains[i]==source],key=lambda i:ids[i])
        if len(group)%2:raise GateFailure('INFEASIBLE_SWAP_SUPPORT',{'source':source,'role_size':len(group)})
        edges={}
        for pos,i in enumerate(group):
            for j in group[pos+1:]:
                delta=a[i]-a[j];rms=float(np.sqrt(np.mean(delta**2)))
                relative=abs(q100[i]-q100[j])/((q100[i]+q100[j])/2)
                if rms<=.010 and float(np.abs(delta).max())<=.020 and relative<=.05:
                    edges[(i,j)]=rms
        @lru_cache(None)
        def search(left):
            if not left:return (0.,())
            first=left[0];best=None
            for j in left[1:]:
                if (first,j) not in edges:continue
                rest=search(tuple(x for x in left[1:] if x!=j))
                if rest is None:continue
                candidate=(edges[(first,j)]+rest[0],((first,j),)+rest[1])
                if best is None or candidate<best:best=candidate
            return best
        found=search(tuple(group))
        if found is None:raise GateFailure('INFEASIBLE_SWAP_SUPPORT',{'source':source,'role_size':len(group),'allowed_edges':len(edges)})
        answer.extend(found[1])
    if len({i for pair in answer for i in pair})!=len(indices):raise GateFailure('INCOMPLETE_MATCHING')
    return answer

def check_swap_strength(pairs,b):
    distances=[float(np.sqrt(np.mean((b[i]-b[j])**2))) for i,j in pairs]
    weak=sum(x<.001 for x in distances)
    if weak:raise GateFailure('INFEASIBLE_WEAK_SWAP_CONTROL',{'weak_pairs':weak,'pairs':len(pairs),'minimum_pair_RMS':min(distances)})
    return {'pairs':len(pairs),'minimum_pair_RMS':min(distances) if distances else None}

def donor_map(pairs,allowed):
    mapping={}
    for i,j in pairs:
        if i==j or i in mapping or j in mapping:raise GateFailure('INVALID_SWAP_PAIRING')
        if i not in allowed or j not in allowed:raise GateFailure('SWAP_CROSSES_ROLE')
        mapping[i]=j;mapping[j]=i
    if set(mapping)!=set(allowed):raise GateFailure('INCOMPLETE_MATCHING')
    return mapping

def design_matrix(branch,indices,a,b,c,donors):
    ix=np.asarray(indices,dtype=int)
    if branch=='A':return a[ix].copy()
    extra=b[ix] if branch=='B' else c[ix] if branch=='C' else b[[donors[int(i)] for i in ix]]
    return np.column_stack([a[ix],extra])

def fit_scale(x):
    mean=x.mean(0);std=x.std(0,ddof=0);std=np.where(std==0,1.,std)
    return mean,std

def ridge_fit(x,y,alpha):
    if not alpha>0:raise ValueError('alpha must be positive')
    center=float(y.mean());u,s,vt=np.linalg.svd(x,full_matrices=False)
    beta=vt.T@((s/(s*s+alpha))*(u.T@(y-center)))
    return center,beta

def ridge_predict(model,x):return model[0]+x@model[1]

def metrics(y,pred):
    e=np.asarray(pred)-np.asarray(y)
    return {'n':len(e),'MAE':float(np.abs(e).mean()),'RMSE':float(np.sqrt(np.mean(e*e))),'bias':float(e.mean())}

def equal_source_metric(y,pred,domains):
    rows=[metrics(np.asarray(y)[np.asarray(domains)==d],np.asarray(pred)[np.asarray(domains)==d]) for d in sorted(set(domains))]
    return {k:float(np.mean([r[k] for r in rows])) for k in ('MAE','RMSE','bias')}

def select_alpha(scores):
    best=min(scores.values())
    return max(alpha for alpha,score in scores.items() if score<=best+1e-12)

class LabelPermissions:
    """The loader is invoked only after the fold-local role allowlist check."""
    def __init__(self,loader,allowlists):
        self.loader=loader;self.allowlists={k:set(v) for k,v in allowlists.items()};self.calls=[]
    def get(self,role,indices):
        if role not in self.allowlists or not set(indices).issubset(self.allowlists[role]):
            raise PermissionError('FOLD_LABEL_ROLE_DENIED')
        self.calls.append({'role':role,'count':len(indices)})
        return np.asarray([self.loader(i) for i in indices],dtype=float)

class FitCounter:
    def __init__(self,maximum=60):self.maximum=maximum;self.count=0
    def start_fit(self):
        if self.count>=self.maximum:raise RuntimeError('FIT_BUDGET_EXCEEDED')
        self.count+=1

def performance_decision(per_source):
    equal={branch:{k:float(np.mean([per_source[d][branch][k] for d in SOURCES])) for k in ('MAE','RMSE','bias')} for branch in ('A','B','C','D')}
    checks={}
    for branch in ('A','C','D'):
        gains=[per_source[d][branch]['MAE']-per_source[d]['B']['MAE'] for d in SOURCES]
        checks[branch]={'macro_MAE_gain':equal[branch]['MAE']-equal['B']['MAE'],
          'required_macro_MAE_gain':max(.002,.05*equal[branch]['MAE']),
          'positive_sources':sum(g>0 for g in gains),'maximum_source_MAE_worsening':max(0.,-min(gains)),
          'RMSE_not_worse':equal['B']['RMSE']<=equal[branch]['RMSE']}
        v=checks[branch]
        v['pass']=v['macro_MAE_gain']>=v['required_macro_MAE_gain'] and v['positive_sources']>=2 and v['maximum_source_MAE_worsening']<=.005 and v['RMSE_not_worse']
    return equal,checks,'GO_KEEP_COORDINATE_FOR_REVIEW' if all(c['pass'] for c in checks.values()) else 'NO_GO_INCREMENTAL_PHYSICAL_COORDINATE'
