"""Prefix-only physical voltage alignment. No fallback resampling or extrapolation."""
import numpy as np

VOLTAGE_GRID=np.linspace(3.1,3.4,7,dtype=np.float64)
EARLY=range(5,10)  # observed slots 6--10
LATE=range(95,100)
KEYS=('voltage_in_V','current_in_A','discharge_capacity_in_Ah','time_in_s')


def phase(cycle,nominal):
    a=[np.asarray(cycle.get(k,[]),dtype=np.float64) for k in KEYS]
    if len({len(v) for v in a})!=1 or not len(a[0]):return None,'MISSING_OR_UNEQUAL_LENGTH'
    v,i,q,t=a;finite=np.isfinite(v)&np.isfinite(i)&np.isfinite(q)&np.isfinite(t)
    active=finite&(i/nominal<-.01)
    starts=np.flatnonzero(active&~np.r_[False,active[:-1]])
    ends=np.flatnonzero(active&~np.r_[active[1:],False])+1
    if not len(starts):return None,'NO_DISCHARGE'
    j=int(np.argmax(ends-starts));ix=np.arange(starts[j],ends[j])
    if len(ix)<20:return None,'SHORT_PHASE'
    v,i,q,t=[x[ix] for x in a]
    if np.any(np.diff(t)<0):return None,'NONMONOTONE_TIME'
    current=float(np.median(np.abs(i))/nominal)
    cv=float(np.std(i)/max(np.mean(np.abs(i)),1e-12))
    if cv>.10:return None,'NON_CC_DISCHARGE'
    q_range=float(q[-1]-q[0]);integration=float(np.trapz(np.abs(i),t)/3600)
    if q_range<=1e-8 or integration<=1e-8:return None,'NO_CAPACITY_SPAN'
    if abs(q_range-integration)/max(q_range,integration)>.20:return None,'AH_TIME_CURRENT_INCONSISTENT'
    q_reverse=float(np.mean(np.diff(q)<-1e-6*nominal))
    if q_reverse>.01:return None,'CAPACITY_REVERSALS'
    voltage_up=float(np.mean(np.diff(v)>1e-3))
    if voltage_up>.05:return None,'VOLTAGE_REVERSALS'
    # Running minima give a chronological, monotone discharge sweep. Record
    # dropped points; never sort disconnected charge/rest segments together.
    keep=np.r_[True,np.diff(np.minimum.accumulate(v))<-1e-7]
    v,q,i=v[keep],q[keep],i[keep]
    if len(v)<10:return None,'INSUFFICIENT_DISTINCT_VOLTAGES'
    observed=(VOLTAGE_GRID>=v[-1])&(VOLTAGE_GRID<=v[0])
    q_grid=np.full(7,np.nan)
    q_grid[observed]=np.interp(VOLTAGE_GRID[observed],v[::-1],(q-q[0])[::-1])/nominal
    return {'q_grid':q_grid,'c_rate':current,'cv':cv,'v_min':float(v[-1]),'v_max':float(v[0]),
            'phase_points':len(ix),'voltage_up_fraction':voltage_up,'q_reverse_fraction':q_reverse,
            'capacity_integral_relative_difference':abs(q_range-integration)/max(q_range,integration),
            'monotone_points_retained_fraction':float(keep.mean())},'PASS'


def feature(prefix,nominal):
    windows=[];diagnostics=[]
    for name,slots in [('early',EARLY),('late',LATE)]:
        valid=[]
        for k in slots:
            p,reason=phase(prefix[k],nominal)
            diagnostics.append({'window':name,'slot':k+1,'status':reason,**({key:value for key,value in p.items() if key!='q_grid'} if p else {})})
            if p is not None:valid.append(p)
        if len(valid)<3:return None,diagnostics,'INSUFFICIENT_VALID_'+name.upper()+'_CYCLES'
        array=np.stack([p['q_grid'] for p in valid]);counts=np.isfinite(array).sum(0)
        with np.errstate(all='ignore'):
            grid=np.array([np.median(array[np.isfinite(array[:,j]),j]) if counts[j]>=3 else np.nan for j in range(7)])
        windows.append((grid,float(np.median([p['c_rate'] for p in valid])),
                        float(np.median([p['v_min'] for p in valid])),float(np.median([p['v_max'] for p in valid]))))
    early,late=windows
    mismatch=abs(early[1]-late[1])/max(early[1],late[1],.01)
    if abs(early[1]-late[1])>.02 and mismatch>.10:return None,diagnostics,'EARLY_LATE_C_RATE_MISMATCH'
    both=np.isfinite(early[0])&np.isfinite(late[0])
    if both.sum()<5:return None,diagnostics,'INSUFFICIENT_COMMON_VOLTAGE_SUPPORT'
    change=late[0]-early[0];change[~both]=np.nan
    return {'static':early[0].tolist(),'delta':change.tolist(),'availability':both.astype(int).tolist(),
            'operating':[early[1],late[1],early[2],early[3],late[2],late[3]],
            'relative_c_rate_mismatch':mismatch},diagnostics,'ELIGIBLE'
