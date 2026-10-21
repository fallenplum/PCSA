"""Pure metrics in mAh; fixed windows and channel-cluster paired uncertainty."""
from __future__ import annotations
import numpy as np

WINDOWS = {'full': (0,96), 'near': (0,32), 'middle': (32,64), 'far': (64,96)}
RISKS = ('mae','mse','bias','mape','level_mse','residual_mse')


def cell_risks(prediction, target, mask, window='full'):
    pred, y, valid = np.asarray(prediction), np.asarray(target), np.asarray(mask)
    if pred.shape != (24,96) or y.shape != pred.shape or valid.shape != pred.shape or valid.dtype != bool:
        raise ValueError('FIXED_PREDICTION_SUPPORT_SHAPE')
    if np.any(~np.isfinite(pred[valid])) or np.any(~np.isfinite(y[valid])) or np.any(y[valid]<0):
        raise ValueError('INVALID_SUPPORTED_PREDICTION_OR_TARGET')
    lo,hi=WINDOWS[window]; out=[]
    for i in range(24):
        idx=np.flatnonzero(valid[i,lo:hi])+lo
        row=dict(cell=i,support=len(idx),positive_target_support=0,**{k:None for k in RISKS})
        if len(idx):
            yy=y[i,idx]; e=pred[i,idx]-yy; positive=yy>0
            row.update(mae=float(np.abs(e).mean()),mse=float((e*e).mean()),bias=float(e.mean()),
                       mape=float(100*np.mean(np.abs(e[positive])/yy[positive])) if positive.any() else None,
                       positive_target_support=int(positive.sum()),level_mse=float(e.mean()**2),
                       residual_mse=float(((e-e.mean())**2).mean()))
        out.append(row)
    return out


def mean_seed_risks(seed_records):
    if not seed_records or any(len(x)!=24 for x in seed_records):
        raise ValueError('SEED_RECORD_SET')
    out=[]
    for cell in range(24):
        rows=[s[cell] for s in seed_records]
        if any(r['cell']!=cell or r['support']!=rows[0]['support'] or r['positive_target_support']!=rows[0]['positive_target_support'] for r in rows):
            raise ValueError('SEED_SUPPORT_MISMATCH')
        row={k:rows[0][k] for k in ('cell','support','positive_target_support')}
        for k in RISKS:
            values=[r[k] for r in rows]
            if any(v is None for v in values) and not all(v is None for v in values):
                raise ValueError('SEED_RISK_SUPPORT_MISMATCH')
            row[k]=None if values[0] is None else float(np.mean(values))
        out.append(row)
    return out


def aggregate(records):
    out={'registered_cells':len(records),'supported_cells':sum(r['support']>0 for r in records),
         'scored_points':sum(r['support'] for r in records),
         'positive_target_points':sum(r['positive_target_support'] for r in records)}
    for k in RISKS:
        vals=[r[k] for r in records if r[k] is not None]
        out[k]=float(np.mean(vals)) if vals else None
    out['rmse']=float(np.sqrt(out['mse'])) if out['mse'] is not None else None
    return out


def comparison(control, candidate, channels, n_bootstrap=20_000, seed=2024):
    if len(control)!=24 or len(candidate)!=24 or len(channels)!=24 or len(set(channels))!=8:
        raise ValueError('FIXED_PAIRED_CHANNEL_COHORT')
    differences=[]
    for i,(a,b) in enumerate(zip(control,candidate)):
        if a['cell']!=i or b['cell']!=i or a['support']!=b['support']:
            raise ValueError('PAIRED_SUPPORT_MISMATCH')
        if not a['support']:
            return dict(status='INCONCLUSIVE_FIXED_CELL_SUPPORT',mae_reduction_mAh=None,
                        relative_mae_reduction=None,ci95_mAh=None,improved_cells=None,
                        unsupported_cells=sum(r['support']==0 for r in control),cells=24,
                        bootstrap_unit='channel_cluster',clusters=8)
        differences.append(a['mae']-b['mae'])
    differences=np.asarray(differences)
    groups=sorted(set(channels))
    grouped=[]
    for group in groups:
        ids=np.flatnonzero(np.asarray(channels)==group)
        if len(ids)!=3:
            raise ValueError('CHANNEL_THREE_REPLICAS')
        grouped.append(differences[ids].mean())
    rng=np.random.default_rng(seed)
    boots=np.asarray(grouped)[rng.integers(0,8,size=(n_bootstrap,8))].mean(axis=1)
    mean=float(differences.mean()); base=aggregate(control)['mae']
    return dict(mae_reduction_mAh=mean, relative_mae_reduction=mean/base if base else None,
                ci95_mAh=np.quantile(boots,[.025,.975]).tolist(),improved_cells=int((differences>0).sum()),
                worsened_cells=int((differences<0).sum()),tied_cells=int((differences==0).sum()),
                bootstrap_unit='channel_cluster',clusters=8,cells=24,bootstrap_replicates=n_bootstrap,seed=seed)


def rate_strata(target_actions, support):
    discharge=np.asarray(target_actions)[:,:,2]/35.0
    far=np.zeros((24,96),bool);far[:,64:]=True
    return {'lt2':support & far & (discharge<2),
            '2to3':support & far & (discharge>=2) & (discharge<3),
            'ge3':support & far & (discharge>=3)}


def gate(records, channels, rate_records):
    """records[family_arm][window]; MLP already contains mean seed RISKS."""
    if set(rate_records)!={'lt2','2to3','ge3'}:
        raise ValueError('ALL_THREE_FIXED_RATE_STRATA_REQUIRED')
    checks={}; pairs={}
    for window in ('full','far'):
        pair=comparison(records['ET_H'][window],records['ET_HEIS'][window],channels)
        pairs[window]=pair
        enough=pair['ci95_mAh'] is not None
        checks[f'{window}_cluster_CI_positive']=pair['ci95_mAh'][0]>0 if enough else None
        candidate=aggregate(records['ET_HEIS'][window])['mae']
        for family in ('Ridge','ET','MLP'):
            checks[f'{window}_beats_{family}_H']=candidate < aggregate(records[f'{family}_H'][window])['mae'] if enough else None
    checks['far_strict_majority']=pairs['far']['improved_cells']>=13 if pairs['far']['improved_cells'] is not None else None
    strata={}; adequate=True
    for name, info in rate_records.items():
        a,b=info['control'],info['candidate']
        ids=[i for i in range(24) if a[i]['support']]
        if any(a[i]['support']!=b[i]['support'] for i in range(24)):
            raise ValueError('RATE_SUPPORT_MISMATCH')
        ng=len({channels[i] for i in ids})
        enough=len(ids)>=8 and ng>=4
        adequate &= enough
        gain=float(np.mean([a[i]['mae']-b[i]['mae'] for i in ids])) if ids else None
        strata[name]=dict(cells=len(ids),channels=ng,scored_points=sum(a[i]['support'] for i in ids),
                          adequate=enough,mae_reduction_mAh=gain)
        checks[f'rate_{name}_nonnegative']=gain is not None and gain>=0 if enough else None
    any_fail=any(value is False for value in checks.values())
    incomplete=any(value is None for value in checks.values())
    status='STOP_EIS_QUALIFICATION' if any_fail else ('INCONCLUSIVE_FIXED_SUPPORT' if incomplete else 'RETAIN_CONDITIONAL_INFORMATION_CANDIDATE')
    return dict(status=status,checks=checks,primary_pairs=pairs,rate_strata=strata,
                interpretation='source_development_conditional_risk_only_no_novelty_or_causality')
