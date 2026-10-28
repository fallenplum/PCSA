"""Native-MAE domain-macro selection with positive-support MAPE secondary."""
import numpy as np
from scripts.causal_delta_bridge.metrics import dense_from_queries, assert_same
from scripts.target_observation_validity.scoring import score_archive

METRICS=('mape','mae','rmse','bias','mse','level_mse','shape_mse','cross_term')
def _mean(values):
    import math
    values=list(values)
    return math.fsum(float(v) for v in values)/len(values) if values else None

def aggregate(rows):
    out={}
    for window in dict.fromkeys(r['window'] for r in rows):
        selected=[r for r in rows if r['window']==window]
        by_domain={}
        for domain in sorted({r['domain'] for r in selected}):
            valid=[r for r in selected if r['domain']==domain and r['points']]
            percentage=[r for r in valid if r['mape'] is not None]
            by_domain[domain]={'batteries':len(valid),'points':sum(r['points'] for r in valid),
                'mape_batteries':len(percentage),'mape_points':sum(r['mape_points'] for r in valid),
                **{k:_mean(r[k] for r in (percentage if k=='mape' else valid)) for k in METRICS}}
        supported=[r for r in by_domain.values() if r['batteries']]
        percentage=[r for r in by_domain.values() if r['mape_batteries']]
        out[window]={'batteries':sum(r['batteries'] for r in supported),
            'unsupported_batteries':sum(r['points']==0 for r in selected),
            'points':sum(r['points'] for r in supported),'domains':len(supported),'mape_domains':len(percentage),
            'mape_batteries':sum(r['mape_batteries'] for r in supported),
            'mape_points':sum(r['mape_points'] for r in supported),'by_domain':by_domain,
            **{k:_mean(r[k] for r in (percentage if k=='mape' else supported)) for k in METRICS}}
    return out

def score(prediction,target,mask,ids,domains,**unused):
    archive=dict(prediction=np.asarray(prediction),target_encoded=np.asarray(target),
                 target_mask=np.asarray(mask),ids=np.asarray(ids),domains=np.asarray(domains))
    state=np.where(mask,1,0).astype(np.uint8)
    rows=score_archive(archive,state,'V')
    return aggregate(rows),rows
