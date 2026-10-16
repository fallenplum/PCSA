"""Bounded development smoke: 2 domains, absolute budgets, no official test access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from prefix import BUDGETS, assert_disjoint

HERE=Path(__file__).resolve().parent
SEEDS=(42,2024)

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    return {'mae_cycles':float(np.mean(np.abs(y-p))),
            'rmse_cycles':float(np.sqrt(np.mean((y-p)**2))),
            'mape_percent':float(100*np.mean(np.abs(y-p)/y))}

def fit_model(name, x, y, seed, normalize_mlp=True):
    # Scaling fitted on training cells exclusively, one feature row per cell at a fixed K.
    scaler=StandardScaler().fit(x)
    z=scaler.transform(x)
    if name=='Ridge': model=Ridge(alpha=10)
    elif name=='MLP': model=MLPRegressor(hidden_layer_sizes=(64,32),alpha=.01,
            learning_rate_init=.001,max_iter=1000 if normalize_mlp else 200,early_stopping=False,random_state=seed)
    elif name=='ExtraTrees': model=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=2,
            max_features=1.0,n_jobs=2,random_state=seed)
    else: raise ValueError(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        log_y=np.log(y)
        mean=float(log_y.mean()) if name=='MLP' and normalize_mlp else 0.
        scale=max(float(log_y.std()),1e-6) if name=='MLP' and normalize_mlp else 1.
        model.fit(z,(log_y-mean)/scale)
        model.life_log_mean_=mean
        model.life_log_scale_=scale
    return scaler,model,[str(w.message) for w in caught]

def predict(scaler,model,x):
    log_y=model.predict(scaler.transform(x))*model.life_log_scale_+model.life_log_mean_
    return np.exp(np.clip(log_y,-10,20))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mlp-repair-only',action='store_true')
    ap.add_argument('--legacy-mlp-target',action='store_true',help='Reproduce initial uncentered log-target smoke')
    args=ap.parse_args()
    start=time.perf_counter()
    data=json.loads((HERE/'local_private/development_features.json').read_text())
    split=json.loads((HERE/'artifacts/development_split.json').read_text())
    for source,groups in split['roles'].items(): assert_disjoint(groups)
    # Fail closed if a raw duplicate connects official train and val within smoke sources.
    manifest=json.loads((HERE/'artifacts/cell_manifest.json').read_text())
    for source,groups in split['roles'].items():
        fingerprints={part:{r['prefix10_sha256'] for r in manifest if Path(r['path']).name in ids} for part,ids in groups.items()}
        assert_disjoint(fingerprints)
    rows=[]; pred_rows=[]; warnings_out=[]
    for source in split['sources']:
        for k in BUDGETS:
            train=sorted([d for d in data if d['source']==source and d['budget']==k and d['part']=='train'],key=lambda d:d['cell'])
            val=sorted([d for d in data if d['source']==source and d['budget']==k and d['part']=='val'],key=lambda d:d['cell'])
            if len(train)<10 or not val: raise ValueError(f'Insufficient development support {source} K{k}')
            x=np.array([d['x'] for d in train]); y=np.array([d['y'] for d in train])
            xv=np.array([d['x'] for d in val]); yv=np.array([d['y'] for d in val])
            for name in (['MLP'] if args.mlp_repair_only else ['TrainMedian','Ridge','MLP','ExtraTrees']):
                for seed in SEEDS if name in ['MLP','ExtraTrees'] else [42]:
                    t=time.perf_counter()
                    if name=='TrainMedian': p=np.full(len(val),np.median(y)); warn=[]
                    else:
                        scaler,model,warn=fit_model(name,x,y,seed,normalize_mlp=not args.legacy_mlp_target); p=predict(scaler,model,xv)
                    row={'source':source,'budget':k,'model':name,'seed':seed,
                        'n_train':len(train),'n_val':len(val),'seconds':time.perf_counter()-t,
                        'warning_count':len(warn),**metrics(yv,p)}
                    rows.append(row)
                    warnings_out += [dict(source=source,budget=k,model=name,seed=seed,warning=w) for w in warn]
                    for d,pred in zip(val,p):
                        # Private predictions retain labels; public output contains aggregate metrics only.
                        pred_rows.append({'cell':d['cell'],'source':source,'budget':k,'model':name,'seed':seed,'y':d['y'],'prediction':float(pred)})
                    print(json.dumps(row),flush=True)
    tag='baseline_mlp_repair' if args.mlp_repair_only else 'baseline_smoke'
    with (HERE/f'artifacts/{tag}.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (HERE/f'local_private/{tag}_predictions.json').write_text(json.dumps(pred_rows,indent=2))
    (HERE/f'artifacts/{tag}_warnings.json').write_text(json.dumps(warnings_out,indent=2))
    report={'status':'COMPLETE','fits':len(rows),'elapsed_seconds':time.perf_counter()-start,
        'cpu_threads':2,'gpu_used':False,'official_test_evaluations':0,
        'task':'total cycle-life regression, v10 published labels, independent fixed-K fits',
        'selection':'none; all fixed configurations and failures reported',
        'mlp_target':'train-only standardized log lifetime' if not args.legacy_mlp_target else 'uncentered log lifetime',
        'not_evidence_for':'OOD generalization, adaptive stopping, SADT trajectory superiority, published baseline reproduction',
        'data_manifest_sha256':hashlib.sha256((HERE/'artifacts/cell_manifest.json').read_bytes()).hexdigest()}
    (HERE/f'artifacts/{"baseline_mlp_repair_DONE" if args.mlp_repair_only else "baseline_DONE"}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
