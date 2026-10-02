"""Fit source-train-only latent probes and evaluate them on source validation."""
from __future__ import annotations
import csv,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
import run_n1a_latent_probes as base
FOLDS=('HUST','ISU_ILCC','RWTH','MATR'); VARIANTS=('N2-C0_BASE','N2-C1_LEPE','N2-C2R_DUALABS','N2-C2_ADME','N2-C3_AMF'); SEED=2024; CONTEXT=100; HORIZON=5000
def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=[]
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    with path.open('w',encoding='utf-8-sig',newline='') as f: w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def main():
    summary=[]
    for variant in VARIANTS:
        for fold in FOLDS:
            path=ROOT/'results/n1a_input_attribution/N1A-V4_SOH_RAW'/fold/f'seed{SEED}'/'latent_representation.npz' if variant=='N2-C0_BASE' else ROOT/'results/n2_dev'/variant/fold/f'seed{SEED}'/'latent_representation.npz'
            with np.load(path,allow_pickle=False) as z:
                train_h=z['train_history'].astype(float); val_h=z['val_history'].astype(float); train_mask=z['train_cycle_mask'].astype(bool); val_mask=z['val_cycle_mask'].astype(bool); train_x=base.pooled(train_h,train_mask); val_x=base.pooled(val_h,val_mask); train_q=z['train_soh_prefix'].astype(float); val_q=z['val_soh_prefix'].astype(float)
                train_y={'q_K':train_q[:,-1],'early_q_slope':base.early_slope(train_q),'eol_index':z['train_eol_index'].astype(float)}; val_y={'q_K':val_q[:,-1],'early_q_slope':base.early_slope(val_q),'eol_index':z['val_eol_index'].astype(float)}; positions=np.linspace(CONTEXT,HORIZON-1,32,dtype=int); train_future=base.interpolate_future(z['train_target'].astype(float),z['train_target_mask'].astype(bool),positions); val_future=base.interpolate_future(z['val_target'].astype(float),z['val_target_mask'].astype(bool),positions); mean,components,ratio=base.fit_pca(train_future,3); train_f=np.where(np.isfinite(train_future),train_future,mean[None,:]); val_f=np.where(np.isfinite(val_future),val_future,mean[None,:]); train_y['future_trajectory_pca']=(train_f-mean[None,:])@components.T; val_y['future_trajectory_pca']=(val_f-mean[None,:])@components.T
            for target_name in ('q_K','early_q_slope','eol_index','future_trajectory_pca'):
                beta,xm,xs=base.ridge_fit(train_x,np.asarray(train_y[target_name],float)); pred=base.ridge_predict(val_x,beta,xm,xs); truth=np.asarray(val_y[target_name],float)
                if truth.ndim==1: summary.append({'variant':variant,'fold':fold,'target':target_name,'component':'scalar',**base.metrics(pred,truth),'train_count':len(train_x),'val_count':len(val_x)})
                else:
                    for component in range(truth.shape[1]): summary.append({'variant':variant,'fold':fold,'target':target_name,'component':f'PC{component+1}','explained_variance_ratio':float(ratio[component]),**base.metrics(pred[:,component],truth[:,component]),'train_count':len(train_x),'val_count':len(val_x)})
    write(ROOT/'results/n2_representation/probe_summary.csv',summary)
    (ROOT/'results/n2_representation/probe_manifest.json').write_text(json.dumps({'status':'COMPLETE','rows':len(summary),'fit_scope':'source-train latent only; source-validation evaluation','backpropagation':False,'outer_test_accessed':False},indent=2),encoding='utf-8')
    print({'rows':len(summary),'fit_scope':'source-train latent only','outer_test_accessed':False})
if __name__=='__main__': main()
