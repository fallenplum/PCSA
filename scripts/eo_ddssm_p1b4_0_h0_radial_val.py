"""Exposed source-validation H0 radial probe (diagnostic only, no target)."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import torch
from scripts.eo_ddssm_p1b import p1b2_diagnosis as b2
from scripts.eo_ddssm_p1b import p1b4_sin_intervention as sin

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research'/'eo_ddssm_p1b4_0'/'P1B4_H0_RADIAL_SENSITIVITY_SOURCEVAL.csv'
UNITS=(('ISU_ILCC',2024),('ISU_ILCC',1234),('MATR',2024),('MATR',1234))

def main():
    rows=[]; dev=torch.device('cpu'); t=torch.tensor([1.,2.,4.9])
    for fold,seed in UNITS:
        cache=b2.r1_mod.load_cache(sin.SOURCE_VAL_CACHE_ROOT/f'{fold}_val_clean.npz')
        model,sha=sin._load_c0(fold,seed,dev)
        v=b2._extract_both_views_summary_and_anchor(model,cache,dev)
        h=torch.from_numpy(v['H0']).float(); a=torch.from_numpy(v['a0']).float()
        n=torch.linalg.vector_norm(h,dim=-1).detach().numpy(); base=sin._eval_delta(model.core.head,h,a,t,mode='original',boundary_t=0.).detach().numpy()
        for scale in (0.9,1.0,1.1):
            d=sin._eval_delta(model.core.head,h*scale,a,t,mode='original',boundary_t=0.).detach().numpy(); diff=d-base
            rows.append({'fold':fold,'seed':seed,'checkpoint_sha256':sha,'scope':'source_val_exposed','n_cells':len(n),'radial_scale':scale,'h0_norm_mean':float(n.mean()),'h0_norm_p50':float(np.percentile(n,50)),'h0_norm_p95':float(np.percentile(n,95)),'delta_t1_mean':float(d[:,0].mean()),'delta_t2_mean':float(d[:,1].mean()),'delta_t4p9_mean':float(d[:,2].mean()),'delta_change_t1_mean':float(diff[:,0].mean()),'delta_change_t2_mean':float(diff[:,1].mean()),'delta_change_t4p9_mean':float(diff[:,2].mean()),'delta_change_t4p9_abs_p95':float(np.percentile(np.abs(diff[:,2]),95)),'source_only':True,'target_reads':0,'optimizer_updates':0})
        del model,cache,v,h,a
    OUT.parent.mkdir(parents=True,exist_ok=True); fields=sorted({k for r in rows for k in r})
    with OUT.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f'wrote {OUT} rows={len(rows)} target_reads=0 optimizer_updates=0')
if __name__=='__main__': main()

