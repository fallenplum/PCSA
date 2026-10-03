"""Post-hoc, no-gradient probes and geometry statistics for N3 histories."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
VARIANTS = ("N3-H0_TRANSFORMER", "N3-H2_MULTISCALE")
SEED = 2024

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def masked_pool(h, mask):
    m = mask.astype(np.float64)[..., None]
    return (h * m).sum(1) / np.maximum(m.sum(1), 1.0)

def ridge_fit_predict(xtr, ytr, xva, alpha=10.0):
    mu, sd = xtr.mean(0), xtr.std(0); sd[sd < 1e-6] = 1.0
    a = (xtr-mu)/sd; b = (xva-mu)/sd
    aug = np.concatenate([a, np.ones((len(a),1))], axis=1)
    augv = np.concatenate([b, np.ones((len(b),1))], axis=1)
    reg = np.eye(aug.shape[1]); reg[-1,-1] = 0
    w = np.linalg.solve(aug.T@aug + alpha*reg, aug.T@ytr)
    return augv @ w

def score(y, pred):
    err = pred-y; denom = np.square(y-y.mean()).sum()
    return {"r2": float(1-np.square(err).sum()/denom) if denom > 1e-12 else float("nan"),
            "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(np.square(err).mean()))}

def slope_rows(soh, mask):
    out=[]
    for y,m in zip(soh,mask):
        n=min(25,int(m.sum())); t=np.arange(n,dtype=float); out.append(np.polyfit(t,y[:n],1)[0] if n>=2 else 0.0)
    return np.asarray(out)

def fill_targets(target, mask):
    out=np.empty_like(target,dtype=np.float64); grid=np.arange(target.shape[1])
    for i,(y,m) in enumerate(zip(target,mask)):
        valid=np.flatnonzero(m)
        out[i]=np.interp(grid,valid,y[valid]) if len(valid)>=2 else y
    return out

def main():
    probes=[]; stats=[]
    for variant in VARIANTS:
        for fold in FOLDS:
            p=ROOT/"results/n3_dev"/variant/fold/f"seed{SEED}"/"latent_representation.npz"
            with np.load(p,allow_pickle=False) as z: d={k:z[k] for k in z.files}
            htr,hva=d["train_history"].astype(float),d["val_history"].astype(float)
            mtr,mva=d["train_cycle_mask"],d["val_cycle_mask"]
            xtr,xva=masked_pool(htr,mtr),masked_pool(hva,mva)
            y_targets={
                "q_K_proxy_observed_soh_end": np.asarray([y[max(0,int(m.sum())-1)] for y,m in zip(d["train_soh_prefix"],mtr)]),
                "early_soh_slope": slope_rows(d["train_soh_prefix"],mtr),
                "eol_lifetime": d["train_eol_index"].astype(float),
            }
            va_targets={
                "q_K_proxy_observed_soh_end": np.asarray([y[max(0,int(m.sum())-1)] for y,m in zip(d["val_soh_prefix"],mva)]),
                "early_soh_slope": slope_rows(d["val_soh_prefix"],mva),
                "eol_lifetime": d["val_eol_index"].astype(float),
            }
            for name,y in y_targets.items():
                pred=ridge_fit_predict(xtr,y,xva); probes.append({"variant":variant,"fold":fold,"target":name,**score(va_targets[name],pred),"fit_scope":"source_train_to_source_val","gradient":False})
            tar=fill_targets(d["train_target"],d["train_target_mask"]); valtar=fill_targets(d["val_target"],d["val_target_mask"])
            center=tar.mean(0); _,_,vt=np.linalg.svd(tar-center,full_matrices=False); comps=vt[:3]
            coeff=(tar-center)@comps.T; valcoeff=(valtar-center)@comps.T
            for j in range(3):
                pred=ridge_fit_predict(xtr,coeff[:,j],xva); probes.append({"variant":variant,"fold":fold,"target":f"future_trajectory_pca_pc{j+1}",**score(valcoeff[:,j],pred),"fit_scope":"source_train_to_source_val","gradient":False})
            token=htr; norm=np.linalg.norm(token,axis=-1); unit=token/np.maximum(norm[...,None],1e-8)
            adj=np.sum(unit[:,:-1]*unit[:,1:],axis=-1); long=np.sum(unit[:,:25]*unit[:,75:],axis=-1)
            stats.append({"variant":variant,"fold":fold,"token_variance_over_cycle":float(token.var(axis=(0,2)).mean()),"pooled_representation_variance":float(xtr.var(axis=0).mean()),"adjacent_token_cosine":float(adj.mean()),"long_range_token_cosine_cycle1_26_vs_76_100":float(long.mean()),"train_batteries":int(len(token))})
    write_csv(ROOT/"results/n3_representation/probe_summary.csv",probes); write_csv(ROOT/"results/n3_representation/representation_statistics.csv",stats)
    print(f"representation audit complete: probes={len(probes)} stats={len(stats)}")
if __name__=="__main__": main()
