"""Generate the ten required N2 screening figures without embedded titles."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/n2_plots"

def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/name,dpi=180); plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=pd.read_csv(ROOT/"results/n2_dev/summary.csv")
    effects=pd.read_csv(ROOT/"results/n2_dev/incremental_effects.csv")
    fig,ax=plt.subplots(figsize=(9,4.5)); summary.pivot(index="fold",columns="variant",values="dataset_macro_mape_percent").plot.bar(ax=ax); ax.set_ylabel("MAPE (%)"); ax.set_xlabel(""); ax.tick_params(axis="x",rotation=0); save(fig,"01_foldwise_mape.png")
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(effects.contrast,effects.mean_gain_pp); ax.axhline(0,color="black",lw=.8); ax.set_ylabel("Gain (percentage points)"); ax.set_xlabel(""); ax.tick_params(axis="x",rotation=20); save(fig,"02_incremental_gain.png")
    pair=summary[summary.variant.isin(["N2-C2R_DUALABS","N2-C2_ADME"])].pivot(index="fold",columns="variant",values="dataset_macro_mape_percent")
    fig,ax=plt.subplots(figsize=(6,4.5)); ax.plot(pair.index,pair["N2-C2R_DUALABS"],"o-",label="C2R"); ax.plot(pair.index,pair["N2-C2_ADME"],"o-",label="C2"); ax.set_ylabel("MAPE (%)"); ax.set_xlabel(""); ax.legend(); save(fig,"03_c2_c2r_paired.png")
    horizon=pd.read_csv(ROOT/"results/n2_dev/per_horizon.csv"); horizon["bin"]=(horizon.cycle_index//100)*100; hm=horizon.groupby(["variant","bin"],as_index=False).mape_percent.mean()
    fig,ax=plt.subplots(figsize=(9,4.5));
    for variant,group in hm.groupby("variant"): ax.plot(group.bin,group.mape_percent,label=variant)
    ax.set_ylabel("MAPE (%)"); ax.set_xlabel("Cycle index"); ax.legend(ncol=2); save(fig,"04_per_horizon_mape.png")
    def load_rep(variant):
        path=(ROOT/"results/n1a_input_attribution/N1A-V4_SOH_RAW"/"HUST"/"seed2024"/"latent_representation.npz") if variant=="N2-C0_BASE" else (ROOT/"results/n2_dev"/variant/"HUST"/"seed2024"/"validation_representation.npz")
        with np.load(path,allow_pickle=False) as z:
            target=z["val_target" if variant=="N2-C0_BASE" else "target"]*0.2+0.8; pred=z["val_prediction" if variant=="N2-C0_BASE" else "prediction"]*0.2+0.8; mask=z["val_target_mask" if variant=="N2-C0_BASE" else "target_mask"]
        return target,pred,mask
    fig,ax=plt.subplots(figsize=(9,4.5));
    for variant,color in [("N2-C0_BASE","C0"),("N2-C3_AMF","C3")]:
        target,pred,mask=load_rep(variant); valid=mask.sum(0)>0; t=np.where(valid,target,np.nan).mean(0); p=np.where(valid,pred,np.nan).mean(0); ax.plot(np.arange(100,5000,100),t[100:5000:100],"-",label=f"{color} true"); ax.plot(np.arange(100,5000,100),p[100:5000:100],"--",label=f"{color} predicted")
    ax.set_ylabel("SOH"); ax.set_xlabel("Cycle index"); ax.legend(ncol=2); save(fig,"05_representative_trajectories.png")
    rep=pd.read_csv(ROOT/"results/n2_representation/summary.csv"); fig,ax=plt.subplots(figsize=(9,4.5));
    for variant,group in rep.groupby("variant"): ax.plot(group.groupby("cycle_index").second_norm.mean(),label=variant)
    ax.set_ylabel("Second-view latent norm"); ax.set_xlabel("Cycle index"); ax.legend(ncol=2); save(fig,"06_latent_norm.png")
    gate=pd.read_csv(ROOT/"results/n2_gate_diagnostics/gate_by_cycle.csv"); fig,ax=plt.subplots(figsize=(8,4.5)); gate.groupby("cycle_index").gate_mean.mean().plot(ax=ax); ax.set_ylabel("Gate mean"); ax.set_xlabel("Cycle index"); save(fig,"07_gate_cycle.png")
    fig,ax=plt.subplots(figsize=(6,4.5)); ax.scatter(gate.q_mean,gate.gate_mean,s=8,alpha=.35); ax.set_ylabel("Gate mean"); ax.set_xlabel("SOH input"); save(fig,"08_gate_soh.png")
    fig,ax=plt.subplots(figsize=(6,4.5)); ax.scatter(gate.deformation_mean,gate.gate_mean,s=8,alpha=.35); ax.set_ylabel("Gate mean"); ax.set_xlabel("Deformation magnitude"); save(fig,"09_gate_deformation.png")
    efficiency=pd.read_csv(ROOT/"results/n2_dev/parameter_efficiency.csv"); fig,ax=plt.subplots(figsize=(7,4.5)); ax.scatter(efficiency.active_parameters,efficiency.mean_mape,s=55); [ax.annotate(row.variant,(row.active_parameters,row.mean_mape)) for row in efficiency.itertuples()]; ax.set_ylabel("Mean MAPE (%)"); ax.set_xlabel("Active parameters"); save(fig,"10_parameter_efficiency.png")
    return 0

if __name__=="__main__": raise SystemExit(main())
