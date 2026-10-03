from __future__ import annotations

import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n4r_common import FOLDS

OUT=ROOT/"results/n4r_plots"; OUT.mkdir(parents=True,exist_ok=True)
PALETTE={"N4R-C0_H0_CHECKPOINT":"#6b7280","N4R-C1_H0_RESTART_FT":"#2563eb","N4R-C2_ADAPTER_ONLY":"#d97706","N4R-C3_ADAPTER_FULL_FT":"#7c3aed","N4R-F0_H0_SCRATCH":"#6b7280","N4R-F1_ADAPTER_SCRATCH":"#059669"}

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/(name+".png"),dpi=220,bbox_inches="tight"); fig.savefig(OUT/(name+".svg"),bbox_inches="tight"); plt.close(fig)
def means(rows,cells):
    return {c:{f:float(next(x["dataset_macro_mape_percent"] for x in rows if x["cell"]==c and x["fold"]==f)) for f in FOLDS} for c in cells}

def main():
    a=read(ROOT/"results/n4r_checkpoint_start/summary.csv"); b=read(ROOT/"results/n4r_scratch/summary.csv"); rows=a+b
    A=("N4R-C0_H0_CHECKPOINT","N4R-C1_H0_RESTART_FT","N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT"); B=("N4R-F0_H0_SCRATCH","N4R-F1_ADAPTER_SCRATCH")
    vals=means(rows,A+B)
    # 1 fold-wise Track A
    fig,ax=plt.subplots(figsize=(7.2,4)); x=np.arange(4); w=.19
    for i,c in enumerate(A): ax.bar(x+(i-1.5)*w,[vals[c][f] for f in FOLDS],w,label=c.replace("N4R-",""),color=PALETTE[c])
    ax.set_xticks(x,FOLDS); ax.set_ylabel("Dataset-macro MAPE (%)"); ax.legend(fontsize=7,ncol=2); save(fig,"01_checkpoint_start_fold_mape")
    # 2 paired F0/F1
    fig,ax=plt.subplots(figsize=(5.2,4)); x=np.arange(4)
    for f,i in zip(FOLDS,x): ax.plot([0,1],[vals[B[0]][f],vals[B[1]][f]],marker="o",color="#9ca3af",lw=1); ax.text(0,vals[B[0]][f]+.015,f,ha="right",fontsize=7)
    ax.set_xticks([0,1],["F0 H0","F1 H0 + adapter"]); ax.set_ylabel("Dataset-macro MAPE (%)"); save(fig,"02_scratch_paired_fold_mape")
    # 3 waterfall decomposition
    e=read(ROOT/"results/n4r_checkpoint_start/incremental_effects.csv"); ed={r["contrast"]:float(r["mean_gain_pp"]) for r in e}; names=["C0→C1","C1→C3"]; gains=[ed["C0_to_C1"],ed["C1_to_C3"]]
    fig,ax=plt.subplots(figsize=(5.6,4)); ax.bar(names,gains,color=["#2563eb","#7c3aed"]); ax.axhline(0,color="black",lw=.7); ax.set_ylabel("MAPE gain (percentage points)"); save(fig,"03_checkpoint_gain_decomposition")
    # 4/5 paired contrasts
    for name,left,right,filename in [("C1 vs C3",A[1],A[3],"04_c1_vs_c3_paired"),("F0 vs F1",B[0],B[1],"05_f0_vs_f1_paired")]:
        fig,ax=plt.subplots(figsize=(5.2,4)); x=np.arange(4)
        for f,i in zip(FOLDS,x): ax.plot([0,1],[vals[left][f],vals[right][f]],marker="o",color="#9ca3af",lw=1)
        ax.set_xticks([0,1],[left.replace("N4R-",""),right.replace("N4R-","")]); ax.set_ylabel("Dataset-macro MAPE (%)"); ax.set_xlabel(name); save(fig,filename)
    # 6/7 training curves
    curves=read(ROOT/"results/n4r_diagnostics/training_curves.csv")
    for cells,filename in [((A[1],A[3]),"06_restart_training_curves"),((B[0],B[1]),"07_scratch_training_curves")]:
        fig,ax=plt.subplots(figsize=(6.4,4))
        for c in cells:
            z=[r for r in curves if r["cell"]==c]; epochs=sorted({int(r["epoch"]) for r in z}); y=[np.mean([float(r["dataset_macro_mape_percent"]) for r in z if int(r["epoch"])==ep]) for ep in epochs]
            ax.plot(epochs,y,label=c.replace("N4R-",""),color=PALETTE[c])
        ax.set_xlabel("Epoch"); ax.set_ylabel("Validation dataset-macro MAPE (%)"); ax.legend(fontsize=7); save(fig,filename)
    # 8 core drift
    drift=read(ROOT/"results/n4r_diagnostics/core_drift.csv"); mods=["cycle_encoder","position","Transformer","history_norm","direct_head"]; fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(mods)); w=.36
    for i,c in enumerate((A[1],A[3])): ax.bar(x+(i-.5)*w,[np.mean([float(r["normalized_l2_drift"]) for r in drift if r["cell"]==c and r["module"]==m]) for m in mods],w,label=c.replace("N4R-",""),color=PALETTE[c])
    ax.set_xticks(x,mods,rotation=20); ax.set_ylabel("Normalized parameter drift"); ax.legend(fontsize=7); save(fig,"08_core_drift_by_module")
    # 9 adapter ratio
    ar=read(ROOT/"results/n4r_diagnostics/adapter_statistics.csv"); fig,ax=plt.subplots(figsize=(5.8,4)); cells=(A[2],A[3],B[1]); meansr=[np.mean([float(r["residual_ratio"]) for r in ar if r["variant"]==c]) for c in cells]; ax.bar([c.replace("N4R-","") for c in cells],meansr,color=[PALETTE[c] for c in cells]); ax.set_ylabel("||residual|| / ||s_global||"); ax.tick_params(axis="x",rotation=20); save(fig,"09_residual_global_norm_ratio")
    # 10 horizon
    ph=read(ROOT/"results/n4r_checkpoint_start/per_horizon.csv")+read(ROOT/"results/n4r_scratch/per_horizon.csv"); fig,ax=plt.subplots(figsize=(7,4))
    for c in A+B:
        z=[r for r in ph if r["cell"]==c]; by={int(q):np.mean([float(r["mape_percent"]) for r in z if int(r["cycle_index"])==q]) for q in sorted({int(r["cycle_index"]) for r in z})}; xs=sorted(by); ax.plot(xs,[by[q] for q in xs],label=c.replace("N4R-",""),color=PALETTE[c],lw=1)
    ax.set_xlabel("Forecast cycle"); ax.set_ylabel("Horizon MAPE (%)"); ax.legend(fontsize=6,ncol=2); save(fig,"10_per_horizon_mape")
    # 11 parameter efficiency
    pe=read(ROOT/"results/n4r_diagnostics/parameter_efficiency.csv"); fig,ax=plt.subplots(figsize=(7,4))
    for r in pe: ax.scatter(int(r["active_parameters"]),float(r["mean_mape_percent"]),s=45,color=PALETTE[r["cell"]],label=r["cell"].replace("N4R-",""))
    seen=set(); handles=[]; labels=[]
    for h,l in zip(*ax.get_legend_handles_labels()):
        if l not in seen: handles.append(h); labels.append(l); seen.add(l)
    ax.set_xlabel("Active forward-path parameters"); ax.set_ylabel("Mean dataset-macro MAPE (%)"); ax.legend(handles,labels,fontsize=6,ncol=2); save(fig,"11_parameter_efficiency")
    print(f"generated {len(list(OUT.glob('*.png')))} PNG and {len(list(OUT.glob('*.svg')))} SVG figures")

if __name__=="__main__": main()
