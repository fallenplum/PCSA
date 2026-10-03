"""Generate the locked N3 diagnostic figures with matplotlib."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/n3_plots"; OUT.mkdir(parents=True,exist_ok=True)
COL={"N3-H0_TRANSFORMER":"#4C78A8","N3-H1_MAMBA2":"#9E9E9E","N3-H2_MULTISCALE":"#F58518"}
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(name,fig):
    fig.tight_layout(); fig.savefig(OUT/name,dpi=220,bbox_inches="tight"); plt.close(fig)
def main():
    s=rows(ROOT/"results/n3_dev/summary.csv"); complete=[r for r in s if r["status"]=="COMPLETE"]
    # 1 fold-wise
    fig,ax=plt.subplots(figsize=(6,3.2)); folds=sorted(set(r["fold"] for r in complete))
    for v in ("N3-H0_TRANSFORMER","N3-H2_MULTISCALE"):
        y=[float(next(r["dataset_macro_mape_percent"] for r in complete if r["variant"]==v and r["fold"]==f)) for f in folds]; ax.plot(folds,y,"o-",label=v.replace("N3-",""),color=COL[v])
    ax.set_ylabel("Dataset-macro MAPE (%)"); ax.legend(); save("01_foldwise_mape.png",fig)
    # paired H0/H1 and H0/H2
    for idx,v,name in [(2,"N3-H2_MULTISCALE","03_paired_h0_h2.png")]:
        fig,ax=plt.subplots(figsize=(4,3)); x=[]; y=[]
        for f in folds:
            x.append(float(next(r["dataset_macro_mape_percent"] for r in complete if r["variant"]=="N3-H0_TRANSFORMER" and r["fold"]==f))); y.append(float(next(r["dataset_macro_mape_percent"] for r in complete if r["variant"]==v and r["fold"]==f)))
        ax.scatter(x,y,c=[COL[v]]*len(x)); lo=min(x+y); hi=max(x+y); ax.plot([lo,hi],[lo,hi],"k--",lw=.8); ax.set_xlabel("H0 MAPE (%)"); ax.set_ylabel(v.replace("N3-","")+" MAPE (%)"); save(name,fig)
    fig,ax=plt.subplots(figsize=(4,3)); ax.text(.5,.5,"H1 not run\nMamba2 dependency failure",ha="center",va="center"); ax.set_axis_off(); save("02_paired_h0_h1.png",fig)
    # 4 horizon
    fig,ax=plt.subplots(figsize=(6,3.2));
    for v in ("N3-H0_TRANSFORMER","N3-H2_MULTISCALE"):
        vals=[]
        for f in folds:
            p=ROOT/"results/n3_dev"/v/f/f"seed2024"/"horizon_error.csv"; rr=rows(p); vals.append(np.mean([float(q["mape_percent"]) for q in rr]))
        ax.plot(folds,vals,"o-",label=v.replace("N3-",""),color=COL[v])
    ax.set_ylabel("Mean per-horizon MAPE (%)"); ax.legend(); save("04_per_horizon_mape.png",fig)
    # 5 params
    fig,ax=plt.subplots(figsize=(4.5,3.2));
    for r in complete:
        ax.scatter(int(r["active_forward_path_parameters"]),float(r["dataset_macro_mape_percent"]),color=COL[r["variant"]]);
    ax.set_xlabel("Active parameters"); ax.set_ylabel("Development MAPE (%)"); save("05_parameter_vs_mape.png",fig)
    # 6 order
    oe=rows(ROOT/"results/n3_order/order_effects.csv"); fig,ax=plt.subplots(figsize=(7,3.2)); labels=[]; vals=[]
    for v in ("N3-H0_TRANSFORMER","N3-H2_MULTISCALE"):
        for q in ("reverse_content_fixed_position","shuffle_content_fixed_position"):
            z=next(r for r in oe if r["variant"]==v and r["condition"]==q); labels.append(v.replace("N3-","")+"\n"+q.split("_")[0]); vals.append(-float(z["mean_gain_pp"]))
    ax.bar(labels,vals,color=[COL["N3-H0_TRANSFORMER"],COL["N3-H0_TRANSFORMER"],COL["N3-H2_MULTISCALE"],COL["N3-H2_MULTISCALE"]]); ax.set_ylabel("MAPE change (pp)"); save("06_order_sensitivity.png",fig)
    # 7 windows
    wr=rows(ROOT/"results/n3_windows/window_summary.csv"); fig,axs=plt.subplots(1,2,figsize=(8,3.2),sharey=True); wins=["FIRST_25","FIRST_50","LAST_10","LAST_25","LAST_50","QUARTER_1","QUARTER_2","QUARTER_3","QUARTER_4","FULL_100"]
    for ax,v in zip(axs,("N3-H0_TRANSFORMER","N3-H2_MULTISCALE")):
        vals=[np.mean([float(r["dataset_macro_mape_percent"]) for r in wr if r["variant"]==v and r["window"]==w]) for w in wins]; im=ax.imshow(np.asarray(vals)[None,:],aspect="auto",cmap="viridis"); ax.set_xticks(range(len(wins)),wins,rotation=70,fontsize=6); ax.set_yticks([]); ax.set_title(v.replace("N3-",""))
    save("07_history_window_heatmap.png",fig)
    # 8 no pos
    no=next((r for r in oe if r["condition"]=="no_position" and r["variant"]=="N3-H0_TRANSFORMER"),None); fig,ax=plt.subplots(figsize=(4,3)); data=[float(r["mean_gain_pp"]) for r in oe if r["condition"]=="no_position"]; ax.bar(["H0","H2"],[-x for x in data],color=[COL["N3-H0_TRANSFORMER"],COL["N3-H2_MULTISCALE"]]); ax.set_ylabel("MAPE change (pp)"); save("08_no_position_effect.png",fig)
    # 9/10
    sw=rows(ROOT/"results/n3_multiscale/scale_weights.csv"); fig,ax=plt.subplots(figsize=(5,3));
    for key in ("alpha_short","alpha_medium","alpha_long"): ax.plot([r["fold"] for r in sw],[float(r[key]) for r in sw],"o-",label=key.replace("alpha_", "")); ax.legend(); ax.set_ylim(0,1); save("09_h2_scale_weights.png",fig)
    bn=rows(ROOT/"results/n3_multiscale/branch_norms.csv"); fig,ax=plt.subplots(figsize=(5,3));
    for key in ("short_residual_norm","medium_residual_norm","long_residual_norm"): ax.plot([r["fold"] for r in bn],[float(r[key]) for r in bn],"o-",label=key.replace("_residual_norm","")); ax.legend(); ax.set_ylabel("Residual norm"); save("10_h2_branch_residual_norms.png",fig)
    # 11 stats
    st=rows(ROOT/"results/n3_representation/representation_statistics.csv"); fig,ax=plt.subplots(figsize=(5,3)); x=np.arange(4); w=.35; 
    for i,v in enumerate(("N3-H0_TRANSFORMER","N3-H2_MULTISCALE")): ax.bar(x+i*w,[float(r["adjacent_token_cosine"]) for r in st if r["variant"]==v],w,label=v.replace("N3-","")); ax.set_xticks(x+w/2,[r["fold"] for r in st if r["variant"]=="N3-H0_TRANSFORMER"]); ax.set_ylabel("Adjacent token cosine"); ax.legend(); save("11_representation_statistics.png",fig)
    # 12 representative trajectory from first H2 battery
    p=ROOT/"results/n3_dev/N3-H2_MULTISCALE/HUST/seed2024/trajectory_example.csv"; rr=rows(p); fig,ax=plt.subplots(figsize=(6,3)); bid=rr[0]["battery_id"]; z=[r for r in rr if r["battery_id"]==bid]; ax.plot([int(r["cycle_index"]) for r in z],[float(r["target_real"]) for r in z],label="target"); ax.plot([int(r["cycle_index"]) for r in z],[float(r["prediction_real"]) for r in z],label="prediction"); ax.set_xlabel("Cycle"); ax.set_ylabel("SOH"); ax.legend(); save("12_representative_trajectories.png",fig)
    (OUT/"manifest.json").write_text(json.dumps({"status":"COMPLETE","figure_count":12,"backend":"matplotlib","titles_embedded":False},indent=2),encoding="utf-8")
if __name__=="__main__": main()
