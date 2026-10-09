"""Python evidence plots: paired cells, fold means, batteries and horizons."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/m5_local_gating"
OUT = ROOT/"report/figures/m5_local_gating"
NAMES = ["LOCAL_GATE_ON","LOCAL_GATE_OFF","GATE_LOCAL_ON","GATE_LOCAL_OFF","MAIN_LOCAL","MAIN_GATE","INTERACTION_LOCAL_GATE"]
LABELS = ["Local | gate on","Local | gate off","Gate | local on","Gate | local off","Local main effect","Gate main effect","Local x Gate interaction"]


def rows(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig,name):
    for suffix in ("png","svg","pdf"):
        fig.savefig(OUT/f"{name}.{suffix}",dpi=300)
    plt.close(fig)


def main():
    done=json.loads((DATA/"M5_COMPLETION.json").read_text())
    assert done["status"]=="DONE" and done["formal_fits"]==48
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42})
    gates=json.loads((DATA/"MECHANISM_GATES.json").read_text())
    pairs=rows(DATA/"PAIRED_EFFECTS.csv")
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.6),gridspec_kw={"width_ratios":[1.8,1]},layout="constrained")
    a,b=axes
    source=[]
    for y,name in enumerate(NAMES):
        g=gates[name]
        vals=[float(r["gain_pp"]) for r in pairs if r["contrast"]==name]
        offsets=np.linspace(-.15,.15,len(vals))
        a.scatter(vals,y+offsets,s=13,color="#a1b1bf",alpha=.65)
        for fold,val in g["fold_mean_gain_pp"].items():
            a.scatter(val,y,s=31,facecolors="none",edgecolors="#385a73",linewidths=1)
            source.append({"contrast":name,"fold":fold,"fold_mean_gain_pp":val,"overall_mean_gain_pp":g["mean_gain_pp"],"gate_status":g["status"]})
        color="#007d70" if g["status"]=="PASS" else "#a95a43"
        a.scatter(g["mean_gain_pp"],y,s=42,marker="D",color=color,zorder=4)
        pct=100*g["unique_battery_improved_fraction"]
        b.barh(y,pct,color=color if g["status"]=="PASS" else "#a1b1bf")
        b.text(pct+1.2,y,f"{pct:.1f}%",va="center",fontsize=8)
    a.axvline(0,color="#444",lw=.8)
    a.axvline(.03,color="#777",ls="--",lw=.8)
    a.set_yticks(range(7),LABELS)
    a.invert_yaxis(); a.grid(axis="x",alpha=.18)
    a.set_xlabel("Error reduction / cooperative effect (pp)")
    a.set_title("a  Paired effects and interaction",loc="left",fontweight="bold")
    b.axvline(50,color="#777",ls="--",lw=.8)
    b.set_yticks(range(7),[""]*7); b.invert_yaxis(); b.set_xlim(0,110)
    b.set_xlabel("Physical batteries with positive contrast (%)")
    b.set_title("b  Battery coverage",loc="left",fontweight="bold")
    fig.suptitle("M5: Local x Gate, retrained 4-fold / 3-seed controls",fontsize=10)
    fig.supxlabel("Small dots: 12 paired cells; circles: 4 fold means; diamonds: overall mean.\nGreen means every frozen gate passed. These marks are not confidence intervals.",fontsize=7)
    save(fig,"M5_EFFECTS_AND_BATTERY_COVERAGE")
    with (OUT/"M5_EFFECT_FIGURE_SOURCE.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(source[0])); w.writeheader(); w.writerows(source)
    models={r["variant"]:r for r in rows(DATA/"MODEL_SUMMARY.csv")}
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.6),layout="constrained")
    a,b=axes
    grid=np.array([[float(models[v]["dataset_macro_mape_percent"]) for v in ("D","B")],
                   [float(models[v]["dataset_macro_mape_percent"]) for v in ("C","A")]])
    im=a.imshow(grid,cmap="viridis_r",aspect="auto")
    for i,j in np.ndindex(grid.shape):
        v=(("D","B"),("C","A"))[i][j]
        a.text(j,i,f"{v}\n{grid[i,j]:.4f}%",ha="center",va="center",fontsize=10,
               color="white" if grid[i,j]>np.mean(grid) else "black")
    a.set_xticks([0,1],["Gate off + token MLP","Gate on"])
    a.set_yticks([0,1],["k1 + token MLP","k4 local"])
    a.set_title("a  Overall macro MAPE",loc="left",fontweight="bold")
    fig.colorbar(im,ax=a,label="MAPE (%)",shrink=.8)
    colors={"A":"#225b82","B":"#87a8be","C":"#ad6847","D":"#d7b29e"}
    fields=["h50_mape_percent","h100_mape_percent","h200_mape_percent","h400_mape_percent","long_mape_percent"]
    for v,r in models.items():
        b.plot(range(5),[float(r[k]) for k in fields],"o-",label=v,color=colors[v],lw=1.2,ms=3)
    b.set_xticks(range(5),["1–50","1–100","1–200","1–400",">400"])
    b.set_xlabel("Future-cycle interval; cumulative short windows")
    b.set_ylabel("Domain-macro MAPE (%)")
    b.set_title("b  Horizon profile",loc="left",fontweight="bold")
    b.legend(ncol=2); b.grid(axis="y",alpha=.18)
    fig.suptitle("M5: same input, SOH anchor, Direct Head and training budget",fontsize=10)
    fig.supxlabel("Development evidence only. Long-horizon battery support differs; see HORIZON_SUPPORT.csv.",fontsize=7)
    save(fig,"M5_FACTORIAL_AND_HORIZONS")
    print("M5_FIGURES_CREATED")


if __name__=="__main__":
    main()
