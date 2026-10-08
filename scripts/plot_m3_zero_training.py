"""Python-only M3 evidence figures, with editable SVG and exact source CSVs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from audit_m3_zero_training import ROOT, OUT, FOLDS, ROLES, csv_read, numerical, dump, sha

FIG=ROOT/"report/figures"
COLORS={"B0":"#777777","B1":"#6487A5","B2":"#C88B65"}
FOLD_COLOR={"HUST":"#6487A5","ISU_ILCC":"#C88B65","RWTH":"#8B9D88","MATR":"#A191AB"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":9,
    "svg.fonttype":"none","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.7,"legend.frameon":False,"legend.fontsize":7,"savefig.facecolor":"white"})


def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/f"{name}.svg")
    fig.savefig(FIG/f"{name}.pdf")
    fig.savefig(FIG/f"{name}.png",dpi=300)
    fig.savefig(FIG/f"{name}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


def main():
    contract={"backend":"Python/matplotlib; existing project Python workflow","archetype":"quantitative grid",
        "claim":"B2 startup error is reproducible but correction output is largely an offset; trend strata and short/long gains do not support an origin-suppression mechanism.",
        "panels":{
            "M3_origin_diagnostic":"fixed-model startup MAPE and all-battery correction-vs-horizon curves; distinguish performance from component magnitude",
            "M3_battery_conflicts":"one vote per battery, valid short+long support, two matched comparisons",
            "M3_trend_gains":"fixed source-train trend tertiles, unique-battery gain distributions, two roles"},
        "size_mm":[183,128],"outputs":["editable SVG","TrueType PDF","PNG 300dpi","TIFF 600dpi"],
        "statistics":"descriptive; no p-values; folds share batteries; all denominators explicit",
        "review_risks":["held-in is not OOF","validation selected prior checkpoints","long labels unavailable for some batteries",
            "symlog axes must be labelled","correction curves include unlabelled horizons; error curves do not"],
        "source_data":["horizon_error_curve_summary.csv","correction_query_curve.csv","unique_battery_gains.csv","short_long_conflicts.csv"],
        "image_integrity":"No image data. All points from frozen model outputs, no removed outliers; symlog used for complete gain ranges."}
    dump(ROOT/"audit/M3_FIGURE_CONTRACT.json",contract)
    error=[numerical(r) for r in csv_read(OUT/"horizon_error_curve_summary.csv")]
    corr=[numerical(r) for r in csv_read(OUT/"correction_query_curve.csv")]
    gains=[numerical(r) for r in csv_read(OUT/"unique_battery_gains.csv")]
    conflicts=[numerical(r) for r in csv_read(OUT/"short_long_conflicts.csv")]
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,128/25.4),layout="constrained")
    for j,role in enumerate(ROLES):
        title="Source-train held-in (not OOF)" if j==0 else "Source-validation replay"
        ax=axs[0,j]
        for m in ("B0","B1","B2"):
            rs=sorted([r for r in error if r["role"]==role and r["model"]==m and r["future_offset"]<100],key=lambda r:r["future_offset"])
            ax.plot([r["future_offset"] for r in rs],[r["mape_percent"] for r in rs],color=COLORS[m],label=m,lw=1.5)
        ax.set(title=title,xlabel="Future offset from first forecast",ylabel="MAPE (%)",xlim=(0,99))
        ax.legend(loc="lower right")
        ax.axvspan(0,9,color="#dddddd",alpha=.25,zorder=0)
        ax.text(-.14,1.06,chr(97+j),transform=ax.transAxes,fontweight="bold",fontsize=11)
        ax=axs[1,j]
        for f in FOLDS:
            rs=sorted([r for r in corr if r["role"]==role and r["model"]=="B2" and r["fold"]==f],key=lambda r:r["query_index"])
            ax.plot([r["future_offset"] for r in rs],[r["domain_macro_correction_soh_pp"] for r in rs],label=f,color=FOLD_COLOR[f],lw=1.3)
        ax.set_xscale("symlog",linthresh=50)
        ax.set(xlabel="Future offset (symlog)",ylabel="B2 correction (SOH pp)",xlim=(0,4899))
        ax.set_xticks([0,50,500,4000],labels=["0","50","500","4000"])
        ax.text(-.14,1.06,chr(99+j),transform=ax.transAxes,fontweight="bold",fontsize=11)
        ax.axhline(0,color="#bbbbbb",lw=.7)
        if j==0:ax.legend(ncol=2,loc="lower left")
    save(fig,"M3_origin_diagnostic")
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,128/25.4),layout="constrained")
    for i,comp in enumerate(("B2_vs_B1","B2_vs_B0")):
        for j,role in enumerate(ROLES):
            ax=axs[i,j];rs=[r for r in gains if r["role"]==role and r["comparison"]==comp and r["short_gain_pp"] is not None and r["long_gain_pp"] is not None]
            ax.scatter([r["short_gain_pp"] for r in rs],[r["long_gain_pp"] for r in rs],s=13,alpha=.6,
                c=["#C88B65" if r["short_gain_pp"]*r["long_gain_pp"]<0 else "#6487A5" for r in rs],linewidth=0)
            ax.axvline(0,color="#999999",lw=.7);ax.axhline(0,color="#999999",lw=.7)
            ax.set_xscale("symlog",linthresh=.05);ax.set_yscale("symlog",linthresh=.05)
            for axis in (ax.xaxis,ax.yaxis):
                axis.set_major_locator(FixedLocator([-10,-1,-.1,0,.1,1,10]))
                axis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
                axis.set_minor_locator(NullLocator())
            c=next(r for r in conflicts if r["role"]==role and r["comparison"]==comp)
            ax.set(title=f"{comp.replace('_',' ')} | n={len(rs)}, conflict={c['opposite_sign_fraction']:.1%}",
                xlabel="Short gain (MAPE pp, symlog)",ylabel="Long gain (MAPE pp, symlog)")
            if i==0:
                ax.text(.5,1.19,"Train held-in (not OOF)" if j==0 else "Validation replay",ha="center",transform=ax.transAxes,fontsize=9)
            ax.text(-.14,1.04,chr(97+i*2+j),transform=ax.transAxes,fontweight="bold",fontsize=11)
    save(fig,"M3_battery_conflicts")
    fig,axs=plt.subplots(1,2,figsize=(183/25.4,96/25.4),layout="constrained")
    rng=np.random.default_rng(20261009)
    groups=("fast_decreasing","intermediate","slow_or_increasing")
    for j,role in enumerate(ROLES):
        ax=axs[j];lists=[];labels=[]
        for k,g in enumerate(groups):
            rs=[r for r in gains if r["role"]==role and r["comparison"]=="B2_vs_B1" and r["trend_group"]==g]
            vals=np.asarray([r["total_gain_pp"] for r in rs]);lists.append(vals)
            ax.scatter(k+1+rng.uniform(-.16,.16,len(vals)),vals,s=8,alpha=.35,color=COLORS["B2"],linewidth=0,zorder=2)
            labels.append(["Fast decrease","Intermediate","Slow / increase"][k]+f"\n(n={len(vals)})")
        box=ax.boxplot(lists,positions=[1,2,3],widths=.48,showfliers=False,patch_artist=True,
            medianprops={"color":"#444444","linewidth":1.2},boxprops={"facecolor":"none","edgecolor":"#444444"},
            whiskerprops={"color":"#444444"},capprops={"color":"#444444"})
        ax.axhline(0,color="#999999",lw=.7)
        ax.set_yscale("symlog",linthresh=.1)
        ax.set(title="Train held-in (not OOF)" if j==0 else "Validation replay",ylabel="B2 vs B1 total gain (MAPE pp, symlog)")
        ax.set_xticks([1,2,3],labels=labels,fontsize=7)
        ax.text(-.14,1.06,chr(97+j),transform=ax.transAxes,fontweight="bold",fontsize=11)
    save(fig,"M3_trend_gains")
    names=("M3_origin_diagnostic","M3_battery_conflicts","M3_trend_gains")
    dump(ROOT/"audit/M3_FIGURE_EXPORTS.json",{"status":"EXPORTED_PENDING_VISUAL_QA","backend":"Python/matplotlib",
        "source_sha256":sha(Path(__file__)),"artifacts":{str((FIG/f"{n}.{e}").relative_to(ROOT)).replace("\\","/"):sha(FIG/f"{n}.{e}") for n in names for e in ("svg","pdf","png","tiff")}})
    print("M3_FIGURES_EXPORTED",flush=True)


if __name__=="__main__":main()
