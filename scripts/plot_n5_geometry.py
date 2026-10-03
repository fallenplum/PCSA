from __future__ import annotations
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/n5_plots"; OUT.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def main():
    rows=read(ROOT/"results/n5_geometry/anchor_coverage.csv")
    fig,ax=plt.subplots(figsize=(7,4))
    for fold in ("HUST","ISU_ILCC","RWTH","MATR"):
        z=[r for r in rows if r["fold"]==fold and r["stage"]=="source_train"]
        ax.plot([int(r["query_index"]) for r in z],[float(r["valid_fraction"]) for r in z],label=fold,lw=1)
    ax.set_xlabel("Direct query anchor index"); ax.set_ylabel("Valid target fraction"); ax.set_ylim(0,1.02); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/"00_target_anchor_coverage.png",dpi=220,bbox_inches="tight"); fig.savefig(OUT/"00_target_anchor_coverage.svg",bbox_inches="tight"); plt.close(fig)
    (OUT/"N5_PLOTS_SKIPPED_PROTOCOL_BOUNDARY.md").write_text("# N5 Plot Boundary\n\nOnly target-anchor coverage is plotted. PCA, prototype, coefficient, and predictive geometry plots are not generated because the locked 128-anchor complete-target set is empty in every fold and the prompt forbids imputation or changing the anchor grid.\\n",encoding="utf-8")
    print(json.dumps({"status":"PARTIAL_PROTOCOL_BOUNDARY","coverage_plot":"00_target_anchor_coverage"},ensure_ascii=False))
if __name__=="__main__": main()
