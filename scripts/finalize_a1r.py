"""Aggregate A1R P1R, make the pre-specified gate, and write audit figures."""
from __future__ import annotations

import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

from a1_common import FOLDS, CONFIRM_FOLDS, K, HMAX, load_records, strict_json

MODELS = ["M0_DIRECT_STATE_ABS_R", "M1_STATE_DYN_PRED_R", "M2_STATE_DYN_ASSIM_R"]

def finite_frame(df: pd.DataFrame) -> bool:
    cols = ["mape_percent", "qhat_K_abs_error", "chihat_K_abs_error"]
    x = df[cols].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        return False
    qcols = [c for c in ("q_future_min", "q_future_max") if c in df and df[c].notna().any()]
    return bool(not qcols or np.max(np.abs(df[qcols].to_numpy(dtype=float))) <= 20.0)

def zero_rate_baseline(root: Path, source: Path, fold: str, scale: float) -> float:
    recs = [r for r in load_records(source, fold) if r.split == "val"]
    vals = []
    for r in recs:
        dq = np.diff(r.q)
        vals.append(float(np.sqrt(np.mean((dq / scale) ** 2))))
    return float(np.mean(vals))

def make_figures(root: Path, all_metrics: pd.DataFrame, fold_df: pd.DataFrame, source: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = root / "results/a1r_p1/figures"; figdir.mkdir(parents=True, exist_ok=True)
    made=[]
    # 1 fold MAPE
    p=figdir/"P1R_01_fold_mape.png"; ax=fold_df.set_index("fold")[["M0","M1","M2"]].plot.bar(figsize=(8,4)); ax.set_ylabel("validation future MAPE (%)"); ax.set_title("A1R P1R fold MAPE"); ax.figure.tight_layout(); ax.figure.savefig(p,dpi=160); plt.close(ax.figure); made.append(str(p.relative_to(root)))
    # 2 historical comparison
    p=figdir/"P1R_02_legacy_vs_a1r.png"; x=["legacy A1 direct","legacy A1 dyn","A1R M0","A1R M1","A1R M2"]; y=[3.075094,3.925883,fold_df.M0.mean(),fold_df.M1.mean(),fold_df.M2.mean()]; fig,ax=plt.subplots(figsize=(8,4)); ax.bar(x,y); ax.set_ylabel("macro validation MAPE (%)"); ax.tick_params(axis="x",rotation=25); ax.set_title("Legacy A1 vs repaired A1R"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 3 assimilation current-state error
    p=figdir/"P1R_03_state_at_k.png"; d=all_metrics[(all_metrics.model=="M2_STATE_DYN_ASSIM_R")&(all_metrics.evaluation_split=="val")]; fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(d.q_observed_K,d.qhat_K_abs_error,s=12); ax.set_xlabel("observed q_K"); ax.set_ylabel("|qhat_K-q_K|"); ax.set_title("M2 q_K diagnostic"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 4 continuity
    p=figdir/"P1R_04_continuity.png"; fig,ax=plt.subplots(figsize=(6,4)); ax.hist(d.first_future_continuity_error_q_model.dropna(),bins=20); ax.set_xlabel("|q(K)-q(0)|"); ax.set_title("M2 first-future continuity"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 5/6 prefix rate scatter
    for num, model_col, obs_col, title, fn in [(5,"qdot_mean","q_observed_K","qdot diagnostic","P1R_05_qdot_vs_dq.png"),(6,"chidot_mean","chi_observed_K","chidot diagnostic","P1R_06_chidot_vs_dchi.png")]:
        p=figdir/fn; fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(d[obs_col],d[model_col],s=12); ax.set_xlabel("observed prefix proxy"); ax.set_ylabel(model_col); ax.set_title(title); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 7 d/r distribution
    p=figdir/"P1R_07_d_r_distribution.png"; fig,ax=plt.subplots(figsize=(6,4)); ax.hist(d.d_mean.dropna(),bins=20,alpha=.6,label="d"); ax.hist(d.r_mean.dropna(),bins=20,alpha=.6,label="r"); ax.legend(); ax.set_title("M2 degradation/recovery rates"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 8 recovery vs positive observed prefix transitions
    p=figdir/"P1R_08_recovery_diagnostic.png"; fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(d.fraction_r_gt_d,d.qdot_mean,s=12); ax.set_xlabel("fraction(r>d)"); ax.set_ylabel("mean qdot"); ax.set_title("Recovery branch diagnostic"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 9 horizons
    p=figdir/"P1R_09_horizon_mape.png"; hs=["mape_tau50_percent","mape_tau100_percent","mape_tau200_percent"]; fig,ax=plt.subplots(figsize=(6,4)); ax.bar([50,100,200],[d[h].mean() for h in hs]); ax.set_xlabel("future horizon (cycles)"); ax.set_ylabel("MAPE (%)"); ax.set_title("M2 horizon-wise MAPE"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    # 10 representative trajectory
    p=figdir/"P1R_10_representative_trajectory.png"; fig,ax=plt.subplots(figsize=(8,4));
    try:
        rec=[r for r in load_records(source,"HUST") if r.split=="val"][0]; pred=np.load(root/"results/a1r_p1/M2_STATE_DYN_ASSIM_R/HUST/seed2024/predictions.npz")["val_pred"][0]; idx=rec.trajectory_mask[K:HMAX]; xx=np.arange(K,HMAX)[idx]; ax.plot(xx,0.8+.2*rec.trajectory[K:HMAX][idx],label="observed"); ax.plot(np.arange(K,HMAX),0.8+.2*pred,label="M2"); ax.legend()
    except Exception as exc: ax.text(.05,.5,f"unavailable: {exc}")
    ax.set_xlabel("absolute cycle index"); ax.set_ylabel("physical SOH"); ax.set_title("Representative HUST validation trajectory"); fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); made.append(str(p.relative_to(root)))
    return made

def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--repo-root",type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument("--source-root",type=Path,default=Path("..")/"battery-tsfm-bdtf-paper"); args=ap.parse_args(); root=args.repo_root.resolve(); source=(root/args.source_root).resolve() if not args.source_root.is_absolute() else args.source_root.resolve()
    rows=[]; summaries={}
    for model in MODELS:
        for fold in FOLDS:
            d=root/"results/a1r_p1"/model/fold/"seed2024"; s=d/"summary.json"; m=d/"per_battery_metrics.csv"
            if not s.exists() or not m.exists(): raise SystemExit(f"missing completion artifact: {model}/{fold}")
            summaries[f"{model}/{fold}"]=json.loads(s.read_text(encoding="utf-8")); df=pd.read_csv(m); df["model"]=model; rows.append(df)
    allm=pd.concat(rows,ignore_index=True); allm.to_csv(root/"results/a1r_p1/all_per_battery_metrics.csv",index=False)
    fold_rows=[]
    for fold in FOLDS:
        x={"fold":fold}
        for model in MODELS: x[model.split("_")[0]]=float(allm[(allm.model==model)&(allm.fold==fold)&(allm.evaluation_split=="val")].mape_percent.mean())
        x["gain_M2_vs_M0"]=x["M0"]-x["M2"]; x["gain_M1_vs_M0"]=x["M0"]-x["M1"]; x["gain_M2_vs_M1"]=x["M1"]-x["M2"]; fold_rows.append(x)
    fold_df=pd.DataFrame(fold_rows); fold_df.to_csv(root/"results/a1r_p1/fold_summary.csv",index=False)
    gain=fold_df.gain_M2_vs_M0.to_numpy(); primary={"macro_gain_pp":float(gain.mean()),"positive_folds":int((gain>0).sum()),"max_fold_regression_pp":float(max(0.0,-gain.min())),"pass":bool(gain.mean()>=.08 and (gain>0).sum()>=3 and max(0.0,-gain.min())<=.15)}
    valm=allm[(allm.model=="M2_STATE_DYN_ASSIM_R")&(allm.evaluation_split=="val")]; d1_by=valm.groupby("fold").qdot_spearman.mean(); d1_macro=float(d1_by.mean())
    d2rows=[]
    for fold in FOLDS:
        m=valm[valm.fold==fold]; scale=float(summaries[f"M2_STATE_DYN_ASSIM_R/{fold}"]["rate_scales"]["q_rate_scale"]); base=zero_rate_baseline(root,source,fold,scale); obs=float(m.qdot_normalized_rmse.mean()); d2rows.append({"fold":fold,"zero_rate_rmse":base,"m2_rmse":obs,"reduction_percent":100*(base-obs)/max(base,1e-12)})
    d2=pd.DataFrame(d2rows); d2_macro=float(d2.reduction_percent.mean()); mechanism={"D1_macro_qdot_spearman":d1_macro,"D1_pass":bool(d1_macro>=.20),"D2_macro_reduction_percent":d2_macro,"D2_nonnegative_folds":int((d2.reduction_percent>=0).sum()),"D2_pass":bool(d2_macro>=5 and (d2.reduction_percent>=0).sum()>=3),"pass":bool(d1_macro>=.20 or (d2_macro>=5 and (d2.reduction_percent>=0).sum()>=3))}
    numerical={"pass":bool(all(finite_frame(g) for _,g in allm.groupby("model"))),"nan_or_inf_or_abs_q_gt20":bool(not all(finite_frame(g) for _,g in allm.groupby("model")))}
    gate={"protocol":"A1R_P1R","primary_gate":primary,"mechanism_gate":mechanism,"numerical_gate":numerical,"status":"A1R_MECHANISM_SUPPORTED" if primary["pass"] and mechanism["pass"] and numerical["pass"] else "A1R_MECHANISM_UNSUPPORTED","A2_ALLOWED":"NO","old_A1_preserved":True,"outer_test":"sealed_not_evaluated"}
    strict_json(root/"results/a1r_p1/P1R_GATE.json",gate)
    strict_json(root/"configs/A1R_ARCHITECTURE_LOCK.json",{"protocol":"A1R","status":gate["status"],"primary_gate":primary,"mechanism_gate":mechanism,"numerical_gate":numerical,"models":MODELS,"seed":2024,"outer_test":"sealed_not_evaluated"})
    figs=make_figures(root,allm,fold_df,source); strict_json(root/"results/a1r_p1/FIGURES_MANIFEST.json",{"figures":figs})
    root.joinpath("results/a1r_attribution").mkdir(parents=True,exist_ok=True); root.joinpath("results/a1r_confirmatory").mkdir(parents=True,exist_ok=True)
    if gate["status"] != "A1R_MECHANISM_SUPPORTED":
        strict_json(root/"results/a1r_attribution/SKIPPED.json",{"status":"SKIPPED","reason":"P1R primary or mechanism gate failed","p1r_gate":gate})
        strict_json(root/"results/a1r_confirmatory/SKIPPED.json",{"status":"SKIPPED","reason":"P1R gate failed; P3R prohibited","p1r_gate":gate})
    report=f"""# A1R P1R primary report\n\n- status: **{gate['status']}**\n- primary macro gain M2 vs M0: **{primary['macro_gain_pp']:.6f} pp**\n- positive folds: **{primary['positive_folds']}/4**\n- D1 q-rate Spearman macro: **{d1_macro:.6f}**\n- D2 normalized q-rate RMSE reduction macro: **{d2_macro:.6f}%**\n- outer test: **sealed / not evaluated**\n\nOld A1 remains a valid negative result for its legacy implementation. A1R is the pre-specified structural repair after the forensic audit. P2R/P3R are skipped unless both P1R gates pass.\n"""
    (root/"report/A1R_PRIMARY_REPORT.md").write_text(report,encoding="utf-8")
    (root/"report/A1R_ATTRIBUTION_REPORT.md").write_text("# A1R attribution\n\nP2R was skipped because the P1R gate did not authorize it.\n",encoding="utf-8") if gate["status"] != "A1R_MECHANISM_SUPPORTED" else None
    (root/"report/A1R_CONFIRMATORY_REPORT.md").write_text("# A1R confirmatory\n\nP3R was skipped because the P1R gate did not authorize it.\n",encoding="utf-8") if gate["status"] != "A1R_MECHANISM_SUPPORTED" else None
    (root/"report/A1R_FINAL_REPORT.md").write_text(report+f"\nFinal labels: **{gate['status']}**, **A2_ALLOWED = {gate['A2_ALLOWED']}**.\n",encoding="utf-8")
    print(json.dumps({"status":gate["status"],"primary":primary,"mechanism":mechanism},ensure_ascii=False))

if __name__=="__main__": main()
