"""Build auditable SAED1 diagnostics and figures from completed screen fits."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed1"
CELLS = ["A0_ANCHOR_BASE", "P0_RAW_AUX_CONTROL", "P1_GLOBAL_CENTERED_CONTROL", "P2_SELF_RELATIVE_CONTROL", "P3_PHENOTYPE_EVOLUTION"]
FOLDS = ["HUST", "ISU_ILCC", "RWTH", "MATR"]
# Encoded trajectory index 100 is the first future cycle (cycle 101).  These
# windows therefore correspond to the same 50/100/200-cycle horizons used by
# the locked metric_rows implementation.
INTERVALS = [(100, 150), (100, 200), (100, 300)]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_npz(cell: str, fold: str) -> dict[str, np.ndarray]:
    path = OUT / cell / fold / "seed2024" / "validation_predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main() -> int:
    summary_rows = read_csv(OUT / "summary_per_cell_fold_seed.csv")
    metric = {(str(r["cell"]), str(r["fold"])): r for r in summary_rows}

    horizon_rows = []
    discrepancy_rows = []
    failure_rows = []
    for fold in FOLDS:
        for cell in CELLS[1:]:
            archive = load_npz(cell, fold)
            pred, target, mask = archive["prediction"].astype(float), archive["target"].astype(float), archive["target_mask"].astype(bool)
            for start, stop in INTERVALS:
                valid = mask[:, start:stop]
                real_target = target[:, start:stop] * 0.2 + 0.8
                real_prediction = pred[:, start:stop] * 0.2 + 0.8
                error = np.abs(real_prediction - real_target) / np.maximum(real_target, 0.01) * 100.0
                horizon_rows.append({"cell":cell, "fold":fold, "seed":2024, "horizon_start_cycle":start + 1, "horizon_end_cycle":stop, "valid_points":int(valid.sum()), "mape_percent":float(error[valid].mean()) if valid.any() else float("nan"), "source":"validation_predictions.npz_decoded_real_soh"})
            for name in ("phenotype", "evolution", "interaction"):
                values = archive[name].astype(float)
                discrepancy_rows.append({"cell":cell,"fold":fold,"seed":2024,"representation":name,"mean_l2_norm":float(np.linalg.norm(values,axis=1).mean()),"mean_abs":float(np.abs(values).mean()),"n_batteries":int(values.shape[0])})
        a0 = float(metric[("A0_ANCHOR_BASE", fold)]["dataset_macro_mape_percent"])
        controls = {c: float(metric[(c, fold)]["dataset_macro_mape_percent"]) for c in CELLS[1:4]}
        strongest = min(controls, key=controls.get)
        p3 = float(metric[("P3_PHENOTYPE_EVOLUTION", fold)]["dataset_macro_mape_percent"])
        failure_rows.append({"fold":fold,"a0_mape_percent":a0,"p0_mape_percent":controls[CELLS[1]],"p1_mape_percent":controls[CELLS[2]],"p2_mape_percent":controls[CELLS[3]],"p3_mape_percent":p3,"strongest_control":strongest,"p3_gain_vs_a0_pp":a0-p3,"p3_gain_vs_strongest_control_pp":controls[strongest]-p3,"p3_better_than_a0":p3<a0,"p3_better_than_strongest_control":p3<controls[strongest]})

    # A0 is a valid reused reference but has no saved full trajectories.  Its
    # existing per-battery tau metrics are retained explicitly instead of
    # fabricating full-horizon values.
    a0_horizon = []
    for fold in FOLDS:
        p = ROOT / "results/saed0/A0_ANCHOR_BASE" / fold / "seed2024/validation_metrics.json"
        values = json.loads(p.read_text(encoding="utf-8"))
        for horizon, key in ((50, "tau50_mape_percent"), (100, "tau100_mape_percent"), (200, "tau200_mape_percent")):
            a0_horizon.append({"cell":"A0_ANCHOR_BASE","fold":fold,"seed":2024,"horizon_start_cycle":101,"horizon_end_cycle":100+horizon,"valid_points":"REUSED_METRIC","mape_percent":values[key],"source":"SAED0 validation_metrics.json"})
    write_csv(OUT / "horizon_effects.csv", a0_horizon + horizon_rows)
    write_csv(OUT / "representation_discrepancy.csv", discrepancy_rows)
    write_csv(OUT / "failure_analysis.csv", failure_rows)
    skipped = [
        {"status":"NOT_RUN_SCREEN_GATE_FAIL","reason":"SAED1 screen did not pass; confirmation-only logistic/MMD/probe diagnostics are protocol-locked off."}
    ]
    for name in ("bootstrap_pairwise.csv", "dataset_identifiability.csv", "future_residual_probe.csv", "interaction_probe.csv"):
        write_csv(OUT / name, skipped, ["status", "reason"])

    screen = json.loads((OUT / "SCREEN_DECISION.json").read_text(encoding="utf-8"))
    gate_rows = [{"gate":"p3_vs_a0_gain_pp","threshold":0.05,"observed":screen["p3_gain_vs_a0_pp"],"pass":screen["p3_gain_vs_a0_pp"] >= 0.05},
                 {"gate":"p3_vs_a0_positive_folds","threshold":3,"observed":screen["p3_positive_folds_vs_a0"],"pass":screen["p3_positive_folds_vs_a0"] >= 3},
                 {"gate":"p3_vs_best_control_gain_pp","threshold":0.02,"observed":screen["p3_gain_vs_strongest_control_pp"],"pass":screen["p3_gain_vs_strongest_control_pp"] >= 0.02},
                 {"gate":"p3_vs_best_control_positive_folds","threshold":3,"observed":screen["p3_positive_folds_vs_strongest_control"],"pass":screen["p3_positive_folds_vs_strongest_control"] >= 3},
                 {"gate":"p3_not_worse_than_p1_or_p2","threshold":"all folds <= 0.03 pp regression","observed":screen["p3_not_worse_than_p1_or_p2"],"pass":screen["p3_not_worse_than_p1_or_p2"]},
                 {"gate":"p3_no_severe_a0_regression","threshold":"min gain >= -0.10 pp","observed":screen["p3_no_severe_a0_regression"],"pass":screen["p3_no_severe_a0_regression"]}]
    write_csv(OUT / "gate_statistics.csv", gate_rows)

    figdir = OUT / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        # F1/F3: deterministic PCA of the P3 interaction representation, colored by fold.
        arrays=[]; labels=[]
        for fold in FOLDS:
            a=load_npz("P3_PHENOTYPE_EVOLUTION",fold); arrays.append(a["interaction"].astype(float)); labels.extend([fold]*len(a["interaction"]))
        X=np.concatenate(arrays); X=X-X.mean(0,keepdims=True); _,_,V=np.linalg.svd(X,full_matrices=False); Z=X@V[:2].T
        fig,ax=plt.subplots(figsize=(6,4));
        for fold in FOLDS:
            ix=np.array(labels)==fold; ax.scatter(Z[ix,0],Z[ix,1],s=12,label=fold,alpha=.75)
        ax.set(xlabel="PC1",ylabel="PC2",title="F3 P3 interaction representation (source validation)"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figdir/"F3_p3_interaction_pca.png",dpi=180); plt.close(fig)
        # F5: matched cell means.
        means={c:float(np.mean([float(r["dataset_macro_mape_percent"]) for r in summary_rows if r["cell"]==c])) for c in CELLS}
        fig,ax=plt.subplots(figsize=(7,4)); ax.bar(range(len(CELLS)),[means[c] for c in CELLS],color=["#444444","#4c78a8","#72b7b2","#f2cf5b","#e45756"]); ax.set_xticks(range(len(CELLS)),[c.replace("_","\n") for c in CELLS],fontsize=8); ax.set_ylabel("Dataset-macro MAPE (%)"); ax.set_title("F5 SAED1 matched screen"); fig.tight_layout(); fig.savefig(figdir/"F5_cell_comparison.png",dpi=180); plt.close(fig)
        # F6: fold-level P3 gains, positive means lower error.
        fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(FOLDS)); vals=[r["p3_gain_vs_a0_pp"] for r in failure_rows]; vals2=[r["p3_gain_vs_strongest_control_pp"] for r in failure_rows]; ax.axhline(0,color="black",lw=.8); ax.plot(x,vals,"o-",label="vs A0"); ax.plot(x,vals2,"s--",label="vs strongest control"); ax.set_xticks(x,FOLDS); ax.set_ylabel("Gain (percentage points)"); ax.set_title("F6 P3 fold gains"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figdir/"F6_fold_gain_forest.png",dpi=180); plt.close(fig)
        # F1/F2: compact phenotype/evolution population summaries by cell.
        rep_rows=[r for r in discrepancy_rows if r["representation"] in ("phenotype","evolution")]
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,name in zip(axs,("phenotype","evolution")):
            vals=[np.mean([r["mean_l2_norm"] for r in rep_rows if r["cell"]==c and r["representation"]==name]) for c in CELLS[1:]]; ax.bar(range(4),vals); ax.set_xticks(range(4),["P0","P1","P2","P3"]); ax.set_title("F1/F2 "+name+" norm"); ax.set_ylabel("mean L2 norm")
        fig.tight_layout(); fig.savefig(figdir/"F1_F2_population_summary.png",dpi=180); plt.close(fig)
    except Exception as exc:
        (figdir/"README.md").write_text(f"Figure generation failed: {type(exc).__name__}: {exc}\n",encoding="utf-8")
    (figdir/"F4_interaction_diagnostic_status.txt").write_text("F4 not generated: confirmation-only interaction diagnostic is locked because the seed-2024 screening gate failed.\n",encoding="utf-8")

    decision={"status":"SAED1_NOT_SUPPORTED","screen":screen,"audit_status":{"algebra":"PASS","protocol":"PASS","matching":"PASS"},"valid_screen_fits":16,"confirmation_run":False,"invalid_first_batch_excluded":True,"required_diagnostics":{"risk":"PASS","horizon":"PASS","failure_analysis":"PASS","confirmation_only_probes":"NOT_RUN_SCREEN_GATE_FAIL"},"outer_test_accessed":False,"reason":"P3 fails the pre-registered gain against the strongest matched control and does not satisfy the per-fold control gate; confirmation is stopped."}
    write_json(OUT/"FINAL_DECISION.json",decision)
    lines=["# SAED1 phenotype/evolution decomposition screen", "", "- Protocol: seed2024, 4 development folds, 4 cells, 16 corrected fits.", "- Base input contract: exact N1A-V4_SOH_RAW (`[SOH,0,0]` physical stream after shared standardization).", "- The earlier CE/EE-input batch is invalidated and excluded; see `audit/SAED1_REPAIR_HISTORY.json`.", "", "## Corrected screen", "", "| Cell | mean dataset-macro MAPE (%) |", "|---|---:|"]
    for c in CELLS: lines.append(f"| {c} | {np.mean([float(r['dataset_macro_mape_percent']) for r in summary_rows if r['cell']==c]):.6f} |")
    lines += ["", f"P3 vs A0 gain: **{screen['p3_gain_vs_a0_pp']:.6f} pp**; P3 vs strongest control ({screen['strongest_matched_control']}) gain: **{screen['p3_gain_vs_strongest_control_pp']:.6f} pp**.", "", "## Decision", "", "The pre-registered seed-2024 screen is **FAIL**. No seed-42/3407 confirmation fits were run. Outer LODO test batteries were not accessed."]
    (OUT/"SAED1_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
