"""Diagnostic figures with explicit illustrative-case selection provenance."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_plots(rows, summaries, contrasts):
    from run_f0_strong_baseline_failure_audit import OUT, CFG, real_soh, write_csv, mean, t1
    plotdir = OUT / "figures"
    plotdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False, "savefig.dpi": 180})
    candidates = ["future_knee", "RAW_SOH_ambiguity", "SOH_only_ambiguity"]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for ax, c in zip(axs, candidates):
        for j, fold in enumerate(CFG["folds"]):
            values = [r["excess_same_domain_macro_mape_pp"] for r in contrasts if r["baseline"] == "A1_clean_3seed" and r["candidate"] == c and r["fold"] == fold]
            ax.scatter(np.full(len(values), j) + np.linspace(-0.12, 0.12, len(values)), values, color="#1F77B4", s=28)
            if np.isfinite(values).any():
                ax.plot([j - 0.23, j + 0.23], [mean(values)] * 2, color="black", lw=2)
            else:
                ax.text(j, 0.12, "N/A", ha="center", va="bottom", color="gray", fontsize=8)
        ax.axhline(0, color="gray", lw=0.8)
        ax.axhline(0.5, color="#C44E52", ls="--", lw=1)
        ax.set_xticks(range(4), ["HUST", "ISU", "RWTH", "MATR"], rotation=25)
        ax.set_title(c.replace("_", " "))
        ax.set_xlabel("Source-validation fold; dots = seeds")
    axs[0].set_ylabel("Within-dataset exposed-control MAPE (pp)")
    fig.suptitle("F0: same-domain failure contrasts (dashed = locked magnitude gate)")
    fig.tight_layout()
    fig.savefig(plotdir / "failure_contrasts.png")
    fig.savefig(plotdir / "failure_contrasts.svg")
    plt.close(fig)
    case_manifest, case_curves = [], []
    # Illustrations only: one high-error exposed battery per domain, selected
    # by average existing error. All quantitative tests use the full cohort.
    primary = [r for r in rows if r["baseline"] == "A1_clean_3seed"]
    for mode in ("future_knee", "RAW_plus_SOH_high"):
        grouped = {}
        for r in primary:
            if r.get(mode, False):
                grouped.setdefault((r["dataset"], r["battery_id"]), []).append(r)
        ranked = sorted(grouped.values(), key=lambda group: -mean(r["mape_percent"] for r in group))
        selected, used_domains = [], set()
        for group in ranked:
            if group[0]["dataset"] not in used_domains:
                selected.append(group)
                used_domains.add(group[0]["dataset"])
            if len(selected) >= 3:
                break
        if not selected:
            continue
        fig, axes = plt.subplots(1, len(selected), figsize=(4.7 * len(selected), 3.8), squeeze=False)
        for ax, group in zip(axes[0], selected):
            first = sorted(group, key=lambda r: (r["fold"], r["seed"]))[0]
            fold, battery = first["fold"], first["battery_id"]
            data, train, val, _ = t1.load_fold(fold)
            idx = next(int(i) for i in val if str(data["file_name"][i]) == battery)
            target = real_soh(data["soh_trajectory"][idx])
            mask = data["trajectory_mask"][idx].astype(bool)
            target[:100] = real_soh(data["soh_input"][idx])
            mask[:100] = data["cycle_attn_mask"][idx].astype(bool)
            times = np.flatnonzero(mask)
            ax.plot(times + 1, target[times], color="black", lw=1.7, label="Observed SOH")
            for seed, color in zip(CFG["seeds"], ["#1F77B4", "#FF7F0E", "#2CA02C"]):
                predpath = OUT / "recovery/A1_true_anchor" / fold / f"seed{seed}" / "selected_predictions.npz"
                with np.load(predpath, allow_pickle=False) as z:
                    pi = list(z["battery_id"].astype(str)).index(battery)
                    prediction = real_soh(z["prediction_encoded"][pi])
                future = times[times >= 100]
                ax.plot(future + 1, prediction[future], color=color, lw=1, alpha=0.8, label=f"Prediction seed {seed}")
                step = max(1, len(future) // 500)
                for t in future[::step]:
                    case_curves.append({"diagnostic": mode, "fold": fold, "dataset": first["dataset"], "battery_id": battery, "seed": seed, "cycle": int(t + 1), "target_real_soh": float(target[t]), "prediction_real_soh": float(prediction[t])})
            case = {"diagnostic": mode, "fold": fold, "dataset": first["dataset"], "battery_id": battery, "case_selection": "largest seed/fold-averaged exposed-battery MAPE, at most one per domain; illustration only", "mean_mape_percent": mean(r["mape_percent"] for r in group)}
            if mode == "future_knee":
                ax.axvline(first["knee_cycle"], color="#C44E52", ls=":", label="Outcome hinge proxy")
                case["outcome_knee_cycle"] = first["knee_cycle"]
            else:
                donors = first["RAW_plus_SOH_neighbor_indices"]
                donor = int(donors[0])  # closest observable-history reference
                dt = real_soh(data["soh_trajectory"][donor])
                dm = data["trajectory_mask"][donor].astype(bool)
                dt[:100] = real_soh(data["soh_input"][donor])
                dm[:100] = data["cycle_attn_mask"][donor].astype(bool)
                di = np.flatnonzero(dm)
                ax.plot(di + 1, dt[di], color="#9467BD", lw=1.2, ls="--", label="Closest train reference")
                case.update(reference_battery_id=str(data["file_name"][donor]), reference_split="source-train", reference_selection="nearest RAW+SOH history; future/error not used", ambiguity_score_soh_pp=first["RAW_plus_SOH_ambiguity_pp"])
            case_manifest.append(case)
            ax.axvline(100, color="gray", lw=0.7)
            ax.set_title(f"{first['dataset']} | MAPE {case['mean_mape_percent']:.2f}%")
            ax.set_xlabel("Actual cycle (one-based)")
            ax.set_ylabel("Real SOH")
            ax.legend(fontsize=7, loc="best")
        fig.suptitle("Illustrative exposed cases; selected by error, not used to define regimes")
        fig.tight_layout()
        fig.savefig(plotdir / f"{mode}_examples.png")
        plt.close(fig)
    write_csv(OUT / "illustrative_case_manifest.csv", case_manifest)
    write_csv(OUT / "illustrative_case_curves.csv", case_curves)
    for svg in plotdir.glob("*.svg"):
        svg.write_text("\n".join(x.rstrip() for x in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
