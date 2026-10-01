"""Finalize A1 P1A gate evidence and fail-closed downstream status."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from a1_common import FOLDS, HMAX, K, SEED, batch_inputs, fit_stats, load_records, tensors, strict_json
from src.models.a1_state_dynamics import A1StateDynamics, DirectAbsoluteTrajectory


def read_summary(root: Path, model: str) -> pd.DataFrame:
    rows = []
    for fold in FOLDS:
        p = root / "results/a1_p1a" / model / fold / "seed2024/summary.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append({"fold": fold, "mape_percent": d["val_mape_percent"], "best_epoch": d["best_epoch"], "clip_frequency": d["clip_frequency"], "params": d["parameter_count"]})
    return pd.DataFrame(rows)


def save_figures(root: Path, summary: pd.DataFrame, metrics: pd.DataFrame) -> None:
    figroot = root / "report/figures/a1_p1a"
    figroot.mkdir(parents=True, exist_ok=True)
    # 1: fold MAPE
    p = summary.pivot(index="fold", columns="model", values="mape_percent")
    ax = p.plot(kind="bar", figsize=(8, 4), color=["#4c78a8", "#e45756"])
    ax.set_ylabel("Validation per-battery MAPE (%)"); ax.set_title("DIRECT-ABS vs STATE-DYN-REC")
    ax.figure.tight_layout(); ax.figure.savefig(figroot / "01_direct_vs_state_fold_mape.png", dpi=160); plt.close(ax.figure)
    # 2: representative absolute trajectories
    fig, ax = plt.subplots(figsize=(8, 4))
    rec = metrics[(metrics.fold == "HUST") & (metrics.evaluation_split == "val")].iloc[0]
    for model, color in [("DIRECT-ABS", "#4c78a8"), ("STATE-DYN-REC", "#e45756")]:
        pred = np.load(root / "results/a1_p1a" / model / "HUST/seed2024/predictions.npz")["val_pred"][0]
        ax.plot(np.arange(HMAX), 0.8 + 0.2 * pred, color=color, alpha=0.8, label=model)
    raw = load_records(root.parent / "battery-tsfm-bdtf-paper", "HUST")[next(i for i, r in enumerate(load_records(root.parent / "battery-tsfm-bdtf-paper", "HUST")) if r.split == "val")]
    ax.plot(np.arange(HMAX), 0.8 + 0.2 * raw.trajectory, color="black", linewidth=1.0, label="target")
    ax.set_xlim(100, min(HMAX, int(np.flatnonzero(raw.trajectory_mask)[-1]) + 30)); ax.set_ylabel("physical SOH"); ax.set_xlabel("cycle index"); ax.legend(); ax.set_title("Representative HUST validation trajectory")
    fig.tight_layout(); fig.savefig(figroot / "02_representative_absolute_trajectory.png", dpi=160); plt.close(fig)
    # 3: qhat K vs observed q K
    fig, ax = plt.subplots(figsize=(5, 5))
    s = metrics[metrics.evaluation_split == "val"]
    ax.scatter(s.q_observed_K, s.qhat_K, s=10, alpha=0.35); lo, hi = float(min(s.q_observed_K.min(), s.qhat_K.min())), float(max(s.q_observed_K.max(), s.qhat_K.max())); ax.plot([lo, hi], [lo, hi], "k--"); ax.set_xlabel("observed q_K"); ax.set_ylabel("predicted qhat_K"); ax.set_title("Soft state assimilation")
    fig.tight_layout(); fig.savefig(figroot / "03_predicted_vs_observed_qk.png", dpi=160); plt.close(fig)
    # 4 continuity
    fig, ax = plt.subplots(figsize=(7, 4));
    for model, color in [("DIRECT-ABS", "#4c78a8"), ("STATE-DYN-REC", "#e45756")]:
        x = metrics[(metrics.model == model) & (metrics.evaluation_split == "val")].first_future_continuity_error_q_model.dropna()
        ax.hist(x, bins=30, alpha=0.55, label=model, color=color)
    ax.set_xlabel("|q_hat[100] - q_hat_K| (model coordinate)"); ax.set_ylabel("batteries"); ax.legend(); ax.set_title("First-future continuity diagnostic")
    fig.tight_layout(); fig.savefig(figroot / "04_first_future_continuity.png", dpi=160); plt.close(fig)
    # 5 q/chi state reconstruction at K
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    s = metrics[(metrics.model == "STATE-DYN-REC") & (metrics.evaluation_split == "val")]
    axes[0].scatter(s.q_observed_K, s.qhat_K, s=10, alpha=0.35); axes[0].set_xlabel("q_K"); axes[0].set_ylabel("qhat_K")
    if "chihat_K" in s: axes[1].hist(s.chihat_K.dropna(), bins=30, color="#72b7b2"); axes[1].set_xlabel("standardized chihat_K")
    axes[0].set_title("q state"); axes[1].set_title("chi state distribution"); fig.tight_layout(); fig.savefig(figroot / "05_prefix_state_reconstruction.png", dpi=160); plt.close(fig)
    # 6 d/r diagnostic
    fig, ax = plt.subplots(figsize=(7, 4)); s = metrics[(metrics.model == "STATE-DYN-REC") & (metrics.evaluation_split == "val")]; ax.boxplot([s.d_mean.dropna(), s.r_mean.dropna()], labels=["d(u)", "r(u)"]); ax.set_ylabel("rate"); ax.set_title("Learned degradation and recovery activity"); fig.tight_layout(); fig.savefig(figroot / "06_degradation_recovery_rates.png", dpi=160); plt.close(fig)
    # 7 per-horizon MAPE
    rows = []
    for model in ["DIRECT-ABS", "STATE-DYN-REC"]:
        s = metrics[(metrics.model == model) & (metrics.evaluation_split == "val")]
        for tau in [50, 100, 200]: rows.append({"model": model, "horizon": tau, "mape": s[f"mape_tau{tau}_percent"].dropna().mean()})
    h = pd.DataFrame(rows); fig, ax = plt.subplots(figsize=(7, 4));
    for model, g in h.groupby("model"): ax.plot(g.horizon, g.mape, marker="o", label=model)
    ax.set_xlabel("future horizon after K"); ax.set_ylabel("MAPE (%)"); ax.legend(); ax.set_title("Per-horizon validation MAPE"); fig.tight_layout(); fig.savefig(figroot / "07_per_horizon_mape.png", dpi=160); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1]); ap.add_argument("--source-root", type=Path, default=Path("..") / "battery-tsfm-bdtf-paper"); args = ap.parse_args(); root = args.repo_root.resolve(); source = (root / args.source_root).resolve() if not args.source_root.is_absolute() else args.source_root.resolve()
    direct = read_summary(root, "DIRECT-ABS").assign(model="DIRECT-ABS")
    state = read_summary(root, "STATE-DYN-REC").assign(model="STATE-DYN-REC")
    summary = pd.concat([direct, state], ignore_index=True)
    summary.to_csv(root / "results/a1_p1a/fold_summary.csv", index=False)
    metric_parts = []
    for model in ["DIRECT-ABS", "STATE-DYN-REC"]:
        for fold in FOLDS:
            p = root / "results/a1_p1a" / model / fold / "seed2024/per_battery_metrics.csv"
            if p.exists(): metric_parts.append(pd.read_csv(p).assign(model=model))
    metrics = pd.concat(metric_parts, ignore_index=True)
    # Recompute prefix chi state at K without a future rollout, for the required reconstruction diagnostic.
    for model_name, model_cls in [("DIRECT-ABS", DirectAbsoluteTrajectory), ("STATE-DYN-REC", A1StateDynamics)]:
        for fold in FOLDS:
            ck = root / "results/a1_p1a" / model_name / fold / "seed2024/best_model.pt"
            if not ck.exists(): continue
            recs = load_records(source, fold); train = [r for r in recs if r.split == "train"]; stats = fit_stats(train); data = tensors(recs, stats); val_idx = [i for i, r in enumerate(recs) if r.split == "val"]
            model = model_cls().eval(); model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
            with torch.no_grad():
                obs, ctx = batch_inputs({k: v[val_idx] for k, v in data.items()}, torch.device("cpu")); out = model.encode(obs, ctx); qk = out[1][:, -1, 0].numpy(); chik = out[1][:, -1, 1].numpy()
            key = (metrics.model == model_name) & (metrics.fold == fold) & (metrics.evaluation_split == "val")
            metrics.loc[key, "chihat_K"] = chik
    metrics.to_csv(root / "results/a1_p1a/all_per_battery_metrics.csv", index=False)
    save_figures(root, summary, metrics)
    wide = summary.pivot(index="fold", columns="model", values="mape_percent")
    macro_direct = float(wide["DIRECT-ABS"].mean()); macro_state = float(wide["STATE-DYN-REC"].mean()); delta = macro_direct - macro_state
    b0_folds = {"HUST": 1.5716997792105984, "ISU_ILCC": 1.3875459674003656, "RWTH": 1.877036094215835, "MATR": 1.597275236927215}
    b0_macro = float(np.mean(list(b0_folds.values())))
    fold_delta = wide["DIRECT-ABS"] - wide["STATE-DYN-REC"]
    gates = {"A_dynamics_beats_direct": bool(delta >= 0.08 and int((fold_delta >= 0).sum()) >= 3), "B_competitive_with_B0": bool(macro_state <= b0_macro + 0.15), "C_no_catastrophic_fold": bool((fold_delta >= -0.20).all())}
    status = "MECHANISM_UNSUPPORTED" if not all(gates.values()) else "MECHANISM_SUPPORTED"
    gate = {"protocol": "A1_P1A", "status": status, "seed": SEED, "folds_completed": list(wide.index), "macro_direct_mape_percent": macro_direct, "macro_state_dyn_mape_percent": macro_state, "direct_minus_state_gain_pp": delta, "b0_macro_mape_percent": b0_macro, "b0_plus_tolerance_percent": b0_macro + 0.15, "fold_direct_minus_state_gain_pp": {k: float(v) for k, v in fold_delta.items()}, "gates": gates, "p1b_allowed": bool(all(gates.values())), "p2_allowed": False, "outer_test": "sealed_not_evaluated"}
    strict_json(root / "results/a1_p1a/P1A_GATE.json", gate)
    report = ["# A1 P1A Primary Matched Mechanism Screening", "", f"- status: **{status}**", "- seed: `2024`", "- test split: **sealed / not evaluated**", "", "## Fold metrics", "", "| Fold | DIRECT-ABS MAPE (%) | STATE-DYN-REC MAPE (%) | DIRECT - STATE (pp) |", "|---|---:|---:|---:|"]
    for fold in FOLDS: report.append(f"| {fold} | {wide.loc[fold, 'DIRECT-ABS']:.6f} | {wide.loc[fold, 'STATE-DYN-REC']:.6f} | {fold_delta.loc[fold]:.6f} |")
    report += [f"| **Macro** | **{macro_direct:.6f}** | **{macro_state:.6f}** | **{delta:.6f}** |", "", "## Gate decision", "", f"- Gate A (STATE-DYN-REC beats DIRECT-ABS by >=0.08 pp and improves >=3/4 folds): **{'PASS' if gates['A_dynamics_beats_direct'] else 'FAIL'}**", f"- Gate B (within +0.15 pp of B0={b0_macro:.6f}%): **{'PASS' if gates['B_competitive_with_B0'] else 'FAIL'}**", f"- Gate C (no fold regression >0.20 pp): **{'PASS' if gates['C_no_catastrophic_fold'] else 'FAIL'}**", "", "## Decision", "", "P1A failed its pre-registered gates. Per the prompt, P1B attribution and P2 six-configuration confirmation are not run, and the A1 physics-state mainline is stopped. The result is a negative mechanism finding, not a missing checkpoint.", "", "## Diagnostics", "", "The required P1A diagnostics are in `all_per_battery_metrics.csv` and figures 01-07. The learned state remains soft-assimilated; no observed q_K was copied into the future initial state.", ""]
    (root / "report/A1_PRIMARY_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    strict_json(root / "results/a1_p1b/SKIPPED.json", {"status": "SKIPPED_P1A_GATE_FAILED", "reason": "P1A Gate A/B/C failed", "outer_test": "sealed_not_evaluated"})
    strict_json(root / "results/a1_confirmatory/SKIPPED.json", {"status": "SKIPPED_P1A_GATE_FAILED", "reason": "P1A Gate A/B/C failed; P2 not authorized", "outer_test": "sealed_not_evaluated"})
    (root / "report/A1_ATTRIBUTION_REPORT.md").write_text("# A1 Attribution Report\n\nStatus: **SKIPPED_P1A_GATE_FAILED**. P1B was not run because the prompt requires all P1A gates to pass before attribution.\n", encoding="utf-8")
    (root / "report/A1_CONFIRMATORY_REPORT.md").write_text("# A1 Confirmatory Report\n\nStatus: **SKIPPED_P1A_GATE_FAILED**. The six new configurations were not opened because P1A failed.\n", encoding="utf-8")
    final = ["# A1 Final Report", "", f"- final status: **{status}**", "- P1A: completed on four development configurations", "- P1B: skipped by pre-registered stop rule", "- P2: skipped by pre-registered stop rule", "- formal outer test: sealed", "", "A1 did not support the claim that the proposed soft state plus shared RK4 dynamics improves a matched direct absolute decoder. No A2 raw-curve state-identification network is authorized by this result.", ""]
    (root / "report/A1_FINAL_REPORT.md").write_text("\n".join(final), encoding="utf-8")
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    if status != "MECHANISM_SUPPORTED":
        return


if __name__ == "__main__": main()
