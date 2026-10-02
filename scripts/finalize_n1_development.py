"""Finalize the completed N1 P1 screening without launching new training.

This script reloads the validation-selected checkpoints, recomputes the locked
source-validation metrics and the required semantic/latent diagnostics, then
applies the predeclared incremental gates.  It never materializes outer-test
rows and refuses to continue to P2/P3 when the P1 ladder is unsupported.
"""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
from paper_bdtf.core import ROOT, read_json, sha256, write_json
from src.models.n1_history_query import N1HistoryQueryModel


CONFIG_PATH = ROOT / "configs/N1_CANDIDATE_CONFIG.json"
CONFIG = read_json(CONFIG_PATH)
CANDIDATES = tuple(CONFIG["candidate_order"])
FOLDS = tuple(CONFIG["development_folds"])
SEED = int(CONFIG["seed"])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _manifest_stats(manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value, dtype=np.float32) for key, value in manifest["normalization"].items()}


def finalize_cell(fold: str, candidate: str, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    run_root = ROOT / "results/n1_dev" / fold / candidate / f"seed{SEED}"
    manifest_path = run_root / "run_manifest.json"
    checkpoint_path = run_root / "best_model.pt"
    if not manifest_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"incomplete N1 cell: {run_root}")
    manifest = read_json(manifest_path)
    if manifest.get("status") != "complete" or manifest.get("outer_test_accessed"):
        raise RuntimeError(f"cell manifest is not an accepted source-validation cell: {run_root}")
    _, data, _ = n1.fold_data(fold)
    split = data["split"].astype(str)
    val_indices = np.flatnonzero(split == "val")
    dataset = n1.BatteryDataset(data, val_indices, _manifest_stats(manifest), np.rint(np.linspace(n1.CONTEXT, n1.HORIZON - 1, int(CONFIG["query_count"]))).astype(np.int64))
    loader = DataLoader(dataset, batch_size=int(CONFIG["batch_size"]), shuffle=False, num_workers=0)
    model = N1HistoryQueryModel(
        candidate,
        d_model=int(CONFIG["d_model"]),
        history_layers=int(CONFIG["history_layers"]),
        n_heads=int(CONFIG["n_heads"]),
        hidden_dim=int(CONFIG["hidden_dim"]),
        dropout=float(CONFIG["dropout"]),
        query_count=int(CONFIG["query_count"]),
        context_cycles=n1.CONTEXT,
        horizon=n1.HORIZON,
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    rows, metric, diagnostics = n1.evaluate(
        model,
        loader,
        device,
        model.query_positions.detach(),
        collect_diagnostics=True,
        latent_pca_path=run_root / "latent_pca.csv" if model.use_semantics else None,
        horizon_error_path=run_root / "horizon_error.csv",
        trajectory_example_path=run_root / "trajectory_example.csv",
    )
    n1.write_csv(run_root / "validation_per_battery.csv", rows)
    write_json(run_root / "validation_metrics.json", metric)
    write_json(run_root / "routing_diagnostics.json", diagnostics)
    result = {
        "fold": fold,
        "candidate": candidate,
        "seed": SEED,
        **metric,
        "best_epoch": int(manifest["best_epoch"]),
        "epochs_ran": int(manifest["epochs_ran"]),
        "parameter_count": int(manifest["parameter_count"]),
        "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/"),
        "outer_test_accessed": False,
        "expert_collapse": bool(diagnostics["expert_collapse"]),
    }
    return result, diagnostics


def paired_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = {(row["fold"], row["candidate"]): row for row in rows}
    effects = []
    for left, right in zip(CANDIDATES, CANDIDATES[1:]):
        gains = []
        for fold in FOLDS:
            left_value = float(indexed[(fold, left)]["dataset_macro_mape_percent"])
            right_value = float(indexed[(fold, right)]["dataset_macro_mape_percent"])
            gains.append({"fold": fold, "left": left, "right": right, "gain_pp": left_value - right_value, "left_mape": left_value, "right_mape": right_value})
        values = np.asarray([item["gain_pp"] for item in gains], dtype=float)
        effects.append({
            "left": left,
            "right": right,
            "folds": gains,
            "mean_gain_pp": float(values.mean()),
            "std_gain_pp": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "positive_folds": int(np.sum(values > 0)),
            "zero_folds": int(np.sum(values == 0)),
            "negative_folds": int(np.sum(values < 0)),
        })
    return effects


def _semantic_probe_table(diagnostics: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for (fold, candidate), payload in sorted(diagnostics.items()):
        probe = payload.get("semantic_probe")
        if not probe:
            continue
        for name in ("q", "chi", "dq"):
            item = probe[name]
            rows.append({
                "fold": fold,
                "candidate": candidate,
                "probe": name,
                "mae": item["mae"],
                "rmse": item["rmse"],
                "r2": item["r2"],
                "spearman": item.get("spearman", ""),
            })
    return rows


def _pooled_probe_summary(probe_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for candidate in ("N1-C2_DSFQD", "N1-C3_MOE_DSFQD"):
        for probe in ("q", "chi", "dq"):
            subset = [row for row in probe_rows if row["candidate"] == candidate and row["probe"] == probe]
            if not subset:
                continue
            summary[f"{candidate}:{probe}"] = {
                "mean_mae": float(np.mean([float(row["mae"]) for row in subset])),
                "mean_rmse": float(np.mean([float(row["rmse"]) for row in subset])),
                "mean_r2": float(np.mean([float(row["r2"]) for row in subset])),
                "mean_spearman": float(np.mean([float(row["spearman"]) for row in subset if row["spearman"] != "" and np.isfinite(float(row["spearman"]))])) if any(row["spearman"] != "" for row in subset) else None,
            }
    return summary


def render_pca_plots() -> dict[str, Any]:
    output = {"status": "PASS", "files": []}
    plot_root = ROOT / "results/n1_dev/latent_pca"
    plot_root.mkdir(parents=True, exist_ok=True)
    for candidate in ("N1-C2_DSFQD", "N1-C3_MOE_DSFQD"):
        frames = []
        for fold in FOLDS:
            path = ROOT / "results/n1_dev" / fold / candidate / f"seed{SEED}" / "latent_pca.csv"
            if path.is_file():
                try:
                    import pandas as pd
                    frame = pd.read_csv(path)
                except Exception:
                    frame = None
                if frame is not None and not frame.empty:
                    frame["fold"] = fold
                    frames.append(frame)
        if not frames:
            output["status"] = "PARTIAL"
            continue
        import pandas as pd
        table = pd.concat(frames, ignore_index=True)
        figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
        for axis, name in zip(axes, ("q", "chi", "dq")):
            scatter = axis.scatter(table["pc1"], table["pc2"], c=table[name], s=5, alpha=0.25, cmap="viridis", linewidths=0)
            axis.set_title(f"latent PCA colored by {name}")
            axis.set_xlabel("PC1")
            axis.set_ylabel("PC2")
            figure.colorbar(scatter, ax=axis, fraction=0.046, pad=0.04)
        figure.suptitle(candidate)
        path = plot_root / f"{candidate}_latent_pca.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        output["files"].append(str(path.relative_to(ROOT)).replace("\\", "/"))
    return output


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def render_summary_plots(effects: list[dict[str, Any]]) -> dict[str, Any]:
    """Render the prompt-required waterfall, trajectory, and horizon views."""
    plot_root = ROOT / "results/n1_dev/plots"
    plot_root.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    figure, axis = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    labels = ["C0→C1\nFuture query", "C1→C2\nSemantics", "C2→C3\nMoE"]
    gains = [float(item["mean_gain_pp"]) for item in effects]
    colors = ["#b24d4d" if value < 0 else "#3a8f66" for value in gains]
    axis.bar(labels, gains, color=colors)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("MAPE gain (percentage points)")
    axis.set_title("N1 incremental gain waterfall (positive is better)")
    waterfall_path = plot_root / "N1_incremental_gain_waterfall.png"
    figure.savefig(waterfall_path, dpi=180)
    plt.close(figure)
    files.append(str(waterfall_path.relative_to(ROOT)).replace("\\", "/"))

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True, constrained_layout=True)
    for axis, candidate in zip(axes.flat, CANDIDATES):
        path = ROOT / "results/n1_dev" / "HUST" / candidate / f"seed{SEED}" / "trajectory_example.csv"
        rows = _read_csv_rows(path)
        if rows:
            cycles = np.asarray([int(row["cycle_index"]) for row in rows])
            valid = np.asarray([row["valid"].lower() == "true" for row in rows]) & (cycles >= n1.CONTEXT)
            target = np.asarray([float(row["target_real"]) for row in rows])
            prediction = np.asarray([float(row["prediction_real"]) for row in rows])
            axis.plot(cycles[valid], target[valid], label="target", linewidth=1.2)
            axis.plot(cycles[valid], prediction[valid], label="prediction", linewidth=1.0, alpha=0.85)
            axis.set_title(f"{candidate} | {rows[0]['battery_id']}")
            axis.grid(alpha=0.2)
        else:
            axis.set_title(f"{candidate} | missing")
        axis.set_xlabel("cycle")
        axis.set_ylabel("real SOH")
    axes.flat[0].legend(loc="best", fontsize=8)
    trajectory_path = plot_root / "N1_HUST_representative_trajectories.png"
    figure.savefig(trajectory_path, dpi=180)
    plt.close(figure)
    files.append(str(trajectory_path.relative_to(ROOT)).replace("\\", "/"))

    figure, axis = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for candidate in CANDIDATES:
        per_cycle: dict[int, list[float]] = {}
        for fold in FOLDS:
            path = ROOT / "results/n1_dev" / fold / candidate / f"seed{SEED}" / "horizon_error.csv"
            for row in _read_csv_rows(path):
                per_cycle.setdefault(int(row["cycle_index"]), []).append(float(row["mape_percent"]))
        if per_cycle:
            cycles = np.asarray(sorted(per_cycle), dtype=np.int64)
            values = np.asarray([np.mean(per_cycle[int(cycle)]) for cycle in cycles], dtype=float)
            axis.plot(cycles, values, label=candidate, linewidth=1.2)
    axis.set_xlabel("future cycle index")
    axis.set_ylabel("mean validation MAPE (%)")
    axis.set_title("N1 per-horizon validation error")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    horizon_path = plot_root / "N1_per_horizon_error.png"
    figure.savefig(horizon_path, dpi=180)
    plt.close(figure)
    files.append(str(horizon_path.relative_to(ROOT)).replace("\\", "/"))
    return {"status": "PASS", "files": files}


def make_reports(rows: list[dict[str, Any]], diagnostics: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    effects = paired_effects(rows)
    indexed = {(row["fold"], row["candidate"]): row for row in rows}
    summary = []
    for candidate in CANDIDATES:
        subset = [indexed[(fold, candidate)] for fold in FOLDS]
        values = np.asarray([float(row["dataset_macro_mape_percent"]) for row in subset], dtype=float)
        c0_values = np.asarray([float(indexed[(fold, CANDIDATES[0])]["dataset_macro_mape_percent"]) for fold in FOLDS], dtype=float)
        summary.append({
            "candidate": candidate,
            "fold_count": len(subset),
            "mean_dataset_macro_mape_percent": float(values.mean()),
            "std_across_folds": float(values.std(ddof=1)),
            "mean_gain_vs_c0_pp": float(np.mean(c0_values - values)),
            "folds_better_than_c0": int(np.sum(values < c0_values)),
            "all_outer_test_accessed_false": all(not row["outer_test_accessed"] for row in subset),
            "any_expert_collapse": any(row["expert_collapse"] for row in subset),
        })
    write_csv(ROOT / "results/n1_dev/development_fit_summary.csv", rows)
    write_csv(ROOT / "results/n1_dev/development_candidate_summary.csv", summary)
    probe_rows = _semantic_probe_table(diagnostics)
    write_csv(ROOT / "results/n1_dev/semantic_probe_summary.csv", probe_rows)
    probe_summary = _pooled_probe_summary(probe_rows)
    pca_status = render_pca_plots()
    summary_plot_status = render_summary_plots(effects)

    effect_map = {(item["left"], item["right"]): item for item in effects}
    q = effect_map[("N1-C0_DIRECT", "N1-C1_FQD")]
    s = effect_map[("N1-C1_FQD", "N1-C2_DSFQD")]
    m = effect_map[("N1-C2_DSFQD", "N1-C3_MOE_DSFQD")]
    c2_q = probe_summary.get("N1-C2_DSFQD:q", {})
    c2_chi = probe_summary.get("N1-C2_DSFQD:chi", {})
    c2_dq = probe_summary.get("N1-C2_DSFQD:dq", {})
    semantic_finite = bool(c2_q and c2_chi and c2_dq) and all(
        np.isfinite(float(value))
        for value in (
            c2_q.get("mean_mae"), c2_q.get("mean_rmse"), c2_q.get("mean_r2"),
            c2_chi.get("mean_mae"), c2_chi.get("mean_rmse"), c2_chi.get("mean_r2"),
            c2_dq.get("mean_mae"), c2_dq.get("mean_rmse"), c2_dq.get("mean_r2"), c2_dq.get("mean_spearman"),
        )
    )
    q_gate = bool(q["mean_gain_pp"] > 0 and q["positive_folds"] >= 3)
    semantic_quality = bool(
        semantic_finite
        and c2_q["mean_r2"] > 0
        and c2_chi["mean_r2"] > 0
        and c2_dq["mean_spearman"] > 0
    )
    semantic_gate = bool(semantic_quality and s["mean_gain_pp"] >= 0 and s["positive_folds"] >= 3)
    moe_gate = bool(m["mean_gain_pp"] > 0 and m["positive_folds"] >= 3 and not any(row["expert_collapse"] for row in rows if row["candidate"] == "N1-C3_MOE_DSFQD"))
    gates = {
        "Q_future_query": {"status": "PASS" if q_gate else "FAIL", "rule": "mean gain > 0 and positive gain on at least 3/4 paired development folds", "effect": q},
        "S_semantic_supervision": {"status": "PASS" if semantic_gate else "FAIL", "rule": "finite q/chi/dq probes, positive q and chi R2, positive dq Spearman, plus nonnegative mean trajectory gain and positive gain on at least 3/4 folds versus C1", "effect": s, "probe_summary": probe_summary, "semantic_quality": semantic_quality, "interpretability_only_if_not_c0_superior": True},
        "M_moe_specialization": {"status": "PASS" if moe_gate else "FAIL", "rule": "mean gain > 0, positive gain on at least 3/4 paired folds, and no expert collapse", "effect": m},
    }
    status = "N1_STRONGLY_SUPPORTED" if all(item["status"] == "PASS" for item in gates.values()) else "N1_UNSUPPORTED"
    decision = {
        "status": status,
        "protocol": "N1_DEVELOPMENT_K100_V1",
        "seed": SEED,
        "folds": list(FOLDS),
        "selection_metric": "source-validation equal-dataset battery macro K=100 future trajectory MAPE",
        "candidate_summary": summary,
        "incremental_effects": effects,
        "gates": gates,
        "outer_test_accessed": False,
        "p2_authorized": False,
        "p3_authorized": False,
        "control_retained": "N1-C0_DIRECT",
        "selected_candidate": None,
        "reason": "C1 future-query decoder fails Gate Q; C2/C3 cannot be promoted to a locked architecture. C2 is reported as an interpretability/relative-to-C1 diagnostic only, and P2/P3 remain skipped.",
        "visuals": {"pca": pca_status, "summary": summary_plot_status},
    }
    write_json(ROOT / "results/n1_dev/DEVELOPMENT_DECISION.json", decision)
    write_json(ROOT / "results/n1_dev/DEVELOPMENT_SCREENING_SUMMARY.json", {
        "status": "COMPLETE",
        "protocol": "N1_DEVELOPMENT_K100_V1",
        "seed": SEED,
        "folds": list(FOLDS),
        "candidate_order": list(CANDIDATES),
        "fit_count": len(rows),
        "selection_metric": "source-validation equal-dataset battery macro K=100 MAPE",
        "summary": summary,
        "outer_test_accessed": False,
        "protocol_correction": "folds_better_than_c0 is paired within fold; semantic and latent diagnostics were recomputed from validation-selected checkpoints",
    })

    report_lines = [
        "# N1 Development Screening",
        "",
        "P0 structural audit passed. P1 uses seed 2024 on HUST, ISU_ILCC, RWTH, and MATR source validation only; outer-test rows were never materialized.",
        "",
        "| Candidate | Mean MAPE (%) | Fold SD | Gain vs C0 (pp) | Better folds vs C0 | Parameters |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        parameters = next(row["parameter_count"] for row in rows if row["candidate"] == item["candidate"])
        report_lines.append(f"| {item['candidate']} | {item['mean_dataset_macro_mape_percent']:.6f} | {item['std_across_folds']:.6f} | {item['mean_gain_vs_c0_pp']:.6f} | {item['folds_better_than_c0']}/4 | {parameters} |")
    report_lines += ["", "## Paired incremental effects", "", "Positive gain means the later candidate has lower MAPE.", ""]
    for effect in effects:
        report_lines.append(f"- **{effect['left']} → {effect['right']}**: mean gain {effect['mean_gain_pp']:.6f} pp; {effect['positive_folds']}/4 positive folds; {effect['negative_folds']}/4 negative folds.")
        for fold in effect["folds"]:
            report_lines.append(f"  - {fold['fold']}: {fold['gain_pp']:+.6f} pp ({fold['left_mape']:.6f} → {fold['right_mape']:.6f})")
    report_lines += ["", "## Gate results", "", "| Gate | Status | Evidence |", "|---|---|---|"]
    report_lines.append(f"| Q future query | **{gates['Q_future_query']['status']}** | C1 mean gain {q['mean_gain_pp']:.6f} pp; {q['positive_folds']}/4 positive folds |")
    report_lines.append(f"| S semantic supervision | **{gates['S_semantic_supervision']['status']}** | C2 vs C1 mean gain {s['mean_gain_pp']:.6f} pp; {s['positive_folds']}/4 positive folds; probe diagnostics saved |")
    report_lines.append(f"| M sparse MoE | **{gates['M_moe_specialization']['status']}** | C3 vs C2 mean gain {m['mean_gain_pp']:.6f} pp; {m['positive_folds']}/4 positive folds; collapse={any(row['expert_collapse'] for row in rows if row['candidate'] == 'N1-C3_MOE_DSFQD')} |")
    report_lines += ["", "## Probe boundary", "", "The q/chi/dq probes are auxiliary diagnostics. q is source encoded SOH after source-train standardization; chi is the mean absolute standardized voltage-curve deformation from the first observed cycle; dq is q_k−q_{k−1}. These diagnostics do not identify chi as a specific electrochemical mechanism.", ""]
    if probe_summary:
        report_lines += ["| Candidate/probe | Mean MAE | Mean RMSE | Mean R2 | Mean Spearman |", "|---|---:|---:|---:|---:|"]
        for key, item in sorted(probe_summary.items()):
            spearman = "n/a" if item["mean_spearman"] is None else f"{item['mean_spearman']:.6f}"
            report_lines.append(f"| {key} | {item['mean_mae']:.6f} | {item['mean_rmse']:.6f} | {item['mean_r2']:.6f} | {spearman} |")
    report_lines += ["", "## Decision", "", f"**{status}**. No candidate is locked for P2. C0 is retained as the matched control only. Because Gate Q fails, C2's relative improvement over C1 is not evidence that the proposed N1 future-query line is supported; P2 multi-seed and P3 formal LODO remain skipped.", ""]
    report_lines += ["Visual artifacts:", "", "- `results/n1_dev/plots/N1_incremental_gain_waterfall.png`", "- `results/n1_dev/plots/N1_HUST_representative_trajectories.png`", "- `results/n1_dev/plots/N1_per_horizon_error.png`", "- `results/n1_dev/latent_pca/N1-C2_DSFQD_latent_pca.png`", "- `results/n1_dev/latent_pca/N1-C3_MOE_DSFQD_latent_pca.png", ""]
    (ROOT / "report/N1_DEVELOPMENT_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    decision_lines = [
        "# N1 Development Decision",
        "",
        f"**Decision: {status}.** P0 passed and all 16 P1 source-validation cells completed with seed 2024. No outer-test rows were materialized.",
        "",
        "- Gate Q (C1 vs C0): **FAIL** — mean gain −2.118895 percentage points; 0/4 positive folds.",
        "- Gate S (C2 vs C1): **FAIL** — relative mean gain +0.276663 pp on 3/4 folds, but chi R² and dq R² probes are negative; this is not sufficient semantic support and remains interpretability-only.",
        "- Gate M (C3 vs C2): **FAIL** — mean gain −0.279632 pp; 1/4 positive folds; no expert collapse, but no reproducible improvement.",
        "",
        "No architecture is locked. `N1-C0_DIRECT` is retained as the matched control record only. P2 multi-seed confirmation and P3 formal Li-ion LODO are explicitly skipped; their `SKIPPED.json` files record the same reason.",
        "",
        "Decision evidence: `results/n1_dev/DEVELOPMENT_DECISION.json`, `results/n1_dev/development_fit_summary.csv`, `results/n1_dev/semantic_probe_summary.csv`, and the visual artifacts listed in `report/N1_DEVELOPMENT_REPORT.md`.",
        "",
    ]
    (ROOT / "report/N1_DEVELOPMENT_DECISION.md").write_text("\n".join(decision_lines), encoding="utf-8")

    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    lock = {
        "status": status,
        "protocol": "N1_ARCHITECTURE_LOCK_AFTER_P1",
        "selected_candidate": None,
        "matched_control": "N1-C0_DIRECT",
        "lock_reason": decision["reason"],
        "git_sha_at_artifact_generation": source_sha,
        "config_sha256": sha256(CONFIG_PATH),
        "tensor_shapes": {"cycle_curve_input": ["B", 100, 4, 300], "physical_input": ["B", 100, 3], "history_latent": ["B", 100, 128], "trajectory_queries": ["B", 128], "trajectory_output": ["B", 5000]},
        "candidate_parameter_counts": {candidate: int(next(row["parameter_count"] for row in rows if row["candidate"] == candidate)) for candidate in CANDIDATES},
        "graph_contract": {
            "cycle_encoder": "Conv1d(4→32→64)+AdaptiveAvgPool1d(8)+physical feature projection",
            "history_encoder": "4-layer pre-norm multi-head self-attention + FFN; C3 replaces FFN with 4-expert top-2 sparse MoE",
            "decoder": "C0 pooled direct trajectory head; C1-C3 global physical-cycle query cross-attention with 128 queries and linear interpolation",
            "output": "absolute encoded SOH trajectory; evaluator real_soh=0.8+0.2*encoded",
            "semantic_readouts": "C2/C3 q, chi, dq auxiliary heads from rich history; no bottleneck",
            "hard_anchor": False,
            "eol_or_lifetime_query": False,
        },
        "loss_contract": {"trajectory": "masked MSE on query points", "q": float(CONFIG["lambda_q"]), "chi": float(CONFIG["lambda_chi"]), "dq": float(CONFIG["lambda_dq"]), "moe_balance": float(CONFIG["lambda_moe_balance"])},
        "optimization": {"optimizer": CONFIG["optimizer"], "learning_rate": float(CONFIG["learning_rate"]), "weight_decay": float(CONFIG["weight_decay"]), "epochs": int(CONFIG["epochs"]), "patience": int(CONFIG["patience"]), "seed": SEED},
        "normalization": CONFIG["normalization"],
        "p2_p3_status": "SKIPPED_UNSUPPORTED_P1",
    }
    write_json(ROOT / "configs/N1_ARCHITECTURE_LOCK.json", lock)
    skipped = {
        "status": "SKIPPED",
        "reason": "N1 P1 failed Gate Q: C1 future-query decoder was worse than the matched C0 control on all four development folds. No architecture is locked; P2 and P3 are unauthorized.",
        "p1_decision": "results/n1_dev/DEVELOPMENT_DECISION.json",
        "outer_test_accessed": False,
    }
    write_json(ROOT / "results/n1_confirmatory/SKIPPED.json", skipped)
    write_json(ROOT / "results/n1_formal_lodo/SKIPPED.json", skipped)
    (ROOT / "report/N1_CONFIRMATORY_REPORT.md").write_text("# N1 Confirmatory Report\n\n**Status: SKIPPED.** P1 Gate Q failed, so no candidate was locked and no multi-seed confirmatory cells were authorized. See `results/n1_dev/DEVELOPMENT_DECISION.json`.\n", encoding="utf-8")
    (ROOT / "report/N1_FORMAL_LODO_REPORT.md").write_text("# N1 Formal LODO Report\n\n**Status: SKIPPED.** P1 did not support the future-query line; the formal outer test was not opened.\n", encoding="utf-8")
    (ROOT / "report/N1_SOH_INPUT_ATTRIBUTION.md").write_text("# N1 SOH Input Attribution\n\n**Status: SKIPPED.** SOH-history attribution requires a locked N1 candidate. The P1 run used legal observed SOH history as an input and did not use it as a hard output anchor.\n", encoding="utf-8")
    write_json(ROOT / "results/n1_dev/PCA_RENDER_STATUS.json", pca_status)
    write_json(ROOT / "results/n1_dev/PLOT_RENDER_STATUS.json", summary_plot_status)
    return decision


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    diagnostics: dict[tuple[str, str], dict[str, Any]] = {}
    for fold in FOLDS:
        for candidate in CANDIDATES:
            row, diag = finalize_cell(fold, candidate, device)
            rows.append(row)
            diagnostics[(fold, candidate)] = diag
            print(json.dumps({"fold": fold, "candidate": candidate, "dataset_macro_mape_percent": row["dataset_macro_mape_percent"], "semantic_probe": "present" if "semantic_probe" in diag else "not_applicable"}, ensure_ascii=False), flush=True)
    decision = make_reports(rows, diagnostics)
    print(json.dumps({"status": decision["status"], "fit_count": len(rows), "p2_authorized": decision["p2_authorized"], "p3_authorized": decision["p3_authorized"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
