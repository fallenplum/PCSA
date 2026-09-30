"""Finalize B4 P1 geometry and P2 single-seed LRFD development results."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.b4_lrfd import LowRankFunctionalDecoder  # noqa: E402
from src.models.pcsa_minimality_r4.model import MinimalAnchoredTrajectoryModel  # noqa: E402


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
K = 100
HMAX = 5000
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
P1_ROOT = ROOT / "results" / "b4_target_geometry"
P2_ROOT = ROOT / "results" / "b4_lrfd_dev" / "B4"
FIGURE_ROOT = ROOT / "report" / "figures" / "b4_lrfd_dev"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")


def context100_arrays(feature_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(feature_path, allow_pickle=False)
    key = "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"
    val_indices = np.flatnonzero(data["split"] == "val")
    features = data[key][val_indices]
    masks = data["cycle_attn_mask"].astype(bool)[val_indices].copy()
    masks[:, K:] = False
    targets = data["soh_trajectory"].astype(np.float32)[val_indices]
    target_mask = data["trajectory_mask"].astype(bool)[val_indices]
    baselines = data["soh_input"].astype(np.float32)[val_indices, K - 1]
    return val_indices, features, masks, targets, target_mask, baselines


def battery_mape(target: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = []
    for target_row, prediction_row, mask_row in zip(target, prediction, mask):
        valid = mask_row.astype(bool)
        diff = np.abs((prediction_row[valid] - target_row[valid]) * 0.2)
        denom = np.maximum(target_row[valid] * 0.2 + 0.8, 0.01)
        values.append(float(100.0 * np.mean(diff / denom)))
    return np.asarray(values, dtype=float)


def infer_model(model: torch.nn.Module, features: np.ndarray, masks: np.ndarray, baselines: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    values = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            sl = slice(start, start + batch_size)
            x = torch.from_numpy(features[sl]).to(device)
            m = torch.from_numpy(masks[sl]).to(device).bool()
            b = torch.from_numpy(baselines[sl]).to(device)
            values.append(model(x, m, trajectory_baseline=b).float().cpu().numpy())
    return np.concatenate(values, axis=0)


def collect_per_battery_rows(fold: str, device: torch.device) -> list[dict[str, Any]]:
    feature_path = FEATURE_ROOT / fold / "features" / "moirai_features.npz"
    indices, features, masks, targets, target_mask, baselines = context100_arrays(feature_path)
    feature_dim = int(features.shape[-1])
    b0 = MinimalAnchoredTrajectoryModel(moirai_dim=feature_dim, hidden_dim=128, horizon=HMAX, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).to(device)
    b0.load_state_dict(torch.load(B0_ROOT / fold / f"seed{SEED}" / "best_model.pt", map_location=device, weights_only=True))
    b0.use_trajectory_baseline = True
    b0.eval()
    b4_dir = P2_ROOT / fold / f"seed{SEED}"
    mean_residual = np.load(P1_ROOT / fold / "mean_residual.npy").astype(np.float32)
    basis = np.load(P1_ROOT / fold / "basis_rank32.npy").astype(np.float32)[:8]
    b4 = LowRankFunctionalDecoder(moirai_dim=feature_dim, hidden_dim=128, horizon=HMAX, rank=8, temporal_layers=2, n_heads=4, dropout=0.2, mean_residual=torch.from_numpy(mean_residual), basis=torch.from_numpy(basis)).to(device)
    b4.load_state_dict(torch.load(b4_dir / "best_model.pt", map_location=device, weights_only=True))
    b4.eval()
    b0_prediction = infer_model(b0, features, masks, baselines, device)
    b4_prediction = infer_model(b4, features, masks, baselines, device)
    b4_mean_prediction = baselines[:, None] + mean_residual[None, :]
    b0_mape = battery_mape(targets, b0_prediction, target_mask)
    b4_mape = battery_mape(targets, b4_prediction, target_mask)
    mean_mape = battery_mape(targets, b4_mean_prediction, target_mask)
    rows = []
    for battery, b0_value, b4_value, mean_value in zip(indices, b0_mape, b4_mape, mean_mape):
        rows.append({"battery_index": int(battery), "b0_mape_percent": float(b0_value), "b4_mape_percent": float(b4_value), "b4_mean_mape_percent": float(mean_value), "delta_b0_minus_b4_pp": float(b0_value - b4_value), "delta_b4_mean_minus_b4_pp": float(mean_value - b4_value)})
    with (b4_dir / "b0_b4_mean_per_battery.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_p2_plots(rows_by_fold: dict[str, list[dict[str, Any]]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    colors = {fold: color for fold, color in zip(FOLDS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"))}
    plt.figure(figsize=(6.5, 5.5))
    for fold in FOLDS:
        rows = rows_by_fold[fold]
        plt.scatter([row["b0_mape_percent"] for row in rows], [row["b4_mape_percent"] for row in rows], s=20, alpha=0.7, label=fold, color=colors[fold])
    limits = plt.xlim()
    y_limits = plt.ylim()
    lo = min(limits[0], y_limits[0])
    hi = max(limits[1], y_limits[1])
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=1)
    plt.xlabel("B0 validation context-100 MAPE (%)")
    plt.ylabel("B4-LRFD validation context-100 MAPE (%)")
    plt.title("B0 versus B4 per-battery validation MAPE")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "b0_vs_b4_per_battery_mape.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 7))
    for index in range(8):
        plt.subplot(2, 4, index + 1)
        for fold in FOLDS:
            data = np.load(P2_ROOT / fold / f"seed{SEED}" / "diagnostics_arrays.npz")
            plt.scatter(data["oracle_coefficients"][:, index], data["predicted_coefficients"][:, index], s=12, alpha=0.55, color=colors[fold], label=fold if index == 0 else None)
        all_values = []
        for fold in FOLDS:
            data = np.load(P2_ROOT / fold / f"seed{SEED}" / "diagnostics_arrays.npz")
            all_values.extend(data["oracle_coefficients"][:, index].tolist())
            all_values.extend(data["predicted_coefficients"][:, index].tolist())
        lo, hi = min(all_values), max(all_values)
        plt.plot([lo, hi], [lo, hi], "k--", linewidth=0.7)
        plt.title(f"c{index + 1}")
        plt.xlabel("oracle")
        plt.ylabel("predicted")
    plt.suptitle("B4 coefficient prediction versus validation oracle")
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "predicted_vs_oracle_coefficients.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 6))
    values_pred = []
    values_oracle = []
    labels = []
    for fold in FOLDS:
        data = np.load(P2_ROOT / fold / f"seed{SEED}" / "diagnostics_arrays.npz")
        values_pred.extend(data["predicted_coefficients"].reshape(-1).tolist())
        values_oracle.extend(data["oracle_coefficients"].reshape(-1).tolist())
        labels.extend([fold] * data["predicted_coefficients"].size)
    positions = np.arange(8)
    pred_by_coeff = [np.concatenate([np.load(P2_ROOT / fold / f"seed{SEED}" / "diagnostics_arrays.npz")["predicted_coefficients"][:, i] for fold in FOLDS]) for i in range(8)]
    oracle_by_coeff = [np.concatenate([np.load(P2_ROOT / fold / f"seed{SEED}" / "diagnostics_arrays.npz")["oracle_coefficients"][:, i] for fold in FOLDS]) for i in range(8)]
    plt.boxplot(pred_by_coeff, positions=positions - 0.18, widths=0.3, patch_artist=True, boxprops={"facecolor": "#6baed6"}, labels=[f"c{i + 1}" for i in range(8)])
    plt.boxplot(oracle_by_coeff, positions=positions + 0.18, widths=0.3, patch_artist=True, boxprops={"facecolor": "#fdae6b"})
    plt.xlabel("Coefficient")
    plt.ylabel("Value")
    plt.title("Predicted and oracle coefficient distributions")
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "coefficient_distributions.png", dpi=180)
    plt.close()

    fold_values = []
    for fold in FOLDS:
        rows = rows_by_fold[fold]
        fold_values.append((np.mean([r["b4_mape_percent"] for r in rows]), np.mean([r["b4_mean_mape_percent"] for r in rows])))
    x = np.arange(len(FOLDS))
    plt.figure(figsize=(8, 4.8))
    plt.bar(x - 0.18, [v[0] for v in fold_values], 0.36, label="B4 coefficient-conditioned", color="#3182bd")
    plt.bar(x + 0.18, [v[1] for v in fold_values], 0.36, label="B4-MEAN", color="#9ecae1")
    plt.xticks(x, FOLDS)
    plt.ylabel("Validation context-100 MAPE (%)")
    plt.title("B4 versus frozen mean-residual control")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURE_ROOT / "b4_vs_mean_control.png", dpi=180)
    plt.close()


def write_reports(p1: dict[str, Any], p2: dict[str, Any], rows_by_fold: dict[str, list[dict[str, Any]]]) -> None:
    p1_macro = p1["macro"]
    p1_gates = p1["gates"]
    p2_macro = p2["macro"]
    p2_gates = p2["gates"]
    p2_rows = p2["folds"]
    p1_report = f"""# B4 Target Geometry Report

## Scope

This report covers B4 P0 and P1 only. The absolute-offset residual basis was fitted on each fold's source-train future targets. Validation future labels were used only for explicitly labelled oracle target-space diagnostics. Outer test remained sealed.

## P1 geometry result

**TARGET_GEOMETRY = {p1['target_geometry_status']}** ({p1['gates_passed']}/5 gates). P1 therefore opened the single-seed P2 development screen.

| Gate | Result |
|---|---|
| A rank8 low-dimensionality | {'PASS' if p1_gates['A_rank8_low_dimensionality'] else 'FAIL'} |
| B rank8 capacity | {'PASS' if p1_gates['B_rank8_capacity_sufficient'] else 'FAIL'} |
| C rank5 sufficient | {'PASS' if p1_gates['C_low_rank_already_enough'] else 'FAIL'} |
| D learned basis beats cubic by 15% | {'PASS' if p1_gates['D_learned_basis_beats_cubic_by_15_percent'] else 'FAIL'} |
| E normalized-life rank5 EVR | {'PASS' if p1_gates['E_normalized_life_rank5_evr'] else 'FAIL'} |

Macro observations:

- absolute-offset rank8 validation weighted EVR: **{p1_macro['rank8_validation_weighted_evr']:.6f}**;
- rank8 oracle future MAPE: **{p1_macro['rank8_validation_oracle_mape_percent']:.6f}%**;
- rank5 validation EVR: **{p1_macro['rank5_validation_weighted_evr']:.6f}**;
- normalized-life rank5 validation EVR: **{p1_macro['normalized_life_rank5_validation_evr']:.6f}**;
- rank8 oracle RMSE versus cubic oracle RMSE: **{p1_macro['rank8_validation_oracle_rmse']:.6f}** versus **{p1_macro['cubic_validation_oracle_rmse']:.6f}**.

The geometry is low-dimensional enough for the prompt's 3/5 rule, but the learned absolute-offset basis does not clearly outperform a generic cubic smooth curve. The P1 conclusion is therefore **low-dimensional but not demonstrably battery-specific**.

## Required P1 controls

The report includes masked EVR curves, oracle reconstruction curves, representative reconstructions, source-train basis functions, polynomial controls, normalized-life PCA, and deployment-valid persistence/recent-linear/recent-quadratic controls under `report/figures/b4_target_geometry/`. `DESCRIPTIVE_ONLY_TRUE_EOL_USED` is confined to normalized-life PCA. The persistence and recent-linear controls are ordinary prefix-only controls; recent-quadratic extrapolation is recorded without clipping when it becomes unstable.
"""
    p2_report = f"""# B4 LRFD Development Report

## Conclusion

**B4-LRFD = UNSUPPORTED for the matched development screen.** P2 used four folds and seed=2024, with the rank8 basis frozen from source-train geometry and the B0 training configuration unchanged. No outer test was evaluated.

| Fold | B0 MAPE (%) | B4-LRFD MAPE (%) | B0−B4 (pp) | B4-MEAN MAPE (%) | B4 beats mean |
|---|---:|---:|---:|---:|---|
"""
    for fold in FOLDS:
        row = p2_rows[fold]
        p2_report += f"| {fold} | {row['b0_val_context100_mape_percent']:.6f} | {row['b4_val_context100_mape_percent']:.6f} | {row['delta_b0_minus_b4_pp']:+.6f} | {row['b4_mean_val_context100_mape_percent']:.6f} | {'yes' if row['b4_beats_mean'] else 'no'} |\n"
    p2_report += f"""

| Gate | Observed | Required | Result |
|---|---:|---:|---|
| macro Δ | {p2_macro['macro_delta_4fold_pp']:+.6f} pp | ≥ +0.10 pp | {'PASS' if p2_gates['macro_delta_4fold_ge_0_10pp'] else 'FAIL'} |
| positive folds | {p2_macro['positive_folds']}/4 | ≥ 3/4 | {'PASS' if p2_gates['positive_folds_ge_3_of_4'] else 'FAIL'} |
| hard Δ | {p2_macro['hard_delta_hust_isu_pp']:+.6f} pp | ≥ 0.00 pp | {'PASS' if p2_gates['hard_delta_hust_isu_ge_0'] else 'FAIL'} |
| easy regression limit | {p2_macro['worst_easy_delta_pp']:+.6f} pp | ≥ −0.20 pp each | {'PASS' if p2_gates['easy_regression_limit'] else 'FAIL'} |
| B4 beats B4-MEAN | {p2_macro['mean_control_wins']}/4 | 4/4 | {'PASS' if p2_gates['b4_beats_mean_all_folds'] else 'FAIL'} |

## Required questions

1. **How many dimensions explain the residual variance?** At the absolute-offset level, rank5 reaches macro EVR {p1_macro['rank5_validation_weighted_evr']:.6f} and rank8 reaches {p1_macro['rank8_validation_weighted_evr']:.6f}; normalized-life rank5 reaches {p1_macro['normalized_life_rank5_validation_evr']:.6f}.
2. **Does the result hold in absolute future offset?** Partly. Rank8 capacity is strong but Gate A's 0.97 macro threshold fails.
3. **Is normalized-life lower-dimensional?** Yes descriptively: rank5 normalized-life EVR is {p1_macro['normalized_life_rank5_validation_evr']:.6f}; this uses true EOL only in the descriptive audit.
4. **Are rank5/rank8 enough?** Rank8 oracle MAPE is {p1_macro['rank8_validation_oracle_mape_percent']:.6f}% macro and all folds satisfy the 1.0% per-fold limit; rank5 already passes Gate C.
5. **Is learned basis better than quadratic/cubic?** No meaningful advantage was demonstrated. Gate D failed; cubic oracle RMSE is {p1_macro['cubic_validation_oracle_rmse']:.6f} versus rank8 {p1_macro['rank8_validation_oracle_rmse']:.6f}.
6. **How far are prefix-only controls from B0?** See the P1 control table and plots. Persistence is weak; recent linear and especially recent quadratic are unstable on several folds, and no clipping was applied.
7. **Is the task simply easy extrapolation?** No. Low-dimensional target geometry coexists with unstable generic extrapolation and does not by itself establish predictive simplicity.
8. **Can the prefix predict the low-rank coefficients?** Only partially. Coefficient-wise Pearson/Spearman diagnostics are saved per fold; several coordinates have weak or negative correlations.
9. **Does B4 beat B0?** No under the P2 gate: macro Δ={p2_macro['macro_delta_4fold_pp']:+.6f} pp and only {p2_macro['positive_folds']}/4 folds improve.
10. **Does the gain come from coefficient inference rather than the mean prior?** Where B4 improves, it beats B4-MEAN; the all-fold requirement is recorded as {p2_macro['mean_control_wins']}/4. B4-MEAN itself is substantially worse, so the route is not only the mean prior, but the predictive coefficient head is not consistently good enough.
11. **Formal paper MAPE?** Not measured; P3 was not run.
12. **Absolute/relative improvement over 3.430013%?** Not measured because outer evaluation is sealed.
13. **Are hard domains stable?** HUST and ISU_ILCC together have Δ={p2_macro['hard_delta_hust_isu_pp']:+.6f} pp; this passes the hard-domain direction gate, but the global P2 gate fails.
14. **Should low-dimensional coordinates become the next core architecture?** No. P1 supports a compact target representation, but P2 does not show reliable prefix inference superiority over B0.

## Boundary and artifacts

- P0: `audit/B4_TARGET_GEOMETRY_P0.md` and `.json`.
- P1: `results/b4_target_geometry/P1_SUMMARY.json` and `report/figures/b4_target_geometry/`.
- P2 diagnostics: `results/b4_lrfd_dev/B4/<fold>/seed2024/` and `report/figures/b4_lrfd_dev/`.
- P3 status: `NOT_RUN_USER_SINGLE_SEED_ONLY_AND_P2_STOP`.
- All P2 summaries report `test_status=sealed_not_evaluated` and `outer_test=sealed`.
"""
    (ROOT / "report").mkdir(parents=True, exist_ok=True)
    (ROOT / "report" / "B4_TARGET_GEOMETRY_REPORT.md").write_text(p1_report, encoding="utf-8")
    (ROOT / "report" / "B4_LRFD_DEV_REPORT.md").write_text(p2_report, encoding="utf-8")


def main() -> int:
    p1 = read_json(P1_ROOT / "P1_SUMMARY.json")
    p2_folds: dict[str, Any] = {}
    rows_by_fold: dict[str, list[dict[str, Any]]] = {}
    for fold in FOLDS:
        p2_dir = P2_ROOT / fold / f"seed{SEED}"
        summary = read_json(p2_dir / "summary.json")
        mean = read_json(p2_dir / "mean_control_summary.json")
        b0 = read_json(B0_ROOT / fold / f"seed{SEED}" / "summary.json")
        rows = collect_per_battery_rows(fold, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        rows_by_fold[fold] = rows
        p2_folds[fold] = {
            "b0_val_context100_mape_percent": float(b0["val_k100_mape_percent"]),
            "b4_val_context100_mape_percent": float(summary["val_k100_mape_percent"]),
            "b4_mean_val_context100_mape_percent": float(mean["context_100_mape_percent"]),
            "delta_b0_minus_b4_pp": float(b0["val_k100_mape_percent"] - summary["val_k100_mape_percent"]),
            "b4_beats_mean": bool(summary["val_k100_mape_percent"] < mean["context_100_mape_percent"]),
            "summary": summary,
        }
    deltas = np.asarray([p2_folds[fold]["delta_b0_minus_b4_pp"] for fold in FOLDS], dtype=float)
    hard_delta = float(np.mean([p2_folds["HUST"]["delta_b0_minus_b4_pp"], p2_folds["ISU_ILCC"]["delta_b0_minus_b4_pp"]]))
    easy_values = [p2_folds["RWTH"]["delta_b0_minus_b4_pp"], p2_folds["MATR"]["delta_b0_minus_b4_pp"]]
    macro = {
        "macro_delta_4fold_pp": float(deltas.mean()),
        "positive_folds": int((deltas > 0).sum()),
        "hard_delta_hust_isu_pp": hard_delta,
        "easy_delta_rwth_matr_pp": float(np.mean(easy_values)),
        "worst_easy_delta_pp": float(min(easy_values)),
        "mean_control_wins": int(sum(p2_folds[fold]["b4_beats_mean"] for fold in FOLDS)),
    }
    gates = {
        "macro_delta_4fold_ge_0_10pp": macro["macro_delta_4fold_pp"] >= 0.10,
        "positive_folds_ge_3_of_4": macro["positive_folds"] >= 3,
        "hard_delta_hust_isu_ge_0": macro["hard_delta_hust_isu_pp"] >= 0.0,
        "easy_regression_limit": all(value >= -0.20 for value in easy_values),
        "b4_beats_mean_all_folds": macro["mean_control_wins"] == 4,
    }
    p2 = {"protocol": "B4_LRFD_MOIRAI_ANCHOR_V1_P2", "seed": SEED, "folds": p2_folds, "macro": macro, "gates": gates, "p2_passed": bool(all(gates.values())), "status": "PASS" if all(gates.values()) else "UNSUPPORTED"}
    final = {
        "protocol": "B4_TARGET_GEOMETRY_AND_LRFD_V1",
        "seed": SEED,
        "p1": {"status": p1["target_geometry_status"], "gates_passed": p1["gates_passed"], "gates": p1["gates"], "summary_path": "results/b4_target_geometry/P1_SUMMARY.json"},
        "p2": p2,
        "final_status": "B4_LRFD_UNSUPPORTED" if not p2["p2_passed"] else "B4_P2_PASS_SINGLE_SEED",
        "p3_status": "NOT_RUN_USER_SINGLE_SEED_ONLY_AND_P2_STOP" if not p2["p2_passed"] else "NOT_RUN_USER_SINGLE_SEED_ONLY",
        "outer_test": "sealed_not_evaluated",
    }
    write_json(ROOT / "results" / "B4_FINAL_SUMMARY.json", final)
    make_p2_plots(rows_by_fold)
    write_reports(p1, p2, rows_by_fold)
    print(json.dumps(jsonable(final), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
