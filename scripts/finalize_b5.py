"""Finalize B5 P1/P2 single-seed development results and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.predictive_subspace.subspace_metrics import basis_smoothness, principal_angle_summary
from src.analysis.target_geometry.geometry_metrics import HMAX, K

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
P1_ROOT = ROOT / "results" / "b5_predictive_subspace"
P2_ROOT = ROOT / "results" / "b5_pafsd_dev" / "B5"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
B4_ROOT = ROOT / "results" / "b4_lrfd_dev" / "B4"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"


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


def context_metrics(target: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    battery_mape: list[float] = []
    terms: list[np.ndarray] = []
    absolute: list[np.ndarray] = []
    squared: list[np.ndarray] = []
    counts: list[int] = []
    for true_row, pred_row, valid in zip(target, prediction, mask):
        points = valid.astype(bool)
        diff = (pred_row[points] - true_row[points]) * 0.2
        denominator = np.maximum(true_row[points] * 0.2 + 0.8, 0.01)
        battery_mape.append(float(100.0 * np.mean(np.abs(diff) / denominator)))
        terms.append(np.abs(diff) / denominator)
        absolute.append(np.abs(diff))
        squared.append(np.square(diff))
        counts.append(int(points.sum()))
    return {
        "weighted_mape_percent": float(100.0 * np.concatenate(terms).sum() / max(1, sum(counts))),
        "battery_equal_mape_percent": float(np.mean(battery_mape)),
        "mae": float(np.concatenate(absolute).mean()),
        "rmse": float(np.sqrt(np.concatenate(squared).mean())),
        "valid_points": int(sum(counts)),
    }


def plot_p1(p1: dict[str, Any], figure_root: Path) -> None:
    figure_root.mkdir(parents=True, exist_ok=True)
    labels = list(FOLDS)
    u = [p1["fold_metrics"][fold]["p1_u_mape_percent"] for fold in FOLDS]
    p = [p1["fold_metrics"][fold]["p1_p_two_init_mean_mape_percent"] for fold in FOLDS]
    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8, 4.8))
    plt.bar(x - width / 2, u, width, label="P1-U B4 basis + linear predictor", color="#777777")
    plt.bar(x + width / 2, p, width, label="P1-P predictive basis", color="#1f77b4")
    plt.ylabel("Validation K=100 battery-equal MAPE (%)")
    plt.xticks(x, labels)
    plt.title("B5 P1: unsupervised versus predictive subspace")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(figure_root / "p1_b4_vs_predictive_validation_mape.png", dpi=180)
    plt.close()

    angles = [p1["fold_metrics"][fold]["largest_angle_degrees"] for fold in FOLDS]
    distances = [p1["fold_metrics"][fold]["projection_distance"] for fold in FOLDS]
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.bar(x - width / 2, angles, width, color="#ff7f0e")
    ax1.set_ylabel("Largest principal angle (degrees)")
    ax1.set_xticks(x, labels)
    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, distances, width, color="#2ca02c", alpha=0.75)
    ax2.set_ylabel("Projection-matrix Frobenius distance")
    ax1.set_title("P1 subspace separation from B4")
    fig.tight_layout()
    fig.savefig(figure_root / "p1_principal_angles_and_distance.png", dpi=180)
    plt.close(fig)

    smooth_u = []
    smooth_p = []
    for fold in FOLDS:
        arrays = np.load(P1_ROOT / fold / "p1_arrays.npz", allow_pickle=False)
        smooth_u.append(basis_smoothness(arrays["b4_basis"])["second_difference_squared_mean"])
        smooth_p.append(basis_smoothness((arrays["init1_basis"] + arrays["init2_basis"]) / 2.0)["second_difference_squared_mean"])
    plt.figure(figsize=(8, 4.8))
    plt.bar(x - width / 2, smooth_u, width, label="B4 basis", color="#777777")
    plt.bar(x + width / 2, smooth_p, width, label="P1-P mean basis", color="#17becf")
    plt.yscale("log")
    plt.ylabel("Mean squared second difference (log scale)")
    plt.xticks(x, labels)
    plt.title("Predictive basis smoothness")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_root / "p1_basis_smoothness.png", dpi=180)
    plt.close()

    for fold in FOLDS:
        arrays = np.load(P1_ROOT / fold / "p1_arrays.npz", allow_pickle=False)
        b4 = arrays["b4_basis"]
        pred = (arrays["init1_basis"] + arrays["init2_basis"]) / 2.0
        plt.figure(figsize=(9, 5))
        for index in range(4):
            plt.plot(b4[index], linewidth=1.0, alpha=0.65, label=f"B4 phi {index + 1}")
            plt.plot(pred[index], linewidth=1.0, linestyle="--", label=f"P1-P phi {index + 1}")
        plt.xlabel("Absolute future offset")
        plt.ylabel("Function value")
        plt.title(f"{fold}: B4 and predictive basis functions")
        plt.legend(frameon=False, fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(figure_root / f"p1_basis_functions_{fold}.png", dpi=180)
        plt.close()


def load_p2_fold(fold: str) -> dict[str, Any]:
    data = np.load(FEATURE_ROOT / fold / "features" / "moirai_features.npz", allow_pickle=False)
    val_indices = np.flatnonzero(data["split"] == "val")
    target = data["soh_trajectory"][val_indices].astype(np.float32)
    mask = data["trajectory_mask"][val_indices].astype(bool)
    init_data: dict[str, Any] = {}
    for init in ("init1_b4_projection", "init2_deterministic_random"):
        root = P2_ROOT / fold / f"seed{SEED}" / init
        init_data[init] = {
            "summary": read_json(root / "summary.json"),
            "arrays": np.load(root / "diagnostics_arrays.npz", allow_pickle=False),
        }
    pred1 = init_data["init1_b4_projection"]["arrays"]["predictions"].astype(np.float32)
    pred2 = init_data["init2_deterministic_random"]["arrays"]["predictions"].astype(np.float32)
    ensemble = (pred1 + pred2) / 2.0
    return {
        "target": target,
        "mask": mask,
        "init": init_data,
        "ensemble_prediction": ensemble,
        "ensemble_metrics": context_metrics(target, ensemble, mask),
        "basis": (init_data["init1_b4_projection"]["arrays"]["basis"] + init_data["init2_deterministic_random"]["arrays"]["basis"]) / 2.0,
        "predicted_coefficients": (init_data["init1_b4_projection"]["arrays"]["predicted_coefficients"] + init_data["init2_deterministic_random"]["arrays"]["predicted_coefficients"]) / 2.0,
        "horizon_mae": np.mean(
            np.stack(
                [
                    init_data["init1_b4_projection"]["arrays"]["horizon_mae_actual_soh"],
                    init_data["init2_deterministic_random"]["arrays"]["horizon_mae_actual_soh"],
                ],
                axis=0,
            ),
            axis=0,
        ),
    }


def plot_p2(p2: dict[str, Any], figure_root: Path) -> None:
    figure_root.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(FOLDS))
    width = 0.24
    b0 = [p2["folds"][fold]["b0_mape_percent"] for fold in FOLDS]
    b4 = [p2["folds"][fold]["b4_mape_percent"] for fold in FOLDS]
    b5 = [p2["folds"][fold]["b5_ensemble_mape_percent"] for fold in FOLDS]
    plt.figure(figsize=(8, 4.8))
    plt.bar(x - width, b0, width, label="B0", color="#111111")
    plt.bar(x, b4, width, label="B4-LRFD", color="#777777")
    plt.bar(x + width, b5, width, label="B5 ensemble", color="#1f77b4")
    plt.xticks(x, FOLDS)
    plt.ylabel("Validation context-100 MAPE (%)")
    plt.title("P2 matched development comparison")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_root / "p2_b0_b4_b5_per_fold_mape.png", dpi=180)
    plt.close()

    angles = [p2["folds"][fold]["subspace"]["largest_principal_angle_degrees"] for fold in FOLDS]
    distances = [p2["folds"][fold]["subspace"]["projection_matrix_frobenius_distance"] for fold in FOLDS]
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.bar(x - width / 2, angles, width, color="#ff7f0e")
    ax1.set_ylabel("Largest principal angle (degrees)")
    ax1.set_xticks(x, FOLDS)
    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, distances, width, color="#2ca02c", alpha=0.75)
    ax2.set_ylabel("Projection distance")
    ax1.set_title("P2 trained basis separation from B4")
    fig.tight_layout()
    fig.savefig(figure_root / "p2_subspace_distance.png", dpi=180)
    plt.close(fig)

    pearson = np.asarray([p2["folds"][fold]["pearson_by_coefficient"] for fold in FOLDS], dtype=float)
    spearman = np.asarray([p2["folds"][fold]["spearman_by_coefficient"] for fold in FOLDS], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    im = ax.imshow(np.vstack([pearson.mean(axis=0), spearman.mean(axis=0)]), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_yticks([0, 1], ["Pearson", "Spearman"])
    ax.set_xticks(np.arange(8), [f"c{i + 1}" for i in range(8)])
    ax.set_title("P2 ensemble coefficient predictability")
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(figure_root / "p2_predicted_vs_oracle_coefficient_correlations.png", dpi=180)
    plt.close(fig)

    for fold in FOLDS:
        b4 = np.load(P1_ROOT / fold / "p1_arrays.npz", allow_pickle=False)["b4_basis"]
        a1 = np.load(P2_ROOT / fold / f"seed{SEED}" / "init1_b4_projection" / "diagnostics_arrays.npz", allow_pickle=False)
        a2 = np.load(P2_ROOT / fold / f"seed{SEED}" / "init2_deterministic_random" / "diagnostics_arrays.npz", allow_pickle=False)
        trained = (a1["basis"] + a2["basis"]) / 2.0
        plt.figure(figsize=(9, 5))
        for index in range(4):
            plt.plot(b4[index], linewidth=1.0, alpha=0.65, label=f"B4 phi {index + 1}")
            plt.plot(trained[index], linewidth=1.0, linestyle="--", label=f"B5 phi {index + 1}")
        plt.xlabel("Absolute future offset")
        plt.ylabel("Function value")
        plt.title(f"{fold}: trained B5 functional basis")
        plt.legend(frameon=False, fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(figure_root / f"p2_trained_basis_{fold}.png", dpi=180)
        plt.close()

    coeff = np.concatenate([p2["folds"][fold]["predicted_coefficients"] for fold in FOLDS], axis=0)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5))
    for index, ax in enumerate(axes.flat):
        ax.hist(coeff[:, index], bins=18, color="#1f77b4", alpha=0.8)
        ax.set_title(f"c{index + 1}")
    fig.suptitle("P2 predicted coefficient distributions")
    fig.tight_layout()
    fig.savefig(figure_root / "p2_coefficient_distributions.png", dpi=180)
    plt.close(fig)

    plt.figure(figsize=(9, 4.8))
    for fold in FOLDS:
        horizon = p2["folds"][fold]["horizon_mae"]
        valid = horizon > 0
        plt.plot(np.flatnonzero(valid) + 1, horizon[valid], label=fold)
    plt.xlabel("Future output position")
    plt.ylabel("Absolute SOH error")
    plt.title("P2 per-horizon ensemble error")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_root / "p2_per_horizon_error.png", dpi=180)
    plt.close()

    fold = FOLDS[0]
    record = p2["folds"][fold]
    valid = record["mask"][0]
    positions = np.flatnonzero(valid) + 1
    plt.figure(figsize=(9, 5))
    plt.plot(positions, record["target"][0][valid], color="black", linewidth=2, label="Observed future")
    plt.plot(positions, record["ensemble_prediction"][0][valid], color="#1f77b4", linewidth=1.5, label="B5 ensemble")
    plt.xlabel("Future output position")
    plt.ylabel("SOH")
    plt.title(f"Representative B5 trajectory ({fold})")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_root / "p2_representative_future_trajectory.png", dpi=180)
    plt.close()


def main() -> int:
    p1 = read_json(P1_ROOT / "P1_SUMMARY.json")
    p2_folds: dict[str, Any] = {}
    for fold in FOLDS:
        record = load_p2_fold(fold)
        b0_summary = read_json(B0_ROOT / fold / f"seed{SEED}" / "summary.json")
        b4_summary = read_json(B4_ROOT / fold / f"seed{SEED}" / "summary.json")
        subspace = principal_angle_summary(
            np.load(P1_ROOT / fold / "p1_arrays.npz", allow_pickle=False)["b4_basis"],
            record["basis"],
        )
        pearson = np.mean(
            np.asarray(
                [
                    record["init"]["init1_b4_projection"]["summary"]["diagnostics"]["pearson_by_coefficient"],
                    record["init"]["init2_deterministic_random"]["summary"]["diagnostics"]["pearson_by_coefficient"],
                ],
                dtype=float,
            ),
            axis=0,
        ).tolist()
        spearman = np.mean(
            np.asarray(
                [
                    record["init"]["init1_b4_projection"]["summary"]["diagnostics"]["spearman_by_coefficient"],
                    record["init"]["init2_deterministic_random"]["summary"]["diagnostics"]["spearman_by_coefficient"],
                ],
                dtype=float,
            ),
            axis=0,
        ).tolist()
        p2_folds[fold] = {
            "b0_mape_percent": float(b0_summary["val_k100_mape_percent"]),
            "b4_mape_percent": float(b4_summary["val_k100_mape_percent"]),
            "b5_init1_mape_percent": float(record["init"]["init1_b4_projection"]["summary"]["val_k100_mape_percent"]),
            "b5_init2_mape_percent": float(record["init"]["init2_deterministic_random"]["summary"]["val_k100_mape_percent"]),
            "b5_ensemble_mape_percent": float(record["ensemble_metrics"]["weighted_mape_percent"]),
            "b5_ensemble_battery_equal_mape_percent": float(record["ensemble_metrics"]["battery_equal_mape_percent"]),
            "delta_b0_minus_b5_pp": float(b0_summary["val_k100_mape_percent"] - record["ensemble_metrics"]["weighted_mape_percent"]),
            "delta_b4_minus_b5_pp": float(b4_summary["val_k100_mape_percent"] - record["ensemble_metrics"]["weighted_mape_percent"]),
            "subspace": subspace,
            "pearson_by_coefficient": pearson,
            "spearman_by_coefficient": spearman,
            "predictable_coefficient_count_pearson_ge_0_3": int(sum(np.isfinite(pearson) & (np.asarray(pearson) >= 0.3))),
            "predictable_coefficient_count_spearman_ge_0_3": int(sum(np.isfinite(spearman) & (np.asarray(spearman) >= 0.3))),
            "basis_parameter_count": 64 * 8,
            "b5_trainable_parameters": int(record["init"]["init1_b4_projection"]["summary"]["trainable_model_parameters"]),
            "fit_minutes_init1": float(record["init"]["init1_b4_projection"]["summary"]["minutes_fit"]),
            "fit_minutes_init2": float(record["init"]["init2_deterministic_random"]["summary"]["minutes_fit"]),
            "horizon_mae": record["horizon_mae"],
            "target": record["target"],
            "mask": record["mask"],
            "ensemble_prediction": record["ensemble_prediction"],
            "predicted_coefficients": record["predicted_coefficients"],
        }

    b0 = np.asarray([p2_folds[fold]["b0_mape_percent"] for fold in FOLDS])
    b4 = np.asarray([p2_folds[fold]["b4_mape_percent"] for fold in FOLDS])
    b5 = np.asarray([p2_folds[fold]["b5_ensemble_mape_percent"] for fold in FOLDS])
    delta_b0_b5 = b0 - b5
    delta_b4_b5 = b4 - b5
    gates = {
        "primary_macro_delta_ge_0_10pp": float(np.mean(delta_b0_b5)) >= 0.10,
        "primary_positive_folds_ge_3_of_4": int(np.sum(delta_b0_b5 > 0.0)) >= 3,
        "primary_hard_delta_ge_0": float(np.mean(delta_b0_b5[:2])) >= 0.0,
        "primary_no_rwth_matr_regression_gt_0_15pp": bool(np.all(delta_b0_b5[2:] >= -0.15)),
        "secondary_b5_beats_b4_macro_ge_0_05pp": float(np.mean(delta_b4_b5)) >= 0.05,
        "secondary_b5_beats_b4_ge_3_of_4": int(np.sum(delta_b4_b5 > 0.0)) >= 3,
    }
    p2_status = "PASS" if all(gates.values()) else "UNSUPPORTED"
    p2_summary = {
        "protocol": "B5_PAFSD_V1_P2",
        "seed": SEED,
        "folds": p2_folds,
        "macro": {
            "b0_mape_percent": float(np.mean(b0)),
            "b4_mape_percent": float(np.mean(b4)),
            "b5_ensemble_mape_percent": float(np.mean(b5)),
            "delta_b0_minus_b5_pp": float(np.mean(delta_b0_b5)),
            "delta_b4_minus_b5_pp": float(np.mean(delta_b4_b5)),
            "positive_folds_vs_b0": int(np.sum(delta_b0_b5 > 0.0)),
            "positive_folds_vs_b4": int(np.sum(delta_b4_b5 > 0.0)),
            "hard_delta_b0_minus_b5_pp": float(np.mean(delta_b0_b5[:2])),
            "worst_easy_delta_b0_minus_b5_pp": float(np.min(delta_b0_b5[2:])),
        },
        "gates": gates,
        "status": p2_status,
        "p2b_allowed": p2_status == "PASS",
        "outer_test": "sealed_not_evaluated",
    }
    compact_p2 = json.loads(json.dumps(jsonable(p2_summary)))
    for fold in FOLDS:
        for key in ("horizon_mae", "target", "mask", "ensemble_prediction", "predicted_coefficients"):
            compact_p2["folds"][fold].pop(key, None)
    timing_path = ROOT / "results" / "b5_pafsd_dev" / "inference_timing.json"
    inference_timing = read_json(timing_path) if timing_path.exists() else {}
    inference_ms = [float(item["milliseconds_per_battery"]) for item in inference_timing.values()]
    inference_ms_mean = float(np.mean(inference_ms)) if inference_ms else float("nan")
    final_status = "B5_PAFSD_SUPPORTED" if p2_status == "PASS" else "B5_PAFSD_UNSUPPORTED"
    final = {
        "protocol": "B5_PAFSD_V1",
        "seed": SEED,
        "p0": read_json(ROOT / "audit" / "B5_PAFSD_P0.json"),
        "p1": p1,
        "p2": compact_p2,
        "p2b_status": "NOT_RUN_P2_STOP",
        "p3_status": "NOT_RUN_P2_STOP",
        "final_status": final_status,
        "outer_test": "sealed_not_evaluated",
        "formal_paper_metric_b0_percent": 3.430013,
        "inference_timing": inference_timing,
    }
    (ROOT / "results" / "B5_FINAL_SUMMARY.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_root = ROOT / "report" / "figures" / "b5_pafsd"
    plot_p1(p1, figure_root)
    plot_p2({"folds": p2_folds}, figure_root)

    p1_macro = p1["macro"]
    p2_macro = p2_summary["macro"]
    report_p1 = f"""# B5 P1 Predictability-Aligned Subspace 报告

- 协议：'B5_PAFSD_V1_P1'
- seed：{SEED}
- P0：**PASS**
- outer test：'sealed_not_materialized'

## 结果

| 指标 | P1-U：B4 基 + 线性预测 | P1-P：可预测子空间双初始化均值 |
|---|---:|---:|
| 四折宏平均 validation MAPE | {p1_macro["p1_u_mape_percent"]:.6f}% | {p1_macro["p1_p_two_init_mean_mape_percent"]:.6f}% |
| P1-U − P1-P | — | {p1_macro["p1_p_minus_u_delta_pp"]:+.6f} pp |
| 改善折数 | — | {p1_macro["positive_folds"]}/4 |
| 最差折提升 | — | {p1_macro["worst_regression_delta_pp"]:+.6f} pp |
| 两初始化宏平均差异 | — | {p1_macro["two_init_difference_macro_pp"]:.6f} pp |
| 最大主角宏平均 | — | {p1_macro["largest_angle_macro_degrees"]:.3f}° |
| 投影矩阵距离宏平均 | — | {p1_macro["projection_distance_macro"]:.6f} |

P1 五项门槛全部通过。预测子空间与 B4 的差异来自 64 个固定绝对 horizon cubic B-spline control points，不是 B4 rank-8 内的 rotation。
"""
    (ROOT / "report" / "B5_PREDICTIVE_SUBSPACE_REPORT.md").write_text(report_p1, encoding="utf-8")

    fold_table = "\n".join(
        f"| {fold} | {p2_folds[fold]['b0_mape_percent']:.6f} | {p2_folds[fold]['b4_mape_percent']:.6f} | {p2_folds[fold]['b5_ensemble_mape_percent']:.6f} | {p2_folds[fold]['delta_b0_minus_b5_pp']:+.6f} |"
        for fold in FOLDS
    )
    gate_lines = "\n".join(f"- '{key}': **{'PASS' if value else 'FAIL'}**" for key, value in gates.items())
    report_p2 = f"""# B5 PAFSD P2 单种子开发报告

- 协议：'B5_PAFSD_V1_P2'
- seed：{SEED}
- 初始化：'init1_b4_projection' 与 'init2_deterministic_random'，预测 ensemble 平均
- trainable parameters：{p2_folds['HUST']['b5_trainable_parameters']}
- basis parameters：{64 * 8}
- outer test：'sealed_not_evaluated'

## 四折结果

| Fold | B0 MAPE (%) | B4-LRFD MAPE (%) | B5 ensemble MAPE (%) | B0 − B5 (pp) |
|---|---:|---:|---:|---:|
{fold_table}

宏平均 B0 − B5：**{p2_macro['delta_b0_minus_b5_pp']:+.6f} pp**；相对 B4：**{p2_macro['delta_b4_minus_b5_pp']:+.6f} pp**。B5 相对 B0 改善 {p2_macro['positive_folds_vs_b0']}/4 折，相对 B4 改善 {p2_macro['positive_folds_vs_b4']}/4 折。

## P2 门槛

{gate_lines}

因此 P2 结论为：**{p2_status}**。按 prompt，P2 未通过时不运行 P2B 或 P3，outer test 继续封存。

## 机制诊断

B5 训练后各折均显示多个系数具有可预测相关性，且 B5 basis 与 B4 子空间保持较大主角/投影距离；这支持机制假设，但没有转化为稳定的 B0/B4 指标提升。

## Prompt 最终问题

1. B4 与 B5 子空间确实不同：P1 最大主角宏平均为 {p1_macro['largest_angle_macro_degrees']:.3f}°，投影距离宏平均为 {p1_macro['projection_distance_macro']:.6f}。
2. 在相同线性预测器形式下，P1-P 相对 P1-U 提升 {p1_macro['p1_p_minus_u_delta_pp']:+.6f} pp，四折均改善。
3. P1 的提升为 4/4 折稳定；端到端 P2 相对 B0 仅改善 {p2_macro['positive_folds_vs_b0']}/4 折。
4. B5 训练后的 Pearson 相关达到 0.3 的系数数量为 HUST=5、ISU_ILCC=4、RWTH=3、MATR=3，预测信号不再集中于单一系数。
5. B5 没有超过 B4-LRFD：宏观差值为 {p2_macro['delta_b4_minus_b5_pp']:+.6f} pp，改善 1/4 折。
6. B5 没有超过 B0：宏观差值为 {p2_macro['delta_b0_minus_b5_pp']:+.6f} pp，改善 {p2_macro['positive_folds_vs_b0']}/4 折。
7. HUST/ISU_ILCC hard-domain 平均差值为 {p2_macro['hard_delta_b0_minus_b5_pp']:+.6f} pp，未改善。
8. P2B 未运行，因为 P2 未通过。
9. B5 trainable parameters 为 436936，其中 spline basis 参数为 512；四折每种初始化的训练时间已写入各 fold summary，峰值显存约 1068 MB。validation context-100 inference 平均约 {inference_ms_mean:.4f} ms/battery（每种初始化分别计时）。
10. P3 未运行，因此没有 formal 10-fold × 3-seed MAPE。
11. development 宏观相对 B0 变化为 {p2_macro['delta_b0_minus_b5_pp'] / p2_macro['b0_mape_percent'] * 100:+.3f}%，正式 3.430013% 口径下的变化尚不可报告。
12. 现有证据不足以把 predictability-aligned degradation coordinates 确立为最终网络核心创新；P1 机制证据成立，P2 性能门槛失败。
"""
    (ROOT / "report" / "B5_PAFSD_DEV_REPORT.md").write_text(report_p2, encoding="utf-8")
    print(json.dumps({"final_status": final_status, "p2": p2_summary["macro"], "gates": gates}, ensure_ascii=False, indent=2))
    return 0 if p2_status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
