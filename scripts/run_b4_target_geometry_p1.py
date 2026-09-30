"""Run B4 P1 future-residual target-geometry audit.

Only source-train targets fit the absolute-offset basis.  Source-validation
future labels are used only for explicitly labelled oracle diagnostics.  The
script never creates a test split object or evaluates outer test labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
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
from src.analysis.target_geometry.geometry_metrics import (  # noqa: E402
    HMAX,
    K,
    RANKS,
    evaluate_rank_grid,
    fit_masked_basis,
    fit_oracle_coefficients,
    load_fold_arrays,
    reconstruct,
    trajectory_metrics,
)
from src.analysis.target_geometry.normalized_life_pca import run_normalized_life_audit  # noqa: E402
from src.analysis.target_geometry.polynomial_controls import (  # noqa: E402
    coefficient_structure,
    deployment_soh_controls,
    polynomial_oracle_controls,
)


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
PROTOCOL = "B4_TARGET_GEOMETRY_V1_P1"
PROMPT_PATH = ROOT / "reports" / "b4_target_geometry" / "B4_Target_Geometry_LRFD_Experiment_Prompt.md"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", default=str(FEATURE_ROOT))
    parser.add_argument("--output-root", default=str(ROOT / "results" / "b4_target_geometry"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--deterministic-strict", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int, strict: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items() if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")


def write_battery_rows(path: Path, fold_data: Any, rank8_reconstructed: np.ndarray, rank8_coefficients: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["battery_index", "oracle_rank8_mape_percent", "oracle_rank8_mae", "oracle_rank8_rmse", "oracle_rank8_residual_mae", "oracle_rank8_residual_rmse", "valid_future_points"])
        val_residual = fold_data.residual[fold_data.val_indices]
        val_mask = fold_data.future_mask[fold_data.val_indices]
        val_target = fold_data.trajectory[fold_data.val_indices]
        val_anchor = fold_data.anchor[fold_data.val_indices]
        val_prediction = val_anchor[:, None] + rank8_reconstructed
        for battery, target, prediction, valid in zip(fold_data.val_indices, val_target, val_prediction, val_mask):
            metric = trajectory_metrics(target[None, :], prediction[None, :], valid[None, :])
            writer.writerow([int(battery), metric["mape"], metric["mae"], metric["rmse"], metric["residual_mae"], metric["residual_rmse"], int(valid.sum())])


def make_plots(output_root: Path, aggregate: dict[str, Any], representative: dict[str, Any]) -> None:
    figure_root = ROOT / "report" / "figures" / "b4_target_geometry"
    figure_root.mkdir(parents=True, exist_ok=True)
    ranks = np.asarray(RANKS)
    fold_colors = {fold: color for fold, color in zip(FOLDS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"))}

    plt.figure(figsize=(8, 5))
    for fold in FOLDS:
        row = aggregate["folds"][fold]
        plt.plot(ranks, [row["ranks"][str(rank)]["train_evr"]["weighted_evr"] for rank in ranks], "o-", color=fold_colors[fold], alpha=0.55, label=f"{fold} train")
        plt.plot(ranks, [row["ranks"][str(rank)]["validation_evr"]["weighted_evr"] for rank in ranks], "s--", color=fold_colors[fold], label=f"{fold} val")
    plt.axhline(0.97, color="black", linestyle=":", linewidth=1, label="Gate A macro threshold")
    plt.xscale("symlog", linthresh=1)
    plt.xlabel("Rank")
    plt.ylabel("Weighted EVR")
    plt.title("B4 masked residual cumulative EVR")
    plt.legend(frameon=False, fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(figure_root / "cumulative_evr_vs_rank.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for fold in FOLDS:
        row = aggregate["folds"][fold]
        plt.plot(ranks, [row["ranks"][str(rank)]["validation_oracle_mape_percent"] for rank in ranks], "o-", color=fold_colors[fold], label=fold)
    plt.axhline(0.75, color="black", linestyle=":", linewidth=1, label="Gate B macro threshold")
    plt.xlabel("Rank")
    plt.ylabel("Oracle validation future MAPE (%)")
    plt.title("Oracle reconstruction MAPE versus rank")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_root / "oracle_reconstruction_mape_vs_rank.png", dpi=180)
    plt.close()

    x = np.arange(1, representative["true"].shape[0] + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(x, representative["true"], color="black", linewidth=2, label="true SOH")
    for rank, color in zip((1, 3, 5, 8, 16), ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")):
        plt.plot(x, representative[f"rank{rank}"], linewidth=1.2, color=color, label=f"rank {rank}")
    plt.xlabel("Future output position")
    plt.ylabel("SOH")
    plt.title("Representative rank reconstructions")
    plt.legend(frameon=False, ncol=3)
    plt.tight_layout()
    plt.savefig(figure_root / "representative_rank_reconstruction.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5))
    basis = representative["basis"]
    basis_x = np.arange(basis.shape[1])
    for index in range(min(8, basis.shape[0])):
        plt.plot(basis_x, basis[index], linewidth=1.1, label=f"phi {index + 1}")
    plt.xlabel("Absolute output position")
    plt.ylabel("Basis value")
    plt.title("Source-train learned rank-8 residual basis")
    plt.legend(frameon=False, ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(figure_root / "learned_basis_functions.png", dpi=180)
    plt.close()

    macro_controls = aggregate["macro_controls"]
    names = ["rank8", "C1 linear", "C2 quadratic", "C3 cubic"]
    values = [macro_controls["rank8_rmse"], macro_controls["C1_rmse"], macro_controls["C2_rmse"], macro_controls["C3_rmse"]]
    plt.figure(figsize=(7, 4.5))
    plt.bar(names, values, color=("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"))
    plt.ylabel("Validation oracle RMSE")
    plt.title("Learned rank-8 versus generic smooth controls")
    plt.tight_layout()
    plt.savefig(figure_root / "rank8_vs_polynomial_controls.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for fold in FOLDS:
        row = aggregate["folds"][fold]["normalized_life"]["ranks"]
        xs = np.asarray([1, 2, 3, 5, 8, 16])
        ys = [row[str(rank)]["validation_reconstruction_evr"] for rank in xs]
        plt.plot(xs, ys, "o-", color=fold_colors[fold], label=fold)
    plt.axhline(0.95, color="black", linestyle=":", linewidth=1, label="Gate E")
    plt.xlabel("Normalized-life PCA rank")
    plt.ylabel("Validation reconstruction EVR")
    plt.title("Descriptive normalized-life PCA EVR")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_root / "normalized_life_pca_evr.png", dpi=180)
    plt.close()

    names = ["B0", "S0 persistence", "S1 linear", "S2 quadratic"]
    controls = aggregate["macro_sanity_mape"]
    values = [controls["B0"], controls["S0_PERSISTENCE"], controls["S1_RECENT_LINEAR"], controls["S2_RECENT_QUADRATIC"]]
    plt.figure(figsize=(8, 4.5))
    plt.bar(names, values, color=("#111111", "#7f7f7f", "#17becf", "#bcbd22"))
    plt.ylabel("Validation context-100 MAPE (%)")
    plt.title("Deployment-valid SOH-only controls versus B0")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(figure_root / "sanity_controls_vs_b0.png", dpi=180)
    plt.close()


def main() -> int:
    args = parse_args()
    if args.seed != SEED:
        raise SystemExit("B4 P1 locks seed=2024")
    set_seed(args.seed, args.deterministic_strict)
    feature_root = Path(args.feature_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(PROMPT_PATH)
    aggregate: dict[str, Any] = {"protocol": PROTOCOL, "seed": SEED, "folds": {}, "prompt_sha256": sha256(PROMPT_PATH), "hmax": HMAX, "k": K, "ranks": list(RANKS)}
    representative: dict[str, Any] | None = None
    for fold in FOLDS:
        feature_path = feature_root / fold / "features" / "moirai_features.npz"
        fold_data = load_fold_arrays(fold, feature_path)
        fold_root = output_root / fold
        fold_root.mkdir(parents=True, exist_ok=True)
        train_residual = fold_data.residual[fold_data.train_indices]
        train_mask = fold_data.future_mask[fold_data.train_indices]
        fit = fit_masked_basis(train_residual, train_mask, max_rank=max(RANKS), seed=SEED)
        np.save(fold_root / "mean_residual.npy", fit["mean_residual"])
        np.save(fold_root / "basis_rank32.npy", fit["basis"])
        write_json(
            fold_root / "basis_fit_manifest.json",
            {
                "protocol": PROTOCOL,
                "fold": fold,
                "seed": SEED,
                "basis_shape": list(fit["basis"].shape),
                "mean_shape": list(fit["mean_residual"].shape),
                "fit_scope": "source_train_only",
                "train_battery_count": int(len(fold_data.train_indices)),
                "validation_battery_count": int(len(fold_data.val_indices)),
                "test_materialized": False,
                "future_mask_first_valid_index_min": int(np.min([np.flatnonzero(row)[0] for row in fold_data.future_mask])),
                "basis_sha256": sha256(fold_root / "basis_rank32.npy"),
                "mean_residual_sha256": sha256(fold_root / "mean_residual.npy"),
                "fit_algorithm": fit["algorithm"],
                "source_feature_sha256": sha256(feature_path),
            },
        )
        rank_eval = evaluate_rank_grid(fold_data, fit)
        np.savez_compressed(
            fold_root / "rank8_coefficients.npz",
            train_coefficients=rank_eval["train_coefficients"],
            validation_oracle_coefficients=rank_eval["validation_oracle_coefficients"],
        )
        rank8_coeff = rank_eval["validation_oracle_coefficients"]
        rank8_rec = rank_eval["rank8_validation_reconstructed"]
        write_battery_rows(fold_root / "rank8_oracle_per_battery.csv", fold_data, rank8_rec, rank8_coeff)
        normalized = run_normalized_life_audit(fold_data.residual, fold_data.future_mask, fold_data.train_indices, fold_data.val_indices)
        np.savez_compressed(fold_root / "normalized_life_pca.npz", mean=normalized["mean"], components=normalized["components"])
        polynomial = polynomial_oracle_controls(
            fold_data.residual[fold_data.val_indices],
            fold_data.trajectory[fold_data.val_indices],
            fold_data.future_mask[fold_data.val_indices],
            fold_data.anchor[fold_data.val_indices],
        )
        sanity = deployment_soh_controls(
            fold_data.soh_input[fold_data.val_indices],
            fold_data.trajectory[fold_data.val_indices],
            fold_data.future_mask[fold_data.val_indices],
            fold_data.anchor[fold_data.val_indices],
        )
        structure = coefficient_structure(rank_eval["train_coefficients"], rank_eval["validation_oracle_coefficients"])
        b0_summary_path = B0_ROOT / fold / f"seed{SEED}" / "summary.json"
        b0_summary = json.loads(b0_summary_path.read_text(encoding="utf-8"))
        summary = {
            "protocol": PROTOCOL,
            "fold": fold,
            "seed": SEED,
            "source_train_only_basis": True,
            "validation_oracle_scope": "ORACLE_TARGET_SPACE_ONLY_VALIDATION_FUTURE_LABELS_USED_FOR_COEFFICIENT_FIT_NOT_A_DEPLOYMENT_MODEL",
            "normalized_life_scope": normalized["scope"],
            "ranks": rank_eval["ranks"],
            "normalized_life": {key: value for key, value in normalized.items() if key not in ("mean", "components")},
            "polynomial_controls": polynomial,
            "deployment_sanity_controls": sanity,
            "coefficient_structure": structure,
            "b0_val_context100_mape_percent": b0_summary["val_k100_mape_percent"],
            "source_train_count": int(len(fold_data.train_indices)),
            "source_validation_count": int(len(fold_data.val_indices)),
            "outer_test": "sealed_not_materialized",
        }
        write_json(fold_root / "summary.json", summary)
        aggregate["folds"][fold] = summary
        if representative is None:
            representative = {"true": fold_data.trajectory[fold_data.val_indices[0], fold_data.future_mask[fold_data.val_indices[0]]], "basis": fit["basis"][:8]}
            for rank in (1, 3, 5, 8, 16):
                phi = fit["basis"][:rank]
                coeff = fit_oracle_coefficients(fold_data.residual[fold_data.val_indices[:1]], fold_data.future_mask[fold_data.val_indices[:1]], fit["mean_residual"], phi)
                reconstructed = fold_data.anchor[fold_data.val_indices[0]] + reconstruct(fit["mean_residual"], phi, coeff)[0]
                representative[f"rank{rank}"] = reconstructed[fold_data.future_mask[fold_data.val_indices[0]]]

    macro_rank8_evr = float(np.mean([aggregate["folds"][fold]["ranks"]["8"]["validation_evr"]["weighted_evr"] for fold in FOLDS]))
    fold_rank8_evr = [float(aggregate["folds"][fold]["ranks"]["8"]["validation_evr"]["weighted_evr"]) for fold in FOLDS]
    macro_rank8_mape = float(np.mean([aggregate["folds"][fold]["ranks"]["8"]["validation_oracle_mape_percent"] for fold in FOLDS]))
    fold_rank8_mape = [float(aggregate["folds"][fold]["ranks"]["8"]["validation_oracle_mape_percent"]) for fold in FOLDS]
    macro_rank5_evr = float(np.mean([aggregate["folds"][fold]["ranks"]["5"]["validation_evr"]["weighted_evr"] for fold in FOLDS]))
    macro_rank8_rank5_gain = float(np.mean([aggregate["folds"][fold]["ranks"]["8"]["validation_evr"]["weighted_evr"] - aggregate["folds"][fold]["ranks"]["5"]["validation_evr"]["weighted_evr"] for fold in FOLDS]))
    macro_rank8_rmse = float(np.mean([aggregate["folds"][fold]["ranks"]["8"]["validation_oracle_rmse"] for fold in FOLDS]))
    macro_cubic_rmse = float(np.mean([aggregate["folds"][fold]["polynomial_controls"]["controls"]["C3"]["rmse_battery_equal"] for fold in FOLDS]))
    macro_controls = {
        "rank8_rmse": macro_rank8_rmse,
        "C1_rmse": float(np.mean([aggregate["folds"][fold]["polynomial_controls"]["controls"]["C1"]["rmse_battery_equal"] for fold in FOLDS])),
        "C2_rmse": float(np.mean([aggregate["folds"][fold]["polynomial_controls"]["controls"]["C2"]["rmse_battery_equal"] for fold in FOLDS])),
        "C3_rmse": macro_cubic_rmse,
    }
    macro_sanity_mape = {"B0": float(np.mean([aggregate["folds"][fold]["b0_val_context100_mape_percent"] for fold in FOLDS]))}
    for name in ("S0_PERSISTENCE", "S1_RECENT_LINEAR", "S2_RECENT_QUADRATIC"):
        macro_sanity_mape[name] = float(np.mean([aggregate["folds"][fold]["deployment_sanity_controls"]["controls"][name]["battery_equal_mape"] for fold in FOLDS]))
    normalized_rank5_evr = float(np.mean([aggregate["folds"][fold]["normalized_life"]["ranks"]["5"]["validation_reconstruction_evr"] for fold in FOLDS]))
    gates = {
        "A_rank8_low_dimensionality": macro_rank8_evr >= 0.97 and sum(value >= 0.95 for value in fold_rank8_evr) >= 3,
        "B_rank8_capacity_sufficient": macro_rank8_mape <= 0.75 and all(value <= 1.0 for value in fold_rank8_mape),
        "C_low_rank_already_enough": macro_rank5_evr >= 0.93 or macro_rank8_rank5_gain <= 0.04,
        "D_learned_basis_beats_cubic_by_15_percent": (macro_cubic_rmse - macro_rank8_rmse) / max(macro_cubic_rmse, 1e-12) >= 0.15,
        "E_normalized_life_rank5_evr": normalized_rank5_evr >= 0.95,
    }
    passed = int(sum(gates.values()))
    status = "SUPPORTED" if passed >= 3 else ("INCONCLUSIVE" if passed == 2 else "UNSUPPORTED")
    aggregate.update(
        {
            "macro": {
                "rank8_validation_weighted_evr": macro_rank8_evr,
                "rank8_validation_oracle_mape_percent": macro_rank8_mape,
                "rank5_validation_weighted_evr": macro_rank5_evr,
                "rank8_minus_rank5_evr_gain": macro_rank8_rank5_gain,
                "rank8_validation_oracle_rmse": macro_rank8_rmse,
                "cubic_validation_oracle_rmse": macro_cubic_rmse,
                "normalized_life_rank5_validation_evr": normalized_rank5_evr,
            },
            "gates": gates,
            "gates_passed": passed,
            "target_geometry_status": status,
            "macro_controls": macro_controls,
            "macro_sanity_mape": macro_sanity_mape,
            "p2_allowed": status == "SUPPORTED",
            "outer_test": "sealed_not_materialized",
        }
    )
    write_json(output_root / "P1_SUMMARY.json", aggregate)
    if representative is None:
        raise RuntimeError("no representative validation battery")
    make_plots(output_root, aggregate, representative)
    print(json.dumps({"status": status, "gates_passed": passed, "gates": gates, "macro": aggregate["macro"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
