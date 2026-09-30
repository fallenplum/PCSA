"""Run B5 P1 predictive subspace audit on the four development folds.

Only source-train future residuals are passed to the predictive factorization.
Validation future labels are consumed after fitting for metrics and oracle
coefficient diagnostics. No outer-test object is created or evaluated.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.predictive_subspace.predictive_factorization import (
    CONTROL_POINTS,
    HMAX,
    K,
    PREDICTIVE_LR,
    PREDICTIVE_STEPS,
    RANK,
    RIDGE,
    coefficient_diagnostics,
    extract_b0_prefix_embeddings,
    fit_predictive_subspace,
    predict_coefficients,
    ridge_predictor,
    score_predictions,
    sha256,
    summarize_subspace,
)
from src.analysis.target_geometry.geometry_metrics import fit_coefficients, load_fold_arrays, trajectory_metrics


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
PROTOCOL = "B5_PAFSD_V1_P1"
PROMPT_PATH = ROOT / "reports" / "b5_predictive_subspace" / "B5_Predictability_Aligned_Functional_Decoder_Prompt.md"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
B4_ROOT = ROOT / "results" / "b4_target_geometry"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", default=str(FEATURE_ROOT))
    parser.add_argument("--output-root", default=str(ROOT / "results" / "b5_predictive_subspace"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--deterministic-strict", action="store_true")
    return parser.parse_args()


def configure_deterministic_strict() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")


def per_battery_rows(
    target: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    battery_indices: np.ndarray,
    method: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for battery, true_row, pred_row, valid in zip(battery_indices, target, prediction, mask):
        points = valid.astype(bool)
        denominator = np.maximum(true_row[points] * 0.2 + 0.8, 0.01)
        mape = 100.0 * np.mean(np.abs((pred_row[points] - true_row[points]) * 0.2) / denominator)
        rows.append(
            {
                "battery_index": int(battery),
                "method": method,
                "mape_percent": float(mape),
                "valid_points": int(points.sum()),
            }
        )
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["battery_index", "method", "mape_percent", "valid_points"],
        )
        writer.writeheader()
        writer.writerows(rows)


def metrics_only(score: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in score["metrics"].items()
        if isinstance(value, (float, int, np.floating, np.integer))
    }


def run_fold(
    fold: str,
    feature_root: Path,
    output_root: Path,
    seed: int,
    device: str,
    embedding_batch_size: int,
) -> dict[str, Any]:
    fold_start = time.perf_counter()
    feature_path = feature_root / fold / "features" / "moirai_features.npz"
    fold_data = load_fold_arrays(fold, feature_path)
    train_idx = fold_data.train_indices
    val_idx = fold_data.val_indices
    source_rows = np.concatenate([train_idx, val_idx])
    checkpoint_path = B0_ROOT / fold / f"seed{seed}" / "best_model.pt"

    embeddings_path = output_root / fold / "b0_prefix_embeddings.npz"
    if embeddings_path.exists():
        cache = np.load(embeddings_path, allow_pickle=False)
        embeddings = cache["embeddings"].astype(np.float32)
        if embeddings.shape != (source_rows.size, 128):
            raise ValueError(f"cached embedding shape mismatch for {fold}: {embeddings.shape}")
        embedding_source = "reused_verified_source_train_validation_cache"
    else:
        embeddings = extract_b0_prefix_embeddings(
            feature_path,
            checkpoint_path,
            source_rows,
            batch_size=embedding_batch_size,
            device=device,
        )
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            embeddings_path,
            source_rows=source_rows,
            embeddings=embeddings,
        )
        embedding_source = "fresh_b0_checkpoint_extraction"

    h_train = embeddings[: len(train_idx)]
    h_val = embeddings[len(train_idx) :]
    train_residual = fold_data.residual[train_idx].astype(np.float32)
    train_mask = fold_data.future_mask[train_idx]
    val_residual = fold_data.residual[val_idx].astype(np.float32)
    val_mask = fold_data.future_mask[val_idx]
    val_trajectory = fold_data.trajectory[val_idx].astype(np.float32)
    val_anchor = fold_data.anchor[val_idx].astype(np.float32)

    mean_path = B4_ROOT / fold / "mean_residual.npy"
    b4_basis_path = B4_ROOT / fold / "basis.npy"
    mean_residual = np.load(mean_path).astype(np.float32)
    b4_basis = np.load(b4_basis_path).astype(np.float32)
    if b4_basis.shape != (RANK, HMAX) or mean_residual.shape != (HMAX,):
        raise ValueError(f"B4 source basis has unexpected shape for {fold}")

    # P1-U: fixed B4 basis and the same linear predictor form.
    b4_train_coeff = fit_coefficients(
        train_residual,
        train_mask,
        mean_residual,
        b4_basis,
        ridge=1e-4,
    ).astype(np.float32)
    p1u_weight, p1u_bias = ridge_predictor(h_train, b4_train_coeff, ridge=RIDGE)
    p1u_coeff = predict_coefficients(h_val, p1u_weight, p1u_bias)
    p1u_score = score_predictions(
        val_residual,
        val_trajectory,
        val_mask,
        val_anchor,
        mean_residual,
        b4_basis,
        p1u_coeff,
    )

    init_results: dict[str, dict[str, Any]] = {}
    for init_index, init_name in enumerate(
        ("init1_b4_projection", "init2_deterministic_random")
    ):
        set_seed(seed + init_index)
        result = fit_predictive_subspace(
            h_train,
            train_residual,
            train_mask,
            mean_residual,
            b4_basis,
            init_name=init_name,
            seed=seed + 97,
            device=device,
        )
        val_coeff = predict_coefficients(
            h_val,
            result["weight"],
            result["bias"],
        )
        score = score_predictions(
            val_residual,
            val_trajectory,
            val_mask,
            val_anchor,
            mean_residual,
            result["basis"],
            val_coeff,
        )
        diagnostics = coefficient_diagnostics(
            val_coeff,
            val_residual,
            val_mask,
            mean_residual,
            result["basis"],
        )
        result["val_coefficients"] = val_coeff
        result["val_prediction"] = score["prediction"]
        result["val_metrics"] = score["metrics"]
        result["coefficient_diagnostics"] = diagnostics
        result["subspace"] = summarize_subspace(b4_basis, result["basis"])
        init_results[init_name] = result

    init1 = init_results["init1_b4_projection"]
    init2 = init_results["init2_deterministic_random"]
    mean_prediction = ((init1["val_prediction"] + init2["val_prediction"]) / 2.0).astype(np.float32)
    mean_coefficients = ((init1["val_coefficients"] + init2["val_coefficients"]) / 2.0).astype(np.float32)
    mean_metrics = trajectory_metrics(val_trajectory, mean_prediction, val_mask)
    mean_basis = ((init1["basis"] + init2["basis"]) / 2.0).astype(np.float32)
    init_difference = abs(
        float(init1["val_metrics"]["battery_equal_mape"])
        - float(init2["val_metrics"]["battery_equal_mape"])
    )
    subspace_mean = summarize_subspace(b4_basis, mean_basis)

    fold_output = output_root / fold
    fold_output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        fold_output / "p1_arrays.npz",
        source_rows=source_rows,
        train_rows=train_idx,
        validation_rows=val_idx,
        h_train=h_train,
        h_validation=h_val,
        b4_basis=b4_basis,
        mean_residual=mean_residual,
        p1u_validation_coefficients=p1u_coeff,
        p1u_validation_prediction=p1u_score["prediction"],
        init1_basis=init1["basis"],
        init1_controls=init1["controls"],
        init1_validation_coefficients=init1["val_coefficients"],
        init1_validation_prediction=init1["val_prediction"],
        init2_basis=init2["basis"],
        init2_controls=init2["controls"],
        init2_validation_coefficients=init2["val_coefficients"],
        init2_validation_prediction=init2["val_prediction"],
        mean_validation_coefficients=mean_coefficients,
        mean_validation_prediction=mean_prediction,
    )
    write_rows(
        fold_output / "per_battery_validation_mape.csv",
        per_battery_rows(
            val_trajectory,
            p1u_score["prediction"],
            val_mask,
            val_idx,
            "P1-U_B4_basis_linear",
        )
        + per_battery_rows(
            val_trajectory,
            init1["val_prediction"],
            val_mask,
            val_idx,
            "P1-P_init1",
        )
        + per_battery_rows(
            val_trajectory,
            init2["val_prediction"],
            val_mask,
            val_idx,
            "P1-P_init2",
        )
        + per_battery_rows(
            val_trajectory,
            mean_prediction,
            val_mask,
            val_idx,
            "P1-P_two_init_mean",
        ),
    )
    summary = {
        "protocol": PROTOCOL,
        "fold": fold,
        "seed": seed,
        "k": K,
        "hmax": HMAX,
        "rank": RANK,
        "control_points": CONTROL_POINTS,
        "fit_scope": "source_train_only",
        "validation_future_label_scope": "metrics_and_oracle_coefficient_diagnostics_only_after_fit",
        "outer_test": "sealed_not_materialized",
        "feature_path": str(feature_path),
        "feature_sha256": sha256(feature_path),
        "b0_checkpoint_path": str(checkpoint_path),
        "b0_checkpoint_sha256": sha256(checkpoint_path),
        "b4_basis_sha256": sha256(b4_basis_path),
        "embedding_source": embedding_source,
        "train_count": int(len(train_idx)),
        "validation_count": int(len(val_idx)),
        "p1_u": {
            "metrics": metrics_only(p1u_score),
            "ridge": RIDGE,
            "predictor_weight_shape": list(p1u_weight.shape),
        },
        "p1_p": {
            "init1_b4_projection": {
                "metrics": jsonable(init1["val_metrics"]),
                "best_loss": init1["best_loss"],
                "subspace": init1["subspace"],
                "coefficient_diagnostics": jsonable(
                    {
                        key: value
                        for key, value in init1["coefficient_diagnostics"].items()
                        if key != "oracle_coefficients"
                    }
                ),
                "history": init1["history"],
            },
            "init2_deterministic_random": {
                "metrics": jsonable(init2["val_metrics"]),
                "best_loss": init2["best_loss"],
                "subspace": init2["subspace"],
                "coefficient_diagnostics": jsonable(
                    {
                        key: value
                        for key, value in init2["coefficient_diagnostics"].items()
                        if key != "oracle_coefficients"
                    }
                ),
                "history": init2["history"],
            },
            "two_init_mean": {
                "metrics": jsonable(mean_metrics),
                "subspace": subspace_mean,
            },
            "two_init_difference_pp": init_difference,
        },
        "elapsed_seconds": time.perf_counter() - fold_start,
    }
    write_json(fold_output / "summary.json", summary)
    print(
        json.dumps(
            {
                "fold": fold,
                "p1_u_mape": summary["p1_u"]["metrics"]["battery_equal_mape"],
                "p1_p_mean_mape": summary["p1_p"]["two_init_mean"]["metrics"]["battery_equal_mape"],
                "init_difference_pp": init_difference,
                "seconds": summary["elapsed_seconds"],
            },
            ensure_ascii=False,
        )
    )
    return summary


def main() -> int:
    args = parse_args()
    if args.seed != SEED:
        raise SystemExit("B5 P1 locks seed=2024")
    if args.deterministic_strict:
        configure_deterministic_strict()
    set_seed(args.seed)
    feature_root = Path(args.feature_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate: dict[str, Any] = {
        "protocol": PROTOCOL,
        "seed": SEED,
        "folds": {},
        "prompt_sha256": sha256(PROMPT_PATH),
        "outer_test": "sealed_not_materialized",
    }
    for fold in FOLDS:
        aggregate["folds"][fold] = run_fold(
            fold,
            feature_root,
            output_root,
            SEED,
            args.device,
            args.embedding_batch_size,
        )

    p1_u = np.asarray(
        [
            aggregate["folds"][fold]["p1_u"]["metrics"]["battery_equal_mape"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    p1_p1 = np.asarray(
        [
            aggregate["folds"][fold]["p1_p"]["init1_b4_projection"]["metrics"]["battery_equal_mape"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    p1_p2 = np.asarray(
        [
            aggregate["folds"][fold]["p1_p"]["init2_deterministic_random"]["metrics"]["battery_equal_mape"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    p1_pm = np.asarray(
        [
            aggregate["folds"][fold]["p1_p"]["two_init_mean"]["metrics"]["battery_equal_mape"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    delta = p1_u - p1_pm
    init_difference = np.asarray(
        [
            aggregate["folds"][fold]["p1_p"]["two_init_difference_pp"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    largest_angle = np.asarray(
        [
            aggregate["folds"][fold]["p1_p"]["two_init_mean"]["subspace"]["largest_principal_angle_degrees"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    projection_distance = np.asarray(
        [
            aggregate["folds"][fold]["p1_p"]["two_init_mean"]["subspace"]["projection_matrix_frobenius_distance"]
            for fold in FOLDS
        ],
        dtype=float,
    )
    gates = {
        "p1_p_beats_p1_u_macro_ge_0_10pp": float(np.mean(delta)) >= 0.10,
        "p1_p_improves_at_least_3_of_4_folds": int(np.sum(delta > 0.0)) >= 3,
        "no_fold_regresses_by_more_than_0_15pp": float(np.min(delta)) >= -0.15,
        "two_init_difference_le_0_20pp": bool(np.all(init_difference <= 0.20)),
        "meaningful_subspace_realignment": float(np.mean(largest_angle)) >= 10.0
        or float(np.mean(projection_distance)) >= 0.20,
    }
    passed = int(sum(gates.values()))
    status = "PASS" if all(gates.values()) else "FAIL_STOP"
    aggregate.update(
        {
            "macro": {
                "p1_u_mape_percent": float(np.mean(p1_u)),
                "p1_p_init1_mape_percent": float(np.mean(p1_p1)),
                "p1_p_init2_mape_percent": float(np.mean(p1_p2)),
                "p1_p_two_init_mean_mape_percent": float(np.mean(p1_pm)),
                "p1_p_minus_u_delta_pp": float(np.mean(delta)),
                "positive_folds": int(np.sum(delta > 0.0)),
                "worst_regression_delta_pp": float(np.min(delta)),
                "two_init_difference_macro_pp": float(np.mean(init_difference)),
                "largest_angle_macro_degrees": float(np.mean(largest_angle)),
                "projection_distance_macro": float(np.mean(projection_distance)),
            },
            "fold_metrics": {
                fold: {
                    "p1_u_mape_percent": float(p1_u[i]),
                    "p1_p_init1_mape_percent": float(p1_p1[i]),
                    "p1_p_init2_mape_percent": float(p1_p2[i]),
                    "p1_p_two_init_mean_mape_percent": float(p1_pm[i]),
                    "delta_p1_u_minus_p1_p_pp": float(delta[i]),
                    "two_init_difference_pp": float(init_difference[i]),
                    "largest_angle_degrees": float(largest_angle[i]),
                    "projection_distance": float(projection_distance[i]),
                }
                for i, fold in enumerate(FOLDS)
            },
            "gates": gates,
            "gates_passed": passed,
            "status": status,
            "p2_allowed": status == "PASS",
        }
    )
    write_json(output_root / "P1_SUMMARY.json", aggregate)
    print(
        json.dumps(
            {"status": status, "gates": gates, "macro": aggregate["macro"]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
