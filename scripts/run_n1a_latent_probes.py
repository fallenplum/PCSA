"""Fit source-train-only post-hoc probes on N1A pooled/history latents."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, read_json, sha256, write_json


VARIANTS = ("N1A-V0_FULL", "N1A-V1_SOH_ONLY", "N1A-V4_SOH_RAW")
FOLDS = tuple(read_json(ROOT / "configs/N1_CANDIDATE_CONFIG.json")["development_folds"])
SEED = 2024
CONTEXT = 100
HORIZON = 5000


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pooled(history: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weights = mask.astype(np.float32)[..., None]
    return (history * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1.0, None)


def early_slope(soh: np.ndarray) -> np.ndarray:
    x = np.arange(soh.shape[1], dtype=np.float64)
    xc = x - x.mean()
    denom = float(np.square(xc).sum())
    return ((soh - soh.mean(axis=1, keepdims=True)) * xc[None, :]).sum(axis=1) / denom


def interpolate_future(target: np.ndarray, mask: np.ndarray, positions: np.ndarray) -> np.ndarray:
    values = np.empty((target.shape[0], len(positions)), dtype=np.float64)
    for i in range(target.shape[0]):
        valid = np.flatnonzero(mask[i] & (np.arange(target.shape[1]) >= CONTEXT))
        if not len(valid):
            values[i] = np.nan
            continue
        x = valid.astype(np.float64)
        y = target[i, valid].astype(np.float64)
        values[i] = np.interp(positions.astype(np.float64), x, y, left=y[0], right=y[-1])
    return values


def fit_pca(train_targets: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(train_targets, axis=0)
    filled = np.where(np.isfinite(train_targets), train_targets, mean[None, :])
    centered = filled - mean[None, :]
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    n = min(n_components, vt.shape[0])
    components = vt[:n]
    variance = np.square(singular)
    ratio = variance[:n] / max(float(variance.sum()), 1e-12)
    return mean, components, ratio


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    xs = (x - mean) / std
    design = np.concatenate([np.ones((xs.shape[0], 1)), xs], axis=1)
    penalty = np.eye(design.shape[1], dtype=np.float64) * alpha
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return beta, mean, std


def ridge_predict(x: np.ndarray, beta: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    xs = (x - mean) / std
    return np.concatenate([np.ones((xs.shape[0], 1)), xs], axis=1) @ beta


def metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    err = pred - target
    sst = float(np.square(target - target.mean()).sum())
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(np.square(err).mean())), "r2": float(1.0 - np.square(err).sum() / sst) if sst > 1e-12 else float("nan")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    args = parser.parse_args()
    if args.seed != SEED:
        raise SystemExit("N1A latent probes are locked to the single primary seed 2024")
    root = ROOT / "results/n1a_latent_probes"
    summary: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"status": "RUNNING", "protocol": "N1A_POSTHOC_LATENT_PROBES", "seed": args.seed, "folds": list(args.folds), "variants": list(VARIANTS), "fit_scope": "source-train latent only; source-validation evaluation only", "backpropagation": False, "targets": ["q_K", "early_q_slope", "eol_index", "future_trajectory_pca"], "outer_test_accessed": False}
    for variant in VARIANTS:
        for fold in args.folds:
            rep_path = ROOT / "results/n1a_input_attribution" / variant / fold / f"seed{args.seed}" / "latent_representation.npz"
            if not rep_path.is_file():
                raise FileNotFoundError(rep_path)
            with np.load(rep_path, allow_pickle=False) as rep:
                train_h = rep["train_history"].astype(np.float64)
                val_h = rep["val_history"].astype(np.float64)
                train_mask = rep["train_cycle_mask"].astype(bool)
                val_mask = rep["val_cycle_mask"].astype(bool)
                train_x = pooled(train_h, train_mask)
                val_x = pooled(val_h, val_mask)
                train_q = rep["train_soh_prefix"].astype(np.float64)
                val_q = rep["val_soh_prefix"].astype(np.float64)
                train_y_base = {"q_K": train_q[:, -1], "early_q_slope": early_slope(train_q), "eol_index": rep["train_eol_index"].astype(np.float64)}
                val_y_base = {"q_K": val_q[:, -1], "early_q_slope": early_slope(val_q), "eol_index": rep["val_eol_index"].astype(np.float64)}
                positions = np.linspace(CONTEXT, HORIZON - 1, 32, dtype=np.int64)
                train_future = interpolate_future(rep["train_target"].astype(np.float64), rep["train_target_mask"].astype(bool), positions)
                val_future = interpolate_future(rep["val_target"].astype(np.float64), rep["val_target_mask"].astype(bool), positions)
                pca_mean, pca_components, explained = fit_pca(train_future, n_components=3)
                train_future_filled = np.where(np.isfinite(train_future), train_future, pca_mean[None, :])
                val_future_filled = np.where(np.isfinite(val_future), val_future, pca_mean[None, :])
                train_y_base["future_trajectory_pca"] = (train_future_filled - pca_mean[None, :]) @ pca_components.T
                val_y_base["future_trajectory_pca"] = (val_future_filled - pca_mean[None, :]) @ pca_components.T
            for target_name in ("q_K", "early_q_slope", "eol_index", "future_trajectory_pca"):
                beta, x_mean, x_std = ridge_fit(train_x, np.asarray(train_y_base[target_name], dtype=np.float64))
                pred = ridge_predict(val_x, beta, x_mean, x_std)
                target = np.asarray(val_y_base[target_name], dtype=np.float64)
                if target.ndim == 1:
                    result = metrics(pred, target)
                    summary.append({"variant": variant, "fold": fold, "target": target_name, "component": "scalar", "explained_variance_ratio": "", **result, "train_count": len(train_x), "val_count": len(val_x), "outer_test_accessed": False})
                    for i, value in enumerate(pred):
                        predictions.append({"variant": variant, "fold": fold, "target": target_name, "component": "scalar", "row": i, "prediction": float(value), "truth": float(target[i])})
                else:
                    for component in range(target.shape[1]):
                        result = metrics(pred[:, component], target[:, component])
                        summary.append({"variant": variant, "fold": fold, "target": target_name, "component": f"PC{component + 1}", "explained_variance_ratio": float(explained[component]), **result, "train_count": len(train_x), "val_count": len(val_x), "outer_test_accessed": False})
                        for i, value in enumerate(pred[:, component]):
                            predictions.append({"variant": variant, "fold": fold, "target": target_name, "component": f"PC{component + 1}", "row": i, "prediction": float(value), "truth": float(target[i, component])})
            write_json(root / f"{variant}_{fold}_manifest.json", {"status": "COMPLETE", "variant": variant, "fold": fold, "seed": args.seed, "representation_sha256": sha256(rep_path), "pca_positions": positions.tolist(), "pca_explained_variance_ratio": explained.tolist(), "fit_scope": "source-train only", "outer_test_accessed": False})
    write_csv(root / "probe_summary.csv", summary)
    write_csv(root / "probe_predictions.csv", predictions)
    manifest.update({"status": "COMPLETE", "summary_rows": len(summary), "prediction_rows": len(predictions)})
    write_json(root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
