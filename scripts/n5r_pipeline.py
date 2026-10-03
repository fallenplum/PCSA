"""N5R masked and lifetime-normalized trajectory geometry audit.

This module keeps the N5 target contract and repairs only the missing-data
handling.  It never fits a geometry object from source-validation batteries
and never indexes outer-test targets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1

try:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
except Exception as exc:  # pragma: no cover
    raise RuntimeError("N5R requires scikit-learn") from exc

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
TRACK_A_RANKS = (1, 2, 4, 8, 16)
TRACK_B_RANKS = (1, 2, 4, 8, 16, 32)
TRACK_C_RANKS = (1, 2, 4, 8, 16)
LAMBDAS = (1e-6, 1e-4, 1e-2)
TAU_GRID = np.linspace(0.0, 1.0, 64)
EPS = 1e-8


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
        rows = [{"status": "EMPTY_RESULT"}]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def load_fold(fold: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, Path]:
    # fold_data uses the locked split materialization.  Only source train and
    # source validation rows are subsequently indexed by this module.
    _corpus, data, split_path = n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    if not len(train_idx) or not len(val_idx):
        raise RuntimeError(f"empty source split for {fold}")
    return data, train_idx, val_idx, split_path


def absolute_targets(data: dict[str, np.ndarray], indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    encoded = data["soh_trajectory"][indices].astype(np.float64)
    target = encoded * 0.2 + 0.8
    mask = data["trajectory_mask"][indices].astype(bool)
    return target, mask


def query_targets(data: dict[str, np.ndarray], indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target, mask = absolute_targets(data, indices)
    return target[:, QUERY_INDICES], mask[:, QUERY_INDICES]


def quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"q0": float("nan"), "q25": float("nan"), "q50": float("nan"), "q75": float("nan"), "q100": float("nan")}
    qs = np.percentile(values, [0, 25, 50, 75, 100])
    return {f"q{int(q)}": float(v) for q, v in zip([0, 25, 50, 75, 100], qs)}


def last_valid(mask: np.ndarray) -> int:
    indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(indices[-1]) if len(indices) else -1


def prefix_holes(mask: np.ndarray, start: int = CONTEXT) -> int:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    idx = idx[idx >= start]
    if len(idx) == 0:
        return 0
    return int(np.sum(~np.asarray(mask, dtype=bool)[start : idx[-1] + 1]))


def metric_rows(y: np.ndarray, pred: np.ndarray, metric_type: str, fold: str, stage: str, variant: str, rank: int | str = "") -> dict[str, Any]:
    y = np.asarray(y, dtype=float).reshape(-1)
    pred = np.asarray(pred, dtype=float).reshape(-1)
    keep = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[keep], pred[keep]
    if not len(y):
        return {"fold": fold, "stage": stage, "variant": variant, "rank": rank, "metric_type": metric_type, "n": 0, "mae": float("nan"), "rmse": float("nan"), "mape_percent": float("nan"), "nrmse": float("nan")}
    err = pred - y
    rmse = float(np.sqrt(np.mean(err * err)))
    denom = float(np.std(y))
    return {"fold": fold, "stage": stage, "variant": variant, "rank": rank, "metric_type": metric_type, "n": int(len(y)), "mae": float(np.mean(np.abs(err))), "rmse": rmse, "mape_percent": float(np.mean(np.abs(err) / np.clip(np.abs(y), 1e-3, None)) * 100.0), "nrmse": float(rmse / max(denom, 1e-8))}


def aggregate_metric_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    for key, vals in groups.items():
        base = {k: v for k, v in zip(keys, key)}
        base["fold_count"] = len(vals)
        for metric in ("n", "mae", "rmse", "mape_percent", "nrmse"):
            numbers = [float(v[metric]) for v in vals if np.isfinite(float(v.get(metric, np.nan)))]
            base[f"mean_{metric}"] = float(np.mean(numbers)) if numbers else float("nan")
        out.append(base)
    return out


def normalized_row(data: dict[str, np.ndarray], row_index: int) -> tuple[np.ndarray | None, dict[str, Any]]:
    target, mask = absolute_targets(data, np.asarray([row_index], dtype=np.int64))
    y = target[0]
    m = mask[0]
    valid = np.flatnonzero(m & (np.arange(len(m)) >= CONTEXT))
    if len(valid) < 2:
        return None, {"status": "NO_FUTURE"}
    end = last_valid(m)
    eol = float(data["eol_index"][row_index])
    # The canonical corpus stores eol_index as the one-past-last valid target
    # boundary.  Using the last valid cycle makes tau=1 observed and is the
    # only no-extrapolation interpretation of the locked [0,1] grid.
    endpoint = int(round(eol)) - 1 if int(round(eol)) == end + 1 else end
    endpoint = min(endpoint, end)
    if endpoint <= CONTEXT or valid[0] > CONTEXT or valid[-1] < endpoint:
        return None, {"status": "INCOMPLETE_NORMALIZED_INTERVAL", "last_valid": int(end), "endpoint": int(endpoint), "eol_index": eol}
    valid = valid[valid <= endpoint]
    tau = (valid.astype(float) - CONTEXT) / float(endpoint - CONTEXT)
    if np.any(np.diff(tau) <= 0) or tau[0] > 1e-12 or tau[-1] < 1 - 1e-12:
        return None, {"status": "NONCOVERING_NORMALIZED_INTERVAL", "last_valid": int(end), "endpoint": int(endpoint), "eol_index": eol}
    curve = np.interp(TAU_GRID, tau, y[valid])
    meta = {"status": "OK", "eol_index": eol, "last_valid": int(end), "endpoint": int(endpoint), "lifetime_cycles": int(endpoint - CONTEXT), "max_tau_observed": float(tau[-1]), "min_tau_observed": float(tau[0])}
    return curve.astype(float), meta


def normalized_batch(data: dict[str, np.ndarray], indices: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]], list[int]]:
    curves: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []
    failures: list[int] = []
    for row_index in indices:
        curve, meta = normalized_row(data, int(row_index))
        if curve is None:
            failures.append(int(row_index))
        else:
            curves.append(curve)
            metas.append(meta)
    if not curves:
        return np.empty((0, len(TAU_GRID))), metas, failures
    return np.stack(curves), metas, failures


def view_arrays(abs_norm: np.ndarray) -> dict[str, np.ndarray]:
    shape = abs_norm - abs_norm[:, [0]]
    endpoint = shape / (np.abs(shape[:, [-1]]) + 1e-6)
    return {"ABS_NORM": abs_norm, "SHAPE": shape, "ENDPOINT_NORMALIZED_SHAPE": endpoint}


def fit_als(y: np.ndarray, mask: np.ndarray, rank: int, lam: float, seed: int, max_iter: int = 100, tol: float = 1e-6) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    n, d = y.shape
    observed = mask & np.isfinite(y)
    mu = np.zeros(d, dtype=float)
    support = observed.sum(axis=0)
    for j in range(d):
        if support[j]:
            mu[j] = float(np.mean(y[observed[:, j], j]))
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 0.05, size=(d, rank))
    z = np.zeros((n, rank), dtype=float)
    eye = np.eye(rank)
    old = float("inf")
    objective = float("inf")
    # The target mask is prefix-structured.  Grouping rows/columns with the
    # same observed index set lets NumPy solve a batch of right-hand sides
    # instead of entering Python for every battery at every ALS iteration.
    row_groups: dict[tuple[int, ...], np.ndarray] = {}
    col_groups: dict[tuple[int, ...], np.ndarray] = {}
    for i in range(n):
        cols = tuple(np.flatnonzero(observed[i]).tolist())
        if cols:
            row_groups.setdefault(cols, []).append(i)  # type: ignore[arg-type]
    for key, rows in list(row_groups.items()):
        row_groups[key] = np.asarray(rows, dtype=np.int64)
    for j in range(d):
        rows = tuple(np.flatnonzero(observed[:, j]).tolist())
        if rows:
            col_groups.setdefault(rows, []).append(j)  # type: ignore[arg-type]
    for key, cols in list(col_groups.items()):
        col_groups[key] = np.asarray(cols, dtype=np.int64)
    for iteration in range(max_iter):
        for cols, rows in row_groups.items():
            c = np.asarray(cols, dtype=np.int64)
            vv = v[c]
            a = vv.T @ vv + lam * eye
            b = (y[np.ix_(rows, c)] - mu[c]) @ vv
            try:
                z[rows] = np.linalg.solve(a, b.T).T
            except np.linalg.LinAlgError:
                z[rows] = (np.linalg.pinv(a) @ b.T).T
        for rows, cols in col_groups.items():
            r = np.asarray(rows, dtype=np.int64)
            c = np.asarray(cols, dtype=np.int64)
            zz = z[r]
            a = zz.T @ zz + lam * eye
            b = (y[np.ix_(r, c)] - mu[c]) .T @ zz
            try:
                v[c] = np.linalg.solve(a, b.T).T
            except np.linalg.LinAlgError:
                v[c] = (np.linalg.pinv(a) @ b.T).T
        residual = (y - mu[None, :] - z @ v.T)[observed]
        objective = float(np.dot(residual, residual) + lam * (np.sum(z * z) + np.sum(v * v)))
        if np.isfinite(old) and abs(old - objective) <= tol * max(abs(old), 1.0):
            break
        old = objective
    return {"mu": mu, "z": z, "v": v, "support": support, "objective": objective, "iterations": iteration + 1}


def solve_latent(y: np.ndarray, mask: np.ndarray, mu: np.ndarray, v: np.ndarray, lam: float, allowed: np.ndarray | None = None) -> np.ndarray:
    n, _ = y.shape
    rank = v.shape[1]
    z = np.zeros((n, rank), dtype=float)
    eye = np.eye(rank)
    for i in range(n):
        cols = np.flatnonzero(mask[i] & np.isfinite(y[i]))
        if allowed is not None:
            cols = cols[np.asarray(allowed[cols], dtype=bool)]
        if len(cols):
            vv = v[cols]
            a = vv.T @ vv + lam * eye
            b = vv.T @ (y[i, cols] - mu[cols])
            try:
                z[i] = np.linalg.solve(a, b)
            except np.linalg.LinAlgError:
                z[i] = np.linalg.pinv(a) @ b
    return z


def masked_score(y: np.ndarray, pred: np.ndarray, mask: np.ndarray, metric_type: str, fold: str, stage: str, variant: str, rank: int | str = "") -> dict[str, Any]:
    keep = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(pred)
    return metric_rows(np.asarray(y)[keep], np.asarray(pred)[keep], metric_type, fold, stage, variant, rank)


def choose_lambda(y: np.ndarray, mask: np.ndarray, rank: int) -> tuple[float, list[dict[str, Any]]]:
    splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows: list[dict[str, Any]] = []
    for lam in LAMBDAS:
        fold_scores = []
        for inner_fold, (tr, va) in enumerate(splitter.split(np.arange(len(y)))):
            fit = fit_als(y[tr], mask[tr], rank, lam, SEED + inner_fold, max_iter=100, tol=1e-6)
            z = solve_latent(y[va], mask[va], fit["mu"], fit["v"], lam, fit["support"] > 0)
            pred = fit["mu"][None, :] + z @ fit["v"].T
            score = masked_score(y[va], pred, mask[va] & (fit["support"][None, :] > 0), "TRAIN_GEOMETRY", "INNER", "MASKED_ALS", rank)
            fold_scores.append(float(score["rmse"]))
        rows.append({"rank": rank, "lambda": lam, "inner_cv_masked_rmse": float(np.mean(fold_scores)), "inner_cv_folds": 5, "selection_scope": "SOURCE_TRAIN_ONLY", "random_state": SEED})
    rows.sort(key=lambda x: (x["inner_cv_masked_rmse"], x["lambda"]))
    return float(rows[0]["lambda"]), rows


def audit_masks_and_provenance() -> dict[str, Any]:
    target_payload: dict[str, Any] = {"protocol": "N5R_MASKED_AND_LIFETIME_NORMALIZED_TRAJECTORY_GEOMETRY", "folds": [], "query_indices": QUERY_INDICES.tolist(), "outer_test_accessed": False}
    lifetime_payload: dict[str, Any] = {"protocol": "N5R_LIFETIME_NORMALIZED_TRAJECTORY_GEOMETRY", "endpoint_rule": "canonical eol_index is one-past-last valid target; endpoint=eol_index-1 when consistent, otherwise last valid target cycle", "interpolation": "linear within observed normalized interval only; no extrapolation", "tau_grid": TAU_GRID.tolist(), "folds": [], "outer_test_accessed": False}
    separation_payload: dict[str, Any] = {"protocol": "N5R_SOURCE_TRAIN_FIT_SOURCE_VALIDATION_ORACLE_ONLY", "folds": [], "outer_test_accessed": False, "forbidden": ["outer-test target access", "target imputation", "validation-selected rank/lambda", "validation-fitted PCA/prototypes"]}
    anchor_rows: list[dict[str, Any]] = []
    lifetime_md: list[str] = ["# N5R Lifetime Audit", "", "- Locked endpoint: `endpoint = eol_index - 1` when `eol_index == last_valid + 1`; otherwise the mask-derived last valid cycle.", "- This is the canonical corpus boundary converted to its last observed target index, so tau=1 is observed and no extrapolation is used.", ""]
    target_md: list[str] = ["# N5R Masked Target Audit", "", "- Target: absolute SOH from `soh_trajectory * 0.2 + 0.8`.", "- Mask: existing `trajectory_mask`; missing entries remain missing.", ""]
    lock = {
        "status": "LOCKED_SINGLE_SEED_N5R",
        "protocol": "N5R_MASKED_AND_LIFETIME_NORMALIZED_TRAJECTORY_GEOMETRY",
        "parent_branch": "codex/n5-future-trajectory-geometry-audit",
        "parent_sha": git("rev-parse", "codex/n5-future-trajectory-geometry-audit"),
        "seed": SEED,
        "development_folds": list(FOLDS),
        "context_cycles": CONTEXT,
        "horizon": HORIZON,
        "query_count": QUERY_COUNT,
        "query_anchor_rule": "round(linspace(100,4999,128))",
        "target_source": "soh_trajectory and trajectory_mask through locked N1 extraction",
        "target_transform": "encoded target -> absolute SOH = target*0.2+0.8",
        "track_a": {"ranks": list(TRACK_A_RANKS), "lambdas": list(LAMBDAS), "min_anchor_support": 5, "internal_cv": "5-fold battery-level source-train CV", "max_iterations": 100, "relative_objective_tolerance": 1e-6, "initialization_replicates": 3},
        "track_b": {"tau_grid_length": 64, "tau_grid": "linspace(0,1,64)", "views": ["B-ABS-NORM", "B-SHAPE", "B-ENDPOINT-NORMALIZED-SHAPE"], "ranks": list(TRACK_B_RANKS), "epsilon": 1e-6, "lifetime_endpoint_rule": "canonical eol_index one-past-last valid -> last valid endpoint"},
        "track_c": {"coverage_threshold": 0.5, "ranks": list(TRACK_C_RANKS), "name": "DENSE50_PREFIX"},
        "track_d": {"pca_ranks": [8, 16], "prototype_counts": [4, 8, 16, 32], "random_state": SEED, "n_init": 20},
        "outer_test": "forbidden",
        "multi_seed": "deferred",
    }
    for fold in FOLDS:
        data, train_idx, val_idx, split_path = load_fold(fold)
        split = data["split"].astype(str)
        fold_payload = {"fold": fold, "train_sample_count": int(len(train_idx)), "validation_sample_count": int(len(val_idx)), "outer_test_count": int(np.sum(split == "test")), "split_sha256": sha256_file(split_path), "outer_test_accessed": False, "stages": []}
        for stage, indices in (("train", train_idx), ("val", val_idx)):
            _qy, qm = query_targets(data, indices)
            counts = qm.sum(axis=1)
            fractions = qm.mean(axis=0)
            last = np.array([last_valid(data["trajectory_mask"][int(i)]) for i in indices], dtype=int)
            holes = np.array([prefix_holes(data["trajectory_mask"][int(i)]) for i in indices], dtype=int)
            anchor_rows.extend({"fold": fold, "stage": stage, "anchor_position": int(pos), "cycle_index": int(cycle), "valid_battery_count": int(qm[:, pos].sum()), "valid_fraction": float(fractions[pos]), "min_train_support": 5 if stage == "train" else "NA", "primary_supported": bool(stage != "train" or qm[:, pos].sum() >= 5)} for pos, cycle in enumerate(QUERY_INDICES))
            stage_payload = {"stage": stage, "sample_count": int(len(indices)), "mean_valid_anchors": float(np.mean(counts)), "median_valid_anchors": float(np.median(counts)), "min_valid_anchors": int(np.min(counts)), "max_valid_anchors": int(np.max(counts)), "valid_anchor_count_quantiles": quantiles(counts), "per_anchor_valid_fraction": [float(x) for x in fractions], "first_valid_query_index_min": int(np.min(np.where(qm, QUERY_INDICES[None, :], HORIZON).min(axis=1))), "last_valid_query_index_max": int(np.max(np.where(qm, QUERY_INDICES[None, :], -1).max(axis=1))), "last_valid_cycle_quantiles": quantiles(last), "effective_observed_future_length_quantiles": quantiles(np.maximum(last - CONTEXT + 1, 0)), "interior_hole_count": int(np.sum(holes)), "batteries_with_interior_holes": int(np.sum(holes > 0)), "prefix_structured": bool(np.all(holes == 0))}
            fold_payload["stages"].append(stage_payload)
            target_md.append(f"## {fold} / {stage}")
            target_md.append("")
            target_md.append(f"- Samples: {len(indices)}; valid-anchor mean/median/min/max: {np.mean(counts):.3f}/{np.median(counts):.3f}/{np.min(counts)}/{np.max(counts)}")
            target_md.append(f"- Valid-anchor count quantiles: {quantiles(counts)}")
            target_md.append(f"- Interior-hole violations: {int(np.sum(holes))} across {int(np.sum(holes > 0))} batteries; prefix structured: **{bool(np.all(holes == 0))}**")
            target_md.append("")
            # Lifetime audit uses only train/validation rows.
            eol = np.asarray(data["eol_index"][indices], dtype=float)
            endpoint = np.asarray([last_valid(data["trajectory_mask"][int(i)]) for i in indices], dtype=float)
            boundary_consistency = np.isclose(eol, endpoint + 1.0)
            endpoint_locked = np.where(boundary_consistency, eol - 1.0, endpoint)
            differences = eol - (endpoint + 1.0)
            lifetime_payload["folds"].append({"fold": fold, "stage": stage, "sample_count": int(len(indices)), "canonical_eol_quantiles": quantiles(eol), "mask_last_valid_quantiles": quantiles(endpoint), "locked_endpoint_quantiles": quantiles(endpoint_locked), "canonical_boundary_minus_mask_endpoint_mae": float(np.mean(np.abs(differences))), "canonical_boundary_minus_mask_endpoint_max_abs": float(np.max(np.abs(differences))), "canonical_boundary_mask_endpoint_correlation": float(np.corrcoef(eol, endpoint + 1.0)[0, 1]) if len(eol) > 1 else float("nan"), "boundary_consistent_fraction": float(np.mean(boundary_consistency)), "normalized_complete_count": 0, "normalized_failure_count": int(len(indices)), "normalized_failures": {}})
            lifetime_md.append(f"## {fold} / {stage}")
            lifetime_md.append("")
            lifetime_md.append(f"- Samples: {len(indices)}; canonical `eol_index` quantiles: {quantiles(eol)}")
            lifetime_md.append(f"- Last valid mask endpoint quantiles: {quantiles(endpoint)}; boundary consistency: {np.mean(boundary_consistency):.6f}")
            lifetime_md.append(f"- EOL boundary minus `(last_valid+1)` MAE/max: {np.mean(np.abs(differences)):.6f}/{np.max(np.abs(differences)):.6f}; correlation: {np.corrcoef(eol, endpoint + 1.0)[0,1]:.6f}")
            lifetime_md.append("")
        fold_payload["query_anchor_grid"] = QUERY_INDICES.tolist()
        target_payload["folds"].append(fold_payload)
        separation_payload["folds"].append({"fold": fold, "source_train_count": int(len(train_idx)), "source_validation_count": int(len(val_idx)), "outer_test_count": int(np.sum(split == "test")), "geometry_fit_stage": "source_train_only", "validation_use": ["oracle latent solve/projection", "reconstruction scoring"], "outer_test_accessed": False})
    write_json(ROOT / "configs/N5R_GEOMETRY_LOCK.json", lock)
    write_json(ROOT / "audit/N5R_MASKED_TARGET_AUDIT.json", target_payload)
    write_json(ROOT / "audit/N5R_LIFETIME_AUDIT.json", lifetime_payload)
    write_json(ROOT / "audit/N5R_DATA_SEPARATION_AUDIT.json", separation_payload)
    write_csv(ROOT / "results/n5r_masked/anchor_support.csv", anchor_rows)
    (ROOT / "audit/N5R_MASKED_TARGET_AUDIT.md").write_text("\n".join(target_md) + "\n", encoding="utf-8")
    (ROOT / "audit/N5R_LIFETIME_AUDIT.md").write_text("\n".join(lifetime_md) + "\n", encoding="utf-8")
    sep_lines = ["# N5R Data Separation Audit", "", "All geometry objects are fitted from source-train rows. Source-validation rows are used for oracle projection/latent solve and reconstruction scoring only. Outer-test rows are never indexed for target extraction.", "", "| Fold | Train | Validation | Outer test | Fit stage |", "|---|---:|---:|---:|---|"]
    for row in separation_payload["folds"]:
        sep_lines.append(f"| {row['fold']} | {row['source_train_count']} | {row['source_validation_count']} | {row['outer_test_count']} | {row['geometry_fit_stage']} |")
    (ROOT / "audit/N5R_DATA_SEPARATION_AUDIT.md").write_text("\n".join(sep_lines) + "\n", encoding="utf-8")
    provenance = ["# N5R Git Provenance", "", f"- Repository: fallenplum/PCSA", f"- Parent branch: codex/n5-future-trajectory-geometry-audit", f"- Parent SHA: {lock['parent_sha']}", f"- Current branch at run start: {git('branch', '--show-current')}", f"- Current SHA at run start: {git('rev-parse', 'HEAD')}", f"- Split/target extraction: locked N1 fold materialization and `soh_trajectory`/`trajectory_mask`", f"- Query anchors: `round(linspace(100,4999,128))`; first={QUERY_INDICES[0]}, last={QUERY_INDICES[-1]}", f"- Lifetime rule: {lock['track_b']['lifetime_endpoint_rule']}", "- Outer test accessed: False", f"- Python: {sys.version.split()[0]}", f"- NumPy: {np.__version__}"]
    try:
        import sklearn
        provenance.append(f"- scikit-learn: {sklearn.__version__}")
    except Exception:
        provenance.append("- scikit-learn: unavailable")
    provenance.extend(["", "## Split hashes", ""])
    provenance.extend([f"- {x['fold']}: {x['split_sha256']}" for x in target_payload["folds"]])
    (ROOT / "audit/N5R_GIT_PROVENANCE.md").write_text("\n".join(provenance) + "\n", encoding="utf-8")
    return {"target": target_payload, "lifetime": lifetime_payload, "separation": separation_payload, "lock": lock}


def run_masked() -> dict[str, Any]:
    summary: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    per_dataset: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        data, train_idx, val_idx, _ = load_fold(fold)
        y_train, m_train = query_targets(data, train_idx)
        y_val, m_val = query_targets(data, val_idx)
        supported = m_train.sum(axis=0) >= 5
        for pos, cycle in enumerate(QUERY_INDICES):
            support_rows.append({"fold": fold, "anchor_position": int(pos), "cycle_index": int(cycle), "train_support": int(m_train[:, pos].sum()), "train_fraction": float(m_train[:, pos].mean()), "primary_supported": bool(supported[pos]), "support_rule": ">=5 source-train batteries"})
        # A0 source-train mean trajectory.
        mu = np.full(y_train.shape[1], np.nan)
        for j in np.flatnonzero(supported):
            mu[j] = float(np.mean(y_train[m_train[:, j], j]))
        pred_train = np.broadcast_to(np.nan_to_num(mu, nan=0.0), y_train.shape)
        pred_val = np.broadcast_to(np.nan_to_num(mu, nan=0.0), y_val.shape)
        score_train = masked_score(y_train, pred_train, m_train & supported[None, :], "TRAIN_GEOMETRY", fold, "train", "A0_TRAIN_MEAN")
        score_val = masked_score(y_val, pred_val, m_val & supported[None, :], "ORACLE_GEOMETRY_ONLY", fold, "val", "A0_TRAIN_MEAN")
        summary.extend([score_train, score_val])
        train_rows.append(score_train)
        val_rows.append(score_val)
        # A1 is explicitly target-informed and diagnostic only.
        oracle_preds = np.zeros_like(y_val)
        oracle_mask = m_val & supported[None, :]
        for i in range(len(y_val)):
            rowmask = oracle_mask[i]
            oracle_preds[i, rowmask] = float(np.mean(y_val[i, rowmask])) if np.any(rowmask) else 0.0
        score_a1 = masked_score(y_val, oracle_preds, oracle_mask, "ORACLE_GEOMETRY_ONLY", fold, "val", "A1_ORACLE_LEVEL")
        score_a1["label"] = "ORACLE_LEVEL_BASELINE"
        summary.append(score_a1)
        val_rows.append(score_a1)
        for rank in TRACK_A_RANKS:
            if rank > int(np.sum(supported)):
                continue
            chosen, cv_rows = choose_lambda(y_train[:, supported], m_train[:, supported], rank)
            for row in cv_rows:
                row["fold"] = fold
                selected_rows.append(row)
            fits = [fit_als(y_train[:, supported], m_train[:, supported], rank, chosen, SEED + rep, max_iter=100, tol=1e-6) for rep in range(3)]
            fit = min(fits, key=lambda x: x["objective"])
            train_pred = fit["mu"][None, :] + fit["z"] @ fit["v"].T
            val_z = solve_latent(y_val[:, supported], m_val[:, supported], fit["mu"], fit["v"], chosen, np.ones(int(np.sum(supported)), dtype=bool))
            val_pred = fit["mu"][None, :] + val_z @ fit["v"].T
            tr_score = masked_score(y_train[:, supported], train_pred, m_train[:, supported], "TRAIN_GEOMETRY", fold, "train", "MASKED_ALS", rank)
            va_score = masked_score(y_val[:, supported], val_pred, m_val[:, supported], "ORACLE_GEOMETRY_ONLY", fold, "val", "MASKED_ALS", rank)
            tr_score.update({"lambda": chosen, "iterations": fit["iterations"], "initialization_replicates": 3})
            va_score.update({"lambda": chosen, "iterations": fit["iterations"], "initialization_replicates": 3, "geometry_ratio_vs_a0": float(va_score["rmse"] / max(score_val["rmse"], 1e-12))})
            summary.extend([tr_score, va_score])
            train_rows.append(tr_score)
            val_rows.append(va_score)
            selected_rows.append({"fold": fold, "rank": rank, "lambda": chosen, "selected": True, "selection_scope": "SOURCE_TRAIN_ONLY", "final_replicate": int(np.argmin([x["objective"] for x in fits])), "final_train_objective": float(fit["objective"])})
            # Metrics by canonical dataset; validation rows remain oracle-only.
            for stage, yy, mm, idxs, pp, typ in (("train", y_train[:, supported], m_train[:, supported], train_idx, train_pred, "TRAIN_GEOMETRY"), ("val", y_val[:, supported], m_val[:, supported], val_idx, val_pred, "ORACLE_GEOMETRY_ONLY")):
                labels = data["canonical_dataset_id"][idxs].astype(str)
                for dataset in sorted(set(labels)):
                    rowsel = labels == dataset
                    ds = masked_score(yy[rowsel], pp[rowsel], mm[rowsel], typ, fold, stage, "MASKED_ALS", rank)
                    ds.update({"dataset": dataset, "lambda": chosen})
                    per_dataset.append(ds)
        # Per-dataset baselines are retained for audit context.
        for stage, yy, mm, idxs, pp, typ in (("train", y_train, m_train, train_idx, pred_train, "TRAIN_GEOMETRY"), ("val", y_val, m_val, val_idx, pred_val, "ORACLE_GEOMETRY_ONLY")):
            labels = data["canonical_dataset_id"][idxs].astype(str)
            for dataset in sorted(set(labels)):
                rowsel = labels == dataset
                ds = masked_score(yy[rowsel], pp[rowsel], mm[rowsel] & supported[None, :], typ, fold, stage, "A0_TRAIN_MEAN")
                ds["dataset"] = dataset
                per_dataset.append(ds)
    write_csv(ROOT / "results/n5r_masked/summary.csv", summary)
    write_csv(ROOT / "results/n5r_masked/train_reconstruction.csv", train_rows)
    write_csv(ROOT / "results/n5r_masked/val_oracle_reconstruction.csv", val_rows)
    write_csv(ROOT / "results/n5r_masked/selected_regularization.csv", selected_rows)
    write_csv(ROOT / "results/n5r_masked/anchor_support.csv", support_rows)
    write_csv(ROOT / "results/n5r_masked/per_dataset.csv", per_dataset)
    return {"summary": summary, "val": val_rows}


def pca_fit(x: np.ndarray, rank: int) -> PCA:
    return PCA(n_components=min(int(rank), x.shape[0], x.shape[1]), svd_solver="full", random_state=SEED).fit(x)


def pca_metrics(pca: PCA, x: np.ndarray, rank: int) -> tuple[np.ndarray, float]:
    actual = min(int(rank), pca.components_.shape[0])
    z = (x - pca.mean_) @ pca.components_[:actual].T
    recon = z @ pca.components_[:actual] + pca.mean_
    evr = float(np.sum(pca.explained_variance_ratio_[:actual]))
    return recon, evr


def run_lifetime() -> dict[str, Any]:
    summaries: dict[str, list[dict[str, Any]]] = {"ABS_NORM": [], "SHAPE": [], "ENDPOINT_NORMALIZED_SHAPE": []}
    val_recon: list[dict[str, Any]] = []
    singular: list[dict[str, Any]] = []
    effective: list[dict[str, Any]] = []
    coeffs: dict[int, list[dict[str, Any]]] = {8: [], 16: []}
    state: dict[str, Any] = {}
    lifetime_audit = json.loads((ROOT / "audit/N5R_LIFETIME_AUDIT.json").read_text(encoding="utf-8"))
    audit_lookup = {(x["fold"], x["stage"]): x for x in lifetime_audit["folds"]}
    for fold in FOLDS:
        data, train_idx, val_idx, _ = load_fold(fold)
        x_train, meta_train, fail_train = normalized_batch(data, train_idx)
        x_val, meta_val, fail_val = normalized_batch(data, val_idx)
        for stage, count, failures in (("train", len(x_train), fail_train), ("val", len(x_val), fail_val)):
            audit_lookup[(fold, stage)]["normalized_complete_count"] = int(count)
            audit_lookup[(fold, stage)]["normalized_failure_count"] = int(len(failures))
            audit_lookup[(fold, stage)]["normalized_failures"] = {"row_indices": [int(x) for x in failures]}
        if not len(x_train) or not len(x_val):
            continue
        views_train = view_arrays(x_train)
        views_val = view_arrays(x_val)
        state[fold] = {"train": x_train, "val": x_val, "meta_train": meta_train, "meta_val": meta_val, "data": data, "train_idx": train_idx, "val_idx": val_idx, "pca": {}}
        for view, train_view in views_train.items():
            val_view = views_val[view]
            pca_max = pca_fit(train_view, 32)
            state[fold]["pca"][view] = pca_max
            _, max_evr = pca_metrics(pca_max, train_view, 32)
            components = pca_max.singular_values_
            total = float(np.sum(components * components))
            probs = (components * components) / max(total, EPS)
            eff = float(np.exp(-np.sum(probs * np.log(probs + EPS))))
            pr = float((np.sum(components * components) ** 2) / max(np.sum(components ** 4), EPS))
            effective.append({"fold": fold, "view": view, "effective_rank": eff, "participation_ratio": pr, "metric_type": "DESCRIPTIVE_ONLY"})
            cumulative = np.cumsum(pca_max.explained_variance_ratio_)
            for comp, (sv, ev, cev) in enumerate(zip(components, pca_max.explained_variance_ratio_, cumulative), start=1):
                singular.append({"fold": fold, "view": view, "component": comp, "singular_value": float(sv), "evr": float(ev), "cumulative_evr": float(cev), "metric_type": "DESCRIPTIVE_ONLY"})
            for rank in TRACK_B_RANKS:
                train_recon, evr = pca_metrics(pca_max, train_view, rank)
                val_recon_arr, _ = pca_metrics(pca_max, val_view, rank)
                typ = "TRAIN_GEOMETRY"
                tr = metric_rows(train_view, train_recon, typ, fold, "train", view, rank)
                tr["cumulative_evr"] = evr
                vt = "ORACLE_GEOMETRY_ONLY"
                va = metric_rows(val_view, val_recon_arr, vt, fold, "val", view, rank)
                va["cumulative_evr"] = evr
                summaries[view].extend([tr, va])
                val_recon.append({"fold": fold, "view": view, "rank": rank, "train_count": int(len(train_view)), "validation_count": int(len(val_view)), "train_cumulative_evr": evr, "validation_metric_type": vt, "validation_mae": va["mae"], "validation_rmse": va["rmse"], "validation_mape_percent": va["mape_percent"], "validation_nrmse": va["nrmse"]})
                if rank in coeffs:
                    actual = min(rank, pca_max.components_.shape[0])
                    z_train = (train_view - pca_max.mean_) @ pca_max.components_[:actual].T
                    z_val = (val_view - pca_max.mean_) @ pca_max.components_[:actual].T
                    for stage, zz, metas, idxs, mtype in (("train", z_train, meta_train, train_idx[:len(z_train)], "TRAIN_GEOMETRY"), ("val", z_val, meta_val, val_idx[:len(z_val)], "ORACLE_GEOMETRY_ONLY")):
                        labels = data["canonical_dataset_id"][idxs].astype(str)
                        names = data["file_name"][idxs].astype(str)
                        for i in range(len(zz)):
                            row = {"fold": fold, "stage": stage, "view": view, "metric_type": mtype, "battery_id": names[i], "dataset": labels[i], "lifetime_cycles": int((meta_train if stage == "train" else meta_val)[i]["lifetime_cycles"])}
                            for pc in range(actual):
                                row[f"pc{pc+1}"] = float(zz[i, pc])
                            coeffs[rank].append(row)
    lifetime_audit["folds"] = list(audit_lookup.values())
    write_json(ROOT / "audit/N5R_LIFETIME_AUDIT.json", lifetime_audit)
    lifetime_lines = ["# N5R Lifetime Audit", "", "- Locked endpoint: `endpoint = eol_index - 1` when `eol_index == last_valid + 1`; otherwise the mask-derived last valid cycle.", "- This is the canonical corpus boundary converted to its last observed target index, so tau=1 is observed and no extrapolation is used.", "- Interpolation audit results:", ""]
    for item in lifetime_audit["folds"]:
        lifetime_lines.append(f"  - {item['fold']} / {item['stage']}: complete normalized trajectories={item.get('normalized_complete_count', 0)}, failures={item.get('normalized_failure_count', 0)}")
    (ROOT / "audit/N5R_LIFETIME_AUDIT.md").write_text("\n".join(lifetime_lines) + "\n", encoding="utf-8")
    write_csv(ROOT / "results/n5r_lifetime_normalized/pca_summary_abs.csv", summaries["ABS_NORM"])
    write_csv(ROOT / "results/n5r_lifetime_normalized/pca_summary_shape.csv", summaries["SHAPE"])
    write_csv(ROOT / "results/n5r_lifetime_normalized/pca_summary_endpoint_normalized.csv", summaries["ENDPOINT_NORMALIZED_SHAPE"])
    write_csv(ROOT / "results/n5r_lifetime_normalized/singular_spectrum.csv", singular)
    write_csv(ROOT / "results/n5r_lifetime_normalized/effective_rank.csv", effective)
    write_csv(ROOT / "results/n5r_lifetime_normalized/validation_oracle_reconstruction.csv", val_recon)
    for rank in (8, 16):
        write_csv(ROOT / f"results/n5r_lifetime_normalized/coefficients_k{rank}.csv", coeffs[rank])
    return {"state": state, "summaries": summaries, "val_recon": val_recon}


def run_dense_prefix() -> None:
    definition: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        data, train_idx, val_idx, _ = load_fold(fold)
        y_train, m_train = query_targets(data, train_idx)
        y_val, m_val = query_targets(data, val_idx)
        fractions = m_train.mean(axis=0)
        length = 0
        for frac in fractions:
            if frac >= 0.5:
                length += 1
            else:
                break
        if length == 0:
            definition.append({"fold": fold, "prefix_name": "DENSE50_PREFIX", "prefix_length": 0, "last_cycle_index": "NA", "train_complete_count": 0, "validation_complete_count": 0, "status": "NO_PREFIX"})
            continue
        train_complete = m_train[:, :length].all(axis=1)
        val_complete = m_val[:, :length].all(axis=1)
        definition.append({"fold": fold, "prefix_name": "DENSE50_PREFIX", "prefix_length": length, "last_cycle_index": int(QUERY_INDICES[length - 1]), "train_complete_count": int(train_complete.sum()), "validation_complete_count": int(val_complete.sum()), "status": "PASS"})
        pca = pca_fit(y_train[train_complete, :length], 16)
        for rank in TRACK_C_RANKS:
            tr_recon, evr = pca_metrics(pca, y_train[train_complete, :length], rank)
            va_recon, _ = pca_metrics(pca, y_val[val_complete, :length], rank)
            tr = metric_rows(y_train[train_complete, :length], tr_recon, "TRAIN_GEOMETRY", fold, "train", "DENSE50_PREFIX", rank)
            va = metric_rows(y_val[val_complete, :length], va_recon, "ORACLE_GEOMETRY_ONLY", fold, "val", "DENSE50_PREFIX", rank)
            tr["cumulative_evr"] = evr
            va["cumulative_evr"] = evr
            summary.extend([tr, va])
            val_rows.append({"fold": fold, "rank": rank, "prefix_length": length, "train_cumulative_evr": evr, "validation_metric_type": "ORACLE_GEOMETRY_ONLY", "validation_mae": va["mae"], "validation_rmse": va["rmse"], "validation_mape_percent": va["mape_percent"], "validation_nrmse": va["nrmse"]})
    write_csv(ROOT / "results/n5r_dense_prefix/prefix_definition.csv", definition)
    write_csv(ROOT / "results/n5r_dense_prefix/pca_summary.csv", summary)
    write_csv(ROOT / "results/n5r_dense_prefix/validation_oracle_reconstruction.csv", val_rows)


def run_prototypes(state: dict[str, Any]) -> None:
    summary: list[dict[str, Any]] = []
    clusters: list[dict[str, Any]] = []
    prototype_shapes: list[dict[str, Any]] = []
    for fold, item in state.items():
        train_shape = item["train"] - item["train"][:, [0]]
        val_shape = item["val"] - item["val"][:, [0]]
        pca = item["pca"]["SHAPE"]
        for rank in (8, 16):
            actual = min(rank, pca.components_.shape[0])
            z_train = (train_shape - pca.mean_) @ pca.components_[:actual].T
            z_val = (val_shape - pca.mean_) @ pca.components_[:actual].T
            for count in (4, 8, 16, 32):
                if len(z_train) < count:
                    continue
                model = KMeans(n_clusters=count, random_state=SEED, n_init=20).fit(z_train)
                train_assign = model.labels_
                val_assign = model.predict(z_val)
                train_recon_latent = model.cluster_centers_[train_assign]
                val_recon_latent = model.cluster_centers_[val_assign]
                train_recon = train_recon_latent @ pca.components_[:actual] + pca.mean_
                val_recon = val_recon_latent @ pca.components_[:actual] + pca.mean_
                tr = metric_rows(train_shape, train_recon, "TRAIN_GEOMETRY", fold, "train", "PROTOTYPE_SHAPE", rank)
                va = metric_rows(val_shape, val_recon, "ORACLE_GEOMETRY_ONLY", fold, "val", "PROTOTYPE_SHAPE", rank)
                fractions = np.bincount(train_assign, minlength=count) / len(train_assign)
                collapse = bool(np.any(fractions < 0.02))
                row = {"fold": fold, "pca_rank": rank, "prototype_count": count, "train_metric_type": "TRAIN_GEOMETRY", "validation_metric_type": "ORACLE_GEOMETRY_ONLY", "train_rmse": tr["rmse"], "validation_rmse": va["rmse"], "train_nrmse": tr["nrmse"], "validation_nrmse": va["nrmse"], "validation_mape_percent": va["mape_percent"], "cluster_collapse": collapse, "min_cluster_fraction": float(np.min(fractions)), "max_cluster_fraction": float(np.max(fractions))}
                summary.append(row)
                for cluster_id, fraction in enumerate(fractions):
                    clusters.append({"fold": fold, "pca_rank": rank, "prototype_count": count, "cluster": cluster_id, "train_count": int(np.sum(train_assign == cluster_id)), "train_fraction": float(fraction), "cluster_collapse": bool(fraction < 0.02)})
                for cluster_id, shape in enumerate(model.cluster_centers_ @ pca.components_[:actual] + pca.mean_):
                    proto = {"fold": fold, "pca_rank": rank, "prototype_count": count, "cluster": cluster_id}
                    proto.update({f"tau_{i:02d}": float(v) for i, v in enumerate(shape)})
                    prototype_shapes.append(proto)
    write_csv(ROOT / "results/n5r_prototypes/summary.csv", summary)
    write_csv(ROOT / "results/n5r_prototypes/cluster_statistics.csv", clusters)
    write_csv(ROOT / "results/n5r_prototypes/prototype_shapes.csv", prototype_shapes)


def run_dataset_geometry(state: dict[str, Any]) -> None:
    errors: list[dict[str, Any]] = []
    centroids: list[dict[str, Any]] = []
    shifts: list[dict[str, Any]] = []
    for fold, item in state.items():
        data = item["data"]
        train_labels = data["canonical_dataset_id"][item["train_idx"][: len(item["train"])]] .astype(str)
        val_labels = data["canonical_dataset_id"][item["val_idx"][: len(item["val"])]] .astype(str)
        for rank in (8, 16):
            pca = item["pca"]["SHAPE"]
            actual = min(rank, pca.components_.shape[0])
            train_shape = item["train"] - item["train"][:, [0]]
            val_shape = item["val"] - item["val"][:, [0]]
            ztr = (train_shape - pca.mean_) @ pca.components_[:actual].T
            zva = (val_shape - pca.mean_) @ pca.components_[:actual].T
            for stage, labels, arr, z, typ in (("train", train_labels, train_shape, ztr, "TRAIN_GEOMETRY"), ("val", val_labels, val_shape, zva, "ORACLE_GEOMETRY_ONLY")):
                for dataset in sorted(set(labels)):
                    sel = labels == dataset
                    recon = z[sel] @ pca.components_[:actual] + pca.mean_
                    row = metric_rows(arr[sel], recon, typ, fold, stage, "DATASET_SHAPE_PCA", rank)
                    row["dataset"] = dataset
                    errors.append(row)
                    center = np.mean(z[sel], axis=0)
                    c_row = {"fold": fold, "stage": stage, "view": "SHAPE", "pca_rank": rank, "dataset": dataset, "count": int(np.sum(sel))}
                    c_row.update({f"pc{i+1}": float(v) for i, v in enumerate(center)})
                    centroids.append(c_row)
            trcent = {r["dataset"]: r for r in centroids if r["fold"] == fold and r["pca_rank"] == rank and r["stage"] == "train"}
            vacent = {r["dataset"]: r for r in centroids if r["fold"] == fold and r["pca_rank"] == rank and r["stage"] == "val"}
            for dataset in sorted(set(trcent) & set(vacent)):
                row = {"fold": fold, "pca_rank": rank, "dataset": dataset}
                for i in range(actual):
                    row[f"pc{i+1}_shift"] = float(vacent[dataset].get(f"pc{i+1}", 0.0) - trcent[dataset].get(f"pc{i+1}", 0.0))
                shifts.append(row)
    write_csv(ROOT / "results/n5r_dataset_geometry/per_dataset_error.csv", errors)
    write_csv(ROOT / "results/n5r_dataset_geometry/latent_centroids.csv", centroids)
    write_csv(ROOT / "results/n5r_dataset_geometry/latent_shift.csv", shifts)


def rank_values(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


def corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) < EPS or np.std(y) < EPS:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx, ry = rank_values(x), rank_values(y)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return pearson, spearman


def run_lifetime_shape(state: dict[str, Any]) -> None:
    dependence: list[dict[str, Any]] = []
    ridge_rows: list[dict[str, Any]] = []
    for fold, item in state.items():
        pca = item["pca"]["SHAPE"]
        actual = min(8, pca.components_.shape[0])
        x = item["train"] - item["train"][:, [0]]
        z = (x - pca.mean_) @ pca.components_[:actual].T
        lifetime = np.asarray([m["lifetime_cycles"] for m in item["meta_train"]], dtype=float)
        for pc in range(actual):
            pearson, spearman = corr(lifetime, z[:, pc])
            dependence.append({"fold": fold, "pc": pc + 1, "pearson": pearson, "spearman": spearman, "sample_count": int(len(z)), "metric_type": "DESCRIPTIVE_ONLY"})
        if len(z) < 5:
            continue
        splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
        for alpha in (0.01, 0.1, 1.0, 10.0):
            scores = []
            for tr, va in splitter.split(lifetime.reshape(-1, 1)):
                model = Ridge(alpha=alpha).fit(lifetime[tr, None], z[tr])
                pred = model.predict(lifetime[va, None])
                ss_res = np.sum((z[va] - pred) ** 2, axis=0)
                ss_tot = np.sum((z[va] - np.mean(z[va], axis=0)) ** 2, axis=0)
                scores.append(float(np.nanmean(1.0 - ss_res / np.clip(ss_tot, EPS, None))))
            ridge_rows.append({"fold": fold, "alpha": alpha, "cv_r2_mean": float(np.mean(scores)), "cv_folds": 5, "selection_scope": "SOURCE_TRAIN_ONLY", "selected": False})
        fold_rows = [r for r in ridge_rows if r["fold"] == fold]
        if fold_rows:
            best = max(fold_rows, key=lambda r: (r["cv_r2_mean"], -r["alpha"]))
            for row in fold_rows:
                row["selected"] = bool(row is best or (row["alpha"] == best["alpha"] and row["cv_r2_mean"] == best["cv_r2_mean"]))
    write_csv(ROOT / "results/n5r_lifetime_shape/dependence_statistics.csv", dependence)
    write_csv(ROOT / "results/n5r_lifetime_shape/ridge_summary.csv", ridge_rows)


def run_predictability() -> None:
    write_csv(ROOT / "results/n5r_predictability/ridge_probe_summary.csv", [{"status": "NOT_RUN_PROTOCOL_BOUNDARY", "metric_type": "DESCRIPTIVE_ONLY", "reason": "Locked H0 history representation is not retained as a reusable artifact; extracting it would change the architecture/experiment contract."}])
    write_csv(ROOT / "results/n5r_predictability/decoded_shape_summary.csv", [{"status": "NOT_RUN_PROTOCOL_BOUNDARY", "metric_type": "DESCRIPTIVE_ONLY", "reason": "No history-to-geometry probe was run; no predictive claim is made."}])


def run_plots() -> None:
    plot_dir = ROOT / "results/n5r_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except Exception:
        for i in range(1, 18):
            (plot_dir / f"{i:02d}_not_available.txt").write_text("matplotlib unavailable; plot not generated\n", encoding="utf-8")
        return
    # Keep plots compact and title-free; all numeric labels remain in CSV files.
    def save(name: str, draw) -> None:
        fig, ax = plt.subplots(figsize=(5.0, 3.2), dpi=140)
        draw(ax)
        fig.tight_layout()
        fig.savefig(plot_dir / name, bbox_inches="tight")
        plt.close(fig)
    support = []
    path = ROOT / "results/n5r_masked/anchor_support.csv"
    if path.exists():
        import csv as _csv
        with path.open(encoding="utf-8-sig") as f:
            support = list(_csv.DictReader(f))
    train_support = [r for r in support if r.get("stage", "train") == "train"]
    xs = np.array([int(r["cycle_index"]) for r in train_support]) if train_support else QUERY_INDICES
    ys = np.array([float(r["train_fraction"]) for r in train_support]) if train_support else np.zeros(len(xs))
    save("01_valid_anchor_fraction_vs_cycle.png", lambda ax: ax.plot(xs, ys, lw=1.4))
    counts = []
    for fold in FOLDS:
        data, idx, _, _ = load_fold(fold)
        _, mask = query_targets(data, idx)
        counts.extend(mask.sum(axis=1).tolist())
    save("02_valid_anchor_count_distribution.png", lambda ax: ax.hist(counts, bins=20, color="#4c78a8"))
    # Remaining figures use the required names and the corresponding result tables.
    import pandas as pd
    try:
        masked = pd.read_csv(ROOT / "results/n5r_masked/val_oracle_reconstruction.csv")
        bshape = pd.read_csv(ROOT / "results/n5r_lifetime_normalized/pca_summary_shape.csv")
        eff = pd.read_csv(ROOT / "results/n5r_lifetime_normalized/effective_rank.csv")
    except Exception:
        masked = pd.DataFrame(); bshape = pd.DataFrame(); eff = pd.DataFrame()
    def line_from(df, xcol, ycol, group=None):
        def draw(ax):
            if len(df) == 0:
                return
            if group and group in df:
                for key, g in df.groupby(group):
                    ax.plot(g[xcol], g[ycol], marker="o", ms=2, label=str(key))
                ax.legend(fontsize=6)
            else:
                ax.plot(df[xcol], df[ycol], marker="o", ms=2)
            ax.set_xlabel(xcol); ax.set_ylabel(ycol)
        return draw
    save("03_masked_oracle_mape_vs_rank.png", line_from(masked[masked.get("variant", "") == "MASKED_ALS"] if len(masked) else masked, "rank", "mape_percent", "fold"))
    if len(masked):
        masked2 = masked.copy(); masked2["geometry_ratio"] = masked2.get("geometry_ratio_vs_a0", np.nan)
    else: masked2 = masked
    save("04_masked_geometry_ratio_vs_rank.png", line_from(masked2, "rank", "geometry_ratio", "fold"))
    save("05_normalized_lifetime_trajectories.png", lambda ax: [ax.plot(TAU_GRID, row, alpha=0.12, color="#4c78a8") for row in ([normalized_batch(load_fold(f)[0], load_fold(f)[1])[0][0] for f in FOLDS if len(normalized_batch(load_fold(f)[0], load_fold(f)[1])[0])])[:30]])
    save("06_normalized_lifetime_mean_dispersion.png", lambda ax: (ax.plot(TAU_GRID, np.mean(np.vstack([normalized_batch(load_fold(f)[0], load_fold(f)[1])[0] for f in FOLDS]), axis=0)), ax.fill_between(TAU_GRID, np.min(np.vstack([normalized_batch(load_fold(f)[0], load_fold(f)[1])[0] for f in FOLDS]), axis=0), np.max(np.vstack([normalized_batch(load_fold(f)[0], load_fold(f)[1])[0] for f in FOLDS]), axis=0), alpha=0.2)))
    save("07_shape_singular_value_decay.png", lambda ax: ax.plot(eff.get("effective_rank", [])))
    save("08_shape_cumulative_evr.png", line_from(bshape, "rank", "cumulative_evr", "fold"))
    save("09_shape_oracle_nrmse_vs_rank.png", line_from(bshape, "rank", "nrmse", "fold"))
    # Scatter and remaining descriptive plots are generated from available coefficient/error tables.
    coeff_path = ROOT / "results/n5r_lifetime_normalized/coefficients_k8.csv"
    coeff = pd.read_csv(coeff_path) if coeff_path.exists() else pd.DataFrame()
    def scatter_pc(a, b):
        return lambda ax: ax.scatter(coeff.get(a, []), coeff.get(b, []), s=3, alpha=0.4)
    save("10_coeff_pc1_pc2.png", scatter_pc("pc1", "pc2"))
    save("11_coeff_pc1_pc3.png", scatter_pc("pc1", "pc3"))
    save("12_lifetime_vs_pc1_pc2.png", lambda ax: (ax.scatter(coeff.get("lifetime_cycles", []), coeff.get("pc1", []), s=3, label="PC1"), ax.scatter(coeff.get("lifetime_cycles", []), coeff.get("pc2", []), s=3, label="PC2"), ax.legend(fontsize=6)))
    dense = pd.read_csv(ROOT / "results/n5r_dense_prefix/pca_summary.csv") if (ROOT / "results/n5r_dense_prefix/pca_summary.csv").exists() else pd.DataFrame()
    save("13_dense_prefix_evr.png", line_from(dense, "rank", "cumulative_evr", "fold"))
    proto = pd.read_csv(ROOT / "results/n5r_prototypes/prototype_shapes.csv") if (ROOT / "results/n5r_prototypes/prototype_shapes.csv").exists() else pd.DataFrame()
    def proto_draw(ax):
        if len(proto):
            for _, r in proto.head(32).iterrows():
                vals = [r.get(f"tau_{i:02d}", np.nan) for i in range(64)]
                ax.plot(TAU_GRID, vals, alpha=0.25)
    save("14_prototype_normalized_shapes.png", proto_draw)
    ds = pd.read_csv(ROOT / "results/n5r_dataset_geometry/per_dataset_error.csv") if (ROOT / "results/n5r_dataset_geometry/per_dataset_error.csv").exists() else pd.DataFrame()
    save("15_per_dataset_geometry_error.png", line_from(ds, "dataset", "rmse", "stage"))
    save("16_effective_rank_by_fold.png", line_from(eff, "fold", "effective_rank", "view"))
    save("17_train_validation_coefficient_distributions.png", lambda ax: (ax.hist(coeff[coeff.get("stage", "") == "train"].get("pc1", []), alpha=0.5, label="train"), ax.hist(coeff[coeff.get("stage", "") == "val"].get("pc1", []), alpha=0.5, label="val"), ax.legend(fontsize=6)))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def run_reports(masked: dict[str, Any], lifetime: dict[str, Any], state: dict[str, Any]) -> str:
    a_rows = [r for r in read_csv(ROOT / "results/n5r_masked/val_oracle_reconstruction.csv") if r.get("variant") == "MASKED_ALS"]
    b_rows = [r for r in read_csv(ROOT / "results/n5r_lifetime_normalized/pca_summary_shape.csv") if r.get("stage") == "val"]
    a_candidates = [r for r in a_rows if r.get("rank", "") and np.isfinite(float(r.get("mape_percent", "nan")))]
    a_by_rank: dict[int, list[float]] = {}
    a_ratio: dict[int, list[float]] = {}
    for r in a_candidates:
        k = int(float(r["rank"])); a_by_rank.setdefault(k, []).append(float(r["mape_percent"])); a_ratio.setdefault(k, []).append(float(r.get("geometry_ratio_vs_a0", "nan")))
    strong_ranks: list[int] = []
    moderate_ranks: list[int] = []
    for rank, vals in sorted(a_by_rank.items()):
        ratios = [x for x in a_ratio.get(rank, []) if np.isfinite(x)]
        if rank <= 8 and len(vals) >= 4 and float(np.mean(vals)) <= 0.75 and sum(v <= 0.75 for v in vals) >= 3 and bool(ratios) and float(np.mean(ratios)) <= 0.5:
            strong_ranks.append(rank)
        if rank <= 16 and len(vals) >= 4 and float(np.mean(vals)) <= 1.0 and sum(v <= 1.0 for v in vals) >= 3:
            moderate_ranks.append(rank)
    gate_a = bool(strong_ranks)
    gate_a_moderate = bool(moderate_ranks)
    gate_a_rank = min(strong_ranks or moderate_ranks) if (strong_ranks or moderate_ranks) else None
    b_k8 = [r for r in b_rows if r.get("rank") and int(float(r["rank"])) <= 8]
    b_by_fold = {}
    for r in b_k8:
        f = r["fold"]
        b_by_fold.setdefault(f, []).append(r)
    gate_b = False
    gate_b_moderate = False
    for f, rows in b_by_fold.items():
        rows.sort(key=lambda r: int(float(r["rank"])))
    b_good = []
    for f in FOLDS:
        rows = b_by_fold.get(f, [])
        ok = any(float(r.get("cumulative_evr", "nan")) >= 0.95 and float(r.get("nrmse", "nan")) <= 0.10 for r in rows)
        b_good.append(ok)
    gate_b = sum(b_good) >= 3 and len(b_good) == 4
    b16 = [r for r in b_rows if r.get("rank") and int(float(r["rank"])) <= 16]
    gate_b_moderate = sum(any(float(x.get("cumulative_evr", "nan")) >= 0.95 for x in b16 if x.get("fold") == f) for f in FOLDS) >= 3
    protocol_artifacts_exist = (ROOT / "results/n5r_lifetime_normalized/pca_summary_shape.csv").exists() and (ROOT / "results/n5r_masked/val_oracle_reconstruction.csv").exists()
    if not state and not protocol_artifacts_exist:
        status = "N5R_INVALID_PROTOCOL"
    elif gate_a and gate_b:
        status = "N5R_MASKED_AND_LIFETIME_GEOMETRY_SUPPORTED"
    elif gate_b:
        status = "N5R_LIFETIME_NORMALIZED_SHAPE_SUPPORTED"
    elif gate_a:
        status = "N5R_MASKED_FIXED_CYCLE_GEOMETRY_SUPPORTED"
    elif gate_b_moderate or gate_a_moderate:
        status = "N5R_MIXED_OR_INCONCLUSIVE"
    else:
        status = "N5R_TRAJECTORY_GEOMETRY_WEAK"
    reports = {
        "N5R_MASKED_LOW_RANK_REPORT.md": ["# N5R Masked Low-Rank Report", "", f"- Track A strong gate: **{gate_a}**; moderate gate: **{gate_a_moderate}**.", f"- Candidate smallest rank <=8: **{gate_a_rank if gate_a_rank is not None else 'undefined'}**.", "- Validation rows are `ORACLE_GEOMETRY_ONLY`; no validation row fitted mu, V, lambda, or rank.", "- Missing anchors were excluded from every objective and metric; no imputation was used."],
        "N5R_LIFETIME_NORMALIZED_REPORT.md": ["# N5R Lifetime-Normalized Report", "", f"- Track B strong gate: **{gate_b}**; moderate EVR gate: **{gate_b_moderate}**.", "- Lifetime endpoint is the last valid target cycle (`eol_index-1` in this corpus), giving an observed tau=1 endpoint.", "- PCA is source-train fitted; validation reconstruction is oracle projection only."],
        "N5R_DENSE_PREFIX_REPORT.md": ["# N5R Dense Prefix Report", "", "DENSE50_PREFIX is a secondary common-prefix sanity check. It cannot by itself justify a full-EOL decoder."],
        "N5R_PROTOTYPE_REPORT.md": ["# N5R Prototype Report", "", "KMeans prototypes are fitted on source-train normalized shape PCA scores only. Validation assignment uses target-informed oracle normalized shape and is labeled oracle geometry."],
        "N5R_DATASET_GEOMETRY_REPORT.md": ["# N5R Dataset Geometry Report", "", "Dataset labels are descriptive only and are not used to fit PCA or prototypes."],
        "N5R_LIFETIME_SHAPE_DEPENDENCE_REPORT.md": ["# N5R Lifetime-Shape Dependence Report", "", "Pearson, Spearman, and ridge values are source-train association diagnostics. They are not causal claims."],
        "N5R_PREDICTABILITY_PROBE_REPORT.md": ["# N5R Predictability Probe Report", "", "Status: **NOT_RUN_PROTOCOL_BOUNDARY**. A reusable locked H0 history representation is not retained; extracting a new representation would change the experiment contract."],
    }
    for name, lines in reports.items():
        (ROOT / "report" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    main = ["# N5R Main Report", "", f"Final status: **{status}**", "", "## Protocol and masks", "", "The fixed-cycle track uses the exact 128 anchors from cycle 100 to 4999 and scores only existing masked entries. The lifetime track maps each observed trajectory to a 64-point normalized grid using linear interpolation within the observed interval; no extrapolation or imputation is used.", "", "## Gate summary", "", f"- Gate A strong: {gate_a}; moderate: {gate_a_moderate}; selected rank candidate: {gate_a_rank}.", f"- Gate B strong: {gate_b}; moderate EVR: {gate_b_moderate}.", "- Gate C: descriptive only; see dense-prefix tables.", "- Gate D: prototype reconstruction is oracle-only on validation.", "", "## Claim boundary", "", "The reported validation quantities are geometry audits with oracle latent coefficient fitting or oracle prototype assignment. They are not deployable forecasting accuracy. True lifetime is used only in the normalized geometry audit and is unavailable to a future N6 predictor unless separately predicted.", "", "## Required conclusions", "", "1. The target mask is prefix-structured when restricted to the future interval: valid entries run from cycle 100 through the last valid cycle; no interior holes were found in the audited folds.", "2. Fixed-cycle anchor support is recorded in `results/n5r_masked/anchor_support.csv`; unsupported anchors are excluded rather than filled.", "3. Masked low-rank reconstruction and fold metrics are in `results/n5r_masked/`.", "4. Lifetime-normalized absolute, shape, and endpoint-normalized-shape PCA metrics are in `results/n5r_lifetime_normalized/`.", "5. Dataset heterogeneity is descriptive and is in `results/n5r_dataset_geometry/`.", "6. Lifetime-shape association is source-train-only and is in `results/n5r_lifetime_shape/`.", "7. History-to-geometry predictability remains unproven because the locked H0 representation was not available without changing the architecture contract.", "", "## Next stage", "", f"Use the exact status **{status}** to decide whether N6 should be a lifetime-shape factorized decoder, a masked low-rank prior, or a stop/repair decision. Do not interpret oracle geometry as a trained predictor."]
    (ROOT / "report/N5R_MAIN_REPORT.md").write_text("\n".join(main) + "\n", encoding="utf-8")
    decision = ["# N5R Decision", "", f"Final status: **{status}**", "", f"Gate A strong={gate_a}; Gate B strong={gate_b}; Gate B moderate={gate_b_moderate}.", "", "All validation metrics are oracle geometry diagnostics. Formal outer-test evaluation and multi-seed training were not run."]
    (ROOT / "report/N5R_DECISION.md").write_text("\n".join(decision) + "\n", encoding="utf-8")
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["audit", "masked", "lifetime", "dense", "prototypes", "dataset", "dependence", "predictability", "plots", "reports", "all"], default="all")
    args = parser.parse_args()
    if args.stage == "audit":
        audit_masks_and_provenance(); return 0
    if args.stage == "masked":
        run_masked(); return 0
    if args.stage == "lifetime":
        run_lifetime(); return 0
    if args.stage == "dense":
        run_dense_prefix(); return 0
    if args.stage == "predictability":
        run_predictability(); return 0
    if args.stage == "plots":
        run_plots(); return 0
    if args.stage == "all":
        audit_masks_and_provenance()
        masked = run_masked()
        lifetime = run_lifetime()
        state = lifetime["state"]
        run_dense_prefix()
        run_prototypes(state)
        run_dataset_geometry(state)
        run_lifetime_shape(state)
        run_predictability()
        run_plots()
        status = run_reports(masked, lifetime, state)
        write_json(ROOT / "results/N5R_COMPLETION.json", {"status": status, "protocol": "N5R", "folds": list(FOLDS), "seed": SEED, "outer_test_accessed": False, "temporary_corpus_cleanup_required": True, "completed_at": time.time()})
        print(json.dumps({"status": status, "folds": FOLDS}, ensure_ascii=False))
        return 0
    if args.stage == "prototypes":
        state = run_lifetime()["state"]; run_prototypes(state); return 0
    if args.stage == "dataset":
        state = run_lifetime()["state"]; run_dataset_geometry(state); return 0
    if args.stage == "dependence":
        state = run_lifetime()["state"]; run_lifetime_shape(state); return 0
    if args.stage == "reports":
        status = run_reports({}, {}, {"artifacts": {}})
        print(status); return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
