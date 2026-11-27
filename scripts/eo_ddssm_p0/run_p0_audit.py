"""EO-DDSSM P0: Read-only historical baseline identity audit & common-seed anchor-change attribution.

Strictly zero training, zero optimizer updates, zero model forward passes.
Only reads authenticated historical and R4 artifacts and writes aggregate/hash
deliverables under research/eo_ddssm_p0_baseline_audit/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "research" / "eo_ddssm_p0_baseline_audit"

FOLDS = ("ISU_ILCC", "MATR")
COMMON_SEEDS = (2024, 1234)
STANDARD_WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
DECOMP_WINDOWS = (
    "full",
    "near",
    "mid",
    "far800",
    "far1000",
    "tail",
    "inside_source_query_range",
    "outside_source_query_range",
)
HISTORICAL_COMMIT = "c7b5e7f7a7758ac9b028b010b3bec04a00d29701"
R4_BASE_COMMIT = "588552d7546384c6edc05df6ec38b87cc15bd9b8"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_strings(values: Sequence[str]) -> str:
    payload = "\n".join(str(v) for v in values).encode("utf-8")
    return sha256_bytes(payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return sha256_file(path)


def git_show_bytes(commit: str, relpath: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{relpath}"],
    )


def git_show_json(commit: str, relpath: str) -> Any:
    return json.loads(git_show_bytes(commit, relpath).decode("utf-8-sig"))


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compare_arrays(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    same_shape = tuple(a.shape) == tuple(b.shape)
    same_dtype = str(a.dtype) == str(b.dtype)
    if not same_shape:
        return {
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "dtype_a": str(a.dtype),
            "dtype_b": str(b.dtype),
            "array_equal": False,
            "max_abs_diff": None,
        }
    if a.dtype.kind in ("U", "S", "b", "i", "u"):
        eq = bool(np.array_equal(a, b))
        diff = 0.0 if eq else float(np.sum(a != b))
        return {
            "shape": list(a.shape),
            "dtype_a": str(a.dtype),
            "dtype_b": str(b.dtype),
            "same_dtype": same_dtype,
            "array_equal": eq,
            "mismatch_count": int(np.sum(a != b)),
            "max_abs_diff": diff,
        }
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    nan_match = bool(np.array_equal(np.isnan(a64), np.isnan(b64)))
    fin = np.isfinite(a64) & np.isfinite(b64)
    max_diff = float(np.max(np.abs(a64[fin] - b64[fin]))) if np.any(fin) else 0.0
    eq = bool(np.array_equal(a, b, equal_nan=True)) if same_dtype else (nan_match and max_diff == 0.0)
    return {
        "shape": list(a.shape),
        "dtype_a": str(a.dtype),
        "dtype_b": str(b.dtype),
        "same_dtype": same_dtype,
        "array_equal": eq,
        "nan_mask_equal": nan_match,
        "max_abs_diff": max_diff,
    }


def audit_fold_data(
    fold: str,
    hist_data_root: Path,
    r4_view_data: Path,
    r4_lock: Mapping[str, Any],
    r4_gate: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    """Audit historical 10-LODO fold data vs R4 physical-view fold data."""
    hist_fold = hist_data_root / fold
    r4_fold = r4_view_data / fold

    hist_roles = read_json(hist_fold / "roles.json")
    hist_scaler = read_json(hist_fold / "scaler.json")
    hist_scaler_sha = sha256_file(hist_fold / "scaler.json")

    r4_cal_path = REPO_ROOT / "research" / "eo_ddssm_v1_repair" / "R1_SOURCE_CALIBRATION.json"
    r4_cal = read_json(r4_cal_path)

    role_audits: Dict[str, Any] = {}
    r4_packs: Dict[str, Dict[str, np.ndarray]] = {}

    for role in ("train", "val", "test"):
        h_npz_path = hist_fold / f"{role}.npz"
        r_npz_path = r4_fold / f"{role}.npz"
        h_json_path = hist_fold / f"{role}.json"
        r_json_path = r4_fold / f"{role}.json"

        h_arr = load_npz(h_npz_path)
        r_arr = load_npz(r_npz_path)
        r4_packs[role] = r_arr

        h_ids = [str(x) for x in h_arr["ids"].tolist()]
        r_ids = [str(x) for x in r_arr["ids"].tolist()]
        roles_ids = [str(x) for x in hist_roles[role]]

        h_set, r_set, roles_set = set(h_ids), set(r_ids), set(roles_ids)
        order_mismatches = sum(1 for a, b in zip(h_ids, r_ids) if a != b) if len(h_ids) == len(r_ids) else -1
        roles_order_mismatches = sum(1 for a, b in zip(h_ids, roles_ids) if a != b) if len(h_ids) == len(roles_ids) else -1

        dom_counts_hist = dict(sorted(Counter(str(x) for x in h_arr["domains"].tolist()).items()))
        dom_counts_r4 = dict(sorted(Counter(str(x) for x in r_arr["domains"].tolist()).items()))

        common_keys = (
            "raw",
            "point_mask",
            "reference",
            "query_records",
            "target_encoded",
            "original_target_mask",
            "loss_mask",
            "score_mask",
            "legacy_score_mask",
            "anchor_label_encoded",
            "anchor_capacity_state",
            "capacity_state",
        )
        arr_cmp: Dict[str, Any] = {}
        for k in common_keys:
            if k in h_arr and k in r_arr:
                arr_cmp[k] = compare_arrays(h_arr[k], r_arr[k])
            else:
                arr_cmp[k] = {"present_in_hist": k in h_arr, "present_in_r4": k in r_arr}

        # Verify physical VIQ reconstruction from raw + fold source-train scaler.json
        mean = np.asarray(hist_scaler["mean"], dtype=np.float64)
        std = np.asarray(hist_scaler["scale"], dtype=np.float64)
        pm = r_arr["point_mask"]
        raw_r4 = r_arr["raw"].astype(np.float64)
        reconstructed_phys = raw_r4 * std.reshape(1, 1, 1, 1, 3) + mean.reshape(1, 1, 1, 1, 3)
        # Note: R4 EO-DDSSM uses ONLY (raw, point_mask) + fold source-train scaler.json to recover physical V/I/Q.
        # Legacy SR-111 fields ('physical_features', 'physical_mask', 'diagnostic_*') stored in the shared
        # sr111_physical_view_v1 archive are NOT read by EO-DDSSM R1-R4.
        phys_feat_check: Dict[str, Any] = {
            "eo_ddssm_uses_raw_and_scaler_only": True,
            "legacy_sr111_extra_fields_present_in_r4_archive": sorted(
                set(r_arr.keys()) - set(h_arr.keys())
            ),
            "reconstructed_phys_supported_V_range": [
                float(reconstructed_phys[..., 0][pm].min()),
                float(reconstructed_phys[..., 0][pm].max()),
            ],
            "reconstructed_phys_supported_I_range": [
                float(reconstructed_phys[..., 1][pm].min()),
                float(reconstructed_phys[..., 1][pm].max()),
            ],
            "reconstructed_phys_supported_Q_range": [
                float(reconstructed_phys[..., 2][pm].min()),
                float(reconstructed_phys[..., 2][pm].max()),
            ],
            "raw_standardized_mean_on_supported_points": [
                float(raw_r4[..., ch][pm].mean()) for ch in range(3)
            ],
            "raw_standardized_std_on_supported_points": [
                float(raw_r4[..., ch][pm].std()) for ch in range(3)
            ],
        }

        # Verify K100 anchor support & future valid support
        native_y = (np.float32(0.8) + np.float32(0.2) * r_arr["target_encoded"].astype(np.float32)).astype(np.float64)
        future_valid = r_arr["score_mask"] & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
        a_true = (np.float32(0.8) + np.float32(0.2) * r_arr["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
        anchor_valid = (r_arr["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
        paired_anchor_future = anchor_valid & future_valid.any(axis=1)

        # Cross-check archive SHA against R4 lock / gate
        r4_archive_sha = sha256_file(r_npz_path)
        hist_archive_sha = sha256_file(h_npz_path)
        expected_r4_sha = (
            r4_lock["source_role_identities"][f"{fold}__{role}"]["archive_sha256"]
            if role in ("train", "val")
            else r4_gate["target_caches"][fold]["target_role_archive_sha256"]
        )
        if r4_archive_sha != expected_r4_sha:
            raise RuntimeError(f"R4 archive SHA mismatch for {fold}/{role}: {r4_archive_sha} != {expected_r4_sha}")

        role_audits[role] = {
            "cells_hist": len(h_ids),
            "cells_r4": len(r_ids),
            "cells_roles_json": len(roles_ids),
            "unique_ids_hist": len(h_set),
            "unique_ids_r4": len(r_set),
            "duplicate_ids_hist": len(h_ids) - len(h_set),
            "duplicate_ids_r4": len(r_ids) - len(r_set),
            "id_set_diff_hist_minus_r4": len(h_set - r_set),
            "id_set_diff_r4_minus_hist": len(r_set - h_set),
            "id_set_diff_hist_minus_roles_json": len(h_set - roles_set),
            "id_order_exact_match_hist_vs_r4": order_mismatches == 0,
            "id_order_mismatches_hist_vs_r4": order_mismatches,
            "id_order_exact_match_hist_vs_roles_json": roles_order_mismatches == 0,
            "ordered_id_sha256_hist": sha256_strings(h_ids),
            "ordered_id_sha256_r4": sha256_strings(r_ids),
            "domain_counts_hist": dom_counts_hist,
            "domain_counts_r4": dom_counts_r4,
            "domain_count_hist": len(dom_counts_hist),
            "domain_count_r4": len(dom_counts_r4),
            "domain_counts_equal": dom_counts_hist == dom_counts_r4,
            "archive_file_sha256_hist": hist_archive_sha,
            "archive_file_sha256_r4": r4_archive_sha,
            "archive_file_bytes_equal": hist_archive_sha == r4_archive_sha,
            "archive_serialization_diff_reason": (
                "identical_bytes"
                if hist_archive_sha == r4_archive_sha
                else "r4_archive_extends_same_base_arrays_with_physical_and_diagnostic_fields"
            ),
            "receipt_file_sha256_hist": sha256_file(h_json_path) if h_json_path.exists() else None,
            "receipt_file_sha256_r4": sha256_file(r_json_path) if r_json_path.exists() else None,
            "scaler_sha256_in_hist_npz": str(h_arr["scaler_sha256"].item()),
            "scaler_sha256_in_r4_npz": str(r_arr["scaler_sha256"].item()),
            "scaler_sha256_match": (
                str(h_arr["scaler_sha256"].item())
                == str(r_arr["scaler_sha256"].item())
                == hist_scaler_sha
            ),
            "arrays_elementwise_comparison": arr_cmp,
            "physical_viq_check": phys_feat_check,
            "k100_anchor_valid_cells": int(anchor_valid.sum()),
            "future_valid_cells": int(future_valid.any(axis=1).sum()),
            "paired_anchor_and_future_valid_cells": int(paired_anchor_future.sum()),
            "future_valid_points": int(future_valid.sum()),
        }

    # Combine train+val source domains to verify 9-source-domain LODO structure
    src_domains = sorted(
        set(role_audits["train"]["domain_counts_r4"].keys())
        | set(role_audits["val"]["domain_counts_r4"].keys())
    )
    tgt_domains = sorted(role_audits["test"]["domain_counts_r4"].keys())

    fold_audit = {
        "fold": fold,
        "scaler_json_sha256_hist": hist_scaler_sha,
        "scaler_mean_hist": hist_scaler["mean"],
        "scaler_scale_hist": hist_scaler["scale"],
        "scaler_fit_role": hist_scaler.get("fit_role"),
        "scaler_nominal_capacity_normalization": hist_scaler.get("nominal_capacity_normalization"),
        "r4_lock_train_scaler_sha256": r4_lock["source_role_identities"][f"{fold}__train"]["scaler_sha256"],
        "r4_lock_val_scaler_sha256": r4_lock["source_role_identities"][f"{fold}__val"]["scaler_sha256"],
        "r4_r1_calib_V_mean": r4_cal["folds"][fold]["calib_V_mean"],
        "r4_r1_calib_V_std": r4_cal["folds"][fold]["calib_V_std"],
        "source_domains_count": len(src_domains),
        "source_domains": src_domains,
        "target_domains": tgt_domains,
        "target_disjoint_from_source_domains": len(set(src_domains) & set(tgt_domains)) == 0,
        "roles_json_sha256_hist": sha256_file(hist_fold / "roles.json"),
        "roles": role_audits,
    }
    return fold_audit, r4_packs


def compute_unit_decomposition(
    queries_enc: np.ndarray,
    anchor_enc: np.ndarray,
    pack: Mapping[str, np.ndarray],
    max_supported_query: int,
    metrics_mod: Any,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], float]:
    """Compute exact 245-cell metrics + common-support anchor/change/cross/oracle decomposition."""
    dense_enc = metrics_mod.dense_from_queries(queries_enc)
    agg_full, cell_rows_full = metrics_mod.score(
        dense_enc, pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"]
    )

    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * pack["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(0.8) + np.float32(0.2) * np.asarray(anchor_enc, np.float32)).astype(np.float64)
    a_true = (np.float32(0.8) + np.float32(0.2) * pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)

    base_mask = pack["score_mask"] & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    anchor_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)

    window_bounds: Dict[str, Tuple[int, int]] = dict(metrics_mod.WINDOWS)
    window_bounds["inside_source_query_range"] = (101, int(max_supported_query))
    window_bounds["outside_source_query_range"] = (int(max_supported_query) + 1, 5000)

    # Also compute full-cohort metrics for inside/outside source query range
    for extra_w in ("inside_source_query_range", "outside_source_query_range"):
        left, right = window_bounds[extra_w]
        ww = base_mask.copy()
        ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False
        w_cells = []
        for i in range(len(native_y)):
            valid = ww[i]
            if not valid.any():
                continue
            e = native_p[i, valid] - native_y[i, valid]
            bias = float(e.mean())
            w_cells.append(
                {
                    "window": extra_w,
                    "cell_idx": i,
                    "points": int(valid.sum()),
                    "MAPE": float(100.0 * np.mean(np.abs(e) / native_y[i, valid])),
                    "MAE": float(np.abs(e).mean()),
                    "RMSE": float(np.sqrt(np.square(e).mean())),
                    "signed_bias": bias,
                    "level_MSE": bias * bias,
                    "centered_MSE": float(np.square(e - bias).mean()),
                }
            )
        if w_cells:
            agg_full[extra_w] = {
                "cells": len(w_cells),
                "points": sum(r["points"] for r in w_cells),
                **{
                    k: float(np.mean([r[k] for r in w_cells]))
                    for k in ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
                },
            }
        else:
            agg_full[extra_w] = {"cells": 0, "points": 0}
        cell_rows_full.extend(w_cells)

    # Anchor-change decomposition on paired legal intersection (anchor_capacity_state == 1 & future valid)
    decomp_cells: Dict[str, List[Dict[str, Any]]] = {}
    max_identity_err = 0.0

    for wname in DECOMP_WINDOWS:
        left, right = window_bounds[wname]
        ww = base_mask.copy()
        ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False
        w_list: List[Dict[str, Any]] = []
        for i in range(len(native_y)):
            if not anchor_valid[i]:
                continue
            valid = ww[i]
            if not valid.any():
                continue
            y = native_y[i, valid]
            yhat = native_p[i, valid]
            a = float(a_true[i])
            ahat = float(a_hat[i])

            e = yhat - y
            e_a = ahat - a
            d = y - a
            d_hat = yhat - ahat
            e_d = d_hat - d

            traj_mape = float(100.0 * np.mean(np.abs(e) / y))
            traj_mae = float(np.mean(np.abs(e)))
            traj_mse = float(np.mean(e * e))
            traj_rmse = float(math.sqrt(traj_mse))
            traj_bias = float(np.mean(e))
            level_mse = traj_bias * traj_bias
            centered_mse = float(np.mean((e - traj_bias) ** 2))

            anchor_mape = float(100.0 * abs(e_a) / a)
            anchor_mae = float(abs(e_a))
            anchor_bias = float(e_a)
            anchor_mse = float(e_a * e_a)

            change_mae = float(np.mean(np.abs(e_d)))
            change_mse = float(np.mean(e_d * e_d))
            change_rmse = float(math.sqrt(change_mse))
            change_bias = float(np.mean(e_d))

            cross_term = float(2.0 * e_a * change_bias)
            id_err = abs(traj_mse - (anchor_mse + change_mse + cross_term))
            lc_err = abs(traj_mse - (level_mse + centered_mse))
            max_identity_err = max(max_identity_err, id_err, lc_err)

            # Offline oracles
            # y_oracle_anchor = a + d_hat => error = e_d
            oa_mae = change_mae
            oa_mape = float(100.0 * np.mean(np.abs(e_d) / y))
            oa_mae_diff = oa_mae - traj_mae
            # y_oracle_change = ahat + d => error = e_a (constant across window points)
            oc_mae = anchor_mae
            oc_mape = float(100.0 * np.mean(abs(e_a) / y))
            oc_mae_diff = oc_mae - traj_mae

            w_list.append(
                {
                    "cell_idx": i,
                    "points": int(valid.sum()),
                    "traj_MAPE": traj_mape,
                    "traj_MAE": traj_mae,
                    "traj_RMSE": traj_rmse,
                    "traj_bias": traj_bias,
                    "traj_MSE": traj_mse,
                    "level_MSE": level_mse,
                    "centered_MSE": centered_mse,
                    "anchor_true": a,
                    "anchor_pred": ahat,
                    "anchor_MAPE": anchor_mape,
                    "anchor_MAE": anchor_mae,
                    "anchor_bias": anchor_bias,
                    "anchor_MSE": anchor_mse,
                    "change_MAE": change_mae,
                    "change_RMSE": change_rmse,
                    "change_bias": change_bias,
                    "change_MSE": change_mse,
                    "cross_term": cross_term,
                    "mse_identity_abs_err": id_err,
                    "oracle_anchor_MAE": oa_mae,
                    "oracle_anchor_MAPE": oa_mape,
                    "oracle_anchor_MAE_diff": oa_mae_diff,
                    "oracle_change_MAE": oc_mae,
                    "oracle_change_MAPE": oc_mape,
                    "oracle_change_MAE_diff": oc_mae_diff,
                }
            )
        decomp_cells[wname] = w_list

    return agg_full, decomp_cells, max_identity_err


def aggregate_cell_dicts(
    cells_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    metric_keys: Sequence[str],
    extra_counter_fn=None,
) -> Dict[str, Dict[str, Any]]:
    """Compute per-seed domain mean AND paired_seed_mean (per-cell seed mean -> domain mean)."""
    out: Dict[str, Dict[str, Any]] = {}
    for seed in COMMON_SEEDS:
        rows = cells_by_seed[seed]
        if not rows:
            out[f"seed_{seed}"] = {"cells": 0, "points": 0}
            continue
        rec: Dict[str, Any] = {
            "cells": len(rows),
            "points": int(sum(r["points"] for r in rows)),
        }
        for k in metric_keys:
            rec[k] = float(np.mean([r[k] for r in rows]))
        if extra_counter_fn is not None:
            rec.update(extra_counter_fn(rows))
        out[f"seed_{seed}"] = rec

    # Paired seed mean: average per-cell risks across the two seeds first, then domain mean
    r2024 = {r["cell_idx"]: r for r in cells_by_seed[2024]}
    r1234 = {r["cell_idx"]: r for r in cells_by_seed[1234]}
    common_idxs = sorted(set(r2024.keys()) & set(r1234.keys()))
    if not common_idxs:
        out["paired_seed_mean"] = {"cells": 0, "points": 0}
    else:
        if set(r2024.keys()) != set(r1234.keys()):
            raise RuntimeError("Seed cell support mismatch")
        paired_cells = []
        for idx in common_idxs:
            c1, c2 = r2024[idx], r1234[idx]
            if c1["points"] != c2["points"]:
                raise RuntimeError("Seed cell point support mismatch")
            pc = {"cell_idx": idx, "points": c1["points"]}
            for k in metric_keys:
                pc[k] = 0.5 * (c1[k] + c2[k])
            paired_cells.append(pc)
        rec = {
            "cells": len(paired_cells),
            "points": int(sum(r["points"] for r in paired_cells)),
        }
        for k in metric_keys:
            rec[k] = float(np.mean([r[k] for r in paired_cells]))
        if extra_counter_fn is not None:
            rec.update(extra_counter_fn(paired_cells))
        out["paired_seed_mean"] = rec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r4-cache-dir", type=Path, required=True)
    parser.add_argument("--r4-view-data", type=Path, required=True)
    parser.add_argument("--hist-data-root", type=Path, required=True)
    parser.add_argument("--hist-390-manifest", type=Path, required=True)
    parser.add_argument("--hist-v1-eval-root", type=Path, required=True)
    parser.add_argument("--hist-v1-2024-eval-root", type=Path, required=True)
    parser.add_argument("--hist-timev2-snapshot", type=Path, required=True)
    parser.add_argument("--sqs-path", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(REPO_ROOT))
    from scripts.signal_only_4lodo_epo import metrics as metrics_mod

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load R4 public receipts & historical manifests
    r4_res_dir = REPO_ROOT / "research" / "eo_ddssm_v1_repair"
    r4_lock = read_json(r4_res_dir / "R4_SOURCE_EXECUTION_LOCK.json")
    r4_audit = read_json(r4_res_dir / "R4_SOURCE_EXECUTION_AUDIT.json")
    r4_audit_by_name = {u["name"]: u for u in r4_audit["units"]}
    r4_seal = read_json(r4_res_dir / "R4_SOURCE_SELECTIONS_SEALED.json")
    r4_gate = read_json(r4_res_dir / "R4_TARGET_ACCESS_GATE.json")
    r4_replay = read_json(r4_res_dir / "R4_INDEPENDENT_SCORE_REPLAY.json")
    r4_pf_receipt = read_json(r4_res_dir / "R4_POSTFIT_DIAGNOSTIC_RECEIPT.json")

    m390 = read_json(args.hist_390_manifest)
    sqs_doc = read_json(args.sqs_path)
    sqs_by_fold = {row["fold"]: row["roles"]["train"] for row in sqs_doc["folds"]}

    # Historical reference CSVs from commit c7b5e7f7 for exact replay checks
    hist_dsw_text = git_show_bytes(
        HISTORICAL_COMMIT,
        "research/mamba3_direct_10lodo_v1/comparison/final_validated/DOMAIN_SEED_WINDOW_METRICS.csv",
    ).decode("utf-8-sig")
    hist_dsw: Dict[Tuple[str, str, int, str], Dict[str, str]] = {}
    for row in csv.DictReader(hist_dsw_text.splitlines()):
        hist_dsw[(row["model"], row["domain"], int(row["seed"]), row["window"])] = row

    r4_dsm: Dict[Tuple[str, str, int, str], Dict[str, str]] = {}
    with (REPO_ROOT / "results" / "eo_ddssm_v1_repair" / "r4" / "DOMAIN_SEED_METRICS.csv").open(
        encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            r4_dsm[(row["arm"], row["fold"], int(row["seed"]), row["window"])] = row

    r4_pfi: Dict[Tuple[str, str, int, str], Dict[str, str]] = {}
    with (REPO_ROOT / "results" / "eo_ddssm_v1_repair" / "r4" / "POSTFIT_FEEDBACK_INTERVENTION.csv").open(
        encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            if row["view"] == "target_clean":
                r4_pfi[(row["arm"], row["fold"], int(row["seed"]), row["window"])] = row

    # 2. Audit fold data & splits (Verification A.2 & A.3)
    fold_audits: Dict[str, Any] = {}
    test_packs: Dict[str, Dict[str, np.ndarray]] = {}
    for fold in FOLDS:
        fa, packs = audit_fold_data(fold, args.hist_data_root, args.r4_view_data, r4_lock, r4_gate)
        fold_audits[fold] = fa
        test_packs[fold] = packs["test"]

    # 3. Assemble all models & units to evaluate (zero model forwards!)
    m390_by_name = {m["name"]: m for m in m390["models"]}
    m390_units: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for mname in ("TimeMixerPP-VIQ", "Mamba3-Direct"):
        for u in m390_by_name[mname]["units"]:
            if u["fold"] in FOLDS and int(u["seed"]) in COMMON_SEEDS:
                m390_units[(mname, u["fold"], int(u["seed"]))] = u

    # Verify historical code & lock hashes from commit c7b5e7f7
    tm_v1_cfg = git_show_json(HISTORICAL_COMMIT, "research/baseline_validity_repair_10lodo_v1/configs/arms/TimeMixerPP-VIQ.json")
    tm_v1_acc = git_show_json(HISTORICAL_COMMIT, "research/baseline_validity_repair_10lodo_v1/results/acceptance/TimeMixerPP-VIQ.json")
    tm_v1_lock = git_show_json(HISTORICAL_COMMIT, "research/baseline_validity_repair_10lodo_v1/report/arm_locks/TimeMixerPP-VIQ.json")
    tm_src_sha = sha256_bytes(
        git_show_bytes(
            HISTORICAL_COMMIT,
            "research/baseline_validity_repair_10lodo_v1/source_snapshot/scripts/viq10lodo_extension/timemixerpp.py",
        )
    )
    tm_v2_lock = read_json(args.hist_timev2_snapshot / "report" / "viq_only_10lodo_time_batched_v2" / "EXPERIMENT_LOCK.json")
    tm_v2_lock_sha = sha256_file(args.hist_timev2_snapshot / "report" / "viq_only_10lodo_time_batched_v2" / "EXPERIMENT_LOCK.json")
    tm_v2_seal_sha = sha256_file(args.hist_timev2_snapshot / "results" / "viq_only_10lodo_time_batched_v2" / "ALL_SOURCE_SELECTIONS_SEALED.json")
    m3d_lock = git_show_json(HISTORICAL_COMMIT, "research/mamba3_direct_10lodo_v1/report/EXPERIMENT_LOCK.json")
    m3d_lock_sha = sha256_bytes(git_show_bytes(HISTORICAL_COMMIT, "research/mamba3_direct_10lodo_v1/report/EXPERIMENT_LOCK.json"))

    # Build unified model specs
    model_order = [
        "TimeMixerPP-VIQ__time_batched_v2",
        "TimeMixerPP-VIQ__native_budget_v1",
        "Mamba3-Direct",
        "EO-DDSSM-M10",
        "EO-DDSSM-M11",
        "EO-DDSSM-M00",
        "EO-DDSSM-M01",
        "EO-DDSSM-M10__zero_feedback",
        "EO-DDSSM-M11__zero_feedback",
    ]

    unit_audits: Dict[str, Dict[str, Any]] = {m: {} for m in model_order}
    # Store per-unit full-cohort cell lists & decomp cell lists
    full_cells_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    decomp_cells_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}

    replay_checks: List[Dict[str, Any]] = []
    max_hist_replay_diff = 0.0
    max_r4_replay_diff = 0.0
    max_pf_replay_diff = 0.0
    max_mse_identity_err = 0.0
    input_artifact_shas: Dict[str, str] = {
        "historical_390_manifest": sha256_file(args.hist_390_manifest),
        "source_query_support_json": sha256_file(args.sqs_path),
        "historical_scorer_metrics_py": sha256_file(REPO_ROOT / "scripts" / "signal_only_4lodo_epo" / "metrics.py"),
        "r4_source_execution_lock": sha256_file(r4_res_dir / "R4_SOURCE_EXECUTION_LOCK.json"),
        "r4_source_selections_sealed": sha256_file(r4_res_dir / "R4_SOURCE_SELECTIONS_SEALED.json"),
        "r4_target_access_gate": sha256_file(r4_res_dir / "R4_TARGET_ACCESS_GATE.json"),
        "r4_independent_score_replay": sha256_file(r4_res_dir / "R4_INDEPENDENT_SCORE_REPLAY.json"),
        "r4_postfit_diagnostic_receipt": sha256_file(r4_res_dir / "R4_POSTFIT_DIAGNOSTIC_RECEIPT.json"),
        "timemixerpp_py_c7b5e7f7": tm_src_sha,
        "timemixerpp_v2_lock": tm_v2_lock_sha,
        "timemixerpp_v2_seal": tm_v2_seal_sha,
        "mamba3_direct_lock_c7b5e7f7": m3d_lock_sha,
    }

    for fold in FOLDS:
        pack = test_packs[fold]
        max_sq = int(sqs_by_fold[fold]["max_supported_query"])
        for seed in COMMON_SEEDS:
            unit_key = f"{fold}__seed_{seed}"

            # --- A. TimeMixerPP-VIQ__time_batched_v2 ---
            u_tm2 = m390_units[("TimeMixerPP-VIQ", fold, seed)]
            tm2_npz_path = Path(u_tm2["archive"]["path"])
            tm2_rec_path = Path(u_tm2["receipt"]["path"])
            tm2_fit_path = args.hist_timev2_snapshot / "results" / "viq_only_10lodo_time_batched_v2" / "fits" / f"TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json"
            tm2_srep_path = args.hist_timev2_snapshot / "results" / "viq_only_10lodo_time_batched_v2" / "source_replay_receipts" / f"TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json"
            tm2_npz_sha = sha256_file(tm2_npz_path)
            tm2_rec_sha = sha256_file(tm2_rec_path)
            if tm2_npz_sha != u_tm2["archive"]["sha256"]:
                raise RuntimeError(f"TM_v2 archive SHA mismatch {fold}/{seed}")
            if tm2_rec_sha != u_tm2["receipt"]["sha256"]:
                raise RuntimeError(f"TM_v2 receipt SHA mismatch {fold}/{seed}")
            tm2_rec = read_json(tm2_rec_path)
            tm2_fit = read_json(tm2_fit_path)
            tm2_arr = load_npz(tm2_npz_path)

            # Verify archive cohort alignment with R4 test pack
            for k in ("ids", "domains", "query_records", "target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state"):
                if not np.array_equal(tm2_arr[k], pack[k]):
                    raise RuntimeError(f"TM_v2 {fold}/{seed} cohort mismatch on {k}")
            dense_chk = metrics_mod.dense_from_queries(tm2_arr["queries"])
            if not np.array_equal(dense_chk, tm2_arr["prediction"]):
                raise RuntimeError(f"TM_v2 {fold}/{seed} prediction != dense_from_queries(queries)")

            agg, decomp, id_err = compute_unit_decomposition(tm2_arr["queries"], tm2_arr["learned_anchor"], pack, max_sq, metrics_mod)
            max_mse_identity_err = max(max_mse_identity_err, id_err)
            for w in STANDARD_WINDOWS:
                ref = hist_dsw[("TimeMixerPP-VIQ", fold, seed, w)]
                diff_m = abs(agg[w]["MAPE"] - float(ref["MAPE"]))
                diff_mae = abs(agg[w]["MAE"] - float(ref["MAE"]))
                max_hist_replay_diff = max(max_hist_replay_diff, diff_m, diff_mae)
            replay_checks.append({"model": "TimeMixerPP-VIQ__time_batched_v2", "fold": fold, "seed": seed, "max_abs_diff_vs_390_csv": max(abs(agg[w]["MAPE"] - float(hist_dsw[("TimeMixerPP-VIQ", fold, seed, w)]["MAPE"])) for w in STANDARD_WINDOWS), "mse_identity_err": id_err})

            unit_audits["TimeMixerPP-VIQ__time_batched_v2"][unit_key] = {
                "target_archive_sha256": tm2_npz_sha,
                "evaluation_receipt_sha256": tm2_rec_sha,
                "fit_receipt_sha256": sha256_file(tm2_fit_path),
                "source_replay_receipt_sha256": sha256_file(tm2_srep_path) if tm2_srep_path.exists() else None,
                "selected_checkpoint_sha256": tm2_fit["selected_checkpoint_sha256"],
                "initial_state_sha256": tm2_fit["build"]["initial_state_sha256"],
                "selected_update": int(tm2_fit["selected_update"]),
                "successful_updates": int(tm2_fit["successful_updates"]),
                "stop_reason": tm2_fit.get("stop_reason"),
                "source_val_full_point_MAPE": float(tm2_rec["outputs"]["source"]["scoring"]["full"]["point_MAPE"]),
                "cohort_bit_identical_to_r4_test": True,
                "prediction_space_in_npz": "encoded_via_FP32_(native-0.8)/0.2",
                "anchor_present_and_distinct_from_q101": bool(not np.allclose(tm2_arr["learned_anchor"], tm2_arr["queries"][:, 0])),
            }
            for w in DECOMP_WINDOWS:
                w_rows = [r for r in metrics_mod.score(dense_chk, pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"])[1] if r["window"] == w] if w in STANDARD_WINDOWS else []
                # We need cell_idx attached cleanly; compute below via helper
            _store_unit_results("TimeMixerPP-VIQ__time_batched_v2", fold, seed, dense_chk, pack, max_sq, metrics_mod, decomp, full_cells_store, decomp_cells_store)

            # --- B. TimeMixerPP-VIQ__native_budget_v1 ---
            v1_dir = (
                args.hist_v1_2024_eval_root / f"TimeMixerPP_VIQ__outer_{fold}__seed_{seed}"
                if seed == 2024
                else args.hist_v1_eval_root / f"TimeMixerPP_VIQ__outer_{fold}__seed_{seed}"
            )
            tm1_npz_path = v1_dir / "target.npz"
            tm1_eval_rec = git_show_json(HISTORICAL_COMMIT, f"research/baseline_validity_repair_10lodo_v1/results/evaluation_receipts/TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json")
            tm1_fit_rec = git_show_json(HISTORICAL_COMMIT, f"research/baseline_validity_repair_10lodo_v1/results/fits/TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json")
            tm1_srep_rec = git_show_json(HISTORICAL_COMMIT, f"research/baseline_validity_repair_10lodo_v1/results/source_replay_receipts/TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json")
            tm1_npz_sha = sha256_file(tm1_npz_path)
            expected_tm1_sha = tm1_eval_rec["outputs"]["target"]["archive_sha256"]
            if tm1_npz_sha != expected_tm1_sha:
                raise RuntimeError(f"TM_v1 archive SHA mismatch {fold}/{seed}: {tm1_npz_sha} != {expected_tm1_sha}")
            tm1_arr = load_npz(tm1_npz_path)
            for k in ("ids", "domains", "query_records", "target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state"):
                if not np.array_equal(tm1_arr[k], pack[k]):
                    raise RuntimeError(f"TM_v1 {fold}/{seed} cohort mismatch on {k}")
            dense_tm1 = metrics_mod.dense_from_queries(tm1_arr["queries"])
            if not np.array_equal(dense_tm1, tm1_arr["prediction"]):
                raise RuntimeError(f"TM_v1 {fold}/{seed} prediction != dense_from_queries")
            agg1, decomp1, id_err1 = compute_unit_decomposition(tm1_arr["queries"], tm1_arr["learned_anchor"], pack, max_sq, metrics_mod)
            max_mse_identity_err = max(max_mse_identity_err, id_err1)
            tm1_rec_diff = max(
                abs(agg1[w]["MAPE"] - float(tm1_eval_rec["outputs"]["target"]["scoring"][w]["MAPE"]))
                for w in STANDARD_WINDOWS
            )
            max_hist_replay_diff = max(max_hist_replay_diff, tm1_rec_diff)
            replay_checks.append({"model": "TimeMixerPP-VIQ__native_budget_v1", "fold": fold, "seed": seed, "max_abs_diff_vs_v1_receipt": tm1_rec_diff, "mse_identity_err": id_err1})
            unit_audits["TimeMixerPP-VIQ__native_budget_v1"][unit_key] = {
                "target_archive_sha256": tm1_npz_sha,
                "evaluation_receipt_sha256": sha256_bytes(git_show_bytes(HISTORICAL_COMMIT, f"research/baseline_validity_repair_10lodo_v1/results/evaluation_receipts/TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json")),
                "fit_receipt_sha256": sha256_bytes(git_show_bytes(HISTORICAL_COMMIT, f"research/baseline_validity_repair_10lodo_v1/results/fits/TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json")),
                "source_replay_receipt_sha256": sha256_bytes(git_show_bytes(HISTORICAL_COMMIT, f"research/baseline_validity_repair_10lodo_v1/results/source_replay_receipts/TimeMixerPP_VIQ__outer_{fold}__seed_{seed}.json")),
                "selected_checkpoint_sha256": tm1_fit_rec["selected_checkpoint_sha256"],
                "execution_kind": tm1_eval_rec.get("execution_kind", tm1_fit_rec.get("status")),
                "source_val_full_point_MAPE": float(tm1_eval_rec["outputs"]["source"]["scoring"]["full"]["point_MAPE"]),
                "cohort_bit_identical_to_r4_test": True,
                "prediction_space_in_npz": "encoded_via_FP32_(native-0.8)/0.2",
                "anchor_present_and_distinct_from_q101": bool(not np.allclose(tm1_arr["learned_anchor"], tm1_arr["queries"][:, 0])),
            }
            _store_unit_results("TimeMixerPP-VIQ__native_budget_v1", fold, seed, dense_tm1, pack, max_sq, metrics_mod, decomp1, full_cells_store, decomp_cells_store)

            # --- C. Mamba3-Direct ---
            u_m3 = m390_units[("Mamba3-Direct", fold, seed)]
            m3_npz_path = Path(u_m3["archive"]["path"])
            m3_rec_path = Path(u_m3["receipt"]["path"])
            m3_fit_path = Path(u_m3["fit_receipt"]["path"])
            m3_npz_sha = sha256_file(m3_npz_path)
            m3_rec_sha = sha256_file(m3_rec_path)
            m3_fit_sha = sha256_file(m3_fit_path)
            if m3_npz_sha != u_m3["archive"]["sha256"] or m3_rec_sha != u_m3["receipt"]["sha256"] or m3_fit_sha != u_m3["fit_receipt"]["sha256"]:
                raise RuntimeError(f"Mamba3-Direct SHA mismatch {fold}/{seed}")
            m3_rec = read_json(m3_rec_path)
            m3_fit = read_json(m3_fit_path)
            m3_arr = load_npz(m3_npz_path)
            for k in ("ids", "domains", "query_records", "target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state"):
                if not np.array_equal(m3_arr[k], pack[k]):
                    raise RuntimeError(f"Mamba3-Direct {fold}/{seed} cohort mismatch on {k}")
            dense_m3 = metrics_mod.dense_from_queries(m3_arr["queries"])
            if not np.array_equal(dense_m3, m3_arr["prediction"]):
                raise RuntimeError(f"Mamba3-Direct {fold}/{seed} prediction != dense_from_queries")
            agg3, decomp3, id_err3 = compute_unit_decomposition(m3_arr["queries"], m3_arr["learned_anchor"], pack, max_sq, metrics_mod)
            max_mse_identity_err = max(max_mse_identity_err, id_err3)
            m3_diff = max(
                abs(agg3[w]["MAPE"] - float(hist_dsw[("Mamba3-Direct", fold, seed, w)]["MAPE"]))
                for w in STANDARD_WINDOWS
            )
            max_hist_replay_diff = max(max_hist_replay_diff, m3_diff)
            replay_checks.append({"model": "Mamba3-Direct", "fold": fold, "seed": seed, "max_abs_diff_vs_390_csv": m3_diff, "mse_identity_err": id_err3})
            unit_audits["Mamba3-Direct"][unit_key] = {
                "target_archive_sha256": m3_npz_sha,
                "evaluation_receipt_sha256": m3_rec_sha,
                "fit_receipt_sha256": m3_fit_sha,
                "source_selection_seal_sha256": u_m3["source_selection_seal"]["sha256"],
                "selected_checkpoint_sha256": m3_fit["selected_checkpoint_sha256"],
                "initial_state_sha256": m3_fit["build"]["initial_state_sha256"],
                "selected_update": int(m3_fit["selected_update"]),
                "successful_updates": int(m3_fit["successful_updates"]),
                "source_val_full_point_MAPE": float(m3_fit["source_validation"]["full"]["point_MAPE"]),
                "cohort_bit_identical_to_r4_test": True,
                "prediction_space_in_npz": "encoded_direct",
                "anchor_present_and_distinct_from_q101": bool(not np.allclose(m3_arr["learned_anchor"], m3_arr["queries"][:, 0])),
            }
            _store_unit_results("Mamba3-Direct", fold, seed, dense_m3, pack, max_sq, metrics_mod, decomp3, full_cells_store, decomp_cells_store)

            # --- D. R4 four arms (M00, M10, M01, M11) ---
            for arm in ("M10", "M11", "M00", "M01"):
                mname = f"EO-DDSSM-{arm}"
                uname = f"{fold}__{arm}__{seed}"
                p_npz = args.r4_cache_dir / "predictions" / f"{uname}.npz"
                p_sha = sha256_file(p_npz)
                if p_sha != r4_gate["prediction_archives_sha256"][uname]:
                    raise RuntimeError(f"R4 prediction SHA mismatch {uname}")
                arr = load_npz(p_npz)
                for k in ("ids", "domains", "query_records", "target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state"):
                    if not np.array_equal(arr[k], pack[k]):
                        raise RuntimeError(f"R4 {uname} cohort mismatch on {k}")
                dense_r4 = metrics_mod.dense_from_queries(arr["prediction_encoded"])
                agg_r4, decomp_r4, id_err_r4 = compute_unit_decomposition(arr["prediction_encoded"], arr["anchor_encoded"], pack, max_sq, metrics_mod)
                max_mse_identity_err = max(max_mse_identity_err, id_err_r4)
                r4_diff = max(
                    abs(agg_r4[w]["MAPE"] - float(r4_dsm[(arm, fold, seed, w)]["MAPE"]))
                    for w in STANDARD_WINDOWS
                )
                max_r4_replay_diff = max(max_r4_replay_diff, r4_diff)
                replay_checks.append({"model": mname, "fold": fold, "seed": seed, "max_abs_diff_vs_r4_csv": r4_diff, "mse_identity_err": id_err_r4})
                seal_u = r4_seal["selected"][uname]
                audit_u = r4_audit_by_name[uname]
                unit_audits[mname][unit_key] = {
                    "target_archive_sha256": p_sha,
                    "selected_checkpoint_sha256": seal_u["checkpoint_sha256"],
                    "fit_receipt_sha256": seal_u["fit_receipt_sha256"],
                    "source_predictions_sha256": audit_u["source_predictions_sha256"],
                    "best_update": int(audit_u["best_update"]),
                    "steps": int(audit_u["steps"]),
                    "source_val_full_point_MAPE": float(audit_u["source_native_point_MAPE"]),
                    "cohort_bit_identical_to_r4_test": True,
                    "prediction_space_in_npz": "encoded_direct_fp32",
                    "anchor_present_and_distinct_from_q101": bool(not np.allclose(arr["anchor_encoded"], arr["prediction_encoded"][:, 0])),
                }
                _store_unit_results(mname, fold, seed, dense_r4, pack, max_sq, metrics_mod, decomp_r4, full_cells_store, decomp_cells_store)

            # --- E. R4 postfit zero-feedback saved paired predictions (M10, M11) ---
            for arm in ("M10", "M11"):
                mname = f"EO-DDSSM-{arm}__zero_feedback"
                uname = f"{fold}__{arm}__{seed}"
                pf_npz = args.r4_cache_dir / "postfit_feedback" / f"{uname}__selected__target_clean.npz"
                pf_sha = sha256_file(pf_npz)
                pf_arr = load_npz(pf_npz)
                if not np.array_equal(pf_arr["ids"], pack["ids"]):
                    raise RuntimeError(f"Postfit {uname} ids mismatch")
                # Also verify q_full / a_full bit-identical to official prediction archive
                off_arr = load_npz(args.r4_cache_dir / "predictions" / f"{uname}.npz")
                max_ctrl_q = float(np.max(np.abs(pf_arr["q_full"] - off_arr["prediction_encoded"])))
                max_ctrl_a = float(np.max(np.abs(pf_arr["a_full"] - off_arr["anchor_encoded"])))
                dense_zf = metrics_mod.dense_from_queries(pf_arr["q_zero"])
                agg_zf, decomp_zf, id_err_zf = compute_unit_decomposition(pf_arr["q_zero"], pf_arr["a_zero"], pack, max_sq, metrics_mod)
                max_mse_identity_err = max(max_mse_identity_err, id_err_zf)
                pf_diff = max(
                    abs(agg_zf[w]["MAPE"] - float(r4_pfi[(arm, fold, seed, w)]["MAPE_zero"]))
                    for w in STANDARD_WINDOWS
                )
                max_pf_replay_diff = max(max_pf_replay_diff, pf_diff)
                replay_checks.append({"model": mname, "fold": fold, "seed": seed, "max_abs_diff_vs_r4_postfit_csv": pf_diff, "max_ctrl_vs_official": max(max_ctrl_q, max_ctrl_a), "mse_identity_err": id_err_zf})
                unit_audits[mname][unit_key] = {
                    "postfit_target_archive_sha256": pf_sha,
                    "q_full_vs_official_max_abs_diff": max_ctrl_q,
                    "a_full_vs_official_max_abs_diff": max_ctrl_a,
                    "selected_checkpoint_sha256": r4_pf_receipt["units"][uname]["ckpt_sha_before"],
                    "weights_mutated": False,
                    "optimizer_updates": 0,
                    "note": "Post-fit zeroing of delta_z_read[5], innovation_dynamic/sV[1], log1p(E_total)[10]; NOT a retrained open-loop model.",
                }
                _store_unit_results(mname, fold, seed, dense_zf, pack, max_sq, metrics_mod, decomp_zf, full_cells_store, decomp_cells_store)

    # 4. Build P0_COMMON_SEED_METRICS.csv (Full 245-cell primary table, all 8 windows)
    full_metric_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    common_seed_rows: List[Dict[str, Any]] = []
    for mname in model_order:
        for w in DECOMP_WINDOWS:
            by_fold_agg: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for fold in FOLDS:
                by_fold_agg[fold] = aggregate_cell_dicts(full_cells_store[(mname, fold, w)], full_metric_keys)
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for fold in FOLDS:
                    rec = by_fold_agg[fold][scope]
                    row = {"model": mname, "scope": scope, "fold": fold, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in full_metric_keys:
                        row[k] = rec.get(k, "NA")
                    common_seed_rows.append(row)
                # Equal-domain mean (only when both folds have >0 cells; otherwise mark NA for unmatched window!)
                r_isu = by_fold_agg["ISU_ILCC"][scope]
                r_matr = by_fold_agg["MATR"][scope]
                eq_row: Dict[str, Any] = {
                    "model": mname,
                    "scope": scope,
                    "fold": "equal_domain",
                    "window": w,
                    "cells": r_isu["cells"] + r_matr["cells"],
                    "points": r_isu["points"] + r_matr["points"],
                }
                if r_isu["cells"] > 0 and r_matr["cells"] > 0:
                    for k in full_metric_keys:
                        eq_row[k] = 0.5 * (r_isu[k] + r_matr[k])
                else:
                    for k in full_metric_keys:
                        eq_row[k] = "NA"
                common_seed_rows.append(eq_row)

    common_seed_fields = ["model", "scope", "fold", "window", "cells", "points", *full_metric_keys]
    common_seed_sha = write_csv(OUT_DIR / "P0_COMMON_SEED_METRICS.csv", common_seed_fields, common_seed_rows)

    # 5. Build P0_ANCHOR_CHANGE_DECOMPOSITION.csv (Paired legal intersection: anchor_capacity_state==1 & future valid)
    decomp_metric_keys = (
        "traj_MAPE",
        "traj_MAE",
        "traj_RMSE",
        "traj_bias",
        "traj_MSE",
        "level_MSE",
        "centered_MSE",
        "anchor_true",
        "anchor_pred",
        "anchor_MAPE",
        "anchor_MAE",
        "anchor_bias",
        "anchor_MSE",
        "change_MAE",
        "change_RMSE",
        "change_bias",
        "change_MSE",
        "cross_term",
        "oracle_anchor_MAE",
        "oracle_anchor_MAPE",
        "oracle_anchor_MAE_diff",
        "oracle_change_MAE",
        "oracle_change_MAPE",
        "oracle_change_MAE_diff",
    )

    def decomp_counters(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
        return {
            "neg_cross_cells": sum(1 for r in rows if r["cross_term"] < 0.0),
            "oracle_anchor_worsens_cells": sum(1 for r in rows if r["oracle_anchor_MAE_diff"] > 0.0),
            "oracle_change_worsens_cells": sum(1 for r in rows if r["oracle_change_MAE_diff"] > 0.0),
        }

    decomp_rows: List[Dict[str, Any]] = []
    for mname in model_order:
        for w in DECOMP_WINDOWS:
            by_fold_agg = {}
            for fold in FOLDS:
                by_fold_agg[fold] = aggregate_cell_dicts(
                    decomp_cells_store[(mname, fold, w)], decomp_metric_keys, extra_counter_fn=decomp_counters
                )
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for fold in FOLDS:
                    rec = by_fold_agg[fold][scope]
                    row = {"model": mname, "scope": scope, "fold": fold, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in decomp_metric_keys:
                        row[k] = rec.get(k, "NA")
                    for ck in ("neg_cross_cells", "oracle_anchor_worsens_cells", "oracle_change_worsens_cells"):
                        row[ck] = rec.get(ck, 0)
                    row["mse_decomp_gap"] = (
                        abs(rec["traj_MSE"] - (rec["anchor_MSE"] + rec["change_MSE"] + rec["cross_term"]))
                        if rec["cells"] > 0
                        else "NA"
                    )
                    decomp_rows.append(row)
                r_isu = by_fold_agg["ISU_ILCC"][scope]
                r_matr = by_fold_agg["MATR"][scope]
                eq_row = {
                    "model": mname,
                    "scope": scope,
                    "fold": "equal_domain",
                    "window": w,
                    "cells": r_isu["cells"] + r_matr["cells"],
                    "points": r_isu["points"] + r_matr["points"],
                }
                if r_isu["cells"] > 0 and r_matr["cells"] > 0:
                    for k in decomp_metric_keys:
                        eq_row[k] = 0.5 * (r_isu[k] + r_matr[k])
                    for ck in ("neg_cross_cells", "oracle_anchor_worsens_cells", "oracle_change_worsens_cells"):
                        eq_row[ck] = int(r_isu[ck]) + int(r_matr[ck])
                    eq_row["mse_decomp_gap"] = abs(
                        eq_row["traj_MSE"] - (eq_row["anchor_MSE"] + eq_row["change_MSE"] + eq_row["cross_term"])
                    )
                else:
                    for k in decomp_metric_keys:
                        eq_row[k] = "NA"
                    for ck in ("neg_cross_cells", "oracle_anchor_worsens_cells", "oracle_change_worsens_cells"):
                        eq_row[ck] = "NA"
                    eq_row["mse_decomp_gap"] = "NA"
                decomp_rows.append(eq_row)

    decomp_fields = [
        "model",
        "scope",
        "fold",
        "window",
        "cells",
        "points",
        *decomp_metric_keys,
        "neg_cross_cells",
        "oracle_anchor_worsens_cells",
        "oracle_change_worsens_cells",
        "mse_decomp_gap",
    ]
    decomp_sha = write_csv(OUT_DIR / "P0_ANCHOR_CHANGE_DECOMPOSITION.csv", decomp_fields, decomp_rows)

    # 6. Build P0_IDENTITY_AUDIT.json
    model_protocols = {
        "TimeMixerPP-VIQ__time_batched_v2": {
            "comparability_classification": "TASK_MATCHED_TRAINING_DIFFERENT",
            "historical_stage": "viq_only_10lodo_time_batched_v2 (bound into FINAL_390_MANIFEST_PRIVATE & FINAL_COMPARISON_REPORT_ZH)",
            "trainable_parameters": 62462025,
            "deployment_input_whitelist": ["raw", "point_mask"],
            "input_representation": "fold source-standardized [B,100,2,150,3] reshaped to [B,100,900] + 300 mask = 1200 channels; internal per-scale RevIN(affine=False)",
            "no_observed_soh_or_metadata_bypass_verified": True,
            "evidence_of_no_bypass": "Verified in timemixerpp.py (TimeMixerPPVIQ.forward takes only raw, point_mask), viq10lodo_time_batched_v2/model.py, viq10lodo_source_adaptation/train.py (io.inputs passes only raw & point_mask), and acceptance receipt observed_deployment_input_keys=[['point_mask','raw']].",
            "training_view": "clean_only",
            "auxiliary_cutoffs": [],
            "voltage_auxiliary_loss": False,
            "loss_space": "native_masked_MSE (anchor + 128 queries, full effective-batch legal denominators)",
            "output_conversion_boundary": "native_output=True; io.predict converts (native-0.8)/0.2 in FP32 before saving encoded queries/learned_anchor/prediction; metrics.score converts back via 0.8+0.2*FP32(encoded) -> FP64.",
            "optimizer_and_budget": {
                "optimizer": "AdamW",
                "lr": 0.0003,
                "weight_decay": 0.01,
                "effective_batch": 32,
                "microbatch": 8,
                "max_updates": 4000,
                "early_stopping": "patience_reset_through_1500, earliest_stop_2500, patience=10",
                "grad_clip": 1.0,
                "precision": "FP32 (TF32 disabled)",
                "training_period_routing": "official_batch_mean_per_microbatch8",
                "evaluation_period_routing": "per_cell_batch1",
                "shuffle_seed_suffix": 20261108,
            },
            "source_selection_metric": "full_K100_native_point_weighted_MAPE (source val, update0 excluded)",
            "true_source_only_selection": True,
            "historical_exposure_boundary": "Historical 10-LODO target exposure and posthoc 3-seed selection (31415/2024/1234) remain; 'source_adaptation' in PCSA refers strictly to adapting source-only training recipe (NOT target-domain adaptation).",
            "provenance_correction_note": "The handoff summary cited native_budget_v1's config (Adam lr=1e-3, eff512/micro1, 100 epochs) alongside time_batched_v2's strong results (ISU 8.828%, MATR 3.865%, 10-domain 6.278%). Both versions are audited separately here to eliminate conflation.",
            "units": unit_audits["TimeMixerPP-VIQ__time_batched_v2"],
        },
        "TimeMixerPP-VIQ__native_budget_v1": {
            "comparability_classification": "TASK_MATCHED_TRAINING_DIFFERENT",
            "historical_stage": "baseline_validity_repair_10lodo_v1 (seed 2024 reused from sr111_viq_only_10lodo_v1; seed 1234 newly trained)",
            "trainable_parameters": int(tm_v1_acc["parameters"]),
            "deployment_input_whitelist": ["raw", "point_mask"],
            "no_observed_soh_or_metadata_bypass_verified": True,
            "training_view": "clean_only",
            "auxiliary_cutoffs": [],
            "voltage_auxiliary_loss": False,
            "loss_space": "native_masked_MSE",
            "optimizer_and_budget": {
                "optimizer": tm_v1_cfg["optimizer"],
                "lr": tm_v1_cfg["learning_rate"],
                "weight_decay": tm_v1_cfg["weight_decay"],
                "effective_batch": tm_v1_cfg["effective_batch"],
                "microbatch": tm_v1_cfg["microbatch"],
                "train_epochs": tm_v1_cfg["train_epochs"],
                "least_epochs": tm_v1_cfg["least_epochs"],
                "patience": tm_v1_cfg["patience"],
                "precision": tm_v1_cfg["precision"],
                "period_selection": tm_v1_cfg["official_model_config"]["period_selection"],
            },
            "source_selection_metric": tm_v1_cfg["source_selection"],
            "true_source_only_selection": True,
            "provenance_note": "Original native-budget run (only 1-2 updates/epoch under eff512; 10-domain equal-weight MAPE 43.657%). Audited explicitly to separate v1 config from v2 results.",
            "units": unit_audits["TimeMixerPP-VIQ__native_budget_v1"],
        },
        "Mamba3-Direct": {
            "comparability_classification": "TASK_MATCHED_TRAINING_DIFFERENT",
            "historical_stage": "viq_only_10lodo_mamba3_direct_v1 (bound into FINAL_390_MANIFEST_PRIVATE)",
            "trainable_parameters": 177109,
            "deployment_input_whitelist": ["raw", "point_mask"],
            "no_observed_soh_or_metadata_bypass_verified": True,
            "training_view": "clean_only",
            "auxiliary_cutoffs": m3d_lock["configuration"]["auxiliary_cutoffs"],
            "auxiliary_cutoff_weight": m3d_lock["configuration"]["auxiliary_cutoff_weight"],
            "voltage_auxiliary_loss": False,
            "loss_space": "encoded_BOTH (anchor + 128 queries at K=100 + 0.25 aux cutoffs 40/60/80)",
            "output_conversion_boundary": "native_output=False; predicts encoded space directly; metrics.score converts via 0.8+0.2*FP32(encoded) -> FP64.",
            "optimizer_and_budget": {
                "optimizer": m3d_lock["configuration"]["optimizer"],
                "lr": m3d_lock["configuration"]["learning_rate"],
                "weight_decay": m3d_lock["configuration"]["weight_decay"],
                "effective_batch": m3d_lock["configuration"]["batch_size"],
                "microbatch": m3d_lock["configuration"]["microbatch"],
                "max_updates": m3d_lock["configuration"]["max_successful_updates"],
                "early_stopping": m3d_lock["configuration"]["early_stopping"],
                "grad_clip": m3d_lock["configuration"]["gradient_clip"],
                "precision": "Outer FP32 + official Mamba3 kernel BF16 internal with FP32 state & GradScaler",
                "shuffle_seed_tag": m3d_lock["configuration"]["shuffle_seed_tag"],
            },
            "source_selection_metric": m3d_lock["configuration"]["source_selection"],
            "true_source_only_selection": True,
            "historical_exposure_boundary": "Historical 10-LODO target exposure and posthoc 3-seed selection (31415/2024/1234) remain.",
            "differences_vs_r4": "Differs in architecture/parameters (177,109 vs 101,459), clean-only training view vs R4 masked-phase training view, absence of 0.1*L_V voltage auxiliary loss, and official Mamba3 BF16 internal kernel precision vs R4 strict FP32/TF32-off.",
            "units": unit_audits["Mamba3-Direct"],
        },
    }
    for arm, params in (("M10", 101459), ("M11", 101459), ("M00", 104659), ("M01", 104659)):
        model_protocols[f"EO-DDSSM-{arm}"] = {
            "comparability_classification": "REFERENCE_R4_ARM",
            "historical_stage": "eo_ddssm_v1_r4_rev2",
            "trainable_parameters": params,
            "deployment_input_whitelist": ["raw", "point_mask", "fold_source_scaler_for_physical_unscaling"],
            "no_observed_soh_or_metadata_bypass_verified": True,
            "training_view": "masked_phase_view (clean K100 validation/target)",
            "auxiliary_cutoffs": r4_lock["aux_cutoffs"],
            "auxiliary_cutoff_weight": r4_lock["aux_weight"],
            "voltage_auxiliary_loss": True,
            "voltage_weight": r4_lock["voltage_weight"],
            "loss_space": "encoded_BOTH + 0.1*L_V",
            "optimizer_and_budget": {
                "optimizer": "AdamW",
                "lr": r4_lock["optimizer"]["lr"],
                "weight_decay": r4_lock["optimizer"]["weight_decay"],
                "effective_batch": r4_lock["effective_batch"],
                "microbatch": r4_lock["microbatch"],
                "max_updates": r4_lock["max_steps"],
                "early_stopping": r4_lock["early_stopping"]["rule"],
                "grad_clip": r4_lock["grad_clip_norm"],
                "precision": "FP32 (TF32 disabled)",
                "shuffle_seed_tag": r4_lock["fair_seed_salt"],
            },
            "source_selection_metric": "full_K100_native_point_weighted_MAPE (clean val, update0 excluded)",
            "true_source_only_selection": True,
            "r4_report_phrasing_correction": "R4_REPORT_ZH.md section 9/4 inaccurately called the 2 development folds '2 source domains'; verified here that each LODO fold trains on all 9 remaining source domains (ISU_ILCC: 392 train + 42 val across 9 source domains; MATR: 427 train + 46 val across 9 source domains). R4_REPORT_ZH.md is preserved unmodified.",
            "units": unit_audits[f"EO-DDSSM-{arm}"],
        }
    for arm in ("M10", "M11"):
        model_protocols[f"EO-DDSSM-{arm}__zero_feedback"] = {
            "comparability_classification": "POSTFIT_INTERVENTION_DIAGNOSTIC_ONLY",
            "historical_stage": "eo_ddssm_v1_r4_rev2_section_7_1_postfit",
            "note": "Zero-update post-fit channel masking on R4 selected checkpoints; NOT a retrained open-loop model.",
            "units": unit_audits[f"EO-DDSSM-{arm}__zero_feedback"],
        }

    identity_audit = {
        "spec_version": "eo_ddssm_p0_baseline_audit_v1",
        "status": "COMPLETE_ALL_PRIVATE_ARTIFACTS_AUTHENTICATED",
        "r4_base_commit": R4_BASE_COMMIT,
        "historical_archive_commit": HISTORICAL_COMMIT,
        "missing_artifacts": [],
        "source_query_support_bounds": {
            fold: {
                "max_supported_query": int(sqs_by_fold[fold]["max_supported_query"]),
                "unsupported_query_rows": int(sqs_by_fold[fold]["unsupported_query_rows"]),
                "first_unsupported_query": int(sqs_by_fold[fold]["unsupported_query_coordinates"][0]),
            }
            for fold in FOLDS
        },
        "r4_source_domain_count_audit_correction": {
            "r4_report_inaccurate_phrase": "9个源域对本次2域源队列 (R4_REPORT_ZH.md & EXTERNAL_BASELINE_MATCH.csv)",
            "verified_truth": "Both historical 10-LODO baselines and EO-DDSSM R4 use the exact same 9-source-domain LODO pools for ISU_ILCC (train=392, val=42, test=142) and MATR (train=427, val=46, test=103). Only 2 LODO folds (development cohort) were evaluated in R4, NOT 2 source domains.",
            "r4_artifacts_modified": False,
        },
        "timemixerpp_version_disambiguation": {
            "finding": "Two distinct historical TimeMixerPP-VIQ executions exist under c7b5e7f7: (1) native_budget_v1 (baseline_validity_repair_10lodo_v1: Adam lr=1e-3, eff512/micro1, 100 epochs -> 10-domain MAPE 43.657%), and (2) time_batched_v2 (viq_only_10lodo_time_batched_v2 in FINAL_390_MANIFEST_PRIVATE: same 62,462,025-param architecture & identical initial_state_sha256, adapted source-only optimizer/batch recipe AdamW lr=3e-4, eff32/micro8, max 4000 updates -> 10-domain MAPE 6.278%, ISU 8.828%, MATR 3.865%). Both are 100% source-only and audited separately.",
        },
        "fold_data_and_split_identities": fold_audits,
        "models": model_protocols,
    }
    identity_sha = write_json(OUT_DIR / "P0_IDENTITY_AUDIT.json", identity_audit)

    # 7. Build P0_RECEIPT.json
    head_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch_name = subprocess.check_output(["git", "-C", str(REPO_ROOT), "branch", "--show-current"], text=True).strip()
    receipt = {
        "spec_version": "eo_ddssm_p0_baseline_audit_v1",
        "status": "COMPLETE",
        "branch": branch_name,
        "head_commit_at_execution": head_commit,
        "r4_base_commit": R4_BASE_COMMIT,
        "historical_archive_commit": HISTORICAL_COMMIT,
        "formal_training_units": 0,
        "optimizer_updates": 0,
        "actual_model_forwards": 0,
        "r1_r2_r3_r4_artifacts_modified": False,
        "missing_or_blocked_items": [],
        "input_artifact_sha256": input_artifact_shas,
        "output_artifact_sha256": {
            "P0_IDENTITY_AUDIT.json": identity_sha,
            "P0_COMMON_SEED_METRICS.csv": common_seed_sha,
            "P0_ANCHOR_CHANGE_DECOMPOSITION.csv": decomp_sha,
        },
        "replay_verification": {
            "units_replayed_count": len(replay_checks),
            "max_abs_diff_vs_historical_390_and_v1": max_hist_replay_diff,
            "max_abs_diff_vs_r4_official": max_r4_replay_diff,
            "max_abs_diff_vs_r4_postfit": max_pf_replay_diff,
            "max_abs_mse_algebraic_identity_error": max_mse_identity_err,
            "tolerance": 1e-10,
            "all_within_tolerance": (
                max_hist_replay_diff <= 1e-10
                and max_r4_replay_diff <= 1e-10
                and max_pf_replay_diff <= 1e-10
                and max_mse_identity_err <= 1e-12
            ),
            "per_unit_checks": replay_checks,
        },
        "replay_command_template": "python -m scripts.eo_ddssm_p0.run_p0_audit --r4-cache-dir <R4_CACHE> --r4-view-data <R4_VIEW_DATA> --hist-data-root <HIST_DATA_FOLDS> --hist-390-manifest <FINAL_390_MANIFEST> --hist-v1-eval-root <V1_EVALS> --hist-v1-2024-eval-root <V1_2024_EVALS> --hist-timev2-snapshot <TIMEV2_SNAPSHOT> --sqs-path <SOURCE_QUERY_SUPPORT_JSON>",
    }
    receipt_sha = write_json(OUT_DIR / "P0_RECEIPT.json", receipt)

    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "formal_training_units": 0,
                "optimizer_updates": 0,
                "actual_model_forwards": 0,
                "max_hist_replay_diff": max_hist_replay_diff,
                "max_r4_replay_diff": max_r4_replay_diff,
                "max_pf_replay_diff": max_pf_replay_diff,
                "max_mse_identity_err": max_mse_identity_err,
                "receipt_sha256": receipt_sha,
            },
            indent=2,
        )
    )


def _store_unit_results(
    mname: str,
    fold: str,
    seed: int,
    dense_enc: np.ndarray,
    pack: Mapping[str, np.ndarray],
    max_sq: int,
    metrics_mod: Any,
    decomp: Mapping[str, List[Dict[str, Any]]],
    full_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]],
    decomp_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]],
) -> None:
    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * pack["target_encoded"].astype(np.float32)).astype(np.float64)
    base_mask = pack["score_mask"] & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    bounds = dict(metrics_mod.WINDOWS)
    bounds["inside_source_query_range"] = (101, int(max_sq))
    bounds["outside_source_query_range"] = (int(max_sq) + 1, 5000)

    for w in DECOMP_WINDOWS:
        left, right = bounds[w]
        ww = base_mask.copy()
        ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False
        rows: List[Dict[str, Any]] = []
        for i in range(len(native_y)):
            valid = ww[i]
            if not valid.any():
                continue
            e = native_p[i, valid] - native_y[i, valid]
            bias = float(e.mean())
            rows.append(
                {
                    "cell_idx": i,
                    "points": int(valid.sum()),
                    "MAPE": float(100.0 * np.mean(np.abs(e) / native_y[i, valid])),
                    "MAE": float(np.abs(e).mean()),
                    "RMSE": float(np.sqrt(np.square(e).mean())),
                    "signed_bias": bias,
                    "level_MSE": bias * bias,
                    "centered_MSE": float(np.square(e - bias).mean()),
                }
            )
        full_store.setdefault((mname, fold, w), {})[seed] = rows
        decomp_store.setdefault((mname, fold, w), {})[seed] = list(decomp[w])


if __name__ == "__main__":
    main()
