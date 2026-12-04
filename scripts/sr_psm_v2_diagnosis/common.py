"""Shared utilities, frozen model loaders, clean-cache builders, alignment, and decomposition helpers for SR-PSM V2-Diagnosis."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1b import router as p1b_router
from scripts.eo_ddssm_v1 import geometry as geom
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.sr_psm_v2 import common as v2_c
from scripts.sr_psm_v2.model import SRPSMModel

DIAG_SPEC_VERSION = "sr_psm_v2_diagnosis_v1"
DIAG_RESEARCH_DIR = v2_c.ROOT / "research" / "sr_psm_v2_diagnosis"
DIAG_CACHE_DIR = v2_c.ROOT / ".cache" / "sr_psm_v2_diagnosis"
FEATURES_DIR = DIAG_CACHE_DIR / "features"

FOLDS: Tuple[str, ...] = ("ISU_ILCC", "MATR")
SEEDS: Tuple[int, ...] = (2024, 1234)
RIDGE_ALPHA: float = 10.0
LOGREG_C: float = 1.0
BOOTSTRAP_SEED: int = 20261204
BOOTSTRAP_RESAMPLES: int = 2000
SCALE_FACTORS: Tuple[float, ...] = (0.8, 1.25)
SENSITIVITY_HORIZONS_CYCLES: Tuple[int, ...] = (500, 1000, 3000, 4900)
MAX_SUBSTEP_CYCLES: int = v2_c.DEFAULT_MAX_SUBSTEP_CYCLES

NATIVE_OFFSET_F32 = np.float32(0.8)
NATIVE_SCALE_F32 = np.float32(0.2)

SOURCE_SUPPORT_MAX_BY_FOLD: Dict[str, int] = {
    "ISU_ILCC": 3187,
    "MATR": 4884,
}
DENSE_SUPPORT_MAX_BY_FOLD: Dict[str, int] = {
    "ISU_ILCC": 3197,
    "MATR": 4904,
}


def to_native_f64(encoded: np.ndarray) -> np.ndarray:
    """Convert encoded SOH to native SOH matching metrics.py FP32->FP64 convention."""
    arr32 = np.asarray(encoded, dtype=np.float32)
    return (NATIVE_OFFSET_F32 + NATIVE_SCALE_F32 * arr32).astype(np.float64)


def to_encoded_f32(native: np.ndarray) -> np.ndarray:
    """Convert native SOH back to FP32 encoded SOH."""
    return ((np.asarray(native, dtype=np.float64) - 0.8) / 0.2).astype(np.float32)


def align_indices_by_id(ref_ids: Sequence[Any], other_ids: Sequence[Any], *, label: str = "") -> np.ndarray:
    """Return index permutation ``perm`` so ``other_ids[perm] == ref_ids``; raises on mismatch."""
    ref_list = [str(x) for x in ref_ids]
    oth_list = [str(x) for x in other_ids]
    if len(ref_list) != len(oth_list):
        raise ValueError(f"ID count mismatch ({label}): ref={len(ref_list)} vs other={len(oth_list)}")
    if len(set(ref_list)) != len(ref_list) or len(set(oth_list)) != len(oth_list):
        raise ValueError(f"Duplicate battery IDs detected ({label})")
    pos_map = {bid: idx for idx, bid in enumerate(oth_list)}
    if set(pos_map.keys()) != set(ref_list):
        missing = sorted(set(ref_list) - set(pos_map.keys()))[:5]
        extra = sorted(set(pos_map.keys()) - set(ref_list))[:5]
        raise ValueError(f"ID set mismatch ({label}): missing={missing}, extra={extra}")
    perm = np.asarray([pos_map[bid] for bid in ref_list], dtype=np.int64)
    return perm


def load_c0_model(
    fold: str,
    seed: int,
    ckpt_path: Any,
    device: torch.device,
) -> p1b_router.P1BAsymmetricModel:
    """Load sealed P1-B1 Route-10 model strictly in eval mode."""
    cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = p1b_router.P1BAsymmetricModel("Route-10", cal, seed=int(seed)).to(device=device, dtype=torch.float32)
    model.core.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_v2_model(
    arm: str,
    fold: str,
    seed: int,
    ckpt_path: Any,
    device: torch.device,
    *,
    max_substep: int = MAX_SUBSTEP_CYCLES,
) -> SRPSMModel:
    """Load sealed SR-PSM V2 model strictly in eval mode."""
    cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SRPSMModel(arm, cal, seed=int(seed), max_substep_cycles=int(max_substep)).to(
        device=device, dtype=torch.float32
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_clean_cache_from_viq(
    physical_viq: np.ndarray,
    point_mask: np.ndarray,
    cal: Mapping[str, Any],
    *,
    role: str = "val",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build clean (unmasked) static reference cache matching R1 geometry and fold calibration."""
    fb_qref = float(cal["qref_fallback_Ah"])
    qref_info = geom.compute_qref_first20(
        physical_viq,
        point_mask,
        fallback_qref=fb_qref,
        cutoff=100,
    )
    cache, diag = geom.build_static_cache_batch(
        physical_viq,
        point_mask,
        qref_info["Qref"],
        qref_info["Qref_fallback"],
        role=role,
        view_mode="clean",
        cutoff=100,
    )
    geom.apply_calib_v_norm(cache, dict(cal))
    return cache, diag


def get_or_build_clean_cache(
    fold: str,
    role: str,
    *,
    allow_target: bool = False,
) -> Dict[str, np.ndarray]:
    """Load clean static cache for val/test, or build and cache clean cache for source-train."""
    if role in ("val", "test"):
        return v2_c.load_fold_static_cache(fold, role, allow_target=allow_target)
    if role != "train":
        raise ValueError(f"Unknown role {role!r}")

    DIAG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DIAG_CACHE_DIR / f"{fold}_train_clean.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as zf:
            return {k: zf[k] for k in zf.files}

    pack = v2_c.load_fold_data(fold, "train", allow_target=False)
    train_masked = v2_c.load_fold_static_cache(fold, "train", allow_target=False)
    cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
    clean_cache, _ = build_clean_cache_from_viq(pack["physical"], pack["point_mask"], cal, role="train")
    if int(clean_cache["Qref_fallback"].sum()) != 0:
        raise RuntimeError(f"Unexpected Qref fallback in {fold}/train_clean")
    if not np.allclose(clean_cache["Qref"], train_masked["Qref"], atol=1e-6, rtol=0.0):
        raise RuntimeError(f"Qref mismatch between train_clean and train_masked on {fold}")
    v2_c.atomic_npz_save(cache_path, **clean_cache)
    return clean_cache


def _safe_ols_slope(s_vals: np.ndarray, y_vals: np.ndarray) -> float:
    if len(s_vals) < 2:
        return float("nan")
    sx = s_vals - np.mean(s_vals)
    denom = float(np.dot(sx, sx))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(sx, y_vals - np.mean(y_vals)) / denom)


def compute_decomposition(
    dense_enc: np.ndarray,
    anchor_enc: np.ndarray,
    pack: Mapping[str, np.ndarray],
    *,
    window_mask_extra: Optional[np.ndarray] = None,
    valid_cell_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute full-cohort and valid-anchor-intersection metrics with exact Anchor-Change MSE identity."""
    n = len(pack["ids"])
    native_p = to_native_f64(dense_enc)
    native_y = to_native_f64(pack["target_encoded"])
    a_hat = to_native_f64(anchor_enc)
    a_true = to_native_f64(pack["anchor_label_encoded"])
    a_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
    if valid_cell_mask is not None:
        a_valid = a_valid & np.asarray(valid_cell_mask, dtype=bool)

    cycles = np.arange(1, 5001, dtype=np.float64)
    s_grid = (cycles - 100.0) / 1000.0
    m_base = (
        np.array(pack["score_mask"], dtype=bool, copy=True)
        & (cycles[None, :] >= 101)
        & np.isfinite(native_y)
        & (native_y > 0.01)
    )
    if window_mask_extra is not None:
        m_base = m_base & np.asarray(window_mask_extra, dtype=bool)

    # Full-cohort (no fabricated anchors) cell metrics & point-weighted metrics
    full_rows: List[Dict[str, Any]] = []
    domains = np.asarray(pack["domains"]).astype(str)
    for i in range(n):
        m = m_base[i]
        if not m.any():
            continue
        p_i = native_p[i, m]
        y_i = native_y[i, m]
        e_i = p_i - y_i
        full_rows.append(
            {
                "cell_idx": i,
                "battery_id": str(pack["ids"][i]),
                "domain": domains[i],
                "points": int(m.sum()),
                "traj_MAPE": float(100.0 * np.mean(np.abs(e_i) / y_i)),
                "traj_MAE": float(np.mean(np.abs(e_i))),
                "traj_MSE": float(np.mean(e_i**2)),
                "bias": float(np.mean(e_i)),
            }
        )

    full_pts = int(sum(r["points"] for r in full_rows))
    if full_pts > 0:
        # Point-weighted across all scored full_rows cells
        m_full_mask = m_base.copy()
        full_point_mape = float(
            100.0 * np.mean(np.abs(native_p[m_full_mask] - native_y[m_full_mask]) / native_y[m_full_mask])
        )
        # Domain-equal macro MAPE matching metrics.score()
        dom_mapes = [
            float(np.mean([r["traj_MAPE"] for r in full_rows if r["domain"] == dom]))
            for dom in sorted(set(r["domain"] for r in full_rows))
        ]
        full_domain_macro_mape = float(np.mean(dom_mapes))
        full_cell_macro_mape = float(np.mean([r["traj_MAPE"] for r in full_rows]))
        full_dom_maes = [
            float(np.mean([r["traj_MAE"] for r in full_rows if r["domain"] == dom]))
            for dom in sorted(set(r["domain"] for r in full_rows))
        ]
        full_domain_macro_mae = float(np.mean(full_dom_maes))
        full_dom_rmses = [
            float(np.mean([np.sqrt(r["traj_MSE"]) for r in full_rows if r["domain"] == dom]))
            for dom in sorted(set(r["domain"] for r in full_rows))
        ]
        full_domain_macro_rmse = float(np.mean(full_dom_rmses))
    else:
        full_point_mape = float("nan")
        full_domain_macro_mape = float("nan")
        full_cell_macro_mape = float("nan")
        full_domain_macro_mae = float("nan")
        full_domain_macro_rmse = float("nan")

    # Valid-anchor intersection decomposition
    inter_rows: List[Dict[str, Any]] = []
    max_id_err = 0.0
    m_inter_mask = np.zeros_like(m_base, dtype=bool)
    for i in range(n):
        m = m_base[i]
        if not (a_valid[i] and m.any()):
            continue
        m_inter_mask[i] = m
        p_i = native_p[i, m]
        y_i = native_y[i, m]
        ea = float(a_hat[i] - a_true[i])
        ed = (p_i - a_hat[i]) - (y_i - a_true[i])
        traj_e = p_i - y_i
        traj_mse = float(np.mean(traj_e**2))
        anc_mse = float(ea * ea)
        chg_mse = float(np.mean(ed**2))
        cross = float(2.0 * ea * np.mean(ed))
        max_id_err = max(max_id_err, abs(traj_mse - (anc_mse + chg_mse + cross)))

        slope_hat = _safe_ols_slope(s_grid[m], p_i)
        slope_true = _safe_ols_slope(s_grid[m], y_i)
        slope_bias = (
            float(slope_hat - slope_true) if (np.isfinite(slope_hat) and np.isfinite(slope_true)) else float("nan")
        )
        has_recovery = bool(np.max(y_i - a_true[i]) > 0.005)
        inter_rows.append(
            {
                "cell_idx": i,
                "battery_id": str(pack["ids"][i]),
                "domain": domains[i],
                "points": int(m.sum()),
                "traj_MAPE": float(100.0 * np.mean(np.abs(traj_e) / y_i)),
                "traj_MAE": float(np.mean(np.abs(traj_e))),
                "traj_RMSE": float(np.sqrt(traj_mse)),
                "traj_MSE": traj_mse,
                "anchor_MAE": abs(ea),
                "anchor_bias": ea,
                "anchor_MSE": anc_mse,
                "change_MAE": float(np.mean(np.abs(ed))),
                "change_bias": float(np.mean(ed)),
                "change_MSE": chg_mse,
                "cross_term": cross,
                "slope_hat": slope_hat,
                "slope_true": slope_true,
                "slope_bias": slope_bias,
                "has_recovery": has_recovery,
            }
        )

    inter_pts = int(sum(r["points"] for r in inter_rows))
    if inter_pts > 0:
        inter_point_mape = float(
            100.0 * np.mean(np.abs(native_p[m_inter_mask] - native_y[m_inter_mask]) / native_y[m_inter_mask])
        )
        inter_doms = sorted(set(r["domain"] for r in inter_rows))
        inter_domain_macro_mape = float(
            np.mean([float(np.mean([r["traj_MAPE"] for r in inter_rows if r["domain"] == dom])) for dom in inter_doms])
        )
    else:
        inter_point_mape = float("nan")
        inter_domain_macro_mape = float("nan")

    def _mean(rows_in: Sequence[Mapping[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows_in if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "full_cells": len(full_rows),
        "full_points": full_pts,
        "full_domain_macro_MAPE": full_domain_macro_mape,
        "full_cell_macro_MAPE": full_cell_macro_mape,
        "full_point_MAPE": full_point_mape,
        "full_domain_macro_MAE": full_domain_macro_mae,
        "full_domain_macro_RMSE": full_domain_macro_rmse,
        "full_cell_rows": full_rows,
        "inter_cells": len(inter_rows),
        "inter_points": inter_pts,
        "inter_domain_macro_MAPE": inter_domain_macro_mape,
        "inter_cell_macro_MAPE": _mean(inter_rows, "traj_MAPE"),
        "inter_point_MAPE": inter_point_mape,
        "inter_traj_MAE": _mean(inter_rows, "traj_MAE"),
        "inter_traj_RMSE": _mean(inter_rows, "traj_RMSE"),
        "inter_traj_MSE": _mean(inter_rows, "traj_MSE"),
        "anchor_MAE": _mean(inter_rows, "anchor_MAE"),
        "anchor_bias": _mean(inter_rows, "anchor_bias"),
        "anchor_MSE": _mean(inter_rows, "anchor_MSE"),
        "change_MAE": _mean(inter_rows, "change_MAE"),
        "change_bias": _mean(inter_rows, "change_bias"),
        "change_MSE": _mean(inter_rows, "change_MSE"),
        "cross_term": _mean(inter_rows, "cross_term"),
        "slope_bias": _mean(inter_rows, "slope_bias"),
        "max_identity_err": max_id_err,
        "inter_cell_rows": inter_rows,
    }
