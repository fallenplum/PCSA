"""Shared constants, fixed anchor dense trajectory helper, D/S/R targets, and shared probe utilities."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge

from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit import probe_engine as pe
from scripts.signal_only_4lodo_epo.metrics import dense_from_queries

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = dc.ROOT
OUT_DIR = ROOT / "reports" / "cd_mamba_v5_information_gate"
CACHE_DIR = ROOT / ".cache" / "cd_mamba_v5_gate"
DIA_REPORTS = ROOT / "reports" / "degradation_information_audit"
DIA_CACHE = ROOT / ".cache" / "degradation_information_audit" / "work_cache"

PRIM6: Tuple[str, ...] = ("HUST", "ISU_ILCC", "MATR", "RWTH", "SNL", "Stanford_2")

FIXED_RIDGE_ALPHA: float = 10.0
FIXED_LGBM_CFG: Dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 7,
    "learning_rate": 0.03,
    "n_estimators": 100,
    "min_child_samples": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "random_state": 2024,
    "verbosity": -1,
    "n_jobs": 1,
}


def dense_from_queries_with_anchor(
    query_values: np.ndarray,
    anchor_values: np.ndarray,
) -> np.ndarray:
    """Reconstruct dense [N, 5000] trajectory with index 99 (rec 100) set to actual Anchor Head output."""
    dense = dense_from_queries(query_values)
    anc = np.asarray(anchor_values, dtype=np.float64)
    if anc.shape != (dense.shape[0],):
        raise ValueError(f"anchor shape {anc.shape} incompatible with queries {dense.shape}")
    dense[:, dc.ANCHOR_IDX] = anc
    return dense


def extract_common_ds_targets(pack: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """Extract DIA confirmed targets plus D=Y_B1, S=4*Y_B3_short, R=D-S, and common valid mask."""
    tinfo = dc.extract_targets(pack)
    D = tinfo["Y_B1"]
    S = 4.0 * tinfo["Y_B3_short"]
    m_common = tinfo["valid_Y_B1"] & tinfo["valid_Y_B3_short"] & np.isfinite(D) & np.isfinite(S)
    R = np.where(m_common, D - S, np.nan)
    tinfo["D"] = D
    tinfo["S"] = S
    tinfo["R"] = R
    tinfo["valid_common_DS"] = m_common
    return tinfo


def build_regressor(kind: str, cfg: Any):
    if kind == "Ridge":
        return Ridge(alpha=float(cfg), fit_intercept=True, random_state=2024)
    if kind == "LightGBM":
        return lgb.LGBMRegressor(**dict(cfg))
    raise ValueError(f"Unknown regressor kind: {kind!r}")


def format_cfg_name(kind: str, cfg: Any) -> str:
    if kind == "ConstMean":
        return "source_train_mean"
    if kind == "Ridge":
        return f"alpha={cfg}"
    if kind == "LightGBM":
        return f"md={cfg['max_depth']},nl={cfg['num_leaves']},lr={cfg['learning_rate']},ne={cfg['n_estimators']}"
    return str(cfg)


def fit_fixed_and_predict(
    prep: Mapping[str, Any],
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    y_va: np.ndarray,
    m_va: np.ndarray,
    dom_va: np.ndarray,
    *,
    kind: str,
    cfg: Any = None,
) -> Dict[str, Any]:
    """Fit a fixed regressor configuration strictly on source_train[m_tr] and evaluate source_val & target."""
    if not prep.get("ok", False):
        return {
            "ok": False,
            "reason": prep.get("reason", "PREP_UNAVAILABLE"),
            "pred_tr": None,
            "pred_va": None,
            "pred_te": None,
            "val_mae": None,
            "val_r2_within": None,
            "cfg_str": None,
        }
    if kind == "ConstMean":
        mu = float(np.mean(y_tr[m_tr]))
        p_va = np.full(len(y_va), mu, dtype=np.float64)
        v_mae, v_r2w = pe.equal_domain_val_score(y_va, p_va, m_va, dom_va)
        return {
            "ok": True,
            "pred_tr": np.full(len(y_tr), mu, dtype=np.float64),
            "pred_va": p_va,
            "pred_te": np.full(len(prep["X_te"]), mu, dtype=np.float64),
            "val_mae": v_mae,
            "val_r2_within": v_r2w,
            "cfg_str": "source_train_mean",
        }

    use_cfg = (FIXED_RIDGE_ALPHA if kind == "Ridge" else FIXED_LGBM_CFG) if cfg is None else cfg
    reg = build_regressor(kind, use_cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg.fit(prep["X_tr"][m_tr], y_tr[m_tr])
        p_tr = reg.predict(prep["X_tr"]).astype(np.float64)
        p_va = reg.predict(prep["X_va"]).astype(np.float64)
        p_te = reg.predict(prep["X_te"]).astype(np.float64)
    v_mae, v_r2w = pe.equal_domain_val_score(y_va, p_va, m_va, dom_va)
    return {
        "ok": True,
        "model": reg,
        "pred_tr": p_tr,
        "pred_va": p_va,
        "pred_te": p_te,
        "val_mae": v_mae,
        "val_r2_within": v_r2w,
        "cfg_str": format_cfg_name(kind, use_cfg),
    }


def select_shared_ds_config(
    prep: Mapping[str, Any],
    D_tr: np.ndarray,
    S_tr: np.ndarray,
    m_tr: np.ndarray,
    D_va: np.ndarray,
    S_va: np.ndarray,
    m_va: np.ndarray,
    dom_va: np.ndarray,
    *,
    kind: str,
) -> Tuple[Any, float]:
    """Select ONE common config minimizing standardized equal-weighted (D, S) source_val MAE."""
    if not prep.get("ok", False):
        return None, float("inf")
    std_D = max(float(np.std(D_tr[m_tr], ddof=0)), 1e-8)
    std_S = max(float(np.std(S_tr[m_tr], ddof=0)), 1e-8)
    cands = pe.RIDGE_ALPHAS if kind == "Ridge" else pe.LGBM_GRID

    best_cfg = cands[0]
    best_obj = float("inf")
    for cfg in cands:
        res_D = fit_fixed_and_predict(prep, D_tr, m_tr, D_va, m_va, dom_va, kind=kind, cfg=cfg)
        res_S = fit_fixed_and_predict(prep, S_tr, m_tr, S_va, m_va, dom_va, kind=kind, cfg=cfg)
        if not (res_D["ok"] and res_S["ok"]):
            continue
        obj = 0.5 * (float(res_D["val_mae"]) / std_D) + 0.5 * (float(res_S["val_mae"]) / std_S)
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_cfg = cfg
    return best_cfg, best_obj


def full_metric_row(y_true: np.ndarray, y_pred: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compute target metrics plus bias_sq, true_mean, and pred_mean."""
    met = dc.compute_target_metrics(y_true, y_pred, valid_mask, include_mape=False)
    bias = met["bias"]
    met["bias_sq"] = float(bias * bias) if bias is not None else None
    if valid_mask is None:
        m = np.isfinite(y_true) & np.isfinite(y_pred)
    else:
        m = np.asarray(valid_mask, dtype=bool) & np.isfinite(y_true) & np.isfinite(y_pred)
    met["true_mean"] = float(np.mean(y_true[m])) if m.any() else None
    met["pred_mean"] = float(np.mean(y_pred[m])) if m.any() else None
    return met
