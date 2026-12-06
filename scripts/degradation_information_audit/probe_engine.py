"""Shared zero-leakage CPU probe engine (Ridge, LightGBM, PCA dimension control) for E2 and E3."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from scripts.degradation_information_audit import common as dc

RIDGE_ALPHAS: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
LGBM_GRID: Tuple[Dict[str, Any], ...] = tuple(
    {
        "max_depth": md,
        "num_leaves": nl,
        "learning_rate": lr,
        "n_estimators": ne,
        "min_child_samples": 20,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": 2024,
        "verbosity": -1,
        "n_jobs": 1,
    }
    for (md, nl) in ((3, 7), (5, 15))
    for lr in (0.03, 0.05)
    for ne in (100, 300)
)


def prepare_source_train_transform(
    X_tr: np.ndarray,
    tr_valid: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    *,
    add_missing_masks: bool = True,
    pca_dim: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit median imputer, missingness indicators, StandardScaler, and optional PCA strictly on source_train."""
    X_tr_v = np.asarray(X_tr[tr_valid], dtype=np.float64)
    n_cols = X_tr_v.shape[1]
    if n_cols == 0 or X_tr_v.shape[0] < 3:
        return {"ok": False, "n_raw_cols": n_cols, "n_eff_cols": 0}

    finite_tr = np.isfinite(X_tr_v)
    keep_cols = finite_tr.any(axis=0)
    if not keep_cols.any():
        return {"ok": False, "n_raw_cols": n_cols, "n_eff_cols": 0}

    Xtr_k = np.asarray(X_tr[:, keep_cols], dtype=np.float64)
    Xva_k = np.asarray(X_va[:, keep_cols], dtype=np.float64)
    Xte_k = np.asarray(X_te[:, keep_cols], dtype=np.float64)

    Xtr_fit = Xtr_k[tr_valid]
    meds = np.nanmedian(Xtr_fit, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)

    def _impute_and_mask(arr: np.ndarray, mask_cols: np.ndarray) -> np.ndarray:
        isnan = ~np.isfinite(arr)
        filled = np.where(isnan, meds[None, :], arr)
        if add_missing_masks and mask_cols.any():
            ind = isnan[:, mask_cols].astype(np.float64)
            return np.concatenate([filled, ind], axis=1)
        return filled

    has_nan_tr = (~np.isfinite(Xtr_fit)).any(axis=0)
    Ztr_raw = _impute_and_mask(Xtr_k, has_nan_tr)
    Zva_raw = _impute_and_mask(Xva_k, has_nan_tr)
    Zte_raw = _impute_and_mask(Xte_k, has_nan_tr)

    Ztr_fit = Ztr_raw[tr_valid]
    mu = Ztr_fit.mean(axis=0)
    sd = Ztr_fit.std(axis=0, ddof=0)
    non_const = sd > 1e-12
    if not non_const.any():
        return {"ok": False, "n_raw_cols": int(keep_cols.sum()), "n_eff_cols": 0}

    Ztr_s = (Ztr_raw[:, non_const] - mu[non_const]) / sd[non_const]
    Zva_s = (Zva_raw[:, non_const] - mu[non_const]) / sd[non_const]
    Zte_s = (Zte_raw[:, non_const] - mu[non_const]) / sd[non_const]

    pca_tr_var: Optional[float] = None
    pca_te_var: Optional[float] = None
    native_dim = int(Ztr_s.shape[1])

    if pca_dim is not None:
        if native_dim < pca_dim or Xtr_fit.shape[0] < pca_dim:
            return {
                "ok": False,
                "reason": "NATIVE_DIM_BELOW_TARGET_PCA",
                "n_raw_cols": int(keep_cols.sum()),
                "native_dim": native_dim,
                "n_eff_cols": 0,
            }
        pca = PCA(n_components=pca_dim, random_state=2024)
        pca.fit(Ztr_s[tr_valid])
        pca_tr_var = float(np.sum(pca.explained_variance_ratio_))
        # Variance retained on target test points relative to total target centered variance
        tot_te_var = float(np.sum(np.var(Zte_s, axis=0, ddof=0)))
        Ztr_s = pca.transform(Ztr_s)
        Zva_s = pca.transform(Zva_s)
        Zte_s = pca.transform(Zte_s)
        if tot_te_var > 1e-12:
            pca_te_var = float(np.sum(np.var(Zte_s, axis=0, ddof=0)) / tot_te_var)
        else:
            pca_te_var = 0.0

    return {
        "ok": True,
        "X_tr": Ztr_s,
        "X_va": Zva_s,
        "X_te": Zte_s,
        "native_dim": native_dim,
        "n_eff_cols": int(Ztr_s.shape[1]),
        "n_raw_cols": int(keep_cols.sum()),
        "n_mask_cols": int(has_nan_tr.sum()) if add_missing_masks else 0,
        "pca_tr_explained_var": pca_tr_var,
        "pca_te_explained_var": pca_te_var,
    }


def equal_domain_val_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: np.ndarray,
    domains: np.ndarray,
) -> Tuple[float, Optional[float]]:
    """Return equal-domain mean MAE and equal-domain mean R2_within on source_val."""
    m = valid_mask & np.isfinite(y_true) & np.isfinite(y_pred)
    maes, r2ws = [], []
    dom_arr = np.asarray(domains).astype(str)
    for d in sorted(set(dom_arr[m])):
        md = m & (dom_arr == d)
        if int(md.sum()) == 0:
            continue
        met = dc.compute_target_metrics(y_true, y_pred, md)
        if met["mae"] is not None:
            maes.append(float(met["mae"]))
        if met["r2_within"] is not None:
            r2ws.append(float(met["r2_within"]))
    val_mae = float(np.mean(maes)) if maes else float("inf")
    val_r2w = float(np.mean(r2ws)) if r2ws else None
    return val_mae, val_r2w


def fit_select_and_predict(
    prep: Mapping[str, Any],
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    y_va: np.ndarray,
    m_va: np.ndarray,
    d_va: np.ndarray,
    *,
    regressor: str,
) -> Dict[str, Any]:
    """Fit candidate hyperparameters strictly on source_train, select via source_val equal-domain MAE, predict target."""
    if not prep.get("ok", False):
        return {
            "ok": False,
            "reason": prep.get("reason", "PREP_UNAVAILABLE"),
            "pred_te": None,
            "best_params": None,
            "val_mae": None,
            "val_r2_within": None,
        }

    X_tr_f = prep["X_tr"][m_tr]
    y_tr_f = y_tr[m_tr]
    X_va_all = prep["X_va"]
    X_te_all = prep["X_te"]

    best_score = float("inf")
    best_r2w: Optional[float] = None
    best_model = None
    best_params: Optional[str] = None

    if regressor == "Ridge":
        for alpha in RIDGE_ALPHAS:
            reg = Ridge(alpha=alpha, fit_intercept=True, random_state=2024)
            reg.fit(X_tr_f, y_tr_f)
            pred_va = reg.predict(X_va_all)
            v_mae, v_r2w = equal_domain_val_score(y_va, pred_va, m_va, d_va)
            if v_mae < best_score - 1e-12:
                best_score = v_mae
                best_r2w = v_r2w
                best_model = reg
                best_params = f"alpha={alpha}"
    elif regressor == "LightGBM":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for cfg in LGBM_GRID:
                reg = lgb.LGBMRegressor(**cfg)
                reg.fit(X_tr_f, y_tr_f)
                pred_va = reg.predict(X_va_all)
                v_mae, v_r2w = equal_domain_val_score(y_va, pred_va, m_va, d_va)
                if v_mae < best_score - 1e-12:
                    best_score = v_mae
                    best_r2w = v_r2w
                    best_model = reg
                    best_params = f"md={cfg['max_depth']},nl={cfg['num_leaves']},lr={cfg['learning_rate']},ne={cfg['n_estimators']}"
    elif regressor == "ConstMean":
        mu = float(np.mean(y_tr_f))
        pred_va = np.full(len(y_va), mu, dtype=np.float64)
        v_mae, v_r2w = equal_domain_val_score(y_va, pred_va, m_va, d_va)
        return {
            "ok": True,
            "pred_te": np.full(len(X_te_all), mu, dtype=np.float64),
            "best_params": "source_train_mean",
            "val_mae": v_mae,
            "val_r2_within": v_r2w,
        }
    else:
        raise ValueError(f"Unknown regressor {regressor!r}")

    if best_model is None:
        return {
            "ok": False,
            "reason": "NO_VALID_VAL_SCORE",
            "pred_te": None,
            "best_params": None,
            "val_mae": None,
            "val_r2_within": None,
        }

    pred_te = best_model.predict(X_te_all)
    return {
        "ok": True,
        "pred_te": np.asarray(pred_te, dtype=np.float64),
        "best_params": best_params,
        "val_mae": best_score,
        "val_r2_within": best_r2w,
    }
