"""Shared constants, confirmed-observation target extraction, and unified metrics for DIA."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / ".cache" / "eo_ddssm_final_validation" / "p3_data"
CKPT_DIR = ROOT / ".cache" / "degradation_information_audit" / "checkpoints"
REF_METRICS_PATH = ROOT / ".cache" / "degradation_information_audit" / "ref_metrics" / "DOMAIN_SEED_WINDOW_METRICS.csv"
V4_FITS_DIR = ROOT / ".cache" / "psc_mamba2_v4" / "fits"
V4_CACHE_DIR = ROOT / ".cache" / "psc_mamba2_v4"
OUT_DIR = ROOT / "reports" / "degradation_information_audit"
CACHE_DIR = ROOT / ".cache" / "degradation_information_audit" / "work_cache"

DOMAINS: Tuple[str, ...] = (
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
)
CORE_4_DOMAINS: Tuple[str, ...] = ("HUST", "ISU_ILCC", "MATR", "RWTH")
SEEDS_CANONICAL: Tuple[int, ...] = (2024, 1234, 31415)
UNIFORM_10_SEEDS: Tuple[int, ...] = (1234, 31415)
PRIORITY_SEEDS_BY_DOMAIN: Dict[str, Tuple[int, int]] = {
    d: (2024, 1234) if d in CORE_4_DOMAINS else (1234, 31415)
    for d in DOMAINS
}

TARGETS: Tuple[str, ...] = ("Y_A", "Y_B1", "Y_B2", "Y_B3_short", "Y_B3_long")
CHANGE_TARGETS: Tuple[str, ...] = ("Y_B1", "Y_B2", "Y_B3_short", "Y_B3_long")
ANCHOR_IDX = 99   # 1-based record 100
MID_IDX = 499     # 1-based record 500
LONG_IDX = 999    # 1-based record 1000
B3_MIN_POINTS = 8
B3_MIN_SPAN_FRAC = 0.80
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 2024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_strict_json(path: Path, payload: Any) -> None:
    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            v = float(obj)
            return None if not math.isfinite(v) else v
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return obj

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(payload), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def encoded_to_native_soh(arr: np.ndarray) -> np.ndarray:
    """Match historical evaluator FP32->FP64 native SOH conversion: SOH = 0.8 + 0.2 * y_enc."""
    return (np.float32(0.8) + np.float32(0.2) * np.asarray(arr, dtype=np.float32)).astype(np.float64)


def compute_fold_scaler(train_pack: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact source-train global channel mean and std over valid points."""
    pm = np.asarray(train_pack["point_mask"], dtype=bool)
    phys = np.asarray(train_pack["physical"], dtype=np.float64)
    valid_pts = phys[pm]
    mean = valid_pts.mean(axis=0, dtype=np.float64)
    std = valid_pts.std(axis=0, dtype=np.float64)
    return mean, std


def standardize_physical_with_fold_scaler(
    physical: np.ndarray,
    point_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    pm = np.asarray(point_mask, dtype=bool)
    raw = (np.asarray(physical, dtype=np.float64) - mean) / std
    raw = np.where(pm[..., None], raw, 0.0)
    return raw.astype(np.float32)


def ols_slope_per_100(t: np.ndarray, y: np.ndarray) -> float:
    """Return 100 * beta where beta is exact OLS slope of y over record position t."""
    t_f = np.asarray(t, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    tc = t_f - t_f.mean()
    yc = y_f - y_f.mean()
    denom = float(np.sum(tc * tc))
    if not (np.isfinite(denom) and denom > 0.0):
        return float("nan")
    return float(100.0 * np.sum(tc * yc) / denom)


def extract_targets(pack: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """Extract confirmed-observation (capacity_state == 1) DIA targets A, B1, B2, B3-short, B3-long."""
    te = encoded_to_native_soh(pack["target_encoded"])  # [N, 5000]
    cs = np.asarray(pack["capacity_state"], dtype=np.int64)  # [N, 5000]
    anc_cs = np.asarray(pack["anchor_capacity_state"], dtype=np.int64)
    n = te.shape[0]

    # Confirmed observation checks (no interpolation cs==2/3, no missing cs==0)
    valid_A = (anc_cs == 1) & (cs[:, ANCHOR_IDX] == 1) & np.isfinite(te[:, ANCHOR_IDX])
    y_A = np.where(valid_A, te[:, ANCHOR_IDX], np.nan)

    valid_B1 = valid_A & (cs[:, MID_IDX] == 1) & np.isfinite(te[:, MID_IDX])
    y_B1 = np.where(valid_B1, te[:, MID_IDX] - te[:, ANCHOR_IDX], np.nan)

    valid_B2 = valid_A & (cs[:, LONG_IDX] == 1) & np.isfinite(te[:, LONG_IDX])
    y_B2 = np.where(valid_B2, te[:, LONG_IDX] - te[:, ANCHOR_IDX], np.nan)

    valid_B3s = np.zeros(n, dtype=bool)
    y_B3s = np.full(n, np.nan, dtype=np.float64)
    mask_B3s = np.zeros((n, MID_IDX - ANCHOR_IDX + 1), dtype=bool)

    valid_B3l = np.zeros(n, dtype=bool)
    y_B3l = np.full(n, np.nan, dtype=np.float64)
    mask_B3l = np.zeros((n, LONG_IDX - ANCHOR_IDX + 1), dtype=bool)

    t_short = np.arange(100, 501, dtype=np.float64)
    t_long = np.arange(100, 1001, dtype=np.float64)

    for i in range(n):
        ms = (cs[i, ANCHOR_IDX : MID_IDX + 1] == 1) & np.isfinite(te[i, ANCHOR_IDX : MID_IDX + 1])
        mask_B3s[i] = ms
        idx_s = np.flatnonzero(ms)
        if len(idx_s) >= B3_MIN_POINTS:
            ts = t_short[idx_s]
            if (ts[-1] - ts[0]) >= B3_MIN_SPAN_FRAC * 400.0:
                slope = ols_slope_per_100(ts, te[i, ANCHOR_IDX : MID_IDX + 1][idx_s])
                if np.isfinite(slope):
                    valid_B3s[i] = True
                    y_B3s[i] = slope

        ml = (cs[i, ANCHOR_IDX : LONG_IDX + 1] == 1) & np.isfinite(te[i, ANCHOR_IDX : LONG_IDX + 1])
        mask_B3l[i] = ml
        idx_l = np.flatnonzero(ml)
        if len(idx_l) >= B3_MIN_POINTS:
            tl = t_long[idx_l]
            if (tl[-1] - tl[0]) >= B3_MIN_SPAN_FRAC * 900.0:
                slope = ols_slope_per_100(tl, te[i, ANCHOR_IDX : LONG_IDX + 1][idx_l])
                if np.isfinite(slope):
                    valid_B3l[i] = True
                    y_B3l[i] = slope

    return {
        "Y_A": y_A,
        "valid_Y_A": valid_A,
        "Y_B1": y_B1,
        "valid_Y_B1": valid_B1,
        "Y_B2": y_B2,
        "valid_Y_B2": valid_B2,
        "Y_B3_short": y_B3s,
        "valid_Y_B3_short": valid_B3s,
        "pos_mask_Y_B3_short": mask_B3s,
        "Y_B3_long": y_B3l,
        "valid_Y_B3_long": valid_B3l,
        "pos_mask_Y_B3_long": mask_B3l,
        "valid_B1_B2_common": valid_B1 & valid_B2,
    }


def extract_model_target_predictions(
    dense_pred_encoded: np.ndarray,
    targets_info: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    """Compute Y_A, Y_B1, Y_B2, Y_B3_short, Y_B3_long predictions using exact matched positions."""
    p = encoded_to_native_soh(dense_pred_encoded)
    n = p.shape[0]
    p_A = p[:, ANCHOR_IDX]
    p_B1 = p[:, MID_IDX] - p[:, ANCHOR_IDX]
    p_B2 = p[:, LONG_IDX] - p[:, ANCHOR_IDX]

    t_short = np.arange(100, 501, dtype=np.float64)
    t_long = np.arange(100, 1001, dtype=np.float64)
    p_B3s = np.full(n, np.nan, dtype=np.float64)
    p_B3l = np.full(n, np.nan, dtype=np.float64)

    ms_all = targets_info["pos_mask_Y_B3_short"]
    ml_all = targets_info["pos_mask_Y_B3_long"]
    for i in range(n):
        if targets_info["valid_Y_B3_short"][i]:
            idx_s = np.flatnonzero(ms_all[i])
            p_B3s[i] = ols_slope_per_100(t_short[idx_s], p[i, ANCHOR_IDX : MID_IDX + 1][idx_s])
        if targets_info["valid_Y_B3_long"][i]:
            idx_l = np.flatnonzero(ml_all[i])
            p_B3l[i] = ols_slope_per_100(t_long[idx_l], p[i, ANCHOR_IDX : LONG_IDX + 1][idx_l])

    return {
        "Y_A": p_A,
        "Y_B1": p_B1,
        "Y_B2": p_B2,
        "Y_B3_short": p_B3s,
        "Y_B3_long": p_B3l,
    }


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def compute_target_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    *,
    include_mape: bool = False,
) -> Dict[str, Optional[float]]:
    """Compute Section 2.6 metrics and exact MSE = Bias^2 + Centered_MSE decomposition."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if valid_mask is None:
        m = np.isfinite(yt) & np.isfinite(yp)
    else:
        m = np.asarray(valid_mask, dtype=bool) & np.isfinite(yt) & np.isfinite(yp)

    n = int(m.sum())
    if n == 0:
        out: Dict[str, Optional[float]] = {
            "n_valid": 0,
            "mae": None,
            "mse": None,
            "rmse": None,
            "bias": None,
            "centered_mse": None,
            "mse_decomp_diff": None,
            "std_true": None,
            "std_pred": None,
            "std_ratio": None,
            "pearson": None,
            "spearman": None,
            "r2": None,
            "r2_within": None,
        }
        if include_mape:
            out["mape"] = None
        return out

    y = yt[m]
    p = yp[m]
    err = p - y
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(mse))
    bias = float(np.mean(err))

    yc = y - np.mean(y)
    pc = p - np.mean(p)
    centered_mse = float(np.mean((pc - yc) ** 2))
    mse_decomp_diff = float(abs(mse - (bias * bias + centered_mse)))

    std_true = float(np.std(y, ddof=0))
    std_pred = float(np.std(p, ddof=0))
    ss_tot = float(np.sum(yc * yc))
    ss_res = float(np.sum(err * err))
    ss_res_c = float(np.sum((pc - yc) ** 2))

    if n >= 2 and std_true > 1e-15 and ss_tot > 0.0:
        std_ratio: Optional[float] = float(std_pred / std_true)
        r2: Optional[float] = float(1.0 - ss_res / ss_tot)
        r2_within: Optional[float] = float(1.0 - ss_res_c / ss_tot)
        if std_pred > 1e-15:
            pr, _ = stats.pearsonr(y, p)
            sr, _ = stats.spearmanr(y, p)
            pearson = _safe_float(pr)
            spearman = _safe_float(sr)
        else:
            pearson = None
            spearman = None
    else:
        std_ratio = None
        r2 = None
        r2_within = None
        pearson = None
        spearman = None

    out = {
        "n_valid": n,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "bias": bias,
        "centered_mse": centered_mse,
        "mse_decomp_diff": mse_decomp_diff,
        "std_true": std_true,
        "std_pred": std_pred,
        "std_ratio": std_ratio,
        "pearson": pearson,
        "spearman": spearman,
        "r2": r2,
        "r2_within": r2_within,
    }
    if include_mape:
        ym = np.abs(y) > 0.01
        out["mape"] = float(100.0 * np.mean(np.abs(err[ym]) / np.abs(y[ym]))) if ym.any() else None
    return out


def compute_trajectory_cell_metrics(
    dense_pred_encoded: np.ndarray,
    pack: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute per-cell Full MAPE, Full MAE, Anchor MAE/Bias, Change MAE/MSE/Bias, Oracle-Anchor MAPE/MAE."""
    pred = encoded_to_native_soh(dense_pred_encoded)
    true = encoded_to_native_soh(pack["target_encoded"])
    sm = np.asarray(pack["score_mask"], dtype=bool)
    m = sm & (np.arange(5000)[None, :] >= 100) & (true > 0.01)
    anc_true = true[:, ANCHOR_IDX]
    anc_pred = pred[:, ANCHOR_IDX]

    n = pred.shape[0]
    full_mape = np.full(n, np.nan, dtype=np.float64)
    full_mae = np.full(n, np.nan, dtype=np.float64)
    full_bias = np.full(n, np.nan, dtype=np.float64)
    full_mse = np.full(n, np.nan, dtype=np.float64)
    anc_err = anc_pred - anc_true
    anc_mae = np.abs(anc_err)
    chg_mae = np.full(n, np.nan, dtype=np.float64)
    chg_mse = np.full(n, np.nan, dtype=np.float64)
    chg_bias = np.full(n, np.nan, dtype=np.float64)
    ora_mape = np.full(n, np.nan, dtype=np.float64)
    ora_mae = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        w = m[i]
        if not w.any():
            continue
        e = pred[i, w] - true[i, w]
        full_mape[i] = float(100.0 * np.mean(np.abs(e) / true[i, w]))
        full_mae[i] = float(np.mean(np.abs(e)))
        full_bias[i] = float(np.mean(e))
        full_mse[i] = float(np.mean(e * e))

        # Change trajectory: (y[t] - y[100])
        ed = (pred[i, w] - anc_pred[i]) - (true[i, w] - anc_true[i])
        chg_mae[i] = float(np.mean(np.abs(ed)))
        chg_mse[i] = float(np.mean(ed * ed))
        chg_bias[i] = float(np.mean(ed))

        # Oracle-anchor: y_ora[t] = anc_true + (pred[t] - anc_pred)
        ora_mae[i] = chg_mae[i]
        ora_mape[i] = float(100.0 * np.mean(np.abs(ed) / true[i, w]))

    return {
        "full_mape": full_mape,
        "full_mae": full_mae,
        "full_bias": full_bias,
        "full_mse": full_mse,
        "anchor_bias": anc_err,
        "anchor_mae": anc_mae,
        "change_mae": chg_mae,
        "change_mse": chg_mse,
        "change_bias": chg_bias,
        "oracle_anchor_mape": ora_mape,
        "oracle_anchor_mae": ora_mae,
    }


def paired_bootstrap_ci(
    delta_values: np.ndarray,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (mean, ci_low_95, ci_high_95) for paired cell-level differences."""
    arr = np.asarray(delta_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return None, None, None
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)
