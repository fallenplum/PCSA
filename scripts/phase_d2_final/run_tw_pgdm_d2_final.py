#!/usr/bin/env python3
"""Phase D2-Final: TW-PGDM Rapid Architecture Freeze & Fingerprint Identifiability.

Strict constraints & Chief-Architect Lock-In Patches:
  1. Dimensionless aging progress u = v_i * (t / T_0) with fixed T_0 = 1000.0, eps = 1e-4,
     p = (0.5, 1.0, 2.0, 3.0), locked global amplitude A === 1.0, and v_i in [0.005, 12.0].
  2. O0 static-physics template w_k(z_i), v_0(z_i) uses ONLY 13d physical static features z_i
     (NO discrete condition_id, NO dataset_id, NO form_factor lookup).
  3. Train 578 cells ONLY (all valid obs, including 101 right-censored); 183 val untouched;
     171 test NEVER accessed (assert test_accessed is False).
  4. Task 2 evaluates S={10,25,50,100} under strict 10-fold LODO with Ridge and fixed-reg MLP,
     comparing SOH_Static vs SOH_Static+EChem on real future trajectories, within-domain Spearman,
     and ALL 810 D1 same-condition early-similar pairs with cell-clustered grouped Bootstrap 95% CI.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import optimize, stats
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

BUNDLE_PATH = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase6_bundle_notest.pt"
)
META_PATH = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
OUT_DIR = REPO_ROOT / "reports" / "tw_pgdm_d2_final"

# Chief-Architect Lock-In Constants
T0_REF = 1000.0
EPS_BASIS = 1e-4
BASIS_POWERS = np.array([0.5, 1.0, 2.0, 3.0], dtype=np.float64)
KAPPA_WEIGHTS = np.log(BASIS_POWERS) - np.mean(np.log(BASIS_POWERS))

V_MIN = 0.005
V_MAX = 12.0
LOG_V_MIN = math.log(V_MIN)
LOG_V_MAX = math.log(V_MAX)

KAPPA_MIN = -3.0
KAPPA_MAX = 3.0

TAU_FAST = 15.0
TAU_SLOW = 120.0
_T_PEAK = (TAU_FAST * TAU_SLOW) / (TAU_SLOW - TAU_FAST) * math.log(TAU_SLOW / TAU_FAST)
PHI_NORM = math.exp(-_T_PEAK / TAU_SLOW) - math.exp(-_T_PEAK / TAU_FAST)
A_TRANS_MAX = 0.08

PREFIXES = [10, 25, 50, 100]
DATASET_ORDER = [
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
]


def map_chemistry_family(cathode: str) -> str:
    c = str(cathode).upper()
    if "LFP" in c:
        return "LFP"
    if "NCA" in c:
        return "NCA"
    if "LCO" in c:
        return "LCO"
    if "NMC" in c or "NCM" in c:
        return "NMC"
    return "OTHER"


def basis_matrix(u: np.ndarray) -> np.ndarray:
    """Compute B_k(u) = 1 - exp(-[(u + eps)^p_k - eps^p_k]) for u >= 0, shape (..., 4)."""
    u_pos = np.maximum(u[..., None], 0.0)
    arg = (u_pos + EPS_BASIS) ** BASIS_POWERS - (EPS_BASIS ** BASIS_POWERS)
    return 1.0 - np.exp(-np.clip(arg, 0.0, 80.0))


def transient_phi(t: np.ndarray) -> np.ndarray:
    """Bounded zero-init far-decaying bi-exponential basis phi(t), phi(0)=0, max=1, phi(inf)=0."""
    t_pos = np.maximum(t, 0.0)
    return (np.exp(-t_pos / TAU_SLOW) - np.exp(-t_pos / TAU_FAST)) / PHI_NORM


def build_static_physics_z(
    b_tr: Dict[str, Any],
    m_tr: Dict[str, Any],
    s_crate_cap: int = 10,
) -> Tuple[np.ndarray, List[str]]:
    """Build 13d strictly physical static vector z_i (ZERO condition_id / dataset_id / form_factor)."""
    n = len(b_tr["file_name"])
    R = b_tr["R"].numpy()
    Rm = b_tr["R_mask"].numpy()
    nom_q = np.asarray(m_tr["nom_q_ah"], dtype=np.float64)
    dod = np.asarray(m_tr["dod"], dtype=np.float64)
    vmin = np.asarray(m_tr["vmin_v"], dtype=np.float64)
    vmax = np.asarray(m_tr["vmax_v"], dtype=np.float64)
    temp_raw = np.asarray(m_tr["temp_med_c_le100"], dtype=np.float64)

    chem_fam = [map_chemistry_family(c) for c in m_tr["cathode_canon"]]
    is_lfp = np.array([1.0 if c == "LFP" else 0.0 for c in chem_fam], dtype=np.float64)
    is_nmc = np.array([1.0 if c == "NMC" else 0.0 for c in chem_fam], dtype=np.float64)
    is_nca = np.array([1.0 if c == "NCA" else 0.0 for c in chem_fam], dtype=np.float64)
    is_lco = np.array([1.0 if c == "LCO" else 0.0 for c in chem_fam], dtype=np.float64)
    is_si = np.array(["si" in str(a).lower() for a in m_tr["anode_canon"]], dtype=np.float64)

    chg_cr = np.full(n, np.nan, dtype=np.float64)
    dis_cr = np.full(n, np.nan, dtype=np.float64)
    s_use = min(s_crate_cap, 10)
    for i in range(n):
        for br, arr in ((0, chg_cr), (1, dis_cr)):
            sub = R[i, :s_use, br, 1, :]
            sm = Rm[i, :s_use, br, :]
            if sm.any():
                arr[i] = math.log1p(float(np.nanmedian(np.abs(sub[sm]))) / max(nom_q[i], 1e-6))

    temp_fin = np.isfinite(temp_raw).astype(np.float64)

    Z = np.column_stack(
        [
            is_lfp,
            is_nmc,
            is_nca,
            is_lco,
            is_si,
            np.log(np.maximum(nom_q, 1e-4)),
            dod,
            vmin,
            vmax,
            chg_cr,
            dis_cr,
            temp_raw,
            temp_fin,
        ]
    )
    names = [
        "chem_LFP",
        "chem_NMC",
        "chem_NCA",
        "chem_LCO",
        "anode_si",
        "log_nom_q",
        "dod",
        "vmin_v",
        "vmax_v",
        "log1p_chg_crate",
        "log1p_dis_crate",
        "temp_med_c",
        "temp_is_finite",
    ]
    return Z, names


def standardize_fit_transform(
    X_raw: np.ndarray,
    fit_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Impute NaNs by source-fold median and standardize strictly using fit_mask."""
    med = np.nanmedian(X_raw[fit_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_raw), X_raw, med[None, :])
    mu = np.mean(X_imp[fit_mask], axis=0)
    sd = np.std(X_imp[fit_mask], axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X_imp - mu[None, :]) / sd[None, :], med, mu, sd


def prepare_cell_obs(soh: np.ndarray, sv: np.ndarray) -> List[Dict[str, Any]]:
    """Pre-extract valid cycle times and observed targets per cell (no extrapolation)."""
    cells: List[Dict[str, Any]] = []
    for i in range(soh.shape[0]):
        idx = np.where(sv[i])[0]
        assert idx.size >= 2, f"Cell {i} has <2 valid SOH points"
        c_init = int(idx[0]) + 1
        y0 = float(soh[i, idx[0]])
        t = (idx + 1 - c_init).astype(np.float64)
        y = soh[i, idx].astype(np.float64)
        phi = transient_phi(t)
        cells.append(
            {
                "idx": idx,
                "c_init": c_init,
                "y0": y0,
                "t": t,
                "y": y,
                "drop": y0 - y,
                "phi": phi,
            }
        )
    return cells


def fit_o0_static_template(
    Z_std: np.ndarray,
    cells: List[Dict[str, Any]],
    fit_mask: np.ndarray,
    l2_reg: float = 1e-3,
) -> Dict[str, Any]:
    """Fit smooth low-DOF O0 template on fit_mask cells via exact PyTorch L-BFGS-B."""
    fit_idx = np.where(fit_mask)[0]
    d_in = Z_std.shape[1]
    k_b = len(BASIS_POWERS)
    max_len = max(cells[i]["t"].size for i in fit_idx)
    n_tr = fit_idx.size

    t_mat = np.zeros((n_tr, max_len), dtype=np.float64)
    drop_mat = np.zeros((n_tr, max_len), dtype=np.float64)
    w_obs = np.zeros((n_tr, max_len), dtype=np.float64)
    for row_i, ci in enumerate(fit_idx):
        L = cells[ci]["t"].size
        t_mat[row_i, :L] = cells[ci]["t"] / T0_REF
        drop_mat[row_i, :L] = cells[ci]["drop"]
        w_obs[row_i, :L] = 1.0 / (L * n_tr)

    Z_t = torch.tensor(Z_std[fit_idx], dtype=torch.float64)
    t_t = torch.tensor(t_mat, dtype=torch.float64)
    drop_t = torch.tensor(drop_mat, dtype=torch.float64)
    w_t = torch.tensor(w_obs, dtype=torch.float64)
    p_t = torch.tensor(BASIS_POWERS, dtype=torch.float64)
    eps_p = torch.tensor(EPS_BASIS ** BASIS_POWERS, dtype=torch.float64)

    # Pack theta: W_w (d_in*4), b_w (4), w_v (d_in), b_v (1)
    n_params = d_in * k_b + k_b + d_in + 1
    theta0 = np.zeros(n_params, dtype=np.float64)

    def _unpack_torch(th: torch.Tensor):
        o = 0
        W_w = th[o : o + d_in * k_b].view(d_in, k_b)
        o += d_in * k_b
        b_w = th[o : o + k_b]
        o += k_b
        w_v = th[o : o + d_in]
        o += d_in
        b_v = th[o]
        return W_w, b_w, w_v, b_v

    def _obj_grad(theta_np: np.ndarray) -> Tuple[float, np.ndarray]:
        th = torch.tensor(theta_np, dtype=torch.float64, requires_grad=True)
        W_w, b_w, w_v, b_v = _unpack_torch(th)
        logits = Z_t @ W_w + b_w
        weights = torch.softmax(logits, dim=-1)  # (n_tr, 4)
        raw_lv = Z_t @ w_v + b_v
        # Smoothly clamp raw_lv inside [LOG_V_MIN, LOG_V_MAX]
        log_v = torch.clamp(raw_lv, LOG_V_MIN, LOG_V_MAX)
        v = torch.exp(log_v)[:, None, None]
        u = v * t_t[:, :, None]  # (n_tr, max_len, 1)
        arg = torch.clamp((u + EPS_BASIS) ** p_t - eps_p, min=0.0, max=80.0)
        B = 1.0 - torch.exp(-arg)
        pred_drop = torch.sum(B * weights[:, None, :], dim=-1)
        mse = torch.sum(w_t * (pred_drop - drop_t) ** 2)
        reg = l2_reg * (torch.mean(W_w ** 2) + torch.mean(w_v ** 2))
        loss = mse + reg
        loss.backward()
        return float(loss.item()), th.grad.detach().numpy().copy()

    res = optimize.minimize(_obj_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-11})
    th_opt = res.x
    o = 0
    W_w = th_opt[o : o + d_in * k_b].reshape(d_in, k_b)
    o += d_in * k_b
    b_w = th_opt[o : o + k_b]
    o += k_b
    w_v = th_opt[o : o + d_in]
    o += d_in
    b_v = float(th_opt[o])

    logits_all = Z_std @ W_w + b_w
    exp_l = np.exp(logits_all - np.max(logits_all, axis=1, keepdims=True))
    w_all = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    log_v0_all = np.clip(Z_std @ w_v + b_v, LOG_V_MIN, LOG_V_MAX)

    return {
        "W_w": W_w,
        "b_w": b_w,
        "w_v": w_v,
        "b_v": b_v,
        "logits_all": logits_all,
        "w_all": w_all,
        "log_v0_all": log_v0_all,
        "n_params": n_params,
        "converged": bool(res.success),
    }


def eval_o0_predictions(cells: List[Dict[str, Any]], tpl: Dict[str, Any], mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute per-cell MSE of O0 template."""
    indices = np.arange(len(cells)) if mask is None else np.where(mask)[0]
    mses = np.zeros(indices.size, dtype=np.float64)
    for k, ci in enumerate(indices):
        c = cells[ci]
        v0 = math.exp(float(tpl["log_v0_all"][ci]))
        B = basis_matrix(v0 * (c["t"] / T0_REF))
        pred_drop = B @ tpl["w_all"][ci]
        mses[k] = float(np.mean((pred_drop - c["drop"]) ** 2))
    return mses


def fit_single_cell_oracle(
    cell: Dict[str, Any],
    logits0: np.ndarray,
    w0: np.ndarray,
    log_v0: float,
    mode: str,
) -> Dict[str, Any]:
    """Fit O1, O2, O3, or O1_Trans globally on a single cell's real observed points."""
    t_norm = cell["t"] / T0_REF
    drop = cell["drop"]
    phi = cell["phi"]
    phi_norm2 = float(np.dot(phi, phi)) + 1e-12

    if mode == "O1":
        grid_lv = np.linspace(LOG_V_MIN, LOG_V_MAX, 120)
        # Vectorized grid search
        u_grid = np.exp(grid_lv)[:, None] * t_norm[None, :]
        B_grid = basis_matrix(u_grid)  # (120, L, 4)
        pred_grid = B_grid @ w0        # (120, L)
        mse_grid = np.mean((pred_grid - drop[None, :]) ** 2, axis=1)
        best_idx = int(np.argmin(mse_grid))
        lo = grid_lv[max(0, best_idx - 2)]
        hi = grid_lv[min(len(grid_lv) - 1, best_idx + 2)]

        def _f1(lv: float) -> float:
            B = basis_matrix(math.exp(lv) * t_norm)
            return float(np.mean((B @ w0 - drop) ** 2))

        opt = optimize.minimize_scalar(_f1, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
        lv_opt = float(np.clip(opt.x, LOG_V_MIN, LOG_V_MAX))
        mse_opt = _f1(lv_opt)
        return {"log_v": lv_opt, "kappa": 0.0, "a_trans": 0.0, "mse": mse_opt}

    if mode == "O1_Trans":
        grid_lv = np.linspace(LOG_V_MIN, LOG_V_MAX, 120)
        u_grid = np.exp(grid_lv)[:, None] * t_norm[None, :]
        pred_grid = basis_matrix(u_grid) @ w0
        # Variable projection: drop = pred_drop - a * phi => residual r = pred_drop - drop
        r_grid = pred_grid - drop[None, :]
        a_grid = np.clip((r_grid @ phi) / phi_norm2, -A_TRANS_MAX, A_TRANS_MAX)
        mse_grid = np.mean((r_grid - a_grid[:, None] * phi[None, :]) ** 2, axis=1)
        best_idx = int(np.argmin(mse_grid))
        lo = grid_lv[max(0, best_idx - 2)]
        hi = grid_lv[min(len(grid_lv) - 1, best_idx + 2)]

        def _f1t(lv: float) -> float:
            B = basis_matrix(math.exp(lv) * t_norm)
            r = (B @ w0) - drop
            a = float(np.clip(np.dot(r, phi) / phi_norm2, -A_TRANS_MAX, A_TRANS_MAX))
            return float(np.mean((r - a * phi) ** 2))

        opt = optimize.minimize_scalar(_f1t, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
        lv_opt = float(np.clip(opt.x, LOG_V_MIN, LOG_V_MAX))
        r = (basis_matrix(math.exp(lv_opt) * t_norm) @ w0) - drop
        a_opt = float(np.clip(np.dot(r, phi) / phi_norm2, -A_TRANS_MAX, A_TRANS_MAX))
        mse_opt = float(np.mean((r - a_opt * phi) ** 2))
        return {"log_v": lv_opt, "kappa": 0.0, "a_trans": a_opt, "mse": mse_opt}

    # O2 or O3: 2D optimization over (log_v, kappa) with vectorized 16x11 coarse grid init + L-BFGS-B
    grid_lv = np.linspace(LOG_V_MIN, LOG_V_MAX, 18)
    grid_kp = np.linspace(KAPPA_MIN, KAPPA_MAX, 11)
    u_grid = np.exp(grid_lv)[:, None] * t_norm[None, :]
    B_grid = basis_matrix(u_grid)  # (18, L, 4)

    l_kp = logits0[None, :] + grid_kp[:, None] * KAPPA_WEIGHTS[None, :]  # (11, 4)
    exp_l = np.exp(l_kp - np.max(l_kp, axis=1, keepdims=True))
    w_kp = exp_l / np.sum(exp_l, axis=1, keepdims=True)  # (11, 4)

    # pred_grid: (18, 11, L)
    pred_2d = np.einsum("glk,ck->gcl", B_grid, w_kp)
    r_2d = pred_2d - drop[None, None, :]
    if mode == "O2":
        mse_2d = np.mean(r_2d ** 2, axis=2)
    else:
        a_2d = np.clip(np.einsum("gcl,l->gc", r_2d, phi) / phi_norm2, -A_TRANS_MAX, A_TRANS_MAX)
        mse_2d = np.mean((r_2d - a_2d[:, :, None] * phi[None, None, :]) ** 2, axis=2)

    bi, bj = np.unravel_index(int(np.argmin(mse_2d)), mse_2d.shape)
    x0 = np.array([grid_lv[bi], grid_kp[bj]], dtype=np.float64)

    def _f2_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        lv = float(np.clip(params[0], LOG_V_MIN, LOG_V_MAX))
        kp = float(np.clip(params[1], KAPPA_MIN, KAPPA_MAX))
        lk = logits0 + kp * KAPPA_WEIGHTS
        el = np.exp(lk - np.max(lk))
        wk = el / np.sum(el)
        v = math.exp(lv)
        u = v * t_norm[:, None]
        up = u + EPS_BASIS
        arg = np.clip(up ** BASIS_POWERS - (EPS_BASIS ** BASIS_POWERS), 0.0, 80.0)
        exp_neg = np.exp(-arg)
        B = 1.0 - exp_neg
        r = (B @ wk) - drop
        if mode == "O2":
            res = r
        else:
            a = float(np.clip(np.dot(r, phi) / phi_norm2, -A_TRANS_MAX, A_TRANS_MAX))
            res = r - a * phi
        loss = float(np.mean(res ** 2))
        dB_dlv = exp_neg * BASIS_POWERS * (up ** (BASIS_POWERS - 1.0)) * u
        dp_dlv = dB_dlv @ wk
        c_bar = float(np.dot(wk, KAPPA_WEIGHTS))
        dp_dkp = B @ (wk * (KAPPA_WEIGHTS - c_bar))
        scale = 2.0 / res.size
        grad = np.array([scale * float(np.dot(res, dp_dlv)), scale * float(np.dot(res, dp_dkp))], dtype=np.float64)
        return loss, grad

    opt = optimize.minimize(
        _f2_grad,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(LOG_V_MIN, LOG_V_MAX), (KAPPA_MIN, KAPPA_MAX)],
        options={"ftol": 1e-10, "maxiter": 50},
    )
    lv_opt = float(np.clip(opt.x[0], LOG_V_MIN, LOG_V_MAX))
    kp_opt = float(np.clip(opt.x[1], KAPPA_MIN, KAPPA_MAX))
    lk = logits0 + kp_opt * KAPPA_WEIGHTS
    el = np.exp(lk - np.max(lk))
    wk = el / np.sum(el)
    r = (basis_matrix(math.exp(lv_opt) * t_norm) @ wk) - drop
    if mode == "O2":
        return {"log_v": lv_opt, "kappa": kp_opt, "a_trans": 0.0, "mse": float(np.mean(r ** 2))}
    a_opt = float(np.clip(np.dot(r, phi) / phi_norm2, -A_TRANS_MAX, A_TRANS_MAX))
    return {"log_v": lv_opt, "kappa": kp_opt, "a_trans": a_opt, "mse": float(np.mean((r - a_opt * phi) ** 2))}


def compute_identifiability_diagnostics(
    cell: Dict[str, Any],
    logits0: np.ndarray,
    w0: np.ndarray,
    fit_o1: Dict[str, Any],
    fit_o2: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute Gauss-Newton Jacobian standard errors and condition number for O1 & O2."""
    t_norm = cell["t"] / T0_REF
    drop = cell["drop"]
    n_obs = max(drop.size, 3)

    # O1 Jacobian wrt log_v
    lv1 = fit_o1["log_v"]
    h = 1e-4
    r_p = basis_matrix(math.exp(min(LOG_V_MAX, lv1 + h)) * t_norm) @ w0 - drop
    r_m = basis_matrix(math.exp(max(LOG_V_MIN, lv1 - h)) * t_norm) @ w0 - drop
    j1 = (r_p - r_m) / (min(LOG_V_MAX, lv1 + h) - max(LOG_V_MIN, lv1 - h) + 1e-12)
    s2_1 = max(fit_o1["mse"] * n_obs / max(n_obs - 1, 1), 1e-12)
    se_lv_o1 = math.sqrt(s2_1 / (float(np.dot(j1, j1)) + 1e-12))

    # O2 2D Jacobian wrt (log_v, kappa)
    lv2, kp2 = fit_o2["log_v"], fit_o2["kappa"]

    def _res2(lv: float, kp: float) -> np.ndarray:
        lk = logits0 + kp * KAPPA_WEIGHTS
        el = np.exp(lk - np.max(lk))
        wk = el / np.sum(el)
        return (basis_matrix(math.exp(lv) * t_norm) @ wk) - drop

    lv_hi, lv_lo = min(LOG_V_MAX, lv2 + h), max(LOG_V_MIN, lv2 - h)
    kp_hi, kp_lo = min(KAPPA_MAX, kp2 + h), max(KAPPA_MIN, kp2 - h)
    jv = (_res2(lv_hi, kp2) - _res2(lv_lo, kp2)) / (lv_hi - lv_lo + 1e-12)
    jk = (_res2(lv2, kp_hi) - _res2(lv2, kp_lo)) / (kp_hi - kp_lo + 1e-12)
    J = np.column_stack([jv, jk])
    jtj = J.T @ J
    eigvals = np.linalg.eigvalsh(jtj)
    cond_jtj = float(max(eigvals[-1], 1e-12) / max(eigvals[0], 1e-12))
    s2_2 = max(fit_o2["mse"] * n_obs / max(n_obs - 2, 1), 1e-12)
    cov = s2_2 * np.linalg.inv(jtj + 1e-10 * np.eye(2))
    se_lv_o2 = math.sqrt(max(float(cov[0, 0]), 0.0))
    se_kp_o2 = math.sqrt(max(float(cov[1, 1]), 0.0))
    corr_vk = float(cov[0, 1] / (se_lv_o2 * se_kp_o2 + 1e-12))

    return {
        "se_log_v_o1": se_lv_o1,
        "se_log_v_o2": se_lv_o2,
        "se_kappa_o2": se_kp_o2,
        "cond_jtj_o2": cond_jtj,
        "abs_corr_vk_o2": abs(corr_vk),
    }


def extract_causal_prefix_features(
    b_tr: Dict[str, Any],
    Z_raw: np.ndarray,
    S: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract strictly causal features <= S: X_soh_static (23d) and X_echem (78d)."""
    soh = b_tr["soh_target"].numpy()
    sv = b_tr["soh_label_valid"].numpy()
    R = b_tr["R"].numpy()
    Rm = b_tr["R_mask"].numpy()
    Vseq = b_tr["V_seq_v3_100"].numpy()
    Vval = b_tr["V_valid_v3_100"].numpy()
    qp = b_tr["q_prefix"].numpy()
    qpv = b_tr["q_prefix_valid"].numpy()
    cyc_m = b_tr["cycle_valid_mask"].numpy()

    n = soh.shape[0]
    soh_feats = np.full((n, 10), np.nan, dtype=np.float64)
    vseq_feats = np.full((n, 48), np.nan, dtype=np.float64)
    dv_feats = np.full((n, 11), np.nan, dtype=np.float64)
    dq_feats = np.full((n, 19), np.nan, dtype=np.float64)

    def _nearest_valid(mask_vec: np.ndarray, lo: int, hi: int, target: int) -> Optional[int]:
        cands = [c for c in range(max(0, lo), min(mask_vec.size - 1, hi) + 1) if mask_vec[c]]
        return min(cands, key=lambda c: abs(c - target)) if cands else None

    for i in range(n):
        # 1. Causal SOH<=S features (10d)
        m = sv[i, :S]
        if np.any(m):
            c_idx = np.where(m)[0].astype(np.float64) + 1.0
            y = soh[i, :S][m].astype(np.float64)
            y_init = y[0]
            y_end = y[-1]
            slope_all = float(np.polyfit(c_idx, y, 1)[0]) if c_idx.size >= 2 else 0.0
            half = max(2, c_idx.size // 2)
            slope_first = float(np.polyfit(c_idx[:half], y[:half], 1)[0]) if half >= 2 else slope_all
            slope_second = float(np.polyfit(c_idx[-half:], y[-half:], 1)[0]) if half >= 2 else slope_all
            max_rise = float(np.max(np.diff(y))) if y.size >= 2 else 0.0
            soh_feats[i] = [
                y_init,
                y_end,
                y_end - y_init,
                slope_all * 100.0,
                slope_second * 100.0,
                (slope_second - slope_first) * 100.0,
                float(np.min(y)),
                float(np.max(y)),
                float(np.std(y)),
                max_rise,
            ]

        # 2. Causal Voltage/ICA proxy V_seq_v3_100 at t <= S (slots 0..S-3 correspond to t=3..S)
        s_slots = max(1, S - 2)
        v_ok = np.where(Vval[i, :s_slots])[0]
        if v_ok.size > 0:
            v_init = Vseq[i, v_ok[0]].astype(np.float64)
            v_lat = Vseq[i, v_ok[-1]].astype(np.float64)
            vseq_feats[i, :24] = v_lat
            vseq_feats[i, 24:] = v_lat - v_init

        # 3. Causal discharge dV(SOC) evolution <= S (11d)
        r_ok = cyc_m[i, :S] & (Rm[i, :S, 1].sum(axis=1) >= 25)
        ce = _nearest_valid(r_ok, 0, min(4, S - 1), min(2, S - 1))
        cl = _nearest_valid(r_ok, max(0, S - 6), S - 1, S - 1)
        if ce is None and np.any(r_ok):
            ce = int(np.where(r_ok)[0][0])
        if cl is None and np.any(r_ok):
            cl = int(np.where(r_ok)[0][-1])
        if ce is not None and cl is not None:
            ve = np.where(Rm[i, ce, 1], R[i, ce, 1, 0], np.nan)
            vl = np.where(Rm[i, cl, 1], R[i, cl, 1, 0], np.nan)
            dv = vl - ve
            fin = np.isfinite(dv)
            if np.sum(fin) >= 10:
                dv_f = dv[fin]
                tail = dv[79:96]
                tail_f = tail[np.isfinite(tail)]
                t_mean = float(np.mean(tail_f)) if tail_f.size > 0 else float(np.mean(dv_f))
                t_min = float(np.min(tail_f)) if tail_f.size > 0 else float(np.min(dv_f))
                v_mid = float(vl[50]) if np.isfinite(vl[50]) else float(np.nanmedian(vl))
                v_90 = float(vl[90]) if np.isfinite(vl[90]) else float(np.nanpercentile(vl[np.isfinite(vl)], 10))
                dv_feats[i] = [
                    float(np.mean(dv_f)),
                    float(np.std(dv_f)),
                    float(np.min(dv_f)),
                    float(np.percentile(dv_f, 10)),
                    float(np.percentile(dv_f, 50)),
                    float(np.percentile(dv_f, 90)),
                    math.log(float(np.var(dv_f)) + 1e-8),
                    t_mean,
                    t_min,
                    v_mid,
                    v_90,
                ]

        # 4. Causal VRCSS 8-bin dQ(V) evolution <= S (19d)
        q_ok = qpv[i, :S]
        qce = _nearest_valid(q_ok, 0, min(4, S - 1), min(2, S - 1))
        qcl = _nearest_valid(q_ok, max(0, S - 6), S - 1, S - 1)
        if qce is None and np.any(q_ok):
            qce = int(np.where(q_ok)[0][0])
        if qcl is None and np.any(q_ok):
            qcl = int(np.where(q_ok)[0][-1])
        if qce is not None and qcl is not None:
            qe = qp[i, qce].astype(np.float64)
            ql = qp[i, qcl].astype(np.float64)
            dq = ql - qe
            dq_feats[i, :8] = ql
            dq_feats[i, 8:16] = dq
            dq_feats[i, 16] = float(np.sum(np.abs(dq)))
            dq_feats[i, 17] = float(np.sqrt(np.sum(dq ** 2)))
            dq_feats[i, 18] = math.log(float(np.var(dq)) + 1e-8)

    X_soh_static = np.hstack([Z_raw, soh_feats])
    X_echem = np.hstack([X_soh_static, vseq_feats, dv_feats, dq_feats])
    return X_soh_static, X_echem


class FixedRegMLP(nn.Module):
    """Fixed strong-regularization 1-hidden-layer MLP probe (zero HPO)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_predict_probe(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    probe_type: str,
) -> np.ndarray:
    """Fit Ridge(alpha=30) or fixed-reg MLP strictly on source fold, predict target."""
    if probe_type == "Ridge":
        reg = Ridge(alpha=30.0)
        reg.fit(X_tr, Y_tr)
        pred = reg.predict(X_te)
        return pred.reshape(-1, Y_tr.shape[1]) if Y_tr.ndim == 2 else pred.reshape(-1, 1)

    torch.manual_seed(42)
    in_dim = X_tr.shape[1]
    out_dim = Y_tr.shape[1]
    model = FixedRegMLP(in_dim, out_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(Y_tr, dtype=torch.float32)
    xe = torch.tensor(X_te, dtype=torch.float32)

    model.train()
    for _ in range(300):
        opt.zero_grad()
        out = model(xt)
        loss = torch.mean((out - yt) ** 2)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(xe).numpy()
    return pred


def eval_future_trajectory_metrics(
    soh: np.ndarray,
    sv: np.ndarray,
    cells: List[Dict[str, Any]],
    tpl: Dict[str, Any],
    lv_hat: np.ndarray,
    kp_hat: np.ndarray,
    a_hat: np.ndarray,
    S: int,
    dataset_arr: np.ndarray,
    eol_arr: np.ndarray,
    rc_arr: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate real future valid observations (> S) with y_S-anchored Change MSE and y0-anchored MSE."""
    n = soh.shape[0]
    chg_mses = np.full(n, np.nan, dtype=np.float64)
    raw_mses = np.full(n, np.nan, dtype=np.float64)
    pred_h500 = np.full(n, np.nan, dtype=np.float64)
    true_h500 = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        fut = np.where(sv[i, S:])[0] + S  # 0-based cycle slots > S (cycles >= S+1)
        if fut.size == 0:
            continue
        # Forecast origin anchor slot S-1 (or latest valid <= S)
        s_valid = np.where(sv[i, :S])[0]
        if s_valid.size == 0:
            continue
        s_slot = int(s_valid[-1])
        y_S = float(soh[i, s_slot])

        c_init = cells[i]["c_init"]
        y0 = cells[i]["y0"]
        t_S = float((s_slot + 1) - c_init)
        t_fut = ((fut + 1) - c_init).astype(np.float64)

        lk = tpl["logits_all"][i] + kp_hat[i] * KAPPA_WEIGHTS
        el = np.exp(lk - np.max(lk))
        wk = el / np.sum(el)
        v_i = math.exp(float(np.clip(lv_hat[i], LOG_V_MIN, LOG_V_MAX)))

        def _eval_t(t_vec: np.ndarray) -> np.ndarray:
            B = basis_matrix(v_i * (t_vec / T0_REF))
            return y0 - (B @ wk) + a_hat[i] * transient_phi(t_vec)

        yhat_S = float(_eval_t(np.array([t_S]))[0])
        yhat_fut = _eval_t(t_fut)
        y_fut = soh[i, fut].astype(np.float64)

        raw_mses[i] = float(np.mean((yhat_fut - y_fut) ** 2))
        yhat_anchored = y_S + (yhat_fut - yhat_S)
        chg_mses[i] = float(np.mean((yhat_anchored - y_fut) ** 2))

        if sv[i, 499] and S < 500:
            t_500 = np.array([float(500 - c_init)])
            yh_500 = y_S + (float(_eval_t(t_500)[0]) - yhat_S)
            pred_h500[i] = yh_500 - y_S
            true_h500[i] = float(soh[i, 499]) - y_S

    # Cell-mean & domain-macro Change MSE
    valid_cells = np.isfinite(chg_mses)
    cell_chg_mse = float(np.mean(chg_mses[valid_cells]))
    cell_raw_mse = float(np.mean(raw_mses[valid_cells]))
    ds_mses = [float(np.mean(chg_mses[valid_cells & (dataset_arr == ds)])) for ds in DATASET_ORDER if np.any(valid_cells & (dataset_arr == ds))]
    domain_macro_chg_mse = float(np.mean(ds_mses))

    # Within-domain Spearman(-log_v_hat, real_EOL) across datasets with >= 5 true-EOL cells
    eol_sp = []
    h500_sp = []
    for ds in DATASET_ORDER:
        m_eol = (dataset_arr == ds) & (~rc_arr)
        if np.sum(m_eol) >= 5 and np.std(lv_hat[m_eol]) > 1e-12:
            rho = stats.spearmanr(-lv_hat[m_eol], eol_arr[m_eol]).statistic
            if np.isfinite(rho):
                eol_sp.append(float(rho))
        m_500 = (dataset_arr == ds) & np.isfinite(pred_h500) & np.isfinite(true_h500)
        if np.sum(m_500) >= 5 and np.std(pred_h500[m_500]) > 1e-12:
            rho5 = stats.spearmanr(pred_h500[m_500], true_h500[m_500]).statistic
            if np.isfinite(rho5):
                h500_sp.append(float(rho5))

    return {
        "cell_chg_mse": cell_chg_mse,
        "domain_macro_chg_mse": domain_macro_chg_mse,
        "cell_raw_mse": cell_raw_mse,
        "within_domain_eol_spearman": float(np.mean(eol_sp)) if eol_sp else np.nan,
        "within_domain_h500_spearman": float(np.mean(h500_sp)) if h500_sp else np.nan,
    }


def build_810_early_similar_pairs(b_tr: Dict[str, Any]) -> List[Tuple[int, int, str]]:
    """Reconstruct exact D1 810 same-condition early-similar true-EOL cell pairs."""
    soh = b_tr["soh_target"].numpy()
    sv = b_tr["soh_label_valid"].numpy()
    eol = b_tr["eol_cycle_number"].numpy()
    rc = b_tr["right_censored"].numpy().astype(bool)
    cond = b_tr["aging_condition_id"].numpy()
    dset = np.array(b_tr["dataset"])
    cyc_m = b_tr["cycle_valid_mask"].numpy()
    rmask = b_tr["R_mask"].numpy()
    qpv = b_tr["q_prefix_valid"].numpy()

    def _nearest(arr_mask: np.ndarray, lo: int, hi: int, target: int) -> Optional[int]:
        cands = [c for c in range(lo, hi + 1) if arr_mask[c]]
        return min(cands, key=lambda c: abs(c - target)) if cands else None

    qual = []
    for i in range(len(dset)):
        if rc[i] or sv[i, :100].sum() < 80:
            continue
        vm = cyc_m[i] & (rmask[i, :, 1].sum(axis=1) >= 50) & qpv[i]
        c3 = _nearest(vm, 0, 4, 2)
        c100 = _nearest(vm, 89, 99, 99)
        if c3 is not None and c100 is not None:
            qual.append((i, c100))

    pairs: List[Tuple[int, int, str]] = []
    for a in range(len(qual)):
        i, c100i = qual[a]
        for b in range(a + 1, len(qual)):
            j, c100j = qual[b]
            if dset[i] != dset[j] or cond[i] != cond[j]:
                continue
            common = sv[i, :100] & sv[j, :100]
            if common.sum() < 70:
                continue
            mae = float(np.mean(np.abs(soh[i, :100][common] - soh[j, :100][common])))
            if mae < 0.005 and abs(float(soh[i, c100i] - soh[j, c100j])) < 0.006:
                pairs.append((i, j, str(dset[i])))

    assert len(pairs) == 810, f"Expected exact 810 D1 pairs, got {len(pairs)}"
    return pairs


def evaluate_810_pair_ranking(
    pairs: List[Tuple[int, int, str]],
    eol_arr: np.ndarray,
    lv_base: np.ndarray,
    lv_echem: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate pairwise EOL ranking accuracy and cell-clustered grouped Bootstrap 95% CI.

    Note: 7 of the 810 pairs have tied integer EOL (eol_i == eol_j); those receive symmetric 0.5 credit
    so Acc_echem - Acc_base is unaffected while preserving all 810 D1 pairs.
    """
    n_pairs = len(pairs)
    idx_i = np.array([p[0] for p in pairs], dtype=np.int64)
    idx_j = np.array([p[1] for p in pairs], dtype=np.int64)
    ds_p = np.array([p[2] for p in pairs])

    is_tie = eol_arr[idx_i] == eol_arr[idx_j]
    y_true_i_longer = eol_arr[idx_i] > eol_arr[idx_j]
    corr_base = np.where(is_tie, 0.5, ((lv_base[idx_i] < lv_base[idx_j]) == y_true_i_longer).astype(np.float64))
    corr_echem = np.where(is_tie, 0.5, ((lv_echem[idx_i] < lv_echem[idx_j]) == y_true_i_longer).astype(np.float64))

    acc_base = float(np.mean(corr_base))
    acc_echem = float(np.mean(corr_echem))
    delta_acc = acc_echem - acc_base

    # 7-dataset macro accuracy
    pair_datasets = sorted(set(ds_p))
    ds_base = {ds: float(np.mean(corr_base[ds_p == ds])) for ds in pair_datasets}
    ds_echem = {ds: float(np.mean(corr_echem[ds_p == ds])) for ds in pair_datasets}
    macro_base = float(np.mean(list(ds_base.values())))
    macro_echem = float(np.mean(list(ds_echem.values())))

    # Cell-clustered stratified Bootstrap (resample unique cells within each pair dataset)
    rng = np.random.default_rng(seed)
    n_cells = len(eol_arr)
    ds_cell_groups = {}
    for ds in pair_datasets:
        cells_in_ds = sorted(set(idx_i[ds_p == ds]).union(set(idx_j[ds_p == ds])))
        ds_cell_groups[ds] = np.array(cells_in_ds, dtype=np.int64)

    boot_base = np.zeros(n_boot, dtype=np.float64)
    boot_echem = np.zeros(n_boot, dtype=np.float64)
    boot_delta = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        mult = np.zeros(n_cells, dtype=np.float64)
        for ds, c_arr in ds_cell_groups.items():
            drawn = rng.choice(c_arr, size=c_arr.size, replace=True)
            np.add.at(mult, drawn, 1.0)
        w = mult[idx_i] * mult[idx_j]
        w_sum = float(np.sum(w))
        if w_sum > 0:
            ab = float(np.sum(w * corr_base) / w_sum)
            ae = float(np.sum(w * corr_echem) / w_sum)
        else:
            ab, ae = acc_base, acc_echem
        boot_base[b] = ab
        boot_echem[b] = ae
        boot_delta[b] = ae - ab

    return {
        "n_pairs": n_pairs,
        "acc_base": acc_base,
        "acc_base_ci_lo": float(np.percentile(boot_base, 2.5)),
        "acc_base_ci_hi": float(np.percentile(boot_base, 97.5)),
        "acc_echem": acc_echem,
        "acc_echem_ci_lo": float(np.percentile(boot_echem, 2.5)),
        "acc_echem_ci_hi": float(np.percentile(boot_echem, 97.5)),
        "delta_acc": delta_acc,
        "delta_ci_lo": float(np.percentile(boot_delta, 2.5)),
        "delta_ci_hi": float(np.percentile(boot_delta, 97.5)),
        "macro7_acc_base": macro_base,
        "macro7_acc_echem": macro_echem,
        "macro7_delta_acc": macro_echem - macro_base,
        "per_ds_base": ds_base,
        "per_ds_echem": ds_echem,
    }


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    meta = torch.load(META_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta

    b_tr = bundle["train"]
    m_tr = meta["train"]
    assert list(b_tr["file_name"]) == list(m_tr["file_name"])

    n = len(b_tr["file_name"])
    assert n == 578
    soh = b_tr["soh_target"].numpy()
    sv = b_tr["soh_label_valid"].numpy()
    eol = b_tr["eol_cycle_number"].numpy()
    rc = b_tr["right_censored"].numpy().astype(bool)
    dset = np.array(b_tr["dataset"])

    cells = prepare_cell_obs(soh, sv)
    Z_raw, z_names = build_static_physics_z(b_tr, m_tr, s_crate_cap=10)
    print(f"[DATA] Train cells={n} (True-EOL={(~rc).sum()}, RC={rc.sum()}), Z_raw shape={Z_raw.shape}")

    # =========================================================================
    # TASK 1: Closed-Form Oracle Comparison (train578_template + lodo_template)
    # =========================================================================
    print("\n=== Task 1: Closed-Form Degradation Basis Oracle ===")
    oracle_rows: List[Dict[str, Any]] = []

    # 1A. Fit O0 + O1 + O1_Trans + O2 + O3 using train578_template
    Z_std_all, _, _, _ = standardize_fit_transform(Z_raw, np.ones(n, dtype=bool))
    tpl_all = fit_o0_static_template(Z_std_all, cells, np.ones(n, dtype=bool))
    mses_o0_all = eval_o0_predictions(cells, tpl_all)

    fits_all: Dict[str, List[Dict[str, Any]]] = {}
    for mode in ("O1", "O1_Trans", "O2", "O3"):
        fits_all[mode] = [
            fit_single_cell_oracle(cells[i], tpl_all["logits_all"][i], tpl_all["w_all"][i], float(tpl_all["log_v0_all"][i]), mode)
            for i in range(n)
        ]

    diag_all = [
        compute_identifiability_diagnostics(cells[i], tpl_all["logits_all"][i], tpl_all["w_all"][i], fits_all["O1"][i], fits_all["O2"][i])
        for i in range(n)
    ]

    # Non-saturation audit at t=10 cycles under O1
    v_o1 = np.array([math.exp(f["log_v"]) for f in fits_all["O1"]])
    u_t10 = v_o1 * (10.0 / T0_REF)
    B_t10_max = np.max(basis_matrix(u_t10), axis=1)
    print(
        f"[SATURATION CHECK t=10 under O1] u(t=10): med={np.median(u_t10):.5f}, p95={np.percentile(u_t10,95):.5f}, "
        f"max={np.max(u_t10):.5f} | max B_k(u10): med={np.median(B_t10_max):.4f}, max={np.max(B_t10_max):.4f}"
    )

    def _summarize_oracle_rows(
        protocol: str,
        model_name: str,
        mses: np.ndarray,
        fits: Optional[List[Dict[str, Any]]],
        diags: Optional[List[Dict[str, Any]]] = None,
        log_v0_override: Optional[np.ndarray] = None,
    ) -> None:
        if fits is not None:
            lvs = np.array([f["log_v"] for f in fits])
        elif log_v0_override is not None:
            lvs = np.asarray(log_v0_override, dtype=np.float64)
        else:
            lvs = tpl_all["log_v0_all"]
        kps = np.array([f["kappa"] for f in fits]) if fits is not None else np.zeros(n)
        ats = np.array([f["a_trans"] for f in fits]) if fits is not None else np.zeros(n)

        v_lo_hit = float(np.mean(lvs <= LOG_V_MIN + 1e-3) * 100.0)
        v_hi_hit = float(np.mean(lvs >= LOG_V_MAX - 1e-3) * 100.0)
        kp_hit = float(np.mean((kps <= KAPPA_MIN + 1e-3) | (kps >= KAPPA_MAX - 1e-3)) * 100.0)
        at_hit = float(np.mean(np.abs(ats) >= A_TRANS_MAX - 1e-4) * 100.0)

        for scope_name, m_scope in (
            [("ALL_TRAIN", np.ones(n, dtype=bool)), ("TRUE_EOL", ~rc), ("RIGHT_CENSORED", rc)]
            + [(ds, dset == ds) for ds in DATASET_ORDER]
        ):
            sub_mse = mses[m_scope]
            sub_lv = lvs[m_scope]
            sub_eol = eol[m_scope]
            sub_te = m_scope & (~rc)
            sp_eol = stats.spearmanr(-lvs[sub_te], eol[sub_te]).statistic if np.sum(sub_te) >= 5 else np.nan
            se_lv_med = float(np.median([diags[i]["se_log_v_o2" if "O2" in model_name or "O3" in model_name else "se_log_v_o1"] for i in np.where(m_scope)[0]])) if (diags is not None and model_name in ("O1", "O2")) else np.nan
            se_kp_med = float(np.median([diags[i]["se_kappa_o2"] for i in np.where(m_scope)[0]])) if (diags is not None and model_name == "O2") else np.nan
            cond_med = float(np.median([diags[i]["cond_jtj_o2"] for i in np.where(m_scope)[0]])) if (diags is not None and model_name == "O2") else np.nan
            corr_vk_med = float(np.median([diags[i]["abs_corr_vk_o2"] for i in np.where(m_scope)[0]])) if (diags is not None and model_name == "O2") else np.nan

            oracle_rows.append(
                {
                    "protocol": protocol,
                    "scope": scope_name,
                    "model": model_name,
                    "n_cells": int(np.sum(m_scope)),
                    "cell_mse": float(np.mean(sub_mse)),
                    "cell_rmse": float(np.mean(np.sqrt(np.maximum(sub_mse, 0.0)))),
                    "domain_macro_mse": float(np.mean([np.mean(mses[dset == ds]) for ds in DATASET_ORDER])) if scope_name == "ALL_TRAIN" else np.nan,
                    "v_lo_hit_pct": v_lo_hit if scope_name == "ALL_TRAIN" else float(np.mean(sub_lv <= LOG_V_MIN + 1e-3) * 100.0),
                    "v_hi_hit_pct": v_hi_hit if scope_name == "ALL_TRAIN" else float(np.mean(sub_lv >= LOG_V_MAX - 1e-3) * 100.0),
                    "kappa_hit_pct": (kp_hit if scope_name == "ALL_TRAIN" else float(np.mean((kps[m_scope] <= KAPPA_MIN + 1e-3) | (kps[m_scope] >= KAPPA_MAX - 1e-3)) * 100.0)) if model_name in ("O2", "O3") else 0.0,
                    "a_trans_hit_pct": (at_hit if scope_name == "ALL_TRAIN" else float(np.mean(np.abs(ats[m_scope]) >= A_TRANS_MAX - 1e-4) * 100.0)) if model_name in ("O1_Trans", "O3") else 0.0,
                    "within_scope_eol_spearman": float(sp_eol) if np.isfinite(sp_eol) else np.nan,
                    "se_log_v_median": se_lv_med,
                    "se_kappa_median": se_kp_med,
                    "hessian_cond_median": cond_med,
                    "param_abs_corr_median": corr_vk_med,
                }
            )

    _summarize_oracle_rows("train578_template", "O0", mses_o0_all, None)
    for mname in ("O1", "O1_Trans", "O2", "O3"):
        _summarize_oracle_rows("train578_template", mname, np.array([f["mse"] for f in fits_all[mname]]), fits_all[mname], diag_all)

    # 1B. LODO-Template Oracle + Cache Per-Fold Templates & Source-Domain Oracle Fits for Task 2!
    lodo_fold_cache: Dict[str, Dict[str, Any]] = {}
    lodo_mses = {m: np.zeros(n, dtype=np.float64) for m in ("O0", "O1", "O1_Trans", "O2", "O3")}
    lodo_o0_logv = np.zeros(n, dtype=np.float64)
    lodo_target_fits: Dict[str, List[Optional[Dict[str, Any]]]] = {m: [None] * n for m in ("O1", "O1_Trans", "O2", "O3")}

    for ds in DATASET_ORDER:
        te_mask = dset == ds
        tr_mask = ~te_mask
        Z_std_f, _, _, _ = standardize_fit_transform(Z_raw, tr_mask)
        tpl_f = fit_o0_static_template(Z_std_f, cells, tr_mask)
        lodo_mses["O0"][te_mask] = eval_o0_predictions(cells, tpl_f, te_mask)
        lodo_o0_logv[te_mask] = tpl_f["log_v0_all"][te_mask]

        # Fit Oracle parameters on BOTH source (for Task 2 supervised targets) and held-out target (for Task 1 LODO Oracle eval)
        src_fits: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in ("O1", "O1_Trans", "O2", "O3")}
        for ci in range(n):
            is_te = bool(te_mask[ci])
            for mname in ("O1", "O1_Trans", "O2", "O3"):
                res_c = fit_single_cell_oracle(cells[ci], tpl_f["logits_all"][ci], tpl_f["w_all"][ci], float(tpl_f["log_v0_all"][ci]), mname)
                if is_te:
                    lodo_mses[mname][ci] = res_c["mse"]
                    lodo_target_fits[mname][ci] = res_c
                else:
                    src_fits[mname][ci] = res_c

        lodo_fold_cache[ds] = {
            "tr_mask": tr_mask,
            "te_mask": te_mask,
            "tpl": tpl_f,
            "src_fits": src_fits,
        }
        print(f"  [LODO Fold {ds:10s}] O0 MSE={np.mean(lodo_mses['O0'][te_mask]):.6f} -> O1={np.mean(lodo_mses['O1'][te_mask]):.6f} -> O1_Trans={np.mean(lodo_mses['O1_Trans'][te_mask]):.6f} -> O2={np.mean(lodo_mses['O2'][te_mask]):.6f} -> O3={np.mean(lodo_mses['O3'][te_mask]):.6f}")

    _summarize_oracle_rows("lodo_template", "O0", lodo_mses["O0"], None, log_v0_override=lodo_o0_logv)
    for mname in ("O1", "O1_Trans", "O2", "O3"):
        _summarize_oracle_rows("lodo_template", mname, lodo_mses[mname], lodo_target_fits[mname])  # type: ignore[arg-type]

    oracle_df = pd.DataFrame(oracle_rows)
    oracle_df.to_csv(OUT_DIR / "oracle_comparison.csv", index=False)
    print(f"[CSV] Saved oracle_comparison.csv ({len(oracle_df)} rows)")

    # =========================================================================
    # TASK 2: Early Electrochemical Fingerprint Identifiability + 810-Pair Test
    # =========================================================================
    print("\n=== Task 2: Early Fingerprint Identification (S={10,25,50,100}, Ridge & MLP) ===")
    pairs_810 = build_810_early_similar_pairs(b_tr)
    ident_rows: List[Dict[str, Any]] = []

    for S in PREFIXES:
        # Include O0 static-physics baseline on exact same >S horizon evaluation
        oof_logits_s = np.zeros((n, 4), dtype=np.float64)
        oof_lv0_s = np.zeros(n, dtype=np.float64)
        for ds in DATASET_ORDER:
            te_m = lodo_fold_cache[ds]["te_mask"]
            oof_logits_s[te_m] = lodo_fold_cache[ds]["tpl"]["logits_all"][te_m]
            oof_lv0_s[te_m] = lodo_fold_cache[ds]["tpl"]["log_v0_all"][te_m]
        traj_o0 = eval_future_trajectory_metrics(
            soh, sv, cells, {"logits_all": oof_logits_s}, oof_lv0_s, np.zeros(n), np.zeros(n), S, dset, eol, rc
        )
        pr_o0 = evaluate_810_pair_ranking(pairs_810, eol, oof_lv0_s, oof_lv0_s, n_boot=500, seed=42)
        ident_rows.append(
            {
                "S": S,
                "probe": "StaticPrior",
                "feature_set": "Z_static_only",
                "arch": "O0",
                "cell_chg_mse": traj_o0["cell_chg_mse"],
                "domain_macro_chg_mse": traj_o0["domain_macro_chg_mse"],
                "cell_raw_mse": traj_o0["cell_raw_mse"],
                "within_domain_eol_spearman": traj_o0["within_domain_eol_spearman"],
                "within_domain_h500_spearman": traj_o0["within_domain_h500_spearman"],
                "diag_oracle_logv_spearman": float(stats.spearmanr(oof_lv0_s, [lodo_target_fits["O1"][i]["log_v"] for i in range(n)]).statistic),
                "diag_oracle_kappa_spearman": np.nan,
                "pair810_acc": pr_o0["acc_base"],
                "pair810_ci_lo": pr_o0["acc_base_ci_lo"],
                "pair810_ci_hi": pr_o0["acc_base_ci_hi"],
                "pair810_delta_vs_soh_static": 0.0,
                "pair810_delta_ci_lo": 0.0,
                "pair810_delta_ci_hi": 0.0,
                "pair810_macro7_acc": pr_o0["macro7_acc_base"],
                "pair810_per_ds_json_str": "; ".join(f"{k}:{v:.3f}" for k, v in pr_o0["per_ds_base"].items()),
            }
        )

        X_soh_raw, X_echem_raw = extract_causal_prefix_features(b_tr, Z_raw, S)
        # Recompute causal Z_raw with C-rates <= min(S, 10) (identical for S>=10, verified causal)
        for probe_type in ("Ridge", "MLP"):
            for feat_set, X_raw in (("SOH_Static", X_soh_raw), ("SOH_Static_EChem", X_echem_raw)):
                for arch in ("P1", "P1_Trans", "P2"):
                    # Run strict 10-fold LODO out-of-fold predictions across all 578 cells
                    lv_oof = np.zeros(n, dtype=np.float64)
                    kp_oof = np.zeros(n, dtype=np.float64)
                    at_oof = np.zeros(n, dtype=np.float64)
                    lv_oracle_oof = np.zeros(n, dtype=np.float64)
                    kp_oracle_oof = np.zeros(n, dtype=np.float64)

                    for ds in DATASET_ORDER:
                        fc = lodo_fold_cache[ds]
                        tr_mask = fc["tr_mask"]
                        te_mask = fc["te_mask"]
                        tpl_f = fc["tpl"]
                        src_fits = fc["src_fits"]

                        X_std, _, _, _ = standardize_fit_transform(X_raw, tr_mask)
                        X_tr, X_te = X_std[tr_mask], X_std[te_mask]
                        tr_idx = np.where(tr_mask)[0]
                        te_idx = np.where(te_mask)[0]

                        oracle_mode = "O1" if arch == "P1" else ("O1_Trans" if arch == "P1_Trans" else "O2")
                        lv_src = np.array([src_fits[oracle_mode][ci]["log_v"] for ci in tr_idx])
                        dlv_src = lv_src - tpl_f["log_v0_all"][tr_idx]

                        if arch == "P1":
                            Y_tr = dlv_src[:, None]
                        elif arch == "P1_Trans":
                            at_src = np.array([src_fits[oracle_mode][ci]["a_trans"] for ci in tr_idx])
                            Y_tr = np.column_stack([dlv_src, at_src])
                        else:
                            kp_src = np.array([src_fits[oracle_mode][ci]["kappa"] for ci in tr_idx])
                            Y_tr = np.column_stack([dlv_src, kp_src])

                        Y_pred = fit_predict_probe(X_tr, Y_tr, X_te, probe_type)
                        lv_oof[te_idx] = np.clip(tpl_f["log_v0_all"][te_idx] + Y_pred[:, 0], LOG_V_MIN, LOG_V_MAX)
                        if arch == "P1_Trans":
                            at_oof[te_idx] = np.clip(Y_pred[:, 1], -A_TRANS_MAX, A_TRANS_MAX)
                        elif arch == "P2":
                            kp_oof[te_idx] = np.clip(Y_pred[:, 1], KAPPA_MIN, KAPPA_MAX)

                        # Store LODO held-out cell's own Oracle solely for diagnostic alignment check
                        lv_oracle_oof[te_idx] = np.array([lodo_target_fits[oracle_mode][ci]["log_v"] for ci in te_idx])
                        kp_oracle_oof[te_idx] = np.array([lodo_target_fits[oracle_mode][ci]["kappa"] for ci in te_idx])

                    # Evaluate real future trajectory accuracy using lodo_fold_cache templates (strict OOF)
                    # Build unified OOF tpl arrays for eval_future_trajectory_metrics
                    oof_logits = np.zeros((n, 4), dtype=np.float64)
                    for ds in DATASET_ORDER:
                        te_m = lodo_fold_cache[ds]["te_mask"]
                        oof_logits[te_m] = lodo_fold_cache[ds]["tpl"]["logits_all"][te_m]
                    oof_tpl = {"logits_all": oof_logits}

                    traj_m = eval_future_trajectory_metrics(soh, sv, cells, oof_tpl, lv_oof, kp_oof, at_oof, S, dset, eol, rc)
                    sp_orc_lv = float(stats.spearmanr(lv_oof, lv_oracle_oof).statistic)
                    sp_orc_kp = float(stats.spearmanr(kp_oof, kp_oracle_oof).statistic) if arch == "P2" else np.nan

                    ident_rows.append(
                        {
                            "S": S,
                            "probe": probe_type,
                            "feature_set": feat_set,
                            "arch": arch,
                            "cell_chg_mse": traj_m["cell_chg_mse"],
                            "domain_macro_chg_mse": traj_m["domain_macro_chg_mse"],
                            "cell_raw_mse": traj_m["cell_raw_mse"],
                            "within_domain_eol_spearman": traj_m["within_domain_eol_spearman"],
                            "within_domain_h500_spearman": traj_m["within_domain_h500_spearman"],
                            "diag_oracle_logv_spearman": sp_orc_lv,
                            "diag_oracle_kappa_spearman": sp_orc_kp,
                            # Placeholders filled below for pairwise comparison
                            "pair810_acc": np.nan,
                            "pair810_ci_lo": np.nan,
                            "pair810_ci_hi": np.nan,
                            "pair810_delta_vs_soh_static": np.nan,
                            "pair810_delta_ci_lo": np.nan,
                            "pair810_delta_ci_hi": np.nan,
                            "pair810_macro7_acc": np.nan,
                            "pair810_per_ds_json_str": "",
                            "_lv_oof": lv_oof,  # stripped before CSV save
                        }
                    )

        # Compute 810-pair grouped Bootstrap comparing SOH_Static vs SOH_Static_EChem per (S, probe, arch)
        for probe_type in ("Ridge", "MLP"):
            for arch in ("P1", "P1_Trans", "P2"):
                r_b = next(r for r in ident_rows if r["S"] == S and r["probe"] == probe_type and r["arch"] == arch and r["feature_set"] == "SOH_Static")
                r_e = next(r for r in ident_rows if r["S"] == S and r["probe"] == probe_type and r["arch"] == arch and r["feature_set"] == "SOH_Static_EChem")
                pr = evaluate_810_pair_ranking(pairs_810, eol, r_b["_lv_oof"], r_e["_lv_oof"], n_boot=2000, seed=42)
                r_b["pair810_acc"] = pr["acc_base"]
                r_b["pair810_ci_lo"] = pr["acc_base_ci_lo"]
                r_b["pair810_ci_hi"] = pr["acc_base_ci_hi"]
                r_b["pair810_macro7_acc"] = pr["macro7_acc_base"]
                r_b["pair810_per_ds_json_str"] = "; ".join(f"{k}:{v:.3f}" for k, v in pr["per_ds_base"].items())

                r_e["pair810_acc"] = pr["acc_echem"]
                r_e["pair810_ci_lo"] = pr["acc_echem_ci_lo"]
                r_e["pair810_ci_hi"] = pr["acc_echem_ci_hi"]
                r_e["pair810_delta_vs_soh_static"] = pr["delta_acc"]
                r_e["pair810_delta_ci_lo"] = pr["delta_ci_lo"]
                r_e["pair810_delta_ci_hi"] = pr["delta_ci_hi"]
                r_e["pair810_macro7_acc"] = pr["macro7_acc_echem"]
                r_e["pair810_per_ds_json_str"] = "; ".join(f"{k}:{v:.3f}" for k, v in pr["per_ds_echem"].items())

        print(f"  [S={S:3d}] Completed Ridge & MLP probes + 810-pair grouped Bootstrap")

    for r in ident_rows:
        r.pop("_lv_oof", None)

    ident_df = pd.DataFrame(ident_rows)
    ident_df.to_csv(OUT_DIR / "parameter_identifiability.csv", index=False)
    print(f"[CSV] Saved parameter_identifiability.csv ({len(ident_df)} rows)")
    print(f"[DONE] Phase D2-Final completed in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
