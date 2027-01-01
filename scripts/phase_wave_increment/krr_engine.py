"""Strictly inner-fold-isolated preprocessing, GroupCV, pairwise RBF KRR, linear ridge & Cabs.

Uses wave_pair_core.pair_krr_grid verbatim. Zero leakage from held-out outer or inner folds.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_wave_increment.wave_pair_core import edges, group_loss, pair_krr_grid

GAMMA_GRID: Tuple[float, ...] = (0.25, 1.0, 4.0)
LAMBDA_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
INNER_FALLBACK_MIN_GROUPS = 10
INNER_FALLBACK_CFG = (1.0, 1e-2)
INNER_SEED = 2026


def make_balanced_inner_folds(groups: np.ndarray, n_inner: int = 4, seed: int = INNER_SEED) -> np.ndarray:
    """Assign each unique aging_condition_id deterministically to balanced inner folds (group-isolated)."""
    g = np.asarray(groups, dtype=np.int64)
    uniq, counts = np.unique(g, return_counts=True)
    # Shuffle ties deterministically, then sort descending by size (greedy load balancing)
    rng = np.random.default_rng(seed)
    order = np.argsort(-counts, kind="mergesort")
    tie_noise = rng.random(len(uniq))
    # Sort primarily by (-count, -is_repeat, tie_noise)
    keys = [(-int(counts[i]), 0 if counts[i] >= 2 else 1, float(tie_noise[i])) for i in range(len(uniq))]
    order = sorted(range(len(uniq)), key=lambda i: keys[i])

    # Track (n_repeat_groups, n_cells) per inner fold
    load_rep = [0] * n_inner
    load_cells = [0] * n_inner
    g_to_f: Dict[int, int] = {}
    for idx in order:
        gid = int(uniq[idx])
        sz = int(counts[idx])
        f_best = min(range(n_inner), key=lambda f: (load_rep[f], load_cells[f], f))
        g_to_f[gid] = f_best
        if sz >= 2:
            load_rep[f_best] += 1
        load_cells[f_best] += sz
    return np.array([g_to_f[int(x)] for x in g], dtype=np.int64)


def fit_transform_blocks(
    blocks_tr: Sequence[np.ndarray],
    blocks_ev: Sequence[np.ndarray],
    binary_cols_per_block: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Inner-train-only median impute, standardize, drop std<1e-8, clip +-5, binary unscaled,
    block-scale each block by 1/sqrt(n_active_in_block).
    """
    z_tr_list: List[np.ndarray] = []
    z_ev_list: List[np.ndarray] = []
    n_act_tot = 0
    for bt, be, bcols in zip(blocks_tr, blocks_ev, binary_cols_per_block):
        xt = np.asarray(bt, dtype=np.float64)
        xe = np.asarray(be, dtype=np.float64)
        W = xt.shape[1]
        assert xe.shape[1] == W
        bset = set(int(c) for c in bcols)
        cols_t = []
        cols_e = []
        for j in range(W):
            vt = xt[:, j]
            ve = xe[:, j]
            if j in bset:
                ft = np.where(np.isfinite(vt), vt, 0.0)
                fe = np.where(np.isfinite(ve), ve, 0.0)
                if np.std(ft) >= 1e-8:
                    cols_t.append(ft)
                    cols_e.append(fe)
            else:
                fin = np.isfinite(vt)
                if not fin.any():
                    continue
                med = float(np.median(vt[fin]))
                imp_t = np.where(fin, vt, med)
                sd = float(np.std(imp_t, ddof=0))
                if not np.isfinite(sd) or sd < 1e-8:
                    continue
                mu = float(np.mean(imp_t))
                imp_e = np.where(np.isfinite(ve), ve, med)
                cols_t.append(np.clip((imp_t - mu) / sd, -5.0, 5.0))
                cols_e.append(np.clip((imp_e - mu) / sd, -5.0, 5.0))
        if cols_t:
            na = len(cols_t)
            n_act_tot += na
            sc = 1.0 / np.sqrt(float(na))
            z_tr_list.append(np.column_stack(cols_t) * sc)
            z_ev_list.append(np.column_stack(cols_e) * sc)
    if not z_tr_list:
        return np.zeros((blocks_tr[0].shape[0], 0), dtype=np.float64), np.zeros((blocks_ev[0].shape[0], 0), dtype=np.float64), {"n_active_cols": 0}
    return np.concatenate(z_tr_list, axis=1), np.concatenate(z_ev_list, axis=1), {"n_active_cols": n_act_tot}


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    sa = np.sum(A * A, axis=1)
    sb = np.sum(B * B, axis=1)
    return np.maximum(sa[:, None] + sb[None, :] - 2.0 * (A @ B.T), 0.0)


def _median_nonzero_d2(D2: np.ndarray) -> float:
    iu = np.triu_indices(D2.shape[0], k=1)
    v = D2[iu]
    v = v[v > 1e-12]
    return float(np.median(v)) if v.size > 0 else 1.0


def _kernel_eff_rank(K: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(0.5 * (K + K.T))
    ev = np.maximum(ev, 0.0)
    s = float(ev.sum())
    if s <= 1e-30:
        return 0.0
    p = ev / s
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def _single_cell_weighted_krr_grid(
    K: np.ndarray,
    Kq: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    lambdas: Sequence[float],
) -> np.ndarray:
    """Group-equal single-cell KRR (includes singletons!) with closed-form intercept & eigendecomposition.
    Minimizes mean_g mean_{i in g} (f(x_i) + b - y_i)^2 + lam ||f||_H^2.
    """
    n = len(y)
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    n_g = float(len(counts))
    w = 1.0 / (n_g * counts[inv].astype(np.float64))  # sum(w) == 1.0
    sw = np.sqrt(w)
    # Center kernel & target with respect to weights w (exact optimal intercept b)
    y_bar = float(np.sum(w * y))
    yc = y - y_bar
    Kw = K @ w
    wKw = float(w @ Kw)
    Kc = K - Kw[:, None] - Kw[None, :] + wKw
    Kqc = Kq - (Kq @ w)[:, None] - Kw[None, :] + wKw

    # Solve (sw*Kc*sw + lam*I) u = sw*yc -> alpha = sw*u
    H = (sw[:, None] * Kc) * sw[None, :]
    ev, V = np.linalg.eigh(0.5 * (H + H.T))
    ev = np.maximum(ev, 0.0)
    uy = V.T @ (sw * yc)
    a = np.asarray(lambdas, dtype=np.float64)
    U = V @ (uy[:, None] / (ev[:, None] + a[None, :]))
    alpha = sw[:, None] * U
    return Kqc @ alpha + y_bar


def fit_predict_pairwise_krr_cv(
    blocks_fit: Sequence[np.ndarray],
    blocks_held: Sequence[np.ndarray],
    binary_cols: Sequence[Sequence[int]],
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    *,
    mode: str = "pair_rbf",   # "pair_rbf" | "pair_linear" | "cabs_rbf"
    gamma_grid: Sequence[float] = GAMMA_GRID,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    n_inner: int = 4,
    inner_seed: int = INNER_SEED,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run inner GroupCV strictly on outer fit, refit on full outer fit, predict held once."""
    if mode == "pair_linear":
        gammas_use: Sequence[float] = (1.0,)
    else:
        gammas_use = gamma_grid

    # Check if sufficient inner repeat groups exist across folds
    inner_f = make_balanced_inner_folds(g_fit, n_inner=n_inner, seed=inner_seed)
    n_inner_rep_groups = 0
    for inf in range(n_inner):
        va_m = inner_f == inf
        if va_m.any() and len(edges(g_fit[va_m])[0]) > 0:
            n_inner_rep_groups += int(len(np.unique(g_fit[va_m][edges(g_fit[va_m])[0]])))

    used_fallback = False
    if n_inner_rep_groups < INNER_FALLBACK_MIN_GROUPS:
        best_cfg = (float(gammas_use[0]) if mode == "pair_linear" else INNER_FALLBACK_CFG[0], INNER_FALLBACK_CFG[1])
        used_fallback = True
    else:
        # Collect per-cfg (group_mse sums across ALL inner held-out repeat groups)
        cfg_scores: Dict[Tuple[float, float], List[float]] = {(float(gm), float(lm)): [] for gm in gammas_use for lm in lambda_grid}
        for inf in range(n_inner):
            tr_m = inner_f != inf
            va_m = inner_f == inf
            ij_va = edges(g_fit[va_m])
            if len(ij_va[0]) == 0:
                continue
            if mode != "cabs_rbf" and len(edges(g_fit[tr_m])[0]) == 0:
                continue
            b_tr = [b[tr_m] for b in blocks_fit]
            b_va = [b[va_m] for b in blocks_fit]
            Z_tr, Z_va, _ = fit_transform_blocks(b_tr, b_va, binary_cols)
            if Z_tr.shape[1] == 0:
                pred0 = np.zeros(int(va_m.sum()), dtype=np.float64)
                _, mses, _, _ = group_loss(y_fit[va_m], pred0, g_fit[va_m], ij_va)
                for cfg in cfg_scores:
                    cfg_scores[cfg].extend(mses.tolist())
                continue

            if mode == "pair_linear":
                K_tr = Z_tr @ Z_tr.T
                K_va = Z_va @ Z_tr.T
                preds = pair_krr_grid(K_tr, K_va, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                for li, lm in enumerate(lambda_grid):
                    _, mses, _, _ = group_loss(y_fit[va_m], preds[:, li], g_fit[va_m], ij_va)
                    cfg_scores[(1.0, float(lm))].extend(mses.tolist())
            else:
                D2_tr = _sq_dists(Z_tr, Z_tr)
                D2_va = _sq_dists(Z_va, Z_tr)
                med_d2 = _median_nonzero_d2(D2_tr)
                for gm in gammas_use:
                    sig2 = max(2.0 * float(gm) * med_d2, 1e-12)
                    K_tr = np.exp(-D2_tr / sig2)
                    K_va = np.exp(-D2_va / sig2)
                    if mode == "pair_rbf":
                        preds = pair_krr_grid(K_tr, K_va, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                    else:
                        preds = _single_cell_weighted_krr_grid(K_tr, K_va, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                    for li, lm in enumerate(lambda_grid):
                        _, mses, _, _ = group_loss(y_fit[va_m], preds[:, li], g_fit[va_m], ij_va)
                        cfg_scores[(float(gm), float(lm))].extend(mses.tolist())

        # Tie-break: lowest mean MSE, then largest lambda, then gamma closest to 1.0
        best_cfg = min(
            cfg_scores.keys(),
            key=lambda c: (float(np.mean(cfg_scores[c])), -c[1], abs(c[0] - 1.0)),
        )

    # Final refit on full outer fit -> single prediction on held
    Z_fit, Z_held, prep_info = fit_transform_blocks(blocks_fit, blocks_held, binary_cols)
    if Z_fit.shape[1] == 0:
        return np.zeros(blocks_held[0].shape[0], dtype=np.float64), {
            "gamma": best_cfg[0], "lam": best_cfg[1], "n_active_cols": 0,
            "med_d2": 0.0, "eff_rank": 0.0, "n_inner_rep_groups": n_inner_rep_groups,
            "used_fallback": used_fallback,
            "hit_lam_lo": best_cfg[1] == min(lambda_grid), "hit_lam_hi": best_cfg[1] == max(lambda_grid),
            "hit_gam_lo": best_cfg[0] == min(gammas_use), "hit_gam_hi": best_cfg[0] == max(gammas_use),
        }

    if mode == "pair_linear":
        K_f = Z_fit @ Z_fit.T
        K_h = Z_held @ Z_fit.T
        med_d2_f = float("nan")
        pred_h = pair_krr_grid(K_f, K_h, y_fit, g_fit, [best_cfg[1]])[:, 0]
    else:
        D2_f = _sq_dists(Z_fit, Z_fit)
        D2_h = _sq_dists(Z_held, Z_fit)
        med_d2_f = _median_nonzero_d2(D2_f)
        sig2_f = max(2.0 * best_cfg[0] * med_d2_f, 1e-12)
        K_f = np.exp(-D2_f / sig2_f)
        K_h = np.exp(-D2_h / sig2_f)
        if mode == "pair_rbf":
            pred_h = pair_krr_grid(K_f, K_h, y_fit, g_fit, [best_cfg[1]])[:, 0]
        else:
            pred_h = _single_cell_weighted_krr_grid(K_f, K_h, y_fit, g_fit, [best_cfg[1]])[:, 0]

    assert np.all(np.isfinite(pred_h))
    return pred_h, {
        "gamma": best_cfg[0],
        "lam": best_cfg[1],
        "n_active_cols": int(prep_info["n_active_cols"]),
        "med_d2": med_d2_f,
        "eff_rank": _kernel_eff_rank(K_f),
        "n_inner_rep_groups": n_inner_rep_groups,
        "used_fallback": used_fallback,
        "hit_lam_lo": bool(best_cfg[1] == min(lambda_grid)),
        "hit_lam_hi": bool(best_cfg[1] == max(lambda_grid)),
        "hit_gam_lo": bool(mode != "pair_linear" and best_cfg[0] == min(gammas_use)),
        "hit_gam_hi": bool(mode != "pair_linear" and best_cfg[0] == max(gammas_use)),
    }
