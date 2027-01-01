"""Strictly inner-train-isolated preprocessing, kernel fusion, Nystrom+PCG T solver, and leak-free Residual.

Reuses wave_pair_core (edges, group_loss, pair_krr_grid), krr_engine.make_balanced_inner_folds,
and probe_solver (compute_row_weights, solve_ridge_knots_pcg, solve_ridge_knots_dense_ref).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_cr_probe.probe_solver import (
    compute_row_weights,
    solve_ridge_knots_dense_ref,
    solve_ridge_knots_pcg,
)
from scripts.phase_wave_increment.krr_engine import (
    _kernel_eff_rank,
    _median_nonzero_d2,
    _sq_dists,
    make_balanced_inner_folds,
)
from scripts.phase_wave_increment.wave_pair_core import edges, group_loss, pair_krr_grid

P_LAM_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
T_LAM_GRID: Tuple[float, ...] = (0.003, 0.01, 0.03, 0.1)
ADDCV_ALPHAS: Tuple[float, ...] = (0.0, 0.01, 0.1, 1.0, 10.0)
GAMMA_SENS_P: Tuple[float, ...] = (0.25, 1.0, 4.0)
STAGE1_P_LAM = 0.01
STAGE1_T_LAM = 0.01
STAGE1_GAMMA = 1.0
NYSTROM_LANDMARKS = 128
NYSTROM_SEED = 2026
INNER_SEED = 2026
SUBFOLD_SEED = 2026
TIE_TOL_UNSCALED = 1e-12
TIE_TOL_X1E6 = TIE_TOL_UNSCALED * 1e6  # 1e-6


def fit_transform_blocks_list(
    blocks_tr: Sequence[np.ndarray],
    blocks_ev: Sequence[np.ndarray],
    binary_cols_per_block: Sequence[Sequence[int]],
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    """Inner-train-only median impute, standardize, drop std<1e-8, clip +-5, binary unscaled,
    block-scale each block by 1/sqrt(n_active_in_block). Returns per-block transformed arrays.
    """
    n_tr = int(blocks_tr[0].shape[0])
    n_ev = int(blocks_ev[0].shape[0])
    zt_list: List[np.ndarray] = []
    ze_list: List[np.ndarray] = []
    active_counts: List[int] = []
    for bt, be, bcols in zip(blocks_tr, blocks_ev, binary_cols_per_block):
        xt = np.asarray(bt, dtype=np.float64)
        xe = np.asarray(be, dtype=np.float64)
        if xt.shape[1] == 0:
            zt_list.append(np.zeros((n_tr, 0), dtype=np.float64))
            ze_list.append(np.zeros((n_ev, 0), dtype=np.float64))
            active_counts.append(0)
            continue
        assert xe.shape[1] == xt.shape[1]
        bset = set(int(c) for c in bcols)
        ct: List[np.ndarray] = []
        ce: List[np.ndarray] = []
        for j in range(xt.shape[1]):
            vt, ve = xt[:, j], xe[:, j]
            if j in bset:
                ft = np.where(np.isfinite(vt), vt, 0.0)
                fe = np.where(np.isfinite(ve), ve, 0.0)
                if float(np.std(ft, ddof=0)) >= 1e-8:
                    ct.append(ft)
                    ce.append(fe)
            else:
                fin = np.isfinite(vt)
                if not fin.any():
                    continue
                med = float(np.median(vt[fin]))
                imp_t = np.where(fin, vt, med)
                sd = float(np.std(imp_t, ddof=0))
                if not math.isfinite(sd) or sd < 1e-8:
                    continue
                mu = float(np.mean(imp_t))
                imp_e = np.where(np.isfinite(ve), ve, med)
                ct.append(np.clip((imp_t - mu) / sd, -5.0, 5.0))
                ce.append(np.clip((imp_e - mu) / sd, -5.0, 5.0))
        if ct:
            na = len(ct)
            sc = 1.0 / math.sqrt(float(na))
            zt_list.append(np.column_stack(ct) * sc)
            ze_list.append(np.column_stack(ce) * sc)
            active_counts.append(na)
        else:
            zt_list.append(np.zeros((n_tr, 0), dtype=np.float64))
            ze_list.append(np.zeros((n_ev, 0), dtype=np.float64))
            active_counts.append(0)
    return zt_list, ze_list, {"active_counts": active_counts, "n_active_cols": int(sum(active_counts))}


def fit_transform_blocks_per_prefix(
    blocks_tr: Sequence[np.ndarray],
    blocks_ev: Sequence[np.ndarray],
    binary_cols_per_block: Sequence[Sequence[int]],
    pref_tr: np.ndarray,
    pref_ev: np.ndarray,
    *,
    n_prefixes: int = 4,
    append_s_onehot_to_block0: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    """Per-prefix continuous preprocessing keeping identical col layout (constant cols zeroed),
    block-scaled by 1/sqrt(n_active_cols), then appending unscaled 4-col S one-hot to block 0.
    """
    n_tr = int(blocks_tr[0].shape[0])
    n_ev = int(blocks_ev[0].shape[0])
    pt = np.asarray(pref_tr, dtype=np.int64)
    pe = np.asarray(pref_ev, dtype=np.int64)
    zt_list: List[np.ndarray] = []
    ze_list: List[np.ndarray] = []
    active_counts: List[int] = []

    for bi, (bt, be, bcols) in enumerate(zip(blocks_tr, blocks_ev, binary_cols_per_block)):
        xt = np.asarray(bt, dtype=np.float64)
        xe = np.asarray(be, dtype=np.float64)
        W = int(xt.shape[1])
        assert xe.shape[1] == W
        bset = set(int(c) for c in bcols)
        ot = np.zeros((n_tr, W), dtype=np.float64)
        oe = np.zeros((n_ev, W), dtype=np.float64)
        col_live = np.zeros(W, dtype=bool)
        for s_idx in range(n_prefixes):
            mtr = pt == s_idx
            mev = pe == s_idx
            if not mtr.any():
                continue
            for j in range(W):
                vt = xt[mtr, j]
                ve = xe[mev, j] if mev.any() else np.zeros(0, dtype=np.float64)
                if j in bset:
                    ft = np.where(np.isfinite(vt), vt, 0.0)
                    fe = np.where(np.isfinite(ve), ve, 0.0)
                    if float(np.std(ft, ddof=0)) >= 1e-8:
                        ot[mtr, j] = ft
                        if mev.any():
                            oe[mev, j] = fe
                        col_live[j] = True
                else:
                    fin = np.isfinite(vt)
                    if not fin.any():
                        continue
                    med = float(np.median(vt[fin]))
                    imp_t = np.where(fin, vt, med)
                    sd = float(np.std(imp_t, ddof=0))
                    if not math.isfinite(sd) or sd < 1e-8:
                        continue
                    mu = float(np.mean(imp_t))
                    ot[mtr, j] = np.clip((imp_t - mu) / sd, -5.0, 5.0)
                    if mev.any():
                        imp_e = np.where(np.isfinite(ve), ve, med)
                        oe[mev, j] = np.clip((imp_e - mu) / sd, -5.0, 5.0)
                    col_live[j] = True
        na = int(col_live.sum())
        if na > 0:
            sc = 1.0 / math.sqrt(float(na))
            ot = ot * sc
            oe = oe * sc
        if bi == 0 and append_s_onehot_to_block0:
            oh_t = np.eye(n_prefixes, dtype=np.float64)[pt]
            oh_e = np.eye(n_prefixes, dtype=np.float64)[pe]
            # Keep all 4 S one-hot cols unscaled in {0, 1}, never dropped by per-prefix constant pruning
            ot = np.concatenate([ot, oh_t], axis=1)
            oe = np.concatenate([oe, oh_e], axis=1)
            active_counts.append(na + n_prefixes)
        else:
            active_counts.append(na)
        zt_list.append(ot)
        ze_list.append(oe)
    return zt_list, ze_list, {"active_counts": active_counts, "n_active_cols": int(sum(active_counts))}


def rbf_kernel_train_eval(
    Z_tr: np.ndarray,
    Z_ev: np.ndarray,
    gamma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute RBF kernel normalized strictly on train rows (diag == 1)."""
    n_tr = int(Z_tr.shape[0])
    n_ev = int(Z_ev.shape[0])
    if Z_tr.shape[1] == 0:
        return (
            np.ones((n_tr, n_tr), dtype=np.float64),
            np.ones((n_ev, n_tr), dtype=np.float64),
            {"med_d2": 0.0, "degenerate": True, "eff_rank": 1.0},
        )
    D2_tr = _sq_dists(Z_tr, Z_tr)
    D2_ev = _sq_dists(Z_ev, Z_tr)
    iu = np.triu_indices(n_tr, k=1)
    v = D2_tr[iu]
    v = v[v > 1e-12]
    if v.size == 0:
        return (
            np.ones((n_tr, n_tr), dtype=np.float64),
            np.ones((n_ev, n_tr), dtype=np.float64),
            {"med_d2": 0.0, "degenerate": True, "eff_rank": 1.0},
        )
    med_d2 = float(np.median(v))
    sig2 = max(2.0 * float(gamma) * med_d2, 1e-12)
    K_tr = np.exp(-D2_tr / sig2)
    K_ev = np.exp(-D2_ev / sig2)
    # Symmetrize train kernel for numerical stability; diagonal is strictly 1.0
    K_tr = 0.5 * (K_tr + K_tr.T)
    np.fill_diagonal(K_tr, 1.0)
    return K_tr, K_ev, {"med_d2": med_d2, "degenerate": False}


def block_d2_shares(z_tr_list: Sequence[np.ndarray]) -> List[float]:
    """Mean upper-triangular squared distance share contributed by each block."""
    n = int(z_tr_list[0].shape[0])
    if n < 2:
        return [0.0 for _ in z_tr_list]
    iu = np.triu_indices(n, k=1)
    means = []
    for z in z_tr_list:
        if z.shape[1] == 0:
            means.append(0.0)
        else:
            d2 = _sq_dists(z, z)[iu]
            means.append(float(np.mean(d2)))
    tot = sum(means)
    if tot <= 1e-30:
        return [0.0 for _ in means]
    return [m / tot for m in means]


def add_kernel(
    kb: np.ndarray,
    kw: np.ndarray,
    alpha: float,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    kb_a = np.asarray(kb, dtype=np.float64)
    kw_a = np.asarray(kw, dtype=np.float64)
    r = np.asarray(rows, dtype=bool)
    c = np.asarray(cols, dtype=bool)
    if kb_a.shape != kw_a.shape or kb_a.shape != (r.size, c.size):
        raise ValueError("add_kernel shape mismatch")
    if not (math.isfinite(alpha) and alpha >= 0.0 and np.isfinite(kb_a).all()):
        raise ValueError("invalid base kernel or alpha")
    if alpha == 0.0:
        return kb_a.copy()
    w = np.where(r[:, None] & c[None, :], kw_a, 0.0)
    if not np.isfinite(w).all():
        raise ValueError("nonfinite usable wave kernel")
    return (kb_a + alpha * w) / (1.0 + alpha)


def residual_gram(
    G: np.ndarray,
    rhs: np.ndarray,
    c: np.ndarray,
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact quadratic change-MSE residual transform for correction knots added to cross-fitted base."""
    G_a, rhs_a, c_a, base_a = (np.asarray(a, dtype=np.float64) for a in (G, rhs, c, base))
    if (
        rhs_a.shape != base_a.shape
        or rhs_a.shape[:-1] != c_a.shape
        or G_a.shape != rhs_a.shape + (rhs_a.shape[-1],)
        or not all(np.isfinite(a).all() for a in (G_a, rhs_a, c_a, base_a))
    ):
        raise ValueError("bad Gram dimensions or nonfinite data")
    gb = np.einsum("...ij,...j->...i", G_a, base_a)
    return G_a, rhs_a - gb, c_a + np.sum(base_a * (gb - 2.0 * rhs_a), axis=-1)


def _select_best_cfg(
    cfg_scores: Dict[Tuple[Any, ...], float],
    key_fn: Callable[[Tuple[Any, ...]], Tuple[Any, ...]],
) -> Tuple[Any, ...]:
    best_score = min(cfg_scores.values())
    near = [cfg for cfg, sc in cfg_scores.items() if sc <= best_score + TIE_TOL_X1E6]
    return min(near, key=key_fn)


def _pair_kernel_predict(
    K_tr: np.ndarray,
    K_ev: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    lams: Sequence[float],
) -> np.ndarray:
    if len(edges(g_tr)[0]) == 0:
        return np.zeros((K_ev.shape[0], len(lams)), dtype=np.float64)
    return pair_krr_grid(K_tr, K_ev, y_tr, g_tr, lams)


def _stage1_crossfit_p(
    x_blocks: Sequence[np.ndarray],
    x_bin: Sequence[Sequence[int]],
    y: np.ndarray,
    g: np.ndarray,
    n_subfolds: int,
    seed: int,
    fit_tracker: Optional[List[Dict[str, Any]]] = None,
    tracker_tag: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """Cross-fit fixed Stage-1 X_fixed (gamma=1, lam=0.01) across balanced group subfolds."""
    subf = make_balanced_inner_folds(g, n_inner=n_subfolds, seed=seed)
    preds = np.zeros(len(y), dtype=np.float64)
    for sf in range(n_subfolds):
        tr_m = subf != sf
        va_m = subf == sf
        if not va_m.any():
            continue
        if fit_tracker is not None:
            fit_tracker.append({
                "tag": tracker_tag, "subfold": sf,
                "train_groups": sorted(set(int(x) for x in g[tr_m])),
                "val_groups": sorted(set(int(x) for x in g[va_m])),
            })
        if not tr_m.any() or len(edges(g[tr_m])[0]) == 0:
            preds[va_m] = 0.0
            continue
        zt_l, zv_l, _ = fit_transform_blocks_list([b[tr_m] for b in x_blocks], [b[va_m] for b in x_blocks], x_bin)
        Zt = np.concatenate(zt_l, axis=1)
        Zv = np.concatenate(zv_l, axis=1)
        Kt, Kv, _ = rbf_kernel_train_eval(Zt, Zv, gamma=STAGE1_GAMMA)
        preds[va_m] = _pair_kernel_predict(Kt, Kv, y[tr_m], g[tr_m], [STAGE1_P_LAM])[:, 0]
    return preds, subf


def fit_predict_p_arm(
    x_blocks_fit: Sequence[np.ndarray],
    x_blocks_held: Sequence[np.ndarray],
    x_bin: Sequence[Sequence[int]],
    f_block_fit: Optional[np.ndarray],
    f_block_held: Optional[np.ndarray],
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    *,
    arm_kind: str = "single",          # single | concat | add1 | addcv | residual
    gamma_grid: Sequence[float] = (1.0,),
    lambda_grid: Sequence[float] = P_LAM_GRID,
    alphas: Sequence[float] = ADDCV_ALPHAS,
    inner_cv_mode: str = "all_pairs",  # all_pairs | near_caliper_val
    match_ab_fit: Optional[np.ndarray] = None,
    match_tol: float = 0.005,
    n_inner: int = 4,
    inner_seed: int = INNER_SEED,
    stage1_cache: Optional[Dict[str, Any]] = None,
    fixed_single_cfg: Optional[Tuple[float, float]] = None,
    fit_tracker: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact pairwise RBF KRR on matched training subset with strict inner-GroupCV."""
    assert arm_kind in ("single", "concat", "add1", "addcv", "residual")
    n_fit = int(len(g_fit))
    n_held = int(x_blocks_held[0].shape[0])
    if len(edges(g_fit)[0]) == 0:
        return np.zeros(n_held, dtype=np.float64), {
            "arm_kind": arm_kind, "used_fallback": True, "reason": "no_train_pairs",
            "gamma": 1.0, "alpha": 0.0, "lam": STAGE1_P_LAM, "zero_corr": True,
        }

    inner_f = make_balanced_inner_folds(g_fit, n_inner=n_inner, seed=inner_seed)
    all_ones_fit = np.ones(n_fit, dtype=bool)

    def _val_edges(va_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if inner_cv_mode == "near_caliper_val":
            assert match_ab_fit is not None
            elig = np.all(np.isfinite(match_ab_fit[va_m]), axis=1)
            return edges(g_fit[va_m], eligible=elig, match=match_ab_fit[va_m], tol=match_tol)
        return edges(g_fit[va_m])

    # Count inner repeat groups for safety fallback
    n_inner_rep = 0
    for inf in range(n_inner):
        va_m = inner_f == inf
        if va_m.any():
            ij_v = _val_edges(va_m)
            if len(ij_v[0]) > 0:
                n_inner_rep += int(len(np.unique(g_fit[va_m][ij_v[0]])))

    def _prep_x_and_f(tr_m: np.ndarray, va_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[float]]:
        ztx_l, zvx_l, _ = fit_transform_blocks_list(
            [b[tr_m] for b in x_blocks_fit], [b[va_m] for b in x_blocks_fit], x_bin,
        )
        Ztx = np.concatenate(ztx_l, axis=1)
        Zvx = np.concatenate(zvx_l, axis=1)
        if f_block_fit is None:
            return Ztx, Zvx, np.zeros((int(tr_m.sum()), 0)), np.zeros((int(va_m.sum()), 0)), block_d2_shares(ztx_l)
        ztf_l, zvf_l, _ = fit_transform_blocks_list([f_block_fit[tr_m]], [f_block_fit[va_m]], [()])
        return Ztx, Zvx, ztf_l[0], zvf_l[0], block_d2_shares(ztx_l + ztf_l)

    if arm_kind == "single" and fixed_single_cfg is not None:
        gm_f, lm_f = float(fixed_single_cfg[0]), float(fixed_single_cfg[1])
        zt_l, zh_l, info_p = fit_transform_blocks_list(x_blocks_fit, x_blocks_held, x_bin)
        Zt = np.concatenate(zt_l, axis=1)
        Zh = np.concatenate(zh_l, axis=1)
        Kt, Kh, kinfo = rbf_kernel_train_eval(Zt, Zh, gamma=gm_f)
        pred_h = _pair_kernel_predict(Kt, Kh, y_fit, g_fit, [lm_f])[:, 0]
        return pred_h, {
            "arm_kind": arm_kind, "gamma": gm_f, "alpha": 0.0, "lam": lm_f, "zero_corr": False,
            "n_active_cols": int(info_p["n_active_cols"]), "med_d2_x": kinfo["med_d2"],
            "eff_rank": _kernel_eff_rank(Kt), "used_fallback": False, "n_inner_rep_groups": n_inner_rep,
            "d2_shares": block_d2_shares(zt_l),
        }

    # Candidate selection
    used_fallback = False
    if n_inner_rep < 4:
        used_fallback = True
        if arm_kind == "residual":
            best_cfg: Tuple[Any, ...] = (1, float(STAGE1_P_LAM))
        elif arm_kind == "addcv":
            best_cfg = (1.0, 0.0, 0.01)
        elif arm_kind == "add1":
            best_cfg = (1.0, 1.0, 0.01)
        else:
            best_cfg = (1.0, 0.0, 0.01)
    elif arm_kind == "residual":
        assert f_block_fit is not None and f_block_held is not None
        scores_acc: Dict[Tuple[int, float], List[float]] = {(1, float(STAGE1_P_LAM)): []}
        for lm in lambda_grid:
            scores_acc[(0, float(lm))] = []
        for inf in range(n_inner):
            tr_m = inner_f != inf
            va_m = inner_f == inf
            if not va_m.any() or not tr_m.any():
                continue
            ij_v = _val_edges(va_m)
            if len(ij_v[0]) == 0 or len(edges(g_fit[tr_m])[0]) == 0:
                continue
            ck = f"p_inner_{inf}"
            if stage1_cache is not None and ck in stage1_cache:
                b_tr, b_va = stage1_cache[ck]
            else:
                b_tr, _ = _stage1_crossfit_p(
                    [bx[tr_m] for bx in x_blocks_fit], x_bin, y_fit[tr_m], g_fit[tr_m],
                    n_subfolds=3, seed=SUBFOLD_SEED, fit_tracker=fit_tracker, tracker_tag=f"p_in{inf}_sub",
                )
                ztx_l, zvx_l, _ = fit_transform_blocks_list(
                    [bx[tr_m] for bx in x_blocks_fit], [bx[va_m] for bx in x_blocks_fit], x_bin,
                )
                Kx_t, Kx_v, _ = rbf_kernel_train_eval(np.concatenate(ztx_l, axis=1), np.concatenate(zvx_l, axis=1), gamma=STAGE1_GAMMA)
                b_va = _pair_kernel_predict(Kx_t, Kx_v, y_fit[tr_m], g_fit[tr_m], [STAGE1_P_LAM])[:, 0]
                if stage1_cache is not None:
                    stage1_cache[ck] = (b_tr, b_va)
            if fit_tracker is not None:
                fit_tracker.append({
                    "tag": f"p_in{inf}_s2",
                    "train_groups": sorted(set(int(x) for x in g_fit[tr_m])),
                    "val_groups": sorted(set(int(x) for x in g_fit[va_m])),
                })
            # Zero correction baseline
            _, m0, _, _ = group_loss(y_fit[va_m], b_va, g_fit[va_m], ij_v)
            scores_acc[(1, float(STAGE1_P_LAM))].extend(m0.tolist())
            # Stage 2 on cross-fitted residual y_tr - b_tr
            ztf_l, zvf_l, _ = fit_transform_blocks_list([f_block_fit[tr_m]], [f_block_fit[va_m]], [()])
            Kf_t, Kf_v, kfi = rbf_kernel_train_eval(ztf_l[0], zvf_l[0], gamma=1.0)
            if kfi["degenerate"]:
                for lm in lambda_grid:
                    scores_acc[(0, float(lm))].extend(m0.tolist())
            else:
                deltas = _pair_kernel_predict(Kf_t, Kf_v, y_fit[tr_m] - b_tr, g_fit[tr_m], lambda_grid)
                for li, lm in enumerate(lambda_grid):
                    _, ml, _, _ = group_loss(y_fit[va_m], b_va + deltas[:, li], g_fit[va_m], ij_v)
                    scores_acc[(0, float(lm))].extend(ml.tolist())
        cfg_means = {k: float(np.mean(v)) for k, v in scores_acc.items() if v}
        # Prefer zero_corr (0 before 1? No: zero_corr flag is 1 -> simpler -> key starts with 0 if zero_corr)
        best_cfg = _select_best_cfg(cfg_means, lambda c: (0 if c[0] == 1 else 1, -c[1]))
    else:
        scores_acc_g: Dict[Tuple[float, float, float], List[float]] = {}
        al_use: Sequence[float] = (0.0,) if arm_kind in ("single", "concat") else ((1.0,) if arm_kind == "add1" else alphas)
        for gm in gamma_grid:
            for al in al_use:
                for lm in lambda_grid:
                    scores_acc_g[(float(gm), float(al), float(lm))] = []
        for inf in range(n_inner):
            tr_m = inner_f != inf
            va_m = inner_f == inf
            if not va_m.any() or not tr_m.any():
                continue
            ij_v = _val_edges(va_m)
            if len(ij_v[0]) == 0 or len(edges(g_fit[tr_m])[0]) == 0:
                continue
            if fit_tracker is not None:
                fit_tracker.append({
                    "tag": f"p_in{inf}",
                    "train_groups": sorted(set(int(x) for x in g_fit[tr_m])),
                    "val_groups": sorted(set(int(x) for x in g_fit[va_m])),
                })
            Ztx, Zvx, Ztf, Zvf, _ = _prep_x_and_f(tr_m, va_m)
            if arm_kind in ("single", "concat"):
                Zt = Ztx if arm_kind == "single" else np.concatenate([Ztx, Ztf], axis=1)
                Zv = Zvx if arm_kind == "single" else np.concatenate([Zvx, Zvf], axis=1)
                for gm in gamma_grid:
                    Kt, Kv, _ = rbf_kernel_train_eval(Zt, Zv, gamma=gm)
                    preds = _pair_kernel_predict(Kt, Kv, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                    for li, lm in enumerate(lambda_grid):
                        _, ml, _, _ = group_loss(y_fit[va_m], preds[:, li], g_fit[va_m], ij_v)
                        scores_acc_g[(float(gm), 0.0, float(lm))].extend(ml.tolist())
            else:
                for gm in gamma_grid:
                    Kx_t, Kx_v, _ = rbf_kernel_train_eval(Ztx, Zvx, gamma=gm)
                    Kf_t, Kf_v, kfi = rbf_kernel_train_eval(Ztf, Zvf, gamma=gm)
                    rt = np.ones(int(tr_m.sum()), dtype=bool)
                    rv = np.ones(int(va_m.sum()), dtype=bool)
                    for al in al_use:
                        if al > 0.0 and kfi["degenerate"]:
                            Kt, Kv = Kx_t, Kx_v
                        else:
                            Kt = add_kernel(Kx_t, Kf_t, float(al), rt, rt)
                            Kv = add_kernel(Kx_v, Kf_v, float(al), rv, rt)
                        preds = _pair_kernel_predict(Kt, Kv, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                        for li, lm in enumerate(lambda_grid):
                            _, ml, _, _ = group_loss(y_fit[va_m], preds[:, li], g_fit[va_m], ij_v)
                            scores_acc_g[(float(gm), float(al), float(lm))].extend(ml.tolist())
        cfg_means_g = {k: float(np.mean(v)) for k, v in scores_acc_g.items() if v}
        best_cfg = _select_best_cfg(cfg_means_g, lambda c: (c[1], -c[2], abs(c[0] - 1.0)))

    # Final outer fit on full R (never touches held H labels)
    if arm_kind == "residual":
        assert f_block_fit is not None and f_block_held is not None
        zero_c = bool(best_cfg[0] == 1)
        lm_b = float(best_cfg[1])
        ok_outer = "p_outer"
        if stage1_cache is not None and ok_outer in stage1_cache:
            b_R, b_H = stage1_cache[ok_outer]
        else:
            b_R, _ = _stage1_crossfit_p(
                x_blocks_fit, x_bin, y_fit, g_fit, n_subfolds=n_inner, seed=inner_seed,
                fit_tracker=fit_tracker, tracker_tag="p_outer_sub",
            )
            ztx_l, zhx_l, _ = fit_transform_blocks_list(x_blocks_fit, x_blocks_held, x_bin)
            Kx_f, Kx_h, _ = rbf_kernel_train_eval(np.concatenate(ztx_l, axis=1), np.concatenate(zhx_l, axis=1), gamma=STAGE1_GAMMA)
            b_H = _pair_kernel_predict(Kx_f, Kx_h, y_fit, g_fit, [STAGE1_P_LAM])[:, 0]
            if stage1_cache is not None:
                stage1_cache[ok_outer] = (b_R, b_H)
        if zero_c:
            return b_H.copy(), {
                "arm_kind": arm_kind, "gamma": STAGE1_GAMMA, "alpha": 0.0, "lam": lm_b, "zero_corr": True,
                "n_active_cols": 0, "med_d2_x": float("nan"), "med_d2_f": float("nan"), "eff_rank": 0.0,
                "used_fallback": used_fallback, "n_inner_rep_groups": n_inner_rep,
                "stage1_mean_abs_bR": float(np.mean(np.abs(b_R))),
                "stage2_mean_abs_delta": 0.0,
            }
        ztf_l, zhf_l, finfo = fit_transform_blocks_list([f_block_fit], [f_block_held], [()])
        Kf_f, Kf_h, kfi = rbf_kernel_train_eval(ztf_l[0], zhf_l[0], gamma=1.0)
        if kfi["degenerate"]:
            delta_H = np.zeros(n_held, dtype=np.float64)
        else:
            delta_H = _pair_kernel_predict(Kf_f, Kf_h, y_fit - b_R, g_fit, [lm_b])[:, 0]
        return b_H + delta_H, {
            "arm_kind": arm_kind, "gamma": 1.0, "alpha": -1.0, "lam": lm_b, "zero_corr": False,
            "n_active_cols": int(finfo["n_active_cols"]), "med_d2_x": float("nan"), "med_d2_f": kfi["med_d2"],
            "eff_rank": _kernel_eff_rank(Kf_f), "used_fallback": used_fallback, "n_inner_rep_groups": n_inner_rep,
            "stage1_mean_abs_bR": float(np.mean(np.abs(b_R))),
            "stage2_mean_abs_delta": float(np.mean(np.abs(delta_H))),
        }

    gm_b, al_b, lm_b = float(best_cfg[0]), float(best_cfg[1]), float(best_cfg[2])
    ztx_l, zhx_l, xinfo = fit_transform_blocks_list(x_blocks_fit, x_blocks_held, x_bin)
    Zfx = np.concatenate(ztx_l, axis=1)
    Zhx = np.concatenate(zhx_l, axis=1)
    if f_block_fit is not None and f_block_held is not None:
        ztf_l, zhf_l, finfo = fit_transform_blocks_list([f_block_fit], [f_block_held], [()])
        Zff, Zhf = ztf_l[0], zhf_l[0]
        d2_sh = block_d2_shares(ztx_l + ztf_l)
        n_act = int(xinfo["n_active_cols"] + finfo["n_active_cols"])
    else:
        Zff = np.zeros((n_fit, 0), dtype=np.float64)
        Zhf = np.zeros((n_held, 0), dtype=np.float64)
        d2_sh = block_d2_shares(ztx_l)
        n_act = int(xinfo["n_active_cols"])

    med_f = float("nan")
    if arm_kind in ("single", "concat"):
        Zf = Zfx if arm_kind == "single" else np.concatenate([Zfx, Zff], axis=1)
        Zh = Zhx if arm_kind == "single" else np.concatenate([Zhx, Zhf], axis=1)
        Kf, Kh, ki = rbf_kernel_train_eval(Zf, Zh, gamma=gm_b)
        med_x = ki["med_d2"]
    else:
        Kx_f, Kx_h, kxi = rbf_kernel_train_eval(Zfx, Zhx, gamma=gm_b)
        Kf_f, Kf_h, kfi = rbf_kernel_train_eval(Zff, Zhf, gamma=gm_b)
        med_x, med_f = kxi["med_d2"], kfi["med_d2"]
        if al_b > 0.0 and kfi["degenerate"]:
            Kf, Kh = Kx_f, Kx_h
        else:
            Kf = add_kernel(Kx_f, Kf_f, al_b, all_ones_fit, all_ones_fit)
            Kh = add_kernel(Kx_h, Kf_h, al_b, np.ones(n_held, dtype=bool), all_ones_fit)

    pred_h = _pair_kernel_predict(Kf, Kh, y_fit, g_fit, [lm_b])[:, 0]
    assert np.all(np.isfinite(pred_h))
    return pred_h, {
        "arm_kind": arm_kind, "gamma": gm_b, "alpha": al_b, "lam": lm_b,
        "zero_corr": bool(arm_kind == "addcv" and al_b == 0.0),
        "n_active_cols": n_act, "med_d2_x": med_x, "med_d2_f": med_f,
        "eff_rank": _kernel_eff_rank(Kf), "used_fallback": used_fallback,
        "n_inner_rep_groups": n_inner_rep,
        "d2_shares": d2_sh,
        "hit_lam_lo": bool(lm_b == min(lambda_grid)),
        "hit_lam_hi": bool(lm_b == max(lambda_grid)),
        "hit_alpha_lo": bool(arm_kind == "addcv" and al_b == min(alphas)),
        "hit_alpha_hi": bool(arm_kind == "addcv" and al_b == max(alphas)),
        "hit_gam_lo": bool(len(gamma_grid) > 1 and gm_b == min(gamma_grid)),
        "hit_gam_hi": bool(len(gamma_grid) > 1 and gm_b == max(gamma_grid)),
    }


def nystrom_features(
    K_tr: np.ndarray,
    K_ev: np.ndarray,
    sort_keys: np.ndarray,
    *,
    n_landmarks: int = NYSTROM_LANDMARKS,
    seed: int = NYSTROM_SEED,
    rel_eig_thresh: float = 1e-8,
    exact: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Combine kernel FIRST, then compute deterministic Nystrom (or exact) square-root feature map."""
    n_tr = int(K_tr.shape[0])
    assert K_tr.shape == (n_tr, n_tr) and K_ev.shape[1] == n_tr
    if exact or n_tr <= n_landmarks:
        lm = np.arange(n_tr, dtype=np.int64)
        used_exact = True
    else:
        order = np.argsort(sort_keys, kind="mergesort")
        rng = np.random.default_rng(seed)
        pick = rng.choice(n_tr, size=n_landmarks, replace=False)
        pick.sort()
        lm = order[pick]
        used_exact = False

    K_mm = 0.5 * (K_tr[np.ix_(lm, lm)] + K_tr[np.ix_(lm, lm)].T)
    eigs, V = np.linalg.eigh(K_mm)
    max_eig = float(eigs.max()) if eigs.size else 0.0
    if max_eig <= 1e-15:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((K_ev.shape[0], 0), dtype=np.float64),
            {"n_landmarks": int(lm.size), "used_exact": used_exact, "n_eff_dims": 0, "approx_rel_frob_err": 0.0},
        )
    keep = eigs > rel_eig_thresh * max_eig
    ek = eigs[keep]
    Vk = V[:, keep]
    proj = Vk / np.sqrt(ek)[None, :]
    Phi_tr = K_tr[:, lm] @ proj
    Phi_ev = K_ev[:, lm] @ proj

    if used_exact and n_tr <= 512:
        rel_err = float(np.linalg.norm(Phi_tr @ Phi_tr.T - K_tr) / max(np.linalg.norm(K_tr), 1e-12))
    elif n_tr > 0:
        sub_n = min(64, n_tr)
        sub_idx = np.linspace(0, n_tr - 1, sub_n, dtype=np.int64)
        K_sub = K_tr[np.ix_(sub_idx, sub_idx)]
        P_sub = Phi_tr[sub_idx]
        rel_err = float(np.linalg.norm(P_sub @ P_sub.T - K_sub) / max(np.linalg.norm(K_sub), 1e-12))
    else:
        rel_err = 0.0
    return Phi_tr, Phi_ev, {
        "n_landmarks": int(lm.size),
        "used_exact": used_exact,
        "n_eff_dims": int(ek.size),
        "approx_rel_frob_err": rel_err,
    }


def solve_t_knots_wrapped(
    Phi_tr: np.ndarray,
    Phi_ev: np.ndarray,
    G_tr: np.ndarray,
    rhs_tr: np.ndarray,
    w_tr: np.ndarray,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Solve 36-knot weighted ridge with lam/36 and unpenalized intercept via FP64 PCG."""
    if Phi_tr.shape[1] == 0:
        # Intercept-only closed form
        Z0 = np.zeros((Phi_tr.shape[0], 0), dtype=np.float64)
        _, b, info = solve_ridge_knots_pcg(Z0, G_tr, rhs_tr, w_tr, lam=lam, tol=1e-9, max_iter=1000)
        return np.broadcast_to(b[None, :], (Phi_ev.shape[0], 36)).copy(), np.broadcast_to(b[None, :], (Phi_tr.shape[0], 36)).copy(), {**info, "solver": "pcg_intercept"}
    W, b, info = solve_ridge_knots_pcg(Phi_tr, G_tr, rhs_tr, w_tr, lam=lam, tol=1e-6, max_iter=3000)
    retries = 0
    solver = "pcg"
    if not info["converged"]:
        retries = 1
        W, b, info = solve_ridge_knots_pcg(Phi_tr, G_tr, rhs_tr, w_tr, lam=lam, tol=1e-6, max_iter=8000)
    if (not info["converged"]) and Phi_tr.shape[1] <= 96:
        W, b = solve_ridge_knots_dense_ref(Phi_tr, G_tr, rhs_tr, w_tr, lam=lam)
        info = {**info, "converged": True, "rel_res": 0.0}
        solver = "dense_fallback"
    pred_ev = Phi_ev @ W + b[None, :]
    pred_tr = Phi_tr @ W + b[None, :]
    return pred_ev, pred_tr, {**info, "retries": retries, "solver": solver}


def _eval_t_quad_mse_x1e6(
    pred_knots: np.ndarray,
    G: np.ndarray,
    rhs: np.ndarray,
    c_sq: np.ndarray,
    cells: np.ndarray,
) -> float:
    """Exact cell-equal (then valid-prefix-equal) Change MSE x 1e6 via local Gram quadratic."""
    row_mse = np.einsum("mi,mij,mj->m", pred_knots, G, pred_knots) - 2.0 * np.sum(pred_knots * rhs, axis=1) + c_sq
    row_mse = np.maximum(row_mse, 0.0) * 1e6
    uniq_c, inv, cnt = np.unique(cells, return_inverse=True, return_counts=True)
    cell_mse = np.bincount(inv, weights=row_mse) / cnt
    return float(np.mean(cell_mse))


def _t_row_weights(cells: np.ndarray) -> np.ndarray:
    """Cell-equal, then valid-prefix-equal weights summing to 1.0 over rows."""
    _, inv, cnt = np.unique(cells, return_inverse=True, return_counts=True)
    w = 1.0 / (float(len(cnt)) * cnt[inv].astype(np.float64))
    assert abs(float(w.sum()) - 1.0) < 1e-12
    return w


def _stage1_crossfit_t(
    x_blocks: Sequence[np.ndarray],
    x_bin: Sequence[Sequence[int]],
    pref: np.ndarray,
    cell_idx: np.ndarray,
    groups: np.ndarray,
    G: np.ndarray,
    rhs: np.ndarray,
    n_subfolds: int,
    seed: int,
    *,
    exact_kernel: bool = False,
    n_landmarks: int = NYSTROM_LANDMARKS,
    fit_tracker: Optional[List[Dict[str, Any]]] = None,
    tracker_tag: str = "",
) -> np.ndarray:
    subf = make_balanced_inner_folds(groups, n_inner=n_subfolds, seed=seed)
    preds = np.zeros((len(groups), 36), dtype=np.float64)
    row_sort = cell_idx * 10 + pref
    for sf in range(n_subfolds):
        tr_m = subf != sf
        va_m = subf == sf
        if not va_m.any():
            continue
        if fit_tracker is not None:
            fit_tracker.append({
                "tag": tracker_tag, "subfold": sf,
                "train_groups": sorted(set(int(x) for x in groups[tr_m])),
                "val_groups": sorted(set(int(x) for x in groups[va_m])),
            })
        ztx_l, zvx_l, _ = fit_transform_blocks_per_prefix(
            [b[tr_m] for b in x_blocks], [b[va_m] for b in x_blocks], x_bin,
            pref[tr_m], pref[va_m], append_s_onehot_to_block0=True,
        )
        Kx_t, Kx_v, _ = rbf_kernel_train_eval(np.concatenate(ztx_l, axis=1), np.concatenate(zvx_l, axis=1), gamma=STAGE1_GAMMA)
        Pt, Pv, _ = nystrom_features(Kx_t, Kx_v, row_sort[tr_m], n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
        wt = _t_row_weights(cell_idx[tr_m])
        p_va, _, _ = solve_t_knots_wrapped(Pt, Pv, G[tr_m], rhs[tr_m], wt, lam=STAGE1_T_LAM)
        preds[va_m] = p_va
    return preds


def fit_predict_t_arm(
    x_blocks_fit: Sequence[np.ndarray],
    x_blocks_held: Sequence[np.ndarray],
    x_bin: Sequence[Sequence[int]],
    f_block_fit: Optional[np.ndarray],
    f_block_held: Optional[np.ndarray],
    pref_fit: np.ndarray,
    pref_held: np.ndarray,
    cell_fit: np.ndarray,
    g_fit: np.ndarray,
    G_fit: np.ndarray,
    rhs_fit: np.ndarray,
    c_sq_fit: np.ndarray,
    *,
    arm_kind: str = "single",          # single | concat | add1 | addcv | residual
    lambda_grid: Sequence[float] = T_LAM_GRID,
    alphas: Sequence[float] = ADDCV_ALPHAS,
    n_landmarks: int = NYSTROM_LANDMARKS,
    exact_kernel: bool = False,
    n_inner: int = 4,
    inner_seed: int = INNER_SEED,
    stage1_cache: Optional[Dict[str, Any]] = None,
    fixed_single_lam: Optional[float] = None,
    fit_tracker: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Multi-prefix T trajectory solver using combined kernel -> Nystrom(128) -> FP64 PCG."""
    assert arm_kind in ("single", "concat", "add1", "addcv", "residual")
    n_fit = int(len(g_fit))
    n_held = int(x_blocks_held[0].shape[0])
    row_sort_fit = cell_fit * 10 + pref_fit
    inner_f = make_balanced_inner_folds(g_fit, n_inner=n_inner, seed=inner_seed)
    all_ones_fit = np.ones(n_fit, dtype=bool)
    all_ones_held = np.ones(n_held, dtype=bool)

    if arm_kind == "single" and fixed_single_lam is not None:
        lm_f = float(fixed_single_lam)
        zt_l, zh_l, xinfo = fit_transform_blocks_per_prefix(x_blocks_fit, x_blocks_held, x_bin, pref_fit, pref_held, append_s_onehot_to_block0=True)
        Kt, Kh, ki = rbf_kernel_train_eval(np.concatenate(zt_l, axis=1), np.concatenate(zh_l, axis=1), gamma=1.0)
        Pt, Ph, ninfo = nystrom_features(Kt, Kh, row_sort_fit, n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
        wt = _t_row_weights(cell_fit)
        pred_h, _, sinfo = solve_t_knots_wrapped(Pt, Ph, G_fit, rhs_fit, wt, lam=lm_f)
        return pred_h, {
            "arm_kind": arm_kind, "alpha": 0.0, "lam": lm_f, "zero_corr": False,
            "n_active_cols": int(xinfo["n_active_cols"]), "med_d2_x": ki["med_d2"], "med_d2_f": float("nan"),
            **ninfo, **sinfo,
        }

    # Note: for T inner CV, accumulate per-cell SSE mean across inner validation cells (each cell belongs to exactly 1 inner fold)
    def _prep_t(tr_m: np.ndarray, va_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ztx_l, zvx_l, _ = fit_transform_blocks_per_prefix(
            [b[tr_m] for b in x_blocks_fit], [b[va_m] for b in x_blocks_fit], x_bin,
            pref_fit[tr_m], pref_fit[va_m], append_s_onehot_to_block0=True,
        )
        Ztx = np.concatenate(ztx_l, axis=1)
        Zvx = np.concatenate(zvx_l, axis=1)
        if f_block_fit is None:
            return Ztx, Zvx, np.zeros((int(tr_m.sum()), 0)), np.zeros((int(va_m.sum()), 0))
        ztf_l, zvf_l, _ = fit_transform_blocks_per_prefix(
            [f_block_fit[tr_m]], [f_block_fit[va_m]], [()],
            pref_fit[tr_m], pref_fit[va_m], append_s_onehot_to_block0=False,
        )
        return Ztx, Zvx, ztf_l[0], zvf_l[0]

    def _accumulate_cell_mses(acc: List[float], pred_v: np.ndarray, va_m: np.ndarray) -> None:
        G_v, r_v, c_v, cs_v = G_fit[va_m], rhs_fit[va_m], c_sq_fit[va_m], cell_fit[va_m]
        rm = np.maximum(np.einsum("mi,mij,mj->m", pred_v, G_v, pred_v) - 2.0 * np.sum(pred_v * r_v, axis=1) + c_v, 0.0) * 1e6
        _, inv, cnt = np.unique(cs_v, return_inverse=True, return_counts=True)
        acc.extend((np.bincount(inv, weights=rm) / cnt).tolist())

    if arm_kind == "residual":
        assert f_block_fit is not None and f_block_held is not None
        scores_r: Dict[Tuple[int, float], List[float]] = {(1, float(STAGE1_T_LAM)): []}
        for lm in lambda_grid:
            scores_r[(0, float(lm))] = []
        for inf in range(n_inner):
            tr_m = inner_f != inf
            va_m = inner_f == inf
            if not va_m.any() or not tr_m.any():
                continue
            ck = f"t_inner_{inf}_{exact_kernel}_{n_landmarks}"
            if stage1_cache is not None and ck in stage1_cache:
                b_tr, b_va = stage1_cache[ck]
            else:
                b_tr = _stage1_crossfit_t(
                    [bx[tr_m] for bx in x_blocks_fit], x_bin, pref_fit[tr_m], cell_fit[tr_m], g_fit[tr_m],
                    G_fit[tr_m], rhs_fit[tr_m], n_subfolds=3, seed=SUBFOLD_SEED,
                    exact_kernel=exact_kernel, n_landmarks=n_landmarks,
                    fit_tracker=fit_tracker, tracker_tag=f"t_in{inf}_sub",
                )
                ztx_l, zvx_l, _ = fit_transform_blocks_per_prefix(
                    [bx[tr_m] for bx in x_blocks_fit], [bx[va_m] for bx in x_blocks_fit], x_bin,
                    pref_fit[tr_m], pref_fit[va_m], append_s_onehot_to_block0=True,
                )
                Kx_t, Kx_v, _ = rbf_kernel_train_eval(np.concatenate(ztx_l, axis=1), np.concatenate(zvx_l, axis=1), gamma=STAGE1_GAMMA)
                Pt, Pv, _ = nystrom_features(Kx_t, Kx_v, row_sort_fit[tr_m], n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
                wt = _t_row_weights(cell_fit[tr_m])
                b_va, _, _ = solve_t_knots_wrapped(Pt, Pv, G_fit[tr_m], rhs_fit[tr_m], wt, lam=STAGE1_T_LAM)
                if stage1_cache is not None:
                    stage1_cache[ck] = (b_tr, b_va)
            if fit_tracker is not None:
                fit_tracker.append({
                    "tag": f"t_in{inf}_s2",
                    "train_groups": sorted(set(int(x) for x in g_fit[tr_m])),
                    "val_groups": sorted(set(int(x) for x in g_fit[va_m])),
                })
            _accumulate_cell_mses(scores_r[(1, float(STAGE1_T_LAM))], b_va, va_m)
            G_res, r_res, _ = residual_gram(G_fit[tr_m], rhs_fit[tr_m], c_sq_fit[tr_m], b_tr)
            ztf_l, zvf_l, _ = fit_transform_blocks_per_prefix(
                [f_block_fit[tr_m]], [f_block_fit[va_m]], [()],
                pref_fit[tr_m], pref_fit[va_m], append_s_onehot_to_block0=False,
            )
            Kf_t, Kf_v, kfi = rbf_kernel_train_eval(ztf_l[0], zvf_l[0], gamma=1.0)
            if kfi["degenerate"]:
                for lm in lambda_grid:
                    _accumulate_cell_mses(scores_r[(0, float(lm))], b_va, va_m)
            else:
                Pft, Pfv, _ = nystrom_features(Kf_t, Kf_v, row_sort_fit[tr_m], n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
                wt = _t_row_weights(cell_fit[tr_m])
                for lm in lambda_grid:
                    d_va, _, _ = solve_t_knots_wrapped(Pft, Pfv, G_res, r_res, wt, lam=float(lm))
                    _accumulate_cell_mses(scores_r[(0, float(lm))], b_va + d_va, va_m)
        cfg_means_r = {k: float(np.mean(v)) for k, v in scores_r.items() if v}
        best_r = _select_best_cfg(cfg_means_r, lambda c: (0 if c[0] == 1 else 1, -c[1]))
        zero_c = bool(best_r[0] == 1)
        lm_b = float(best_r[1])

        ok_outer = f"t_outer_{exact_kernel}_{n_landmarks}"
        if stage1_cache is not None and ok_outer in stage1_cache:
            b_R, b_H = stage1_cache[ok_outer]
        else:
            b_R = _stage1_crossfit_t(
                x_blocks_fit, x_bin, pref_fit, cell_fit, g_fit, G_fit, rhs_fit,
                n_subfolds=n_inner, seed=inner_seed, exact_kernel=exact_kernel, n_landmarks=n_landmarks,
                fit_tracker=fit_tracker, tracker_tag="t_outer_sub",
            )
            ztx_l, zhx_l, _ = fit_transform_blocks_per_prefix(x_blocks_fit, x_blocks_held, x_bin, pref_fit, pref_held, append_s_onehot_to_block0=True)
            Kx_f, Kx_h, _ = rbf_kernel_train_eval(np.concatenate(ztx_l, axis=1), np.concatenate(zhx_l, axis=1), gamma=STAGE1_GAMMA)
            Pt, Ph, _ = nystrom_features(Kx_f, Kx_h, row_sort_fit, n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
            wt = _t_row_weights(cell_fit)
            b_H, _, _ = solve_t_knots_wrapped(Pt, Ph, G_fit, rhs_fit, wt, lam=STAGE1_T_LAM)
            if stage1_cache is not None:
                stage1_cache[ok_outer] = (b_R, b_H)
        if zero_c:
            return b_H.copy(), {
                "arm_kind": arm_kind, "alpha": 0.0, "lam": lm_b, "zero_corr": True,
                "n_active_cols": 0, "med_d2_x": float("nan"), "med_d2_f": float("nan"),
                "n_landmarks": min(n_landmarks, n_fit), "used_exact": bool(exact_kernel or n_fit <= n_landmarks),
                "n_eff_dims": 0, "approx_rel_frob_err": 0.0, "iters": 0, "rel_res": 0.0, "converged": True, "retries": 0, "solver": "zero_corr",
                "stage1_mean_abs_bR": float(np.mean(np.abs(b_R))), "stage2_mean_abs_delta": 0.0,
            }
        G_res, r_res, _ = residual_gram(G_fit, rhs_fit, c_sq_fit, b_R)
        ztf_l, zhf_l, finfo = fit_transform_blocks_per_prefix([f_block_fit], [f_block_held], [()], pref_fit, pref_held, append_s_onehot_to_block0=False)
        Kf_f, Kf_h, kfi = rbf_kernel_train_eval(ztf_l[0], zhf_l[0], gamma=1.0)
        if kfi["degenerate"]:
            return b_H.copy(), {
                "arm_kind": arm_kind, "alpha": -1.0, "lam": lm_b, "zero_corr": True,
                "n_active_cols": int(finfo["n_active_cols"]), "med_d2_x": float("nan"), "med_d2_f": 0.0,
                "n_landmarks": 0, "used_exact": False, "n_eff_dims": 0, "approx_rel_frob_err": 0.0, "iters": 0, "rel_res": 0.0, "converged": True, "retries": 0, "solver": "degenerate_zero",
                "stage1_mean_abs_bR": float(np.mean(np.abs(b_R))), "stage2_mean_abs_delta": 0.0,
            }
        Pff, Pfh, ninfo = nystrom_features(Kf_f, Kf_h, row_sort_fit, n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
        wt = _t_row_weights(cell_fit)
        d_H, _, sinfo = solve_t_knots_wrapped(Pff, Pfh, G_res, r_res, wt, lam=lm_b)
        return b_H + d_H, {
            "arm_kind": arm_kind, "alpha": -1.0, "lam": lm_b, "zero_corr": False,
            "n_active_cols": int(finfo["n_active_cols"]), "med_d2_x": float("nan"), "med_d2_f": kfi["med_d2"],
            **ninfo, **sinfo,
            "stage1_mean_abs_bR": float(np.mean(np.abs(b_R))), "stage2_mean_abs_delta": float(np.mean(np.abs(d_H))),
        }

    # Standard single / concat / add1 / addcv
    al_use: Sequence[float] = (0.0,) if arm_kind in ("single", "concat") else ((1.0,) if arm_kind == "add1" else alphas)
    scores_t: Dict[Tuple[float, float], List[float]] = {(float(al), float(lm)): [] for al in al_use for lm in lambda_grid}
    for inf in range(n_inner):
        tr_m = inner_f != inf
        va_m = inner_f == inf
        if not va_m.any() or not tr_m.any():
            continue
        if fit_tracker is not None:
            fit_tracker.append({
                "tag": f"t_in{inf}",
                "train_groups": sorted(set(int(x) for x in g_fit[tr_m])),
                "val_groups": sorted(set(int(x) for x in g_fit[va_m])),
            })
        Ztx, Zvx, Ztf, Zvf = _prep_t(tr_m, va_m)
        wt = _t_row_weights(cell_fit[tr_m])
        if arm_kind in ("single", "concat"):
            Zt = Ztx if arm_kind == "single" else np.concatenate([Ztx, Ztf], axis=1)
            Zv = Zvx if arm_kind == "single" else np.concatenate([Zvx, Zvf], axis=1)
            Kt, Kv, _ = rbf_kernel_train_eval(Zt, Zv, gamma=1.0)
            Pt, Pv, _ = nystrom_features(Kt, Kv, row_sort_fit[tr_m], n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
            for lm in lambda_grid:
                p_va, _, _ = solve_t_knots_wrapped(Pt, Pv, G_fit[tr_m], rhs_fit[tr_m], wt, lam=float(lm))
                _accumulate_cell_mses(scores_t[(0.0, float(lm))], p_va, va_m)
        else:
            Kx_t, Kx_v, _ = rbf_kernel_train_eval(Ztx, Zvx, gamma=1.0)
            Kf_t, Kf_v, kfi = rbf_kernel_train_eval(Ztf, Zvf, gamma=1.0)
            rt = np.ones(int(tr_m.sum()), dtype=bool)
            rv = np.ones(int(va_m.sum()), dtype=bool)
            for al in al_use:
                if al > 0.0 and kfi["degenerate"]:
                    Kt, Kv = Kx_t, Kx_v
                else:
                    Kt = add_kernel(Kx_t, Kf_t, float(al), rt, rt)
                    Kv = add_kernel(Kx_v, Kf_v, float(al), rv, rt)
                Pt, Pv, _ = nystrom_features(Kt, Kv, row_sort_fit[tr_m], n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
                for lm in lambda_grid:
                    p_va, _, _ = solve_t_knots_wrapped(Pt, Pv, G_fit[tr_m], rhs_fit[tr_m], wt, lam=float(lm))
                    _accumulate_cell_mses(scores_t[(float(al), float(lm))], p_va, va_m)

    cfg_means_t = {k: float(np.mean(v)) for k, v in scores_t.items() if v}
    al_b, lm_b = _select_best_cfg(cfg_means_t, lambda c: (c[0], -c[1]))

    # Final outer fit
    ztx_l, zhx_l, xinfo = fit_transform_blocks_per_prefix(x_blocks_fit, x_blocks_held, x_bin, pref_fit, pref_held, append_s_onehot_to_block0=True)
    Zfx = np.concatenate(ztx_l, axis=1)
    Zhx = np.concatenate(zhx_l, axis=1)
    if f_block_fit is not None and f_block_held is not None:
        ztf_l, zhf_l, finfo = fit_transform_blocks_per_prefix([f_block_fit], [f_block_held], [()], pref_fit, pref_held, append_s_onehot_to_block0=False)
        Zff, Zhf = ztf_l[0], zhf_l[0]
        n_act = int(xinfo["n_active_cols"] + finfo["n_active_cols"])
    else:
        Zff = np.zeros((n_fit, 0), dtype=np.float64)
        Zhf = np.zeros((n_held, 0), dtype=np.float64)
        n_act = int(xinfo["n_active_cols"])

    med_f = float("nan")
    if arm_kind in ("single", "concat"):
        Zf = Zfx if arm_kind == "single" else np.concatenate([Zfx, Zff], axis=1)
        Zh = Zhx if arm_kind == "single" else np.concatenate([Zhx, Zhf], axis=1)
        Kf, Kh, ki = rbf_kernel_train_eval(Zf, Zh, gamma=1.0)
        med_x = ki["med_d2"]
    else:
        Kx_f, Kx_h, kxi = rbf_kernel_train_eval(Zfx, Zhx, gamma=1.0)
        Kf_f, Kf_h, kfi = rbf_kernel_train_eval(Zff, Zhf, gamma=1.0)
        med_x, med_f = kxi["med_d2"], kfi["med_d2"]
        if al_b > 0.0 and kfi["degenerate"]:
            Kf, Kh = Kx_f, Kx_h
        else:
            Kf = add_kernel(Kx_f, Kf_f, al_b, all_ones_fit, all_ones_fit)
            Kh = add_kernel(Kx_h, Kf_h, al_b, all_ones_held, all_ones_fit)

    Pf, Ph, ninfo = nystrom_features(Kf, Kh, row_sort_fit, n_landmarks=n_landmarks, seed=NYSTROM_SEED, exact=exact_kernel)
    wt = _t_row_weights(cell_fit)
    pred_h, _, sinfo = solve_t_knots_wrapped(Pf, Ph, G_fit, rhs_fit, wt, lam=lm_b)
    assert np.all(np.isfinite(pred_h))
    return pred_h, {
        "arm_kind": arm_kind, "alpha": float(al_b), "lam": float(lm_b),
        "zero_corr": bool(arm_kind == "addcv" and al_b == 0.0),
        "n_active_cols": n_act, "med_d2_x": med_x, "med_d2_f": med_f,
        "hit_lam_lo": bool(lm_b == min(lambda_grid)),
        "hit_lam_hi": bool(lm_b == max(lambda_grid)),
        "hit_alpha_lo": bool(arm_kind == "addcv" and al_b == min(alphas)),
        "hit_alpha_hi": bool(arm_kind == "addcv" and al_b == max(alphas)),
        **ninfo, **sinfo,
    }
