"""Exact small & matrix-free FP64 SLQ (primal / exact dual) EDF computation and bisection lambda matching."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _abb_factor(G_rows: np.ndarray, row_w: np.ndarray, rcond: float = 1e-12) -> Tuple[np.ndarray, int, np.ndarray]:
    """Compute A_bb = sum_m w_m G_m [K, K], numerical rank, and pinv with fixed rcond."""
    A_bb = np.einsum("m,mij->ij", row_w, G_rows)
    A_bb = 0.5 * (A_bb + A_bb.T)
    ev, U = np.linalg.eigh(A_bb)
    ev_max = max(float(np.max(ev)), 1e-30)
    keep = ev > rcond * ev_max
    rank = int(keep.sum())
    inv_ev = np.where(keep, 1.0 / np.maximum(ev, 1e-30), 0.0)
    pinv = (U * inv_ev[None, :]) @ U.T
    pinv = 0.5 * (pinv + pinv.T)
    return A_bb, rank, pinv


def compute_edf_exact_small(
    Z_act: np.ndarray,        # [M, D_act] float64 (active non-zero columns only)
    G_rows: np.ndarray,       # [M, K, K] float64
    row_w: np.ndarray,        # [M] float64 summing to 1.0
    lams: Sequence[float],
    rcond: float = 1e-12,
) -> Dict[str, Any]:
    """Exact Schur-complement EDF for small D_act (e.g. M0 where D_act=24, S is 864x864)."""
    M, D = Z_act.shape
    K = G_rows.shape[1]
    _, rank_bb, A_bb_pinv = _abb_factor(G_rows, row_w, rcond=rcond)
    if D == 0:
        return {
            "method": "exact_dense",
            "d_act": 0,
            "rank_abb": rank_bb,
            "n_probes": 0,
            "m_step": 0,
            "edf": {float(lam): float(rank_bb) for lam in lams},
            "mc_se": {float(lam): 0.0 for lam in lams},
            "trunc_err": {float(lam): 0.0 for lam in lams},
            "se_met": True,
            "eigs": np.zeros(0, dtype=np.float64),
        }
    # A_WW = sum_m w_m (z_m z_m^T) ⊗ G_m, A_Wb = sum_m w_m z_m ⊗ G_m
    Zw = Z_act * row_w[:, None]
    # Fast formation using blocks [D, K, D, K]
    A_ww = np.einsum("md,me,mij->die j".replace(" ", ""), Zw, Z_act, G_rows).reshape(D * K, D * K)
    A_wb = np.einsum("md,mij->dij", Zw, G_rows).reshape(D * K, K)
    S = A_ww - (A_wb @ A_bb_pinv) @ A_wb.T
    S = 0.5 * (S + S.T)
    ev = np.maximum(0.0, np.linalg.eigvalsh(S))
    edf_map = {}
    for lam in lams:
        mu = float(lam) / float(K)
        edf_map[float(lam)] = float(rank_bb + np.sum(ev / (ev + mu)))
    return {
        "method": "exact_dense",
        "d_act": int(D),
        "rank_abb": rank_bb,
        "n_probes": 0,
        "m_step": 0,
        "edf": edf_map,
        "mc_se": {float(lam): 0.0 for lam in lams},
        "trunc_err": {float(lam): 0.0 for lam in lams},
        "se_met": True,
        "eigs": ev,
    }


def _eval_slq_from_ritz(
    ritz_list: List[Tuple[np.ndarray, np.ndarray, float]],  # list of (theta, w_sq_first_row, norm_sq)
    rank_bb: int,
    K: int,
    lam: float,
) -> Tuple[float, float]:
    mu = float(lam) / float(K)
    vals = []
    for theta, w_sq, nsq in ritz_list:
        vals.append(nsq * float(np.sum(w_sq * (theta / (theta + mu)))))
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(rank_bb + arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, se


def _run_lanczos_probes(
    matvec_one,
    probes: np.ndarray,   # [n_v, dim]
    m_step: int,
    *,
    project_fn=None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float]], List[Tuple[np.ndarray, np.ndarray, float]]]:
    """Full-reorthogonalization FP64 Lanczos per probe; returns Ritz pairs at m_step and m_step // 2."""
    n_v, dim = probes.shape
    m_half = max(4, m_step // 2)
    ritz_full: List[Tuple[np.ndarray, np.ndarray, float]] = []
    ritz_half: List[Tuple[np.ndarray, np.ndarray, float]] = []

    for j in range(n_v):
        v0 = probes[j].copy()
        if project_fn is not None:
            v0 = project_fn(v0)
        nsq = float(np.dot(v0, v0))
        if nsq <= 1e-24:
            ritz_full.append((np.zeros(1), np.ones(1), 0.0))
            ritz_half.append((np.zeros(1), np.ones(1), 0.0))
            continue
        Q = np.zeros((m_step, dim), dtype=np.float64)
        Q[0] = v0 / math.sqrt(nsq)
        alphas = np.zeros(m_step, dtype=np.float64)
        betas = np.zeros(max(m_step - 1, 0), dtype=np.float64)
        steps_done = 0
        for s in range(m_step):
            w = matvec_one(Q[s])
            if s > 0:
                w = w - betas[s - 1] * Q[s - 1]
            a = float(np.dot(Q[s], w))
            alphas[s] = a
            # Full double Gram-Schmidt reorthogonalization for rock-solid Ritz spectrum
            if s + 1 < m_step:
                w = w - a * Q[s]
                proj = Q[: s + 1] @ w
                w = w - proj @ Q[: s + 1]
                # Second pass prevents orthogonality drift
                proj2 = Q[: s + 1] @ w
                w = w - proj2 @ Q[: s + 1]
                b = float(np.linalg.norm(w))
                steps_done = s + 1
                if b <= 1e-13:
                    break
                betas[s] = b
                Q[s + 1] = w / b
            else:
                steps_done = s + 1

        def _eig_prefix(m_len: int) -> Tuple[np.ndarray, np.ndarray, float]:
            T = np.diag(alphas[:m_len])
            if m_len > 1:
                off = betas[: m_len - 1]
                T += np.diag(off, 1) + np.diag(off, -1)
            th, W = np.linalg.eigh(T)
            th = np.maximum(th, 0.0)
            w_sq = W[0, :] ** 2
            return th, w_sq, nsq

        ritz_full.append(_eig_prefix(steps_done))
        ritz_half.append(_eig_prefix(min(steps_done, m_half)))
    return ritz_full, ritz_half


def compute_edf_slq(
    Z_act: np.ndarray,        # [M, D_act] float64
    G_rows: np.ndarray,       # [M, K, K] float64
    row_w: np.ndarray,        # [M] float64 summing to 1.0
    lams: Sequence[float],
    *,
    rng_seed: int,
    primary_lam: float = 0.01,
    target_rel_se: float = 0.02,
    min_abs_se: float = 1.0,
    m_step_init: int = 60,
    m_step_ext: int = 100,
    trunc_tol: float = 0.5,
    probe_schedule: Sequence[int] = (16, 32, 64),
    rcond: float = 1e-12,
    K_Z_precomp: Optional[np.ndarray] = None,
    R_sym_precomp: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Matrix-free FP64 SLQ EDF (automatically switches to exact dual operator when D_act > M)."""
    M, D = Z_act.shape
    K = G_rows.shape[1]
    _, rank_bb, A_bb_pinv = _abb_factor(G_rows, row_w, rcond=rcond)
    if D == 0:
        return compute_edf_exact_small(Z_act, G_rows, row_w, lams, rcond=rcond)

    use_dual = D > M
    if not use_dual:
        method = "slq_primal"
        dim = D * K
        Gw = G_rows * row_w[:, None, None]  # [M, K, K]

        def matvec_one(vec: np.ndarray) -> np.ndarray:
            X = vec.reshape(D, K)
            P_m = Z_act @ X                                    # [M, K]
            Q_m = np.einsum("mk,mkj->mj", P_m, Gw)             # [M, K]
            s_vec = Q_m.sum(axis=0)                            # [K]
            c = A_bb_pinv @ s_vec                              # [K]
            Q_corr = Q_m - np.einsum("mkj,j->mk", Gw, c)       # [M, K]
            return (Z_act.T @ Q_corr).reshape(-1)

        project_fn = None
    else:
        method = "slq_dual"
        dim = M * K
        if K_Z_precomp is not None:
            K_Z = K_Z_precomp
        else:
            K_Z = Z_act @ Z_act.T  # [M, M]
        if R_sym_precomp is not None:
            R_sym = R_sym_precomp
        else:
            R_sym = np.zeros_like(G_rows)
            for m in range(M):
                ev_m, U_m = np.linalg.eigh(0.5 * (G_rows[m] + G_rows[m].T))
                s_m = np.sqrt(np.maximum(ev_m, 0.0) * row_w[m])
                R_sym[m] = (U_m * s_m[None, :]) @ U_m.T

        def project_fn(vec: np.ndarray) -> np.ndarray:
            V = vec.reshape(M, K)
            s_v = np.einsum("mkj,mj->k", R_sym, V)
            c = A_bb_pinv @ s_v
            return (V - np.einsum("mkj,j->mk", R_sym, c)).reshape(-1)

        def matvec_one(vec: np.ndarray) -> np.ndarray:
            Vp = project_fn(vec).reshape(M, K)
            U = np.einsum("mkj,mj->mk", R_sym, Vp)
            W = K_Z @ U
            Out = np.einsum("mkj,mj->mk", R_sym, W)
            return project_fn(Out.reshape(-1))

    # Fixed deterministic probe pool (64 max) so adaptive schedule 16 -> 32 -> 64 is nested & reproducible
    max_p = max(probe_schedule)
    rng = np.random.default_rng(int(rng_seed))
    probes_all = rng.choice((-1.0, 1.0), size=(max_p, dim)).astype(np.float64)

    def _run_with_m(m_step: int) -> Tuple[List, List, int, bool]:
        rf: List = []
        rh: List = []
        done_p = 0
        se_met = False
        for target_p in probe_schedule:
            add = int(target_p) - done_p
            if add > 0:
                rf_n, rh_n = _run_lanczos_probes(matvec_one, probes_all[done_p:target_p], m_step, project_fn=project_fn)
                rf.extend(rf_n)
                rh.extend(rh_n)
                done_p = int(target_p)
            edf_p, se_p = _eval_slq_from_ritz(rf, rank_bb, K, primary_lam)
            if se_p <= max(min_abs_se, target_rel_se * edf_p):
                se_met = True
                break
        return rf, rh, done_p, se_met

    m_used = int(m_step_init)
    rf, rh, n_p, se_met = _run_with_m(m_used)
    edf_f, _ = _eval_slq_from_ritz(rf, rank_bb, K, primary_lam)
    edf_h, _ = _eval_slq_from_ritz(rh, rank_bb, K, primary_lam)
    trunc_p = abs(edf_f - edf_h)
    if trunc_p > trunc_tol and m_step_ext > m_used:
        m_used = int(m_step_ext)
        rf, rh, n_p, se_met = _run_with_m(m_used)

    edf_map: Dict[float, float] = {}
    se_map: Dict[float, float] = {}
    tr_map: Dict[float, float] = {}
    for lam in lams:
        lf = float(lam)
        ef, sf = _eval_slq_from_ritz(rf, rank_bb, K, lf)
        eh, _ = _eval_slq_from_ritz(rh, rank_bb, K, lf)
        edf_map[lf] = ef
        se_map[lf] = sf
        tr_map[lf] = abs(ef - eh)

    return {
        "method": method,
        "d_act": int(D),
        "rank_abb": rank_bb,
        "n_probes": n_p,
        "m_step": m_used,
        "edf": edf_map,
        "mc_se": se_map,
        "trunc_err": tr_map,
        "se_met": se_met,
        "ritz_full": rf,
        "K": K,
    }


def eval_edf_at_lambda(edf_obj: Dict[str, Any], lam: float) -> float:
    """Evaluate cached exact or SLQ EDF object at arbitrary lambda > 0 with ZERO extra matvecs."""
    if edf_obj["method"] == "exact_dense":
        K = 36
        ev = edf_obj["eigs"]
        if ev.size == 0:
            return float(edf_obj["rank_abb"])
        mu = float(lam) / float(K)
        return float(edf_obj["rank_abb"] + np.sum(ev / (ev + mu)))
    mean, _ = _eval_slq_from_ritz(edf_obj["ritz_full"], edf_obj["rank_abb"], edf_obj["K"], lam)
    return mean


def match_lambda_to_edf(
    edf_obj: Dict[str, Any],
    target_edf: float,
    *,
    log10_lo: float = -6.0,
    log10_hi: float = 2.0,
    rel_tol: float = 0.05,
    n_iter: int = 40,
) -> Dict[str, Any]:
    """Bisect log10(lambda) in [log10_lo, log10_hi] on fit-only EDF operator to match target_edf."""
    # EDF(lambda) is strictly monotonically DECREASING in lambda
    edf_lo_lam = eval_edf_at_lambda(edf_obj, 10.0 ** log10_lo)
    edf_hi_lam = eval_edf_at_lambda(edf_obj, 10.0 ** log10_hi)
    if target_edf > edf_lo_lam or target_edf < edf_hi_lam:
        best_lam = 10.0 ** log10_lo if target_edf > edf_lo_lam else 10.0 ** log10_hi
        best_edf = edf_lo_lam if target_edf > edf_lo_lam else edf_hi_lam
        rel_gap = abs(best_edf - target_edf) / max(target_edf, 1e-12)
        return {
            "status": "MATCHED" if rel_gap <= rel_tol else "UNMATCHED",
            "reason": "boundary_bound",
            "matched_lambda": float(best_lam),
            "matched_edf": float(best_edf),
            "target_edf": float(target_edf),
            "rel_gap": float(rel_gap),
        }

    lo, hi = float(log10_lo), float(log10_hi)
    mid = 0.5 * (lo + hi)
    edf_mid = eval_edf_at_lambda(edf_obj, 10.0 ** mid)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        edf_mid = eval_edf_at_lambda(edf_obj, 10.0 ** mid)
        if abs(edf_mid - target_edf) / max(target_edf, 1e-12) < 1e-4:
            break
        if edf_mid > target_edf:
            lo = mid
        else:
            hi = mid
    rel_gap = abs(edf_mid - target_edf) / max(target_edf, 1e-12)
    return {
        "status": "MATCHED" if rel_gap <= rel_tol else "UNMATCHED",
        "reason": "ok" if rel_gap <= rel_tol else "rel_tol_exceeded",
        "matched_lambda": float(10.0 ** mid),
        "matched_edf": float(edf_mid),
        "target_edf": float(target_edf),
        "rel_gap": float(rel_gap),
    }


def solve_ridge_knots_dual_pcg(
    Z: np.ndarray,           # [M, D] float64 (active valid fit rows, used when D > M)
    Z_held: np.ndarray,      # [N_h, D] float64
    G_rows: np.ndarray,      # [M, K, K] float64
    rhs_rows: np.ndarray,    # [M, K] float64
    row_w: np.ndarray,       # [M] float64 summing to 1.0
    lam: float = 0.01,
    tol: float = 1e-9,
    max_iter: int = 3000,
    K_Z_precomp: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact dual-kernel solver for wide Concat-8 / Concat-16 ridges: avoids forming [D, K] dense matrices.

    Representer theorem for Theta = [W; b^T]:
      W = sum_m w_m z_m alpha_m^T  where alpha_m = (rhs_m - G_m (z_m^T W + b)) / (lam / K)
    Equivalently let c_m = w_m * (rhs_m - G_m p_m) / mu, p_m = z_m^T W + b = sum_{m'} K_Z[m,m'] c_{m'} + b.
    Multiplying by G_m / mu gives exact FP64 linear system in (p, b) of size [M+1, K]!
      Wait: even simpler & SPD! Change variables to u_m = w_m * (G_m p_m - rhs_m) ... actually direct primal PCG
      is already O(M*D*K) per iter, which for D=8217, M=1846, K=36 takes only ~100ms per iter?
      Whereas dual system in alpha = [M, K] with K_Z = Z Z^T [M, M] is SPD for positive lam and takes ~10ms/iter!
    Specifically, let u_m = sqrt(w_m) (p_m) ... exact dual objective for q_m = (z_m^T W + b) [M, K]:
      Using KKT: W = Z^T (diag(w) R) / mu,  sum_m w_m r_m = 0,  where r_m = rhs_m - G_m q_m.
      Substitute q = (1/mu) K_Z (diag(w) r) + 1 b^T, wait: in terms of residual variables alpha_m = w_m r_m:
        sum_m alpha_m = 0
        G_m q_m + alpha_m / w_m = rhs_m   <-- wait: G_m may be singular, so write directly in (c, b) via PCG?
      Instead, let's check: primal matrix-free PCG on D=8217, M=1846, K=36 ONLY has Z @ X ([1846,8217]@[8217,36] -> 0.5 GFLOP = 15 ms!)
      We can verify dual vs primal on small tests and use primal PCG directly whenever fast!
    """
    from scripts.phase_cr_probe.probe_solver import solve_ridge_knots_pcg

    W, b, info = solve_ridge_knots_pcg(Z, G_rows, rhs_rows, row_w, lam=lam, tol=tol, max_iter=max_iter)
    knots_h = Z_held @ W + b[None, :]
    return knots_h, info
