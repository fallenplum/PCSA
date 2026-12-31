"""Per-(fold, seed) donor matching, block standardization, target Gram, and FP64 PCG ridge solver."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _pick_nearest_idx(
    z_vec: np.ndarray,
    cand_indices: np.ndarray,
    z_pool: np.ndarray,
    hashes_pool: Sequence[str],
) -> Tuple[int, float]:
    """Deterministic nearest Euclidean neighbor in 13d z_by_S, breaking ties by ascending name_sha256."""
    diffs = z_pool[cand_indices] - z_vec[None, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=1))
    min_d = float(dists.min())
    near = cand_indices[dists <= min_d + 1e-12]
    if near.size == 1:
        return int(near[0]), min_d
    # Strict deterministic tie-break by anonymized cell SHA256
    best = min(near.tolist(), key=lambda j: (float(dists[np.searchsorted(cand_indices, j)]), hashes_pool[j]))
    d_best = float(np.sqrt(np.sum((z_pool[best] - z_vec) ** 2)))
    return int(best), d_best


def match_donors_fold(
    z13_fit: np.ndarray,          # [N_fit, 13] fold-standardized static condition z_by_S
    z13_tgt: np.ndarray,          # [N_tgt, 13]
    groups_fit: np.ndarray,       # [N_fit] int64 aging_condition_id
    groups_tgt: np.ndarray,       # [N_tgt] int64
    avail_fit: np.ndarray,        # [N_fit, 4] bool
    avail_tgt: np.ndarray,        # [N_tgt, 4] bool
    hashes_fit: Sequence[str],    # length N_fit anonymized SHA256s
    *,
    is_fit_target: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Match each target row's 4 phases to nearest eligible fit donor(s) excluding self & same aging_condition_id.

    Priority:
      1. Single same-chemistry donor covering ALL required valid phases of row i
      2. Single cross-chemistry donor covering ALL required valid phases of row i
      3. Per-phase same-chemistry donor
      4. Per-phase cross-chemistry donor
      5. No eligible donor -> phase masked jointly across all main arms
    """
    N_fit = z13_fit.shape[0]
    N_tgt, n_ph = avail_tgt.shape
    assert z13_fit.shape[1] == 13 and z13_tgt.shape[1] == 13
    if not is_fit_target:
        assert not (set(groups_fit.tolist()) & set(groups_tgt.tolist())), "Held and fit aging_condition_id overlap!"

    chem_fit = np.round(z13_fit[:, :5]).astype(np.int64)
    chem_tgt = np.round(z13_tgt[:, :5]).astype(np.int64)
    donor_idx = np.full((N_tgt, n_ph), -1, dtype=np.int32)
    matched_mask = np.zeros((N_tgt, n_ph), dtype=bool)
    same_chem_phase = 0
    cross_chem_phase = 0
    missing_phase = 0
    whole_row_same = 0
    whole_row_cross = 0
    per_phase_rows = 0
    rows_with_req = 0
    dists_used: List[float] = []
    reuse_counts = np.zeros(N_fit, dtype=np.int64)

    for i in range(N_tgt):
        req_ph = np.flatnonzero(avail_tgt[i])
        if req_ph.size == 0:
            continue
        rows_with_req += 1
        elig = groups_fit != groups_tgt[i]
        if is_fit_target:
            elig[i] = False
        elig_idx = np.flatnonzero(elig)
        if elig_idx.size == 0:
            missing_phase += int(req_ph.size)
            continue

        same_c = np.all(chem_fit[elig_idx] == chem_tgt[i][None, :], axis=1)
        covers_all = np.all(avail_fit[elig_idx][:, req_ph], axis=1)

        all_same = elig_idx[same_c & covers_all]
        all_any = elig_idx[covers_all]

        if all_same.size > 0:
            j, dj = _pick_nearest_idx(z13_tgt[i], all_same, z13_fit, hashes_fit)
            donor_idx[i, req_ph] = j
            matched_mask[i, req_ph] = True
            same_chem_phase += int(req_ph.size)
            whole_row_same += 1
            dists_used.append(dj)
            reuse_counts[j] += 1
        elif all_any.size > 0:
            j, dj = _pick_nearest_idx(z13_tgt[i], all_any, z13_fit, hashes_fit)
            donor_idx[i, req_ph] = j
            matched_mask[i, req_ph] = True
            cross_chem_phase += int(req_ph.size)
            whole_row_cross += 1
            dists_used.append(dj)
            reuse_counts[j] += 1
        else:
            per_phase_rows += 1
            used_here: set[int] = set()
            for p in req_ph:
                p_cov = avail_fit[elig_idx, p]
                p_same = elig_idx[same_c & p_cov]
                p_any = elig_idx[p_cov]
                if p_same.size > 0:
                    j, dj = _pick_nearest_idx(z13_tgt[i], p_same, z13_fit, hashes_fit)
                    donor_idx[i, p] = j
                    matched_mask[i, p] = True
                    same_chem_phase += 1
                    dists_used.append(dj)
                    used_here.add(j)
                elif p_any.size > 0:
                    j, dj = _pick_nearest_idx(z13_tgt[i], p_any, z13_fit, hashes_fit)
                    donor_idx[i, p] = j
                    matched_mask[i, p] = True
                    cross_chem_phase += 1
                    dists_used.append(dj)
                    used_here.add(j)
                else:
                    missing_phase += 1
            for j in used_here:
                reuse_counts[j] += 1

    # Double-check donor legality
    for i in range(N_tgt):
        for p in range(n_ph):
            if matched_mask[i, p]:
                j = int(donor_idx[i, p])
                assert j >= 0 and avail_fit[j, p]
                assert groups_fit[j] != groups_tgt[i]
                if is_fit_target:
                    assert j != i

    tot_matched = same_chem_phase + cross_chem_phase
    stats = {
        "rows_with_req": rows_with_req,
        "whole_row_same_chem": whole_row_same,
        "whole_row_cross_chem": whole_row_cross,
        "per_phase_fallback_rows": per_phase_rows,
        "same_chem_phase_pairs": same_chem_phase,
        "cross_chem_phase_pairs": cross_chem_phase,
        "missing_phase_pairs": missing_phase,
        "same_chem_pct": 100.0 * same_chem_phase / max(tot_matched, 1),
        "dist_median": float(np.median(dists_used)) if dists_used else float("nan"),
        "dist_p90": float(np.percentile(dists_used, 90)) if dists_used else float("nan"),
        "dist_max": float(np.max(dists_used)) if dists_used else float("nan"),
        "unique_donors_used": int((reuse_counts > 0).sum()),
        "max_donor_reuse": int(reuse_counts.max()) if reuse_counts.size else 0,
    }
    return donor_idx, matched_mask, stats


def fit_apply_block_scaler(
    blocks_fit: List[np.ndarray],        # list of [N_fit, W_b] float64
    blocks_held: List[np.ndarray],       # list of [N_held, W_b] float64
    block_masks_fit: List[Optional[np.ndarray]],   # optional [N_fit, W_b] bool (valid rows/cols for stats)
    block_masks_held: List[Optional[np.ndarray]],  # optional [N_held, W_b] bool (zeroed after scaling where False)
    block_binary_cols: List[Sequence[int]],        # cols kept strictly 0/1 (no centering/scaling)
    valid_fit_rows: np.ndarray,          # [N_fit] bool (rows with valid training target)
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Standardize each block strictly on valid fit rows, zero std < 1e-8 cols, divide block by sqrt(W_b)."""
    z_fit_parts: List[np.ndarray] = []
    z_held_parts: List[np.ndarray] = []
    state_blocks: List[Dict[str, Any]] = []
    meta_blocks: List[Dict[str, Any]] = []

    for b_idx, (xf, xh, mf, mh, bin_cols) in enumerate(
        zip(blocks_fit, blocks_held, block_masks_fit, block_masks_held, block_binary_cols)
    ):
        W = xf.shape[1]
        assert xh.shape[1] == W
        bin_set = set(int(c) for c in bin_cols)
        mean = np.zeros(W, dtype=np.float64)
        std = np.ones(W, dtype=np.float64)
        active = np.ones(W, dtype=bool)
        is_bin = np.zeros(W, dtype=bool)

        for c in range(W):
            if c in bin_set:
                is_bin[c] = True
                continue
            rm = valid_fit_rows if mf is None else (valid_fit_rows & mf[:, c])
            if not np.any(rm):
                active[c] = False
                continue
            vals = xf[rm, c].astype(np.float64)
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=0))
            if (not np.isfinite(sd)) or sd < 1e-8:
                active[c] = False
                mean[c] = mu if np.isfinite(mu) else 0.0
                std[c] = 1.0
            else:
                mean[c] = mu
                std[c] = sd

        zf = _apply_one_block(xf, mf, mean, std, active, is_bin, W)
        zh = _apply_one_block(xh, mh, mean, std, active, is_bin, W)
        z_fit_parts.append(zf)
        z_held_parts.append(zh)
        state_blocks.append({"mean": mean, "std": std, "active": active, "is_bin": is_bin, "width": W})
        meta_blocks.append({
            "block": b_idx,
            "width": W,
            "n_binary": int(is_bin.sum()),
            "n_near_zero_cols": int((~active).sum()),
            "near_zero_pct": float(100.0 * (~active).mean()),
            "fit_l2_mean": float(np.mean(np.linalg.norm(zf[valid_fit_rows], axis=1))) if valid_fit_rows.any() else 0.0,
        })

    return (
        np.concatenate(z_fit_parts, axis=1),
        np.concatenate(z_held_parts, axis=1),
        {"blocks": state_blocks, "meta": meta_blocks},
    )


def _apply_one_block(
    x: np.ndarray,
    mask: Optional[np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    active: np.ndarray,
    is_bin: np.ndarray,
    width: int,
) -> np.ndarray:
    out = x.astype(np.float64, copy=True)
    if mask is not None:
        out = np.where(mask, out, 0.0)
    scale = 1.0 / np.sqrt(float(max(width, 1)))
    # Non-binary continuous columns
    cont = ~is_bin
    if np.any(cont):
        z_c = np.where(active[None, cont], (out[:, cont] - mean[None, cont]) / std[None, cont], 0.0)
        if mask is not None:
            z_c = np.where(mask[:, cont], z_c, 0.0)
        out[:, cont] = z_c
    out = np.where(np.isfinite(out), out, 0.0)
    return out * scale


def apply_block_scaler(
    blocks: List[np.ndarray],
    block_masks: List[Optional[np.ndarray]],
    scaler_state: Dict[str, Any],
) -> np.ndarray:
    parts = []
    for x, m, st in zip(blocks, block_masks, scaler_state["blocks"]):
        parts.append(_apply_one_block(x, m, st["mean"], st["std"], st["active"], st["is_bin"], st["width"]))
    return np.concatenate(parts, axis=1)


def precompute_change_target_gram(
    soh_target: np.ndarray,    # [N, 5000] float64
    soh_valid: np.ndarray,     # [N, 5000] bool
    eol: np.ndarray,           # [N] int64
    M_B3: np.ndarray,          # [36, 5000] float64
    prefixes: Sequence[int] = (10, 25, 50, 100),
) -> Dict[str, np.ndarray]:
    """Build exact per-(cell, S) change-MSE Gram matrices:
        G_n   = (T_n^T T_n) / L_n    [N, 4, 36, 36]
        rhs_n = (T_n^T y_chg) / L_n  [N, 4, 36]
        c_n   = (y_chg^T y_chg)/L_n  [N, 4]
    with target = y[i, S+h-1] - y[i, S-1] strictly for valid[i, S-1] & valid[i, S:eol_i].
    """
    N = soh_target.shape[0]
    n_p = len(prefixes)
    K = M_B3.shape[0]
    G = np.zeros((N, n_p, K, K), dtype=np.float64)
    rhs = np.zeros((N, n_p, K), dtype=np.float64)
    c_sq = np.zeros((N, n_p), dtype=np.float64)
    row_valid = np.zeros((N, n_p), dtype=bool)
    n_pts = np.zeros((N, n_p), dtype=np.int32)

    for i in range(N):
        end = min(int(eol[i]), soh_target.shape[1])
        for si, S in enumerate(prefixes):
            if S >= end or not soh_valid[i, S - 1]:
                continue
            idx = np.flatnonzero(soh_valid[i, S:end])  # 0-based h-1
            if idx.size == 0:
                continue
            y_chg = soh_target[i, S + idx] - soh_target[i, S - 1]
            T_n = M_B3[:, idx].T  # [L_n, 36]
            inv_L = 1.0 / float(idx.size)
            G[i, si] = (T_n.T @ T_n) * inv_L
            rhs[i, si] = (T_n.T @ y_chg) * inv_L
            c_sq[i, si] = float(np.dot(y_chg, y_chg)) * inv_L
            row_valid[i, si] = True
            n_pts[i, si] = int(idx.size)

    return {"G": G, "rhs": rhs, "c_sq": c_sq, "row_valid": row_valid, "n_pts": n_pts}


def compute_row_weights(row_valid: np.ndarray) -> np.ndarray:
    """Cell-equal, then valid-S-equal row weights summing to 1.0 over valid rows."""
    n_s = row_valid.sum(axis=1)  # [N]
    valid_cells = n_s > 0
    n_cells = int(valid_cells.sum())
    w = np.zeros_like(row_valid, dtype=np.float64)
    for i in range(row_valid.shape[0]):
        if n_s[i] > 0:
            w[i, row_valid[i]] = 1.0 / (float(n_cells) * float(n_s[i]))
    assert abs(float(w.sum()) - 1.0) < 1e-12
    return w


def solve_ridge_knots_pcg(
    Z: np.ndarray,           # [M, D] float64 (valid fit rows ONLY)
    G_rows: np.ndarray,      # [M, 36, 36] float64
    rhs_rows: np.ndarray,    # [M, 36] float64
    row_w: np.ndarray,       # [M] float64 summing to 1.0
    lam: float = 0.01,
    tol: float = 1e-9,
    max_iter: int = 3000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Matrix-free FP64 PCG solving:
        min_{W,b} sum_m w_m * (|| (z_m W + b) T_m^T - y_m ||^2 / L_m) + (lam / 36) * ||W||_F^2

    Exact normal equations for Theta = [W; b^T] of shape [D+1, 36]:
        sum_m w_m z_aug_m ((z_aug_m^T Theta) G_m) + (lam / 36) P Theta = sum_m w_m z_aug_m rhs_m^T
    where P = diag(1,...,1,0).
    """
    M, D = Z.shape
    K = G_rows.shape[1]
    assert abs(float(row_w.sum()) - 1.0) < 1e-10
    Za = np.concatenate([Z, np.ones((M, 1), dtype=np.float64)], axis=1)  # [M, D+1]
    reg_coeff = float(lam) / float(K)
    reg_vec = np.ones(D + 1, dtype=np.float64) * reg_coeff
    reg_vec[-1] = 0.0  # bias unpenalized

    # Right-hand side: [D+1, K]
    B = Za.T @ (row_w[:, None] * rhs_rows)

    # Diagonal (Jacobi) preconditioner: exact diag of A in Kronecker coordinates [D+1, K]
    g_diag = np.diagonal(G_rows, axis1=1, axis2=2)  # [M, K]
    z_sq_w = (Za * Za) * row_w[:, None]             # [M, D+1]
    M_diag = z_sq_w.T @ g_diag + reg_vec[:, None]   # [D+1, K]
    inv_M = 1.0 / np.maximum(M_diag, 1e-12)

    def matvec(X: np.ndarray) -> np.ndarray:
        # P_m = z_aug_m^T X [M, K]
        P_m = Za @ X
        # Q_m = w_m * (P_m @ G_m) [M, K]
        Q_m = np.einsum("mk,mkj->mj", P_m, G_rows) * row_w[:, None]
        return Za.T @ Q_m + reg_vec[:, None] * X

    rhs_norm = float(np.linalg.norm(B))
    if rhs_norm < 1e-15:
        Theta = np.zeros((D + 1, K), dtype=np.float64)
        return Theta[:-1], Theta[-1], {"iters": 0, "rel_res": 0.0, "converged": True, "rhs_norm": rhs_norm}

    X = np.zeros((D + 1, K), dtype=np.float64)
    R = B.copy()
    P_dir = inv_M * R
    rz_old = float(np.sum(R * P_dir))
    rel_res = 1.0
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        AP = matvec(P_dir)
        pAp = float(np.sum(P_dir * AP))
        if pAp <= 0.0:
            break
        alpha = rz_old / pAp
        X += alpha * P_dir
        if it % 50 == 0:
            R = B - matvec(X)
        else:
            R -= alpha * AP
        rel_res = float(np.linalg.norm(R)) / rhs_norm
        if rel_res <= tol:
            break
        Z_pre = inv_M * R
        rz_new = float(np.sum(R * Z_pre))
        beta = rz_new / max(rz_old, 1e-300)
        P_dir = Z_pre + beta * P_dir
        rz_old = rz_new

    # Exact final residual recomputation
    R_final = B - matvec(X)
    rel_res_final = float(np.linalg.norm(R_final)) / rhs_norm
    return X[:-1], X[-1], {
        "iters": iters,
        "rel_res": rel_res_final,
        "converged": bool(rel_res_final <= 1e-6),
        "rhs_norm": rhs_norm,
    }


def solve_ridge_knots_dense_ref(
    Z: np.ndarray,
    G_rows: np.ndarray,
    rhs_rows: np.ndarray,
    row_w: np.ndarray,
    lam: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """Explicit dense Kronecker FP64 solver for small-sample unit-test verification ONLY."""
    M, D = Z.shape
    K = G_rows.shape[1]
    Za = np.concatenate([Z, np.ones((M, 1), dtype=np.float64)], axis=1)
    dim = (D + 1) * K
    A_full = np.zeros((dim, dim), dtype=np.float64)
    b_full = np.zeros(dim, dtype=np.float64)
    for m in range(M):
        zz = np.outer(Za[m], Za[m])
        A_full += row_w[m] * np.kron(zz, G_rows[m])
        b_full += row_w[m] * np.kron(Za[m], rhs_rows[m])
    reg_vec = np.ones(D + 1, dtype=np.float64) * (float(lam) / float(K))
    reg_vec[-1] = 0.0
    A_full += np.diag(np.kron(reg_vec, np.ones(K, dtype=np.float64)))
    theta = np.linalg.solve(A_full, b_full).reshape(D + 1, K)
    return theta[:-1], theta[-1]
