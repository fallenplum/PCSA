"""CR-Final basis construction: uncentered 2nd-moment PCA, cross-phase/S ranks, cross-S shared basis, random rank-4."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

RANKS: Tuple[int, ...] = (1, 2, 4, 8, 16)
PREFIXES: Tuple[int, ...] = (10, 25, 50, 100)
RCOND_DEFAULT = 1e-12
DEG_REL_GAP_TOL = 1e-4


def canonicalize_eigvecs(u: np.ndarray) -> np.ndarray:
    """Make the max-abs coordinate of every eigenvector column non-negative (deterministic sign)."""
    out = u.astype(np.float64, copy=True)
    for c in range(out.shape[1]):
        col = out[:, c]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            out[:, c] = -col
    return out


def fit_uncentered_basis(
    q_fit: np.ndarray,
    *,
    ranks: Sequence[int] = RANKS,
    rcond: float = RCOND_DEFAULT,
    deg_tol: float = DEG_REL_GAP_TOL,
) -> Dict[str, Any]:
    """Fit uncentered second-moment FP64 eigendecomposition M = U^T U / n on valid fit rows ONLY."""
    q = np.asarray(q_fit, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 16 or q.shape[0] == 0 or not np.all(np.isfinite(q)):
        raise ValueError(f"Expected finite [n_fit_valid, 16], got shape={q.shape}")
    n = q.shape[0]
    M = (q.T @ q) / float(n)
    M = 0.5 * (M + M.T)
    ev, u = np.linalg.eigh(M)
    ev = ev[::-1]
    u = canonicalize_eigvecs(u[:, ::-1])
    ev_pos = np.maximum(ev, 0.0)
    tot_e = float(np.sum(ev_pos))
    ev0 = max(float(ev_pos[0]), 1e-30)
    cum_e = np.cumsum(ev_pos) / max(tot_e, 1e-30)
    num_rank = int(np.sum(ev_pos > rcond * ev0))
    mu = q.mean(axis=0)
    mean_energy_frac = float(np.dot(mu, mu) / max(tot_e, 1e-30))

    proj: Dict[int, np.ndarray] = {}
    spec_gap_rel: Dict[int, float] = {}
    deg_flag: Dict[int, bool] = {}
    for k in ranks:
        ki = int(k)
        if ki == 16:
            proj[ki] = np.eye(16, dtype=np.float64)
            spec_gap_rel[ki] = float("nan")
            deg_flag[ki] = False
        else:
            proj[ki] = u[:, :ki] @ u[:, :ki].T
            gap = float((ev_pos[ki - 1] - ev_pos[ki]) / ev0)
            spec_gap_rel[ki] = gap
            deg_flag[ki] = bool(gap < deg_tol)

    return {
        "n_fit": int(n),
        "mu": mu,
        "eigenvalues": ev,
        "eigenvectors": u,
        "projectors": proj,
        "cum_energy": cum_e,
        "num_rank": num_rank,
        "mean_energy_frac": mean_energy_frac,
        "spec_gap_rel": spec_gap_rel,
        "deg_flag": deg_flag,
        "total_energy": tot_e,
    }


def make_random_rank4_projectors(
    fold: int,
    seed: int,
    si: int,
    p_idx: int,
    n_streams: int = 3,
    base_seed: int = 202601,
) -> List[np.ndarray]:
    """Generate data-independent rank-4 random orthogonal projectors via QR on Gaussian [16, 4]."""
    projs: List[np.ndarray] = []
    for j in range(n_streams):
        rng = np.random.default_rng([base_seed, int(fold), int(seed), int(si), int(p_idx), int(j)])
        g = rng.standard_normal((16, 4))
        q, _ = np.linalg.qr(g, mode="reduced")
        P = q @ q.T
        projs.append(0.5 * (P + P.T))
    return projs


def compute_merged_ranks(
    u_by_sp: Dict[Tuple[int, int], np.ndarray],  # (si, p_i in 0..3) -> [16, 16] eigenvectors
    ranks: Sequence[int] = RANKS,
    rcond: float = RCOND_DEFAULT,
) -> Dict[str, Any]:
    """Compute singular values & numerical rank of [Q_k^0..Q_k^3] per S and across all S."""
    per_s: Dict[int, Dict[str, Any]] = {}
    across_s: Dict[int, Dict[str, Any]] = {}
    for k in ranks:
        ki = int(k)
        s_blocks = []
        per_s_k: Dict[int, Dict[str, Any]] = {}
        for si in range(4):
            mats = [u_by_sp[(si, p)][:, :ki] for p in range(4) if (si, p) in u_by_sp]
            if not mats:
                continue
            H = np.concatenate(mats, axis=1)  # [16, 4k]
            sv = np.linalg.svd(H, compute_uv=False)
            sv0 = max(float(sv[0]), 1e-30)
            rk = int(np.sum(sv > rcond * sv0))
            per_s_k[PREFIXES[si]] = {"num_rank": rk, "cols": int(H.shape[1]), "sv": [float(x) for x in sv]}
            s_blocks.append(H)
        per_s[ki] = per_s_k
        if s_blocks:
            Hall = np.concatenate(s_blocks, axis=1)  # [16, 16k]
            sva = np.linalg.svd(Hall, compute_uv=False)
            sva0 = max(float(sva[0]), 1e-30)
            across_s[ki] = {
                "num_rank": int(np.sum(sva > rcond * sva0)),
                "cols": int(Hall.shape[1]),
                "sv": [float(x) for x in sva],
            }
    return {"per_s": per_s, "across_s": across_s}


def build_fold_seed_bases(
    q_self_all: np.ndarray,      # [578, 4, 5, 16]
    avail_all: np.ndarray,       # [578, 4, 5] bool
    fit_ids: np.ndarray,         # [n_fit]
    rv_fit: np.ndarray,          # [n_fit, 4] bool
    fold: int,
    seed: int,
    *,
    ranks: Sequence[int] = RANKS,
) -> Dict[str, Any]:
    """Build all per-(S, phase) uncentered bases, cross-S shared bases, random rank-4 projectors, and diagnostics."""
    u_main: Dict[Tuple[int, int], np.ndarray] = {}
    basis_rows: List[Dict[str, Any]] = []
    # Shape [4, 5, 8, 16, 16]: j=0..4 are R1,2,4,8,16; j=5..7 are Rand4_0,1,2
    P_all = np.zeros((4, 5, 8, 16, 16), dtype=np.float64)
    U_all = np.zeros((4, 5, 16, 16), dtype=np.float64)
    mu_all = np.zeros((4, 5, 16), dtype=np.float64)
    valid_basis = np.zeros((4, 5), dtype=bool)

    for si, S in enumerate(PREFIXES):
        for p_i in range(5):
            vm = avail_all[fit_ids, si, p_i] & rv_fit[:, si]
            if not np.any(vm):
                continue
            q_sub = q_self_all[fit_ids[vm], si, p_i].astype(np.float64)
            b = fit_uncentered_basis(q_sub, ranks=ranks)
            valid_basis[si, p_i] = True
            mu_all[si, p_i] = b["mu"]
            U_all[si, p_i] = b["eigenvectors"]
            for ji, k in enumerate(ranks):
                P_all[si, p_i, ji] = b["projectors"][k]
            r4s = make_random_rank4_projectors(fold, seed, si, p_i, n_streams=3)
            for j in range(3):
                P_all[si, p_i, 5 + j] = r4s[j]
            if p_i < 4:
                u_main[(si, p_i)] = b["eigenvectors"]
            basis_rows.append({
                "fold": fold,
                "seed": seed,
                "S": S,
                "phase_idx": p_i,
                "n_fit": b["n_fit"],
                "num_rank": b["num_rank"],
                "mean_energy_frac": b["mean_energy_frac"],
                "cum_e_1": float(b["cum_energy"][0]),
                "cum_e_2": float(b["cum_energy"][1]),
                "cum_e_4": float(b["cum_energy"][3]),
                "cum_e_8": float(b["cum_energy"][7]),
                "cum_e_16": float(b["cum_energy"][15]),
                "gap_rel_1": b["spec_gap_rel"][1],
                "gap_rel_2": b["spec_gap_rel"][2],
                "gap_rel_4": b["spec_gap_rel"][4],
                "gap_rel_8": b["spec_gap_rel"][8],
                "deg_1": b["deg_flag"][1],
                "deg_2": b["deg_flag"][2],
                "deg_4": b["deg_flag"][4],
                "deg_8": b["deg_flag"][8],
                "eigenvalues": [float(x) for x in b["eigenvalues"]],
            })

    # Cross-S shared basis per phase (averaging cell second moments across valid fit (cell, S))
    U_shared = np.zeros((4, 16, 16), dtype=np.float64)
    P_shared = np.zeros((4, len(ranks), 16, 16), dtype=np.float64)
    shared_valid = np.zeros(4, dtype=bool)
    for p_i in range(4):
        mats = []
        for si in range(4):
            vm = avail_all[fit_ids, si, p_i] & rv_fit[:, si]
            if np.any(vm):
                mats.append(q_self_all[fit_ids[vm], si, p_i].astype(np.float64))
        if mats:
            q_cat = np.concatenate(mats, axis=0)
            bs = fit_uncentered_basis(q_cat, ranks=ranks)
            U_shared[p_i] = bs["eigenvectors"]
            for ji, k in enumerate(ranks):
                P_shared[p_i, ji] = bs["projectors"][k]
            shared_valid[p_i] = True

    merged = compute_merged_ranks(u_main, ranks=ranks)
    return {
        "P_all": P_all,
        "U_all": U_all,
        "mu_all": mu_all,
        "valid_basis": valid_basis,
        "U_shared": U_shared,
        "P_shared": P_shared,
        "shared_valid": shared_valid,
        "basis_rows": basis_rows,
        "merged_ranks": merged,
    }


def proj_dH_with_P(dH: np.ndarray, q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Project dH [N, 8, 16, 16] with q_proj = q @ P.T -> [N, 128] float64."""
    qp = np.asarray(q, dtype=np.float64) @ np.asarray(P, dtype=np.float64).T
    return np.einsum("nhod,nd->nho", np.asarray(dH, dtype=np.float64), qp, optimize=True).reshape(dH.shape[0], 128)


def concat_dH_with_Qk(dH: np.ndarray, Qk: np.ndarray) -> np.ndarray:
    """Project dH [N, 8, 16, 16] onto each column of Qk [16, k] -> [N, 128*k] float64 (fixed col order)."""
    out = np.einsum("nhod,dk->nhok", np.asarray(dH, dtype=np.float64), np.asarray(Qk, dtype=np.float64), optimize=True)
    return out.reshape(dH.shape[0], -1)
