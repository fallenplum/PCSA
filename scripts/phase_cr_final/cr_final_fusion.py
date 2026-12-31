"""Fixed-weight trajectory fusion on G7 with exact zero-control G7+M0 and pointwise Net decomposition."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

BAND_EDGES: Tuple[Tuple[int, Optional[int]], ...] = ((1, 200), (201, 500), (501, 1000), (1001, None))
WEIGHT_NAMES: Tuple[str, ...] = ("w0", "w25", "w50", "w75", "w100", "smooth", "reverse", "H200", "H500", "H1000")
NON_ENDPOINT_WEIGHTS: Tuple[str, ...] = ("w25", "w50", "w75", "smooth", "reverse", "H200", "H500", "H1000")


def build_weight_dict(horizon: int = 5000) -> Dict[str, np.ndarray]:
    """Build exact fixed weight schedules w(h) over relative horizon h = 1..5000 (0-based index h-1)."""
    h = np.arange(1, horizon + 1, dtype=np.float64)
    u = np.clip((h - 200.0) / 800.0, 0.0, 1.0)
    smooth = 1.0 - 3.0 * u * u + 2.0 * u * u * u
    return {
        "w0": np.zeros(horizon, dtype=np.float64),
        "w25": np.full(horizon, 0.25, dtype=np.float64),
        "w50": np.full(horizon, 0.50, dtype=np.float64),
        "w75": np.full(horizon, 0.75, dtype=np.float64),
        "w100": np.ones(horizon, dtype=np.float64),
        "smooth": smooth,
        "reverse": 1.0 - smooth,
        "H200": (h <= 200.0).astype(np.float64),
        "H500": (h <= 500.0).astype(np.float64),
        "H1000": (h <= 1000.0).astype(np.float64),
    }


def score_fusion_unit(
    y_held: np.ndarray,          # [n_held, 5000] float64
    v_held: np.ndarray,          # [n_held, 5000] bool
    eol_held: np.ndarray,        # [n_held] int64
    g7_delta: np.ndarray,        # [n_held, 4, 5000] float64
    m0_delta: np.ndarray,        # [n_held, 4, 5000] float64
    branch_deltas: Dict[str, np.ndarray],  # name -> [n_held, 4, 5000] float64
    weights: Dict[str, np.ndarray],
    prefixes: Sequence[int] = (10, 25, 50, 100),
    *,
    decompose_weights: Sequence[str] = ("smooth", "w25", "w50", "w75"),
) -> Dict[str, Any]:
    """Compute exact per-(cell, S) 4-band SSE sums & counts for G7, M0, G7+M0, and all F(X, w)
    plus exact pointwise Net decomposition terms (2*w*e*(d_X - d_M) and -w^2*(d_X^2 - d_M^2)).
    """
    n_h = y_held.shape[0]
    w_names = list(weights.keys())
    b_names = list(branch_deltas.keys())
    n_w = len(w_names)
    n_b = len(b_names)

    # Precompute valid index masks and targets per (ri, si)
    b_n = np.zeros((n_h, 4, 4), dtype=np.int32)
    valid_cp = np.zeros((n_h, 4), dtype=bool)
    idx_cache: List[List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]]]] = []
    for ri in range(n_h):
        end = min(int(eol_held[ri]), y_held.shape[1])
        row_c = []
        for si, S in enumerate(prefixes):
            if S >= end or not bool(v_held[ri, S - 1]):
                row_c.append(None)
                continue
            idx = np.flatnonzero(v_held[ri, S:end])
            if idx.size == 0:
                row_c.append(None)
                continue
            valid_cp[ri, si] = True
            y_chg = y_held[ri, S + idx] - y_held[ri, S - 1]
            h = idx + 1
            sels = [(h >= lo) if hi is None else ((h >= lo) & (h <= hi)) for lo, hi in BAND_EDGES]
            for bi, sel in enumerate(sels):
                b_n[ri, si, bi] = int(sel.sum())
            row_c.append((idx, y_chg, h, sels))
        idx_cache.append(row_c)

    # Output band SSE sums (scaled by 1e6)
    g7_bsq = np.zeros((n_h, 4, 4), dtype=np.float64)
    m0_fuse_bsq = np.zeros((n_w, n_h, 4, 4), dtype=np.float64)
    br_fuse_bsq = np.zeros((n_b, n_w, n_h, 4, 4), dtype=np.float64)

    dec_w_list = [wn for wn in decompose_weights if wn in weights]
    n_dw = len(dec_w_list)
    net_t1_bsq = np.zeros((n_b, n_dw, n_h, 4, 4), dtype=np.float64)  # +2*w*e*(d_X - d_M) * 1e6
    net_t2_bsq = np.zeros((n_b, n_dw, n_h, 4, 4), dtype=np.float64)  # -w^2*(d_X^2 - d_M^2) * 1e6
    max_id_err = 0.0

    w_arrs = [weights[wn] for wn in w_names]
    dec_w_idx = [w_names.index(wn) for wn in dec_w_list]
    br_arrs = [branch_deltas[bn] for bn in b_names]

    for ri in range(n_h):
        for si in range(4):
            item = idx_cache[ri][si]
            if item is None:
                continue
            idx, y_chg, _, sels = item
            g = g7_delta[ri, si, idx]
            m = m0_delta[ri, si, idx]
            e = y_chg - g
            d_m = m - g
            e_sq = e * e * 1e6
            for bi, sel in enumerate(sels):
                if sel.any():
                    g7_bsq[ri, si, bi] = float(e_sq[sel].sum())

            # F(M0, w) = g + w * (m - g) -> err = w*d_m - e
            m_err_w = []
            for wi, wv in enumerate(w_arrs):
                ws = wv[idx]
                em = (ws * d_m - e) ** 2 * 1e6
                m_err_w.append(em)
                for bi, sel in enumerate(sels):
                    if sel.any():
                        m0_fuse_bsq[wi, ri, si, bi] = float(em[sel].sum())

            for b_i, b_arr in enumerate(br_arrs):
                x = b_arr[ri, si, idx]
                d_x = x - g
                dx_minus_dm = d_x - d_m
                dx2_minus_dm2 = d_x * d_x - d_m * d_m
                for wi, wv in enumerate(w_arrs):
                    ws = wv[idx]
                    ex = (ws * d_x - e) ** 2 * 1e6
                    for bi, sel in enumerate(sels):
                        if sel.any():
                            br_fuse_bsq[b_i, wi, ri, si, bi] = float(ex[sel].sum())
                for dwi, wi in enumerate(dec_w_idx):
                    ws = w_arrs[wi][idx]
                    t1 = (2.0 * ws * e * dx_minus_dm) * 1e6
                    t2 = -(ws * ws * dx2_minus_dm2) * 1e6
                    # Pointwise Net identity check against exact difference
                    ex_cur = (ws * d_x - e) ** 2 * 1e6
                    diff_pt = m_err_w[wi] - ex_cur
                    err_pt = float(np.max(np.abs(diff_pt - (t1 + t2))))
                    if err_pt > max_id_err:
                        max_id_err = err_pt
                    for bi, sel in enumerate(sels):
                        if sel.any():
                            net_t1_bsq[b_i, dwi, ri, si, bi] = float(t1[sel].sum())
                            net_t2_bsq[b_i, dwi, ri, si, bi] = float(t2[sel].sum())

    return {
        "valid_cp": valid_cp,
        "b_n": b_n,
        "weight_names": w_names,
        "branch_names": b_names,
        "dec_weight_names": dec_w_list,
        "g7_bsq": g7_bsq,
        "m0_fuse_bsq": m0_fuse_bsq,
        "br_fuse_bsq": br_fuse_bsq,
        "net_t1_bsq": net_t1_bsq,
        "net_t2_bsq": net_t2_bsq,
        "max_point_identity_err_x1e6": max_id_err,
    }
