"""W5/W6 feature views, B0 binary flag slicing, audited permutations, and exact decomposition.

Pure NumPy + read-only helpers from scripts.phase_wave_increment.w2_features.
ZERO label access and ZERO model fitting.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_wave_increment.w2_features import (
    ABS_I_BINS,
    N_BLOCKS,
    W_PI_SEEDS,
    _bin_eta_stats,
    _contiguous_runs_for_dir,
    _cycle_agg_med,
    _eight_block_medians,
    _unordered_stats_1d,
)

# 87-col B0 layout: [u_init_valid(1), chg(43), dis(43)].
# Within each 43-col direction block:
#   0..8   : eta unordered [mean, std, p10, p25, p50, p75, p90, first, last]
#   9..17  : u_init unordered [mean, std, p10, p25, p50, p75, p90, first, last]
#   18..42 : 5 |I| bins x [has, frac, mean, std, p50]
# Index 44 (1 + 43 + 0) is discharge eta mean -> continuous, NOT binary!
B0_BINARY: Tuple[int, ...] = (0,) + tuple(1 + 43 * d + 18 + 5 * b for d in range(2) for b in range(5))
assert B0_BINARY == (0, 19, 24, 29, 34, 39, 62, 67, 72, 77, 82)
assert len(B0_BINARY) == 11


def b0_slice(b0: np.ndarray, arm: str) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Slice B0 into Bctx (39d), Bamp (83d), or B0 (87d) with remapped binary flag indices."""
    a = np.asarray(b0, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 87:
        raise ValueError(f"Expected B0 shape [N, 87], got {a.shape}")
    if not np.isin(a[:, B0_BINARY], (0.0, 1.0)).all():
        raise ValueError("B0 binary flag columns contain non-{0,1} values!")
    if arm not in ("Bctx", "Bamp", "B0"):
        raise ValueError(f"Unknown B0 slice arm: {arm}")
    cols = [0]
    for offset in (1, 44):
        for j in range(43):
            is_ctx = (9 <= j < 18) or (j >= 18 and (j - 18) % 5 in (0, 1))
            keep = is_ctx if arm == "Bctx" else (j not in (7, 8) if arm == "Bamp" else True)
            if keep:
                cols.append(offset + j)
    flags = tuple(k for k, j in enumerate(cols) if j in B0_BINARY)
    exp_dim = {"Bctx": 39, "Bamp": 83, "B0": 87}[arm]
    assert len(cols) == exp_dim and len(flags) == 11
    return a[:, cols], flags


def permute_eta_within_seg_bins_audited(
    eta_seg: np.ndarray,
    abs_i_seg: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int, int, int]:
    """Permute interior eta strictly within same |I| bin using ONE rng.permutation(loc) per bin.

    Returns: (permuted_eta, exchangeable_pts, index_changed_pts, value_changed_pts).
    Zero extra RNG consumption relative to legacy _permute_eta_within_seg_bins.
    """
    L = int(eta_seg.size)
    out = eta_seg.copy()
    if L <= 3:
        return out, 0, 0, 0
    exch = 0
    idx_chg = 0
    val_chg = 0
    interior = np.arange(1, L - 1)
    b_ids = np.digitize(abs_i_seg[interior], ABS_I_BINS[1:-1], right=False)
    for bi in range(5):
        loc = interior[b_ids == bi]
        if loc.size >= 2:
            permuted = rng.permutation(loc)
            out[loc] = eta_seg[permuted]
            exch += int(loc.size)
            idx_chg += int(np.count_nonzero(permuted != loc))
            val_chg += int(np.count_nonzero(out[loc] != eta_seg[loc]))
    return out, exch, idx_chg, val_chg


def _split_finite_subruns(idx: np.ndarray, min_len: int = N_BLOCKS) -> List[np.ndarray]:
    """Split sorted valid point indices into contiguous sub-runs with no internal gaps."""
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    parts = np.split(idx, breaks)
    return [p for p in parts if p.size >= min_len]


def segment_views_audited(
    eta: np.ndarray,
    current: np.ndarray,
    ci: int,
    cycle_index: int,
    direction_index: int,
    run_start: int,
    seeds: Sequence[int] = W_PI_SEEDS,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute aligned 8-block centered views for one segment.

    ci MUST be the original zero-based index in Train_578 (never batch position).
    Output columns: [W, Bsort, Psort, Wpi[0:R], BsortPi[0:R]].
    Wpi and BsortPi share the exact same permutation e_pi for each seed.
    """
    y = np.asarray(eta, dtype=np.float64)
    u = np.abs(np.asarray(current, dtype=np.float64))
    assert y.ndim == 1 and y.shape == u.shape and len(y) >= N_BLOCKS
    assert np.isfinite(y).all() and np.isfinite(u).all()

    R = len(seeds)
    cols = [y, np.sort(y)]
    exch_r = np.zeros(R, dtype=np.int64)
    idx_chg_r = np.zeros(R, dtype=np.int64)
    val_chg_r = np.zeros(R, dtype=np.int64)
    for ri, sd in enumerate(seeds):
        rng = np.random.default_rng([int(sd), int(ci), int(cycle_index), int(direction_index), int(run_start)])
        ep, ex, ic, vc = permute_eta_within_seg_bins_audited(y, u, rng)
        cols.append(ep)
        exch_r[ri] = ex
        idx_chg_r[ri] = ic
        val_chg_r[ri] = vc

    mat = np.column_stack(cols)
    # Subtract original segment mean for every view (matches reference wave_info_controls.py)
    v = _eight_block_medians(mat) - float(np.mean(y))
    w_col = v[:, 0]
    bsort_col = np.sort(w_col)
    psort_col = v[:, 1]
    if R > 0:
        wpi_cols = v[:, 2:]
        bsortpi_cols = np.sort(wpi_cols, axis=0)
        l2_r = np.linalg.norm(wpi_cols - w_col[:, None], axis=0)
        prof_chg_r = (l2_r > 1e-10).astype(np.int64)
        out = np.column_stack([w_col, bsort_col, psort_col, wpi_cols, bsortpi_cols])
    else:
        l2_r = np.zeros(0, dtype=np.float64)
        prof_chg_r = np.zeros(0, dtype=np.int64)
        out = np.column_stack([w_col, bsort_col, psort_col])

    stats = {
        "n_int": np.full(R, max(int(y.size) - 2, 0), dtype=np.int64),
        "exch": exch_r,
        "idx_chg": idx_chg_r,
        "val_chg": val_chg_r,
        "prof_chg": prof_chg_r,
        "l2": l2_r,
    }
    return out, stats


def build_w6_views(
    wave: Dict[str, np.ndarray],
    *,
    max_s: int = 50,
    ids: Optional[Sequence[int]] = None,
    seeds: Sequence[int] = W_PI_SEEDS,
    split_on_nonfinite: bool = False,
    collect_l2: bool = True,
) -> Dict[str, Any]:
    """Build mutually exclusive 48d views [W, Bsort, Psort, Bpost, Wpi, BsortPi] + full 20-seed audit."""
    x = wave["x9"]
    st = wave["step_id"]
    cv = wave["cyc_valid"]
    assert 1 <= max_s <= 50 and x.shape[1] >= max_s and x.shape[-1] >= 9
    id_arr = np.arange(x.shape[0], dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)
    assert id_arr.ndim == 1 and len(np.unique(id_arr)) == len(id_arr)
    assert np.all((id_arr >= 0) & (id_arr < x.shape[0]))

    R = len(seeds)
    views = np.zeros((len(id_arr), 2, 3, N_BLOCKS, 3 + 2 * R), dtype=np.float64)
    holes = 0
    hole_pts_total = 0
    counts = np.zeros((len(id_arr), 2), dtype=np.int64)

    n_int_tot = np.zeros(R, dtype=np.int64)
    exch_tot = np.zeros(R, dtype=np.int64)
    idx_chg_tot = np.zeros(R, dtype=np.int64)
    val_chg_tot = np.zeros(R, dtype=np.int64)
    prof_tot = np.zeros(R, dtype=np.int64)
    prof_chg_tot = np.zeros(R, dtype=np.int64)
    l2_lists: List[List[float]] = [[] for _ in range(R)] if (collect_l2 and R > 0) else []

    for oi, ci in enumerate(id_arr.tolist()):
        valid_c = np.flatnonzero(np.asarray(cv[ci, :max_s], dtype=bool))
        for di, dir_id in enumerate((0, 2)):
            cyc_items: List[np.ndarray] = []
            for c in valid_c.tolist():
                st_c = np.asarray(st[ci, c])
                seg_items: List[np.ndarray] = []
                for u, v in _contiguous_runs_for_dir(st_c, dir_id):
                    z = np.asarray(x[ci, c, u:v], dtype=np.float64)
                    idx = np.flatnonzero(np.isfinite(z[:, [0, 1, 4, 5, 6, 7, 8]]).all(axis=1))
                    if split_on_nonfinite:
                        sub_idxs = _split_finite_subruns(idx, min_len=N_BLOCKS)
                    else:
                        if idx.size < N_BLOCKS:
                            continue
                        if np.any(np.diff(idx) > 1):
                            holes += 1
                            hole_pts_total += int(np.sum(np.diff(idx) - 1))
                        sub_idxs = [idx]
                    for sidx in sub_idxs:
                        sub_start = u + int(sidx[0]) if split_on_nonfinite else u
                        sv, pstats = segment_views_audited(z[sidx, 1], z[sidx, 0], ci, c, di, sub_start, seeds)
                        seg_items.append(sv)
                        if R > 0:
                            n_int_tot += pstats["n_int"]
                            exch_tot += pstats["exch"]
                            idx_chg_tot += pstats["idx_chg"]
                            val_chg_tot += pstats["val_chg"]
                            prof_tot += 1
                            prof_chg_tot += pstats["prof_chg"]
                            if collect_l2:
                                for ri in range(R):
                                    l2_lists[ri].append(float(pstats["l2"][ri]))
                if seg_items:
                    counts[oi, di] += len(seg_items)
                    cyc_items.append(np.median(np.stack(seg_items, axis=0), axis=0))
            if cyc_items:
                views[oi, di] = _cycle_agg_med(cyc_items, (N_BLOCKS, 3 + 2 * R)).reshape(3, N_BLOCKS, 3 + 2 * R)

    f = views.reshape(len(id_arr), 48, 3 + 2 * R)
    perm_rows: List[Dict[str, Any]] = []
    for ri, sd in enumerate(seeds):
        ni = int(n_int_tot[ri])
        pt = int(prof_tot[ri])
        l2_med = float(np.median(l2_lists[ri])) if (collect_l2 and l2_lists[ri]) else float("nan")
        l2_p90 = float(np.percentile(l2_lists[ri], 90)) if (collect_l2 and l2_lists[ri]) else float("nan")
        perm_rows.append({
            "seed": int(sd),
            "total_interior_pts": ni,
            "exchangeable_pts": int(exch_tot[ri]),
            "exchangeable_pct": 100.0 * exch_tot[ri] / max(ni, 1),
            "index_changed_pts": int(idx_chg_tot[ri]),
            "index_changed_pct": 100.0 * idx_chg_tot[ri] / max(ni, 1),
            "value_changed_pts": int(val_chg_tot[ri]),
            "value_changed_pct": 100.0 * val_chg_tot[ri] / max(ni, 1),
            "profiles_total": pt,
            "profiles_changed": int(prof_chg_tot[ri]),
            "profiles_changed_pct": 100.0 * prof_chg_tot[ri] / max(pt, 1),
            "profile_l2_median": l2_med,
            "profile_l2_p90": l2_p90,
        })

    return {
        "W": f[:, :, 0],
        "Bsort": f[:, :, 1],
        "Psort": f[:, :, 2],
        "Bpost": np.sort(views[:, :, :, :, 0], axis=-1).reshape(len(id_arr), 48),
        "Wpi": np.moveaxis(f[:, :, 3 : 3 + R], -1, 0) if R > 0 else np.zeros((0, len(id_arr), 48), dtype=np.float64),
        "BsortPi": np.moveaxis(f[:, :, 3 + R :], -1, 0) if R > 0 else np.zeros((0, len(id_arr), 48), dtype=np.float64),
        "internal_holes": int(holes),
        "internal_hole_pts": int(hole_pts_total),
        "segment_counts": counts,
        "perm_audit_rows": perm_rows,
    }


def verify_legacy(v: Dict[str, Any], w2: Dict[str, np.ndarray], ids: Optional[Sequence[int]] = None, tol: float = 1e-10) -> Dict[str, float]:
    """Assert W, Bsort, and all Wpi match legacy W2 feature bundle to tol (float64)."""
    id_arr = np.arange(len(v["W"]), dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)
    diffs: Dict[str, float] = {}
    for key in ("W", "Bsort", "Wpi"):
        ref = np.asarray(w2["W_pi_extras"][:, id_arr] if key == "Wpi" else w2[key + "_extra"][id_arr], dtype=np.float64)
        got = np.asarray(v[key], dtype=np.float64)
        d = float(np.max(np.abs(got - ref))) if ref.size else 0.0
        diffs[key] = d
        np.testing.assert_allclose(got, ref, atol=tol, rtol=0.0)
    return diffs


def audit_iq_eta_mask_coupling(
    wave: Dict[str, np.ndarray],
    *,
    max_s: int = 50,
    build_decoupled: bool = True,
) -> Dict[str, Any]:
    """Check whether finiteness of eta/u_init ever drops points that are finite in i_c/RC.

    If differences exist and build_decoupled=True, build I_extra_no_eta (78d) and Q_extra_no_eta (248d)
    using only finite(i_c, rc) masks, plus B0_extra_no_hole if needed.
    """
    x9_full = wave["x9"]
    st_full = wave["step_id"]
    dt_full = wave["dt_sec"]
    cv_full = wave["cyc_valid"]
    n_cells = x9_full.shape[0]

    pts_total_dir = 0
    pts_i_rc_finite = 0
    pts_all_finite = 0
    pts_dropped_by_eta_or_uinit = 0
    segs_len_changed = 0

    I_dec = np.zeros((n_cells, 78), dtype=np.float64) if build_decoupled else None
    Q_dec = np.zeros((n_cells, 248), dtype=np.float64) if build_decoupled else None

    for ci in range(n_cells):
        x9 = np.asarray(x9_full[ci, :max_s], dtype=np.float64)
        st = np.asarray(st_full[ci, :max_s], dtype=np.int64)
        dt = np.asarray(dt_full[ci, :max_s], dtype=np.float64)
        cv = np.asarray(cv_full[ci, :max_s], dtype=bool)
        v_cycs = np.flatnonzero(cv)
        if v_cycs.size == 0:
            continue

        cyc_chg_frac, cyc_dis_frac, cyc_rst_frac, cyc_npts, cyc_sw, all_dt_log = [], [], [], [], [], []
        dt_gt60_cnt = dt_tot_cnt = 0
        has_chg_any = has_dis_any = has_rst_any = 0.0
        i_unord: List[List[np.ndarray]] = [[], []]
        i_prof: List[List[np.ndarray]] = [[], []]
        q_unord: List[List[np.ndarray]] = [[], []]
        q_prof: List[List[np.ndarray]] = [[], []]

        for c in v_cycs.tolist():
            st_c = st[c]
            vm = st_c < 3
            nv = int(vm.sum())
            if nv == 0:
                continue
            if build_decoupled:
                st_v = st_c[vm]
                n_ch = int((st_v == 0).sum())
                n_rs = int((st_v == 1).sum())
                n_ds = int((st_v == 2).sum())
                cyc_chg_frac.append(n_ch / nv)
                cyc_rst_frac.append(n_rs / nv)
                cyc_dis_frac.append(n_ds / nv)
                cyc_npts.append(float(nv))
                cyc_sw.append(float(np.sum(st_v[1:] != st_v[:-1])) if nv > 1 else 0.0)
                has_chg_any = max(has_chg_any, float(n_ch > 0))
                has_rst_any = max(has_rst_any, float(n_rs > 0))
                has_dis_any = max(has_dis_any, float(n_ds > 0))
                dt_v = np.maximum(dt[c, vm], 0.0)
                all_dt_log.append(np.log1p(dt_v))
                dt_gt60_cnt += int((dt_v > 60.0).sum())
                dt_tot_cnt += nv

            for di_idx, dir_id in enumerate((0, 2)):
                seg_iu, seg_ip, seg_qu, seg_qp = [], [], [], []
                for u, v in _contiguous_runs_for_dir(st_c, dir_id):
                    i_s = x9[c, u:v, 0]
                    eta_s = x9[c, u:v, 1]
                    ui_s = x9[c, u:v, 4]
                    rc_s = x9[c, u:v, 5:9]
                    ok_iq = np.isfinite(i_s) & np.all(np.isfinite(rc_s), axis=1)
                    ok_all = ok_iq & np.isfinite(eta_s) & np.isfinite(ui_s)
                    pts_total_dir += int(v - u)
                    pts_i_rc_finite += int(ok_iq.sum())
                    pts_all_finite += int(ok_all.sum())
                    dropped = int((ok_iq & ~ok_all).sum())
                    if dropped > 0:
                        pts_dropped_by_eta_or_uinit += dropped
                        segs_len_changed += 1
                    if build_decoupled and ok_iq.any():
                        ii = i_s[ok_iq]
                        rr = rc_s[ok_iq]
                        seg_iu.append(_unordered_stats_1d(np.abs(ii)))
                        rq = np.percentile(rr, [10, 50, 90], axis=0)
                        seg_qu.append(np.concatenate([
                            np.mean(rr, axis=0), np.std(rr, axis=0),
                            rq[0], rq[1], rq[2], rr[0], rr[-1],
                        ]))
                        if ii.size >= N_BLOCKS:
                            seg_ip.append(_eight_block_medians(ii))
                            seg_qp.append(_eight_block_medians(rr))
                if build_decoupled and seg_iu:
                    i_unord[di_idx].append(np.median(np.stack(seg_iu, axis=0), axis=0))
                    q_unord[di_idx].append(np.median(np.stack(seg_qu, axis=0), axis=0))
                if build_decoupled and seg_ip:
                    i_prof[di_idx].append(np.median(np.stack(seg_ip, axis=0), axis=0))
                    q_prof[di_idx].append(np.median(np.stack(seg_qp, axis=0), axis=0))

        if build_decoupled and I_dec is not None and Q_dec is not None:
            dt_cat = np.concatenate(all_dt_log) if all_dt_log else np.zeros(1, dtype=np.float64)
            dt_qs = np.percentile(dt_cat, [10, 50, 90])
            I_dec[ci, :12] = np.array([
                float(v_cycs.size) / float(max_s),
                float(np.mean(cyc_chg_frac)) if cyc_chg_frac else 0.0,
                float(np.mean(cyc_rst_frac)) if cyc_rst_frac else 0.0,
                float(np.mean(cyc_dis_frac)) if cyc_dis_frac else 0.0,
                float(np.mean(cyc_npts)) if cyc_npts else 0.0,
                float(np.mean(cyc_sw)) if cyc_sw else 0.0,
                float(dt_qs[0]), float(dt_qs[1]), float(dt_qs[2]),
                float(dt_gt60_cnt) / float(max(dt_tot_cnt, 1)),
                has_chg_any, has_dis_any + 0.5 * has_rst_any,
            ], dtype=np.float64)
            for di_idx in range(2):
                iu_m = np.median(np.stack(i_unord[di_idx], axis=0), axis=0) if i_unord[di_idx] else np.zeros(9)
                ip_m = _cycle_agg_med(i_prof[di_idx], (N_BLOCKS,))
                I_dec[ci, 12 + di_idx * 33 : 12 + (di_idx + 1) * 33] = np.concatenate([iu_m, ip_m])
                qu_m = np.median(np.stack(q_unord[di_idx], axis=0), axis=0) if q_unord[di_idx] else np.zeros(28)
                qp_m = _cycle_agg_med(q_prof[di_idx], (N_BLOCKS, 4))
                Q_dec[ci, di_idx * 124 : (di_idx + 1) * 124] = np.concatenate([qu_m, qp_m])

    out: Dict[str, Any] = {
        "pts_total_dir": int(pts_total_dir),
        "pts_i_rc_finite": int(pts_i_rc_finite),
        "pts_all_finite": int(pts_all_finite),
        "pts_dropped_by_eta_or_uinit": int(pts_dropped_by_eta_or_uinit),
        "segs_len_changed": int(segs_len_changed),
        "has_coupling": bool(pts_dropped_by_eta_or_uinit > 0),
    }
    if build_decoupled and pts_dropped_by_eta_or_uinit > 0:
        out["I_extra_no_eta"] = I_dec
        out["Q_extra_no_eta"] = Q_dec
    return out


def build_b0_no_hole(wave: Dict[str, np.ndarray], *, max_s: int = 50) -> np.ndarray:
    """Rebuild B0_extra (87d) splitting runs at non-finite points so no holes are bridged."""
    x9_full = wave["x9"]
    st_full = wave["step_id"]
    cv_full = wave["cyc_valid"]
    uv_full = wave["u_init_valid"]
    n_cells = x9_full.shape[0]
    B0_out = np.zeros((n_cells, 87), dtype=np.float64)

    for ci in range(n_cells):
        x9 = np.asarray(x9_full[ci, :max_s], dtype=np.float64)
        st = np.asarray(st_full[ci, :max_s], dtype=np.int64)
        cv = np.asarray(cv_full[ci, :max_s], dtype=bool)
        B0_out[ci, 0] = float(bool(uv_full[ci]))
        v_cycs = np.flatnonzero(cv)
        if v_cycs.size == 0:
            continue
        eta_unord: List[List[np.ndarray]] = [[], []]
        uinit_unord: List[List[np.ndarray]] = [[], []]
        eta_bin_vals: List[List[np.ndarray]] = [[], []]
        eta_bin_abso: List[List[np.ndarray]] = [[], []]
        for c in v_cycs.tolist():
            st_c = st[c]
            for di_idx, dir_id in enumerate((0, 2)):
                seg_eu, seg_uu = [], []
                for u, v in _contiguous_runs_for_dir(st_c, dir_id):
                    z = x9[c, u:v]
                    idx = np.flatnonzero(np.isfinite(z[:, [0, 1, 4, 5, 6, 7, 8]]).all(axis=1))
                    for sidx in _split_finite_subruns(idx, min_len=1):
                        zs = z[sidx]
                        seg_eu.append(_unordered_stats_1d(zs[:, 1]))
                        seg_uu.append(_unordered_stats_1d(zs[:, 4]))
                        eta_bin_vals[di_idx].append(zs[:, 1])
                        eta_bin_abso[di_idx].append(np.abs(zs[:, 0]))
                if seg_eu:
                    eta_unord[di_idx].append(np.median(np.stack(seg_eu, axis=0), axis=0))
                    uinit_unord[di_idx].append(np.median(np.stack(seg_uu, axis=0), axis=0))
        for di_idx in range(2):
            eu_m = np.median(np.stack(eta_unord[di_idx], axis=0), axis=0) if eta_unord[di_idx] else np.zeros(9)
            uu_m = np.median(np.stack(uinit_unord[di_idx], axis=0), axis=0) if uinit_unord[di_idx] else np.zeros(9)
            eb_v = _bin_eta_stats(np.concatenate(eta_bin_vals[di_idx]), np.concatenate(eta_bin_abso[di_idx])) if eta_bin_vals[di_idx] else np.zeros(25)
            B0_out[ci, 1 + di_idx * 43 : 1 + (di_idx + 1) * 43] = np.concatenate([eu_m, uu_m, eb_v])
    return B0_out


def decompose_all_pairs(
    groups: Sequence[Any],
    counts_close: Sequence[int],
    counts_other: Sequence[int],
    gain_close: Sequence[float],
    gain_other: Sequence[float],
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Exact group-equal All decomposition into Near + Other contributions (gain = ctrl - cand)."""
    g, a, b, x, y = map(np.asarray, (groups, counts_close, counts_other, gain_close, gain_other))
    assert g.ndim == 1 and len(g) > 0 and g.shape == a.shape == b.shape == x.shape == y.shape
    assert len(np.unique(g)) == len(g) and (a >= 0).all() and (b >= 0).all() and (a + b > 0).all()
    assert np.isfinite(x[a > 0]).all() and np.isfinite(y[b > 0]).all()
    ca = np.where(a > 0, x, 0.0) * a / (a + b)
    cb = np.where(b > 0, y, 0.0) * b / (a + b)
    all_gain = float((ca + cb).mean())
    close_contrib = float(ca.mean())
    other_contrib = float(cb.mean())
    assert abs((close_contrib + other_contrib) - all_gain) < tol
    return {
        "all_gain": all_gain,
        "close_contrib": close_contrib,
        "other_contrib": other_contrib,
        "per_group": ca + cb,
        "close_by_group": ca,
        "other_by_group": cb,
        "pair_eq_gain": float(np.average(ca + cb, weights=a + b)),
    }
