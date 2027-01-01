"""Purely causal c<=50 W2 waveform feature builder (ZERO label access!).

Builds modular feature blocks strictly from V5b train.pt['wave'] tensors sliced to c<=50:
  - x9 channels: [0: i_c, 1: eta, 2: z, 3: q_over_qnom, 4: u_init_k, 5..8: q1..q4 (RC)]
  - step_id: 0=chg, 1=rest, 2=dis, 3=pad
  - dt_sec: summary stats only (never used for physical time fitting!)
Blocks produced:
  - I_extra     : current/protocol/sampling summary + ordered 8-block i_c profiles
  - Q_extra     : 4-scale RC unordered stats + ordered 8-block RC profiles
  - B0_extra    : unordered eta & u_init stats + |i_c|-binned eta distributions
  - W_extra     : 8-block mean-centered ordered eta profiles (chg/dis x first3/last3/all) = 48d
  - Bsort_extra : sorted 8-block mean-centered eta profiles (same 48d)
  - W_pi_extras : 20 repeats permuting interior eta strictly within (cell, cycle, seg, |i_c| bin)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ABS_I_BINS: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 1e6)
W_PI_SEEDS: Tuple[int, ...] = tuple(range(73001, 73021))
N_BLOCKS = 8
MAX_S = 50


def _contiguous_runs_for_dir(st_c: np.ndarray, dir_id: int) -> List[Tuple[int, int]]:
    """Return [start, end) slices of contiguous runs with step_id == dir_id (min len >= 1)."""
    mask = (st_c == dir_id)
    if not mask.any():
        return []
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return [(int(u), int(v)) for u, v in zip(starts, ends)]


def _eight_block_medians(arr: np.ndarray) -> np.ndarray:
    """Split [L, ...] (L >= 8) into 8 non-empty relative-position blocks, return [8, ...] medians."""
    L = arr.shape[0]
    assert L >= N_BLOCKS
    edges = np.linspace(0, L, N_BLOCKS + 1, dtype=np.int64)
    # Ensure strictly non-empty blocks
    for b in range(N_BLOCKS):
        if edges[b + 1] <= edges[b]:
            edges[b + 1] = edges[b] + 1
    edges[-1] = L
    out = [np.median(arr[edges[b] : edges[b + 1]], axis=0) for b in range(N_BLOCKS)]
    return np.stack(out, axis=0)


def _unordered_stats_1d(vals: np.ndarray) -> np.ndarray:
    """[mean, std, p10, p25, p50, p75, p90, first, last] -> 9d."""
    if vals.size == 0:
        return np.zeros(9, dtype=np.float64)
    qs = np.percentile(vals, [10, 25, 50, 75, 90])
    return np.array([
        float(np.mean(vals)),
        float(np.std(vals)),
        float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]),
        float(vals[0]),
        float(vals[-1]),
    ], dtype=np.float64)


def _cycle_agg_med(items: List[np.ndarray], shape: Tuple[int, ...]) -> np.ndarray:
    """Return concatenated [first-3 median, last-3 median, all median] flattened."""
    if not items:
        return np.zeros(3 * int(np.prod(shape)), dtype=np.float64)
    arr = np.stack(items, axis=0)
    f3 = np.median(arr[: min(3, arr.shape[0])], axis=0)
    l3 = np.median(arr[max(0, arr.shape[0] - 3) :], axis=0)
    al = np.median(arr, axis=0)
    return np.concatenate([f3.ravel(), l3.ravel(), al.ravel()])


def _bin_eta_stats(eta_vals: np.ndarray, abs_i_vals: np.ndarray) -> np.ndarray:
    """5 |i_c| bins x [has, frac, mean, std, p50] -> 25d (strictly unordered)."""
    n_tot = max(int(eta_vals.size), 1)
    out = np.zeros(5 * 5, dtype=np.float64)
    for bi in range(5):
        lo, hi = ABS_I_BINS[bi], ABS_I_BINS[bi + 1]
        m = (abs_i_vals >= lo) & (abs_i_vals < hi)
        if m.any():
            ev = eta_vals[m]
            out[bi * 5 : (bi + 1) * 5] = [1.0, float(m.sum()) / float(n_tot), float(np.mean(ev)), float(np.std(ev)), float(np.median(ev))]
    return out


def _permute_eta_within_seg_bins(
    eta_seg: np.ndarray,
    abs_i_seg: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """Permute interior eta strictly within same |i_c| bin, keeping endpoints [0] and [-1] fixed."""
    L = int(eta_seg.size)
    out = eta_seg.copy()
    if L <= 3:
        return out, 0
    exchanged = 0
    interior = np.arange(1, L - 1)
    b_ids = np.digitize(abs_i_seg[interior], ABS_I_BINS[1:-1], right=False)
    for bi in range(5):
        loc = interior[b_ids == bi]
        if loc.size >= 2:
            out[loc] = eta_seg[rng.permutation(loc)]
            exchanged += int(loc.size)
    return out, exchanged


def build_w2_wave_blocks(
    wave: Dict[str, np.ndarray],
    *,
    max_s: int = MAX_S,
    run_w_pi: bool = True,
    run_cross_cycle_mid_shuffle: bool = True,
    run_causal_check: bool = True,
    subset_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Extract I, Q, B0, Bsort, W, and W_pi(20) strictly from wave[:, :max_s] (NO LABELS)."""
    x9_full = wave["x9"]
    st_full = wave["step_id"]
    dt_full = wave["dt_sec"]
    cv_full = wave["cyc_valid"]
    uv_full = wave["u_init_valid"]

    idx_list = list(range(x9_full.shape[0])) if subset_indices is None else list(subset_indices)
    n_out = len(idx_list)

    # Fixed dimensions:
    # I_extra:
    #   global cycle/sampling summary: 12d
    #   per dir (chg=0, dis=2): unord |i|(9) + ordered i_c 8-blk (3*8=24) = 33d -> 66d
    #   Total I_extra = 78d
    # Q_extra:
    #   per dir (2) x 4 RC: unord mean/std/p10/p50/p90/first/last (7*4=28) + ordered 8-blk (3*8*4=96) = 124d -> 248d
    # B0_extra:
    #   u_init_valid(1) + per dir (2): eta_unord(9) + uinit_unord(9) + |i|-bin eta(25) = 43d -> 87d
    # W_extra / Bsort_extra:
    #   per dir (2) x 3 (first3/last3/all) x 8 = 48d
    I_extra = np.zeros((n_out, 78), dtype=np.float64)
    Q_extra = np.zeros((n_out, 248), dtype=np.float64)
    B0_extra = np.zeros((n_out, 87), dtype=np.float64)
    W_extra = np.zeros((n_out, 48), dtype=np.float64)
    Bsort_extra = np.zeros((n_out, 48), dtype=np.float64)
    W_pi_extras = np.zeros((len(W_PI_SEEDS), n_out, 48), dtype=np.float64) if run_w_pi else np.zeros((0, n_out, 48), dtype=np.float64)
    W_mid_shuf = np.zeros((n_out, 48), dtype=np.float64) if run_cross_cycle_mid_shuffle else np.zeros((0, 48), dtype=np.float64)

    n_total_int_pts = 0
    n_exchanged_pts = 0
    n_profiles_tot = 0
    n_profiles_changed = 0
    prof_l2_diffs: List[float] = []

    for oi, ci in enumerate(idx_list):
        x9 = np.asarray(x9_full[ci, :max_s], dtype=np.float64)   # [50, 192, 9]
        st = np.asarray(st_full[ci, :max_s], dtype=np.int64)     # [50, 192]
        dt = np.asarray(dt_full[ci, :max_s], dtype=np.float64)   # [50, 192]
        cv = np.asarray(cv_full[ci, :max_s], dtype=bool)         # [50]
        uv = bool(uv_full[ci])

        # Global sampling/protocol summary (12d)
        v_cycs = np.flatnonzero(cv)
        if v_cycs.size == 0:
            B0_extra[oi, 0] = float(uv)
            continue

        cyc_chg_frac, cyc_dis_frac, cyc_rst_frac, cyc_npts, cyc_sw = [], [], [], [], []
        all_dt_log = []
        dt_gt60_cnt = 0
        dt_tot_cnt = 0
        has_chg_any = 0.0
        has_dis_any = 0.0
        has_rst_any = 0.0

        # Per-direction accumulators
        i_unord: List[List[np.ndarray]] = [[], []]
        i_prof: List[List[np.ndarray]] = [[], []]
        q_unord: List[List[np.ndarray]] = [[], []]
        q_prof: List[List[np.ndarray]] = [[], []]
        eta_unord: List[List[np.ndarray]] = [[], []]
        uinit_unord: List[List[np.ndarray]] = [[], []]
        eta_bin_vals: List[List[np.ndarray]] = [[], []]
        eta_bin_abso: List[List[np.ndarray]] = [[], []]
        w_prof_dir: List[List[np.ndarray]] = [[], []]
        bsort_dir: List[List[np.ndarray]] = [[], []]
        wpi_prof_dir: List[List[List[np.ndarray]]] = [[[] for _ in range(len(W_PI_SEEDS))], [[] for _ in range(len(W_PI_SEEDS))]] if run_w_pi else []

        # Track cycle-level ordered segment info for pi stats
        for c in v_cycs:
            st_c = st[c]
            vm = (st_c < 3)
            nv = int(vm.sum())
            if nv == 0:
                continue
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
                runs = _contiguous_runs_for_dir(st_c, dir_id)
                seg_ip, seg_qu, seg_qp, seg_iu, seg_eu, seg_uu = [], [], [], [], [], []
                seg_wp, seg_bs = [], []
                seg_wpi = [[] for _ in range(len(W_PI_SEEDS))] if run_w_pi else []
                for u, v in runs:
                    i_s = x9[c, u:v, 0]
                    eta_s = x9[c, u:v, 1]
                    ui_s = x9[c, u:v, 4]
                    rc_s = x9[c, u:v, 5:9]
                    ok = np.isfinite(i_s) & np.isfinite(eta_s) & np.isfinite(ui_s) & np.all(np.isfinite(rc_s), axis=1)
                    if not ok.any():
                        continue
                    i_s, eta_s, ui_s, rc_s = i_s[ok], eta_s[ok], ui_s[ok], rc_s[ok]
                    ai_s = np.abs(i_s)
                    seg_iu.append(_unordered_stats_1d(ai_s))
                    seg_eu.append(_unordered_stats_1d(eta_s))
                    seg_uu.append(_unordered_stats_1d(ui_s))
                    eta_bin_vals[di_idx].append(eta_s)
                    eta_bin_abso[di_idx].append(ai_s)
                    # RC unordered: [mean, std, p10, p50, p90, first, last] per channel -> 28d
                    rq = np.percentile(rc_s, [10, 50, 90], axis=0)
                    seg_qu.append(np.concatenate([
                        np.mean(rc_s, axis=0), np.std(rc_s, axis=0),
                        rq[0], rq[1], rq[2], rc_s[0], rc_s[-1],
                    ]))
                    if i_s.size >= N_BLOCKS:
                        ip_b = _eight_block_medians(i_s)
                        seg_ip.append(ip_b)
                        qp_b = _eight_block_medians(rc_s)
                        seg_qp.append(qp_b)
                        wp_b = _eight_block_medians(eta_s) - float(np.mean(eta_s))
                        seg_wp.append(wp_b)
                        seg_bs.append(np.sort(wp_b))
                        if run_w_pi:
                            n_int = max(int(eta_s.size) - 2, 0)
                            n_total_int_pts += n_int
                            for si_p, sd in enumerate(W_PI_SEEDS):
                                rng_p = np.random.default_rng([sd, ci, int(c), di_idx, u])
                                eta_pi, n_ex = _permute_eta_within_seg_bins(eta_s, ai_s, rng_p)
                                if si_p == 0:
                                    n_exchanged_pts += n_ex
                                wp_pi = _eight_block_medians(eta_pi) - float(np.mean(eta_pi))
                                seg_wpi[si_p].append(wp_pi)
                                if si_p == 0:
                                    n_profiles_tot += 1
                                    d_l2 = float(np.linalg.norm(wp_pi - wp_b))
                                    prof_l2_diffs.append(d_l2)
                                    if d_l2 > 1e-10:
                                        n_profiles_changed += 1

                if seg_iu:
                    i_unord[di_idx].append(np.median(np.stack(seg_iu, axis=0), axis=0))
                    eta_unord[di_idx].append(np.median(np.stack(seg_eu, axis=0), axis=0))
                    uinit_unord[di_idx].append(np.median(np.stack(seg_uu, axis=0), axis=0))
                    q_unord[di_idx].append(np.median(np.stack(seg_qu, axis=0), axis=0))
                if seg_ip:
                    i_prof[di_idx].append(np.median(np.stack(seg_ip, axis=0), axis=0))
                    q_prof[di_idx].append(np.median(np.stack(seg_qp, axis=0), axis=0))
                    w_prof_dir[di_idx].append(np.median(np.stack(seg_wp, axis=0), axis=0))
                    bsort_dir[di_idx].append(np.median(np.stack(seg_bs, axis=0), axis=0))
                    if run_w_pi:
                        for si_p in range(len(W_PI_SEEDS)):
                            wpi_prof_dir[di_idx][si_p].append(np.median(np.stack(seg_wpi[si_p], axis=0), axis=0))

        dt_cat = np.concatenate(all_dt_log) if all_dt_log else np.zeros(1, dtype=np.float64)
        dt_qs = np.percentile(dt_cat, [10, 50, 90])
        I_extra[oi, :12] = np.array([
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

        B0_extra[oi, 0] = float(uv)
        for di_idx in range(2):
            iu_m = np.median(np.stack(i_unord[di_idx], axis=0), axis=0) if i_unord[di_idx] else np.zeros(9)
            ip_m = _cycle_agg_med(i_prof[di_idx], (N_BLOCKS,))
            I_extra[oi, 12 + di_idx * 33 : 12 + (di_idx + 1) * 33] = np.concatenate([iu_m, ip_m])

            qu_m = np.median(np.stack(q_unord[di_idx], axis=0), axis=0) if q_unord[di_idx] else np.zeros(28)
            qp_m = _cycle_agg_med(q_prof[di_idx], (N_BLOCKS, 4))
            Q_extra[oi, di_idx * 124 : (di_idx + 1) * 124] = np.concatenate([qu_m, qp_m])

            eu_m = np.median(np.stack(eta_unord[di_idx], axis=0), axis=0) if eta_unord[di_idx] else np.zeros(9)
            uu_m = np.median(np.stack(uinit_unord[di_idx], axis=0), axis=0) if uinit_unord[di_idx] else np.zeros(9)
            eb_v = _bin_eta_stats(np.concatenate(eta_bin_vals[di_idx]), np.concatenate(eta_bin_abso[di_idx])) if eta_bin_vals[di_idx] else np.zeros(25)
            B0_extra[oi, 1 + di_idx * 43 : 1 + (di_idx + 1) * 43] = np.concatenate([eu_m, uu_m, eb_v])

            W_extra[oi, di_idx * 24 : (di_idx + 1) * 24] = _cycle_agg_med(w_prof_dir[di_idx], (N_BLOCKS,))
            Bsort_extra[oi, di_idx * 24 : (di_idx + 1) * 24] = _cycle_agg_med(bsort_dir[di_idx], (N_BLOCKS,))
            if run_w_pi:
                for si_p in range(len(W_PI_SEEDS)):
                    W_pi_extras[si_p, oi, di_idx * 24 : (di_idx + 1) * 24] = _cycle_agg_med(wpi_prof_dir[di_idx][si_p], (N_BLOCKS,))
            if run_cross_cycle_mid_shuffle:
                lst = w_prof_dir[di_idx]
                if len(lst) > 6:
                    rng_m = np.random.default_rng([73999, ci, di_idx])
                    mid = rng_m.permutation(np.arange(3, len(lst) - 3))
                    lst_sh = lst[:3] + [lst[m] for m in mid] + lst[-3:]
                else:
                    lst_sh = lst
                W_mid_shuf[oi, di_idx * 24 : (di_idx + 1) * 24] = _cycle_agg_med(lst_sh, (N_BLOCKS,))

    # Causal check: perturb c >= 50 (index >= 50) if array has >50 cycles
    max_causal_diff = 0.0
    if run_causal_check and x9_full.shape[1] > max_s and subset_indices is None:
        w_pert = {
            "x9": x9_full.copy(),
            "step_id": st_full.copy(),
            "dt_sec": dt_full.copy(),
            "cyc_valid": cv_full.copy(),
            "u_init_valid": uv_full.copy(),
        }
        n_chk = min(6, x9_full.shape[0])
        w_pert["x9"][:n_chk, max_s:] = w_pert["x9"][:n_chk, max_s:] * 100.0 + 9.0
        w_pert["dt_sec"][:n_chk, max_s:] = 9999.0
        r_p = build_w2_wave_blocks(w_pert, max_s=max_s, run_w_pi=True, run_cross_cycle_mid_shuffle=False, run_causal_check=False, subset_indices=list(range(n_chk)))
        for k, base_a in (("I_extra", I_extra), ("Q_extra", Q_extra), ("B0_extra", B0_extra), ("W_extra", W_extra), ("Bsort_extra", Bsort_extra)):
            max_causal_diff = max(max_causal_diff, float(np.max(np.abs(r_p[k] - base_a[:n_chk]))))
        max_causal_diff = max(max_causal_diff, float(np.max(np.abs(r_p["W_pi_extras"] - W_pi_extras[:, :n_chk]))))
        assert max_causal_diff == 0.0, f"W2 c>50 perturbation failed: {max_causal_diff}"

    mid_shuf_diff = float(np.max(np.abs(W_mid_shuf - W_extra))) if run_cross_cycle_mid_shuffle else float("nan")
    return {
        "I_extra": I_extra,
        "Q_extra": Q_extra,
        "B0_extra": B0_extra,
        "W_extra": W_extra,
        "Bsort_extra": Bsort_extra,
        "W_pi_extras": W_pi_extras,
        "diagnostics": {
            "max_causal_diff_c_gt_50": max_causal_diff,
            "w_pi_n_repeats": len(W_PI_SEEDS) if run_w_pi else 0,
            "w_pi_total_interior_pts": n_total_int_pts,
            "w_pi_exchanged_pts": n_exchanged_pts,
            "w_pi_exchanged_pct": round(100.0 * n_exchanged_pts / max(n_total_int_pts, 1), 3),
            "w_pi_profiles_total": n_profiles_tot,
            "w_pi_profiles_changed": n_profiles_changed,
            "w_pi_profiles_changed_pct": round(100.0 * n_profiles_changed / max(n_profiles_tot, 1), 3),
            "w_pi_profile_l2_median": float(np.median(prof_l2_diffs)) if prof_l2_diffs else 0.0,
            "w_pi_profile_l2_p90": float(np.percentile(prof_l2_diffs, 90)) if prof_l2_diffs else 0.0,
            "cross_cycle_mid_shuffle_max_abs_diff": mid_shuf_diff,
            "cross_cycle_order_note": (
                "MATHEMATICALLY_INVARIANT (first-3/last-3/all medians unchanged under middle-cycle permutation)"
                if (run_cross_cycle_mid_shuffle and mid_shuf_diff < 1e-12)
                else "SENSITIVE"
            ),
        },
    }
