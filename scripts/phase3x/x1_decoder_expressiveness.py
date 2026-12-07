"""X1: CPU Compact Decoder Expressiveness Audit (zero training).

Projects BOTH frozen B1 trajectories and true future SOH trajectories onto B3's
fixed 36-knot piecewise-linear interpolation matrix M_B3 [36, 5000] under
identical hat_a_S anchors, legal label intervals, and forecast horizons.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3_0.basis_oracle import HORIZON_BUCKETS
from scripts.phase3_1.decoders import (
    B3_KNOTS_36,
    B3CompactKnotDecoder,
    Direct131Decoder,
    build_piecewise_linear_interp_matrix,
)

P31_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_1_ckpts"
OUT_DIR = REPO_ROOT / "reports" / "phase3x"


def build_b3_interp_matrix_fp64() -> np.ndarray:
    """Return B3 fixed [36, 5000] interpolation matrix in FP64."""
    return build_piecewise_linear_interp_matrix(B3_KNOTS_36, MAX_TARGET_LEN, zero_end_at=None).numpy().astype(np.float64)


def solve_knot_projection_multi_rhs(
    M_full: np.ndarray,
    h_idx_zero_based: np.ndarray,
    rhs_matrix: np.ndarray,
    *,
    cond_thresh: float = 1e7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project one or more target vectors [n_pts, R] onto active columns of M_full [36, 5000].

    Uses symmetric-PSD Cholesky/solve when well-conditioned and falls back cleanly to
    direct SVD-based `np.linalg.lstsq(M_act.T, rhs_matrix)` otherwise.
    Returns (knots_36 [36, R], reconstructed_vals [n_pts, R]).
    """
    assert rhs_matrix.ndim == 2
    n_knots = M_full.shape[0]
    n_rhs = rhs_matrix.shape[1]
    if len(h_idx_zero_based) == 0:
        return np.zeros((n_knots, n_rhs), dtype=np.float64), np.zeros((0, n_rhs), dtype=np.float64)

    M_sub = M_full[:, h_idx_zero_based]  # [36, n_pts]
    act = M_sub.sum(axis=1) > 1e-12
    knots = np.zeros((n_knots, n_rhs), dtype=np.float64)
    if not np.any(act):
        return knots, np.zeros_like(rhs_matrix)

    M_act = M_sub[act]  # [k_act, n_pts]
    k_act_n, n_pts = M_act.shape
    if n_pts >= k_act_n:
        G = M_act @ M_act.T
        eigs = np.linalg.eigvalsh(G)
        if eigs[0] > 0.0 and (eigs[-1] / eigs[0]) < cond_thresh:
            k_act = np.linalg.solve(G, M_act @ rhs_matrix)
        else:
            k_act, _, _, _ = np.linalg.lstsq(M_act.T, rhs_matrix, rcond=1e-12)
    else:
        k_act, _, _, _ = np.linalg.lstsq(M_act.T, rhs_matrix, rcond=1e-12)

    knots[act] = k_act
    recon = M_act.T @ k_act  # [n_pts, R]
    return knots, recon


def _evaluate_protocol_x1(
    p2b_cpu: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    b1_deltas: Dict[int, np.ndarray],  # [183, 100, 5000]
    b3_deltas: Dict[int, np.ndarray],  # [183, 100, 5000]
    M_B3: np.ndarray,
    cutoffs: Tuple[int, ...],
    protocol_name: str,
) -> Dict[str, Any]:
    """Vectorized multi-arm X1 evaluator (identical masks, anchors, and horizon buckets)."""
    va = p2b_cpu["val"]
    y_all = va["soh_target"].numpy().astype(np.float64)    # [183, 5000]
    lv_all = va["soh_label_valid"].numpy()                # [183, 5000]
    eol_all = va["eol_cycle_number"].numpy()              # [183]
    n_val = len(va["file_name"])

    # 10 arm-seed combinations evaluated simultaneously as columns [n_pts, 10]
    slots: List[Tuple[int, str]] = []
    for sd in (42, 2024):
        for arm in ("B1", "B1_proj_36", "B3", "True_Oracle_36_hatA", "True_Oracle_36_trueY"):
            slots.append((sd, arm))
    n_slots = len(slots)  # 10; col 4 & 9 are True_Oracle_36_trueY

    # Overall accumulators [n_slots]
    ov_nm = np.zeros(n_slots, dtype=np.int64)
    ov_sq = np.zeros(n_slots, dtype=np.float64)
    ov_abs = np.zeros(n_slots, dtype=np.float64)
    ov_ape = np.zeros(n_slots, dtype=np.float64)
    ov_ape_pts = np.zeros(n_slots, dtype=np.int64)
    ov_nmdec = np.zeros(n_slots, dtype=np.int64)
    ov_anc_sq = np.zeros(n_slots, dtype=np.float64)
    ov_chg_sq = np.zeros(n_slots, dtype=np.float64)

    # Per-cell accumulators [n_val, n_slots]
    c_ape = np.zeros((n_val, n_slots), dtype=np.float64)
    c_ape_pts = np.zeros((n_val, n_slots), dtype=np.int64)
    c_chgsq = np.zeros((n_val, n_slots), dtype=np.float64)
    c_nmdec = np.zeros((n_val, n_slots), dtype=np.int64)

    # Per-horizon accumulators [n_horizons, n_slots]
    n_hz = len(HORIZON_BUCKETS)
    hz_nm = np.zeros((n_hz, n_slots), dtype=np.int64)
    hz_sq = np.zeros((n_hz, n_slots), dtype=np.float64)
    hz_abs = np.zeros((n_hz, n_slots), dtype=np.float64)
    hz_ape = np.zeros((n_hz, n_slots), dtype=np.float64)
    hz_ape_pts = np.zeros((n_hz, n_slots), dtype=np.int64)
    hz_nmdec = np.zeros((n_hz, n_slots), dtype=np.int64)
    hz_chgsq = np.zeros((n_hz, n_slots), dtype=np.float64)

    # Pure projection error B1_proj_36 vs B1 (for seeds 42 and 2024)
    proj_stats = {
        42: {"n": 0, "sq": 0.0, "abs": 0.0, "ape": 0.0, "ape_pts": 0, "max_abs": 0.0, "h_sq": np.zeros(n_hz), "h_n": np.zeros(n_hz, dtype=np.int64), "h_max": np.zeros(n_hz)},
        2024: {"n": 0, "sq": 0.0, "abs": 0.0, "ape": 0.0, "ape_pts": 0, "max_abs": 0.0, "h_sq": np.zeros(n_hz), "h_n": np.zeros(n_hz, dtype=np.int64), "h_max": np.zeros(n_hz)},
    }

    hat_42 = feats_by_seed[42]["val_hat_a_S"].numpy().astype(np.float64)
    hat_2024 = feats_by_seed[2024]["val_hat_a_S"].numpy().astype(np.float64)
    h_bounds = [(lo, hi) for _, lo, hi in HORIZON_BUCKETS]

    max_solver_diff = 0.0
    solver_checks = 0
    non_ty_mask = np.array([a != "True_Oracle_36_trueY" for _, a in slots], dtype=bool)

    for i in range(n_val):
        eol_i = int(eol_all[i])
        lv_i = lv_all[i]
        y_i = y_all[i]
        valid_c = np.nonzero(lv_i[:eol_i])[0] + 1  # sorted strictly ascending

        for s in cutoffs:
            pos0 = int(np.searchsorted(valid_c, s, side="right"))
            fut_c = valid_c[pos0:]
            n_pts = len(fut_c)
            if n_pts == 0:
                continue
            h_vals = fut_c - s
            h_idx = h_vals - 1
            y_f = y_i[fut_c - 1]
            am = y_f > 0.01
            n_am = int(am.sum())
            s_valid = bool(lv_i[s - 1])
            y_S = float(y_i[s - 1]) if s_valid else 0.0

            ha_42 = float(hat_42[i, s - 1])
            ha_2024 = float(hat_2024[i, s - 1])

            d_b1_42 = b1_deltas[42][i, s - 1, h_idx].astype(np.float64)
            d_b1_2024 = b1_deltas[2024][i, s - 1, h_idx].astype(np.float64)
            d_b3_42 = b3_deltas[42][i, s - 1, h_idx].astype(np.float64)
            d_b3_2024 = b3_deltas[2024][i, s - 1, h_idx].astype(np.float64)

            rhs_cols = [d_b1_42, d_b1_2024, y_f - ha_42, y_f - ha_2024]
            if s_valid:
                rhs_cols.append(y_f - y_S)
            rhs_mat = np.stack(rhs_cols, axis=1)
            _, recon = solve_knot_projection_multi_rhs(M_B3, h_idx, rhs_mat)

            if solver_checks < 50:
                M_sub = M_B3[:, h_idx]
                act = M_sub.sum(axis=1) > 1e-12
                k_dir, _, _, _ = np.linalg.lstsq(M_sub[act].T, rhs_mat, rcond=1e-12)
                recon_dir = M_sub[act].T @ k_dir
                max_solver_diff = max(max_solver_diff, float(np.max(np.abs(recon - recon_dir))))
                solver_checks += 1

            p_ty = (y_S + recon[:, 4]) if s_valid else np.zeros(n_pts, dtype=np.float64)
            P = np.column_stack([
                ha_42 + d_b1_42,
                ha_42 + recon[:, 0],
                ha_42 + d_b3_42,
                ha_42 + recon[:, 2],
                p_ty,
                ha_2024 + d_b1_2024,
                ha_2024 + recon[:, 1],
                ha_2024 + d_b3_2024,
                ha_2024 + recon[:, 3],
                p_ty,
            ])  # [n_pts, 10]
            e_anc_vec = np.array([
                ha_42 - y_S, ha_42 - y_S, ha_42 - y_S, ha_42 - y_S, 0.0,
                ha_2024 - y_S, ha_2024 - y_S, ha_2024 - y_S, ha_2024 - y_S, 0.0,
            ], dtype=np.float64)

            err = P - y_f[:, None]
            err_sq = err * err
            err_abs = np.abs(err)

            slot_active = np.ones(n_slots, dtype=bool) if s_valid else non_ty_mask
            ov_nm[slot_active] += n_pts
            ov_sq[slot_active] += np.sum(err_sq[:, slot_active], axis=0)
            ov_abs[slot_active] += np.sum(err_abs[:, slot_active], axis=0)

            if n_am > 0:
                ape_cols = np.sum(err_abs[am] / y_f[am, None], axis=0)
                ov_ape[slot_active] += ape_cols[slot_active]
                ov_ape_pts[slot_active] += n_am
                c_ape[i, slot_active] += ape_cols[slot_active]
                c_ape_pts[i, slot_active] += n_am

            if s_valid:
                e_chg = err - e_anc_vec[None, :]
                chg_sq = np.sum(e_chg * e_chg, axis=0)
                ov_nmdec += n_pts
                ov_anc_sq += n_pts * (e_anc_vec * e_anc_vec)
                ov_chg_sq += chg_sq
                c_chgsq[i] += chg_sq
                c_nmdec[i] += n_pts
            else:
                e_chg = None

            # Horizon buckets via O(log N) searchsorted on sorted h_vals
            for hj, (lo_h, hi_h) in enumerate(h_bounds):
                a_ix = int(np.searchsorted(h_vals, lo_h, side="left"))
                b_ix = int(np.searchsorted(h_vals, hi_h, side="right"))
                cnt_h = b_ix - a_ix
                if cnt_h <= 0:
                    continue
                hz_nm[hj, slot_active] += cnt_h
                hz_sq[hj, slot_active] += np.sum(err_sq[a_ix:b_ix, slot_active], axis=0)
                hz_abs[hj, slot_active] += np.sum(err_abs[a_ix:b_ix, slot_active], axis=0)
                if n_am > 0:
                    am_h = am[a_ix:b_ix]
                    if np.any(am_h):
                        hz_ape[hj, slot_active] += np.sum(err_abs[a_ix:b_ix][am_h][:, slot_active] / y_f[a_ix:b_ix][am_h, None], axis=0)
                        hz_ape_pts[hj, slot_active] += int(am_h.sum())
                if s_valid and e_chg is not None:
                    hz_nmdec[hj] += cnt_h
                    hz_chgsq[hj] += np.sum(e_chg[a_ix:b_ix] ** 2, axis=0)

            # Pure B1_proj_36 vs B1 discrepancy
            for sd, col_p, col_r in ((42, 1, 0), (2024, 6, 5)):
                ps = proj_stats[sd]
                pd = P[:, col_p] - P[:, col_r]
                b1r = P[:, col_r]
                ps["n"] += n_pts
                ps["sq"] += float(np.dot(pd, pd))
                ps["abs"] += float(np.sum(np.abs(pd)))
                ps["max_abs"] = max(ps["max_abs"], float(np.max(np.abs(pd))))
                ab1 = np.abs(b1r) > 0.01
                if np.any(ab1):
                    ps["ape"] += float(np.sum(np.abs(pd[ab1]) / np.abs(b1r[ab1])))
                    ps["ape_pts"] += int(ab1.sum())
                for hj, (lo_h, hi_h) in enumerate(h_bounds):
                    a_ix = int(np.searchsorted(h_vals, lo_h, side="left"))
                    b_ix = int(np.searchsorted(h_vals, hi_h, side="right"))
                    if b_ix > a_ix:
                        pdh = pd[a_ix:b_ix]
                        ps["h_n"][hj] += (b_ix - a_ix)
                        ps["h_sq"][hj] += float(np.dot(pdh, pdh))
                        ps["h_max"][hj] = max(ps["h_max"][hj], float(np.max(np.abs(pdh))))

    results: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for k_idx, (sd, arm) in enumerate(slots):
        nm = max(int(ov_nm[k_idx]), 1)
        nd = max(int(ov_nmdec[k_idx]), 1)
        c_mape = 100.0 * c_ape[:, k_idx] / np.maximum(c_ape_pts[:, k_idx], 1)
        valid_chg = c_nmdec[:, k_idx] > 0
        c_chg = np.where(valid_chg, c_chgsq[:, k_idx] / np.maximum(c_nmdec[:, k_idx], 1), np.nan)

        horizons = {}
        for hj, (hn, _, _) in enumerate(HORIZON_BUCKETS):
            horizons[hn] = {
                "n_m": int(hz_nm[hj, k_idx]),
                "n_mdec": int(hz_nmdec[hj, k_idx]),
                "mape_pct": float(100.0 * hz_ape[hj, k_idx] / max(int(hz_ape_pts[hj, k_idx]), 1)),
                "rmse": float(math.sqrt(hz_sq[hj, k_idx] / max(int(hz_nm[hj, k_idx]), 1))),
                "change_mse": float(hz_chgsq[hj, k_idx] / max(int(hz_nmdec[hj, k_idx]), 1)) if hz_nmdec[hj, k_idx] > 0 else float("nan"),
            }

        proj_ref = None
        if arm == "B1_proj_36":
            ps = proj_stats[sd]
            proj_ref = {
                "rmse_vs_b1": float(math.sqrt(ps["sq"] / max(ps["n"], 1))),
                "mae_vs_b1": float(ps["abs"] / max(ps["n"], 1)),
                "mape_vs_b1_pct": float(100.0 * ps["ape"] / max(ps["ape_pts"], 1)),
                "max_abs_vs_b1": float(ps["max_abs"]),
                "horizons_rmse_vs_b1": {
                    HORIZON_BUCKETS[hj][0]: float(math.sqrt(ps["h_sq"][hj] / max(int(ps["h_n"][hj]), 1)))
                    for hj in range(n_hz)
                },
                "horizons_max_abs_vs_b1": {
                    HORIZON_BUCKETS[hj][0]: float(ps["h_max"][hj]) for hj in range(n_hz)
                },
            }

        results[(sd, arm)] = {
            "overall": {
                "official_mape_m_pct": float(100.0 * ov_ape[k_idx] / max(int(ov_ape_pts[k_idx]), 1)),
                "macro_mape_pct": float(np.mean(c_mape[c_ape_pts[:, k_idx] > 0])) if np.any(c_ape_pts[:, k_idx] > 0) else float("nan"),
                "rmse": float(math.sqrt(ov_sq[k_idx] / nm)),
                "mae": float(ov_abs[k_idx] / nm),
                "anchor_mse_mdecS": float(ov_anc_sq[k_idx] / nd),
                "change_mse_mdecS": float(ov_chg_sq[k_idx] / nd),
                "cell_change_mse_mdecS": float(np.nanmean(c_chg)) if np.any(valid_chg) else float("nan"),
                "n_valid_chg_cells": int(valid_chg.sum()),
            },
            "horizons": horizons,
            "proj_vs_b1": proj_ref,
        }

    return {
        "protocol": protocol_name,
        "max_solver_diff_vs_lstsq": max_solver_diff,
        "results": results,
    }


def run_x1(
    p2b_cpu: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run X1 CPU compact decoder expressiveness audit across Multi-Prefix & Fixed-100."""
    assert p2b_cpu["test_accessed"] is False
    M_B3 = build_b3_interp_matrix_fp64()

    b1_deltas: Dict[int, np.ndarray] = {}
    b3_deltas: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for sd in (42, 2024):
            val_feat = feats_by_seed[sd]["val_feat"]
            flat_feat = val_feat.reshape(-1, 131)

            dec_b1 = Direct131Decoder(seed=sd).eval()
            dec_b1.load_state_dict(torch.load(P31_CKPT_DIR / f"B1_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            b1_deltas[sd] = dec_b1.forward_delta(flat_feat).reshape(183, PREFIX_LEN, MAX_TARGET_LEN).numpy()

            dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
            dec_b3.load_state_dict(torch.load(P31_CKPT_DIR / f"B3_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            b3_deltas[sd] = dec_b3.forward_delta(flat_feat).reshape(183, PREFIX_LEN, MAX_TARGET_LEN).numpy()

    mp = _evaluate_protocol_x1(p2b_cpu, feats_by_seed, b1_deltas, b3_deltas, M_B3, tuple(range(1, PREFIX_LEN + 1)), "MultiPrefix_S1..100")
    f100 = _evaluate_protocol_x1(p2b_cpu, feats_by_seed, b1_deltas, b3_deltas, M_B3, (PREFIX_LEN,), "Fixed_S100")

    rows: List[Dict[str, Any]] = []
    arms = ("B1", "B1_proj_36", "B3", "True_Oracle_36_hatA", "True_Oracle_36_trueY")
    for proto_obj in (mp, f100):
        pname = proto_obj["protocol"]
        res = proto_obj["results"]
        for arm in arms:
            for sd_label in ("42", "2024", "mean"):
                if sd_label in ("42", "2024"):
                    r = res[(int(sd_label), arm)]
                    ov = r["overall"]
                    hz = r["horizons"]
                    pv = r["proj_vs_b1"]
                else:
                    r42, r24 = res[(42, arm)], res[(2024, arm)]
                    ov = {k: 0.5 * (r42["overall"][k] + r24["overall"][k]) for k in r42["overall"]}
                    hz = {
                        hn: {k: 0.5 * (r42["horizons"][hn][k] + r24["horizons"][hn][k]) for k in r42["horizons"][hn]}
                        for hn, _, _ in HORIZON_BUCKETS
                    }
                    pv = None
                    if r42["proj_vs_b1"] is not None:
                        pv = {
                            "rmse_vs_b1": 0.5 * (r42["proj_vs_b1"]["rmse_vs_b1"] + r24["proj_vs_b1"]["rmse_vs_b1"]),
                            "mape_vs_b1_pct": 0.5 * (r42["proj_vs_b1"]["mape_vs_b1_pct"] + r24["proj_vs_b1"]["mape_vs_b1_pct"]),
                            "max_abs_vs_b1": max(r42["proj_vs_b1"]["max_abs_vs_b1"], r24["proj_vs_b1"]["max_abs_vs_b1"]),
                        }
                rows.append({
                    "protocol": pname,
                    "arm": arm,
                    "seed": sd_label,
                    "official_mape_pct": round(ov["official_mape_m_pct"], 5),
                    "macro_mape_pct": round(ov["macro_mape_pct"], 5),
                    "rmse": round(ov["rmse"], 6),
                    "point_change_mse": round(ov["change_mse_mdecS"], 7),
                    "cell_change_mse": round(ov["cell_change_mse_mdecS"], 7),
                    "anchor_mse": round(ov["anchor_mse_mdecS"], 7),
                    "H1_mape_pct": round(hz["H1_short_[1,100]"]["mape_pct"], 4),
                    "H1_chg_mse": round(hz["H1_short_[1,100]"]["change_mse"], 7),
                    "H2_mape_pct": round(hz["H2_medium_[101,500]"]["mape_pct"], 4),
                    "H2_chg_mse": round(hz["H2_medium_[101,500]"]["change_mse"], 7),
                    "H3_mape_pct": round(hz["H3_long_[501,1000]"]["mape_pct"], 4),
                    "H3_chg_mse": round(hz["H3_long_[501,1000]"]["change_mse"], 7),
                    "H4_mape_pct": round(hz["H4_ultralong_[1001,5000]"]["mape_pct"], 4),
                    "H4_chg_mse": round(hz["H4_ultralong_[1001,5000]"]["change_mse"], 7),
                    "H34_mape_pct": round(hz["H34_long_all_[501,5000]"]["mape_pct"], 4),
                    "H34_chg_mse": round(hz["H34_long_all_[501,5000]"]["change_mse"], 7),
                    "proj_rmse_vs_b1": round(pv["rmse_vs_b1"], 6) if pv else float("nan"),
                    "proj_mape_vs_b1_pct": round(pv["mape_vs_b1_pct"], 5) if pv else float("nan"),
                    "proj_max_abs_vs_b1": round(pv["max_abs_vs_b1"], 6) if pv else float("nan"),
                })

    dest = (out_dir or OUT_DIR) / "x1_decoder_expressiveness.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mp_r = mp["results"]
    def _m(arm: str, key: str, hkey: str | None = None) -> float:
        if hkey is None:
            return 0.5 * (mp_r[(42, arm)]["overall"][key] + mp_r[(2024, arm)]["overall"][key])
        return 0.5 * (mp_r[(42, arm)]["horizons"][hkey][key] + mp_r[(2024, arm)]["horizons"][hkey][key])

    b3_b1_mape_gap = _m("B3", "official_mape_m_pct") - _m("B1", "official_mape_m_pct")
    proj_b1_mape_gap = _m("B1_proj_36", "official_mape_m_pct") - _m("B1", "official_mape_m_pct")
    expr_share_mape = 100.0 * proj_b1_mape_gap / b3_b1_mape_gap if abs(b3_b1_mape_gap) > 1e-12 else float("nan")

    b3_b1_h1 = _m("B3", "change_mse", "H1_short_[1,100]") - _m("B1", "change_mse", "H1_short_[1,100]")
    proj_b1_h1 = _m("B1_proj_36", "change_mse", "H1_short_[1,100]") - _m("B1", "change_mse", "H1_short_[1,100]")
    expr_share_h1 = 100.0 * proj_b1_h1 / b3_b1_h1 if abs(b3_b1_h1) > 1e-12 else float("nan")

    b3_b1_h2 = _m("B3", "change_mse", "H2_medium_[101,500]") - _m("B1", "change_mse", "H2_medium_[101,500]")
    proj_b1_h2 = _m("B1_proj_36", "change_mse", "H2_medium_[101,500]") - _m("B1", "change_mse", "H2_medium_[101,500]")
    expr_share_h2 = 100.0 * proj_b1_h2 / b3_b1_h2 if abs(b3_b1_h2) > 1e-12 else float("nan")

    return {
        "mp": mp,
        "f100": f100,
        "rows": rows,
        "summary": {
            "b3_minus_b1_mp_mape_pp": b3_b1_mape_gap,
            "proj_minus_b1_mp_mape_pp": proj_b1_mape_gap,
            "expressiveness_share_mp_mape_pct": expr_share_mape,
            "expressiveness_share_h1_chgmse_pct": expr_share_h1,
            "expressiveness_share_h2_chgmse_pct": expr_share_h2,
            "proj_rmse_vs_b1_mp": 0.5 * (mp_r[(42, "B1_proj_36")]["proj_vs_b1"]["rmse_vs_b1"] + mp_r[(2024, "B1_proj_36")]["proj_vs_b1"]["rmse_vs_b1"]),
            "oracle_hatA_mp_mape_pct": _m("True_Oracle_36_hatA", "official_mape_m_pct"),
            "oracle_trueY_mp_mape_pct": _m("True_Oracle_36_trueY", "official_mape_m_pct"),
            "oracle_hatA_cell_chgmse": _m("True_Oracle_36_hatA", "cell_change_mse_mdecS"),
            "oracle_trueY_cell_chgmse": _m("True_Oracle_36_trueY", "cell_change_mse_mdecS"),
        },
    }


if __name__ == "__main__":
    from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats
    from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    res = run_x1(p2b, feats)
    print("X1 summary:", res["summary"])
    print("max_solver_diff_vs_lstsq:", res["mp"]["max_solver_diff_vs_lstsq"], res["f100"]["max_solver_diff_vs_lstsq"])
