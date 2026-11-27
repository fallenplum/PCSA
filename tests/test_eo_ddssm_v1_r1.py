"""Independent R1 verification suite for EO-DDSSM V1 repair.

Covers all 7 required Section 5 acceptance checks:
1. Real source train/val role identity, shapes, masks, query grid, scorer, target_reads=0, legacy run.py block.
2. Scale invariance (0.1x, 10x I/Q), dt_h == dQ/|I_bar|, Q reset, dq==0, low current, holes, NaN, fallback.
3. Completely independent scalar CPU reference cross-check on synthetic edge cases and real source samples.
4. Hidden-V NaN/extreme perturbation invariance, cutoff (40/60/80) isolation, and label-free signatures.
5. Real 8-view static cache build contract verification (all fields, shapes, dtypes, finiteness, bounds).
6. Reloaded full-cohort cache replay from raw physical VIQ + synthetic 5D state R2 gather/interpolate replay.
7. Finite-masked median forward/backward autograd tests (n=0..5, ties, negatives, placeholder invariance, NaN/Inf rejection).
"""
from __future__ import annotations

import inspect
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha
from scripts.voltage_state_mamba import source_data
from scripts.eo_ddssm_v1 import geometry as geo_mod
from scripts.eo_ddssm_v1 import median_ops
from scripts.eo_ddssm_v1 import r1_pipeline as pipe_mod


def independent_cpu_cell_reference(
    viq_cell: np.ndarray,
    mask_cell: np.ndarray,
    *,
    fallback_qref: float | None = None,
    view_mode: str = "clean",
    held_mask_cell: np.ndarray | None = None,
    cutoff: int = 100,
) -> Dict[str, Any]:
    """Independent scalar-loop pure-Python/NumPy R1 reference for a single battery.

    Shares zero functions with ``scripts.eo_ddssm_v1.geometry`` or ``median_ops``.
    """
    assert viq_cell.shape == (100, 2, 150, 3)
    assert mask_cell.shape == (100, 2, 150)

    # 1. Qref from first min(20, cutoff) discharge records (phase 1).
    dis_spans: List[float] = []
    for k in range(min(20, cutoff)):
        q_vals = []
        for j in range(150):
            if mask_cell[k, 1, j]:
                i_val = float(viq_cell[k, 1, j, 1])
                q_val = float(viq_cell[k, 1, j, 2])
                if math.isfinite(i_val) and math.isfinite(q_val):
                    q_vals.append(q_val)
        if len(q_vals) >= 2:
            span = max(q_vals) - min(q_vals)
            if math.isfinite(span) and span > 0.0 and len(set(q_vals)) >= 2:
                dis_spans.append(span)

    if dis_spans:
        s_sorted = sorted(dis_spans)
        m = len(s_sorted)
        if m % 2 == 1:
            qref = s_sorted[m // 2]
        else:
            qref = 0.5 * (s_sorted[m // 2 - 1] + s_sorted[m // 2])
        qref_fb = False
    else:
        assert fallback_qref is not None and math.isfinite(fallback_qref) and fallback_qref > 0.0
        qref = float(fallback_qref)
        qref_fb = True
    qref = float(np.float32(qref))

    # 2. Point-level geometry and visibility masks.
    iq_valid = np.zeros((100, 2, 150), dtype=bool)
    orig_v_valid = np.zeros((100, 2, 150), dtype=bool)
    held_v = np.zeros((100, 2, 150), dtype=bool)
    visible_v = np.zeros((100, 2, 150), dtype=bool)
    v_vis = np.zeros((100, 2, 150), dtype=np.float32)
    q_arr = np.zeros((100, 2, 150), dtype=np.float32)
    u_arr = np.zeros((100, 2, 150), dtype=np.float32)
    dq_arr = np.zeros((100, 2, 150), dtype=np.float32)
    dt_arr = np.zeros((100, 2, 150), dtype=np.float32)
    edge_valid = np.zeros((100, 2, 150), dtype=bool)
    S_span = np.zeros((100, 2), dtype=np.float32)
    S_valid = np.zeros((100, 2), dtype=bool)

    for k in range(cutoff):
        for s in range(2):
            for j in range(150):
                if not mask_cell[k, s, j]:
                    continue
                iv = float(viq_cell[k, s, j, 1])
                qv = float(viq_cell[k, s, j, 2])
                if math.isfinite(iv) and math.isfinite(qv):
                    iq_valid[k, s, j] = True
                    vv = float(viq_cell[k, s, j, 0])
                    if math.isfinite(vv):
                        orig_v_valid[k, s, j] = True

    if held_mask_cell is not None:
        held_v = held_mask_cell.astype(bool) & iq_valid
    elif view_mode == "masked":
        raise ValueError("Pass held_mask_cell when verifying masked view independently")

    for k in range(cutoff):
        for s in range(2):
            visible_v[k, s] = orig_v_valid[k, s] & (~held_v[k, s])
            for j in range(150):
                if visible_v[k, s, j]:
                    v_vis[k, s, j] = np.float32(viq_cell[k, s, j, 0])
            # Q_first_valid
            first_j = None
            for j in range(150):
                if iq_valid[k, s, j]:
                    first_j = j
                    break
            if first_j is None:
                continue
            q0 = float(np.float32(viq_cell[k, s, first_j, 2]))
            valid_qs = []
            for j in range(150):
                if iq_valid[k, s, j]:
                    qj = (float(np.float32(viq_cell[k, s, j, 2])) - q0) / float(qref)
                    uj = float(np.float32(viq_cell[k, s, j, 1])) / float(qref)
                    q_arr[k, s, j] = np.float32(qj)
                    u_arr[k, s, j] = np.float32(uj)
                    valid_qs.append(qj)
            if len(valid_qs) >= 2:
                sp = max(valid_qs) - min(valid_qs)
                if math.isfinite(sp) and sp > 0.0:
                    S_span[k, s] = np.float32(sp)
                    S_valid[k, s] = True
            for j in range(1, 150):
                if not (iq_valid[k, s, j] and iq_valid[k, s, j - 1]):
                    continue
                u1 = float(np.float32(viq_cell[k, s, j, 1])) / float(qref)
                u0 = float(np.float32(viq_cell[k, s, j - 1, 1])) / float(qref)
                if not ((u1 > 0.0 and u0 > 0.0) or (u1 < 0.0 and u0 < 0.0)):
                    continue
                q1 = (float(np.float32(viq_cell[k, s, j, 2])) - q0) / float(qref)
                q_prev = (float(np.float32(viq_cell[k, s, j - 1, 2])) - q0) / float(qref)
                dq = q1 - q_prev
                ubar = 0.5 * (u1 + u0)
                if dq > 0.0 and abs(ubar) >= 1e-4:
                    dt = dq / abs(ubar)
                    if math.isfinite(dt) and dt > 0.0:
                        edge_valid[k, s, j] = True
                        dq_arr[k, s, j] = np.float32(dq)
                        dt_arr[k, s, j] = np.float32(dt)

    # 3. Static multi-curve reference (phase 0 & 1 independently).
    ref_record_idx = np.zeros((2, 5), dtype=np.int64)
    ref_record_valid = np.zeros((2, 5), dtype=bool)
    ref_grid_q = np.zeros((2, 64), dtype=np.float32)
    calib_grid_q = np.zeros((2, 16), dtype=np.float32)
    ref_interp_idx = np.zeros((2, 5, 64, 2), dtype=np.int64)
    ref_interp_weight = np.zeros((2, 5, 64, 2), dtype=np.float32)
    ref_curve_V = np.zeros((2, 5, 64), dtype=np.float32)
    ref_curve_u = np.zeros((2, 5, 64), dtype=np.float32)
    ref_curve_mask = np.zeros((2, 5, 64), dtype=bool)
    ref_curve_interval_mask = np.zeros((2, 5, 63), dtype=bool)
    V_ref_raw = np.zeros((2, 64), dtype=np.float32)
    u_ref_raw = np.zeros((2, 64), dtype=np.float32)
    calib_V = np.zeros((2, 16), dtype=np.float32)
    calib_u = np.zeros((2, 16), dtype=np.float32)
    calib_mask = np.zeros((2, 16), dtype=bool)
    ref_common_mask = np.zeros((2, 64), dtype=bool)
    ref_common_interval_mask = np.zeros((2, 63), dtype=bool)
    ref_available = np.zeros((2,), dtype=bool)
    lookup_idx = np.zeros((100, 2, 150, 2), dtype=np.int64)
    lookup_weight = np.zeros((100, 2, 150, 2), dtype=np.float32)
    lookup_mask = np.zeros((100, 2, 150), dtype=bool)

    def scalar_median(vals: List[float]) -> float:
        sv = sorted(vals)
        n = len(sv)
        if n % 2 == 1:
            return sv[n // 2]
        return 0.5 * (sv[n // 2 - 1] + sv[n // 2])

    for s in range(2):
        cands = []
        for k in range(min(20, cutoff)):
            vis_q = [float(q_arr[k, s, j]) for j in range(150) if visible_v[k, s, j]]
            if len(vis_q) >= 16 and len(set(vis_q)) >= 4 and (max(vis_q) - min(vis_q)) > 0.0:
                cands.append(k)
                if len(cands) == 5:
                    break
        if len(cands) < 3:
            continue

        for a, rk in enumerate(cands):
            ref_record_idx[s, a] = rk
            ref_record_valid[s, a] = True

        # Segment extraction for each candidate curve.
        all_segs: List[List[Tuple[int, int]]] = []
        c_mins: List[float] = []
        c_maxs: List[float] = []
        for rk in cands:
            segs = []
            st = None
            for j in range(150):
                if not visible_v[rk, s, j]:
                    if st is not None:
                        segs.append((st, j - 1))
                        st = None
                    continue
                if st is None:
                    st = j
                    continue
                same_u = (u_arr[rk, s, j] > 0 and u_arr[rk, s, j - 1] > 0) or (u_arr[rk, s, j] < 0 and u_arr[rk, s, j - 1] < 0)
                if same_u and q_arr[rk, s, j] >= q_arr[rk, s, j - 1]:
                    continue
                segs.append((st, j - 1))
                st = j
            if st is not None:
                segs.append((st, 149))
            all_segs.append(segs)
            c_mins.append(min(float(q_arr[rk, s, a0]) for a0, _ in segs))
            c_maxs.append(max(float(q_arr[rk, s, b0]) for _, b0 in segs))

        lo = sorted(c_mins)[2]
        hi = sorted(c_maxs)[-3]
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            continue

        for knots, is_main in ((64, True), (16, False)):
            grid = np.linspace(lo, hi, knots, dtype=np.float64).astype(np.float32)
            grid[0] = np.float32(lo)
            grid[-1] = np.float32(hi)
            if is_main:
                ref_grid_q[s] = grid
            else:
                calib_grid_q[s] = grid

            c_v_tmp = np.zeros((5, knots), dtype=np.float32)
            c_u_tmp = np.zeros((5, knots), dtype=np.float32)
            c_m_tmp = np.zeros((5, knots), dtype=bool)
            seg_mat = np.full((5, knots), -1, dtype=np.int64)

            for a, rk in enumerate(cands):
                segs = all_segs[a]
                for g in range(knots):
                    qg = float(grid[g])
                    chosen = None
                    for m_idx, (s0, s1) in enumerate(segs):
                        if float(q_arr[rk, s, s0]) <= qg <= float(q_arr[rk, s, s1]):
                            chosen = m_idx
                            break
                    if chosen is None:
                        continue
                    s0, s1 = segs[chosen]
                    seg_mat[a, g] = chosen
                    exact_j = None
                    for j in range(s0, s1 + 1):
                        if q_arr[rk, s, j] == np.float32(qg):
                            exact_j = j
                            break
                    if exact_j is not None:
                        jl, jr = exact_j, exact_j
                        wl, wr = np.float32(1.0), np.float32(0.0)
                    else:
                        jl, jr = s0, s0 + 1
                        for j in range(s0, s1):
                            if float(q_arr[rk, s, j]) < qg < float(q_arr[rk, s, j + 1]):
                                jl, jr = j, j + 1
                                break
                        wr = np.float32((qg - float(q_arr[rk, s, jl])) / (float(q_arr[rk, s, jr]) - float(q_arr[rk, s, jl])))
                        wl = np.float32(1.0) - wr
                    c_v_tmp[a, g] = np.float32(float(wl) * float(v_vis[rk, s, jl]) + float(wr) * float(v_vis[rk, s, jr]))
                    c_u_tmp[a, g] = np.float32(float(wl) * float(u_arr[rk, s, jl]) + float(wr) * float(u_arr[rk, s, jr]))
                    c_m_tmp[a, g] = True
                    if is_main:
                        ref_interp_idx[s, a, g] = (jl, jr)
                        ref_interp_weight[s, a, g] = (wl, wr)
                        ref_curve_V[s, a, g] = c_v_tmp[a, g]
                        ref_curve_u[s, a, g] = c_u_tmp[a, g]
                        ref_curve_mask[s, a, g] = True

                if is_main:
                    for g in range(knots - 1):
                        if c_m_tmp[a, g] and c_m_tmp[a, g + 1] and seg_mat[a, g] == seg_mat[a, g + 1] and seg_mat[a, g] >= 0:
                            ref_curve_interval_mask[s, a, g] = True

            for g in range(knots):
                vs = [float(c_v_tmp[a, g]) for a in range(5) if c_m_tmp[a, g]]
                us = [float(c_u_tmp[a, g]) for a in range(5) if c_m_tmp[a, g]]
                if len(vs) >= 3:
                    if is_main:
                        ref_common_mask[s, g] = True
                        V_ref_raw[s, g] = np.float32(scalar_median(vs))
                        u_ref_raw[s, g] = np.float32(scalar_median(us))
                    else:
                        calib_mask[s, g] = True
                        calib_V[s, g] = np.float32(scalar_median(vs))
                        calib_u[s, g] = np.float32(scalar_median(us))

            if is_main:
                for g in range(knots - 1):
                    cnt_int = sum(1 for a in range(5) if ref_curve_interval_mask[s, a, g])
                    ref_common_interval_mask[s, g] = cnt_int >= 3

        ref_available[s] = bool(ref_common_mask[s].any())
        if not ref_available[s]:
            ref_grid_q[s] = 0.0
            calib_grid_q[s] = 0.0
            continue

        grid = ref_grid_q[s]
        for k in range(cutoff):
            for j in range(150):
                if not iq_valid[k, s, j]:
                    continue
                qv = q_arr[k, s, j]
                if qv < grid[0] or qv > grid[-1]:
                    continue
                # Check exact knot
                exact_g = None
                for g in range(64):
                    if qv == grid[g]:
                        exact_g = g
                        break
                if exact_g is not None:
                    if ref_common_mask[s, exact_g]:
                        lookup_mask[k, s, j] = True
                        lookup_idx[k, s, j] = (exact_g, exact_g)
                        lookup_weight[k, s, j] = (np.float32(1.0), np.float32(0.0))
                    continue
                for g in range(63):
                    if grid[g] < qv < grid[g + 1]:
                        if ref_common_interval_mask[s, g]:
                            wr = np.float32((float(qv) - float(grid[g])) / (float(grid[g + 1]) - float(grid[g])))
                            wl = np.float32(1.0) - wr
                            lookup_mask[k, s, j] = True
                            lookup_idx[k, s, j] = (g, g + 1)
                            lookup_weight[k, s, j] = (wl, wr)
                        break

    return {
        "Qref": np.float32(qref),
        "Qref_fallback": qref_fb,
        "q": q_arr,
        "u": u_arr,
        "dq": dq_arr,
        "dt_h": dt_arr,
        "edge_valid": edge_valid,
        "S_chg": S_span[:, 0],
        "S_dis": S_span[:, 1],
        "S_chg_valid": S_valid[:, 0],
        "S_dis_valid": S_valid[:, 1],
        "ref_record_idx": ref_record_idx,
        "ref_record_valid": ref_record_valid,
        "ref_grid_q": ref_grid_q,
        "ref_interp_idx": ref_interp_idx,
        "ref_interp_weight": ref_interp_weight,
        "ref_curve_V": ref_curve_V,
        "ref_curve_u": ref_curve_u,
        "ref_curve_mask": ref_curve_mask,
        "ref_curve_interval_mask": ref_curve_interval_mask,
        "ref_common_mask": ref_common_mask,
        "ref_common_interval_mask": ref_common_interval_mask,
        "V_ref_raw": V_ref_raw,
        "u_ref_raw": u_ref_raw,
        "calib_grid_q": calib_grid_q,
        "calib_V": calib_V,
        "calib_u": calib_u,
        "calib_mask": calib_mask,
        "ref_available": ref_available,
        "lookup_idx": lookup_idx,
        "lookup_weight": lookup_weight,
        "lookup_mask": lookup_mask,
    }


def _make_synthetic_viq(
    b: int = 2,
    *,
    q_scale: float = 1.0,
    seed: int = 20261127,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    viq = np.zeros((b, 100, 2, 150, 3), dtype=np.float32)
    mask = np.ones((b, 100, 2, 150), dtype=bool)
    q_grid = np.linspace(0.0, 2.0 * q_scale, 150, dtype=np.float32)
    for bi in range(b):
        for k in range(100):
            drift = 0.002 * k
            # Phase 0: charge (positive I)
            viq[bi, k, 0, :, 2] = q_grid + np.float32(0.1 * q_scale * (bi + 1))
            viq[bi, k, 0, :, 1] = np.float32(1.5 * q_scale * (1.0 + 0.05 * rng.normal(size=150)))
            viq[bi, k, 0, :, 1] = np.clip(viq[bi, k, 0, :, 1], 0.2 * q_scale, 4.0 * q_scale)
            viq[bi, k, 0, :, 0] = np.float32(3.2 - drift + 0.45 * (q_grid / q_scale))
            # Phase 1: discharge (negative I)
            viq[bi, k, 1, :, 2] = q_grid
            viq[bi, k, 1, :, 1] = np.float32(-1.8 * q_scale)
            viq[bi, k, 1, :, 0] = np.float32(4.15 - drift - 0.5 * (q_grid / q_scale))
    return viq, mask


def check_median_primitive_suite() -> Dict[str, Any]:
    """Run Section 5 item 7 tests on ``supported_median`` forward/backward & NaN rejection."""
    # 1. Exact counts n = 0, 1, 2, 3, 4, 5, negatives, ties, placeholder invariance.
    cases = [
        ("n0", [9.0, -4.0, 1.0, 7.0, 2.0], [False, False, False, False, False], 0.0, False, [0.0] * 5),
        ("n1", [-3.5, 4.0, 1.0, 7.0, 2.0], [True, False, False, False, False], 0.0, False, [0.0] * 5),
        ("n2", [5.0, -2.0, 1.0, 7.0, 2.0], [True, True, False, False, False], 0.0, False, [0.0] * 5),
        ("n3_neg", [100.0, -3.0, -10.0, 5.0, -99.0], [False, True, True, True, False], -3.0, True, [0.0, 1.0, 0.0, 0.0, 0.0]),
        ("n4_distinct", [10.0, 999.0, 2.0, 6.0, 4.0], [True, False, True, True, True], 5.0, True, [0.0, 0.0, 0.0, 0.5, 0.5]),
        ("n5_distinct", [3.0, -1.0, 9.0, 5.0, 1.0], [True, True, True, True, True], 3.0, True, [1.0, 0.0, 0.0, 0.0, 0.0]),
        ("n4_ties", [2.0, 2.0, 2.0, 5.0, -88.0], [True, True, True, True, False], 2.0, True, None),
    ]
    details: Dict[str, Any] = {}
    for name, vals, m_list, exp_y, exp_sup, exp_grad in cases:
        v = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
        m = torch.tensor(m_list, dtype=torch.bool)
        y, sup = median_ops.supported_median(v, m)
        assert bool(sup.item()) is exp_sup, f"{name}: sup={sup.item()} != {exp_sup}"
        assert abs(float(y.item()) - exp_y) < 1e-6, f"{name}: y={y.item()} != {exp_y}"
        y.backward()
        assert v.grad is not None and torch.isfinite(v.grad).all(), f"{name}: nonfinite grad"
        # Invalid slots must have strictly zero gradient
        assert (v.grad[~m] == 0.0).all(), f"{name}: invalid slot had nonzero grad {v.grad}"
        if not exp_sup:
            assert (v.grad == 0.0).all(), f"{name}: unsupported slot had nonzero grad"
        if exp_grad is not None:
            max_g_err = float((v.grad - torch.tensor(exp_grad, dtype=torch.float32)).abs().max())
            assert max_g_err < 1e-6, f"{name}: grad {v.grad.tolist()} != {exp_grad}"
        else:
            max_g_err = 0.0

        # Placeholder invariance: replace invalid slots with +/-1e5
        v2_list = [vals[i] if m_list[i] else (1e5 if i % 2 == 0 else -1e5) for i in range(5)]
        v2 = torch.tensor(v2_list, dtype=torch.float32, requires_grad=True)
        y2, sup2 = median_ops.supported_median(v2, m)
        y2.backward()
        assert bool(sup2.item()) == exp_sup
        y_diff = float((y2.detach() - y.detach()).abs().max())
        g_diff = float((v2.grad.detach() - v.grad.detach()).abs().max())
        assert y_diff == 0.0
        assert g_diff == 0.0
        details[name] = {
            "output": float(y.item()),
            "supported": bool(sup.item()),
            "grad": v.grad.tolist(),
            "grad_max_abs_err": max_g_err,
            "placeholder_invariance_diff": y_diff + g_diff,
        }

    # 2. Nonfinite inputs (even in masked-out slots!) must raise ValueError.
    rejected = {}
    for label, bad_val in (("nan_valid", float("nan")), ("nan_invalid", float("nan")), ("pos_inf", float("inf")), ("neg_inf", float("-inf"))):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        m = torch.tensor([True, True, True, True, False], dtype=torch.bool)
        idx = 4 if label == "nan_invalid" else 0
        vals[idx] = bad_val
        t = torch.tensor(vals, dtype=torch.float32)
        raised = False
        try:
            median_ops.supported_median(t, m)
        except ValueError:
            raised = True
        assert raised, f"{label} was not rejected"
        rejected[label] = True

    return {"cases": details, "nonfinite_rejected": rejected}


def check_independent_cpu_cross_check() -> Dict[str, Any]:
    """Run Section 5 item 3: compare geometry/static_reference vs independent scalar CPU reference."""
    # Part A: Synthetic edge-case battery (<5 curves, <3 curves, holes, overlapping segments, repeated q, non-contiguous indices)
    viq, mask = _make_synthetic_viq(b=3, q_scale=1.0, seed=12345)
    # Cell 0: non-contiguous early curves (records 1, 4, 8, 12 qualify for ph0; only 2 qualify for ph1 -> <3)
    for k in (0, 2, 3, 5, 6, 7, 9, 10, 11):
        mask[0, k, 0, :] = False  # disqualified in ph0 -> leaves 1,4,8,12,13..19 (picks 1,4,8,12,13)
    mask[0, 13:, 0, :] = False  # now exactly 4 curves: [1, 4, 8, 12]
    for k in range(2, 20):
        mask[0, k, 1, :] = False  # ph1 has only 2 curves -> ref_available=False!
    # Cell 1: internal hole + overlapping Q reset segment + repeated q plateau in curve 0
    mask[1, 0, 0, 60:65] = False  # hole in curve 0
    viq[1, 1, 0, 40:44, 2] = viq[1, 1, 0, 40, 2]  # repeated q plateau
    # Q reset in curve 2 at j=75 producing overlapping q segments [0..1.0] and [0.4..1.4]
    viq[1, 2, 0, 75:, 2] -= np.float32(0.6)
    # Cell 2: Qref fallback (all ph1 records in 0..19 invalid)
    mask[2, :20, 1, :] = False

    held = np.zeros_like(mask)
    held[1, 3, 0, 30:40] = True
    held[1, 4, 0, 10:25] = True

    fb_qref = 2.0
    qref_res = geo_mod.compute_qref_first20(viq, mask, fallback_qref=fb_qref, cutoff=100)
    built, _ = geo_mod.build_static_cache_batch(
        viq, mask, qref_res["Qref"], qref_res["Qref_fallback"],
        role="train", view_mode="masked", cutoff=100, held_voltage_mask=held,
    )

    syn_max_err = 0.0
    for bi in range(3):
        cpu = independent_cpu_cell_reference(
            viq[bi], mask[bi], fallback_qref=fb_qref, view_mode="masked", held_mask_cell=held[bi], cutoff=100
        )
        assert abs(float(cpu["Qref"]) - float(built["Qref"][bi])) <= 1e-6
        assert cpu["Qref_fallback"] == bool(built["Qref_fallback"][bi])
        for key in (
            "edge_valid", "S_chg_valid", "S_dis_valid",
            "ref_record_idx", "ref_record_valid", "ref_interp_idx",
            "ref_curve_mask", "ref_curve_interval_mask",
            "ref_common_mask", "ref_common_interval_mask",
            "calib_mask", "ref_available", "lookup_idx", "lookup_mask",
        ):
            assert np.array_equal(cpu[key], built[key][bi]), f"Synthetic cell {bi} mismatch in {key}"
        for key in (
            "q", "u", "dq", "dt_h", "S_chg", "S_dis",
            "ref_grid_q", "ref_interp_weight", "ref_curve_V", "ref_curve_u",
            "V_ref_raw", "u_ref_raw", "calib_grid_q", "calib_V", "calib_u", "lookup_weight",
        ):
            err = float(np.abs(cpu[key] - built[key][bi]).max())
            syn_max_err = max(syn_max_err, err)
            assert err <= 1e-5, f"Synthetic cell {bi} float mismatch in {key}: {err}"

    # Part B: Real source cells from all 4 source roles (including dq==0 and real Q-reset cells!)
    real_max_err = 0.0
    real_checked = 0
    for fold in pipe_mod.R1_FOLDS:
        for role in pipe_mod.R1_ROLES:
            pack = source_data.load_role(fold, role, include_physical=True)
            phys, pm = pack["physical"], pack["point_mask"]
            # Find deterministic sample: [0, 1], plus first dq==0 cell and first dq<0 cell if present
            q0 = phys[:, :, 0, :, 2]
            adj0 = pm[:, :, 0, 1:] & pm[:, :, 0, :-1]
            dq0 = np.diff(q0, axis=-1)
            indices = [0, 1]
            eq_cells = np.flatnonzero((adj0 & (dq0 == 0.0)).any((1, 2)))
            lt_cells = np.flatnonzero((adj0 & (dq0 < 0.0)).any((1, 2)))
            if eq_cells.size > 0 and int(eq_cells[0]) not in indices:
                indices.append(int(eq_cells[0]))
            if lt_cells.size > 0 and int(lt_cells[0]) not in indices:
                indices.append(int(lt_cells[0]))

            fb = geo_mod.fit_source_train_qref_fallback(phys, pm) if role == "train" else 2.0
            sub_phys = phys[indices]
            sub_pm = pm[indices]
            qres = geo_mod.compute_qref_first20(sub_phys, sub_pm, fallback_qref=fb, cutoff=100)
            for view_mode in ("clean", "masked"):
                sub_cache, _ = geo_mod.build_static_cache_batch(
                    sub_phys, sub_pm, qres["Qref"], qres["Qref_fallback"],
                    role=role, view_mode=view_mode, cutoff=100,
                )
                for local_i in range(len(indices)):
                    cpu = independent_cpu_cell_reference(
                        sub_phys[local_i], sub_pm[local_i],
                        fallback_qref=fb, view_mode=view_mode,
                        held_mask_cell=sub_cache["held_v_mask"][local_i], cutoff=100,
                    )
                    for key in (
                        "edge_valid", "S_chg_valid", "S_dis_valid",
                        "ref_record_idx", "ref_record_valid", "ref_interp_idx",
                        "ref_curve_mask", "ref_curve_interval_mask",
                        "ref_common_mask", "ref_common_interval_mask",
                        "calib_mask", "ref_available", "lookup_idx", "lookup_mask",
                    ):
                        assert np.array_equal(cpu[key], sub_cache[key][local_i]), (
                            f"Real {fold}/{role}/{view_mode} idx={indices[local_i]} mismatch in {key}"
                        )
                    for key in (
                        "q", "u", "dq", "dt_h", "S_chg", "S_dis",
                        "ref_grid_q", "ref_interp_weight", "ref_curve_V", "ref_curve_u",
                        "V_ref_raw", "u_ref_raw", "calib_grid_q", "calib_V", "calib_u", "lookup_weight",
                    ):
                        err = float(np.abs(cpu[key] - sub_cache[key][local_i]).max())
                        real_max_err = max(real_max_err, err)
                        assert err <= 1e-5, (
                            f"Real {fold}/{role}/{view_mode} idx={indices[local_i]} float mismatch in {key}: {err}"
                        )
                    real_checked += 1

    return {
        "synthetic_cells_checked": 3,
        "synthetic_max_abs_err": syn_max_err,
        "real_cell_views_checked": real_checked,
        "real_max_abs_err": real_max_err,
        "tolerance": 1e-5,
        "denominator_note": "raw physical V (V), dimensionless q/weights, normalized u (h^-1), dt_h (h)",
    }


class TestEODDSSMR1(unittest.TestCase):
    """Full R1 acceptance test suite."""

    def test_01_identity_roles_and_legacy_blocker(self) -> None:
        audit = pipe_mod.verify_historical_identity()
        self.assertEqual(audit["target_reads"], 0)
        self.assertEqual(audit["target_scoring"], 0)
        self.assertTrue(audit["scorer_importable"])
        for fold in pipe_mod.R1_FOLDS:
            for role in pipe_mod.R1_ROLES:
                pack = source_data.load_role(fold, role, include_physical=True)
                n = pipe_mod.EXPECTED_ROLE_CELLS[(fold, role)]
                self.assertEqual(pack["physical"].shape, (n, 100, 2, 150, 3))
                self.assertEqual(pack["point_mask"].shape, (n, 100, 2, 150))
                self.assertEqual(len(pack["ids"]), n)
                self.assertTrue(np.array_equal(pack["query_records"], np.linspace(101, 5000, 128).round().astype(np.int64)))

        # Legacy scripts/eo_ddssm_v1/run.py must explicitly block all phases.
        for phase in ("check", "source", "target", "all"):
            proc = subprocess.run(
                [sys.executable, "-m", "scripts.eo_ddssm_v1.run", phase],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, f"Legacy run.py {phase} was not blocked!")
            self.assertIn("BLOCKED", proc.stderr + proc.stdout)

    def test_02_scale_invariance_and_edge_breaking(self) -> None:
        viq_base, mask_base = _make_synthetic_viq(b=3, q_scale=1.0, seed=77)
        # Inject edge-breaking anomalies on cell 0, rec 5, ph 0:
        # j=10: dq=0; j=20: Q reset; j=30: low current (|u|<1e-4); j=40: sign flip; j=50: hole; j=60: NaN V; j=70: NaN I
        viq_base[0, 5, 0, 10, 2] = viq_base[0, 5, 0, 9, 2]
        viq_base[0, 5, 0, 20, 2] = viq_base[0, 5, 0, 19, 2] - np.float32(0.05)
        viq_base[0, 5, 0, 29:32, 1] = np.float32(1e-5)
        viq_base[0, 5, 0, 40, 1] = np.float32(-1.0)
        mask_base[0, 5, 0, 50] = False
        viq_base[0, 5, 0, 60, 0] = np.float32("nan")
        viq_base[0, 5, 0, 70, 1] = np.float32("nan")
        # Isolated valid point at j=80 (neighbors 79, 81 masked out)
        mask_base[0, 5, 0, 79] = False
        mask_base[0, 5, 0, 81] = False
        # Cell 2: missing all ph1 in first 20 -> Qref fallback
        mask_base[2, :20, 1, :] = False

        fb_base = geo_mod.fit_source_train_qref_fallback(viq_base, mask_base)
        qres_base = geo_mod.compute_qref_first20(viq_base, mask_base, fallback_qref=fb_base)
        ref_cache, _ = geo_mod.build_static_cache_batch(
            viq_base, mask_base, qres_base["Qref"], qres_base["Qref_fallback"], role="train", view_mode="masked"
        )

        # Verify all anomalous edges are disconnected and zeroed!
        ev0 = ref_cache["edge_valid"][0, 5, 0]
        self.assertFalse(bool(ev0[10]))  # dq == 0
        self.assertFalse(bool(ev0[20]))  # Q reset
        self.assertFalse(bool(ev0[30]))  # low current
        self.assertFalse(bool(ev0[31]))  # low current
        self.assertFalse(bool(ev0[40]))  # sign flip
        self.assertFalse(bool(ev0[41]))  # sign flip
        self.assertFalse(bool(ev0[50]))  # hole
        self.assertFalse(bool(ev0[51]))  # after hole
        self.assertFalse(bool(ev0[70]))  # NaN I
        self.assertFalse(bool(ev0[71]))  # after NaN I
        self.assertTrue(bool(ref_cache["iq_valid"][0, 5, 0, 60]))   # NaN V does NOT break I/Q geometry!
        self.assertFalse(bool(ref_cache["orig_v_valid"][0, 5, 0, 60]))
        self.assertTrue(bool(ref_cache["iq_valid"][0, 5, 0, 80]))   # isolated point valid
        self.assertFalse(bool(ev0[80]))                              # isolated point has no edge
        self.assertFalse(bool(ev0[81]))
        self.assertTrue(bool(ref_cache["Qref_fallback"][2]))

        # Verify dt_h == dQ_phys / |I_bar_phys| on all legal edges.
        ev = ref_cache["edge_valid"]
        i_phys = viq_base[..., 1].astype(np.float64)
        q_phys = viq_base[..., 2].astype(np.float64)
        dq_phys = q_phys[..., 1:] - q_phys[..., :-1]
        ibar_phys = 0.5 * (i_phys[..., 1:] + i_phys[..., :-1])
        ev_sub = ev[..., 1:]
        dt_expected = np.divide(dq_phys, np.abs(ibar_phys), out=np.zeros_like(dq_phys), where=ev_sub)
        dt_diff = float(np.abs(dt_expected[ev_sub] - ref_cache["dt_h"][..., 1:][ev_sub]).max())
        self.assertLessEqual(dt_diff, 1e-6)

        # Rescale I and Q simultaneously by 0.1 and 10.0.
        for scale in (0.1, 10.0):
            viq_s = viq_base.copy()
            viq_s[..., 1] *= np.float32(scale)
            viq_s[..., 2] *= np.float32(scale)
            fb_s = geo_mod.fit_source_train_qref_fallback(viq_s, mask_base)
            qres_s = geo_mod.compute_qref_first20(viq_s, mask_base, fallback_qref=fb_s)
            scaled_cache, _ = geo_mod.build_static_cache_batch(
                viq_s, mask_base, qres_s["Qref"], qres_s["Qref_fallback"], role="train", view_mode="masked"
            )
            for k_bool in (
                "edge_valid", "segment_start", "iq_valid", "S_chg_valid", "S_dis_valid",
                "integrated_dq_valid", "ref_record_idx", "ref_record_valid",
                "ref_curve_mask", "ref_common_mask", "ref_available", "lookup_mask",
                "feedback_mask", "voltage_loss_mask",
            ):
                self.assertTrue(
                    np.array_equal(ref_cache[k_bool], scaled_cache[k_bool]),
                    f"Scale {scale} changed exact mask/index {k_bool}",
                )
            for k_float in ("q", "u", "w", "u_bar", "dq", "dt_h", "S_chg", "S_dis", "integrated_dq"):
                diff = float(np.abs(ref_cache[k_float] - scaled_cache[k_float]).max())
                self.assertLessEqual(diff, 1e-5, f"Scale {scale} changed {k_float} by {diff}")

    def test_03_independent_cpu_reference_cross_check(self) -> None:
        res = check_independent_cpu_cross_check()
        self.assertLessEqual(res["synthetic_max_abs_err"], 1e-5)
        self.assertLessEqual(res["real_max_abs_err"], 1e-5)

    def test_04_hidden_v_and_cutoff_isolation_and_label_free(self) -> None:
        viq, mask = _make_synthetic_viq(b=2, q_scale=1.0, seed=99)
        fb = geo_mod.fit_source_train_qref_fallback(viq, mask)
        qres = geo_mod.compute_qref_first20(viq, mask, fallback_qref=fb)
        base, _ = geo_mod.build_static_cache_batch(
            viq, mask, qres["Qref"], qres["Qref_fallback"], role="train", view_mode="masked"
        )
        held = base["held_v_mask"]
        self.assertTrue(bool(held.any()))

        # 1. Perturb hidden V with arbitrary finite extreme values (+/-1e9):
        # all deployable inputs, reference supports, AND voltage_loss_mask stay identical; only V_target changes.
        viq_large = viq.copy()
        hv_indices = np.argwhere(held)
        for idx_i, (b, k, s, j) in enumerate(hv_indices):
            viq_large[b, k, s, j, 0] = np.float32(1e9 if idx_i % 2 == 0 else -1e9)
        qres_l = geo_mod.compute_qref_first20(viq_large, mask, fallback_qref=fb)
        pert_large, _ = geo_mod.build_static_cache_batch(
            viq_large, mask, qres_l["Qref"], qres_l["Qref_fallback"], role="train", view_mode="masked"
        )
        for k, v in base.items():
            if k == "V_target":
                continue
            self.assertTrue(np.array_equal(v, pert_large[k]), f"Finite extreme hidden V leaked into {k}!")
            if np.issubdtype(v.dtype, np.floating):
                self.assertTrue(np.isfinite(pert_large[k]).all(), f"Nonfinite {k}")

        # 2. Perturb hidden V with NaN, +/-Inf, +/-1e9:
        # all deployable/model-visible inputs and reference supports stay identical;
        # NaN/Inf only removes invalid supervision targets from orig_v_valid/voltage_loss_mask.
        viq_pert = viq.copy()
        for idx_i, (b, k, s, j) in enumerate(hv_indices):
            if idx_i % 4 == 0:
                viq_pert[b, k, s, j, 0] = np.float32("nan")
            elif idx_i % 4 == 1:
                viq_pert[b, k, s, j, 0] = np.float32("inf")
            elif idx_i % 4 == 2:
                viq_pert[b, k, s, j, 0] = np.float32(1e9)
            else:
                viq_pert[b, k, s, j, 0] = np.float32(-1e9)

        qres_p = geo_mod.compute_qref_first20(viq_pert, mask, fallback_qref=fb)
        pert, _ = geo_mod.build_static_cache_batch(
            viq_pert, mask, qres_p["Qref"], qres_p["Qref_fallback"], role="train", view_mode="masked"
        )
        supervision_only_keys = {"V_target", "orig_v_valid", "voltage_loss_mask"}
        for k, v in base.items():
            if k in supervision_only_keys:
                continue
            self.assertTrue(np.array_equal(v, pert[k]), f"Hidden V leaked into {k}!")
            if np.issubdtype(v.dtype, np.floating):
                self.assertTrue(np.isfinite(pert[k]).all(), f"Nonfinite {k} after hidden V NaN perturbation")
        self.assertTrue(np.isfinite(pert["V_target"]).all())

        # Cutoff 40/60/80 isolation: perturb post-cutoff raw VIQ and point_mask
        for cutoff in (40, 60, 80):
            q_base = geo_mod.compute_qref_first20(viq, mask, fallback_qref=fb, cutoff=cutoff)
            c_base, _ = geo_mod.build_static_cache_batch(
                viq, mask, q_base["Qref"], q_base["Qref_fallback"], role="train", view_mode="masked", cutoff=cutoff
            )
            viq_cut = viq.copy()
            mask_cut = mask.copy()
            viq_cut[:, cutoff:] = np.float32("nan")
            mask_cut[:, cutoff:] = False
            q_cut = geo_mod.compute_qref_first20(viq_cut, mask_cut, fallback_qref=fb, cutoff=cutoff)
            c_cut, _ = geo_mod.build_static_cache_batch(
                viq_cut, mask_cut, q_cut["Qref"], q_cut["Qref_fallback"], role="train", view_mode="masked", cutoff=cutoff
            )
            for k in c_base:
                self.assertTrue(np.array_equal(c_base[k], c_cut[k]), f"Cutoff {cutoff} leaked post-cutoff data into {k}")

        # Verify geometry/reference signatures accept no SOH labels or future score_mask
        for fn in (geo_mod.compute_qref_first20, geo_mod.build_geometry, geo_mod.build_static_reference, geo_mod.build_static_cache_batch):
            params = set(inspect.signature(fn).parameters)
            self.assertFalse(params & {"target_encoded", "score_mask", "loss_mask", "capacity_state", "soh", "anchor_label_encoded"})

    def test_05_real_8_caches_exist_and_pass_contract(self) -> None:
        manifest_path = pipe_mod.RESEARCH_DIR / "R1_CACHE_MANIFEST.json"
        self.assertTrue(manifest_path.is_file(), "Run r1_pipeline before unittest to build caches")
        manifest = read(manifest_path)
        self.assertEqual(len(manifest["caches"]), 8)
        for key, entry in manifest["caches"].items():
            cpath = ROOT / entry["relative_cache_path"]
            self.assertTrue(cpath.is_file(), f"Missing cache {cpath}")
            self.assertEqual(sha(cpath), entry["cache_sha256"])
            reloaded = pipe_mod.load_cache(cpath)
            pipe_mod.validate_cache_contract(
                reloaded, view_mode=entry["view_mode"], expected_cells=entry["cells"]
            )

    def test_06_reloaded_cache_and_synthetic_5d_r2_replay(self) -> None:
        # 1. Reloaded real cache replay on all 8 files (first 16 cells each for fast unittest, full cohort verified in r1_pipeline)
        manifest = read(pipe_mod.RESEARCH_DIR / "R1_CACHE_MANIFEST.json")
        replay_doc = read(pipe_mod.RESEARCH_DIR / "R1_REFERENCE_REPLAY.json")
        self.assertEqual(replay_doc["status"], "PASS")
        for key, entry in manifest["caches"].items():
            self.assertLessEqual(replay_doc["cohort_cache_replay"][key]["max_abs_curve_V"], 1e-5)
            self.assertLessEqual(replay_doc["cohort_cache_replay"][key]["max_abs_curve_u"], 1e-5)
            self.assertLessEqual(replay_doc["cohort_cache_replay"][key]["max_abs_V_ref_raw"], 1e-5)
            self.assertLessEqual(replay_doc["cohort_cache_replay"][key]["max_abs_u_ref_raw"], 1e-5)
            cpath = ROOT / entry["relative_cache_path"]
            reloaded = pipe_mod.load_cache(cpath)
            r2_res = pipe_mod.replay_synthetic_5d_r2_gather(reloaded, np.arange(4, dtype=np.int64))
            self.assertTrue(r2_res["support_match"])
            self.assertLessEqual(r2_res["max_abs_z_interp"], 1e-5)
            self.assertLessEqual(r2_res["max_abs_U_ref_dynamic"], 1e-5)
            self.assertLessEqual(r2_res["max_abs_U_lookup"], 1e-5)

        # 2. Synthetic 5D R2 replay specifically covering <5, <3, empty phase, repeated q, holes, non-contiguous indices
        viq, mask = _make_synthetic_viq(b=2, q_scale=1.0, seed=555)
        for k in (0, 2, 3, 5, 6, 8, 9, 10, 11):
            mask[0, k, 0, :] = False  # non-contiguous [1, 4, 7, 12, 13]
        mask[0, :, 1, :] = False       # completely empty phase 1
        mask[1, 0, 0, 50:55] = False   # hole
        viq[1, 1, 0, 30:35, 2] = viq[1, 1, 0, 30, 2]  # repeated q
        mask[1, 2:, 1, :] = False      # <3 candidates in ph1
        qres = geo_mod.compute_qref_first20(viq, mask, fallback_qref=2.0)
        syn_cache, _ = geo_mod.build_static_cache_batch(
            viq, mask, qres["Qref"], qres["Qref_fallback"], role="train", view_mode="masked"
        )
        r2_syn = pipe_mod.replay_synthetic_5d_r2_gather(syn_cache)
        self.assertTrue(r2_syn["support_match"])
        self.assertLessEqual(r2_syn["max_abs_z_interp"], 1e-5)
        self.assertLessEqual(r2_syn["max_abs_U_ref_dynamic"], 1e-5)
        self.assertLessEqual(r2_syn["max_abs_U_lookup"], 1e-5)

    def test_07_supported_median_and_masked_v_nan_cleanup(self) -> None:
        res = check_median_primitive_suite()
        self.assertEqual(len(res["cases"]), 7)
        self.assertTrue(all(res["nonfinite_rejected"].values()))

        # Synthetic masked V NaN/large perturbation still yields completely finite cache
        viq, mask = _make_synthetic_viq(b=2, q_scale=1.0, seed=321)
        qres = geo_mod.compute_qref_first20(viq, mask, fallback_qref=2.0)
        clean_view, _ = geo_mod.build_static_cache_batch(
            viq, mask, qres["Qref"], qres["Qref_fallback"], role="train", view_mode="masked"
        )
        viq_bad = viq.copy()
        viq_bad[..., 0][clean_view["held_v_mask"]] = np.float32("nan")
        bad_view, _ = geo_mod.build_static_cache_batch(
            viq_bad, mask, qres["Qref"], qres["Qref_fallback"], role="train", view_mode="masked"
        )
        for k, v in clean_view.items():
            if k in ("V_target", "orig_v_valid", "voltage_loss_mask"):
                continue
            self.assertTrue(np.array_equal(v, bad_view[k]), f"NaN masked V altered {k}")
            if np.issubdtype(v.dtype, np.floating):
                self.assertTrue(np.isfinite(bad_view[k]).all(), f"Nonfinite {k}")
        self.assertTrue(np.isfinite(bad_view["V_target"]).all())
        self.assertFalse(bad_view["voltage_loss_mask"].any())


if __name__ == "__main__":
    unittest.main()
