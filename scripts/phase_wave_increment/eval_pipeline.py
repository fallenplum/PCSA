"""Core W1-W3 evaluation pipeline (preflight, features, w1, w2, w3, aggregate, verify).

Strictly enforces:
  - Train_578 ONLY; zero VAL_183 / Test_171 / mixed *_notest.* access
  - Separated readers for early features vs future SOH labels
  - Replicate-level scoring (never averaging predictions across seeds/perms)
  - Randomized anonymous group IDs in exported CSVs (no raw group ID or mapping)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import gzip
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.phase_wave_increment.krr_engine import (
    GAMMA_GRID,
    LAMBDA_GRID,
    fit_predict_pairwise_krr_cv,
)
from scripts.phase_wave_increment.local_raw_features import EVENT_TYPES, W3_EPI_SEEDS
from scripts.phase_wave_increment.w2_features import W_PI_SEEDS, build_w2_wave_blocks
from scripts.phase_wave_increment.wave_pair_core import (
    ASSIGN,
    check_assignment,
    edges,
    group_loss,
    simultaneous,
)

SEEDS: Tuple[int, ...] = (7, 42, 123, 2024, 3407)
PREFIXES: Tuple[int, ...] = (10, 25, 50, 100)
ARMS_V5B: Tuple[str, ...] = ("A0", "Local", "G7")
S50_IDX = 2
H200_SL = slice(190, 200)  # h = 191..200 => cycles 241..250
H500_SL = slice(490, 500)  # h = 491..500 => cycles 541..550

W2_FAMILY: Tuple[Tuple[str, str, str], ...] = (
    ("W_vs_Z", "Z", "W"),
    ("W_vs_C", "C", "W"),
    ("W_vs_Cabs", "Cabs", "W"),
    ("W_vs_I", "I", "W"),
    ("W_vs_Q", "Q", "W"),
    ("W_vs_B0", "B0", "W"),
    ("W_vs_Bsort", "Bsort", "W"),
    ("W_vs_Wpi", "Wpi", "W"),
)
W3_FAMILY: Tuple[Tuple[str, str, str], ...] = (
    ("W3_E2_vs_W3_E0", "W3_E0", "W3_E2"),
    ("W3_E2_vs_W3_E1", "W3_E1", "W3_E2"),
    ("W3_E2_vs_W3_Epi", "W3_Epi", "W3_E2"),
    ("W3_E2_vs_W3_Ecoarse", "W3_Ecoarse", "W3_E2"),
    ("W3_E2_vs_C", "C", "W3_E2"),
    ("W3_E2_vs_B0", "B0", "W3_E2"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _setup_v5_lite(v5_data: Path, v5_out: Path) -> Any:
    import sys

    for p in (str(v5_data), str(v5_out)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import scripts as _scripts_pkg

    vs = str(v5_data / "scripts")
    if vs not in _scripts_pkg.__path__:
        _scripts_pkg.__path__.append(vs)
    from scripts.phase_electrossm_lite import run_electrossm_lite as lite

    return lite


def _load_v5b_features_only(v5_out: Path) -> Dict[str, Any]:
    """Read ONLY non-label arrays from train.pt (never returns labels!)."""
    import torch

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    wave = {k: v.numpy() for k, v in data["wave"].items()}
    return {
        "wave": wave,
        "groups": np.asarray(data["groups"], dtype=np.int64),
        "domains": np.asarray(data["domains"], dtype=str),
        "fold": np.asarray(data["fold"], dtype=np.int64),
        "anchor": np.asarray(data["anchor"], dtype=np.float64),
    }


def _load_v5b_labels_for_scorer(v5_out: Path) -> Dict[str, np.ndarray]:
    """Separated label loader: ONLY used inside preflight, w1 scorer, and outer fit y_fit."""
    import torch

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    return {
        "soh_target": data["labels"]["soh_target"].numpy().astype(np.float64),
        "soh_label_valid": data["labels"]["soh_label_valid"].numpy().astype(bool),
        "eol_cycle_number": data["labels"]["eol_cycle_number"].numpy().astype(np.int64),
        "groups": np.asarray(data["groups"], dtype=np.int64),
        "domains": np.asarray(data["domains"], dtype=str),
        "fold": np.asarray(data["fold"], dtype=np.int64),
    }


def _load_assignment_checked(assignment_csv: Path) -> List[Dict[str, Any]]:
    raw = assignment_csv.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(raw).hexdigest() == ASSIGN, "assignment.csv SHA mismatch"
    import io

    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    rows.sort(key=lambda r: int(r["index"]))
    assert len(rows) == 578
    return rows


def _window_mean(soh: np.ndarray, valid: np.ndarray, c_lo: int, c_hi: int, min_pts: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """1-based inclusive cycle window [c_lo, c_hi] -> (mean, valid_bool)."""
    s_w = soh[:, c_lo - 1 : c_hi]
    v_w = valid[:, c_lo - 1 : c_hi] & np.isfinite(s_w)
    cnt = v_w.sum(axis=1)
    ok = cnt >= min_pts
    num = np.where(v_w, s_w, 0.0).sum(axis=1)
    out = np.where(ok, num / np.maximum(cnt, 1), np.nan)
    return out, ok


def _future_window_valid(soh: np.ndarray, valid: np.ndarray, eol: np.ndarray, c_lo: int, c_hi: int, min_pts: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    n = soh.shape[0]
    vm = valid.copy()
    for i in range(n):
        e = int(eol[i])
        if e < vm.shape[1]:
            vm[i, e:] = False
    return _window_mean(soh, vm, c_lo, c_hi, min_pts=min_pts)


def _pair_metrics_by_group(
    y: np.ndarray,
    p_diff_pairs: np.ndarray,  # [n_pairs] predicted (p_i - p_j)
    groups: np.ndarray,
    ij: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute per-group MSE(x1e6), MAE(pp), dir_all, n_dir_all, dir_ge1pp, n_dir_ge1pp, n_pairs."""
    ii, jj = ij
    ids, gi, n_p = np.unique(groups[ii], return_inverse=True, return_counts=True)
    y_d = y[ii] - y[jj]
    err = p_diff_pairs - y_d
    assert np.all(np.isfinite(err)), "Non-finite pair error!"
    mse_g = np.bincount(gi, weights=err * err) * 1e6 / n_p
    mae_g = np.bincount(gi, weights=np.abs(err)) * 100.0 / n_p

    # Direction accuracy: y_d != 0; tie in prediction -> 0.5
    nz = np.abs(y_d) > 1e-12
    hit = np.where(np.abs(p_diff_pairs) <= 1e-12, 0.5, (np.sign(p_diff_pairs) == np.sign(y_d)).astype(np.float64))
    n_dir = np.bincount(gi[nz], minlength=len(ids))
    s_dir = np.bincount(gi[nz], weights=hit[nz], minlength=len(ids))
    dir_all = np.where(n_dir > 0, s_dir / np.maximum(n_dir, 1), np.nan)

    ge1 = np.abs(y_d) >= 0.01 - 1e-12
    n_ge1 = np.bincount(gi[ge1], minlength=len(ids))
    s_ge1 = np.bincount(gi[ge1], weights=hit[ge1], minlength=len(ids))
    dir_ge1 = np.where(n_ge1 > 0, s_ge1 / np.maximum(n_ge1, 1), np.nan)

    return {
        "group_ids": ids,
        "n_pairs": n_p,
        "mse": mse_g,
        "mae": mae_g,
        "dir_all": dir_all,
        "n_dir_all": n_dir,
        "dir_ge1pp": dir_ge1,
        "n_dir_ge1pp": n_ge1,
    }


def _verify_pair_metrics_with_core(y: np.ndarray, p: np.ndarray, groups: np.ndarray, ij: Tuple[np.ndarray, np.ndarray]) -> Dict[str, np.ndarray]:
    ids0, mse0, mae0, np0 = group_loss(y, p, groups, ij)
    out = _pair_metrics_by_group(y, p[ij[0]] - p[ij[1]], groups, ij)
    assert np.array_equal(ids0, out["group_ids"])
    np.testing.assert_allclose(mse0, out["mse"], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(mae0, out["mae"], atol=1e-9, rtol=1e-9)
    assert np.array_equal(np0, out["n_pairs"])
    return out


def _deterministic_disjoint_pairs(ij: Tuple[np.ndarray, np.ndarray], groups: np.ndarray, match_ab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Non-overlapping cell matching inside each group using ONLY early |B_i-B_j| + |dAB_i-dAB_j|."""
    ii, jj = ij
    sel = []
    for gid in np.unique(groups[ii]):
        idx_e = np.flatnonzero(groups[ii] == gid)
        # Sort edges deterministically by early distance then (i, j)
        cand = sorted(
            idx_e.tolist(),
            key=lambda e: (float(np.sum(np.abs(match_ab[ii[e]] - match_ab[jj[e]]))), int(ii[e]), int(jj[e])),
        )
        used: set[int] = set()
        for e in cand:
            a, b = int(ii[e]), int(jj[e])
            if a not in used and b not in used:
                used.add(a)
                used.add(b)
                sel.append(e)
    sel.sort()
    return ii[sel], jj[sel]


def run_preflight(
    v5_out: Path,
    v5_data: Path,
    cr_final_out: Path,
    local_bundle_npz: Path,
    assignment_csv: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    report_dir.mkdir(parents=True, exist_ok=True)
    assign = _load_assignment_checked(assignment_csv)
    prep = json.loads((v5_out / "prepared.json").read_text(encoding="utf-8"))
    for fn, exp in prep["files"].items():
        assert sha256_file(v5_out / fn) == exp, f"V5b prepared SHA mismatch: {fn}"

    # Verify all 75 e60.pt present
    n_e60 = 0
    for k in range(5):
        for sd in SEEDS:
            for arm in ARMS_V5B:
                p = v5_out / f"f{k}_s{sd}_{arm}" / "e60.pt"
                assert p.is_file(), f"Missing {p}"
                n_e60 += 1

    lite = _setup_v5_lite(v5_data, v5_out)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    feat = _load_v5b_features_only(v5_out)
    y_all, v_all, eol_all = lbl["soh_target"], lbl["soh_label_valid"], lbl["eol_cycle_number"]
    groups, domains, fold = lbl["groups"], lbl["domains"], lbl["fold"]
    anchor = feat["anchor"]

    # Check assignment ordering matches train.pt
    for r in assign:
        i = int(r["index"])
        assert domains[i] == r["domain"] and int(groups[i]) == int(r["group"]) and int(fold[i]) == int(r["fold"])

    # Channel semantics check on x9
    x9 = feat["wave"]["x9"]
    st = feat["wave"]["step_id"]
    assert x9.shape == (578, 100, 192, 9) and st.shape == (578, 100, 192)
    chg_i_med = float(np.median(x9[st == 0, 0].astype(np.float64)))
    dis_i_med = float(np.median(x9[st == 2, 0].astype(np.float64)))
    rst_i_abs_p95 = float(np.percentile(np.abs(x9[st == 1, 0].astype(np.float64)), 95))
    assert chg_i_med > 0.0 and dis_i_med < 0.0 and rst_i_abs_p95 < 0.05, f"Unexpected x9 current sign: {chg_i_med}, {dis_i_med}, {rst_i_abs_p95}"

    # Verify historical V5b parity (G7≈847.57, Local≈982.40, A0≈1000.25, tol=0.02)
    from scripts.phase_cr_final.cr_final_fusion import build_weight_dict, score_fusion_unit

    w_dict = build_weight_dict(5000)
    w_sub = {"w25": w_dict["w25"], "w100": w_dict["w100"]}
    # Store full [578, 5, 4, 4] SSE per arm
    arm_bsq = {a: np.zeros((578, 5, 4, 4), dtype=np.float64) for a in ARMS_V5B}
    m0_bsq = np.zeros((578, 5, 4, 4), dtype=np.float64)
    fm0_w25_bsq = np.zeros((578, 5, 4, 4), dtype=np.float64)
    b_n = np.zeros((578, 4, 4), dtype=np.int32)
    r_val = np.zeros((578, 4), dtype=bool)
    m0_avail = True
    M_B3 = lite.build_b3_interp_matrix_fp64()
    cf_cache = cr_final_out / "cache"

    for k in range(5):
        held = np.asarray(torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)["held"], dtype=np.int64)
        for zi, sd in enumerate(SEEDS):
            ds_arm = {a: torch.load(v5_out / f"f{k}_s{sd}_{a}" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64) for a in ARMS_V5B}
            cf_p = cf_cache / f"fit_f{k}_s{sd}.npz"
            if cf_p.is_file():
                with np.load(cf_p, allow_pickle=False) as zcf:
                    cf_names = [str(x) for x in zcf["arm_names"]]
                    m0_d = zcf["knots_main"][cf_names.index("M0")] @ M_B3
            else:
                m0_avail = False
                m0_d = np.zeros_like(ds_arm["G7"])
            f_res = score_fusion_unit(y_all[held], v_all[held], eol_all[held], ds_arm["G7"], m0_d, {"Local": ds_arm["Local"], "A0": ds_arm["A0"]}, w_sub, PREFIXES, decompose_weights=())
            if zi == 0:
                b_n[held] = f_res["b_n"]
                r_val[held] = f_res["valid_cp"]
            arm_bsq["G7"][held, zi] = f_res["g7_bsq"]
            arm_bsq["Local"][held, zi] = f_res["br_fuse_bsq"][0, 1]
            arm_bsq["A0"][held, zi] = f_res["br_fuse_bsq"][1, 1]
            m0_bsq[held, zi] = f_res["m0_fuse_bsq"][1]
            fm0_w25_bsq[held, zi] = f_res["m0_fuse_bsq"][0]

    assert int(r_val.sum()) == 2309 and [int(r_val[:, i].sum()) for i in range(4)] == [578, 578, 575, 578]
    nt = np.maximum(b_n.sum(axis=-1), 1)
    cp = r_val.sum(axis=1)
    def _mean_mse(bsq: np.ndarray) -> float:
        return float((np.where(r_val[:, None, :, None], bsq / nt[:, None, :, None], 0.0).sum(axis=(2, 3)) / cp[:, None]).mean())

    got_g7 = _mean_mse(arm_bsq["G7"])
    got_loc = _mean_mse(arm_bsq["Local"])
    got_a0 = _mean_mse(arm_bsq["A0"])
    assert abs(got_g7 - 847.5656) <= 0.02, f"G7 parity fail: {got_g7}"
    assert abs(got_loc - 982.40) <= 0.02, f"Local parity fail: {got_loc}"
    assert abs(got_a0 - 1000.25) <= 0.02, f"A0 parity fail: {got_a0}"
    got_m0 = _mean_mse(m0_bsq) if m0_avail else float("nan")
    got_fm0 = _mean_mse(fm0_w25_bsq) if m0_avail else float("nan")
    if m0_avail:
        assert abs(got_m0 - 1158.5791) <= 0.02, f"M0 parity fail: {got_m0}"
        assert abs(got_fm0 - 715.5605) <= 0.02, f"F_M0_w25 parity fail: {got_fm0}"

    # Audit causal early SOH (from local raw bundle) vs train.pt soh_target[:, :50] (for c <= eol)
    with np.load(local_bundle_npz, allow_pickle=False) as zb:
        s_raw = zb["soh_early"].astype(np.float64)
        sv_raw = zb["soh_early_valid"].astype(bool)
        A_r, B_r, A_ok, B_ok, a50_r = zb["A"], zb["B"], zb["A_ok"].astype(bool), zb["B_ok"].astype(bool), zb["a50"]

    diffs_pt = []
    n_eol_le50 = int((eol_all <= 50).sum())
    n_val_mismatch = 0
    for i in range(578):
        e50 = min(int(eol_all[i]), 50)
        for c0 in range(e50):
            if sv_raw[i, c0] != v_all[i, c0]:
                n_val_mismatch += 1
            if sv_raw[i, c0] and v_all[i, c0]:
                diffs_pt.append(abs(s_raw[i, c0] - y_all[i, c0]))
    A_lbl, A_lok = _future_window_valid(y_all, v_all, eol_all, 1, 10, 8)
    B_lbl, B_lok = _future_window_valid(y_all, v_all, eol_all, 41, 50, 8)
    ab_both = A_ok & A_lok & B_ok & B_lok
    max_ab_diff = max(
        float(np.max(np.abs(A_r[A_ok & A_lok] - A_lbl[A_ok & A_lok]))) if (A_ok & A_lok).any() else 0.0,
        float(np.max(np.abs(B_r[B_ok & B_lok] - B_lbl[B_ok & B_lok]))) if (B_ok & B_lok).any() else 0.0,
    )

    # Audit y(50) vs anchor[:, 2] (a_50)
    y50_ok = v_all[:, 49] & (eol_all >= 50)
    a50_v = np.isfinite(anchor[:, 2])
    anc_raw_diff = float(np.max(np.abs(anchor[a50_v & np.isfinite(a50_r), 2] - a50_r[a50_v & np.isfinite(a50_r)])))
    y50_vs_a50 = np.abs(y_all[y50_ok & a50_v, 49] - anchor[y50_ok & a50_v, 2])

    # Check if V5c-C1 checkpoint exists anywhere read-only
    v5c_c1_present = Path("/data1/chen_home/phase6_v5c_05e0be5/c1").exists()

    out = {
        "status": "PASS",
        "v5b_e60_files_verified": n_e60,
        "valid_prefix_pairs": 2309,
        "valid_by_S": [578, 578, 575, 578],
        "x9_channel_check": {
            "shape": list(x9.shape),
            "chg_i_median": chg_i_med,
            "dis_i_median": dis_i_med,
            "rest_abs_i_p95": rst_i_abs_p95,
        },
        "v5b_parity_x1e6": {"G7": got_g7, "Local": got_loc, "A0": got_a0, "tol": 0.02},
        "cr_final_parity_x1e6": {"available": m0_avail, "M0": got_m0, "F_M0_w25": got_fm0, "tol": 0.02},
        "early_soh_vs_label_audit": {
            "n_eol_le_50": n_eol_le50,
            "n_valid_mask_mismatches_within_eol50": n_val_mismatch,
            "n_compared_points": len(diffs_pt),
            "pt_max_abs_diff": float(np.max(diffs_pt)) if diffs_pt else 0.0,
            "pt_median_abs_diff": float(np.median(diffs_pt)) if diffs_pt else 0.0,
            "ab_window_max_abs_diff": max_ab_diff,
            "n_AB_both_valid": int(ab_both.sum()),
        },
        "y50_vs_a50_audit": {
            "y50_valid_cells": int(y50_ok.sum()),
            "a50_valid_cells": int(a50_v.sum()),
            "a50_train_pt_vs_raw_max_abs_diff": anc_raw_diff,
            "y50_vs_a50_max_abs_diff": float(np.max(y50_vs_a50)) if y50_vs_a50.size else 0.0,
            "y50_vs_a50_p95_abs_diff": float(np.percentile(y50_vs_a50, 95)) if y50_vs_a50.size else 0.0,
            "y50_vs_a50_gt_1e4_cells": int((y50_vs_a50 > 1e-4).sum()),
        },
        "v5c_c1_status": "PRESENT" if v5c_c1_present else "N/A (not available on server)",
        "elapsed_sec": round(time.time() - t0, 2),
        "val_accessed": False,
        "test_accessed": False,
    }
    (report_dir / "preflight.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def build_combined_features(v5_out: Path, local_bundle_npz: Path, cache_dir: Path) -> Dict[str, Any]:
    """Build strictly label-free W2 wave blocks and save combined cache off-repo."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    feat = _load_v5b_features_only(v5_out)  # NO labels loaded here!
    w2 = build_w2_wave_blocks(
        feat["wave"],
        max_s=50,
        run_w_pi=True,
        run_cross_cycle_mid_shuffle=True,
        run_causal_check=True,
    )
    out_p = cache_dir / "w2_wave_blocks_c50.npz"
    np.savez_compressed(
        out_p,
        I_extra=w2["I_extra"],
        Q_extra=w2["Q_extra"],
        B0_extra=w2["B0_extra"],
        W_extra=w2["W_extra"],
        Bsort_extra=w2["Bsort_extra"],
        W_pi_extras=w2["W_pi_extras"],
        w_pi_seeds=np.asarray(W_PI_SEEDS, dtype=np.int64),
        labels_accessed=np.asarray([False]),
    )
    diag = {**w2["diagnostics"], "w2_wave_npz_sha256": sha256_file(out_p), "local_bundle_sha256": sha256_file(local_bundle_npz)}
    (cache_dir / "w2_wave_blocks_c50.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return diag


def _build_stage_masks(lbl: Dict[str, np.ndarray], lb: Dict[str, np.ndarray], h: int = 200) -> Dict[str, Any]:
    """Two-stage pair creation: Stage 1 early-only (A,B from causal raw); Stage 2 future F."""
    y_all, v_all, eol = lbl["soh_target"], lbl["soh_label_valid"], lbl["eol_cycle_number"]
    groups, domains, fold = lbl["groups"], lbl["domains"], lbl["fold"]
    A = lb["A"].astype(np.float64)
    B = lb["B"].astype(np.float64)
    early_ok = lb["A_ok"].astype(bool) & lb["B_ok"].astype(bool)
    f_lo = 50 + h - 9   # 241 for h=200; 541 for h=500
    f_hi = 50 + h       # 250 for h=200; 550 for h=500
    F, f_ok = _future_window_valid(y_all, v_all, eol, f_lo, f_hi, 8)
    d = B - F
    score_ok = early_ok & f_ok & np.isfinite(d)
    match_ab = np.column_stack([B, A - B])
    # Stage 1: early-only candidate & calipered pairs
    ij_all_grp = edges(groups)
    ij_early_cal = edges(groups, eligible=early_ok, match=match_ab, tol=0.005)
    # Stage 2: scorable calipered & uncalipered pairs
    ij_cal = edges(groups, eligible=score_ok, match=match_ab, tol=0.005)
    ij_uncal = edges(groups, eligible=score_ok, match=None)
    # Verify ij_cal == subset of ij_early_cal where both have f_ok
    s_set = set(zip(ij_cal[0].tolist(), ij_cal[1].tolist()))
    e_keep = [(i, j) for i, j in zip(ij_early_cal[0].tolist(), ij_early_cal[1].tolist()) if score_ok[i] and score_ok[j]]
    assert s_set == set(e_keep)

    # Cell exclusion taxonomy (repeat cells only + ALL cells)
    excl_reason = []
    for i in range(578):
        if not lb["A_ok"][i]:
            excl_reason.append("missing_early_A")
        elif not lb["B_ok"][i]:
            excl_reason.append("missing_early_B")
        elif eol[i] <= 50:
            excl_reason.append("early_failure_eol_le_50")
        elif f_ok[i]:
            excl_reason.append("scorable")
        elif eol[i] <= f_hi:
            # Distinguish true failure (last valid SOH <= 0.80) vs right-censored follow-up insufficiency
            e_idx = max(0, int(eol[i]) - 1)
            last_s = float(y_all[i, e_idx]) if v_all[i, e_idx] else float("nan")
            if math.isfinite(last_s) and last_s <= 0.80 + 1e-6:
                excl_reason.append(f"early_failure_eol_le_{f_hi}")
            else:
                excl_reason.append("insufficient_followup_censored")
        else:
            excl_reason.append("window_F_missing_lt8pts")

    return {
        "A": A, "B": B, "F": F, "d": d,
        "early_ok": early_ok, "f_ok": f_ok, "score_ok": score_ok,
        "match_ab": match_ab,
        "ij_all_grp": ij_all_grp, "ij_early_cal": ij_early_cal,
        "ij_cal": ij_cal, "ij_uncal": ij_uncal,
        "excl_reason": np.asarray(excl_reason, dtype="U36"),
    }


def run_w1(
    v5_out: Path,
    local_bundle_npz: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    groups, domains, fold = lbl["groups"], lbl["domains"], lbl["fold"]
    lb = dict(np.load(local_bundle_npz, allow_pickle=False))
    local_meta = json.loads(local_bundle_npz.with_suffix(".json").read_text(encoding="utf-8"))

    st200 = _build_stage_masks(lbl, lb, h=200)
    st500 = _build_stage_masks(lbl, lb, h=500)
    w3_any = lb["w3_valid"].any(axis=1)

    # Coverage funnel CSV (ALL + 10 domains + 5 folds)
    cov_rows = []
    def _cov_row(scope: str, mask: np.ndarray, st: Dict[str, Any], tag: str) -> Dict[str, Any]:
        g_m = groups[mask]
        idx_map = set(np.flatnonzero(mask).tolist())
        def _cnt_p(ij):
            keep = [(i, j) for i, j in zip(ij[0].tolist(), ij[1].tolist()) if i in idx_map and j in idx_map]
            gs = {int(groups[i]) for i, _ in keep}
            cs = {i for i, _ in keep} | {j for _, j in keep}
            return len(gs), len(cs), len(keep)
        g_raw, c_raw, p_raw = _cnt_p(st["ij_all_grp"])
        g_ec, c_ec, p_ec = _cnt_p(st["ij_early_cal"])
        g_sc, c_sc, p_sc = _cnt_p(st["ij_cal"])
        g_un, c_un, p_un = _cnt_p(st["ij_uncal"])
        # Repeat-event pairs (both have >=1 strict W3 event type in common)
        common_w3 = [(i, j) for i, j in zip(st["ij_cal"][0].tolist(), st["ij_cal"][1].tolist())
                     if i in idx_map and j in idx_map and bool((lb["w3_valid"][i] & lb["w3_valid"][j]).any())]
        return {
            "task": tag, "scope": scope, "cells_total": int(mask.sum()),
            "groups_total": len(set(g_m.tolist())),
            "raw_rep_groups": g_raw, "raw_rep_cells": c_raw, "raw_rep_pairs": p_raw,
            "stage1_cal_groups": g_ec, "stage1_cal_cells": c_ec, "stage1_cal_pairs": p_ec,
            "stage2_scorable_cal_groups": g_sc, "stage2_scorable_cal_cells": c_sc, "stage2_scorable_cal_pairs": p_sc,
            "uncal_scorable_groups": g_un, "uncal_scorable_cells": c_un, "uncal_scorable_pairs": p_un,
            "w3_common_cal_groups": len({int(groups[i]) for i, _ in common_w3}),
            "w3_common_cal_cells": len({i for i, _ in common_w3} | {j for _, j in common_w3}),
            "w3_common_cal_pairs": len(common_w3),
            "w3_any_event_cells": int((mask & w3_any).sum()),
        }

    cov_rows.append(_cov_row("ALL", np.ones(578, bool), st200, "S50_h200"))
    for d in sorted(set(domains.tolist())):
        cov_rows.append(_cov_row(f"domain_{d}", domains == d, st200, "S50_h200"))
    for k in range(5):
        cov_rows.append(_cov_row(f"fold_{k}", fold == k, st200, "S50_h200"))
    cov_rows.append(_cov_row("ALL", np.ones(578, bool), st500, "S50_h500"))
    for d in sorted(set(domains.tolist())):
        cov_rows.append(_cov_row(f"domain_{d}", domains == d, st500, "S50_h500"))
    write_csv(report_dir / "coverage.csv", cov_rows)

    # Exclusions CSV (cell-level + W3 event pipeline exclusions)
    ex_rows = []
    # Restrict to cells that appeared in Stage-1 repeat groups (395) AND ALL (578)
    rep_cell_mask = np.zeros(578, bool)
    rep_cell_mask[st200["ij_all_grp"][0]] = True
    rep_cell_mask[st200["ij_all_grp"][1]] = True
    for tag, st in (("S50_h200", st200), ("S50_h500", st500)):
        c_all = Counter(st["excl_reason"].tolist())
        c_rep = Counter(st["excl_reason"][rep_cell_mask].tolist())
        for r_k in sorted(set(c_all) | set(c_rep)):
            ex_rows.append({"stage": tag, "reason": r_k, "count_all_578": c_all[r_k], "count_rep_395": c_rep[r_k]})
    # Also add Stage-1 cal pair dropouts
    s1_drop = Counter()
    for i, j in zip(st200["ij_early_cal"][0].tolist(), st200["ij_early_cal"][1].tolist()):
        if not (st200["score_ok"][i] and st200["score_ok"][j]):
            rs = sorted({str(st200["excl_reason"][i]), str(st200["excl_reason"][j])} - {"scorable"})
            s1_drop["+".join(rs)] += 1
    for r_k, cnt in sorted(s1_drop.items()):
        ex_rows.append({"stage": "S50_h200_stage1_cal_pair_drops", "reason": r_k, "count_all_578": cnt, "count_rep_395": cnt})
    for r_k, cnt in sorted(local_meta["w3_exclusions"].items()):
        ex_rows.append({"stage": "W3_raw_c1_50_events", "reason": r_k, "count_all_578": cnt, "count_rep_395": cnt})
    write_csv(report_dir / "exclusions.csv", ex_rows)

    # Spread stats (group-equal primary + domain-equal + pair-equal + disjoint + sub-window noise + F control)
    spread_rows = []
    for tag, st, ij_key in (
        ("S50_h200_cal_d", st200, "ij_cal"),
        ("S50_h200_uncal_d", st200, "ij_uncal"),
        ("S50_h500_cal_d", st500, "ij_cal"),
        ("S50_h500_uncal_d", st500, "ij_uncal"),
    ):
        ij = st[ij_key]
        if len(ij[0]) == 0:
            continue
        target = st["d"]
        ii, jj = ij
        abs_d = np.abs(target[ii] - target[jj])
        abs_f = np.abs(st["F"][ii] - st["F"][jj])
        ids, mse_z, _, np_g = group_loss(target, np.zeros_like(target), groups, ij)
        _, mse_fz, _, _ = group_loss(st["F"], np.zeros_like(st["F"]), groups, ij)
        # Group-equal quantiles: compute per-group mean indicator & weighted percentiles via group weight
        g_w = np.zeros(len(ii), dtype=np.float64)
        for gid_k, cnt_k in zip(ids, np_g):
            g_w[groups[ii] == gid_k] = 1.0 / (len(ids) * float(cnt_k))
        ord_a = np.argsort(abs_d)
        cw = np.cumsum(g_w[ord_a])
        def _wq(q: float) -> float:
            return float(abs_d[ord_a][min(int(np.searchsorted(cw, q)), len(abs_d) - 1)]) * 100.0
        # Sub-window noise estimate on participating cells (5-cycle consecutive diffs)
        part_c = np.unique(np.r_[ii, jj])
        sdA = lb["sub_diff_A"][part_c]
        sdB = lb["sub_diff_B"][part_c]
        sdA = sdA[np.isfinite(sdA)]
        sdB = sdB[np.isfinite(sdB)]
        # Variance of pair diff under iid noise proxy (sqrt(2) factor on RMS -> x2 on variance)
        noise_dB_rms_pp = float(np.sqrt(np.mean(sdB ** 2)) * 100.0) if sdB.size else float("nan")
        noise_dA_rms_pp = float(np.sqrt(np.mean(sdA ** 2)) * 100.0) if sdA.size else float("nan")
        # Domain-equal & pair-equal zero MSE
        g_doms = np.array([str(domains[np.flatnonzero(groups == g)[0]]) for g in ids])
        dom_mse_z = float(np.mean([mse_z[g_doms == d_nm].mean() for d_nm in sorted(set(g_doms.tolist()))]))
        pair_mse_z = float(np.mean(((target[ii] - target[jj]) ** 2) * 1e6))
        # Disjoint matching check
        ij_dis = _deterministic_disjoint_pairs(ij, groups, st["match_ab"])
        _, mse_dis, _, _ = group_loss(target, np.zeros_like(target), groups, ij_dis)
        spread_rows.append({
            "subset": tag, "groups": len(ids), "cells": len(part_c), "pairs": len(ii),
            "disjoint_pairs": len(ij_dis[0]),
            "abs_diff_med_pp": _wq(0.50), "abs_diff_p75_pp": _wq(0.75), "abs_diff_p90_pp": _wq(0.90),
            "pct_gt_0_5pp": float(100.0 * np.sum(g_w[abs_d > 0.005])),
            "pct_gt_1_0pp": float(100.0 * np.sum(g_w[abs_d > 0.010])),
            "pct_gt_2_0pp": float(100.0 * np.sum(g_w[abs_d > 0.020])),
            "zero_mse_group_eq": float(mse_z.mean()),
            "zero_mse_domain_eq": dom_mse_z,
            "zero_mse_pair_eq": pair_mse_z,
            "zero_mse_disjoint": float(mse_dis.mean()),
            "zero_mse_F_level_group_eq": float(mse_fz.mean()),
            "subwin_noise_A_rms_pp": noise_dA_rms_pp,
            "subwin_noise_B_rms_pp": noise_dB_rms_pp,
        })

    # Subset drops for primary S50_h200_cal_d zero-MSE
    ij_p = st200["ij_cal"]
    ids_p, mse_pz, _, np_p = group_loss(st200["d"], np.zeros_like(st200["d"]), groups, ij_p)
    g_doms_p = np.array([str(domains[np.flatnonzero(groups == g)[0]]) for g in ids_p])
    for lbl_s, keep_m in [
        ("no_RWTH", g_doms_p != "RWTH"),
        ("no_SNL", g_doms_p != "SNL"),
        ("no_RWTH_and_SNL", (g_doms_p != "RWTH") & (g_doms_p != "SNL")),
    ] + [(f"no_domain_{d_nm}", g_doms_p != d_nm) for d_nm in sorted(set(g_doms_p.tolist()))]:
        if keep_m.any():
            spread_rows.append({
                "subset": f"S50_h200_cal_{lbl_s}", "groups": int(keep_m.sum()), "cells": -1,
                "pairs": int(np_p[keep_m].sum()), "disjoint_pairs": -1,
                "abs_diff_med_pp": float("nan"), "abs_diff_p75_pp": float("nan"), "abs_diff_p90_pp": float("nan"),
                "pct_gt_0_5pp": float("nan"), "pct_gt_1_0pp": float("nan"), "pct_gt_2_0pp": float("nan"),
                "zero_mse_group_eq": float(mse_pz[keep_m].mean()),
                "zero_mse_domain_eq": float("nan"), "zero_mse_pair_eq": float("nan"), "zero_mse_disjoint": float("nan"),
                "zero_mse_F_level_group_eq": float("nan"),
                "subwin_noise_A_rms_pp": float("nan"), "subwin_noise_B_rms_pp": float("nan"),
            })
    write_csv(report_dir / "w1_spread.csv", spread_rows)

    # Save anonymized scatter points for Fig 1 (early_diff_l1 vs |d_i-d_j|, NO IDs/group raw numbers!)
    ii, jj = st200["ij_cal"]
    ii_u, jj_u = st200["ij_uncal"]
    rng_sc = np.random.default_rng(2026)
    g_w_u = np.zeros(len(ii_u), dtype=np.float64)
    ids_u, _, np_u = np.unique(groups[ii_u], return_inverse=True, return_counts=True)
    for gk, ck in zip(ids_u, np_u):
        g_w_u[groups[ii_u] == gk] = 1.0 / (len(ids_u) * float(ck))
    early_l1_u = np.max(np.abs(st200["match_ab"][ii_u] - st200["match_ab"][jj_u]), axis=1) * 100.0
    fut_d_u = np.abs(st200["d"][ii_u] - st200["d"][jj_u]) * 100.0
    # Compute binned medians (strictly anonymous!)
    bins_e = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 100.0)]
    bin_stats = []
    for lo, hi in bins_e:
        m = (early_l1_u >= lo) & (early_l1_u < hi)
        if m.any():
            bin_stats.append({"lo_pp": lo, "hi_pp": hi, "n_pairs": int(m.sum()), "calipered": bool(hi <= 0.5), "med_abs_d_pp": float(np.median(fut_d_u[m])), "p75_abs_d_pp": float(np.percentile(fut_d_u[m], 75)), "p90_abs_d_pp": float(np.percentile(fut_d_u[m], 90))})
    # Also save anonymous subsample of scatter points (up to 400 pts, rounded, no IDs)
    pick_n = min(400, len(ii_u))
    pk = rng_sc.choice(len(ii_u), size=pick_n, replace=False) if len(ii_u) > 0 else np.zeros(0, dtype=int)
    w1_meta = {
        "nominal_consistency_audit": local_meta["nominal_consistency_flags"],
        "repeat_groups_audited": local_meta["repeat_groups_audited"],
        "exact_early_soh_duplicate_buckets": local_meta["exact_early_soh_duplicate_buckets"],
        "exact_early_soh_duplicate_cells": local_meta["exact_early_soh_duplicate_cells"],
        "primary_cal_summary": spread_rows[0] if spread_rows else {},
        "bin_stats": bin_stats,
        "scatter_sample": [[round(float(early_l1_u[p]), 3), round(float(fut_d_u[p]), 3), int(early_l1_u[p] <= 0.5 + 1e-9)] for p in pk],
    }
    (report_dir / "w1_summary.json").write_text(json.dumps(w1_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return w1_meta


def _assemble_w2_blocks(lb: Dict[str, np.ndarray], wb: Dict[str, np.ndarray], arm: str, wpi_idx: int = -1, v5b_tr_ev: Optional[np.ndarray] = None) -> Tuple[List[np.ndarray], List[Sequence[int]]]:
    c0 = lb["c0"]
    anc = lb["anchor4"]
    soh = lb["soh_hist"]
    b_c0 = (0, 1, 2, 3, 4, 12)
    b_anc = (3,)
    I_e = wb["I_extra"]
    Q_e = wb["Q_extra"]
    B0_e = wb["B0_extra"]
    if arm == "C0":
        return [c0], [b_c0]
    if arm in ("C", "Cabs", "C_lin"):
        return [c0, anc, soh], [b_c0, b_anc, ()]
    if arm == "C_v5b_compat":
        assert v5b_tr_ev is not None
        return [v5b_tr_ev], [(0, 1, 2, 3, 4, 12, 16)]
    if arm == "I":
        return [c0, anc, soh, I_e], [b_c0, b_anc, (), (10,)]
    if arm == "Q":
        return [c0, anc, soh, I_e, Q_e], [b_c0, b_anc, (), (10,), ()]
    if arm == "B0":
        return [c0, anc, soh, I_e, Q_e, B0_e], [b_c0, b_anc, (), (10,), (), (0, 19, 44, 62)]  # flags kept unscaled
    if arm == "Bsort":
        return [c0, anc, soh, I_e, Q_e, B0_e, wb["Bsort_extra"]], [b_c0, b_anc, (), (10,), (), (0, 19, 44, 62), ()]
    if arm in ("W", "W_lin"):
        return [c0, anc, soh, I_e, Q_e, B0_e, wb["W_extra"]], [b_c0, b_anc, (), (10,), (), (0, 19, 44, 62), ()]
    if arm == "Wpi":
        return [c0, anc, soh, I_e, Q_e, B0_e, wb["W_pi_extras"][wpi_idx]], [b_c0, b_anc, (), (10,), (), (0, 19, 44, 62), ()]
    raise ValueError(f"Unknown W2 arm: {arm}")


def run_w2(
    v5_out: Path,
    local_bundle_npz: Path,
    wave_blocks_npz: Path,
    cache_dir: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    groups, domains, fold = lbl["groups"], lbl["domains"], lbl["fold"]
    y_all, v_all, eol_all = lbl["soh_target"], lbl["soh_label_valid"], lbl["eol_cycle_number"]
    lb = dict(np.load(local_bundle_npz, allow_pickle=False))
    wb = dict(np.load(wave_blocks_npz, allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)
    st500 = _build_stage_masks(lbl, lb, h=500)

    # Check frozen predictions (delta -> d_hat for y(50) & deployment a_50, h=200 & h=500)
    frozen_d200_y = {a: np.full((5, 578), np.nan, dtype=np.float64) for a in ARMS_V5B}
    frozen_d200_a = {a: np.full((5, 578), np.nan, dtype=np.float64) for a in ARMS_V5B}
    frozen_d500_y = {a: np.full((5, 578), np.nan, dtype=np.float64) for a in ARMS_V5B}
    a50 = lb["a50"]
    y50 = np.where(v_all[:, 49] & (eol_all >= 50), y_all[:, 49], np.nan)

    for k in range(5):
        held = np.asarray(torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)["held"], dtype=np.int64)
        for zi, sd in enumerate(SEEDS):
            for arm in ARMS_V5B:
                dl = torch.load(v5_out / f"f{k}_s{sd}_{arm}" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64)
                m200 = np.mean(dl[:, S50_IDX, H200_SL], axis=1)
                m500 = np.mean(dl[:, S50_IDX, H500_SL], axis=1)
                frozen_d200_y[arm][zi, held] = st200["B"][held] - y50[held] - m200
                frozen_d200_a[arm][zi, held] = st200["B"][held] - a50[held] - m200
                frozen_d500_y[arm][zi, held] = st500["B"][held] - y50[held] - m500

    # Main deterministic W2 arms (S=50, h=200) + auxiliary F-level & h=500
    det_arms = ["C0", "C", "Cabs", "C_lin", "W_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W"]
    preds_d200: Dict[str, np.ndarray] = {a: np.full(578, np.nan, dtype=np.float64) for a in ["Z"] + det_arms}
    preds_d200["Z"][:] = 0.0
    preds_wpi = np.full((len(W_PI_SEEDS), 578), np.nan, dtype=np.float64)
    preds_F200: Dict[str, np.ndarray] = {a: np.full(578, np.nan, dtype=np.float64) for a in ["Z", "C", "B0", "W"]}
    preds_F200["Z"][:] = 0.0
    preds_d500: Dict[str, np.ndarray] = {a: np.full(578, np.nan, dtype=np.float64) for a in ["Z", "C", "B0", "W"]}
    preds_d500["Z"][:] = 0.0
    cv_logs: List[Dict[str, Any]] = []

    for k in range(5):
        u_npz = cache_dir / f"w2_fold{k}.npz"
        u_json = cache_dir / f"w2_fold{k}.json"
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
        held_ids = np.asarray(f_pt["held"], dtype=np.int64)
        if u_npz.is_file() and u_json.is_file():
            with np.load(u_npz, allow_pickle=False) as zu:
                for a in det_arms:
                    preds_d200[a][held_ids] = zu[f"d200_{a}"]
                preds_wpi[:, held_ids] = zu["d200_Wpi"]
                for a in ("C", "B0", "W"):
                    preds_F200[a][held_ids] = zu[f"F200_{a}"]
                    preds_d500[a][held_ids] = zu[f"d500_{a}"]
            cv_logs.extend(json.loads(u_json.read_text(encoding="utf-8")))
            continue

        tr_v5 = f_pt["tr"].numpy().astype(np.float64)[:, S50_IDX, :]
        ev_v5 = f_pt["ev"].numpy().astype(np.float64)[:, S50_IDX, :]
        fit_ok200 = st200["score_ok"][fit_ids]
        f_ids2 = fit_ids[fit_ok200]
        y_f2 = st200["d"][f_ids2]
        F_f2 = st200["F"][f_ids2]
        g_f2 = groups[f_ids2]
        fold_save: Dict[str, Any] = {}
        f_logs: List[Dict[str, Any]] = []

        for arm in det_arms:
            if arm == "C_v5b_compat":
                bl_f, bcols = _assemble_w2_blocks(lb, wb, arm, v5b_tr_ev=tr_v5[fit_ok200])
                bl_h, _ = _assemble_w2_blocks(lb, wb, arm, v5b_tr_ev=ev_v5)
            else:
                bl_all, bcols = _assemble_w2_blocks(lb, wb, arm)
                bl_f = [b[f_ids2] for b in bl_all]
                bl_h = [b[held_ids] for b in bl_all]
            mode = "cabs_rbf" if arm == "Cabs" else ("pair_linear" if arm.endswith("_lin") else "pair_rbf")
            ph, info = fit_predict_pairwise_krr_cv(bl_f, bl_h, bcols, y_f2, g_f2, mode=mode)
            preds_d200[arm][held_ids] = ph
            fold_save[f"d200_{arm}"] = ph
            f_logs.append({"fold": k, "task": "d200", "arm": arm, **info})

        # W_pi (20 independent refits with inner CV per repeat!)
        wpi_h = np.zeros((len(W_PI_SEEDS), len(held_ids)), dtype=np.float64)
        for pi in range(len(W_PI_SEEDS)):
            bl_all, bcols = _assemble_w2_blocks(lb, wb, "Wpi", wpi_idx=pi)
            bl_f = [b[f_ids2] for b in bl_all]
            bl_h = [b[held_ids] for b in bl_all]
            ph, info = fit_predict_pairwise_krr_cv(bl_f, bl_h, bcols, y_f2, g_f2, mode="pair_rbf")
            wpi_h[pi] = ph
            if pi == 0:
                f_logs.append({"fold": k, "task": "d200", "arm": "Wpi_r0", **info})
        preds_wpi[:, held_ids] = wpi_h
        fold_save["d200_Wpi"] = wpi_h

        # Auxiliary F-level control (same S=50, h=200 train cells predicting F directly)
        for arm in ("C", "B0", "W"):
            bl_all, bcols = _assemble_w2_blocks(lb, wb, arm)
            ph, info = fit_predict_pairwise_krr_cv([b[f_ids2] for b in bl_all], [b[held_ids] for b in bl_all], bcols, F_f2, g_f2, mode="pair_rbf")
            preds_F200[arm][held_ids] = ph
            fold_save[f"F200_{arm}"] = ph
            f_logs.append({"fold": k, "task": "F200", "arm": arm, **info})

        # Auxiliary h=500
        fit_ok500 = st500["score_ok"][fit_ids]
        f_ids5 = fit_ids[fit_ok500]
        for arm in ("C", "B0", "W"):
            bl_all, bcols = _assemble_w2_blocks(lb, wb, arm)
            ph, info = fit_predict_pairwise_krr_cv([b[f_ids5] for b in bl_all], [b[held_ids] for b in bl_all], bcols, st500["d"][f_ids5], groups[f_ids5], mode="pair_rbf")
            preds_d500[arm][held_ids] = ph
            fold_save[f"d500_{arm}"] = ph
            f_logs.append({"fold": k, "task": "d500", "arm": arm, **info})

        np.savez_compressed(u_npz, **fold_save)
        u_json.write_text(json.dumps(f_logs, indent=2) + "\n", encoding="utf-8")
        cv_logs.extend(f_logs)
        print(f"[W2] fold {k} done ({time.time()-t0:.1f}s)", flush=True)

    # Save predictions cache off-repo for aggregate()
    np.savez_compressed(
        cache_dir / "w2_preds_all.npz",
        **{f"d200_{a}": preds_d200[a] for a in preds_d200},
        d200_Wpi=preds_wpi,
        **{f"F200_{a}": preds_F200[a] for a in preds_F200},
        **{f"d500_{a}": preds_d500[a] for a in preds_d500},
        **{f"f200y_{a}": frozen_d200_y[a] for a in ARMS_V5B},
        **{f"f200a_{a}": frozen_d200_a[a] for a in ARMS_V5B},
        **{f"f500y_{a}": frozen_d500_y[a] for a in ARMS_V5B},
    )
    write_csv(report_dir / "w2_cv_diagnostics.csv", cv_logs)
    return {"status": "PASS", "n_cv_logs": len(cv_logs), "elapsed_sec": round(time.time() - t0, 2)}


def run_w3(
    v5_out: Path,
    local_bundle_npz: Path,
    wave_blocks_npz: Path,
    cache_dir: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    groups, domains, fold = lbl["groups"], lbl["domains"], lbl["fold"]
    lb = dict(np.load(local_bundle_npz, allow_pickle=False))
    wb = dict(np.load(wave_blocks_npz, allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)
    ij_cal = st200["ij_cal"]

    # Base C and B0 blocks
    c_bl, c_bc = _assemble_w2_blocks(lb, wb, "C")
    b0_bl, b0_bc = _assemble_w2_blocks(lb, wb, "B0")

    def _run_w3_variant(tag: str, valid_mat: np.ndarray, e0_m: np.ndarray, e1_m: np.ndarray, e2_m: np.ndarray, epi_m: np.ndarray, coarse_valid: Optional[np.ndarray], coarse_e1: Optional[np.ndarray], coarse_e2: Optional[np.ndarray]) -> Dict[str, Any]:
        arms = ["C", "B0", "W3_E0", "W3_E1", "W3_E2", "W3_Ecoarse"] if coarse_valid is not None else ["C", "B0", "W3_E0", "W3_E1", "W3_E2"]
        preds_et = {a: np.full((3, 578), np.nan, dtype=np.float64) for a in arms}
        preds_epi = np.full((3, len(W3_EPI_SEEDS), 578), np.nan, dtype=np.float64)
        enabled = np.zeros((5, 3), dtype=bool)
        logs: List[Dict[str, Any]] = []

        for k in range(5):
            f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
            fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
            held_ids = np.asarray(f_pt["held"], dtype=np.int64)
            for ei, et in enumerate(EVENT_TYPES):
                vm_f = st200["score_ok"][fit_ids] & valid_mat[fit_ids, ei]
                if coarse_valid is not None:
                    vm_f &= coarse_valid[fit_ids, ei]
                f_ids = fit_ids[vm_f]
                n_rep_g = int(len(np.unique(groups[f_ids][edges(groups[f_ids])[0]]))) if len(edges(groups[f_ids])[0]) > 0 else 0
                if n_rep_g < 5:
                    logs.append({"variant": tag, "fold": k, "event_type": et, "enabled": False, "n_fit_cells": int(f_ids.size), "n_fit_rep_groups": n_rep_g})
                    continue
                enabled[k, ei] = True
                y_f = st200["d"][f_ids]
                g_f = groups[f_ids]

                def _spec(anm: str, pi_i: int = -1):
                    if anm == "C":
                        return c_bl, c_bc
                    if anm == "B0":
                        return b0_bl, b0_bc
                    if anm == "W3_E0":
                        return b0_bl + [e0_m[:, ei]], b0_bc + [(0,)]
                    if anm == "W3_E1":
                        return b0_bl + [e0_m[:, ei], e1_m[:, ei]], b0_bc + [(0,), ()]
                    if anm == "W3_E2":
                        return b0_bl + [e0_m[:, ei], e1_m[:, ei], e2_m[:, ei]], b0_bc + [(0,), (), ()]
                    if anm == "W3_Ecoarse":
                        assert coarse_e1 is not None and coarse_e2 is not None
                        return b0_bl + [e0_m[:, ei], coarse_e1[:, ei], coarse_e2[:, ei]], b0_bc + [(0,), (), ()]
                    return b0_bl + [e0_m[:, ei], e1_m[:, ei], epi_m[:, ei, pi_i]], b0_bc + [(0,), (), ()]

                for anm in arms:
                    bl_a, bc_a = _spec(anm)
                    ph, info = fit_predict_pairwise_krr_cv([b[f_ids] for b in bl_a], [b[held_ids] for b in bl_a], bc_a, y_f, g_f, mode="pair_rbf")
                    preds_et[anm][ei, held_ids] = ph
                    if anm in ("W3_E0", "W3_E1", "W3_E2"):
                        logs.append({"variant": tag, "fold": k, "event_type": et, "enabled": True, "arm": anm, "n_fit_cells": int(f_ids.size), "n_fit_rep_groups": n_rep_g, **info})
                for pi_i in range(len(W3_EPI_SEEDS)):
                    bl_p, bc_p = _spec("W3_Epi", pi_i=pi_i)
                    ph, _ = fit_predict_pairwise_krr_cv([b[f_ids] for b in bl_p], [b[held_ids] for b in bl_p], bc_p, y_f, g_f, mode="pair_rbf")
                    preds_epi[ei, pi_i, held_ids] = ph
            print(f"[W3:{tag}] fold {k} done ({time.time()-t0:.1f}s)", flush=True)

        return {"preds_et": preds_et, "preds_epi": preds_epi, "enabled": enabled, "logs": logs}

    dir_res = _run_w3_variant(
        "direct", lb["w3_valid"], lb["w3_e0"], lb["w3_e1_extra"], lb["w3_e2_extra"], lb["w3_epi_extra"],
        lb["w3_coarse_valid"], lb["w3_coarse_e1"], lb["w3_coarse_e2"],
    )
    rc2_res = _run_w3_variant(
        "rc2", lb["w3_rc2_valid"], lb["w3_rc2_e0"], lb["w3_rc2_e1"], lb["w3_rc2_e2"], lb["w3_rc2_epi"],
        None, None, None,
    )

    np.savez_compressed(
        cache_dir / "w3_preds_all.npz",
        **{f"dir_{a}": dir_res["preds_et"][a] for a in dir_res["preds_et"]},
        dir_W3_Epi=dir_res["preds_epi"],
        dir_enabled=dir_res["enabled"],
        **{f"rc2_{a}": rc2_res["preds_et"][a] for a in rc2_res["preds_et"]},
        rc2_W3_Epi=rc2_res["preds_epi"],
        rc2_enabled=rc2_res["enabled"],
    )
    write_csv(report_dir / "w3_cv_diagnostics.csv", dir_res["logs"] + rc2_res["logs"])

    # Emit w3_repeatability.csv from local_bundle metadata
    local_meta = json.loads(local_bundle_npz.with_suffix(".json").read_text(encoding="utf-8"))
    rep_rows = []
    for et, d in local_meta["w3_repeatability"].items():
        row = {"event_type": et, **{k: v for k, v in d.items() if k != "domain_strict_cells"}}
        for dn, dc in sorted(d["domain_strict_cells"].items()):
            row[f"dom_{dn}"] = dc
        rep_rows.append(row)
    write_csv(report_dir / "w3_repeatability.csv", rep_rows)
    return {"status": "PASS", "dir_enabled": dir_res["enabled"].tolist(), "rc2_enabled": rc2_res["enabled"].tolist(), "elapsed_sec": round(time.time() - t0, 2)}


def _aggregate_arm_stats(pm: Dict[str, np.ndarray], groups: np.ndarray, domains: np.ndarray, folds: np.ndarray) -> Dict[str, Any]:
    ids = pm["group_ids"]
    g_dom = np.array([str(domains[np.flatnonzero(groups == g)[0]]) for g in ids])
    n_p = pm["n_pairs"]
    mse_g = pm["mse"]
    mae_g = pm["mae"]
    da = pm["dir_all"]
    nd = pm["n_dir_all"]
    dg1 = pm["dir_ge1pp"]
    ng1 = pm["n_dir_ge1pp"]
    dom_means = [float(mse_g[g_dom == d].mean()) for d in sorted(set(g_dom.tolist()))]
    da_fin = np.isfinite(da)
    dg1_fin = np.isfinite(dg1)
    return {
        "groups": int(len(ids)),
        "pairs": int(n_p.sum()),
        "mse_group_eq": float(mse_g.mean()),
        "mse_domain_eq": float(np.mean(dom_means)),
        "mse_pair_eq": float(np.sum(mse_g * n_p) / max(int(n_p.sum()), 1)),
        "mae_pp_group_eq": float(mae_g.mean()),
        "dir_all_group_eq": float(da[da_fin].mean()) if da_fin.any() else float("nan"),
        "dir_all_n_groups": int(da_fin.sum()),
        "dir_ge1pp_group_eq": float(dg1[dg1_fin].mean()) if dg1_fin.any() else float("nan"),
        "dir_ge1pp_n_groups": int(dg1_fin.sum()),
        "dir_ge1pp_n_pairs": int(ng1.sum()),
    }


def _render_svgs(report_dir: Path, w1_meta: Dict[str, Any], w2_rows: List[Dict[str, Any]], w3_rows: List[Dict[str, Any]], rep_rows: List[Dict[str, Any]]) -> None:
    # Fig 1: Paired spread (early max diff vs |d_i - d_j|)
    bins = w1_meta.get("bin_stats", [])
    pts = w1_meta.get("scatter_sample", [])
    ymax = max([b["p90_abs_d_pp"] for b in bins] + [p[1] for p in pts[:200]] + [2.5]) * 1.1
    xmax = 12.0
    def sx1(v: float) -> float: return 75.0 + min(max(v, 0.0), xmax) / xmax * 900.0
    def sy1(v: float) -> float: return 290.0 - min(max(v, 0.0), ymax) / ymax * 220.0
    s1 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="360" viewBox="0 0 1060 360">',
        '<rect width="1060" height="360" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">W1 同工况电池早期差异 vs 后续 200 圈衰减差 (Train_578, 匿名子样与分箱分位)</text>',
        f'<line x1="{sx1(0.5):.1f}" y1="60" x2="{sx1(0.5):.1f}" y2="290" stroke="#b91c1c" stroke-dasharray="5,4" stroke-width="1.5"/>',
        f'<text x="{sx1(0.5)+6:.1f}" y="74" font-size="10" fill="#b91c1c">0.5pp 早期匹配阈</text>',
        f'<line x1="75" y1="{sy1(1.0):.1f}" x2="975" y2="{sy1(1.0):.1f}" stroke="#94a3b8" stroke-dasharray="3,3"/>',
        f'<text x="980" y="{sy1(1.0)+4:.1f}" font-size="9.5" fill="#475569">1pp</text>',
        f'<line x1="75" y1="{sy1(2.0):.1f}" x2="975" y2="{sy1(2.0):.1f}" stroke="#94a3b8" stroke-dasharray="3,3"/>',
        f'<text x="980" y="{sy1(2.0)+4:.1f}" font-size="9.5" fill="#475569">2pp</text>',
    ]
    for ex, fy, is_c in pts:
        col = "#0284c7" if is_c else "#cbd5e1"
        s1.append(f'<circle cx="{sx1(ex):.1f}" cy="{sy1(fy):.1f}" r="2.6" fill="{col}" fill-opacity="0.65"/>')
    for b in bins:
        xm = min(0.5 * (b["lo_pp"] + min(b["hi_pp"], xmax)), xmax - 0.3)
        col = "#0369a1" if b["calipered"] else "#334155"
        s1.append(f'<line x1="{sx1(xm):.1f}" y1="{sy1(b["med_abs_d_pp"]):.1f}" x2="{sx1(xm):.1f}" y2="{sy1(b["p90_abs_d_pp"]):.1f}" stroke="{col}" stroke-width="2.2"/>')
        s1.append(f'<circle cx="{sx1(xm):.1f}" cy="{sy1(b["med_abs_d_pp"]):.1f}" r="4.5" fill="{col}"/>')
    ps = w1_meta.get("primary_cal_summary", {})
    s1.append(f'<text x="75" y="325" font-size="11" fill="#0f172a">主匹配样本(≤0.5pp): {ps.get("groups",0)} 组 / {ps.get("cells",0)} 颗 / {ps.get("pairs",0)} 对 | 中位 |d_i-d_j|={ps.get("abs_diff_med_pp",0):.2f}pp, P75={ps.get("abs_diff_p75_pp",0):.2f}pp, P90={ps.get("abs_diff_p90_pp",0):.2f}pp</text>')
    s1.append('<line x1="75" y1="290" x2="975" y2="290" stroke="#475569"/>')
    s1.append('<line x1="75" y1="60" x2="75" y2="290" stroke="#475569"/>')
    s1.append('<text x="520" y="346" font-size="11" text-anchor="middle">早期最大差异 max(|B_i-B_j|, |(A_i-B_i)-(A_j-B_j)|) (pp, 截断至 12pp 展示)</text>')
    s1.append('</g></svg>')
    (report_dir / "fig_w1_spread.svg").write_text("\n".join(s1) + "\n", encoding="utf-8")

    # Fig 2: Family W2 & W3 simultaneous 97.5% max-t CIs
    entries = [(f"W2: {r['comparison']}", r, "#0284c7") for r in w2_rows if r["family"] == "W2_primary"] + \
              [(f"W3: {r['comparison']}", r, "#0f766e") for r in w3_rows if r["family"] == "W3_primary"]
    xs = [0.0]
    for _, r, _ in entries:
        for k in ("sim975_lo", "sim975_hi", "pct95_lo", "pct95_hi"):
            v = r.get(k)
            if v is not None and math.isfinite(float(v)):
                xs.append(float(v))
    x0, x1 = min(xs), max(xs)
    pad = max(0.08 * (x1 - x0), 1.0)
    x0, x1 = x0 - pad, x1 + pad
    def sx2(v: float) -> float: return 260.0 + (v - x0) / max(x1 - x0, 1e-9) * 530.0
    hh2 = 110 + len(entries) * 28
    s2 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{hh2}" viewBox="0 0 1080 {hh2}">',
        f'<rect width="1080" height="{hh2}" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">W2 &amp; W3 主比较族增益与同时 97.5% 区间 (MSE×10⁶, 正值表示候选更优)</text>',
        f'<line x1="{sx2(0):.1f}" y1="58" x2="{sx2(0):.1f}" y2="{hh2-30}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.4"/>',
    ]
    for i, (lbl, r, col) in enumerate(entries):
        yy = 78 + i * 28
        s2.append(f'<text x="20" y="{yy+4}" font-size="10.5">{lbl}</text>')
        g_m = float(r["gain"])
        lo, hi = r.get("sim975_lo"), r.get("sim975_hi")
        if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
            s2.append(f'<line x1="{sx2(float(lo)):.1f}" y1="{yy}" x2="{sx2(float(hi)):.1f}" y2="{yy}" stroke="{col}" stroke-width="2.4"/>')
            s2.append(f'<circle cx="{sx2(g_m):.1f}" cy="{yy}" r="4.2" fill="{col}"/>')
            s2.append(f'<text x="805" y="{yy+4}" font-size="10" fill="{col}">{g_m:+.2f} [{float(lo):+.1f}, {float(hi):+.1f}]</text>')
        else:
            s2.append(f'<text x="805" y="{yy+4}" font-size="10" fill="#64748b">{r.get("status","NA")}</text>')
    s2.append('</g></svg>')
    (report_dir / "fig_w2_gains.svg").write_text("\n".join(s2) + "\n", encoding="utf-8")

    # Fig 3: W3 repeatability (E-E, L-L vs E-L median |d(dV30/dI)|)
    s3 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="320" viewBox="0 0 1060 320">',
        '<rect width="1060" height="320" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">W3 同激励匹配事件响应重复性 (半段内 EE/LL vs 跨半段 EL 中位 |ΔR30|, V/C)</text>',
    ]
    vals = []
    for r in rep_rows:
        for k in ("ee_abs_30s_med", "ll_abs_30s_med", "el_abs_30s_med"):
            v = r.get(k)
            if v is not None and math.isfinite(float(v)):
                vals.append(float(v))
    ym3 = max(vals + [0.05]) * 1.25
    cols3 = (("#0284c7", "ee_abs_30s_med", "EE(1-25)"), ("#0f766e", "ll_abs_30s_med", "LL(26-50)"), ("#d97706", "el_abs_30s_med", "EL(跨半段)"))
    for ei, r in enumerate(rep_rows):
        gx = 130 + ei * 300
        for ci, (col, key, _) in enumerate(cols3):
            v = float(r[key]) if (r.get(key) is not None and math.isfinite(float(r[key]))) else 0.0
            hh = 180.0 * v / ym3
            yt = 250.0 - hh
            xx = gx + ci * 60
            s3.append(f'<rect x="{xx}" y="{yt:.1f}" width="46" height="{hh:.1f}" fill="{col}"/>')
            s3.append(f'<text x="{xx+23}" y="{yt-6:.1f}" font-size="9.5" text-anchor="middle">{v:.4f}</text>')
        s3.append(f'<text x="{gx+83}" y="272" font-size="11" text-anchor="middle">{r["event_type"]} (n={r["n_strict_cells"]})</text>')
    for ci, (col, _, lbl) in enumerate(cols3):
        s3.append(f'<rect x="{680+ci*110}" y="42" width="12" height="12" fill="{col}"/>')
        s3.append(f'<text x="{696+ci*110}" y="52" font-size="10.5">{lbl}</text>')
    s3.append('<line x1="70" y1="250" x2="990" y2="250" stroke="#475569"/>')
    s3.append('</g></svg>')
    (report_dir / "fig_w3_repeatability.svg").write_text("\n".join(s3) + "\n", encoding="utf-8")


def _compute_family_table(
    family_name: str,
    contrasts: Sequence[Tuple[str, str, str]],
    group_mse: Dict[str, Tuple[np.ndarray, np.ndarray]],   # arm -> (ids, mse_g)
    group_dir: Dict[str, Tuple[np.ndarray, np.ndarray]],   # arm -> (ids, dir_all_g)
    domains: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
) -> Tuple[List[Dict[str, Any]], float]:
    # Common group IDs across all arms in family
    id_sets = [set(group_mse[a][0].tolist()) for _, c, x in contrasts for a in (c, x) if a in group_mse]
    if not id_sets:
        return [], float("nan")
    common_ids = np.array(sorted(set.intersection(*id_sets)), dtype=np.int64)
    if len(common_ids) < 2:
        return [{"family": family_name, "comparison": k, "status": "INSUFFICIENT_GROUPS", "groups": len(common_ids), "gain": float("nan"), "sim975_lo": float("nan"), "sim975_hi": float("nan")} for k, _, _ in contrasts], float("nan")

    def _align(d_map, arm):
        ids_a, arr_a = d_map[arm]
        mp = {int(g): float(v) for g, v in zip(ids_a, arr_a)}
        return np.array([mp[int(g)] for g in common_ids], dtype=np.float64)

    gain_mat = np.column_stack([_align(group_mse, ctrl) - _align(group_mse, cand) for _, ctrl, cand in contrasts])
    sim = simultaneous(gain_mat, n_boot=10000, seed=2026)
    g_fold = np.array([int(folds[np.flatnonzero(groups == g)[0]]) for g in common_ids])
    g_dom = np.array([str(domains[np.flatnonzero(groups == g)[0]]) for g in common_ids])

    rows = []
    for ci, (cname, ctrl, cand) in enumerate(contrasts):
        gv = gain_mat[:, ci]
        c_mse = float(_align(group_mse, ctrl).mean())
        x_mse = float(_align(group_mse, cand).mean())
        rel_pct = 100.0 * (c_mse - x_mse) / c_mse if c_mse > 1e-12 else float("nan")
        dc = _align(group_dir, ctrl)
        dx = _align(group_dir, cand)
        dm = np.isfinite(dc) & np.isfinite(dx)
        dir_gain_pp = float(np.mean(dx[dm] - dc[dm]) * 100.0) if dm.any() else float("nan")
        nonempty_f = sorted(set(g_fold.tolist()))
        pos_f = sum(1 for f in nonempty_f if float(gv[g_fold == f].mean()) > 0.0)
        nd = bool(sim["nondegenerate"][ci])
        lo975 = float(sim["lo"][ci]) if nd else float("nan")
        hi975 = float(sim["hi"][ci]) if nd else float("nan")
        # Check single-domain and single-group removal flip
        min_loo_d = min(float(gv[g_dom != d].mean()) for d in set(g_dom.tolist()) if (g_dom != d).any()) if len(set(g_dom.tolist())) > 1 else float(gv.mean())
        min_loo_g = min(float(np.delete(gv, j).mean()) for j in range(len(gv))) if len(gv) > 1 else float(gv.mean())
        rows.append({
            "family": family_name, "comparison": cname, "control": ctrl, "candidate": cand,
            "groups": int(len(common_ids)), "domains": int(len(set(g_dom.tolist()))),
            "nonempty_folds": len(nonempty_f), "folds_positive": pos_f,
            "control_mse": c_mse, "cand_mse": x_mse,
            "gain": float(sim["mean"][ci]), "rel_drop_pct": rel_pct,
            "dir_gain_pp": dir_gain_pp,
            "group_win_rate": float(np.mean(gv > 0.0)),
            "pct95_lo": float(sim["percentile"][0, ci]), "pct95_hi": float(sim["percentile"][1, ci]),
            "sim975_lo": lo975, "sim975_hi": hi975,
            "c_crit": float(sim["critical"]) if math.isfinite(float(sim["critical"])) else float("nan"),
            "min_leave_one_domain_gain": min_loo_d,
            "min_leave_one_group_gain": min_loo_g,
            "status": "OK" if nd else "DEGENERATE_OR_IDENTITY",
        })
    return rows, float(sim["critical"])


def run_aggregate(
    v5_out: Path,
    local_bundle_npz: Path,
    cache_dir: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    groups, domains, folds = lbl["groups"], lbl["domains"], lbl["fold"]
    lb = dict(np.load(local_bundle_npz, allow_pickle=False))
    w1_meta = json.loads((report_dir / "w1_summary.json").read_text(encoding="utf-8"))
    w2p = dict(np.load(cache_dir / "w2_preds_all.npz", allow_pickle=False))
    w3p = dict(np.load(cache_dir / "w3_preds_all.npz", allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)
    st500 = _build_stage_masks(lbl, lb, h=500)
    ij_cal = st200["ij_cal"]
    ij_uncal = st200["ij_uncal"]
    ij_500 = st500["ij_cal"]

    # Randomized anonymous group ID mapping (raw aging_condition_id NEVER exported!)
    uniq_g_all = np.unique(groups)
    perm_rng = np.random.default_rng(20261231)
    perm_idx = perm_rng.permutation(len(uniq_g_all))
    anon_map = {int(uniq_g_all[old]): f"G{new:03d}" for new, old in enumerate(perm_idx)}

    anon_rows: List[Dict[str, Any]] = []
    def _record_anon(task: str, arm: str, pm: Dict[str, np.ndarray]) -> None:
        for gi_i, raw_g in enumerate(pm["group_ids"]):
            dg = str(domains[np.flatnonzero(groups == int(raw_g))[0]])
            fg = int(folds[np.flatnonzero(groups == int(raw_g))[0]])
            anon_rows.append({
                "anon_group": anon_map[int(raw_g)], "domain": dg, "fold": fg,
                "task": task, "arm": arm,
                "n_pairs": int(pm["n_pairs"][gi_i]),
                "mse_x1e6": f"{pm['mse'][gi_i]:.6f}",
                "mae_pp": f"{pm['mae'][gi_i]:.6f}",
                "dir_all": "" if not math.isfinite(pm["dir_all"][gi_i]) else f"{pm['dir_all'][gi_i]:.6f}",
                "n_dir_all": int(pm["n_dir_all"][gi_i]),
                "dir_ge1pp": "" if not math.isfinite(pm["dir_ge1pp"][gi_i]) else f"{pm['dir_ge1pp'][gi_i]:.6f}",
                "n_dir_ge1pp": int(pm["n_dir_ge1pp"][gi_i]),
            })

    # === W2 model table ===
    w2_model_rows = []
    w2_gmse: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    w2_gdir: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    det_list = ["Z", "C0", "C", "Cabs", "C_lin", "W_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W"]
    for arm in det_list:
        pm = _verify_pair_metrics_with_core(st200["d"], w2p[f"d200_{arm}"], groups, ij_cal)
        w2_gmse[arm] = (pm["group_ids"], pm["mse"])
        w2_gdir[arm] = (pm["group_ids"], pm["dir_all"])
        w2_model_rows.append({"task": "S50_h200_cal", "arm": arm, **_aggregate_arm_stats(pm, groups, domains, folds)})
        _record_anon("W2_S50_h200_cal", arm, pm)

    # Wpi (score each repeat, then average group losses!)
    wpi_pms = [_verify_pair_metrics_with_core(st200["d"], w2p["d200_Wpi"][pi], groups, ij_cal) for pi in range(len(W_PI_SEEDS))]
    wpi_pm = {
        "group_ids": wpi_pms[0]["group_ids"], "n_pairs": wpi_pms[0]["n_pairs"],
        "mse": np.mean([x["mse"] for x in wpi_pms], axis=0),
        "mae": np.mean([x["mae"] for x in wpi_pms], axis=0),
        "dir_all": np.nanmean([x["dir_all"] for x in wpi_pms], axis=0),
        "n_dir_all": wpi_pms[0]["n_dir_all"],
        "dir_ge1pp": np.nanmean([x["dir_ge1pp"] for x in wpi_pms], axis=0),
        "n_dir_ge1pp": wpi_pms[0]["n_dir_ge1pp"],
    }
    w2_gmse["Wpi"] = (wpi_pm["group_ids"], wpi_pm["mse"])
    w2_gdir["Wpi"] = (wpi_pm["group_ids"], wpi_pm["dir_all"])
    w2_model_rows.append({"task": "S50_h200_cal", "arm": "Wpi_mean20", **_aggregate_arm_stats(wpi_pm, groups, domains, folds)})
    _record_anon("W2_S50_h200_cal", "Wpi", wpi_pm)

    # Frozen neural models (5 seeds scored individually -> average losses; separate group x seed bootstrap!)
    frozen_seed_mse: Dict[str, np.ndarray] = {}
    for prefix_t, key_p in (("y50", "f200y"), ("a50", "f200a")):
        # Check common finite mask on ij_cal cells
        part_c = np.unique(np.r_[ij_cal[0], ij_cal[1]])
        ok_all = np.all([np.all(np.isfinite(w2p[f"{key_p}_{a}"][:, part_c])) for a in ARMS_V5B])
        if ok_all:
            for a in ARMS_V5B:
                pms = [_verify_pair_metrics_with_core(st200["d"], w2p[f"{key_p}_{a}"][zi], groups, ij_cal) for zi in range(5)]
                pm_a = {
                    "group_ids": pms[0]["group_ids"], "n_pairs": pms[0]["n_pairs"],
                    "mse": np.mean([x["mse"] for x in pms], axis=0),
                    "mae": np.mean([x["mae"] for x in pms], axis=0),
                    "dir_all": np.nanmean([x["dir_all"] for x in pms], axis=0),
                    "n_dir_all": pms[0]["n_dir_all"],
                    "dir_ge1pp": np.nanmean([x["dir_ge1pp"] for x in pms], axis=0),
                    "n_dir_ge1pp": pms[0]["n_dir_ge1pp"],
                }
                nm = f"Frozen_{a}_{prefix_t}"
                frozen_seed_mse[nm] = np.stack([x["mse"] for x in pms], axis=1)  # [G, 5]
                w2_model_rows.append({"task": "S50_h200_cal", "arm": nm, **_aggregate_arm_stats(pm_a, groups, domains, folds)})
                # Fixed 50/50 blend with C (descriptive only)
                b_pms = [_verify_pair_metrics_with_core(st200["d"], 0.5 * w2p["d200_C"] + 0.5 * w2p[f"{key_p}_{a}"][zi], groups, ij_cal) for zi in range(5)]
                pm_b = {
                    "group_ids": b_pms[0]["group_ids"], "n_pairs": b_pms[0]["n_pairs"],
                    "mse": np.mean([x["mse"] for x in b_pms], axis=0),
                    "mae": np.mean([x["mae"] for x in b_pms], axis=0),
                    "dir_all": np.nanmean([x["dir_all"] for x in b_pms], axis=0),
                    "n_dir_all": b_pms[0]["n_dir_all"],
                    "dir_ge1pp": np.nanmean([x["dir_ge1pp"] for x in b_pms], axis=0),
                    "n_dir_ge1pp": b_pms[0]["n_dir_ge1pp"],
                }
                w2_model_rows.append({"task": "S50_h200_cal", "arm": f"Blend50_C_{a}_{prefix_t}", **_aggregate_arm_stats(pm_b, groups, domains, folds)})
        else:
            w2_model_rows.append({"task": "S50_h200_cal", "arm": f"Frozen_{prefix_t}_INCOMPLETE", "groups": 0, "pairs": 0, "mse_group_eq": float("nan")})

    # Auxiliary tasks (uncalipered d200, F-level control, h=500)
    for arm in ("Z", "C", "B0", "W"):
        pm_u = _verify_pair_metrics_with_core(st200["d"], w2p[f"d200_{arm}"], groups, ij_uncal)
        w2_model_rows.append({"task": "S50_h200_uncal_aux", "arm": arm, **_aggregate_arm_stats(pm_u, groups, domains, folds)})
        pm_f = _verify_pair_metrics_with_core(st200["F"], w2p[f"F200_{arm}"], groups, ij_cal)
        w2_model_rows.append({"task": "S50_h200_cal_F_level_aux", "arm": arm, **_aggregate_arm_stats(pm_f, groups, domains, folds)})
        if len(ij_500[0]) > 0:
            pm_5 = _verify_pair_metrics_with_core(st500["d"], w2p[f"d500_{arm}"], groups, ij_500)
            w2_model_rows.append({"task": "S50_h500_cal_aux", "arm": arm, **_aggregate_arm_stats(pm_5, groups, domains, folds)})
    write_csv(report_dir / "w2_models.csv", w2_model_rows)

    # Family W2 primary (97.5% max-t) + secondary descriptive contrasts
    w2_paired_rows, w2_crit = _compute_family_table("W2_primary", W2_FAMILY, w2_gmse, w2_gdir, domains, groups, folds)
    # Append stepwise progression & linear/compat diagnostics (unadjusted 95% pct + separate group x seed for frozen neural)
    step_list = [
        ("C0_vs_Z", "Z", "C0"),
        ("C_vs_C0", "C0", "C"),
        ("I_vs_C", "C", "I"),
        ("Q_vs_I", "I", "Q"),
        ("B0_vs_Q", "Q", "B0"),
        ("W_vs_W_lin", "W_lin", "W"),
        ("C_vs_C_lin", "C_lin", "C"),
        ("C_vs_C_v5b_compat", "C_v5b_compat", "C"),
    ]
    step_rows, _ = _compute_family_table("W2_secondary_stepwise", step_list, w2_gmse, w2_gdir, domains, groups, folds)
    w2_paired_rows.extend(step_rows)
    # Separate group x seed joint bootstrap for frozen neural comparisons
    rng_gs = np.random.default_rng(2026)
    g_ids_cal = w2_gmse["C"][0]
    ng_c = len(g_ids_cal)
    for cname, r_nm, x_nm in [
        ("Frozen_G7_y50_vs_C", "C", "Frozen_G7_y50"),
        ("Frozen_Local_y50_vs_G7", "Frozen_G7_y50", "Frozen_Local_y50"),
        ("Frozen_A0_y50_vs_Local", "Frozen_Local_y50", "Frozen_A0_y50"),
        ("Frozen_A0_y50_vs_G7", "Frozen_G7_y50", "Frozen_A0_y50"),
    ]:
        if x_nm in frozen_seed_mse and (r_nm == "C" or r_nm in frozen_seed_mse):
            rm = w2_gmse["C"][1][:, None].repeat(5, axis=1) if r_nm == "C" else frozen_seed_mse[r_nm]
            xm = frozen_seed_mse[x_nm]
            dm = rm - xm
            gw = rng_gs.multinomial(ng_c, np.full(ng_c, 1.0 / ng_c), size=10000) / float(ng_c)
            sw = rng_gs.multinomial(5, np.full(5, 0.2), size=10000) / 5.0
            draws = np.einsum("bg,gs,bs->b", gw, dm, sw)
            w2_paired_rows.append({
                "family": "W2_neural_group_x_seed", "comparison": cname, "control": r_nm, "candidate": x_nm,
                "groups": ng_c, "domains": -1, "nonempty_folds": -1, "folds_positive": -1,
                "control_mse": float(rm.mean()), "cand_mse": float(xm.mean()),
                "gain": float(dm.mean()), "rel_drop_pct": 100.0 * float(dm.mean()) / max(float(rm.mean()), 1e-12),
                "dir_gain_pp": float("nan"), "group_win_rate": float(np.mean(dm.mean(axis=1) > 0)),
                "pct95_lo": float(np.quantile(draws, 0.025)), "pct95_hi": float(np.quantile(draws, 0.975)),
                "sim975_lo": float("nan"), "sim975_hi": float("nan"), "c_crit": float("nan"),
                "min_leave_one_domain_gain": float("nan"), "min_leave_one_group_gain": float("nan"),
                "status": "DESCRIPTIVE_GROUP_X_SEED",
            })
    write_csv(report_dir / "w2_paired.csv", w2_paired_rows)

    # === W3 evaluation on strict common-event-type pairs inside W1 ij_cal ===
    def _score_w3_subset(prefix: str, valid_mat: np.ndarray, arms: Sequence[str], epi_key: str, en_key: str, fallback_to_C: bool = False):
        en = w3p[en_key]  # [5, 3] bool
        ii, jj = ij_cal
        keep_idx = []
        common_ets = []
        for idx_p, (i, j) in enumerate(zip(ii.tolist(), jj.tolist())):
            fk = int(folds[i])
            cet = [ei for ei in range(3) if en[fk, ei] and valid_mat[i, ei] and valid_mat[j, ei]]
            if cet or fallback_to_C:
                keep_idx.append(idx_p)
                common_ets.append(cet)
        if not keep_idx:
            return {}, {}, np.zeros(0, dtype=int)
        ij_sub = (ii[keep_idx], jj[keep_idx])
        gmse_out, gdir_out = {}, {}
        for anm in arms:
            pdiffs = np.zeros(len(keep_idx), dtype=np.float64)
            arr = w3p[f"{prefix}_{anm}"]
            for p_i, (i, j, cet) in enumerate(zip(ij_sub[0].tolist(), ij_sub[1].tolist(), common_ets)):
                if cet:
                    pdiffs[p_i] = float(np.mean([arr[ei, i] - arr[ei, j] for ei in cet]))
                else:
                    pdiffs[p_i] = float(w2p["d200_C"][i] - w2p["d200_C"][j])
            pm = _pair_metrics_by_group(st200["d"], pdiffs, groups, ij_sub)
            gmse_out[anm] = (pm["group_ids"], pm["mse"])
            gdir_out[anm] = (pm["group_ids"], pm["dir_all"])
            if not fallback_to_C and prefix == "dir":
                _record_anon("W3_direct_common", anm, pm)
        # Epi (20 flips scored individually -> average group losses!)
        pms_e = []
        epi_arr = w3p[epi_key]
        for pi_i in range(len(W3_EPI_SEEDS)):
            pdiffs = np.zeros(len(keep_idx), dtype=np.float64)
            for p_i, (i, j, cet) in enumerate(zip(ij_sub[0].tolist(), ij_sub[1].tolist(), common_ets)):
                if cet:
                    pdiffs[p_i] = float(np.mean([epi_arr[ei, pi_i, i] - epi_arr[ei, pi_i, j] for ei in cet]))
                else:
                    pdiffs[p_i] = float(w2p["d200_C"][i] - w2p["d200_C"][j])
            pms_e.append(_pair_metrics_by_group(st200["d"], pdiffs, groups, ij_sub))
        pm_epi = {
            "group_ids": pms_e[0]["group_ids"], "n_pairs": pms_e[0]["n_pairs"],
            "mse": np.mean([x["mse"] for x in pms_e], axis=0),
            "mae": np.mean([x["mae"] for x in pms_e], axis=0),
            "dir_all": np.nanmean([x["dir_all"] for x in pms_e], axis=0),
            "n_dir_all": pms_e[0]["n_dir_all"],
            "dir_ge1pp": np.nanmean([x["dir_ge1pp"] for x in pms_e], axis=0),
            "n_dir_ge1pp": pms_e[0]["n_dir_ge1pp"],
        }
        gmse_out["W3_Epi"] = (pm_epi["group_ids"], pm_epi["mse"])
        gdir_out["W3_Epi"] = (pm_epi["group_ids"], pm_epi["dir_all"])
        if not fallback_to_C and prefix == "dir":
            _record_anon("W3_direct_common", "W3_Epi", pm_epi)
        return gmse_out, gdir_out, ij_sub[0]

    d_arms = ("C", "B0", "W3_E0", "W3_E1", "W3_E2", "W3_Ecoarse")
    w3_gmse, w3_gdir, _ = _score_w3_subset("dir", lb["w3_valid"], d_arms, "dir_W3_Epi", "dir_enabled", fallback_to_C=False)
    w3_paired_rows, w3_crit = _compute_family_table("W3_primary", W3_FAMILY, w3_gmse, w3_gdir, domains, groups, folds) if w3_gmse else ([], float("nan"))
    # Fallback deployment sensitivity on ALL W1 pairs
    fb_gmse, fb_gdir, _ = _score_w3_subset("dir", lb["w3_valid"], ("C", "W3_E2"), "dir_W3_Epi", "dir_enabled", fallback_to_C=True)
    if fb_gmse:
        fb_rows, _ = _compute_family_table("W3_fallback_all_W1", [("W3_E2_fb_vs_C", "C", "W3_E2")], fb_gmse, fb_gdir, domains, groups, folds)
        w3_paired_rows.extend(fb_rows)
    # RC_2 secondary
    r_arms = ("C", "B0", "W3_E0", "W3_E1", "W3_E2")
    rc_gmse, rc_gdir, _ = _score_w3_subset("rc2", lb["w3_rc2_valid"], r_arms, "rc2_W3_Epi", "rc2_enabled", fallback_to_C=False)
    if rc_gmse:
        rc_rows, _ = _compute_family_table("W3_rc2_secondary", [("RC2_E2_vs_E1", "W3_E1", "W3_E2"), ("RC2_E2_vs_Epi", "W3_Epi", "W3_E2"), ("RC2_E2_vs_C", "C", "W3_E2")], rc_gmse, rc_gdir, domains, groups, folds)
        w3_paired_rows.extend(rc_rows)
    write_csv(report_dir / "w3_paired.csv", w3_paired_rows)

    # Save anonymized group table
    with gzip.open(report_dir / "anon_group_eval.csv.gz", "wt", encoding="utf-8", newline="") as gf:
        w = csv.DictWriter(gf, fieldnames=["anon_group", "domain", "fold", "task", "arm", "n_pairs", "mse_x1e6", "mae_pp", "dir_all", "n_dir_all", "dir_ge1pp", "n_dir_ge1pp"])
        w.writeheader()
        w.writerows(anon_rows)

    # Domains table (ALL 10 domains preserved even if 0!)
    dom_rows = []
    g_ids_w2 = w2_gmse["W"][0]
    g_dom_w2 = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in g_ids_w2])
    for d_nm in sorted(set(domains.tolist())):
        mw = g_dom_w2 == d_nm
        row: Dict[str, Any] = {"domain": d_nm, "w2_groups": int(mw.sum())}
        if mw.any():
            for a in ("Z", "C", "Cabs", "I", "Q", "B0", "Bsort", "W", "Wpi"):
                mp = {int(g): float(v) for g, v in zip(w2_gmse[a][0], w2_gmse[a][1])}
                row[f"w2_{a}_mse"] = float(np.mean([mp[int(g)] for g in g_ids_w2[mw]]))
            row["w2_gain_W_vs_C"] = row["w2_C_mse"] - row["w2_W_mse"]
            row["w2_gain_W_vs_B0"] = row["w2_B0_mse"] - row["w2_W_mse"]
            row["w2_gain_W_vs_Wpi"] = row["w2_Wpi_mse"] - row["w2_W_mse"]
        else:
            for a in ("Z", "C", "Cabs", "I", "Q", "B0", "Bsort", "W", "Wpi"):
                row[f"w2_{a}_mse"] = float("nan")
            row["w2_gain_W_vs_C"] = row["w2_gain_W_vs_B0"] = row["w2_gain_W_vs_Wpi"] = float("nan")
        if w3_gmse:
            g_ids_w3 = w3_gmse["W3_E2"][0]
            g_dom_w3 = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in g_ids_w3])
            m3 = g_dom_w3 == d_nm
            row["w3_groups"] = int(m3.sum())
            if m3.any():
                for a in ("C", "W3_E1", "W3_E2", "W3_Epi"):
                    mp = {int(g): float(v) for g, v in zip(w3_gmse[a][0], w3_gmse[a][1])}
                    row[f"w3_{a}_mse"] = float(np.mean([mp[int(g)] for g in g_ids_w3[m3]]))
                row["w3_gain_E2_vs_C"] = row["w3_C_mse"] - row["w3_W3_E2_mse"]
            else:
                for a in ("C", "W3_E1", "W3_E2", "W3_Epi"):
                    row[f"w3_{a}_mse"] = float("nan")
                row["w3_gain_E2_vs_C"] = float("nan")
        else:
            row["w3_groups"] = 0
        dom_rows.append(row)
    write_csv(report_dir / "domains.csv", dom_rows)

    # Sensitivity CSV (RWTH/SNL/both/LOO-domain/LOO-max-group/disjoint/domain-eq/pair-eq)
    sens_rows = []
    for cname, ctrl, cand in [("W_vs_C", "C", "W"), ("W_vs_B0", "B0", "W"), ("W_vs_Wpi", "Wpi", "W")]:
        c_arr, x_arr = w2_gmse[ctrl][1], w2_gmse[cand][1]
        gv = c_arr - x_arr
        n_p = _verify_pair_metrics_with_core(st200["d"], w2p["d200_W"], groups, ij_cal)["n_pairs"]
        for snm, mk in [
            ("ALL_group_eq", np.ones(len(gv), bool)),
            ("no_RWTH", g_dom_w2 != "RWTH"),
            ("no_SNL", g_dom_w2 != "SNL"),
            ("no_RWTH_and_SNL", (g_dom_w2 != "RWTH") & (g_dom_w2 != "SNL")),
        ] + [(f"no_domain_{d}", g_dom_w2 != d) for d in sorted(set(g_dom_w2.tolist()))]:
            if mk.any():
                sens_rows.append({"family": "W2", "comparison": cname, "subset": snm, "groups": int(mk.sum()), "gain": float(gv[mk].mean())})
        dom_eq = float(np.mean([gv[g_dom_w2 == d].mean() for d in sorted(set(g_dom_w2.tolist()))]))
        pair_eq = float(np.sum(gv * n_p) / max(int(n_p.sum()), 1))
        sens_rows.append({"family": "W2", "comparison": cname, "subset": "domain_equal", "groups": len(gv), "gain": dom_eq})
        sens_rows.append({"family": "W2", "comparison": cname, "subset": "pair_equal", "groups": len(gv), "gain": pair_eq})
        # Leave out highest-impact group
        j_max = int(np.argmax(np.abs(gv - gv.mean())))
        sens_rows.append({"family": "W2", "comparison": cname, "subset": f"no_max_impact_{anon_map[int(g_ids_w2[j_max])]}", "groups": len(gv) - 1, "gain": float(np.delete(gv, j_max).mean())})
        # Disjoint matching check
        ij_dis = _deterministic_disjoint_pairs(ij_cal, groups, st200["match_ab"])
        if cand == "W" and ctrl == "C":
            _, mc_d, _, _ = group_loss(st200["d"], w2p["d200_C"], groups, ij_dis)
            _, mw_d, _, _ = group_loss(st200["d"], w2p["d200_W"], groups, ij_dis)
            sens_rows.append({"family": "W2", "comparison": cname, "subset": "disjoint_pairs", "groups": len(mc_d), "gain": float((mc_d - mw_d).mean())})
    write_csv(report_dir / "sensitivity.csv", sens_rows)

    # Decision rule (strictly matching preregistration.json)
    dec = _compute_decision(w2_paired_rows, w3_paired_rows, w2_model_rows, w2_crit, w3_crit)
    (report_dir / "decision.json").write_text(json.dumps(dec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render 3 crisp SVGs
    with (report_dir / "w3_repeatability.csv").open(encoding="utf-8") as f:
        rep_rows = list(csv.DictReader(f))
    _render_svgs(report_dir, w1_meta, w2_paired_rows, w3_paired_rows, rep_rows)
    return dec


def _compute_decision(w2_paired: List[Dict[str, Any]], w3_paired: List[Dict[str, Any]], w2_models: List[Dict[str, Any]], w2_crit: float, w3_crit: float) -> Dict[str, Any]:
    def _eval_fam(rows: List[Dict[str, Any]], fam_nm: str, pool: Sequence[str], core_keys: Sequence[str]) -> Dict[str, Any]:
        sub = {r["comparison"]: r for r in rows if r["family"] == fam_nm}
        if not sub:
            return {"verdict": "INSUFFICIENT_COVERAGE", "reason": "no_common_groups"}
        sample = next(iter(sub.values()))
        ng, nd, nf = int(sample.get("groups", 0)), int(sample.get("domains", 0)), int(sample.get("nonempty_folds", 0))
        if ng < 20 or nd < 3 or nf < 4:
            return {"verdict": "INSUFFICIENT_COVERAGE", "groups": ng, "domains": nd, "nonempty_folds": nf, "reason": f"below_min_coverage(g={ng},d={nd},f={nf})"}
        # Check domain/group flip on core contrasts
        dom_flip = any((float(sub[k]["min_leave_one_domain_gain"]) < 0.0 or float(sub[k]["min_leave_one_group_gain"]) < 0.0) for k in core_keys if k in sub and math.isfinite(float(sub[k]["min_leave_one_domain_gain"])))
        fold_ok = all(int(sub[k]["folds_positive"]) >= 4 for k in core_keys if k in sub)
        all_pos_ci = all(sub[k].get("status") == "OK" and math.isfinite(float(sub[k]["sim975_lo"])) and float(sub[k]["sim975_lo"]) > 0.0 for k in sub)
        # Best baseline among pool
        best_r = min((sub[k] for k in sub if sub[k].get("control") in pool and math.isfinite(float(sub[k].get("control_mse", float("nan"))))), key=lambda r: float(r["control_mse"]), default=None)
        rel_drop = float(best_r["rel_drop_pct"]) if best_r else float("nan")
        dir_gain = float(best_r["dir_gain_pp"]) if best_r else float("nan")
        best_nm = best_r["control"] if best_r else "NA"
        if all_pos_ci and fold_ok and (not dom_flip) and rel_drop >= 5.0 and dir_gain >= 3.0:
            v = "SUPPORTED_NEXT_STAGE"
        elif all_pos_ci and dom_flip:
            v = "DOMAIN_DEPENDENT"
        elif fam_nm == "W2_primary" and (float(sub["W_vs_B0"]["sim975_lo"]) <= 0 or float(sub["W_vs_Wpi"]["sim975_lo"]) <= 0) and (float(sub["W_vs_C"]["sim975_lo"]) > 0):
            v = "ORDER_UNRESOLVED"
        elif fam_nm == "W3_primary" and (float(sub["W3_E2_vs_W3_Epi"]["sim975_lo"]) <= 0) and (float(sub["W3_E2_vs_C"]["sim975_lo"]) > 0):
            v = "ORDER_UNRESOLVED"
        else:
            v = "NO_INCREMENT"
        return {
            "verdict": v, "groups": ng, "domains": nd, "nonempty_folds": nf,
            "all_sim975_lo_gt_0": all_pos_ci, "core_folds_ge_4": fold_ok,
            "any_domain_or_group_flip": dom_flip,
            "best_baseline": best_nm, "rel_drop_pct_vs_best": rel_drop,
            "dir_gain_pp_vs_best": dir_gain,
            "meets_5pct_and_3pp": bool(math.isfinite(rel_drop) and rel_drop >= 5.0 and math.isfinite(dir_gain) and dir_gain >= 3.0),
        }

    w2_d = _eval_fam(w2_paired, "W2_primary", ("C", "Cabs", "B0", "Bsort"), ("W_vs_C", "W_vs_B0", "W_vs_Wpi"))
    w3_d = _eval_fam(w3_paired, "W3_primary", ("C", "B0", "W3_E1", "W3_Ecoarse"), ("W3_E2_vs_C", "W3_E2_vs_W3_E1", "W3_E2_vs_W3_Epi"))
    return {
        "W2": w2_d, "W3": w3_d,
        "critical_values_975": {"W2": w2_crit, "W3": w3_crit},
        "start_next_arch_stage": bool(w2_d["verdict"] == "SUPPORTED_NEXT_STAGE" or w3_d["verdict"] == "SUPPORTED_NEXT_STAGE"),
        "val_accessed": False, "test_accessed": False,
        "new_nn_training": False,
    }


def verify_offline(report_dir: Path) -> Dict[str, Any]:
    """Offline independent recomputation from anon_group_eval.csv.gz + manifest SHA256 audit."""
    man = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    for fn, exp_sha in man["files"].items():
        fp = report_dir / fn
        assert fp.is_file(), f"Missing manifest file: {fn}"
        assert sha256_file(fp) == exp_sha, f"SHA mismatch: {fn}"

    by_ta: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = defaultdict(dict)
    dom_g: Dict[str, str] = {}
    fold_g: Dict[str, int] = {}
    with gzip.open(report_dir / "anon_group_eval.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            ag = r["anon_group"]
            dom_g[ag] = r["domain"]
            fold_g[ag] = int(r["fold"])
            by_ta[(r["task"], r["arm"])][ag] = {
                "mse": float(r["mse_x1e6"]),
                "dir": float(r["dir_all"]) if r["dir_all"] != "" else float("nan"),
                "n_pairs": float(r["n_pairs"]),
            }

    max_mean_diff = 0.0
    max_ci_mc_diff = 0.0
    for fam_nm, task_nm, contrasts, csv_nm in (
        ("W2_primary", "W2_S50_h200_cal", W2_FAMILY, "w2_paired.csv"),
        ("W3_primary", "W3_direct_common", W3_FAMILY, "w3_paired.csv"),
    ):
        with (report_dir / csv_nm).open(encoding="utf-8") as f:
            pub = {r["comparison"]: r for r in csv.DictReader(f) if r["family"] == fam_nm}
        if not pub:
            continue
        c_sets = [set(by_ta[(task_nm, a)].keys()) for _, c, x in contrasts for a in (c, x) if (task_nm, a) in by_ta]
        if not c_sets:
            continue
        common_g = sorted(set.intersection(*c_sets))
        if len(common_g) < 2:
            continue
        gm = np.column_stack([
            np.array([by_ta[(task_nm, ctrl)][g]["mse"] - by_ta[(task_nm, cand)][g]["mse"] for g in common_g])
            for _, ctrl, cand in contrasts
        ])
        sim = simultaneous(gm, n_boot=10000, seed=2026)
        for ci, (cname, _, _) in enumerate(contrasts):
            pr = pub[cname]
            max_mean_diff = max(max_mean_diff, abs(float(sim["mean"][ci]) - float(pr["gain"])))
            if sim["nondegenerate"][ci]:
                pub_lo, pub_hi = float(pr["sim975_lo"]), float(pr["sim975_hi"])
                # Randomized anon_group ordering permutes multinomial weights across groups:
                # means match to ~1e-7 while symmetric CI tails exhibit tiny Monte Carlo order jitter.
                max_ci_mc_diff = max(max_ci_mc_diff, abs(float(sim["lo"][ci]) - pub_lo), abs(float(sim["hi"][ci]) - pub_hi))
                assert (float(sim["lo"][ci]) > 0.0) == (pub_lo > 0.0), f"Lower CI sign flip on {cname}"
                assert (float(sim["hi"][ci]) < 0.0) == (pub_hi < 0.0), f"Upper CI sign flip on {cname}"
    assert max_mean_diff < 1e-5, f"Offline mean recompute diff too large: {max_mean_diff}"
    assert max_ci_mc_diff < 0.25, f"Offline CI MC jitter unexpectedly large: {max_ci_mc_diff}"
    return {
        "status": "PASS",
        "max_mean_diff": max_mean_diff,
        "max_ci_mc_order_diff": max_ci_mc_diff,
        "manifest_files_checked": len(man["files"]),
    }
