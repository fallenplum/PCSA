#!/usr/bin/env python3
"""Phase V2-Diagnosis — Modules 1 & 2 (STRICTLY ZERO-RETRAIN, READ-ONLY GPU FORENSICS).

Redlines:
  - Strictly read-only on saved checkpoints, predictions .npz, and caches. ZERO optimizer.step()!
  - Test_171 strictly sealed (test_accessed = False).
  - Writes strictly to reports/phase_v2_diagnosis/.

Module 1: Stanford_2 & Aging Condition 151 (cells 138, 139, 140) Forensics
  - m1_stanford_forensics.csv          : Waveform/EOL/curve profile of Cond 151 vs Stanford_2 other vs Other 6 domains
  - m1_stanford_error_decomp.csv       : 5-seed x 4-prefix error structure (anchor bias, signed bias, early/mid/late MSE share)
  - m1_phys_head_pathology.csv         : B1/B2/B4 frozen retention a_t, amnesia (<0.05) %, alpha*tanh(g), encoder h_seq L2/max

Module 2: Aux Task Domain Divergence (B0->B3 & B2->B4 Cross-Verification)
  - m2_aux_divergence.csv              : All 7 / Stanford_2 / Non-Stanford_2 6-domain summary, bootstrap, per-domain & per-prefix deltas
  - m2_domain_dv_and_grad_conflict.csv : Per-domain dV RMSE (intact vs history-zeroed) + 1-step frozen backward grad conflict
                                         cos(g_SOH, g_dyn), conflict%, ||g_dyn||/||g_SOH|| on VAL_183 AND Train_578 (ZERO step!)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types
    _lgbm_stub = _types.ModuleType("lightgbm")
    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed")
    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    write_strict_json,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_electrossm_v2.electrossm_v2_models import ElectroSSMv2Net, V2_SPECS
from scripts.phase_electrossm_v2.eval_and_diagnose_v2 import (
    _forward_aux_history_zeroed,
    _load_v2_model,
)
from scripts.phase_electrossm_v2.run_electrossm_v2 import (
    AUX_CHUNK_SIZE,
    _resolve_hist_paths,
    build_aux_pt_in_from_raw_tensors,
    load_aux_cache,
    run_aux_dyn_step_chunked,
    select_batch_aux_windows_deterministic,
)
from scripts.phase_intramamba.run_phase_intramamba import _build_batch_tensors, _compute_soh_loss

GROUPS_6: Tuple[str, ...] = ("A0", "B0", "B1", "B2", "B3", "B4")
COND_151_ID = 151


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _paired_boot_subset(
    r_mat: np.ndarray,  # [5, n_sub]
    c_mat: np.ndarray,  # [5, n_sub]
    clusters: np.ndarray,  # [n_sub]
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == u)[0] for u in uniq]
    n_c = len(uniq)
    c_cnt = np.array([len(ix) for ix in c_idx], dtype=np.float64)
    r_cs = np.stack([r_mat[:, ix].sum(axis=1) for ix in c_idx], axis=1)
    c_cs = np.stack([c_mat[:, ix].sum(axis=1) for ix in c_idx], axis=1)

    rng = np.random.default_rng(seed)
    cpicks = rng.integers(0, n_c, size=(n_boot, n_c))
    spicks = rng.integers(0, r_mat.shape[0], size=(n_boot, r_mat.shape[0]))
    tot_cells = c_cnt[cpicks].sum(axis=1)

    r_bf = r_cs.mean(axis=0)[cpicks].sum(axis=1) / tot_cells
    c_bf = c_cs.mean(axis=0)[cpicks].sum(axis=1) / tot_cells
    rel_f = 100.0 * (r_bf - c_bf) / np.maximum(r_bf, 1e-12)

    r_bj = np.empty(n_boot, dtype=np.float64)
    c_bj = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        d = tot_cells[b] * float(r_mat.shape[0])
        r_bj[b] = r_cs[np.ix_(spicks[b], cpicks[b])].sum() / d
        c_bj[b] = c_cs[np.ix_(spicks[b], cpicks[b])].sum() / d
    rel_j = 100.0 * (r_bj - c_bj) / np.maximum(r_bj, 1e-12)

    r_pt, c_pt = float(r_mat.mean()), float(c_mat.mean())
    wins = int(np.sum(c_mat.mean(axis=1) < r_mat.mean(axis=1)))
    return {
        "n_cells": int(r_mat.shape[1]),
        "n_clusters": n_c,
        "ref_mse_x1e6": round(r_pt * 1e6, 2),
        "cand_mse_x1e6": round(c_pt * 1e6, 2),
        "diff_x1e6": round((c_pt - r_pt) * 1e6, 2),
        "rel_imp_pct": round(100.0 * (r_pt - c_pt) / max(r_pt, 1e-12), 2),
        "joint_ci95_lo_pct": round(float(np.percentile(rel_j, 2.5)), 2),
        "joint_ci95_hi_pct": round(float(np.percentile(rel_j, 97.5)), 2),
        "fixed_ci95_lo_pct": round(float(np.percentile(rel_f, 2.5)), 2),
        "fixed_ci95_hi_pct": round(float(np.percentile(rel_f, 97.5)), 2),
        "seed_wins": f"{wins}/5",
    }


def run_module1(
    data: Dict[str, Any],
    preds: Dict[str, Dict[int, np.ndarray]],
    evals: Dict[str, Dict[int, Dict[str, Any]]],
    runs_dir: Path,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("\n=== MODULE 1: Stanford_2 & Condition 151 Forensics (Frozen) ===", flush=True)
    va_sp = data["va_sp"]
    anchor_va = data["anchor_va"]  # [183, 4]
    ev_dev, ev_macro_dev, stats_dev = data["ev_dev"], data["ev_macro_dev"], data["stats_dev"]

    ds_va = np.array(list(va_sp["dataset"]))
    fn_va = list(va_sp["file_name"])
    ac_va = va_sp["aging_condition_id"].numpy()
    eol_va = va_sp["eol_cycle_number"].numpy().astype(np.int64)
    rc_va = va_sp["right_censored"].numpy().astype(bool) if "right_censored" in va_sp else np.zeros(len(fn_va), dtype=bool)
    y_soh = va_sp["soh_target"].numpy().astype(np.float64)    # [183, 5000]
    y_val = va_sp["soh_label_valid"].numpy().astype(bool)     # [183, 5000]

    x9_va = ev_dev["x9"].cpu().float().numpy()        # [183, 100, 192, 9]
    dt_va = ev_dev["dt_sec"].cpu().float().numpy()    # [183, 100, 192]
    st_va = ev_dev["step_id"].cpu().numpy()           # [183, 100, 192]
    cv_va = ev_dev["cyc_valid"].cpu().numpy()         # [183, 100]

    # 1.1 Data & Waveform Profile: Cond 151 vs Stanford_2 other vs Other 6 domains (+ each individual cell in 151)
    m_c151 = (ds_va == "Stanford_2") & (ac_va == COND_151_ID)
    m_st_oth = (ds_va == "Stanford_2") & (ac_va != COND_151_ID)
    m_oth6 = ds_va != "Stanford_2"
    c151_idxs = np.nonzero(m_c151)[0].tolist()
    print(f"  Cond 151 cells: {[(i, fn_va[i], int(eol_va[i]), bool(rc_va[i])) for i in c151_idxs]}", flush=True)

    subgroups: List[Tuple[str, np.ndarray]] = [
        ("Stanford_2_Cond151_ALL3", m_c151),
        ("Stanford_2_Other38", m_st_oth),
        ("Stanford_2_ALL41", ds_va == "Stanford_2"),
        ("Other_6_Domains_142", m_oth6),
    ]
    for ci in c151_idxs:
        mk = np.zeros(len(fn_va), dtype=bool)
        mk[ci] = True
        subgroups.append((f"Cell_{ci}_{fn_va[ci]}", mk))
    for d in sorted(set(ds_va.tolist())):
        if d != "Stanford_2":
            subgroups.append((f"Domain_{d}", ds_va == d))

    forensics_rows: List[Dict[str, Any]] = []
    for label, mask in subgroups:
        idxs = np.nonzero(mask)[0]
        dt_s = dt_va[idxs]
        st_s = st_va[idxs]
        cv_s = cv_va[idxs]
        x9_s = x9_va[idxs]

        vm = cv_s[:, :, None] & (st_s < 3)
        vm_pos = vm.copy()
        vm_pos[:, :, 0] = False
        dt_v = dt_s[vm_pos]
        cyc_durs = (dt_s * vm).sum(axis=-1)[cv_s]
        rest_pct = 100.0 * float(np.mean(st_s[vm] == 1)) if vm.any() else 0.0
        i_v = x9_s[:, :, :, 0][vm]
        v_v = (x9_s[:, :, :, 4] + x9_s[:, :, :, 1])[vm]  # u_init + eta = V_obs (when u_init valid)
        v_fin = v_v[(v_v > 0.5) & (v_v < 6.0)]

        # Curve shape & EOL stats
        eols = eol_va[idxs]
        rcs = rc_va[idxs]
        last_valid_cycs, early_drops, total_drops, slope_ratios = [], [], [], []
        for ci in idxs:
            vpos = np.nonzero(y_val[ci])[0]
            if vpos.size < 2:
                continue
            last_valid_cycs.append(int(vpos[-1] + 1))
            s0 = float(y_soh[ci, vpos[0]])
            s_end = float(y_soh[ci, vpos[-1]])
            total_drops.append(s0 - s_end)
            # Early drop up to cycle 100
            v_le100 = vpos[vpos < 100]
            s100 = float(y_soh[ci, v_le100[-1]]) if v_le100.size > 0 else s0
            early_drops.append(s0 - s100)
            # Late-half vs early-half degradation rate (delayed knee indicator!)
            mid_k = vpos[len(vpos) // 2]
            s_mid = float(y_soh[ci, mid_k])
            rate_1 = (s0 - s_mid) / max(int(mid_k - vpos[0]), 1)
            rate_2 = (s_mid - s_end) / max(int(vpos[-1] - mid_k), 1)
            if abs(rate_1) > 1e-7:
                slope_ratios.append(rate_2 / rate_1)

        forensics_rows.append({
            "subgroup": label, "n_cells": int(len(idxs)),
            "dt_p50_s": round(float(np.percentile(dt_v, 50)), 2),
            "dt_p90_s": round(float(np.percentile(dt_v, 90)), 2),
            "dt_p99_s": round(float(np.percentile(dt_v, 99)), 2),
            "dt_max_s": round(float(np.max(dt_v)), 2),
            "cyc_dur_p50_s": round(float(np.median(cyc_durs)), 1),
            "cyc_dur_p90_s": round(float(np.percentile(cyc_durs, 90)), 1),
            "rest_tok_pct": round(rest_pct, 2),
            "i_min_C": round(float(np.min(i_v)), 3),
            "i_max_C": round(float(np.max(i_v)), 3),
            "abs_i_p50_C": round(float(np.median(np.abs(i_v))), 3),
            "v_min_V": round(float(np.min(v_fin)) if v_fin.size else 0.0, 3),
            "v_max_V": round(float(np.max(v_fin)) if v_fin.size else 0.0, 3),
            "eol_p50": round(float(np.median(eols)), 1),
            "eol_max": int(np.max(eols)),
            "right_censored_cnt": int(np.sum(rcs)),
            "last_obs_cyc_p50": round(float(np.median(last_valid_cycs)), 1),
            "early_drop_to_c100_p50": round(float(np.median(early_drops)), 4),
            "total_drop_p50": round(float(np.median(total_drops)), 4),
            "late_vs_early_slope_ratio_p50": round(float(np.median(slope_ratios)) if slope_ratios else 0.0, 2),
        })

    # 1.2 Error decomposition on Cond 151 (cells 138, 139, 140) across 6 groups x 5 seeds x 4 prefixes
    err_rows: List[Dict[str, Any]] = []
    for g in GROUPS_6:
        for ci in c151_idxs:
            for sd in SEEDS_5:
                # Overall eq_cell_chg_mse for this (group, cell, seed)
                eq_mse = float(evals[g][sd]["cell_vec"][ci]) * 1e6
                for si_i, S in enumerate(PREFIX_GRID):
                    anc = float(anchor_va[ci, si_i])
                    # True SOH at cutoff S (index S-1 if valid, else nearest valid <= S-1)
                    obs_soh_S = float(y_soh[ci, S - 1]) if y_val[ci, S - 1] else float("nan")
                    anc_bias = anc - obs_soh_S if math.isfinite(obs_soh_S) else float("nan")

                    # Valid future targets strictly > S (index >= S)
                    fut_m = y_val[ci, S:]
                    fut_idx = np.nonzero(fut_m)[0] + S
                    n_fut = int(fut_idx.size)
                    if n_fut == 0:
                        continue
                    # delta_pred[ci, si_i, h_idx] predicts y(S + 1 + h_idx) - anchor_S!
                    h_offsets = fut_idx - S  # 0-based offset into MAX_TARGET_LEN (fut_idx=S -> cycle S+1 -> offset 0)
                    h_ok = h_offsets < MAX_TARGET_LEN
                    fut_idx = fut_idx[h_ok]
                    h_offsets = h_offsets[h_ok]
                    n_fut = int(fut_idx.size)

                    d_pred = preds[g][sd][ci, si_i, h_offsets].astype(np.float64)
                    y_hat = anc + d_pred
                    y_true = y_soh[ci, fut_idx]
                    err = y_hat - y_true  # positive = overestimate SOH (underestimate degradation!)
                    sq = err ** 2
                    mse_s = float(sq.mean()) * 1e6
                    signed_bias = float(err.mean())
                    first_step_bias = float(err[0])

                    # Early / Mid / Late tertiles of valid future trajectory
                    t1 = max(1, n_fut // 3)
                    t2 = max(t1 + 1, (2 * n_fut) // 3)
                    tot_sq = float(sq.sum())
                    sh_e = 100.0 * float(sq[:t1].sum()) / max(tot_sq, 1e-18)
                    sh_m = 100.0 * float(sq[t1:t2].sum()) / max(tot_sq, 1e-18)
                    sh_l = 100.0 * float(sq[t2:].sum()) / max(tot_sq, 1e-18)

                    err_rows.append({
                        "group": g, "cell_idx": ci, "file_name": fn_va[ci], "seed": sd, "S": S,
                        "n_fut_pts": n_fut,
                        "cell_eq_chg_mse_x1e6": round(eq_mse, 2),
                        "prefix_mse_x1e6": round(mse_s, 2),
                        "anchor_minus_yS": round(anc_bias, 5) if math.isfinite(anc_bias) else "",
                        "abs_anchor_bias": round(abs(anc_bias), 5) if math.isfinite(anc_bias) else "",
                        "first_step_err": round(first_step_bias, 5),
                        "signed_mean_err": round(signed_bias, 5),
                        "early_third_mse_share_pct": round(sh_e, 2),
                        "mid_third_mse_share_pct": round(sh_m, 2),
                        "late_third_mse_share_pct": round(sh_l, 2),
                    })

    # 1.3 Physical-Head Internal State Pathology (B1, B2, B4 frozen 5-seed forward)
    path_rows: List[Dict[str, Any]] = []
    n_va = len(fn_va)
    reg_masks = {
        "Stanford_2_Cond151": m_c151,
        "Stanford_2_Other38": m_st_oth,
        "Stanford_2_ALL41": ds_va == "Stanford_2",
        "Other_6_Domains": m_oth6,
    }
    for var in ("B1", "B2", "B4"):
        acc_reg = {
            rk: {
                "h_l2": [], "h_max": [],
                "heads": {(li, hi): {"ret": [], "off": [], "tg": []} for li in range(2) for hi in range(4)},
            }
            for rk in reg_masks
        }
        for sd in SEEDS_5:
            m = _load_v2_model(var, runs_dir / f"{var}_s{sd}_ckpt.pt", device)
            with torch.no_grad():
                for st_i in range(0, n_va, 32):
                    ed_i = min(n_va, st_i + 32)
                    ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                    si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                    bt = _build_batch_tensors(ev_dev, ev_macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
                    ab, ac = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                    pt_a, dt_a, st_a, z_a = bt["pt_in"][ab, ac], bt["dt_sec"][ab, ac], bt["step_id"][ab, ac], bt["z_raw"][ab, ac]
                    h_seq, _, _, _, diags = m.encode_cycles_packed(pt_a, dt_a, st_a, z_a, return_tau_diag=True)

                    cell_ids_act = (st_i + ab.cpu().numpy())  # [N_act]
                    vm = (st_a < 3).cpu().numpy()
                    vm_pos = vm.copy()
                    vm_pos[:, 0] = False
                    h_norm_np = torch.linalg.vector_norm(h_seq, dim=-1).cpu().numpy()  # [N_act, 192]
                    h_abs_np = h_seq.abs().amax(dim=-1).cpu().numpy()

                    for rk, rmask in reg_masks.items():
                        sel_act = rmask[cell_ids_act]
                        if not sel_act.any():
                            continue
                        mv_r = vm[sel_act]
                        mvp_r = vm_pos[sel_act]
                        acc_reg[rk]["h_l2"].append(h_norm_np[sel_act][mv_r][::4])
                        acc_reg[rk]["h_max"].append(h_abs_np[sel_act][mv_r][::4])
                        for li in range(2):
                            ret_np = diags[li]["retention"][sel_act].cpu().numpy()
                            tg_np = diags[li]["tanh_g"][sel_act].cpu().numpy()
                            for hi in range(4):
                                acc_reg[rk]["heads"][(li, hi)]["ret"].append(ret_np[:, :, hi][mvp_r][::4])
                                tg_v = tg_np[:, :, hi][mv_r][::4]
                                acc_reg[rk]["heads"][(li, hi)]["tg"].append(tg_v)
                                acc_reg[rk]["heads"][(li, hi)]["off"].append(math.log(2.0) * tg_v)
            del m
            torch.cuda.empty_cache()

        for rk in reg_masks:
            hl2 = np.concatenate(acc_reg[rk]["h_l2"])
            hmx = np.concatenate(acc_reg[rk]["h_max"])
            for li in range(2):
                for hi in range(4):
                    ret = np.concatenate(acc_reg[rk]["heads"][(li, hi)]["ret"])
                    off = np.concatenate(acc_reg[rk]["heads"][(li, hi)]["off"])
                    tg = np.concatenate(acc_reg[rk]["heads"][(li, hi)]["tg"])
                    path_rows.append({
                        "group": var, "region": rk, "layer": li, "head": hi,
                        "tau0_s": float(V2_SPECS[var]["tau0"][hi]),
                        "ret_p10": round(float(np.percentile(ret, 10)), 4),
                        "ret_p50": round(float(np.percentile(ret, 50)), 4),
                        "ret_p90": round(float(np.percentile(ret, 90)), 4),
                        "ret_mean": round(float(np.mean(ret)), 4),
                        "amnesia_lt_0p05_pct": round(100.0 * float(np.mean(ret < 0.05)), 2),
                        "offset_p10": round(float(np.percentile(off, 10)), 4),
                        "offset_p50": round(float(np.percentile(off, 50)), 4),
                        "offset_p90": round(float(np.percentile(off, 90)), 4),
                        "sat_abs_gt_0p9_pct": round(100.0 * float(np.mean(np.abs(tg) > 0.90)), 2),
                        "h_l2_p50": round(float(np.percentile(hl2, 50)), 3),
                        "h_l2_p90": round(float(np.percentile(hl2, 90)), 3),
                        "h_l2_max": round(float(np.max(hl2)), 3),
                        "h_abs_max": round(float(np.max(hmx)), 3),
                    })
    print("  [MODULE 1 DONE]", flush=True)
    return forensics_rows, err_rows, path_rows


def run_module2(
    data: Dict[str, Any],
    aux_cache: Dict[str, Any],
    evals: Dict[str, Dict[int, Dict[str, Any]]],
    runs_dir: Path,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("\n=== MODULE 2: Aux Divergence (B0->B3 & B2->B4) & Per-Domain Frozen Grad Conflict ===", flush=True)
    va_sp = data["va_sp"]
    tr_sp = data["tr_sp"]
    ds_va = np.array(list(va_sp["dataset"]))
    ac_va = va_sp["aging_condition_id"].numpy()
    valid_chg = evals["A0"][42]["valid_chg"]
    ds_names = sorted(set(ds_va.tolist()))

    mats = {g: np.stack([evals[g][s]["cell_vec"][valid_chg] for s in SEEDS_5], axis=0) for g in GROUPS_6}
    ds_v = ds_va[valid_chg]
    ac_v = ac_va[valid_chg]

    # 2.1 Overall 7-domain, Stanford_2-only, Non-Stanford_2 6-domain summaries & paired comparisons
    div_rows: List[Dict[str, Any]] = []
    subsets = [
        ("ALL_7_DOMAINS", np.ones(len(ds_v), dtype=bool)),
        ("STANFORD_2_ONLY", ds_v == "Stanford_2"),
        ("NON_STANFORD_6_DOMAINS", ds_v != "Stanford_2"),
        ("EXCL_COND151_180CELLS", ~((ds_v == "Stanford_2") & (ac_v == COND_151_ID))),
    ]
    for s_lbl, sm in subsets:
        for g in GROUPS_6:
            sub_m = mats[g][:, sm]  # [5, n_sub]
            sd_means = sub_m.mean(axis=1) * 1e6
            div_rows.append({
                "section": "subset_group_summary", "scope": s_lbl, "group_or_comp": g,
                "n_cells": int(sm.sum()), "n_clusters": int(len(np.unique(ac_v[sm]))),
                "mean_mse_x1e6": round(float(sd_means.mean()), 2),
                "sd_mse_x1e6": round(float(np.std(sd_means, ddof=1)), 2),
                "per_seed_x1e6": json.dumps([round(float(v), 2) for v in sd_means]),
            })
        for ref_g, cand_g in (("A0", "B4"), ("B0", "B3"), ("A0", "B3"), ("B2", "B4"), ("B0", "B2"), ("B0", "B1"), ("A0", "B0")):
            b = _paired_boot_subset(mats[ref_g][:, sm], mats[cand_g][:, sm], ac_v[sm])
            div_rows.append({
                "section": "subset_paired_comparison", "scope": s_lbl, "group_or_comp": f"{ref_g} -> {cand_g}",
                **b,
            })
            if s_lbl in ("NON_STANFORD_6_DOMAINS", "STANFORD_2_ONLY", "EXCL_COND151_180CELLS"):
                print(
                    f"  [{s_lbl:22s}] {ref_g}->{cand_g} | {b['ref_mse_x1e6']:.1f}->{b['cand_mse_x1e6']:.1f} "
                    f"({b['rel_imp_pct']:+.2f}%, joint95=[{b['joint_ci95_lo_pct']:+.2f}%, {b['joint_ci95_hi_pct']:+.2f}%], wins={b['seed_wins']})",
                    flush=True,
                )

    # Per-domain & Per-prefix breakdown of B0->B3 and B2->B4
    for d in ds_names:
        dm = ds_v == d
        for ref_g, cand_g in (("B0", "B3"), ("B2", "B4"), ("A0", "B3"), ("A0", "B4")):
            r_v = float(mats[ref_g][:, dm].mean()) * 1e6
            c_v = float(mats[cand_g][:, dm].mean()) * 1e6
            div_rows.append({
                "section": "per_domain_delta", "scope": d, "group_or_comp": f"{ref_g} -> {cand_g}",
                "n_cells": int(dm.sum()), "ref_mse_x1e6": round(r_v, 2), "cand_mse_x1e6": round(c_v, 2),
                "diff_x1e6": round(c_v - r_v, 2), "rel_imp_pct": round(100.0 * (r_v - c_v) / max(r_v, 1e-12), 2),
            })
    for S in PREFIX_GRID:
        for ref_g, cand_g in (("B0", "B3"), ("B2", "B4"), ("A0", "B3"), ("A0", "B4")):
            r_v = float(np.mean([evals[ref_g][s]["by_S"][S]["cell_change_mse"] for s in SEEDS_5])) * 1e6
            c_v = float(np.mean([evals[cand_g][s]["by_S"][S]["cell_change_mse"] for s in SEEDS_5])) * 1e6
            div_rows.append({
                "section": "per_prefix_delta", "scope": f"S={S}", "group_or_comp": f"{ref_g} -> {cand_g}",
                "n_cells": 183, "ref_mse_x1e6": round(r_v, 2), "cand_mse_x1e6": round(c_v, 2),
                "diff_x1e6": round(c_v - r_v, 2), "rel_imp_pct": round(100.0 * (r_v - c_v) / max(r_v, 1e-12), 2),
            })

    # 2.2 Per-Domain dV RMSE & History-Zeroing Ratio (VAL_183, B3 & B4, 5 seeds)
    aux_va = aux_cache["va"]
    stats_dev = data["stats_dev"]
    c_i, cyc_i, k_i = torch.nonzero(aux_va["win_valid"], as_tuple=True)
    n_va_win = int(c_i.numel())
    c_i_np = c_i.numpy()
    win_ds = ds_va[c_i_np]
    tv_all = aux_va["tgt_valid"][c_i, cyc_i, k_i].numpy()
    dv_all = aux_va["tgt_dv"][c_i, cyc_i, k_i].numpy()

    dv_by_dom: Dict[Tuple[str, str], Dict[str, float]] = {}
    for var in ("B3", "B4"):
        sq_int_s, sq_hz_s = [], []
        for sd in SEEDS_5:
            m = _load_v2_model(var, runs_dir / f"{var}_s{sd}_ckpt.pt", device)
            p_int = np.zeros((n_va_win, 3), dtype=np.float32)
            p_hz = np.zeros((n_va_win, 3), dtype=np.float32)
            with torch.no_grad():
                for st_i in range(0, n_va_win, AUX_CHUNK_SIZE):
                    ed_i = min(n_va_win, st_i + AUX_CHUNK_SIZE)
                    cc, yy, kk = c_i[st_i:ed_i], cyc_i[st_i:ed_i], k_i[st_i:ed_i]
                    x9_c = aux_va["x9"][cc, yy, kk].to(device, dtype=torch.float32)
                    dt_c = aux_va["dt_sec"][cc, yy, kk].to(device, dtype=torch.float32)
                    st_c = aux_va["step_id"][cc, yy, kk].to(device)
                    dr_c = aux_va["is_drv"][cc, yy, kk].to(device)
                    uv_c = aux_va["u_init_valid"][cc].to(device)
                    tp_c = aux_va["tgt_pos"][cc, yy, kk].to(device)
                    pt_c = build_aux_pt_in_from_raw_tensors(x9_c, dt_c, st_c, dr_c, uv_c, stats_dev)
                    p_int[st_i:ed_i] = m.forward_aux_dyn_dv(pt_c, dt_c, st_c, tp_c).cpu().numpy()
                    p_hz[st_i:ed_i] = _forward_aux_history_zeroed(m, pt_c, dt_c, st_c, dr_c, tp_c).cpu().numpy()
            sq_int_s.append((p_int - dv_all) ** 2)
            sq_hz_s.append((p_hz - dv_all) ** 2)
            del m
            torch.cuda.empty_cache()

        sq_int_m = np.mean(sq_int_s, axis=0)
        sq_hz_m = np.mean(sq_hz_s, axis=0)
        for d in ds_names + ["ALL_7_DOMAINS", "NON_STANFORD_6"]:
            if d == "ALL_7_DOMAINS":
                wm = np.ones(n_va_win, dtype=bool)
            elif d == "NON_STANFORD_6":
                wm = win_ds != "Stanford_2"
            else:
                wm = win_ds == d
            tm = tv_all[wm]
            r_zero = math.sqrt(float((dv_all[wm] ** 2)[tm].mean())) * 1000.0
            r_int = math.sqrt(float(sq_int_m[wm][tm].mean())) * 1000.0
            r_hz = math.sqrt(float(sq_hz_m[wm][tm].mean())) * 1000.0
            dv_by_dom[(var, d)] = {
                "dv_zero_rmse_mv": round(r_zero, 2),
                "dv_intact_rmse_mv": round(r_int, 2),
                "dv_hzero_rmse_mv": round(r_hz, 2),
                "hzero_to_intact_ratio": round(r_hz / max(r_int, 1e-6), 3),
                "n_dv_targets": int(tm.sum()),
            }

    # 2.3 Per-Domain Frozen Main-vs-Aux Gradient Conflict (ZERO optimizer.step()!)
    # Compute BOTH on VAL_183 (7 domains) AND on Train_578 (same 7 domains) for complete transparency!
    from scripts.phase_q1.run_phase_q1 import precompute_cell_prefix_gram
    M_B3_dev = data["M_B3_dev"]
    gram_tr = data["gram_dev"]
    # Build VAL gram (read-only for frozen gradient conflict measurement!)
    bundle = data["bundle"]
    va_bundle_wrap = {"train": bundle["val"]}
    gram_va = precompute_cell_prefix_gram(va_bundle_wrap, torch.from_numpy(data["anchor_va"]).float(), M_B3_dev, device)

    grad_rows: List[Dict[str, Any]] = []
    ds_tr = np.array(list(tr_sp["dataset"]))

    for split_lbl, sp_dev, mac_dev, aux_sp, gram_sp, ds_arr in (
        ("VAL_183", data["ev_dev"], data["ev_macro_dev"], aux_cache["va"], gram_va, ds_va),
        ("Train_578", data["tr_dev"], data["tr_macro_dev"], aux_cache["tr"], gram_tr, ds_tr),
    ):
        for var in ("B3", "B4"):
            dom_cos = {d: [] for d in ds_names}
            dom_rat = {d: [] for d in ds_names}
            dom_nm = {d: [] for d in ds_names}
            dom_na = {d: [] for d in ds_names}

            for sd in SEEDS_5:
                m = _load_v2_model(var, runs_dir / f"{var}_s{sd}_ckpt.pt", device)
                m.eval()  # strictly frozen eval mode (dropout off), ZERO optimizer.step()!
                enc_p = m.shared_encoder_params()

                for d in ds_names:
                    c_idxs = np.nonzero(ds_arr == d)[0]
                    # Build deterministic domain mini-batches of (cell, prefix) pairs (max 8 batches of 16 pairs per seed)
                    pairs = [(int(ci), si) for ci in c_idxs for si in range(len(PREFIX_GRID))]
                    rng_b = np.random.default_rng(202604 + sd * 100 + ds_names.index(d))
                    rng_b.shuffle(pairs)
                    bs_d = min(16, len(pairs))
                    n_batches = min(8, max(1, len(pairs) // bs_d))
                    for bi in range(n_batches):
                        batch_p = pairs[bi * bs_d : (bi + 1) * bs_d]
                        ci_t = torch.tensor([p[0] for p in batch_p], dtype=torch.long, device=device)
                        si_t = torch.tensor([p[1] for p in batch_p], dtype=torch.long, device=device)
                        s_t = torch.tensor([PREFIX_GRID[p[1]] for p in batch_p], dtype=torch.long, device=device)
                        s_max_b = int(s_t.max().item())

                        m.zero_grad(set_to_none=True)
                        bt = _build_batch_tensors(sp_dev, mac_dev, stats_dev, ci_t, si_t, s_max_b)
                        kn, _ = m.forward_b3_knots(
                            bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                            None, bt["cyc_valid"], bt["x_macro"], s_t,
                        )
                        _compute_soh_loss(kn, gram_sp, ci_t, si_t).backward()
                        g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]

                        m.zero_grad(set_to_none=True)
                        win_cpu = select_batch_aux_windows_deterministic(aux_sp, ci_t.cpu(), s_t.cpu(), bt["cyc_valid"].cpu(), sd, epoch=60)
                        if win_cpu is None:
                            continue
                        run_aux_dyn_step_chunked(m, win_cpu, stats_dev, device, do_backward=True)
                        g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
                        m.zero_grad(set_to_none=True)

                        nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
                        na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
                        if nm > 1e-12 and na > 1e-12:
                            dot = sum(float(torch.sum(gm * ga).item()) for gm, ga in zip(g_main, g_aux))
                            dom_cos[d].append(dot / (nm * na))
                            dom_rat[d].append(na / nm)
                            dom_nm[d].append(nm)
                            dom_na[d].append(na)
                del m
                torch.cuda.empty_cache()

            # Summarize per-domain & NON_STANFORD_6
            for d in ds_names + ["NON_STANFORD_6"]:
                if d == "NON_STANFORD_6":
                    cs = [v for k in ds_names if k != "Stanford_2" for v in dom_cos[k]]
                    rs = [v for k in ds_names if k != "Stanford_2" for v in dom_rat[k]]
                    nms = [v for k in ds_names if k != "Stanford_2" for v in dom_nm[k]]
                    nas = [v for k in ds_names if k != "Stanford_2" for v in dom_na[k]]
                else:
                    cs, rs, nms, nas = dom_cos[d], dom_rat[d], dom_nm[d], dom_na[d]
                dv_info = dv_by_dom.get((var, d), {}) if split_lbl == "VAL_183" else {}
                row = {
                    "split": split_lbl, "group": var, "dataset": d, "n_grad_batches": len(cs),
                    "cos_mean": round(float(np.mean(cs)), 5) if cs else "",
                    "cos_median": round(float(np.median(cs)), 5) if cs else "",
                    "conflict_cos_lt0_pct": round(100.0 * float(np.mean(np.array(cs) < 0.0)), 2) if cs else "",
                    "raw_ratio_mean": round(float(np.mean(rs)), 2) if rs else "",
                    "raw_ratio_median": round(float(np.median(rs)), 2) if rs else "",
                    "g_soh_norm_mean": round(float(np.mean(nms)), 5) if nms else "",
                    "g_dyn_norm_mean": round(float(np.mean(nas)), 3) if nas else "",
                    **dv_info,
                }
                grad_rows.append(row)
                if split_lbl == "VAL_183" and d in ("Stanford_2", "NON_STANFORD_6", "HUST", "MATR"):
                    print(
                        f"  [GRAD {split_lbl} {var} {d:14s}] cos={row['cos_mean']:+.4f} (neg={row['conflict_cos_lt0_pct']:.1f}%) | "
                        f"ratio_med={row['raw_ratio_median']:.1f}x | dV={dv_info.get('dv_intact_rmse_mv', '')}mV (hzero={dv_info.get('hzero_to_intact_ratio', '')}x)",
                        flush=True,
                    )

    print("  [MODULE 2 DONE]", flush=True)
    return div_rows, grad_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase V2-Diagnosis: Modules 1 & 2 (Zero-Retrain GPU Forensics)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--aux-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/electrossm_v2_aux_cache_notest.npz")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--ca1-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation")
    ap.add_argument("--ca2-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_ii")
    ap.add_argument("--v2-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_v2")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_v2_diagnosis")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    set_strict_fp32_determinism()
    data = _load_common_data(args, device)
    aux_cache = load_aux_cache(Path(args.aux_npz), data["tr_sha"], data["va_sha"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_runs = Path(args.v2_runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]

    preds: Dict[str, Dict[int, np.ndarray]] = {g: {} for g in GROUPS_6}
    evals: Dict[str, Dict[int, Dict[str, Any]]] = {g: {} for g in GROUPS_6}
    input_shas: Dict[str, Any] = {}

    for g in GROUPS_6:
        input_shas[g] = {}
        for sd in SEEDS_5:
            if g in ("A0", "B0"):
                pp, cp, _ = _resolve_hist_paths(g, sd, va_tag, Path(args.lite_runs_dir), Path(args.ca1_runs_dir), Path(args.ca2_runs_dir))
            else:
                pp = v2_runs / f"{g}_s{sd}_val_{va_tag}.npz"
                cp = v2_runs / f"{g}_s{sd}_ckpt.pt"
            assert pp.exists() and cp.exists(), f"Missing {g} s={sd}"
            dp = np.load(pp, allow_pickle=False)["delta_pred"].astype(np.float32)
            preds[g][sd] = dp
            evals[g][sd] = _eval_single_seed(dp, va_sp, anchor_va)
            input_shas[g][f"s{sd}"] = {"pred_sha256": _sha256_file(pp), "ckpt_sha256": _sha256_file(cp)}

    f_rows, err_rows, path_rows = run_module1(data, preds, evals, v2_runs, device)
    div_rows, grad_rows = run_module2(data, aux_cache, evals, v2_runs, device)

    _write_csv(out_dir / "m1_stanford_forensics.csv", f_rows)
    _write_csv(out_dir / "m1_stanford_error_decomp.csv", err_rows)
    _write_csv(out_dir / "m1_phys_head_pathology.csv", path_rows)
    _write_csv(out_dir / "m2_aux_divergence.csv", div_rows)
    _write_csv(out_dir / "m2_domain_dv_and_grad_conflict.csv", grad_rows)

    write_strict_json(out_dir / "m1_m2_gpu_receipt.json", {
        "phase": "Phase V2-Diagnosis (Modules 1 & 2 GPU Read-Only Forensics)",
        "base_commit": "b9641254ceb8904d8e0fa046878cc4e85ff488ce",
        "zero_retraining": True,
        "optimizer_step_called": False,
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "cache_hashes": {
            "bundle_sha256": _sha256_file(Path(args.bundle)),
            "intramamba_npz_sha256": _sha256_file(Path(args.intramamba_npz)),
            "aux_npz_sha256": _sha256_file(Path(args.aux_npz)),
        },
        "model_artifacts": input_shas,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    print(f"\n[M1_M2_DONE] Saved 6 files to {out_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
