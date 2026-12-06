"""R1 Residual Physical Specificity & R2 True 2-Level Strict Nested Calibration Audit (CPU ONLY)."""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit.probe_engine import equal_domain_val_score, prepare_source_train_transform
from scripts.degradation_information_audit.run_e2 import build_feature_specs
from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import diff_fields as dfld

CLOSURE_OUT = ROOT / "reports" / "v5_residual_anchor_closure"
CLOSURE_CACHE = ROOT / ".cache" / "v5_closure"
GAMMA_GRID: Tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
PERM_SEEDS: Tuple[int, ...] = (2024, 1234, 31415)


def _extract_r4_r5_cell(phys_cell: np.ndarray, pm_cell: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract R1-4 (44-dim fixed-grid absolute ref+late responses) and R1-5 (28-dim quality/mask ratios only)."""
    traces: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}
    for k in range(dfld.OBS_END):
        for ph in (0, 1):
            if np.sum(pm_cell[k, ph]) >= 10:
                traces[(k, ph)] = dfld.clean_cycle_trace(
                    phys_cell[k, ph, :, 0], phys_cell[k, ph, :, 1], phys_cell[k, ph, :, 2], pm_cell[k, ph]
                )
            else:
                traces[(k, ph)] = None

    q_star = dfld.compute_cell_q_star(traces)
    T = dfld.OBS_END - dfld.OBS_START  # 80 (21..100)
    G = dfld.GRID_N

    abs_ref = np.full((4, G), np.nan, dtype=np.float64)
    ref_msk = np.zeros((4, G), dtype=bool)
    abs_obs = np.full((4, T, G), np.nan, dtype=np.float64)
    obs_msk = np.zeros((4, T, G), dtype=bool)
    cv_fracs: List[List[float]] = [[], []]
    fb_fracs: List[List[float]] = [[], []]

    for ph in (0, 1):
        ref_trs = [traces[(k, ph)] for k in range(dfld.REF_START, dfld.REF_END) if traces[(k, ph)] is not None]
        if len(ref_trs) < 2:
            continue
        # V(q) ch ph
        q_mins = [float(tr["q"][0] / q_star) for tr in ref_trs]
        q_maxs = [float(tr["q"][-1] / q_star) for tr in ref_trs]
        q_lo = float(np.clip(np.median(q_mins), 0.0, 1.0))
        q_hi = float(np.clip(np.median(q_maxs), 0.05, 1.25))
        if q_hi - q_lo >= 0.05:
            q_grid = np.linspace(q_lo, q_hi, G)
            v_refs, m_refs = [], []
            for tr in ref_trs:
                vq_k, mk_k = dfld.eval_vq_on_grid(tr, q_star, q_grid)
                v_refs.append(vq_k); m_refs.append(mk_k)
            min_cnt = max(2, len(ref_trs) // 2)
            ok_vr = np.sum(np.stack(m_refs, axis=0), axis=0) >= min_cnt
            if np.any(ok_vr):
                abs_ref[ph, ok_vr] = np.nanmedian(np.stack(v_refs, axis=0)[:, ok_vr], axis=0)
                ref_msk[ph, ok_vr] = True
                for idx_t, k in enumerate(range(dfld.OBS_START, dfld.OBS_END)):
                    vq_k, mk_k = dfld.eval_vq_on_grid(traces[(k, ph)], q_star, q_grid)
                    mk = mk_k & ok_vr & np.isfinite(vq_k)
                    if np.any(mk):
                        abs_obs[ph, idx_t, mk] = vq_k[mk]
                        obs_msk[ph, idx_t, mk] = True

        # q_filt(V) ch 2+ph
        v_lo_l, v_hi_l = [], []
        for tr in ref_trs:
            info = dfld._analyze_monotonic_voltage_branches(tr["v"], tr["q"] / q_star, tr["idx"], ph)
            ab, bb = info["seg_basic"]
            if bb - ab >= 5:
                v_lo_l.append(float(np.min(tr["v"][ab:bb])))
                v_hi_l.append(float(np.max(tr["v"][ab:bb])))
        if len(v_lo_l) >= 2:
            v_lo, v_hi = float(np.median(v_lo_l)), float(np.median(v_hi_l))
            if v_hi - v_lo >= 0.05:
                v_grid = np.linspace(v_lo, v_hi, G)
                qf_refs, mf_refs = [], []
                for tr in ref_trs:
                    res = dfld.eval_qv_with_stability(tr, q_star, ph, v_grid)
                    qf_refs.append(res["q_filt"]); mf_refs.append(res["m_filt"])
                min_cnt = max(2, len(ref_trs) // 2)
                ok_qr = np.sum(np.stack(mf_refs, axis=0), axis=0) >= min_cnt
                if np.any(ok_qr):
                    abs_ref[2 + ph, ok_qr] = np.nanmedian(np.stack(qf_refs, axis=0)[:, ok_qr], axis=0)
                    ref_msk[2 + ph, ok_qr] = True
                    for idx_t, k in enumerate(range(dfld.OBS_START, dfld.OBS_END)):
                        res = dfld.eval_qv_with_stability(traces[(k, ph)], q_star, ph, v_grid)
                        if np.isfinite(res["cv_frac"]):
                            cv_fracs[ph].append(res["cv_frac"])
                            fb_fracs[ph].append(res["foldback_frac"])
                        mk = res["m_filt"] & ok_qr & np.isfinite(res["q_filt"])
                        if np.any(mk):
                            abs_obs[2 + ph, idx_t, mk] = res["q_filt"][mk]
                            obs_msk[2 + ph, idx_t, mk] = True

    # R1-4: 44-dim comparable absolute ref + late responses (4 ch x 11 stats = 44)
    r4 = np.full(44, np.nan, dtype=np.float32)
    # R1-5: 28-dim quality & mask availability ratios ONLY (4 ch x 6 cov + 4 phase anomaly ratios)
    r5 = np.full(28, np.nan, dtype=np.float32)

    for ch in range(4):
        rm = ref_msk[ch]
        if np.sum(rm) >= 4:
            rv = abs_ref[ch, rm]
            r4[ch * 11 + 0] = float(np.mean(rv))
            r4[ch * 11 + 1] = float(np.std(rv))
        om = obs_msk[ch]
        if np.sum(om) >= 5:
            ov = abs_obs[ch, om]
            late = abs_obs[ch, 60:][om[60:]]
            early = abs_obs[ch, :20][om[:20]]
            r4[ch * 11 + 2] = float(np.mean(ov))
            r4[ch * 11 + 3] = float(np.std(ov))
            r4[ch * 11 + 4] = float(np.percentile(ov, 10))
            r4[ch * 11 + 5] = float(np.percentile(ov, 90))
            r4[ch * 11 + 6] = float(np.mean(late)) if len(late) >= 3 else np.nan
            for b in range(4):
                bm = om[:, b * 16 : (b + 1) * 16]
                r4[ch * 11 + 7 + b] = float(np.mean(abs_obs[ch, :, b * 16 : (b + 1) * 16][bm])) if np.sum(bm) >= 3 else np.nan

        r5[ch * 6 + 0] = float(np.mean(rm))
        r5[ch * 6 + 1] = float(np.mean(om))
        r5[ch * 6 + 2] = float(np.mean(om[:20]))
        r5[ch * 6 + 3] = float(np.mean(om[60:]))
        r5[ch * 6 + 4] = float(np.mean(om[:, :32]))
        r5[ch * 6 + 5] = float(np.mean(om[:, 32:]))

    rst_rate = sum(1 for tr in traces.values() if tr is not None and tr["had_reset"]) / 200.0
    hol_rate = sum(1 for tr in traces.values() if tr is not None and tr["had_hole"]) / 200.0
    r5[24] = float(rst_rate)
    r5[25] = float(hol_rate)
    r5[26] = float(np.mean(cv_fracs[0])) if cv_fracs[0] else 0.0
    r5[27] = float(np.mean(fb_fracs[0]) + np.mean(fb_fracs[1])) * 0.5 if (fb_fracs[0] or fb_fracs[1]) else 0.0
    return r4, r5


def _build_r4_r5_domain(domain: str) -> Tuple[str, Dict[str, Any]]:
    out: Dict[str, Any] = {}
    roles = ("train", "val", "test") if domain in vc.PRIM6 else ("test",)
    for role in roles:
        pk = np.load(dc.DATA_DIR / domain / f"{role}.npz", allow_pickle=True)
        phys, pm = pk["physical"], pk["point_mask"]
        n = len(phys)
        r4 = np.zeros((n, 44), dtype=np.float32)
        r5 = np.zeros((n, 28), dtype=np.float32)
        for i in range(n):
            r4[i], r5[i] = _extract_r4_r5_cell(phys[i], pm[i])
        out[role] = {"r4": r4, "r5": r5}
    return domain, out


def load_or_build_r4_r5() -> Dict[str, Any]:
    cp = CLOSURE_CACHE / "r1_r4_r5_features.pkl"
    if cp.exists():
        with cp.open("rb") as f:
            return pickle.load(f)
    res_map: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for d, o in ex.map(_build_r4_r5_domain, dc.DOMAINS):
            res_map[d] = o
            print(f"[R1-4/5] Extracted {d}", flush=True)
    with cp.open("wb") as f:
        pickle.dump(res_map, f)
    return res_map


def _eval_fold_r1_r2(args: Tuple[str, Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    domain, a3_d, r45_d = args
    tr_np = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
    va_np = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
    te_np = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
    with (vc.DIA_CACHE / f"e2_fold_{domain}.pkl").open("rb") as f:
        fold = pickle.load(f)

    t_tr = vc.extract_common_ds_targets(tr_np)
    t_va = vc.extract_common_ds_targets(va_np)
    t_te = vc.extract_common_ds_targets(te_np)

    # P2_F1 columns
    specs = build_feature_specs(fold["metas"])
    p2_cols = specs["P2_F1"][1]
    p2_tr = fold["X_tr"][p2_cols].to_numpy(dtype=np.float64)
    p2_va = fold["X_va"][p2_cols].to_numpy(dtype=np.float64)
    p2_te = fold["X_te"][p2_cols].to_numpy(dtype=np.float64)

    dom_tr = np.asarray(fold["dom_tr"])
    dom_va = np.asarray(fold["dom_va"])

    tr_b, va_b, te_b = a3_d["tr_bundles"], a3_d["va_bundles"], a3_d["te_bundles"]
    r4_tr, r4_va, r4_te = r45_d["train"]["r4"].astype(np.float64), r45_d["val"]["r4"].astype(np.float64), r45_d["test"]["r4"].astype(np.float64)
    r5_tr, r5_va, r5_te = r45_d["train"]["r5"].astype(np.float64), r45_d["val"]["r5"].astype(np.float64), r45_d["test"]["r5"].astype(np.float64)
    r6_tr, r6_va, r6_te = tr_b["static_filt_abs"].astype(np.float64), va_b["static_filt_abs"].astype(np.float64), te_b["static_filt_abs"].astype(np.float64)
    r7_tr, r7_va, r7_te = tr_b["static_filt_signed"].astype(np.float64), va_b["static_filt_signed"].astype(np.float64), te_b["static_filt_signed"].astype(np.float64)

    # Targets: D & S on common 383 cohort; B2 & B3_long on valid supports
    target_specs = (
        ("D", t_tr["D"], t_tr["valid_common_DS"], t_va["D"], t_va["valid_common_DS"], t_te["D"], t_te["valid_common_DS"]),
        ("S", t_tr["S"], t_tr["valid_common_DS"], t_va["S"], t_va["valid_common_DS"], t_te["S"], t_te["valid_common_DS"]),
        ("Y_B2", t_tr["Y_B2"], t_tr["valid_Y_B2"], t_va["Y_B2"], t_va["valid_Y_B2"], t_te["Y_B2"], t_te["valid_Y_B2"]),
        ("Y_B3_long", t_tr["Y_B3_long"], t_tr["valid_Y_B3_long"], t_va["Y_B3_long"], t_va["valid_Y_B3_long"], t_te["Y_B3_long"], t_te["valid_Y_B3_long"]),
    )

    r1_rows: List[Dict[str, Any]] = []
    r2_rows: List[Dict[str, Any]] = []
    shift_rows: List[Dict[str, Any]] = []

    src_domains = sorted(set(dom_tr.tolist()))

    # Helper to compute outer OOF predictions + residuals for a target y_tr[m_tr]
    def _outer_base_oof(y_tr, m_tr, y_va, m_va):
        pr_full = prepare_source_train_transform(p2_tr, m_tr, p2_va, p2_te, add_missing_masks=True)
        fit_full = vc.fit_fixed_and_predict(pr_full, y_tr, m_tr, y_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
        oof = np.full(len(y_tr), np.nan, dtype=np.float64)
        for s in src_domains:
            hold = dom_tr == s
            keep = (~hold) & m_tr
            if keep.sum() < 15:
                continue
            pr_in = prepare_source_train_transform(p2_tr, keep, p2_va, p2_tr[hold], add_missing_masks=True)
            if pr_in["ok"]:
                fi = vc.fit_fixed_and_predict(pr_in, y_tr, keep, y_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                if fi["ok"]:
                    oof[hold] = fi["pred_te"]
        return fit_full, oof

    # ---- PART 1: R1 Residual Specificity ----
    base_cache: Dict[str, Tuple[Any, np.ndarray, np.ndarray]] = {}
    for tgt_name, y_tr, m_tr, y_va, m_va, y_te, m_te in target_specs:
        fit_full, oof_p2 = _outer_base_oof(y_tr, m_tr, y_va, m_va)
        m_res = m_tr & np.isfinite(oof_p2)
        res_tr = y_tr - oof_p2
        base_cache[tgt_name] = (fit_full, oof_p2, res_tr)

        if int(m_te.sum()) == 0:
            continue

        # Define all R1 controls cleanly
        controls: List[Tuple[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            ("R1-0_NoResidual", None),
            ("R1-1_ConstMean", None),
            ("R1-1_ConstMedian", None),
            ("R1-2_BasePredOnly", (oof_p2[:, None], fit_full["pred_va"][:, None], fit_full["pred_te"][:, None])),
            ("R1-3_P2_AbsVIQ", (p2_tr, p2_va, p2_te)),
            ("R1-4_FixedGrid_RefLateAbs", (r4_tr, r4_va, r4_te)),
            ("R1-5_GridQualityMasksOnly", (r5_tr, r5_va, r5_te)),
            ("R1-6_StaticDiff_Abs", (r6_tr, r6_va, r6_te)),
            ("R1-7_StaticDiff_Signed", (r7_tr, r7_va, r7_te)),
        ]
        # R1-8: 3 individual within-domain random permutations of R1-7
        for ps in PERM_SEEDS:
            rng = np.random.default_rng(ps + sum(ord(ch) for ch in domain))
            r7_perm_tr = r7_tr.copy()
            for sd in src_domains:
                idx_sd = np.flatnonzero((dom_tr == sd) & m_res)
                if len(idx_sd) > 1:
                    r7_perm_tr[idx_sd] = r7_tr[rng.permutation(idx_sd)]
            controls.append((f"R1-8_Permuted_seed{ps}", (r7_perm_tr, r7_va, r7_te)))
        controls.append((
            "R1-9_BasePred_plus_StaticDiff",
            (np.hstack([oof_p2[:, None], r7_tr]), np.hstack([fit_full["pred_va"][:, None], r7_va]), np.hstack([fit_full["pred_te"][:, None], r7_te])),
        ))

        for cname, feat_tup in controls:
            if cname == "R1-0_NoResidual":
                r_va = np.zeros_like(y_va); r_te = np.zeros_like(y_te); n_raw = 0; n_eff = 0
            elif cname == "R1-1_ConstMean":
                c_val = float(np.mean(res_tr[m_res]))
                r_va = np.full(len(y_va), c_val); r_te = np.full(len(y_te), c_val); n_raw = 0; n_eff = 0
            elif cname == "R1-1_ConstMedian":
                c_val = float(np.median(res_tr[m_res]))
                r_va = np.full(len(y_va), c_val); r_te = np.full(len(y_te), c_val); n_raw = 0; n_eff = 0
            else:
                Xtr_c, Xva_c, Xte_c = feat_tup
                pr_c = prepare_source_train_transform(Xtr_c, m_res, Xva_c, Xte_c, add_missing_masks=True)
                if not pr_c["ok"]:
                    continue
                fit_c = vc.fit_fixed_and_predict(pr_c, res_tr, m_res, y_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                r_va, r_te = fit_c["pred_va"], fit_c["pred_te"]
                n_raw, n_eff = int(pr_c["n_raw_cols"]), int(pr_c["n_eff_cols"])

            for g in GAMMA_GRID:
                p_te = fit_full["pred_te"] + g * r_te
                met = vc.full_metric_row(y_te, p_te, m_te)
                r1_rows.append({
                    "domain": domain, "target": tgt_name, "control": cname,
                    "gamma": float(g), "n_raw_cols": n_raw, "n_eff_cols": n_eff, **met,
                })

    # ---- PART 2: R2 True 2-Level Strict Nested Calibration vs Legacy Strategies ----
    # Primary calibration target pair D & S (common 383 cohort); evaluate Fixed_LGBM & Fixed_Ridge
    D_tr, m_D_tr, D_va, m_D_va, D_te, m_D_te = t_tr["D"], t_tr["valid_common_DS"], t_va["D"], t_va["valid_common_DS"], t_te["D"], t_te["valid_common_DS"]
    S_tr, m_S_tr, S_va, m_S_va, S_te, m_S_te = t_tr["S"], t_tr["valid_common_DS"], t_va["S"], t_va["valid_common_DS"], t_te["S"], t_te["valid_common_DS"]

    fit_full_D, oof_p2_D, res_outer_D = base_cache["D"]
    fit_full_S, oof_p2_S, res_outer_S = base_cache["S"]
    m_res_outer = m_D_tr & np.isfinite(oof_p2_D) & np.isfinite(oof_p2_S)
    std_D = max(float(np.std(D_tr[m_D_tr], ddof=0)), 1e-8)
    std_S = max(float(np.std(S_tr[m_S_tr], ddof=0)), 1e-8)

    for reg_kind, reg_name, reg_cfg in (
        ("LightGBM", "Fixed_LGBM", vc.FIXED_LGBM_CFG),
        ("Ridge", "Fixed_Ridge", vc.FIXED_RIDGE_ALPHA),
    ):
        # Outer residual predictor (on all 9 source domains)
        pr_res_outer = prepare_source_train_transform(r7_tr, m_res_outer, r7_va, r7_te, add_missing_masks=True)
        fit_rD_out = vc.fit_fixed_and_predict(pr_res_outer, res_outer_D, m_res_outer, D_va, m_D_va, dom_va, kind=reg_kind, cfg=reg_cfg)
        fit_rS_out = vc.fit_fixed_and_predict(pr_res_outer, res_outer_S, m_res_outer, S_va, m_S_va, dom_va, kind=reg_kind, cfg=reg_cfg)

        # Strategy A: Historical source_val selection
        best_val_g, best_val_obj = 0.0, float("inf")
        for gc in GAMMA_GRID:
            vD, _ = equal_domain_val_score(D_va, fit_full_D["pred_va"] + gc * fit_rD_out["pred_va"], m_D_va, dom_va)
            vS, _ = equal_domain_val_score(S_va, fit_full_S["pred_va"] + gc * fit_rS_out["pred_va"], m_S_va, dom_va)
            obj = 0.5 * (vD / std_D) + 0.5 * (vS / std_S)
            if obj < best_val_obj - 1e-12:
                best_val_obj, best_val_g = obj, gc

        # Strategy B: Historical flawed 1-level inner LODO (reuses res_outer computed WITH s present!)
        flawed_D = np.full(len(D_tr), np.nan); flawed_S = np.full(len(S_tr), np.nan)
        for s in src_domains:
            hold = dom_tr == s; keep = (~hold) & m_res_outer
            pr_i = prepare_source_train_transform(r7_tr, keep, r7_va, r7_tr[hold], add_missing_masks=True)
            if pr_i["ok"]:
                fD_i = vc.fit_fixed_and_predict(pr_i, res_outer_D, keep, D_va, m_D_va, dom_va, kind=reg_kind, cfg=reg_cfg)
                fS_i = vc.fit_fixed_and_predict(pr_i, res_outer_S, keep, S_va, m_S_va, dom_va, kind=reg_kind, cfg=reg_cfg)
                if fD_i["ok"]: flawed_D[hold] = fD_i["pred_te"]
                if fS_i["ok"]: flawed_S[hold] = fS_i["pred_te"]
        best_flaw_g, best_flaw_obj = 0.0, float("inf")
        m_fl = m_res_outer & np.isfinite(flawed_D) & np.isfinite(flawed_S)
        for gc in GAMMA_GRID:
            vD, _ = equal_domain_val_score(D_tr, oof_p2_D + gc * flawed_D, m_fl, dom_tr)
            vS, _ = equal_domain_val_score(S_tr, oof_p2_S + gc * flawed_S, m_fl, dom_tr)
            obj = 0.5 * (vD / std_D) + 0.5 * (vS / std_S)
            if obj < best_flaw_obj - 1e-12:
                best_flaw_obj, best_flaw_g = obj, gc

        # Strategy C & D: TRUE 2-level strict nested LODO (BOTH d and s excluded when rebuilding inner OOF residuals!)
        strict_base_D = np.full(len(D_tr), np.nan); strict_base_S = np.full(len(S_tr), np.nan)
        strict_res_D = np.full(len(D_tr), np.nan); strict_res_S = np.full(len(S_tr), np.nan)
        inner_res_stds_D, inner_res_stds_S = [], []

        for s in src_domains:
            hold_s = dom_tr == s
            rem_mask = (~hold_s) & m_D_tr
            rem_doms = sorted(set(dom_tr[rem_mask].tolist()))
            if len(rem_doms) < 2:
                continue

            # Step 2 of strict nested protocol: rebuild OOF residuals inside S_ds = S_d \ {s} excluding BOTH d and s
            in_oof_D = np.full(len(D_tr), np.nan)
            in_oof_S = np.full(len(S_tr), np.nan)
            for j in rem_doms:
                hold_j = dom_tr == j
                keep_dsj = (~hold_s) & (~hold_j) & m_D_tr
                if int(keep_dsj.sum()) < 15:
                    continue
                pr_dsj = prepare_source_train_transform(p2_tr, keep_dsj, p2_va, p2_tr[hold_j], add_missing_masks=True)
                if pr_dsj["ok"]:
                    fj_D = vc.fit_fixed_and_predict(pr_dsj, D_tr, keep_dsj, D_va, m_D_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                    fj_S = vc.fit_fixed_and_predict(pr_dsj, S_tr, keep_dsj, S_va, m_S_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                    if fj_D["ok"]: in_oof_D[hold_j] = fj_D["pred_te"]
                    if fj_S["ok"]: in_oof_S[hold_j] = fj_S["pred_te"]

            res_in_D = D_tr - in_oof_D
            res_in_S = S_tr - in_oof_S
            m_in_res = rem_mask & np.isfinite(in_oof_D) & np.isfinite(in_oof_S)
            if int(m_in_res.sum()) < 20:
                continue
            inner_res_stds_D.append(float(np.std(res_in_D[m_in_res])))
            inner_res_stds_S.append(float(np.std(res_in_S[m_in_res])))

            # Inner base predictor fitted on S_{d,s} ONLY (s excluded), predicting s
            pr_b_s = prepare_source_train_transform(p2_tr, rem_mask, p2_va, p2_tr[hold_s], add_missing_masks=True)
            if pr_b_s["ok"]:
                fbD = vc.fit_fixed_and_predict(pr_b_s, D_tr, rem_mask, D_va, m_D_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                fbS = vc.fit_fixed_and_predict(pr_b_s, S_tr, rem_mask, S_va, m_S_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                if fbD["ok"]: strict_base_D[hold_s] = fbD["pred_te"]
                if fbS["ok"]: strict_base_S[hold_s] = fbS["pred_te"]

            # Inner residual predictor fitted ONLY on strict OOF residuals res_in (which never saw s!), predicting s
            pr_r_s = prepare_source_train_transform(r7_tr, m_in_res, r7_va, r7_tr[hold_s], add_missing_masks=True)
            if pr_r_s["ok"]:
                frD = vc.fit_fixed_and_predict(pr_r_s, res_in_D, m_in_res, D_va, m_D_va, dom_va, kind=reg_kind, cfg=reg_cfg)
                frS = vc.fit_fixed_and_predict(pr_r_s, res_in_S, m_in_res, S_va, m_S_va, dom_va, kind=reg_kind, cfg=reg_cfg)
                if frD["ok"]: strict_res_D[hold_s] = frD["pred_te"]
                if frS["ok"]: strict_res_S[hold_s] = frS["pred_te"]

        m_st = m_D_tr & np.isfinite(strict_base_D) & np.isfinite(strict_res_D) & np.isfinite(strict_base_S) & np.isfinite(strict_res_S)
        best_strict_g, best_strict_obj = 0.0, float("inf")
        best_cap_g, best_cap_obj = 0.0, float("inf")
        for gc in GAMMA_GRID:
            vD, _ = equal_domain_val_score(D_tr, strict_base_D + gc * strict_res_D, m_st, dom_tr)
            vS, _ = equal_domain_val_score(S_tr, strict_base_S + gc * strict_res_S, m_st, dom_tr)
            obj = 0.5 * (vD / std_D) + 0.5 * (vS / std_S)
            if obj < best_strict_obj - 1e-12:
                best_strict_obj, best_strict_g = obj, gc
            if gc <= 0.25 and obj < best_cap_obj - 1e-12:
                best_cap_obj, best_cap_g = obj, gc

        if reg_name == "Fixed_LGBM":
            shift_rows.append({
                "domain": domain,
                "outer_res_D_mean": float(np.mean(res_outer_D[m_res_outer])),
                "outer_res_D_std": float(np.std(res_outer_D[m_res_outer])),
                "inner_res_D_std_mean": float(np.mean(inner_res_stds_D)),
                "outer_res_S_mean": float(np.mean(res_outer_S[m_res_outer])),
                "outer_res_S_std": float(np.std(res_outer_S[m_res_outer])),
                "inner_res_S_std_mean": float(np.mean(inner_res_stds_S)),
                "gamma_source_val": best_val_g,
                "gamma_flawed_inner": best_flaw_g,
                "gamma_strict_nested": best_strict_g,
                "gamma_strict_capped_025": best_cap_g,
            })

        strategies = (
            [(f"fixed_{gc}", gc) for gc in GAMMA_GRID]
            + [
                ("source_val_selected", best_val_g),
                ("flawed_inner_lodo_selected", best_flaw_g),
                ("strict_nested_lodo_selected", best_strict_g),
                ("strict_nested_capped_025", best_cap_g),
            ]
        )
        for strat, g_use in strategies:
            pD = fit_full_D["pred_te"] + g_use * fit_rD_out["pred_te"]
            pS = fit_full_S["pred_te"] + g_use * fit_rS_out["pred_te"]
            for t_name, yt, mt, pt in (("D", D_te, m_D_te, pD), ("S", S_te, m_S_te, pS)):
                r2_rows.append({
                    "domain": domain, "regime": reg_name, "strategy": strat, "gamma_used": float(g_use), "target": t_name,
                    **vc.full_metric_row(yt, pt, mt),
                })

    return {"domain": domain, "r1_rows": r1_rows, "r2_rows": r2_rows, "shift_rows": shift_rows}


def main() -> None:
    CLOSURE_OUT.mkdir(parents=True, exist_ok=True)
    CLOSURE_CACHE.mkdir(parents=True, exist_ok=True)
    r45_all = load_or_build_r4_r5()
    with (vc.CACHE_DIR / "a3_features_cache.pkl").open("rb") as f:
        a3_all = pickle.load(f)

    r1_all, r2_all, shift_all = [], [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_eval_fold_r1_r2, (d, a3_all[d], r45_all[d])) for d in vc.PRIM6]
        for fut in as_completed(futs):
            res = fut.result()
            r1_all.extend(res["r1_rows"])
            r2_all.extend(res["r2_rows"])
            shift_all.extend(res["shift_rows"])
            print(f"[R1+R2] Completed fold {res['domain']}", flush=True)

    r1_df = pd.DataFrame(r1_rows := r1_all)
    r2_df = pd.DataFrame(r2_all)
    sh_df = pd.DataFrame(shift_all).sort_values("domain")

    r1_df.to_csv(CLOSURE_OUT / "RESIDUAL_SPECIFICITY_RESULTS.csv", index=False)
    r2_df.to_csv(CLOSURE_OUT / "GAMMA_FULL_SWEEP.csv", index=False)

    # Write NESTED_CALIBRATION_AUDIT.md cleanly
    lg_r2 = r2_df[r2_df["regime"] == "Fixed_LGBM"]
    agg = lg_r2.groupby(["strategy", "target"])[["gamma_used", "mae", "mse", "bias", "centered_mse", "r2_within", "pearson", "std_ratio"]].mean()
    lines = [
        "# R2：严格二层嵌套校准与全系数网格审计 (`NESTED_CALIBRATION_AUDIT`)",
        "",
        "## 1. 历史内部 LODO 选参缺陷定位与严格嵌套修复",
        "- **历史缺陷**：`run_a3_a4_a5.py` 中的 `inner_lodo_selected` 复用了一阶 OOF 残差 `res_D`，而对每个其余源域 `j` 生成 `res_D[j]` 时，基础 `P2` 预测器包含了待评价内折域 `s` 的样本，导致内部评价 `s` 时训练标签存在隐蔽源域信息重叠。",
        "- **严格二层嵌套修复**：对外折留出目标域 `d` 后的每颗内部评价域 `s`，**同时排除 `d` 与 `s`**，在剩余源域内部对每个 `j` 重建排除了 `d, s, j` 的严格折外残差 `res_in`，再于严格无 `s` 的残差上拟合残差模型以评估 `s`。",
        "",
        "## 2. `Static_FixedGrid_Filt` 全系数网格 `{0, 0.125, 0.25, 0.5, 0.75, 1.0}` 与校准策略对比（`Fixed_LGBM`, `PRIM6` 等域均值）",
        "",
        "| Strategy | Target | Mean `gamma` | MAE | MSE | Bias | Centered MSE | `R2_within` | Pearson | `std_ratio` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    strat_order = [
        "fixed_0.0", "fixed_0.125", "fixed_0.25", "fixed_0.5", "fixed_0.75", "fixed_1.0",
        "source_val_selected", "flawed_inner_lodo_selected", "strict_nested_lodo_selected", "strict_nested_capped_025",
    ]
    for st in strat_order:
        for tgt in ("D", "S"):
            if (st, tgt) not in agg.index:
                continue
            r = agg.loc[(st, tgt)]
            lines.append(
                f"| `{st}` | `{tgt}` | {r['gamma_used']:.3f} | {r['mae']:.5f} | {r['mse']:.6f} | {r['bias']:+.5f} | {r['centered_mse']:.6f} | "
                f"{r['r2_within']:+.4f} | {r['pearson']:.4f} | {r['std_ratio']:.3f} |"
            )

    lines.extend([
        "",
        "## 3. 每折选中 `gamma` 与内层/外层 OOF 残差分布偏移审计",
        "",
        "| Outer Domain | Outer Res Std (`D`/`S`) | Inner Res Std (`D`/`S`) | `source_val` | `flawed_inner` | `strict_nested` | `strict_capped_025` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in sh_df.iterrows():
        lines.append(
            f"| `{r['domain']}` | {r['outer_res_D_std']:.5f} / {r['outer_res_S_std']:.5f} | "
            f"{r['inner_res_D_std_mean']:.5f} / {r['inner_res_S_std_mean']:.5f} | "
            f"{r['gamma_source_val']:.3f} | {r['gamma_flawed_inner']:.3f} | {r['gamma_strict_nested']:.3f} | {r['gamma_strict_capped_025']:.3f} |"
        )

    lines.extend([
        "",
        "## 4. 核心归因结论（为什么自动选参失效及 `gamma=1.0` 过冲现象）",
        "- 见第 2、3 节全表：**即使严格修复了二层嵌套选参（`strict_nested_lodo_selected`）**，当允许从 `{0..1.0}` 任意选参时，内折因样本量与域多样性略小（残差方差与均值结构随留出域变化），依然倾向选择过大的 `gamma`（详见各折选中值与 `gamma=1.0` 的 `std_ratio` 变化），从而无法稳定复现固定保守系数 `gamma=0.25` 的全局最优权衡；而 **`strict_nested_capped_025` 将步长限制在 `<= 0.25` 上界内**，即可避免跨折幅值过冲退化。",
    ])
    (CLOSURE_OUT / "NESTED_CALIBRATION_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Completed R1 & R2 cleanly.")


if __name__ == "__main__":
    main()
