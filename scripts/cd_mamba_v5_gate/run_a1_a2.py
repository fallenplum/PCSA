"""A1 & A2: Unified common-cohort D/S/R swap diagnosis, 10-group incremental matrix & OOF residual probes."""
from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit import probe_engine as pe
from scripts.degradation_information_audit.features_e2 import FeatureMeta
from scripts.degradation_information_audit.run_e2 import build_feature_specs
from scripts.cd_mamba_v5_gate import common as vc


def build_a2_feature_groups(metas: Sequence[FeatureMeta]) -> Dict[str, List[str]]:
    """Build exact A2.1 F0..F9 feature column lists from frozen DIA FeatureMeta registry."""
    e2_specs = build_feature_specs(metas)

    def _cols(name: str) -> List[str]:
        return e2_specs[name][1]

    p2 = _cols("P2_F1")
    p5 = _cols("P5_F4")
    p7 = _cols("P7_F6")
    p8_glob = _cols("P8_global_only")
    p8 = _cols("P8_PhysDiff")
    p9 = _cols("P9_PhysDiff_Proto")

    def _union(*lists: Sequence[str]) -> List[str]:
        seen = set()
        out = []
        for lst in lists:
            for c in lst:
                if c not in seen:
                    seen.add(c)
                    out.append(c)
        return out

    return {
        "F0_ConstMean": [],
        "F1_P2_AbsVIQ": list(p2),
        "F2_P5_DeltaVq": list(p5),
        "F3_P8global": list(p8_glob),
        "F4_P8_PhysDiff": list(p8),
        "F5_P9_PhysDiff_Proto": list(p9),
        "F6_P2_plus_P8global": _union(p2, p8_glob),
        "F7_P2_plus_P8": _union(p2, p8),
        "F8_P2_plus_P7": _union(p2, p7),
        "F9_P2_plus_P9_noF0": _union(p2, p9),
    }


def _enrich_ds_targets(domain: str, d_pkl: Mapping[str, Any]) -> Dict[str, Any]:
    """Ensure train/val/test target dicts carry D, S, R, and valid_common_DS."""
    out = dict(d_pkl)
    for split, npz_name in (("t_tr", "train.npz"), ("t_va", "val.npz"), ("t_te", "test.npz")):
        t = dict(out[split])
        if "D" not in t:
            D = t["Y_B1"]
            S = 4.0 * t["Y_B3_short"]
            mc = t["valid_Y_B1"] & t["valid_Y_B3_short"] & np.isfinite(D) & np.isfinite(S)
            t["D"] = D
            t["S"] = S
            t["R"] = np.where(mc, D - S, np.nan)
            t["valid_common_DS"] = mc
        out[split] = t
    return out


def _full_metric_row(y_true: np.ndarray, y_pred: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    met = dc.compute_target_metrics(y_true, y_pred, valid_mask, include_mape=False)
    bias = met["bias"]
    met["bias_sq"] = float(bias * bias) if bias is not None else None
    if valid_mask is None:
        m = np.isfinite(y_true) & np.isfinite(y_pred)
    else:
        m = np.asarray(valid_mask, dtype=bool) & np.isfinite(y_true) & np.isfinite(y_pred)
    met["true_mean"] = float(np.mean(y_true[m])) if m.any() else None
    met["pred_mean"] = float(np.mean(y_pred[m])) if m.any() else None
    return met


def _eval_fold_a1_a2(args: Tuple[str, Dict[str, List[str]]]) -> Dict[str, Any]:
    domain, groups = args
    with (vc.DIA_CACHE / f"e2_fold_{domain}.pkl").open("rb") as f:
        raw_data = pickle.load(f)
    data = _enrich_ds_targets(domain, raw_data)

    df_tr, df_va, df_te = data["X_tr"], data["X_va"], data["X_te"]
    t_tr, t_va, t_te = data["t_tr"], data["t_va"], data["t_te"]
    dom_tr, dom_va = data["dom_tr"], data["dom_va"]

    # Common cohort mask (valid_Y_B1 & valid_Y_B3_short) across train, val, AND test
    m_tr_ds = t_tr["valid_common_DS"]
    m_va_ds = t_va["valid_common_DS"]
    m_te_ds = t_te["valid_common_DS"]

    D_tr, S_tr, R_tr = t_tr["D"], t_tr["S"], t_tr["R"]
    D_va, S_va, R_va = t_va["D"], t_va["S"], t_va["R"]
    D_te, S_te, R_te = t_te["D"], t_te["S"], t_te["R"]

    # Y_A on same domain splits (also evaluate Y_A on valid_common_DS vs all valid_Y_A)
    YA_tr, m_tr_A = t_tr["Y_A"], t_tr["valid_Y_A"]
    YA_va, m_va_A = t_va["Y_A"], t_va["valid_Y_A"]
    YA_te, m_te_A = t_te["Y_A"], t_te["valid_Y_A"]

    audit_rows: List[Dict[str, Any]] = []
    for sp, tdict, m_c in (("train", t_tr, m_tr_ds), ("val", t_va, m_va_ds), ("test", t_te, m_te_ds)):
        nc = int(m_c.sum())
        Dc, Sc, Rc = tdict["D"][m_c], tdict["S"][m_c], tdict["R"][m_c]
        corr_ds = float(np.corrcoef(Dc, Sc)[0, 1]) if nc >= 2 and np.std(Dc) > 0 and np.std(Sc) > 0 else None
        audit_rows.append({
            "domain": domain,
            "split": sp,
            "n_total": int(len(m_c)),
            "n_valid_D_B1": int(tdict["valid_Y_B1"].sum()),
            "n_valid_S_B3s": int(tdict["valid_Y_B3_short"].sum()),
            "n_common_DS": nc,
            "n_valid_Y_A": int(tdict["valid_Y_A"].sum()),
            "mean_D": float(np.mean(Dc)) if nc else None,
            "std_D": float(np.std(Dc, ddof=0)) if nc else None,
            "mean_S": float(np.mean(Sc)) if nc else None,
            "std_S": float(np.std(Sc, ddof=0)) if nc else None,
            "mean_R": float(np.mean(Rc)) if nc else None,
            "std_R": float(np.std(Rc, ddof=0)) if nc else None,
            "corr_D_S": corr_ds,
        })

    matched_rows: List[Dict[str, Any]] = []
    swap_rows: List[Dict[str, Any]] = []
    joint_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []

    preps_ds: Dict[str, Dict[str, Any]] = {}
    preps_ya: Dict[str, Dict[str, Any]] = {}

    for gname, cols in groups.items():
        if gname == "F0_ConstMean":
            p_ds = {"ok": True, "X_tr": np.zeros((len(D_tr), 0)), "X_va": np.zeros((len(D_va), 0)), "X_te": np.zeros((len(D_te), 0)), "n_raw_cols": 0, "n_mask_cols": 0, "n_eff_cols": 0}
            p_ya = p_ds
            reg_modes = [("ConstMean", "ConstMean", None)]
        else:
            Xtr_raw = df_tr[cols].to_numpy(dtype=np.float64)
            Xva_raw = df_va[cols].to_numpy(dtype=np.float64)
            Xte_raw = df_te[cols].to_numpy(dtype=np.float64)
            p_ds = pe.prepare_source_train_transform(Xtr_raw, m_tr_ds, Xva_raw, Xte_raw, add_missing_masks=True)
            p_ya = pe.prepare_source_train_transform(Xtr_raw, m_tr_A, Xva_raw, Xte_raw, add_missing_masks=True)
            # Determine common configs (Fixed_LGBM, Fixed_Ridge, SharedSelect_LGBM, SharedSelect_Ridge)
            cfg_lgb_shared, _ = vc.select_shared_ds_config(p_ds, D_tr, S_tr, m_tr_ds, D_va, S_va, m_va_ds, dom_va, kind="LightGBM")
            cfg_rdg_shared, _ = vc.select_shared_ds_config(p_ds, D_tr, S_tr, m_tr_ds, D_va, S_va, m_va_ds, dom_va, kind="Ridge")
            reg_modes = [
                ("Fixed_LGBM", "LightGBM", vc.FIXED_LGBM_CFG),
                ("Fixed_Ridge", "Ridge", vc.FIXED_RIDGE_ALPHA),
                ("SharedSelect_LGBM", "LightGBM", cfg_lgb_shared),
                ("SharedSelect_Ridge", "Ridge", cfg_rdg_shared),
            ]
        preps_ds[gname] = p_ds
        preps_ya[gname] = p_ya

        for regime, rkind, rcfg in reg_modes:
            res_D = vc.fit_fixed_and_predict(p_ds, D_tr, m_tr_ds, D_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
            res_S = vc.fit_fixed_and_predict(p_ds, S_tr, m_tr_ds, S_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
            res_R = vc.fit_fixed_and_predict(p_ds, R_tr, m_tr_ds, R_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
            res_A = vc.fit_fixed_and_predict(p_ya, YA_tr, m_tr_A, YA_va, m_va_A, dom_va, kind=rkind, cfg=rcfg)

            if not (res_D["ok"] and res_S["ok"]):
                continue

            pD = res_D["pred_te"]
            pS = res_S["pred_te"]
            pR = res_R["pred_te"] if res_R["ok"] else np.full_like(pD, np.nan)
            pS_plus_R = pS + pR

            # Prediction agreement between D_model and S_model on target common cohort
            pDc = pD[m_te_ds]
            pSc = pS[m_te_ds]
            pred_ds_pearson = float(stats.pearsonr(pDc, pSc)[0]) if (len(pDc) >= 2 and np.std(pDc) > 1e-15 and np.std(pSc) > 1e-15) else None
            pred_ds_mae = float(np.mean(np.abs(pDc - pSc)))

            # Record matched probe & joint incremental table for D, S, R, and Y_A
            for tgt_lbl, y_true, y_pred, vm_eval, val_m, val_r2 in (
                ("D", D_te, pD, m_te_ds, res_D["val_mae"], res_D["val_r2_within"]),
                ("S", S_te, pS, m_te_ds, res_S["val_mae"], res_S["val_r2_within"]),
                ("R", R_te, pR, m_te_ds, res_R["val_mae"], res_R["val_r2_within"]),
                ("S_plus_R_to_D", D_te, pS_plus_R, m_te_ds, res_S["val_mae"], res_S["val_r2_within"]),
                ("Y_A_commonDS", YA_te, res_A["pred_te"], m_te_ds & m_te_A, res_A["val_mae"], res_A["val_r2_within"]),
                ("Y_A_allValid", YA_te, res_A["pred_te"], m_te_A, res_A["val_mae"], res_A["val_r2_within"]),
            ):
                m_row = {
                    "domain": domain,
                    "group": gname,
                    "regime": regime,
                    "regressor_kind": rkind,
                    "shared_cfg": res_D["cfg_str"],
                    "n_raw_cols": p_ds.get("n_raw_cols", 0),
                    "n_mask_cols": p_ds.get("n_mask_cols", 0),
                    "n_eff_cols": p_ds.get("n_eff_cols", 0),
                    "target_eval": tgt_lbl,
                    "val_mae": val_m,
                    "val_r2_within": val_r2,
                    "pred_ds_pearson": pred_ds_pearson,
                    "pred_ds_mae": pred_ds_mae,
                    **_full_metric_row(y_true, y_pred, vm_eval),
                }
                joint_rows.append(m_row)
                if tgt_lbl in ("D", "S", "R", "S_plus_R_to_D"):
                    matched_rows.append(m_row)

            # 2x2 Swap matrix entries
            for trained_on, pred_arr, val_m in (("D_model", pD, res_D["val_mae"]), ("S_model", pS, res_S["val_mae"])):
                for eval_on, true_arr in (("D_true", D_te), ("S_true", S_te)):
                    swap_rows.append({
                        "domain": domain,
                        "group": gname,
                        "regime": regime,
                        "shared_cfg": res_D["cfg_str"],
                        "trained_on": trained_on,
                        "evaluated_on": eval_on,
                        "val_mae": val_m,
                        "pred_ds_pearson": pred_ds_pearson,
                        "pred_ds_mae": pred_ds_mae,
                        **_full_metric_row(true_arr, pred_arr, m_te_ds),
                    })
            swap_rows.append({
                "domain": domain, "group": gname, "regime": regime, "shared_cfg": res_D["cfg_str"],
                "trained_on": "R_model", "evaluated_on": "R_true", "val_mae": res_R["val_mae"],
                "pred_ds_pearson": pred_ds_pearson, "pred_ds_mae": pred_ds_mae,
                **_full_metric_row(R_te, pR, m_te_ds),
            })

    # ---- A2.2: Out-of-Fold Residual Incremental Prediction ----
    base_groups = ("F1_P2_AbsVIQ", "F8_P2_plus_P7")
    diff_groups = ("F2_P5_DeltaVq", "F3_P8global", "F4_P8_PhysDiff")
    src_domains = sorted(set(dom_tr[m_tr_ds]))

    for rkind, rcfg_name, rcfg in (("LightGBM", "Fixed_LGBM", vc.FIXED_LGBM_CFG), ("Ridge", "Fixed_Ridge", vc.FIXED_RIDGE_ALPHA)):
        for bg in base_groups:
            Xtr_b = df_tr[groups[bg]].to_numpy(dtype=np.float64)
            Xva_b = df_va[groups[bg]].to_numpy(dtype=np.float64)
            Xte_b = df_te[groups[bg]].to_numpy(dtype=np.float64)

            # Fit full outer base for D, S, and Y_A
            prep_b_ds = pe.prepare_source_train_transform(Xtr_b, m_tr_ds, Xva_b, Xte_b, add_missing_masks=True)
            prep_b_ya = pe.prepare_source_train_transform(Xtr_b, m_tr_A, Xva_b, Xte_b, add_missing_masks=True)
            full_bD = vc.fit_fixed_and_predict(prep_b_ds, D_tr, m_tr_ds, D_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
            full_bS = vc.fit_fixed_and_predict(prep_b_ds, S_tr, m_tr_ds, S_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
            full_bA = vc.fit_fixed_and_predict(prep_b_ya, YA_tr, m_tr_A, YA_va, m_va_A, dom_va, kind=rkind, cfg=rcfg)

            # Inner LODO cross-fitting on source_train strictly for OOF residuals
            oof_D = np.full(len(D_tr), np.nan, dtype=np.float64)
            oof_S = np.full(len(S_tr), np.nan, dtype=np.float64)
            oof_A = np.full(len(YA_tr), np.nan, dtype=np.float64)
            for sd_in in src_domains:
                in_hold = dom_tr == sd_in
                in_keep_ds = (~in_hold) & m_tr_ds
                in_keep_A = (~in_hold) & m_tr_A
                # Fit scaler + base on (~sd_in) ONLY, predict on sd_in ONLY
                pr_in_ds = pe.prepare_source_train_transform(Xtr_b, in_keep_ds, Xva_b, Xtr_b[in_hold], add_missing_masks=True)
                if pr_in_ds["ok"]:
                    r_in_D = vc.fit_fixed_and_predict(pr_in_ds, D_tr, in_keep_ds, D_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
                    r_in_S = vc.fit_fixed_and_predict(pr_in_ds, S_tr, in_keep_ds, S_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
                    if r_in_D["ok"]:
                        oof_D[in_hold] = r_in_D["pred_te"]
                    if r_in_S["ok"]:
                        oof_S[in_hold] = r_in_S["pred_te"]
                pr_in_A = pe.prepare_source_train_transform(Xtr_b, in_keep_A, Xva_b, Xtr_b[in_hold], add_missing_masks=True)
                if pr_in_A["ok"]:
                    r_in_A = vc.fit_fixed_and_predict(pr_in_A, YA_tr, in_keep_A, YA_va, m_va_A, dom_va, kind=rkind, cfg=rcfg)
                    if r_in_A["ok"]:
                        oof_A[in_hold] = r_in_A["pred_te"]

            m_tr_res_ds = m_tr_ds & np.isfinite(oof_D) & np.isfinite(oof_S)
            m_tr_res_A = m_tr_A & np.isfinite(oof_A)
            res_oof_D = D_tr - oof_D
            res_oof_S = S_tr - oof_S
            res_oof_A = YA_tr - oof_A

            std_D = max(float(np.std(D_tr[m_tr_ds], ddof=0)), 1e-8)
            std_S = max(float(np.std(S_tr[m_tr_ds], ddof=0)), 1e-8)

            for dg in diff_groups:
                Xtr_d = df_tr[groups[dg]].to_numpy(dtype=np.float64)
                Xva_d = df_va[groups[dg]].to_numpy(dtype=np.float64)
                Xte_d = df_te[groups[dg]].to_numpy(dtype=np.float64)
                prep_d_ds = pe.prepare_source_train_transform(Xtr_d, m_tr_res_ds, Xva_d, Xte_d, add_missing_masks=True)
                prep_d_ya = pe.prepare_source_train_transform(Xtr_d, m_tr_res_A, Xva_d, Xte_d, add_missing_masks=True)

                fit_rD = vc.fit_fixed_and_predict(prep_d_ds, res_oof_D, m_tr_res_ds, D_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
                fit_rS = vc.fit_fixed_and_predict(prep_d_ds, res_oof_S, m_tr_res_ds, S_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
                fit_rA = vc.fit_fixed_and_predict(prep_d_ya, res_oof_A, m_tr_res_A, YA_va, m_va_A, dom_va, kind=rkind, cfg=rcfg)
                if not (fit_rD["ok"] and fit_rS["ok"]):
                    continue

                # Select common gamma on source_val standardized D/S equal-domain MAE
                best_gamma = 0.0
                best_g_obj = float("inf")
                for g_cand in (0.0, 0.25, 0.5, 1.0):
                    pva_D = full_bD["pred_va"] + g_cand * fit_rD["pred_va"]
                    pva_S = full_bS["pred_va"] + g_cand * fit_rS["pred_va"]
                    vmD, _ = pe.equal_domain_val_score(D_va, pva_D, m_va_ds, dom_va)
                    vmS, _ = pe.equal_domain_val_score(S_va, pva_S, m_va_ds, dom_va)
                    obj = 0.5 * (vmD / std_D) + 0.5 * (vmS / std_S)
                    if obj < best_g_obj - 1e-12:
                        best_g_obj = obj
                        best_gamma = g_cand

                # Select gamma strictly via nested inner-LODO cross-domain OOF MAE on source_train (zero target leakage)
                inner_rD = np.full(len(D_tr), np.nan, dtype=np.float64)
                inner_rS = np.full(len(S_tr), np.nan, dtype=np.float64)
                inner_rA = np.full(len(YA_tr), np.nan, dtype=np.float64)
                for sd_in in src_domains:
                    in_hold = dom_tr == sd_in
                    in_k_ds = (~in_hold) & m_tr_res_ds
                    pr_d = pe.prepare_source_train_transform(Xtr_d, in_k_ds, Xva_d, Xtr_d[in_hold], add_missing_masks=True)
                    if pr_d["ok"]:
                        fD_i = vc.fit_fixed_and_predict(pr_d, res_oof_D, in_k_ds, D_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
                        fS_i = vc.fit_fixed_and_predict(pr_d, res_oof_S, in_k_ds, S_va, m_va_ds, dom_va, kind=rkind, cfg=rcfg)
                        if fD_i["ok"]:
                            inner_rD[in_hold] = fD_i["pred_te"]
                        if fS_i["ok"]:
                            inner_rS[in_hold] = fS_i["pred_te"]
                    in_k_A = (~in_hold) & m_tr_res_A
                    pr_dA = pe.prepare_source_train_transform(Xtr_d, in_k_A, Xva_d, Xtr_d[in_hold], add_missing_masks=True)
                    if pr_dA["ok"]:
                        fA_i = vc.fit_fixed_and_predict(pr_dA, res_oof_A, in_k_A, YA_va, m_va_A, dom_va, kind=rkind, cfg=rcfg)
                        if fA_i["ok"]:
                            inner_rA[in_hold] = fA_i["pred_te"]

                lodo_gamma = 0.0
                lodo_g_obj = float("inf")
                m_lodo_ds = m_tr_res_ds & np.isfinite(inner_rD) & np.isfinite(inner_rS)
                for g_cand in (0.0, 0.25, 0.5, 1.0):
                    p_lD = oof_D + g_cand * inner_rD
                    p_lS = oof_S + g_cand * inner_rS
                    vmD_l, _ = pe.equal_domain_val_score(D_tr, p_lD, m_lodo_ds, dom_tr)
                    vmS_l, _ = pe.equal_domain_val_score(S_tr, p_lS, m_lodo_ds, dom_tr)
                    obj_l = 0.5 * (vmD_l / std_D) + 0.5 * (vmS_l / std_S)
                    if obj_l < lodo_g_obj - 1e-12:
                        lodo_g_obj = obj_l
                        lodo_gamma = g_cand

                lodo_gamma_A = 0.0
                lodo_gA_mae = float("inf")
                m_lodo_A = m_tr_res_A & np.isfinite(inner_rA)
                if m_lodo_A.any():
                    for g_cand in (0.0, 0.25, 0.5, 1.0):
                        p_lA = oof_A + g_cand * inner_rA
                        vmA_l, _ = pe.equal_domain_val_score(YA_tr, p_lA, m_lodo_A, dom_tr)
                        if vmA_l < lodo_gA_mae - 1e-12:
                            lodo_gA_mae = vmA_l
                            lodo_gamma_A = g_cand

                # Also select gamma for Y_A independently on Y_A source_val
                best_gamma_A = 0.0
                best_gA_mae = float("inf")
                if fit_rA["ok"] and full_bA["ok"]:
                    for g_cand in (0.0, 0.25, 0.5, 1.0):
                        pva_A = full_bA["pred_va"] + g_cand * fit_rA["pred_va"]
                        vmA, _ = pe.equal_domain_val_score(YA_va, pva_A, m_va_A, dom_va)
                        if vmA < best_gA_mae - 1e-12:
                            best_gA_mae = vmA
                            best_gamma_A = g_cand

                # Emit rows for val_selected, inner_lodo_selected AND fixed gamma grid
                gamma_specs = [
                    ("val_selected", best_gamma, best_gamma_A),
                    ("inner_lodo_selected", lodo_gamma, lodo_gamma_A),
                ] + [(f"fixed_{gv}", gv, gv) for gv in (0.0, 0.25, 0.5, 1.0)]
                for g_mode, g_ds, g_A in gamma_specs:
                    p_D = full_bD["pred_te"] + g_ds * fit_rD["pred_te"]
                    p_S = full_bS["pred_te"] + g_ds * fit_rS["pred_te"]
                    oof_rows.append({
                        "domain": domain, "regime": rcfg_name, "base_group": bg, "diff_group": dg,
                        "gamma_mode": g_mode, "gamma_used": g_ds, "target_eval": "D",
                        "val_obj_ds": best_g_obj,
                        **_full_metric_row(D_te, p_D, m_te_ds),
                    })
                    oof_rows.append({
                        "domain": domain, "regime": rcfg_name, "base_group": bg, "diff_group": dg,
                        "gamma_mode": g_mode, "gamma_used": g_ds, "target_eval": "S",
                        "val_obj_ds": best_g_obj,
                        **_full_metric_row(S_te, p_S, m_te_ds),
                    })
                    if fit_rA["ok"] and full_bA["ok"]:
                        p_A = full_bA["pred_te"] + g_A * fit_rA["pred_te"]
                        oof_rows.append({
                            "domain": domain, "regime": rcfg_name, "base_group": bg, "diff_group": dg,
                            "gamma_mode": g_mode, "gamma_used": g_A, "target_eval": "Y_A_commonDS",
                            "val_obj_ds": best_gA_mae,
                            **_full_metric_row(YA_te, p_A, m_te_ds & m_te_A),
                        })

    return {"audit": audit_rows, "matched": matched_rows, "swap": swap_rows, "joint": joint_rows, "oof": oof_rows}


def run_a1_a2() -> None:
    vc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (vc.DIA_CACHE / f"e2_fold_{vc.PRIM6[0]}.pkl").open("rb") as f:
        sample = pickle.load(f)
    groups = build_a2_feature_groups(sample["metas"])
    print("A2.1 groups:", {k: len(v) for k, v in groups.items()})

    with ProcessPoolExecutor(max_workers=6) as ex:
        res_list = list(ex.map(_eval_fold_a1_a2, [(d, groups) for d in vc.PRIM6]))

    audit_df = pd.DataFrame([r for res in res_list for r in res["audit"]])
    matched_df = pd.DataFrame([r for res in res_list for r in res["matched"]])
    swap_df = pd.DataFrame([r for res in res_list for r in res["swap"]])
    joint_df = pd.DataFrame([r for res in res_list for r in res["joint"]])
    oof_df = pd.DataFrame([r for res in res_list for r in res["oof"]])

    tot_te_common = int(audit_df[audit_df["split"] == "test"]["n_common_DS"].sum())
    assert tot_te_common == 383, f"Expected 383 common test cells across PRIM6, got {tot_te_common}"

    audit_df.to_csv(vc.OUT_DIR / "COMMON_COHORT_TARGET_AUDIT.csv", index=False)
    matched_df.to_csv(vc.OUT_DIR / "B1_B3_MATCHED_PROBE_RESULTS.csv", index=False)
    swap_df.to_csv(vc.OUT_DIR / "CROSS_TARGET_PREDICTION_MATRIX.csv", index=False)
    joint_df.to_csv(vc.OUT_DIR / "JOINT_FEATURE_INCREMENTAL_RESULTS.csv", index=False)
    oof_df.to_csv(vc.OUT_DIR / "OOF_RESIDUAL_PROBE_RESULTS.csv", index=False)

    print(f"Completed A1 & A2 cleanly (common PRIM6 test cells = {tot_te_common}).")


def main() -> None:
    run_a1_a2()


if __name__ == "__main__":
    main()
