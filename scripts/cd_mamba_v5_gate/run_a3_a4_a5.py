"""A3 + A4 + A5: Self-referenced fixed-coordinate field extraction, Q(V) stability audit,
Static vs Dynamic & Permutation comparison, and strictly matched Signed vs Abs control.
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

PERM_SEEDS = (2024, 1234, 31415)


def _extract_10v100_from_fields(fields: Dict[str, Any], *, use_filtered_qv: bool = True, abs_only: bool = False) -> np.ndarray:
    """Strictly matched 10v100 delta features [60..79] - [0..19] across (dv_c, dv_d, dq_c, dq_d) -> 28 cols."""
    dv = fields["dv"].copy()
    dv_m = fields["dv_mask"].copy()
    dq = fields["dq_filt" if use_filtered_qv else "dq_basic"].copy()
    dq_m = fields["dq_filt_mask" if use_filtered_qv else "dq_basic_mask"].copy()
    N = dv.shape[0]
    out = np.full((N, 28), np.nan, dtype=np.float32)
    maps = ((dv[:, 0], dv_m[:, 0]), (dv[:, 1], dv_m[:, 1]), (dq[:, 0], dq_m[:, 0]), (dq[:, 1], dq_m[:, 1]))
    for m_idx, (arr, msk) in enumerate(maps):
        # Compute pointwise delta D_late[60:80] - D_early[0:20] at matched grid coordinates
        late = np.where(msk[:, 60:80], arr[:, 60:80], np.nan)
        early = np.where(msk[:, :20], arr[:, :20], np.nan)
        m_l = np.nanmean(late, axis=1)   # (N, G)
        m_e = np.nanmean(early, axis=1)  # (N, G)
        delta_g = m_l - m_e              # (N, G)
        if abs_only:
            delta_g = np.abs(delta_g)
        for i in range(N):
            v = delta_g[i][np.isfinite(delta_g[i])]
            if len(v) < 4:
                continue
            out[i, m_idx * 7:(m_idx + 1) * 7] = np.array([
                float(np.mean(v)),
                float(np.median(v)),
                float(np.std(v)),
                float(np.percentile(v, 10)),
                float(np.percentile(v, 25)),
                float(np.percentile(v, 75)),
                float(np.percentile(v, 90)),
            ], dtype=np.float32)
    return out


def _extract_split_bundles(fields: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Compute all A3/A4/A5 matrices for one split's extracted differential fields."""
    b_filt_s = dfld.build_static_and_dynamic_representations(fields, use_filtered_qv=True, abs_only=False)
    b_filt_a = dfld.build_static_and_dynamic_representations(fields, use_filtered_qv=True, abs_only=True)
    b_basic_s = dfld.build_static_and_dynamic_representations(fields, use_filtered_qv=False, abs_only=False)

    dyn_ord_s = dfld.extract_ordered_from_seq(b_filt_s["cyc_seq"], permute_seed=None)
    dyn_ord_a = dfld.extract_ordered_from_seq(b_filt_a["cyc_seq"], permute_seed=None)
    dyn_unord_s = dfld.extract_unordered_from_seq(b_filt_s["cyc_seq"])
    dyn_basic_ord = dfld.extract_ordered_from_seq(b_basic_s["cyc_seq"], permute_seed=None)

    perm_dict = {}
    for ps in PERM_SEEDS:
        perm_dict[ps] = dfld.extract_ordered_from_seq(b_filt_s["cyc_seq"], permute_seed=ps)

    return {
        "static_filt_signed": b_filt_s["static_fixed"],
        "static_filt_abs": b_filt_a["static_fixed"],
        "static_basic_signed": b_basic_s["static_fixed"],
        "dyn_unord_signed": dyn_unord_s,
        "dyn_ord_signed": dyn_ord_s,
        "dyn_ord_abs": dyn_ord_a,
        "dyn_basic_ord_signed": dyn_basic_ord,
        "dyn_perm": perm_dict,
        "d10v100_signed": _extract_10v100_from_fields(fields, use_filtered_qv=True, abs_only=False),
        "d10v100_abs": _extract_10v100_from_fields(fields, use_filtered_qv=True, abs_only=True),
    }


def _process_one_domain_a3(domain: str) -> Dict[str, Any]:
    te = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
    f_te = dfld.extract_domain_fields(te)
    qv_rows, cov_rows = dfld.summarize_domain_field_qa(domain, f_te)
    out: Dict[str, Any] = {
        "domain": domain,
        "qv_rows": qv_rows,
        "cov_rows": cov_rows,
        "te_bundles": _extract_split_bundles(f_te),
        "src_cov_summary": None,
        "tr_bundles": None,
        "va_bundles": None,
    }
    if domain in vc.PRIM6:
        tr = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
        va = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
        f_tr = dfld.extract_domain_fields(tr)
        f_va = dfld.extract_domain_fields(va)
        _, tr_cov = dfld.summarize_domain_field_qa(f"{domain}_src_tr", f_tr)
        va_qv, va_cov = dfld.summarize_domain_field_qa(f"{domain}_src_va", f_va)
        out["src_cov_summary"] = {"tr_cov": tr_cov, "va_qv": va_qv, "va_cov": va_cov}
        out["tr_bundles"] = _extract_split_bundles(f_tr)
        out["va_bundles"] = _extract_split_bundles(f_va)
    return out


def _eval_fold_a4_a5(args: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
    domain, d_cache = args
    tr_np = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
    va_np = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
    te_np = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
    with open(dc.ROOT / ".cache/degradation_information_audit/work_cache" / f"e2_fold_{domain}.pkl", "rb") as f:
        fold = pickle.load(f)

    t_tr = vc.extract_common_ds_targets(tr_np)
    t_va = vc.extract_common_ds_targets(va_np)
    t_te = vc.extract_common_ds_targets(te_np)

    m_tr = t_tr["valid_common_DS"]
    m_va = t_va["valid_common_DS"]
    m_te = t_te["valid_common_DS"]

    D_tr, S_tr, R_tr = t_tr["D"], t_tr["S"], t_tr["R"]
    D_va, S_va, R_va = t_va["D"], t_va["S"], t_va["R"]
    D_te, S_te, R_te = t_te["D"], t_te["S"], t_te["R"]
    YA_tr, YA_va, YA_te = t_tr["Y_A"], t_va["Y_A"], t_te["Y_A"]
    m_YA_tr = m_tr & np.isfinite(YA_tr)
    m_YA_va = m_va & np.isfinite(YA_va)
    m_YA_te = m_te & np.isfinite(YA_te)

    # DIA baseline features (P2_F1, P7_F6, P8_PhysDiff)
    metas = fold["metas"]
    specs = build_feature_specs(metas)
    def _dia_cols(keys: Tuple[str, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols: List[str] = []
        seen = set()
        for k in keys:
            for c in specs[k][1]:
                if c not in seen:
                    cols.append(c); seen.add(c)
        return (
            fold["X_tr"][cols].to_numpy(dtype=np.float32),
            fold["X_va"][cols].to_numpy(dtype=np.float32),
            fold["X_te"][cols].to_numpy(dtype=np.float32),
        )

    p2_tr, p2_va, p2_te = _dia_cols(("P2_F1",))
    p2p7_tr, p2p7_va, p2p7_te = _dia_cols(("P2_F1", "P7_F6"))
    dom_va = fold["dom_va"]

    tr_b = d_cache["tr_bundles"]
    va_b = d_cache["va_bundles"]
    te_b = d_cache["te_bundles"]

    # Helper to evaluate any (X_tr, X_va, X_te) under Fixed_LGBM, Fixed_Ridge, SharedSelect_LGBM
    def _run_probe_suite(X_tr, X_va, X_te, *, rep_name: str, family: str, extra_meta: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        prep = prepare_source_train_transform(X_tr, m_tr, X_va, X_te, add_missing_masks=True, pca_dim=None)
        if not prep.get("ok", False):
            return []
        rows: List[Dict[str, Any]] = []
        # 1. Fixed_LGBM + Fixed_Ridge + SharedSelect_LGBM
        cfg_sh_lgbm, _ = vc.select_shared_ds_config(
            prep, D_tr, S_tr, m_tr, D_va, S_va, m_va, dom_va, kind="LightGBM"
        )
        regimes = (
            ("Fixed_LGBM", "LightGBM", vc.FIXED_LGBM_CFG),
            ("Fixed_Ridge", "Ridge", vc.FIXED_RIDGE_ALPHA),
            ("SharedSelect_LGBM", "LightGBM", cfg_sh_lgbm),
        )
        for reg_name, kind, cfg in regimes:
            fit_D = vc.fit_fixed_and_predict(prep, D_tr, m_tr, D_va, m_va, dom_va, kind=kind, cfg=cfg)
            fit_S = vc.fit_fixed_and_predict(prep, S_tr, m_tr, S_va, m_va, dom_va, kind=kind, cfg=cfg)
            fit_R = vc.fit_fixed_and_predict(prep, R_tr, m_tr, R_va, m_va, dom_va, kind=kind, cfg=cfg)
            fit_YA = vc.fit_fixed_and_predict(prep, YA_tr, m_YA_tr, YA_va, m_YA_va, dom_va, kind=kind, cfg=cfg)
            preds_eval = (
                ("D", D_te, m_te, fit_D["pred_te"]),
                ("S", S_te, m_te, fit_S["pred_te"]),
                ("R", R_te, m_te, fit_R["pred_te"]),
                ("Y_A_commonDS", YA_te, m_YA_te, fit_YA["pred_te"]),
            )
            for tgt_eval, y_true, msk, y_pred in preds_eval:
                met = vc.full_metric_row(y_true, y_pred, msk)
                r = {
                    "domain": domain,
                    "family": family,
                    "representation": rep_name,
                    "regime": reg_name,
                    "regressor_kind": kind,
                    "shared_cfg": str(cfg),
                    "n_raw_cols": int(prep["n_raw_cols"]),
                    "n_mask_cols": int(prep["n_mask_cols"]),
                    "n_eff_cols": int(prep["n_eff_cols"]),
                    "target_eval": tgt_eval,
                    **(extra_meta or {}),
                    **met,
                }
                rows.append(r)
        return rows

    a4_rows: List[Dict[str, Any]] = []
    # Baselines + Static_DIA
    for rep_name, fam, keys in (
        ("P2_AbsVIQ", "Control", ("P2_F1",)),
        ("P2_plus_P7", "Control", ("P2_F1", "P7_F6")),
        ("Static_DIA_10v100", "Static_DIA", ("P5_F4",)),
        ("Static_DIA_P8", "Static_DIA", ("P8_PhysDiff",)),
        ("Static_DIA_P2_plus_P8", "Static_DIA", ("P2_F1", "P8_PhysDiff")),
    ):
        Xtr, Xva, Xte = _dia_cols(keys)
        a4_rows.extend(_run_probe_suite(Xtr, Xva, Xte, rep_name=rep_name, family=fam))

    # Static_FixedGrid (filtered & basic), Dynamic_Unordered, Dynamic_Ordered + concatenations
    a3_reps = (
        ("Static_FixedGrid_Filt", "Static_FixedGrid", tr_b["static_filt_signed"], va_b["static_filt_signed"], te_b["static_filt_signed"]),
        ("Static_FixedGrid_Basic", "Static_FixedGrid", tr_b["static_basic_signed"], va_b["static_basic_signed"], te_b["static_basic_signed"]),
        ("Static_FixedGrid_plus_P2", "Static_FixedGrid", np.hstack([p2_tr, tr_b["static_filt_signed"]]), np.hstack([p2_va, va_b["static_filt_signed"]]), np.hstack([p2_te, te_b["static_filt_signed"]])),
        ("Static_FixedGrid_plus_P2P7", "Static_FixedGrid", np.hstack([p2p7_tr, tr_b["static_filt_signed"]]), np.hstack([p2p7_va, va_b["static_filt_signed"]]), np.hstack([p2p7_te, te_b["static_filt_signed"]])),
        ("Dynamic_Unordered", "Dynamic_Unordered", tr_b["dyn_unord_signed"], va_b["dyn_unord_signed"], te_b["dyn_unord_signed"]),
        ("Dynamic_Unordered_plus_P2", "Dynamic_Unordered", np.hstack([p2_tr, tr_b["dyn_unord_signed"]]), np.hstack([p2_va, va_b["dyn_unord_signed"]]), np.hstack([p2_te, te_b["dyn_unord_signed"]])),
        ("Dynamic_Unordered_plus_P2P7", "Dynamic_Unordered", np.hstack([p2p7_tr, tr_b["dyn_unord_signed"]]), np.hstack([p2p7_va, va_b["dyn_unord_signed"]]), np.hstack([p2p7_te, te_b["dyn_unord_signed"]])),
        ("Dynamic_Ordered", "Dynamic_Ordered", tr_b["dyn_ord_signed"], va_b["dyn_ord_signed"], te_b["dyn_ord_signed"]),
        ("Dynamic_Ordered_Filt_Basic", "Dynamic_Ordered", tr_b["dyn_basic_ord_signed"], va_b["dyn_basic_ord_signed"], te_b["dyn_basic_ord_signed"]),
        ("Dynamic_Ordered_plus_P2", "Dynamic_Ordered", np.hstack([p2_tr, tr_b["dyn_ord_signed"]]), np.hstack([p2_va, va_b["dyn_ord_signed"]]), np.hstack([p2_te, te_b["dyn_ord_signed"]])),
        ("Dynamic_Ordered_plus_P2P7", "Dynamic_Ordered", np.hstack([p2p7_tr, tr_b["dyn_ord_signed"]]), np.hstack([p2p7_va, va_b["dyn_ord_signed"]]), np.hstack([p2p7_te, te_b["dyn_ord_signed"]])),
    )
    for rep_name, fam, Xtr, Xva, Xte in a3_reps:
        a4_rows.extend(_run_probe_suite(Xtr, Xva, Xte, rep_name=rep_name, family=fam))

    # Dynamic_Ordered_Permuted (3 fixed seeds) -> record each seed + compute exact prediction-averaged ensemble & metric average
    perm_pred_store: Dict[Tuple[str, str, str], List[np.ndarray]] = {}
    for ps in PERM_SEEDS:
        for suf, add_base in (("", None), ("_plus_P2", (p2_tr, p2_va, p2_te)), ("_plus_P2P7", (p2p7_tr, p2p7_va, p2p7_te))):
            rep_s = f"Dynamic_Ordered_Permuted{suf}_seed{ps}"
            Xtr = tr_b["dyn_perm"][ps] if add_base is None else np.hstack([add_base[0], tr_b["dyn_perm"][ps]])
            Xva = va_b["dyn_perm"][ps] if add_base is None else np.hstack([add_base[1], va_b["dyn_perm"][ps]])
            Xte = te_b["dyn_perm"][ps] if add_base is None else np.hstack([add_base[2], te_b["dyn_perm"][ps]])
            prep = prepare_source_train_transform(Xtr, m_tr, X_va=Xva, X_te=Xte, add_missing_masks=True, pca_dim=None)
            if not prep.get("ok", False):
                continue
            cfg_sh_lgbm, _ = vc.select_shared_ds_config(prep, D_tr, S_tr, m_tr, D_va, S_va, m_va, dom_va, kind="LightGBM")
            for reg_name, kind, cfg in (
                ("Fixed_LGBM", "LightGBM", vc.FIXED_LGBM_CFG),
                ("Fixed_Ridge", "Ridge", vc.FIXED_RIDGE_ALPHA),
                ("SharedSelect_LGBM", "LightGBM", cfg_sh_lgbm),
            ):
                fit_D = vc.fit_fixed_and_predict(prep, D_tr, m_tr, D_va, m_va, dom_va, kind=kind, cfg=cfg)
                fit_S = vc.fit_fixed_and_predict(prep, S_tr, m_tr, S_va, m_va, dom_va, kind=kind, cfg=cfg)
                fit_R = vc.fit_fixed_and_predict(prep, R_tr, m_tr, R_va, m_va, dom_va, kind=kind, cfg=cfg)
                fit_YA = vc.fit_fixed_and_predict(prep, YA_tr, m_YA_tr, YA_va, m_YA_va, dom_va, kind=kind, cfg=cfg)
                pD, pS, pR, pYA = fit_D["pred_te"], fit_S["pred_te"], fit_R["pred_te"], fit_YA["pred_te"]
                for tgt_eval, y_true, msk, y_pred in (("D", D_te, m_te, pD), ("S", S_te, m_te, pS), ("R", R_te, m_te, pR), ("Y_A_commonDS", YA_te, m_YA_te, pYA)):
                    perm_pred_store.setdefault((f"Dynamic_Ordered_Permuted{suf}", reg_name, tgt_eval), []).append(y_pred)
                    a4_rows.append({
                        "domain": domain, "family": "Dynamic_Ordered_Permuted_Seed", "representation": rep_s,
                        "regime": reg_name, "regressor_kind": kind, "shared_cfg": str(cfg),
                        "n_raw_cols": int(prep["n_raw_cols"]), "n_mask_cols": int(prep["n_mask_cols"]), "n_eff_cols": int(prep["n_eff_cols"]),
                        "target_eval": tgt_eval, **vc.full_metric_row(y_true, y_pred, msk),
                    })

    # Mean metrics over the 3 permutation seeds + prediction-mean across seeds
    for (rep_base, reg_name, tgt_eval), pred_list in perm_pred_store.items():
        y_true, msk = {
            "D": (D_te, m_te), "S": (S_te, m_te), "R": (R_te, m_te), "Y_A_commonDS": (YA_te, m_YA_te)
        }[tgt_eval]
        seed_rows = [
            r for r in a4_rows
            if r["domain"] == domain and r["regime"] == reg_name and r["target_eval"] == tgt_eval
            and r["representation"].startswith(rep_base + "_seed")
        ]
        ens_pred = np.mean(np.stack(pred_list, axis=0), axis=0)
        met = vc.full_metric_row(y_true, ens_pred, msk)
        a4_rows.append({
            "domain": domain, "family": "Dynamic_Ordered_Permuted", "representation": rep_base,
            "regime": reg_name, "regressor_kind": seed_rows[0]["regressor_kind"], "shared_cfg": "mean3_seeds",
            "n_raw_cols": seed_rows[0]["n_raw_cols"], "n_mask_cols": seed_rows[0]["n_mask_cols"], "n_eff_cols": seed_rows[0]["n_eff_cols"],
            "target_eval": tgt_eval, **met,
        })

    # OOF Residual from P2_AbsVIQ (Fixed_LGBM): Static_FixedGrid_Filt vs Dynamic_Unordered vs Dynamic_Ordered vs Permuted
    dom_tr = fold["dom_tr"]
    src_domains = sorted(set(dom_tr[m_tr]))
    prep_p2 = prepare_source_train_transform(p2_tr, m_tr, p2_va, p2_te, add_missing_masks=True, pca_dim=None)
    full_p2_D = vc.fit_fixed_and_predict(prep_p2, D_tr, m_tr, D_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
    full_p2_S = vc.fit_fixed_and_predict(prep_p2, S_tr, m_tr, S_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
    full_p2_YA = vc.fit_fixed_and_predict(prep_p2, YA_tr, m_YA_tr, YA_va, m_YA_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)

    oof_p2_D = np.full(len(D_tr), np.nan, dtype=np.float64)
    oof_p2_S = np.full(len(S_tr), np.nan, dtype=np.float64)
    oof_p2_YA = np.full(len(YA_tr), np.nan, dtype=np.float64)
    for sd_in in src_domains:
        in_hold = dom_tr == sd_in
        in_k = (~in_hold) & m_tr
        pr_in = prepare_source_train_transform(p2_tr, in_k, p2_va, p2_tr[in_hold], add_missing_masks=True, pca_dim=None)
        if pr_in["ok"]:
            fD = vc.fit_fixed_and_predict(pr_in, D_tr, in_k, D_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
            fS = vc.fit_fixed_and_predict(pr_in, S_tr, in_k, S_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
            if fD["ok"]:
                oof_p2_D[in_hold] = fD["pred_te"]
            if fS["ok"]:
                oof_p2_S[in_hold] = fS["pred_te"]
        in_kA = (~in_hold) & m_YA_tr
        pr_inA = prepare_source_train_transform(p2_tr, in_kA, p2_va, p2_tr[in_hold], add_missing_masks=True, pca_dim=None)
        if pr_inA["ok"]:
            fYA = vc.fit_fixed_and_predict(pr_inA, YA_tr, in_kA, YA_va, m_YA_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
            if fYA["ok"]:
                oof_p2_YA[in_hold] = fYA["pred_te"]

    m_tr_res = m_tr & np.isfinite(oof_p2_D) & np.isfinite(oof_p2_S)
    m_tr_resA = m_YA_tr & np.isfinite(oof_p2_YA)
    res_D = D_tr - oof_p2_D
    res_S = S_tr - oof_p2_S
    res_YA = YA_tr - oof_p2_YA
    std_D = max(float(np.std(D_tr[m_tr], ddof=0)), 1e-8)
    std_S = max(float(np.std(S_tr[m_tr], ddof=0)), 1e-8)

    oof_reps = [
        ("Static_FixedGrid_Filt", tr_b["static_filt_signed"], va_b["static_filt_signed"], te_b["static_filt_signed"]),
        ("Dynamic_Unordered", tr_b["dyn_unord_signed"], va_b["dyn_unord_signed"], te_b["dyn_unord_signed"]),
        ("Dynamic_Ordered", tr_b["dyn_ord_signed"], va_b["dyn_ord_signed"], te_b["dyn_ord_signed"]),
    ] + [
        (f"Dynamic_Ordered_Permuted_seed{ps}", tr_b["dyn_perm"][ps], va_b["dyn_perm"][ps], te_b["dyn_perm"][ps])
        for ps in PERM_SEEDS
    ]
    oof_perm_preds: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for rep_n, Xtr_d, Xva_d, Xte_d in oof_reps:
        pr_d = prepare_source_train_transform(Xtr_d, m_tr_res, Xva_d, Xte_d, add_missing_masks=True, pca_dim=None)
        if not pr_d["ok"]:
            continue
        f_rD = vc.fit_fixed_and_predict(pr_d, res_D, m_tr_res, D_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
        f_rS = vc.fit_fixed_and_predict(pr_d, res_S, m_tr_res, S_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
        pr_dA = prepare_source_train_transform(Xtr_d, m_tr_resA, Xva_d, Xte_d, add_missing_masks=True, pca_dim=None)
        f_rA = vc.fit_fixed_and_predict(pr_dA, res_YA, m_tr_resA, YA_va, m_YA_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)

        # Nested inner-LODO selection on source_train ONLY (zero target leakage)
        in_rD = np.full(len(D_tr), np.nan, dtype=np.float64)
        in_rS = np.full(len(S_tr), np.nan, dtype=np.float64)
        in_rA = np.full(len(YA_tr), np.nan, dtype=np.float64)
        for sd_in in src_domains:
            in_hold = dom_tr == sd_in
            in_k = (~in_hold) & m_tr_res
            pr_i = prepare_source_train_transform(Xtr_d, in_k, Xva_d, Xtr_d[in_hold], add_missing_masks=True, pca_dim=None)
            if pr_i["ok"]:
                fiD = vc.fit_fixed_and_predict(pr_i, res_D, in_k, D_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                fiS = vc.fit_fixed_and_predict(pr_i, res_S, in_k, S_va, m_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                if fiD["ok"]:
                    in_rD[in_hold] = fiD["pred_te"]
                if fiS["ok"]:
                    in_rS[in_hold] = fiS["pred_te"]
            in_kA = (~in_hold) & m_tr_resA
            pr_iA = prepare_source_train_transform(Xtr_d, in_kA, Xva_d, Xtr_d[in_hold], add_missing_masks=True, pca_dim=None)
            if pr_iA["ok"]:
                fiA = vc.fit_fixed_and_predict(pr_iA, res_YA, in_kA, YA_va, m_YA_va, dom_va, kind="LightGBM", cfg=vc.FIXED_LGBM_CFG)
                if fiA["ok"]:
                    in_rA[in_hold] = fiA["pred_te"]

        lodo_g, lodo_obj = 0.0, float("inf")
        m_lo = m_tr_res & np.isfinite(in_rD) & np.isfinite(in_rS)
        for gc in (0.0, 0.25, 0.5, 1.0):
            vD, _ = equal_domain_val_score(D_tr, oof_p2_D + gc * in_rD, m_lo, dom_tr)
            vS, _ = equal_domain_val_score(S_tr, oof_p2_S + gc * in_rS, m_lo, dom_tr)
            ob = 0.5 * (vD / std_D) + 0.5 * (vS / std_S)
            if ob < lodo_obj - 1e-12:
                lodo_obj, lodo_g = ob, gc

        lodo_gA, lodo_objA = 0.0, float("inf")
        m_loA = m_tr_resA & np.isfinite(in_rA)
        if m_loA.any():
            for gc in (0.0, 0.25, 0.5, 1.0):
                vA, _ = equal_domain_val_score(YA_tr, oof_p2_YA + gc * in_rA, m_loA, dom_tr)
                if vA < lodo_objA - 1e-12:
                    lodo_objA, lodo_gA = vA, gc

        for g_tag, g_ds, g_A in (("gamma_0.0", 0.0, 0.0), ("gamma_0.25", 0.25, 0.25), ("gamma_0.5", 0.5, 0.5), ("inner_lodo_selected", lodo_g, lodo_gA)):
            p_D = full_p2_D["pred_te"] + g_ds * f_rD["pred_te"]
            p_S = full_p2_S["pred_te"] + g_ds * f_rS["pred_te"]
            p_A = full_p2_YA["pred_te"] + g_A * f_rA["pred_te"]
            reg_lbl = f"OOF_Residual_Fixed_LGBM_{g_tag}"
            for tgt_eval, y_true, msk, y_pred, g_used in (
                ("D", D_te, m_te, p_D, g_ds),
                ("S", S_te, m_te, p_S, g_ds),
                ("Y_A_commonDS", YA_te, m_YA_te, p_A, g_A),
            ):
                if "_seed" in rep_n:
                    oof_perm_preds.setdefault((reg_lbl, tgt_eval), []).append(y_pred)
                a4_rows.append({
                    "domain": domain, "family": "OOF_Residual_from_P2",
                    "representation": rep_n, "regime": reg_lbl,
                    "regressor_kind": "LightGBM", "shared_cfg": f"gamma={g_used}",
                    "n_raw_cols": int(pr_d["n_raw_cols"]), "n_mask_cols": int(pr_d["n_mask_cols"]),
                    "n_eff_cols": int(pr_d["n_eff_cols"]), "target_eval": tgt_eval,
                    **vc.full_metric_row(y_true, y_pred, msk),
                })

    for (reg_lbl, tgt_eval), plist in oof_perm_preds.items():
        y_true, msk = {"D": (D_te, m_te), "S": (S_te, m_te), "Y_A_commonDS": (YA_te, m_YA_te)}[tgt_eval]
        ens_p = np.mean(np.stack(plist, axis=0), axis=0)
        a4_rows.append({
            "domain": domain, "family": "OOF_Residual_from_P2",
            "representation": "Dynamic_Ordered_Permuted", "regime": reg_lbl,
            "regressor_kind": "LightGBM", "shared_cfg": "mean3_seeds",
            "n_raw_cols": 112, "n_mask_cols": 0, "n_eff_cols": 112,
            "target_eval": tgt_eval, **vc.full_metric_row(y_true, ens_p, msk),
        })

    # A5 Strictly matched Signed vs Abs control
    a5_rows: List[Dict[str, Any]] = []
    a5_pairs = (
        ("Static_FixedGrid", tr_b["static_filt_signed"], va_b["static_filt_signed"], te_b["static_filt_signed"],
         tr_b["static_filt_abs"], va_b["static_filt_abs"], te_b["static_filt_abs"], None),
        ("Static_FixedGrid_plus_P2", np.hstack([p2_tr, tr_b["static_filt_signed"]]), np.hstack([p2_va, va_b["static_filt_signed"]]), np.hstack([p2_te, te_b["static_filt_signed"]]),
         np.hstack([p2_tr, tr_b["static_filt_abs"]]), np.hstack([p2_va, va_b["static_filt_abs"]]), np.hstack([p2_te, te_b["static_filt_abs"]]), None),
        ("Dynamic_Ordered", tr_b["dyn_ord_signed"], va_b["dyn_ord_signed"], te_b["dyn_ord_signed"],
         tr_b["dyn_ord_abs"], va_b["dyn_ord_abs"], te_b["dyn_ord_abs"], None),
        ("Dynamic_Ordered_plus_P2", np.hstack([p2_tr, tr_b["dyn_ord_signed"]]), np.hstack([p2_va, va_b["dyn_ord_signed"]]), np.hstack([p2_te, te_b["dyn_ord_signed"]]),
         np.hstack([p2_tr, tr_b["dyn_ord_abs"]]), np.hstack([p2_va, va_b["dyn_ord_abs"]]), np.hstack([p2_te, te_b["dyn_ord_abs"]]), None),
        ("FixedGrid_10v100_Delta", tr_b["d10v100_signed"], va_b["d10v100_signed"], te_b["d10v100_signed"],
         tr_b["d10v100_abs"], va_b["d10v100_abs"], te_b["d10v100_abs"], None),
        ("FixedGrid_10v100_Delta_plus_P2", np.hstack([p2_tr, tr_b["d10v100_signed"]]), np.hstack([p2_va, va_b["d10v100_signed"]]), np.hstack([p2_te, te_b["d10v100_signed"]]),
         np.hstack([p2_tr, tr_b["d10v100_abs"]]), np.hstack([p2_va, va_b["d10v100_abs"]]), np.hstack([p2_te, te_b["d10v100_abs"]]), None),
    )
    for pair_name, Xs_tr, Xs_va, Xs_te, Xa_tr, Xa_va, Xa_te, _ in a5_pairs:
        assert Xs_tr.shape[1] == Xa_tr.shape[1], f"Shape mismatch in A5 {pair_name}"
        for polarity, Xtr, Xva, Xte in (("Signed", Xs_tr, Xs_va, Xs_te), ("Abs", Xa_tr, Xa_va, Xa_te)):
            a5_rows.extend(_run_probe_suite(Xtr, Xva, Xte, rep_name=pair_name, family=polarity, extra_meta={"polarity": polarity}))

    return {"domain": domain, "a4_rows": a4_rows, "a5_rows": a5_rows}


def main() -> None:
    vc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    vc.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    qa = dfld.run_a3_synthetic_tests()
    dc.write_strict_json(vc.CACHE_DIR / "a3_synthetic_qa.json", qa)
    print("A3 synthetic QA passed:", qa)

    cache_path = vc.CACHE_DIR / "a3_features_cache.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            domain_cache = pickle.load(f)
        print("Loaded cached A3 features.")
    else:
        domain_cache: Dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_process_one_domain_a3, d): d for d in dc.DOMAINS}
            for fut in as_completed(futs):
                res = fut.result()
                domain_cache[res["domain"]] = res
                print(f"Extracted A3 fields for {res['domain']}")
        with open(cache_path, "wb") as f:
            pickle.dump(domain_cache, f)

    qv_rows: List[Dict[str, Any]] = []
    cov_rows: List[Dict[str, Any]] = []
    for d in dc.DOMAINS:
        qv_rows.extend(domain_cache[d]["qv_rows"])
        cov_rows.extend(domain_cache[d]["cov_rows"])

    pd.DataFrame(qv_rows).to_csv(vc.OUT_DIR / "QV_INVERSION_STABILITY.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(vc.OUT_DIR / "DIFFERENTIAL_FIELD_COVERAGE.csv", index=False)
    print("Wrote QV_INVERSION_STABILITY.csv & DIFFERENTIAL_FIELD_COVERAGE.csv")

    a4_all: List[Dict[str, Any]] = []
    a5_all: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_eval_fold_a4_a5, (d, domain_cache[d])): d for d in vc.PRIM6}
        for fut in as_completed(futs):
            res = fut.result()
            a4_all.extend(res["a4_rows"])
            a5_all.extend(res["a5_rows"])
            print(f"Completed A4+A5 for {res['domain']}")

    pd.DataFrame(a4_all).to_csv(vc.OUT_DIR / "STATIC_DYNAMIC_COMPARISON.csv", index=False)
    pd.DataFrame(a5_all).to_csv(vc.OUT_DIR / "SIGNED_MATCHED_CONTROL.csv", index=False)
    print("Completed A3, A4, A5 cleanly.")


if __name__ == "__main__":
    main()
