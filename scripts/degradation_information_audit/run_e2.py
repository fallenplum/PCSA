"""Step 4 (E2): Cross-domain predictive power of raw early VIQ physical observations."""
from __future__ import annotations

import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.psc_mamba2_v4.observations import calibrate_source_scales
from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit.features_e2 import FeatureMeta, extract_e2_features
from scripts.degradation_information_audit import probe_engine as pe


def _extract_fold_worker(domain: str) -> str:
    """Extract and cache train/val/test E2 features and targets for one outer LODO fold."""
    dc.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = dc.CACHE_DIR / f"e2_fold_{domain}.pkl"
    tr = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
    va = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
    te = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)

    scales = calibrate_source_scales(tr["physical"], tr["point_mask"])
    s_r = float(scales["s_r"])

    df_tr, metas = extract_e2_features(tr["physical"], tr["point_mask"], s_r)
    df_va, _ = extract_e2_features(va["physical"], va["point_mask"], s_r)
    df_te, _ = extract_e2_features(te["physical"], te["point_mask"], s_r)

    payload = {
        "domain": domain,
        "s_r": s_r,
        "metas": metas,
        "X_tr": df_tr,
        "X_va": df_va,
        "X_te": df_te,
        "t_tr": dc.extract_targets(tr),
        "t_va": dc.extract_targets(va),
        "t_te": dc.extract_targets(te),
        "dom_tr": np.asarray(tr["domains"]).astype(str),
        "dom_va": np.asarray(va["domains"]).astype(str),
        "ids_te": np.asarray(te["ids"]).astype(str),
    }
    with cache_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return domain


def build_feature_specs(metas: Sequence[FeatureMeta]) -> Dict[str, Tuple[str, List[str]]]:
    """Build all pre-registered E2 feature subsets P0..P11, directions, and contrasts."""
    specs: Dict[str, Tuple[str, List[str]]] = {}

    def _sel(
        families: Optional[Sequence[str]] = None,
        directions: Optional[Sequence[str]] = None,
        pairs: Optional[Sequence[str]] = None,
        matchings: Optional[Sequence[str]] = None,
        stat_kinds: Optional[Sequence[str]] = None,
        unit_kinds: Optional[Sequence[str]] = None,
    ) -> List[str]:
        cols = []
        for m in metas:
            if families is not None and m.family not in families:
                continue
            if directions is not None and m.direction not in directions:
                continue
            if pairs is not None and m.pair not in pairs:
                continue
            if matchings is not None and m.matching not in matchings:
                continue
            if stat_kinds is not None and m.stat_kind not in stat_kinds:
                continue
            if unit_kinds is not None and m.unit_kind not in unit_kinds:
                continue
            cols.append(m.name)
        return cols

    prim_pairs = ("all", "10v100", "10_50_100")
    win_pairs = ("all", "win", "10_50_100")

    # Main matrix P0..P11 (primary 10v100, unmatched where applicable, both directions)
    specs["P0_ConstMean"] = ("main_matrix", [])
    specs["P1_F0"] = ("main_matrix", _sel(families=("F0",), pairs=("all", "10v100"), matchings=("none", "unmatched")))
    specs["P2_F1"] = ("main_matrix", _sel(families=("F1",), pairs=prim_pairs))
    specs["P3_F2"] = ("main_matrix", _sel(families=("F2",), pairs=prim_pairs))
    specs["P4_F3"] = ("main_matrix", _sel(families=("F3",), pairs=("10v100",), matchings=("unmatched",)))
    specs["P5_F4"] = ("main_matrix", _sel(families=("F4",), pairs=("10v100",), matchings=("unmatched",)))
    specs["P6_F5"] = ("main_matrix", _sel(families=("F5",), pairs=prim_pairs, matchings=("none", "unmatched")))
    specs["P7_F6"] = ("main_matrix", _sel(families=("F6",), pairs=("all",)))
    specs["P8_PhysDiff"] = ("main_matrix", _sel(families=("F2", "F3", "F4", "F5"), pairs=prim_pairs, matchings=("none", "unmatched")))
    specs["P9_PhysDiff_Proto"] = ("main_matrix", _sel(families=("F2", "F3", "F4", "F5", "F6"), pairs=prim_pairs, matchings=("none", "unmatched")))
    specs["P10_AbsVIQ_PhysDiff"] = ("main_matrix", _sel(families=("F1", "F2", "F3", "F4", "F5"), pairs=prim_pairs, matchings=("none", "unmatched")))
    specs["P11_All"] = ("main_matrix", _sel(families=("F0", "F1", "F2", "F3", "F4", "F5", "F6"), pairs=prim_pairs, matchings=("none", "unmatched", "matched")))

    # Direction splits (chg_only, dis_only) for F1..F6 & P8
    for p_tag, fams in (("P2_F1", ("F1",)), ("P3_F2", ("F2",)), ("P4_F3", ("F3",)),
                        ("P5_F4", ("F4",)), ("P6_F5", ("F5",)), ("P7_F6", ("F6",)),
                        ("P8_PhysDiff", ("F2", "F3", "F4", "F5"))):
        for dir_tag, dlist in (("chg_only", ("chg",)), ("dis_only", ("dis",))):
            specs[f"{p_tag}__{dir_tag}"] = (
                "direction_split",
                _sel(families=fams, directions=dlist, pairs=prim_pairs, matchings=("none", "unmatched")),
            )

    # Robust window (6-15 vs 91-100) sensitivity
    specs["P4_F3__win"] = ("window_sensitivity", _sel(families=("F3",), pairs=("win",), matchings=("unmatched",)))
    specs["P5_F4__win"] = ("window_sensitivity", _sel(families=("F4",), pairs=("win",), matchings=("unmatched",)))
    specs["P8_PhysDiff__win"] = ("window_sensitivity", _sel(families=("F2", "F3", "F4", "F5"), pairs=win_pairs, matchings=("none", "unmatched")))

    # Signed vs Absolute-only contrast (F3, F4, P8)
    for tag, fams, ps in (("P4_F3", ("F3",), ("10v100",)), ("P5_F4", ("F4",), ("10v100",)), ("P8_PhysDiff", ("F2", "F3", "F4", "F5"), prim_pairs)):
        specs[f"{tag}__signed_full"] = ("signed_vs_abs", _sel(families=fams, pairs=ps, matchings=("none", "unmatched"), stat_kinds=("general", "signed", "abs_only", "local")))
        specs[f"{tag}__abs_only"] = ("signed_vs_abs", _sel(families=fams, pairs=ps, matchings=("none", "unmatched"), stat_kinds=("abs_only",)))

    # Matched vs Unmatched contrast (F3, F4, P8; and robust window)
    for tag, fams, ps in (("P4_F3", ("F3",), ("10v100",)), ("P5_F4", ("F4",), ("10v100",)),
                          ("P8_PhysDiff", ("F2", "F3", "F4", "F5"), prim_pairs),
                          ("P4_F3_win", ("F3",), ("win",)), ("P5_F4_win", ("F4",), ("win",))):
        specs[f"{tag}__unmatched"] = ("matched_vs_unmatched", _sel(families=fams, pairs=ps, matchings=("none", "unmatched")))
        specs[f"{tag}__matched"] = ("matched_vs_unmatched", _sel(families=fams, pairs=ps, matchings=("none", "matched")))

    # Abs DeltaQ(V) [Ah] vs Self-ref Deltaq(V) [dimless] contrast
    specs["P4_F3__abs_dQV_only"] = ("abs_vs_rel_qdiff", _sel(families=("F3",), pairs=("10v100",), matchings=("unmatched",), unit_kinds=("abs_qdiff",)))
    specs["P4_F3__selfref_dqV_only"] = ("abs_vs_rel_qdiff", _sel(families=("F3",), pairs=("10v100",), matchings=("unmatched",), unit_kinds=("rel_qdiff",)))

    # Global-only vs Global+Local (P8 without F5 vs P8 with F5)
    specs["P8_global_only"] = ("global_vs_local", _sel(families=("F2", "F3", "F4"), pairs=prim_pairs, matchings=("none", "unmatched")))
    specs["P8_global_plus_local"] = ("global_vs_local", specs["P8_PhysDiff"][1])
    return specs


def _evaluate_fold_task(args: Tuple[str, Dict[str, Tuple[str, List[str]]]]) -> Dict[str, Any]:
    """Run all E2 specs & regressors for one outer LODO fold."""
    domain, specs = args
    with (dc.CACHE_DIR / f"e2_fold_{domain}.pkl").open("rb") as f:
        data = pickle.load(f)

    df_tr, df_va, df_te = data["X_tr"], data["X_va"], data["X_te"]
    t_tr, t_va, t_te = data["t_tr"], data["t_va"], data["t_te"]
    dom_va, ids_te = data["dom_va"], data["ids_te"]

    main_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []

    for tgt in dc.TARGETS:
        y_tr = t_tr[tgt]
        m_tr = t_tr[f"valid_{tgt}"]
        y_va = t_va[tgt]
        m_va = t_va[f"valid_{tgt}"]
        y_te = t_te[tgt]
        m_te = t_te[f"valid_{tgt}"]
        m_b1b2 = t_te["valid_B1_B2_common"]

        if int(m_te.sum()) == 0:
            for spec_name, (contrast_group, cols) in specs.items():
                regs = ("ConstMean",) if spec_name == "P0_ConstMean" else ("Ridge", "LightGBM")
                for reg_name in regs:
                    main_rows.append({
                        "domain": domain, "target": tgt, "spec": spec_name, "contrast_group": contrast_group,
                        "regressor": reg_name, "n_raw_cols": len(cols), "n_mask_cols": 0, "n_eff_cols": 0,
                        "status": "NO_VALID_TARGET_SUPPORT", "best_params": None, "val_mae": None, "val_r2_within": None,
                        "b1b2_common_n": 0, "b1b2_common_mae": None, "b1b2_common_r2_within": None,
                        **dc.compute_target_metrics(y_te, np.full_like(y_te, np.nan), m_te, include_mape=(tgt == "Y_A")),
                    })
            continue

        for spec_name, (contrast_group, cols) in specs.items():
            if spec_name == "P0_ConstMean":
                prep = {"ok": True, "X_tr": np.zeros((len(y_tr), 0)), "X_va": np.zeros((len(y_va), 0)), "X_te": np.zeros((len(y_te), 0)), "n_raw_cols": 0, "n_mask_cols": 0, "n_eff_cols": 0}
                regs = ("ConstMean",)
            else:
                if len(cols) == 0:
                    continue
                prep = pe.prepare_source_train_transform(
                    df_tr[cols].to_numpy(dtype=np.float64),
                    m_tr,
                    df_va[cols].to_numpy(dtype=np.float64),
                    df_te[cols].to_numpy(dtype=np.float64),
                    add_missing_masks=True,
                )
                regs = ("Ridge", "LightGBM")

            for reg_name in regs:
                fit_res = pe.fit_select_and_predict(prep, y_tr, m_tr, y_va, m_va, dom_va, regressor=reg_name)
                if not fit_res["ok"]:
                    main_rows.append({
                        "domain": domain, "target": tgt, "spec": spec_name, "contrast_group": contrast_group,
                        "regressor": reg_name, "n_raw_cols": prep.get("n_raw_cols", 0), "n_eff_cols": 0,
                        "status": fit_res["reason"], "best_params": None, "val_mae": None, "val_r2_within": None,
                        **dc.compute_target_metrics(y_te, np.full_like(y_te, np.nan), m_te, include_mape=(tgt == "Y_A")),
                    })
                    continue

                p_te = fit_res["pred_te"]
                met = dc.compute_target_metrics(y_te, p_te, m_te, include_mape=(tgt == "Y_A"))
                met_c = dc.compute_target_metrics(y_te, p_te, m_b1b2) if tgt in ("Y_B1", "Y_B2") else {"n_valid": 0, "mae": None, "r2_within": None}

                main_rows.append({
                    "domain": domain,
                    "target": tgt,
                    "spec": spec_name,
                    "contrast_group": contrast_group,
                    "regressor": reg_name,
                    "n_raw_cols": prep["n_raw_cols"],
                    "n_mask_cols": prep.get("n_mask_cols", 0),
                    "n_eff_cols": prep["n_eff_cols"],
                    "status": "OK",
                    "best_params": fit_res["best_params"],
                    "val_mae": fit_res["val_mae"],
                    "val_r2_within": fit_res["val_r2_within"],
                    "b1b2_common_n": met_c["n_valid"],
                    "b1b2_common_mae": met_c["mae"],
                    "b1b2_common_r2_within": met_c["r2_within"],
                    **met,
                })

                if contrast_group == "main_matrix" and spec_name in ("P0_ConstMean", "P1_F0", "P2_F1", "P3_F2", "P4_F3", "P5_F4", "P7_F6", "P8_PhysDiff", "P11_All"):
                    for i, cid in enumerate(ids_te):
                        if m_te[i]:
                            pred_rows.append({
                                "domain": domain,
                                "target": tgt,
                                "spec": spec_name,
                                "regressor": reg_name,
                                "cell_id": cid,
                                "y_true": float(y_te[i]),
                                "y_pred": float(p_te[i]),
                                "abs_err": float(abs(p_te[i] - y_te[i])),
                                "b1b2_common": bool(m_b1b2[i]),
                            })

            # Native-NaN LightGBM sensitivity on P8 and P11
            if spec_name in ("P8_PhysDiff", "P11_All"):
                Xtr_nat = df_tr[cols].to_numpy(dtype=np.float64)
                Xva_nat = df_va[cols].to_numpy(dtype=np.float64)
                Xte_nat = df_te[cols].to_numpy(dtype=np.float64)
                best_sc, best_r2w, best_m, best_p = float("inf"), None, None, None
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for cfg in pe.LGBM_GRID:
                        reg = lgb.LGBMRegressor(**cfg)
                        reg.fit(Xtr_nat[m_tr], y_tr[m_tr])
                        p_va = reg.predict(Xva_nat)
                        vm, vr2 = pe.equal_domain_val_score(y_va, p_va, m_va, dom_va)
                        if vm < best_sc - 1e-12:
                            best_sc, best_r2w, best_m = vm, vr2, reg
                            best_p = f"md={cfg['max_depth']},nl={cfg['num_leaves']},lr={cfg['learning_rate']},ne={cfg['n_estimators']}"
                if best_m is not None:
                    p_nat = best_m.predict(Xte_nat)
                    met_n = dc.compute_target_metrics(y_te, p_nat, m_te, include_mape=(tgt == "Y_A"))
                    main_rows.append({
                        "domain": domain, "target": tgt, "spec": f"{spec_name}__nativeNaN", "contrast_group": "lgbm_native_nan_sensitivity",
                        "regressor": "LightGBM_NativeNaN", "n_raw_cols": len(cols), "n_mask_cols": 0, "n_eff_cols": len(cols),
                        "status": "OK", "best_params": best_p, "val_mae": best_sc, "val_r2_within": best_r2w,
                        "b1b2_common_n": None, "b1b2_common_mae": None, "b1b2_common_r2_within": None, **met_n,
                    })

    return {"main": main_rows, "preds": pred_rows}


def build_coverage_and_associations() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute E2_FEATURE_COVERAGE.csv and E2_FEATURE_ASSOCIATIONS.csv over all 576 unique batteries."""
    cov_rows: List[Dict[str, Any]] = []
    all_feat_dfs = []
    all_tinfo = []
    all_domains = []

    cov_cols = [
        ("f0_qref_valid", "Q_ref validity"),
        ("f0_dual_rec_cov", "Dual-phase record coverage"),
        ("f0_chg_10v100_dQV_unmatched_match_valid", "Chg 10v100 DeltaQ(V) unmatched valid"),
        ("f0_chg_10v100_dQV_matched_match_valid", "Chg 10v100 DeltaQ(V) matched valid"),
        ("f0_dis_10v100_dQV_unmatched_match_valid", "Dis 10v100 DeltaQ(V) unmatched valid"),
        ("f0_dis_10v100_dQV_matched_match_valid", "Dis 10v100 DeltaQ(V) matched valid"),
        ("f0_chg_10v100_dVq_unmatched_match_valid", "Chg 10v100 DeltaV(q) unmatched valid"),
        ("f0_chg_10v100_dVq_matched_match_valid", "Chg 10v100 DeltaV(q) matched valid"),
        ("f0_dis_10v100_dVq_unmatched_match_valid", "Dis 10v100 DeltaV(q) unmatched valid"),
        ("f0_dis_10v100_dVq_matched_match_valid", "Dis 10v100 DeltaV(q) matched valid"),
        ("f0_dis_win_dQV_unmatched_match_valid", "Dis win(6-15 vs 91-100) DeltaQ(V) unmatched valid"),
        ("f0_dis_win_dQV_matched_match_valid", "Dis win(6-15 vs 91-100) DeltaQ(V) matched valid"),
        ("f0_dis_win_dVq_unmatched_match_valid", "Dis win(6-15 vs 91-100) DeltaV(q) unmatched valid"),
        ("f0_dis_win_dVq_matched_match_valid", "Dis win(6-15 vs 91-100) DeltaV(q) matched valid"),
    ]

    for domain in dc.DOMAINS:
        with (dc.CACHE_DIR / f"e2_fold_{domain}.pkl").open("rb") as f:
            data = pickle.load(f)
        df_te = data["X_te"]
        t_te = data["t_te"]
        n_te = len(df_te)
        for col, desc in cov_cols:
            if col not in df_te.columns:
                continue
            vals = df_te[col].to_numpy(dtype=np.float64)
            cov_rows.append({
                "domain": domain,
                "s_r_source_train": data["s_r"],
                "n_cells": n_te,
                "metric": col,
                "description": desc,
                "mean_value_or_rate": float(np.nanmean(vals)),
                "n_valid_one": int(np.sum(vals >= 0.999)),
            })
        # Also record common overlap ratio and valid pt ratio
        for prefix in ("f0_dis_10v100_dQV_unmatched", "f0_dis_10v100_dQV_matched",
                       "f0_dis_10v100_dVq_unmatched", "f0_dis_10v100_dVq_matched",
                       "f0_chg_10v100_dQV_unmatched", "f0_chg_10v100_dVq_unmatched"):
            for sfx in ("valid_pt_ratio", "common_win_ratio"):
                c = f"{prefix}_{sfx}"
                if c in df_te.columns:
                    v = df_te[c].to_numpy(dtype=np.float64)
                    cov_rows.append({
                        "domain": domain,
                        "s_r_source_train": data["s_r"],
                        "n_cells": n_te,
                        "metric": c,
                        "description": c,
                        "mean_value_or_rate": float(np.nanmean(v)),
                        "n_valid_one": int(np.sum(v > 0.0)),
                    })

        all_feat_dfs.append(df_te)
        all_tinfo.append(t_te)
        all_domains.extend([domain] * n_te)

    # Feature associations over 576 unique batteries (per-domain, overall, within-domain demeaned)
    df_all = pd.concat(all_feat_dfs, ignore_index=True)
    dom_vec = np.asarray(all_domains)
    assoc_features = [
        "f0_chg_point_cov", "f0_dual_rec_cov",
        "f1_log_Q_ref", "f1_chg_V_mean", "f1_dis_V_mean", "f1_chg_I_mean", "f1_dis_I_mean", "f1_dis_Q_span_mean",
        "f2_dis_q_early_mean", "f2_dis_dq_10_100", "f2_chg_dq_10_100", "f2_dis_q_slope_100",
        "f3_dis_10v100_dQV_unmatched_logvar", "f3_dis_10v100_dQV_unmatched_mean", "f3_dis_10v100_dQV_unmatched_iqr",
        "f3_dis_10v100_dqV_unmatched_logvar", "f3_dis_10v100_dqV_unmatched_mean",
        "f3_dis_win_dqV_unmatched_logvar", "f3_dis_win_dqV_matched_logvar",
        "f4_dis_10v100_dVq_unmatched_mean", "f4_dis_10v100_dVq_unmatched_logvar", "f4_chg_10v100_dVq_unmatched_mean",
        "f5_dis_10v100_dQV_unmatched_low_mean", "f5_dis_10v100_dQV_unmatched_high_mean",
        "f6_dis_r_mean", "f6_chg_r_mean",
    ]
    assoc_rows: List[Dict[str, Any]] = []

    for tgt in dc.TARGETS:
        y_all = np.concatenate([t[tgt] for t in all_tinfo], axis=0)
        m_y = np.concatenate([t[f"valid_{tgt}"] for t in all_tinfo], axis=0)
        for feat in assoc_features:
            if feat not in df_all.columns:
                continue
            x_all = df_all[feat].to_numpy(dtype=np.float64)
            # Per domain
            dom_signs = []
            for d in dc.DOMAINS:
                md = (dom_vec == d) & m_y & np.isfinite(x_all) & np.isfinite(y_all)
                nd = int(md.sum())
                pr = sr = None
                if nd >= 3 and np.std(x_all[md]) > 1e-12 and np.std(y_all[md]) > 1e-12:
                    p_v, _ = stats.pearsonr(x_all[md], y_all[md])
                    s_v, _ = stats.spearmanr(x_all[md], y_all[md])
                    pr = float(p_v) if np.isfinite(p_v) else None
                    sr = float(s_v) if np.isfinite(s_v) else None
                    if pr is not None and nd >= 10:
                        dom_signs.append(1 if pr > 0 else -1)
                assoc_rows.append({
                    "scope": "per_domain", "domain": d, "target": tgt, "feature": feat,
                    "n_valid": nd, "pearson": pr, "spearman": sr,
                    "direction": ("pos" if (pr is not None and pr > 0) else ("neg" if (pr is not None and pr < 0) else None)),
                })

            # Overall pooled
            m_ov = m_y & np.isfinite(x_all) & np.isfinite(y_all)
            nv = int(m_ov.sum())
            if nv >= 3 and np.std(x_all[m_ov]) > 1e-12 and np.std(y_all[m_ov]) > 1e-12:
                pv, _ = stats.pearsonr(x_all[m_ov], y_all[m_ov])
                sv, _ = stats.spearmanr(x_all[m_ov], y_all[m_ov])
                pr_ov, sr_ov = float(pv), float(sv)
            else:
                pr_ov = sr_ov = None
            assoc_rows.append({
                "scope": "overall_pooled", "domain": "ALL_576", "target": tgt, "feature": feat,
                "n_valid": nv, "pearson": pr_ov, "spearman": sr_ov,
                "direction": f"n10_pos={sum(s>0 for s in dom_signs)},n10_neg={sum(s<0 for s in dom_signs)}",
            })

            # Within-domain demeaned pooled
            x_dm_l, y_dm_l = [], []
            for d in dc.DOMAINS:
                md = (dom_vec == d) & m_y & np.isfinite(x_all) & np.isfinite(y_all)
                if int(md.sum()) >= 2:
                    xd = x_all[md]
                    yd = y_all[md]
                    x_dm_l.append(xd - np.mean(xd))
                    y_dm_l.append(yd - np.mean(yd))
            if x_dm_l:
                xdm = np.concatenate(x_dm_l)
                ydm = np.concatenate(y_dm_l)
                if len(xdm) >= 3 and np.std(xdm) > 1e-12 and np.std(ydm) > 1e-12:
                    pw, _ = stats.pearsonr(xdm, ydm)
                    sw, _ = stats.spearmanr(xdm, ydm)
                    pr_w, sr_w = float(pw), float(sw)
                else:
                    pr_w = sr_w = None
                assoc_rows.append({
                    "scope": "within_domain_demeaned", "domain": "WITHIN_ALL", "target": tgt, "feature": feat,
                    "n_valid": int(len(xdm)), "pearson": pr_w, "spearman": sr_w,
                    "direction": ("pos" if (pr_w is not None and pr_w > 0) else ("neg" if (pr_w is not None and pr_w < 0) else None)),
                })

    return pd.DataFrame(cov_rows), pd.DataFrame(assoc_rows)


def run_e2() -> None:
    print("Extracting E2 F0..F6 features across all 10 LODO folds...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        done = list(ex.map(_extract_fold_worker, dc.DOMAINS))
    print("Extracted folds:", done)

    with (dc.CACHE_DIR / f"e2_fold_{dc.DOMAINS[0]}.pkl").open("rb") as f:
        sample = pickle.load(f)
    metas: List[FeatureMeta] = sample["metas"]
    reg_df = pd.DataFrame([m.__dict__ for m in metas])
    reg_df.to_csv(dc.OUT_DIR / "E2_FEATURE_REGISTRY.csv", index=False)

    specs = build_feature_specs(metas)
    print(f"Total registered E2 specs: {len(specs)} | Features: {len(metas)}")

    cov_df, assoc_df = build_coverage_and_associations()
    cov_df.to_csv(dc.OUT_DIR / "E2_FEATURE_COVERAGE.csv", index=False)
    assoc_df.to_csv(dc.OUT_DIR / "E2_FEATURE_ASSOCIATIONS.csv", index=False)

    print("Training and evaluating CPU Ridge & LightGBM probes across 10 LODO folds...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(_evaluate_fold_task, [(d, specs) for d in dc.DOMAINS]))

    all_main: List[Dict[str, Any]] = []
    all_preds: List[Dict[str, Any]] = []
    for r in results:
        all_main.extend(r["main"])
        all_preds.extend(r["preds"])

    main_df = pd.DataFrame(all_main)
    pred_df = pd.DataFrame(all_preds)
    main_df.to_csv(dc.OUT_DIR / "E2_MAIN_RESULTS.csv", index=False)
    pred_df.to_csv(dc.OUT_DIR / "E2_PER_CELL_PREDICTIONS.csv", index=False)

    signed_df = main_df[main_df["contrast_group"] == "signed_vs_abs"].copy()
    matched_df = main_df[main_df["contrast_group"] == "matched_vs_unmatched"].copy()
    signed_df.to_csv(dc.OUT_DIR / "E2_SIGNED_VS_ABSOLUTE.csv", index=False)
    matched_df.to_csv(dc.OUT_DIR / "E2_MATCHED_VS_UNMATCHED.csv", index=False)

    write_e2_diagnosis(main_df, signed_df, matched_df, assoc_df, cov_df, len(metas))
    print("Completed E2 and generated all 8 deliverables.")


def write_e2_diagnosis(
    main_df: pd.DataFrame,
    signed_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    assoc_df: pd.DataFrame,
    cov_df: pd.DataFrame,
    n_features: int,
) -> None:
    """Summarize E2 empirical findings into reports/degradation_information_audit/E2_DIAGNOSIS.md."""
    # Evaluate equal-domain mean across sufficient domains (n_valid >= 10) for each target
    lines = [
        "# E2 原始物理观测跨域退化预测能力诊断报告 (E2_DIAGNOSIS)",
        "",
        f"- **总注册物理特征数**：`{n_features}` 个固定维度特征（`F0` 质量控制 + `F1–F6` 六大物理观测家族）。",
        "- **严格无泄漏探针**：全部特征缺失中位数填补、缺失掩码、标准化、`s_r` 及 `Ridge`/`LightGBM` 均仅在 `source_train` 拟合，仅以 `source_val` 等域 MAE 选超参并封存。",
        "- **评价域边界**：依据 `DIA_TARGET_SUPPORT.csv`，主变化检验优先关注具有 `>=6` 充分域（`n_valid >= 10`）的 **`Y_A`（8/9 域）、`Y_B1`（6 域）与 `Y_B3_short`（7 域）**；`Y_B2`（3 域）与 `Y_B3_long`（4 域）仅作为长寿命子域补充观察。",
        "",
        "## 1. 主特征矩阵（P0–P11）十域充分样本等权汇总",
        "",
    ]
    for tgt, min_n in (("Y_A", 5), ("Y_B1", 10), ("Y_B3_short", 10), ("Y_B2", 10), ("Y_B3_long", 10)):
        sub = main_df[(main_df["target"] == tgt) & (main_df["contrast_group"] == "main_matrix") & (main_df["n_valid"] >= min_n)]
        n_doms = sub["domain"].nunique()
        lines.append(f"### Target `{tgt}`（`n_valid >= {min_n}` 域数 = `{n_doms}`）")
        lines.append("")
        lines.append("| Spec | Regressor | Mean MAE | Mean RMSE | Mean R2_within | Mean Pearson | Mean std_ratio |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        g = sub.groupby(["spec", "regressor"])[["mae", "rmse", "r2_within", "pearson", "std_ratio"]].mean().reset_index()
        # Preserve P0..P11 order
        order = {s: idx for idx, s in enumerate(["P0_ConstMean", "P1_F0", "P2_F1", "P3_F2", "P4_F3", "P5_F4", "P6_F5", "P7_F6", "P8_PhysDiff", "P9_PhysDiff_Proto", "P10_AbsVIQ_PhysDiff", "P11_All"])}
        g["ord"] = g["spec"].map(lambda x: order.get(x, 999))
        g = g.sort_values(["ord", "regressor"])
        for _, r in g.iterrows():
            lines.append(
                f"| `{r['spec']}` | `{r['regressor']}` | {r['mae']:.4f} | {r['rmse']:.4f} | "
                f"{r['r2_within']:.4f} | {r['pearson']:.4f} | {r['std_ratio']:.3f} |"
            )
        lines.append("")

    # Direction split & Scientific Contrasts on Y_B3_short & Y_B1 & Y_A
    lines.extend([
        "## 2. 关键对照实验：方向消融、Signed vs Abs-only、Matched vs Unmatched",
        "",
        "| Contrast / Target | Spec A vs Spec B (Regressor) | MAE A | MAE B | R2_within A | R2_within B |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for tgt, min_n in (("Y_B3_short", 10), ("Y_B1", 10), ("Y_A", 5)):
        for reg in ("Ridge", "LightGBM"):
            for sa, sb in (
                ("P4_F3__signed_full", "P4_F3__abs_only"),
                ("P5_F4__signed_full", "P5_F4__abs_only"),
                ("P8_PhysDiff__signed_full", "P8_PhysDiff__abs_only"),
                ("P4_F3__unmatched", "P4_F3__matched"),
                ("P5_F4__unmatched", "P5_F4__matched"),
                ("P8_PhysDiff__unmatched", "P8_PhysDiff__matched"),
                ("P8_PhysDiff", "P8_PhysDiff__chg_only"),
                ("P8_PhysDiff", "P8_PhysDiff__dis_only"),
            ):
                va = main_df[(main_df["target"] == tgt) & (main_df["spec"] == sa) & (main_df["regressor"] == reg) & (main_df["n_valid"] >= min_n)]
                vb = main_df[(main_df["target"] == tgt) & (main_df["spec"] == sb) & (main_df["regressor"] == reg) & (main_df["n_valid"] >= min_n)]
                if len(va) and len(vb):
                    lines.append(
                        f"| `{tgt}` | `{sa}` vs `{sb}` (`{reg}`) | {va['mae'].mean():.4f} | {vb['mae'].mean():.4f} | "
                        f"{va['r2_within'].mean():.4f} | {vb['r2_within'].mean():.4f} |"
                    )

    # Highlight logVar(DeltaQ(V)) on MATR and within-domain demeaned associations
    lines.extend([
        "",
        "## 3. 代表性物理特征关联稳定性（域内 vs 跨域整体 vs 控制域均值）",
        "",
        "| Feature | Target | MATR Pearson | HUST Pearson | ISU Pearson | Within-Domain De-meaned Pearson | Pooled Overall Pearson |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    key_feats = [
        "f3_dis_10v100_dQV_unmatched_logvar",
        "f3_dis_10v100_dqV_unmatched_logvar",
        "f4_dis_10v100_dVq_unmatched_mean",
        "f2_dis_dq_10_100",
        "f1_dis_V_mean",
        "f1_log_Q_ref",
        "f6_dis_r_mean",
    ]
    for feat in key_feats:
        for tgt in ("Y_A", "Y_B1", "Y_B3_short"):
            sub = assoc_df[(assoc_df["feature"] == feat) & (assoc_df["target"] == tgt)]
            if len(sub) == 0:
                continue
            def _g(sc: str, dm: str) -> str:
                r = sub[(sub["scope"] == sc) & (sub["domain"] == dm)]
                if len(r) == 0 or pd.isna(r.iloc[0]["pearson"]):
                    return "NA"
                return f"{float(r.iloc[0]['pearson']):+.3f}"
            lines.append(
                f"| `{feat}` | `{tgt}` | {_g('per_domain','MATR')} | {_g('per_domain','HUST')} | "
                f"{_g('per_domain','ISU_ILCC')} | {_g('within_domain_demeaned','WITHIN_ALL')} | {_g('overall_pooled','ALL_576')} |"
            )

    (dc.OUT_DIR / "E2_DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_e2()


if __name__ == "__main__":
    main()
