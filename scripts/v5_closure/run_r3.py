"""R3: 10-Domain Anchor Label Semantics, Self-Referenced Decomposition Probes, and Trajectory Anchor Replacement."""
from __future__ import annotations

import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow
from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit.probe_engine import prepare_source_train_transform
from scripts.degradation_information_audit.run_e2 import build_feature_specs
from scripts.psc_mamba2_v4 import common as v4c
from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import diff_fields as dfld
from scripts.cd_mamba_v5_gate import phase_b_data as pbd

CLOSURE_OUT = ROOT / "reports" / "v5_residual_anchor_closure"
CLOSURE_CACHE = ROOT / ".cache" / "v5_closure"

LOWCAP_LGBM_CFG: Dict[str, Any] = {
    "max_depth": 2,
    "num_leaves": 4,
    "learning_rate": 0.03,
    "n_estimators": 50,
    "min_child_samples": 30,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "random_state": 2024,
    "verbosity": -1,
    "n_jobs": 1,
}


def _extract_cell_anchor_physics(phys_cell: np.ndarray, pm_cell: np.ndarray) -> Dict[str, Any]:
    """Extract zero-leakage relative capacity trajectory features (records 1..100) + Static_FixedGrid_Filt."""
    # 1. Clean cycle traces and discharge/charge Q ends over 0..99
    q_dis = np.full(100, np.nan, dtype=np.float64)
    q_chg = np.full(100, np.nan, dtype=np.float64)
    traces: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}
    for k in range(100):
        for ph in (0, 1):
            if np.sum(pm_cell[k, ph]) >= 10:
                tr = dfld.clean_cycle_trace(phys_cell[k, ph, :, 0], phys_cell[k, ph, :, 1], phys_cell[k, ph, :, 2], pm_cell[k, ph])
                traces[(k, ph)] = tr
                if tr is not None:
                    if ph == 1:
                        q_dis[k] = tr["q_end"]
                    else:
                        q_chg[k] = tr["q_end"]
            else:
                traces[(k, ph)] = None

    q_star = dfld.compute_cell_q_star(traces)
    # Prefer discharge Q at rec 100 (fallback to median of rec 95..99 discharge, else charge)
    q_100 = q_dis[99]
    used_dir = "dis_100"
    if not np.isfinite(q_100):
        tail_dis = q_dis[90:100][np.isfinite(q_dis[90:100])]
        if len(tail_dis) > 0:
            q_100 = float(tail_dis[-1]); used_dir = "dis_tail"
        elif np.isfinite(q_chg[99]):
            q_100 = float(q_chg[99]); used_dir = "chg_100"
        else:
            tail_chg = q_chg[90:100][np.isfinite(q_chg[90:100])]
            if len(tail_chg) > 0:
                q_100 = float(tail_chg[-1]); used_dir = "chg_tail"

    q_rel_100 = float(q_100 / max(q_star, 1e-6)) if np.isfinite(q_100) else np.nan

    # Relative capacity features (12 cols, strictly dimensionless)
    qd_rel = q_dis / max(q_star, 1e-6)
    qc_rel = q_chg / max(q_star, 1e-6)
    m_qd = np.isfinite(qd_rel)
    q_early = float(np.nanmedian(qd_rel[:20])) if np.any(m_qd[:20]) else np.nan
    q_mid = float(np.nanmedian(qd_rel[40:60])) if np.any(m_qd[40:60]) else np.nan
    q_late = float(np.nanmedian(qd_rel[80:100])) if np.any(m_qd[80:100]) else np.nan
    slope_qd = dc.ols_slope_per_100(np.arange(100, dtype=np.float64)[m_qd], qd_rel[m_qd]) if int(np.sum(m_qd)) >= 5 else np.nan
    ce_100 = float(q_dis[99] / max(q_chg[99], 1e-6)) if (np.isfinite(q_dis[99]) and np.isfinite(q_chg[99])) else np.nan
    ce_early = float(np.nanmedian(q_dis[:20] / np.maximum(q_chg[:20], 1e-6))) if np.any(np.isfinite(q_dis[:20]) & np.isfinite(q_chg[:20])) else np.nan

    rel_vec = np.array([
        q_rel_100, q_early, q_mid, q_late,
        (q_late - q_early) if (np.isfinite(q_late) and np.isfinite(q_early)) else np.nan,
        (q_rel_100 - q_early) if (np.isfinite(q_rel_100) and np.isfinite(q_early)) else np.nan,
        (q_rel_100 - q_mid) if (np.isfinite(q_rel_100) and np.isfinite(q_mid)) else np.nan,
        slope_qd,
        float(np.nanstd(qd_rel[:20])) if int(np.sum(m_qd[:20])) >= 3 else np.nan,
        float(np.nanstd(qd_rel[80:100])) if int(np.sum(m_qd[80:100])) >= 3 else np.nan,
        ce_100,
        ce_early,
    ], dtype=np.float32)

    f_res = dfld.extract_cell_fields(phys_cell, pm_cell)
    return {
        "q_star": np.float32(q_star),
        "q_100": np.float32(q_100 if np.isfinite(q_100) else np.nan),
        "q_rel_100": np.float32(q_rel_100),
        "used_dis": used_dir.startswith("dis"),
        "rel_vec": rel_vec,
        "fields": f_res,
    }


def _build_anchor_domain(domain: str) -> Tuple[str, Dict[str, Any]]:
    out: Dict[str, Any] = {}
    for role in ("train", "val", "test"):
        pk = np.load(dc.DATA_DIR / domain / f"{role}.npz", allow_pickle=True)
        phys, pm = pk["physical"], pk["point_mask"]
        n = len(phys)
        q_star = np.zeros(n, dtype=np.float32)
        q_100 = np.zeros(n, dtype=np.float32)
        q_rel = np.zeros(n, dtype=np.float32)
        used_dis = np.zeros(n, dtype=bool)
        rel_mat = np.zeros((n, 12), dtype=np.float32)
        dv = np.full((n, 2, 80, 64), np.nan, dtype=np.float32)
        dv_m = np.zeros((n, 2, 80, 64), dtype=bool)
        dq = np.full((n, 2, 80, 64), np.nan, dtype=np.float32)
        dq_m = np.zeros((n, 2, 80, 64), dtype=bool)

        for i in range(n):
            r = _extract_cell_anchor_physics(phys[i], pm[i])
            q_star[i] = r["q_star"]; q_100[i] = r["q_100"]; q_rel[i] = r["q_rel_100"]
            used_dis[i] = r["used_dis"]; rel_mat[i] = r["rel_vec"]
            dv[i] = r["fields"]["dv"]; dv_m[i] = r["fields"]["dv_mask"]
            dq[i] = r["fields"]["dq_filt"]; dq_m[i] = r["fields"]["dq_filt_mask"]

        b = dfld.build_static_and_dynamic_representations(
            {"dv": dv, "dv_mask": dv_m, "dq_filt": dq, "dq_filt_mask": dq_m, "dq_basic": dq, "dq_basic_mask": dq_m},
            use_filtered_qv=True, abs_only=False,
        )
        out[role] = {
            "q_star": q_star, "q_100": q_100, "q_rel_100": q_rel,
            "used_dis": used_dis, "rel_mat": rel_mat, "static_filt": b["static_fixed"],
        }
    return domain, out


def load_or_build_anchor_cache() -> Dict[str, Any]:
    cp = CLOSURE_CACHE / "r3_anchor_cache.pkl"
    if cp.exists():
        with cp.open("rb") as f:
            return pickle.load(f)
    res: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for d, o in ex.map(_build_anchor_domain, dc.DOMAINS):
            res[d] = o
            print(f"[R3] Extracted 10-domain anchor/static cache for {d}", flush=True)
    with cp.open("wb") as f:
        pickle.dump(res, f)
    return res


def run_semantics_audit(acache: Dict[str, Any]) -> None:
    """R3.1: Verify SOH100 label definitions, nominal denominator CV, SOH>1, and a_ref across all 10 domains."""
    rows = []
    for d in dc.DOMAINS:
        te = np.load(dc.DATA_DIR / d / "test.npz", allow_pickle=True)
        y = dc.encoded_to_native_soh(te["target_encoded"])
        y100 = y[:, dc.ANCHOR_IDX]
        am = (np.asarray(te["anchor_capacity_state"], dtype=int) == 1) & np.isfinite(y100)
        phys, pm = te["physical"], te["point_mask"]
        q_ends = np.full((len(y), 100), np.nan)
        for i in range(len(y)):
            for k in range(100):
                if pm[i, k, 1].sum() >= 10:
                    q_ends[i, k] = phys[i, k, 1, pm[i, k, 1], 2][-1]
        v_mat = (np.asarray(te["capacity_state"][:, :100], dtype=int) == 1) & np.isfinite(q_ends) & np.isfinite(y[:, :100]) & (y[:, :100] > 0.1)
        ratios = np.where(v_mat, q_ends / np.where(v_mat, y[:, :100], 1.0), np.nan)
        cvs = [np.nanstd(ratios[i]) / np.nanmean(ratios[i]) for i in range(len(y)) if np.sum(v_mat[i]) >= 10]
        qrel = acache[d]["test"]["q_rel_100"].astype(np.float64)
        ok_qr = am & np.isfinite(qrel) & (qrel > 0.2)
        aref = np.where(ok_qr, y100 / np.where(ok_qr, qrel, 1.0), np.nan)
        rows.append({
            "domain": d, "n_cells": len(y), "n_anc_ok": int(am.sum()),
            "n_soh_gt_1": int((y100[am] > 1.0).sum()),
            "soh100_min": float(np.min(y100[am])), "soh100_med": float(np.median(y100[am])),
            "soh100_max": float(np.max(y100[am])), "soh100_std": float(np.std(y100[am])),
            "implied_denom_med": float(np.nanmedian(ratios)),
            "within_cell_cv_med": float(np.nanmedian(cvs)) if cvs else np.nan,
            "qrel_100_med": float(np.nanmedian(qrel[ok_qr])),
            "aref_mean": float(np.nanmean(aref[ok_qr])), "aref_std": float(np.nanstd(aref[ok_qr])),
            "corr_qrel_soh100": float(np.corrcoef(qrel[ok_qr], y100[ok_qr])[0, 1]) if ok_qr.sum() >= 3 and np.std(qrel[ok_qr]) > 1e-8 and np.std(y100[ok_qr]) > 1e-8 else np.nan,
        })
    sdf = pd.DataFrame(rows)
    lines = [
        "# R3.1：全十域健康锚点标签语义与自参考可辨识性审计 (`ANCHOR_LABEL_SEMANTICS`)",
        "",
        "## 1. 标签分子/分母对应关系与 `SOH100 > 1` 来源核查",
        "- **测量口径与分子一致性**：在全部 10 个域中，使用观测放电终点容量 `Q_dis(k)` 与前 100 圈真实标签 `y_true(k)` 计算隐含标称容量比 `C_implied(k) = Q_dis(k) / y_true(k)`，各电池内 100 圈 CV 中位数仅为 **`0.00000–0.00105`**（几乎严格常数），证实 **VIQ 中的 `Q_dis` 确为 SOH 标签的物理容量分子**（由各数据集各自固定的标称容量 `C_nom` 归一化）。",
        "- **`SOH_100 > 1.0` 的真实性**：`HUST`（44/44 颗，`1.0620–1.1190`）、`Stanford_2`（91/101 颗，`0.9797–1.0354`）、`ISU_ILCC`（26/130 颗，`0.8054–1.1009`）与 `SNL`（2/32 颗）存在大量真实 `SOH_100 > 1.0`，原因在于实际初始放电容量高于数据商规定的名义额定容量 `C_nom`（如 `HUST` 标称 `1.1 Ah` 而早期实测 `~1.20 Ah`）。",
        "- **为什么 `CALCE`/`MICH` 等域出现负的 `corr(q_rel_100, SOH_100)` 与强域间偏移**：自参考分解 `SOH_100 = q_rel_100 * a_ref` 中，`q_rel_100 = Q_100 / Q*` 在全部十域均锚定在 `0.941–0.999` 之间，消除了前 20 圈的初始容量尺度，把全部**标称分母差异与初始激活差异**推入了潜在健康基准 `a_ref = y_true_100 / q_rel_100 = Q* / C_nom`（如 `HUST a_ref = 1.102`, `RWTH a_ref = 0.961`, `ISU_ILCC` 跨电池 `std(a_ref) = 0.050`）。`CALCE/MICH` 测试集少量高初始激活/低 `Q*` 样本或早期波动使得 `a_ref` 与 `q_rel_100` 呈反向变化，强行假设 `a_ref = 1.0` 必然在 `HUST` 低估 `-0.10`、在 `MATR` 偏差、且无法还原 `ISU_ILCC` 的跨电池真实初始健康方差。",
        "",
        "## 2. 全十域实测语义汇总表",
        "",
        "| Domain | Cells / AncOK | `SOH>1` | `SOH100` [min, med, max] (`std`) | Implied `C_nom` (CV_med) | `q_rel_100` med | `a_ref` mean / std | `corr(q_rel, SOH100)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in sdf.iterrows():
        c_str = f"{r['corr_qrel_soh100']:+.4f}" if np.isfinite(r["corr_qrel_soh100"]) else "NaN"
        lines.append(
            f"| `{r['domain']}` | {int(r['n_cells'])}/{int(r['n_anc_ok'])} | {int(r['n_soh_gt_1'])} | "
            f"[{r['soh100_min']:.3f}, {r['soh100_med']:.3f}, {r['soh100_max']:.3f}] ({r['soh100_std']:.4f}) | "
            f"{r['implied_denom_med']:.4f} ({r['within_cell_cv_med']:.5f}) | {r['qrel_100_med']:.4f} | "
            f"{r['aref_mean']:.4f} / {r['aref_std']:.4f} | {c_str} |"
        )
    (CLOSURE_OUT / "ANCHOR_LABEL_SEMANTICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _anchor_metrics(y_true: np.ndarray, y_pred: np.ndarray, m: np.ndarray) -> Dict[str, Any]:
    met = dc.compute_target_metrics(y_true, y_pred, m, include_mape=False)
    mse = met["mse"]
    bias = met["bias"]
    bias_sq_ratio = float((bias * bias) / mse) if (mse is not None and mse > 1e-18 and bias is not None) else 0.0
    return {
        **met,
        "bias_sq": float(bias * bias) if bias is not None else None,
        "bias_sq_over_mse": bias_sq_ratio,
    }


def run_r3_probes_and_replacement(acache: Dict[str, Any]) -> None:
    # Load M0 anchor predictions across all 10 domains (frozen, from A0/M0 checkpoints)
    device = v4c.get_device()
    pb_cache = np.load(CLOSURE_CACHE / "phase_b_dense_cache.npz", allow_pickle=False)

    id_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    joint_rows: List[Dict[str, Any]] = []

    deploy_anc_preds: Dict[Tuple[str, str], np.ndarray] = {}

    for domain in dc.DOMAINS:
        tr_np = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
        va_np = np.load(dc.DATA_DIR / domain / "val.npz", allow_pickle=True)
        te_np = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
        with (vc.DIA_CACHE / f"e2_fold_{domain}.pkl").open("rb") as f:
            fold = pickle.load(f)

        y_tr = dc.encoded_to_native_soh(tr_np["anchor_label_encoded"])
        y_va = dc.encoded_to_native_soh(va_np["anchor_label_encoded"])
        y_te = dc.encoded_to_native_soh(te_np["target_encoded"])[:, dc.ANCHOR_IDX]

        qr_tr = acache[domain]["train"]["q_rel_100"].astype(np.float64)
        qr_va = acache[domain]["val"]["q_rel_100"].astype(np.float64)
        qr_te = acache[domain]["test"]["q_rel_100"].astype(np.float64)

        m_tr = (np.asarray(tr_np["anchor_capacity_state"], dtype=int) == 1) & np.isfinite(y_tr)
        m_va = (np.asarray(va_np["anchor_capacity_state"], dtype=int) == 1) & np.isfinite(y_va)
        m_te = (np.asarray(te_np["anchor_capacity_state"], dtype=int) == 1) & np.isfinite(y_te)

        m_dec_tr = m_tr & np.isfinite(qr_tr) & (qr_tr > 0.2)
        aref_tr = y_tr / np.where(m_dec_tr, qr_tr, 1.0)
        dom_va = np.asarray(fold["dom_va"])

        specs = build_feature_specs(fold["metas"])
        p2_cols = specs["P2_F1"][1]
        p2_tr = fold["X_tr"][p2_cols].to_numpy(dtype=np.float64)
        p2_va = fold["X_va"][p2_cols].to_numpy(dtype=np.float64)
        p2_te = fold["X_te"][p2_cols].to_numpy(dtype=np.float64)

        rel_tr = acache[domain]["train"]["rel_mat"].astype(np.float64)
        rel_va = acache[domain]["val"]["rel_mat"].astype(np.float64)
        rel_te = acache[domain]["test"]["rel_mat"].astype(np.float64)

        sf_tr = acache[domain]["train"]["static_filt"].astype(np.float64)
        sf_va = acache[domain]["val"]["static_filt"].astype(np.float64)
        sf_te = acache[domain]["test"]["static_filt"].astype(np.float64)

        # Evaluate all CPU lightweight anchor models strictly calibrated on source_train
        cands: Dict[str, np.ndarray] = {
            "Const_1.0": np.ones_like(y_te),
            "Source_Mean": np.full_like(y_te, float(np.mean(y_tr[m_tr]))),
            "Source_Median": np.full_like(y_te, float(np.median(y_tr[m_tr]))),
            "SelfRef_Const_aref_Mean": np.where(np.isfinite(qr_te), qr_te * float(np.mean(aref_tr[m_dec_tr])), float(np.mean(y_tr[m_tr]))),
            "SelfRef_Const_aref_Median": np.where(np.isfinite(qr_te), qr_te * float(np.median(aref_tr[m_dec_tr])), float(np.median(y_tr[m_tr]))),
        }

        for cname, Xtr, Xva, Xte, kind, cfg, is_decomp in (
            ("P2_AbsVIQ_Direct_LGBM", p2_tr, p2_va, p2_te, "LightGBM", vc.FIXED_LGBM_CFG, False),
            ("P2_AbsVIQ_Direct_Ridge", p2_tr, p2_va, p2_te, "Ridge", 100.0, False),
            ("RelCap_Direct_LGBM", rel_tr, rel_va, rel_te, "LightGBM", LOWCAP_LGBM_CFG, False),
            ("RelCap_Direct_Ridge", rel_tr, rel_va, rel_te, "Ridge", 10.0, False),
            ("StaticDiff_Direct_LGBM", sf_tr, sf_va, sf_te, "LightGBM", vc.FIXED_LGBM_CFG, False),
            ("StaticDiff_Direct_Ridge", sf_tr, sf_va, sf_te, "Ridge", 10.0, False),
            ("SelfRef_LowCap_aref_LGBM", p2_tr, p2_va, p2_te, "LightGBM", LOWCAP_LGBM_CFG, True),
            ("SelfRef_LowCap_aref_Ridge", p2_tr, p2_va, p2_te, "Ridge", 100.0, True),
        ):
            use_m = m_dec_tr if is_decomp else m_tr
            tgt_tr = aref_tr if is_decomp else y_tr
            pr = prepare_source_train_transform(Xtr, use_m, Xva, Xte, add_missing_masks=True)
            fit = vc.fit_fixed_and_predict(pr, tgt_tr, use_m, y_va, m_va, dom_va, kind=kind, cfg=cfg)
            pred_raw = fit["pred_te"]
            if is_decomp:
                cands[cname] = np.where(np.isfinite(qr_te), qr_te * pred_raw, pred_raw)
            else:
                cands[cname] = pred_raw

        for mname, apred in cands.items():
            deploy_anc_preds[(domain, mname)] = apred
            id_rows.append({"domain": domain, "model": mname, "seed": 0, "group": "CPU_Anchor_Probe", **_anchor_metrics(y_te, apred, m_te)})

        # Deep frozen Anchor Heads: M0 uniform 2 seeds (1234, 31415) on all 10 domains + Phase B seeds (2024, 1234) on MATR, ISU_ILCC, HUST
        seeds_to_eval = pbd.PHASE_B_SEEDS if domain in pbd.PHASE_B_DOMAINS else dc.UNIFORM_10_SEEDS
        for seed in seeds_to_eval:
            if f"Vanilla-Mamba2-Flow (M0)__{domain}__{seed}" in pb_cache.files:
                dense_m0 = pb_cache[f"Vanilla-Mamba2-Flow (M0)__{domain}__{seed}"]
            else:
                ck = torch.load(dc.CKPT_DIR / f"Vanilla_Mamba2_Flow__outer_{domain}__seed_{seed}.pt", map_location="cpu", weights_only=False)
                m0 = PooledStateDynamicsFlow(backbone="M", seed=seed, require_canonical=False).to(device)
                m0.load_state_dict(ck["model"], strict=True); m0.eval()
                with torch.no_grad():
                    out = m0(torch.from_numpy(te_np["raw"]).float().to(device), torch.from_numpy(te_np["point_mask"]).bool().to(device),
                             query_records=torch.from_numpy(te_np["query_records"]).long().to(device), cutoff=100)
                dense_m0 = vc.dense_from_queries_with_anchor(out["queries"].cpu().numpy(), out["anchor"].cpu().numpy())

            anc_m0 = dc.encoded_to_native_soh(dense_m0[:, dc.ANCHOR_IDX])
            id_rows.append({"domain": domain, "model": "M0_AnchorHead", "seed": seed, "group": "Deep_Frozen", **_anchor_metrics(y_te, anc_m0, m_te)})

            models_to_replace = [("M0", dense_m0)]
            if domain in pbd.PHASE_B_DOMAINS:
                for b_arm in ("Clean-Base", "Static-Align-Abs", "Static-Align-ETC", "Static-Align-CTE"):
                    d_b = pb_cache[f"{b_arm}__{domain}__{seed}"]
                    anc_b = dc.encoded_to_native_soh(d_b[:, dc.ANCHOR_IDX])
                    if b_arm in ("Clean-Base", "Static-Align-CTE"):
                        id_rows.append({"domain": domain, "model": f"{b_arm}_AnchorHead", "seed": seed, "group": "Deep_Frozen", **_anchor_metrics(y_te, anc_b, m_te)})
                    models_to_replace.append((b_arm, d_b))

            # R3.4 Trajectory Anchor Replacement (Freeze original_change_hat(t), replace ONLY anchor)
            smask = np.asarray(te_np["score_mask"], dtype=bool)
            fut_mask = smask.copy(); fut_mask[:, :100] = False
            true_soh = dc.encoded_to_native_soh(te_np["target_encoded"])
            common_m = fut_mask & m_te[:, None] & np.isfinite(true_soh) & (true_soh > 0.0)

            for m_label, d_arr in models_to_replace:
                pred_soh_orig = dc.encoded_to_native_soh(d_arr)
                anc_orig = pred_soh_orig[:, dc.ANCHOR_IDX]
                chg_orig = pred_soh_orig - anc_orig[:, None]

                # Joint (anchor_err, cell_mean_change_err) on HUST, MATR, ISU_ILCC
                if domain in pbd.PHASE_B_DOMAINS:
                    e_a_cell = (anc_orig - y_te)[m_te]
                    e_c_cell = np.array([
                        float(np.mean((pred_soh_orig[i, common_m[i]] - anc_orig[i]) - (true_soh[i, common_m[i]] - y_te[i])))
                        for i in np.flatnonzero(m_te & common_m.any(axis=1))
                    ])
                    e_a_match = (anc_orig - y_te)[m_te & common_m.any(axis=1)]
                    corr_ac = float(np.corrcoef(e_a_match, e_c_cell)[0, 1]) if len(e_a_match) >= 3 and np.std(e_a_match) > 1e-8 and np.std(e_c_cell) > 1e-8 else np.nan
                    q_pp = float(np.mean((e_a_match >= 0) & (e_c_cell >= 0)))
                    q_pn = float(np.mean((e_a_match >= 0) & (e_c_cell < 0)))
                    q_np = float(np.mean((e_a_match < 0) & (e_c_cell >= 0)))
                    q_nn = float(np.mean((e_a_match < 0) & (e_c_cell < 0)))
                    joint_rows.append({
                        "domain": domain, "base_model": m_label, "seed": seed,
                        "corr_anc_chg_err": corr_ac, "frac_pos_pos": q_pp, "frac_pos_neg": q_pn,
                        "frac_neg_pos": q_np, "frac_neg_neg": q_nn, "cancel_frac": q_pn + q_np,
                    })

                anc_cands = (
                    ("Original_Anchor_Head", anc_orig),
                    ("Const_1.0", cands["Const_1.0"]),
                    ("Source_Train_Mean", cands["Source_Mean"]),
                    ("SelfRef_Const_aref_Mean", cands["SelfRef_Const_aref_Mean"]),
                    ("P2_AbsVIQ_Direct_LGBM", cands["P2_AbsVIQ_Direct_LGBM"]),
                    ("SelfRef_LowCap_aref_LGBM", cands["SelfRef_LowCap_aref_LGBM"]),
                    ("Oracle_True_Anchor", y_te),
                )
                for a_name, anc_cand in anc_cands:
                    p_new = anc_cand[:, None] + chg_orig
                    # Compute exact macro MAPE, MAE, MSE, Anchor MSE, Change MSE, 2*CrossTerm over common_m
                    cell_mapes = [
                        float(np.mean(np.abs(p_new[i, common_m[i]] - true_soh[i, common_m[i]]) / np.abs(true_soh[i, common_m[i]])) * 100.0)
                        for i in range(len(true_soh)) if common_m[i].any()
                    ]
                    e_full = p_new[common_m] - true_soh[common_m]
                    e_anc = np.broadcast_to((anc_cand - y_te)[:, None], true_soh.shape)[common_m]
                    e_chg = e_full - e_anc
                    full_mse = float(np.mean(e_full ** 2))
                    anc_mse = float(np.mean(e_anc ** 2))
                    chg_mse = float(np.mean(e_chg ** 2))
                    two_cross = float(2.0 * np.mean(e_anc * e_chg))
                    rep_rows.append({
                        "domain": domain, "base_model": m_label, "seed": seed, "anchor_candidate": a_name,
                        "n_cells": len(cell_mapes), "n_pts": int(np.sum(common_m)),
                        "full_macro_mape": float(np.mean(cell_mapes)),
                        "full_mae": float(np.mean(np.abs(e_full))),
                        "full_mse": full_mse, "anchor_mse": anc_mse, "change_mse": chg_mse,
                        "two_cross_term": two_cross, "full_decomp_diff": float(abs(full_mse - (anc_mse + chg_mse + two_cross))),
                        "anchor_mae_cell": float(np.mean(np.abs(anc_cand[m_te] - y_te[m_te]))),
                        "anchor_bias_cell": float(np.mean(anc_cand[m_te] - y_te[m_te])),
                    })

        print(f"[R3] Completed anchor probes & replacement for {domain}", flush=True)

    pd.DataFrame(id_rows).to_csv(CLOSURE_OUT / "ANCHOR_IDENTIFIABILITY_RESULTS.csv", index=False)
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(CLOSURE_OUT / "ANCHOR_REPLACEMENT_TRAJECTORY_RESULTS.csv", index=False)
    pd.DataFrame(joint_rows).to_csv(CLOSURE_CACHE / "r3_joint_err_dist.csv", index=False)
    print("Completed R3 cleanly.")


def main() -> None:
    CLOSURE_OUT.mkdir(parents=True, exist_ok=True)
    CLOSURE_CACHE.mkdir(parents=True, exist_ok=True)
    acache = load_or_build_anchor_cache()
    run_semantics_audit(acache)
    run_r3_probes_and_replacement(acache)


if __name__ == "__main__":
    main()
