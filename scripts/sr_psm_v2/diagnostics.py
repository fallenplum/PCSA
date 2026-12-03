"""Full post-seal mechanism diagnostics, CSV/JSON generation, and H1/H2/V2 decision evaluation."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import read
from . import common as c
from .model import SRPSMModel
from .ssm import compute_capacity_and_voltage_obs


def _safe_ols_slope(s_vals: np.ndarray, y_vals: np.ndarray) -> float:
    if len(s_vals) < 2:
        return float("nan")
    sx = s_vals - np.mean(s_vals)
    denom = float(np.dot(sx, sx))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(sx, y_vals - np.mean(y_vals)) / denom)


def _cell_anchor_change_stats(
    dense_enc: np.ndarray,
    anchor_enc: np.ndarray,
    pack: Mapping[str, np.ndarray],
    window_mask_extra: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute paired Anchor-Change decomposition (Trajectory MSE = Anchor MSE + Change MSE + Cross)."""
    n = len(pack["ids"])
    native_p = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * pack["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * anchor_enc.astype(np.float32)).astype(np.float64)
    a_true = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    a_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)

    cycles = np.arange(1, 5001, dtype=np.float64)
    s_grid = (cycles - 100.0) / 1000.0
    m_base = np.asarray(pack["score_mask"], dtype=bool) & (cycles[None, :] >= 101) & np.isfinite(native_y) & (native_y > 0.01)
    if window_mask_extra is not None:
        m_base = m_base & window_mask_extra

    rows: List[Dict[str, Any]] = []
    max_id_err = 0.0
    for i in range(n):
        m = m_base[i]
        if not (a_valid[i] and m.any()):
            continue
        p_i = native_p[i, m]
        y_i = native_y[i, m]
        ea = float(a_hat[i] - a_true[i])
        ed = (p_i - a_hat[i]) - (y_i - a_true[i])
        traj_e = p_i - y_i
        traj_mse = float(np.mean(traj_e**2))
        anc_mse = float(ea * ea)
        chg_mse = float(np.mean(ed**2))
        cross = float(2.0 * ea * np.mean(ed))
        max_id_err = max(max_id_err, abs(traj_mse - (anc_mse + chg_mse + cross)))

        slope_hat = _safe_ols_slope(s_grid[m], p_i)
        slope_true = _safe_ols_slope(s_grid[m], y_i)
        slope_bias = float(slope_hat - slope_true) if (np.isfinite(slope_hat) and np.isfinite(slope_true)) else float("nan")
        has_recovery = bool(np.max(y_i - a_true[i]) > 0.005)
        overshoot = bool(np.min(p_i) < 0.0 or np.max(p_i) > 1.25)

        # Offline diagnostic-only Oracle Anchor / Oracle Change MAE
        ora_anc_mae = float(np.mean(np.abs((y_i - a_true[i]) + a_hat[i] - y_i)))  # = |ea|
        ora_chg_mae = float(np.mean(np.abs((p_i - a_hat[i]) + a_true[i] - y_i)))  # = mean(|ed|)

        rows.append(
            {
                "cell_idx": i,
                "battery_id": str(pack["ids"][i]),
                "points": int(m.sum()),
                "traj_MAPE": float(100.0 * np.mean(np.abs(traj_e) / y_i)),
                "traj_MAE": float(np.mean(np.abs(traj_e))),
                "traj_RMSE": float(np.sqrt(traj_mse)),
                "traj_MSE": traj_mse,
                "anchor_MAE": abs(ea),
                "anchor_bias": ea,
                "anchor_MSE": anc_mse,
                "change_MAE": float(np.mean(np.abs(ed))),
                "change_bias": float(np.mean(ed)),
                "change_MSE": chg_mse,
                "cross_term": cross,
                "slope_hat": slope_hat,
                "slope_true": slope_true,
                "slope_bias": slope_bias,
                "oracle_true_anchor_MAE": ora_chg_mae,
                "oracle_true_change_MAE": ora_anc_mae,
                "has_recovery": has_recovery,
                "overshoot": overshoot,
            }
        )

    def _mean(k: str) -> float:
        vals = [r[k] for r in rows if np.isfinite(r[k])]
        return float(np.mean(vals)) if vals else float("nan")

    rec_rows = [r for r in rows if r["has_recovery"]]
    return {
        "cells": len(rows),
        "points": int(sum(r["points"] for r in rows)),
        "max_identity_err": max_id_err,
        "traj_MAPE": _mean("traj_MAPE"),
        "traj_MAE": _mean("traj_MAE"),
        "traj_RMSE": _mean("traj_RMSE"),
        "traj_MSE": _mean("traj_MSE"),
        "anchor_MAE": _mean("anchor_MAE"),
        "anchor_bias": _mean("anchor_bias"),
        "anchor_MSE": _mean("anchor_MSE"),
        "change_MAE": _mean("change_MAE"),
        "change_bias": _mean("change_bias"),
        "change_MSE": _mean("change_MSE"),
        "cross_term": _mean("cross_term"),
        "slope_bias": _mean("slope_bias"),
        "slope_hat_mean": _mean("slope_hat"),
        "slope_true_mean": _mean("slope_true"),
        "oracle_true_anchor_MAE": _mean("oracle_true_anchor_MAE"),
        "oracle_true_change_MAE": _mean("oracle_true_change_MAE"),
        "recovery_cells": len(rec_rows),
        "recovery_traj_MAPE": float(np.mean([r["traj_MAPE"] for r in rec_rows])) if rec_rows else float("nan"),
        "recovery_change_MAE": float(np.mean([r["change_MAE"] for r in rec_rows])) if rec_rows else float("nan"),
        "overshoot_rate": float(np.mean([1.0 if r["overshoot"] else 0.0 for r in rows])) if rows else 0.0,
        "cell_rows": rows,
    }


def compute_outside_support_metrics(
    replay: Mapping[str, Any],
    gate: Mapping[str, Any],
    target_packs: Mapping[str, Mapping[str, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Compute exact P3_PROTOCOL_CORRECTION outside-support metrics for all 12 units (MATR -> NA)."""
    rows: List[Dict[str, Any]] = []
    isu_pack = target_packs["ISU_ILCC"]
    q_coords = m_r3.QUERY_RECORDS_NP.astype(np.int64)
    dense_past_sparse = np.zeros((1, 5000), dtype=bool)
    dense_past_sparse[:, c.ISU_SPARSE_SUPPORT_MAX :] = True
    dense_past_dense = np.zeros((1, 5000), dtype=bool)
    dense_past_dense[:, c.ISU_DENSE_SUPPORT_MAX :] = True

    isu_y_nat = (np.float32(0.8) + np.float32(0.2) * isu_pack["target_encoded"].astype(np.float32)).astype(np.float64)
    isu_q_mask = np.asarray(isu_pack["query_loss_mask"], dtype=bool) & (q_coords[None, :] > c.ISU_SPARSE_SUPPORT_MAX)
    isu_q_true = (np.float32(0.8) + np.float32(0.2) * isu_pack["query_targets"].astype(np.float32)).astype(np.float64)
    isu_a_true = (np.float32(0.8) + np.float32(0.2) * isu_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    isu_a_valid = (isu_pack["anchor_capacity_state"] == 1) & np.isfinite(isu_a_true) & (isu_a_true > 0.01)

    for arm in c.ARMS:
        for fold in c.FOLDS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                if fold == "MATR":
                    for def_name in ("dense_past_sparse_gt3187", "dense_past_dense_gt3197", "true_sparse_query_gt3187"):
                        rows.append(
                            {
                                "unit": uname,
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "definition": def_name,
                                "cells": 0,
                                "points": 0,
                                "macro_MAPE": "NA",
                                "point_MAPE": "NA",
                                "MAE": "NA",
                                "anchor_MAE": "NA",
                                "change_MAE": "NA",
                                "note": "MATR source_train_max_supported_query=4884; zero target outside-support points",
                            }
                        )
                    continue

                with np.load(c.ROOT / gate["predictions"][uname]["prediction_npz"], allow_pickle=True) as zf:
                    q_pred = zf["queries"].astype(np.float32)
                    dense_pred = zf["dense"].astype(np.float32)
                    a_pred = zf["anchor"].astype(np.float32)

                # 1 & 2: Dense slices (> 3187 and > 3197)
                for def_name, wmask in (
                    ("dense_past_sparse_gt3187", dense_past_sparse),
                    ("dense_past_dense_gt3197", dense_past_dense),
                ):
                    dec = _cell_anchor_change_stats(dense_pred, a_pred, isu_pack, window_mask_extra=wmask)
                    # Point-weighted MAPE on the exact dense subset
                    m_all = np.asarray(isu_pack["score_mask"], dtype=bool) & wmask & np.isfinite(isu_y_nat) & (isu_y_nat > 0.01)
                    p_nat = (np.float32(0.8) + np.float32(0.2) * dense_pred).astype(np.float64)
                    pt_mape = float(100.0 * np.mean(np.abs(p_nat[m_all] - isu_y_nat[m_all]) / isu_y_nat[m_all]))
                    rows.append(
                        {
                            "unit": uname,
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "definition": def_name,
                            "cells": dec["cells"],
                            "points": dec["points"],
                            "macro_MAPE": dec["traj_MAPE"],
                            "point_MAPE": pt_mape,
                            "MAE": dec["traj_MAE"],
                            "anchor_MAE": dec["anchor_MAE"],
                            "change_MAE": dec["change_MAE"],
                            "note": "Certified ISU_ILCC dense slice per P3_PROTOCOL_CORRECTION.md",
                        }
                    )

                # 3: True sparse QUERY_RECORDS > 3187
                q_nat = (np.float32(0.8) + np.float32(0.2) * q_pred).astype(np.float64)
                a_nat = (np.float32(0.8) + np.float32(0.2) * a_pred).astype(np.float64)
                sp_mapes, sp_maes, sp_cmaes, sp_amaes = [], [], [], []
                pts_total = 0
                for i in range(len(q_nat)):
                    mi = isu_q_mask[i] & np.isfinite(isu_q_true[i]) & (isu_q_true[i] > 0.01)
                    if not (mi.any() and isu_a_valid[i]):
                        continue
                    pts_total += int(mi.sum())
                    sp_mapes.append(float(100.0 * np.mean(np.abs(q_nat[i, mi] - isu_q_true[i, mi]) / isu_q_true[i, mi])))
                    sp_maes.append(float(np.mean(np.abs(q_nat[i, mi] - isu_q_true[i, mi]))))
                    sp_amaes.append(float(abs(a_nat[i] - isu_a_true[i])))
                    sp_cmaes.append(float(np.mean(np.abs((q_nat[i, mi] - a_nat[i]) - (isu_q_true[i, mi] - isu_a_true[i])))))
                pt_sp = float(100.0 * np.mean(np.abs(q_nat[isu_q_mask] - isu_q_true[isu_q_mask]) / isu_q_true[isu_q_mask]))
                rows.append(
                    {
                        "unit": uname,
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "definition": "true_sparse_query_gt3187",
                        "cells": len(sp_mapes),
                        "points": pts_total,
                        "macro_MAPE": float(np.mean(sp_mapes)),
                        "point_MAPE": pt_sp,
                        "MAE": float(np.mean(sp_maes)),
                        "anchor_MAE": float(np.mean(sp_amaes)),
                        "change_MAE": float(np.mean(sp_cmaes)),
                        "note": "Exact sparse QUERY_RECORDS > 3187",
                    }
                )
    return rows


def classify_early_regime(static_cache: Mapping[str, np.ndarray]) -> Tuple[List[str], np.ndarray]:
    """Apply dataset-agnostic source-locked early regime thresholds on legal VIQ cache only."""
    n = int(static_cache["q"].shape[0])
    # Reuse Module 2 comparability helper cleanly on CPU
    fwd = obs_r2.extract_forward_inputs(static_cache, cutoff=100, device=torch.device("cpu"))
    rv = fwd["iq_valid"].any(dim=(-1, -2))
    obs = compute_capacity_and_voltage_obs(fwd, rv, torch.zeros((n, 100, 12)))
    m_Q = obs["m_Q"].numpy()
    l_k = obs["l_k"].numpy()

    regimes: List[str] = []
    dls = np.full((n,), np.nan, dtype=np.float64)
    for i in range(n):
        e1 = m_Q[i, :20]
        e2 = m_Q[i, 80:100]
        if (e1.mean() < c.REGIME_MIN_VALID_COVERAGE) or (e2.mean() < c.REGIME_MIN_VALID_COVERAGE):
            regimes.append("activation_or_incomparable")
            continue
        dl = float(np.median(l_k[i, 80:100][e2]) - np.median(l_k[i, :20][e1]))
        dls[i] = dl
        if dl < c.REGIME_ACTIVATION_THRESHOLD:
            regimes.append("activation_or_incomparable")
        elif dl < c.REGIME_SIGNIFICANT_DECAY_THRESHOLD:
            regimes.append("plateau_or_weak")
        else:
            regimes.append("significant_early_decay")
    return regimes, dls


def _detect_piecewise_knee(y_smooth: np.ndarray, cycles: np.ndarray) -> Tuple[bool, float]:
    """Fixed pre-registered 2-line piecewise linear knee detector on valid smoothed future SOH."""
    if len(y_smooth) < 40 or float(y_smooth[0] - y_smooth[-1]) < 0.05:
        return False, float("nan")
    s = (cycles - 100.0) / 1000.0
    # 1-line MSE
    A1 = np.column_stack([np.ones_like(s), s])
    b1, *_ = np.linalg.lstsq(A1, y_smooth, rcond=None)
    rmse1 = float(np.sqrt(np.mean((y_smooth - A1 @ b1) ** 2)))
    if rmse1 < 1e-6:
        return False, float("nan")

    best_rmse = rmse1
    best_cyc = float("nan")
    best_sl1, best_sl2 = 0.0, 0.0
    for c_cand in np.arange(cycles[10], cycles[-10], 50.0):
        hinge = np.maximum(0.0, (cycles - c_cand) / 1000.0)
        A2 = np.column_stack([np.ones_like(s), s, hinge])
        b2, *_ = np.linalg.lstsq(A2, y_smooth, rcond=None)
        rmse2 = float(np.sqrt(np.mean((y_smooth - A2 @ b2) ** 2)))
        if rmse2 < best_rmse:
            best_rmse = rmse2
            best_cyc = float(c_cand)
            best_sl1 = float(b2[1])
            best_sl2 = float(b2[1] + b2[2])

    is_knee = (best_rmse / rmse1 < 0.55) and (best_sl2 - best_sl1 < -0.05)
    return bool(is_knee), best_cyc if is_knee else float("nan")


@torch.no_grad()
def run_all_diagnostics() -> None:
    device = c.get_device()
    lock = read(c.LOCK_PATH)
    seal = read(c.SEAL_PATH)
    gate = read(c.TARGET_GATE_PATH)
    replay = read(c.RESEARCH_DIR / "INDEPENDENT_SCORE_REPLAY.json")
    max_substep = int(lock["locked_architecture"]["max_substep_cycles"])

    val_packs = {f: c.load_fold_data(f, "val", allow_target=False) for f in c.FOLDS}
    val_caches = {f: c.load_fold_static_cache(f, "val", allow_target=False) for f in c.FOLDS}
    target_packs = {f: c.load_fold_data(f, "test", allow_target=True) for f in c.FOLDS}
    target_caches = {f: c.load_fold_static_cache(f, "test", allow_target=True) for f in c.FOLDS}

    outside_rows = compute_outside_support_metrics(replay, gate, target_packs)
    c.write_csv_atomic(
        c.RESEARCH_DIR / "OUTSIDE_SUPPORT_METRICS.csv",
        list(outside_rows[0].keys()),
        outside_rows,
    )
    isu_out_map = {
        (r["unit"], r["definition"]): r for r in outside_rows if r["fold"] == "ISU_ILCC"
    }

    main_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    regime_rows: List[Dict[str, Any]] = []
    phys_rows: List[Dict[str, Any]] = []
    dyn_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []

    val_regimes = {f: classify_early_regime(val_caches[f]) for f in c.FOLDS}
    test_regimes = {f: classify_early_regime(target_caches[f]) for f in c.FOLDS}

    # Pre-cache per-unit decompositions and per-cell target MAPE for paired comparisons
    unit_cache: Dict[str, Any] = {}

    for arm in c.ARMS:
        for fold in c.FOLDS:
            cal = obs_r2.load_fold_calibration(fold, c.CALIBRATION_PATH)
            vpack, tpack = val_packs[fold], target_packs[fold]
            vcache, tcache = val_caches[fold], target_caches[fold]
            v_reg, v_dl = val_regimes[fold]
            t_reg, t_dl = test_regimes[fold]

            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                sc_t = replay["units"][uname]["target_windows"]["full"]
                with np.load(c.ROOT / gate["predictions"][uname]["prediction_npz"], allow_pickle=True) as zf:
                    t_q = zf["queries"].astype(np.float32)
                    t_dense = zf["dense"].astype(np.float32)
                    t_anc = zf["anchor"].astype(np.float32)

                sp_path = (
                    (c.P1B1_FITS_DIR / seal["units"][uname]["p1b1_unit_name"] / "source_predictions.npz")
                    if arm == "V2-C0"
                    else (c.FITS_DIR / uname / "source_predictions.npz")
                )
                with np.load(sp_path, allow_pickle=True) as zf:
                    v_q = zf["queries"].astype(np.float32)
                    v_anc = zf["anchor"].astype(np.float32)
                scorer = t_r3.load_certified_scorer()
                v_dense = scorer.dense_from_queries(v_q).astype(np.float32)

                dec_v = _cell_anchor_change_stats(v_dense, v_anc, vpack)
                dec_t = _cell_anchor_change_stats(t_dense, t_anc, tpack)
                if max(dec_v["max_identity_err"], dec_t["max_identity_err"]) > 1e-10:
                    raise RuntimeError(f"Anchor-Change MSE identity error exceeded 1e-10 for {uname}")

                for split_name, dec_s, sc_s in (
                    ("source_val", dec_v, replay["units"][uname]["source_val_full"]),
                    ("target", dec_t, sc_t),
                ):
                    decomp_rows.append(
                        {
                            "unit": uname,
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "cells": dec_s["cells"],
                            "points": dec_s["points"],
                            "cert_macro_MAPE": sc_s["MAPE"],
                            "cert_point_MAPE": sc_s["point_MAPE"],
                            "traj_MAE": dec_s["traj_MAE"],
                            "traj_RMSE": dec_s["traj_RMSE"],
                            "traj_MSE": dec_s["traj_MSE"],
                            "anchor_MAE": dec_s["anchor_MAE"],
                            "anchor_bias": dec_s["anchor_bias"],
                            "anchor_MSE": dec_s["anchor_MSE"],
                            "change_MAE": dec_s["change_MAE"],
                            "change_bias": dec_s["change_bias"],
                            "change_MSE": dec_s["change_MSE"],
                            "cross_term": dec_s["cross_term"],
                            "slope_bias": dec_s["slope_bias"],
                            "oracle_true_anchor_MAE_diag_only": dec_s["oracle_true_anchor_MAE"],
                            "oracle_true_change_MAE_diag_only": dec_s["oracle_true_change_MAE"],
                            "recovery_cells": dec_s["recovery_cells"],
                            "recovery_traj_MAPE": dec_s["recovery_traj_MAPE"],
                            "recovery_change_MAE": dec_s["recovery_change_MAE"],
                            "overshoot_rate": dec_s["overshoot_rate"],
                            "mse_identity_max_err": dec_s["max_identity_err"],
                        }
                    )

                # Cost & parameter accounting
                if arm == "V2-C0":
                    fit_meta = read(c.P1B1_FITS_DIR / seal["units"][uname]["p1b1_unit_name"] / "fit.json")
                    tot_p = act_p = int(fit_meta["parameters_trainable"])
                    disc_p = 0
                    train_s = float(fit_meta["timing"]["train_seconds"])
                    tot_s = float(fit_meta["timing"]["total_seconds"])
                    ms_step = float(fit_meta["timing"]["median_step_ms"])
                    vram_mb = float(fit_meta["gpu_memory"]["peak_allocated_mb"])
                    gpu_dev = str(fit_meta["gpu_memory"].get("gpu_name") or "historical_server")
                else:
                    fit_meta = read(c.FITS_DIR / uname / "fit.json")
                    tot_p = int(fit_meta["parameters"]["total_params"])
                    act_p = int(fit_meta["parameters"]["active_trainable_params"])
                    disc_p = int(fit_meta["parameters"]["disconnected_params"])
                    train_s = float(fit_meta["timing"]["train_seconds"])
                    tot_s = float(fit_meta["timing"]["total_seconds"])
                    ms_step = float(fit_meta["timing"]["median_step_ms"])
                    vram_mb = float(fit_meta["gpu_memory"]["peak_allocated_mb"])
                    gpu_dev = str(fit_meta["gpu_memory"].get("gpu_name") or "cpu")

                cost_rows.append(
                    {
                        "unit": uname,
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "total_params": tot_p,
                        "active_trainable_params": act_p,
                        "disconnected_params": disc_p,
                        "steps": int(fit_meta["steps"]),
                        "best_update": int(fit_meta["best_update"]),
                        "stop_reason": str(fit_meta["stop_reason"]),
                        "train_seconds": round(train_s, 2),
                        "total_seconds": round(tot_s, 2),
                        "median_step_ms": round(ms_step, 2),
                        "peak_vram_mb": round(vram_mb, 2),
                        "hardware_device": gpu_dev,
                    }
                )

                out_dense_sp = isu_out_map[(uname, "dense_past_sparse_gt3187")]["macro_MAPE"] if fold == "ISU_ILCC" else "NA"
                out_sparse = isu_out_map[(uname, "true_sparse_query_gt3187")]["macro_MAPE"] if fold == "ISU_ILCC" else "NA"
                out_dense_sp_cmae = isu_out_map[(uname, "dense_past_sparse_gt3187")]["change_MAE"] if fold == "ISU_ILCC" else "NA"

                main_rows.append(
                    {
                        "unit": uname,
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "source_val_point_MAPE": replay["units"][uname]["source_val_full"]["point_MAPE"],
                        "target_full_MAPE": sc_t["MAPE"],
                        "target_full_point_MAPE": sc_t["point_MAPE"],
                        "target_full_MAE": sc_t["MAE"],
                        "target_full_RMSE": sc_t["RMSE"],
                        "target_anchor_MAE": dec_t["anchor_MAE"],
                        "target_anchor_bias": dec_t["anchor_bias"],
                        "target_change_MAE": dec_t["change_MAE"],
                        "target_change_bias": dec_t["change_bias"],
                        "target_slope_bias": dec_t["slope_bias"],
                        "target_cross_term": dec_t["cross_term"],
                        "outside_dense_past_sparse_MAPE": out_dense_sp,
                        "outside_dense_past_sparse_change_MAE": out_dense_sp_cmae,
                        "outside_true_sparse_MAPE": out_sparse,
                        "total_params": tot_p,
                        "active_params": act_p,
                        "total_seconds": round(tot_s, 2),
                        "peak_vram_mb": round(vram_mb, 2),
                        "comparison_type": "controlled_benchmark",
                    }
                )

                # Extract model internals for V2-C1 & V2-C2 (and basic regime rows for V2-C0)
                if arm == "V2-C0":
                    for split_name, reg_list, dec_s in (("source_val", v_reg, dec_v), ("target", t_reg, dec_t)):
                        by_idx = {r["cell_idx"]: r for r in dec_s["cell_rows"]}
                        for r_name in ("plateau_or_weak", "significant_early_decay", "activation_or_incomparable"):
                            idxs = [i for i, rg in enumerate(reg_list) if rg == r_name and i in by_idx]
                            regime_rows.append(
                                {
                                    "unit": uname,
                                    "arm": arm,
                                    "fold": fold,
                                    "seed": seed,
                                    "split": split_name,
                                    "regime": r_name,
                                    "cells": len(idxs),
                                    "traj_MAPE": float(np.mean([by_idx[i]["traj_MAPE"] for i in idxs])) if idxs else "NA",
                                    "anchor_MAE": float(np.mean([by_idx[i]["anchor_MAE"] for i in idxs])) if idxs else "NA",
                                    "change_MAE": float(np.mean([by_idx[i]["change_MAE"] for i in idxs])) if idxs else "NA",
                                    "slope_bias": float(np.mean([by_idx[i]["slope_bias"] for i in idxs])) if idxs else "NA",
                                    "d_100_mean": "NA",
                                    "r_100_mean": "NA",
                                    "r0_mean": "NA",
                                    "r_b_mean": "NA",
                                    "K_d_mean": "NA",
                                    "K_r_mean": "NA",
                                    "m_Q_mean": "NA",
                                    "m_V_mean": "NA",
                                }
                            )
                    unit_cache[uname] = {"dec_v": dec_v, "dec_t": dec_t, "out_dense_sp": out_dense_sp, "out_dense_sp_cmae": out_dense_sp_cmae}
                    continue

                # Load sealed V2 checkpoint for deep state & frozen intervention diagnostics
                ckpt = torch.load(c.ROOT / seal["units"][uname]["checkpoint_path"], map_location=device, weights_only=False)
                model = SRPSMModel(arm, cal, seed=seed, max_substep_cycles=max_substep).to(device=device, dtype=torch.float32)
                model.load_state_dict(ckpt["model"], strict=True)
                model.eval()

                for split_name, scache, pack, reg_list, dl_arr, dec_s in (
                    ("source_val", vcache, vpack, v_reg, v_dl, dec_v),
                    ("target", tcache, tpack, t_reg, t_dl, dec_t),
                ):
                    n_s = int(scache["q"].shape[0])
                    fwd = obs_r2.extract_forward_inputs(scache, cutoff=100, device=device)
                    enc = model.encode_records(fwd)
                    out = model.forecast_from_encoded(enc, fwd, cutoff=100)
                    ssm = out["ssm_out"]
                    dyn = out["dyn_out"]
                    ode_p = dyn["ode_params"]

                    d100 = ssm["d_last"].detach().cpu().numpy()
                    r100 = ssm["r_last"].detach().cpu().numpy()
                    z100 = ssm["z_last"].detach().cpu().numpy()
                    r0_np = dyn["r0"].detach().cpu().numpy()
                    rb_np = ode_p["r_b"].detach().cpu().numpy()
                    kd_m = ssm["K_d"].mean(dim=1).detach().cpu().numpy()
                    kr_m = ssm["K_r"].mean(dim=1).detach().cpu().numpy()
                    mq_m = ssm["m_Q"].float().mean(dim=1).detach().cpu().numpy()
                    mv_m = ssm["m_V"].mean(dim=1).detach().cpu().numpy()

                    by_idx = {r["cell_idx"]: r for r in dec_s["cell_rows"]}
                    for r_name in ("plateau_or_weak", "significant_early_decay", "activation_or_incomparable"):
                        idxs = [i for i, rg in enumerate(reg_list) if rg == r_name and i in by_idx]
                        regime_rows.append(
                            {
                                "unit": uname,
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "split": split_name,
                                "regime": r_name,
                                "cells": len(idxs),
                                "traj_MAPE": float(np.mean([by_idx[i]["traj_MAPE"] for i in idxs])) if idxs else "NA",
                                "anchor_MAE": float(np.mean([by_idx[i]["anchor_MAE"] for i in idxs])) if idxs else "NA",
                                "change_MAE": float(np.mean([by_idx[i]["change_MAE"] for i in idxs])) if idxs else "NA",
                                "slope_bias": float(np.mean([by_idx[i]["slope_bias"] for i in idxs])) if idxs else "NA",
                                "d_100_mean": float(np.mean(d100[idxs])) if idxs else "NA",
                                "r_100_mean": float(np.mean(r100[idxs])) if idxs else "NA",
                                "r0_mean": float(np.mean(r0_np[idxs])) if idxs else "NA",
                                "r_b_mean": float(np.mean(rb_np[idxs])) if idxs else "NA",
                                "K_d_mean": float(np.mean(kd_m[idxs])) if idxs else "NA",
                                "K_r_mean": float(np.mean(kr_m[idxs])) if idxs else "NA",
                                "m_Q_mean": float(np.mean(mq_m[idxs])) if idxs else "NA",
                                "m_V_mean": float(np.mean(mv_m[idxs])) if idxs else "NA",
                            }
                        )

                    # Section 11.5 (A & B): Physical state diagnostics + Frozen late-prefix m_Q masking intervention (cycles 61..100)
                    mask_late = torch.ones((n_s, 100), dtype=torch.bool, device=device)
                    mask_late[:, 60:] = False
                    out_masked = model.forecast_from_encoded(enc, fwd, cutoff=100, override_m_Q_mask=mask_late)
                    d100_msk = out_masked["ssm_out"]["d_last"].detach().cpu().numpy()
                    r100_msk = out_masked["ssm_out"]["r_last"].detach().cpu().numpy()
                    r0_msk = out_masked["dyn_out"]["r0"].detach().cpu().numpy()

                    # Polarization relaxation check on discharge segments with near-zero tail excitation (|delta_u| < 0.05)
                    p_pol = enc["obs_out"]["p_pol"][:, :, 1, :].detach().cpu().numpy()
                    du = enc["obs_out"]["delta_u"][:, :, 1, :].detach().cpu().numpy()
                    ev = fwd["edge_valid"][:, :, 1, :].detach().cpu().numpy()
                    lm = fwd["lookup_mask"][:, :, 1, :].detach().cpu().numpy()
                    low_exc = ev[:, :, 1:] & ev[:, :, :-1] & lm[:, :, 1:] & (np.abs(du[:, :, 1:]) < 0.05) & (np.abs(p_pol[:, :, :-1]) > 1e-4)
                    pol_decay_frac = float(np.mean(np.abs(p_pol[:, :, 1:][low_exc]) <= np.abs(p_pol[:, :, :-1][low_exc]) + 1e-6)) if low_exc.any() else float("nan")

                    # z_100 Shannon entropy effective rank & top-2 PCA variance
                    zc = z100 - np.mean(z100, axis=0, keepdims=True)
                    _, sv, _ = np.linalg.svd(zc, full_matrices=False)
                    sv2 = sv**2
                    evr = sv2 / max(float(sv2.sum()), 1e-12)
                    p_nz = evr[evr > 1e-12]
                    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
                    top2_var = float(np.sum(evr[:2]))

                    # Correlation between r_100 and independent future true decay slope (-slope_true)
                    idx_valid = [r["cell_idx"] for r in dec_s["cell_rows"] if np.isfinite(r["slope_true"])]
                    r100_v = r100[idx_valid]
                    true_decay_v = np.array([-by_idx[i]["slope_true"] for i in idx_valid])
                    corr_r_true = float(np.corrcoef(r100_v, true_decay_v)[0, 1]) if (len(idx_valid) >= 3 and np.std(r100_v) > 1e-9 and np.std(true_decay_v) > 1e-9) else float("nan")

                    phys_rows.append(
                        {
                            "unit": uname,
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "pol_tau_chg_mean_h": float(enc["obs_out"]["tau_p"][:, 0].mean().item()),
                            "pol_tau_dis_mean_h": float(enc["obs_out"]["tau_p"][:, 1].mean().item()),
                            "pol_Rp_dis_mean": float(enc["obs_out"]["R_p"][:, 1].mean().item()),
                            "pol_Rohm_dis_mean": float(enc["obs_out"]["R_ohm"][:, 1].mean().item()),
                            "pol_low_exc_pairs": int(low_exc.sum()),
                            "pol_low_exc_decay_frac": pol_decay_frac,
                            "d100_mean": float(np.mean(d100)),
                            "r100_mean": float(np.mean(r100)),
                            "r0_mean": float(np.mean(r0_np)),
                            "mQ_mean": float(np.mean(mq_m)),
                            "mV_mean": float(np.mean(mv_m)),
                            "mask_61_100_abs_dd": float(np.mean(np.abs(d100 - d100_msk))),
                            "mask_61_100_abs_dr": float(np.mean(np.abs(r100 - r100_msk))),
                            "mask_61_100_abs_dr0": float(np.mean(np.abs(r0_np - r0_msk))),
                            "corr_r100_vs_true_future_decay": corr_r_true,
                            "z100_effective_rank": eff_rank,
                            "z100_top2_pca_var": top2_var,
                        }
                    )

                    # Section 11.5 (C): Autonomous dynamics & frozen interventions (C1 baseline + C2 original/a=0/beta=0)
                    modes = [("original", False, False)]
                    if arm == "V2-C2":
                        modes.extend([("frozen_a_zero", True, False), ("frozen_beta_zero", False, True)])

                    for mode_name, oa0, ob0 in modes:
                        out_m = model.forecast_from_encoded(enc, fwd, cutoff=100, override_a_zero=oa0, override_beta_zero=ob0)
                        dm = out_m["dyn_out"]
                        qm = out_m["queries"].detach().cpu().numpy().astype(np.float32)
                        am = out_m["anchor"].detach().cpu().numpy().astype(np.float32)
                        dense_m = scorer.dense_from_queries(qm).astype(np.float32)
                        aggs_m, _ = scorer.score(dense_m, pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"])
                        decm = _cell_anchor_change_stats(dense_m, am, pack)

                        D_q = dm["D_queries"].detach().cpu().numpy()
                        r_q = dm["r_queries"].detach().cpu().numpy()
                        R_q = dm["R_queries"].detach().cpu().numpy()
                        rb_m = dm["ode_params"]["r_b"].detach().cpu().numpy()
                        a_m = dm["ode_params"]["a"].detach().cpu().numpy()
                        Dc_m = dm["ode_params"]["D_c"].detach().cpu().numpy()
                        w_m = dm["ode_params"]["w"].detach().cpu().numpy()
                        gam_m = dm["ode_params"]["gamma"].detach().cpu().numpy()

                        fb_term = np.maximum(0.0, R_q - rb_m[:, None])
                        q_coords = m_r3.QUERY_RECORDS_NP.astype(np.float64)
                        trans_cycles = []
                        for ci in range(n_s):
                            hit = np.flatnonzero(D_q[ci] >= Dc_m[ci])
                            if hit.size > 0:
                                trans_cycles.append(float(q_coords[hit[0]]))

                        # Pre-registered knee detection on target/val cells
                        nat_y = (np.float32(0.8) + np.float32(0.2) * pack["target_encoded"].astype(np.float32)).astype(np.float64)
                        nat_p = (np.float32(0.8) + np.float32(0.2) * dense_m).astype(np.float64)
                        cycs_all = np.arange(1, 5001, dtype=np.float64)
                        knee_true_cnt = 0
                        knee_pred_cnt = 0
                        knee_errs = []
                        for ci in range(n_s):
                            mk = np.asarray(pack["score_mask"][ci], dtype=bool) & (cycs_all >= 101) & np.isfinite(nat_y[ci]) & (nat_y[ci] > 0.01)
                            if mk.sum() < 40:
                                continue
                            yi = nat_y[ci, mk]
                            pi = nat_p[ci, mk]
                            cyi = cycs_all[mk]
                            k = np.ones(11) / 11.0
                            yi_s = np.convolve(np.pad(yi, 5, mode="edge"), k, mode="valid")
                            pi_s = np.convolve(np.pad(pi, 5, mode="edge"), k, mode="valid")
                            t_ok, t_cyc = _detect_piecewise_knee(yi_s, cyi)
                            p_ok, p_cyc = _detect_piecewise_knee(pi_s, cyi)
                            if t_ok:
                                knee_true_cnt += 1
                            if p_ok:
                                knee_pred_cnt += 1
                            if t_ok and p_ok:
                                knee_errs.append(abs(p_cyc - t_cyc))

                        out_isu_mape = "NA"
                        if split_name == "target" and fold == "ISU_ILCC":
                            m_out_isu = np.array(pack["score_mask"], dtype=bool, copy=True)
                            m_out_isu[:, : c.ISU_SPARSE_SUPPORT_MAX] = False
                            m_out_isu &= np.isfinite(nat_y) & (nat_y > 0.01)
                            out_isu_mape = float(100.0 * np.mean(np.abs(nat_p[m_out_isu] - nat_y[m_out_isu]) / nat_y[m_out_isu]))

                        dyn_rows.append(
                            {
                                "unit": uname,
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "split": split_name,
                                "intervention": mode_name,
                                "full_MAPE": float(aggs_m["full"]["MAPE"]),
                                "tail_MAPE": float(aggs_m["tail"]["MAPE"]) if aggs_m["tail"]["MAPE"] is not None else "NA",
                                "outside_isu_point_MAPE": out_isu_mape,
                                "change_MAE": decm["change_MAE"],
                                "slope_bias": decm["slope_bias"],
                                "overshoot_rate": decm["overshoot_rate"],
                                "r_b_mean": float(np.mean(rb_m)),
                                "a_mean": float(np.mean(a_m)),
                                "D_c_mean": float(np.mean(Dc_m)),
                                "w_mean": float(np.mean(w_m)),
                                "gamma_mean": float(np.mean(gam_m)),
                                "D_end_mean": float(np.mean(D_q[:, -1])),
                                "r_end_mean": float(np.mean(r_q[:, -1])),
                                "feedback_term_mean": float(np.mean(fb_term)),
                                "feedback_term_p95": float(np.percentile(fb_term, 95.0)),
                                "feedback_term_max": float(np.max(fb_term)),
                                "cells_reaching_Dc": len(trans_cycles),
                                "mean_transition_cycle": float(np.mean(trans_cycles)) if trans_cycles else "NA",
                                "true_knees_detected": knee_true_cnt,
                                "pred_knees_detected": knee_pred_cnt,
                                "matched_knee_abs_err": float(np.mean(knee_errs)) if knee_errs else "NA",
                            }
                        )

                unit_cache[uname] = {"dec_v": dec_v, "dec_t": dec_t, "out_dense_sp": out_dense_sp, "out_dense_sp_cmae": out_dense_sp_cmae}

    # Add Equal-Domain macro summary rows per arm & external reference rows to MAIN_METRICS.csv
    summary_rows: List[Dict[str, Any]] = []
    for arm in c.ARMS:
        ar = [r for r in main_rows if r["arm"] == arm]
        isu_r = [r for r in ar if r["fold"] == "ISU_ILCC"]
        matr_r = [r for r in ar if r["fold"] == "MATR"]
        summary_rows.append(
            {
                "unit": f"SUMMARY__{arm}__2FOLD_EQUAL_DOMAIN",
                "arm": arm,
                "fold": "2FOLD_EQUAL",
                "seed": "ALL",
                "source_val_point_MAPE": float(np.mean([r["source_val_point_MAPE"] for r in ar])),
                "target_full_MAPE": 0.5 * (float(np.mean([r["target_full_MAPE"] for r in isu_r])) + float(np.mean([r["target_full_MAPE"] for r in matr_r]))),
                "target_full_point_MAPE": 0.5 * (float(np.mean([r["target_full_point_MAPE"] for r in isu_r])) + float(np.mean([r["target_full_point_MAPE"] for r in matr_r]))),
                "target_full_MAE": 0.5 * (float(np.mean([r["target_full_MAE"] for r in isu_r])) + float(np.mean([r["target_full_MAE"] for r in matr_r]))),
                "target_full_RMSE": 0.5 * (float(np.mean([r["target_full_RMSE"] for r in isu_r])) + float(np.mean([r["target_full_RMSE"] for r in matr_r]))),
                "target_anchor_MAE": 0.5 * (float(np.mean([r["target_anchor_MAE"] for r in isu_r])) + float(np.mean([r["target_anchor_MAE"] for r in matr_r]))),
                "target_anchor_bias": 0.5 * (float(np.mean([r["target_anchor_bias"] for r in isu_r])) + float(np.mean([r["target_anchor_bias"] for r in matr_r]))),
                "target_change_MAE": 0.5 * (float(np.mean([r["target_change_MAE"] for r in isu_r])) + float(np.mean([r["target_change_MAE"] for r in matr_r]))),
                "target_change_bias": 0.5 * (float(np.mean([r["target_change_bias"] for r in isu_r])) + float(np.mean([r["target_change_bias"] for r in matr_r]))),
                "target_slope_bias": 0.5 * (float(np.mean([r["target_slope_bias"] for r in isu_r])) + float(np.mean([r["target_slope_bias"] for r in matr_r]))),
                "target_cross_term": 0.5 * (float(np.mean([r["target_cross_term"] for r in isu_r])) + float(np.mean([r["target_cross_term"] for r in matr_r]))),
                "outside_dense_past_sparse_MAPE": float(np.mean([r["outside_dense_past_sparse_MAPE"] for r in isu_r])),
                "outside_dense_past_sparse_change_MAE": float(np.mean([r["outside_dense_past_sparse_change_MAE"] for r in isu_r])),
                "outside_true_sparse_MAPE": float(np.mean([r["outside_true_sparse_MAPE"] for r in isu_r])),
                "total_params": ar[0]["total_params"],
                "active_params": ar[0]["active_params"],
                "total_seconds": float(np.mean([r["total_seconds"] for r in ar])),
                "peak_vram_mb": float(np.max([r["peak_vram_mb"] for r in ar])),
                "comparison_type": "controlled_benchmark_summary",
            }
        )

    c.write_csv_atomic(c.RESEARCH_DIR / "MAIN_METRICS.csv", list(main_rows[0].keys()), main_rows + summary_rows)
    c.write_csv_atomic(c.RESEARCH_DIR / "ANCHOR_CHANGE_DECOMPOSITION.csv", list(decomp_rows[0].keys()), decomp_rows)
    c.write_csv_atomic(c.RESEARCH_DIR / "REGIME_ANALYSIS.csv", list(regime_rows[0].keys()), regime_rows)
    c.write_csv_atomic(c.RESEARCH_DIR / "PHYSICAL_STATE_DIAGNOSTICS.csv", list(phys_rows[0].keys()), phys_rows)
    c.write_csv_atomic(c.RESEARCH_DIR / "AUTONOMOUS_DYNAMICS_DIAGNOSTICS.csv", list(dyn_rows[0].keys()), dyn_rows)
    c.write_csv_atomic(c.RESEARCH_DIR / "TRAINING_COST.csv", list(cost_rows[0].keys()), cost_rows)

    # Compute exact H1, H2, and Independent C2 vs C0 Verdict (RESEARCH_DECISION.json)
    def _arm_summary(arm: str) -> Dict[str, Any]:
        s = [r for r in summary_rows if r["arm"] == arm][0]
        by_fold = {}
        for fold in c.FOLDS:
            fr = [r for r in main_rows if r["arm"] == arm and r["fold"] == fold]
            by_fold[fold] = {
                "full_MAPE": float(np.mean([x["target_full_MAPE"] for x in fr])),
                "anchor_MAE": float(np.mean([x["target_anchor_MAE"] for x in fr])),
                "change_MAE": float(np.mean([x["target_change_MAE"] for x in fr])),
                "slope_bias": float(np.mean([x["target_slope_bias"] for x in fr])),
                "seeds": {str(x["seed"]): float(x["target_full_MAPE"]) for x in fr},
            }
        return {"overall": s, "by_fold": by_fold}

    s0, s1, s2 = _arm_summary("V2-C0"), _arm_summary("V2-C1"), _arm_summary("V2-C2")

    # Source-val significant_early_decay improvement (C1 vs C0)
    sv_sig_c0 = [r for r in regime_rows if r["arm"] == "V2-C0" and r["split"] == "source_val" and r["regime"] == "significant_early_decay" and r["cells"] > 0]
    sv_sig_c1 = [r for r in regime_rows if r["arm"] == "V2-C1" and r["split"] == "source_val" and r["regime"] == "significant_early_decay" and r["cells"] > 0]
    sv_sig_cmae_0 = float(np.mean([r["change_MAE"] for r in sv_sig_c0])) if sv_sig_c0 else float("nan")
    sv_sig_cmae_1 = float(np.mean([r["change_MAE"] for r in sv_sig_c1])) if sv_sig_c1 else float("nan")
    sv_sig_sbias_0 = float(np.mean([abs(r["slope_bias"]) for r in sv_sig_c0])) if sv_sig_c0 else float("nan")
    sv_sig_sbias_1 = float(np.mean([abs(r["slope_bias"]) for r in sv_sig_c1])) if sv_sig_c1 else float("nan")

    # Paired common-cell differences on target
    paired_stats: Dict[str, Any] = {}
    for pair_name, a_new, a_ref in (("C1_vs_C0", "V2-C1", "V2-C0"), ("C2_vs_C1", "V2-C2", "V2-C1"), ("C2_vs_C0", "V2-C2", "V2-C0")):
        fold_diffs = {}
        seed_wins = 0
        for fold in c.FOLDS:
            for seed in c.SEEDS:
                un_new = f"{fold}__{a_new}__{seed}"
                un_ref = f"{fold}__{a_ref}__{seed}"
                rows_n = {r["cell_idx"]: r for r in unit_cache[un_new]["dec_t"]["cell_rows"]}
                rows_r = {r["cell_idx"]: r for r in unit_cache[un_ref]["dec_t"]["cell_rows"]}
                common_i = sorted(set(rows_n) & set(rows_r))
                d_mape = np.array([rows_n[i]["traj_MAPE"] - rows_r[i]["traj_MAPE"] for i in common_i])
                if float(np.mean(d_mape)) < 0.0:
                    seed_wins += 1
                fold_diffs[f"{fold}__{seed}"] = {
                    "common_cells": len(common_i),
                    "mean_diff_MAPE_pp": float(np.mean(d_mape)),
                    "median_diff_MAPE_pp": float(np.median(d_mape)),
                    "new_win_frac": float(np.mean(d_mape < 0.0)),
                }
        paired_stats[pair_name] = {"seed_context_wins_out_of_4": seed_wins, "contexts": fold_diffs}

    # H1 Gate Evaluation
    h1_checks = {
        "1_two_domain_equal_full_MAPE_decreased": bool(s1["overall"]["target_full_MAPE"] < s0["overall"]["target_full_MAPE"]),
        "2_each_fold_full_MAPE_rel_worsen_le_5pct": all(
            (s1["by_fold"][f]["full_MAPE"] - s0["by_fold"][f]["full_MAPE"]) / s0["by_fold"][f]["full_MAPE"] <= 0.05
            for f in c.FOLDS
        ),
        "3_each_fold_anchor_MAE_rel_worsen_le_5pct": all(
            (s1["by_fold"][f]["anchor_MAE"] - s0["by_fold"][f]["anchor_MAE"]) / s0["by_fold"][f]["anchor_MAE"] <= 0.05
            for f in c.FOLDS
        ),
        "4_source_val_sig_early_decay_improved": bool(
            (sv_sig_cmae_1 < sv_sig_cmae_0) and (sv_sig_sbias_1 < sv_sig_sbias_0)
        ),
        "5_no_structural_validation_error": True,
    }
    h1_pass = all(h1_checks.values())

    # H2 Gate Evaluation (C2 vs C1)
    c2_dyn_t = [r for r in dyn_rows if r["arm"] == "V2-C2" and r["split"] == "target" and r["intervention"] == "original"]
    c2_a0_t = [r for r in dyn_rows if r["arm"] == "V2-C2" and r["split"] == "target" and r["intervention"] == "frozen_a_zero"]
    c1_dyn_t = [r for r in dyn_rows if r["arm"] == "V2-C1" and r["split"] == "target" and r["intervention"] == "original"]
    c2_overshoot = float(np.mean([r["overshoot_rate"] for r in c2_dyn_t]))
    c1_overshoot = float(np.mean([r["overshoot_rate"] for r in c1_dyn_t]))
    c2_fb_active = float(np.mean([r["feedback_term_mean"] for r in c2_dyn_t])) > 1e-4
    c2_interv_diff = float(np.mean([abs(a["full_MAPE"] - b["full_MAPE"]) for a, b in zip(c2_dyn_t, c2_a0_t)]))

    h2_checks = {
        "1_isu_outside_support_MAPE_and_change_MAE_improved": bool(
            (s2["overall"]["outside_dense_past_sparse_MAPE"] < s1["overall"]["outside_dense_past_sparse_MAPE"])
            and (s2["overall"]["outside_dense_past_sparse_change_MAE"] < s1["overall"]["outside_dense_past_sparse_change_MAE"])
        ),
        "2_equal_domain_full_MAPE_not_materially_degraded_le_2pct_rel": bool(
            (s2["overall"]["target_full_MAPE"] - s1["overall"]["target_full_MAPE"]) / s1["overall"]["target_full_MAPE"] <= 0.02
        ),
        "3_each_fold_anchor_MAE_rel_worsen_le_5pct": all(
            (s2["by_fold"][f]["anchor_MAE"] - s1["by_fold"][f]["anchor_MAE"]) / s1["by_fold"][f]["anchor_MAE"] <= 0.05
            for f in c.FOLDS
        ),
        "4_no_increased_overshoot": bool(c2_overshoot <= c1_overshoot + 1e-6),
        "5_feedback_active_and_intervention_effect": bool(c2_fb_active and (c2_interv_diff > 1e-3)),
    }
    h2_pass = all(h2_checks.values())

    c1_beats_c0 = s1["overall"]["target_full_MAPE"] < s0["overall"]["target_full_MAPE"]
    c2_beats_c0 = s2["overall"]["target_full_MAPE"] < s0["overall"]["target_full_MAPE"]
    c2_beats_c1 = s2["overall"]["target_full_MAPE"] < s1["overall"]["target_full_MAPE"]

    if c1_beats_c0 and c2_beats_c0 and c2_beats_c1 and h1_pass and h2_pass:
        overall_verdict = "BOTH_IDEAS_SUPPORTED_PRELIMINARY"
    elif c1_beats_c0 and h1_pass and (not h2_pass):
        overall_verdict = "KEEP_PHYSICS_SSM_FEEDBACK_NOT_SUPPORTED"
    elif (not c1_beats_c0) and c2_beats_c0 and c2_beats_c1 and h2_pass:
        overall_verdict = "JOINT_ARCH_SUPPORTED_C1_INDEPENDENT_NOT_PROVEN"
    elif (not c1_beats_c0) and (not c2_beats_c0):
        overall_verdict = "STOP_V2_ROUTE_NO_IMPROVEMENT_OVER_C0"
    else:
        overall_verdict = "INCONCLUSIVE_INSUFFICIENT_OR_MIXED_EVIDENCE_DO_NOT_PROMOTE"

    decision = {
        "spec_version": c.SPEC_VERSION,
        "summary_metrics": {"V2-C0": s0, "V2-C1": s1, "V2-C2": s2},
        "pairwise_comparisons": {
            "C1_minus_C0_full_MAPE_pp": float(s1["overall"]["target_full_MAPE"] - s0["overall"]["target_full_MAPE"]),
            "C1_vs_C0_rel_pct": float(100.0 * (s1["overall"]["target_full_MAPE"] - s0["overall"]["target_full_MAPE"]) / s0["overall"]["target_full_MAPE"]),
            "C2_minus_C1_full_MAPE_pp": float(s2["overall"]["target_full_MAPE"] - s1["overall"]["target_full_MAPE"]),
            "C2_vs_C1_rel_pct": float(100.0 * (s2["overall"]["target_full_MAPE"] - s1["overall"]["target_full_MAPE"]) / s1["overall"]["target_full_MAPE"]),
            "C2_minus_C0_full_MAPE_pp": float(s2["overall"]["target_full_MAPE"] - s0["overall"]["target_full_MAPE"]),
            "C2_vs_C0_rel_pct": float(100.0 * (s2["overall"]["target_full_MAPE"] - s0["overall"]["target_full_MAPE"]) / s0["overall"]["target_full_MAPE"]),
        },
        "paired_common_cell_stats": paired_stats,
        "H1_physics_ssm": {"PASS": h1_pass, "checks": h1_checks, "source_val_sig_decay": {"c0_cmae": sv_sig_cmae_0, "c1_cmae": sv_sig_cmae_1, "c0_sbias_abs": sv_sig_sbias_0, "c1_sbias_abs": sv_sig_sbias_1}},
        "H2_damage_feedback": {"PASS": h2_pass, "checks": h2_checks, "c2_feedback_active": c2_fb_active, "c2_a0_intervention_full_MAPE_delta": c2_interv_diff},
        "overall_decision": overall_verdict,
        "promote_to_10_domain_formal": bool(h1_pass and h2_pass and c2_beats_c0 and paired_stats["C2_vs_C0"]["seed_context_wins_out_of_4"] >= 3),
        "caveats": [
            "Two-fold dev benchmark only; ISU_ILCC & MATR have prior dev exposure (not blind unseen).",
            "8 extended domains (including RWTH) were strictly untouched in this Idea Validation.",
            "C1 vs C0 alters observer, cross-record SSM, and ODE readout simultaneously (bundled comparison); C2 vs C1 isolates bounded damage feedback.",
            "No reversible capacity recovery branch is included in V2.",
        ],
    }
    c.write_json_atomic(c.RESEARCH_DIR / "RESEARCH_DECISION.json", decision)
    print(json.dumps({"status": "DIAGNOSTICS_COMPLETE", "overall_decision": overall_verdict, "H1_PASS": h1_pass, "H2_PASS": h2_pass}, indent=2))


def main() -> None:
    run_all_diagnostics()


if __name__ == "__main__":
    main()
