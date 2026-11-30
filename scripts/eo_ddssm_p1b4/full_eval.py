"""Post-seal full evaluation, decomposition, per-domain audit, dynamics/rate diagnostics, and Architecture Freeze decision for P1-B4."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_p1b import p1b2_diagnosis as b2
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha

from . import runner as b4_r

RESEARCH_DIR = b4_r.RESEARCH_DIR
FITS_DIR = b4_r.FITS_DIR
MANIFEST_PATH = b4_r.MANIFEST_PATH
SEAL_PATH = b4_r.SEAL_PATH
LOCK_PATH = b4_r.LOCK_PATH

GRID_CYCLES_ISU = (500, 680, 741, 1500, 2000, 3187, 5000)
GRID_CYCLES_MATR = (500, 911, 972, 1500, 2000, 3187, 5000)


def _linear_cka_np(x: np.ndarray, y: np.ndarray) -> float:
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.astype(np.float64).mean(axis=0, keepdims=True)
    gram = xc.T @ yc
    num = float(np.sum(gram * gram))
    den_x = float(np.sum((xc.T @ xc) ** 2))
    den_y = float(np.sum((yc.T @ yc) ** 2))
    if den_x <= 0.0 or den_y <= 0.0:
        return 0.0
    return float(num / np.sqrt(den_x * den_y))


def _ols_slope_per_1k(cycles_arr: np.ndarray, y_arr: np.ndarray) -> float:
    if len(cycles_arr) < 2:
        return float("nan")
    t = cycles_arr.astype(np.float64) / 1000.0
    dt = t - t.mean()
    denom = float(np.dot(dt, dt))
    if denom <= 1e-12:
        return float("nan")
    dy = y_arr.astype(np.float64) - float(np.mean(y_arr))
    return float(np.dot(dt, dy) / denom)


def _delta_native_at_t(model: r_mod.P1BAsymmetricModel, h0: torch.Tensor, a0: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
    if model.dynamics_mode == "krh_no_knee":
        assert model.krh is not None
        return model.krh.native_delta(h0, a0, t_vals)
    return 0.2 * r_mod.head_delta_at_t(model.core.head, h0, a0, t_vals, time_mode=model.time_mode)


def _per_cell_derivative_native(model: r_mod.P1BAsymmetricModel, h0: torch.Tensor, a0: torch.Tensor, t_1d: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    b_size = int(h0.shape[0])
    g_size = int(t_1d.numel())
    t_mat = t_1d.view(1, g_size).expand(b_size, g_size).clone().detach().requires_grad_(model.dynamics_mode != "krh_no_knee")
    if model.dynamics_mode == "krh_no_knee":
        assert model.krh is not None
        with torch.no_grad():
            d_nat = model.krh.native_delta(h0, a0, t_mat)
            der_nat = model.krh.native_derivative(h0, a0, t_mat)
        return d_nat.cpu().numpy().astype(np.float64), der_nat.cpu().numpy().astype(np.float64)
    d_nat = _delta_native_at_t(model, h0.detach(), a0.detach(), t_mat)
    der_nat = torch.autograd.grad(d_nat.sum(), t_mat, create_graph=False)[0]
    return d_nat.detach().cpu().numpy().astype(np.float64), der_nat.detach().cpu().numpy().astype(np.float64)


def _predict_with_latents(model: r_mod.P1BAsymmetricModel, clean: Mapping[str, np.ndarray], device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    n = int(clean["q"].shape[0])
    ql, al, a0l, a1l, h0l, h1l = [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, n, t_r3.MICROBATCH):
            e = min(s + t_r3.MICROBATCH, n)
            fi = m_r3.extract_arm_forward_inputs(clean, "M10", slice(s, e), cutoff=100, device=device)
            out = model(fi, cutoff=100, return_diagnostics=True)
            ql.append(out["queries"].detach().cpu().numpy().astype(np.float32))
            al.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
            a0l.append(out["a0"].detach().cpu().numpy().astype(np.float32))
            a1l.append(out["a1"].detach().cpu().numpy().astype(np.float32))
            h0l.append(out["H0"].detach().cpu().numpy().astype(np.float32))
            h1l.append(out["H1"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(ql, axis=0),
        "anchor": np.concatenate(al, axis=0),
        "a0": np.concatenate(a0l, axis=0),
        "a1": np.concatenate(a1l, axis=0),
        "H0": np.concatenate(h0l, axis=0),
        "H1": np.concatenate(h1l, axis=0),
    }


def _export_training_tables(seal: Mapping[str, Any]) -> None:
    cost_rows: List[Dict[str, Any]] = []
    hist_rows: List[Dict[str, Any]] = []
    for unit in b4_r.units():
        uname = str(unit["name"])
        fdir = FITS_DIR / uname
        rec = read(fdir / "fit.json")
        hist = read(fdir / "history.json")
        if rec.get("status") != "COMPLETE" or sha(fdir / "selected.pt") != rec["selected_checkpoint_sha256"]:
            raise RuntimeError(f"Checksum/status verification failed for {uname}")
        if sha(fdir / "selected.pt") != seal["units"][uname]["selected_checkpoint_sha256"]:
            raise RuntimeError(f"Sealed checkpoint mismatch for {uname}")
        sd_params = int(rec["parameters_trainable"])
        unused_qmlp = 10817 if unit["arm"] == "B4-C2" else 0
        active_params = sd_params - unused_qmlp
        gnorms = [float(r["grad_norm"]) for r in hist]
        cost_rows.append(
            {
                "unit": uname,
                "fold": unit["fold"],
                "arm": unit["arm"],
                "seed": int(unit["seed"]),
                "time_mode": unit["time_mode"],
                "dynamics_mode": unit["dynamics_mode"],
                "steps": int(rec["steps"]),
                "best_update": int(rec["best_update"]),
                "stop_reason": str(rec["stop_reason"]),
                "select_MAPE": float(rec["select_MAPE"]),
                "select_macro_MAPE": float(rec["select_macro_MAPE"]),
                "parameters_state_dict": sd_params,
                "parameters_active": active_params,
                "parameters_unused_query_mlp": unused_qmlp,
                "val_points_mean_grad_norm": float(np.mean(gnorms)),
                "val_points_max_grad_norm": float(np.max(gnorms)),
                "train_seconds": float(rec["timing"]["train_seconds"]),
                "val_seconds": float(rec["timing"]["val_seconds"]),
                "total_seconds": float(rec["timing"]["total_seconds"]),
                "peak_allocated_mb": float(rec["peak_allocated_mb"]),
                "selected_checkpoint_sha256": str(rec["selected_checkpoint_sha256"]),
                "target_reads": int(rec["target_reads"]),
                "source_val_reads": int(rec["source_val_reads"]),
            }
        )
        for hrow in hist:
            hist_rows.append(
                {
                    "unit": uname,
                    "fold": unit["fold"],
                    "arm": unit["arm"],
                    "seed": int(unit["seed"]),
                    "update": int(hrow["update"]),
                    "select_MAPE": float(hrow["select_MAPE"]),
                    "select_macro_MAPE": float(hrow["select_macro_MAPE"]),
                    "best_update": int(hrow["best_update"]),
                    "best_MAPE": float(hrow["best_MAPE"]),
                    "no_improve": int(hrow["no_improve"]),
                    "samples": int(hrow["samples"]),
                    "grad_norm": float(hrow["grad_norm"]),
                    "loss_total": float(hrow["loss_total"]),
                    "train_seconds": float(hrow["train_seconds"]),
                    "val_seconds": float(hrow["val_seconds"]),
                }
            )
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_TRAINING_COST.csv", list(cost_rows[0]), cost_rows)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_TRAINING_HISTORY.csv", list(hist_rows[0]), hist_rows)


def _aggregate_window_records(cell_recs: Sequence[Mapping[str, Any]], masks: np.ndarray, native_pred: np.ndarray, native_true: np.ndarray, pred_enc: np.ndarray, eval_pack: Mapping[str, Any]) -> Dict[str, Any]:
    # Trajectory metrics over all valid points in window across cells
    rel = np.abs(native_pred - native_true) / np.maximum(np.abs(native_true), 1e-8) * 100.0
    err = native_pred - native_true
    traj_cells = [r for r in cell_recs if np.isfinite(r["MAPE"])]
    decomp_cells = [r for r in cell_recs if np.isfinite(r["MAPE"]) and np.isfinite(r["anchor_MAE"])]
    if not traj_cells:
        return {
            "cells_traj": 0,
            "cells_decomp": 0,
            "points": 0,
            "MAPE_point": float("nan"),
            "MAPE_cell": float("nan"),
            "MAE_cell": float("nan"),
            "RMSE_cell": float("nan"),
            "bias_cell": float("nan"),
            "traj_MSE": float("nan"),
            "anchor_MAPE": float("nan"),
            "anchor_MAE": float("nan"),
            "anchor_bias": float("nan"),
            "anchor_MSE": float("nan"),
            "change_MAE": float("nan"),
            "change_bias": float("nan"),
            "change_MSE": float("nan"),
            "cross_term": float("nan"),
            "neg_cross_cells": 0,
            "mse_decomp_gap": float("nan"),
            "true_rate_ols": float("nan"),
            "pred_rate_ols": float("nan"),
            "rate_bias_ols": float("nan"),
            "rate_abs_err_ols": float("nan"),
            "frac_rate_overshoot_lt_m0p02": float("nan"),
        }
    mape_point = float(rel[masks].mean())
    traj_mse = float(np.mean([r["traj_MSE"] for r in decomp_cells]))
    anchor_mse = float(np.mean([r["anchor_MSE"] for r in decomp_cells]))
    change_mse = float(np.mean([r["change_MSE"] for r in decomp_cells]))
    cross_term = float(np.mean([r["cross_term"] for r in decomp_cells]))
    rate_cells = [r for r in traj_cells if np.isfinite(r["rate_bias_ols"])]
    return {
        "cells_traj": int(len(traj_cells)),
        "cells_decomp": int(len(decomp_cells)),
        "points": int(masks.sum()),
        "MAPE_point": mape_point,
        "MAPE_cell": float(np.mean([r["MAPE"] for r in traj_cells])),
        "MAE_cell": float(np.mean([r["MAE"] for r in traj_cells])),
        "RMSE_cell": float(np.sqrt(np.mean([r["traj_MSE"] for r in traj_cells]))),
        "bias_cell": float(np.mean([r["bias"] for r in traj_cells])),
        "traj_MSE": traj_mse,
        "anchor_MAPE": float(np.mean([r["anchor_MAPE"] for r in decomp_cells])),
        "anchor_MAE": float(np.mean([r["anchor_MAE"] for r in decomp_cells])),
        "anchor_bias": float(np.mean([r["anchor_bias"] for r in decomp_cells])),
        "anchor_MSE": anchor_mse,
        "change_MAE": float(np.mean([r["change_MAE"] for r in decomp_cells])),
        "change_bias": float(np.mean([r["change_bias"] for r in decomp_cells])),
        "change_MSE": change_mse,
        "cross_term": cross_term,
        "neg_cross_cells": int(sum(1 for r in decomp_cells if r["cross_term"] < 0.0)),
        "mse_decomp_gap": float(abs(traj_mse - (anchor_mse + change_mse + cross_term))),
        "true_rate_ols": float(np.mean([r["true_rate_ols"] for r in rate_cells])) if rate_cells else float("nan"),
        "pred_rate_ols": float(np.mean([r["pred_rate_ols"] for r in rate_cells])) if rate_cells else float("nan"),
        "rate_bias_ols": float(np.mean([r["rate_bias_ols"] for r in rate_cells])) if rate_cells else float("nan"),
        "rate_abs_err_ols": float(np.mean([abs(r["rate_bias_ols"]) for r in rate_cells])) if rate_cells else float("nan"),
        "frac_rate_overshoot_lt_m0p02": float(np.mean([1.0 if r["rate_bias_ols"] < -0.02 else 0.0 for r in rate_cells])) if rate_cells else float("nan"),
    }


def run_full_eval(args: argparse.Namespace) -> Dict[str, Any]:
    seal = read(SEAL_PATH)
    if seal.get("status") != "ALL_12_SOURCE_SELECTED":
        raise PermissionError("all 12 source selections must be sealed before evaluation")
    _export_training_tables(seal)

    manifest = read(MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)
    scorer = t_r3.load_certified_scorer()

    existing_eval_csv = RESEARCH_DIR / "P1B4_INTERNAL_EVAL.csv"
    prev_eval_df = pd.read_csv(existing_eval_csv) if existing_eval_csv.is_file() else None

    decomp_unit_rows: List[Dict[str, Any]] = []
    domain_unit_rows: List[Dict[str, Any]] = []
    updated_internal_rows: List[Dict[str, Any]] = []
    updated_cell_rows: List[Dict[str, Any]] = []
    dynamics_rows: List[Dict[str, Any]] = []
    rep_drift_rows: List[Dict[str, Any]] = []

    windows = ("strict_outside_rel_time", "outside_abs_support", "inside_support", "full_eval")

    for fold in b4_r.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        sp = manifest["folds"][fold]
        c_cut = int(sp["c_cut_abs_cycle"])
        strict_min = int(sp["strict_outside_min_abs_cycle_at_K100"])
        strict_bound = strict_min - 1

        raw = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        clean = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=args.static_cache_root))
        eval_idx = np.asarray(sp["eval_indices"], dtype=np.int64)
        eval_pack = b4_r.slice_role_pack_full(raw, eval_idx)
        eval_clean = b4_r.slice_cache(clean, eval_idx)
        domains = np.asarray(eval_pack["domains"], dtype=str)
        ids = np.asarray(eval_pack["ids"], dtype=str)
        n_cells = len(eval_idx)

        native_true = 0.8 + 0.2 * np.asarray(eval_pack["target_encoded"], dtype=np.float64)
        cycles = np.arange(native_true.shape[1], dtype=np.int64) + 1
        base = np.asarray(eval_pack["score_mask"], dtype=bool) & np.isfinite(native_true) & (native_true > 0.01)
        win_masks = {
            "strict_outside_rel_time": base & (cycles[None, :] > strict_bound),
            "outside_abs_support": base & (cycles[None, :] > c_cut),
            "inside_support": base & (cycles[None, :] >= 101) & (cycles[None, :] <= c_cut),
            "full_eval": base & (cycles[None, :] >= 101),
        }
        anchor_true = 0.8 + 0.2 * np.asarray(eval_pack["anchor_label_encoded"], dtype=np.float64)
        anchor_valid = np.asarray(eval_pack["anchor_capacity_state"], dtype=bool) & np.isfinite(anchor_true) & (anchor_true > 0.01)
        grid_cyc = GRID_CYCLES_ISU if fold == "ISU_ILCC" else GRID_CYCLES_MATR
        t_grid_diag = torch.tensor([(c - 100) / 1000.0 for c in grid_cyc], dtype=torch.float32, device=device)
        t_radial = torch.tensor([1.0, 2.0, 4.9], dtype=torch.float32, device=device)

        for unit in [u for u in b4_r.units() if u["fold"] == fold]:
            uname = str(unit["name"])
            model = b4_r.make_model(unit, cal, device)
            selected = torch.load(FITS_DIR / uname / "selected.pt", map_location=device, weights_only=False)
            model.load_state_dict(selected["model"], strict=True)
            model.eval()

            # Clean K100 prediction + latent representations
            pred = _predict_with_latents(model, eval_clean, device)
            q_enc = pred["queries"].astype(np.float32)
            a_enc = pred["anchor"].astype(np.float32)
            a0_enc = pred["a0"].astype(np.float32)
            a1_enc = pred["a1"].astype(np.float32)
            h0_np = pred["H0"].astype(np.float32)
            h1_np = pred["H1"].astype(np.float32)

            dense_enc = scorer.dense_from_queries(q_enc)
            native_pred = 0.8 + 0.2 * dense_enc.astype(np.float64)
            anchor_pred = 0.8 + 0.2 * a_enc.astype(np.float64)

            err = native_pred - native_true
            rel = np.abs(err) / np.maximum(np.abs(native_true), 1e-8) * 100.0

            per_win_cells: Dict[str, List[Dict[str, Any]]] = {w: [] for w in windows}
            for w in windows:
                wmask = win_masks[w]
                for i in range(n_cells):
                    mi = wmask[i]
                    if not mi.any():
                        per_win_cells[w].append(
                            {
                                "cell_index": i,
                                "id": str(ids[i]),
                                "domain": str(domains[i]),
                                "points": 0,
                                "MAPE": float("nan"),
                                "MAE": float("nan"),
                                "bias": float("nan"),
                                "traj_MSE": float("nan"),
                                "anchor_MAPE": float("nan"),
                                "anchor_MAE": float("nan"),
                                "anchor_bias": float("nan"),
                                "anchor_MSE": float("nan"),
                                "change_MAE": float("nan"),
                                "change_bias": float("nan"),
                                "change_MSE": float("nan"),
                                "cross_term": float("nan"),
                                "true_rate_ols": float("nan"),
                                "pred_rate_ols": float("nan"),
                                "rate_bias_ols": float("nan"),
                            }
                        )
                        continue
                    e_traj = err[i, mi]
                    t_mse = float(np.mean(e_traj * e_traj))
                    true_slope = _ols_slope_per_1k(cycles[mi], native_true[i, mi])
                    pred_slope = _ols_slope_per_1k(cycles[mi], native_pred[i, mi])
                    rb = float(pred_slope - true_slope) if (np.isfinite(true_slope) and np.isfinite(pred_slope)) else float("nan")
                    rec: Dict[str, Any] = {
                        "cell_index": i,
                        "id": str(ids[i]),
                        "domain": str(domains[i]),
                        "points": int(mi.sum()),
                        "MAPE": float(rel[i, mi].mean()),
                        "MAE": float(np.abs(e_traj).mean()),
                        "bias": float(np.mean(e_traj)),
                        "traj_MSE": t_mse,
                        "true_rate_ols": true_slope,
                        "pred_rate_ols": pred_slope,
                        "rate_bias_ols": rb,
                    }
                    if anchor_valid[i]:
                        ea = float(anchor_pred[i] - anchor_true[i])
                        ed = (native_pred[i, mi] - anchor_pred[i]) - (native_true[i, mi] - anchor_true[i])
                        cb = float(np.mean(ed))
                        a_mse = ea * ea
                        c_mse = float(np.mean(ed * ed))
                        cr = float(2.0 * ea * cb)
                        rec.update(
                            {
                                "anchor_MAPE": float(abs(ea) / max(abs(float(anchor_true[i])), 1e-8) * 100.0),
                                "anchor_MAE": abs(ea),
                                "anchor_bias": ea,
                                "anchor_MSE": a_mse,
                                "change_MAE": float(np.mean(np.abs(ed))),
                                "change_bias": cb,
                                "change_MSE": c_mse,
                                "cross_term": cr,
                            }
                        )
                    else:
                        rec.update(
                            {
                                "anchor_MAPE": float("nan"),
                                "anchor_MAE": float("nan"),
                                "anchor_bias": float("nan"),
                                "anchor_MSE": float("nan"),
                                "change_MAE": float("nan"),
                                "change_bias": float("nan"),
                                "change_MSE": float("nan"),
                                "cross_term": float("nan"),
                            }
                        )
                    per_win_cells[w].append(rec)

                agg = _aggregate_window_records(per_win_cells[w], wmask, native_pred, native_true, q_enc, eval_pack)
                if np.isfinite(agg["mse_decomp_gap"]) and agg["mse_decomp_gap"] > 1e-10:
                    raise RuntimeError(f"MSE decomposition identity broken on {uname} {w}: {agg['mse_decomp_gap']}")
                decomp_unit_rows.append(
                    {
                        "arm": unit["arm"],
                        "scope": f"seed_{unit['seed']}",
                        "fold": fold,
                        "window": w,
                        **agg,
                    }
                )
                for dom in sorted(set(domains.tolist())):
                    dmask = np.zeros_like(wmask)
                    dom_idx = domains == dom
                    dmask[dom_idx] = wmask[dom_idx]
                    dom_recs = [r for idx_c, r in enumerate(per_win_cells[w]) if dom_idx[idx_c]]
                    dagg = _aggregate_window_records(dom_recs, dmask, native_pred, native_true, q_enc, eval_pack)
                    if dagg["cells_traj"] == 0:
                        continue
                    domain_unit_rows.append(
                        {
                            "arm": unit["arm"],
                            "scope": f"seed_{unit['seed']}",
                            "fold": fold,
                            "window": w,
                            "domain": dom,
                            **dagg,
                        }
                    )

            # Build per-cell table combining inside & strict_outside + domain & rate slopes
            for i in range(n_cells):
                ci = per_win_cells["inside_support"][i]
                co = per_win_cells["strict_outside_rel_time"][i]
                updated_cell_rows.append(
                    {
                        "cell_index": i,
                        "inside_MAPE": ci["MAPE"],
                        "inside_MAE": ci["MAE"],
                        "inside_change_MAE": ci["change_MAE"],
                        "inside_change_bias": ci["change_bias"],
                        "inside_points": ci["points"],
                        "inside_true_rate_ols": ci["true_rate_ols"],
                        "inside_pred_rate_ols": ci["pred_rate_ols"],
                        "inside_rate_bias_ols": ci["rate_bias_ols"],
                        "strict_outside_MAPE": co["MAPE"],
                        "strict_outside_MAE": co["MAE"],
                        "strict_outside_change_MAE": co["change_MAE"],
                        "strict_outside_change_bias": co["change_bias"],
                        "strict_outside_points": co["points"],
                        "strict_outside_true_rate_ols": co["true_rate_ols"],
                        "strict_outside_pred_rate_ols": co["pred_rate_ols"],
                        "strict_outside_rate_bias_ols": co["rate_bias_ols"],
                        "anchor_MAE": ci["anchor_MAE"] if np.isfinite(ci["anchor_MAE"]) else co["anchor_MAE"],
                        "anchor_bias": ci["anchor_bias"] if np.isfinite(ci["anchor_bias"]) else co["anchor_bias"],
                        "unit": uname,
                        "fold": fold,
                        "arm": unit["arm"],
                        "seed": int(unit["seed"]),
                        "id": str(ids[i]),
                        "domain": str(domains[i]),
                        "target_reads": 0,
                    }
                )

            agg_in = [r for r in decomp_unit_rows if r["arm"] == unit["arm"] and r["scope"] == f"seed_{unit['seed']}" and r["fold"] == fold and r["window"] == "inside_support"][0]
            agg_out = [r for r in decomp_unit_rows if r["arm"] == unit["arm"] and r["scope"] == f"seed_{unit['seed']}" and r["fold"] == fold and r["window"] == "strict_outside_rel_time"][0]
            # Verify exact parity with prior P1B4_INTERNAL_EVAL.csv if present
            if prev_eval_df is not None:
                prev_row = prev_eval_df[prev_eval_df["unit"] == uname].iloc[0]
                if abs(float(prev_row["strict_outside_MAPE_cell"]) - float(agg_out["MAPE_cell"])) > 1e-6:
                    raise RuntimeError(f"MAPE parity mismatch on {uname}: prev={prev_row['strict_outside_MAPE_cell']} new={agg_out['MAPE_cell']}")
                if abs(float(prev_row["inside_MAPE_cell"]) - float(agg_in["MAPE_cell"])) > 1e-6:
                    raise RuntimeError(f"Inside MAPE parity mismatch on {uname}")

            updated_internal_rows.append(
                {
                    "unit": uname,
                    "fold": fold,
                    "arm": unit["arm"],
                    "seed": int(unit["seed"]),
                    "strict_outside_MAPE_point": agg_out["MAPE_point"],
                    "strict_outside_MAPE_cell": agg_out["MAPE_cell"],
                    "strict_outside_MAE_cell": agg_out["MAE_cell"],
                    "strict_outside_RMSE_cell": agg_out["RMSE_cell"],
                    "strict_outside_cells": float(agg_out["cells_traj"]),
                    "strict_outside_points": float(agg_out["points"]),
                    "strict_outside_change_MAE": agg_out["change_MAE"],
                    "strict_outside_change_bias": agg_out["change_bias"],
                    "strict_outside_anchor_MSE": agg_out["anchor_MSE"],
                    "strict_outside_change_MSE": agg_out["change_MSE"],
                    "strict_outside_cross_term": agg_out["cross_term"],
                    "strict_outside_mse_decomp_gap": agg_out["mse_decomp_gap"],
                    "strict_outside_rate_bias_ols": agg_out["rate_bias_ols"],
                    "inside_MAPE_point": agg_in["MAPE_point"],
                    "inside_MAPE_cell": agg_in["MAPE_cell"],
                    "inside_MAE_cell": agg_in["MAE_cell"],
                    "inside_RMSE_cell": agg_in["RMSE_cell"],
                    "anchor_MAE_native": agg_in["anchor_MAE"],
                    "anchor_bias_native": agg_in["anchor_bias"],
                    "target_reads": 0,
                }
            )

            # Time dynamics & slope overshoot audit across fixed cycle grid on held-out eval cells
            h0_t = torch.from_numpy(h0_np).to(device=device, dtype=torch.float32)
            a0_t = torch.from_numpy(a0_enc).to(device=device, dtype=torch.float32)
            a1_t = torch.from_numpy(a1_enc).to(device=device, dtype=torch.float32)
            d_grid, der_grid = _per_cell_derivative_native(model, h0_t, a0_t, t_grid_diag)

            if model.dynamics_mode == "krh_no_knee" and model.krh is not None:
                with torch.no_grad():
                    kb, krd, krl = model.krh.native_parameters(h0_t, a0_t)
                    kb_m, krd_m, krl_m = float(kb.mean().item()), float(krd.mean().item()), float(krl.mean().item())
            else:
                kb_m = krd_m = krl_m = float("nan")

            for gj, abs_c in enumerate(grid_cyc):
                dg = d_grid[:, gj]
                slg = der_grid[:, gj]
                dynamics_rows.append(
                    {
                        "unit": uname,
                        "fold": fold,
                        "arm": unit["arm"],
                        "seed": int(unit["seed"]),
                        "c_cut": c_cut,
                        "strict_min": strict_min,
                        "abs_cycle": int(abs_c),
                        "t_head": float((abs_c - 100) / 1000.0),
                        "D_nat_mean": float(dg.mean()),
                        "D_nat_p05": float(np.percentile(dg, 5)),
                        "D_nat_p95": float(np.percentile(dg, 95)),
                        "dD_dt_nat_mean": float(slg.mean()),
                        "frac_pos_slope": float((slg > 0.0).mean()),
                        "frac_steep_neg_lt_m0p10": float((slg < -0.10).mean()),
                        "frac_steep_neg_lt_m0p20": float((slg < -0.20).mean()),
                        "strict_outside_true_rate_ols": agg_out["true_rate_ols"],
                        "strict_outside_pred_rate_ols": agg_out["pred_rate_ols"],
                        "strict_outside_rate_bias_ols": agg_out["rate_bias_ols"],
                        "strict_outside_frac_rate_overshoot_lt_m0p02": agg_out["frac_rate_overshoot_lt_m0p02"],
                        "krh_b_mean": kb_m,
                        "krh_rd_mean": krd_m,
                        "krh_rl_mean": krl_m,
                    }
                )

            # Representation, radial sensitivity, and view drift (G_view, E0, E1, Sa)
            with torch.no_grad():
                t_100 = r_mod.query_time_grid(model.core.head, 100, torch.float32).to(device)
                d_endog = _delta_native_at_t(model, h0_t, a0_t, t_100).cpu().numpy().astype(np.float64)
                d_swap = _delta_native_at_t(model, h0_t, a1_t, t_100).cpu().numpy().astype(np.float64)
                rad_base = _delta_native_at_t(model, h0_t, a0_t, t_radial).cpu().numpy().astype(np.float64)
                rad_09 = _delta_native_at_t(model, h0_t * 0.9, a0_t, t_radial).cpu().numpy().astype(np.float64)
                rad_11 = _delta_native_at_t(model, h0_t * 1.1, a0_t, t_radial).cpu().numpy().astype(np.float64)

            qm_eval = np.asarray(eval_pack["query_loss_mask"], dtype=bool)
            sa_all = np.abs(d_endog - d_swap)[qm_eval]
            a0_nat = 0.8 + 0.2 * a0_enc.astype(np.float64)
            a1_nat = 0.8 + 0.2 * a1_enc.astype(np.float64)
            h0_norms = np.linalg.norm(h0_np.astype(np.float64), axis=-1)
            h1_norms = np.linalg.norm(h1_np.astype(np.float64), axis=-1)
            cos_vals = np.sum(h0_np * h1_np, axis=-1) / np.maximum(h0_norms * h1_norms, 1e-12)
            for scale_label, rad_arr in (("0.9", rad_09), ("1.1", rad_11)):
                diff_r = rad_arr - rad_base
                rep_drift_rows.append(
                    {
                        "unit": uname,
                        "fold": fold,
                        "arm": unit["arm"],
                        "seed": int(unit["seed"]),
                        "radial_scale": float(scale_label),
                        "H0_norm_mean": float(h0_norms.mean()),
                        "H0_norm_p50": float(np.percentile(h0_norms, 50)),
                        "H0_norm_p95": float(np.percentile(h0_norms, 95)),
                        "H1_norm_mean": float(h1_norms.mean()),
                        "cos_H0_H1": float(cos_vals.mean()),
                        "CKA_H0_H1": _linear_cka_np(h0_np, h1_np),
                        "delta_change_t1_mean": float(diff_r[:, 0].mean()),
                        "delta_change_t2_mean": float(diff_r[:, 1].mean()),
                        "delta_change_t4p9_mean": float(diff_r[:, 2].mean()),
                        "delta_change_t4p9_abs_p95": float(np.percentile(np.abs(diff_r[:, 2]), 95)),
                        "G_view_eval": float(np.mean(np.abs(a1_nat[anchor_valid] - a0_nat[anchor_valid]))),
                        "E0_eval": float(np.mean(np.abs(a0_nat[anchor_valid] - anchor_true[anchor_valid]))),
                        "E1_eval": float(np.mean(np.abs(a1_nat[anchor_valid] - anchor_true[anchor_valid]))),
                        "Sa_mean": float(sa_all.mean()),
                        "Sa_p95": float(np.percentile(sa_all, 95)),
                        "Sa_max": float(sa_all.max()),
                    }
                )

        del raw, clean, eval_pack, eval_clean
        gc.collect()

    # Add paired_seed_mean & equal_fold rows to P1B4_DECOMPOSITION.csv and P1B4_DOMAIN_EVAL.csv
    dec_df = pd.DataFrame(decomp_unit_rows)
    numeric_cols = [c for c in dec_df.columns if c not in ("arm", "scope", "fold", "window", "cells_traj", "cells_decomp", "points", "neg_cross_cells")]
    int_cols = ["cells_traj", "cells_decomp", "points", "neg_cross_cells"]
    extra_dec: List[Dict[str, Any]] = []
    for arm in b4_r.ARMS:
        for w in windows:
            for fold in b4_r.FOLDS:
                sub = dec_df[(dec_df.arm == arm) & (dec_df.window == w) & (dec_df.fold == fold)]
                row = {"arm": arm, "scope": "paired_seed_mean", "fold": fold, "window": w}
                for c in int_cols:
                    row[c] = int(round(sub[c].mean()))
                for c in numeric_cols:
                    row[c] = float(sub[c].mean())
                extra_dec.append(row)
            # equal_fold across ISU_ILCC & MATR for seed_2024, seed_1234, paired_seed_mean
            for scope_name in ("seed_2024", "seed_1234", "paired_seed_mean"):
                if scope_name == "paired_seed_mean":
                    sub_ef = pd.DataFrame([r for r in extra_dec if r["arm"] == arm and r["window"] == w and r["fold"] in b4_r.FOLDS])
                else:
                    sub_ef = dec_df[(dec_df.arm == arm) & (dec_df.window == w) & (dec_df.scope == scope_name)]
                row = {"arm": arm, "scope": scope_name, "fold": "equal_fold", "window": w}
                for c in int_cols:
                    row[c] = int(sub_ef[c].sum()) if scope_name != "paired_seed_mean" else int(round(sub_ef[c].sum()))
                for c in numeric_cols:
                    row[c] = float(sub_ef[c].mean())
                extra_dec.append(row)
    all_dec = decomp_unit_rows + extra_dec

    dom_df = pd.DataFrame(domain_unit_rows)
    extra_dom: List[Dict[str, Any]] = []
    for (arm, fold, w, dom), sub in dom_df.groupby(["arm", "fold", "window", "domain"]):
        row = {"arm": arm, "scope": "paired_seed_mean", "fold": fold, "window": w, "domain": dom}
        for c in int_cols:
            row[c] = int(round(sub[c].mean()))
        for c in numeric_cols:
            row[c] = float(sub[c].mean())
        extra_dom.append(row)
    all_dom = domain_unit_rows + extra_dom

    p1a_c.write_csv(RESEARCH_DIR / "P1B4_DECOMPOSITION.csv", list(all_dec[0]), all_dec)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_DOMAIN_EVAL.csv", list(all_dom[0]), all_dom)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_INTERNAL_EVAL.csv", list(updated_internal_rows[0]), updated_internal_rows)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_INTERNAL_EVAL_CELL.csv", list(updated_cell_rows[0]), updated_cell_rows)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_DYNAMICS_AND_RATE_AUDIT.csv", list(dynamics_rows[0]), dynamics_rows)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_REP_AND_DRIFT_DIAGNOSTICS.csv", list(rep_drift_rows[0]), rep_drift_rows)

    # Bootstrap CI (paired by battery after seed averaging, BOTH equal_fold and per-fold)
    cell_df = pd.DataFrame(updated_cell_rows)
    boot_rng = np.random.default_rng(20261129)
    boot_metrics = (
        ("strict_outside_MAPE", "strict_outside_MAPE"),
        ("strict_outside_MAE", "strict_outside_MAE"),
        ("strict_outside_change_MAE", "strict_outside_change_MAE"),
        ("strict_outside_change_bias", "strict_outside_change_bias"),
        ("strict_outside_rate_bias_ols", "strict_outside_rate_bias_ols"),
    )
    bootstrap: Dict[str, Any] = {}
    for arm in ("B4-C1", "B4-C2"):
        bootstrap[arm] = {}
        for mname, col in boot_metrics:
            diffs_by_fold: Dict[str, np.ndarray] = {}
            for fold in b4_r.FOLDS:
                c0f = cell_df[(cell_df.fold == fold) & (cell_df.arm == "B4-C0")].groupby("id")[col].mean()
                cf = cell_df[(cell_df.fold == fold) & (cell_df.arm == arm)].groupby("id")[col].mean()
                paired = pd.concat([c0f.rename("c0"), cf.rename("cand")], axis=1).dropna()
                diffs_by_fold[fold] = (paired["cand"] - paired["c0"]).to_numpy(dtype=np.float64)
            reps_ef = np.empty(10000, dtype=np.float64)
            reps_f = {fold: np.empty(10000, dtype=np.float64) for fold in b4_r.FOLDS}
            for b in range(10000):
                fm = []
                for fold in b4_r.FOLDS:
                    x = diffs_by_fold[fold]
                    v = float(x[boot_rng.integers(0, len(x), size=len(x))].mean())
                    reps_f[fold][b] = v
                    fm.append(v)
                reps_ef[b] = float(np.mean(fm))
            bootstrap[arm][mname] = {
                "equal_fold": {
                    "mean_diff_cand_minus_c0": float(reps_ef.mean()),
                    "ci95_low": float(np.percentile(reps_ef, 2.5)),
                    "ci95_high": float(np.percentile(reps_ef, 97.5)),
                },
                "ISU_ILCC": {
                    "n_batteries": int(len(diffs_by_fold["ISU_ILCC"])),
                    "mean_diff_cand_minus_c0": float(reps_f["ISU_ILCC"].mean()),
                    "ci95_low": float(np.percentile(reps_f["ISU_ILCC"], 2.5)),
                    "ci95_high": float(np.percentile(reps_f["ISU_ILCC"], 97.5)),
                },
                "MATR": {
                    "n_batteries": int(len(diffs_by_fold["MATR"])),
                    "mean_diff_cand_minus_c0": float(reps_f["MATR"].mean()),
                    "ci95_low": float(np.percentile(reps_f["MATR"], 2.5)),
                    "ci95_high": float(np.percentile(reps_f["MATR"], 97.5)),
                },
            }

    # Explicit Section 7 Promotion Gate Decision
    dyn_df = pd.DataFrame(dynamics_rows)
    dec_all_df = pd.DataFrame(all_dec)
    gate_arms: Dict[str, Any] = {}
    for arm in ("B4-C1", "B4-C2"):
        fold_checks: Dict[str, Any] = {}
        all_crit = True
        for fold in b4_r.FOLDS:
            c0_out = dec_all_df[(dec_all_df.arm == "B4-C0") & (dec_all_df.scope == "paired_seed_mean") & (dec_all_df.fold == fold) & (dec_all_df.window == "strict_outside_rel_time")].iloc[0]
            ca_out = dec_all_df[(dec_all_df.arm == arm) & (dec_all_df.scope == "paired_seed_mean") & (dec_all_df.fold == fold) & (dec_all_df.window == "strict_outside_rel_time")].iloc[0]
            c0_in = dec_all_df[(dec_all_df.arm == "B4-C0") & (dec_all_df.scope == "paired_seed_mean") & (dec_all_df.fold == fold) & (dec_all_df.window == "inside_support")].iloc[0]
            ca_in = dec_all_df[(dec_all_df.arm == arm) & (dec_all_df.scope == "paired_seed_mean") & (dec_all_df.fold == fold) & (dec_all_df.window == "inside_support")].iloc[0]

            c0_steep = float(dyn_df[(dyn_df.arm == "B4-C0") & (dyn_df.fold == fold) & (dyn_df.abs_cycle >= int(c0_out["cells_traj"] * 0 + (741 if fold == "ISU_ILCC" else 972)))]["frac_steep_neg_lt_m0p20"].max())
            ca_steep = float(dyn_df[(dyn_df.arm == arm) & (dyn_df.fold == fold) & (dyn_df.abs_cycle >= (741 if fold == "ISU_ILCC" else 972))]["frac_steep_neg_lt_m0p20"].max())

            strict_improves = bool(float(ca_out["MAPE_cell"]) < float(c0_out["MAPE_cell"]))
            inside_rel = float((ca_in["MAPE_cell"] - c0_in["MAPE_cell"]) / c0_in["MAPE_cell"])
            anchor_rel = float((ca_in["anchor_MAE"] - c0_in["anchor_MAE"]) / c0_in["anchor_MAE"])
            le_5pct = bool((inside_rel <= 0.05) and (anchor_rel <= 0.05))
            # Overshoot risk: check absolute change_bias flip into negative overshoot, negative rate_bias, and steep negative slope (< -0.20 / 1k cycles)
            rate_bias_diff = float(ca_out["rate_bias_ols"] - c0_out["rate_bias_ols"])
            chg_bias_diff = float(ca_out["change_bias"] - c0_out["change_bias"])
            overshoot_not_worse = bool(
                (float(ca_out["change_bias"]) >= -0.005 or float(ca_out["change_bias"]) >= float(c0_out["change_bias"]) - 0.005)
                and (float(ca_out["rate_bias_ols"]) >= -0.01)
                and (ca_steep <= c0_steep + 0.05)
            )
            f_pass = strict_improves and le_5pct and overshoot_not_worse
            all_crit = all_crit and f_pass
            fold_checks[fold] = {
                "strict_outside_MAPE_C0": float(c0_out["MAPE_cell"]),
                "strict_outside_MAPE_cand": float(ca_out["MAPE_cell"]),
                "strict_outside_diff_pp": float(ca_out["MAPE_cell"] - c0_out["MAPE_cell"]),
                "strict_outside_improves": strict_improves,
                "inside_MAPE_C0": float(c0_in["MAPE_cell"]),
                "inside_MAPE_cand": float(ca_in["MAPE_cell"]),
                "inside_MAPE_rel_change": inside_rel,
                "anchor_MAE_C0": float(c0_in["anchor_MAE"]),
                "anchor_MAE_cand": float(ca_in["anchor_MAE"]),
                "anchor_MAE_rel_change": anchor_rel,
                "inside_and_anchor_le_5pct_deg": le_5pct,
                "strict_outside_change_bias_C0": float(c0_out["change_bias"]),
                "strict_outside_change_bias_cand": float(ca_out["change_bias"]),
                "strict_outside_change_bias_abs_diff": chg_bias_diff,
                "strict_outside_rate_bias_ols_C0": float(c0_out["rate_bias_ols"]),
                "strict_outside_rate_bias_ols_cand": float(ca_out["rate_bias_ols"]),
                "strict_outside_rate_bias_abs_diff": rate_bias_diff,
                "max_outside_steep_neg_lt_m0p20_C0": c0_steep,
                "max_outside_steep_neg_lt_m0p20_cand": ca_steep,
                "overshoot_not_increased": overshoot_not_worse,
                "fold_pass": f_pass,
            }
        gate_arms[arm] = {"folds": fold_checks, "promoted": all_crit}

    if gate_arms["B4-C1"]["promoted"] and gate_arms["B4-C2"]["promoted"]:
        freeze_arm = "B4-C1"
        decision_status = "PROMOTE_CONDITIONAL"
    elif gate_arms["B4-C1"]["promoted"]:
        freeze_arm = "B4-C1"
        decision_status = "PROMOTE_B4_C1_NOSIN"
    elif gate_arms["B4-C2"]["promoted"]:
        freeze_arm = "B4-C2"
        decision_status = "PROMOTE_B4_C2_KRH_NOKNEE"
    else:
        freeze_arm = "B4-C0"
        decision_status = "FREEZE_ORIGINAL_ROUTE_10"

    promotion = {
        "spec_version": "eo_ddssm_p1b4_v1",
        "decision_status": decision_status,
        "architecture_freeze_candidate": freeze_arm,
        "target_reads": 0,
        "source_val_reads": 0,
        "optimizer_updates": 0,
        "max_abs_mse_identity_err": float(dec_all_df["mse_decomp_gap"].max()),
        "arms": gate_arms,
    }
    p1a_c.write_json(RESEARCH_DIR / "P1B4_PROMOTION_DECISION.json", promotion)

    arm_means = {
        arm: float(dec_all_df[(dec_all_df.arm == arm) & (dec_all_df.scope == "paired_seed_mean") & (dec_all_df.fold == "equal_fold") & (dec_all_df.window == "strict_outside_rel_time")].iloc[0]["MAPE_cell"])
        for arm in b4_r.ARMS
    }
    eval_summary = {
        "arm_mean_strict_outside_MAPE": arm_means,
        "C0": arm_means["B4-C0"],
        "B4-C1_improves_vs_C0": bool(arm_means["B4-C1"] < arm_means["B4-C0"]),
        "B4-C2_improves_vs_C0": bool(arm_means["B4-C2"] < arm_means["B4-C0"]),
        "architecture_freeze_candidate": freeze_arm,
        "decision_status": decision_status,
        "paired_battery_bootstrap_10000_seed_20261129": {
            arm: {
                "difference_candidate_minus_C0": bootstrap[arm]["strict_outside_MAPE"]["equal_fold"]["mean_diff_cand_minus_c0"],
                "ci95_low": bootstrap[arm]["strict_outside_MAPE"]["equal_fold"]["ci95_low"],
                "ci95_high": bootstrap[arm]["strict_outside_MAPE"]["equal_fold"]["ci95_high"],
                "paired_batteries_ISU": bootstrap[arm]["strict_outside_MAPE"]["ISU_ILCC"]["n_batteries"],
                "paired_batteries_MATR": bootstrap[arm]["strict_outside_MAPE"]["MATR"]["n_batteries"],
            }
            for arm in ("B4-C1", "B4-C2")
        },
        "detailed_bootstrap": bootstrap,
        "max_abs_mse_identity_err": float(dec_all_df["mse_decomp_gap"].max()),
        "target_reads": 0,
        "source_val_reads": 0,
    }
    p1a_c.write_json(RESEARCH_DIR / "P1B4_INTERNAL_EVAL_SUMMARY.json", eval_summary)
    return promotion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    args = parser.parse_args()
    out = run_full_eval(args)
    print(
        json.dumps(
            {
                "decision_status": out["decision_status"],
                "architecture_freeze_candidate": out["architecture_freeze_candidate"],
                "max_abs_mse_identity_err": out["max_abs_mse_identity_err"],
                "target_reads": out["target_reads"],
                "source_val_reads": out["source_val_reads"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
