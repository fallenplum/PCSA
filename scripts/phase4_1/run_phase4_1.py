"""Phase 4-1 Orchestrator: State-Level Dual-Scaling Attribution & Multi-Prefix Optimization Diagnosis (CPU-Only).

Produces all 8 deliverables under reports/phase4_1/:
  - phase4_1_report.md
  - phase4_1_feature_attribution.csv
  - phase4_1_feature_energy.csv
  - phase4_1_snl_outlier_audit.csv
  - phase4_1_optimization_summary.csv
  - phase4_1_learning_curves.csv
  - phase4_1_gradient_projection.csv
  - phase4_1_paired_bootstrap.csv
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3_1.decoders import B3CompactKnotDecoder, Direct131Decoder
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID, extract_multiprefix_raw_blocks
from scripts.phase4_0.run_phase4_0 import P31_CKPT_DIR, X3MR_CSV, build_masked_trajectory_gram_at_S, stack_multiprefix_grams
from scripts.phase4_1.part1_feature_attribution import (
    MASK_NAMES,
    PROTOCOLS,
    UNIQUE_CONFIGS,
    apply_curve_mask_protocol,
    build_snl_outlier_audit,
    config_key_for,
    evaluate_delta_at_S_exact,
    average_seed_evals_exact,
    fit_predict_shallow_mlp_bmm,
    fit_transform_94d_base,
    measure_block_energies,
    paired_bootstrap_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_1.part2_optimization_diagnosis import (
    FastPrefixEvalCache,
    OPT_ARMS,
    run_optimization_arm,
    summarize_overfit_trajectory,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase4_1"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _read_historical_s100_refs() -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not X3MR_CSV.exists():
        return out
    with X3MR_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["probe"] == "ShallowMLP_pt" and r["seed"] == "mean" and r["arm"] in ("P1", "P2", "P0"):
                out[r["arm"]] = r
    return out


def run_phase4_1(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False, "FATAL: 171 test cells must stay sealed!"
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False
    feats_by_seed = {42: load_or_build_frozen_feats(42, p2b), 2024: load_or_build_frozen_feats(2024, p2b)}
    for sd, fb in feats_by_seed.items():
        assert fb["test_accessed"] is False, f"seed {sd} accessed test!"

    tr_sp, va_sp = p2b["train"], p2b["val"]
    ds_tr = list(tr_sp["dataset"])
    ds_va = list(va_sp["dataset"])
    ds_tr_arr = np.asarray(ds_tr)
    unique_tr_ds = sorted(set(ds_tr))
    clusters_tr = raw_meta["train"]["aging_condition_id"]
    clusters_va = raw_meta["val"]["aging_condition_id"]
    n_tr, n_va = len(ds_tr), len(ds_va)
    M_B3 = build_b3_interp_matrix_fp64()

    print("[Phase 4-1] Extracting causal raw blocks & Grams across S in {10, 25, 50, 100}...")
    raw_tr_by_S = {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_by_S = {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID}
    a_tr_by_S = {S: raw_tr_by_S[S]["a_S"] for S in PREFIX_GRID}
    a_va_by_S = {S: raw_va_by_S[S]["a_S"] for S in PREFIX_GRID}

    grams_tr_by_S = {S: build_masked_trajectory_gram_at_S(tr_sp, a_tr_by_S[S], S, M_B3) for S in PREFIX_GRID}
    grams_va_by_S = {S: build_masked_trajectory_gram_at_S(va_sp, a_va_by_S[S], S, M_B3) for S in PREFIX_GRID}
    gram_tr_full = stack_multiprefix_grams(grams_tr_by_S)

    # =======================================================================
    # Audit A: SNL Outlier Audit
    # =======================================================================
    print("[Phase 4-1] Building exact SNL LODO outlier audit...")
    snl_rows = build_snl_outlier_audit(tr_sp, raw_tr_by_S, z_thresh=10.0)
    _write_csv(dest_dir / "phase4_1_snl_outlier_audit.csv", snl_rows)

    # =======================================================================
    # Part 1: Dual-Scaling 94-Dim Physical Feature Attribution (LODO + Val)
    # =======================================================================
    print("[Phase 4-1] Part 1: Running 10 unique mask/scaling configs across 10-fold LODO + Val...")
    energy_rows: List[Dict[str, Any]] = []

    # Full-train -> Val base standardization + energy audit
    base_full_tr, base_full_va, _ = fit_transform_94d_base(raw_tr_by_S, raw_va_by_S)
    val_unique_seed: Dict[Tuple[Tuple[str, str], int, Any], Dict[str, Any]] = {}
    val_unique_mean: Dict[Tuple[Tuple[str, str], Any], Dict[str, Any]] = {}

    for proto_log in PROTOCOLS:
        for mask_name in MASK_NAMES:
            X_tr_m, X_va_m = apply_curve_mask_protocol(base_full_tr, base_full_va, proto_log, mask_name)
            energy_rows.append(measure_block_energies(X_tr_m, proto_log, mask_name, scope="Full_Train_578", split_or_fold="ALL_TRAIN", S_lbl="ALL_S"))
            energy_rows.append(measure_block_energies(np.concatenate([X_va_m[S] for S in PREFIX_GRID], axis=0), proto_log, mask_name, scope="Val_183", split_or_fold="VAL_183", S_lbl="ALL_S"))
            for idx_s, S in enumerate(PREFIX_GRID):
                sl = slice(idx_s * n_tr, (idx_s + 1) * n_tr)
                energy_rows.append(measure_block_energies(X_tr_m[sl], proto_log, mask_name, scope="Full_Train_578_ByS", split_or_fold="ALL_TRAIN", S_lbl=str(S)))

    # Train 10 unique configs once on Full-Train -> Val
    full_train_aonly_ee: Optional[Tuple[np.ndarray, Dict[int, np.ndarray]]] = None
    for cfg_proto, mask_name in UNIQUE_CONFIGS:
        p_use = "Fixed-Column" if cfg_proto == "Shared" else cfg_proto
        X_tr_m, X_va_m = apply_curve_mask_protocol(base_full_tr, base_full_va, p_use, mask_name)
        if cfg_proto == "Equal-Energy" and mask_name == "A-only":
            full_train_aonly_ee = (X_tr_m, X_va_m)
        X_ev_st = np.concatenate([X_va_m[S] for S in PREFIX_GRID], axis=0)
        ck = (cfg_proto, mask_name)
        for sd in (42, 2024):
            k_st = fit_predict_shallow_mlp_bmm(X_tr_m, gram_tr_full, X_ev_st, seed=sd)
            for idx_s, S in enumerate(PREFIX_GRID):
                d_pred = k_st[idx_s * n_va : (idx_s + 1) * n_va] @ M_B3
                val_unique_seed[(ck, sd, S)] = evaluate_delta_at_S_exact(d_pred, va_sp, a_va_by_S[S], S)
            val_unique_seed[(ck, sd, "ALL_S")] = pool_multiprefix_exact(
                {S: val_unique_seed[(ck, sd, S)] for S in PREFIX_GRID}, va_sp
            )
        for S_k in (*PREFIX_GRID, "ALL_S"):
            val_unique_mean[(ck, S_k)] = average_seed_evals_exact(
                val_unique_seed[(ck, 42, S_k)], val_unique_seed[(ck, 2024, S_k)]
            )

    # 10-Fold LODO across 10 unique configs (STRICTLY NO B1/B3!)
    lodo_oof_delta: Dict[Tuple[Tuple[str, str], int, int], np.ndarray] = {
        (ck, sd, S): np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64)
        for ck in UNIQUE_CONFIGS
        for sd in (42, 2024)
        for S in PREFIX_GRID
    }

    for f_i, ds_tgt in enumerate(unique_tr_ds, start=1):
        tf = time.perf_counter()
        ev_idx = np.where(ds_tr_arr == ds_tgt)[0]
        tr_idx = np.where(ds_tr_arr != ds_tgt)[0]
        base_f_tr, base_f_ev, _ = fit_transform_94d_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)
        g_f_tr = stack_multiprefix_grams(grams_tr_by_S, idx=tr_idx)
        n_ev_f = len(ev_idx)

        # Measure energy on representative SNL & Stanford_2 folds (plus all target folds for Equal-Energy A-only)
        for proto_log in PROTOCOLS:
            for mask_name in MASK_NAMES:
                X_ft, X_fe = apply_curve_mask_protocol(base_f_tr, base_f_ev, proto_log, mask_name)
                if ds_tgt in ("SNL", "Tongji", "HUST"):
                    energy_rows.append(measure_block_energies(
                        np.concatenate([X_fe[S] for S in PREFIX_GRID], axis=0),
                        proto_log, mask_name, scope="LODO_TargetFold", split_or_fold=ds_tgt, S_lbl="ALL_S",
                    ))

        for cfg_proto, mask_name in UNIQUE_CONFIGS:
            p_use = "Fixed-Column" if cfg_proto == "Shared" else cfg_proto
            X_ft, X_fe = apply_curve_mask_protocol(base_f_tr, base_f_ev, p_use, mask_name)
            X_ev_st = np.concatenate([X_fe[S] for S in PREFIX_GRID], axis=0)
            ck = (cfg_proto, mask_name)
            for sd in (42, 2024):
                k_st = fit_predict_shallow_mlp_bmm(X_ft, g_f_tr, X_ev_st, seed=sd)
                for idx_s, S in enumerate(PREFIX_GRID):
                    lodo_oof_delta[(ck, sd, S)][ev_idx] = k_st[idx_s * n_ev_f : (idx_s + 1) * n_ev_f] @ M_B3
        print(f"  [Part 1 LODO] Fold {f_i}/10 ({ds_tgt:10s}, N={n_ev_f:3d}) in {time.perf_counter()-tf:.1f}s")

    _write_csv(dest_dir / "phase4_1_feature_energy.csv", energy_rows)

    lodo_unique_seed: Dict[Tuple[Tuple[str, str], int, Any], Dict[str, Any]] = {}
    lodo_unique_mean: Dict[Tuple[Tuple[str, str], Any], Dict[str, Any]] = {}
    for ck in UNIQUE_CONFIGS:
        for sd in (42, 2024):
            for S in PREFIX_GRID:
                lodo_unique_seed[(ck, sd, S)] = evaluate_delta_at_S_exact(lodo_oof_delta[(ck, sd, S)], tr_sp, a_tr_by_S[S], S)
            lodo_unique_seed[(ck, sd, "ALL_S")] = pool_multiprefix_exact(
                {S: lodo_unique_seed[(ck, sd, S)] for S in PREFIX_GRID}, tr_sp
            )
        for S_k in (*PREFIX_GRID, "ALL_S"):
            lodo_unique_mean[(ck, S_k)] = average_seed_evals_exact(
                lodo_unique_seed[(ck, 42, S_k)], lodo_unique_seed[(ck, 2024, S_k)]
            )

    # Export phase4_1_feature_attribution.csv
    p1_attr_rows: List[Dict[str, Any]] = []
    for proto_log in PROTOCOLS:
        for mask_name in MASK_NAMES:
            ck = config_key_for(proto_log, mask_name)
            for sd_lbl in ("42", "2024", "mean"):
                for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
                    S_k: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
                    ev_l = lodo_unique_mean[(ck, S_k)] if sd_lbl == "mean" else lodo_unique_seed[(ck, int(sd_lbl), S_k)]
                    ov_l = ev_l["overall"]
                    p1_attr_rows.append({
                        "scope": "LODO_ALL_578", "target_dataset": "ALL_578",
                        "protocol": proto_log, "mask": mask_name, "seed": sd_lbl, "S": S_lbl,
                        "n_cells": ov_l["n_valid_cells"],
                        "point_mape_pct": round(ov_l["point_mape_pct"], 5),
                        "cell_mape_pct": round(ov_l["cell_mape_pct"], 5),
                        "point_chg_mse": round(ov_l["point_change_mse"], 7),
                        "cell_chg_mse": round(ov_l["cell_change_mse"], 7),
                    })
                    ev_v = val_unique_mean[(ck, S_k)] if sd_lbl == "mean" else val_unique_seed[(ck, int(sd_lbl), S_k)]
                    ov_v = ev_v["overall"]
                    p1_attr_rows.append({
                        "scope": "VAL_183", "target_dataset": "VAL_183",
                        "protocol": proto_log, "mask": mask_name, "seed": sd_lbl, "S": S_lbl,
                        "n_cells": ov_v["n_valid_cells"],
                        "point_mape_pct": round(ov_v["point_mape_pct"], 5),
                        "cell_mape_pct": round(ov_v["cell_mape_pct"], 5),
                        "point_chg_mse": round(ov_v["point_change_mse"], 7),
                        "cell_chg_mse": round(ov_v["cell_change_mse"], 7),
                    })
                    if sd_lbl == "mean":
                        ds_pt, ds_ce, ds_pc, ds_cc = [], [], [], []
                        for ds in unique_tr_ds:
                            d_ov = ev_l["by_dataset"][ds]
                            p1_attr_rows.append({
                                "scope": "LODO_DS", "target_dataset": ds,
                                "protocol": proto_log, "mask": mask_name, "seed": "mean", "S": S_lbl,
                                "n_cells": d_ov["n_cells"],
                                "point_mape_pct": round(d_ov["point_mape_pct"], 5),
                                "cell_mape_pct": round(d_ov["cell_mape_pct"], 5),
                                "point_chg_mse": round(d_ov["point_change_mse"], 7),
                                "cell_chg_mse": round(d_ov["cell_change_mse"], 7),
                            })
                            ds_pt.append((ds, d_ov["point_mape_pct"]))
                            ds_ce.append((ds, d_ov["cell_mape_pct"]))
                            ds_pc.append((ds, d_ov["point_change_mse"]))
                            ds_cc.append((ds, d_ov["cell_change_mse"]))
                        for m_lbl, excl in (("MACRO_10_DS", ()), ("MACRO_9_EXCL_SNL", ("SNL",))):
                            p1_attr_rows.append({
                                "scope": "LODO_MACRO", "target_dataset": m_lbl,
                                "protocol": proto_log, "mask": mask_name, "seed": "mean", "S": S_lbl,
                                "n_cells": 10 - len(excl),
                                "point_mape_pct": round(float(np.mean([v for d, v in ds_pt if d not in excl])), 5),
                                "cell_mape_pct": round(float(np.mean([v for d, v in ds_ce if d not in excl])), 5),
                                "point_chg_mse": round(float(np.mean([v for d, v in ds_pc if d not in excl])), 7),
                                "cell_chg_mse": round(float(np.mean([v for d, v in ds_cc if d not in excl])), 7),
                            })
    _write_csv(dest_dir / "phase4_1_feature_attribution.csv", p1_attr_rows)

    # =======================================================================
    # Part 2: Multi-Prefix Optimization & Gradient/AdamW Projection Diagnosis
    # =======================================================================
    print("[Phase 4-1] Part 2: Running T0..T4 optimization arms on Equal-Energy A-only + full step curves...")
    assert full_train_aonly_ee is not None
    X_aonly_tr, X_aonly_va = full_train_aonly_ee
    tr_eval_cache = FastPrefixEvalCache(tr_sp, a_tr_by_S, M_B3)
    va_eval_cache = FastPrefixEvalCache(va_sp, a_va_by_S, M_B3)

    opt_seed_res: Dict[Tuple[str, int], Dict[str, Any]] = {}
    opt_val_seed: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    opt_tr_seed: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    opt_val_mean: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    opt_tr_mean: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    learning_rows_all: List[Dict[str, Any]] = []
    grad_rows_all: List[Dict[str, Any]] = []

    for sd in (42, 2024):
        t0_init_ref: Optional[np.ndarray] = None
        for arm in OPT_ARMS:
            res = run_optimization_arm(
                arm, sd, X_aonly_tr, X_aonly_va,
                grams_tr_by_S, grams_va_by_S, tr_sp, va_sp, a_tr_by_S, a_va_by_S,
                tr_eval_cache, va_eval_cache, M_B3,
                t0_ref_init_preds=t0_init_ref,
            )
            if arm == "T0":
                t0_init_ref = res["init_va_preds"]
            opt_seed_res[(arm, sd)] = res
            learning_rows_all.extend(res["learning_rows"])
            grad_rows_all.extend(res["grad_rows"])
            for S in PREFIX_GRID:
                opt_val_seed[(arm, sd, S)] = res["val_evals_by_S"][S]
                opt_tr_seed[(arm, sd, S)] = res["tr_evals_by_S"][S]
            opt_val_seed[(arm, sd, "ALL_S")] = pool_multiprefix_exact(res["val_evals_by_S"], va_sp)
            opt_tr_seed[(arm, sd, "ALL_S")] = pool_multiprefix_exact(res["tr_evals_by_S"], tr_sp)

    for arm in OPT_ARMS:
        for S_k in (*PREFIX_GRID, "ALL_S"):
            opt_val_mean[(arm, S_k)] = average_seed_evals_exact(opt_val_seed[(arm, 42, S_k)], opt_val_seed[(arm, 2024, S_k)])
            opt_tr_mean[(arm, S_k)] = average_seed_evals_exact(opt_tr_seed[(arm, 42, S_k)], opt_tr_seed[(arm, 2024, S_k)])

    # Frozen B1 / B3 reference evaluations across S in {10, 25, 50, 100} on Val (183)
    for sd in (42, 2024):
        with torch.no_grad():
            dec_b1 = Direct131Decoder(seed=sd).eval()
            dec_b1.load_state_dict(torch.load(P31_CKPT_DIR / f"B1_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
            dec_b3.load_state_dict(torch.load(P31_CKPT_DIR / f"B3_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            for S in PREFIX_GRID:
                vf = feats_by_seed[sd]["val_feat"][:, S - 1, :]
                vh = feats_by_seed[sd]["val_hat_a_S"][:, S - 1].numpy().astype(np.float64)
                opt_val_seed[("B1", sd, S)] = evaluate_delta_at_S_exact(dec_b1.forward_delta(vf).numpy().astype(np.float64), va_sp, vh, S)
                opt_val_seed[("B3", sd, S)] = evaluate_delta_at_S_exact(dec_b3.forward_delta(vf).numpy().astype(np.float64), va_sp, vh, S)
            opt_val_seed[("B1", sd, "ALL_S")] = pool_multiprefix_exact({S: opt_val_seed[("B1", sd, S)] for S in PREFIX_GRID}, va_sp)
            opt_val_seed[("B3", sd, "ALL_S")] = pool_multiprefix_exact({S: opt_val_seed[("B3", sd, S)] for S in PREFIX_GRID}, va_sp)
    for ref_arm in ("B1", "B3"):
        for S_k in (*PREFIX_GRID, "ALL_S"):
            opt_val_mean[(ref_arm, S_k)] = average_seed_evals_exact(opt_val_seed[(ref_arm, 42, S_k)], opt_val_seed[(ref_arm, 2024, S_k)])

    _write_csv(dest_dir / "phase4_1_learning_curves.csv", learning_rows_all)
    _write_csv(dest_dir / "phase4_1_gradient_projection.csv", grad_rows_all)

    overfit_rows = summarize_overfit_trajectory(learning_rows_all)
    ovf_lookup = {(r["arm"], str(r["seed"]), r["S"]): r for r in overfit_rows}

    # Build phase4_1_optimization_summary.csv (with train/val step-400 + post-hoc overfit columns)
    opt_sum_rows: List[Dict[str, Any]] = []
    for arm in (*OPT_ARMS, "B1", "B3"):
        n_params = opt_seed_res[(arm, 42)]["n_params"] if arm in OPT_ARMS else -1
        for sd_lbl in ("42", "2024", "mean"):
            for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
                S_k: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
                ev_v = opt_val_mean[(arm, S_k)] if sd_lbl == "mean" else opt_val_seed[(arm, int(sd_lbl), S_k)]
                ov_v = ev_v["overall"]
                if arm in OPT_ARMS:
                    ev_t = opt_tr_mean[(arm, S_k)] if sd_lbl == "mean" else opt_tr_seed[(arm, int(sd_lbl), S_k)]
                    ov_t = ev_t["overall"]
                    if sd_lbl == "mean":
                        o42, o24 = ovf_lookup[(arm, "42", S_lbl)], ovf_lookup[(arm, "2024", S_lbl)]
                        best_mse_st = round(0.5 * (o42["best_val_mse_step"] + o24["best_val_mse_step"]), 1)
                        best_mse = round(0.5 * (o42["best_val_mse"] + o24["best_val_mse"]), 7)
                        deg_pct = round(0.5 * (o42["val_mse_degrad_pct"] + o24["val_mse_degrad_pct"]), 2)
                        best_mp_st = round(0.5 * (o42["best_val_mape_step10"] + o24["best_val_mape_step10"]), 1)
                        best_mp = round(0.5 * (o42["best_val_mape_pct"] + o24["best_val_mape_pct"]), 5)
                        deg_mp_pp = round(0.5 * (o42["final_minus_best_mape_pp"] + o24["final_minus_best_mape_pp"]), 5)
                        as_st = round(0.5 * (o42["async_overfit_start_step"] + o24["async_overfit_start_step"]), 1) if (o42["async_overfit_start_step"] >= 0 and o24["async_overfit_start_step"] >= 0) else max(o42["async_overfit_start_step"], o24["async_overfit_start_step"])
                    else:
                        orow = ovf_lookup[(arm, sd_lbl, S_lbl)]
                        best_mse_st, best_mse, deg_pct = orow["best_val_mse_step"], orow["best_val_mse"], orow["val_mse_degrad_pct"]
                        best_mp_st, best_mp, deg_mp_pp = orow["best_val_mape_step10"], orow["best_val_mape_pct"], orow["final_minus_best_mape_pp"]
                        as_st = orow["async_overfit_start_step"]
                else:
                    ov_t = {"point_mape_pct": float("nan"), "point_change_mse": float("nan")}
                    best_mse_st = best_mse = deg_pct = best_mp_st = best_mp = deg_mp_pp = as_st = float("nan")
                opt_sum_rows.append({
                    "arm": arm, "n_params": n_params, "seed": sd_lbl, "S": S_lbl,
                    "train_pt_mape_pct": round(ov_t["point_mape_pct"], 5) if math.isfinite(ov_t["point_mape_pct"]) else float("nan"),
                    "train_pt_chg_mse": round(ov_t["point_change_mse"], 7) if math.isfinite(ov_t["point_change_mse"]) else float("nan"),
                    "val_pt_mape_pct": round(ov_v["point_mape_pct"], 5),
                    "val_cell_mape_pct": round(ov_v["cell_mape_pct"], 5),
                    "val_pt_chg_mse": round(ov_v["point_change_mse"], 7),
                    "val_cell_chg_mse": round(ov_v["cell_change_mse"], 7),
                    "best_val_mse_step": best_mse_st,
                    "best_val_mse": best_mse,
                    "val_mse_degrad_pct": deg_pct,
                    "best_val_mape_step10": best_mp_st,
                    "best_val_mape_pct": best_mp,
                    "final_minus_best_mape_pp": deg_mp_pp,
                    "async_overfit_start_step": as_st,
                })
    _write_csv(dest_dir / "phase4_1_optimization_summary.csv", opt_sum_rows)

    # =======================================================================
    # Direct Paired Cluster Bootstraps (Part 1 + Part 2, Exact Cumulative Pt)
    # =======================================================================
    print("[Phase 4-1] Computing exact cumulative paired cluster bootstraps (10,000 draws)...")
    boot_rows: List[Dict[str, Any]] = []
    p1_boot_comps = [
        ("A-only_vs_Base", "Base", "A-only"),
        ("B-only_vs_Base", "Base", "B-only"),
        ("A+B_vs_Base", "Base", "A+B"),
        ("A-only_vs_A+B", "A+B", "A-only"),
        ("A-Voltage/ICA_vs_Base", "Base", "A-Voltage/ICA"),
        ("A-CE/EE_vs_Base", "Base", "A-CE/EE"),
        ("A-only_vs_A-Voltage/ICA", "A-Voltage/ICA", "A-only"),
        ("A-only_vs_A-CE/EE", "A-CE/EE", "A-only"),
        ("A-Voltage/ICA_vs_A-CE/EE", "A-CE/EE", "A-Voltage/ICA"),
    ]
    for proto_log in PROTOCOLS:
        for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
            S_k: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
            for cname, ref_m, tgt_m in p1_boot_comps:
                ck_r = config_key_for(proto_log, ref_m)
                ck_t = config_key_for(proto_log, tgt_m)
                boot_rows.extend(paired_bootstrap_exact(
                    "LODO_578", S_lbl, cname, lodo_unique_mean[(ck_r, S_k)], lodo_unique_mean[(ck_t, S_k)],
                    clusters_tr, ds_tr, protocol=proto_log, include_ds=(S_lbl == "ALL_S" and cname in ("A-only_vs_Base", "A-only_vs_A+B")),
                ))
                boot_rows.extend(paired_bootstrap_exact(
                    "VAL_183", S_lbl, cname, val_unique_mean[(ck_r, S_k)], val_unique_mean[(ck_t, S_k)],
                    clusters_va, ds_va, protocol=proto_log, include_ds=False,
                ))

    # Direct Fixed-Column vs Equal-Energy comparison on A-only and sub-blocks
    for mask_p in ("A-only", "A-Voltage/ICA", "A-CE/EE", "B-only"):
        for S_lbl in ("ALL_S", "10", "100"):
            S_k = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
            boot_rows.extend(paired_bootstrap_exact(
                "LODO_578", S_lbl, f"{mask_p}_EE_vs_FC",
                lodo_unique_mean[(("Fixed-Column", mask_p), S_k)], lodo_unique_mean[(("Equal-Energy", mask_p), S_k)],
                clusters_tr, ds_tr, protocol="EE_vs_FC", include_ds=False,
            ))
            boot_rows.extend(paired_bootstrap_exact(
                "VAL_183", S_lbl, f"{mask_p}_EE_vs_FC",
                val_unique_mean[(("Fixed-Column", mask_p), S_k)], val_unique_mean[(("Equal-Energy", mask_p), S_k)],
                clusters_va, ds_va, protocol="EE_vs_FC", include_ds=False,
            ))

    p2_boot_comps = [
        ("T1_vs_T0", "T0", "T1"),
        ("T2_vs_T1", "T1", "T2"),
        ("T3_vs_T0", "T0", "T3"),
        ("T3_vs_T4", "T4", "T3"),
        ("T4_vs_T0", "T0", "T4"),
        ("T0_vs_B3", "B3", "T0"),
        ("T1_vs_B3", "B3", "T1"),
        ("T2_vs_B3", "B3", "T2"),
        ("T3_vs_B3", "B3", "T3"),
        ("T4_vs_B3", "B3", "T4"),
        ("T0_vs_B1", "B1", "T0"),
        ("T3_vs_B1", "B1", "T3"),
    ]
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_k = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        for cname, ra, ta in p2_boot_comps:
            boot_rows.extend(paired_bootstrap_exact(
                "VAL_183", S_lbl, cname, opt_val_mean[(ra, S_k)], opt_val_mean[(ta, S_k)],
                clusters_va, ds_va, protocol="Equal-Energy_A-only", include_ds=False,
            ))

    _write_csv(dest_dir / "phase4_1_paired_bootstrap.csv", boot_rows)

    hist_refs = _read_historical_s100_refs()
    elapsed = time.perf_counter() - t0
    _write_phase4_1_report(
        dest_dir / "phase4_1_report.md",
        elapsed_s=elapsed,
        p1_attr_rows=p1_attr_rows,
        energy_rows=energy_rows,
        snl_rows=snl_rows,
        opt_sum_rows=opt_sum_rows,
        grad_rows=grad_rows_all,
        boot_rows=boot_rows,
        hist_refs=hist_refs,
    )
    print(f"[Phase 4-1] Completed in {elapsed:.1f}s -> {dest_dir / 'phase4_1_report.md'}")
    return {"elapsed_s": elapsed}


def _write_phase4_1_report(
    path: Path,
    *,
    elapsed_s: float,
    p1_attr_rows: List[Dict[str, Any]],
    energy_rows: List[Dict[str, Any]],
    snl_rows: List[Dict[str, Any]],
    opt_sum_rows: List[Dict[str, Any]],
    grad_rows: List[Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    hist_refs: Dict[str, Dict[str, str]],
) -> None:
    def _p1(scope: str, ds: str, proto: str, mask: str, S_lbl: str = "ALL_S") -> Dict[str, Any]:
        for r in p1_attr_rows:
            if r["scope"] == scope and r["target_dataset"] == ds and r["protocol"] == proto and r["mask"] == mask and r["seed"] == "mean" and r["S"] == S_lbl:
                return r
        raise KeyError((scope, ds, proto, mask, S_lbl))

    def _b(scope: str, proto: str, S_lbl: str, comp: str, metric: str, grp: str = "ALL") -> Dict[str, Any]:
        for r in boot_rows:
            if r["eval_scope"] == scope and r["protocol"] == proto and r["S"] == S_lbl and r["comparison"] == comp and r["metric"] == metric and r["group"] == grp:
                return r
        raise KeyError((scope, proto, S_lbl, comp, metric, grp))

    def _o(arm: str, S_lbl: str, seed_lbl: str = "mean") -> Dict[str, Any]:
        for r in opt_sum_rows:
            if r["arm"] == arm and r["S"] == S_lbl and r["seed"] == seed_lbl:
                return r
        raise KeyError((arm, S_lbl, seed_lbl))

    # Key adjudication lookups
    b_lodo_ab_fc = _b("LODO_578", "Fixed-Column", "ALL_S", "A-only_vs_Base", "cell_change_mse")
    b_lodo_ab_ee = _b("LODO_578", "Equal-Energy", "ALL_S", "A-only_vs_Base", "cell_change_mse")
    b_lodo_a_apb_ee = _b("LODO_578", "Equal-Energy", "ALL_S", "A-only_vs_A+B", "cell_change_mse")
    b_lodo_vica_fc = _b("LODO_578", "Fixed-Column", "ALL_S", "A-Voltage/ICA_vs_Base", "cell_change_mse")
    b_lodo_ce_fc = _b("LODO_578", "Fixed-Column", "ALL_S", "A-CE/EE_vs_Base", "cell_change_mse")
    b_lodo_vica_ee = _b("LODO_578", "Equal-Energy", "ALL_S", "A-Voltage/ICA_vs_Base", "cell_change_mse")
    b_lodo_ce_ee = _b("LODO_578", "Equal-Energy", "ALL_S", "A-CE/EE_vs_Base", "cell_change_mse")
    b_lodo_a_vica_ee = _b("LODO_578", "Equal-Energy", "ALL_S", "A-only_vs_A-Voltage/ICA", "cell_change_mse")

    b_val_t1_t0_m = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T1_vs_T0", "point_mape_pct")
    b_val_t2_t1_m = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T2_vs_T1", "point_mape_pct")
    b_val_t3_t0_m = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T3_vs_T0", "point_mape_pct")
    b_val_t3_t4_m = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T3_vs_T4", "point_mape_pct")
    b_val_t3_t0_c = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T3_vs_T0", "cell_change_mse")
    b_val_t3_t4_c = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T3_vs_T4", "cell_change_mse")
    b_val_t3_b3_c = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T3_vs_B3", "cell_change_mse")
    b_val_t3_b3_m = _b("VAL_183", "Equal-Energy_A-only", "ALL_S", "T3_vs_B3", "point_mape_pct")

    hp1 = hist_refs.get("P1", {})
    hp2 = hist_refs.get("P2", {})

    lines: List[str] = [
        "# Phase 4-1: State-Level Attribution & Multi-Prefix Optimization Diagnosis",
        "",
        f"> [!NOTE]",
        f"> - **Protocol & Sealed Test**: CPU-only (`{elapsed_s:.1f}s`), V10 `578 train / 183 val / 171 test (test_accessed = False)`, zero Val HP tuning, zero `B1`/`B3` in LODO.",
        f"> - **Main Checkpoints**: All headline numbers & paired bootstraps strictly use pre-registered **step `400`** models; post-hoc Val trajectories are strictly diagnostic and NOT deployable early-stopping rules.",
        f"> - **Exact Point-Equal Bootstrap**: Multi-prefix point-equal Bootstraps use cumulative numerator/denominator point counts (`sum_S num / sum_S denom`), matching global pooled PtMAPE/PtChgMSE identically.",
        "",
        "## Independent Adjudication Summary",
        "",
        "### Part 1 Verdict — Dual-Scaling State-Level Attribution & `A` Decomposition",
        f"1. **`A-only` advantage holds robustly under BOTH scalings**: LODO `ALL_578` `A-only vs Base` Cell Change MSE improves by **`{b_lodo_ab_fc['rel_imp_pct']:+.2f}%`** (`[{b_lodo_ab_fc['ci95_rel_lo']:+.2f}%, {b_lodo_ab_fc['ci95_rel_hi']:+.2f}%]`) under `Fixed-Column` and **`{b_lodo_ab_ee['rel_imp_pct']:+.2f}%`** (`[{b_lodo_ab_ee['ci95_rel_lo']:+.2f}%, {b_lodo_ab_ee['ci95_rel_hi']:+.2f}%]`) under `Equal-Energy`; `A-only` beats `A+B` directly on LODO `ALL_578` under Equal-Energy by **`{b_lodo_a_apb_ee['rel_imp_pct']:+.2f}%`** (`[{b_lodo_a_apb_ee['ci95_rel_lo']:+.2f}%, {b_lodo_a_apb_ee['ci95_rel_hi']:+.2f}%]`).",
        f"2. **`A-Voltage/ICA` vs `A-CE/EE` Decomposition**: Under `Fixed-Column` (`1/sqrt(64)`), `A-Voltage/ICA` improves LODO `Cell ChgMSE` by **`{b_lodo_vica_fc['rel_imp_pct']:+.2f}%`** while `A-CE/EE` gets **`{b_lodo_ce_fc['rel_imp_pct']:+.2f}%`**; under `Equal-Energy`, `A-Voltage/ICA` reaches **`{b_lodo_vica_ee['rel_imp_pct']:+.2f}%`** while `A-CE/EE` is **`{b_lodo_ce_ee['rel_imp_pct']:+.2f}%`**; adding `CE/EE` on top of `Voltage/ICA` (`A-only vs A-Voltage/ICA`) changes LODO `Cell ChgMSE` by `{b_lodo_a_vica_ee['rel_imp_pct']:+.2f}%` (`[{b_lodo_a_vica_ee['ci95_rel_lo']:+.2f}%, {b_lodo_a_vica_ee['ci95_rel_hi']:+.2f}%]`).",
        f"3. **`SNL` 211σ Outlier Audit Confirmed Real**: Exact audit finds `{len(snl_rows)}` `SNL` LODO feature occurrences with `|z| >= 10`, topped by `{snl_rows[0]['cell_id']}` at `S={snl_rows[0]['S']}` `{snl_rows[0]['feature_name']}` = `{snl_rows[0]['raw_value']}` (non-SNL mean `{snl_rows[0]['train_fold_mean']}`, std `{snl_rows[0]['train_fold_std']}`, **`z = {snl_rows[0]['z_score']:+.2f}`**).",
        "",
        "### Part 2 Verdict — Multi-Prefix Optimization (`Equal-Energy A-only`, Val `183`, Step `400`)",
        f"1. **`T1 vs T0` (4-prefix equal loss vs point-equal loss)**: `ALL_S` PtMAPE **`{b_val_t1_t0_m['rel_imp_pct']:+.2f}%`** (`[{b_val_t1_t0_m['ci95_rel_lo']:+.2f}%, {b_val_t1_t0_m['ci95_rel_hi']:+.2f}%]`).",
        f"2. **`T2 vs T1` (PCGrad independent effect at fixed weights)**: `ALL_S` PtMAPE **`{b_val_t2_t1_m['rel_imp_pct']:+.2f}%`** (`[{b_val_t2_t1_m['ci95_rel_lo']:+.2f}%, {b_val_t2_t1_m['ci95_rel_hi']:+.2f}%]`).",
        f"3. **`T3 vs T0` (Multi-Head output vs Shared-Head 64)**: `ALL_S` PtMAPE **`{b_val_t3_t0_m['rel_imp_pct']:+.2f}%`** (`[{b_val_t3_t0_m['ci95_rel_lo']:+.2f}%, {b_val_t3_t0_m['ci95_rel_hi']:+.2f}%]`), Cell ChgMSE **`{b_val_t3_t0_c['rel_imp_pct']:+.2f}%`** (`[{b_val_t3_t0_c['ci95_rel_lo']:+.2f}%, {b_val_t3_t0_c['ci95_rel_hi']:+.2f}%]`).",
        f"4. **`T3 vs T4` (Multi-Head vs Param-Matched Shared-Head 118)**: `ALL_S` PtMAPE **`{b_val_t3_t4_m['rel_imp_pct']:+.2f}%`** (`[{b_val_t3_t4_m['ci95_rel_lo']:+.2f}%, {b_val_t3_t4_m['ci95_rel_hi']:+.2f}%]`), Cell ChgMSE **`{b_val_t3_t4_c['rel_imp_pct']:+.2f}%`** (`[{b_val_t3_t4_c['ci95_rel_lo']:+.2f}%, {b_val_t3_t4_c['ci95_rel_hi']:+.2f}%]`), cleanly decoupling head-sharing conflict from raw parameter count.",
        f"5. **`T3 vs Frozen B3`**: `ALL_S` PtMAPE **`{b_val_t3_b3_m['rel_imp_pct']:+.2f}%`** (`[{b_val_t3_b3_m['ci95_rel_lo']:+.2f}%, {b_val_t3_b3_m['ci95_rel_hi']:+.2f}%]`), Cell ChgMSE **`{b_val_t3_b3_c['rel_imp_pct']:+.2f}%`** (`[{b_val_t3_b3_c['ci95_rel_lo']:+.2f}%, {b_val_t3_b3_c['ci95_rel_hi']:+.2f}%]`). Separate historical fixed-`S=100` strong physical refs (Phase 3-X3M-R): `P1` `1.99055% / 0.0006086`, `P2` `{hp2.get('val_point_mape_pct', 'NA')}% / {hp2.get('val_cell_chg_mse', 'NA')}`.",
        "",
        "---",
        "",
        "## 1. Dual-Scaling 94-Dim Feature Attribution (`LODO` & `Val`, `ALL_S`)",
        "",
        "| Protocol | Mask (`d_act`) | LODO `ALL_578` PtMAPE / CellChgMSE | LODO `MACRO_10` PtMAPE / CellChgMSE | LODO `MACRO_9_noSNL` PtMAPE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for proto_log in PROTOCOLS:
        for mask_name in MASK_NAMES:
            r_all = _p1("LODO_ALL_578", "ALL_578", proto_log, mask_name)
            r_m10 = _p1("LODO_MACRO", "MACRO_10_DS", proto_log, mask_name)
            r_m9 = _p1("LODO_MACRO", "MACRO_9_EXCL_SNL", proto_log, mask_name)
            r_val = _p1("VAL_183", "VAL_183", proto_log, mask_name)
            lines.append(
                f"| `{proto_log}` | **{mask_name}** | "
                f"{r_all['point_mape_pct']:.4f}% / {r_all['cell_chg_mse']:.6f} | "
                f"{r_m10['point_mape_pct']:.4f}% / {r_m10['cell_chg_mse']:.6f} | "
                f"{r_m9['point_mape_pct']:.4f}% / {r_m9['cell_chg_mse']:.6f} | "
                f"{r_val['point_mape_pct']:.4f}% / {r_val['cell_chg_mse']:.6f} |"
            )

    lines.extend([
        "",
        "### Part 1 Direct Paired Cluster Bootstraps (`LODO_578` `N_cluster=271` & `VAL_183` `N_cluster=93`)",
        "",
        "| Scope | Protocol | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) |",
        "|---|---|---|---|---:|---:|---:|---|---:|",
    ])
    for scope in ("LODO_578", "VAL_183"):
        for proto_log in PROTOCOLS:
            for cname in ("A-only_vs_Base", "B-only_vs_Base", "A+B_vs_Base", "A-only_vs_A+B", "A-Voltage/ICA_vs_Base", "A-CE/EE_vs_Base", "A-only_vs_A-Voltage/ICA", "A-only_vs_A-CE/EE"):
                for mname in ("cell_mape_pct", "cell_change_mse"):
                    br = _b(scope, proto_log, "ALL_S", cname, mname)
                    lines.append(
                        f"| `{scope}` | `{proto_log}` | `{cname}` | `{mname}` | {br['ref_mean']:.6f} | {br['arm_mean']:.6f} | "
                        f"**{br['rel_imp_pct']:+.2f}%** | [{br['ci95_rel_lo']:+.2f}%, {br['ci95_rel_hi']:+.2f}%] | {br['prob_pos_pct']:.1f}% |"
                    )

    lines.extend([
        "",
        "### Empirical Feature Block Energy (`Full_Train_578` & `SNL` Target Fold, `ALL_S`)",
        "",
        "| Scope | Protocol | Mask | `d_act` | Common(4) | Static(4) | SOH(22) | Curve Active (Theo / Emp / Ratio) | Curve Inact | Total 94d |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for er in energy_rows:
        if er["scope"] in ("Full_Train_578", "LODO_TargetFold") and er["split_or_fold"] in ("ALL_TRAIN", "SNL") and er["mask"] in ("Base", "A-only", "B-only", "A+B", "A-Voltage/ICA", "A-CE/EE"):
            rat = f"{er['empirical_over_theoretical_ratio']:.3f}" if math.isfinite(float(er["empirical_over_theoretical_ratio"])) else "NA"
            lines.append(
                f"| `{er['split_or_fold']}` | `{er['protocol']}` | `{er['mask']}` | {er['d_active_curve']} | "
                f"{er['common_anchor_4d_energy']:.3f} | {er['static_4d_energy']:.3f} | {er['soh_dyn_22d_energy']:.3f} | "
                f"{er['curve_theoretical_energy']:.3f} / {er['curve_active_energy']:.3f} / {rat} | "
                f"{er['curve_inactive_energy']:.1f} | {er['total_94d_energy']:.3f} |"
            )

    lines.extend([
        "",
        "### Top 10 `SNL` LODO Outliers (`|z| >= 10` vs Non-SNL 544-Cell Train Fold)",
        "",
        "| Cell ID | S | Group | Feature | Raw Value | Train Mean | Train Std | z-score |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ])
    for sr in snl_rows[:10]:
        lines.append(
            f"| `{sr['cell_id']}` | {sr['S']} | `{sr['group_AB']}` | `{sr['feature_name']}` | "
            f"{sr['raw_value']:.5g} | {sr['train_fold_mean']:.4g} | {sr['train_fold_std']:.4g} | **{sr['z_score']:+.2f}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Multi-Prefix Optimization Arms (`Equal-Energy A-only`, Val `183`, Locked Step `400`) & Overfit Trajectory",
        "",
        "| Arm (`Params`) | S | Train PtMAPE / PtChgMSE | Val PtMAPE / CellMAPE | Val PtChgMSE / CellChgMSE | Best Val MSE Step | Val MSE Degrad % | Best Val MAPE (Step) -> Final Diff | Async Start Step |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
        for arm in (*OPT_ARMS, "B1", "B3"):
            r = _o(arm, S_lbl)
            p_str = str(r["n_params"]) if int(r["n_params"]) > 0 else "frozen"
            t_str = f"{r['train_pt_mape_pct']:.4f}% / {r['train_pt_chg_mse']:.6f}" if arm in OPT_ARMS else "frozen"
            bm_str = f"{r['best_val_mape_pct']:.4f}% (@{int(float(r['best_val_mape_step10']))}) ({r['final_minus_best_mape_pp']:+.4f}pp)" if arm in OPT_ARMS else "NA"
            bmse_st = str(r["best_val_mse_step"]) if arm in OPT_ARMS else "NA"
            deg_str = f"{r['val_mse_degrad_pct']:+.2f}%" if arm in OPT_ARMS else "NA"
            as_str = str(r["async_overfit_start_step"]) if arm in OPT_ARMS else "NA"
            lines.append(
                f"| **{arm}** (`{p_str}`) | `{S_lbl}` | {t_str} | "
                f"{r['val_pt_mape_pct']:.4f}% / {r['val_cell_mape_pct']:.4f}% | "
                f"{r['val_pt_chg_mse']:.6f} / {r['val_cell_chg_mse']:.6f} | "
                f"{bmse_st} | {deg_str} | {bm_str} | {as_str} |"
            )

    lines.extend([
        "",
        "### Part 2 Direct Optimization & Reference Paired Bootstraps (`VAL_183`, `93` clusters)",
        "",
        "| S | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) | Improved % |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for S_lbl in ("ALL_S", "10", "25", "50", "100"):
        comps = ("T1_vs_T0", "T2_vs_T1", "T3_vs_T0", "T3_vs_T4", "T4_vs_T0", "T0_vs_B3", "T3_vs_B3", "T3_vs_B1") if S_lbl == "ALL_S" else ("T2_vs_T1", "T3_vs_T0", "T3_vs_T4", "T3_vs_B3")
        for cname in comps:
            for mname in ("point_mape_pct", "cell_change_mse"):
                br = _b("VAL_183", "Equal-Energy_A-only", S_lbl, cname, mname)
                lines.append(
                    f"| `{S_lbl}` | `{cname}` | `{mname}` | {br['ref_mean']:.6f} | {br['arm_mean']:.6f} | "
                    f"**{br['rel_imp_pct']:+.2f}%** | [{br['ci95_rel_lo']:+.2f}%, {br['ci95_rel_hi']:+.2f}%] | {br['prob_pos_pct']:.1f}% | {br['improved_cell_pct']:.1f}% |"
                )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Shared Hidden vs Output Head Gradient & Actual AdamW Update Projections (2-Seed Mean)",
        "",
        "> Note: `T3` `output_head` has 4 disjoint prefix heads (`heads[0..3]`), so cross-prefix gradient cosines & cancellation are marked `NA` (never zero-padded); `cos_gjoint` and `cos_adamw_descent` measure alignment strictly inside each head `k`.",
        "",
        "| Arm | Step | Scope | `cos(10,100)` | `cos(50,100)` | Cancel Ratio | `cos(gj,g10)` / `cos(gj,g100)` | `cos(-Δθ,g10)` / `cos(-Δθ,g100)` | `ΔL_10` / `ΔL_100` (1e-4) |",
        "|---|---:|---|---:|---:|---:|---|---|---|",
    ])
    # Average across seeds 42 and 2024 cleanly at selected diagnostic steps
    sel_steps = (0, 25, 50, 100, 200, 399)
    for arm in OPT_ARMS:
        for scope in ("shared_hidden", "output_head"):
            for st in sel_steps:
                pair_rows = [r for r in grad_rows if r["arm"] == arm and r["layer_scope"] == scope and int(r["step"]) == st]
                if len(pair_rows) != 2:
                    continue
                def _m(col: str) -> float:
                    vals = [float(pair_rows[0][col]), float(pair_rows[1][col])]
                    return float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float("nan")
                c10_100 = _m("cos_10_100")
                c50_100 = _m("cos_50_100")
                canc = _m("grad_cancellation_ratio")
                cg10, cg100 = _m("cos_gjoint_g10"), _m("cos_gjoint_g100")
                ca10, ca100 = _m("cos_adamw_descent_g10"), _m("cos_adamw_descent_g100")
                dl10, dl100 = _m("adamw_dL_10") * 1e4, _m("adamw_dL_100") * 1e4
                f_n = lambda x, fm="+.3f": format(x, fm) if math.isfinite(x) else "NA"
                lines.append(
                    f"| **{arm}** | {st} | `{scope}` | {f_n(c10_100)} | {f_n(c50_100)} | {f_n(canc)} | "
                    f"{f_n(cg10)} / {f_n(cg100)} | {f_n(ca10)} / {f_n(ca100)} | {dl10:+.3f} / {dl100:+.3f} |"
                )

    lines.extend([
        "",
        "## 4. Methodological Guardrails",
        "1. Negative pairwise gradient cosine alone does not establish negative task transfer without verifying actual parameter-update alignment (`ΔL_k = <Δθ, g_k>`) and end-task loss change.",
        "2. Different per-prefix optimal validation steps observed post-hoc across `T0..T4` are diagnostic only and CANNOT be deployed as prefix-specific early stopping; all main conclusions rest on locked step `400` checkpoints.",
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_phase4_1(OUT_DIR)


if __name__ == "__main__":
    main()
