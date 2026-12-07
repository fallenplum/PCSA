"""Phase 5-0 Stage 1 Orchestrator: CPU Verification of C0 (R2), C1 (R3), and C2 (Seq Mean-Pool).

STRICT STAGE-1 GATE:
  - Trains ONLY C0, C1, C2 on CPU (10-fold LODO + Val_183, dual seeds 42/2024).
  - NEVER launches C3 (Mamba2) or C4 (Shuffled Mamba2) in Stage 1.
  - Produces Stage 2 (C3/C4) compute budget & strict comparison proposal for human approval ONLY if C2 passes.

Deliverables under reports/phase5_0/:
  - phase5_0_lodo_summary.csv
  - phase5_0_paired_bootstrap.csv
  - phase5_0_horizon_decomposition.csv
  - phase5_0_compute_cost.csv
  - phase5_0_seed_consistency.csv
  - phase5_0_stage1_report.md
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3x.raw_meta_ir_cache import load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID, extract_multiprefix_raw_blocks
from scripts.phase4_0.run_phase4_0 import build_masked_trajectory_gram_at_S, stack_multiprefix_grams
from scripts.phase4_1.part1_feature_attribution import (
    average_seed_evals_exact,
    evaluate_delta_at_S_exact,
    paired_bootstrap_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_2.initial_vs_latest import (
    EXCL_STANFORD2_RWTH,
    paired_bootstrap_subset,
    summarize_subset_eval,
)
from scripts.phase4_3.state_prior_closure import (
    assemble_78d_arm,
    attach_unified_3cyc_blocks,
    fit_transform_r_base,
)
from scripts.phase5_0.causal_seq_models import (
    STAGE1_ARMS,
    STAGE1_ARM_DESC,
    STAGE1_COMPARISONS,
    count_future_c3_mamba_params,
    extract_causal_state_sequence_v3_100,
    fit_predict_c2_bmm,
    fit_predict_shallow_mlp_bmm_timed,
    fit_transform_seq_v3_100,
    run_phase5_0_horizon_decomposition,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase5_0"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _train_eval_one_split(
    base_b: Dict[str, Any],
    X_seq_tr: np.ndarray,
    m_seq_tr: np.ndarray,
    X_seq_ev: np.ndarray,
    m_seq_ev: np.ndarray,
    gram_tr: Dict[str, Any],
    M_B3: np.ndarray,
) -> Tuple[Dict[Tuple[str, int, int], np.ndarray], List[Dict[str, Any]]]:
    """Train C0 (R2), C1 (R3), and C2 for seeds 42 and 2024 on one fold/split."""
    X_r2_tr, X_r2_ev = assemble_78d_arm(base_b, "Equal-Energy", "R2")
    X_r3_tr, X_r3_ev = assemble_78d_arm(base_b, "Equal-Energy", "R3")

    preds_delta: Dict[Tuple[str, int, int], np.ndarray] = {}
    cost_logs: List[Dict[str, Any]] = []

    for arm in STAGE1_ARMS:
        for sd in (42, 2024):
            if arm == "C0":
                k_ev, meta = fit_predict_shallow_mlp_bmm_timed(X_r2_tr, gram_tr, X_r2_ev, seed=sd)
            elif arm == "C1":
                k_ev, meta = fit_predict_shallow_mlp_bmm_timed(X_r3_tr, gram_tr, X_r3_ev, seed=sd)
            else:
                k_ev, meta = fit_predict_c2_bmm(
                    X_r3_tr, X_seq_tr, m_seq_tr, gram_tr,
                    X_r3_ev, X_seq_ev, m_seq_ev, seed=sd,
                )
            for S in PREFIX_GRID:
                preds_delta[(arm, sd, S)] = k_ev[S] @ M_B3
            cost_logs.append({"arm": arm, "seed": sd, **meta})
    return preds_delta, cost_logs


def run_phase5_0_stage1(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False, "FATAL: 171 test cells must stay sealed!"
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False

    tr_sp, va_sp = p2b["train"], p2b["val"]
    ds_tr = list(tr_sp["dataset"])
    ds_va = list(va_sp["dataset"])
    ds_tr_arr = np.asarray(ds_tr)
    unique_tr_ds = sorted(set(ds_tr))
    unique_va_ds = sorted(set(ds_va))
    clusters_tr = raw_meta["train"]["aging_condition_id"]
    clusters_va = raw_meta["val"]["aging_condition_id"]
    n_tr, n_va = len(ds_tr), len(ds_va)
    M_B3 = build_b3_interp_matrix_fp64()

    t_ext0 = time.perf_counter()
    print("[Phase 5-0 Stage 1] Extracting P-SOH blocks + full 98-step causal state sequence (t=3..100)...")
    raw_tr_base = {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_base = {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID}
    raw_tr_by_S = attach_unified_3cyc_blocks(tr_sp, raw_tr_base)
    raw_va_by_S = attach_unified_3cyc_blocks(va_sp, raw_va_base)

    V_seq_tr, V_val_tr = extract_causal_state_sequence_v3_100(tr_sp)
    V_seq_va, V_val_va = extract_causal_state_sequence_v3_100(va_sp)
    seq_ext_s = time.perf_counter() - t_ext0
    print(f"[Phase 5-0 Stage 1] Feature & sequence extraction finished in {seq_ext_s:.1f}s.")

    a_tr_by_S = {S: raw_tr_by_S[S]["a_S"] for S in PREFIX_GRID}
    a_va_by_S = {S: raw_va_by_S[S]["a_S"] for S in PREFIX_GRID}
    grams_tr_by_S = {S: build_masked_trajectory_gram_at_S(tr_sp, a_tr_by_S[S], S, M_B3) for S in PREFIX_GRID}
    gram_tr_full = stack_multiprefix_grams(grams_tr_by_S)

    # =======================================================================
    # 1. Full-Train (578) -> Val (183) Reference
    # =======================================================================
    print("[Phase 5-0 Stage 1] Running Full-Train -> Val (183) for C0, C1, C2...")
    base_full = fit_transform_r_base(raw_tr_by_S, raw_va_by_S)
    Xseq_ftr, mseq_ftr, Xseq_fva, mseq_fva = fit_transform_seq_v3_100(V_seq_tr, V_val_tr, V_seq_va, V_val_va)
    val_preds, val_costs = _train_eval_one_split(base_full, Xseq_ftr, mseq_ftr, Xseq_fva, mseq_fva, gram_tr_full, M_B3)

    val_seed_eval: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    val_mean_eval: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in STAGE1_ARMS:
        for sd in (42, 2024):
            for S in PREFIX_GRID:
                val_seed_eval[(arm, sd, S)] = evaluate_delta_at_S_exact(val_preds[(arm, sd, S)], va_sp, a_va_by_S[S], S)
            val_seed_eval[(arm, sd, "ALL_S")] = pool_multiprefix_exact(
                {S: val_seed_eval[(arm, sd, S)] for S in PREFIX_GRID}, va_sp
            )
        for S_k in (*PREFIX_GRID, "ALL_S"):
            val_mean_eval[(arm, S_k)] = average_seed_evals_exact(
                val_seed_eval[(arm, 42, S_k)], val_seed_eval[(arm, 2024, S_k)]
            )

    # =======================================================================
    # 2. Primary 10-Fold LODO on 578 Train Cells (Stage 1: C0, C1, C2 ONLY)
    # =======================================================================
    print("[Phase 5-0 Stage 1] Running 10-Fold LODO on C0, C1, C2 (2 seeds each)...")
    lodo_oof_delta: Dict[Tuple[str, int, int], np.ndarray] = {
        (arm, sd, S): np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64)
        for arm in STAGE1_ARMS
        for sd in (42, 2024)
        for S in PREFIX_GRID
    }
    lodo_costs: List[Dict[str, Any]] = []

    for f_i, ds_tgt in enumerate(unique_tr_ds, start=1):
        tf = time.perf_counter()
        ev_idx = np.where(ds_tr_arr == ds_tgt)[0]
        tr_idx = np.where(ds_tr_arr != ds_tgt)[0]
        base_f = fit_transform_r_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)
        Xseq_tr_f, mseq_tr_f, Xseq_ev_f, mseq_ev_f = fit_transform_seq_v3_100(
            V_seq_tr, V_val_tr, V_seq_tr, V_val_tr, tr_idx=tr_idx, ev_idx=ev_idx,
        )
        g_f_tr = stack_multiprefix_grams(grams_tr_by_S, idx=tr_idx)

        f_preds, f_costs = _train_eval_one_split(base_f, Xseq_tr_f, mseq_tr_f, Xseq_ev_f, mseq_ev_f, g_f_tr, M_B3)
        for fc in f_costs:
            lodo_costs.append({"fold": ds_tgt, **fc})
        for arm in STAGE1_ARMS:
            for sd in (42, 2024):
                for S in PREFIX_GRID:
                    lodo_oof_delta[(arm, sd, S)][ev_idx] = f_preds[(arm, sd, S)]
        print(f"  [LODO] Fold {f_i:2d}/10 ({ds_tgt:10s}, N={len(ev_idx):3d}) in {time.perf_counter()-tf:.1f}s")

    lodo_seed_eval: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    lodo_mean_eval: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in STAGE1_ARMS:
        for sd in (42, 2024):
            for S in PREFIX_GRID:
                lodo_seed_eval[(arm, sd, S)] = evaluate_delta_at_S_exact(lodo_oof_delta[(arm, sd, S)], tr_sp, a_tr_by_S[S], S)
            lodo_seed_eval[(arm, sd, "ALL_S")] = pool_multiprefix_exact(
                {S: lodo_seed_eval[(arm, sd, S)] for S in PREFIX_GRID}, tr_sp
            )
        for S_k in (*PREFIX_GRID, "ALL_S"):
            lodo_mean_eval[(arm, S_k)] = average_seed_evals_exact(
                lodo_seed_eval[(arm, 42, S_k)], lodo_seed_eval[(arm, 2024, S_k)]
            )

    # =======================================================================
    # 3. Export Summary, Seed Consistency & Compute Cost CSVs
    # =======================================================================
    summary_rows: List[Dict[str, Any]] = []
    for arm in STAGE1_ARMS:
        for sd_lbl in ("42", "2024", "mean"):
            for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
                S_k: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
                ev_l = lodo_mean_eval[(arm, S_k)] if sd_lbl == "mean" else lodo_seed_eval[(arm, int(sd_lbl), S_k)]
                sub_all = summarize_subset_eval(ev_l, ds_tr, exclude_datasets=())
                sub_sens = summarize_subset_eval(ev_l, ds_tr, exclude_datasets=EXCL_STANFORD2_RWTH)

                summary_rows.append({
                    "scope": "LODO_ALL_578", "target_dataset": "ALL_578",
                    "arm": arm, "seed": sd_lbl, "S": S_lbl, "n_cells": sub_all["n_cells"],
                    "point_mape_pct": round(sub_all["point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_all["cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_all["point_change_mse"], 7),
                    "cell_chg_mse": round(sub_all["cell_change_mse"], 7),
                })
                summary_rows.append({
                    "scope": "LODO_MACRO", "target_dataset": "MACRO_10_DS",
                    "arm": arm, "seed": sd_lbl, "S": S_lbl, "n_cells": sub_all["n_datasets"],
                    "point_mape_pct": round(sub_all["macro_point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_all["macro_cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_all["macro_point_change_mse"], 7),
                    "cell_chg_mse": round(sub_all["macro_cell_change_mse"], 7),
                })
                summary_rows.append({
                    "scope": "LODO_SENSITIVITY_SUBSET", "target_dataset": "EXCL_STANFORD2_RWTH",
                    "arm": arm, "seed": sd_lbl, "S": S_lbl, "n_cells": sub_sens["n_cells"],
                    "point_mape_pct": round(sub_sens["point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_sens["cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_sens["point_change_mse"], 7),
                    "cell_chg_mse": round(sub_sens["cell_change_mse"], 7),
                })
                summary_rows.append({
                    "scope": "LODO_SENSITIVITY_MACRO", "target_dataset": "MACRO_8_EXCL_STANFORD2_RWTH",
                    "arm": arm, "seed": sd_lbl, "S": S_lbl, "n_cells": sub_sens["n_datasets"],
                    "point_mape_pct": round(sub_sens["macro_point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_sens["macro_cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_sens["macro_point_change_mse"], 7),
                    "cell_chg_mse": round(sub_sens["macro_cell_change_mse"], 7),
                })

                ev_v = val_mean_eval[(arm, S_k)] if sd_lbl == "mean" else val_seed_eval[(arm, int(sd_lbl), S_k)]
                sub_va = summarize_subset_eval(ev_v, ds_va, exclude_datasets=())
                summary_rows.append({
                    "scope": "VAL_183", "target_dataset": "VAL_183",
                    "arm": arm, "seed": sd_lbl, "S": S_lbl, "n_cells": sub_va["n_cells"],
                    "point_mape_pct": round(sub_va["point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_va["cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_va["point_change_mse"], 7),
                    "cell_chg_mse": round(sub_va["cell_change_mse"], 7),
                })

                if sd_lbl == "mean":
                    for ds in unique_tr_ds:
                        d_ov = ev_l["by_dataset"][ds]
                        summary_rows.append({
                            "scope": "LODO_DS", "target_dataset": ds,
                            "arm": arm, "seed": "mean", "S": S_lbl, "n_cells": d_ov["n_cells"],
                            "point_mape_pct": round(d_ov["point_mape_pct"], 5),
                            "cell_mape_pct": round(d_ov["cell_mape_pct"], 5),
                            "point_chg_mse": round(d_ov["point_change_mse"], 7),
                            "cell_chg_mse": round(d_ov["cell_change_mse"], 7),
                        })
                    for ds in unique_va_ds:
                        d_ov = ev_v["by_dataset"][ds]
                        summary_rows.append({
                            "scope": "VAL_DS", "target_dataset": ds,
                            "arm": arm, "seed": "mean", "S": S_lbl, "n_cells": d_ov["n_cells"],
                            "point_mape_pct": round(d_ov["point_mape_pct"], 5),
                            "cell_mape_pct": round(d_ov["cell_mape_pct"], 5),
                            "point_chg_mse": round(d_ov["point_change_mse"], 7),
                            "cell_chg_mse": round(d_ov["cell_change_mse"], 7),
                        })

    _write_csv(dest_dir / "phase5_0_lodo_summary.csv", summary_rows)

    # Seed consistency table
    seed_rows: List[Dict[str, Any]] = []
    for scope, ds_lbl in (
        ("LODO_ALL_578", "ALL_578"),
        ("LODO_MACRO", "MACRO_10_DS"),
        ("LODO_SENSITIVITY_SUBSET", "EXCL_STANFORD2_RWTH"),
        ("VAL_183", "VAL_183"),
    ):
        for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
            for arm in STAGE1_ARMS:
                r42 = next(r for r in summary_rows if r["scope"] == scope and r["target_dataset"] == ds_lbl and r["arm"] == arm and r["seed"] == "42" and r["S"] == S_lbl)
                r24 = next(r for r in summary_rows if r["scope"] == scope and r["target_dataset"] == ds_lbl and r["arm"] == arm and r["seed"] == "2024" and r["S"] == S_lbl)
                rmn = next(r for r in summary_rows if r["scope"] == scope and r["target_dataset"] == ds_lbl and r["arm"] == arm and r["seed"] == "mean" and r["S"] == S_lbl)
                seed_rows.append({
                    "scope": scope, "target_dataset": ds_lbl, "S": S_lbl, "arm": arm,
                    "pt_mape_seed42": r42["point_mape_pct"],
                    "pt_mape_seed2024": r24["point_mape_pct"],
                    "pt_mape_mean": rmn["point_mape_pct"],
                    "pt_mape_seed_abs_diff": round(abs(r42["point_mape_pct"] - r24["point_mape_pct"]), 5),
                    "cell_chg_mse_seed42": r42["cell_chg_mse"],
                    "cell_chg_mse_seed2024": r24["cell_chg_mse"],
                    "cell_chg_mse_mean": rmn["cell_chg_mse"],
                    "cell_chg_mse_seed_abs_diff": round(abs(r42["cell_chg_mse"] - r24["cell_chg_mse"]), 7),
                })
    _write_csv(dest_dir / "phase5_0_seed_consistency.csv", seed_rows)

    # Compute cost table
    pspec = count_future_c3_mamba_params()
    cost_rows: List[Dict[str, Any]] = []
    for arm in STAGE1_ARMS:
        sub_l = [c for c in lodo_costs if c["arm"] == arm]
        sub_v = [c for c in val_costs if c["arm"] == arm]
        cost_rows.append({
            "arm": arm,
            "status": "EXECUTED_STAGE1",
            "n_params": sub_l[0]["n_params"],
            "lodo_20runs_total_train_s": round(float(sum(c["train_time_s"] for c in sub_l)), 2),
            "lodo_per_run_mean_train_s": round(float(np.mean([c["train_time_s"] for c in sub_l])), 3),
            "val_2runs_total_train_s": round(float(sum(c["train_time_s"] for c in sub_v)), 2),
            "infer_ms_per_cell_prefix": round(float(np.mean([c["infer_time_ms_per_cell_prefix"] for c in sub_l])), 4),
            "empirical_h_seq_energy": round(float(np.mean([c["h_seq_energy"] for c in sub_l])), 4),
        })
    cost_rows.append({
        "arm": "C3_DenseMamba2_Spec",
        "status": "PROPOSED_STAGE2_NOT_RUN",
        "n_params": pspec["c3_total_params"],
        "lodo_20runs_total_train_s": -1.0,
        "lodo_per_run_mean_train_s": -1.0,
        "val_2runs_total_train_s": -1.0,
        "infer_ms_per_cell_prefix": -1.0,
        "empirical_h_seq_energy": -1.0,
    })
    _write_csv(dest_dir / "phase5_0_compute_cost.csv", cost_rows)

    # =======================================================================
    # 4. Exact Paired Cluster Bootstraps + Horizon Decomposition
    # =======================================================================
    print("[Phase 5-0 Stage 1] Running paired cluster bootstraps & fixed-horizon decomposition...")
    boot_rows: List[Dict[str, Any]] = []
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_k = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        for cname, ref_arm, tgt_arm in STAGE1_COMPARISONS:
            boot_rows.extend(paired_bootstrap_exact(
                "LODO_578", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="Equal-Energy", include_ds=(S_lbl == "ALL_S"),
            ))
            boot_rows.extend(paired_bootstrap_subset(
                "LODO_SENSITIVITY", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="Equal-Energy",
                exclude_datasets=EXCL_STANFORD2_RWTH, group_label="EXCL_STANFORD2_RWTH",
            ))
            boot_rows.extend(paired_bootstrap_exact(
                "VAL_183", S_lbl, cname, val_mean_eval[(ref_arm, S_k)], val_mean_eval[(tgt_arm, S_k)],
                clusters_va, ds_va, protocol="Equal-Energy", include_ds=(S_lbl == "ALL_S"),
            ))
    _write_csv(dest_dir / "phase5_0_paired_bootstrap.csv", boot_rows)

    hz_rows = run_phase5_0_horizon_decomposition(tr_sp, clusters_tr, lodo_oof_delta, unique_tr_ds)
    _write_csv(dest_dir / "phase5_0_horizon_decomposition.csv", hz_rows)

    elapsed = time.perf_counter() - t0
    _write_stage1_report(
        dest_dir / "phase5_0_stage1_report.md",
        elapsed_s=elapsed,
        seq_ext_s=seq_ext_s,
        summary_rows=summary_rows,
        boot_rows=boot_rows,
        hz_rows=hz_rows,
        cost_rows=cost_rows,
        seed_rows=seed_rows,
        pspec=pspec,
        unique_tr_ds=unique_tr_ds,
    )
    print(f"[Phase 5-0 Stage 1] Completed in {elapsed:.1f}s -> {dest_dir / 'phase5_0_stage1_report.md'}")
    return {"elapsed_s": elapsed}


def _write_stage1_report(
    path: Path,
    *,
    elapsed_s: float,
    seq_ext_s: float,
    summary_rows: List[Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    hz_rows: List[Dict[str, Any]],
    cost_rows: List[Dict[str, Any]],
    seed_rows: List[Dict[str, Any]],
    pspec: Dict[str, int],
    unique_tr_ds: List[str],
) -> None:
    def _s(scope: str, ds: str, arm: str, S_lbl: str = "ALL_S", sd: str = "mean") -> Dict[str, Any]:
        for r in summary_rows:
            if r["scope"] == scope and r["target_dataset"] == ds and r["arm"] == arm and r["seed"] == sd and r["S"] == S_lbl:
                return r
        raise KeyError((scope, ds, arm, S_lbl, sd))

    def _b(scope: str, S_lbl: str, comp: str, metric: str, grp: str = "ALL") -> Dict[str, Any]:
        for r in boot_rows:
            if r["eval_scope"] == scope and r["S"] == S_lbl and r["comparison"] == comp and r["metric"] == metric and r["group"] == grp:
                return r
        raise KeyError((scope, S_lbl, comp, metric, grp))

    def _fmt_ci(br: Dict[str, Any]) -> str:
        lo, hi = br["ci95_rel_lo"], br["ci95_rel_hi"]
        if math.isfinite(lo) and math.isfinite(hi):
            return f"`{br['rel_imp_pct']:+.2f}%` (`[{lo:+.2f}%, {hi:+.2f}%]`, p+={br['prob_pos_pct']:.1f}%)"
        return f"`{br['rel_imp_pct']:+.2f}%` (`N_clust=1, NaN CI`)"

    b20_c = _b("LODO_578", "ALL_S", "C2 vs C0", "cell_change_mse")
    b21_c = _b("LODO_578", "ALL_S", "C2 vs C1", "cell_change_mse")
    b20_m = _b("LODO_578", "ALL_S", "C2 vs C0", "point_mape_pct")
    b21_m = _b("LODO_578", "ALL_S", "C2 vs C1", "point_mape_pct")
    b20_s = _b("LODO_SENSITIVITY", "ALL_S", "C2 vs C0", "cell_change_mse", "EXCL_STANFORD2_RWTH")
    b21_s = _b("LODO_SENSITIVITY", "ALL_S", "C2 vs C1", "cell_change_mse", "EXCL_STANFORD2_RWTH")

    m0 = _s("LODO_MACRO", "MACRO_10_DS", "C0")
    m1 = _s("LODO_MACRO", "MACRO_10_DS", "C1")
    m2 = _s("LODO_MACRO", "MACRO_10_DS", "C2")

    s42_wins_both = (
        _s("LODO_ALL_578", "ALL_578", "C2", "ALL_S", "42")["cell_chg_mse"] < _s("LODO_ALL_578", "ALL_578", "C0", "ALL_S", "42")["cell_chg_mse"]
        and _s("LODO_ALL_578", "ALL_578", "C2", "ALL_S", "42")["cell_chg_mse"] < _s("LODO_ALL_578", "ALL_578", "C1", "ALL_S", "42")["cell_chg_mse"]
    )
    s24_wins_both = (
        _s("LODO_ALL_578", "ALL_578", "C2", "ALL_S", "2024")["cell_chg_mse"] < _s("LODO_ALL_578", "ALL_578", "C0", "ALL_S", "2024")["cell_chg_mse"]
        and _s("LODO_ALL_578", "ALL_578", "C2", "ALL_S", "2024")["cell_chg_mse"] < _s("LODO_ALL_578", "ALL_578", "C1", "ALL_S", "2024")["cell_chg_mse"]
    )
    macro_wins_both = (m2["cell_chg_mse"] < m0["cell_chg_mse"]) and (m2["cell_chg_mse"] < m1["cell_chg_mse"])
    sens_wins_both = (float(b20_s["rel_imp_pct"]) > 0.0) and (float(b21_s["rel_imp_pct"]) > 0.0)

    # Gate checks: does C2 stably beat BOTH C0 (R2) and C1 (R3)?
    strict_ci_pass = (float(b20_c["ci95_rel_lo"]) > 0.0) and (float(b21_c["ci95_rel_lo"]) > 0.0)
    gate_pass = strict_ci_pass and macro_wins_both and sens_wins_both and s42_wins_both and s24_wins_both

    gate_label = (
        "PASS (STAGE 1 GATE CLEARED -> AWAITING HUMAN APPROVAL FOR STAGE 2 C3/C4)"
        if gate_pass
        else "FAIL (STAGE 1 GATE NOT CLEARED -> HOLD MAMBA2 C3/C4 TRAINING)"
    )

    lines: List[str] = [
        "# Phase 5-0 (Stage 1: CPU Verification of C0 / C1 / C2) Report",
        "",
        "> [!IMPORTANT]",
        f"> - **Stage 1 Scope & Sealed Test**: CPU-only (`{elapsed_s:.1f}s` total; 98-step seq extraction `{seq_ext_s:.1f}s`), V10 `578 train / 183 val / 171 test (test_accessed = False)`, `S in {{10, 25, 50, 100}}`. Zero `C3/C4` Mamba2 training performed in this stage.",
        "> - **Mandatory Relative-SOC ICA Disclaimer**: All 24d state sequence features `v_t` (`t=3..100`) are computed on a **relative SOC (0..1) uniform-voltage-bin proxy**, NOT absolute capacity `Ah`, and are NOT strict physical ICA.",
        "> - **Sensitivity Disclaimer**: `EXCL_STANFORD2_RWTH` (8 datasets / `429` cells) is strictly a sensitivity check and never replaces primary 10-dataset LODO.",
        "",
        "## 1. Stage 1 Gate Verdict",
        "",
        f"**Stage 1 Gate Decision**: **`{gate_label}`**",
        "",
        f"- **`C2 vs C0 (R2 Latest)` (`LODO ALL_578`, `ALL_S`)**: Cell ChgMSE {_fmt_ci(b20_c)}; PtMAPE {_fmt_ci(b20_m)}; `EXCL_STANFORD2_RWTH` {_fmt_ci(b20_s)}.",
        f"- **`C2 vs C1 (R3 Init+Latest)` (`LODO ALL_578`, `ALL_S`)**: Cell ChgMSE {_fmt_ci(b21_c)}; PtMAPE {_fmt_ci(b21_m)}; `EXCL_STANFORD2_RWTH` {_fmt_ci(b21_s)}.",
        f"- **`MACRO_10_DS` Cell ChgMSE**: `C0={m0['cell_chg_mse']:.6f}`, `C1={m1['cell_chg_mse']:.6f}`, `C2={m2['cell_chg_mse']:.6f}` (`wins_both={macro_wins_both}`).",
        f"- **Dual-Seed Consistency (`C2 < min(C0, C1)` on `ALL_578 CellChgMSE`)**: `seed42={s42_wins_both}`, `seed2024={s24_wins_both}`.",
        "",
        "---",
        "",
        "## 2. Primary 10-Fold LODO & `VAL_183` Performance (`ALL_S`, 2-Seed Mean)",
        "",
        "| Arm | Description | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10_DS` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` PtMAPE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in STAGE1_ARMS:
        la = _s("LODO_ALL_578", "ALL_578", arm)
        lm = _s("LODO_MACRO", "MACRO_10_DS", arm)
        ls = _s("LODO_SENSITIVITY_SUBSET", "EXCL_STANFORD2_RWTH", arm)
        va = _s("VAL_183", "VAL_183", arm)
        lines.append(
            f"| `{arm}` | {STAGE1_ARM_DESC[arm]} | "
            f"{la['point_mape_pct']:.3f}% / {la['cell_mape_pct']:.3f}% / {la['point_chg_mse']:.6f} / {la['cell_chg_mse']:.6f} | "
            f"{lm['point_mape_pct']:.3f}% / {lm['cell_chg_mse']:.6f} | "
            f"{ls['point_mape_pct']:.3f}% / {ls['cell_chg_mse']:.6f} | "
            f"{va['point_mape_pct']:.3f}% / {va['cell_chg_mse']:.6f} |"
        )

    lines.extend([
        "",
        "### Per-Prefix Breakdown & Paired Comparisons (`LODO ALL_578`)",
        "",
        "| `S` | `C0` (`R2`) CellChgMSE | `C1` (`R3`) CellChgMSE | `C2` (`Pool`) CellChgMSE | `C2 vs C0` CellChgMSE | `C2 vs C1` CellChgMSE | `C2 vs C1` PtMAPE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for S_lbl in ("10", "25", "50", "100"):
        r0 = _s("LODO_ALL_578", "ALL_578", "C0", S_lbl)
        r1 = _s("LODO_ALL_578", "ALL_578", "C1", S_lbl)
        r2 = _s("LODO_ALL_578", "ALL_578", "C2", S_lbl)
        b20 = _b("LODO_578", S_lbl, "C2 vs C0", "cell_change_mse")
        b21 = _b("LODO_578", S_lbl, "C2 vs C1", "cell_change_mse")
        m21 = _b("LODO_578", S_lbl, "C2 vs C1", "point_mape_pct")
        lines.append(
            f"| `{S_lbl}` | {r0['cell_chg_mse']:.6f} | {r1['cell_chg_mse']:.6f} | {r2['cell_chg_mse']:.6f} | "
            f"{_fmt_ci(b20)} | {_fmt_ci(b21)} | {_fmt_ci(m21)} |"
        )

    lines.extend([
        "",
        "### Per-Dataset Paired Improvement (`ALL_S`, `LODO_578`)",
        "",
        "| Dataset (`N`) | `C0` (`R2`) | `C1` (`R3`) | `C2` (`Pool`) | `C2 vs C0` (95% CI) | `C2 vs C1` (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for ds in unique_tr_ds:
        r0 = _s("LODO_DS", ds, "C0")
        r1 = _s("LODO_DS", ds, "C1")
        r2 = _s("LODO_DS", ds, "C2")
        b20 = _b("LODO_578", "ALL_S", "C2 vs C0", "cell_change_mse", ds)
        b21 = _b("LODO_578", "ALL_S", "C2 vs C1", "cell_change_mse", ds)
        lines.append(
            f"| {ds} (`{r0['n_cells']}`) | {r0['cell_chg_mse']:.6f} | {r1['cell_chg_mse']:.6f} | {r2['cell_chg_mse']:.6f} | "
            f"{_fmt_ci(b20)} | {_fmt_ci(b21)} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Fixed-Horizon (`h=100, 500, 1000`) & Dual-Seed Consistency",
        "",
        "| `S` | Horizon (`N`) | Arm | Total ChgMSE | Between Bias MSE (`%`) | Within Demeaned MSE | Within Spearman $\\rho$ Macro (Cell-Wt) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ])
    for S_v in (10, 100):
        for h_l in ("h=100", "h=500", "h=1000", "ALL_FUTURE"):
            for arm in STAGE1_ARMS:
                sub = [r for r in hz_rows if r["subset"] == "ALL_VALID_DS" and r["S"] == S_v and r["horizon"] == h_l and r["arm"] == arm]
                if sub:
                    r = sub[0]
                    lines.append(
                        f"| `{S_v}` | `{h_l}` (`{r['n_valid_cells']}`) | `{arm}` | {r['total_chg_mse']:.6f} | "
                        f"{r['between_bias_mse']:.6f} ({r['between_share_pct']:.1f}%) | {r['within_demeaned_mse']:.6f} | "
                        f"{r['within_spearman_macro']:.4f} ({r['within_spearman_cell_wt']:.4f}) |"
                    )

    lines.extend([
        "",
        "### Dual-Seed Consistency (`seed42` vs `seed2024`, `ALL_S`)",
        "",
        "| Scope | Arm | `seed42` PtMAPE / CellChgMSE | `seed2024` PtMAPE / CellChgMSE | `|Diff|` PtMAPE / CellChgMSE |",
        "|---|---|---:|---:|---:|",
    ])
    for r in seed_rows:
        if r["S"] == "ALL_S":
            lines.append(
                f"| {r['scope']} | `{r['arm']}` | {r['pt_mape_seed42']:.3f}% / {r['cell_chg_mse_seed42']:.6f} | "
                f"{r['pt_mape_seed2024']:.3f}% / {r['cell_chg_mse_seed2024']:.6f} | "
                f"{r['pt_mape_seed_abs_diff']:.4f}pp / {r['cell_chg_mse_seed_abs_diff']:.6f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Parameter Count, Training Time & Inference Cost (Plus Conditional Stage-2 Budget)",
        "",
        "| Arm | Status | Params | 20-Run LODO Train (s) | Per-Run Train (s) | Infer (ms/cell-prefix) | `h_seq` Energy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in cost_rows:
        lines.append(
            f"| `{r['arm']}` | {r['status']} | {r['n_params']} | {r['lodo_20runs_total_train_s']} | "
            f"{r['lodo_per_run_mean_train_s']} | {r['infer_ms_per_cell_prefix']} | {r['empirical_h_seq_energy']} |"
        )

    lines.extend([
        "",
        "### Conditional Stage 2 (`C3` & `C4`) Compute Budget & Strict Protocol (NOT EXECUTED — AWAITING APPROVAL)",
        f"- **Matched Architecture (`d_seq=16`)**: `C2` total params = **`{pspec['c2_total_params']}`** (`seq_enc={pspec['c2_seq_enc_params']}`, `head={pspec['c2_head_params']}`) vs native `C3` (`DenseMamba2(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8)`, zero modification to internal `Δ/A/B/C`) total params = **`{pspec['c3_total_params']}`** (`seq_enc={pspec['c3_mamba_enc_params']}`, `head={pspec['c3_head_params']}`), full-model gap = **`{100.0*abs(pspec['c2_total_params']-pspec['c3_total_params'])/pspec['c3_total_params']:.2f}%`**. Sequence branch feeds causal last-valid token `h_S` (`d_seq=16`, LayerNorm-normalized `/ sqrt(16)`) alongside `C1` (`78d`) into the exact identical `94 -> 64 -> 36` head.",
        "- **`C4` Independent Shuffled Negative Control**: Keeps `v_3` (index `0`) and `v_S` (index `S-3`) strictly fixed, and applies a deterministic per-`(cell, S, seed)` random permutation ONLY to intermediate causal tokens `v_4..v_{S-1}` (`L_S >= 4`). Zero cycle-index embeddings or time-positional encodings that could leak original order; trained and evaluated completely independently across 10 LODO folds × 2 seeds + Val.",
        "- **Measured Resource Budget (per arm: 20 LODO runs + 2 Val runs)**: Sequential single-thread CPU benchmark of `DenseMamba2(16,8)` measures `~0.468s/step` (`~187s/run`, i.e., **~69 min per arm / ~138 min for C3+C4** on 1 CPU thread), whereas CUDA GPU (`torch.cuda.is_available() == True`) executes the dense `98x98` causal SSD kernel in **~2–4 min per arm** (`< 10 min` for full `C3+C4` 10-fold LODO × 2 seeds).",
        "",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_phase5_0_stage1()
