"""Phase 5-0 Stage 2 — Phase A: CPU Capacity & Endpoint-Repeat Controls.

Runs on CPU ONLY:
  - C2 (full causal sequence v_3..v_S, 11,052 params)
  - C2-EndpointRepeat (v_3 & v_S repeated only, zero intermediate steps, 11,052 params)
  - C1-Wide (R3 endpoints-only widened 78->96->36, 11,076 params)

Enforces HARD GATE: C2 must show positive LODO gain over BOTH C2-EndpointRepeat AND C1-Wide
before GPU Stage 2 (C2-GPU / C3 / C4) is permitted to run.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import json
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
    fit_predict_c2_bmm,
    fit_predict_shallow_mlp_bmm_timed,
    fit_transform_seq_v3_100,
)
from scripts.phase5_0_stage2.temporal_models import (
    CPU_CONTROL_ARMS,
    EXCL_HUST_ISU_ILCC,
    fit_predict_c2_endpoint_repeat_bmm,
    load_or_extract_causal_seq_cache,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase5_0_stage2"
CPU_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("C2 vs C2-EndpointRepeat", "C2-EndpointRepeat", "C2"),
    ("C2 vs C1-Wide", "C1-Wide", "C2"),
    ("C2-EndpointRepeat vs C1-Wide", "C1-Wide", "C2-EndpointRepeat"),
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _train_eval_cpu_controls_split(
    base_b: Dict[str, Any],
    X_seq_tr: np.ndarray,
    m_seq_tr: np.ndarray,
    X_seq_ev: np.ndarray,
    m_seq_ev: np.ndarray,
    gram_tr: Dict[str, Any],
    M_B3: np.ndarray,
) -> Tuple[Dict[Tuple[str, int, int], np.ndarray], List[Dict[str, Any]]]:
    X_r3_tr, X_r3_ev = assemble_78d_arm(base_b, "Equal-Energy", "R3")
    preds_delta: Dict[Tuple[str, int, int], np.ndarray] = {}
    cost_logs: List[Dict[str, Any]] = []

    for arm in CPU_CONTROL_ARMS:
        for sd in (42, 2024):
            if arm == "C2":
                k_ev, meta = fit_predict_c2_bmm(
                    X_r3_tr, X_seq_tr, m_seq_tr, gram_tr,
                    X_r3_ev, X_seq_ev, m_seq_ev, seed=sd,
                )
            elif arm == "C2-EndpointRepeat":
                k_ev, meta = fit_predict_c2_endpoint_repeat_bmm(
                    X_r3_tr, X_seq_tr, m_seq_tr, gram_tr,
                    X_r3_ev, X_seq_ev, m_seq_ev, seed=sd,
                )
            else:  # C1-Wide: 78 -> 96 -> 36 (11,076 params)
                k_ev, meta = fit_predict_shallow_mlp_bmm_timed(
                    X_r3_tr, gram_tr, X_r3_ev, hidden_dim=96, seed=sd,
                )
            for S in PREFIX_GRID:
                preds_delta[(arm, sd, S)] = k_ev[S] @ M_B3
            cost_logs.append({"arm": arm, "seed": sd, **meta})
    return preds_delta, cost_logs


def run_cpu_controls(out_dir: Optional[Path] = None) -> Dict[str, Any]:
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
    clusters_tr = raw_meta["train"]["aging_condition_id"]
    clusters_va = raw_meta["val"]["aging_condition_id"]
    n_tr = len(ds_tr)
    M_B3 = build_b3_interp_matrix_fp64()

    print("[Phase 5-0 Stage 2 CPU] Loading/extracting causal blocks & 98-step sequences...")
    raw_tr_base = {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_base = {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID}
    raw_tr_by_S = attach_unified_3cyc_blocks(tr_sp, raw_tr_base)
    raw_va_by_S = attach_unified_3cyc_blocks(va_sp, raw_va_base)

    seq_cache = load_or_extract_causal_seq_cache(tr_sp, va_sp)
    V_seq_tr, V_val_tr = seq_cache["V_seq_tr"], seq_cache["V_val_tr"]
    V_seq_va, V_val_va = seq_cache["V_seq_va"], seq_cache["V_val_va"]

    a_tr_by_S = {S: raw_tr_by_S[S]["a_S"] for S in PREFIX_GRID}
    a_va_by_S = {S: raw_va_by_S[S]["a_S"] for S in PREFIX_GRID}
    grams_tr_by_S = {S: build_masked_trajectory_gram_at_S(tr_sp, a_tr_by_S[S], S, M_B3) for S in PREFIX_GRID}
    gram_tr_full = stack_multiprefix_grams(grams_tr_by_S)

    # 1. Full-Train -> Val (183)
    print("[Phase 5-0 Stage 2 CPU] Running Full-Train -> Val (183) for C2, C2-EndpointRepeat, C1-Wide...")
    base_full = fit_transform_r_base(raw_tr_by_S, raw_va_by_S)
    Xseq_ftr, mseq_ftr, Xseq_fva, mseq_fva = fit_transform_seq_v3_100(V_seq_tr, V_val_tr, V_seq_va, V_val_va)
    val_preds, val_costs = _train_eval_cpu_controls_split(base_full, Xseq_ftr, mseq_ftr, Xseq_fva, mseq_fva, gram_tr_full, M_B3)

    val_seed_eval: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    val_mean_eval: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in CPU_CONTROL_ARMS:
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

    # 2. 10-Fold LODO on CPU
    print("[Phase 5-0 Stage 2 CPU] Running 10-Fold LODO for C2, C2-EndpointRepeat, C1-Wide...")
    lodo_oof_delta: Dict[Tuple[str, int, int], np.ndarray] = {
        (arm, sd, S): np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64)
        for arm in CPU_CONTROL_ARMS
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
        f_preds, f_costs = _train_eval_cpu_controls_split(base_f, Xseq_tr_f, mseq_tr_f, Xseq_ev_f, mseq_ev_f, g_f_tr, M_B3)
        for fc in f_costs:
            lodo_costs.append({"fold": ds_tgt, **fc})
        for arm in CPU_CONTROL_ARMS:
            for sd in (42, 2024):
                for S in PREFIX_GRID:
                    lodo_oof_delta[(arm, sd, S)][ev_idx] = f_preds[(arm, sd, S)]
        print(f"  [CPU-LODO] Fold {f_i:2d}/10 ({ds_tgt:10s}, N={len(ev_idx):3d}) in {time.perf_counter()-tf:.1f}s")

    lodo_seed_eval: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    lodo_mean_eval: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in CPU_CONTROL_ARMS:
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

    # 3. Export Summary & Bootstraps
    summary_rows: List[Dict[str, Any]] = []
    for arm in CPU_CONTROL_ARMS:
        sub_c = [c for c in lodo_costs if c["arm"] == arm]
        n_p = int(sub_c[0]["n_params"])
        tr_tot_s = round(float(sum(c["train_time_s"] for c in sub_c)), 2)
        for sd_lbl in ("42", "2024", "mean"):
            for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
                S_k: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
                ev_l = lodo_mean_eval[(arm, S_k)] if sd_lbl == "mean" else lodo_seed_eval[(arm, int(sd_lbl), S_k)]
                for sc, ds_lbl, ex_ds in (
                    ("LODO_ALL_578", "ALL_578", ()),
                    ("LODO_SENSITIVITY_SUBSET", "EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH),
                    ("LODO_SENSITIVITY_SUBSET", "EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC),
                ):
                    sub = summarize_subset_eval(ev_l, ds_tr, exclude_datasets=ex_ds)
                    summary_rows.append({
                        "scope": sc, "target_dataset": ds_lbl,
                        "arm": arm, "n_params": n_p, "seed": sd_lbl, "S": S_lbl,
                        "n_cells": sub["n_cells"],
                        "point_mape_pct": round(sub["point_mape_pct"], 5),
                        "cell_mape_pct": round(sub["cell_mape_pct"], 5),
                        "point_chg_mse": round(sub["point_change_mse"], 7),
                        "cell_chg_mse": round(sub["cell_change_mse"], 7),
                        "lodo_20runs_train_s": tr_tot_s,
                    })
                    if ex_ds == ():
                        summary_rows.append({
                            "scope": "LODO_MACRO", "target_dataset": "MACRO_10_DS",
                            "arm": arm, "n_params": n_p, "seed": sd_lbl, "S": S_lbl,
                            "n_cells": sub["n_datasets"],
                            "point_mape_pct": round(sub["macro_point_mape_pct"], 5),
                            "cell_mape_pct": round(sub["macro_cell_mape_pct"], 5),
                            "point_chg_mse": round(sub["macro_point_change_mse"], 7),
                            "cell_chg_mse": round(sub["macro_cell_change_mse"], 7),
                            "lodo_20runs_train_s": tr_tot_s,
                        })

                ev_v = val_mean_eval[(arm, S_k)] if sd_lbl == "mean" else val_seed_eval[(arm, int(sd_lbl), S_k)]
                sub_va = summarize_subset_eval(ev_v, ds_va, exclude_datasets=())
                summary_rows.append({
                    "scope": "VAL_183", "target_dataset": "VAL_183",
                    "arm": arm, "n_params": n_p, "seed": sd_lbl, "S": S_lbl,
                    "n_cells": sub_va["n_cells"],
                    "point_mape_pct": round(sub_va["point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_va["cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_va["point_change_mse"], 7),
                    "cell_chg_mse": round(sub_va["cell_change_mse"], 7),
                    "lodo_20runs_train_s": tr_tot_s,
                })
                if sd_lbl == "mean":
                    for ds in unique_tr_ds:
                        d_ov = ev_l["by_dataset"][ds]
                        summary_rows.append({
                            "scope": "LODO_DS", "target_dataset": ds,
                            "arm": arm, "n_params": n_p, "seed": "mean", "S": S_lbl,
                            "n_cells": d_ov["n_cells"],
                            "point_mape_pct": round(d_ov["point_mape_pct"], 5),
                            "cell_mape_pct": round(d_ov["cell_mape_pct"], 5),
                            "point_chg_mse": round(d_ov["point_change_mse"], 7),
                            "cell_chg_mse": round(d_ov["cell_change_mse"], 7),
                            "lodo_20runs_train_s": tr_tot_s,
                        })

    _write_csv(dest_dir / "phase5_0_stage2_cpu_controls_summary.csv", summary_rows)

    boot_rows: List[Dict[str, Any]] = []
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_k = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        for cname, ref_arm, tgt_arm in CPU_COMPARISONS:
            boot_rows.extend(paired_bootstrap_exact(
                "LODO_578", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="CPU_Control", include_ds=(S_lbl == "ALL_S"),
            ))
            boot_rows.extend(paired_bootstrap_subset(
                "LODO_SENSITIVITY", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="CPU_Control", exclude_datasets=EXCL_STANFORD2_RWTH, group_label="EXCL_STANFORD2_RWTH",
            ))
            boot_rows.extend(paired_bootstrap_subset(
                "LODO_SENSITIVITY", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="CPU_Control", exclude_datasets=EXCL_HUST_ISU_ILCC, group_label="EXCL_HUST_ISU_ILCC",
            ))
            boot_rows.extend(paired_bootstrap_exact(
                "VAL_183", S_lbl, cname, val_mean_eval[(ref_arm, S_k)], val_mean_eval[(tgt_arm, S_k)],
                clusters_va, ds_va, protocol="CPU_Control", include_ds=False,
            ))
    _write_csv(dest_dir / "phase5_0_stage2_cpu_controls_bootstrap.csv", boot_rows)

    # 4. Evaluate Strict CPU Gate BEFORE allowing GPU
    def _gb(comp: str, metric: str, grp: str = "ALL", scope: str = "LODO_578") -> Dict[str, Any]:
        return next(
            r for r in boot_rows
            if r["eval_scope"] == scope and r["S"] == "ALL_S" and r["comparison"] == comp and r["metric"] == metric and r["group"] == grp
        )

    def _gs(arm: str, sd: str, sc: str = "LODO_ALL_578", ds: str = "ALL_578") -> Dict[str, Any]:
        return next(
            r for r in summary_rows
            if r["scope"] == sc and r["target_dataset"] == ds and r["arm"] == arm and r["seed"] == sd and r["S"] == "ALL_S"
        )

    b_rep_mse = _gb("C2 vs C2-EndpointRepeat", "cell_change_mse")
    b_rep_pt = _gb("C2 vs C2-EndpointRepeat", "point_mape_pct")
    b_wide_mse = _gb("C2 vs C1-Wide", "cell_change_mse")
    b_wide_pt = _gb("C2 vs C1-Wide", "point_mape_pct")

    seed_ok_rep = all(
        _gs("C2", sd)["cell_chg_mse"] < _gs("C2-EndpointRepeat", sd)["cell_chg_mse"]
        and _gs("C2", sd)["point_mape_pct"] < _gs("C2-EndpointRepeat", sd)["point_mape_pct"]
        for sd in ("42", "2024")
    )
    seed_ok_wide = all(
        _gs("C2", sd)["cell_chg_mse"] < _gs("C1-Wide", sd)["cell_chg_mse"]
        and _gs("C2", sd)["point_mape_pct"] < _gs("C1-Wide", sd)["point_mape_pct"]
        for sd in ("42", "2024")
    )
    cpu_gate_passed = (
        float(b_rep_mse["rel_imp_pct"]) > 0.0
        and float(b_rep_pt["rel_imp_pct"]) > 0.0
        and float(b_rep_mse["prob_pos_pct"]) >= 95.0
        and float(b_wide_mse["rel_imp_pct"]) > 0.0
        and float(b_wide_pt["rel_imp_pct"]) > 0.0
        and float(b_wide_mse["prob_pos_pct"]) >= 95.0
        and seed_ok_rep
        and seed_ok_wide
    )

    gate_info = {
        "cpu_gate_passed": bool(cpu_gate_passed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "c2_vs_endpoint_repeat_cell_chg_mse_rel_pct": b_rep_mse["rel_imp_pct"],
        "c2_vs_endpoint_repeat_ci95": [b_rep_mse["ci95_rel_lo"], b_rep_mse["ci95_rel_hi"]],
        "c2_vs_endpoint_repeat_prob_pos": b_rep_mse["prob_pos_pct"],
        "c2_vs_endpoint_repeat_pt_mape_rel_pct": b_rep_pt["rel_imp_pct"],
        "c2_vs_c1_wide_cell_chg_mse_rel_pct": b_wide_mse["rel_imp_pct"],
        "c2_vs_c1_wide_ci95": [b_wide_mse["ci95_rel_lo"], b_wide_mse["ci95_rel_hi"]],
        "c2_vs_c1_wide_prob_pos": b_wide_mse["prob_pos_pct"],
        "c2_vs_c1_wide_pt_mape_rel_pct": b_wide_pt["rel_imp_pct"],
        "seed_consistent_vs_endpoint_repeat": bool(seed_ok_rep),
        "seed_consistent_vs_c1_wide": bool(seed_ok_wide),
        "c2_lodo_all578_ptmape_cellchgmse": [_gs("C2", "mean")["point_mape_pct"], _gs("C2", "mean")["cell_chg_mse"]],
        "c2_rep_lodo_all578_ptmape_cellchgmse": [_gs("C2-EndpointRepeat", "mean")["point_mape_pct"], _gs("C2-EndpointRepeat", "mean")["cell_chg_mse"]],
        "c1_wide_lodo_all578_ptmape_cellchgmse": [_gs("C1-Wide", "mean")["point_mape_pct"], _gs("C1-Wide", "mean")["cell_chg_mse"]],
    }
    (dest_dir / "phase5_0_stage2_cpu_gate.json").write_text(json.dumps(gate_info, indent=2), encoding="utf-8")

    # If CPU gate fails, write STOP report immediately without launching GPU
    if not cpu_gate_passed:
        (dest_dir / "phase5_0_stage2_report.md").write_text(
            "# Phase 5-0 Stage 2 Report (STOPPED AT CPU GATE)\n\n"
            "> [!CAUTION]\n"
            "> CPU capacity/endpoint-repeat controls did NOT pass the pre-GPU gate. Per Phase 5-0 Stage 2 rules, GPU training (`C2-GPU / C3 / C4`) was NOT executed.\n\n"
            f"```json\n{json.dumps(gate_info, indent=2)}\n```\n",
            encoding="utf-8",
        )

    print(f"[Phase 5-0 Stage 2 CPU] Completed in {gate_info['elapsed_s']}s | cpu_gate_passed={cpu_gate_passed}")
    print(f"  C2 vs C2-EndpointRepeat: CellChgMSE {b_rep_mse['rel_imp_pct']:+.2f}% [{b_rep_mse['ci95_rel_lo']:+.2f}%, {b_rep_mse['ci95_rel_hi']:+.2f}%], PtMAPE {b_rep_pt['rel_imp_pct']:+.2f}%")
    print(f"  C2 vs C1-Wide          : CellChgMSE {b_wide_mse['rel_imp_pct']:+.2f}% [{b_wide_mse['ci95_rel_lo']:+.2f}%, {b_wide_mse['ci95_rel_hi']:+.2f}%], PtMAPE {b_wide_pt['rel_imp_pct']:+.2f}%")
    return gate_info


if __name__ == "__main__":
    run_cpu_controls()
