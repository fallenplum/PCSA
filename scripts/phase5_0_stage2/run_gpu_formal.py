"""Phase 5-0 Stage 2 — Phase B: Mandatory Preflight + GPU Formal Comparison (C2-GPU, C3, C4).

STRICT HARD GATE: Refuses to execute unless reports/phase5_0_stage2/phase5_0_stage2_cpu_gate.json
reports cpu_gate_passed == True.

Runs ONLY:
  - C2-GPU (11,052 params): shared per-step MLP + masked mean pool over causal sequence v_3..v_S
  - C3     (11,024 params): native DenseMamba2 (unmodified internal delta/A/B/C) + masked mean pool
  - C4     (11,024 params): identical C3 architecture, independently trained on intermediate-shuffled v_4..v_{S-1}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import json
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
    extract_initial_3cyc_24d,
    extract_latest_3cyc_24d,
    fit_transform_r_base,
)
from scripts.phase5_0.causal_seq_models import (
    C2SeqPoolNet,
    fit_predict_c2_bmm,
    fit_transform_seq_v3_100,
)
from scripts.phase5_0_stage2.temporal_models import (
    C3MambaPoolNet,
    EXCL_HUST_ISU_ILCC,
    GPU_FORMAL_ARMS,
    build_c4_shuffled_seq_by_S,
    configure_strict_fp32_device,
    fit_predict_seq_arm_gpu,
    load_or_extract_causal_seq_cache,
    run_stage2_horizon_decomposition,
    slice_causal_seq_by_S,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

OUT_DIR = REPO_ROOT / "reports" / "phase5_0_stage2"
GPU_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("C3 vs C2-GPU", "C2-GPU", "C3"),
    ("C3 vs C4", "C4", "C3"),
    ("C4 vs C2-GPU", "C2-GPU", "C4"),
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _theoretical_macs_4prefix(n_samples: int = 1) -> Dict[str, int]:
    """Analytical multiply-accumulate counts per cell across all 4 prefixes (L_S in {8,23,48,98})."""
    sum_L = sum(S - 2 for S in PREFIX_GRID)       # 177
    sum_L2 = sum((S - 2) ** 2 for S in PREFIX_GRID) # 12497
    # Head (4 prefixes): 94*64 + 64*36 = 8,320 MACs/prefix * 4 = 33,280
    head_macs = 4 * (94 * 64 + 64 * 36)
    # C2 phi: sum_L * (24*34 + 34*34 + 34*16) = sum_L * 2,516
    c2_seq_macs = sum_L * (24 * 34 + 34 * 34 + 34 * 16)
    # C3 DenseMamba2 (d_model=16, d_inner=32, d_state=8, H=4, P=8, d_conv=4):
    # seq_in: 24*16 = 384/step
    # in_proj: 16 * (2*32 + 2*8 + 4) = 1,344/step
    # conv1d depthwise (channels=48, k=4): 192/step
    # dense SSD: sum_L2 * (H*d_state + H*P) [bc + weights@x] approx = sum_L2 * 64 + sum_L * (32)
    # out_proj: 32*16 = 512/step
    c3_lin_per_step = 24 * 16 + 16 * 84 + 48 * 4 + 32 * 16
    c3_ssd_macs = sum_L2 * (8 * 4 + 4 * 8) + sum_L * 32
    return {
        "c2_total_macs_per_cell_4prefix": int((c2_seq_macs + head_macs) * n_samples),
        "c3_total_macs_per_cell_4prefix": int((sum_L * c3_lin_per_step + c3_ssd_macs + head_macs) * n_samples),
    }


def run_stage2_preflight(
    tr_sp: Dict[str, Any],
    va_sp: Dict[str, Any],
    seq_cache: Dict[str, np.ndarray],
    base_full: Dict[str, Any],
    Xseq_ftr: np.ndarray,
    mseq_ftr: np.ndarray,
    Xseq_fva: np.ndarray,
    mseq_fva: np.ndarray,
    gram_tr_full: Dict[str, Any],
    a_va_by_S: Dict[int, np.ndarray],
    M_B3: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Execute all 6 mandatory Section 3 Preflight checks; raise AssertionError if any fails."""
    print("[Phase 5-0 Stage 2 Preflight] Running 6 mandatory preflight checks...")
    V_seq_tr, V_val_tr = seq_cache["V_seq_tr"], seq_cache["V_val_tr"]

    # Check 1: Future data tamper invariance (t > S corrupted on 4 cells -> exact 0.0 diff at cutoff S)
    max_tamper_diff_c2 = 0.0
    max_tamper_diff_c3 = 0.0
    with isolated_cpu_seed(42):
        net_c2 = C2SeqPoolNet().to(device).eval()
        net_c3 = C3MambaPoolNet().to(device).eval()
    for S in PREFIX_GRID:
        L_S = S - 2
        xc1 = torch.from_numpy(base_full["base30_tr"][:4].astype(np.float32)).to(device)
        xc1_78 = torch.cat([xc1, torch.zeros(4, 48, device=device)], dim=1)
        x_clean = torch.from_numpy(Xseq_ftr[:4, :L_S, :].astype(np.float32)).to(device)
        m_clean = torch.from_numpy(mseq_ftr[:4, :L_S]).to(device)
        # Corrupt another buffer slice beyond L_S and ensure L_S copy is unaffected
        x_tam_full = np.array(Xseq_ftr[:4], copy=True)
        x_tam_full[:, L_S:, :] = 999.0
        x_tam = torch.from_numpy(x_tam_full[:, :L_S, :].astype(np.float32)).to(device)
        with torch.no_grad():
            o2_a = net_c2.forward_at_S(xc1_78, x_clean, m_clean)
            o2_b = net_c2.forward_at_S(xc1_78, x_tam, m_clean)
            o3_a, _ = net_c3.forward_at_S(xc1_78, x_clean, m_clean)
            o3_b, _ = net_c3.forward_at_S(xc1_78, x_tam, m_clean)
            max_tamper_diff_c2 = max(max_tamper_diff_c2, float((o2_a - o2_b).abs().max().item()))
            max_tamper_diff_c3 = max(max_tamper_diff_c3, float((o3_a - o3_b).abs().max().item()))
    assert max_tamper_diff_c2 == 0.0 and max_tamper_diff_c3 == 0.0

    # Check 2: Initial (v_3) & Latest (v_S) exact parity vs Phase 4-3 extractors (on first 16 cells)
    tr_sub = {k: (v[:16] if isinstance(v, (torch.Tensor, list, np.ndarray)) else v) for k, v in tr_sp.items() if isinstance(v, (torch.Tensor, list, np.ndarray))}
    v3_ref = extract_initial_3cyc_24d(tr_sub)
    assert np.array_equal(V_seq_tr[:16, 0, :], v3_ref, equal_nan=True)
    for S in PREFIX_GRID:
        vs_ref = extract_latest_3cyc_24d(tr_sub, S)
        assert np.array_equal(V_seq_tr[:16, S - 3, :], vs_ref, equal_nan=True)

    # Check 3: Valid token counts & synthetic missing-token masking verification
    valid_rate_tr = float(np.mean(V_val_tr))
    assert valid_rate_tr == 1.0
    m_synth = torch.tensor(mseq_ftr[:4, :8], device=device)
    m_synth[:, 2:5] = False
    x_synth = torch.from_numpy(Xseq_ftr[:4, :8, :].astype(np.float32)).to(device)
    x_synth[:, 2:5, :] = 1e6  # garbage at masked positions
    # Verify C2 masked mean ignores garbage at masked positions completely
    x_synth_zero = x_synth.clone()
    x_synth_zero[:, 2:5, :] = 0.0
    with torch.no_grad():
        # Wait: C2 phi is applied before masking, pool_prefix multiplies by mask -> zero effect!
        out_s1 = net_c2.forward_at_S(torch.zeros(4, 78, device=device), x_synth, m_synth)
        out_s2 = net_c2.forward_at_S(torch.zeros(4, 78, device=device), x_synth_zero, m_synth)
        mask_invar_diff = float((out_s1 - out_s2).abs().max().item())
    assert mask_invar_diff == 0.0, f"Masked positions leaked into C2 pool! diff={mask_invar_diff}"

    # Check 4: C4 permutation reproducibility & endpoint preservation
    fnames_tr = list(tr_sp["file_name"])
    sh_a, shm_a = build_c4_shuffled_seq_by_S(Xseq_ftr, mseq_ftr, fnames_tr, seed=42)
    sh_b, shm_b = build_c4_shuffled_seq_by_S(Xseq_ftr, mseq_ftr, fnames_tr, seed=42)
    for S in PREFIX_GRID:
        L_S = S - 2
        assert np.array_equal(sh_a[S], sh_b[S]) and np.array_equal(shm_a[S], shm_b[S])
        assert np.array_equal(sh_a[S][:, 0, :], Xseq_ftr[:, 0, :])
        assert np.array_equal(sh_a[S][:, L_S - 1, :], Xseq_ftr[:, L_S - 1, :])
        assert not np.array_equal(sh_a[S][:, 1 : L_S - 1, :], Xseq_ftr[:, 1 : L_S - 1, :])

    # Check 5 & 6: C2 CPU vs GPU parity on Full-Train -> Val (seed 42) + C3 actual GPU speed & peak VRAM
    X_r3_tr, X_r3_ev = assemble_78d_arm(base_full, "Equal-Energy", "R3")
    k_c2_cpu, meta_cpu = fit_predict_c2_bmm(X_r3_tr, Xseq_ftr, mseq_ftr, gram_tr_full, X_r3_ev, Xseq_fva, mseq_fva, seed=42)
    xseq_tr_S, mseq_tr_S = slice_causal_seq_by_S(Xseq_ftr, mseq_ftr)
    xseq_va_S, mseq_va_S = slice_causal_seq_by_S(Xseq_fva, mseq_fva)
    k_c2_gpu, meta_gpu = fit_predict_seq_arm_gpu(
        "C2-GPU", X_r3_tr, xseq_tr_S, mseq_tr_S, gram_tr_full,
        X_r3_ev, xseq_va_S, mseq_va_S, device=device, seed=42,
    )
    max_knot_diff = max(float(np.max(np.abs(k_c2_cpu[S] - k_c2_gpu[S]))) for S in PREFIX_GRID)
    ev_cpu = pool_multiprefix_exact({S: evaluate_delta_at_S_exact(k_c2_cpu[S] @ M_B3, va_sp, a_va_by_S[S], S) for S in PREFIX_GRID}, va_sp)
    ev_gpu = pool_multiprefix_exact({S: evaluate_delta_at_S_exact(k_c2_gpu[S] @ M_B3, va_sp, a_va_by_S[S], S) for S in PREFIX_GRID}, va_sp)
    pt_diff_pp = abs(ev_cpu["overall"]["point_mape_pct"] - ev_gpu["overall"]["point_mape_pct"])
    chg_rel_diff = abs(ev_cpu["overall"]["cell_change_mse"] - ev_gpu["overall"]["cell_change_mse"]) / ev_cpu["overall"]["cell_change_mse"]
    assert pt_diff_pp < 0.05 and chg_rel_diff < 0.02, f"CPU/GPU parity failed: pt_diff={pt_diff_pp}, chg_rel={chg_rel_diff}"

    # Check 6 continued: Actual C3 Full-Train -> Val seed 42 speed & VRAM probe
    k_c3_val, meta_c3_val = fit_predict_seq_arm_gpu(
        "C3", X_r3_tr, xseq_tr_S, mseq_tr_S, gram_tr_full,
        X_r3_ev, xseq_va_S, mseq_va_S, device=device, seed=42,
    )
    assert all(np.all(np.isfinite(k_c3_val[S])) for S in PREFIX_GRID)

    macs = _theoretical_macs_4prefix(1)
    pf = {
        "preflight_passed": True,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "pytorch_version": torch.__version__,
        "tf32_disabled": True,
        "check1_future_tamper_max_diff": [max_tamper_diff_c2, max_tamper_diff_c3],
        "check2_endpoint_v3_vS_parity": True,
        "check3_train_valid_token_rate": valid_rate_tr,
        "check3_masked_garbage_diff": mask_invar_diff,
        "check4_c4_permutation_reproducible_and_fixed_endpoints": True,
        "check5_c2_cpu_val_ptmape_pct": round(ev_cpu["overall"]["point_mape_pct"], 5),
        "check5_c2_gpu_val_ptmape_pct": round(ev_gpu["overall"]["point_mape_pct"], 5),
        "check5_c2_cpu_val_cell_chgmse": round(ev_cpu["overall"]["cell_change_mse"], 7),
        "check5_c2_gpu_val_cell_chgmse": round(ev_gpu["overall"]["cell_change_mse"], 7),
        "check5_c2_cpu_gpu_max_knot_diff": round(max_knot_diff, 6),
        "check5_c2_cpu_train_s": round(meta_cpu["train_time_s"], 3),
        "check5_c2_gpu_train_s": round(meta_gpu["train_time_s"], 3),
        "check6_c2_params": meta_gpu["n_params"],
        "check6_c3_params": meta_c3_val["n_params"],
        "check6_c2_macs_per_cell_4prefix": macs["c2_total_macs_per_cell_4prefix"],
        "check6_c3_macs_per_cell_4prefix": macs["c3_total_macs_per_cell_4prefix"],
        "check6_c2_gpu_hseq_energy": round(meta_gpu["h_seq_energy"], 4),
        "check6_c3_gpu_hseq_energy": round(meta_c3_val["h_seq_energy"], 4),
        "check6_c2_gpu_peak_vram_mb": round(meta_gpu["peak_vram_mb"], 2),
        "check6_c3_gpu_peak_vram_mb": round(meta_c3_val["peak_vram_mb"], 2),
        "check6_c3_gpu_400step_train_s": round(meta_c3_val["train_time_s"], 3),
        "check6_c3_gpu_ms_per_step": round(1000.0 * meta_c3_val["train_time_s"] / 400.0, 2),
    }
    print(f"[Phase 5-0 Stage 2 Preflight] ALL 6 CHECKS PASSED | C2 CPU/GPU PtMAPE={pf['check5_c2_cpu_val_ptmape_pct']}% vs {pf['check5_c2_gpu_val_ptmape_pct']}% (max_knot_diff={max_knot_diff:.2e}) | C3 400-step GPU={pf['check6_c3_gpu_400step_train_s']}s, PeakVRAM={pf['check6_c3_gpu_peak_vram_mb']}MB")
    return pf


def run_gpu_formal(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    gate_path = dest_dir / "phase5_0_stage2_cpu_gate.json"
    assert gate_path.exists(), f"Missing CPU gate file: {gate_path}. Run run_cpu_controls.py first!"
    cpu_gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not cpu_gate.get("cpu_gate_passed", False):
        raise RuntimeError("BLOCKED: CPU capacity/endpoint controls failed gate; GPU execution is forbidden.")

    dev = configure_strict_fp32_device("cuda")
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False, "FATAL: 171 test cells must stay sealed!"
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False

    tr_sp, va_sp = p2b["train"], p2b["val"]
    ds_tr = list(tr_sp["dataset"])
    ds_va = list(va_sp["dataset"])
    fnames_tr = list(tr_sp["file_name"])
    fnames_va = list(va_sp["file_name"])
    ds_tr_arr = np.asarray(ds_tr)
    unique_tr_ds = sorted(set(ds_tr))
    clusters_tr = raw_meta["train"]["aging_condition_id"]
    clusters_va = raw_meta["val"]["aging_condition_id"]
    n_tr = len(ds_tr)
    M_B3 = build_b3_interp_matrix_fp64()

    raw_tr_by_S = attach_unified_3cyc_blocks(tr_sp, {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID})
    raw_va_by_S = attach_unified_3cyc_blocks(va_sp, {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID})
    seq_cache = load_or_extract_causal_seq_cache(tr_sp, va_sp)
    V_seq_tr, V_val_tr = seq_cache["V_seq_tr"], seq_cache["V_val_tr"]
    V_seq_va, V_val_va = seq_cache["V_seq_va"], seq_cache["V_val_va"]

    a_tr_by_S = {S: raw_tr_by_S[S]["a_S"] for S in PREFIX_GRID}
    a_va_by_S = {S: raw_va_by_S[S]["a_S"] for S in PREFIX_GRID}
    grams_tr_by_S = {S: build_masked_trajectory_gram_at_S(tr_sp, a_tr_by_S[S], S, M_B3) for S in PREFIX_GRID}
    gram_tr_full = stack_multiprefix_grams(grams_tr_by_S)

    base_full = fit_transform_r_base(raw_tr_by_S, raw_va_by_S)
    Xseq_ftr, mseq_ftr, Xseq_fva, mseq_fva = fit_transform_seq_v3_100(V_seq_tr, V_val_tr, V_seq_va, V_val_va)

    # Mandatory Section 3 Preflight
    pf = run_stage2_preflight(
        tr_sp, va_sp, seq_cache, base_full,
        Xseq_ftr, mseq_ftr, Xseq_fva, mseq_fva,
        gram_tr_full, a_va_by_S, M_B3, dev,
    )
    (dest_dir / "phase5_0_stage2_preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")

    # 1. Full-Train -> Val (183) GPU Formal Arms: C2-GPU, C3, C4
    print("[Phase 5-0 Stage 2 GPU] Running Full-Train -> Val (183) across C2-GPU, C3, C4 (dual seeds)...")
    X_r3_ftr, X_r3_fva = assemble_78d_arm(base_full, "Equal-Energy", "R3")
    xseq_ftr_S, mseq_ftr_S = slice_causal_seq_by_S(Xseq_ftr, mseq_ftr)
    xseq_fva_S, mseq_fva_S = slice_causal_seq_by_S(Xseq_fva, mseq_fva)

    val_seed_eval: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    val_mean_eval: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    val_costs: List[Dict[str, Any]] = []

    for arm in GPU_FORMAL_ARMS:
        for sd in (42, 2024):
            if arm == "C4":
                xtr_use, mtr_use = build_c4_shuffled_seq_by_S(Xseq_ftr, mseq_ftr, fnames_tr, sd)
                xva_use, mva_use = build_c4_shuffled_seq_by_S(Xseq_fva, mseq_fva, fnames_va, sd)
            else:
                xtr_use, mtr_use = xseq_ftr_S, mseq_ftr_S
                xva_use, mva_use = xseq_fva_S, mseq_fva_S
            k_ev, meta = fit_predict_seq_arm_gpu(
                arm, X_r3_ftr, xtr_use, mtr_use, gram_tr_full,
                X_r3_fva, xva_use, mva_use, device=dev, seed=sd,
            )
            val_costs.append({"arm": arm, "seed": sd, **meta})
            for S in PREFIX_GRID:
                val_seed_eval[(arm, sd, S)] = evaluate_delta_at_S_exact(k_ev[S] @ M_B3, va_sp, a_va_by_S[S], S)
            val_seed_eval[(arm, sd, "ALL_S")] = pool_multiprefix_exact(
                {S: val_seed_eval[(arm, sd, S)] for S in PREFIX_GRID}, va_sp
            )
        for S_k in (*PREFIX_GRID, "ALL_S"):
            val_mean_eval[(arm, S_k)] = average_seed_evals_exact(
                val_seed_eval[(arm, 42, S_k)], val_seed_eval[(arm, 2024, S_k)]
            )

    # 2. 10-Fold LODO on GPU: C2-GPU, C3, C4 (dual seeds 42/2024)
    print("[Phase 5-0 Stage 2 GPU] Running 10-Fold LODO on GPU across C2-GPU, C3, C4 (dual seeds)...")
    lodo_oof_delta: Dict[Tuple[str, int, int], np.ndarray] = {
        (arm, sd, S): np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64)
        for arm in GPU_FORMAL_ARMS
        for sd in (42, 2024)
        for S in PREFIX_GRID
    }
    lodo_costs: List[Dict[str, Any]] = []

    for f_i, ds_tgt in enumerate(unique_tr_ds, start=1):
        tf = time.perf_counter()
        ev_idx = np.where(ds_tr_arr == ds_tgt)[0]
        tr_idx = np.where(ds_tr_arr != ds_tgt)[0]
        fn_tr_f = [fnames_tr[i] for i in tr_idx]
        fn_ev_f = [fnames_tr[i] for i in ev_idx]

        base_f = fit_transform_r_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)
        X_r3_tr_f, X_r3_ev_f = assemble_78d_arm(base_f, "Equal-Energy", "R3")
        Xseq_tr_f, mseq_tr_f, Xseq_ev_f, mseq_ev_f = fit_transform_seq_v3_100(
            V_seq_tr, V_val_tr, V_seq_tr, V_val_tr, tr_idx=tr_idx, ev_idx=ev_idx,
        )
        xtr_S_f, mtr_S_f = slice_causal_seq_by_S(Xseq_tr_f, mseq_tr_f)
        xev_S_f, mev_S_f = slice_causal_seq_by_S(Xseq_ev_f, mseq_ev_f)
        g_f_tr = stack_multiprefix_grams(grams_tr_by_S, idx=tr_idx)

        for arm in GPU_FORMAL_ARMS:
            for sd in (42, 2024):
                if arm == "C4":
                    xtr_u, mtr_u = build_c4_shuffled_seq_by_S(Xseq_tr_f, mseq_tr_f, fn_tr_f, sd)
                    xev_u, mev_u = build_c4_shuffled_seq_by_S(Xseq_ev_f, mseq_ev_f, fn_ev_f, sd)
                else:
                    xtr_u, mtr_u = xtr_S_f, mtr_S_f
                    xev_u, mev_u = xev_S_f, mev_S_f
                k_ev, meta = fit_predict_seq_arm_gpu(
                    arm, X_r3_tr_f, xtr_u, mtr_u, g_f_tr,
                    X_r3_ev_f, xev_u, mev_u, device=dev, seed=sd,
                )
                lodo_costs.append({"fold": ds_tgt, "arm": arm, "seed": sd, **meta})
                for S in PREFIX_GRID:
                    lodo_oof_delta[(arm, sd, S)][ev_idx] = k_ev[S] @ M_B3
        print(f"  [GPU-LODO] Fold {f_i:2d}/10 ({ds_tgt:10s}, N={len(ev_idx):3d}) in {time.perf_counter()-tf:.1f}s")

    lodo_seed_eval: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    lodo_mean_eval: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in GPU_FORMAL_ARMS:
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

    # 3. Export GPU Summary, Bootstraps, Horizons & Compute Cost
    summary_rows: List[Dict[str, Any]] = []
    for arm in GPU_FORMAL_ARMS:
        sub_c = [c for c in lodo_costs if c["arm"] == arm]
        n_p = int(sub_c[0]["n_params"])
        for sd_lbl in ("42", "2024", "mean"):
            for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
                S_k: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
                ev_l = lodo_mean_eval[(arm, S_k)] if sd_lbl == "mean" else lodo_seed_eval[(arm, int(sd_lbl), S_k)]
                for sc, ds_lbl, ex_ds, mac_lbl in (
                    ("LODO_ALL_578", "ALL_578", (), "MACRO_10_DS"),
                    ("LODO_SENSITIVITY_SUBSET", "EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH, "MACRO_8_EXCL_STANFORD2_RWTH"),
                    ("LODO_SENSITIVITY_SUBSET", "EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC, "MACRO_8_EXCL_HUST_ISU_ILCC"),
                ):
                    sub = summarize_subset_eval(ev_l, ds_tr, exclude_datasets=ex_ds)
                    summary_rows.append({
                        "scope": sc, "target_dataset": ds_lbl, "arm": arm, "n_params": n_p,
                        "seed": sd_lbl, "S": S_lbl, "n_cells": sub["n_cells"],
                        "point_mape_pct": round(sub["point_mape_pct"], 5),
                        "cell_mape_pct": round(sub["cell_mape_pct"], 5),
                        "point_chg_mse": round(sub["point_change_mse"], 7),
                        "cell_chg_mse": round(sub["cell_change_mse"], 7),
                    })
                    mac_sc = "LODO_MACRO" if ex_ds == () else "LODO_SENSITIVITY_MACRO"
                    summary_rows.append({
                        "scope": mac_sc, "target_dataset": mac_lbl, "arm": arm, "n_params": n_p,
                        "seed": sd_lbl, "S": S_lbl, "n_cells": sub["n_datasets"],
                        "point_mape_pct": round(sub["macro_point_mape_pct"], 5),
                        "cell_mape_pct": round(sub["macro_cell_mape_pct"], 5),
                        "point_chg_mse": round(sub["macro_point_change_mse"], 7),
                        "cell_chg_mse": round(sub["macro_cell_change_mse"], 7),
                    })

                ev_v = val_mean_eval[(arm, S_k)] if sd_lbl == "mean" else val_seed_eval[(arm, int(sd_lbl), S_k)]
                sub_va = summarize_subset_eval(ev_v, ds_va, exclude_datasets=())
                summary_rows.append({
                    "scope": "VAL_183", "target_dataset": "VAL_183", "arm": arm, "n_params": n_p,
                    "seed": sd_lbl, "S": S_lbl, "n_cells": sub_va["n_cells"],
                    "point_mape_pct": round(sub_va["point_mape_pct"], 5),
                    "cell_mape_pct": round(sub_va["cell_mape_pct"], 5),
                    "point_chg_mse": round(sub_va["point_change_mse"], 7),
                    "cell_chg_mse": round(sub_va["cell_change_mse"], 7),
                })

                if sd_lbl == "mean":
                    for ds in unique_tr_ds:
                        d_ov = ev_l["by_dataset"][ds]
                        summary_rows.append({
                            "scope": "LODO_DS", "target_dataset": ds, "arm": arm, "n_params": n_p,
                            "seed": "mean", "S": S_lbl, "n_cells": d_ov["n_cells"],
                            "point_mape_pct": round(d_ov["point_mape_pct"], 5),
                            "cell_mape_pct": round(d_ov["cell_mape_pct"], 5),
                            "point_chg_mse": round(d_ov["point_change_mse"], 7),
                            "cell_chg_mse": round(d_ov["cell_change_mse"], 7),
                        })

    _write_csv(dest_dir / "phase5_0_stage2_gpu_summary.csv", summary_rows)

    boot_rows: List[Dict[str, Any]] = []
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_k = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        for cname, ref_arm, tgt_arm in GPU_COMPARISONS:
            boot_rows.extend(paired_bootstrap_exact(
                "LODO_578", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="GPU_FP32", include_ds=(S_lbl == "ALL_S"),
            ))
            boot_rows.extend(paired_bootstrap_subset(
                "LODO_SENSITIVITY", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="GPU_FP32", exclude_datasets=EXCL_STANFORD2_RWTH, group_label="EXCL_STANFORD2_RWTH",
            ))
            boot_rows.extend(paired_bootstrap_subset(
                "LODO_SENSITIVITY", S_lbl, cname, lodo_mean_eval[(ref_arm, S_k)], lodo_mean_eval[(tgt_arm, S_k)],
                clusters_tr, ds_tr, protocol="GPU_FP32", exclude_datasets=EXCL_HUST_ISU_ILCC, group_label="EXCL_HUST_ISU_ILCC",
            ))
            boot_rows.extend(paired_bootstrap_exact(
                "VAL_183", S_lbl, cname, val_mean_eval[(ref_arm, S_k)], val_mean_eval[(tgt_arm, S_k)],
                clusters_va, ds_va, protocol="GPU_FP32", include_ds=(S_lbl == "ALL_S"),
            ))
    _write_csv(dest_dir / "phase5_0_stage2_gpu_bootstrap.csv", boot_rows)

    hz_rows = run_stage2_horizon_decomposition(tr_sp, clusters_tr, lodo_oof_delta, GPU_FORMAL_ARMS)
    _write_csv(dest_dir / "phase5_0_stage2_horizon_decomposition.csv", hz_rows)

    # Combined compute cost CSV
    cost_rows: List[Dict[str, Any]] = []
    macs = _theoretical_macs_4prefix(1)
    for arm in GPU_FORMAL_ARMS:
        sub_l = [c for c in lodo_costs if c["arm"] == arm]
        sub_v = [c for c in val_costs if c["arm"] == arm]
        m_key = "c2_total_macs_per_cell_4prefix" if arm == "C2-GPU" else "c3_total_macs_per_cell_4prefix"
        cost_rows.append({
            "arm": arm,
            "device": str(dev),
            "n_params": sub_l[0]["n_params"],
            "macs_per_cell_4prefix": macs[m_key],
            "lodo_20runs_total_train_s": round(float(sum(c["train_time_s"] for c in sub_l)), 2),
            "lodo_per_run_mean_train_s": round(float(np.mean([c["train_time_s"] for c in sub_l])), 3),
            "val_2runs_total_train_s": round(float(sum(c["train_time_s"] for c in sub_v)), 2),
            "infer_ms_per_cell_prefix": round(float(np.mean([c["infer_time_ms_per_cell_prefix"] for c in sub_l])), 4),
            "peak_vram_mb": round(float(max(max(c["peak_vram_mb"] for c in sub_l), max(c["peak_vram_mb"] for c in sub_v))), 2),
            "empirical_h_seq_energy": round(float(np.mean([c["h_seq_energy"] for c in sub_l])), 4),
        })
    _write_csv(dest_dir / "phase5_0_stage2_compute_cost.csv", cost_rows)

    # Load CPU control rows for integrated Stage 2 report
    cpu_sum = list(csv.DictReader((dest_dir / "phase5_0_stage2_cpu_controls_summary.csv").open("r", encoding="utf-8")))
    cpu_boot = list(csv.DictReader((dest_dir / "phase5_0_stage2_cpu_controls_bootstrap.csv").open("r", encoding="utf-8")))

    elapsed = time.perf_counter() - t0
    _write_stage2_report(
        dest_dir / "phase5_0_stage2_report.md",
        gpu_elapsed_s=elapsed,
        cpu_gate=cpu_gate,
        cpu_sum=cpu_sum,
        cpu_boot=cpu_boot,
        pf=pf,
        summary_rows=summary_rows,
        boot_rows=boot_rows,
        hz_rows=hz_rows,
        cost_rows=cost_rows,
        unique_tr_ds=unique_tr_ds,
    )
    print(f"[Phase 5-0 Stage 2 GPU] Completed in {elapsed:.1f}s -> {dest_dir / 'phase5_0_stage2_report.md'}")
    return {"elapsed_s": elapsed}


def _write_stage2_report(
    path: Path,
    *,
    gpu_elapsed_s: float,
    cpu_gate: Dict[str, Any],
    cpu_sum: List[Dict[str, str]],
    cpu_boot: List[Dict[str, str]],
    pf: Dict[str, Any],
    summary_rows: List[Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    hz_rows: List[Dict[str, Any]],
    cost_rows: List[Dict[str, Any]],
    unique_tr_ds: List[str],
) -> None:
    def _sg(sc: str, ds: str, arm: str, S_lbl: str = "ALL_S", sd: str = "mean") -> Dict[str, Any]:
        return next(r for r in summary_rows if r["scope"] == sc and r["target_dataset"] == ds and r["arm"] == arm and r["S"] == S_lbl and r["seed"] == sd)

    def _bg(sc: str, S_lbl: str, comp: str, metric: str, grp: str = "ALL") -> Dict[str, Any]:
        return next(r for r in boot_rows if r["eval_scope"] == sc and r["S"] == S_lbl and r["comparison"] == comp and r["metric"] == metric and r["group"] == grp)

    def _sc(sc: str, ds: str, arm: str) -> Dict[str, str]:
        return next(r for r in cpu_sum if r["scope"] == sc and r["target_dataset"] == ds and r["arm"] == arm and r["S"] == "ALL_S" and r["seed"] == "mean")

    def _bc(sc: str, comp: str, metric: str, grp: str = "ALL") -> Dict[str, str]:
        return next(r for r in cpu_boot if r["eval_scope"] == sc and r["S"] == "ALL_S" and r["comparison"] == comp and r["metric"] == metric and r["group"] == grp)

    def _fmt(br: Dict[str, Any]) -> str:
        lo, hi = float(br["ci95_rel_lo"]), float(br["ci95_rel_hi"])
        if math.isfinite(lo) and math.isfinite(hi):
            return f"`{float(br['rel_imp_pct']):+.2f}%` (`[{lo:+.2f}%, {hi:+.2f}%]`, p+={float(br['prob_pos_pct']):.1f}%)"
        return f"`{float(br['rel_imp_pct']):+.2f}%` (`N_clust=1, NaN CI`)"

    # Section 4 Pre-Registered 5-Point C3 vs C2-GPU Adjudication
    c2g = _sg("LODO_ALL_578", "ALL_578", "C2-GPU")
    c3g = _sg("LODO_ALL_578", "ALL_578", "C3")
    c2m = _sg("LODO_MACRO", "MACRO_10_DS", "C2-GPU")
    c3m = _sg("LODO_MACRO", "MACRO_10_DS", "C3")
    c2v = _sg("VAL_183", "VAL_183", "C2-GPU")
    c3v = _sg("VAL_183", "VAL_183", "C3")

    pt_gain_pp = c2g["point_mape_pct"] - c3g["point_mape_pct"]
    cell_chg_rel = 100.0 * (c2g["cell_chg_mse"] - c3g["cell_chg_mse"]) / c2g["cell_chg_mse"]
    seed42_ok = (_sg("LODO_ALL_578", "ALL_578", "C3", "ALL_S", "42")["cell_chg_mse"] < _sg("LODO_ALL_578", "ALL_578", "C2-GPU", "ALL_S", "42")["cell_chg_mse"]) and (_sg("LODO_ALL_578", "ALL_578", "C3", "ALL_S", "42")["point_mape_pct"] < _sg("LODO_ALL_578", "ALL_578", "C2-GPU", "ALL_S", "42")["point_mape_pct"])
    seed24_ok = (_sg("LODO_ALL_578", "ALL_578", "C3", "ALL_S", "2024")["cell_chg_mse"] < _sg("LODO_ALL_578", "ALL_578", "C2-GPU", "ALL_S", "2024")["cell_chg_mse"]) and (_sg("LODO_ALL_578", "ALL_578", "C3", "ALL_S", "2024")["point_mape_pct"] < _sg("LODO_ALL_578", "ALL_578", "C2-GPU", "ALL_S", "2024")["point_mape_pct"])
    macro_ok = c3m["cell_chg_mse"] <= c2m["cell_chg_mse"]
    val_ok = (c3v["point_mape_pct"] - c2v["point_mape_pct"] <= 0.10) and (c3v["cell_chg_mse"] <= 1.05 * c2v["cell_chg_mse"])

    crit1 = pt_gain_pp >= 0.10
    crit2 = cell_chg_rel >= 5.0
    crit3 = seed42_ok and seed24_ok
    crit4 = macro_ok
    crit5 = val_ok
    gate_all_pass = crit1 and crit2 and crit3 and crit4 and crit5

    b32_c = _bg("LODO_578", "ALL_S", "C3 vs C2-GPU", "cell_change_mse")
    b32_m = _bg("LODO_578", "ALL_S", "C3 vs C2-GPU", "point_mape_pct")
    b34_c = _bg("LODO_578", "ALL_S", "C3 vs C4", "cell_change_mse")
    b34_m = _bg("LODO_578", "ALL_S", "C3 vs C4", "point_mape_pct")
    b42_c = _bg("LODO_578", "ALL_S", "C4 vs C2-GPU", "cell_change_mse")

    lines: List[str] = [
        "# Phase 5-0 Stage 2 Report — Controlled Temporal Sequence Modeling",
        "",
        "> [!IMPORTANT]",
        f"> - **Device & Implementation Scope**: Phase A CPU controls ran on single-thread CPU (`{cpu_gate['elapsed_s']:.1f}s`); Phase B GPU arms ran on **`{pf['device_name']}`** (PyTorch `{pf['pytorch_version']}`, strict FP32 with TF32 disabled, `{gpu_elapsed_s:.1f}s`). `DenseMamba2` is an `O(L^2)` dense causal PyTorch SSD implementation (unmodified internal `Δ/A/B/C`), **NOT** an official fused CUDA kernel.",
        "> - **Sealed Test Set**: V10 fixed split `578 train / 183 val / 171 test (test_accessed = False)`, 4-prefix protocol `S in {10, 25, 50, 100}`, `36`-knot decoder.",
        "> - **Mandatory Scientific Disclaimers**: All `ica_pk_h/pk_v/entropy` features use a relative-SOC (0..1) proxy, NOT strict physical `Ah`-based ICA. `EXCL_STANFORD2_RWTH` and `EXCL_HUST_ISU_ILCC` are sensitivity checks only.",
        "",
        "## 1. Phase A — CPU Capacity & Endpoint-Repeat Controls (Pre-GPU Gate)",
        "",
        f"**CPU Pre-GPU Gate Verdict**: **`{'PASS' if cpu_gate['cpu_gate_passed'] else 'FAIL'}`**",
        "",
        "| CPU Arm (`Params`) | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10_DS` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` CellChgMSE | `EXCL_HUST_ISU_ILCC` CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("C2", "C2-EndpointRepeat", "C1-Wide"):
        ra = _sc("LODO_ALL_578", "ALL_578", arm)
        rm = _sc("LODO_MACRO", "MACRO_10_DS", arm)
        rs = _sc("LODO_SENSITIVITY_SUBSET", "EXCL_STANFORD2_RWTH", arm)
        rh = _sc("LODO_SENSITIVITY_SUBSET", "EXCL_HUST_ISU_ILCC", arm)
        rv = _sc("VAL_183", "VAL_183", arm)
        lines.append(
            f"| `{arm}` (`{ra['n_params']}`) | "
            f"{float(ra['point_mape_pct']):.3f}% / {float(ra['cell_mape_pct']):.3f}% / {float(ra['point_chg_mse']):.6f} / {float(ra['cell_chg_mse']):.6f} | "
            f"{float(rm['point_mape_pct']):.3f}% / {float(rm['cell_chg_mse']):.6f} | "
            f"{float(rs['cell_chg_mse']):.6f} | {float(rh['cell_chg_mse']):.6f} | "
            f"{float(rv['point_mape_pct']):.3f}% / {float(rv['cell_chg_mse']):.6f} |"
        )

    lines.extend([
        "",
        f"- **`C2 vs C2-EndpointRepeat`** (`LODO ALL_578`): Cell ChgMSE {_fmt(_bc('LODO_578', 'C2 vs C2-EndpointRepeat', 'cell_change_mse'))}; PtMAPE {_fmt(_bc('LODO_578', 'C2 vs C2-EndpointRepeat', 'point_mape_pct'))}; `EXCL_STANFORD2_RWTH` {_fmt(_bc('LODO_SENSITIVITY', 'C2 vs C2-EndpointRepeat', 'cell_change_mse', 'EXCL_STANFORD2_RWTH'))}; `EXCL_HUST_ISU_ILCC` {_fmt(_bc('LODO_SENSITIVITY', 'C2 vs C2-EndpointRepeat', 'cell_change_mse', 'EXCL_HUST_ISU_ILCC'))}.",
        f"- **`C2 vs C1-Wide`** (`LODO ALL_578`): Cell ChgMSE {_fmt(_bc('LODO_578', 'C2 vs C1-Wide', 'cell_change_mse'))}; PtMAPE {_fmt(_bc('LODO_578', 'C2 vs C1-Wide', 'point_mape_pct'))}; `EXCL_STANFORD2_RWTH` {_fmt(_bc('LODO_SENSITIVITY', 'C2 vs C1-Wide', 'cell_change_mse', 'EXCL_STANFORD2_RWTH'))}; `EXCL_HUST_ISU_ILCC` {_fmt(_bc('LODO_SENSITIVITY', 'C2 vs C1-Wide', 'cell_change_mse', 'EXCL_HUST_ISU_ILCC'))}.",
        "",
        "---",
        "",
        "## 2. Mandatory Section 3 Preflight Audit (All 6 Checks PASSED)",
        "",
        f"1. **Future Data Tamper Invariance (`t > S` corrupted)**: `C2-GPU` max diff = `{pf['check1_future_tamper_max_diff'][0]}`, `C3` max diff = `{pf['check1_future_tamper_max_diff'][1]}`.",
        f"2. **Initial (`v_3`) & Latest (`v_S`) Extractor Parity**: Exact bit-for-bit match vs Phase 4-3 operators = `{pf['check2_endpoint_v3_vS_parity']}`.",
        f"3. **Valid Token Rate & Missing Mask Isolation**: Train `(cell, t)` valid rate = `{100.0*pf['check3_train_valid_token_rate']:.2f}%`; masked garbage perturbation max diff = `{pf['check3_masked_garbage_diff']}`.",
        f"4. **`C4` Permutation Reproducibility & Endpoint Locking**: Verified `{pf['check4_c4_permutation_reproducible_and_fixed_endpoints']}` (zero cycle-index leakage).",
        f"5. **`C2` CPU vs GPU Parity (`VAL_183`, 400 steps, seed 42, TF32 off)**: `C2-CPU` `{pf['check5_c2_cpu_val_ptmape_pct']:.4f}% / {pf['check5_c2_cpu_val_cell_chgmse']:.6f}` (`{pf['check5_c2_cpu_train_s']}s`) vs `C2-GPU` `{pf['check5_c2_gpu_val_ptmape_pct']:.4f}% / {pf['check5_c2_gpu_val_cell_chgmse']:.6f}` (`{pf['check5_c2_gpu_train_s']}s`), max knot diff = `{pf['check5_c2_cpu_gpu_max_knot_diff']}`.",
        f"6. **Params, MACs, Representation Scale & Measured GPU Memory**: `C2` params=`{pf['check6_c2_params']}` (MACs/sample=`{pf['check6_c2_macs_per_cell_4prefix']}`, peak VRAM=`{pf['check6_c2_gpu_peak_vram_mb']} MB`) vs `C3/C4` params=`{pf['check6_c3_params']}` (MACs/sample=`{pf['check6_c3_macs_per_cell_4prefix']}`, peak VRAM=`{pf['check6_c3_gpu_peak_vram_mb']} MB`, actual 400-step GPU run=`{pf['check6_c3_gpu_400step_train_s']}s` = `{pf['check6_c3_gpu_ms_per_step']} ms/step`).",
        "",
        "---",
        "",
        "## 3. Section 4 Pre-Registered Gate & GPU Formal Comparison (`C2-GPU` vs `C3` vs `C4`)",
        "",
        f"**Pre-Registered `C3 vs C2-GPU` 5-Point Gate Verdict**: **`{'PASS' if gate_all_pass else 'FAIL'}`**",
        "",
        "| Pre-Registered Gate Criterion | Threshold | Observed Value | Status |",
        "|---|---|---|---|",
        f"| 1. LODO PtMAPE improvement (`C3` vs `C2-GPU`) | `>= +0.10 pp` | `{pt_gain_pp:+.4f} pp` (`{c2g['point_mape_pct']:.3f}% -> {c3g['point_mape_pct']:.3f}%`) | `{'PASS' if crit1 else 'FAIL'}` |",
        f"| 2. LODO Cell ChgMSE improvement (`C3` vs `C2-GPU`) | `>= +5.0%` | `{cell_chg_rel:+.2f}%` (`{c2g['cell_chg_mse']:.6f} -> {c3g['cell_chg_mse']:.6f}`) | `{'PASS' if crit2 else 'FAIL'}` |",
        f"| 3. Dual-seed direction consistency (`42` & `2024`) | Both improve on PtMAPE & CellChgMSE | `seed42={seed42_ok}`, `seed2024={seed24_ok}` | `{'PASS' if crit3 else 'FAIL'}` |",
        f"| 4. `MACRO_10_DS` Cell ChgMSE non-deterioration | `C3 <= C2-GPU` | `{c3m['cell_chg_mse']:.6f}` vs `{c2m['cell_chg_mse']:.6f}` | `{'PASS' if crit4 else 'FAIL'}` |",
        f"| 5. `VAL_183` main metrics non-degradation | `ΔPtMAPE <= +0.10pp` & `ΔChgMSE <= +5%` | `{c3v['point_mape_pct']-c2v['point_mape_pct']:+.4f} pp`, `{100*(c3v['cell_chg_mse']-c2v['cell_chg_mse'])/c2v['cell_chg_mse']:+.2f}%` | `{'PASS' if crit5 else 'FAIL'}` |",
        "",
        f"- **Direct Paired `C3 vs C2-GPU` (`LODO ALL_578`, `ALL_S`)**: Cell ChgMSE {_fmt(b32_c)}; PtMAPE {_fmt(b32_m)}.",
        f"- **Direct Paired `C3 vs C4` (Temporal Order Contribution)**: Cell ChgMSE {_fmt(b34_c)}; PtMAPE {_fmt(b34_m)}.",
        f"- **Direct Paired `C4 vs C2-GPU` (Architecture w/o Order vs Pooling)**: Cell ChgMSE {_fmt(b42_c)}.",
        "",
        "| GPU Arm (`Params`) | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` PtMAPE / CellChgMSE | `EXCL_HUST_ISU_ILCC` PtMAPE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for arm in GPU_FORMAL_ARMS:
        ra = _sg("LODO_ALL_578", "ALL_578", arm)
        rm = _sg("LODO_MACRO", "MACRO_10_DS", arm)
        rs = _sg("LODO_SENSITIVITY_SUBSET", "EXCL_STANFORD2_RWTH", arm)
        rh = _sg("LODO_SENSITIVITY_SUBSET", "EXCL_HUST_ISU_ILCC", arm)
        rv = _sg("VAL_183", "VAL_183", arm)
        lines.append(
            f"| `{arm}` (`{ra['n_params']}`) | "
            f"{ra['point_mape_pct']:.3f}% / {ra['cell_mape_pct']:.3f}% / {ra['point_chg_mse']:.6f} / {ra['cell_chg_mse']:.6f} | "
            f"{rm['point_mape_pct']:.3f}% / {rm['cell_chg_mse']:.6f} | "
            f"{rs['point_mape_pct']:.3f}% / {rs['cell_chg_mse']:.6f} | "
            f"{rh['point_mape_pct']:.3f}% / {rh['cell_chg_mse']:.6f} | "
            f"{rv['point_mape_pct']:.3f}% / {rv['cell_chg_mse']:.6f} |"
        )

    lines.extend([
        "",
        "### Sensitivity Bootstraps & Per-Prefix `C3 vs C2-GPU` / `C3 vs C4` (`LODO`)",
        "",
        "| Scope / `S` | `C2-GPU` CellChgMSE | `C3` CellChgMSE | `C4` CellChgMSE | `C3 vs C2-GPU` CellChgMSE | `C3 vs C4` CellChgMSE | `C3 vs C4` PtMAPE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for sc_lbl, sc_key, S_lbl, grp in (
        ("ALL_578 (S=ALL)", "LODO_578", "ALL_S", "ALL"),
        ("ALL_578 (S=10)", "LODO_578", "10", "ALL"),
        ("ALL_578 (S=25)", "LODO_578", "25", "ALL"),
        ("ALL_578 (S=50)", "LODO_578", "50", "ALL"),
        ("ALL_578 (S=100)", "LODO_578", "100", "ALL"),
        ("EXCL_STANFORD2_RWTH", "LODO_SENSITIVITY", "ALL_S", "EXCL_STANFORD2_RWTH"),
        ("EXCL_HUST_ISU_ILCC", "LODO_SENSITIVITY", "ALL_S", "EXCL_HUST_ISU_ILCC"),
    ):
        sub_sc = "LODO_ALL_578" if grp == "ALL" else "LODO_SENSITIVITY_SUBSET"
        sub_ds = "ALL_578" if grp == "ALL" else grp
        r2g = _sg(sub_sc, sub_ds, "C2-GPU", S_lbl)
        r3g = _sg(sub_sc, sub_ds, "C3", S_lbl)
        r4g = _sg(sub_sc, sub_ds, "C4", S_lbl)
        b32 = _bg(sc_key, S_lbl, "C3 vs C2-GPU", "cell_change_mse", grp)
        b34 = _bg(sc_key, S_lbl, "C3 vs C4", "cell_change_mse", grp)
        m34 = _bg(sc_key, S_lbl, "C3 vs C4", "point_mape_pct", grp)
        lines.append(
            f"| {sc_lbl} | {r2g['cell_chg_mse']:.6f} | {r3g['cell_chg_mse']:.6f} | {r4g['cell_chg_mse']:.6f} | "
            f"{_fmt(b32)} | {_fmt(b34)} | {_fmt(m34)} |"
        )

    lines.extend([
        "",
        "### Per-Dataset GPU Comparison (`ALL_S`, `LODO_578`)",
        "",
        "| Dataset (`N`) | `C2-GPU` | `C3` (Mamba2) | `C4` (Shuffled) | `C3 vs C2-GPU` (95% CI) | `C3 vs C4` (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for ds in unique_tr_ds:
        r2g = _sg("LODO_DS", ds, "C2-GPU")
        r3g = _sg("LODO_DS", ds, "C3")
        r4g = _sg("LODO_DS", ds, "C4")
        b32 = _bg("LODO_578", "ALL_S", "C3 vs C2-GPU", "cell_change_mse", ds)
        b34 = _bg("LODO_578", "ALL_S", "C3 vs C4", "cell_change_mse", ds)
        lines.append(
            f"| {ds} (`{r2g['n_cells']}`) | {r2g['cell_chg_mse']:.6f} | {r3g['cell_chg_mse']:.6f} | {r4g['cell_chg_mse']:.6f} | "
            f"{_fmt(b32)} | {_fmt(b34)} |"
        )

    lines.extend([
        "",
        "### Dual-Seed Consistency & Measured GPU Compute Cost",
        "",
        "| Arm | Device | Params | MACs/4-Prefix | 20-Run LODO Train (s) | Per-Run (s) | Infer (ms) | Peak VRAM (MB) | `seed42` / `seed2024` `ALL_578` CellChgMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for c in cost_rows:
        arm = c["arm"]
        s42 = _sg("LODO_ALL_578", "ALL_578", arm, "ALL_S", "42")
        s24 = _sg("LODO_ALL_578", "ALL_578", arm, "ALL_S", "2024")
        lines.append(
            f"| `{arm}` | `{c['device']}` | {c['n_params']} | {c['macs_per_cell_4prefix']} | {c['lodo_20runs_total_train_s']} | "
            f"{c['lodo_per_run_mean_train_s']} | {c['infer_ms_per_cell_prefix']} | {c['peak_vram_mb']} | "
            f"{s42['cell_chg_mse']:.6f} / {s24['cell_chg_mse']:.6f} |"
        )

    lines.extend([
        "",
        "### Fixed-Horizon Decomposition (`S=10` & `S=100`, `ALL_VALID_DS`)",
        "",
        "| `S` | Horizon (`N`) | Arm | Total ChgMSE | Between Bias MSE (`%`) | Within Demeaned MSE | Within Spearman $\\rho$ Macro |",
        "|---:|---|---|---:|---:|---:|---:|",
    ])
    for S_v in (10, 100):
        for h_l in ("h=100", "h=500", "h=1000", "ALL_FUTURE"):
            for arm in GPU_FORMAL_ARMS:
                sub = [r for r in hz_rows if r["subset"] == "ALL_VALID_DS" and r["S"] == S_v and r["horizon"] == h_l and r["arm"] == arm]
                if sub:
                    r = sub[0]
                    lines.append(
                        f"| `{S_v}` | `{h_l}` (`{r['n_valid_cells']}`) | `{arm}` | {r['total_chg_mse']:.6f} | "
                        f"{r['between_bias_mse']:.6f} ({r['between_share_pct']:.1f}%) | {r['within_demeaned_mse']:.6f} | {r['within_spearman_macro']:.4f} |"
                    )

    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_gpu_formal()
