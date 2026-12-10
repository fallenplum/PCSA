#!/usr/bin/env python3
"""Phase IntraMamba-Final Stage 2: A4 Lock-In & 2x2 Factorial Ablation (A1, A2, A4, A3).

A4 = A1 (native Mamba2, use_phys_time=False) + A3 (zero-shortcut pure-excitation overpotential aux, 15% grad cap).
Strict parameter parity with A3: 184,058 params.
Identical training protocol: Train_578 -> VAL_183, seed={42, 2024}, 60 epochs, 4380 steps, bs=32, AdamW.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Clean lightgbm stub
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types

    _lgbm_stub = _types.ModuleType("lightgbm")

    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
from scripts.phase_intramamba.intramamba_models import D_POINT_IN, make_intramamba_model
from scripts.phase_intramamba.run_phase_intramamba import (
    _build_batch_tensors,
    _eval_split_predictions_and_aux,
    _load_intramamba_cache,
    _run_aux_packed,
    _to_dev_split,
    train_one_run,
)
from scripts.phase_intramamba_final.stage1_zero_retrain_audit import (
    _aux_decomposition_for_model,
    _per_cell_prefix_metrics,
)
from scripts.phase_q1.qemamba_models import assemble_macro_features, fit_apply_macro_standardizer
from scripts.phase_q1.run_phase_q1 import (
    SEEDS,
    _write_csv,
    evaluate_predictions_full,
    precompute_cell_prefix_gram,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


def run_a4_pretrain_assertions(
    tr_dev: Dict[str, torch.Tensor],
    tr_macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """Verify all Stage 2 pre-training hard assertions before launching A4 training."""
    print("\n=== Stage 2 Pre-Training Hard Assertions for A4 ===")
    receipt: Dict[str, Any] = {}

    # 1. Exact param count == 184,058 (identical to A3) & bit-identical init with A3 at same seed
    for sd in SEEDS:
        set_strict_fp32_determinism()
        with isolated_cpu_seed(sd):
            m3 = make_intramamba_model("A3").to(device)
        set_strict_fp32_determinism()
        with isolated_cpu_seed(sd):
            m4 = make_intramamba_model("A4").to(device)
        p3 = sum(p.numel() for p in m3.parameters() if p.requires_grad)
        p4 = sum(p.numel() for p in m4.parameters() if p.requires_grad)
        assert p3 == 184058 and p4 == 184058, f"Param mismatch: A3={p3}, A4={p4}"
        max_init_diff = 0.0
        sd3, sd4 = m3.state_dict(), m4.state_dict()
        assert list(sd3.keys()) == list(sd4.keys()), "State dict key mismatch between A3 and A4!"
        for k in sd3:
            max_init_diff = max(max_init_diff, float((sd3[k] - sd4[k]).abs().max().item()))
        assert max_init_diff == 0.0, f"A3 vs A4 init diff at seed {sd}: {max_init_diff}"
    receipt["a4_param_count"] = 184058
    receipt["a3_a4_init_max_diff"] = 0.0
    print("  [PASS] A4 param count == 184,058 == A3, bit-identical init across seeds 42 & 2024.")

    # 2. A4 trunk state update matches A1 identically when loaded with A1 trunk weights
    set_strict_fp32_determinism()
    with isolated_cpu_seed(42):
        m1 = make_intramamba_model("A1").to(device)
        m4 = make_intramamba_model("A4").to(device)
    assert all(not lay.use_phys_time for lay in m4.cycle_backbone.layers)
    m4.load_state_dict(m1.state_dict(), strict=False)
    m1.eval()
    m4.eval()
    ci = torch.arange(8, device=device)
    si = torch.full((8,), 3, dtype=torch.long, device=device)
    bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci, si, PREFIX_LEN)
    s_vec = torch.full((8,), 100, dtype=torch.long, device=device)
    with torch.no_grad():
        k1, _ = m1.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_vec)
        k4, _ = m4.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_vec)
        trunk_diff = float((k1 - k4).abs().max().item())
    assert trunk_diff < 1e-6, f"A4 vs A1 state update mismatch: {trunk_diff}"
    receipt["a4_vs_a1_trunk_max_diff"] = trunk_diff
    print(f"  [PASS] A4 trunk matches A1 state update identically (max_diff={trunk_diff:.2e}).")

    # 3. Right-padding zero pollution & finite gradients
    rng = torch.Generator(device=device).manual_seed(2026)
    B_syn, L_syn = 6, 128
    nv_syn = torch.tensor([65, 90, 128, 72, 100, 110], device=device)
    pos_grid = torch.arange(L_syn, device=device).unsqueeze(0)
    valid_syn = pos_grid < nv_syn.unsqueeze(1)
    st_syn = torch.where(pos_grid < 40, 0, torch.where(pos_grid < 50, 1, 2)).to(torch.uint8)
    st_syn = torch.where(valid_syn, st_syn, torch.tensor(3, dtype=torch.uint8, device=device))
    z_syn = torch.linspace(0.0, 1.0, L_syn, device=device).unsqueeze(0).expand(B_syn, L_syn).clone()
    pt_syn1 = torch.randn((B_syn, L_syn, D_POINT_IN), device=device) * 0.5
    dt_syn1 = torch.where(valid_syn, torch.rand((B_syn, L_syn), generator=rng, device=device) * 100.0, 0.0)
    pt_syn2 = pt_syn1.clone()
    dt_syn2 = dt_syn1.clone()
    pt_syn2[~valid_syn] = 999.0
    dt_syn2[~valid_syn] = 3600.0

    m4.train()
    h1, rf1, _ = m4.encode_cycles_packed(pt_syn1, dt_syn1, st_syn, z_syn)
    ((h1.sum() + rf1.sum()) * 1e-2).backward()
    for pname, p in m4.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in A4.{pname}"
    m4.eval()
    with torch.no_grad():
        ha, rfa, _ = m4.encode_cycles_packed(pt_syn1, dt_syn1, st_syn, z_syn)
        hb, rfb, _ = m4.encode_cycles_packed(pt_syn2, dt_syn2, st_syn, z_syn)
        pad_diff = float((ha[valid_syn] - hb[valid_syn]).abs().max().item())
    assert pad_diff < 1e-5, f"A4 right-pad pollution: {pad_diff}"
    receipt["pad_tok_diff"] = pad_diff
    print(f"  [PASS] A4 finite gradients & right-pad zero pollution (diff={pad_diff:.2e}).")

    # 4. Prefix causality + aux eta zero-shortcut check
    max_causal = 0.0
    for s_idx, S in enumerate(PREFIX_GRID):
        s_v = torch.full((8,), S, dtype=torch.long, device=device)
        mac_s = tr_macro_dev[ci, s_idx]
        pt_p = bt["pt_in"].clone()
        dt_p = bt["dt_sec"].clone()
        bp_p = bt["bypass"].clone()
        cv_p = bt["cyc_valid"].clone()
        if S < PREFIX_LEN:
            pt_p[:, S:] = 7.77
            dt_p[:, S:] = 3600.0
            bp_p[:, S:] = -9.9
            cv_p[:, S:] = False
        with torch.no_grad():
            ka, _ = m4.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], mac_s, s_v)
            kb, _ = m4.forward_b3_knots(pt_p, dt_p, bt["step_id"], bt["z_raw"], bp_p, cv_p, mac_s, s_v)
            max_causal = max(max_causal, float((ka - kb).abs().max().item()))
    assert max_causal < 1e-6, f"A4 causal leakage: {max_causal}"
    receipt["max_causal_diff"] = max_causal

    bt_10 = {k: (v[:, :10] if v.ndim >= 2 and v.shape[1] == PREFIX_LEN else v) for k, v in bt.items()}
    bt_10_p = dict(bt_10)
    pt_ep = bt_10["pt_in"].clone()
    pt_ep[:, :, :, 1] += 100.0
    bt_10_p["pt_in"] = pt_ep
    act_b, act_c = torch.nonzero(bt_10["cyc_valid"], as_tuple=True)
    with torch.no_grad():
        o1 = _run_aux_packed(m4, bt_10, act_b, act_c)
        o2 = _run_aux_packed(m4, bt_10_p, act_b, act_c)
        eta_diff = float((o1["loss_aux"] - o2["loss_aux"]).abs().item())
    assert eta_diff == 0.0, f"A4 aux eta shortcut leaked: {eta_diff}"
    receipt["aux_eta_shortcut_diff"] = eta_diff
    print(f"  [PASS] A4 prefix causal diff={max_causal:.2e}, aux eta shortcut diff={eta_diff:.2e}.")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase IntraMamba-Final Stage 2: Train A4 & 2x2 Factorial Analysis")
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--meta", type=str, required=True)
    ap.add_argument("--temp", type=str, required=True)
    ap.add_argument("--intramamba-npz", type=str, required=True)
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    dev_name = torch.cuda.get_device_name(device.index or 0)
    hostname = socket.gethostname()
    print(f"[Stage 2] host={hostname}, gpu={dev_name}")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]
    ds_va = list(va_sp["dataset"])

    cache = _load_intramamba_cache(Path(args.intramamba_npz), tr_sha, va_sha)
    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    macro_tr_raw = assemble_macro_features(ext_tr, bundle["raw_r3_tr"])
    macro_va_raw = assemble_macro_features(ext_va, bundle["raw_r3_va"])
    tr_macro_t, ev_macro_t = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw)

    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    M_B3_dev = torch.from_numpy(build_b3_interp_matrix_fp64().astype(np.float32)).to(device)
    gram_dev = precompute_cell_prefix_gram(bundle, torch.from_numpy(anchor_tr).float(), M_B3_dev, device)

    tr_dev = _to_dev_split(cache["tr"], device)
    ev_dev = _to_dev_split(cache["ev"], device)
    tr_macro_dev = tr_macro_t.to(device)
    ev_macro_dev = ev_macro_t.to(device)
    stats_dev = {k: cache[k].to(device) for k in ("x10_med", "x10_scale", "bypass_med", "bypass_scale")}

    # Pre-train assertions
    gate_receipt = run_a4_pretrain_assertions(tr_dev, tr_macro_dev, stats_dev, device)

    # Train A4 for seed={42, 2024} (identical bs=32, grad_accum=1, 60 epochs, 4380 steps)
    a4_runs: Dict[int, Dict[str, Any]] = {}
    a4_inf_stats: List[Dict[str, Any]] = []
    a4_aux_decomp: Dict[int, Any] = {}
    for sd in SEEDS:
        print(f"\n--- Training A4 (seed={sd}) ---")
        res = train_one_run(
            "A4",
            sd,
            tr_dev=tr_dev,
            ev_dev=ev_dev,
            tr_macro_dev=tr_macro_dev,
            ev_macro_dev=ev_macro_dev,
            stats_dev=stats_dev,
            global_dt_med_sec=cache["global_dt_med_sec"],
            gram=gram_dev,
            M_B3_dev=M_B3_dev,
            tr_sha=tr_sha,
            va_sha=va_sha,
            batch_size=32,
            grad_accum=1,
            runs_dir=runs_dir,
            device=device,
        )
        a4_runs[sd] = res
        ev_r = evaluate_predictions_full({42: res["delta_pred"], 2024: res["delta_pred"]}, va_sp, anchor_va)
        p_sd = ev_r["pooled_by_seed"][42]
        ov_sd = p_sd["overall"]
        ds_eq = summarize_dataset_equal(p_sd)
        print(
            f"  [A4 s={sd}] CellChgMSE={ov_sd['cell_change_mse']:.6f} | "
            f"PointMAPE={ov_sd['point_mape_pct']:.4f}% | MacroDS={ds_eq['macro_ds_cell_chg_mse']:.6f} | "
            f"time={res['train_sec']:.1f}s | peakVRAM={res['peak_mem_mb']:.1f}MB"
        )

        # Measure A4 inference latency + aux decomposition
        ckpt = torch.load(runs_dir / f"A4_s{sd}_ckpt.pt", map_location="cpu", weights_only=False)
        m4 = make_intramamba_model("A4").to(device)
        m4.load_state_dict(ckpt["state_dict"], strict=True)
        m4.eval()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_inf = time.perf_counter()
        _eval_split_predictions_and_aux(m4, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
        torch.cuda.synchronize(device)
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        inf_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        n_all = sum(p.numel() for p in m4.parameters())
        n_aux = sum(p.numel() for n_, p in m4.named_parameters() if n_.startswith("aux_"))
        a4_inf_stats.append({
            "arm": "A4",
            "seed": sd,
            "train_params": int(n_all),
            "infer_params": int(n_all - n_aux),
            "train_sec": round(res["train_sec"], 2),
            "train_peak_vram_mb": round(res["peak_mem_mb"], 2),
            "val_infer_total_ms": round(inf_ms, 2),
            "val_infer_ms_per_cell_prefix": round(inf_ms / (len(ds_va) * len(PREFIX_GRID)), 4),
            "val_infer_peak_vram_mb": round(inf_vram, 2),
        })
        dec = _aux_decomposition_for_model(m4, ev_dev, ev_macro_dev, stats_dev, ds_va, device)
        a4_aux_decomp[sd] = dec["overall_point_weighted"]
        print(
            f"  [A4 s={sd} Aux] Full={dec['overall_point_weighted']['rmse_full_mv']:.2f}mV | "
            f"LinOnly={dec['overall_point_weighted']['rmse_linear_only_mv']:.2f}mV | "
            f"NLOnly={dec['overall_point_weighted']['rmse_nonlinear_only_mv']:.2f}mV"
        )

    # =========================================================================
    # 2x2 Factorial Ablation Analysis: {Native Mamba2, PhysTime ZOH} x {No Aux, With Aux}
    # =========================================================================
    print("\n=== Stage 2: Complete 2x2 Factorial Ablation (A1, A2, A4, A3) ===")
    arms_2x2 = ("A1", "A2", "A4", "A3")
    preds_2x2: Dict[str, Dict[int, np.ndarray]] = {}
    cell_vecs: Dict[str, np.ndarray] = {}
    fac_rows = []
    for arm in arms_2x2:
        preds_2x2[arm] = {}
        c_list = []
        for sd in SEEDS:
            dp = np.load(runs_dir / f"{arm}_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
            preds_2x2[arm][sd] = dp
            c_list.append(np.nanmean(_per_cell_prefix_metrics(dp, va_sp, anchor_va)["cell_mse"], axis=1))
        cell_vecs[arm] = 0.5 * (c_list[0] + c_list[1])
        ev_full = evaluate_predictions_full(preds_2x2[arm], va_sp, anchor_va)
        p42 = ev_full["pooled_by_seed"][42]
        p24 = ev_full["pooled_by_seed"][2024]
        pm = ev_full["pooled_mean"]["overall"]
        m42 = summarize_dataset_equal(p42)["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(p24)["macro_ds_cell_chg_mse"]
        row = {
            "arm": arm,
            "use_phys_time": arm in ("A2", "A3"),
            "use_aux": arm in ("A3", "A4"),
            "cell_chg_mse_mean": float(pm["cell_change_mse"]),
            "cell_chg_mse_s42": float(p42["overall"]["cell_change_mse"]),
            "cell_chg_mse_s2024": float(p24["overall"]["cell_change_mse"]),
            "point_mse_mean": float(pm["point_change_mse"]),
            "point_mape_mean": float(pm["point_mape_pct"]),
            "macro_ds_mse_mean": 0.5 * (m42 + m24),
            "macro_ds_mse_s42": float(m42),
            "macro_ds_mse_s2024": float(m24),
        }
        for S in PREFIX_GRID:
            row[f"S{S}_cell_mse"] = float(ev_full["by_S_mean"][S]["overall"]["cell_change_mse"])
        fac_rows.append(row)
        print(
            f"  {arm} (phys={int(row['use_phys_time'])}, aux={int(row['use_aux'])}): "
            f"CellMSE={row['cell_chg_mse_mean']:.6f} (42:{row['cell_chg_mse_s42']:.6f}, 2024:{row['cell_chg_mse_s2024']:.6f}) | "
            f"MAPE={row['point_mape_mean']:.4f}% | MacroDS={row['macro_ds_mse_mean']:.6f}"
        )

    _write_csv(out_dir / "stage2_a4_factorial_2x2.csv", fac_rows)

    # Main effects & interaction effect (on CellChg MSE and MacroDS MSE)
    m = {r["arm"]: r for r in fac_rows}
    effects = {}
    for metric in ("cell_chg_mse_mean", "macro_ds_mse_mean", "point_mape_mean"):
        y00 = m["A1"][metric]  # phys=0, aux=0
        y10 = m["A2"][metric]  # phys=1, aux=0
        y01 = m["A4"][metric]  # phys=0, aux=1
        y11 = m["A3"][metric]  # phys=1, aux=1
        effects[metric] = {
            "A1_00": y00,
            "A2_10": y10,
            "A4_01": y01,
            "A3_11": y11,
            "main_effect_phys_time": 0.5 * ((y10 - y00) + (y11 - y01)),
            "main_effect_aux": 0.5 * ((y01 - y00) + (y11 - y10)),
            "interaction_phys_x_aux": (y11 - y10) - (y01 - y00),
            "A4_minus_A1": y01 - y00,
            "A4_minus_A3": y01 - y11,
            "A3_minus_A2": y11 - y10,
        }

    # Paired Cluster Bootstrap for key 2x2 comparisons (clustered by aging_condition_id)
    ac_va = va_sp["aging_condition_id"].numpy()
    boot_rows = []
    for cand, base in [("A4", "A1"), ("A4", "A3"), ("A3", "A2"), ("A2", "A1"), ("A4", "A2")]:
        bs = paired_cluster_bootstrap(cell_vecs[base], cell_vecs[cand], ac_va, n_boot=10000, seed=2026)
        boot_rows.append({
            "comparison": f"{cand} vs {base}",
            "base_mse": round(float(bs["a1_mean"]), 7),
            "cand_mse": round(float(bs["arm_mean"]), 7),
            "paired_diff_base_minus_cand": round(float(bs["paired_diff_mean"]), 7),
            "rel_imp_pct": round(float(bs["rel_imp_pct"]), 3),
            "ci95_rel_lo_pct": round(float(bs["rel_ci_95_lo_pct"]), 3),
            "ci95_rel_hi_pct": round(float(bs["rel_ci_95_hi_pct"]), 3),
            "prob_positive_pct": round(float(bs["prob_positive_pct"]), 2),
            "improved_cell_pct": round(float(bs["improved_cell_pct"]), 2),
        })
        print(
            f"  [Boot {cand} vs {base}] rel={bs['rel_imp_pct']:+.2f}%, "
            f"95% CI=[{bs['rel_ci_95_lo_pct']:+.2f}%, {bs['rel_ci_95_hi_pct']:+.2f}%], prob_pos={bs['prob_positive_pct']:.1f}%"
        )
    _write_csv(out_dir / "stage2_a4_paired_bootstrap.csv", boot_rows)

    write_strict_json(
        out_dir / "stage2_a4_summary.json",
        {
            "test_accessed": False,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "pretrain_gates": gate_receipt,
            "a4_compute_stats": a4_inf_stats,
            "a4_aux_epoch_logs": {str(sd): a4_runs[sd]["aux_diag_rows"] for sd in SEEDS},
            "a4_aux_decomposition": {str(sd): a4_aux_decomp[sd] for sd in SEEDS},
            "factorial_effects": effects,
            "paired_bootstrap": boot_rows,
            "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        },
    )
    print(f"\n[STAGE2_DONE] Completed in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
