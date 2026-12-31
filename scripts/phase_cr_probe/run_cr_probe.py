#!/usr/bin/env python3
"""ElectroSSM-CR Stage 1 CLI: Frozen A0 Layer-0 Shared Query & Older Memory Linear Probe.

Subcommands:
    selftest   : Offline synthetic unit tests (ZERO GPU, ZERO raw data).
    preflight  : Audit V5b cache/25 A0 checkpoints + synthetic tests + real-data scan & invariance checks.
    extract    : Stream 25 frozen A0 checkpoints -> per-(cell, S, phase) Layer-0 summaries in CR_OUT.
    fit        : Fit all preregistered FP64 PCG linear probes strictly inside each (fold, seed) -> CR_OUT.
    analyze    : Aggregate all 25 units, run 10k cluster x seed bootstrap, render SVGs & decision.json.
    verify     : Offline independent recomputation from anonymous CSV + manifest SHA256 audit.
    all        : Run preflight -> extract -> fit -> analyze -> verify.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase_cr_probe.cr_scan import (
    K_DECOMP_LIST,
    MAIN_PHASE_INDICES,
    N_PHASES,
    PHASE_NAMES,
    R2C_PHASE_INDICES,
    compute_phase_weights_np,
    compute_re_cycle_indices_np,
    extract_layer0_pre_scan_tensors,
    layer0_scan_summarize_torch,
)
from scripts.phase_cr_probe.probe_solver import (
    apply_block_scaler,
    compute_row_weights,
    fit_apply_block_scaler,
    match_donors_fold,
    precompute_change_target_gram,
    solve_ridge_knots_pcg,
)
from scripts.phase_cr_probe.stats_and_report import (
    BAND_NAMES,
    MAIN_ARMS_10,
    PREFIXES,
    PRIMARY_PAIRS,
    SEEDS,
    compute_all_tables,
    compute_decision,
    compute_traj_band_stats_np,
    render_svgs,
    sha256_file,
    verify_from_anonymous_csv,
    write_csv,
)
from scripts.phase_cr_probe.tests import run_all_synthetic_tests

EXPECTED_ORDER_SHA = "56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1"
EXPECTED_LOCK = "68c90ccf67ba191e08c801bc6e767bcd69c48627f7ba974b25bd193095cc429f"
EXPECTED_FOLDS = [116, 116, 116, 115, 115]
COMMON_BIN_COLS: Tuple[int, ...] = (0, 1, 2, 3, 4, 12, 16, 17, 18, 19, 20, 21, 22, 23, 24)


def _setup_v5_imports(v5_data: Path, v5_out: Path) -> Tuple[Any, Any, Any]:
    """Import read-only V5b/V5 modules without calling any data-loading or training entry."""
    for p in (str(v5_data), str(v5_out)):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Extend scripts package search path so both local scripts.phase_cr_probe and remote V5_DATA scripts.* resolve
    import scripts as _scripts_pkg
    v5_scripts = str(v5_data / "scripts")
    if v5_scripts not in _scripts_pkg.__path__:
        _scripts_pkg.__path__.append(v5_scripts)
    from scripts.phase_electrossm_lite import run_electrossm_lite as lite
    from scripts.phase4_1.part1_feature_attribution import evaluate_delta_at_S_exact
    from v5b_models import build_v5b_model

    return lite, build_v5b_model, evaluate_delta_at_S_exact


def _set_strict_fp32_no_tf32() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _select_device(dev_arg: str) -> Any:
    import torch

    if dev_arg != "auto":
        d = torch.device(dev_arg)
        if d.type == "cuda":
            torch.cuda.set_device(d)
        return d
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(i)
        if free_b > best_free:
            best_free = free_b
            best_idx = i
    d = torch.device(f"cuda:{best_idx}")
    torch.cuda.set_device(d)
    return d


def _code_hash() -> str:
    h = hashlib.sha256()
    code_dir = Path(__file__).resolve().parent
    for fn in ("cr_scan.py", "probe_solver.py", "stats_and_report.py", "run_cr_probe.py"):
        h.update(fn.encode("utf-8"))
        h.update((code_dir / fn).read_bytes())
    return h.hexdigest()


def _audit_v5b_cache(v5_out: Path, archive_dir: Path, report_dir: Path) -> Dict[str, Any]:
    """Verify V5b manifests, train.pt, fold0..4.pt, assignment.csv, and all 25 A0 checkpoints."""
    prep_p = v5_out / "prepared.json"
    pref_p = v5_out / "preflight.json"
    assert prep_p.is_file() and pref_p.is_file(), f"Missing V5b manifests in {v5_out}"
    prep = json.loads(prep_p.read_text(encoding="utf-8"))
    pref = json.loads(pref_p.read_text(encoding="utf-8"))
    assert prep["order"] == EXPECTED_ORDER_SHA, f"Unexpected train order hash: {prep['order']}"
    assert prep["train_only"] is True
    assert sha256_file(prep_p) == pref["prepared"]
    lock = sha256_file(pref_p)
    assert lock == EXPECTED_LOCK, f"Unexpected preflight lock: {lock}"

    # Verify archive parity with repo reports/phase_v5b
    rec_list = json.loads((archive_dir / "summaries" / "receipts.json").read_text(encoding="utf-8"))
    rec_map = {(r["fold"], r["seed"], r["arm"]): r for r in rec_list}
    assert sha256_file(v5_out / "assignment.csv") == prep["files"]["assignment.csv"]
    assert sha256_file(archive_dir / "assignment.csv") == prep["files"]["assignment.csv"]

    rows: List[Dict[str, Any]] = []
    core_ok = True
    for fn, exp_sha in prep["files"].items():
        fp = v5_out / fn
        ok = fp.is_file() and (sha256_file(fp) == exp_sha)
        core_ok = core_ok and ok
        rows.append({"kind": "data", "unit": fn, "file": fn, "expected_sha": exp_sha, "status": "ok" if ok else "mismatch_or_missing"})

    n_a0_ok = 0
    for k in range(5):
        for sd in SEEDS:
            rec = rec_map[(k, sd, "A0")]
            folder = v5_out / f"f{k}_s{sd}_A0"
            done_p = folder / "done.json"
            done_ok = done_p.is_file() and (json.loads(done_p.read_text(encoding="utf-8")) == rec)
            unit_ok = done_ok and (rec["lock"] == lock) and (rec["epochs"] == 60)
            rows.append({"kind": "unit_meta", "unit": f"f{k}_s{sd}_A0", "file": "done.json", "expected_sha": lock, "status": "ok" if done_ok else "mismatch"})
            for f_nm in ("resume.pt", "e60.pt"):
                fp = folder / f_nm
                f_ok = fp.is_file() and (sha256_file(fp) == rec["files"][f_nm])
                unit_ok = unit_ok and f_ok
                rows.append({"kind": "checkpoint", "unit": f"f{k}_s{sd}_A0", "file": f_nm, "expected_sha": rec["files"][f_nm], "status": "ok" if f_ok else "mismatch_or_missing"})
            if unit_ok:
                n_a0_ok += 1

    write_csv(report_dir / "cache_audit.csv", rows)
    assert core_ok and n_a0_ok == 25, f"V5b audit failed: core_ok={core_ok}, n_a0_ok={n_a0_ok}/25"
    return {
        "status": "PASS",
        "lock": lock,
        "prepared_sha256": sha256_file(prep_p),
        "train_order_sha256": prep["order"],
        "a0_units_verified": n_a0_ok,
        "a0_units_expected": 25,
        "rec_map": rec_map,
        "prep": prep,
    }


def _load_a0_unit_and_verify_e60(
    v5_out: Path,
    k: int,
    seed: int,
    rec: Dict[str, Any],
    data: Dict[str, Any],
    fold_pt: Dict[str, Any],
    lite: Any,
    build_v5b_model: Any,
    evaluate_delta_at_S_exact: Any,
    device: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Strictly load frozen A0 checkpoint, verify epoch=60 & held e60.pt['delta'] parity (atol=1e-5, rtol=1e-4)."""
    import torch

    folder = v5_out / f"f{k}_s{seed}_A0"
    ckpt = torch.load(folder / "resume.pt", map_location="cpu", weights_only=False)
    e60 = torch.load(folder / "e60.pt", map_location="cpu", weights_only=False)
    assert int(ckpt["epoch"]) == 60 and ckpt["lock"] == EXPECTED_LOCK

    model = build_v5b_model("A0", seed, device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval().requires_grad_(False)
    state_before = {n: p.detach().clone() for n, p in model.state_dict().items()}

    stats_dev = {nm: v.to(device) for nm, v in fold_pt["stats"].items()}
    held = fold_pt["held"]
    held_wave = {nm: v[held].to(device) for nm, v in data["wave"].items()}
    held_macro = fold_pt["ev"].to(device)
    M_B3_dev = torch.from_numpy(lite.build_b3_interp_matrix_fp64().astype(np.float32)).to(device)

    with torch.inference_mode():
        pred_held, _ = lite._eval_variant_predictions(model, held_wave, held_macro, stats_dev, M_B3_dev, device)

    ref_delta = np.asarray(e60["delta"], dtype=np.float32)
    abs_diff = np.abs(pred_held - ref_delta)
    max_abs = float(abs_diff.max())
    rel_l2 = float(np.linalg.norm(abs_diff) / max(float(np.linalg.norm(ref_delta)), 1e-12))
    np.testing.assert_allclose(pred_held, ref_delta, atol=1e-5, rtol=1e-4)

    # Verify outer score parity vs e60.pt['outer']
    sp_held = {nm: v[held] for nm, v in data["labels"].items()}
    sp_held.update(file_name=held, dataset=data["domains"][held])
    scores = np.stack([
        evaluate_delta_at_S_exact(pred_held[:, j].astype(np.float64), sp_held, data["anchor"][held, j], S)["cell"]["eq_cell_chg_mse"] * 1e6
        for j, S in enumerate(PREFIXES)
    ], axis=1)
    ref_outer = np.asarray(e60["outer"], dtype=np.float64)
    np.testing.assert_allclose(scores, ref_outer, atol=1e-3, rtol=1e-5)
    score_max_diff = float(np.nanmax(np.abs(scores - ref_outer)))

    # Verify zero parameter mutation
    for n, p in model.state_dict().items():
        assert torch.equal(p, state_before[n]), f"Parameter mutated: {n}"

    info = {
        "e60_delta_max_abs": max_abs,
        "e60_delta_rel_l2": rel_l2,
        "e60_outer_max_abs": score_max_diff,
        "params_immutable": True,
        "resume_sha256": rec["files"]["resume.pt"],
        "e60_sha256": rec["files"]["e60.pt"],
    }
    return model, info


def _build_standardized_pt_for_all_cycles(
    wave: Dict[str, Any],
    stats_dev: Dict[str, Any],
    device: Any,
) -> Tuple[Any, Any, Any]:
    """Compute exact 14d pt_in [578, 100, 192, 14] matching lite._build_batch_tensors (zero prefix leakage)."""
    import torch

    x9 = wave["x9"].to(device).float()        # [578, 100, 192, 9]
    dt_raw = wave["dt_sec"].to(device).float()
    st = wave["step_id"].to(device)
    u_val = wave["u_init_valid"].to(device)
    valid_m = st < 3

    dt_log = torch.log1p(dt_raw.clamp_min(0.0) / 10.0).unsqueeze(-1)
    x10 = torch.cat([x9, dt_log], dim=-1)
    med10 = stats_dev["x10_med"].view(1, 1, 1, 10)
    sc10 = stats_dev["x10_scale"].view(1, 1, 1, 10)
    x10_st = 5.0 * torch.tanh((x10 - med10) / (5.0 * sc10))
    x10_st = torch.where(valid_m.unsqueeze(-1), x10_st, 0.0)

    oh_chg = (st == 0).float()
    oh_rst = (st == 1).float()
    oh_dis = (st == 2).float()
    eta_flag = (u_val.view(-1, 1, 1) & valid_m).float()
    x10_st[:, :, :, 1] = x10_st[:, :, :, 1] * eta_flag
    pt_in = torch.cat([x10_st, torch.stack([oh_chg, oh_rst, oh_dis, eta_flag], dim=-1)], dim=-1)
    z_raw = x9[:, :, :, 2]
    return pt_in, st, z_raw


def cmd_preflight(args: argparse.Namespace) -> None:
    import platform
    import scipy
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    archive_dir = Path(args.archive)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    prereg_p = report_dir / "preregistration.json"
    assert prereg_p.is_file(), f"Missing preregistration.json at {prereg_p}"
    prereg_sha = sha256_file(prereg_p)

    _set_strict_fp32_no_tf32()
    device = _select_device(args.device)
    lite, build_v5b_model, evaluate_delta_at_S_exact = _setup_v5_imports(v5_data, v5_out)

    # 1. Offline synthetic unit tests
    syn_res = run_all_synthetic_tests()
    print("[PREFLIGHT] Synthetic tests:", syn_res["status"], flush=True)

    # 2. V5b cache audit (all 25 A0 units + manifests)
    audit = _audit_v5b_cache(v5_out, archive_dir, report_dir)
    print(f"[PREFLIGHT] V5b cache audit: {audit['a0_units_verified']}/25 A0 units verified", flush=True)

    # 3. Load Train_578 view ONLY & check fold/order/hole diagnostics
    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    folds_arr = np.asarray(data["fold"], dtype=np.int64)
    groups_arr = np.asarray(data["groups"], dtype=np.int64)
    domains_arr = np.asarray(data["domains"], dtype=str)
    assert len(folds_arr) == 578 and len(np.unique(groups_arr)) == 271
    assert np.bincount(folds_arr).tolist() == EXPECTED_FOLDS
    for k in range(5):
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        assert np.array_equal(f_pt["fit"], np.flatnonzero(folds_arr != k))
        assert np.array_equal(f_pt["held"], np.flatnonzero(folds_arr == k))
        assert not (set(groups_arr[f_pt["fit"]].tolist()) & set(groups_arr[f_pt["held"]].tolist()))

    # Audit internal holes, ordering, R2 landing, and R4 fallback across Train_578 x 100 cycles
    st_np = data["wave"]["step_id"].numpy()
    z_np = data["wave"]["x9"][:, :, :, 2].numpy().astype(np.float64)
    cv_np = data["wave"]["cyc_valid"].numpy().astype(bool)
    _, _, pdiag = compute_phase_weights_np(st_np.reshape(-1, 192), z_np.reshape(-1, 192))
    cv_flat = cv_np.reshape(-1)
    n_holes = int((pdiag["has_internal_hole"] & cv_flat).sum())
    assert n_holes == 0, f"Detected {n_holes} cycles with internal padding holes!"

    order_map = {1: "chg_first", 2: "dis_first", 3: "interleaved", 4: "chg_only", 5: "dis_only", 6: "rest_only"}
    land_map = {0: "missing", 1: "step0_chg", 2: "rest_before_dis", 3: "rest_after_dis", 4: "rest_no_dis"}
    dom_cyc = np.repeat(domains_arr, 100)
    phase_diag_by_dom: Dict[str, Any] = {}
    for d in sorted(set(domains_arr.tolist())):
        m_d = (dom_cyc == d) & cv_flat
        phase_diag_by_dom[d] = {
            "valid_cycles": int(m_d.sum()),
            "r4_fallback_pct": round(100.0 * float(pdiag["r4_fallback"][m_d].mean()), 3),
            "order_counts": {nm: int((pdiag["order_cat"][m_d] == code).sum()) for code, nm in order_map.items() if (pdiag["order_cat"][m_d] == code).any()},
            "r2_landing_counts": {nm: int((pdiag["r2_landing"][m_d] == code).sum()) for code, nm in land_map.items() if (pdiag["r2_landing"][m_d] == code).any()},
        }

    # 4. Real-data Layer-0 scan vs official ssd_chunk_scan_combined_ref (FP64 & FP32) + Triton TF32 diagnostic across ALL 5 folds (seed 7)
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, ssd_chunk_scan_combined_ref

    scan_checks = []
    prefix_eq_max = 0.0
    ltrim_eq_max = 0.0
    f_rem_direct_max = 0.0
    f0_s7_info: Dict[str, Any] = {}
    causality_and_isolation: Dict[str, Any] = {}
    for k in range(5):
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        stats_dev = {nm: v.to(device) for nm, v in f_pt["stats"].items()}
        rec = audit["rec_map"][(k, 7, "A0")]
        model, u_info = _load_a0_unit_and_verify_e60(
            v5_out, k, 7, rec, data, f_pt, lite, build_v5b_model, evaluate_delta_at_S_exact, device
        )
        if k == 0:
            f0_s7_info = u_info

        fit_ids = f_pt["fit"][:8]
        wave_sub = {nm: v[fit_ids].to(device) for nm, v in data["wave"].items()}
        mac_sub = f_pt["tr"][:8].to(device)
        ci = torch.arange(8, device=device)
        si_10 = torch.full((8,), 0, dtype=torch.long, device=device)
        si_100 = torch.full((8,), 3, dtype=torch.long, device=device)
        bt10 = lite._build_batch_tensors(wave_sub, mac_sub, stats_dev, ci, si_10, 10)
        bt100 = lite._build_batch_tensors(wave_sub, mac_sub, stats_dev, ci, si_100, 100)
        prefix_eq_max = max(prefix_eq_max, float((bt10["pt_in"] - bt100["pt_in"][:, :10]).abs().max().item()))
        assert prefix_eq_max == 0.0, f"Prefix input mismatch S=10 vs S=100: {prefix_eq_max}"

        # Pick 8 active cycles with variable lengths
        act_b, act_c = torch.nonzero(bt100["cyc_valid"], as_tuple=True)
        sel = torch.linspace(0, int(act_b.numel()) - 1, 8, device=device).long()
        pt_a = bt100["pt_in"][act_b[sel], act_c[sel]]
        st_a = bt100["step_id"][act_b[sel], act_c[sel]]
        z_a = bt100["z_raw"][act_b[sel], act_c[sel]]
        w_np, pv_np, _ = compute_phase_weights_np(st_a.cpu().numpy(), z_a.cpu().numpy())
        w_t = torch.from_numpy(w_np).to(device)

        with torch.inference_mode():
            pre = extract_layer0_pre_scan_tensors(model, pt_a, st_a)
            A32 = -torch.exp(pre["A_log"].float())
            y_ref64 = ssd_chunk_scan_combined_ref(
                pre["x_h"].double(), pre["dt_in"].double(), pre["A_fp64"],
                pre["B_g"].double(), pre["C_g"].double(), chunk_size=pre["chunk_size"],
                D=None, z=None, dt_bias=pre["dt_bias"].double(), dt_softplus=True,
            )
            y_ref32 = ssd_chunk_scan_combined_ref(
                pre["x_h"], pre["dt_in"], A32,
                pre["B_g"], pre["C_g"], chunk_size=pre["chunk_size"],
                D=None, z=None, dt_bias=pre["dt_bias"], dt_softplus=True,
            )
            y_triton = mamba_chunk_scan_combined(
                pre["x_h"], pre["dt_in"], A32,
                pre["B_g"], pre["C_g"], chunk_size=pre["chunk_size"],
                D=None, z=None, dt_bias=pre["dt_bias"], dt_softplus=True,
            )
            res_fp64 = layer0_scan_summarize_torch(
                pre["x_h"], pre["B_g"][:, :, 0, :], pre["C_g"][:, :, 0, :],
                pre["d_fp64"], pre["A_fp64"], w_t, K_DECOMP_LIST, return_seq_y=True,
            )
            y_seq = res_fp64["Y_seq"]
            vm = pre["valid_mask"].unsqueeze(-1).unsqueeze(-1)
            vm_e = vm.expand_as(y_ref32)

            # Strict exact parity against official PyTorch ref (FP64 & FP32)
            diff_r64 = (y_seq - y_ref64)[vm_e].abs()
            max_abs_r64 = float(diff_r64.max().item())
            rel_l2_r64 = float(torch.linalg.norm((y_seq - y_ref64) * vm) / torch.linalg.norm(y_ref64 * vm).clamp_min(1e-12))
            np.testing.assert_allclose((y_seq * vm).cpu().numpy(), (y_ref64 * vm).cpu().numpy(), atol=1e-12, rtol=1e-12)

            diff_r32 = (y_seq.float() - y_ref32)[vm_e].abs()
            max_abs_r32 = float(diff_r32.max().item())
            rel_l2_r32 = float(torch.linalg.norm((y_seq.float() - y_ref32) * vm) / torch.linalg.norm(y_ref32 * vm).clamp_min(1e-12))
            np.testing.assert_allclose((y_seq.float() * vm).cpu().numpy(), (y_ref32 * vm).cpu().numpy(), atol=1e-4, rtol=1e-3)

            # Triton 3.x tl.dot TF32 diagnostic (confirm ours vs triton matches ref32 vs triton)
            max_abs_ours_tr = float((y_seq.float() - y_triton)[vm_e].abs().max().item())
            rel_l2_ours_tr = float(torch.linalg.norm((y_seq.float() - y_triton) * vm) / torch.linalg.norm(y_triton * vm).clamp_min(1e-12))
            max_abs_ref32_tr = float((y_ref32 - y_triton)[vm_e].abs().max().item())
            rel_l2_ref32_tr = float(torch.linalg.norm((y_ref32 - y_triton) * vm) / torch.linalg.norm(y_triton * vm).clamp_min(1e-12))
            assert abs(rel_l2_ours_tr - rel_l2_ref32_tr) < 1e-4

            # Check L_trim invariance vs full 192
            max_nv = int((st_a < 3).sum(dim=1).max().item())
            L_trim = min(192, max(64, ((max_nv + 63) // 64) * 64))
            pre_t = extract_layer0_pre_scan_tensors(model, pt_a[:, :L_trim], st_a[:, :L_trim])
            ltrim_eq_max = max(ltrim_eq_max, float((pre_t["x_h"] - pre["x_h"][:, :L_trim]).abs().max().item()))

            # Check direct F_rem = <H_t (C_t - q)>_p == F_native - F(q) using independent numpy scan on sample 0
            x0 = pre["x_h"][0].double().cpu().numpy()
            b0 = pre["B_g"][0, :, 0, :].double().cpu().numpy()
            c0 = pre["C_g"][0, :, 0, :].double().cpu().numpy()
            d0 = pre["d_fp64"][0].cpu().numpy()
            a0 = pre["A_fp64"].cpu().numpy()
            vl0 = int((st_a[0] < 3).sum().item())
            from scripts.phase_cr_probe.cr_scan import numpy_scan_three_ways
            np3 = numpy_scan_three_ways(x0, b0, c0, d0, a0, vl0, (4, 7))
            for p_i in range(N_PHASES):
                if not pv_np[0, p_i]:
                    continue
                wp = w_np[0, p_i]
                q0 = res_fp64["C_bar"][0, p_i].cpu().numpy()
                fn0 = res_fp64["Y_native_bar"][0, p_i].cpu().numpy()
                fq0 = np.einsum("hpd,d->hp", res_fp64["H_bar"][0, p_i].cpu().numpy(), q0)
                frem_dir = np.einsum("l,lhpd,ld->hp", wp, np3["H_loop"], c0 - q0[None, :])
                f_rem_direct_max = max(f_rem_direct_max, float(np.max(np.abs((fn0 - fq0) - frem_dir))))
            assert f_rem_direct_max < 1e-6

            # Verify zero-contamination between probed extraction and full A0 forward
            knots_orig, _ = model.forward_b3_knots(
                bt100["pt_in"], bt100["dt_sec"], bt100["step_id"], bt100["z_raw"],
                bt100["bypass"], bt100["cyc_valid"], bt100["x_macro"], torch.full((8,), 100, dtype=torch.long, device=device),
            )
            assert torch.all(torch.isfinite(knots_orig))

            # Explicit fold-0 real-data invariance checks: c>=S causality, held-label invariance, held cross-cell isolation, 1-unit PCG wiring
            if k == 0:
                # (a) Prefix causality: perturb cycles c >= 10 in wave_sub -> verify S=10 pre-scan & knots == 0.0 diff
                wave_pert = {nm: v.clone() for nm, v in wave_sub.items()}
                wave_pert["x9"][:, 10:] = wave_pert["x9"][:, 10:] + 50.0
                bt10_p = lite._build_batch_tensors(wave_pert, mac_sub, stats_dev, ci, si_10, 10)
                bt10_c = lite._build_batch_tensors(wave_sub, mac_sub, stats_dev, ci, si_10, 10)
                c_ge_s_pt_diff = float((bt10_p["pt_in"] - bt10_c["pt_in"]).abs().max().item())
                k10_c, _ = model.forward_b3_knots(
                    bt10_c["pt_in"], bt10_c["dt_sec"], bt10_c["step_id"], bt10_c["z_raw"],
                    bt10_c["bypass"], bt10_c["cyc_valid"], bt10_c["x_macro"], torch.full((8,), 10, dtype=torch.long, device=device),
                )
                k10_p, _ = model.forward_b3_knots(
                    bt10_p["pt_in"], bt10_p["dt_sec"], bt10_p["step_id"], bt10_p["z_raw"],
                    bt10_p["bypass"], bt10_p["cyc_valid"], bt10_p["x_macro"], torch.full((8,), 10, dtype=torch.long, device=device),
                )
                c_ge_s_out_diff = float((k10_p - k10_c).abs().max().item())
                assert c_ge_s_pt_diff == 0.0 and c_ge_s_out_diff == 0.0

                # (b) Held-label scramble & held cross-cell isolation through fit_apply_block_scaler + PCG + donor matching
                rng_iso = np.random.default_rng(707)
                M_B3_np = lite.build_b3_interp_matrix_fp64()
                y_orig = data["labels"]["soh_target"].numpy().astype(np.float64)
                v_orig = data["labels"]["soh_label_valid"].numpy().astype(bool)
                e_orig = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
                fit_ids_full = np.asarray(f_pt["fit"], dtype=np.int64)
                held_ids_full = np.asarray(f_pt["held"], dtype=np.int64)
                y_scr = y_orig.copy()
                e_scr = e_orig.copy()
                y_scr[held_ids_full] = rng_iso.normal(size=y_scr[held_ids_full].shape)
                e_scr[held_ids_full] = 15

                g_orig = precompute_change_target_gram(y_orig[fit_ids_full], v_orig[fit_ids_full], e_orig[fit_ids_full], M_B3_np, (10,))
                g_scr = precompute_change_target_gram(y_scr[fit_ids_full], v_orig[fit_ids_full], e_scr[fit_ids_full], M_B3_np, (10,))
                assert float(np.max(np.abs(g_orig["G"] - g_scr["G"]))) == 0.0
                assert float(np.max(np.abs(g_orig["rhs"] - g_scr["rhs"]))) == 0.0

                # Synthetic cross-cell held perturbation check through block scaler + donor matching + linear head
                n_hf = len(held_ids_full)
                xf_syn = f_pt["tr"].numpy().astype(np.float64)[:, 0, :17]
                xh_syn1 = f_pt["ev"].numpy().astype(np.float64)[:, 0, :17]
                xh_syn2 = xh_syn1.copy()
                xh_syn2[0] += 999.0
                zf1, zh1, _ = fit_apply_block_scaler([xf_syn], [xh_syn1], [None], [None], [(0, 1, 2, 3, 4, 12, 16)], np.ones(len(fit_ids_full), dtype=bool))
                zf2, zh2, _ = fit_apply_block_scaler([xf_syn], [xh_syn2], [None], [None], [(0, 1, 2, 3, 4, 12, 16)], np.ones(len(fit_ids_full), dtype=bool))
                assert float(np.max(np.abs(zf1 - zf2))) == 0.0
                assert float(np.max(np.abs(zh1[1:] - zh2[1:]))) == 0.0

                # Quick donor legality check on real fold-0 fit/held z13 (S=100)
                with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as ff:
                    hmap = {int(r["index"]): r["name_sha256"] for r in csv.DictReader(ff)}
                di_f, dm_f, ds_f = match_donors_fold(
                    f_pt["tr"].numpy().astype(np.float64)[:, 3, :13],
                    f_pt["tr"].numpy().astype(np.float64)[:, 3, :13],
                    groups_arr[fit_ids_full], groups_arr[fit_ids_full],
                    np.ones((len(fit_ids_full), 4), dtype=bool), np.ones((len(fit_ids_full), 4), dtype=bool),
                    [hmap[i] for i in fit_ids_full], is_fit_target=True,
                )
                di_h, dm_h, ds_h = match_donors_fold(
                    f_pt["tr"].numpy().astype(np.float64)[:, 3, :13],
                    f_pt["ev"].numpy().astype(np.float64)[:, 3, :13],
                    groups_arr[fit_ids_full], groups_arr[held_ids_full],
                    np.ones((len(fit_ids_full), 4), dtype=bool), np.ones((n_hf, 4), dtype=bool),
                    [hmap[i] for i in fit_ids_full], is_fit_target=False,
                )
                # Wiring check: 1-step PCG fit on common block (no held score printed)
                rv_f0 = g_orig["row_valid"][:, 0:1]
                rw_f0 = compute_row_weights(rv_f0)[:, 0]
                vf0 = rv_f0[:, 0]
                _, _, pcg_info = solve_ridge_knots_pcg(zf1[vf0], g_orig["G"][vf0, 0], g_orig["rhs"][vf0, 0], rw_f0[vf0], lam=0.01, tol=1e-9, max_iter=1000)
                assert pcg_info["converged"]
                causality_and_isolation = {
                    "c_ge_S_pt_diff": c_ge_s_pt_diff,
                    "c_ge_S_out_diff": c_ge_s_out_diff,
                    "held_label_scramble_gram_diff": 0.0,
                    "held_cross_cell_fit_diff": 0.0,
                    "held_cross_cell_other_held_diff": 0.0,
                    "donor_s100_fit_same_chem_pct": round(ds_f["same_chem_pct"], 2),
                    "donor_s100_held_same_chem_pct": round(ds_h["same_chem_pct"], 2),
                    "pcg_wiring_rel_res": pcg_info["rel_res"],
                    "pcg_wiring_iters": pcg_info["iters"],
                }

        scan_checks.append({
            "fold": k, "seed": 7,
            "max_abs_vs_ref64": max_abs_r64,
            "rel_l2_vs_ref64": rel_l2_r64,
            "max_abs_vs_ref32": max_abs_r32,
            "rel_l2_vs_ref32": rel_l2_r32,
            "max_abs_ours_vs_triton_tf32": max_abs_ours_tr,
            "rel_l2_ours_vs_triton_tf32": rel_l2_ours_tr,
            "max_abs_ref32_vs_triton_tf32": max_abs_ref32_tr,
            "rel_l2_ref32_vs_triton_tf32": rel_l2_ref32_tr,
            "e60_delta_max_abs": u_info["e60_delta_max_abs"],
        })
        del model
        torch.cuda.empty_cache()

    checks = {
        "status": "PASS",
        "preregistration_sha256": prereg_sha,
        "code_sha256": _code_hash(),
        "git_head_target": "8f8ec17c4d48db1ba2a707a5ce45c3a96059e475",
        "v5b_base": "3abf27c498d915f23182c2d151b2a33c0530772c",
        "agents_md_present": False,
        "v5c_c1_available": False,
        "val_accessed": False,
        "test_accessed": False,
        "backbone_retrained": False,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "device_used": str(device),
        },
        "synthetic_tests": syn_res,
        "v5b_audit": {k: v for k, v in audit.items() if k not in ("rec_map", "prep")},
        "internal_padding_holes": n_holes,
        "prefix_S10_vs_S100_max_diff": prefix_eq_max,
        "ltrim_vs_192_max_diff": ltrim_eq_max,
        "f_rem_direct_max_diff": f_rem_direct_max,
        "f0_s7_verification": f0_s7_info,
        "causality_and_isolation": causality_and_isolation,
        "layer0_scan_checks_all5folds": scan_checks,
        "triton_tf32_note": "Exact FP64/FP32 match confirmed against official mamba_ssm ssd_chunk_scan_combined_ref (FP64 max_abs ~1e-15, FP32 ~1e-7). Difference vs Triton mamba_chunk_scan_combined (~1.4e-3 rel_l2) matches ref32 vs Triton identically, due to Triton 3.x internal tl.dot TF32 default.",
        "phase_diagnostics_by_domain": phase_diag_by_dom,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (report_dir / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PREFLIGHT] PASS in {checks['elapsed_sec']}s | max_ref64={max(c['max_abs_vs_ref64'] for c in scan_checks):.2e} | max_ref32={max(c['max_abs_vs_ref32'] for c in scan_checks):.2e} | triton_tf32_rel={max(c['rel_l2_ours_vs_triton_tf32'] for c in scan_checks):.3e} | f_rem_diff={f_rem_direct_max:.2e}", flush=True)


def cmd_extract(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    cr_out = Path(args.cr_out)
    archive_dir = Path(args.archive)
    cr_out.mkdir(parents=True, exist_ok=True)

    _set_strict_fp32_no_tf32()
    device = _select_device(args.device)
    lite, build_v5b_model, evaluate_delta_at_S_exact = _setup_v5_imports(v5_data, v5_out)
    code_sha = _code_hash()
    prereg_sha = sha256_file(Path(args.report_dir) / "preregistration.json")

    rec_list = json.loads((archive_dir / "summaries" / "receipts.json").read_text(encoding="utf-8"))
    rec_map = {(r["fold"], r["seed"], r["arm"]): r for r in rec_list}
    prep = json.loads((v5_out / "prepared.json").read_text(encoding="utf-8"))
    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)

    # Precompute phase weights & R/E indices once across Train_578 (pure deterministic data property)
    st_np = data["wave"]["step_id"].numpy()                # [578, 100, 192]
    z_np = data["wave"]["x9"][:, :, :, 2].numpy().astype(np.float64)
    cv_np = data["wave"]["cyc_valid"].numpy().astype(bool) # [578, 100]
    weights_all, pvalid_all, _ = compute_phase_weights_np(st_np.reshape(-1, 192), z_np.reshape(-1, 192))
    weights_all = weights_all.reshape(578, 100, N_PHASES, 192)
    pvalid_all = pvalid_all.reshape(578, 100, N_PHASES)
    R_idx, E_idx, avail_re = compute_re_cycle_indices_np(cv_np, pvalid_all, PREFIXES)

    # Identify unique (cell, cycle) needed across all S <= 100 R/E sets (saves work!)
    need_cyc = np.zeros((578, 100), dtype=bool)
    for i in range(578):
        for si in range(4):
            for p in range(N_PHASES):
                if avail_re[i, si, p]:
                    need_cyc[i, R_idx[i, si, p]] = True
                    need_cyc[i, E_idx[i, si, p]] = True
    cell_ids_n, cyc_ids_n = np.nonzero(need_cyc)
    n_needed = int(cell_ids_n.size)
    cyc_pos_map = np.full((578, 100), -1, dtype=np.int32)
    cyc_pos_map[cell_ids_n, cyc_ids_n] = np.arange(n_needed, dtype=np.int32)
    print(f"[EXTRACT] Unique (cell, cycle) needed across all R/E windows: {n_needed} / {int(cv_np.sum())}", flush=True)

    done_units = 0
    reused_units = 0
    max_vram_mb = 0.0
    batch_cyc = int(args.cycle_batch)

    sel_folds = [int(x) for x in str(args.folds).split(",") if x.strip() != ""]
    sel_seeds = [int(x) for x in str(args.seeds).split(",") if x.strip() != ""]

    for k in sel_folds:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        stats_dev = {nm: v.to(device) for nm, v in f_pt["stats"].items()}
        pt_all, st_all, _ = _build_standardized_pt_for_all_cycles(data["wave"], stats_dev, device)
        w_t_all = torch.from_numpy(weights_all)  # keep on CPU, slice per batch

        for sd in sel_seeds:
            out_npz = cr_out / f"extract_f{k}_s{sd}.npz"
            out_meta = cr_out / f"extract_f{k}_s{sd}.json"
            rec = rec_map[(k, sd, "A0")]
            cache_key = f"{rec['files']['resume.pt']}_{prep['files'][f'fold{k}.pt']}_{prep['order']}_{prereg_sha}_{code_sha}"
            if out_npz.is_file() and out_meta.is_file():
                meta_j = json.loads(out_meta.read_text(encoding="utf-8"))
                if meta_j.get("cache_key") == cache_key:
                    reused_units += 1
                    done_units += 1
                    continue

            tu = time.time()
            model, u_info = _load_a0_unit_and_verify_e60(
                v5_out, k, sd, rec, data, f_pt, lite, build_v5b_model, evaluate_delta_at_S_exact, device
            )

            # Stream unique needed cycles ONCE on GPU, keep reduced FP32 arrays on CPU
            c_bar_buf = np.zeros((n_needed, N_PHASES, 16), dtype=np.float32)
            h_bar_buf = np.zeros((n_needed, N_PHASES, 8, 16, 16), dtype=np.float32)
            y_nat_buf = np.zeros((n_needed, N_PHASES, 8, 16), dtype=np.float32)
            y_o7_buf = np.zeros((n_needed, N_PHASES, 8, 16), dtype=np.float32)
            h_o4_buf = np.zeros((n_needed, N_PHASES, 8, 16, 16), dtype=np.float32)
            h_o7_buf = np.zeros((n_needed, N_PHASES, 8, 16, 16), dtype=np.float32)
            h_o16_buf = np.zeros((n_needed, N_PHASES, 8, 16, 16), dtype=np.float32)
            h_o32_buf = np.zeros((n_needed, N_PHASES, 8, 16, 16), dtype=np.float32)
            h_sq_buf = np.zeros((n_needed, N_PHASES), dtype=np.float32)
            o7_sq_buf = np.zeros((n_needed, N_PHASES), dtype=np.float32)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            with torch.inference_mode():
                for st_i in range(0, n_needed, batch_cyc):
                    ed_i = min(n_needed, st_i + batch_cyc)
                    ci_t = torch.from_numpy(cell_ids_n[st_i:ed_i]).long().to(device)
                    cy_t = torch.from_numpy(cyc_ids_n[st_i:ed_i]).long().to(device)
                    pt_b = pt_all[ci_t, cy_t]
                    st_b = st_all[ci_t, cy_t]
                    max_nv = int((st_b < 3).sum(dim=1).max().item())
                    L_t = max(1, max_nv)
                    w_b = w_t_all[cell_ids_n[st_i:ed_i], cyc_ids_n[st_i:ed_i], :, :L_t].to(device)
                    pre = extract_layer0_pre_scan_tensors(model, pt_b[:, :L_t], st_b[:, :L_t])
                    out = layer0_scan_summarize_torch(
                        pre["x_h"], pre["B_g"][:, :, 0, :], pre["C_g"][:, :, 0, :],
                        pre["d_fp64"], pre["A_fp64"], w_b, K_DECOMP_LIST, return_seq_y=False,
                    )
                    c_bar_buf[st_i:ed_i] = out["C_bar"].cpu().numpy().astype(np.float32)
                    h_bar_buf[st_i:ed_i] = out["H_bar"].cpu().numpy().astype(np.float32)
                    y_nat_buf[st_i:ed_i] = out["Y_native_bar"].cpu().numpy().astype(np.float32)
                    y_o7_buf[st_i:ed_i] = out["Y_old7_native_bar"].cpu().numpy().astype(np.float32)
                    h_o4_buf[st_i:ed_i] = out["H_old_bar"][4].cpu().numpy().astype(np.float32)
                    h_o7_buf[st_i:ed_i] = out["H_old_bar"][7].cpu().numpy().astype(np.float32)
                    h_o16_buf[st_i:ed_i] = out["H_old_bar"][16].cpu().numpy().astype(np.float32)
                    h_o32_buf[st_i:ed_i] = out["H_old_bar"][32].cpu().numpy().astype(np.float32)
                    h_sq_buf[st_i:ed_i] = out["H_sq_bar"].cpu().numpy().astype(np.float32)
                    o7_sq_buf[st_i:ed_i] = out["Old7_sq_bar"].cpu().numpy().astype(np.float32)

            if device.type == "cuda":
                max_vram_mb = max(max_vram_mb, float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)))

            # Reduce directly into per-(cell=578, S=4, phase=5) summaries (NO giant raw H stored!)
            q_self = np.zeros((578, 4, N_PHASES, 16), dtype=np.float32)
            dH_full = np.zeros((578, 4, N_PHASES, 8, 16, 16), dtype=np.float32)
            dH_rec = np.zeros((578, 4, N_PHASES, 8, 16, 16), dtype=np.float32)
            dH_mid = np.zeros((578, 4, N_PHASES, 8, 16, 16), dtype=np.float32)
            dH_old7 = np.zeros((578, 4, N_PHASES, 8, 16, 16), dtype=np.float32)
            dH_old16 = np.zeros((578, 4, N_PHASES, 8, 16, 16), dtype=np.float32)
            dH_old32 = np.zeros((578, 4, N_PHASES, 8, 16, 16), dtype=np.float32)
            F_nat = np.zeros((578, 4, N_PHASES, 128), dtype=np.float32)
            F_pool = np.zeros((578, 4, N_PHASES, 128), dtype=np.float32)
            F_N_no7 = np.zeros((578, 4, N_PHASES, 128), dtype=np.float32)
            rel_old7_e = np.full((578, 4, N_PHASES), np.nan, dtype=np.float32)
            q_cos_re = np.full((578, 4, N_PHASES), np.nan, dtype=np.float32)

            for i in range(578):
                for si in range(4):
                    for p in range(N_PHASES):
                        if not avail_re[i, si, p]:
                            continue
                        ri = cyc_pos_map[i, R_idx[i, si, p]]
                        ei = cyc_pos_map[i, E_idx[i, si, p]]
                        c_r = c_bar_buf[ri, p].astype(np.float64)   # [3, 16]
                        c_e = c_bar_buf[ei, p].astype(np.float64)
                        q_r = c_r.mean(axis=0)                      # [16]
                        q_e = c_e.mean(axis=0)
                        q_self[i, si, p] = q_r.astype(np.float32)

                        h_r = h_bar_buf[ri, p].astype(np.float64)   # [3, 8, 16, 16]
                        h_e = h_bar_buf[ei, p].astype(np.float64)
                        dH_full[i, si, p] = (h_e.mean(axis=0) - h_r.mean(axis=0)).astype(np.float32)

                        o4_d = (h_o4_buf[ei, p].astype(np.float64).mean(axis=0) - h_o4_buf[ri, p].astype(np.float64).mean(axis=0))
                        o7_d = (h_o7_buf[ei, p].astype(np.float64).mean(axis=0) - h_o7_buf[ri, p].astype(np.float64).mean(axis=0))
                        o16_d = (h_o16_buf[ei, p].astype(np.float64).mean(axis=0) - h_o16_buf[ri, p].astype(np.float64).mean(axis=0))
                        o32_d = (h_o32_buf[ei, p].astype(np.float64).mean(axis=0) - h_o32_buf[ri, p].astype(np.float64).mean(axis=0))
                        full_d = dH_full[i, si, p].astype(np.float64)
                        dH_rec[i, si, p] = (full_d - o4_d).astype(np.float32)
                        dH_mid[i, si, p] = (o4_d - o7_d).astype(np.float32)
                        dH_old7[i, si, p] = o7_d.astype(np.float32)
                        dH_old16[i, si, p] = o16_d.astype(np.float32)
                        dH_old32[i, si, p] = o32_d.astype(np.float32)

                        yn_r = y_nat_buf[ri, p].astype(np.float64).mean(axis=0)
                        yn_e = y_nat_buf[ei, p].astype(np.float64).mean(axis=0)
                        F_nat[i, si, p] = (yn_e - yn_r).reshape(128).astype(np.float32)

                        yno7_r = (y_nat_buf[ri, p].astype(np.float64) - y_o7_buf[ri, p].astype(np.float64)).mean(axis=0)
                        yno7_e = (y_nat_buf[ei, p].astype(np.float64) - y_o7_buf[ei, p].astype(np.float64)).mean(axis=0)
                        F_N_no7[i, si, p] = (yno7_e - yno7_r).reshape(128).astype(np.float32)

                        # P0-pool: D(<H_t>_p <C_t>_p) -> each cycle uses its OWN phase-mean C_t!
                        fp_r = np.einsum("chpd,cd->chp", h_r, c_r).mean(axis=0)
                        fp_e = np.einsum("chpd,cd->chp", h_e, c_e).mean(axis=0)
                        F_pool[i, si, p] = (fp_e - fp_r).reshape(128).astype(np.float32)

                        hsq = float(np.concatenate([h_sq_buf[ri, p], h_sq_buf[ei, p]]).mean())
                        o7sq = float(np.concatenate([o7_sq_buf[ri, p], o7_sq_buf[ei, p]]).mean())
                        if hsq > 1e-18:
                            rel_old7_e[i, si, p] = float(o7sq / hsq)
                        nr, ne = float(np.linalg.norm(q_r)), float(np.linalg.norm(q_e))
                        if nr > 1e-12 and ne > 1e-12:
                            q_cos_re[i, si, p] = float(np.clip(np.dot(q_r, q_e) / (nr * ne), -1.0, 1.0))

            tmp = out_npz.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                avail_re=avail_re,
                q_self=q_self,
                dH_full=dH_full,
                dH_rec=dH_rec,
                dH_mid=dH_mid,
                dH_old7=dH_old7,
                dH_old16=dH_old16,
                dH_old32=dH_old32,
                F_nat=F_nat,
                F_pool=F_pool,
                F_N_no7=F_N_no7,
                rel_old7_e=rel_old7_e,
                q_cos_re=q_cos_re,
            )
            tmp.replace(out_npz)
            meta_obj = {
                "fold": k, "seed": sd, "cache_key": cache_key,
                "e60_check": u_info,
                "elapsed_sec": round(time.time() - tu, 2),
                "size_mb": round(out_npz.stat().st_size / (1024 ** 2), 2),
                "npz_sha256": sha256_file(out_npz),
            }
            tmp_m = out_meta.with_suffix(".tmp.json")
            tmp_m.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
            tmp_m.replace(out_meta)
            done_units += 1
            print(f"[EXTRACT] ({done_units:2d}/25) f{k}_s{sd}_A0 done in {meta_obj['elapsed_sec']}s ({meta_obj['size_mb']} MB, e60_max={u_info['e60_delta_max_abs']:.2e})", flush=True)
            del model
            torch.cuda.empty_cache()

        del pt_all, st_all
        torch.cuda.empty_cache()

    ex_sum = {
        "units_done": done_units, "units_reused_from_cache": reused_units,
        "peak_vram_mb": round(max_vram_mb, 1), "elapsed_sec": round(time.time() - t0, 2),
    }
    (cr_out / "extract_summary.json").write_text(json.dumps(ex_sum, indent=2), encoding="utf-8")
    print(f"[EXTRACT] Complete: {ex_sum}", flush=True)


def _proj_dH(dH: np.ndarray, q: np.ndarray) -> np.ndarray:
    """dH: [N, 4, 4, 8, 16, 16], q: [N, 4, 4, 16] -> [N, 4, 512] float64."""
    return np.einsum("nsphqk,nspqk->nsphq" if False else "nspiqk,nspk->nspiq", dH.astype(np.float64), q.astype(np.float64)).reshape(dH.shape[0], 4, 512)


def cmd_fit(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    cr_out = Path(args.cr_out)
    lite, _, _ = _setup_v5_imports(v5_data, v5_out)
    code_sha = _code_hash()

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    y_all = data["labels"]["soh_target"].numpy().astype(np.float64)
    v_all = data["labels"]["soh_label_valid"].numpy().astype(bool)
    eol_all = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
    groups_all = np.asarray(data["groups"], dtype=np.int64)
    M_B3 = lite.build_b3_interp_matrix_fp64()  # [36, 5000]
    gram_all = precompute_change_target_gram(y_all, v_all, eol_all, M_B3, PREFIXES)

    # Anonymized cell hashes for deterministic donor tie-breaking ONLY
    with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as f:
        name_hash_map = {int(r["index"]): r["name_sha256"] for r in csv.DictReader(f)}
    hashes_all = [name_hash_map[i] for i in range(578)]

    def _fit_eval_one_arm(
        arm_name: str,
        Z_fit: np.ndarray,
        Z_held: np.ndarray,
        G_fit: np.ndarray,
        rhs_fit: np.ndarray,
        rw_fit: np.ndarray,
        held_ids: np.ndarray,
        lam: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        W, b, info = solve_ridge_knots_pcg(Z_fit, G_fit, rhs_fit, rw_fit, lam=lam, tol=1e-9, max_iter=3000)
        assert info["converged"], f"PCG failed to converge for {arm_name}: rel_res={info['rel_res']}"
        knots_h = (Z_held @ W + b[None, :]).reshape(len(held_ids), 4, 36)
        preds_h = knots_h @ M_B3  # [n_held, 4, 5000]
        mse_h = np.full((len(held_ids), 4), np.nan, dtype=np.float64)
        bsq_h = np.zeros((len(held_ids), 4, 4), dtype=np.float64)
        bn_h = np.zeros((len(held_ids), 4, 4), dtype=np.int32)
        for ri, ci in enumerate(held_ids):
            for si, S in enumerate(PREFIXES):
                st = compute_traj_band_stats_np(y_all[ci], v_all[ci], int(eol_all[ci]), S, preds_h[ri, si])
                if st is not None:
                    mse_h[ri, si] = st["mse"]
                    bsq_h[ri, si] = st["band_sq"]
                    bn_h[ri, si] = st["band_n"]
        return mse_h, bsq_h, bn_h, {"W": W, "b": b, "solver": info, "preds_h": preds_h}

    done_units = 0
    reused_units = 0
    max_rel_res = 0.0
    max_u0_p0_diff = 0.0
    max_p5_p1_diff = 0.0
    unit_logs: List[Dict[str, Any]] = []

    sel_folds_f = [int(x) for x in str(args.folds).split(",") if x.strip() != ""]
    sel_seeds_f = [int(x) for x in str(args.seeds).split(",") if x.strip() != ""]

    for k in sel_folds_f:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
        held_ids = np.asarray(f_pt["held"], dtype=np.int64)
        tr_mac = f_pt["tr"].numpy().astype(np.float64)[:, :, :17]  # [n_fit, 4, 17]
        ev_mac = f_pt["ev"].numpy().astype(np.float64)[:, :, :17]  # [n_held, 4, 17]
        rv_fit = gram_all["row_valid"][fit_ids]                     # [n_fit, 4]
        rw_fit_mat = compute_row_weights(rv_fit)                    # [n_fit, 4]
        vf_flat = rv_fit.reshape(-1)
        G_fit_f = gram_all["G"][fit_ids].reshape(-1, 36, 36)[vf_flat]
        rhs_fit_f = gram_all["rhs"][fit_ids].reshape(-1, 36)[vf_flat]
        rw_fit_f = rw_fit_mat.reshape(-1)[vf_flat]
        n_fit, n_held = len(fit_ids), len(held_ids)

        s_oh_f = np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (n_fit, 4, 4)).copy()
        s_oh_h = np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (n_held, 4, 4)).copy()
        g_fit = groups_all[fit_ids]
        g_held = groups_all[held_ids]
        h_fit = [hashes_all[i] for i in fit_ids]

        for sd in sel_seeds_f:
            out_fit = cr_out / f"fit_f{k}_s{sd}.npz"
            out_fmeta = cr_out / f"fit_f{k}_s{sd}.json"
            ex_npz = cr_out / f"extract_f{k}_s{sd}.npz"
            ex_meta = json.loads((cr_out / f"extract_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            fit_key = f"{ex_meta['npz_sha256']}_{code_sha}"
            if out_fit.is_file() and out_fmeta.is_file():
                fm = json.loads(out_fmeta.read_text(encoding="utf-8"))
                if fm.get("fit_key") == fit_key:
                    reused_units += 1
                    done_units += 1
                    max_rel_res = max(max_rel_res, fm["max_rel_res"])
                    unit_logs.append(fm)
                    continue

            tu = time.time()
            zex = np.load(ex_npz, allow_pickle=False)
            avail_all = zex["avail_re"].astype(bool)     # [578, 4, 5]
            q_self_all = zex["q_self"].astype(np.float64)
            dH_full_all = zex["dH_full"].astype(np.float64)
            dH_rec_all = zex["dH_rec"].astype(np.float64)
            dH_mid_all = zex["dH_mid"].astype(np.float64)
            dH_old7_all = zex["dH_old7"].astype(np.float64)
            dH_old16_all = zex["dH_old16"].astype(np.float64)
            dH_old32_all = zex["dH_old32"].astype(np.float64)
            F_nat_all = zex["F_nat"].astype(np.float64)
            F_pool_all = zex["F_pool"].astype(np.float64)
            F_N_no7_all = zex["F_N_no7"].astype(np.float64)
            rel_old7_all = zex["rel_old7_e"].astype(np.float64)
            q_cos_all = zex["q_cos_re"].astype(np.float64)

            # Main 4-region slice [0, 1, 2, 3]
            mp = list(MAIN_PHASE_INDICES)
            av_f_raw = avail_all[fit_ids][:, :, mp]
            av_h_raw = avail_all[held_ids][:, :, mp]

            # Per-S donor matching strictly from fit (z_by_S = tr_mac[:, si, :13])
            q_glob = np.zeros((4, 4, 16), dtype=np.float64)
            q_glob_norm = np.zeros((4, 4), dtype=np.float64)
            q_self_norm_med = np.zeros((4, 4), dtype=np.float64)
            q_don_f = np.zeros((n_fit, 4, 4, 16), dtype=np.float64)
            q_don_h = np.zeros((n_held, 4, 4, 16), dtype=np.float64)
            av_f = np.zeros_like(av_f_raw)
            av_h = np.zeros_like(av_h_raw)
            donor_stats_s = []

            for si, S in enumerate(PREFIXES):
                for p_i in range(4):
                    valid_q = av_f_raw[:, si, p_i] & rv_fit[:, si]
                    if valid_q.any():
                        qs = q_self_all[fit_ids[valid_q], si, mp[p_i]]
                        qm = qs.mean(axis=0)
                        q_glob[si, p_i] = qm
                        q_glob_norm[si, p_i] = float(np.linalg.norm(qm))
                        q_self_norm_med[si, p_i] = float(np.median(np.linalg.norm(qs, axis=1)))
                di_f, dm_f, ds_f = match_donors_fold(
                    tr_mac[:, si, :13], tr_mac[:, si, :13], g_fit, g_fit,
                    av_f_raw[:, si], av_f_raw[:, si], h_fit, is_fit_target=True,
                )
                di_h, dm_h, ds_h = match_donors_fold(
                    tr_mac[:, si, :13], ev_mac[:, si, :13], g_fit, g_held,
                    av_f_raw[:, si], av_h_raw[:, si], h_fit, is_fit_target=False,
                )
                av_f[:, si] = av_f_raw[:, si] & dm_f
                av_h[:, si] = av_h_raw[:, si] & dm_h
                for p_i in range(4):
                    mf = dm_f[:, p_i]
                    if mf.any():
                        q_don_f[mf, si, p_i] = q_self_all[fit_ids[di_f[mf, p_i]], si, mp[p_i]]
                    mh = dm_h[:, p_i]
                    if mh.any():
                        q_don_h[mh, si, p_i] = q_self_all[fit_ids[di_h[mh, p_i]], si, mp[p_i]]
                donor_stats_s.append({"S": S, "fit": ds_f, "held": ds_h})

            # Common 25d block (identical across all main arms)
            comm_f = np.concatenate([tr_mac, s_oh_f, av_f.astype(np.float64)], axis=2).reshape(-1, 25)
            comm_h = np.concatenate([ev_mac, s_oh_h, av_h.astype(np.float64)], axis=2).reshape(-1, 25)
            dyn_mask_f = np.repeat(av_f.reshape(-1, 4), 128, axis=1)
            dyn_mask_h = np.repeat(av_h.reshape(-1, 4), 128, axis=1)
            q_mask_f = np.repeat(av_f.reshape(-1, 4), 16, axis=1)
            q_mask_h = np.repeat(av_h.reshape(-1, 4), 16, axis=1)

            def _proj_split(dH_src: np.ndarray, q_f: np.ndarray, q_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                pf = _proj_dH(dH_src[fit_ids][:, :, mp], q_f).reshape(-1, 512)
                ph = _proj_dH(dH_src[held_ids][:, :, mp], q_h).reshape(-1, 512)
                return pf, ph

            qs_f = q_self_all[fit_ids][:, :, mp]
            qs_h = q_self_all[held_ids][:, :, mp]
            qg_f = np.broadcast_to(q_glob[None, :, :, :], (n_fit, 4, 4, 16))
            qg_h = np.broadcast_to(q_glob[None, :, :, :], (n_held, 4, 4, 16))

            # Construct all 512d dynamic features
            feat_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            feat_map["M0"] = (np.zeros((n_fit * 4, 512), dtype=np.float64), np.zeros((n_held * 4, 512), dtype=np.float64))
            feat_map["P0"] = (F_nat_all[fit_ids][:, :, mp].reshape(-1, 512), F_nat_all[held_ids][:, :, mp].reshape(-1, 512))
            feat_map["P0-pool"] = (F_pool_all[fit_ids][:, :, mp].reshape(-1, 512), F_pool_all[held_ids][:, :, mp].reshape(-1, 512))
            feat_map["P1"] = _proj_split(dH_full_all, qs_f, qs_h)
            feat_map["P2"] = _proj_split(dH_full_all, qg_f, qg_h)
            feat_map["P3"] = _proj_split(dH_full_all, q_don_f, q_don_h)
            f_rec_f, f_rec_h = _proj_split(dH_rec_all, qs_f, qs_h)
            f_mid_f, f_mid_h = _proj_split(dH_mid_all, qs_f, qs_h)
            f_old_f, f_old_h = _proj_split(dH_old7_all, qs_f, qs_h)
            feat_map["P4"] = (f_rec_f, f_rec_h)
            feat_map["P5-noOld"] = (f_rec_f + f_mid_f, f_rec_h + f_mid_h)
            feat_map["N-noOld"] = (F_N_no7_all[fit_ids][:, :, mp].reshape(-1, 512), F_N_no7_all[held_ids][:, :, mp].reshape(-1, 512))
            # Check exact P5 == P1 identity (do NOT fit duplicate P5)
            p5_f = f_rec_f + f_mid_f + f_old_f
            p5_h = f_rec_h + f_mid_h + f_old_h
            p5_diff = max(
                float(np.max(np.abs((p5_f - feat_map["P1"][0])[dyn_mask_f]))) if dyn_mask_f.any() else 0.0,
                float(np.max(np.abs((p5_h - feat_map["P1"][1])[dyn_mask_h]))) if dyn_mask_h.any() else 0.0,
            )
            assert p5_diff < 1e-4, f"P5 != P1 mismatch: {p5_diff}"
            max_p5_p1_diff = max(max_p5_p1_diff, p5_diff)

            # Sensitivity K=16, 32
            f16_f, f16_h = _proj_split(dH_full_all - dH_old16_all, qs_f, qs_h)
            f32_f, f32_h = _proj_split(dH_full_all - dH_old32_all, qs_f, qs_h)
            feat_map["K16-noOld"] = (f16_f, f16_h)
            feat_map["K32-noOld"] = (f32_f, f32_h)

            results_mse: Dict[str, np.ndarray] = {}
            results_bsq: Dict[str, np.ndarray] = {}
            scaler_meta: Dict[str, Any] = {}
            bn_ref: Optional[np.ndarray] = None
            solver_res: Dict[str, float] = {}
            p1_state: Optional[Dict[str, Any]] = None
            p1_wb: Optional[Tuple[np.ndarray, np.ndarray]] = None
            p0_preds_h: Optional[np.ndarray] = None
            u0_preds_h: Optional[np.ndarray] = None

            # Fit main & K-sensitivity arms (lambda=0.01)
            for arm_nm in ("M0", "P0", "P0-pool", "P1", "P2", "P3", "P4", "P5-noOld", "N-noOld", "K16-noOld", "K32-noOld"):
                df, dh = feat_map[arm_nm]
                zf, zh, sc_st = fit_apply_block_scaler(
                    [comm_f, df], [comm_h, dh], [None, dyn_mask_f], [None, dyn_mask_h], [COMMON_BIN_COLS, ()], vf_flat
                )
                if arm_nm in ("M0", "P0", "P0-pool", "P1", "P2", "P3", "P4", "P5-noOld", "N-noOld"):
                    scaler_meta[arm_nm] = sc_st["meta"]
                mh, bq, bn, aux = _fit_eval_one_arm(arm_nm, zf[vf_flat], zh, G_fit_f, rhs_fit_f, rw_fit_f, held_ids, lam=0.01)
                results_mse[arm_nm] = mh
                results_bsq[arm_nm] = bq
                solver_res[arm_nm] = aux["solver"]["rel_res"]
                max_rel_res = max(max_rel_res, aux["solver"]["rel_res"])
                if arm_nm == "P1":
                    bn_ref = bn
                    p1_state = sc_st
                    p1_wb = (aux["W"], aux["b"])
                elif arm_nm == "P0":
                    p0_preds_h = aux["preds_h"]
                elif arm_nm == "P5-noOld":
                    pass

            # P5 is strictly identical to P1 (identity copy, zero duplicate training)
            results_mse["P5"] = results_mse["P1"].copy()
            results_bsq["P5"] = results_bsq["P1"].copy()

            # Frozen-head intervention: P5-noOld fed through P1's scaler & fitted head (NO refit!)
            assert p1_state is not None and p1_wb is not None
            z_int_h = apply_block_scaler([comm_h, feat_map["P5-noOld"][1]], [None, dyn_mask_h], p1_state)
            preds_int = ((z_int_h @ p1_wb[0] + p1_wb[1][None, :]).reshape(n_held, 4, 36)) @ M_B3
            mh_i = np.full((n_held, 4), np.nan, dtype=np.float64)
            bq_i = np.zeros((n_held, 4, 4), dtype=np.float64)
            for ri, ci in enumerate(held_ids):
                for si, S in enumerate(PREFIXES):
                    st = compute_traj_band_stats_np(y_all[ci], v_all[ci], int(eol_all[ci]), S, preds_int[ri, si])
                    if st is not None:
                        mh_i[ri, si] = st["mse"]
                        bq_i[ri, si] = st["band_sq"]
            results_mse["frozen_head_P5noOld_on_P1"] = mh_i
            results_bsq["frozen_head_P5noOld_on_P1"] = bq_i

            # Extra pair Q0 / Q1 (explicitly append 64d q_self block to both P0 and P1)
            q64_f = qs_f.reshape(-1, 64)
            q64_h = qs_h.reshape(-1, 64)
            for qnm, base_nm in (("Q0", "P0"), ("Q1", "P1")):
                df, dh = feat_map[base_nm]
                zf, zh, sc_st = fit_apply_block_scaler(
                    [comm_f, df, q64_f], [comm_h, dh, q64_h],
                    [None, dyn_mask_f, q_mask_f], [None, dyn_mask_h, q_mask_h],
                    [COMMON_BIN_COLS, (), ()], vf_flat,
                )
                scaler_meta[qnm] = sc_st["meta"]
                mh, bq, _, aux = _fit_eval_one_arm(qnm, zf[vf_flat], zh, G_fit_f, rhs_fit_f, rw_fit_f, held_ids, lam=0.01)
                results_mse[qnm] = mh
                results_bsq[qnm] = bq
                solver_res[qnm] = aux["solver"]["rel_res"]
                max_rel_res = max(max_rel_res, aux["solver"]["rel_res"])

            # Extra pair U0 / U1 (1024d dynamic block normalized as single block so U0 == P0)
            f_nat_f, f_nat_h = feat_map["P0"]
            f_p1_f, f_p1_h = feat_map["P1"]
            f_rem_f, f_rem_h = f_nat_f - f_p1_f, f_nat_h - f_p1_h
            u_mask_f = np.concatenate([dyn_mask_f, dyn_mask_f], axis=1)
            u_mask_h = np.concatenate([dyn_mask_h, dyn_mask_h], axis=1)
            for unm, uf, uh in (
                ("U0", np.concatenate([f_nat_f, f_nat_f], axis=1) / math.sqrt(2.0), np.concatenate([f_nat_h, f_nat_h], axis=1) / math.sqrt(2.0)),
                ("U1", np.concatenate([f_p1_f, f_rem_f], axis=1), np.concatenate([f_p1_h, f_rem_h], axis=1)),
            ):
                zf, zh, sc_st = fit_apply_block_scaler(
                    [comm_f, uf], [comm_h, uh], [None, u_mask_f], [None, u_mask_h], [COMMON_BIN_COLS, ()], vf_flat
                )
                scaler_meta[unm] = sc_st["meta"]
                mh, bq, _, aux = _fit_eval_one_arm(unm, zf[vf_flat], zh, G_fit_f, rhs_fit_f, rw_fit_f, held_ids, lam=0.01)
                results_mse[unm] = mh
                results_bsq[unm] = bq
                solver_res[unm] = aux["solver"]["rel_res"]
                max_rel_res = max(max_rel_res, aux["solver"]["rel_res"])
                if unm == "U0":
                    u0_preds_h = aux["preds_h"]

            assert p0_preds_h is not None and u0_preds_h is not None
            u0_p0_diff = float(np.max(np.abs(u0_preds_h - p0_preds_h)))
            assert u0_p0_diff < 1e-5, f"U0 != P0 mismatch: {u0_p0_diff}"
            max_u0_p0_diff = max(max_u0_p0_diff, u0_p0_diff)

            # Lambda sensitivities (0.001, 0.1) on P0, P1, P2, P3, P5-noOld
            for lam_v, ltag in ((0.001, "lam0001"), (0.1, "lam01")):
                for base_nm in ("P0", "P1", "P2", "P3", "P5-noOld"):
                    df, dh = feat_map[base_nm]
                    zf, zh, _ = fit_apply_block_scaler(
                        [comm_f, df], [comm_h, dh], [None, dyn_mask_f], [None, dyn_mask_h], [COMMON_BIN_COLS, ()], vf_flat
                    )
                    anm = f"{ltag}_{base_nm}"
                    mh, bq, _, aux = _fit_eval_one_arm(anm, zf[vf_flat], zh, G_fit_f, rhs_fit_f, rw_fit_f, held_ids, lam=lam_v)
                    results_mse[anm] = mh
                    results_bsq[anm] = bq
                    solver_res[anm] = aux["solver"]["rel_res"]
                    max_rel_res = max(max_rel_res, aux["solver"]["rel_res"])

            # R2_chg sensitivity (replace R2 with last step==0 only; evaluate P0, P1, P5-noOld)
            rp = list(R2C_PHASE_INDICES)
            av_rc_f = avail_all[fit_ids][:, :, rp]
            av_rc_h = avail_all[held_ids][:, :, rp]
            comm_rc_f = np.concatenate([tr_mac, s_oh_f, av_rc_f.astype(np.float64)], axis=2).reshape(-1, 25)
            comm_rc_h = np.concatenate([ev_mac, s_oh_h, av_rc_h.astype(np.float64)], axis=2).reshape(-1, 25)
            dm_rc_f = np.repeat(av_rc_f.reshape(-1, 4), 128, axis=1)
            dm_rc_h = np.repeat(av_rc_h.reshape(-1, 4), 128, axis=1)
            q_rc_f = q_self_all[fit_ids][:, :, rp]
            q_rc_h = q_self_all[held_ids][:, :, rp]
            rc_feats = {
                "R2c_P0": (F_nat_all[fit_ids][:, :, rp].reshape(-1, 512), F_nat_all[held_ids][:, :, rp].reshape(-1, 512)),
                "R2c_P1": (
                    _proj_dH(dH_full_all[fit_ids][:, :, rp], q_rc_f).reshape(-1, 512),
                    _proj_dH(dH_full_all[held_ids][:, :, rp], q_rc_h).reshape(-1, 512),
                ),
                "R2c_P5-noOld": (
                    _proj_dH((dH_rec_all + dH_mid_all)[fit_ids][:, :, rp], q_rc_f).reshape(-1, 512),
                    _proj_dH((dH_rec_all + dH_mid_all)[held_ids][:, :, rp], q_rc_h).reshape(-1, 512),
                ),
            }
            for anm, (df, dh) in rc_feats.items():
                zf, zh, _ = fit_apply_block_scaler(
                    [comm_rc_f, df], [comm_rc_h, dh], [None, dm_rc_f], [None, dm_rc_h], [COMMON_BIN_COLS, ()], vf_flat
                )
                mh, bq, _, aux = _fit_eval_one_arm(anm, zf[vf_flat], zh, G_fit_f, rhs_fit_f, rw_fit_f, held_ids, lam=0.01)
                results_mse[anm] = mh
                results_bsq[anm] = bq
                solver_res[anm] = aux["solver"]["rel_res"]
                max_rel_res = max(max_rel_res, aux["solver"]["rel_res"])

            # Save atomic unit fit artifact
            arm_names = sorted(results_mse.keys())
            mse_stack = np.stack([results_mse[a] for a in arm_names], axis=0)   # [A, n_held, 4]
            bsq_stack = np.stack([results_bsq[a] for a in arm_names], axis=0)   # [A, n_held, 4, 4]
            assert bn_ref is not None
            tmp = out_fit.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                arm_names=np.array(arm_names),
                held_ids=held_ids,
                mse_stack=mse_stack,
                bsq_stack=bsq_stack,
                bn_ref=bn_ref,
                avail_held_common=av_h,
                avail_held_raw=av_h_raw,
                rel_old7_held=rel_old7_all[held_ids][:, :, mp],
                q_cos_held=q_cos_all[held_ids][:, :, mp],
            )
            tmp.replace(out_fit)
            fm = {
                "fold": k, "seed": sd, "fit_key": fit_key,
                "n_arms": len(arm_names),
                "max_rel_res": max(solver_res.values()),
                "u0_p0_pred_max_diff": u0_p0_diff,
                "p5_p1_feat_max_diff": p5_diff,
                "q_glob_norm": q_glob_norm.tolist(),
                "q_self_norm_med": q_self_norm_med.tolist(),
                "scaler_meta": scaler_meta,
                "donor_stats": donor_stats_s,
                "elapsed_sec": round(time.time() - tu, 2),
                "npz_sha256": sha256_file(out_fit),
            }
            tmp_m = out_fmeta.with_suffix(".tmp.json")
            tmp_m.write_text(json.dumps(fm, indent=2), encoding="utf-8")
            tmp_m.replace(out_fmeta)
            unit_logs.append(fm)
            done_units += 1
            print(f"[FIT] ({done_units:2d}/25) f{k}_s{sd} done in {fm['elapsed_sec']}s | max_res={fm['max_rel_res']:.2e} | U0-P0={u0_p0_diff:.2e} | P5-P1={p5_diff:.2e}", flush=True)

    fsum = {
        "units_done": done_units, "units_reused": reused_units,
        "max_rel_res": max_rel_res, "max_u0_p0_diff": max_u0_p0_diff,
        "max_p5_p1_diff": max_p5_p1_diff,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (cr_out / "fit_summary.json").write_text(json.dumps(fsum, indent=2), encoding="utf-8")
    print(f"[FIT] Complete: {fsum}", flush=True)


def cmd_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    v5_out = Path(args.v5_out)
    cr_out = Path(args.cr_out)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as f:
        assign = {int(r["index"]): (r["domain"], int(r["group"]), int(r["fold"])) for r in csv.DictReader(f)}
    domains = np.array([assign[i][0] for i in range(578)])
    groups = np.array([assign[i][1] for i in range(578)], dtype=np.int64)
    folds = np.array([assign[i][2] for i in range(578)], dtype=np.int64)

    # Check all 25 fit outputs exist
    missing = [f"f{k}_s{sd}" for k in range(5) for sd in SEEDS if not (cr_out / f"fit_f{k}_s{sd}.npz").is_file()]
    if missing:
        dec = compute_decision({}, [f"Missing fit units: {missing}"])
        (report_dir / "decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
        raise SystemExit(f"INCOMPLETE: missing {len(missing)} units")

    arms_mse: Dict[str, np.ndarray] = {}
    arms_bsq: Dict[str, np.ndarray] = {}
    arms_bn = np.zeros((578, 4, 4), dtype=np.int32)
    avail_common = np.zeros((578, 5, 4, 4), dtype=bool)
    avail_raw = np.zeros((578, 5, 4, 4), dtype=bool)
    rel_old7 = np.full((578, 5, 4, 4), np.nan, dtype=np.float64)
    q_cos = np.full((578, 5, 4, 4), np.nan, dtype=np.float64)
    donor_rows: List[Dict[str, Any]] = []
    seen_cov = np.zeros((578, 5), dtype=np.int32)

    for k in range(5):
        for zi, sd in enumerate(SEEDS):
            z = np.load(cr_out / f"fit_f{k}_s{sd}.npz", allow_pickle=False)
            fm = json.loads((cr_out / f"fit_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            h_ids = z["held_ids"]
            assert np.array_equal(h_ids, np.flatnonzero(folds == k))
            seen_cov[h_ids, zi] += 1
            anms = [str(a) for a in z["arm_names"]]
            for ai, a in enumerate(anms):
                if a not in arms_mse:
                    arms_mse[a] = np.full((578, 5, 4), np.nan, dtype=np.float64)
                    arms_bsq[a] = np.zeros((578, 5, 4, 4), dtype=np.float64)
                arms_mse[a][h_ids, zi] = z["mse_stack"][ai]
                arms_bsq[a][h_ids, zi] = z["bsq_stack"][ai]
            if zi == 0:
                arms_bn[h_ids] = z["bn_ref"]
            avail_common[h_ids, zi] = z["avail_held_common"]
            avail_raw[h_ids, zi] = z["avail_held_raw"]
            rel_old7[h_ids, zi] = z["rel_old7_held"]
            q_cos[h_ids, zi] = z["q_cos_held"]
            for ds in fm["donor_stats"]:
                hd = ds["held"]
                donor_rows.append({
                    "fold": k, "seed": sd, "S": ds["S"],
                    "held_same_chem_pct": hd["same_chem_pct"],
                    "held_whole_same": hd["whole_row_same_chem"],
                    "held_whole_cross": hd["whole_row_cross_chem"],
                    "held_per_phase_rows": hd["per_phase_fallback_rows"],
                    "held_missing_phase_pairs": hd["missing_phase_pairs"],
                    "held_dist_median": hd["dist_median"],
                    "held_dist_p90": hd["dist_p90"],
                    "held_max_donor_reuse": hd["max_donor_reuse"],
                })

    assert bool((seen_cov == 1).all()), "Held cell coverage mismatch!"
    row_valid = arms_bn.sum(axis=-1) > 0
    assert int(row_valid.sum()) == 2309 and [int(row_valid[:, i].sum()) for i in range(4)] == [578, 578, 575, 578]

    # Save anonymous compressed per-(cell, seed, S) metrics CSV (NO original IDs!)
    anon_p = report_dir / "anon_cell_prefix_metrics.csv.gz"
    save_arms = sorted(arms_mse.keys())
    with gzip.open(anon_p, "wt", encoding="utf-8", newline="") as gf:
        w = csv.writer(gf)
        w.writerow(["anon_cell", "seed", "S", "arm", "mse_x1e6", "b0_sq", "b1_sq", "b2_sq", "b3_sq", "b0_n", "b1_n", "b2_n", "b3_n"])
        for ci in range(578):
            for zi, sd in enumerate(SEEDS):
                for si, S in enumerate(PREFIXES):
                    if not row_valid[ci, si]:
                        continue
                    bn = arms_bn[ci, si]
                    for a in save_arms:
                        bs = arms_bsq[a][ci, zi, si]
                        w.writerow([
                            ci, sd, S, a,
                            f"{arms_mse[a][ci, zi, si]:.7f}",
                            f"{bs[0]:.7f}", f"{bs[1]:.7f}", f"{bs[2]:.7f}", f"{bs[3]:.7f}",
                            int(bn[0]), int(bn[1]), int(bn[2]), int(bn[3]),
                        ])

    extra_names = ("Q0", "Q1", "U0", "U1", "frozen_head_P5noOld_on_P1", "K16-noOld", "K32-noOld")
    tables = compute_all_tables(arms_mse, arms_bsq, arms_bn, row_valid, domains, groups, extra_arm_names=extra_names)

    # Coverage CSV (ALL + all 10 domains, per S, per phase availability, Older energy, q cosine)
    cov_rows: List[Dict[str, Any]] = []
    cov_scopes = [("ALL", np.ones(578, dtype=bool))] + [(d, domains == d) for d in sorted(set(domains.tolist()))]
    for sc_nm, sm in cov_scopes:
        for si, S in enumerate(PREFIXES):
            vm = row_valid[:, si] & sm
            if not vm.any():
                continue
            for p_i, pnm in enumerate(("R1", "R2", "R3", "R4")):
                e_vals = rel_old7[vm, :, si, p_i]
                c_vals = q_cos[vm, :, si, p_i]
                cov_rows.append({
                    "scope": sc_nm, "S": S, "phase": pnm,
                    "valid_cells": int(vm.sum()),
                    "raw_avail_pct": round(100.0 * float(avail_raw[vm, :, si, p_i].mean()), 2),
                    "common_avail_pct": round(100.0 * float(avail_common[vm, :, si, p_i].mean()), 2),
                    "older7_rel_energy_med": round(float(np.nanmedian(e_vals)), 4) if np.isfinite(e_vals).any() else float("nan"),
                    "q_cos_re_med": round(float(np.nanmedian(c_vals)), 4) if np.isfinite(c_vals).any() else float("nan"),
                })
    write_csv(report_dir / "coverage.csv", cov_rows)
    write_csv(report_dir / "donor_stats.csv", donor_rows)
    write_csv(report_dir / "overall.csv", tables["overall"])
    write_csv(report_dir / "domains.csv", tables["domains"])
    write_csv(report_dir / "seeds.csv", tables["seeds"])
    write_csv(report_dir / "paired.csv", tables["paired"])
    write_csv(report_dir / "bands.csv", tables["bands"])

    # Combine prefix, fixed cohort, R2_chg, lambda, K, domain-drop sensitivities into sensitivity.csv
    sens_rows: List[Dict[str, Any]] = []
    for r in tables["prefix"]:
        sens_rows.append({"kind": "per_prefix", "label": f"S={r['S']}", "comparison": r["comparison"],
                          "cells": r["cells"], "groups": r["groups"],
                          "gain": r["gain"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "seeds_positive": r["seeds_positive"]})
    for r in tables["fixed_cohort_rows"]:
        sens_rows.append({"kind": "fixed_cohort_4band", "label": r["band"], "comparison": r["comparison"],
                          "cells": r["cells"], "groups": r["groups"],
                          "gain": r["gain"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "seeds_positive": r["seeds_positive"]})
    for r in tables["paired"]:
        if r["scope"] in ("no_SNL_cell", "no_Stanford2_cell") and r["comparison"] in ("G1", "G2", "G3", "G4"):
            sens_rows.append({"kind": "domain_drop", "label": r["scope"], "comparison": r["comparison"],
                              "cells": r["cells"], "groups": r["groups"],
                              "gain": r["gain"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "seeds_positive": r["seeds_positive"]})
        elif r["scope"] == "Train_578" and r["comparison"] in (
            "K16_noOld-P1", "K32_noOld-P1", "R2c_P0-R2c_P1", "R2c_P5noOld-R2c_P1",
            "lam0001_G1", "lam0001_G2", "lam0001_G3", "lam0001_G4",
            "lam01_G1", "lam01_G2", "lam01_G3", "lam01_G4",
            "frozen_P5noOld-P1",
        ):
            sens_rows.append({"kind": "ablation_sensitivity", "label": "Train_578", "comparison": r["comparison"],
                              "cells": r["cells"], "groups": r["groups"],
                              "gain": r["gain"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"], "seeds_positive": r["seeds_positive"]})
    write_csv(report_dir / "sensitivity.csv", sens_rows)

    # Render crisp SVG figures
    render_svgs(report_dir, tables["paired"], tables["bands"])

    # Decision JSON
    dec = compute_decision(tables["paired_main_t578"], [])
    dec["fixed_cohort_info"] = tables["fixed_cohort_info"]
    dec["v5c_c1_available"] = False
    dec["val_accessed"] = False
    dec["test_accessed"] = False
    dec["backbone_retrained"] = False
    dec["elapsed_analyze_sec"] = round(time.time() - t0, 2)
    (report_dir / "decision.json").write_text(json.dumps(dec, indent=2, ensure_ascii=False), encoding="utf-8")

    # Manifest with SHA256s of all small report artifacts
    files_sha = {}
    for p in sorted(report_dir.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            files_sha[p.name] = sha256_file(p)
    man = {
        "experiment": "ElectroSSM-CR Stage 1",
        "git_head": "8f8ec17c4d48db1ba2a707a5ce45c3a96059e475",
        "v5b_base": "3abf27c498d915f23182c2d151b2a33c0530772c",
        "code_sha256": _code_hash(),
        "val_accessed": False,
        "test_accessed": False,
        "backbone_retrained": False,
        "files": files_sha,
    }
    (report_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[ANALYZE] Complete | verdict={dec['verdict']} | fixed_cohort={tables['fixed_cohort_info']}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    syn = run_all_synthetic_tests()
    rep = Path(args.report_dir)
    assign_p = Path(args.archive) / "assignment.csv"
    ver = verify_from_anonymous_csv(rep, assign_p)
    print(json.dumps({"synthetic": syn, "offline_recompute": ver}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["selftest", "preflight", "extract", "fit", "analyze", "verify", "all"])
    ap.add_argument("--v5-out", default=os.environ.get("V5_OUT", "/data1/chen_home/phase6_v5b_3abf27c"))
    ap.add_argument("--v5-data", default=os.environ.get("V5_DATA", "/data1/chen_home/phase6_ce_mamba"))
    ap.add_argument("--cr-out", default=os.environ.get("CR_OUT", "/data1/chen_home/phase_cr_probe_8f8ec17"))
    ap.add_argument("--archive", default=str(REPO_ROOT / "reports" / "phase_v5b"))
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "reports" / "phase_cr_probe"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cycle-batch", type=int, default=256)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="7,42,123,2024,3407")
    args = ap.parse_args()

    if args.cmd == "selftest":
        print(json.dumps(run_all_synthetic_tests(), indent=2))
    elif args.cmd == "preflight":
        cmd_preflight(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "fit":
        cmd_fit(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "all":
        cmd_preflight(args)
        cmd_extract(args)
        cmd_fit(args)
        cmd_analyze(args)
        cmd_verify(args)


if __name__ == "__main__":
    main()
