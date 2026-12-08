"""Phase 6B-1: CE Calibration & Evolution Decoupling Decisive Verification (CE0 vs CE3 ONLY).

Strict Protocol:
  - Locked at commit 76734d8 (Phase 6A-Final): zero architecture, optimizer, or hyperparam tuning.
  - Gate 0: single-GPU verification (hostname, UUID, --require-gpu, --expected-gpu), certified Scheme B
    bundle provenance re-hashing, OOF isolation, future-perturbation invariance, zero-init/step-0 grad,
    and 1-fold GPU smoke test.
  - Formal Run: CE0 & CE3 ONLY, S in {10,25,50,100}, seeds {42,2024}, 10-fold LODO + VAL_183, sharing
    exactly one compute_oof_calibration_predictions per (fold, seed) into fresh phase6b1_runs/ dir.
  - Evaluation & 4 Mandatory Gates under reports/ce_mamba_phase6b1/.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import math
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MANIFEST_PATH, MAX_TARGET_LEN
from scripts.phase4_1.part1_feature_attribution import (
    average_seed_evals_exact,
    evaluate_delta_at_S_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_2.initial_vs_latest import EXCL_STANFORD2_RWTH, summarize_subset_eval
from scripts.phase5_0_stage2.temporal_models import EXCL_HUST_ISU_ILCC
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from scripts.phase6.ce_mamba_models import (
    CAL_LR,
    CAL_STEPS,
    CAL_WD,
    EVO_BATCH,
    EVO_EPOCHS,
    EVO_LR,
    EVO_WD,
    CalibrationStream,
    EvolutionStream,
    compute_oof_calibration_predictions,
    train_and_eval_evolution_arm,
)
from scripts.phase6.common import (
    DEFAULT_BUNDLE_PATH,
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_data_version_hash,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    compute_preprocess_version_hash,
    fit_transform_r_base_local,
    fit_transform_seq_v3_100_local,
    load_phase6_bundle,
    prepare_fold_calibration_tensors,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    validate_cached_prediction_npz,
    write_strict_json,
)

DEFAULT_RUNS_DIR = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase6b1_runs"
)
OUT_DIR = REPO_ROOT / "reports" / "ce_mamba_phase6b1"
P6B1_ARMS: Tuple[str, ...] = ("CE0", "CE3")
SEEDS: Tuple[int, ...] = (42, 2024)

# Frozen Historical References (Phase 5-0)
HIST_C2_ER_2SEED_LODO = {"pt_mape": 4.07831, "cell_mape": 3.50516, "pt_chg_mse": 0.0026185, "cell_chg_mse": 0.0018448}
HIST_C2_ER_2SEED_VAL = {"pt_mape": 2.22827, "cell_mape": 2.04093, "pt_chg_mse": 0.0009034, "cell_chg_mse": 0.0008253}
HIST_C2_GPU_2SEED_LODO = {"pt_mape": 3.9890, "cell_mape": 3.4410, "pt_chg_mse": 0.0025220, "cell_chg_mse": 0.0017990}


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _query_gpu_uuid(dev_idx: int) -> Tuple[str, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if parts and int(parts[0]) == int(dev_idx):
                return parts[1], f"{parts[2]} ({parts[3]})"
    except Exception:
        pass
    return "UNKNOWN_UUID", torch.cuda.get_device_name(dev_idx)


# ---------------------------------------------------------------------------
# Gate 0: Hardware Lock, Provenance Re-Hashing & Single-Fold GPU Smoke Test
# ---------------------------------------------------------------------------

def run_gate0(
    bundle_path: Path,
    device_str: str,
    expected_gpu: Optional[str],
    out_dir: Path,
) -> Dict[str, Any]:
    print("[Gate 0] Verifying hardware lock, Scheme B bundle provenance, and single-fold GPU smoke...", flush=True)
    set_strict_fp32_determinism()
    dev = resolve_and_verify_device(device_str, require_gpu=True, expected_gpu_substr=expected_gpu)
    dev_idx = 0 if dev.index is None else int(dev.index)
    hostname = socket.gethostname()
    gpu_uuid, gpu_desc = _query_gpu_uuid(dev_idx)

    # Strict bundle provenance re-check
    bundle = load_phase6_bundle(bundle_path)
    assert bundle.get("test_accessed") is False, "FATAL: test_accessed != False"
    assert "test" not in bundle, "FATAL: test split present in bundle"
    assert bundle.get("vrcss_scheme") == "scheme_b_causal_obs_open", (
        f"Expected scheme_b_causal_obs_open, got {bundle.get('vrcss_scheme')!r}"
    )

    tr_sha_live = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_sha_live = compute_ordered_id_sha256(bundle["val"]["file_name"])
    dv_live = compute_data_version_hash(MANIFEST_PATH)
    pv_live = compute_preprocess_version_hash(REPO_ROOT)

    assert tr_sha_live == bundle.get("train_ordered_id_sha256"), "train_ordered_id_sha256 mismatch!"
    assert va_sha_live == bundle.get("val_ordered_id_sha256"), "val_ordered_id_sha256 mismatch!"
    assert dv_live == bundle.get("data_version_hash"), "data_version_hash mismatch!"
    assert pv_live == bundle.get("preprocess_version_hash"), "preprocess_version_hash mismatch!"

    pre = build_raw_r3_and_seq(bundle)
    tr_sp = bundle["train"]
    M_B3 = pre["M_B3"]
    M_B3_dev = torch.from_numpy(M_B3.astype(np.float32)).to(dev)

    # Fold 0 (CALCE)
    f0 = pre["lodo_folds"][0]
    tr_idx, va_idx = f0["tr_idx"], f0["va_idx"]

    # 1. Inner OOF preprocessing isolation check (corrupt held-out inner group by +1000)
    raw_corrupt = {
        S: {k: v.copy() for k, v in pre["raw_tr"][S].items()} for S in PREFIX_GRID
    }
    in_tr = tr_idx[:-4]
    in_va = tr_idx[-4:]
    for S in PREFIX_GRID:
        for bk in ("common_anchor", "static", "soh_dyn", "init_3cyc", "latest_3cyc"):
            raw_corrupt[S][bk][in_va] += 1000.0
    V_seq_corrupt = pre["V_seq_tr"].copy()
    V_seq_corrupt[in_va] += 1000.0

    xr_a, _ = fit_transform_r_base_local(pre["raw_tr"], pre["raw_tr"], tr_idx=in_tr, ev_idx=in_va)
    xr_b, _ = fit_transform_r_base_local(raw_corrupt, raw_corrupt, tr_idx=in_tr, ev_idx=in_va)
    xs_a, _, _, _ = fit_transform_seq_v3_100_local(pre["V_seq_tr"], pre["V_val_tr"], pre["V_seq_tr"], pre["V_val_tr"], tr_idx=in_tr, ev_idx=in_va)
    xs_b, _, _, _ = fit_transform_seq_v3_100_local(V_seq_corrupt, pre["V_val_tr"], V_seq_corrupt, pre["V_val_tr"], tr_idx=in_tr, ev_idx=in_va)
    oof_iso_diff = max(float(np.max(np.abs(xr_a - xr_b))), float(np.max(np.abs(xs_a - xs_b))))
    assert oof_iso_diff == 0.0, f"Inner OOF leakage detected: {oof_iso_diff}"

    # 2. GPU Smoke Checks on Fold 0
    fold_d = prepare_fold_calibration_tensors(
        bundle, pre,
        tr_sp=tr_sp, ev_sp=tr_sp,
        raw_tr_sp=pre["raw_tr"], raw_ev_sp=pre["raw_tr"],
        V_seq_tr_raw=pre["V_seq_tr"], V_val_tr_raw=pre["V_val_tr"],
        V_seq_ev_raw=pre["V_seq_tr"], V_val_ev_raw=pre["V_val_tr"],
        tr_idx=tr_idx, ev_idx=va_idx,
    )

    # 2a. Future perturbation invariance on GPU CE3
    evo_chk = EvolutionStream("CE3").to(dev)
    evo_chk.eval()
    R_s = fold_d["R_ev"].to(dev)
    Rm_s = fold_d["Rm_ev"].to(dev)
    cf_s = fold_d["cyc_feat_base_ev"].to(dev)
    cv_s = fold_d["cyc_valid_ev"].to(dev)
    max_fut_leak = 0.0
    for si, S in enumerate(PREFIX_GRID[:-1]):
        R_p, cf_p, cv_p = R_s.clone(), cf_s.clone(), cv_s.clone()
        R_p[:, S:] = 999.0
        cf_p[:, S:] = -999.0
        cv_p[:, S:] = False
        with torch.no_grad():
            t1 = evo_chk.encode_cycle_tokens(R_s, Rm_s, cf_s, cv_s)
            t2 = evo_chk.encode_cycle_tokens(R_p, Rm_s, cf_p, cv_p)
            _, r1, _ = evo_chk.forward_from_cycle_tokens(t1[:, :S, :], cv_s[:, :S], si, S, M_B3_dev)
            _, r2, _ = evo_chk.forward_from_cycle_tokens(t2[:, :S, :], cv_p[:, :S], si, S, M_B3_dev)
        max_fut_leak = max(max_fut_leak, float((r1 - r2).abs().max().item()))
    assert max_fut_leak == 0.0, f"Future perturbation leak on GPU CE3: {max_fut_leak}"

    # 2b. Zero-init forward & step-0 non-zero gradient on GPU CE3
    evo_chk.train()
    R_b = fold_d["R_tr"][:8].to(dev)
    Rm_b = fold_d["Rm_tr"][:8].to(dev)
    cf_b = fold_d["cyc_feat_base_tr"][:8].to(dev)
    cv_b = fold_d["cyc_valid_tr"][:8].to(dev)
    tok_b = evo_chk.encode_cycle_tokens(R_b, Rm_b, cf_b, cv_b)
    _, r_init, _ = evo_chk.forward_from_cycle_tokens(tok_b[:, :10, :], cv_b[:, :10], 0, 10, M_B3_dev)
    soh_cal_dummy = torch.full((8, MAX_TARGET_LEN), 0.90, device=dev)
    soh_hat_init = soh_cal_dummy + evo_chk.get_beta(0) * r_init
    init_diff = float((soh_hat_init - soh_cal_dummy).abs().max().item())
    assert init_diff < 1e-6, f"Zero-init violated: {init_diff}"
    loss_s0 = (soh_hat_init - fold_d["soh_target_tr"][:8, :MAX_TARGET_LEN].to(dev)).square().mean()
    loss_s0.backward()
    step0_grad = float(evo_chk.resid_head[-1].weight.grad.abs().max().item())
    assert step0_grad > 0.0, "Zero step-0 gradient on CE3!"

    # 2c. 1-fold GPU smoke training (CAL steps=40 + CE3 epochs=2)
    t_sm0 = time.perf_counter()
    _, soh_oof, q_oof, soh_ev, q_ev, _ = compute_oof_calibration_predictions(
        fold_d, M_B3_dev, dev, seed=42, steps=40,
    )
    out_sm = train_and_eval_evolution_arm(
        "CE3", fold_d, soh_oof, q_oof, soh_ev, q_ev, M_B3_dev, dev,
        seed=42, epochs=2, batch_size=EVO_BATCH, weight_decay=EVO_WD,
    )
    smoke_s = time.perf_counter() - t_sm0
    assert all(np.all(np.isfinite(out_sm["delta_ev"][S])) for S in PREFIX_GRID)
    assert bool(torch.isfinite(soh_ev).all())

    receipt = {
        "gate0_passed": True,
        "test_accessed": False,
        "hostname": hostname,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev_idx),
        "gpu_desc": gpu_desc,
        "gpu_uuid": gpu_uuid,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "bundle_path": str(bundle_path),
        "vrcss_scheme": bundle["vrcss_scheme"],
        "train_ordered_id_sha256": tr_sha_live,
        "val_ordered_id_sha256": va_sha_live,
        "data_version_hash": dv_live,
        "preprocess_version_hash": pv_live,
        "oof_isolation_max_diff": oof_iso_diff,
        "future_perturbation_max_diff": max_fut_leak,
        "zero_init_max_diff_vs_ce0": init_diff,
        "step0_grad_abs_max": step0_grad,
        "fold0_smoke_time_s": round(smoke_s, 2),
        "ce0_params": int(sum(p.numel() for p in CalibrationStream().core.parameters())),
        "ce3_params": int(sum(p.numel() for p in evo_chk.parameters())),
        "config": {
            "cal_lr": CAL_LR,
            "cal_wd": CAL_WD,
            "cal_steps": CAL_STEPS,
            "evo_lr": EVO_LR,
            "evo_wd": EVO_WD,
            "evo_epochs": EVO_EPOCHS,
            "evo_batch": EVO_BATCH,
        },
    }
    write_strict_json(out_dir / "phase6b1_gate0_receipt.json", receipt)
    print(
        f"[Gate 0 PASS] host={hostname}, gpu={gpu_uuid}, scheme={bundle['vrcss_scheme']}, "
        f"oof_diff={oof_iso_diff:.1e}, fut_diff={max_fut_leak:.1e}, init_diff={init_diff:.1e}, "
        f"step0_grad={step0_grad:.3e}, smoke={smoke_s:.2f}s",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# Residual Decomposition Delta_MSE = 2*E[e0*r] + E[r^2] & Telemetry
# ---------------------------------------------------------------------------

def _compute_residual_decomp_split(
    scope_prefix: str,
    split_data: Dict[str, Any],
    d_ce0: Dict[int, np.ndarray],
    d_ce3: Dict[int, np.ndarray],
    anchor_S: Dict[int, np.ndarray],
    seed_lbl: Any,
    telems_ce3: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Exact Delta_MSE = 2*E[e0*r] + E[r^2] on identical valid Change MSE masks."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    dss = np.asarray(split_data["dataset"])
    n = len(dss)

    # Pre-collect per (cell, S) arrays on exact Change MSE mask
    per_cell_S: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for S in PREFIX_GRID:
        for i in range(n):
            if not bool(lv_all[i, S - 1]):
                continue
            eol_i = int(eol_all[i])
            vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
            fut_c = vc[vc > S]
            if fut_c.size == 0:
                continue
            h_idx = fut_c - S - 1
            y_chg = y_all[i, fut_c - 1] - y_all[i, S - 1]
            e0 = d_ce0[S][i, h_idx] - y_chg
            r = d_ce3[S][i, h_idx] - d_ce0[S][i, h_idx]
            per_cell_S[(i, S)] = (e0, r)

    def _agg_subset(group_lbl: str, S_lbl: str, h_lbl: str, cell_mask: np.ndarray, S_list: Sequence[int], h_exact: Optional[int] = None) -> Optional[Dict[str, Any]]:
        pt_e0_sq: List[np.ndarray] = []
        pt_e3_sq: List[np.ndarray] = []
        pt_2er: List[np.ndarray] = []
        pt_r_sq: List[np.ndarray] = []
        pt_r_raw: List[np.ndarray] = []

        cell_e0_vals: List[float] = []
        cell_e3_vals: List[float] = []
        cell_2er_vals: List[float] = []
        cell_r2_vals: List[float] = []
        cell_r_abs_list: List[float] = []

        idx_cells = np.flatnonzero(cell_mask)
        for i in idx_cells:
            s_e0, s_e3, s_2er, s_r2 = [], [], [], []
            for S in S_list:
                if h_exact is None:
                    pair = per_cell_S.get((int(i), S))
                    if pair is None:
                        continue
                    e0, r = pair
                else:
                    c = S + h_exact
                    eol_i = int(eol_all[i])
                    if c > eol_i or not bool(lv_all[i, S - 1]) or not bool(lv_all[i, c - 1]):
                        continue
                    y_chg = float(y_all[i, c - 1] - y_all[i, S - 1])
                    e0 = np.array([d_ce0[S][i, h_exact - 1] - y_chg], dtype=np.float64)
                    r = np.array([d_ce3[S][i, h_exact - 1] - d_ce0[S][i, h_exact - 1]], dtype=np.float64)
                e3 = e0 + r
                pt_e0_sq.append(e0 * e0)
                pt_e3_sq.append(e3 * e3)
                pt_2er.append(2.0 * e0 * r)
                pt_r_sq.append(r * r)
                pt_r_raw.append(r)
                s_e0.append(float(np.mean(e0 * e0)))
                s_e3.append(float(np.mean(e3 * e3)))
                s_2er.append(float(np.mean(2.0 * e0 * r)))
                s_r2.append(float(np.mean(r * r)))
            if s_e0:
                cell_e0_vals.append(float(np.mean(s_e0)))
                cell_e3_vals.append(float(np.mean(s_e3)))
                cell_2er_vals.append(float(np.mean(s_2er)))
                cell_r2_vals.append(float(np.mean(s_r2)))

        if not cell_e0_vals:
            return None

        p_e0 = float(np.mean(np.concatenate(pt_e0_sq)))
        p_e3 = float(np.mean(np.concatenate(pt_e3_sq)))
        p_2er = float(np.mean(np.concatenate(pt_2er)))
        p_r2 = float(np.mean(np.concatenate(pt_r_sq)))
        p_dmse = p_e3 - p_e0
        assert abs(p_dmse - (p_2er + p_r2)) < 1e-12, f"Point decomposition closure error: {p_dmse} vs {p_2er + p_r2}"

        c_e0 = float(np.mean(cell_e0_vals))
        c_e3 = float(np.mean(cell_e3_vals))
        c_2er = float(np.mean(cell_2er_vals))
        c_r2 = float(np.mean(cell_r2_vals))
        c_dmse = c_e3 - c_e0
        assert abs(c_dmse - (c_2er + c_r2)) < 1e-12, f"Cell decomposition closure error: {c_dmse} vs {c_2er + c_r2}"

        r_cat = np.concatenate(pt_r_raw)
        return {
            "scope": scope_prefix,
            "group": group_lbl,
            "S": S_lbl,
            "horizon": h_lbl,
            "seed": str(seed_lbl),
            "n_cells": len(cell_e0_vals),
            "n_pts": int(r_cat.size),
            "pt_mse_ce0": p_e0,
            "pt_mse_ce3": p_e3,
            "pt_delta_mse": p_dmse,
            "pt_2E_e0r": p_2er,
            "pt_E_r2": p_r2,
            "cell_mse_ce0": c_e0,
            "cell_mse_ce3": c_e3,
            "cell_delta_mse": c_dmse,
            "cell_2E_e0r": c_2er,
            "cell_E_r2": c_r2,
            "resid_mean": float(np.mean(r_cat)),
            "resid_rms": float(np.sqrt(np.mean(r_cat * r_cat))),
            "resid_abs_p95": float(np.percentile(np.abs(r_cat), 95)),
            "beta_mean": float(telems_ce3.get("beta_mean", float("nan"))) if telems_ce3 else float("nan"),
        }

    rows: List[Dict[str, Any]] = []
    all_m = np.ones(n, dtype=bool)
    for S_lbl, slist in [("ALL_S", PREFIX_GRID)] + [(str(S), [S]) for S in PREFIX_GRID]:
        rec = _agg_subset("ALL", S_lbl, "ALL_FUTURE", all_m, slist, h_exact=None)
        if rec:
            rows.append(rec)
    for ds_name in sorted(set(dss.tolist())):
        rec = _agg_subset(ds_name, "ALL_S", "ALL_FUTURE", dss == ds_name, PREFIX_GRID, h_exact=None)
        if rec:
            rows.append(rec)
    if scope_prefix == "LODO_578":
        for S in PREFIX_GRID:
            for h_v in (100, 500, 1000):
                rec = _agg_subset("ALL", str(S), f"h={h_v}", all_m, [S], h_exact=h_v)
                if rec:
                    rows.append(rec)
    return rows


def _average_decomp_two_seeds(
    rows_42: List[Dict[str, Any]],
    rows_2024: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    map24 = {(r["scope"], r["group"], r["S"], r["horizon"]): r for r in rows_2024}
    out: List[Dict[str, Any]] = []
    num_keys = (
        "pt_mse_ce0", "pt_mse_ce3", "pt_delta_mse", "pt_2E_e0r", "pt_E_r2",
        "cell_mse_ce0", "cell_mse_ce3", "cell_delta_mse", "cell_2E_e0r", "cell_E_r2",
        "resid_mean", "resid_rms", "resid_abs_p95", "beta_mean",
    )
    for r42 in rows_42:
        k = (r42["scope"], r42["group"], r42["S"], r42["horizon"])
        r24 = map24[k]
        rm: Dict[str, Any] = {
            "scope": r42["scope"],
            "group": r42["group"],
            "S": r42["S"],
            "horizon": r42["horizon"],
            "seed": "mean",
            "n_cells": r42["n_cells"],
            "n_pts": r42["n_pts"],
        }
        for nk in num_keys:
            v1, v2 = r42[nk], r24[nk]
            if math.isfinite(v1) and math.isfinite(v2):
                rm[nk] = 0.5 * (v1 + v2)
            elif math.isfinite(v1):
                rm[nk] = v1
            else:
                rm[nk] = v2
        # Verify closure after 2-seed mean
        assert abs(rm["pt_delta_mse"] - (rm["pt_2E_e0r"] + rm["pt_E_r2"])) < 1e-11
        assert abs(rm["cell_delta_mse"] - (rm["cell_2E_e0r"] + rm["cell_E_r2"])) < 1e-11
        out.append(rm)
    return out


# ---------------------------------------------------------------------------
# Full Evaluation, Bootstrap & 4-Gate Adjudication
# ---------------------------------------------------------------------------

def evaluate_phase6b1(
    bundle_path: Path,
    runs_dir: Path,
    out_dir: Path,
    receipt: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_phase6_bundle(bundle_path)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    pre = build_raw_r3_and_seq(bundle)
    tr_sp, va_sp = bundle["train"], bundle["val"]
    ds_tr = np.asarray(tr_sp["dataset"])
    ds_va = np.asarray(va_sp["dataset"])
    clust_tr = tr_sp["aging_condition_id"].numpy()
    clust_va = va_sp["aging_condition_id"].numpy()
    a_tr_S = {S: pre["raw_tr"][S]["a_S"].astype(np.float64) for S in PREFIX_GRID}
    a_va_S = {S: pre["raw_va"][S]["a_S"].astype(np.float64) for S in PREFIX_GRID}
    tr_id_sha = bundle["train_ordered_id_sha256"]
    va_id_sha = bundle["val_ordered_id_sha256"]

    preds: Dict[Tuple[str, str, int], Dict[int, np.ndarray]] = {}
    telem_fold_map: Dict[Tuple[str, str, int], Dict[str, Dict[str, Any]]] = {}
    telem_val_map: Dict[Tuple[str, int], Dict[str, Any]] = {}

    ce_dir = runs_dir / "ce_mamba"
    for sp_lbl, exp_folds, exp_sha in (("lodo", 10, tr_id_sha), ("val", 1, va_id_sha)):
        for arm in P6B1_ARMS:
            for sd in SEEDS:
                npz_p = ce_dir / f"{sp_lbl}_{arm}_seed{sd}.npz"
                ok, reason = validate_cached_prediction_npz(
                    npz_p, expected_n_folds=exp_folds, expected_ordered_id_sha256=exp_sha, require_complete=True
                )
                if not ok:
                    raise RuntimeError(f"Invalid Phase 6B-1 prediction archive {npz_p}: {reason}")
                z = np.load(npz_p)
                preds[(sp_lbl, arm, sd)] = {S: z[f"delta_{S}"].astype(np.float64) for S in PREFIX_GRID}
                tel_p = ce_dir / f"{sp_lbl}_{arm}_seed{sd}_telemetry.json"
                if tel_p.exists():
                    import json
                    tj = json.loads(tel_p.read_text(encoding="utf-8"))
                    if sp_lbl == "lodo":
                        telem_fold_map[(sp_lbl, arm, sd)] = {r["fold"]: r for r in tj.get("folds", [])}
                    else:
                        telem_val_map[(arm, sd)] = tj

    # Seed & 2-seed mean evaluations
    evals: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sp_lbl, sp_data, a_S in (("lodo", tr_sp, a_tr_S), ("val", va_sp, a_va_S)):
        for arm in P6B1_ARMS:
            seed_evals: Dict[Tuple[int, Any], Dict[str, Any]] = {}
            for sd in SEEDS:
                for S in PREFIX_GRID:
                    seed_evals[(sd, S)] = evaluate_delta_at_S_exact(preds[(sp_lbl, arm, sd)][S], sp_data, a_S[S], S)
                seed_evals[(sd, "ALL_S")] = pool_multiprefix_exact({S: seed_evals[(sd, S)] for S in PREFIX_GRID}, sp_data)
            mean_eval: Dict[Any, Dict[str, Any]] = {
                S_k: average_seed_evals_exact(seed_evals[(42, S_k)], seed_evals[(2024, S_k)])
                for S_k in (*PREFIX_GRID, "ALL_S")
            }
            evals[(sp_lbl, arm)] = {"seed_evals": seed_evals, "mean_eval": mean_eval}

    # 1. Summary CSV
    summary_rows: List[Dict[str, Any]] = []
    for sp_lbl, sc_name, sp_data, ds_arr in (
        ("lodo", "LODO_578", tr_sp, ds_tr),
        ("val", "VAL_183", va_sp, ds_va),
    ):
        for arm in P6B1_ARMS:
            for sd_lbl in (42, 2024, "mean"):
                ev_map = evals[(sp_lbl, arm)]["mean_eval"] if sd_lbl == "mean" else {
                    k: evals[(sp_lbl, arm)]["seed_evals"][(sd_lbl, k)] for k in (*PREFIX_GRID, "ALL_S")
                }
                for S_k in (*PREFIX_GRID, "ALL_S"):
                    ev_o = ev_map[S_k]
                    ov = ev_o["overall"]
                    ds_eq = summarize_dataset_equal(ev_o)
                    row = {
                        "scope": sc_name,
                        "subset": "ALL",
                        "arm": arm,
                        "seed": str(sd_lbl),
                        "S": str(S_k),
                        "n_cells": int(ov["n_valid_cells"]),
                        "pt_mape_pct": round(ov["point_mape_pct"], 5),
                        "cell_mape_pct": round(ov["cell_mape_pct"], 5),
                        "ds_macro_cell_mape_pct": round(ds_eq["macro_ds_cell_mape_pct"], 5),
                        "pt_chg_mse": round(ov["point_change_mse"], 7),
                        "cell_chg_mse": round(ov["cell_change_mse"], 7),
                        "ds_macro_cell_chg_mse": round(ds_eq["macro_ds_cell_chg_mse"], 7),
                        "anchor_mse": round(ov["anchor_mse"], 7),
                    }
                    summary_rows.append(row)
                if sp_lbl == "lodo":
                    for sub_lbl, excl in (("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                        sub = summarize_subset_eval(ev_map["ALL_S"], ds_arr, excl)
                        summary_rows.append({
                            "scope": sc_name,
                            "subset": sub_lbl,
                            "arm": arm,
                            "seed": str(sd_lbl),
                            "S": "ALL_S",
                            "n_cells": int(sub["n_cells"]),
                            "pt_mape_pct": round(sub["point_mape_pct"], 5),
                            "cell_mape_pct": round(sub["cell_mape_pct"], 5),
                            "ds_macro_cell_mape_pct": round(sub["macro_cell_mape_pct"], 5),
                            "pt_chg_mse": round(sub["point_change_mse"], 7),
                            "cell_chg_mse": round(sub["cell_change_mse"], 7),
                            "ds_macro_cell_chg_mse": round(sub["macro_cell_change_mse"], 7),
                            "anchor_mse": 0.0,
                        })

    # 2. By-Dataset CSV (including CE3 beta(S) & residual telemetry per fold)
    ds_rows: List[Dict[str, Any]] = []
    for sp_lbl, sc_name in (("lodo", "LODO_578"), ("val", "VAL_183")):
        for arm in P6B1_ARMS:
            for sd_lbl in (42, 2024, "mean"):
                ev_o = evals[(sp_lbl, arm)]["mean_eval"]["ALL_S"] if sd_lbl == "mean" else evals[(sp_lbl, arm)]["seed_evals"][(sd_lbl, "ALL_S")]
                for ds_name, bd in sorted(ev_o["by_dataset"].items()):
                    b10 = b25 = b50 = b100 = r_mean = r_rms = r_p95 = float("nan")
                    if arm == "CE3" and sp_lbl == "lodo":
                        sds_u = SEEDS if sd_lbl == "mean" else (int(sd_lbl),)
                        recs = [telem_fold_map[("lodo", "CE3", s)][ds_name] for s in sds_u if ds_name in telem_fold_map.get(("lodo", "CE3", s), {})]
                        if recs:
                            b10 = float(np.mean([r["beta_10"] for r in recs]))
                            b25 = float(np.mean([r["beta_25"] for r in recs]))
                            b50 = float(np.mean([r["beta_50"] for r in recs]))
                            b100 = float(np.mean([r["beta_100"] for r in recs]))
                            r_mean = float(np.mean([r["resid_mean"] for r in recs]))
                            r_rms = float(np.mean([r["resid_rms"] for r in recs]))
                            r_p95 = float(np.mean([r["resid_abs_p95"] for r in recs]))
                    ds_rows.append({
                        "scope": sc_name,
                        "dataset": ds_name,
                        "arm": arm,
                        "seed": str(sd_lbl),
                        "n_cells": int(bd["n_cells"]),
                        "pt_mape_pct": round(bd["point_mape_pct"], 5),
                        "cell_mape_pct": round(bd["cell_mape_pct"], 5),
                        "pt_chg_mse": round(bd["point_change_mse"], 7),
                        "cell_chg_mse": round(bd["cell_change_mse"], 7),
                        "beta_10": round(b10, 4) if math.isfinite(b10) else "",
                        "beta_25": round(b25, 4) if math.isfinite(b25) else "",
                        "beta_50": round(b50, 4) if math.isfinite(b50) else "",
                        "beta_100": round(b100, 4) if math.isfinite(b100) else "",
                        "tel_resid_mean": round(r_mean, 6) if math.isfinite(r_mean) else "",
                        "tel_resid_rms": round(r_rms, 6) if math.isfinite(r_rms) else "",
                        "tel_resid_abs_p95": round(r_p95, 6) if math.isfinite(r_p95) else "",
                    })

    # 3. Horizon Decomposition CSV (seed=42, seed=2024, 2-seed mean of metrics, ens_mean)
    hrz_rows: List[Dict[str, Any]] = []
    for arm in P6B1_ARMS:
        h42 = compute_fixed_horizon_metrics(tr_sp, preds[("lodo", arm, 42)], a_tr_S, arm=arm)
        h24 = compute_fixed_horizon_metrics(tr_sp, preds[("lodo", arm, 2024)], a_tr_S, arm=arm)
        ens_d = {S: 0.5 * (preds[("lodo", arm, 42)][S] + preds[("lodo", arm, 2024)][S]) for S in PREFIX_GRID}
        h_ens = compute_fixed_horizon_metrics(tr_sp, ens_d, a_tr_S, arm=arm)
        m24 = {(r["subset"], r["S"], r["horizon"]): r for r in h24}
        for r42 in h42:
            r24 = m24[(r42["subset"], r42["S"], r42["horizon"])]
            tot_m = 0.5 * (r42["total_mse"] + r24["total_mse"])
            btw_m = 0.5 * (r42["between_bias_mse"] + r24["between_bias_mse"])
            wth_m = 0.5 * (r42["within_demeaned_mse"] + r24["within_demeaned_mse"])
            rho_mac = 0.5 * (r42["within_spearman_macro"] + r24["within_spearman_macro"])
            rho_poo = 0.5 * (r42["within_spearman_pooled"] + r24["within_spearman_pooled"])
            hrz_rows.append({"seed": "42", **r42})
            hrz_rows.append({"seed": "2024", **r24})
            hrz_rows.append({
                "seed": "mean",
                "subset": r42["subset"],
                "S": r42["S"],
                "horizon": r42["horizon"],
                "arm": arm,
                "n_valid_cells": r42["n_valid_cells"],
                "n_valid_datasets": r42["n_valid_datasets"],
                "total_mse": round(tot_m, 7),
                "between_bias_mse": round(btw_m, 7),
                "within_demeaned_mse": round(wth_m, 7),
                "between_share_pct": round(100.0 * btw_m / max(tot_m, 1e-12), 2),
                "max_abs_domain_bias": round(0.5 * (r42["max_abs_domain_bias"] + r24["max_abs_domain_bias"]), 6),
                "within_spearman_macro": round(rho_mac, 4) if math.isfinite(rho_mac) else float("nan"),
                "within_spearman_pooled": round(rho_poo, 4) if math.isfinite(rho_poo) else float("nan"),
            })
        for re in h_ens:
            hrz_rows.append({"seed": "ens_mean", **re})

    # 4. Exact Residual Decomposition CSV
    l_beta_42 = np.mean([np.mean([r[f"beta_{S}"] for r in telem_fold_map[("lodo", "CE3", 42)].values()]) for S in PREFIX_GRID])
    l_beta_24 = np.mean([np.mean([r[f"beta_{S}"] for r in telem_fold_map[("lodo", "CE3", 2024)].values()]) for S in PREFIX_GRID])
    v_beta_42 = np.mean([telem_val_map[("CE3", 42)][f"beta_{S}"] for S in PREFIX_GRID])
    v_beta_24 = np.mean([telem_val_map[("CE3", 2024)][f"beta_{S}"] for S in PREFIX_GRID])

    dec_l42 = _compute_residual_decomp_split("LODO_578", tr_sp, preds[("lodo", "CE0", 42)], preds[("lodo", "CE3", 42)], a_tr_S, 42, {"beta_mean": float(l_beta_42)})
    dec_l24 = _compute_residual_decomp_split("LODO_578", tr_sp, preds[("lodo", "CE0", 2024)], preds[("lodo", "CE3", 2024)], a_tr_S, 2024, {"beta_mean": float(l_beta_24)})
    dec_lm = _average_decomp_two_seeds(dec_l42, dec_l24)

    dec_v42 = _compute_residual_decomp_split("VAL_183", va_sp, preds[("val", "CE0", 42)], preds[("val", "CE3", 42)], a_va_S, 42, {"beta_mean": float(v_beta_42)})
    dec_v24 = _compute_residual_decomp_split("VAL_183", va_sp, preds[("val", "CE0", 2024)], preds[("val", "CE3", 2024)], a_va_S, 2024, {"beta_mean": float(v_beta_24)})
    dec_vm = _average_decomp_two_seeds(dec_v42, dec_v24)

    decomp_rows = dec_l42 + dec_l24 + dec_lm + dec_v42 + dec_v24 + dec_vm

    # 5. Paired Cluster Bootstrap (CE3 vs CE0)
    boot_rows: List[Dict[str, Any]] = []
    for sp_lbl, sc_name, clusters in (("lodo", "LODO_578", clust_tr), ("val", "VAL_183", clust_va)):
        for S_k in (*PREFIX_GRID, "ALL_S"):
            ev0 = evals[(sp_lbl, "CE0")]["mean_eval"][S_k]
            ev3 = evals[(sp_lbl, "CE3")]["mean_eval"][S_k]
            cr, ca = ev0["cell"], ev3["cell"]
            va = (cr["ape_pts"] > 0) & (ca["ape_pts"] > 0)
            vc = cr["valid_chg"] & ca["valid_chg"]
            for mname, rv, av, wv, mv in (
                ("cell_mape_pct", cr["eq_cell_mape_pct"], ca["eq_cell_mape_pct"], None, va),
                ("point_mape_pct", cr["pt_cell_mape_pct"], ca["pt_cell_mape_pct"], cr["ape_pts"], va),
                ("cell_change_mse", cr["eq_cell_chg_mse"], ca["eq_cell_chg_mse"], None, vc),
                ("point_change_mse", cr["pt_cell_chg_mse"], ca["pt_cell_chg_mse"], cr["n_mdec"], vc),
            ):
                b = paired_cluster_bootstrap(rv[mv], av[mv], clusters[mv], weights=(None if wv is None else wv[mv]), n_boot=2000, seed=2026)
                boot_rows.append({
                    "scope": sc_name,
                    "S": str(S_k),
                    "comparison": "CE3 vs CE0",
                    "metric": mname,
                    "n_cells": b["n_cells"],
                    "n_clusters": b["n_clusters"],
                    "ce0_mean": round(b["a1_mean"], 7),
                    "ce3_mean": round(b["arm_mean"], 7),
                    "paired_diff": round(b["paired_diff_mean"], 7),
                    "rel_imp_pct": round(b["rel_imp_pct"], 3),
                    "ci95_rel_lo": round(b["rel_ci_95_lo_pct"], 3) if math.isfinite(b["rel_ci_95_lo_pct"]) else None,
                    "ci95_rel_hi": round(b["rel_ci_95_hi_pct"], 3) if math.isfinite(b["rel_ci_95_hi_pct"]) else None,
                    "prob_pos_pct": round(b["prob_positive_pct"], 2) if math.isfinite(b["prob_positive_pct"]) else None,
                    "improved_cell_pct": round(b["improved_cell_pct"], 2),
                })

    _write_csv(out_dir / "phase6b1_summary.csv", summary_rows)
    _write_csv(out_dir / "phase6b1_by_dataset.csv", ds_rows)
    _write_csv(out_dir / "phase6b1_horizon_decomp.csv", hrz_rows)
    _write_csv(out_dir / "phase6b1_residual_decomp.csv", decomp_rows)
    _write_csv(out_dir / "phase6b1_paired_bootstrap.csv", boot_rows)

    # 6. Mandatory 4-Gate Adjudication
    l0_m = evals[("lodo", "CE0")]["mean_eval"]["ALL_S"]["overall"]
    l3_m = evals[("lodo", "CE3")]["mean_eval"]["ALL_S"]["overall"]
    v0_m = evals[("val", "CE0")]["mean_eval"]["ALL_S"]["overall"]
    v3_m = evals[("val", "CE3")]["mean_eval"]["ALL_S"]["overall"]

    l0_42 = evals[("lodo", "CE0")]["seed_evals"][(42, "ALL_S")]["overall"]
    l0_24 = evals[("lodo", "CE0")]["seed_evals"][(2024, "ALL_S")]["overall"]
    l3_42 = evals[("lodo", "CE3")]["seed_evals"][(42, "ALL_S")]["overall"]
    l3_24 = evals[("lodo", "CE3")]["seed_evals"][(2024, "ALL_S")]["overall"]

    # Gate 1: CE0 matches historical EndpointRepeat 2-seed mean within +/- 1% relative tolerance
    g1_checks = {
        "lodo_cell_chg_rel_diff_pct": 100.0 * abs(l0_m["cell_change_mse"] - HIST_C2_ER_2SEED_LODO["cell_chg_mse"]) / HIST_C2_ER_2SEED_LODO["cell_chg_mse"],
        "lodo_pt_chg_rel_diff_pct": 100.0 * abs(l0_m["point_change_mse"] - HIST_C2_ER_2SEED_LODO["pt_chg_mse"]) / HIST_C2_ER_2SEED_LODO["pt_chg_mse"],
        "lodo_pt_mape_rel_diff_pct": 100.0 * abs(l0_m["point_mape_pct"] - HIST_C2_ER_2SEED_LODO["pt_mape"]) / HIST_C2_ER_2SEED_LODO["pt_mape"],
        "val_cell_chg_rel_diff_pct": 100.0 * abs(v0_m["cell_change_mse"] - HIST_C2_ER_2SEED_VAL["cell_chg_mse"]) / HIST_C2_ER_2SEED_VAL["cell_chg_mse"],
    }
    gate1_pass = all(v <= 1.0 for v in g1_checks.values())

    # Gate 2: CE3 >= 5% LODO CellChgMSE gain vs CE0, both seeds improved, beats C2-GPU (0.0017990)
    ce3_vs_ce0_imp_pct = 100.0 * (l0_m["cell_change_mse"] - l3_m["cell_change_mse"]) / l0_m["cell_change_mse"]
    s42_imp = l3_42["cell_change_mse"] < l0_42["cell_change_mse"]
    s24_imp = l3_24["cell_change_mse"] < l0_24["cell_change_mse"]
    beats_c2_gpu = l3_m["cell_change_mse"] < HIST_C2_GPU_2SEED_LODO["cell_chg_mse"]
    gate2_pass = bool((ce3_vs_ce0_imp_pct >= 5.0) and s42_imp and s24_imp and beats_c2_gpu)

    # Gate 3: h=500, S=100 between-domain bias <= CE0 & within-domain Spearman >= 0.40
    h500_0_mean = next(r for r in hrz_rows if r["seed"] == "mean" and r["subset"] == "ALL_VALID_DS" and r["S"] == 100 and r["horizon"] == "h=500" and r["arm"] == "CE0")
    h500_3_mean = next(r for r in hrz_rows if r["seed"] == "mean" and r["subset"] == "ALL_VALID_DS" and r["S"] == 100 and r["horizon"] == "h=500" and r["arm"] == "CE3")
    h500_0_ens = next(r for r in hrz_rows if r["seed"] == "ens_mean" and r["subset"] == "ALL_VALID_DS" and r["S"] == 100 and r["horizon"] == "h=500" and r["arm"] == "CE0")
    h500_3_ens = next(r for r in hrz_rows if r["seed"] == "ens_mean" and r["subset"] == "ALL_VALID_DS" and r["S"] == 100 and r["horizon"] == "h=500" and r["arm"] == "CE3")
    g3_bias_ok = h500_3_mean["between_bias_mse"] <= h500_0_mean["between_bias_mse"]
    g3_rho_ok = (h500_3_mean["within_spearman_macro"] >= 0.40) or (h500_3_mean["within_spearman_pooled"] >= 0.40)
    gate3_pass = bool(g3_bias_ok and g3_rho_ok)

    # Gate 4: VAL_183 CE3 vs CE0 PtMAPE diff <= +0.10 pp & CellChgMSE rel diff <= +5%
    val_ptmape_diff_pp = v3_m["point_mape_pct"] - v0_m["point_mape_pct"]
    val_cellchg_deg_pct = 100.0 * (v3_m["cell_change_mse"] - v0_m["cell_change_mse"]) / v0_m["cell_change_mse"]
    gate4_pass = bool((val_ptmape_diff_pp <= 0.10) and (val_cellchg_deg_pct <= 5.0))

    gates = {
        "gate1_ce0_hist_parity": {"pass": gate1_pass, **g1_checks},
        "gate2_ce3_lodo_gain": {
            "pass": gate2_pass,
            "ce3_vs_ce0_cell_chg_imp_pct": ce3_vs_ce0_imp_pct,
            "seed42_improved": s42_imp,
            "seed2024_improved": s24_imp,
            "beats_hist_c2_gpu": beats_c2_gpu,
        },
        "gate3_h500_s100_bias_rank": {
            "pass": gate3_pass,
            "bias_le_ce0": g3_bias_ok,
            "ce0_bias_mse": h500_0_mean["between_bias_mse"],
            "ce3_bias_mse": h500_3_mean["between_bias_mse"],
            "ce3_rho_macro_seedmean": h500_3_mean["within_spearman_macro"],
            "ce3_rho_pooled_seedmean": h500_3_mean["within_spearman_pooled"],
            "ce3_rho_macro_ens": h500_3_ens["within_spearman_macro"],
            "ce3_rho_pooled_ens": h500_3_ens["within_spearman_pooled"],
        },
        "gate4_val183_stability": {
            "pass": gate4_pass,
            "pt_mape_diff_pp": val_ptmape_diff_pp,
            "cell_chg_mse_deg_pct": val_cellchg_deg_pct,
        },
        "all_gates_passed": bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass),
    }

    receipt["gates"] = gates
    write_strict_json(out_dir / "phase6b1_gate0_receipt.json", receipt)

    # 7. Write Markdown Report
    md: List[str] = [
        "# Phase 6B-1 — CE Calibration & Evolution Decoupling Report (`CE0` vs `CE3`)",
        "",
        "> [!IMPORTANT]",
        f"> - **Hardware Lock**: `hostname = {receipt['hostname']}`, `device = {receipt['device']}` (`{receipt['gpu_name']}`, `UUID = {receipt['gpu_uuid']}`).",
        f"> - **Certified Bundle (`test_accessed = False`)**: `scheme = {receipt['vrcss_scheme']}`, `data_hash = {receipt['data_version_hash'][:12]}...`, `prep_hash = {receipt['preprocess_version_hash'][:12]}...`, `train_id_sha = {receipt['train_ordered_id_sha256'][:12]}...`, `val_id_sha = {receipt['val_ordered_id_sha256'][:12]}...`.",
        f"> - **Shared Frozen Calibration**: Single `compute_oof_calibration_predictions` per `(fold, seed)` shared cleanly by `CE0` ({receipt['ce0_params']} params) and slim `CE3` ({receipt['ce3_params']} params, `EVO_WD={EVO_WD}`).",
        "",
        "## 1. Gate 0 Verification Summary",
        "",
        f"- **OOF Isolation (`+1000` corrupt inner val)**: max diff = `{receipt['oof_isolation_max_diff']:.1e}`",
        f"- **Future Perturbation Invariance (`S in {{10,25,50}}`)**: max diff = `{receipt['future_perturbation_max_diff']:.1e}`",
        f"- **Zero-Init Step-0 Check**: `max|CE3_init - CE0| = {receipt['zero_init_max_diff_vs_ce0']:.1e}`, `step0_grad_abs_max = {receipt['step0_grad_abs_max']:.3e}`",
        f"- **Fold 0 (`CALCE`) Smoke Run**: completed on `{receipt['device']}` in `{receipt['fold0_smoke_time_s']:.2f}s` (all finite).",
        "",
        "## 2. Main LODO (`578`) & `VAL_183` (`183`) Results (Dual-Seed `42 / 2024`, `ALL_S`)",
        "",
        "| Split | Arm | Seed | PtMAPE (%) | CellMAPE (%) | DS-Macro MAPE | PtChgMSE | CellChgMSE | DS-Macro ChgMSE |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    md.append(f"| LODO_578 | *Ref: C2-EndpointRepeat* | mean | {HIST_C2_ER_2SEED_LODO['pt_mape']:.5f} | {HIST_C2_ER_2SEED_LODO['cell_mape']:.5f} | - | {HIST_C2_ER_2SEED_LODO['pt_chg_mse']:.7f} | {HIST_C2_ER_2SEED_LODO['cell_chg_mse']:.7f} | - |")
    md.append(f"| LODO_578 | *Ref: C2-GPU* | mean | {HIST_C2_GPU_2SEED_LODO['pt_mape']:.5f} | {HIST_C2_GPU_2SEED_LODO['cell_mape']:.5f} | - | {HIST_C2_GPU_2SEED_LODO['pt_chg_mse']:.7f} | {HIST_C2_GPU_2SEED_LODO['cell_chg_mse']:.7f} | - |")
    for r in summary_rows:
        if r["subset"] == "ALL" and r["S"] == "ALL_S":
            md.append(
                f"| {r['scope']} | `{r['arm']}` | {r['seed']} | {r['pt_mape_pct']:.5f} | {r['cell_mape_pct']:.5f} | "
                f"{r['ds_macro_cell_mape_pct']:.5f} | {r['pt_chg_mse']:.7f} | {r['cell_chg_mse']:.7f} | {r['ds_macro_cell_chg_mse']:.7f} |"
            )

    md.extend([
        "",
        "## 3. Residual Decomposition $\\Delta\\text{MSE} = 2\\mathbb{E}[e_0 r] + \\mathbb{E}[r^2]$ (`CE3 - CE0`, 2-Seed Mean)",
        "",
        "| Scope | Group | `S` | Horizon | Pt `ΔMSE` | `2E[e0 r]` (Pt) | `E[r^2]` (Pt) | Cell `ΔMSE` | `2E[e0 r]` (Cell) | `E[r^2]` (Cell) | `r` RMS |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in dec_lm + dec_vm:
        if r["group"] == "ALL" and r["horizon"] == "ALL_FUTURE":
            md.append(
                f"| {r['scope']} | {r['group']} | {r['S']} | {r['horizon']} | {r['pt_delta_mse']:+.7f} | {r['pt_2E_e0r']:+.7f} | "
                f"{r['pt_E_r2']:.7f} | {r['cell_delta_mse']:+.7f} | {r['cell_2E_e0r']:+.7f} | {r['cell_E_r2']:.7f} | {r['resid_rms']:.5f} |"
            )

    md.extend([
        "",
        "## 4. `h=500, S=100` Between-Domain Bias & Within-Domain Spearman Rank (`LODO_578`)",
        "",
        "| Arm | Seed Convention | Total MSE | Between Bias MSE (`%`) | Within Demeaned MSE | Spearman Macro | Spearman Pooled |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for r in (h500_0_mean, h500_3_mean, h500_0_ens, h500_3_ens):
        md.append(
            f"| `{r['arm']}` | {r['seed']} | {r['total_mse']:.6f} | {r['between_bias_mse']:.6f} ({r['between_share_pct']:.1f}%) | "
            f"{r['within_demeaned_mse']:.6f} | {r['within_spearman_macro']:.4f} | {r['within_spearman_pooled']:.4f} |"
        )

    md.extend([
        "",
        "## 5. Paired Cluster Bootstrap (`CE3 vs CE0`, `2,000` Resamples by `aging_condition_id`, `ALL_S`)",
        "",
        "| Scope | Metric | `CE0` | `CE3` | Rel Imp (%) | 95% CI (%) | Prob+ (%) | Improved Cells (%) |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ])
    for b in boot_rows:
        if b["S"] == "ALL_S":
            md.append(
                f"| {b['scope']} | `{b['metric']}` | {b['ce0_mean']:.6f} | {b['ce3_mean']:.6f} | {b['rel_imp_pct']:+.2f}% | "
                f"[{b['ci95_rel_lo']:+.2f}%, {b['ci95_rel_hi']:+.2f}%] | {b['prob_pos_pct']:.1f}% | {b['improved_cell_pct']:.1f}% |"
            )

    md.extend([
        "",
        "## 6. Mandatory Phase 6B-1 Gate Adjudication",
        "",
        f"| Gate | Requirement | Observed | Verdict |",
        f"| --- | --- | --- | --- |",
        f"| **Gate 1** | `CE0` recovers historical `C2-EndpointRepeat` 2-seed mean (`<=1%` rel diff) | LODO CellChg `{l0_m['cell_change_mse']:.7f}` (`{g1_checks['lodo_cell_chg_rel_diff_pct']:.2f}%`), PtChg `{l0_m['point_change_mse']:.7f}` (`{g1_checks['lodo_pt_chg_rel_diff_pct']:.2f}%`), VAL CellChg `{v0_m['cell_change_mse']:.7f}` (`{g1_checks['val_cell_chg_rel_diff_pct']:.2f}%`) | **`{'PASS' if gate1_pass else 'FAIL'}`** |",
        f"| **Gate 2** | `CE3 vs CE0` LODO CellChgMSE `>=5%`, both seeds `< CE0`, `< C2-GPU (0.001799)` | `{ce3_vs_ce0_imp_pct:+.2f}%` (`s42:{l3_42['cell_change_mse']:.6f}<{l0_42['cell_change_mse']:.6f}`=`{s42_imp}`, `s2024:{l3_24['cell_change_mse']:.6f}<{l0_24['cell_change_mse']:.6f}`=`{s24_imp}`), `CE3={l3_m['cell_change_mse']:.7f}` | **`{'PASS' if gate2_pass else 'FAIL'}`** |",
        f"| **Gate 3** | `h=500, S=100` Between Bias `<= CE0` & Within Spearman `>= 0.40` | Bias `{h500_3_mean['between_bias_mse']:.6f}` vs `CE0={h500_0_mean['between_bias_mse']:.6f}` (`{g3_bias_ok}`); Macro/Pooled `{h500_3_mean['within_spearman_macro']:.4f}/{h500_3_mean['within_spearman_pooled']:.4f}` (ens `{h500_3_ens['within_spearman_macro']:.4f}/{h500_3_ens['within_spearman_pooled']:.4f}`) | **`{'PASS' if gate3_pass else 'FAIL'}`** |",
        f"| **Gate 4** | `VAL_183` `CE3 - CE0`: PtMAPE `<= +0.10 pp`, CellChgMSE `<= +5%` | `PtMAPE {val_ptmape_diff_pp:+.4f} pp`, `CellChgMSE {val_cellchg_deg_pct:+.2f}%` | **`{'PASS' if gate4_pass else 'FAIL'}`** |",
    ])
    (out_dir / "phase6b1_report.md").write_text("\n".join(md), encoding="utf-8")
    return gates


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6B-1 CE0 vs CE3 Decisive Verification")
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--runs-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--expected-gpu", type=str, default="RTX 4060")
    parser.add_argument("--phase", type=str, default="all", choices=("gate0", "formal", "eval", "all"))
    args = parser.parse_args()

    bundle_path = Path(args.bundle)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    receipt: Optional[Dict[str, Any]] = None
    if args.phase in ("gate0", "all"):
        receipt = run_gate0(bundle_path, args.device, args.expected_gpu, out_dir)

    if args.phase in ("formal", "all"):
        if receipt is None:
            receipt = run_gate0(bundle_path, args.device, args.expected_gpu, out_dir)
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "phase6" / "run_ce_mamba.py"),
            "--bundle", str(bundle_path),
            "--out-dir", str(runs_dir),
            "--arms", "CE0,CE3",
            "--splits", "lodo,val",
            "--seeds", "42,2024",
            "--device", args.device,
            "--require-gpu",
            "--expected-gpu", args.expected_gpu,
            "--evo-wd", str(EVO_WD),
            "--overwrite",
        ]
        print("[Formal] Launching:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    if args.phase in ("eval", "all"):
        if receipt is None:
            import json
            rp = out_dir / "phase6b1_gate0_receipt.json"
            assert rp.exists(), f"Missing Gate 0 receipt: {rp}"
            receipt = json.loads(rp.read_text(encoding="utf-8"))
        gates = evaluate_phase6b1(bundle_path, runs_dir, out_dir, receipt)
        print("[Gates Adjudication]", gates, flush=True)


if __name__ == "__main__":
    main()
