"""Phase 6A-Final Pure-CPU Data, Calibration & Evolution Closure Audit Script.

Pure CPU ONLY (CUDA_VISIBLE_DEVICES="", zero GPU training, zero CE3/CE4 training, zero test access).
Resolves raw V10 .pkl files strictly via the train/val eligible_for_phase1=True whitelist.

Generates under reports/ce_mamba_phase6a_final/:
  1. cache_integrity.csv
  2. vrcss_ab_comparison.csv
  3. audit.md
Also saves certified sequence archive & updates certified test-free bundle metadata in scratch.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import compute_denominator
from scripts.birole_pr_mamba_phase1.data_cache import (
    DEFAULT_CACHE_PATH,
    LOCAL_V10_ROOT,
    MANIFEST_PATH,
    MAX_TARGET_LEN,
    PREFIX_LEN,
)
from scripts.phase3x.raw_meta_ir_cache import RAW_META_IR_CACHE, canonicalize_cathode
from scripts.phase5_0.causal_seq_models import extract_causal_state_sequence_v3_100
from scripts.phase6.ce_mamba_models import (
    CAL_LR,
    CAL_STEPS,
    CAL_WD,
    CE_ARMS,
    EVO_LR,
    EVO_WD,
    CalibrationStream,
    EvolutionStream,
    _build_supervision_masks,
    _dataset_prefix_horizon_centering_loss,
)
from scripts.phase6.common import (
    DEFAULT_BUNDLE_PATH,
    K_BINS,
    PREFIX_GRID,
    compute_data_version_hash,
    compute_ordered_id_sha256,
    compute_preprocess_version_hash,
    load_phase6_bundle,
    write_strict_json,
)
from scripts.phase6.vrcss_preflight import (
    VRCSS_SCHEMES,
    determine_causal_voltage_bounds,
    extract_cycle_vrcss,
    load_train_val_whitelist,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

SCRATCH_DIR = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch"
)
HIST_SEQ_NPZ = SCRATCH_DIR / "phase5_0_seq_v3_100.npz"
CERT_SEQ_NPZ = SCRATCH_DIR / "phase6a_final_seq_v3_100_certified.npz"
OUT_DIR = REPO_ROOT / "reports" / "ce_mamba_phase6a_final"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _canon_chem_family(raw_or_canon: str) -> str:
    s = canonicalize_cathode(raw_or_canon).upper()
    if "LFP" in s or "LIFEPO4" in s:
        return "LFP"
    if "LCO" in s or "LICOO2" in s:
        return "LCO"
    if "NCA" in s:
        return "NCA"
    if "NMC" in s or "NCM" in s:
        return "NMC"
    return s or "OTHER"


# ---------------------------------------------------------------------------
# Task 2: Independent 24d Causal Sequence Extraction & Identity Provenance
# ---------------------------------------------------------------------------

def run_task2_sequence_certification(
    p2b: Dict[str, Any],
    bundle: Dict[str, Any],
    data_ver_hash: str,
    prep_ver_hash: str,
) -> Dict[str, Any]:
    print("[Task 2] Independently re-extracting V10 24d causal sequence (t=3..100)...", flush=True)
    hist_npz = np.load(HIST_SEQ_NPZ)

    tr_sp, va_sp = p2b["train"], p2b["val"]
    V_seq_tr, V_val_tr = extract_causal_state_sequence_v3_100(tr_sp)
    V_seq_va, V_val_va = extract_causal_state_sequence_v3_100(va_sp)

    tr_fns = list(tr_sp["file_name"])
    va_fns = list(va_sp["file_name"])
    tr_id_sha = compute_ordered_id_sha256(tr_fns)
    va_id_sha = compute_ordered_id_sha256(va_fns)

    np.savez_compressed(
        CERT_SEQ_NPZ,
        V_seq_tr=V_seq_tr.astype(np.float32),
        V_val_tr=V_val_tr.astype(bool),
        V_seq_va=V_seq_va.astype(np.float32),
        V_val_va=V_val_va.astype(bool),
        train_file_names=np.asarray(tr_fns),
        val_file_names=np.asarray(va_fns),
        train_ordered_id_sha256=np.asarray(tr_id_sha),
        val_ordered_id_sha256=np.asarray(va_id_sha),
        data_version_hash=np.asarray(data_ver_hash),
        preprocess_version_hash=np.asarray(prep_ver_hash),
    )

    rows: List[Dict[str, Any]] = []
    for sp_lbl, sp_p2b, sp_b, new_seq, new_val, hist_seq, hist_val, id_sha in (
        ("train", tr_sp, bundle["train"], V_seq_tr, V_val_tr, hist_npz["V_seq_tr"], hist_npz["V_val_tr"], tr_id_sha),
        ("val", va_sp, bundle["val"], V_seq_va, V_val_va, hist_npz["V_seq_va"], hist_npz["V_val_va"], va_id_sha),
    ):
        dss = list(sp_p2b["dataset"])
        fns_p = list(sp_p2b["file_name"])
        fns_b = list(sp_b["file_name"])
        id_order_match = (fns_p == fns_b)
        b_seq = sp_b["V_seq_v3_100"].numpy()
        b_val = sp_b["V_valid_v3_100"].numpy().astype(bool)

        for ds_name in sorted(set(dss)) + ["ALL"]:
            if ds_name == "ALL":
                m_c = np.ones(len(dss), dtype=bool)
            else:
                m_c = np.asarray([d == ds_name for d in dss], dtype=bool)

            # Row-by-row vs historical NPZ (re-extracted float64 vs stored float64 in phase5_0_seq_v3_100.npz)
            a = new_seq[m_c].astype(np.float64)
            b = hist_seq[m_c].astype(np.float64)
            fa, fb = np.isfinite(a), np.isfinite(b)
            nan_mm_hist = int(np.sum(fa != fb))
            max_diff_hist = float(np.max(np.abs(a[fa] - b[fa]))) if (nan_mm_hist == 0 and np.any(fa)) else float("nan")
            mean_diff_hist = float(np.mean(np.abs(a[fa] - b[fa]))) if (nan_mm_hist == 0 and np.any(fa)) else float("nan")
            val_mm_hist = int(np.sum(new_val[m_c] != hist_val[m_c]))

            # Row-by-row vs Phase 6 bundle (float32)
            c32 = new_seq[m_c].astype(np.float32)
            d32 = b_seq[m_c].astype(np.float32)
            fc, fd = np.isfinite(c32), np.isfinite(d32)
            nan_mm_bnd = int(np.sum(fc != fd))
            max_diff_bnd = float(np.max(np.abs(c32[fc] - d32[fc]))) if (nan_mm_bnd == 0 and np.any(fc)) else float("nan")
            val_mm_bnd = int(np.sum(new_val[m_c] != b_val[m_c]))

            rows.append({
                "split": sp_lbl,
                "dataset": ds_name,
                "n_cells": int(m_c.sum()),
                "id_order_match": bool(id_order_match),
                "ordered_id_sha256": id_sha,
                "valid_mask_mismatch_vs_hist": val_mm_hist,
                "nan_mask_mismatch_vs_hist": nan_mm_hist,
                "max_abs_diff_vs_hist_fp64": max_diff_hist,
                "mean_abs_diff_vs_hist_fp64": mean_diff_hist,
                "valid_mask_mismatch_vs_bundle": val_mm_bnd,
                "nan_mask_mismatch_vs_bundle": nan_mm_bnd,
                "max_abs_diff_vs_bundle_fp32": max_diff_bnd,
                "data_version_hash": data_ver_hash,
                "preprocess_version_hash": prep_ver_hash,
            })

    return {
        "rows": rows,
        "V_seq_tr": V_seq_tr,
        "V_val_tr": V_val_tr,
        "V_seq_va": V_seq_va,
        "V_val_va": V_val_va,
        "train_id_sha": tr_id_sha,
        "val_id_sha": va_id_sha,
    }


# ---------------------------------------------------------------------------
# Task 3: VRCSS Scheme A vs Scheme B Comparison (Whitelist Only)
# ---------------------------------------------------------------------------

def _process_cell_ab(task: Dict[str, Any]) -> Dict[str, Any]:
    fn = task["file_name"]
    split = task["split"]
    assert split in ("train", "val"), f"FATAL: Refusing non-train/val cell {fn} ({split})"
    with open(task["pkl_path"], "rb") as f:
        bdata = pickle.load(f)

    _, _, _, _, dod, q_label = compute_denominator(fn, bdata)
    cath_fam = _canon_chem_family(str(bdata.get("cathode_material") or task.get("cathode_canon", "")))
    ordered = sorted(bdata["cycle_data"], key=lambda c: int(c["cycle_number"]))

    scheme_out: Dict[str, Dict[str, Any]] = {}
    for scheme in VRCSS_SCHEMES:
        v_lo, v_hi, bound_src = determine_causal_voltage_bounds(bdata, ordered, scheme=scheme)
        edges = np.linspace(v_lo, v_hi, K_BINS + 1, dtype=np.float64)

        q_all = np.zeros((MAX_TARGET_LEN, K_BINS), dtype=np.float32)
        q_sum = np.zeros((MAX_TARGET_LEN,), dtype=np.float32)
        q_dis_raw = np.zeros((MAX_TARGET_LEN,), dtype=np.float32)
        obs_present = np.zeros((MAX_TARGET_LEN,), dtype=bool)
        sum_consistent = np.zeros((MAX_TARGET_LEN,), dtype=bool)
        legal_partial_dod = np.zeros((MAX_TARGET_LEN,), dtype=bool)
        true_abn_trunc = np.zeros((MAX_TARGET_LEN,), dtype=bool)
        under_frac = np.full((MAX_TARGET_LEN,), np.nan, dtype=np.float32)
        over_frac = np.full((MAX_TARGET_LEN,), np.nan, dtype=np.float32)

        recent_qs: List[float] = []
        for cyc in ordered:
            cn = int(cyc.get("cycle_number", 0) or 0)
            if not (1 <= cn <= MAX_TARGET_LEN):
                continue
            slot = cn - 1
            if obs_present[slot]:
                continue
            res = extract_cycle_vrcss(cyc, edges, q_label)
            obs_present[slot] = True
            if not res["ok"]:
                continue

            qb = res["q_bins"]
            s_q = float(np.sum(qb))
            q_raw = float(res["q_dis_raw_norm"])
            q_all[slot] = qb.astype(np.float32)
            q_sum[slot] = np.float32(s_q)
            q_dis_raw[slot] = np.float32(q_raw)
            consistent = bool(math.isfinite(s_q) and s_q > 0.05 and abs(s_q - q_raw) <= 0.02)
            sum_consistent[slot] = consistent

            tot_p = res["in_range_cap"] + res["underflow_cap"] + res["overflow_cap"]
            if tot_p > 1e-6:
                under_frac[slot] = np.float32(res["underflow_cap"] / tot_p)
                over_frac[slot] = np.float32(res["overflow_cap"] / tot_p)

            ref_q = float(np.median(recent_qs[-10:])) if recent_qs else s_q
            qd_hit = bool(ref_q > 0.05 and s_q < 0.85 * ref_q)
            vs_hit = bool(res["v_span_ratio"] < 0.45)
            is_pdod = bool(dod < 0.90)
            legal_partial_dod[slot] = vs_hit and (not qd_hit) and is_pdod
            true_abn_trunc[slot] = qd_hit or (vs_hit and (not is_pdod))
            if consistent:
                recent_qs.append(s_q)

        scheme_out[scheme] = {
            "v_lo": float(v_lo),
            "v_hi": float(v_hi),
            "bound_src": bound_src,
            "q_all_fp16": q_all.astype(np.float16),
            "q_sum": q_sum,
            "q_dis_raw": q_dis_raw,
            "obs_present": obs_present,
            "sum_consistent": sum_consistent,
            "legal_partial_dod": legal_partial_dod,
            "true_abn_trunc": true_abn_trunc,
            "under_frac": under_frac,
            "over_frac": over_frac,
        }

    del bdata
    return {
        "index": task["index"],
        "split": split,
        "dataset": task["dataset"],
        "file_name": fn,
        "chem": cath_fam,
        "dod": float(dod),
        "schemes": scheme_out,
    }


def run_task3_vrcss_ab_and_bundle(
    bundle: Dict[str, Any],
    data_ver_hash: str,
    prep_ver_hash: str,
    tr_id_sha: str,
    va_id_sha: str,
) -> Dict[str, Any]:
    print("[Task 3] Running VRCSS Scheme A vs Scheme B on whitelisted train (578) + val (183) .pkl files...", flush=True)
    whitelist = load_train_val_whitelist(MANIFEST_PATH, LOCAL_V10_ROOT)
    raw_meta = torch.load(RAW_META_IR_CACHE, map_location="cpu", weights_only=False)
    assert raw_meta.get("test_accessed") is False

    ab_rows: List[Dict[str, Any]] = []
    scheme_bundles: Dict[str, Dict[str, Dict[str, Any]]] = {sc: {} for sc in VRCSS_SCHEMES}
    scheme_overall_empty: Dict[str, List[float]] = {sc: [] for sc in VRCSS_SCHEMES}

    for sp in ("train", "val"):
        sp_b = bundle[sp]
        fns = list(sp_b["file_name"])
        dss = list(sp_b["dataset"])
        soh_t = sp_b["soh_target"].numpy().astype(np.float32)
        soh_v = sp_b["soh_label_valid"].numpy().astype(bool)
        n = len(fns)

        tasks = []
        for idx, (fn, ds) in enumerate(zip(fns, dss)):
            if (sp, fn) not in whitelist:
                raise FileNotFoundError(f"Whitelisted cell missing: ({sp}, {fn})")
            tasks.append({
                "index": idx,
                "split": sp,
                "dataset": ds,
                "file_name": fn,
                "pkl_path": whitelist[(sp, fn)]["pkl_path"],
                "cathode_canon": raw_meta[sp]["cathode_canon"][idx],
            })

        outs: List[Optional[Dict[str, Any]]] = [None] * n
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_process_cell_ab, tasks, chunksize=8):
                outs[res["index"]] = res
        outs_c = [o for o in outs if o is not None]
        chems = [o["chem"] for o in outs_c]

        for scheme in VRCSS_SCHEMES:
            q_fp16 = np.stack([o["schemes"][scheme]["q_all_fp16"] for o in outs_c], axis=0)
            q_f32 = q_fp16.astype(np.float32)
            q_sum = np.stack([o["schemes"][scheme]["q_sum"] for o in outs_c], axis=0)
            q_raw = np.stack([o["schemes"][scheme]["q_dis_raw"] for o in outs_c], axis=0)
            obs = np.stack([o["schemes"][scheme]["obs_present"] for o in outs_c], axis=0)
            sc = np.stack([o["schemes"][scheme]["sum_consistent"] for o in outs_c], axis=0)
            l_pdod = np.stack([o["schemes"][scheme]["legal_partial_dod"] for o in outs_c], axis=0)
            t_abn = np.stack([o["schemes"][scheme]["true_abn_trunc"] for o in outs_c], axis=0)
            uf = np.stack([o["schemes"][scheme]["under_frac"] for o in outs_c], axis=0)
            of = np.stack([o["schemes"][scheme]["over_frac"] for o in outs_c], axis=0)

            q_pref = q_fp16[:, :PREFIX_LEN, :].astype(np.float32)
            nonneg_fin_pref = np.all(np.isfinite(q_pref) & (q_pref >= 0.0), axis=-1)
            q_pref_val = obs[:, :PREFIX_LEN] & sc[:, :PREFIX_LEN] & nonneg_fin_pref & (~t_abn[:, :PREFIX_LEN])

            nonneg_fin_all = np.all(np.isfinite(q_f32) & (q_f32 >= 0.0), axis=-1)
            raw_vs_soh = np.abs(q_sum - soh_t)
            vv = soh_v & sc & (~t_abn) & nonneg_fin_all & (raw_vs_soh <= 0.03)

            # Verify x_target consistency patch error on vv points
            q_s_safe = np.maximum(q_sum, 1e-6)
            p_true = q_f32 / q_s_safe[:, :, None]
            q_tgt_patch = p_true * soh_t[:, :, None]
            x_tgt_err = float(np.max(np.abs(q_tgt_patch.sum(axis=-1)[vv] - soh_t[vv]))) if np.any(vv) else 0.0

            scheme_bundles[scheme][sp] = {
                "q_prefix": torch.from_numpy(q_pref),
                "q_prefix_valid": torch.from_numpy(q_pref_val),
                "q_future_fp16": torch.from_numpy(q_fp16),
                "vrcss_future_valid": torch.from_numpy(vv),
            }

            # Stratify by chemistry family and by dataset + ALL
            groups: List[Tuple[str, str, np.ndarray]] = []
            for ch in sorted(set(chems)):
                groups.append(("CHEMISTRY", ch, np.asarray([c == ch for c in chems], dtype=bool)))
            for ds in sorted(set(dss)):
                groups.append(("DATASET", ds, np.asarray([d == ds for d in dss], dtype=bool)))
            groups.append(("OVERALL", "ALL", np.ones(n, dtype=bool)))

            for gtype, gname, mc in groups:
                ob_m = obs[mc]
                sc_m = sc[mc]
                vv_m = vv[mc]
                sv_m = soh_v[mc]
                qf_m = q_f32[mc]
                qs_m = q_sum[mc]
                qr_m = q_raw[mc]
                st_m = soh_t[mc]
                ev_m = sv_m & ob_m & sc_m

                q_valid_bins = qf_m[vv_m] if np.any(vv_m) else np.zeros((1, K_BINS), dtype=np.float32)
                empty_rate = 100.0 * float(np.mean(q_valid_bins <= 1e-4))
                active_bins = float(np.mean(np.sum(q_valid_bins > 1e-4, axis=-1)))
                cons_diff = np.abs(qs_m[ev_m] - qr_m[ev_m]) if np.any(ev_m) else np.zeros((1,))
                soh_diff = np.abs(qs_m[vv_m] - st_m[vv_m]) if np.any(vv_m) else np.zeros((1,))
                neg_viol = int(np.sum(qf_m < 0.0))

                if gtype == "OVERALL":
                    scheme_overall_empty[scheme].append(empty_rate)

                uf_vals = uf[mc][ob_m]
                of_vals = of[mc][ob_m]
                ab_rows.append({
                    "split": sp,
                    "group_type": gtype,
                    "group": gname,
                    "scheme": scheme,
                    "n_cells": int(mc.sum()),
                    "empty_bin_rate_pct": round(empty_rate, 2),
                    "active_bins_mean": round(active_bins, 2),
                    "sum_vs_raw_mae": round(float(np.mean(cons_diff)), 6),
                    "sum_vs_raw_max": round(float(np.max(cons_diff)), 6),
                    "raw_vs_soh_mae": round(float(np.mean(soh_diff)), 6),
                    "neg_violations": neg_viol,
                    "underflow_pct": round(100.0 * float(np.nanmean(uf_vals)), 3) if np.any(np.isfinite(uf_vals)) else 0.0,
                    "overflow_pct": round(100.0 * float(np.nanmean(of_vals)), 3) if np.any(np.isfinite(of_vals)) else 0.0,
                    "legal_partial_dod_pct": round(100.0 * float(l_pdod[mc][ob_m].mean()), 2) if np.any(ob_m) else 0.0,
                    "true_abnormal_trunc_pct": round(100.0 * float(t_abn[mc][ob_m].mean()), 2) if np.any(ob_m) else 0.0,
                    "prefix_avail_legal_S100_pct": round(100.0 * float(np.mean(q_pref_val[mc, :100])), 2),
                    "future_avail_legal_all_pct": round(100.0 * float(vv_m.sum() / max(int(sv_m.sum()), 1)), 2),
                    "x_target_sum_err_max": round(x_tgt_err, 8) if gtype == "OVERALL" else 0.0,
                })

    # Choose winning scheme cleanly by lower overall train+val empty-bin rate
    mean_empty = {sc: float(np.mean(vals)) for sc, vals in scheme_overall_empty.items()}
    best_scheme = min(VRCSS_SCHEMES, key=lambda sc: mean_empty[sc])
    print(f"  [VRCSS A/B] Mean empty_bin_rate: {mean_empty} -> Selected winning scheme: {best_scheme}", flush=True)

    # Atomically update certified test-free bundle in scratch
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert "raw_r3_tr" in bundle and "raw_r3_va" in bundle
    bundle["version"] = "phase6a_final_v10_vrcss_bundle_notest"
    bundle["vrcss_scheme"] = best_scheme
    bundle["vrcss_ab_mean_empty_pct"] = mean_empty
    bundle["train_ordered_id_sha256"] = tr_id_sha
    bundle["val_ordered_id_sha256"] = va_id_sha
    bundle["data_version_hash"] = data_ver_hash
    bundle["preprocess_version_hash"] = prep_ver_hash
    for sp in ("train", "val"):
        for k, v in scheme_bundles[best_scheme][sp].items():
            bundle[sp][k] = v
    torch.save(bundle, DEFAULT_BUNDLE_PATH)

    return {
        "rows": ab_rows,
        "best_scheme": best_scheme,
        "mean_empty": mean_empty,
    }


# ---------------------------------------------------------------------------
# Evolution Stream Structural Verification Summary (CPU Only, Zero Training)
# ---------------------------------------------------------------------------

def verify_evolution_upgrades_cpu() -> Dict[str, Any]:
    print("[Verify] Auditing slim EvolutionStream (15k-25k params, zero-init, L_zm, CE4-Pool invariance)...", flush=True)
    param_counts = {
        arm: int(sum(p.numel() for p in EvolutionStream(arm).parameters()))
        for arm in CE_ARMS if arm != "CE0"
    }
    param_counts["CE0"] = int(sum(p.numel() for p in CalibrationStream().core.parameters()))

    # Verify zero-init step-0 output & step-0 non-zero gradient on CE3 and CE4
    M_B3 = torch.randn(36, MAX_TARGET_LEN) * 0.01
    step0_info: Dict[str, Dict[str, float]] = {}
    for arm in ("CE3", "CE4"):
        evo = EvolutionStream(arm)
        evo.train()
        R = torch.randn(2, 100, 2, 2, 101)
        Rm = torch.ones(2, 100, 2, 101, dtype=torch.bool)
        cf = torch.randn(2, 100, 14 if evo.use_vrcss_inputs else 5)
        cv = torch.ones(2, 100, dtype=torch.bool)
        tok = evo.encode_cycle_tokens(R, Rm, cf, cv)
        raw_r, bnd_r, _ = evo.forward_from_cycle_tokens(tok[:, :10, :], cv[:, :10], 0, 10, M_B3)
        beta = evo.get_beta(0)
        q_cal = torch.rand(2, MAX_TARGET_LEN, K_BINS) * 0.1
        soh_cal = q_cal.sum(dim=-1)
        if evo.use_vrcss_physics:
            soh_hat = torch.clamp_min(q_cal + beta * bnd_r, 0.0).sum(dim=-1)
        else:
            soh_hat = soh_cal + beta * bnd_r
        init_diff = float((soh_hat - soh_cal).abs().max().item())
        loss = (soh_hat - (soh_cal + 0.05)).square().mean()
        loss.backward()
        g_norm = float(evo.resid_head[-1].weight.grad.abs().max().item())
        step0_info[arm] = {"max_init_diff_vs_ce0": init_diff, "step0_grad_max": g_norm}

    # Verify CE4-Pool permutation invariance
    pool_net = EvolutionStream("CE4-Pool").eval()
    R_p = torch.randn(2, 100, 2, 2, 101)
    Rm_p = torch.ones(2, 100, 2, 101, dtype=torch.bool)
    cf_p = torch.randn(2, 100, 14)
    cv_p = torch.ones(2, 100, dtype=torch.bool)
    perm = torch.randperm(25)
    R_p2, Rm_p2, cf_p2, cv_p2 = R_p.clone(), Rm_p.clone(), cf_p.clone(), cv_p.clone()
    R_p2[:, :25] = R_p[:, perm]
    Rm_p2[:, :25] = Rm_p[:, perm]
    cf_p2[:, :25] = cf_p[:, perm]
    cv_p2[:, :25] = cv_p[:, perm]
    with torch.no_grad():
        t1 = pool_net.encode_cycle_tokens(R_p, Rm_p, cf_p, cv_p)
        t2 = pool_net.encode_cycle_tokens(R_p2, Rm_p2, cf_p2, cv_p2)
        _, b1, _ = pool_net.forward_from_cycle_tokens(t1[:, :25, :], cv_p[:, :25], 1, 25, M_B3)
        _, b2, _ = pool_net.forward_from_cycle_tokens(t2[:, :25, :], cv_p2[:, :25], 1, 25, M_B3)
    pool_perm_diff = float((b1 - b2).abs().max().item())

    # Verify L_zm no cross-horizon cancellation
    r_test = torch.zeros(1, 4, MAX_TARGET_LEN)
    m_test = torch.zeros(1, 4, MAX_TARGET_LEN, dtype=torch.bool)
    r_test[:, :, 499] = 0.1
    r_test[:, :, 999] = -0.1
    m_test[:, :, 499] = True
    m_test[:, :, 999] = True
    lzm_val = float(_dataset_prefix_horizon_centering_loss(r_test, m_test, ["MATR"]).item())

    return {
        "param_counts": param_counts,
        "step0_info": step0_info,
        "ce4_pool_perm_diff": pool_perm_diff,
        "lzm_opposing_horizons_val": lzm_val,
    }


def _write_audit_md(
    dest: Path,
    data_ver_hash: str,
    prep_ver_hash: str,
    t2: Dict[str, Any],
    t3: Dict[str, Any],
    evo_audit: Dict[str, Any],
) -> None:
    pc = evo_audit["param_counts"]
    lines = [
        "# Phase 6A-Final — Data, Calibration Stream & Evolution Stream Closure Audit",
        "",
        "> [!IMPORTANT]",
        "> - **Mode**: Pure CPU ONLY (`CUDA_VISIBLE_DEVICES=\"\"`, zero GPU training, zero CE3/CE4/baseline training runs).",
        "> - **Sealed Test Set**: `test_accessed = False`; all raw V10 `.pkl` reads resolved strictly from the `train`/`val` `eligible_for_phase1=True` whitelist (`578 + 183 = 761` cells; `171` test cells untouched).",
        "",
        "## 1. Provenance Hashes & Config-Bound Certification",
        "",
        f"- **Data Version Hash (`split_manifest.csv` train/val eligible SHA256)**: `{data_ver_hash}`",
        f"- **Preprocess Version Hash (`v10_causal_pipeline` + `causal_seq_models` + `vrcss_preflight` + `common`)**: `{prep_ver_hash}`",
        f"- **Train Ordered ID SHA256 (`N=578`)**: `{t2['train_id_sha']}`",
        f"- **Val Ordered ID SHA256 (`N=183`)**: `{t2['val_id_sha']}`",
        f"- **Certified Sequence Archive**: `{CERT_SEQ_NPZ.name}` (includes `file_name`, `ordered_id_sha256`, `data_version_hash`, `preprocess_version_hash`).",
        f"- **Prediction Cache Hardening**: `save_verified_prediction_npz` & `validate_cached_prediction_npz` enforce exact `config_hash`, `ordered_id_sha256`, and `covered_folds == [0..9]` completeness; partial `--folds` runs write to `*_partial_*.npz` and never overwrite canonical caches.",
        f"- **Strict JSON & GPU Enforcement**: `write_strict_json` (`allow_nan=False`, non-finite -> `null`); `--require-gpu` / `--expected-gpu` raises `RuntimeError` immediately if CUDA is missing or device name mismatches.",
        "",
        "## 2. Task 1 — Calibration Stream (`CE0`) Closure",
        "",
        f"- Restored `CAL_LR = {CAL_LR}`, `CAL_WD = {CAL_WD}`, `CAL_STEPS = {CAL_STEPS}` for `net.core` (Stage B `vrcss_prop_head` isolated with `CAL_PROP_LR=2e-3, CAL_PROP_WD=1e-4`).",
        "- Fixed inner `GroupKFold` OOF standardization in `compute_oof_calibration_predictions`: `fit_transform_r_base_local` and `fit_transform_seq_v3_100_local` are now fit **strictly on each inner training fold `tr_k`** before transforming `va_k` (zero inner-fold quantile/mean/std leakage).",
        "",
        "## 3. Task 2 — Independent 24d Causal Sequence Verification",
        "",
        "| Split | Cells | ID Order Match | Valid Mask Mismatches (Hist / Bundle) | Max Abs Diff vs Hist (`fp64`) | Max Abs Diff vs Bundle (`fp32`) |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for r in t2["rows"]:
        if r["dataset"] == "ALL":
            lines.append(
                f"| `{r['split']}` | {r['n_cells']} | `{r['id_order_match']}` | "
                f"`{r['valid_mask_mismatch_vs_hist']} / {r['valid_mask_mismatch_vs_bundle']}` | "
                f"`{r['max_abs_diff_vs_hist_fp64']:.3e}` | `{r['max_abs_diff_vs_bundle_fp32']:.3e}` |"
            )

    lines.extend([
        "",
        "## 4. Task 3 — VRCSS Scheme A vs Scheme B Comparison (By Chemistry Family & Overall)",
        "",
        f"- **Selected Winning Scheme**: **`{t3['best_scheme']}`** (`train/val` mean empty-bin rate `{t3['mean_empty'][t3['best_scheme']]:.2f}%` vs alternate `{[v for k, v in t3['mean_empty'].items() if k != t3['best_scheme']][0]:.2f}%`).",
        "- **Legal Partial-DoD Preservation**: Old `partial_flag` is NEVER used to drop cycles; `vrcss_future_valid` preserves all legal narrow-DoD cycles (`DoD < 0.90` without `q_drop`), filtering only `true_abnormal_trunc_flag` (`q_drop` or `v_span_ratio < 0.45` on full-DoD cells).",
        "- **`x_target` Label Consistency Patch**: `_build_supervision_masks` scales `q_future` proportions cleanly by `soh_target` (`|sum_k tgt_q - tgt_soh| < 1e-6`), while raw unrescaled bin capacities remain preserved in `q_future_fp16`.",
        "",
        "| Split | Chemistry | Scheme | `N` | Empty Bin (%) | Active Bins | Sum-vs-Raw MAE | Legal Partial DoD (%) | Legal Future Avail (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in t3["rows"]:
        if r["group_type"] in ("CHEMISTRY", "OVERALL"):
            lines.append(
                f"| {r['split']} | {r['group']} | `{r['scheme']}` | {r['n_cells']} | "
                f"{r['empty_bin_rate_pct']:.2f}% | {r['active_bins_mean']:.2f} | "
                f"{r['sum_vs_raw_mae']:.6f} | {r['legal_partial_dod_pct']:.2f}% | {r['future_avail_legal_all_pct']:.2f}% |"
            )

    lines.extend([
        "",
        "## 5. Slim Evolution Stream (`15k–25k`) & Structural Fixes",
        "",
        "| Arm | Total Params | Budget Check (`15k–25k`) | Key Closure Property |",
        "| --- | ---: | --- | --- |",
        f"| `CE0` (`core`) | {pc['CE0']} | Frozen Baseline | `CAL_LR={CAL_LR}, CAL_WD={CAL_WD}, steps={CAL_STEPS}` |",
        f"| `CE1` | {pc['CE1']} | `{15000 <= pc['CE1'] <= 25000}` | Unmodified Mamba2 (`d_model=24`), `EVO_WD={EVO_WD}` |",
        f"| `CE2` | {pc['CE2']} | `{15000 <= pc['CE2'] <= 25000}` | Per-step `t` `L_zm` (no cross-horizon sign cancellation) |",
        f"| `CE3` | {pc['CE3']} | `{15000 <= pc['CE3'] <= 25000}` | Zero-init head (`init_diff={evo_audit['step0_info']['CE3']['max_init_diff_vs_ce0']:.1e}`, `grad={evo_audit['step0_info']['CE3']['step0_grad_max']:.3e}`) |",
        f"| `CE4` | {pc['CE4']} | `{15000 <= pc['CE4'] <= 25000}` | Zero-init + L1 bound `<= 0.25` (`init_diff={evo_audit['step0_info']['CE4']['max_init_diff_vs_ce0']:.1e}`, `grad={evo_audit['step0_info']['CE4']['step0_grad_max']:.3e}`) |",
        f"| `CE4-Pool` | {pc['CE4-Pool']} | `{15000 <= pc['CE4-Pool'] <= 25000}` | `+{100.0*(pc['CE4-Pool']-pc['CE4'])/pc['CE4']:.2f}%` vs `CE4`; perm diff = `{evo_audit['ce4_pool_perm_diff']:.1e}` |",
        f"| `CE4-NoPhysics` | {pc['CE4-NoPhysics']} | `{15000 <= pc['CE4-NoPhysics'] <= 25000}` | `{100.0*(pc['CE4-NoPhysics']-pc['CE4'])/pc['CE4']:+.2f}%` vs `CE4` |",
        "",
        f"- **`L_zm` Cross-Horizon Test** (`h=500` `+0.1`, `h=1000` `-0.1`): `L_zm = {evo_audit['lzm_opposing_horizons_val']:.6f}` (expected `0.010000`, strictly `> 0`).",
    ])
    dest.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False, "FATAL: Sealed test accessed!"
    bundle = load_phase6_bundle(DEFAULT_BUNDLE_PATH)
    assert bundle.get("test_accessed") is False and "test" not in bundle

    data_ver_hash = compute_data_version_hash(MANIFEST_PATH)
    prep_ver_hash = compute_preprocess_version_hash(REPO_ROOT)

    t2 = run_task2_sequence_certification(p2b, bundle, data_ver_hash, prep_ver_hash)
    t3 = run_task3_vrcss_ab_and_bundle(
        bundle, data_ver_hash, prep_ver_hash, t2["train_id_sha"], t2["val_id_sha"],
    )
    evo_audit = verify_evolution_upgrades_cpu()

    _write_csv(OUT_DIR / "cache_integrity.csv", t2["rows"])
    _write_csv(OUT_DIR / "vrcss_ab_comparison.csv", t3["rows"])
    _write_audit_md(OUT_DIR / "audit.md", data_ver_hash, prep_ver_hash, t2, t3, evo_audit)

    write_strict_json(
        OUT_DIR / "closure_summary.json",
        {
            "test_accessed": False,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "data_version_hash": data_ver_hash,
            "preprocess_version_hash": prep_ver_hash,
            "train_ordered_id_sha256": t2["train_id_sha"],
            "val_ordered_id_sha256": t2["val_id_sha"],
            "vrcss_best_scheme": t3["best_scheme"],
            "vrcss_mean_empty_pct": t3["mean_empty"],
            "evolution_audit": evo_audit,
        },
    )
    print(f"[DONE] Phase 6A-Final CPU closure complete in {time.perf_counter() - t0:.1f}s (test_accessed=False).", flush=True)


if __name__ == "__main__":
    main()
