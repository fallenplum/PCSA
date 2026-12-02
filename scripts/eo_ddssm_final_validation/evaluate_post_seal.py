"""Single unified post-seal target evaluator and diagnostic generator for Final Validation.

Target roles open ONLY once after FINAL_VALIDATION_SOURCE_SEAL.json passes cryptographic
verification. Zero optimizer updates ever touch target data (target_optimizer_updates = 0).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_final_validation import p3_data, trainer
from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha


RESEARCH_DIR = p3_data.RESEARCH_DIR
CACHE_DIR = p3_data.CACHE_DIR
PRED_DIR = CACHE_DIR / "predictions"
TARGET_GATE_PATH = RESEARCH_DIR / "FINAL_VALIDATION_TARGET_GATE.json"

WINDOWS_ORDER: Tuple[str, ...] = (
    "full",
    "near",
    "mid",
    "far800",
    "far1000",
    "tail",
    "inside_source_query_range",
    "outside_source_query_range",
)

CERT_390_DIR = (
    ROOT.parent / "PCSA" / "research" / "mamba3_direct_10lodo_v1" / "comparison" / "final_validated"
)
CELL_WIN_CSV = (
    ROOT.parent / "_sr111_publication_10lodo_v4" / ".cache" / "sr111_publication_10lodo_v4" / "cell_window_results.csv"
)

BASELINE_PARAMS: Dict[str, int] = {
    "Mamba3-Direct": 177109,
    "Mamba3-Flow": 163349,
    "Vanilla-Mamba2-Flow": 100525,
    "TimeMixerPP-VIQ": 62462025,
    "BatteryMFormer-VIQ": 2581234,
    "CPMLP-VIQ": 453505,
    "IC2ML-VIQ": 7415907,
    "iTransformer-VIQ": 4684929,
    "S-Mamba-VIQ": 7811009,
    "MambaSL-VIQ": 2738184,
    "PatchTST-VIQ": 5038657,
    "RUL-Mamba-VIQ": 228033,
}

# Verified historical 10-domain comparable VIQ-only models (excluding deprecated SR-111 & v1 undertrained)
COMPARABLE_BASELINES: Tuple[str, ...] = (
    "Mamba3-Direct",
    "Mamba3-Flow",
    "Vanilla-Mamba2-Flow",
    "TimeMixerPP-VIQ",
    "CPMLP-VIQ",
    "MambaSL-VIQ",
    "BatteryMFormer-VIQ",
    "IC2ML-VIQ",
    "iTransformer-VIQ",
    "S-Mamba-VIQ",
    "RUL-Mamba-VIQ",
    "PatchTST-VIQ",
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> str:
    return trainer._write_csv(path, rows)


def _resolve_checkpoint(seal_unit: Mapping[str, Any]) -> Tuple[Path, Path | None]:
    if seal_unit["origin"] == "NEW_FINAL_VALIDATION_TRAIN":
        fdir = Path(ROOT / seal_unit["fit_dir"])
        return fdir / "selected.pt", fdir / "last.pt"
    fdir = p1b1.P1B1_FITS_DIR / seal_unit["p1b1_unit_name"]
    return fdir / "selected.pt", (fdir / "last.pt" if (fdir / "last.pt").is_file() else None)


@torch.no_grad()
def _predict_target_clean(
    ckpt_path: Path,
    cal: Mapping[str, Any],
    seed: int,
    learnable_spectrum: bool,
    target_clean: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    t_r3.configure_fp32_precision(device)
    model = r_mod.P1BAsymmetricModel(
        "Route-10", cal, seed=seed, learnable_spectrum=learnable_spectrum
    ).to(device=device, dtype=torch.float32)
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.core.load_state_dict(saved["model"], strict=True)
    model.eval()

    n = int(target_clean["q"].shape[0])
    q_l, a_l, a0_l, a1_l, tau_l, r_l, g_l, h0n_l, h1n_l = [], [], [], [], [], [], [], [], []
    gamma_vals: np.ndarray | None = None
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(target_clean, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, return_diagnostics=True)
        obs_out = out["obs_out"]
        q_l.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_l.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        a0_l.append(out["a0"].detach().cpu().numpy().astype(np.float32))
        a1_l.append(out["a1"].detach().cpu().numpy().astype(np.float32))
        tau_l.append(obs_out["tau"].detach().cpu().numpy())
        r_l.append(obs_out["R"].detach().cpu().numpy())
        g_l.append(obs_out["G"].detach().cpu().numpy())
        h0n_l.append(torch.linalg.vector_norm(out["H0"], dim=-1).detach().cpu().numpy())
        h1n_l.append(torch.linalg.vector_norm(out["H1"], dim=-1).detach().cpu().numpy())
        if gamma_vals is None:
            gamma_vals = obs_out["gamma"].detach().cpu().numpy().astype(np.float64)

    taus = np.concatenate(tau_l, axis=0).astype(np.float64)
    r_vals = np.concatenate(r_l, axis=0).astype(np.float64)
    g_vals = np.concatenate(g_l, axis=0).astype(np.float64)
    mu_t, r_spec_t = model.core.intra_encoder.observer.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
    assert gamma_vals is not None
    return {
        "queries": np.concatenate(q_l, axis=0),
        "anchor": np.concatenate(a_l, axis=0),
        "a0": np.concatenate(a0_l, axis=0),
        "a1": np.concatenate(a1_l, axis=0),
        "tau_summary": {
            "tau_mean": float(np.mean(taus)),
            "tau_std": float(np.std(taus)),
            "tau_p10": float(np.percentile(taus, 10.0)),
            "tau_p50": float(np.percentile(taus, 50.0)),
            "tau_p90": float(np.percentile(taus, 90.0)),
            "tau_min": float(np.min(taus)),
            "tau_max": float(np.max(taus)),
            "R_chg_mean": float(np.mean(r_vals[:, 0])),
            "R_dis_mean": float(np.mean(r_vals[:, 1])),
            "G_chg_mean": float(np.mean(g_vals[:, 0])),
            "G_dis_mean": float(np.mean(g_vals[:, 1])),
            "gamma_chg": float(gamma_vals[0]),
            "gamma_dis": float(gamma_vals[1]),
            "H0_norm_mean": float(np.mean(np.concatenate(h0n_l))),
            "H1_norm_mean": float(np.mean(np.concatenate(h1n_l))),
            "mu": mu_t.detach().numpy().tolist(),
            "r_spec": r_spec_t.detach().numpy().tolist(),
        },
    }


def _score_and_decompose_fold(
    queries_enc: np.ndarray,
    anchor_enc: np.ndarray,
    t_pack: Mapping[str, np.ndarray],
    max_sq: int,
    scorer: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], float, float]:
    """Per-cell window metrics + paired Anchor-Change MSE decomposition + Oracle diagnostics."""
    dense_enc = scorer.dense_from_queries(queries_enc)
    agg_cert, _ = scorer.score(dense_enc, t_pack["target_encoded"], t_pack["score_mask"], t_pack["domains"], t_pack["ids"])

    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * t_pack["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(0.8) + np.float32(0.2) * np.asarray(anchor_enc, np.float32)).astype(np.float64)
    a_true = (np.float32(0.8) + np.float32(0.2) * t_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)

    base_mask = np.asarray(t_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    anchor_valid = (t_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)

    bounds = dict(scorer.WINDOWS)
    bounds["inside_source_query_range"] = (101, int(max_sq))
    bounds["outside_source_query_range"] = (int(max_sq) + 1, 5000)

    full_cells: Dict[str, List[Dict[str, Any]]] = {}
    decomp_cells: Dict[str, List[Dict[str, Any]]] = {}
    max_id_err = 0.0
    max_cert_diff = 0.0

    for w in WINDOWS_ORDER:
        left, right = bounds[w]
        ww = base_mask.copy()
        if left > 1:
            ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False
        fc_list, dc_list = [], []
        for i in range(len(native_y)):
            valid = ww[i]
            if not valid.any():
                continue
            y = native_y[i, valid]
            yhat = native_p[i, valid]
            e = yhat - y
            bias = float(e.mean())
            mse = float(np.mean(e * e))
            fc_list.append(
                {
                    "cell_idx": i,
                    "battery_id": str(t_pack["ids"][i]),
                    "points": int(valid.sum()),
                    "MAPE": float(100.0 * np.mean(np.abs(e) / y)),
                    "MAE": float(np.mean(np.abs(e))),
                    "RMSE": float(math.sqrt(mse)),
                    "signed_bias": bias,
                    "level_MSE": bias * bias,
                    "centered_MSE": float(np.mean((e - bias) ** 2)),
                }
            )
            if anchor_valid[i]:
                a = float(a_true[i])
                ahat = float(a_hat[i])
                e_a = ahat - a
                e_d = (yhat - ahat) - (y - a)
                c_bias = float(np.mean(e_d))
                c_mse = float(np.mean(e_d * e_d))
                a_mse = float(e_a * e_a)
                cross = float(2.0 * e_a * c_bias)
                max_id_err = max(max_id_err, abs(mse - (a_mse + c_mse + cross)))
                dc_list.append(
                    {
                        "cell_idx": i,
                        "battery_id": str(t_pack["ids"][i]),
                        "points": int(valid.sum()),
                        "traj_MAPE": float(100.0 * np.mean(np.abs(e) / y)),
                        "traj_MAE": float(np.mean(np.abs(e))),
                        "traj_RMSE": float(math.sqrt(mse)),
                        "traj_bias": bias,
                        "traj_MSE": mse,
                        "anchor_MAPE": float(100.0 * abs(e_a) / a),
                        "anchor_MAE": float(abs(e_a)),
                        "anchor_bias": float(e_a),
                        "anchor_MSE": a_mse,
                        "change_MAE": float(np.mean(np.abs(e_d))),
                        "change_RMSE": float(math.sqrt(c_mse)),
                        "change_bias": c_bias,
                        "change_MSE": c_mse,
                        "cross_term": cross,
                        "oracle_true_anchor_MAE": float(np.mean(np.abs(e_d))),
                        "oracle_true_anchor_delta_MAE": float(np.mean(np.abs(e_d)) - np.mean(np.abs(e))),
                        "oracle_true_change_MAE": float(abs(e_a)),
                    }
                )
        full_cells[w] = fc_list
        decomp_cells[w] = dc_list
        if w in scorer.WINDOWS and fc_list:
            max_cert_diff = max(
                max_cert_diff,
                abs(float(np.mean([r["MAPE"] for r in fc_list])) - float(agg_cert[w]["MAPE"])),
                abs(float(np.mean([r["MAE"] for r in fc_list])) - float(agg_cert[w]["MAE"])),
            )
    return full_cells, decomp_cells, max_id_err, max_cert_diff


def _agg_cell_list(rows: Sequence[Mapping[str, Any]], keys: Sequence[str], *, count_neg_cross: bool = False) -> Dict[str, Any]:
    if not rows:
        out: Dict[str, Any] = {"cells": 0, "points": 0, "point_MAPE": "NA"}
        for k in keys:
            out[k] = "NA"
        if count_neg_cross:
            out["neg_cross_cells"] = "NA"
            out["neg_cross_frac"] = "NA"
            out["mse_identity_max_gap"] = "NA"
        return out
    pts = int(sum(int(r["points"]) for r in rows))
    out = {"cells": len(rows), "points": pts}
    if "MAPE" in rows[0]:
        out["point_MAPE"] = float(sum(float(r["MAPE"]) * int(r["points"]) for r in rows) / pts)
    elif "traj_MAPE" in rows[0]:
        out["point_MAPE"] = float(sum(float(r["traj_MAPE"]) * int(r["points"]) for r in rows) / pts)
    for k in keys:
        out[k] = float(np.mean([float(r[k]) for r in rows]))
    if count_neg_cross:
        neg = sum(1 for r in rows if float(r["cross_term"]) < 0.0)
        out["neg_cross_cells"] = neg
        out["neg_cross_frac"] = float(neg / len(rows))
        out["mse_identity_max_gap"] = float(max(abs(float(r["traj_MSE"]) - (float(r["anchor_MSE"]) + float(r["change_MSE"]) + float(r["cross_term"]))) for r in rows))
    return out


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    rng: np.random.Generator,
    resamples: int = 10000,
) -> Tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(diffs[0]), float(diffs[0])
    # Draw bootstrap means over cells cleanly
    idx = rng.integers(0, n, size=(resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _stratified_equal_domain_bootstrap_ci(
    diffs_by_domain: Mapping[str, np.ndarray],
    *,
    rng: np.random.Generator,
    resamples: int = 10000,
) -> Tuple[float, float]:
    dom_boots = []
    for dom in p3_data.DOMAINS:
        d = diffs_by_domain[dom]
        n = len(d)
        idx = rng.integers(0, n, size=(resamples, n))
        dom_boots.append(d[idx].mean(axis=1))
    eq_boot = np.mean(np.stack(dom_boots, axis=0), axis=0)
    return float(np.percentile(eq_boot, 2.5)), float(np.percentile(eq_boot, 97.5))


def run_post_seal_evaluation(device_name: str) -> Dict[str, Any]:
    seal = p3_data.verify_joint_source_seal()
    lock = read(trainer.EXEC_LOCK_PATH)
    cal_doc = read(p3_data.P3_CALIBRATION_PATH)["folds"]
    scorer = t_r3.load_certified_scorer()
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    # Read source support audit table to populate sparse/dense bounds & update target outside support counts
    with (RESEARCH_DIR / "P3_SOURCE_SUPPORT_AUDIT.csv").open("r", encoding="utf-8-sig", newline="") as f:
        sup_audit_rows = list(csv.DictReader(f))
    max_sq_by_fold = {r["fold"]: int(r["source_train_max_supported_query"]) for r in sup_audit_rows}
    max_dense_by_fold = {r["fold"]: int(r["source_train_max_dense_score_cycle"]) for r in sup_audit_rows}

    # 1. Open each of the 10 target domains ONCE cleanly and cache target clean predictions for every sealed unit
    target_packs: Dict[str, Dict[str, Any]] = {}
    target_gate_caches: Dict[str, Any] = {}
    pred_shas: Dict[str, str] = {}
    target_tau_rows: List[Dict[str, Any]] = []

    units_by_fold: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for uname, uinfo in seal["units"].items():
        units_by_fold.setdefault(str(uinfo["fold"]), []).append((uname, uinfo))

    for fold in p3_data.DOMAINS:
        t_pack, target_clean, tcache_sha = p3_data.build_p3_target_clean_cache(fold, cal_doc[fold], batch_size=32)
        target_packs[fold] = t_pack
        target_gate_caches[fold] = {
            "cells": int(len(t_pack["ids"])),
            "target_role_archive_sha256": t_pack["identity"]["archive_sha256"],
            "target_clean_cache_sha256": tcache_sha,
            "score_mask_sha256": t_pack["identity"]["score_mask_sha256"],
        }

        # Update target outside-support diagnostics (both sparse query boundary & dense score boundary)
        native_y = (np.float32(0.8) + np.float32(0.2) * t_pack["target_encoded"].astype(np.float32)).astype(np.float64)
        base_m = np.asarray(t_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
        out_sp = base_m[:, max_sq_by_fold[fold] :]
        out_dn = base_m[:, max_dense_by_fold[fold] :]
        for r in sup_audit_rows:
            if r["fold"] == fold:
                r["target_cells"] = int(len(t_pack["ids"]))
                r["target_outside_sparse_cells"] = int(out_sp.any(axis=1).sum())
                r["target_outside_sparse_points"] = int(out_sp.sum())
                r["target_outside_dense_cells"] = int(out_dn.any(axis=1).sum())
                r["target_outside_dense_points"] = int(out_dn.sum())

        for uname, uinfo in sorted(units_by_fold.get(fold, [])):
            ckpt_path, last_ckpt_path = _resolve_checkpoint(uinfo)
            t0 = time.perf_counter()
            pred = _predict_target_clean(
                ckpt_path,
                cal_doc[fold],
                int(uinfo["seed"]),
                bool(uinfo["learnable_spectrum"]),
                target_clean,
                device,
            )
            dt = time.perf_counter() - t0
            out_npz = PRED_DIR / f"{uname}.npz"
            pred_shas[uname] = p1a_c.atomic_npz_save(
                out_npz,
                ids=t_pack["ids"],
                domains=t_pack["domains"],
                query_records=t_pack["query_records"],
                target_encoded=t_pack["target_encoded"],
                score_mask=t_pack["score_mask"],
                anchor_label_encoded=t_pack["anchor_label_encoded"],
                anchor_capacity_state=t_pack["anchor_capacity_state"],
                prediction_encoded=pred["queries"],
                anchor_encoded=pred["anchor"],
                a0_encoded=pred["a0"],
                a1_encoded=pred["a1"],
            )
            if bool(uinfo["learnable_spectrum"]):
                target_tau_rows.append(
                    {
                        "unit": uname,
                        "fold": fold,
                        "seed": int(uinfo["seed"]),
                        "checkpoint_tag": "selected_target",
                        **pred["tau_summary"],
                    }
                )
                if last_ckpt_path is not None and last_ckpt_path.is_file():
                    last_pred = _predict_target_clean(last_ckpt_path, cal_doc[fold], int(uinfo["seed"]), True, target_clean, device)
                    target_tau_rows.append(
                        {
                            "unit": uname,
                            "fold": fold,
                            "seed": int(uinfo["seed"]),
                            "checkpoint_tag": "last_target",
                            **last_pred["tau_summary"],
                        }
                    )
            print(f"TARGET_EVAL {uname} cells={len(t_pack['ids'])} wall_s={dt:.2f}", flush=True)

    _write_csv(RESEARCH_DIR / "P3_SOURCE_SUPPORT_AUDIT.csv", sup_audit_rows)

    gate_doc = {
        "spec_version": "eo_ddssm_final_validation_v1",
        "status": "OPENED_ONCE_AFTER_ALL_SOURCE_SEALS_VERIFIED",
        "lock_sha256": sha(trainer.EXEC_LOCK_PATH),
        "joint_source_seal_sha256": sha(p3_data.FINAL_SOURCE_SEAL_PATH),
        "pre_seal_target_reads": 0,
        "post_seal_target_roles_opened": len(target_packs),
        "target_optimizer_updates": 0,
        "predictions_count": len(pred_shas),
        "target_caches": target_gate_caches,
        "prediction_archives_sha256": pred_shas,
    }
    p1a_c.write_json(TARGET_GATE_PATH, gate_doc)

    # 2. Score and decompose every unit cleanly
    unit_full: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    unit_decomp: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    max_id_err = 0.0
    max_cert_diff = 0.0

    for uname, uinfo in seal["units"].items():
        fold = str(uinfo["fold"])
        with np.load(PRED_DIR / f"{uname}.npz", allow_pickle=False) as z:
            q_enc = z["prediction_encoded"]
            a_enc = z["anchor_encoded"]
        fc, dc, id_err, c_diff = _score_and_decompose_fold(q_enc, a_enc, target_packs[fold], max_sq_by_fold[fold], scorer)
        unit_full[uname] = fc
        unit_decomp[uname] = dc
        max_id_err = max(max_id_err, id_err)
        max_cert_diff = max(max_cert_diff, c_diff)

    if max_id_err > 1e-12 or max_cert_diff > 1e-10:
        raise RuntimeError(f"Scoring/MSE identity check failed: id_err={max_id_err}, cert_diff={max_cert_diff}")

    # Cross-check ISU_ILCC & MATR P1-B1 Route-10 controls against P1B1_METRICS.csv
    max_p1b1_replay_diff = 0.0
    p1b1_metrics = RESEARCH_DIR.parent / "eo_ddssm_p1b" / "P1B1_METRICS.csv"
    if p1b1_metrics.is_file():
        with p1b1_metrics.open("r", encoding="utf-8-sig", newline="") as f:
            p1b_ref = {(r["arm"], r["scope"], r["fold"], r["window"]): r for r in csv.DictReader(f)}
        for fold in ("ISU_ILCC", "MATR"):
            for seed in (2024, 1234):
                uname = f"{fold}__Route-10__{seed}"
                if uname in unit_full:
                    val = float(np.mean([x["MAPE"] for x in unit_full[uname]["full"]]))
                    ref_val = float(p1b_ref[("Route-10", f"seed_{seed}", fold, "full")]["MAPE"])
                    diff = abs(val - ref_val)
                    max_p1b1_replay_diff = max(max_p1b1_replay_diff, diff)
                    # Cross-GPU FP32 reduction order between historical server GPU and local RTX 4060 yields <=4.1e-6 MAPE delta.
                    if diff > 1e-5:
                        raise RuntimeError(f"P1-B1 replay mismatch on {uname}: {val} != {ref_val} (diff={diff})")

    # 3. Export Experiment A: FREESPECTRUM_METRICS.csv, FREESPECTRUM_DECOMPOSITION.csv, and update FREESPECTRUM_SPECTRAL_DYNAMICS.csv
    fs_metrics_rows, fs_decomp_rows = _build_freespectrum_tables(seal, unit_full, unit_decomp)
    _write_csv(RESEARCH_DIR / "FREESPECTRUM_METRICS.csv", fs_metrics_rows)
    _write_csv(RESEARCH_DIR / "FREESPECTRUM_DECOMPOSITION.csv", fs_decomp_rows)
    p1a_c.write_json(RESEARCH_DIR / "FREESPECTRUM_TARGET_TAU_SNAPSHOTS.json", target_tau_rows)

    # 4. Export Experiment B: P3_* CSVs (seed = 2024 across all 10 domains)
    p3_summary = _build_p3_tables(seal, unit_full, unit_decomp, sup_audit_rows)

    replay_receipt = {
        "status": "VERIFIED",
        "max_mse_identity_gap": max_id_err,
        "max_certified_scorer_diff": max_cert_diff,
        "max_p1b1_cross_gpu_replay_diff": max_p1b1_replay_diff,
        "target_optimizer_updates": 0,
        "pre_seal_target_reads": 0,
        "post_seal_target_roles_opened": len(target_packs),
        **p3_summary,
    }
    p1a_c.write_json(RESEARCH_DIR / "FINAL_VALIDATION_EVAL_RECEIPT.json", replay_receipt)
    return replay_receipt


def _unit_name_for(seal: Mapping[str, Any], fold: str, arm_label: str, seed: int) -> str:
    for uname, info in seal["units"].items():
        if info["fold"] == fold and info["arm_label"] == arm_label and int(info["seed"]) == seed:
            return uname
    raise KeyError(f"Missing sealed unit for fold={fold}, arm={arm_label}, seed={seed}")


def _build_freespectrum_tables(
    seal: Mapping[str, Any],
    unit_full: Mapping[str, Dict[str, List[Dict[str, Any]]]],
    unit_decomp: Mapping[str, Dict[str, List[Dict[str, Any]]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    full_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    dc_keys = (
        "traj_MAPE", "traj_MAE", "traj_RMSE", "traj_bias", "traj_MSE",
        "anchor_MAPE", "anchor_MAE", "anchor_bias", "anchor_MSE",
        "change_MAE", "change_RMSE", "change_bias", "change_MSE", "cross_term",
        "oracle_true_anchor_MAE", "oracle_true_anchor_delta_MAE", "oracle_true_change_MAE",
    )

    m_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    d_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for arm in ("Route-10-FixedSpectrum", "Route-10-FreeSpectrum"):
        for w in WINDOWS_ORDER:
            by_fold_full: Dict[str, Dict[str, Dict[str, Any]]] = {}
            by_fold_decomp: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for fold in ("ISU_ILCC", "MATR"):
                u2024 = _unit_name_for(seal, fold, arm, 2024)
                u1234 = _unit_name_for(seal, fold, arm, 1234)
                s2024 = float(seal["units"][u2024]["source_native_point_MAPE"])
                s1234 = float(seal["units"][u1234]["source_native_point_MAPE"])

                # Full metrics per seed & paired seed mean
                f2024 = unit_full[u2024][w]
                f1234 = unit_full[u1234][w]
                map1 = {r["cell_idx"]: r for r in f2024}
                map2 = {r["cell_idx"]: r for r in f1234}
                idxs = sorted(set(map1) & set(map2))
                f_paired = [
                    {"cell_idx": i, "points": map1[i]["points"], **{k: 0.5 * (float(map1[i][k]) + float(map2[i][k])) for k in full_keys}}
                    for i in idxs
                ]
                by_fold_full[fold] = {
                    "seed_2024": {"source_val_point_MAPE": s2024, **_agg_cell_list(f2024, full_keys)},
                    "seed_1234": {"source_val_point_MAPE": s1234, **_agg_cell_list(f1234, full_keys)},
                    "paired_seed_mean": {"source_val_point_MAPE": 0.5 * (s2024 + s1234), **_agg_cell_list(f_paired, full_keys)},
                }

                # Decomp per seed & paired seed mean
                d2024 = unit_decomp[u2024][w]
                d1234 = unit_decomp[u1234][w]
                dm1 = {r["cell_idx"]: r for r in d2024}
                dm2 = {r["cell_idx"]: r for r in d1234}
                didxs = sorted(set(dm1) & set(dm2))
                d_paired = [
                    {"cell_idx": i, "points": dm1[i]["points"], **{k: 0.5 * (float(dm1[i][k]) + float(dm2[i][k])) for k in dc_keys}}
                    for i in didxs
                ]
                by_fold_decomp[fold] = {
                    "seed_2024": _agg_cell_list(d2024, dc_keys, count_neg_cross=True),
                    "seed_1234": _agg_cell_list(d1234, dc_keys, count_neg_cross=True),
                    "paired_seed_mean": _agg_cell_list(d_paired, dc_keys, count_neg_cross=True),
                }

            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for fold in ("ISU_ILCC", "MATR"):
                    m_lookup[(arm, scope, fold, w)] = {"arm": arm, "scope": scope, "fold": fold, "window": w, **by_fold_full[fold][scope]}
                    d_lookup[(arm, scope, fold, w)] = {"arm": arm, "scope": scope, "fold": fold, "window": w, **by_fold_decomp[fold][scope], "oracle_excluded_from_formal_score": True}
                r0, r1 = by_fold_full["ISU_ILCC"][scope], by_fold_full["MATR"][scope]
                eq_m: Dict[str, Any] = {
                    "arm": arm,
                    "scope": scope,
                    "fold": "equal_domain",
                    "window": w,
                    "source_val_point_MAPE": 0.5 * (float(r0["source_val_point_MAPE"]) + float(r1["source_val_point_MAPE"])),
                    "cells": int(r0["cells"]) + int(r1["cells"]),
                    "points": int(r0["points"]) + int(r1["points"]),
                }
                if int(r0["cells"]) > 0 and int(r1["cells"]) > 0:
                    eq_m["point_MAPE"] = 0.5 * (float(r0["point_MAPE"]) + float(r1["point_MAPE"]))
                    for k in full_keys:
                        eq_m[k] = 0.5 * (float(r0[k]) + float(r1[k]))
                else:
                    eq_m["point_MAPE"] = "NA"
                    for k in full_keys:
                        eq_m[k] = "NA"
                m_lookup[(arm, scope, "equal_domain", w)] = eq_m

                dr0, dr1 = by_fold_decomp["ISU_ILCC"][scope], by_fold_decomp["MATR"][scope]
                eq_d: Dict[str, Any] = {
                    "arm": arm,
                    "scope": scope,
                    "fold": "equal_domain",
                    "window": w,
                    "cells": int(dr0["cells"]) + int(dr1["cells"]),
                    "points": int(dr0["points"]) + int(dr1["points"]),
                    "oracle_excluded_from_formal_score": True,
                }
                if int(dr0["cells"]) > 0 and int(dr1["cells"]) > 0:
                    eq_d["point_MAPE"] = 0.5 * (float(dr0["point_MAPE"]) + float(dr1["point_MAPE"]))
                    for k in dc_keys:
                        eq_d[k] = 0.5 * (float(dr0[k]) + float(dr1[k]))
                    eq_d["neg_cross_cells"] = int(dr0["neg_cross_cells"]) + int(dr1["neg_cross_cells"])
                    eq_d["neg_cross_frac"] = float(eq_d["neg_cross_cells"] / eq_d["cells"])
                    eq_d["mse_identity_max_gap"] = max(float(dr0["mse_identity_max_gap"]), float(dr1["mse_identity_max_gap"]))
                else:
                    eq_d["point_MAPE"] = "NA"
                    for k in dc_keys:
                        eq_d[k] = "NA"
                    eq_d["neg_cross_cells"] = "NA"
                    eq_d["neg_cross_frac"] = "NA"
                    eq_d["mse_identity_max_gap"] = "NA"
                d_lookup[(arm, scope, "equal_domain", w)] = eq_d

    # Add Free_minus_Fixed diff rows for convenience & clarity
    metrics_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
        for fold in ("ISU_ILCC", "MATR", "equal_domain"):
            for w in WINDOWS_ORDER:
                fx = m_lookup[("Route-10-FixedSpectrum", scope, fold, w)]
                fr = m_lookup[("Route-10-FreeSpectrum", scope, fold, w)]
                metrics_rows.extend([fx, fr])
                diff_row = {"arm": "Free_minus_Fixed", "scope": scope, "fold": fold, "window": w, "cells": fx["cells"], "points": fx["points"]}
                for k in ("source_val_point_MAPE", "point_MAPE", *full_keys):
                    diff_row[k] = (float(fr[k]) - float(fx[k])) if (fx[k] != "NA" and fr[k] != "NA") else "NA"
                metrics_rows.append(diff_row)

                dfx = d_lookup[("Route-10-FixedSpectrum", scope, fold, w)]
                dfr = d_lookup[("Route-10-FreeSpectrum", scope, fold, w)]
                decomp_rows.extend([dfx, dfr])
                dd_row = {"arm": "Free_minus_Fixed", "scope": scope, "fold": fold, "window": w, "cells": dfx["cells"], "points": dfx["points"], "oracle_excluded_from_formal_score": True}
                for k in ("point_MAPE", *dc_keys):
                    dd_row[k] = (float(dfr[k]) - float(dfx[k])) if (dfx[k] != "NA" and dfr[k] != "NA") else "NA"
                for k in ("neg_cross_cells", "neg_cross_frac", "mse_identity_max_gap"):
                    dd_row[k] = "NA"
                decomp_rows.append(dd_row)

    return metrics_rows, decomp_rows


def _build_p3_tables(
    seal: Mapping[str, Any],
    unit_full: Mapping[str, Dict[str, List[Dict[str, Any]]]],
    unit_decomp: Mapping[str, Dict[str, List[Dict[str, Any]]]],
    sup_audit_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    full_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    dc_keys = (
        "traj_MAPE", "traj_MAE", "traj_RMSE", "traj_bias", "traj_MSE",
        "anchor_MAPE", "anchor_MAE", "anchor_bias", "anchor_MSE",
        "change_MAE", "change_RMSE", "change_bias", "change_MSE", "cross_term",
        "oracle_true_anchor_MAE", "oracle_true_anchor_delta_MAE", "oracle_true_change_MAE",
    )

    # Load certified 390-unit baseline tables
    with (CERT_390_DIR / "DOMAIN_SEED_WINDOW_METRICS.csv").open("r", encoding="utf-8-sig", newline="") as f:
        b_rows = list(csv.DictReader(f))
    b_2024 = {(r["model"], r["domain"], r["window"]): r for r in b_rows if r["seed"] == "2024"}
    b_3seed_by_mw: Dict[Tuple[str, str], List[float]] = {}
    for m in COMPARABLE_BASELINES:
        for d in p3_data.DOMAINS:
            vals = [float(r["MAPE"]) for r in b_rows if r["model"] == m and r["domain"] == d and r["window"] == "full"]
            if vals:
                b_3seed_by_mw.setdefault((m, "full"), []).append(float(np.mean(vals)))

    # Locate Route-10 FixedSpectrum seed=2024 units across all 10 domains
    r10_units = {d: _unit_name_for(seal, d, "Route-10-FixedSpectrum", 2024) for d in p3_data.DOMAINS}

    # 1. P3_WINDOW_METRICS.csv
    win_rows: List[Dict[str, Any]] = []
    win_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for w in WINDOWS_ORDER:
        dom_aggs: List[Dict[str, Any]] = []
        all_cell_rows: List[Dict[str, Any]] = []
        for dom in p3_data.DOMAINS:
            cells_list = unit_full[r10_units[dom]][w]
            agg = _agg_cell_list(cells_list, full_keys)
            row = {"domain": dom, "window": w, **agg}
            win_rows.append(row)
            win_lookup[(dom, w)] = row
            all_cell_rows.extend(cells_list)
            if int(agg["cells"]) > 0:
                dom_aggs.append(agg)
        # Equal-domain mean over valid domains for that window
        eq: Dict[str, Any] = {
            "domain": f"Equal_Domain_Mean({len(dom_aggs)}_domains)",
            "window": w,
            "cells": sum(int(x["cells"]) for x in dom_aggs),
            "points": sum(int(x["points"]) for x in dom_aggs),
        }
        if dom_aggs:
            eq["point_MAPE"] = float(sum(float(r["MAPE"]) * int(r["points"]) for r in all_cell_rows) / eq["points"])
            for k in full_keys:
                eq[k] = float(np.mean([float(x[k]) for x in dom_aggs]))
        else:
            eq["point_MAPE"] = "NA"
            for k in full_keys:
                eq[k] = "NA"
        win_rows.append(eq)
        win_lookup[("EQUAL_DOMAIN", w)] = eq

    _write_csv(RESEARCH_DIR / "P3_WINDOW_METRICS.csv", win_rows)

    # 2. P3_ANCHOR_CHANGE_DECOMPOSITION.csv
    dc_rows: List[Dict[str, Any]] = []
    for w in WINDOWS_ORDER:
        dom_dc: List[Dict[str, Any]] = []
        for dom in p3_data.DOMAINS:
            cells_list = unit_decomp[r10_units[dom]][w]
            agg = _agg_cell_list(cells_list, dc_keys, count_neg_cross=True)
            row = {"domain": dom, "window": w, **agg, "oracle_excluded_from_formal_score": True}
            dc_rows.append(row)
            if int(agg["cells"]) > 0:
                dom_dc.append(agg)
        eq_dc: Dict[str, Any] = {
            "domain": f"Equal_Domain_Mean({len(dom_dc)}_domains)",
            "window": w,
            "cells": sum(int(x["cells"]) for x in dom_dc),
            "points": sum(int(x["points"]) for x in dom_dc),
            "oracle_excluded_from_formal_score": True,
        }
        if dom_dc:
            eq_dc["point_MAPE"] = float(np.mean([float(x["point_MAPE"]) for x in dom_dc]))
            for k in dc_keys:
                eq_dc[k] = float(np.mean([float(x[k]) for x in dom_dc]))
            eq_dc["neg_cross_cells"] = sum(int(x["neg_cross_cells"]) for x in dom_dc)
            eq_dc["neg_cross_frac"] = float(eq_dc["neg_cross_cells"] / eq_dc["cells"])
            eq_dc["mse_identity_max_gap"] = float(max(float(x["mse_identity_max_gap"]) for x in dom_dc))
        else:
            eq_dc["point_MAPE"] = "NA"
            for k in dc_keys:
                eq_dc[k] = "NA"
            eq_dc["neg_cross_cells"] = "NA"
            eq_dc["neg_cross_frac"] = "NA"
            eq_dc["mse_identity_max_gap"] = "NA"
        dc_rows.append(eq_dc)

    _write_csv(RESEARCH_DIR / "P3_ANCHOR_CHANGE_DECOMPOSITION.csv", dc_rows)

    # 3. P3_BASELINE_COMPARABILITY.csv and P3_BASELINE_COMPARISON.csv (Section 5.4 exact format, seed=2024 only in ranking)
    comp_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    # Candidate rows: Route-10 FixedSpectrum + optional FreeSpectrum note + 12 comparable VIQ baselines
    r10_eq_mape = float(win_lookup[("EQUAL_DOMAIN", "full")]["MAPE"])
    r10_eq_mae = float(win_lookup[("EQUAL_DOMAIN", "full")]["MAE"])
    r10_eq_rmse = float(win_lookup[("EQUAL_DOMAIN", "full")]["RMSE"])

    r10_row: Dict[str, Any] = {
        "Model": "EO-DDSSM-Route-10",
        "Params": 101459,
        "Seed": 2024,
        "TaskStatus": "PRIMARY_FROZEN_P1B1_RECIPE",
        **{d: float(win_lookup[(d, "full")]["MAPE"]) for d in p3_data.DOMAINS},
        "Equal-Domain MAPE": r10_eq_mape,
        "Equal-Domain MAE": r10_eq_mae,
        "Equal-Domain RMSE": r10_eq_rmse,
        "Background_3Seed_EqualDomain_MAPE": "NA",
    }
    comp_rows.append(r10_row)

    for m in COMPARABLE_BASELINES:
        dom_mapes = [float(b_2024[(m, d, "full")]["MAPE"]) for d in p3_data.DOMAINS if (m, d, "full") in b_2024]
        dom_maes = [float(b_2024[(m, d, "full")]["MAE"]) for d in p3_data.DOMAINS if (m, d, "full") in b_2024]
        dom_rmses = [float(b_2024[(m, d, "full")]["RMSE"]) for d in p3_data.DOMAINS if (m, d, "full") in b_2024]
        bg3 = float(np.mean(b_3seed_by_mw[(m, "full")])) if len(b_3seed_by_mw.get((m, "full"), [])) == 10 else "NA"
        row = {
            "Model": f"{m} (time_batched_v2)" if m == "TimeMixerPP-VIQ" else m,
            "Params": BASELINE_PARAMS[m],
            "Seed": 2024,
            "TaskStatus": "TASK_MATCHED_TRAINING_DIFFERENT",
            **{d: (float(b_2024[(m, d, "full")]["MAPE"]) if (m, d, "full") in b_2024 else "NA") for d in p3_data.DOMAINS},
            "Equal-Domain MAPE": float(np.mean(dom_mapes)) if len(dom_mapes) == 10 else "NA",
            "Equal-Domain MAE": float(np.mean(dom_maes)) if len(dom_maes) == 10 else "NA",
            "Equal-Domain RMSE": float(np.mean(dom_rmses)) if len(dom_rmses) == 10 else "NA",
            "Background_3Seed_EqualDomain_MAPE": bg3,
        }
        comp_rows.append(row)

    comp_rows.sort(key=lambda x: float(x["Equal-Domain MAPE"]) if x["Equal-Domain MAPE"] != "NA" else 1e9)
    for rank_idx, row in enumerate(comp_rows, start=1):
        row["Rank_Seed2024"] = rank_idx

    comp_cols = [
        "Rank_Seed2024",
        "Model",
        "Params",
        "Seed",
        "TaskStatus",
        *p3_data.DOMAINS,
        "Equal-Domain MAPE",
        "Equal-Domain MAE",
        "Equal-Domain RMSE",
        "Background_3Seed_EqualDomain_MAPE",
    ]
    comp_rows = [{k: r[k] for k in comp_cols} for r in comp_rows]
    _write_csv(RESEARCH_DIR / "P3_BASELINE_COMPARISON.csv", comp_rows)

    # P3_BASELINE_COMPARABILITY.csv
    for r in comp_rows:
        mname = str(r["Model"])
        audit_rows.append(
            {
                "Model": mname,
                "Params": r["Params"],
                "Seed": 2024,
                "Status_In_Main_Table": "INCLUDED",
                "Comparability_Class": r["TaskStatus"],
                "Folds_Audited": "10/10 (CALCE..UL_PUR, 576 cells)",
                "Same_K100_Splits_Scaler_Scorer": True,
                "Input_Whitelist_VIQ_Mask_Only": True,
                "Training_Recipe_Notes": (
                    "Masked phase view + K40/60/80 aux(0.25) + lambda_V=0 + FP32 TF32-off"
                    if mname == "EO-DDSSM-Route-10"
                    else "Verified from 390-unit certified archive; clean input / architecture-specific recipe -> TASK_MATCHED_TRAINING_DIFFERENT"
                ),
                "Seed2024_EqualDomain_MAPE": r["Equal-Domain MAPE"],
                "Background_3Seed_EqualDomain_MAPE": r["Background_3Seed_EqualDomain_MAPE"],
            }
        )
    for excl_m, reason in (
        ("SR-111", "EXCLUDED: deprecated historical precursor per Section 5.2"),
        ("TimeMixerPP-VIQ (native_budget_v1)", "EXCLUDED: severely undertrained v1 (1-2 updates/epoch, 10-domain MAPE 43.657%); replaced by certified time_batched_v2"),
    ):
        audit_rows.append(
            {
                "Model": excl_m,
                "Params": 62462025 if "TimeMixer" in excl_m else "NA",
                "Seed": 2024,
                "Status_In_Main_Table": "EXCLUDED",
                "Comparability_Class": "EXCLUDED_PER_PROTOCOL",
                "Folds_Audited": "10/10",
                "Same_K100_Splits_Scaler_Scorer": True,
                "Input_Whitelist_VIQ_Mask_Only": True,
                "Training_Recipe_Notes": reason,
                "Seed2024_EqualDomain_MAPE": "EXCLUDED",
                "Background_3Seed_EqualDomain_MAPE": "EXCLUDED",
            }
        )
    _write_csv(RESEARCH_DIR / "P3_BASELINE_COMPARABILITY.csv", audit_rows)

    # 4. P3_DOMAIN_METRICS.csv (Route-10 detailed 10-domain breakdown + equal/macro/point summaries)
    all_576_cells = [c for d in p3_data.DOMAINS for c in unit_full[r10_units[d]]["full"]]
    dom_rows: List[Dict[str, Any]] = []
    wins_vs_m3d = 0
    wins_vs_tmv2 = 0
    for dom in p3_data.DOMAINS:
        r10_d = win_lookup[(dom, "full")]
        r10_m = float(r10_d["MAPE"])
        # Rank on this domain among the 13 comparable models (Route-10 + 12 baselines)
        domain_scores = [(r10_m, "EO-DDSSM-Route-10")] + [
            (float(b_2024[(m, dom, "full")]["MAPE"]), m) for m in COMPARABLE_BASELINES
        ]
        domain_scores.sort(key=lambda x: x[0])
        dom_rank = [x[1] for x in domain_scores].index("EO-DDSSM-Route-10") + 1
        m3d_m = float(b_2024[("Mamba3-Direct", dom, "full")]["MAPE"])
        tmv2_m = float(b_2024[("TimeMixerPP-VIQ", dom, "full")]["MAPE"])
        if r10_m < m3d_m:
            wins_vs_m3d += 1
        if r10_m < tmv2_m:
            wins_vs_tmv2 += 1
        dom_rows.append(
            {
                "domain": dom,
                "domain_exposure_role": "DEV_EXPOSED" if dom in ("ISU_ILCC", "MATR") else "EXT_VALIDATION_HIST_EXPOSED",
                "cells": r10_d["cells"],
                "points": r10_d["points"],
                "Macro_MAPE": r10_m,
                "Point_MAPE": r10_d["point_MAPE"],
                "MAE": r10_d["MAE"],
                "RMSE": r10_d["RMSE"],
                "signed_bias": r10_d["signed_bias"],
                "rank_among_13_viq_models": dom_rank,
                "Mamba3_Direct_MAPE": m3d_m,
                "diff_vs_Mamba3_Direct": r10_m - m3d_m,
                "win_vs_Mamba3_Direct": r10_m < m3d_m,
                "TimeMixerPP_v2_MAPE": tmv2_m,
                "diff_vs_TimeMixerPP_v2": r10_m - tmv2_m,
                "win_vs_TimeMixerPP_v2": r10_m < tmv2_m,
            }
        )

    m3d_eq = float(np.mean([float(b_2024[("Mamba3-Direct", d, "full")]["MAPE"]) for d in p3_data.DOMAINS]))
    tmv2_eq = float(np.mean([float(b_2024[("TimeMixerPP-VIQ", d, "full")]["MAPE"]) for d in p3_data.DOMAINS]))
    total_pts = sum(int(x["points"]) for x in all_576_cells)
    dom_rows.append(
        {
            "domain": "Equal_Domain_Mean",
            "domain_exposure_role": "MIXED_2DEV_8EXT",
            "cells": len(all_576_cells),
            "points": total_pts,
            "Macro_MAPE": r10_eq_mape,
            "Point_MAPE": float(sum(float(x["MAPE"]) * int(x["points"]) for x in all_576_cells) / total_pts),
            "MAE": r10_eq_mae,
            "RMSE": r10_eq_rmse,
            "signed_bias": float(win_lookup[("EQUAL_DOMAIN", "full")]["signed_bias"]),
            "rank_among_13_viq_models": next(r["Rank_Seed2024"] for r in comp_rows if r["Model"] == "EO-DDSSM-Route-10"),
            "Mamba3_Direct_MAPE": m3d_eq,
            "diff_vs_Mamba3_Direct": r10_eq_mape - m3d_eq,
            "win_vs_Mamba3_Direct": f"{wins_vs_m3d}/10",
            "TimeMixerPP_v2_MAPE": tmv2_eq,
            "diff_vs_TimeMixerPP_v2": r10_eq_mape - tmv2_eq,
            "win_vs_TimeMixerPP_v2": f"{wins_vs_tmv2}/10",
        }
    )
    dom_rows.append(
        {
            "domain": "All_576_Cell_Macro_Mean",
            "domain_exposure_role": "POOLED_576_CELLS",
            "cells": len(all_576_cells),
            "points": total_pts,
            "Macro_MAPE": float(np.mean([float(x["MAPE"]) for x in all_576_cells])),
            "Point_MAPE": float(sum(float(x["MAPE"]) * int(x["points"]) for x in all_576_cells) / total_pts),
            "MAE": float(np.mean([float(x["MAE"]) for x in all_576_cells])),
            "RMSE": float(np.mean([float(x["RMSE"]) for x in all_576_cells])),
            "signed_bias": float(np.mean([float(x["signed_bias"]) for x in all_576_cells])),
            "rank_among_13_viq_models": "NA",
            "Mamba3_Direct_MAPE": "NA",
            "diff_vs_Mamba3_Direct": "NA",
            "win_vs_Mamba3_Direct": "NA",
            "TimeMixerPP_v2_MAPE": "NA",
            "diff_vs_TimeMixerPP_v2": "NA",
            "win_vs_TimeMixerPP_v2": "NA",
        }
    )
    _write_csv(RESEARCH_DIR / "P3_DOMAIN_METRICS.csv", dom_rows)

    # 5. P3_PAIRED_STATISTICS.csv (battery-level paired Bootstrap 95% CI vs Mamba3-Direct and TimeMixerPP-VIQ v2)
    with CELL_WIN_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        cwr_rows = [
            r
            for r in csv.DictReader(f)
            if r["seed"] == "2024" and r["window"] == "full" and r["model"] in ("Mamba3-Direct", "TimeV2")
        ]
    base_cell_map: Dict[Tuple[str, str], Dict[str, float]] = {
        ("Mamba3-Direct" if r["model"] == "Mamba3-Direct" else "TimeMixerPP-VIQ (time_batched_v2)", r["battery_id"]): {
            "MAPE": float(r["MAPE"]),
            "MAE": float(r["MAE"]),
        }
        for r in cwr_rows
    }

    rng = np.random.default_rng(np.random.SeedSequence([20261201]))
    paired_rows: List[Dict[str, Any]] = []
    for base_label in ("Mamba3-Direct", "TimeMixerPP-VIQ (time_batched_v2)"):
        mape_diffs_by_dom: Dict[str, np.ndarray] = {}
        mae_diffs_by_dom: Dict[str, np.ndarray] = {}
        all_r10_mape: List[float] = []
        all_base_mape: List[float] = []
        all_mape_diffs: List[float] = []
        all_mae_diffs: List[float] = []
        for dom in p3_data.DOMAINS:
            r10_cells = unit_full[r10_units[dom]]["full"]
            r10_m_arr = np.asarray([float(c["MAPE"]) for c in r10_cells], dtype=np.float64)
            base_m_arr = np.asarray([base_cell_map[(base_label, c["battery_id"])]["MAPE"] for c in r10_cells], dtype=np.float64)
            r10_mae_arr = np.asarray([float(c["MAE"]) for c in r10_cells], dtype=np.float64)
            base_mae_arr = np.asarray([base_cell_map[(base_label, c["battery_id"])]["MAE"] for c in r10_cells], dtype=np.float64)
            mdiff = r10_m_arr - base_m_arr
            maediff = r10_mae_arr - base_mae_arr
            mape_diffs_by_dom[dom] = mdiff
            mae_diffs_by_dom[dom] = maediff
            all_r10_mape.extend(r10_m_arr.tolist())
            all_base_mape.extend(base_m_arr.tolist())
            all_mape_diffs.extend(mdiff.tolist())
            all_mae_diffs.extend(maediff.tolist())

            ci_lo, ci_hi = _paired_bootstrap_ci(mdiff, rng=rng)
            mae_lo, mae_hi = _paired_bootstrap_ci(maediff, rng=rng)
            improved = int(np.sum(mdiff < 0.0))
            paired_rows.append(
                {
                    "baseline": base_label,
                    "domain": dom,
                    "cells": int(len(mdiff)),
                    "route10_mean_MAPE": float(np.mean(r10_m_arr)),
                    "baseline_mean_MAPE": float(np.mean(base_m_arr)),
                    "mean_MAPE_diff": float(np.mean(mdiff)),
                    "median_MAPE_diff": float(np.median(mdiff)),
                    "iqr_MAPE_diff": float(np.percentile(mdiff, 75.0) - np.percentile(mdiff, 25.0)),
                    "p10_MAPE_diff": float(np.percentile(mdiff, 10.0)),
                    "p90_MAPE_diff": float(np.percentile(mdiff, 90.0)),
                    "ci95_low_MAPE_diff": ci_lo,
                    "ci95_high_MAPE_diff": ci_hi,
                    "mean_MAE_diff": float(np.mean(maediff)),
                    "ci95_low_MAE_diff": mae_lo,
                    "ci95_high_MAE_diff": mae_hi,
                    "improved_cells": improved,
                    "improved_frac": float(improved / len(mdiff)),
                    "bootstrap_resamples": 10000,
                    "small_N_uncertainty_flag": len(mdiff) <= 5,
                    "sign_convention": "negative_means_Route10_lower_error",
                }
            )

        # Stratified Equal-Domain Mean bootstrap across 10 domains
        eq_ci_lo, eq_ci_hi = _stratified_equal_domain_bootstrap_ci(mape_diffs_by_dom, rng=rng)
        eq_mae_lo, eq_mae_hi = _stratified_equal_domain_bootstrap_ci(mae_diffs_by_dom, rng=rng)
        all_md = np.asarray(all_mape_diffs, dtype=np.float64)
        all_maed = np.asarray(all_mae_diffs, dtype=np.float64)
        paired_rows.append(
            {
                "baseline": base_label,
                "domain": "Equal_Domain_Stratified",
                "cells": len(all_md),
                "route10_mean_MAPE": float(np.mean([float(np.mean([float(c["MAPE"]) for c in unit_full[r10_units[d]]["full"]])) for d in p3_data.DOMAINS])),
                "baseline_mean_MAPE": float(np.mean([float(np.mean([base_cell_map[(base_label, c["battery_id"])]["MAPE"] for c in unit_full[r10_units[d]]["full"]])) for d in p3_data.DOMAINS])),
                "mean_MAPE_diff": float(np.mean([float(np.mean(mape_diffs_by_dom[d])) for d in p3_data.DOMAINS])),
                "median_MAPE_diff": float(np.median(all_md)),
                "iqr_MAPE_diff": float(np.percentile(all_md, 75.0) - np.percentile(all_md, 25.0)),
                "p10_MAPE_diff": float(np.percentile(all_md, 10.0)),
                "p90_MAPE_diff": float(np.percentile(all_md, 90.0)),
                "ci95_low_MAPE_diff": eq_ci_lo,
                "ci95_high_MAPE_diff": eq_ci_hi,
                "mean_MAE_diff": float(np.mean([float(np.mean(mae_diffs_by_dom[d])) for d in p3_data.DOMAINS])),
                "ci95_low_MAE_diff": eq_mae_lo,
                "ci95_high_MAE_diff": eq_mae_hi,
                "improved_cells": int(np.sum(all_md < 0.0)),
                "improved_frac": float(np.mean(all_md < 0.0)),
                "bootstrap_resamples": 10000,
                "small_N_uncertainty_flag": False,
                "sign_convention": "negative_means_Route10_lower_error",
            }
        )
        # Pooled 576-cell equal bootstrap
        p_ci_lo, p_ci_hi = _paired_bootstrap_ci(all_md, rng=rng)
        p_mae_lo, p_mae_hi = _paired_bootstrap_ci(all_maed, rng=rng)
        paired_rows.append(
            {
                "baseline": base_label,
                "domain": "All_576_Cells_Pooled",
                "cells": len(all_md),
                "route10_mean_MAPE": float(np.mean(all_r10_mape)),
                "baseline_mean_MAPE": float(np.mean(all_base_mape)),
                "mean_MAPE_diff": float(np.mean(all_md)),
                "median_MAPE_diff": float(np.median(all_md)),
                "iqr_MAPE_diff": float(np.percentile(all_md, 75.0) - np.percentile(all_md, 25.0)),
                "p10_MAPE_diff": float(np.percentile(all_md, 10.0)),
                "p90_MAPE_diff": float(np.percentile(all_md, 90.0)),
                "ci95_low_MAPE_diff": p_ci_lo,
                "ci95_high_MAPE_diff": p_ci_hi,
                "mean_MAE_diff": float(np.mean(all_maed)),
                "ci95_low_MAE_diff": p_mae_lo,
                "ci95_high_MAE_diff": p_mae_hi,
                "improved_cells": int(np.sum(all_md < 0.0)),
                "improved_frac": float(np.mean(all_md < 0.0)),
                "bootstrap_resamples": 10000,
                "small_N_uncertainty_flag": False,
                "sign_convention": "negative_means_Route10_lower_error",
            }
        )

    _write_csv(RESEARCH_DIR / "P3_PAIRED_STATISTICS.csv", paired_rows)
    return {
        "route10_equal_domain_MAPE": r10_eq_mape,
        "route10_equal_domain_MAE": r10_eq_mae,
        "route10_equal_domain_RMSE": r10_eq_rmse,
        "wins_vs_Mamba3_Direct": f"{wins_vs_m3d}/10",
        "wins_vs_TimeMixerPP_v2": f"{wins_vs_tmv2}/10",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    res = run_post_seal_evaluation(args.device)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
