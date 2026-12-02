"""Unified P1-B1-faithful source trainer, spectral/drift monitor, and joint source seal for Final Validation."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_final_validation import p3_data
from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write


RESEARCH_DIR = p3_data.RESEARCH_DIR
CACHE_DIR = p3_data.CACHE_DIR
FITS_DIR = CACHE_DIR / "fits"
EXEC_LOCK_PATH = RESEARCH_DIR / "FINAL_VALIDATION_EXECUTION_LOCK.json"
FREESPECTRUM_LOCK_PATH = RESEARCH_DIR / "FREESPECTRUM_SOURCE_LOCK.json"
SOURCE_SEAL_PATH = p3_data.FINAL_SOURCE_SEAL_PATH

FICK_MU_NP = np.asarray(obs_r2.FICK_MU, dtype=np.float64)
FICK_R_NP = np.square(FICK_MU_NP / FICK_MU_NP[0])


def _require_cuda(device_name: str) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for formal training")
    dev = torch.device(device_name)
    _ = torch.cuda.get_device_name(dev)
    return dev


def _capture_rng() -> Dict[str, Any]:
    out: Dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="NA")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return sha(path)


@torch.no_grad()
def evaluate_clean_with_dynamics(
    model: r_mod.P1BAsymmetricModel,
    clean_cache: Mapping[str, np.ndarray],
    role_pack: Mapping[str, np.ndarray],
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Run clean K100 inference + drift + observer/spectrum/state distribution diagnostics."""
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(clean_cache["q"].shape[0])
    head = model.core.head
    t_grid = r_mod.query_time_grid(head, cutoff=100, dtype=torch.float32).to(device)

    q_l, a_l, a0_l, a1_l, d_endog_l, d_swap_l = [], [], [], [], [], []
    tau_l, r_l, g_l, h0n_l, h1n_l = [], [], [], [], []
    gamma_vals: np.ndarray | None = None

    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(clean_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, return_diagnostics=True)
        obs_out = out["obs_out"]
        q_l.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_l.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        a0, a1 = out["a0"], out["a1"]
        h0, h1 = out["H0"], out["H1"]
        a0_l.append(a0.detach().cpu().numpy().astype(np.float32))
        a1_l.append(a1.detach().cpu().numpy().astype(np.float32))
        h0n_l.append(torch.linalg.vector_norm(h0, dim=-1).detach().cpu().numpy())
        h1n_l.append(torch.linalg.vector_norm(h1, dim=-1).detach().cpu().numpy())
        tau_l.append(obs_out["tau"].detach().cpu().numpy())
        r_l.append(obs_out["R"].detach().cpu().numpy())
        g_l.append(obs_out["G"].detach().cpu().numpy())
        if gamma_vals is None:
            gamma_vals = obs_out["gamma"].detach().cpu().numpy().astype(np.float64)
        d_endog = r_mod.head_delta_at_t(head, h0, a0, t_grid)
        d_swap = r_mod.head_delta_at_t(head, h0, a1, t_grid)
        d_endog_l.append(d_endog.detach().cpu().numpy().astype(np.float32))
        d_swap_l.append(d_swap.detach().cpu().numpy().astype(np.float32))

    q_enc = np.concatenate(q_l, axis=0)
    a_enc = np.concatenate(a_l, axis=0)
    a0_enc = np.concatenate(a0_l, axis=0)
    a1_enc = np.concatenate(a1_l, axis=0)
    d_endog_enc = np.concatenate(d_endog_l, axis=0)
    d_swap_enc = np.concatenate(d_swap_l, axis=0)
    taus = np.concatenate(tau_l, axis=0).astype(np.float64)
    r_vals = np.concatenate(r_l, axis=0).astype(np.float64)
    g_vals = np.concatenate(g_l, axis=0).astype(np.float64)
    h0_norms = np.concatenate(h0n_l, axis=0).astype(np.float64)
    h1_norms = np.concatenate(h1n_l, axis=0).astype(np.float64)
    assert gamma_vals is not None

    if not (np.isfinite(q_enc).all() and np.isfinite(a_enc).all() and np.isfinite(taus).all()):
        raise FloatingPointError("Nonfinite inference outputs or tau detected")

    # Certified scorer
    dense_enc = scorer.dense_from_queries(q_enc)
    agg_cert, _ = scorer.score(dense_enc, role_pack["target_encoded"], role_pack["score_mask"], role_pack["domains"], role_pack["ids"])
    cert_point_mape = float(agg_cert["full"]["point_MAPE"])
    cert_macro_mape = float(agg_cert["full"]["MAPE"])

    # Drift & anchor-change metrics on Native SOH
    a0_nat = (np.float32(0.8) + np.float32(0.2) * a0_enc).astype(np.float64)
    a1_nat = (np.float32(0.8) + np.float32(0.2) * a1_enc).astype(np.float64)
    a_hat_nat = (np.float32(0.8) + np.float32(0.2) * a_enc).astype(np.float64)
    a_true_nat = (np.float32(0.8) + np.float32(0.2) * role_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    a_valid = (role_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true_nat) & (a_true_nat > 0.01)

    q_mask = np.asarray(role_pack["query_loss_mask"], dtype=bool)
    sa_diff_nat = 0.2 * np.abs(d_endog_enc.astype(np.float64) - d_swap_enc.astype(np.float64))
    sa_valid = sa_diff_nat[q_mask]

    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * role_pack["target_encoded"].astype(np.float32)).astype(np.float64)
    base_mask = np.asarray(role_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    doms = np.asarray(role_pack["domains"], dtype=str)

    by_dom: Dict[str, List[Dict[str, float]]] = {}
    cell_rows: List[Dict[str, float]] = []
    for i in range(n):
        m = base_mask[i]
        if not (a_valid[i] and m.any()):
            continue
        y = native_y[i, m]
        yh = native_p[i, m]
        ea = float(a_hat_nat[i] - a_true_nat[i])
        ed = (yh - a_hat_nat[i]) - (y - a_true_nat[i])
        cb = float(np.mean(ed))
        rec = {
            "anchor_MAE": abs(ea),
            "anchor_bias": ea,
            "change_MAE": float(np.mean(np.abs(ed))),
            "change_bias": cb,
            "cross_term": float(2.0 * ea * cb),
        }
        cell_rows.append(rec)
        by_dom.setdefault(str(doms[i]), []).append(rec)

    dom_dec = {k: float(np.mean([np.mean([r[k] for r in rs]) for rs in by_dom.values()])) for k in ("anchor_MAE", "anchor_bias", "change_MAE", "change_bias", "cross_term")}
    cell_dec = {k: float(np.mean([r[k] for r in cell_rows])) for k in ("anchor_MAE", "anchor_bias", "change_MAE", "change_bias", "cross_term")}

    mu_t, r_spec_t = model.core.intra_encoder.observer.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
    mu_np = mu_t.detach().numpy().astype(np.float64)
    r_spec_np = r_spec_t.detach().numpy().astype(np.float64)
    delta_np = (
        model.core.intra_encoder.observer.spectrum_delta.detach().cpu().numpy().astype(np.float64)
        if model.learnable_spectrum
        else None
    )

    return {
        "queries": q_enc,
        "anchor": a_enc,
        "a0": a0_enc,
        "a1": a1_enc,
        "cert_point_MAPE": cert_point_mape,
        "cert_macro_MAPE": cert_macro_mape,
        "G_view_native": float(np.mean(np.abs(a0_nat - a1_nat))),
        "E0_native": float(np.mean(np.abs(a0_nat[a_valid] - a_true_nat[a_valid]))),
        "E1_native": float(np.mean(np.abs(a1_nat[a_valid] - a_true_nat[a_valid]))),
        "Sa_mean_native": float(np.mean(sa_valid)) if sa_valid.size else 0.0,
        "Sa_p95_native": float(np.percentile(sa_valid, 95.0)) if sa_valid.size else 0.0,
        "Sa_max_native": float(np.max(sa_valid)) if sa_valid.size else 0.0,
        "dom_anchor_MAE": dom_dec["anchor_MAE"],
        "dom_anchor_bias": dom_dec["anchor_bias"],
        "dom_change_MAE": dom_dec["change_MAE"],
        "dom_change_bias": dom_dec["change_bias"],
        "dom_cross_term": dom_dec["cross_term"],
        "cell_anchor_MAE": cell_dec["anchor_MAE"],
        "cell_anchor_bias": cell_dec["anchor_bias"],
        "cell_change_MAE": cell_dec["change_MAE"],
        "cell_change_bias": cell_dec["change_bias"],
        "cell_cross_term": cell_dec["cross_term"],
        "mu": mu_np.tolist(),
        "r_spec": r_spec_np.tolist(),
        "spectrum_delta": delta_np.tolist() if delta_np is not None else None,
        "mu_l2_shift": float(np.linalg.norm(mu_np - FICK_MU_NP)),
        "mu_max_shift": float(np.max(np.abs(mu_np - FICK_MU_NP))),
        "r_l2_shift": float(np.linalg.norm(r_spec_np - FICK_R_NP)),
        "r_max_shift": float(np.max(np.abs(r_spec_np - FICK_R_NP))),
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
        "H0_norm_mean": float(np.mean(h0_norms)),
        "H1_norm_mean": float(np.mean(h1_norms)),
    }


def _train_step_with_spectral_stats(
    model: r_mod.P1BAsymmetricModel,
    optimizer: torch.optim.AdamW,
    role_pack: Mapping[str, Any],
    masked_cache: Mapping[str, Any],
    batch_indices: Any,
    aux_cutoff: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact P1-B1 train step, additionally capturing spectrum_delta grad norm before clipping."""
    t_r3.configure_fp32_precision(device)
    idx = np.asarray(batch_indices, dtype=np.int64)
    denoms = t_r3.compute_effective_batch_denominators(role_pack, masked_cache, idx, aux_cutoff)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    model.reset_call_counters()

    totals = {k: 0.0 for k in ("L_Q100", "L_A100", "L_QK", "L_AK", "L_SOH", "L_V_unweighted", "L_aux_V", "L_total")}
    micro_slices = [idx[s : s + t_r3.MICROBATCH] for s in range(0, len(idx), t_r3.MICROBATCH)]

    for mb_idx in micro_slices:
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, "M10", mb_idx, cutoff=100, device=device)
        targets_mb = t_r3.extract_microbatch_targets(role_pack, masked_cache, mb_idx, aux_cutoff, device)
        enc = model.encode_views(fwd_in)
        main_out = model.forecast_from_views(enc, cutoff=100)
        aux_out = model.forecast_from_views(enc, cutoff=aux_cutoff)
        losses = r_mod.compute_p1b_microbatch_losses(main_out, aux_out, enc["V_prior"], targets_mb, denoms)
        losses["L_total"].backward()
        for k in totals:
            totals[k] += float(losses[k].detach().item())

    spec_grad_norm = 0.0
    if model.learnable_spectrum:
        sg = model.core.intra_encoder.observer.spectrum_delta.grad
        if sg is not None:
            spec_grad_norm = float(torch.linalg.vector_norm(sg.detach()).item())

    grad_norm_pre_clip = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item()
    )
    optimizer.step()
    return {
        "losses": totals,
        "denoms": denoms,
        "grad_norm_pre_clip": grad_norm_pre_clip,
        "spectrum_grad_norm_pre_clip": spec_grad_norm,
    }


def _spectral_snapshot_row(
    unit: Mapping[str, Any],
    update: int,
    dyn: Mapping[str, Any],
    *,
    spec_grad_mean: float = 0.0,
    spec_grad_max: float = 0.0,
    spec_grad_last: float = 0.0,
    spec_update_l2: float = 0.0,
    spec_cum_disp: float = 0.0,
    grad_clip_rate: float = 0.0,
    checkpoint_tag: str = "step",
) -> Dict[str, Any]:
    mu = dyn["mu"]
    r_s = dyn["r_spec"]
    delta = dyn["spectrum_delta"] if dyn["spectrum_delta"] is not None else [float("nan")] * 4
    return {
        "unit": unit["name"],
        "experiment": unit["experiment"],
        "fold": unit["fold"],
        "arm": unit["arm_label"],
        "seed": int(unit["seed"]),
        "checkpoint_tag": checkpoint_tag,
        "update": int(update),
        "cert_point_MAPE": dyn["cert_point_MAPE"],
        "cert_macro_MAPE": dyn["cert_macro_MAPE"],
        "mu_0": mu[0],
        "mu_1": mu[1],
        "mu_2": mu[2],
        "mu_3": mu[3],
        "mu_4": mu[4],
        "r_0": r_s[0],
        "r_1": r_s[1],
        "r_2": r_s[2],
        "r_3": r_s[3],
        "r_4": r_s[4],
        "delta_0": delta[0],
        "delta_1": delta[1],
        "delta_2": delta[2],
        "delta_3": delta[3],
        "mu_l2_shift_vs_fick": dyn["mu_l2_shift"],
        "mu_max_shift_vs_fick": dyn["mu_max_shift"],
        "r_l2_shift_vs_fick": dyn["r_l2_shift"],
        "r_max_shift_vs_fick": dyn["r_max_shift"],
        "spectrum_grad_norm_mean_100": spec_grad_mean,
        "spectrum_grad_norm_max_100": spec_grad_max,
        "spectrum_grad_norm_last": spec_grad_last,
        "spectrum_delta_update_l2_100": spec_update_l2,
        "spectrum_delta_cum_disp": spec_cum_disp,
        "tau_mean": dyn["tau_mean"],
        "tau_std": dyn["tau_std"],
        "tau_p10": dyn["tau_p10"],
        "tau_p50": dyn["tau_p50"],
        "tau_p90": dyn["tau_p90"],
        "tau_min": dyn["tau_min"],
        "tau_max": dyn["tau_max"],
        "R_chg_mean": dyn["R_chg_mean"],
        "R_dis_mean": dyn["R_dis_mean"],
        "G_chg_mean": dyn["G_chg_mean"],
        "G_dis_mean": dyn["G_dis_mean"],
        "gamma_chg": dyn["gamma_chg"],
        "gamma_dis": dyn["gamma_dis"],
        "H0_norm_mean": dyn["H0_norm_mean"],
        "H1_norm_mean": dyn["H1_norm_mean"],
        "G_view_native": dyn["G_view_native"],
        "E0_native": dyn["E0_native"],
        "E1_native": dyn["E1_native"],
        "Sa_mean_native": dyn["Sa_mean_native"],
        "Sa_p95_native": dyn["Sa_p95_native"],
        "Sa_max_native": dyn["Sa_max_native"],
        "dom_anchor_MAE": dyn["dom_anchor_MAE"],
        "dom_anchor_bias": dyn["dom_anchor_bias"],
        "dom_change_MAE": dyn["dom_change_MAE"],
        "dom_change_bias": dyn["dom_change_bias"],
        "dom_cross_term": dyn["dom_cross_term"],
        "grad_clip_rate_100": grad_clip_rate,
    }


def build_execution_lock() -> Dict[str, Any]:
    """Create FINAL_VALIDATION_EXECUTION_LOCK.json and FREESPECTRUM_SOURCE_LOCK.json (target_reads=0)."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    cal_doc = read(p3_data.P3_CALIBRATION_PATH)
    reuse_gates = p3_data.check_p1b1_reuse_gates()
    head, branch = p1a_c.git_head_and_branch()

    reused_units: List[Dict[str, Any]] = []
    new_units: List[Dict[str, Any]] = []

    # 1. Experiment A FreeSpectrum 4 new units + 4 reused FixedSpectrum controls
    for fold in ("ISU_ILCC", "MATR"):
        for seed in (2024, 1234):
            ctrl_name = f"{fold}__Route-10__{seed}"
            gate = reuse_gates[ctrl_name]
            if gate["status"] == "REUSE_APPROVED":
                reused_units.append(
                    {
                        "name": ctrl_name,
                        "experiment": "ExpA_Control_And_ExpB_Reuse" if seed == 2024 else "ExpA_Control",
                        "fold": fold,
                        "seed": seed,
                        "arm": "Route-10",
                        "arm_label": "Route-10-FixedSpectrum",
                        "learnable_spectrum": False,
                        "origin": "REUSED_P1B1",
                        "p1b1_unit_name": ctrl_name,
                        "reuse_gate": gate,
                    }
                )
            else:
                new_units.append(
                    {
                        "name": f"{fold}__Route-10-Retrain__{seed}",
                        "experiment": "ExpA_Control_Retrain" if seed == 1234 else "ExpA_And_ExpB_Retrain",
                        "fold": fold,
                        "seed": seed,
                        "arm": "Route-10",
                        "arm_label": "Route-10-FixedSpectrum",
                        "learnable_spectrum": False,
                        "origin": "NEW_FINAL_VALIDATION_TRAIN",
                        "reuse_rejected_reason": gate["reason"],
                    }
                )
            new_units.append(
                {
                    "name": f"{fold}__Route-10-FreeSpectrum__{seed}",
                    "experiment": "ExpA_FreeSpectrum",
                    "fold": fold,
                    "seed": seed,
                    "arm": "Route-10",
                    "arm_label": "Route-10-FreeSpectrum",
                    "learnable_spectrum": True,
                    "origin": "NEW_FINAL_VALIDATION_TRAIN",
                    "control": ctrl_name,
                }
            )

    # 2. Experiment B P3 8 new LODO folds (seed=2024)
    for fold in p3_data.DOMAINS:
        if fold in ("ISU_ILCC", "MATR"):
            continue
        new_units.append(
            {
                "name": f"{fold}__Route-10__2024",
                "experiment": "ExpB_P3_LODO",
                "fold": fold,
                "seed": 2024,
                "arm": "Route-10",
                "arm_label": "Route-10-FixedSpectrum",
                "learnable_spectrum": False,
                "origin": "NEW_FINAL_VALIDATION_TRAIN",
            }
        )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    code_files = [
        "scripts/eo_ddssm_v1/observer_r2.py",
        "scripts/eo_ddssm_v1/model_r3.py",
        "scripts/eo_ddssm_v1/training_r3.py",
        "scripts/eo_ddssm_p1b/router.py",
        "scripts/eo_ddssm_final_validation/p3_data.py",
        "scripts/eo_ddssm_final_validation/trainer.py",
    ]
    lock_doc = {
        "spec_version": "eo_ddssm_final_validation_v1",
        "status": "LOCKED_SOURCE_ONLY",
        "branch": branch,
        "head_commit": head,
        "hardware_policy": "Remote GPU server SSH timed out; executing formally on local CUDA GPU per fallback rule",
        "compute_device": gpu_name,
        "pre_seal_target_reads": 0,
        "target_optimizer_updates": 0,
        "lambda_V": 0.0,
        "parameter_count_fixed": 101459,
        "parameter_count_free": 101463,
        "training_contract": {
            "optimizer": "AdamW",
            **t_r3.ADAMW_KWARGS,
            "effective_batch": t_r3.EFFECTIVE_BATCH,
            "microbatch": t_r3.MICROBATCH,
            "precision": "FP32_TF32_OFF",
            "grad_clip": t_r3.GRAD_CLIP,
            "max_steps": t_r3.MAX_STEPS,
            "validate_every": t_r3.VALIDATE_EVERY,
            "early_stop_start": t_r3.EARLY_STOP_START,
            "early_stop_min_step": t_r3.EARLY_STOP_MIN_STEP,
            "early_stop_patience": t_r3.EARLY_STOP_PATIENCE,
            "fair_seed_salt": t_r3.FAIR_SEED_SALT,
            "aux_cutoffs": list(t_r3.AUX_CUTOFFS),
            "aux_weight": t_r3.AUX_WEIGHT,
            "selection_metric": "full_K100_native_point_weighted_MAPE",
            "exclude_update_0": True,
            "tie_tol": t_r3.SOURCE_TIE_TOL,
        },
        "source_calibration_sha256": sha(p3_data.P3_CALIBRATION_PATH),
        "units_new": new_units,
        "units_reused": reused_units,
        "new_units_count": len(new_units),
        "reused_units_count": len(reused_units),
        "code_sha256": {rel: sha(ROOT / rel) for rel in sorted(code_files)},
    }
    lock_sha = p1a_c.write_json(EXEC_LOCK_PATH, lock_doc)

    # Also keep FREESPECTRUM_SOURCE_LOCK.json cleanly synchronized
    fs_lock = {
        "status": "LOCKED_SOURCE_ONLY",
        "spec_version": "eo_ddssm_final_validation_freespectrum_v1",
        "branch_head": [head, branch],
        "compute_device": gpu_name,
        "folds": ["ISU_ILCC", "MATR"],
        "seeds": [2024, 1234],
        "units": [u for u in new_units if u["experiment"] == "ExpA_FreeSpectrum"],
        "fixed_controls": {k: v for k, v in reuse_gates.items()},
        "target_reads": 0,
        "parameter_count_fixed": 101459,
        "parameter_count_free": 101463,
        "training_contract": lock_doc["training_contract"],
        "parent_execution_lock_sha256": lock_sha,
    }
    p1a_c.write_json(FREESPECTRUM_LOCK_PATH, fs_lock)
    return {"status": "LOCKED", "lock_sha256": lock_sha, "new_units": len(new_units), "reused_units": len(reused_units), "gpu": gpu_name}


def train_unit(
    unit: Mapping[str, Any],
    *,
    lock_sha: str,
    cal: Mapping[str, Any],
    train_pack: Mapping[str, np.ndarray],
    val_pack: Mapping[str, np.ndarray],
    train_masked: Mapping[str, np.ndarray],
    val_clean: Mapping[str, np.ndarray],
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Train one formal unit under strict P1-B1 contract with atomic resume and full monitoring."""
    uname = str(unit["name"])
    seed = int(unit["seed"])
    learnable_spectrum = bool(unit["learnable_spectrum"])
    fit_dir = FITS_DIR / uname
    fit_dir.mkdir(parents=True, exist_ok=True)
    fit_path = fit_dir / "fit.json"
    resume_path = fit_dir / "resume.pt"
    selected_path = fit_dir / "selected.pt"
    last_path = fit_dir / "last.pt"
    preds_path = fit_dir / "source_predictions.npz"
    hist_path = fit_dir / "history.json"
    drift_path = fit_dir / "drift.json"
    spec_path = fit_dir / "spectral_dynamics.json"

    if fit_path.is_file():
        existing = read(fit_path)
        if (
            existing.get("status") == "COMPLETE"
            and existing.get("lock_sha256") == lock_sha
            and selected_path.is_file()
            and preds_path.is_file()
            and hist_path.is_file()
            and drift_path.is_file()
            and spec_path.is_file()
            and sha(selected_path) == existing["selected_checkpoint_sha256"]
            and sha(preds_path) == existing["source_predictions_sha256"]
            and sha(hist_path) == existing["history_sha256"]
            and sha(drift_path) == existing["drift_sha256"]
            and sha(spec_path) == existing["spectral_dynamics_sha256"]
        ):
            print(f"SKIP COMPLETE {uname} best_u={existing['best_update']} val_MAPE={existing['source_native_point_MAPE']:.6f}", flush=True)
            return existing
        raise RuntimeError(f"BLOCKED: existing fit.json for {uname} failed integrity check.")

    t_r3.configure_fp32_precision(device)
    model = r_mod.P1BAsymmetricModel(
        "Route-10", cal, seed=seed, learnable_spectrum=learnable_spectrum
    ).to(device=device, dtype=torch.float32)
    expected_params = r_mod.P1B_EXPECTED_PARAMS + (4 if learnable_spectrum else 0)
    if model.parameter_count() != expected_params:
        raise RuntimeError(f"Param count mismatch for {uname}: {model.parameter_count()} != {expected_params}")

    ctrl_model = r_mod.P1BAsymmetricModel("Route-11", cal, seed=seed)
    common_names = sorted(set(model.core.state_dict()) & set(ctrl_model.core.state_dict()))
    max_init_diff = max(
        float(torch.max(torch.abs(model.core.state_dict()[k].cpu() - ctrl_model.core.state_dict()[k].cpu())).item())
        for k in common_names
    )
    if max_init_diff != 0.0:
        raise RuntimeError(f"Init diff vs Route-11 for {uname}: {max_init_diff}")
    init_sha = p1a_c.model_state_sha256(model.core)

    optimizer = t_r3.build_optimizer(model)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    init_delta_vec = (
        model.core.intra_encoder.observer.spectrum_delta.detach().cpu().numpy().copy()
        if learnable_spectrum
        else np.zeros(4, dtype=np.float32)
    )
    prev_delta_vec = init_delta_vec.copy()

    start_update = 0
    best_score = float("inf")
    best_update = 0
    best_ckpt_name: str | None = None
    best_ckpt_sha: str | None = None
    no_improve_count = 0
    samples_seen = 0
    resume_count = 0
    train_sec_accum = 0.0
    val_sec_accum = 0.0
    io_sec_accum = 0.0
    step_ms_samples: List[float] = []
    intervals: List[Dict[str, Any]] = []
    drift_records: List[Dict[str, Any]] = []
    spectral_records: List[Dict[str, Any]] = []

    if resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("lock_sha256") != lock_sha or ckpt.get("unit") != dict(unit):
            raise RuntimeError(f"Resume identity mismatch for {uname}")
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        _restore_rng(ckpt["rng"])
        start_update = int(ckpt["update"])
        best_score = float(ckpt["best_score"])
        best_update = int(ckpt["best_update"])
        best_ckpt_name = ckpt["best_ckpt_name"]
        best_ckpt_sha = ckpt["best_ckpt_sha"]
        no_improve_count = int(ckpt["no_improve_count"])
        samples_seen = int(ckpt["samples_seen"])
        resume_count = int(ckpt["resume_count"]) + 1
        train_sec_accum = float(ckpt["train_sec_accum"])
        val_sec_accum = float(ckpt["val_sec_accum"])
        io_sec_accum = float(ckpt["io_sec_accum"])
        intervals = list(ckpt["intervals"])
        drift_records = list(ckpt["drift_records"])
        spectral_records = list(ckpt["spectral_records"])
        prev_delta_vec = np.asarray(ckpt.get("prev_delta_vec", init_delta_vec), dtype=np.float32)
        print(f"RESUME {uname} from_u={start_update} best_u={best_update} best_MAPE={best_score:.6f}", flush=True)
    else:
        tv0 = time.perf_counter()
        d0 = evaluate_clean_with_dynamics(model, val_clean, val_pack, scorer, device)
        val_sec_accum += time.perf_counter() - tv0
        drift_records.append(
            {
                "update": 0,
                "sa_metric_name": "Sa_10",
                **{k: d0[k] for k in ("G_view_native", "E0_native", "E1_native", "Sa_mean_native", "Sa_p95_native", "Sa_max_native", "dom_anchor_MAE", "dom_anchor_bias", "dom_change_MAE", "dom_change_bias", "dom_cross_term", "cell_anchor_MAE", "cell_anchor_bias", "cell_change_MAE", "cell_change_bias", "cell_cross_term", "cert_point_MAPE", "cert_macro_MAPE")},
                "last_grad_norm_pre_clip": 0.0,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_seconds": 0.0,
                "val_seconds": round(val_sec_accum, 3),
                "peak_allocated_mb": 0.0,
            }
        )
        spectral_records.append(_spectral_snapshot_row(unit, 0, d0, checkpoint_tag="init"))

    stop_requested = {"flag": False, "reason": ""}

    def _handle_sig(signum, _frame):
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    n_train = len(train_pack["ids"])
    batch_iter = t_r3.fair_batch_iterator(n_train, seed, start_update=start_update, effective_batch=t_r3.EFFECTIVE_BATCH)
    loss_win = np.zeros(5, dtype=np.float64)
    loss_win_n = 0
    spec_grad_win: List[float] = []
    grad_norm_win: List[float] = []
    stop_reason = "max_steps_4000"
    update = start_update

    def _save_resume(cur_u: int) -> None:
        nonlocal io_sec_accum
        t0 = time.perf_counter()
        p1a_c.atomic_torch_save(
            resume_path,
            {
                "lock_sha256": lock_sha,
                "unit": dict(unit),
                "update": int(cur_u),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": _capture_rng(),
                "best_score": float(best_score),
                "best_update": int(best_update),
                "best_ckpt_name": best_ckpt_name,
                "best_ckpt_sha": best_ckpt_sha,
                "no_improve_count": int(no_improve_count),
                "samples_seen": int(samples_seen),
                "resume_count": int(resume_count),
                "train_sec_accum": float(train_sec_accum),
                "val_sec_accum": float(val_sec_accum),
                "io_sec_accum": float(io_sec_accum),
                "intervals": intervals,
                "drift_records": drift_records,
                "spectral_records": spectral_records,
                "prev_delta_vec": prev_delta_vec.tolist(),
            },
        )
        io_sec_accum += time.perf_counter() - t0

    try:
        for update in range(start_update + 1, t_r3.MAX_STEPS + 1):
            batch_idx = next(batch_iter)
            aux_k = t_r3.aux_cutoff_for_update(update)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts0 = time.perf_counter()
            step_res = _train_step_with_spectral_stats(model, optimizer, train_pack, train_masked, batch_idx, aux_k, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - ts0
            train_sec_accum += dt_s
            step_ms_samples.append(dt_s * 1000.0)

            samples_seen += int(step_res["denoms"]["batch_size"])
            ls = step_res["losses"]
            loss_win += np.array([ls["L_Q100"], ls["L_A100"], ls["L_QK"], ls["L_AK"], ls["L_SOH"]], dtype=np.float64)
            loss_win_n += 1
            spec_grad_win.append(float(step_res["spectrum_grad_norm_pre_clip"]))
            grad_norm_win.append(float(step_res["grad_norm_pre_clip"]))

            if update % t_r3.VALIDATE_EVERY == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                vd = evaluate_clean_with_dynamics(model, val_clean, val_pack, scorer, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                val_sec_accum += time.perf_counter() - tv0

                mape = vd["cert_point_MAPE"]
                improved = (best_update == 0) or (mape < best_score - t_r3.SOURCE_TIE_TOL)
                if improved:
                    best_score = mape
                    best_update = int(update)
                    no_improve_count = 0
                else:
                    no_improve_count = 0 if update <= t_r3.EARLY_STOP_START else (no_improve_count + 1)

                should_stop = (update >= t_r3.EARLY_STOP_MIN_STEP) and (no_improve_count >= t_r3.EARLY_STOP_PATIENCE)
                if improved:
                    tio = time.perf_counter()
                    cand_name = f"best_u{update:04d}.pt"
                    cand_sha = p1a_c.atomic_torch_save(
                        fit_dir / cand_name,
                        {
                            "lock_sha256": lock_sha,
                            "unit": dict(unit),
                            "update": int(update),
                            "source_native_point_MAPE": float(best_score),
                            "model": model.core.state_dict(),
                        },
                    )
                    best_ckpt_name = cand_name
                    best_ckpt_sha = cand_sha
                    io_sec_accum += time.perf_counter() - tio

                cur_delta_vec = (
                    model.core.intra_encoder.observer.spectrum_delta.detach().cpu().numpy().copy()
                    if learnable_spectrum
                    else np.zeros(4, dtype=np.float32)
                )
                spec_update_l2 = float(np.linalg.norm(cur_delta_vec - prev_delta_vec))
                spec_cum_disp = float(np.linalg.norm(cur_delta_vec - init_delta_vec))
                prev_delta_vec = cur_delta_vec

                spec_grad_mean = float(np.mean(spec_grad_win)) if spec_grad_win else 0.0
                spec_grad_max = float(np.max(spec_grad_win)) if spec_grad_win else 0.0
                spec_grad_last = float(spec_grad_win[-1]) if spec_grad_win else 0.0
                clip_rate = float(np.mean([g > t_r3.GRAD_CLIP for g in grad_norm_win])) if grad_norm_win else 0.0
                spec_grad_win.clear()
                grad_norm_win.clear()

                mean_terms = (loss_win / max(loss_win_n, 1)).tolist()
                loss_win.fill(0.0)
                loss_win_n = 0
                alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
                cur_lr = float(optimizer.param_groups[0]["lr"])

                intervals.append(
                    {
                        "update": int(update),
                        "source_native_point_MAPE": mape,
                        "source_macro_MAPE": vd["cert_macro_MAPE"],
                        "best_update": int(best_update),
                        "best_source_native_point_MAPE": float(best_score),
                        "no_improve_count": int(no_improve_count),
                        "improved": bool(improved),
                        "samples": int(samples_seen),
                        "lr": cur_lr,
                        "last_grad_norm_pre_clip": float(step_res["grad_norm_pre_clip"]),
                        "grad_clip_rate_100": clip_rate,
                        "mean_loss_q100": float(mean_terms[0]),
                        "mean_loss_a100": float(mean_terms[1]),
                        "mean_loss_qk": float(mean_terms[2]),
                        "mean_loss_ak": float(mean_terms[3]),
                        "mean_loss_soh": float(mean_terms[4]),
                        "train_seconds": round(train_sec_accum, 3),
                        "val_seconds": round(val_sec_accum, 3),
                        "peak_allocated_mb": round(alloc_mb, 2),
                    }
                )
                drift_records.append(
                    {
                        "update": int(update),
                        "sa_metric_name": "Sa_10",
                        **{k: vd[k] for k in ("G_view_native", "E0_native", "E1_native", "Sa_mean_native", "Sa_p95_native", "Sa_max_native", "dom_anchor_MAE", "dom_anchor_bias", "dom_change_MAE", "dom_change_bias", "dom_cross_term", "cell_anchor_MAE", "cell_anchor_bias", "cell_change_MAE", "cell_change_bias", "cell_cross_term", "cert_point_MAPE", "cert_macro_MAPE")},
                        "last_grad_norm_pre_clip": float(step_res["grad_norm_pre_clip"]),
                        "lr": cur_lr,
                        "train_seconds": round(train_sec_accum, 3),
                    }
                )
                spectral_records.append(
                    _spectral_snapshot_row(
                        unit,
                        update,
                        vd,
                        spec_grad_mean=spec_grad_mean,
                        spec_grad_max=spec_grad_max,
                        spec_grad_last=spec_grad_last,
                        spec_update_l2=spec_update_l2,
                        spec_cum_disp=spec_cum_disp,
                        grad_clip_rate=clip_rate,
                        checkpoint_tag="step",
                    )
                )
                _save_resume(update)
                print(
                    f"UNIT {uname} u={update} val_MAPE={mape:.6f} best_u={best_update} best_MAPE={best_score:.6f} "
                    f"pat={no_improve_count} mu_shift={vd['mu_max_shift']:.5f} sg={spec_grad_mean:.3e} t_tr={train_sec_accum:.1f}s",
                    flush=True,
                )
                if should_stop:
                    stop_reason = "early_stop_patience_10_after_1500_min_2500"
                    break

            if stop_requested["flag"]:
                _save_resume(update)
                raise SystemExit(f"PAUSED_BOUNDARY:{uname}:update={update}:{stop_requested['reason']}")

        if best_ckpt_name is None or best_update <= 0:
            raise RuntimeError(f"No best checkpoint for {uname}")

        tio = time.perf_counter()
        last_sha = p1a_c.atomic_torch_save(
            last_path,
            {"lock_sha256": lock_sha, "unit": dict(unit), "update": int(update), "model": model.core.state_dict()},
        )
        sel_sha = p1a_c.atomic_copy(fit_dir / best_ckpt_name, selected_path)
        io_sec_accum += time.perf_counter() - tio

        # Evaluate last and selected checkpoints cleanly
        last_vd = evaluate_clean_with_dynamics(model, val_clean, val_pack, scorer, device)
        sel_obj = torch.load(selected_path, map_location=device, weights_only=False)
        model.core.load_state_dict(sel_obj["model"], strict=True)
        tv0 = time.perf_counter()
        sel_vd = evaluate_clean_with_dynamics(model, val_clean, val_pack, scorer, device)
        val_sec_accum += time.perf_counter() - tv0

        replay_diff = abs(float(sel_vd["cert_point_MAPE"]) - float(best_score))
        if replay_diff > 1e-10:
            raise RuntimeError(f"Replay diff {replay_diff} > 1e-10 for {uname}")

        sel_delta_disp = (
            float(np.linalg.norm(np.asarray(sel_vd["spectrum_delta"], dtype=np.float32) - init_delta_vec))
            if learnable_spectrum
            else 0.0
        )
        last_delta_disp = (
            float(np.linalg.norm(np.asarray(last_vd["spectrum_delta"], dtype=np.float32) - init_delta_vec))
            if learnable_spectrum
            else 0.0
        )
        spectral_records.append(_spectral_snapshot_row(unit, best_update, sel_vd, spec_cum_disp=sel_delta_disp, checkpoint_tag="selected_val"))
        spectral_records.append(_spectral_snapshot_row(unit, update, last_vd, spec_cum_disp=last_delta_disp, checkpoint_tag="last_val"))

        tio = time.perf_counter()
        preds_sha = p1a_c.atomic_npz_save(
            preds_path,
            queries=sel_vd["queries"],
            anchor=sel_vd["anchor"],
            a0=sel_vd["a0"],
            a1=sel_vd["a1"],
            ids=val_pack["ids"],
        )
        hist_sha = p1a_c.write_json(hist_path, intervals)
        drift_sha = p1a_c.write_json(drift_path, drift_records)
        spec_sha = p1a_c.write_json(spec_path, spectral_records)
        io_sec_accum += time.perf_counter() - tio

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        receipt = {
            "status": "COMPLETE",
            "spec_version": "eo_ddssm_final_validation_v1",
            "unit": dict(unit),
            "lock_sha256": lock_sha,
            "init_state_sha256": init_sha,
            "steps": int(update),
            "stop_reason": stop_reason,
            "samples": int(samples_seen),
            "parameters_trainable": model.parameter_count(),
            "best_update": int(best_update),
            "best_ckpt_name": best_ckpt_name,
            "selected_checkpoint_sha256": sel_sha,
            "last_checkpoint_sha256": last_sha,
            "source_native_point_MAPE": float(sel_vd["cert_point_MAPE"]),
            "source_macro_MAPE": float(sel_vd["cert_macro_MAPE"]),
            "source_replay_abs_diff": float(replay_diff),
            "source_predictions_sha256": preds_sha,
            "history_sha256": hist_sha,
            "drift_sha256": drift_sha,
            "spectral_dynamics_sha256": spec_sha,
            "selected_spectrum_snapshot": _spectral_snapshot_row(unit, best_update, sel_vd, spec_cum_disp=sel_delta_disp, checkpoint_tag="selected_val"),
            "last_spectrum_snapshot": _spectral_snapshot_row(unit, update, last_vd, spec_cum_disp=last_delta_disp, checkpoint_tag="last_val"),
            "resume_count": int(resume_count),
            "target_reads": 0,
            "timing": {
                "train_seconds": round(train_sec_accum, 4),
                "val_seconds": round(val_sec_accum, 4),
                "io_seconds": round(io_sec_accum, 4),
                "total_seconds": round(train_sec_accum + val_sec_accum + io_sec_accum, 4),
                "mean_step_ms": round(float(np.mean(step_ms_samples)), 3) if step_ms_samples else 0.0,
            },
            "gpu_memory": {
                "peak_allocated_mb": round(peak_alloc, 3),
                "peak_reserved_mb": round(peak_res, 3),
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            },
        }
        write(fit_path, receipt)
        print(
            f"COMPLETE {uname} steps={update} ({stop_reason}) best_u={best_update} "
            f"val_MAPE={receipt['source_native_point_MAPE']:.6f} total_s={receipt['timing']['total_seconds']:.1f}",
            flush=True,
        )
        return receipt
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def cmd_source(units_csv: str | None, device_name: str) -> None:
    lock = read(EXEC_LOCK_PATH)
    lock_sha = sha(EXEC_LOCK_PATH)
    cal_doc = read(p3_data.P3_CALIBRATION_PATH)["folds"]
    scorer = t_r3.load_certified_scorer()
    device = _require_cuda(device_name)

    planned = lock["units_new"]
    by_name = {u["name"]: u for u in planned}
    selected = [by_name[x.strip()] for x in units_csv.split(",") if x.strip()] if units_csv else planned

    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for u in selected:
        by_fold.setdefault(str(u["fold"]), []).append(u)

    for fold, fold_units in by_fold.items():
        cal = cal_doc[fold]
        train_pack = p3_data.load_or_build_fold_role_pack(fold, "train", include_physical=False)
        val_pack = p3_data.load_or_build_fold_role_pack(fold, "val", include_physical=False)
        train_masked = p3_data.load_p3_source_cache(fold, "train", "masked")
        val_clean = p3_data.load_p3_source_cache(fold, "val", "clean")
        for u in fold_units:
            train_unit(
                u,
                lock_sha=lock_sha,
                cal=cal,
                train_pack=train_pack,
                val_pack=val_pack,
                train_masked=train_masked,
                val_clean=val_clean,
                scorer=scorer,
                device=device,
            )
            torch.cuda.empty_cache()
        del train_pack, val_pack, train_masked, val_clean
        gc.collect()


def cmd_seal(device_name: str = "cuda:0") -> Dict[str, Any]:
    """Cryptographically seal all new and reused source selections before target evaluation."""
    lock = read(EXEC_LOCK_PATH)
    lock_sha = sha(EXEC_LOCK_PATH)
    cal_doc = read(p3_data.P3_CALIBRATION_PATH)["folds"]
    scorer = t_r3.load_certified_scorer()
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    val_packs = {fold: p3_data.load_or_build_fold_role_pack(fold, "val", include_physical=False) for fold in p3_data.DOMAINS}
    val_caches = {fold: p3_data.load_p3_source_cache(fold, "val", "clean") for fold in ("ISU_ILCC", "MATR")}

    sealed_units: Dict[str, Any] = {}
    fs_hist_rows: List[Dict[str, Any]] = []
    fs_spec_rows: List[Dict[str, Any]] = []
    p3_cost_rows: List[Dict[str, Any]] = []
    max_replay_diff = 0.0

    # Verify all reused P1-B1 controls
    for u in lock["units_reused"]:
        uname = u["name"]
        fold = u["fold"]
        p1b1_dir = p1b1.P1B1_FITS_DIR / u["p1b1_unit_name"]
        fit_rec = read(p1b1_dir / "fit.json")
        sel_sha = sha(p1b1_dir / "selected.pt")
        fit_sha = sha(p1b1_dir / "fit.json")
        sp_sha = sha(p1b1_dir / "source_predictions.npz")
        if (
            fit_rec.get("status") != "COMPLETE"
            or fit_rec.get("target_reads") != 0
            or sel_sha != u["reuse_gate"]["checkpoint_sha256"]
        ):
            raise RuntimeError(f"Reused unit integrity mismatch: {uname}")
        with np.load(p1b1_dir / "source_predictions.npz", allow_pickle=False) as sp:
            q_arr = sp["queries"]
        sc, _ = scorer.score(scorer.dense_from_queries(q_arr), val_packs[fold]["target_encoded"], val_packs[fold]["score_mask"], val_packs[fold]["domains"], val_packs[fold]["ids"])
        diff = abs(float(sc["full"]["point_MAPE"]) - float(fit_rec["source_native_point_MAPE"]))
        if diff > 1e-10:
            raise RuntimeError(f"Reused replay diff {diff} for {uname}")
        max_replay_diff = max(max_replay_diff, diff)
        sealed_units[uname] = {
            "origin": "REUSED_P1B1_ROUTE10",
            "p1b1_unit_name": u["p1b1_unit_name"],
            "experiment": u["experiment"],
            "fold": fold,
            "seed": int(u["seed"]),
            "arm_label": u["arm_label"],
            "learnable_spectrum": False,
            "checkpoint_sha256": sel_sha,
            "fit_receipt_sha256": fit_sha,
            "source_predictions_sha256": sp_sha,
            "best_update": int(fit_rec["best_update"]),
            "steps": int(fit_rec["steps"]),
            "stop_reason": fit_rec["stop_reason"],
            "source_native_point_MAPE": float(sc["full"]["point_MAPE"]),
            "source_macro_MAPE": float(sc["full"]["MAPE"]),
            "replay_diff": diff,
        }
        timing = fit_rec.get("timing", {})
        gpu_mem = fit_rec.get("gpu_memory", {})
        if int(u["seed"]) == 2024:
            p3_cost_rows.append(
                {
                    "unit": uname,
                    "origin": "REUSED_P1B1_ROUTE10",
                    "fold": fold,
                    "seed": int(u["seed"]),
                    "parameters": int(fit_rec["parameters_trainable"]),
                    "steps": int(fit_rec["steps"]),
                    "best_update": int(fit_rec["best_update"]),
                    "stop_reason": fit_rec["stop_reason"],
                    "source_val_point_MAPE": float(sc["full"]["point_MAPE"]),
                    "source_val_macro_MAPE": float(sc["full"]["MAPE"]),
                    "samples": int(fit_rec["samples"]),
                    "total_seconds": float(timing.get("total_seconds", 0.0)),
                    "mean_step_ms": float(timing.get("mean_step_ms", 0.0)),
                    "peak_allocated_mb": float(gpu_mem.get("peak_allocated_mb", 0.0)),
                    "gpu_name": gpu_mem.get("gpu_name", "NA"),
                }
            )
        # Export fixed control training history & val observer/tau snapshot for FreeSpectrum comparison
        if fold in ("ISU_ILCC", "MATR"):
            for hr in read(p1b1_dir / "history.json"):
                fs_hist_rows.append({"unit": uname, "fold": fold, "arm": "Route-10-FixedSpectrum", "seed": int(u["seed"]), "grad_clip_rate_100": "NA", **hr})
            ctrl_m = r_mod.P1BAsymmetricModel("Route-10", cal_doc[fold], seed=int(u["seed"]), learnable_spectrum=False).to(device=device, dtype=torch.float32)
            sel_obj = torch.load(p1b1_dir / "selected.pt", map_location=device, weights_only=False)
            ctrl_m.core.load_state_dict(sel_obj["model"], strict=True)
            ctrl_dyn = evaluate_clean_with_dynamics(ctrl_m, val_caches[fold], val_packs[fold], scorer, device)
            fs_spec_rows.append(_spectral_snapshot_row(u, int(fit_rec["best_update"]), ctrl_dyn, checkpoint_tag="fixed_control_selected_val"))

    # Verify all new formal units
    for u in lock["units_new"]:
        uname = u["name"]
        fold = u["fold"]
        fit_dir = FITS_DIR / uname
        fit_path = fit_dir / "fit.json"
        if not fit_path.is_file():
            raise FileNotFoundError(f"BLOCKED: missing fit receipt for {uname}")
        fit_rec = read(fit_path)
        if fit_rec.get("status") != "COMPLETE" or fit_rec.get("lock_sha256") != lock_sha or fit_rec.get("target_reads") != 0:
            raise RuntimeError(f"BLOCKED: invalid fit receipt for {uname}")
        sel_sha = sha(fit_dir / "selected.pt")
        last_sha = sha(fit_dir / "last.pt")
        sp_sha = sha(fit_dir / "source_predictions.npz")
        h_sha = sha(fit_dir / "history.json")
        d_sha = sha(fit_dir / "drift.json")
        s_sha = sha(fit_dir / "spectral_dynamics.json")
        if (
            sel_sha != fit_rec["selected_checkpoint_sha256"]
            or last_sha != fit_rec["last_checkpoint_sha256"]
            or sp_sha != fit_rec["source_predictions_sha256"]
            or h_sha != fit_rec["history_sha256"]
            or d_sha != fit_rec["drift_sha256"]
            or s_sha != fit_rec["spectral_dynamics_sha256"]
        ):
            raise RuntimeError(f"SHA mismatch in {uname}")

        with np.load(fit_dir / "source_predictions.npz", allow_pickle=False) as sp:
            q_arr = sp["queries"]
        sc, _ = scorer.score(scorer.dense_from_queries(q_arr), val_packs[fold]["target_encoded"], val_packs[fold]["score_mask"], val_packs[fold]["domains"], val_packs[fold]["ids"])
        diff = abs(float(sc["full"]["point_MAPE"]) - float(fit_rec["source_native_point_MAPE"]))
        if diff > 1e-10:
            raise RuntimeError(f"Source replay diff {diff} for {uname}")
        max_replay_diff = max(max_replay_diff, diff)

        sealed_units[uname] = {
            "origin": "NEW_FINAL_VALIDATION_TRAIN",
            "fit_dir": p3_data.sanitize_path_ref(fit_dir),
            "experiment": u["experiment"],
            "fold": fold,
            "seed": int(u["seed"]),
            "arm_label": u["arm_label"],
            "learnable_spectrum": bool(u["learnable_spectrum"]),
            "checkpoint_sha256": sel_sha,
            "last_checkpoint_sha256": last_sha,
            "fit_receipt_sha256": sha(fit_path),
            "source_predictions_sha256": sp_sha,
            "history_sha256": h_sha,
            "drift_sha256": d_sha,
            "spectral_dynamics_sha256": s_sha,
            "best_update": int(fit_rec["best_update"]),
            "steps": int(fit_rec["steps"]),
            "stop_reason": fit_rec["stop_reason"],
            "source_native_point_MAPE": float(sc["full"]["point_MAPE"]),
            "source_macro_MAPE": float(sc["full"]["MAPE"]),
            "replay_diff": diff,
        }
        if bool(u["learnable_spectrum"]):
            for hr in read(fit_dir / "history.json"):
                fs_hist_rows.append({"unit": uname, "fold": fold, "arm": "Route-10-FreeSpectrum", "seed": int(u["seed"]), **hr})
            fs_spec_rows.extend(read(fit_dir / "spectral_dynamics.json"))
        else:
            p3_cost_rows.append(
                {
                    "unit": uname,
                    "origin": "NEW_FINAL_VALIDATION_TRAIN",
                    "fold": fold,
                    "seed": int(u["seed"]),
                    "parameters": int(fit_rec["parameters_trainable"]),
                    "steps": int(fit_rec["steps"]),
                    "best_update": int(fit_rec["best_update"]),
                    "stop_reason": fit_rec["stop_reason"],
                    "source_val_point_MAPE": float(sc["full"]["point_MAPE"]),
                    "source_val_macro_MAPE": float(sc["full"]["MAPE"]),
                    "samples": int(fit_rec["samples"]),
                    "total_seconds": float(fit_rec["timing"]["total_seconds"]),
                    "mean_step_ms": float(fit_rec["timing"]["mean_step_ms"]),
                    "peak_allocated_mb": float(fit_rec["gpu_memory"]["peak_allocated_mb"]),
                    "gpu_name": fit_rec["gpu_memory"]["gpu_name"],
                }
            )

    p3_cost_rows.sort(key=lambda r: p3_data.DOMAINS.index(str(r["fold"])))
    fs_hist_sha = _write_csv(RESEARCH_DIR / "FREESPECTRUM_TRAINING_HISTORY.csv", fs_hist_rows)
    fs_spec_sha = _write_csv(RESEARCH_DIR / "FREESPECTRUM_SPECTRAL_DYNAMICS.csv", fs_spec_rows)
    p3_cost_sha = _write_csv(RESEARCH_DIR / "P3_TRAINING_COST.csv", p3_cost_rows)

    seal_doc = {
        "spec_version": "eo_ddssm_final_validation_v1",
        "status": "ALL_FINAL_VALIDATION_SOURCE_SELECTIONS_SEALED",
        "lock_sha256": lock_sha,
        "pre_seal_target_reads": 0,
        "target_optimizer_updates": 0,
        "units_total": len(sealed_units),
        "new_trained_units": len(lock["units_new"]),
        "reused_units": len(lock["units_reused"]),
        "max_independent_source_replay_diff": max_replay_diff,
        "csv_sha256": {
            "FREESPECTRUM_TRAINING_HISTORY.csv": fs_hist_sha,
            "FREESPECTRUM_SPECTRAL_DYNAMICS.csv": fs_spec_sha,
            "P3_TRAINING_COST.csv": p3_cost_sha,
        },
        "units": sealed_units,
    }
    seal_sha = p1a_c.write_json(SOURCE_SEAL_PATH, seal_doc)
    return {"status": seal_doc["status"], "seal_sha256": seal_sha, "units_total": len(sealed_units), "max_replay_diff": max_replay_diff, "pre_seal_target_reads": 0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("lock", "source", "seal"))
    parser.add_argument("--units", default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "lock":
        res = build_execution_lock()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "source":
        cmd_source(args.units, args.device)
    else:
        res = cmd_seal(args.device)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
