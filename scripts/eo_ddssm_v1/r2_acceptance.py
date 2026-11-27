"""R2 rev3 acceptance, dynamic reference replay, runtime profiling, and diagnostics."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.eo_ddssm_v1 import observer_r2 as obs_mod
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from tests.test_eo_ddssm_v1_r2 import (
    EXPECTED_R1_COMMIT,
    independent_observer_cpu,
)

RESEARCH_DIR = ROOT / "research" / r1_mod.REPAIR_TAG


def _quantiles_abs(vals: np.ndarray) -> Dict[str, Any]:
    if vals.size == 0:
        return {"count": 0, "median": None, "p90": None}
    return {
        "count": int(vals.size),
        "median": float(np.quantile(vals, 0.50, method="linear")),
        "p90": float(np.quantile(vals, 0.90, method="linear")),
    }


def _safe_rel_diff(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    diff = np.abs(a - b)
    denom = np.maximum(np.abs(b), eps)
    return float(np.max(diff / denom)) if diff.size else 0.0


def verify_r1_lineage() -> Dict[str, Any]:
    """Authenticate R1 commit, receipts, caches, and code before running R2 checks."""
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    is_r1_anc = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", EXPECTED_R1_COMMIT, "HEAD"],
        check=False,
    ).returncode == 0
    if not is_r1_anc:
        raise RuntimeError(f"Expected R1 commit {EXPECTED_R1_COMMIT} is not ancestor of {head}")

    r1_acc = read(RESEARCH_DIR / "R1_ACCEPTANCE.json")
    r1_man = read(RESEARCH_DIR / "R1_CACHE_MANIFEST.json")
    r1_cal = read(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json")
    if r1_acc["status"] != "PASS" or r1_acc["target_reads"] != 0 or r1_acc["training_updates"] != 0:
        raise RuntimeError("R1 acceptance status invalid")

    for rel, digest in r1_acc["code_sha256"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError(f"R1 code sha256 mismatch: {rel}")
    for fname, digest in r1_acc["artifact_sha256"].items():
        if sha(RESEARCH_DIR / fname) != digest:
            raise ValueError(f"R1 artifact sha256 mismatch: {fname}")
    cache_shas: Dict[str, str] = {}
    for key, entry in r1_man["caches"].items():
        cpath = ROOT / entry["relative_cache_path"]
        actual = sha(cpath)
        if actual != entry["cache_sha256"]:
            raise ValueError(f"R1 cache sha256 mismatch for {key}")
        cache_shas[key] = actual

    return {
        "branch": branch,
        "head_commit": head,
        "r1_commit": EXPECTED_R1_COMMIT,
        "r1_commit_is_ancestor": is_r1_anc,
        "r1_acceptance_sha256": sha(RESEARCH_DIR / "R1_ACCEPTANCE.json"),
        "r1_source_calibration_sha256": sha(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json"),
        "r1_cache_schema_sha256": sha(RESEARCH_DIR / "R1_CACHE_SCHEMA.json"),
        "r1_cache_manifest_sha256": sha(RESEARCH_DIR / "R1_CACHE_MANIFEST.json"),
        "r1_reference_replay_sha256": sha(RESEARCH_DIR / "R1_REFERENCE_REPLAY.json"),
        "r1_report_sha256": sha(RESEARCH_DIR / "R1_REPORT_ZH.md"),
        "r1_cache_sha256": cache_shas,
        "r1_schema_version": r1_cal["schema_version"],
    }


def run_dynamic_replay_and_paired_checks(r1_man: Mapping[str, Any], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run real 8-view dynamic CPU replay, paired clean/masked check, and real-batch gradients."""
    replay_results: Dict[str, Any] = {}
    paired_invariance: Dict[str, Any] = {}
    grad_checks: Dict[str, Any] = {}
    diagnostics: Dict[str, Any] = {}

    float_fields = (
        "z_open", "z_ref_interp", "U_ref", "U_lookup",
        "z_prior", "z_closed", "delta_z", "V_prior",
        "innovation", "innovation_norm", "innovation_dynamic", "E_total",
    )
    bool_fields = (
        "U_ref_support", "init_feedback_mask", "dynamic_feedback_mask", "exposure_edge", "E_valid",
    )

    for fold in ("ISU_ILCC", "MATR"):
        cal = obs_mod.load_fold_calibration(fold)
        model = obs_mod.ElectrochemicalObserver(cal, init_seed=2024).to(device)
        clean_train_out = None
        masked_train_out = None

        for role in ("train", "val"):
            role_caches = {}
            role_outs = {}
            for view_mode in ("clean", "masked"):
                key = f"{fold}__{role}__{view_mode}"
                cache = r1_mod.load_cache(ROOT / r1_man["caches"][key]["relative_cache_path"])
                role_caches[view_mode] = cache
                fwd_in = obs_mod.extract_forward_inputs(cache, slice(0, 8), cutoff=100, device=device)
                with torch.no_grad():
                    out = model(fwd_in)
                role_outs[view_mode] = (fwd_in, out)

                cpu = independent_observer_cpu(
                    fwd_in,
                    out,
                    fick_r=model.fick_r.detach().cpu().numpy(),
                    sV=model.sV.detach().cpu().numpy(),
                )
                field_errs: Dict[str, Any] = {}
                for fkey in float_fields:
                    act = out[fkey].detach().cpu().numpy().astype(np.float64)
                    ref = cpu[fkey]
                    max_abs = float(np.max(np.abs(act - ref)))
                    max_rel = _safe_rel_diff(act, ref)
                    if not np.allclose(act, ref, atol=1e-5, rtol=1e-4):
                        raise AssertionError(f"Dynamic replay exceeded FP32 tolerance on {key}/{fkey}: max_abs={max_abs}")
                    field_errs[fkey] = {"max_abs": max_abs, "max_rel": max_rel, "ref_max_abs": float(np.max(np.abs(ref)))}

                bool_mismatches = {}
                for bkey in bool_fields:
                    mismatches = int(np.sum(out[bkey].detach().cpu().numpy() != cpu[bkey]))
                    if mismatches != 0:
                        raise AssertionError(f"Bool replay mismatch on {key}/{bkey}: {mismatches}")
                    bool_mismatches[bkey] = mismatches

                replay_results[key] = {
                    "cells": 8,
                    "device": str(device),
                    "dtype": "float32",
                    "atol": 1e-5,
                    "rtol": 1e-4,
                    "float_errors": field_errs,
                    "bool_mismatches": bool_mismatches,
                }

                if role == "train":
                    diag_key = f"{fold}__train__{view_mode}"
                    diagnostics[diag_key] = _compute_same_forward_diagnostics(
                        fwd_in, out, cache, slice(0, 8), view_mode=view_mode
                    )
                    if view_mode == "clean":
                        clean_train_out = (fwd_in, out)
                    else:
                        masked_train_out = (fwd_in, out)

            # Paired clean vs masked formal exposure support invariance
            ic, oc = role_outs["clean"]
            im, om = role_outs["masked"]
            ev_mis = int((ic["edge_valid"] != im["edge_valid"]).sum().item())
            ee_mis = int((oc["exposure_edge"] != om["exposure_edge"]).sum().item())
            eval_mis = int((oc["E_valid"] != om["E_valid"]).sum().item())
            edq_diff = float((oc["exposure_dq"] - om["exposure_dq"]).abs().max().item())
            if ev_mis or ee_mis or eval_mis or edq_diff != 0.0:
                raise AssertionError(f"Paired clean/masked invariance failed for {fold}/{role}")
            paired_invariance[f"{fold}__{role}"] = {
                "cells": 8,
                "edge_valid_mismatches": ev_mis,
                "exposure_edge_mismatches": ee_mis,
                "E_valid_mismatches": eval_mis,
                "exposure_dq_max_abs_diff": edq_diff,
            }

        # Real-batch backward gradient checks on train_masked B=8 (no optimizer.step!)
        mcache = r1_mod.load_cache(ROOT / r1_man["caches"][f"{fold}__train__masked"]["relative_cache_path"])
        fwd_m = obs_mod.extract_forward_inputs(mcache, slice(0, 8), cutoff=100, device=device)
        v_target = torch.from_numpy(np.ascontiguousarray(mcache["V_target"][:8])).to(device=device, dtype=torch.float32)
        v_mask = torch.from_numpy(np.ascontiguousarray(mcache["voltage_loss_mask"][:8])).to(device=device)

        grad_checks[fold] = {}
        for mode_name in ("v_prior_only", "state_and_exposure_only", "combined"):
            model.zero_grad(set_to_none=True)
            out_g = model(fwd_m)
            for t in (out_g["tau"], out_g["R"], out_g["G"]):
                t.retain_grad()
            v_loss = ((out_g["V_prior"][v_mask] - v_target[v_mask]) / 0.2).square().mean()
            st_loss = out_g["delta_z"].square().mean() + out_g["E_total"].mean()
            if mode_name == "v_prior_only":
                loss = v_loss
            elif mode_name == "state_and_exposure_only":
                loss = st_loss
            else:
                loss = v_loss + st_loss
            loss.backward()

            p_norms = {pname: float(p.grad.norm().item()) for pname, p in model.named_parameters() if p.grad is not None}
            gen_norms = {
                "tau": float(out_g["tau"].grad.norm().item()),
                "R_chg": float(out_g["R"].grad[:, 0].norm().item()),
                "R_dis": float(out_g["R"].grad[:, 1].norm().item()),
                "G_chg": float(out_g["G"].grad[:, 0].norm().item()),
                "G_dis": float(out_g["G"].grad[:, 1].norm().item()),
            }
            for k_n, v_n in {**p_norms, **gen_norms}.items():
                if not np.isfinite(v_n) or v_n <= 0.0:
                    raise AssertionError(f"{fold}/{mode_name}: invalid grad norm for {k_n}: {v_n}")
            grad_checks[fold][mode_name] = {
                "loss": float(loss.detach().item()),
                "voltage_loss_points": int(v_mask.sum().item()),
                "parameter_grad_norms": p_norms,
                "generated_param_grad_norms": gen_norms,
            }

        # Confirm clean vs masked pair exists
        assert clean_train_out is not None and masked_train_out is not None

    return (
        {"replay_8views": replay_results, "paired_clean_masked_exposure_invariance": paired_invariance},
        {"real_batch_gradients": grad_checks, "diagnostics": diagnostics},
    )


def _compute_same_forward_diagnostics(
    fwd_in: Mapping[str, torch.Tensor],
    out: Mapping[str, torch.Tensor],
    cache: Mapping[str, np.ndarray],
    sl: slice,
    *,
    view_mode: str,
) -> Dict[str, Any]:
    """Compute lightweight interface diagnostics & offline rev2-vs-rev3 comparison."""
    tau_np = out["tau"].detach().cpu().numpy()
    R_np = out["R"].detach().cpu().numpy()
    G_np = out["G"].detach().cpu().numpy()
    gamma_np = out["gamma"].detach().cpu().numpy()

    dz_np = out["delta_z"].detach().cpu().numpy()
    dz_norm = np.linalg.norm(dz_np, axis=-1)
    inn_np = out["innovation"].detach().cpu().numpy()
    init_m = out["init_feedback_mask"].detach().cpu().numpy()
    dyn_m = out["dynamic_feedback_mask"].detach().cpu().numpy()
    ev_t = fwd_in["edge_valid"]
    dq_t = fwd_in["dq"]

    # Offline deprecated rev2 exposure support on the SAME forward states & masks.
    dyn_t = out["dynamic_feedback_mask"]
    prev_dyn_t = torch.cat((torch.zeros_like(dyn_t[..., :1]), dyn_t[..., :-1]), dim=-1)
    rev2_edge = ev_t & dyn_t & prev_dyn_t
    prev_dz_t = torch.cat((torch.zeros_like(out["delta_z"][..., :1, :]), out["delta_z"][..., :-1, :]), dim=-2)
    term_t = 0.5 * (out["delta_z"].square() + prev_dz_t.square()) * dq_t.unsqueeze(-1)
    e_rev2 = torch.where(rev2_edge.unsqueeze(-1), term_t, torch.zeros_like(term_t)).sum(dim=-2)  # [B,K,2,5]
    dq_rev2 = torch.where(rev2_edge, dq_t, torch.zeros_like(dq_t)).sum()
    dq_rev3 = torch.where(out["exposure_edge"], dq_t, torch.zeros_like(dq_t)).sum()
    e_rev3 = out["E_total"]

    rev3_total = float(e_rev3.sum().item())
    rev2_total = float(e_rev2.sum().item())
    rev3_p0 = float(e_rev3[:, :, 0].sum().item())
    rev2_p0 = float(e_rev2[:, :, 0].sum().item())
    rev3_p1 = float(e_rev3[:, :, 1].sum().item())
    rev2_p1 = float(e_rev2[:, :, 1].sum().item())

    prior_v_metrics: Dict[str, Any] = {"valid_points": 0, "MAE_V": None, "RMSE_V": None}
    if view_mode == "masked":
        vm = torch.from_numpy(np.ascontiguousarray(cache["voltage_loss_mask"][sl])).to(out["V_prior"].device)
        vt = torch.from_numpy(np.ascontiguousarray(cache["V_target"][sl])).to(out["V_prior"].device)
        if int(vm.sum().item()) > 0:
            err = (out["V_prior"][vm] - vt[vm]).double()
            prior_v_metrics = {
                "valid_points": int(vm.sum().item()),
                "MAE_V": float(err.abs().mean().item()),
                "RMSE_V": float(torch.sqrt(err.square().mean()).item()),
            }

    return {
        "cells": int(tau_np.shape[0]),
        "param_ranges": {
            "tau_h": [float(tau_np.min()), float(tau_np.max())],
            "R_chg_Vh": [float(R_np[:, 0].min()), float(R_np[:, 0].max())],
            "R_dis_Vh": [float(R_np[:, 1].min()), float(R_np[:, 1].max())],
            "G_chg_V": [float(G_np[:, 0].min()), float(G_np[:, 0].max())],
            "G_dis_V": [float(G_np[:, 1].min()), float(G_np[:, 1].max())],
            "gamma": [float(gamma_np[0]), float(gamma_np[1])],
        },
        "feedback_stats_different_supports": {
            "init_feedback": {
                "abs_innovation_V": _quantiles_abs(np.abs(inn_np[init_m])),
                "delta_z_l2": _quantiles_abs(dz_norm[init_m]),
            },
            "dynamic_feedback": {
                "abs_innovation_V": _quantiles_abs(np.abs(inn_np[dyn_m])),
                "delta_z_l2": _quantiles_abs(dz_norm[dyn_m]),
            },
        },
        "E_valid_rate": float(out["E_valid"].float().mean().item()),
        "delta_z_l2_all_iq_valid": _quantiles_abs(dz_norm[fwd_in["iq_valid"].detach().cpu().numpy()]),
        "prior_voltage_diagnostic_untrained": prior_v_metrics,
        "offline_rev2_deprecated_vs_rev3_formal_same_state": {
            "rev3_exposure_edges": int(out["exposure_edge"].sum().item()),
            "rev2_deprecated_edges": int(rev2_edge.sum().item()),
            "rev3_exposure_dq_sum": float(dq_rev3.item()),
            "rev2_deprecated_dq_sum": float(dq_rev2.item()),
            "rev3_E_total_sum": rev3_total,
            "rev2_deprecated_E_total_sum": rev2_total,
            "diff_rev3_minus_rev2_total": rev3_total - rev2_total,
            "rel_diff_total": abs(rev3_total - rev2_total) / rev3_total if rev3_total > 0.0 else "NA",
            "diff_rev3_minus_rev2_phase0": rev3_p0 - rev2_p0,
            "rel_diff_phase0": abs(rev3_p0 - rev2_p0) / rev3_p0 if rev3_p0 > 0.0 else "NA",
            "diff_rev3_minus_rev2_phase1": rev3_p1 - rev2_p1,
            "rel_diff_phase1": abs(rev3_p1 - rev2_p1) / rev3_p1 if rev3_p1 > 0.0 else "NA",
        },
    }


def profile_runtime(r1_man: Mapping[str, Any]) -> Dict[str, Any]:
    """Profile FP32 B=1 and B=8 K=100 forward+backward on GPU (if available) and CPU."""
    cal = obs_mod.load_fold_calibration("ISU_ILCC")
    cache = r1_mod.load_cache(ROOT / r1_man["caches"]["ISU_ILCC__train__masked"]["relative_cache_path"])

    def _bench_device(dev: torch.device) -> Dict[str, Any]:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        model = obs_mod.ElectrochemicalObserver(cal, init_seed=2024).to(dev)
        rows: Dict[str, Any] = {}
        for bs in (1, 8):
            fwd_in = obs_mod.extract_forward_inputs(cache, slice(0, bs), cutoff=100, device=dev)
            v_target = torch.from_numpy(np.ascontiguousarray(cache["V_target"][:bs])).to(device=dev, dtype=torch.float32)
            v_mask = torch.from_numpy(np.ascontiguousarray(cache["voltage_loss_mask"][:bs])).to(device=dev)

            def _one_step() -> Tuple[float, float, float]:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                model.zero_grad(set_to_none=True)
                out = model(fwd_in)
                loss = ((out["V_prior"][v_mask] - v_target[v_mask]) / 0.2).square().mean() + out["E_total"].mean()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t1 = time.perf_counter()
                loss.backward()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t2 = time.perf_counter()
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite profile loss")
                return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0

            # Warmup
            _one_step()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            fwd_ms, bwd_ms, tot_ms = [], [], []
            for _ in range(3):
                fm, bm, tm = _one_step()
                fwd_ms.append(fm)
                bwd_ms.append(bm)
                tot_ms.append(tm)

            mem_info = {}
            if dev.type == "cuda":
                mem_info = {
                    "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 3),
                    "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved(dev) / (1024.0 * 1024.0), 3),
                }
            rows[f"B{bs}_K100"] = {
                "batch_size": bs,
                "cutoff": 100,
                "dtype": "float32",
                "warmup": 1,
                "repeats": 3,
                "forward_ms_mean": round(float(np.mean(fwd_ms)), 3),
                "backward_ms_mean": round(float(np.mean(bwd_ms)), 3),
                "total_ms_mean": round(float(np.mean(tot_ms)), 3),
                "total_ms_runs": [round(x, 3) for x in tot_ms],
                "oom": False,
                "finite": True,
                **mem_info,
            }
        return rows

    profile: Dict[str, Any] = {
        "schema_version": obs_mod.R2_SPEC_VERSION,
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "tf32_disabled_on_cuda": True,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": str(torch.version.cuda) if torch.cuda.is_available() else None,
        "devices": {"cpu": _bench_device(torch.device("cpu"))},
    }
    if torch.cuda.is_available():
        profile["devices"]["cuda"] = _bench_device(torch.device("cuda:0"))
    return profile


def build_model_spec(r1_lineage: Mapping[str, Any]) -> Dict[str, Any]:
    """Build R2_MODEL_SPEC.json summarizing exact module structure, bounds, and R3 TODOs."""
    cal_isu = obs_mod.load_fold_calibration("ISU_ILCC")
    m_sample = obs_mod.ElectrochemicalObserver(cal_isu, init_seed=2024)
    param_counts = {name: int(p.numel()) for name, p in m_sample.named_parameters()}
    return {
        "spec_version": obs_mod.R2_SPEC_VERSION,
        "status": "READY_FOR_R3_INTEGRATION",
        "r1_commit": r1_lineage["r1_commit"],
        "r1_schema_version": r1_lineage["r1_schema_version"],
        "exposure_rule": obs_mod.R2_EXPOSURE_RULE,
        "forward_allowlist": list(obs_mod.FORWARD_ALLOWLIST),
        "record_axis_keys": list(obs_mod.RECORD_AXIS_KEYS),
        "param_generator": {
            "input_dim": obs_mod.PARAM_GEN_DIM,
            "per_phase_order": [
                "calib_V_norm[16]",
                "calib_u[16]",
                "calib_mask[16]",
                "ref_common_mask.mean(-1)[1]",
                "ref_available[1]",
            ],
            "architecture": "Linear(100, 32) -> SiLU -> Linear(32, 5)",
            "outputs": ["tau (h)", "R_chg (V*h)", "R_dis (V*h)", "G_chg (V)", "G_dis (V)"],
            "init": {
                "seed": 2024,
                "fc2_weight_std": 1e-3,
                "fc2_bias": "tau=0.0 (midpoint log[tau_min, tau_max]); R/G=logit(0.1)",
                "mode_logits": "zeros(2, 5)",
                "gamma_logit": "logit(0.25) per phase",
            },
        },
        "fick_mu": list(obs_mod.FICK_MU),
        "fick_r": [round(float(x), 8) for x in m_sample.fick_r.tolist()],
        "trainable_parameters": {
            "total": int(sum(param_counts.values())),
            "by_tensor": param_counts,
        },
        "feedback_classification": {
            "init_feedback_mask": "feedback_mask & segment_start",
            "dynamic_feedback_mask": "feedback_mask & edge_valid",
            "innovation_dynamic": "where(dynamic_feedback_mask, innovation, 0)",
        },
        "r3_pending_todos_NOT_RUN": {
            "status": "NOT_RUN",
            "items": [
                "Four-arm M00/M10/M01/M11 integration with 64-dim record tokens and 2-layer 64-dim cross-record SSM (32+32).",
                "Single K100 Module 1 forward sliced to [:40], [:60], [:80] for joint multi-prefix loss without detach.",
                "Stratified descriptive voltage-supervision audit (fold/role/source dataset, charge/discharge, q quartiles, block storage length, 0.25V bins) on source batches.",
                "Per-arm masked voltage MAE/RMSE and 0.1*L_V vs main-SOH loss gradient norms at effective batch=32 / microbatch=8.",
            ],
        },
    }


def run_r2_acceptance() -> Dict[str, Any]:
    """Execute all R2 acceptance checks and emit the 4 sanitized JSON receipts."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    r1_lineage = verify_r1_lineage()
    r1_man = read(RESEARCH_DIR / "R1_CACHE_MANIFEST.json")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    replay_doc, grad_and_diag = run_dynamic_replay_and_paired_checks(r1_man, device)
    replay_doc["spec_version"] = obs_mod.R2_SPEC_VERSION
    replay_doc["status"] = "PASS"
    replay_doc["target_reads"] = 0
    replay_doc["training_updates"] = 0

    runtime_doc = profile_runtime(r1_man)
    model_spec = build_model_spec(r1_lineage)

    write(RESEARCH_DIR / "R2_MODEL_SPEC.json", model_spec)
    write(RESEARCH_DIR / "R2_REFERENCE_REPLAY.json", replay_doc)
    write(RESEARCH_DIR / "R2_RUNTIME_PROFILE.json", runtime_doc)

    r2_code_hashes = {
        "scripts/eo_ddssm_v1/observer_r2.py": sha(ROOT / "scripts/eo_ddssm_v1/observer_r2.py"),
        "scripts/eo_ddssm_v1/r2_acceptance.py": sha(ROOT / "scripts/eo_ddssm_v1/r2_acceptance.py"),
        "tests/test_eo_ddssm_v1_r2.py": sha(ROOT / "tests/test_eo_ddssm_v1_r2.py"),
    }

    acceptance_doc: Dict[str, Any] = {
        "status": "PASS",
        "stage": "R2_rev3",
        "spec_version": obs_mod.R2_SPEC_VERSION,
        "exposure_rule": obs_mod.R2_EXPOSURE_RULE,
        "training_updates": 0,
        "optimizer_updates": 0,
        "target_reads": 0,
        "target_scoring": 0,
        "source_selection_sealed": False,
        "r1_lineage": r1_lineage,
        "r2_code_sha256": r2_code_hashes,
        "artifact_sha256": {
            "R2_MODEL_SPEC.json": sha(RESEARCH_DIR / "R2_MODEL_SPEC.json"),
            "R2_REFERENCE_REPLAY.json": sha(RESEARCH_DIR / "R2_REFERENCE_REPLAY.json"),
            "R2_RUNTIME_PROFILE.json": sha(RESEARCH_DIR / "R2_RUNTIME_PROFILE.json"),
        },
        "real_batch_gradients": grad_and_diag["real_batch_gradients"],
        "diagnostics": grad_and_diag["diagnostics"],
        "paired_clean_masked_exposure_invariance": replay_doc["paired_clean_masked_exposure_invariance"],
        "r3_r4_status": {
            "r3_four_arm_integration": "NOT_RUN",
            "r3_stratified_supervision_diagnostics": "NOT_RUN",
            "r4_16unit_training_and_target_eval": "NOT_RUN",
        },
        "verification_commands": [
            "python -m scripts.eo_ddssm_v1.r2_acceptance",
            "python -m unittest tests/test_eo_ddssm_v1_r2.py -v",
        ],
    }
    write(RESEARCH_DIR / "R2_ACCEPTANCE.json", acceptance_doc)
    return acceptance_doc


def main() -> None:
    res = run_r2_acceptance()
    print(
        json.dumps(
            {
                "status": res["status"],
                "stage": res["stage"],
                "training_updates": res["training_updates"],
                "optimizer_updates": res["optimizer_updates"],
                "target_reads": res["target_reads"],
                "target_scoring": res["target_scoring"],
                "source_selection_sealed": res["source_selection_sealed"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
