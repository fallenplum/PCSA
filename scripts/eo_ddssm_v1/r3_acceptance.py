"""EO-DDSSM V1 R3 rev2 engineering acceptance, four-loss gradient audit, runtime profiling, and coverage diagnostics."""
from __future__ import annotations

import copy
import csv
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from unittest import mock

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.voltage_state_mamba import source_data
from . import model_r3 as m_r3
from . import observer_r2 as obs_r2
from . import r1_pipeline as r1_mod
from . import run as legacy_run_mod
from . import training_r3 as t_r3

RESEARCH_DIR = ROOT / "research" / r1_mod.REPAIR_TAG
EXPECTED_R1_COMMIT = "b64690b4f06121dd66861060cddd336db4287341"
EXPECTED_R2_COMMIT = "cbf839f172a8313332ba41e96f8fa337044be46d"
EXPECTED_R2_ACCEPTANCE_SHA256 = "6a0ed42049e991170316e750b42c5c694df6e3023202d08f57568475a7e67283"

HARD_OBSERVER_PARAM_GROUPS = (
    "observer.param_fc1.weight",
    "observer.param_fc1.bias",
    "observer.param_fc2.weight",
    "observer.param_fc2.bias",
    "observer.mode_logits",
    "observer.gamma_logit",
)
HARD_GENERATED_PARAMS = ("tau", "R_chg", "R_dis", "G_chg", "G_dis")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def verify_lineage_and_data_contracts() -> Dict[str, Any]:
    """Authenticate R1/R2 commits, code/cache/calibration SHAs, source roles, and blocked prototype."""
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    for exp_name, commit in (("r1", EXPECTED_R1_COMMIT), ("r2", EXPECTED_R2_COMMIT)):
        rc = subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, head],
            check=False,
        ).returncode
        if rc != 0:
            raise RuntimeError(f"Expected {exp_name} commit {commit} is not an ancestor of {head}")

    # Verify legacy run.py remains explicitly BLOCKED.
    legacy_blocked = False
    try:
        legacy_run_mod.main()
    except RuntimeError as exc:
        legacy_blocked = "BLOCKED" in str(exc)
    if not legacy_blocked:
        raise RuntimeError("Legacy scripts/eo_ddssm_v1/run.py must remain BLOCKED")

    r1_acc = read(RESEARCH_DIR / "R1_ACCEPTANCE.json")
    r1_man = read(RESEARCH_DIR / "R1_CACHE_MANIFEST.json")
    r1_cal = read(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json")
    r2_acc = read(RESEARCH_DIR / "R2_ACCEPTANCE.json")

    if r1_acc["status"] != "PASS" or r2_acc["status"] != "PASS":
        raise RuntimeError("R1/R2 acceptance receipts must have status=PASS")
    if r1_acc["target_reads"] != 0 or r2_acc["target_reads"] != 0:
        raise RuntimeError("R1/R2 receipts have nonzero target_reads")

    for rel, digest in r1_acc["code_sha256"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError(f"R1 code sha256 mismatch: {rel}")
    for fname, digest in r1_acc["artifact_sha256"].items():
        if sha(RESEARCH_DIR / fname) != digest:
            raise ValueError(f"R1 artifact sha256 mismatch: {fname}")
    for rel, digest in r2_acc["r2_code_sha256"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError(f"R2 code sha256 mismatch: {rel}")
    for fname, digest in r2_acc["artifact_sha256"].items():
        if sha(RESEARCH_DIR / fname) != digest:
            raise ValueError(f"R2 artifact sha256 mismatch: {fname}")
    for rel, digest in r1_acc["identity_audit"]["dependencies_sha256"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError(f"Historical dependency sha256 mismatch: {rel}")

    scorer = t_r3.load_certified_scorer()
    scorer_sha = sha(Path(scorer.__file__))

    cache_shas: Dict[str, str] = {}
    for key, entry in r1_man["caches"].items():
        cpath = ROOT / entry["relative_cache_path"]
        actual = sha(cpath)
        if actual != entry["cache_sha256"]:
            raise ValueError(f"Cache sha256 mismatch for {key}")
        cache_shas[key] = actual

    source_role_identities: Dict[str, Any] = {}
    for fold in t_r3.FOLDS:
        for role in ("train", "val"):
            t_r3.verify_source_role_only(role)
            pack = source_data.load_role(fold, role, include_physical=False)
            ident = pack["identity"]
            cache_key = f"{fold}__{role}__masked"
            man_entry = r1_man["caches"][cache_key]
            if ident["archive_sha256"] != man_entry["source_role_archive_sha256"]:
                raise ValueError(f"Source archive sha256 mismatch for {fold}/{role}")
            if ident["point_mask_sha256"] != man_entry["point_mask_sha256"]:
                raise ValueError(f"Point mask sha256 mismatch for {fold}/{role}")
            if int(ident["cells"]) != int(t_r3.EXPECTED_ROLE_CELLS[(fold, role)]):
                raise ValueError(f"Cell count mismatch for {fold}/{role}")
            source_role_identities[f"{fold}__{role}"] = ident

    return {
        "branch": branch,
        "head_commit": head,
        "r1_commit": EXPECTED_R1_COMMIT,
        "r2_commit": EXPECTED_R2_COMMIT,
        "r1_acceptance_sha256": sha(RESEARCH_DIR / "R1_ACCEPTANCE.json"),
        "r1_cache_manifest_sha256": sha(RESEARCH_DIR / "R1_CACHE_MANIFEST.json"),
        "r1_cache_schema_sha256": sha(RESEARCH_DIR / "R1_CACHE_SCHEMA.json"),
        "r1_source_calibration_sha256": sha(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json"),
        "r1_reference_replay_sha256": sha(RESEARCH_DIR / "R1_REFERENCE_REPLAY.json"),
        "r2_acceptance_sha256": sha(RESEARCH_DIR / "R2_ACCEPTANCE.json"),
        "r2_model_spec_sha256": sha(RESEARCH_DIR / "R2_MODEL_SPEC.json"),
        "r2_runtime_profile_sha256": sha(RESEARCH_DIR / "R2_RUNTIME_PROFILE.json"),
        "scorer_sha256": scorer_sha,
        "legacy_prototype_run_blocked": legacy_blocked,
        "cache_sha256": cache_shas,
        "source_role_identities": source_role_identities,
        "schema_version": r1_cal["schema_version"],
    }


def build_model_spec(lineage: Mapping[str, Any]) -> Dict[str, Any]:
    """Assemble R3_MODEL_SPEC.json with full 4-arm breakdown, parameter matching ratio, and no-bypass audit."""
    cal_isu = obs_r2.load_fold_calibration("ISU_ILCC")
    cal_matr = obs_r2.load_fold_calibration("MATR")
    arms_isu = m_r3.build_four_arms(cal_isu, seed=2024)
    arms_matr = m_r3.build_four_arms(cal_matr, seed=2024)

    breakdowns = {arm: arms_isu[arm].parameter_breakdown() for arm in m_r3.ARMS}
    totals = {arm: breakdowns[arm]["total"] for arm in m_r3.ARMS}
    min_p, max_p = min(totals.values()), max(totals.values())
    rel_diff = float(max_p / min_p - 1.0)
    if rel_diff > 0.15:
        raise RuntimeError(f"BLOCKED: Effective parameter difference {rel_diff:.6f} exceeds 0.15 cap")

    # Verify MATR has identical parameter counts.
    totals_matr = {arm: arms_matr[arm].parameter_breakdown()["total"] for arm in m_r3.ARMS}
    if totals_matr != totals:
        raise RuntimeError(f"Fold parameter count mismatch: {totals_matr} != {totals}")

    return {
        "schema_version": m_r3.R3_SPEC_VERSION,
        "stage": "R3_rev2",
        "r1_commit": lineage["r1_commit"],
        "r2_commit": lineage["r2_commit"],
        "arms": {
            "M00": {"intra": "OrdinaryIntraRecordEncoder (32-dim selective ZOH SSM + causal V_prior)", "module2": "CrossRecordSSM (64-dim all dissipative)"},
            "M10": {"intra": "PhysicalIntraRecordEncoder (R2 ElectrochemicalObserver + 20->32->32)", "module2": "CrossRecordSSM (64-dim all dissipative)"},
            "M01": {"intra": "OrdinaryIntraRecordEncoder (32-dim selective ZOH SSM + causal V_prior)", "module2": "CrossRecordSSM (64-dim: 32 dissipative + 32 non-negative age, a_age=1)"},
            "M11": {"intra": "PhysicalIntraRecordEncoder (R2 ElectrochemicalObserver + 20->32->32)", "module2": "CrossRecordSSM (64-dim: 32 dissipative + 32 non-negative age, a_age=1)"},
        },
        "forward_allowlists": {
            "physical_M10_M11": list(obs_r2.FORWARD_ALLOWLIST),
            "ordinary_M00_M01": list(m_r3.ORDINARY_FORWARD_ALLOWLIST),
        },
        "physical_point_encoder_20d_inputs": list(m_r3.PHYSICAL_POINT_CHANNELS),
        "shared_20d_record_fields": list(m_r3.SHARED_RECORD_FIELDS),
        "record_token_projection": {
            "ordinary_input_dim": 478,
            "ordinary_layout": ["ordered_phase_pooling[458]", "shared_record_fields[20]"],
            "physical_input_dim": 488,
            "physical_layout": ["ordered_phase_pooling[458]", "shared_record_fields[20]", "log1p_E_total[10]"],
            "output_dim": 64,
        },
        "module2_spec": {
            "layers": 2,
            "width": 64,
            "missing_record_rule": "Set (a=1, b=0) before affine scan so hidden state carries across gaps; mask output y=0 after readout",
            "dual_dynamics_age_formula": "a_age=1, b_age = softplus(raw_B_age) * sigmoid(raw_delta_age) * softplus(age_gain_raw) / 100",
        },
        "future_readout_head": {
            "summary": "128-dim (layer2 masked mean [64] + true last_valid [64])",
            "anchor": "MLP(128 -> 64 -> 1, SiLU)",
            "query": "MLP(135 -> 64 -> 32 -> 1, SiLU); output = anchor + f(t) - f(0) with f(0) evaluated at true t=0",
        },
        "no_bypass_audit": {
            "physical_point_encoder_raw_viq_shortcut": False,
            "physical_point_encoder_strict_20d_module": True,
            "delta_z_read_only_at_point_entry": True,
            "observer_delta_z_and_E_total_unmodified": True,
            "shared_20d_capacity_coverage_retained": True,
            "direct_raw_or_calib_to_module2_or_head": False,
        },
        "parameter_counts": breakdowns,
        "parameter_matching": {
            "totals_by_arm": totals,
            "min_params": min_p,
            "max_params": max_p,
            "max_over_min_minus_1": rel_diff,
            "target_threshold": 0.10,
            "allowed_cap": 0.15,
            "within_target": rel_diff <= 0.10,
            "within_cap": rel_diff <= 0.15,
        },
    }


def run_gradient_and_intervention_audit(
    r1_man: Mapping[str, Any],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run Section 5.4 four-loss independent gradient audits & Section 5.4 path intervention on real batch 0."""
    audit_rows: List[Dict[str, Any]] = []
    summary_by_fold_arm: Dict[str, Any] = {}
    interventions: Dict[str, Any] = {}

    for fold in t_r3.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        train_pack = source_data.load_role(fold, "train", include_physical=False)
        masked_cache = r1_mod.load_cache(ROOT / r1_man["caches"][f"{fold}__train__masked"]["relative_cache_path"])
        first_batch = next(t_r3.fair_batch_iterator(len(train_pack["ids"]), 2024, start_update=0))
        aux_cutoff = t_r3.aux_cutoff_for_update(1)  # 40

        for arm in m_r3.ARMS:
            model = m_r3.EODDSSMModel(arm, cal, seed=2024).to(device)
            audit = t_r3.audit_four_loss_gradients(
                model,
                train_pack,
                masked_cache,
                first_batch,
                aux_cutoff,
                device,
                microbatch=t_r3.MICROBATCH,
            )

            sup = audit["support_counts"]
            hard_gate_ok = True
            for loss_kind in ("L_Q100", "L_SOH", "0.1L_V", "L_total"):
                for grp_name, info in audit["parameter_groups"][loss_kind].items():
                    if arm in m_r3.ORDINARY_ARMS and grp_name == "intra_v_head" and loss_kind in ("L_Q100", "L_SOH"):
                        # Ordinary v_head does NOT feed SOH losses.
                        status = "EXPECTED_ZERO_SOH_UNUSED" if (info["grad_norm"] == 0.0 and info["finite"]) else "FAIL"
                    elif arm in m_r3.PHYSICAL_ARMS and grp_name in HARD_OBSERVER_PARAM_GROUPS and loss_kind in ("L_Q100", "L_SOH"):
                        ok = info["finite"] and (not info["any_none"]) and info["grad_norm"] > 0.0
                        status = "PASS" if ok else "BLOCKED_ZERO_OR_NONFINITE"
                        if not ok:
                            hard_gate_ok = False
                    else:
                        ok = info["finite"] and (info["grad_norm"] > 0.0 if loss_kind != "0.1L_V" else True)
                        status = "PASS" if ok else "CHECK"

                    audit_rows.append(
                        {
                            "fold": fold,
                            "arm": arm,
                            "loss_kind": loss_kind,
                            "parameter_group": grp_name,
                            "kind": "parameter_group",
                            "grad_norm": info["grad_norm"],
                            "finite": info["finite"],
                            "none_flag": info["any_none"],
                            "q_den": sup["q_den"],
                            "a_den100": sup["a_den100"],
                            "a_denK": sup["a_denK"],
                            "v_den": sup["v_den"],
                            "dynamic_feedback_points": sup["dynamic_feedback_points"],
                            "init_feedback_points": sup["init_feedback_points"],
                            "status": status,
                        }
                    )

                if arm in m_r3.PHYSICAL_ARMS:
                    for gen_name, info in audit["generated_params"][loss_kind].items():
                        is_hard = gen_name in HARD_GENERATED_PARAMS and loss_kind in ("L_Q100", "L_SOH")
                        ok = info["finite"] and (info["grad_norm"] > 0.0 if is_hard else True)
                        status = "PASS" if ok else ("BLOCKED_ZERO_OR_NONFINITE" if is_hard else "CHECK")
                        if is_hard and not ok:
                            hard_gate_ok = False
                        audit_rows.append(
                            {
                                "fold": fold,
                                "arm": arm,
                                "loss_kind": loss_kind,
                                "parameter_group": f"generated.{gen_name}",
                                "kind": "generated_param",
                                "grad_norm": info["grad_norm"],
                                "finite": info["finite"],
                                "none_flag": False,
                                "q_den": sup["q_den"],
                                "a_den100": sup["a_den100"],
                                "a_denK": sup["a_denK"],
                                "v_den": sup["v_den"],
                                "dynamic_feedback_points": sup["dynamic_feedback_points"],
                                "init_feedback_points": sup["init_feedback_points"],
                                "status": status,
                            }
                        )
                    for sub_name, info in audit["phase_subgroups"][loss_kind].items():
                        is_hard = loss_kind in ("L_Q100", "L_SOH")
                        ok = info["finite"] and (not info["is_none"]) and (info["grad_norm"] > 0.0 if is_hard else True)
                        status = "PASS" if ok else ("BLOCKED_ZERO_OR_NONFINITE" if is_hard else "CHECK")
                        if is_hard and not ok:
                            hard_gate_ok = False
                        audit_rows.append(
                            {
                                "fold": fold,
                                "arm": arm,
                                "loss_kind": loss_kind,
                                "parameter_group": f"observer.{sub_name}",
                                "kind": "phase_subgroup",
                                "grad_norm": info["grad_norm"],
                                "finite": info["finite"],
                                "none_flag": info["is_none"],
                                "q_den": sup["q_den"],
                                "a_den100": sup["a_den100"],
                                "a_denK": sup["a_denK"],
                                "v_den": sup["v_den"],
                                "dynamic_feedback_points": sup["dynamic_feedback_points"],
                                "init_feedback_points": sup["init_feedback_points"],
                                "status": status,
                            }
                        )

            if arm in m_r3.PHYSICAL_ARMS and not hard_gate_ok:
                raise RuntimeError(f"BLOCKED: Physical observer gradient hard gate failed for {fold}/{arm}")

            summary_by_fold_arm[f"{fold}__{arm}"] = {
                "batch_size": int(len(first_batch)),
                "aux_cutoff": int(aux_cutoff),
                "support_counts": sup,
                "losses": audit["losses"],
                "v_prior_initial": audit["v_prior_initial"],
                "physical_observer_hard_gate": "PASS" if arm in m_r3.PHYSICAL_ARMS else "NA",
            }

            # Section 5.4 Forward Path Intervention for physical arms M10/M11 (zero updates).
            if arm in m_r3.PHYSICAL_ARMS:
                fwd_8 = m_r3.extract_arm_forward_inputs(masked_cache, arm, first_batch[:8], cutoff=100, device=device)
                fwd_8_copy = {k: v.clone() for k, v in fwd_8.items()}
                model.eval()
                with torch.no_grad():
                    out_orig = model(fwd_8, cutoff=100, zero_feedback_channels=False)
                    out_ctrl = model(fwd_8_copy, cutoff=100, zero_feedback_channels=False)
                    out_zero = model(fwd_8, cutoff=100, zero_feedback_channels=True)
                diff_zero = (out_orig["queries"] - out_zero["queries"]).abs()
                diff_ctrl = (out_orig["queries"] - out_ctrl["queries"]).abs()
                shared_diff = (out_orig["shared20"] - out_zero["shared20"]).abs().max().item()
                if shared_diff != 0.0:
                    raise RuntimeError("Forward path intervention mutated shared 20-dim record fields")
                interventions[f"{fold}__{arm}"] = {
                    "cells": 8,
                    "view": "train_masked",
                    "zeroed_channels": ["delta_z_read[5]", "innovation_dynamic/sV[1]", "log1p(E_total)[10]"],
                    "shared_20d_max_abs_diff": float(shared_diff),
                    "replay_control_max_abs_query_diff": float(diff_ctrl.max().item()),
                    "intervention_max_abs_query_diff": float(diff_zero.max().item()),
                    "intervention_mean_abs_query_diff": float(diff_zero.mean().item()),
                }

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del train_pack, masked_cache
        gc.collect()

    return audit_rows, {"batch_summary": summary_by_fold_arm, "path_interventions": interventions}


def run_runtime_and_engineering_updates(
    r1_man: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run Section 5.5 GPU timing + 8 ephemeral engineering updates + Section 5.6 val_clean replay."""
    units: Dict[str, Any] = {}
    updates_succeeded = 0
    updates_attempted = 0
    validation_replay: Dict[str, Any] = {}
    alt_seed_cutoff_checks: Dict[str, Any] = {}

    for fold in t_r3.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        train_pack = source_data.load_role(fold, "train", include_physical=False)
        val_pack = source_data.load_role(fold, "val", include_physical=False)
        train_masked = r1_mod.load_cache(ROOT / r1_man["caches"][f"{fold}__train__masked"]["relative_cache_path"])
        val_clean = r1_mod.load_cache(ROOT / r1_man["caches"][f"{fold}__val__clean"]["relative_cache_path"])

        batch32 = next(t_r3.fair_batch_iterator(len(train_pack["ids"]), 2024, start_update=0))

        for arm in m_r3.ARMS:
            unit_key = f"{fold}__{arm}"
            model = m_r3.EODDSSMModel(arm, cal, seed=2024).to(device)
            opt = t_r3.build_optimizer(model)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            # Warmup (1 run, no update)
            if arm in m_r3.PHYSICAL_ARMS:
                with mock.patch(
                    "scripts.eo_ddssm_v1.observer_r2.supported_median_curve_axis",
                    wraps=obs_r2.supported_median_curve_axis,
                ) as uref_spy:
                    t_r3.run_effective_batch_forward_backward(
                        model, train_pack, train_masked, batch32, 40, device, microbatch=8, measure_timing=True
                    )
                    warmup_uref_calls = int(uref_spy.call_count)
            else:
                t_r3.run_effective_batch_forward_backward(
                    model, train_pack, train_masked, batch32, 40, device, microbatch=8, measure_timing=True
                )
                warmup_uref_calls = 0

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            # 3 no-update timed repeats on full B=32 / micro=8, K=40, single Masked Module 1
            repeat_walls_ms: List[float] = []
            repeat_h2d_ms: List[float] = []
            repeat_comp_ms: List[float] = []
            last_call_counters = {}
            for _ in range(3):
                rep = t_r3.run_effective_batch_forward_backward(
                    model, train_pack, train_masked, batch32, 40, device, microbatch=8, measure_timing=True
                )
                if rep["module1_calls_per_microbatch"] != [1, 1, 1, 1]:
                    raise RuntimeError(f"Expected single Module 1 call per microbatch, got {rep['module1_calls_per_microbatch']}")
                if rep["call_counters"]["module2_calls"] != 8 or rep["call_counters"]["head_calls"] != 8:
                    raise RuntimeError(f"Unexpected Module 2 / Head calls: {rep['call_counters']}")
                repeat_walls_ms.append(rep["timing_sec"]["total_wall"] * 1000.0)
                repeat_h2d_ms.append(rep["timing_sec"]["h2d"] * 1000.0)
                repeat_comp_ms.append(rep["timing_sec"]["forward_backward"] * 1000.0)
                last_call_counters = rep["call_counters"]

            train_peak_alloc_mb = (
                torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            )
            train_peak_res_mb = (
                torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            )

            # Non-update consistency checks on K=60, K=80 (seed 2024) and seed=1234 (K=40)
            alt_checks = {}
            for k_alt in (60, 80):
                alt = t_r3.run_effective_batch_forward_backward(
                    model, train_pack, train_masked, batch32, k_alt, device, microbatch=8, measure_timing=True
                )
                alt_checks[f"seed2024_K{k_alt}"] = {
                    "wall_ms": round(alt["timing_sec"]["total_wall"] * 1000.0, 3),
                    "L_total": round(alt["losses"]["L_total"], 6),
                    "a_denK": alt["denoms"]["a_denK"],
                }

            model_1234 = m_r3.EODDSSMModel(arm, cal, seed=1234).to(device)
            batch32_1234 = next(t_r3.fair_batch_iterator(len(train_pack["ids"]), 1234, start_update=0))
            alt_1234 = t_r3.run_effective_batch_forward_backward(
                model_1234, train_pack, train_masked, batch32_1234, 40, device, microbatch=8, measure_timing=True
            )
            alt_checks["seed1234_K40"] = {
                "wall_ms": round(alt_1234["timing_sec"]["total_wall"] * 1000.0, 3),
                "L_total": round(alt_1234["losses"]["L_total"], 6),
            }
            del model_1234
            alt_seed_cutoff_checks[unit_key] = alt_checks

            # Execute 1 allowed ephemeral engineering AdamW update (seed 2024, K=40)
            updates_attempted += 1
            step_res = t_r3.run_single_engineering_update(
                model, opt, train_pack, train_masked, batch32, 40, device, microbatch=8
            )
            if not (np.isfinite(step_res["grad_norm_pre_clip"]) and np.isfinite(step_res["param_delta_l2"]) and step_res["param_delta_l2"] > 0.0):
                raise RuntimeError(f"Engineering update failed for {unit_key}")
            updates_succeeded += 1

            # Clean K100 validation batched inference + certified scorer replay on updated ephemeral model
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            val_pred = t_r3.predict_val_clean(model, val_clean, device, microbatch=8)
            val_peak_alloc_mb = (
                torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            )
            val_score = t_r3.evaluate_val_clean_point_mape(val_pred["queries"], val_pack)
            if not val_score["finite"] or val_score["abs_diff"] > 1e-12:
                raise RuntimeError(f"Validation scorer mismatch for {unit_key}: {val_score}")

            validation_replay[unit_key] = {
                "model_state": "ephemeral_after_1_eng_step_discarded",
                "cells": val_pred["cells"],
                "val_wall_ms": round(val_pred["wall_sec"] * 1000.0, 3),
                "val_peak_alloc_mb": round(val_peak_alloc_mb, 3),
                "call_counters": val_pred["call_counters"],
                "points_scored": val_score["points"],
                "abs_diff_vs_manual": val_score["abs_diff"],
                "finite": val_score["finite"],
            }

            med_ms = float(np.median(repeat_walls_ms))
            clip_step_ms = step_res["clip_and_step_sec"] * 1000.0
            t_train_sec = (med_ms + clip_step_ms) / 1000.0
            v_val_sec = float(val_pred["wall_sec"])

            units[unit_key] = {
                "fold": fold,
                "arm": arm,
                "seed": 2024,
                "aux_cutoff": 40,
                "effective_batch": 32,
                "microbatch": 8,
                "no_update_repeats_ms": [round(x, 3) for x in repeat_walls_ms],
                "no_update_median_ms": round(med_ms, 3),
                "no_update_min_ms": round(min(repeat_walls_ms), 3),
                "no_update_max_ms": round(max(repeat_walls_ms), 3),
                "no_update_h2d_median_ms": round(float(np.median(repeat_h2d_ms)), 3),
                "no_update_compute_median_ms": round(float(np.median(repeat_comp_ms)), 3),
                "clip_and_step_ms": round(clip_step_ms, 3),
                "t_train_sec": round(t_train_sec, 6),
                "v_val_clean_sec": round(v_val_sec, 6),
                "train_peak_allocated_mb": round(train_peak_alloc_mb, 3),
                "train_peak_reserved_mb": round(train_peak_res_mb, 3),
                "masked_call_counters_per_step": {**last_call_counters, "dynamic_uref_calls": warmup_uref_calls},
                "clean_calls_during_train_step": 0,
                "ephemeral_update_check": {
                    "grad_norm_pre_clip": step_res["grad_norm_pre_clip"],
                    "param_delta_l2": step_res["param_delta_l2"],
                    "weights_retained": False,
                },
            }

            # Discard ephemeral weights completely
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del train_pack, val_pack, train_masked, val_clean
        gc.collect()

    # R4 Cost Scenarios: sum_{fold,arm} 2 * (n * t_train + floor(n/100) * v_fold_arm) / 3600 hours
    r4_scenarios: Dict[str, Any] = {}
    for n_steps in (2500, 4000):
        per_fold_arm = {}
        total_hours = 0.0
        for key, u in units.items():
            hrs = 2.0 * (n_steps * u["t_train_sec"] + (n_steps // 100) * u["v_val_clean_sec"]) / 3600.0
            per_fold_arm[key] = round(hrs, 4)
            total_hours += hrs
        r4_scenarios[f"n_{n_steps}"] = {
            "steps_per_unit": n_steps,
            "total_serial_hours_16_units": round(total_hours, 4),
            "by_fold_arm_hours_2_seeds": per_fold_arm,
        }

    return {
        "schema_version": m_r3.R3_SPEC_VERSION,
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda) if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": "float32",
        "tf32_enabled": False,
        "engineering_updates_attempted": updates_attempted,
        "engineering_updates_succeeded": updates_succeeded,
        "weights_discarded": True,
        "units": units,
        "non_update_alt_cutoff_and_seed_checks": alt_seed_cutoff_checks,
        "validation_contract_replay": validation_replay,
        "r4_cost_scenarios": {
            "formula": "sum_{fold,arm} 2 * (n * t_train + floor(n/100) * v_fold_arm) / 3600",
            "excludes": [
                "process/dataset initialization",
                "checkpoint serialization / disk flush",
                "thermal throttling under sustained multi-hour GPU load",
                "external CPU/GPU contention",
                "fault recovery / resume overhead",
            ],
            "note": "Conditional serial estimate assuming identical throughput on seeds 2024 and 1234; not a completion guarantee.",
            **r4_scenarios,
        },
    }


def _contiguous_true_run_lengths(mask_row: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (start, end_exclusive) contiguous True runs in a 1D bool array."""
    runs: List[Tuple[int, int]] = []
    n = len(mask_row)
    i = 0
    while i < n:
        if mask_row[i]:
            j = i + 1
            while j < n and mask_row[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def run_offline_supervision_coverage(r1_man: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run Section 6 offline stratified masked-voltage supervision diagnostics (zero forward/tuning)."""
    cov_rows: List[Dict[str, Any]] = []
    block_rows: List[Dict[str, Any]] = []
    manifest_reconciliation: Dict[str, Any] = {}

    for fold in t_r3.FOLDS:
        for role in ("train", "val"):
            t_r3.verify_source_role_only(role)
            pack = source_data.load_role(fold, role, include_physical=False)
            domains = np.asarray(pack["domains"]).astype(str)
            key = f"{fold}__{role}__masked"
            cache = r1_mod.load_cache(ROOT / r1_man["caches"][key]["relative_cache_path"])

            iq_valid = cache["iq_valid"]
            orig_v = cache["orig_v_valid"]
            held_v = cache["held_v_mask"]
            lookup_m = cache["lookup_mask"]
            vloss_m = cache["voltage_loss_mask"]
            v_target = cache["V_target"]
            q_arr = cache["q"]
            ref_avail = cache["ref_available"]
            ref_common = cache["ref_common_mask"]
            ref_grid_q = cache["ref_grid_q"]

            # Reconcile exact R1 manifest counts first
            exp_vloss = int(r1_man["caches"][key]["validation"]["voltage_loss_points"])
            exp_held = int(r1_man["caches"][key]["diagnostics"]["held_v_points"])
            act_vloss = int(vloss_m.sum())
            act_held = int(held_v.sum())
            if act_vloss != exp_vloss or act_held != exp_held:
                raise RuntimeError(f"Masked supervision count mismatch on {key}: ({act_vloss}/{act_held}) != ({exp_vloss}/{exp_held})")
            manifest_reconciliation[key] = {
                "cells": int(len(domains)),
                "held_v_points": act_held,
                "voltage_loss_mask_points": act_vloss,
                "overall_coverage_pct": float(100.0 * act_vloss / act_held) if act_held > 0 else None,
            }

            # Compute normalized lookup q bounds [q_min_64, q_max_64] per (cell, phase)
            b = len(domains)
            q_min64 = np.zeros((b, 2), dtype=np.float32)
            q_max64 = np.zeros((b, 2), dtype=np.float32)
            for bi in range(b):
                for s in range(2):
                    if ref_avail[bi, s]:
                        gs = ref_grid_q[bi, s][ref_common[bi, s]]
                        q_min64[bi, s] = float(gs.min())
                        q_max64[bi, s] = float(gs.max())

            # Table 1A: By (fold, role, domain_group, phase) overall & per-source-dataset
            domain_groups = [("ALL", np.ones(b, dtype=bool))] + [
                (d, domains == d) for d in sorted(set(domains.tolist()))
            ]
            for d_name, d_mask in domain_groups:
                for ph in (0, 1):
                    iq_c = int(iq_valid[d_mask, :, ph, :].sum())
                    ov_c = int(orig_v[d_mask, :, ph, :].sum())
                    hv_c = int(held_v[d_mask, :, ph, :].sum())
                    hov_c = int((held_v & orig_v)[d_mask, :, ph, :].sum())
                    vl_c = int(vloss_m[d_mask, :, ph, :].sum())
                    cov_rows.append(
                        {
                            "table": "by_domain_phase",
                            "fold": fold,
                            "role": role,
                            "source_dataset": d_name,
                            "phase": f"phase{ph}",
                            "stratum": "all_points",
                            "iq_valid_points": iq_c,
                            "orig_v_valid_points": ov_c,
                            "held_v_points": hv_c,
                            "held_orig_v_points": hov_c,
                            "voltage_loss_mask_points": vl_c,
                            "coverage_over_held_pct": round(100.0 * vl_c / hv_c, 4) if hv_c > 0 else "NA",
                        }
                    )

            # Table 1B & 1C & 1D per phase (no mixing into double-counted sums)
            for ph in (0, 1):
                hv_ph = held_v[:, :, ph, :]
                ov_ph = orig_v[:, :, ph, :]
                lm_ph = lookup_m[:, :, ph, :]
                vl_ph = vloss_m[:, :, ph, :]
                q_ph = q_arr[:, :, ph, :]
                vt_ph = v_target[:, :, ph, :]
                ra_ph = ref_avail[:, ph][:, None, None]
                qlo = q_min64[:, ph][:, None, None]
                qhi = q_max64[:, ph][:, None, None]

                # Lookup partition on held_v_points (mutually exclusive & exhaustive):
                cat_supported = hv_ph & ov_ph & lm_ph
                cat_outside = hv_ph & (~lm_ph) & ra_ph & ((q_ph < qlo) | (q_ph > qhi))
                cat_inside_gap = hv_ph & (~lm_ph) & ra_ph & (q_ph >= qlo) & (q_ph <= qhi)
                cat_no_ref = hv_ph & (~ra_ph)
                # Verify partition sums exactly to hv_ph.sum()
                if (
                    int(cat_supported.sum())
                    + int(cat_outside.sum())
                    + int(cat_inside_gap.sum())
                    + int(cat_no_ref.sum())
                    != int(hv_ph.sum())
                ):
                    raise RuntimeError(f"Held-point lookup partition mismatch on {key}/phase{ph}")

                for s_name, s_mask in (
                    ("lookup_supported", cat_supported),
                    ("outside_ref_range", cat_outside),
                    ("inside_ref_gap", cat_inside_gap),
                    ("ref_unavailable", cat_no_ref),
                ):
                    hv_c = int(s_mask.sum())
                    vl_c = int((s_mask & vl_ph).sum())
                    cov_rows.append(
                        {
                            "table": "held_lookup_partition",
                            "fold": fold,
                            "role": role,
                            "source_dataset": "ALL",
                            "phase": f"phase{ph}",
                            "stratum": s_name,
                            "iq_valid_points": int(s_mask.sum()),
                            "orig_v_valid_points": int((s_mask & ov_ph).sum()),
                            "held_v_points": hv_c,
                            "held_orig_v_points": int((s_mask & ov_ph).sum()),
                            "voltage_loss_mask_points": vl_c,
                            "coverage_over_held_pct": round(100.0 * vl_c / hv_c, 4) if hv_c > 0 else "NA",
                        }
                    )

                # Normalized lookup q quartiles on [0, 1]: [0,0.25), [0.25,0.50), [0.50,0.75), [0.75,1.0]
                denom_q = np.maximum(qhi - qlo, 1e-12)
                q_pos = np.clip((q_ph - qlo) / denom_q, 0.0, 1.0)
                hv_in_range = hv_ph & ra_ph & (q_ph >= qlo) & (q_ph <= qhi)
                quartiles = (
                    ("q_0.00_0.25", (q_pos >= 0.0) & (q_pos < 0.25)),
                    ("q_0.25_0.50", (q_pos >= 0.25) & (q_pos < 0.50)),
                    ("q_0.50_0.75", (q_pos >= 0.50) & (q_pos < 0.75)),
                    ("q_0.75_1.00", (q_pos >= 0.75) & (q_pos <= 1.0)),
                )
                for q_name, q_bin in quartiles:
                    in_q = hv_in_range & q_bin
                    hv_c = int(in_q.sum())
                    vl_c = int((in_q & vl_ph).sum())
                    cov_rows.append(
                        {
                            "table": "in_range_q_quartiles",
                            "fold": fold,
                            "role": role,
                            "source_dataset": "ALL",
                            "phase": f"phase{ph}",
                            "stratum": q_name,
                            "iq_valid_points": hv_c,
                            "orig_v_valid_points": int((in_q & ov_ph).sum()),
                            "held_v_points": hv_c,
                            "held_orig_v_points": int((in_q & ov_ph).sum()),
                            "voltage_loss_mask_points": vl_c,
                            "coverage_over_held_pct": round(100.0 * vl_c / hv_c, 4) if hv_c > 0 else "NA",
                        }
                    )

                # 0.25 V voltage bins using V_target offline only
                v_bin_idx = np.floor(vt_ph / 0.25).astype(np.int64)
                valid_held = hv_ph & ov_ph
                invalid_held = hv_ph & (~ov_ph)
                unique_bins = sorted(set(v_bin_idx[valid_held].tolist()))
                for b_idx in unique_bins:
                    bm = valid_held & (v_bin_idx == b_idx)
                    hv_c = int(bm.sum())
                    vl_c = int((bm & vl_ph).sum())
                    lo_v, hi_v = 0.25 * b_idx, 0.25 * (b_idx + 1)
                    cov_rows.append(
                        {
                            "table": "voltage_0p25V_bins",
                            "fold": fold,
                            "role": role,
                            "source_dataset": "ALL",
                            "phase": f"phase{ph}",
                            "stratum": f"[{lo_v:.2f},{hi_v:.2f})V",
                            "iq_valid_points": hv_c,
                            "orig_v_valid_points": hv_c,
                            "held_v_points": hv_c,
                            "held_orig_v_points": hv_c,
                            "voltage_loss_mask_points": vl_c,
                            "coverage_over_held_pct": round(100.0 * vl_c / hv_c, 4) if hv_c > 0 else "NA",
                        }
                    )
                if invalid_held.any():
                    hv_c = int(invalid_held.sum())
                    cov_rows.append(
                        {
                            "table": "voltage_0p25V_bins",
                            "fold": fold,
                            "role": role,
                            "source_dataset": "ALL",
                            "phase": f"phase{ph}",
                            "stratum": "NA_orig_v_invalid",
                            "iq_valid_points": hv_c,
                            "orig_v_valid_points": 0,
                            "held_v_points": hv_c,
                            "held_orig_v_points": 0,
                            "voltage_loss_mask_points": 0,
                            "coverage_over_held_pct": 0.0,
                        }
                    )

                # Held block contiguous storage-length statistics
                length_bins: Dict[str, Dict[str, int]] = {}
                for bi in range(b):
                    for ki in range(100):
                        row_h = hv_ph[bi, ki]
                        if not row_h.any():
                            continue
                        row_vl = vl_ph[bi, ki]
                        row_ov = ov_ph[bi, ki]
                        for s_i, e_i in _contiguous_true_run_lengths(row_h):
                            L = e_i - s_i
                            if L <= 5:
                                l_bin = "01_05_pts"
                            elif L <= 15:
                                l_bin = "06_15_pts"
                            elif L <= 30:
                                l_bin = "16_30_pts"
                            elif L <= 60:
                                l_bin = "31_60_pts"
                            else:
                                l_bin = "61_150_pts"
                            st = length_bins.setdefault(
                                l_bin,
                                {"blocks": 0, "held_pts": 0, "orig_v_pts": 0, "sup_pts": 0, "zero_sup_blocks": 0},
                            )
                            sup_cnt = int(row_vl[s_i:e_i].sum())
                            st["blocks"] += 1
                            st["held_pts"] += L
                            st["orig_v_pts"] += int(row_ov[s_i:e_i].sum())
                            st["sup_pts"] += sup_cnt
                            if sup_cnt == 0:
                                st["zero_sup_blocks"] += 1
                for l_bin in sorted(length_bins):
                    st = length_bins[l_bin]
                    block_rows.append(
                        {
                            "fold": fold,
                            "role": role,
                            "phase": f"phase{ph}",
                            "storage_length_bin": l_bin,
                            "block_count": st["blocks"],
                            "held_v_points": st["held_pts"],
                            "orig_v_valid_points": st["orig_v_pts"],
                            "voltage_loss_mask_points": st["sup_pts"],
                            "zero_support_blocks": st["zero_sup_blocks"],
                            "coverage_over_held_pct": round(100.0 * st["sup_pts"] / st["held_pts"], 4) if st["held_pts"] > 0 else "NA",
                        }
                    )

            del pack, cache
            gc.collect()

    return cov_rows, block_rows, manifest_reconciliation


def run_r3_acceptance() -> Dict[str, Any]:
    """Execute complete R3 rev2 acceptance suite and emit all public R3 JSON/CSV receipts."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)

    lineage = verify_lineage_and_data_contracts()
    r1_man = read(RESEARCH_DIR / "R1_CACHE_MANIFEST.json")

    model_spec = build_model_spec(lineage)
    training_contract = t_r3.export_training_contract()

    grad_rows, grad_summary = run_gradient_and_intervention_audit(r1_man, device)
    runtime_doc = run_runtime_and_engineering_updates(r1_man, device)
    cov_rows, block_rows, cov_reconcile = run_offline_supervision_coverage(r1_man)

    write(RESEARCH_DIR / "R3_MODEL_SPEC.json", model_spec)
    write(RESEARCH_DIR / "R3_TRAINING_CONTRACT.json", training_contract)
    write(RESEARCH_DIR / "R3_RUNTIME_PROFILE.json", runtime_doc)
    _write_csv(RESEARCH_DIR / "R3_GRADIENT_AUDIT.csv", grad_rows)
    _write_csv(RESEARCH_DIR / "R3_SUPERVISION_COVERAGE.csv", cov_rows)
    _write_csv(RESEARCH_DIR / "R3_SUPERVISION_BLOCKS.csv", block_rows)

    r3_code_hashes = {
        "scripts/eo_ddssm_v1/model_r3.py": sha(ROOT / "scripts/eo_ddssm_v1/model_r3.py"),
        "scripts/eo_ddssm_v1/training_r3.py": sha(ROOT / "scripts/eo_ddssm_v1/training_r3.py"),
        "scripts/eo_ddssm_v1/r3_acceptance.py": sha(ROOT / "scripts/eo_ddssm_v1/r3_acceptance.py"),
        "tests/test_eo_ddssm_v1_r3.py": sha(ROOT / "tests/test_eo_ddssm_v1_r3.py"),
    }

    acceptance_doc: Dict[str, Any] = {
        "status": "PASS",
        "stage": "R3_rev2",
        "spec_version": m_r3.R3_SPEC_VERSION,
        "formal_training_allowed": False,
        "formal_training_units": 0,
        "R4": "NOT_RUN",
        "source_selection_sealed": False,
        "target_reads": 0,
        "target_scoring": 0,
        "engineering_updates_attempted": runtime_doc["engineering_updates_attempted"],
        "engineering_updates_succeeded": runtime_doc["engineering_updates_succeeded"],
        "ephemeral_weights_retained": False,
        "lineage": lineage,
        "r3_code_sha256": r3_code_hashes,
        "artifact_sha256": {
            "R3_MODEL_SPEC.json": sha(RESEARCH_DIR / "R3_MODEL_SPEC.json"),
            "R3_TRAINING_CONTRACT.json": sha(RESEARCH_DIR / "R3_TRAINING_CONTRACT.json"),
            "R3_RUNTIME_PROFILE.json": sha(RESEARCH_DIR / "R3_RUNTIME_PROFILE.json"),
            "R3_GRADIENT_AUDIT.csv": sha(RESEARCH_DIR / "R3_GRADIENT_AUDIT.csv"),
            "R3_SUPERVISION_COVERAGE.csv": sha(RESEARCH_DIR / "R3_SUPERVISION_COVERAGE.csv"),
            "R3_SUPERVISION_BLOCKS.csv": sha(RESEARCH_DIR / "R3_SUPERVISION_BLOCKS.csv"),
        },
        "parameter_matching": model_spec["parameter_matching"],
        "gradient_and_intervention_summary": grad_summary,
        "validation_contract_replay": runtime_doc["validation_contract_replay"],
        "r4_cost_scenarios": runtime_doc["r4_cost_scenarios"],
        "supervision_coverage_reconciliation": cov_reconcile,
        "verification_commands": [
            "python -m scripts.eo_ddssm_v1.r3_acceptance",
            "python -m unittest tests/test_eo_ddssm_v1_r3.py -v",
        ],
    }
    write(RESEARCH_DIR / "R3_ACCEPTANCE.json", acceptance_doc)
    return acceptance_doc


def main() -> None:
    res = run_r3_acceptance()
    print(
        json.dumps(
            {
                "status": res["status"],
                "stage": res["stage"],
                "formal_training_units": res["formal_training_units"],
                "engineering_updates_succeeded": res["engineering_updates_succeeded"],
                "target_reads": res["target_reads"],
                "target_scoring": res["target_scoring"],
                "source_selection_sealed": res["source_selection_sealed"],
                "R4": res["R4"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
