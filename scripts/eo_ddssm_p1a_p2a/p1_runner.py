"""P1-A runner: 12 new formal source units (D, V 2x2 ablation), source seal, gated target eval, and factorial scoring."""
from __future__ import annotations

import argparse
import gc
import json
import math
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import run_r4 as r4_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.voltage_state_mamba import source_data
from . import common as c

LOCK_PATH = c.RESEARCH_DIR / "EXECUTION_LOCK.json"
PREFLIGHT_PATH = c.RESEARCH_DIR / "P1_PREFLIGHT_RECEIPT.json"
SEAL_PATH = c.RESEARCH_DIR / "P1_SOURCE_SELECTIONS_SEALED.json"
TARGET_GATE_PATH = c.RESEARCH_DIR / "P1_TARGET_ACCESS_GATE.json"
P2_RECEIPT_PATH = c.RESEARCH_DIR / "P2_SOURCE_ONLY_RECEIPT.json"
P2_DECISION_PATH = c.RESEARCH_DIR / "P2_DECISION.json"

WINDOWS_ORDER = ("full", "near", "mid", "far800", "far1000", "tail", "inside_source_query_range", "outside_source_query_range")
# Certified from P0 SOURCE_QUERY_SUPPORT.json (source-only bounds, never fitted on target)
SOURCE_MAX_QUERY = {"ISU_ILCC": 3187, "MATR": 4884}


def _verify_p1_lock_and_preflight() -> Tuple[Dict[str, Any], str]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}; run p1_preflight first.")
    if not PREFLIGHT_PATH.is_file():
        raise FileNotFoundError(f"Missing {PREFLIGHT_PATH}; run p1_preflight first.")
    pf = read(PREFLIGHT_PATH)
    if pf.get("status") != "PASS":
        raise RuntimeError(f"BLOCKED: P1 preflight status is {pf.get('status')!r}, not PASS.")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    if lock.get("spec_version") != c.SPEC_VERSION:
        raise ValueError(f"Lock spec_version mismatch: {lock.get('spec_version')}")
    return lock, lock_sha


def _capture_rng() -> Dict[str, Any]:
    out: Dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _train_step_p1(
    model: c.P1AblationModel,
    optimizer: torch.optim.AdamW,
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
) -> Dict[str, Any]:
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
        enc = model.encode_records(fwd_in)
        main_out = model.forecast_from_tokens(enc["tokens"], enc["record_valid"], cutoff=100)
        aux_out = model.forecast_from_tokens(enc["tokens"][:, :aux_cutoff], enc["record_valid"][:, :aux_cutoff], cutoff=aux_cutoff)
        losses = c.compute_p1_microbatch_losses(
            main_out, aux_out, enc["V_prior"], targets_mb, denoms, use_voltage_loss=model.use_voltage_loss
        )
        losses["L_total"].backward()
        for k in totals:
            totals[k] += float(losses[k].detach().item())

    grad_norm_pre_clip = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item()
    )
    optimizer.step()
    return {
        "losses": totals,
        "denoms": denoms,
        "grad_norm_pre_clip": grad_norm_pre_clip,
        "call_counters": model.get_call_counters(),
    }


@torch.no_grad()
def _predict_clean_p1(
    model: c.P1AblationModel,
    clean_cache: Mapping[str, np.ndarray],
    device: torch.device,
    microbatch: int = t_r3.MICROBATCH,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(clean_cache["q"].shape[0])
    q_list, a_list = [], []
    for s in range(0, n, microbatch):
        e = min(s + microbatch, n)
        fwd_in = m_r3.extract_arm_forward_inputs(clean_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100)
        q_list.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_list.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
    return {"queries": np.concatenate(q_list, axis=0), "anchor": np.concatenate(a_list, axis=0)}


@torch.no_grad()
def _eval_masked_v_diag(
    model: c.P1AblationModel,
    masked_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    n = int(masked_cache["q"].shape[0])
    abs_sum, sq_sum, pts = 0.0, 0.0, 0
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model.encode_records(fwd_in)
        vm = torch.from_numpy(np.ascontiguousarray(masked_cache["voltage_loss_mask"][s:e])).to(device=device, dtype=torch.bool)
        vt = torch.from_numpy(np.ascontiguousarray(masked_cache["V_target"][s:e])).to(device=device, dtype=torch.float32)
        cnt = int(vm.sum().item())
        if cnt > 0:
            err = (out["V_prior"][vm] - vt[vm]).double()
            abs_sum += float(err.abs().sum().item())
            sq_sum += float(err.square().sum().item())
            pts += cnt
    return {
        "valid_points": pts,
        "MAE_V": abs_sum / pts if pts > 0 else None,
        "RMSE_V": math.sqrt(sq_sum / pts) if pts > 0 else None,
    }


def train_p1_unit(
    unit: Mapping[str, Any],
    *,
    lock: Mapping[str, Any],
    lock_sha: str,
    cal: Mapping[str, Any],
    train_pack: Mapping[str, np.ndarray],
    val_pack: Mapping[str, np.ndarray],
    train_masked: Mapping[str, np.ndarray],
    val_clean: Mapping[str, np.ndarray],
    val_masked: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    uname = unit["name"]
    arm = unit["arm"]
    seed = int(unit["seed"])
    fit_dir = c.P1_FITS_DIR / uname
    fit_dir.mkdir(parents=True, exist_ok=True)
    fit_path = fit_dir / "fit.json"
    resume_path = fit_dir / "resume.pt"
    selected_path = fit_dir / "selected.pt"
    last_path = fit_dir / "last.pt"
    preds_path = fit_dir / "source_predictions.npz"
    hist_path = fit_dir / "history.json"

    if fit_path.is_file():
        existing = read(fit_path)
        if (
            existing.get("status") == "COMPLETE"
            and existing.get("lock_sha256") == lock_sha
            and selected_path.is_file()
            and preds_path.is_file()
            and hist_path.is_file()
            and sha(selected_path) == existing["selected_checkpoint_sha256"]
            and sha(preds_path) == existing["source_predictions_sha256"]
            and sha(hist_path) == existing["history_sha256"]
        ):
            print(f"SKIP COMPLETE {uname} best_u={existing['best_update']} val_MAPE={existing['source_native_point_MAPE']:.6f}", flush=True)
            return existing
        raise RuntimeError(f"BLOCKED: existing fit.json for {uname} failed integrity check.")

    t_r3.configure_fp32_precision(device)
    model = c.P1AblationModel(arm, cal, seed=seed).to(device=device, dtype=torch.float32)
    init_sha = c.model_state_sha256(model.core)
    ctrl_init_sha = c.model_state_sha256(c.P1AblationModel("M10-Control", cal, seed=seed).core)
    if init_sha != ctrl_init_sha:
        raise RuntimeError(f"Same-host 4-arm init state SHA mismatch for {uname}: {init_sha} != {ctrl_init_sha}")
    optimizer = t_r3.build_optimizer(model)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    start_update = 0
    best_score = float("inf")
    best_update = 0
    best_ckpt_name: str | None = None
    best_ckpt_sha: str | None = None
    no_improve_count = 0
    samples_seen = 0
    v_targets_seen = 0
    resume_count = 0
    train_sec_accum = 0.0
    val_sec_accum = 0.0
    io_sec_accum = 0.0
    step_ms_samples: List[float] = []
    intervals: List[Dict[str, Any]] = []

    if resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("lock_sha256") != lock_sha or ckpt.get("unit") != dict(unit):
            raise RuntimeError(f"Resume checkpoint identity mismatch for {uname}")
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
        v_targets_seen = int(ckpt["v_targets_seen"])
        resume_count = int(ckpt["resume_count"]) + 1
        train_sec_accum = float(ckpt["train_sec_accum"])
        val_sec_accum = float(ckpt["val_sec_accum"])
        io_sec_accum = float(ckpt["io_sec_accum"])
        intervals = list(ckpt["intervals"])
        print(f"RESUME {uname} from_update={start_update} best_u={best_update} best_MAPE={best_score:.6f}", flush=True)

    stop_requested = {"flag": False, "reason": ""}

    def _handle_sig(signum, _frame):
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    n_train = len(train_pack["ids"])
    batch_iter = t_r3.fair_batch_iterator(n_train, seed, start_update=start_update, effective_batch=t_r3.EFFECTIVE_BATCH)
    loss_win = np.zeros(6, dtype=np.float64)
    loss_win_n = 0
    stop_reason = "max_steps_4000"
    update = start_update

    def _save_resume(cur_u: int) -> None:
        nonlocal io_sec_accum
        t0 = time.perf_counter()
        c.atomic_torch_save(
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
                "v_targets_seen": int(v_targets_seen),
                "resume_count": int(resume_count),
                "train_sec_accum": float(train_sec_accum),
                "val_sec_accum": float(val_sec_accum),
                "io_sec_accum": float(io_sec_accum),
                "intervals": intervals,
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
            step_res = _train_step_p1(model, optimizer, train_pack, train_masked, batch_idx, aux_k, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - ts0
            train_sec_accum += dt_s
            step_ms_samples.append(dt_s * 1000.0)

            samples_seen += int(step_res["denoms"]["batch_size"])
            v_targets_seen += int(step_res["denoms"]["v_den"])
            ls = step_res["losses"]
            loss_win += np.array(
                [ls["L_Q100"], ls["L_A100"], ls["L_QK"], ls["L_AK"], ls["L_V_unweighted"], ls["L_aux_V"]],
                dtype=np.float64,
            )
            loss_win_n += 1

            if update % t_r3.VALIDATE_EVERY == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                val_pred = _predict_clean_p1(model, val_clean, device)
                val_sc = t_r3.evaluate_val_clean_point_mape(val_pred["queries"], val_pack)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                val_sec_accum += time.perf_counter() - tv0

                mape = float(val_sc["certified_point_MAPE"])
                improved = (best_update == 0) or (mape < best_score - t_r3.SOURCE_TIE_TOL)
                if improved:
                    best_score = mape
                    best_update = int(update)
                    no_improve_count = 0
                else:
                    if update <= t_r3.EARLY_STOP_START:
                        no_improve_count = 0
                    else:
                        no_improve_count += 1

                should_stop = (update >= t_r3.EARLY_STOP_MIN_STEP) and (no_improve_count >= t_r3.EARLY_STOP_PATIENCE)
                if improved:
                    tio = time.perf_counter()
                    cand_name = f"best_u{update:04d}.pt"
                    cand_sha = c.atomic_torch_save(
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

                mean_terms = (loss_win / max(loss_win_n, 1)).tolist()
                loss_win.fill(0.0)
                loss_win_n = 0
                alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
                intervals.append(
                    {
                        "update": int(update),
                        "source_native_point_MAPE": mape,
                        "best_update": int(best_update),
                        "best_source_native_point_MAPE": float(best_score),
                        "no_improve_count": int(no_improve_count),
                        "improved": bool(improved),
                        "samples": int(samples_seen),
                        "voltage_targets_seen": int(v_targets_seen),
                        "last_grad_norm_pre_clip": float(step_res["grad_norm_pre_clip"]),
                        "mean_loss_terms_q100_a100_qk_ak_vunw_vaux": [float(x) for x in mean_terms],
                        "train_seconds": round(train_sec_accum, 3),
                        "val_seconds": round(val_sec_accum, 3),
                        "peak_alloc_mb": round(alloc_mb, 2),
                    }
                )
                _save_resume(update)
                print(
                    f"UNIT {uname} u={update} val_MAPE={mape:.6f} best_u={best_update} best_MAPE={best_score:.6f} "
                    f"pat={no_improve_count} t_tr={train_sec_accum:.1f}s mem={alloc_mb:.0f}MB",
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
        last_sha = c.atomic_torch_save(
            last_path,
            {"lock_sha256": lock_sha, "unit": dict(unit), "update": int(update), "model": model.core.state_dict()},
        )
        sel_sha = c.atomic_copy(fit_dir / best_ckpt_name, selected_path)
        if sel_sha != best_ckpt_sha:
            raise RuntimeError(f"Selected checkpoint SHA mismatch for {uname}")
        io_sec_accum += time.perf_counter() - tio

        sel_obj = torch.load(selected_path, map_location=device, weights_only=False)
        model.core.load_state_dict(sel_obj["model"], strict=True)
        tv0 = time.perf_counter()
        sel_pred = _predict_clean_p1(model, val_clean, device)
        sel_sc = t_r3.evaluate_val_clean_point_mape(sel_pred["queries"], val_pack)
        v_diag = _eval_masked_v_diag(model, val_masked, device)
        val_sec_accum += time.perf_counter() - tv0

        replay_diff = abs(float(sel_sc["certified_point_MAPE"]) - float(best_score))
        if replay_diff > 1e-10:
            raise RuntimeError(f"Replay diff {replay_diff} > 1e-10 for {uname}")

        tio = time.perf_counter()
        preds_sha = c.atomic_npz_save(preds_path, queries=sel_pred["queries"], anchor=sel_pred["anchor"], ids=val_pack["ids"])
        write(hist_path, intervals)
        hist_sha = sha(hist_path)
        io_sec_accum += time.perf_counter() - tio

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        receipt = {
            "status": "COMPLETE",
            "spec_version": c.SPEC_VERSION,
            "unit": dict(unit),
            "lock_sha256": lock_sha,
            "init_state_sha256": init_sha,
            "steps": int(update),
            "stop_reason": stop_reason,
            "samples": int(samples_seen),
            "voltage_targets_seen": int(v_targets_seen),
            "parameters_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "best_update": int(best_update),
            "best_ckpt_name": best_ckpt_name,
            "selected_checkpoint_sha256": sel_sha,
            "last_checkpoint_sha256": last_sha,
            "source_native_point_MAPE": float(sel_sc["certified_point_MAPE"]),
            "source_replay_abs_diff": float(replay_diff),
            "source_predictions_sha256": preds_sha,
            "history_sha256": hist_sha,
            "source_val_masked_voltage_diagnostic": v_diag,
            "resume_count": int(resume_count),
            "timing": {
                "train_seconds": round(train_sec_accum, 4),
                "val_seconds": round(val_sec_accum, 4),
                "io_seconds": round(io_sec_accum, 4),
                "total_seconds": round(train_sec_accum + val_sec_accum + io_sec_accum, 4),
                "mean_step_ms": round(float(np.mean(step_ms_samples)), 3) if step_ms_samples else 0.0,
                "median_step_ms": round(float(np.median(step_ms_samples)), 3) if step_ms_samples else 0.0,
                "p90_step_ms": round(float(np.quantile(step_ms_samples, 0.90)), 3) if step_ms_samples else 0.0,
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


def cmd_source(args: argparse.Namespace) -> None:
    lock, lock_sha = _verify_p1_lock_and_preflight()
    r4_lock = read(c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    units_plan = lock["p1_units_new_train"]
    by_name = {u["name"]: u for u in units_plan}
    if args.units:
        req = [x.strip() for x in args.units.split(",") if x.strip()]
        selected = [by_name[n] for n in req]
    else:
        selected = units_plan

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for u in selected:
        by_fold.setdefault(u["fold"], []).append(u)

    for fold, fold_units in by_fold.items():
        cal = obs_r2.load_fold_calibration(fold)
        train_pack = c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        val_pack = c.load_authenticated_source_role(fold, "val", r4_lock, source_archive_root=args.source_archive_root)
        train_masked = r1_mod.load_cache(c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        val_clean = r1_mod.load_cache(c.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock, static_cache_root=args.static_cache_root))
        val_masked = r1_mod.load_cache(c.resolve_r1_static_cache_path(fold, "val", "masked", r4_lock, static_cache_root=args.static_cache_root))
        for u in fold_units:
            train_p1_unit(
                u,
                lock=lock,
                lock_sha=lock_sha,
                cal=cal,
                train_pack=train_pack,
                val_pack=val_pack,
                train_masked=train_masked,
                val_clean=val_clean,
                val_masked=val_masked,
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del train_pack, val_pack, train_masked, val_clean, val_masked
        gc.collect()


def cmd_seal(args: argparse.Namespace) -> None:
    lock, lock_sha = _verify_p1_lock_and_preflight()
    r4_lock = read(c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    r4_seal = read(c.R4_RESEARCH_DIR / "R4_SOURCE_SELECTIONS_SEALED.json")
    r4_audit = read(c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_AUDIT.json")
    r4_audit_map = {u["name"]: u for u in r4_audit["units"]}
    scorer = t_r3.load_certified_scorer()
    val_packs = {f: c.load_authenticated_source_role(f, "val", r4_lock, source_archive_root=args.source_archive_root) for f in c.FOLDS}

    selected_map: Dict[str, Any] = {}
    cost_rows: List[Dict[str, Any]] = []
    max_source_replay_diff = 0.0

    for u in lock["p1_units_all"]:
        uname = u["name"]
        fold = u["fold"]
        seed = int(u["seed"])
        if u["reuse_from_r4"] and lock["p1_reuse_r4_control"]:
            r4_uname = f"{fold}__M10__{seed}"
            fit_dir, _ = c.resolve_r4_m10_dir(fold, seed, r4_cache_root=args.r4_cache_root)
            fit_rec = read(fit_dir / "fit.json")
            sel_sha = sha(fit_dir / "selected.pt")
            sp_sha = sha(fit_dir / "source_predictions.npz")
            if sel_sha != r4_seal["selected"][r4_uname]["checkpoint_sha256"]:
                raise RuntimeError(f"R4 control checkpoint SHA mismatch for {uname}")
            with np.load(fit_dir / "source_predictions.npz", allow_pickle=False) as sp:
                q_arr = sp["queries"]
            sc, _ = scorer.score(
                scorer.dense_from_queries(q_arr),
                val_packs[fold]["target_encoded"],
                val_packs[fold]["score_mask"],
                val_packs[fold]["domains"],
                val_packs[fold]["ids"],
            )
            diff = abs(float(sc["full"]["point_MAPE"]) - float(r4_audit_map[r4_uname]["source_native_point_MAPE"]))
            if diff > 1e-10:
                raise RuntimeError(f"Source replay diff {diff} for reused {uname}")
            max_source_replay_diff = max(max_source_replay_diff, diff)
            selected_map[uname] = {
                "origin": "REUSED_R4_M10_CONTROL",
                "r4_unit_name": r4_uname,
                "fold": fold,
                "seed": seed,
                "arm": u["arm"],
                "D": u["D"],
                "V": u["V"],
                "checkpoint_sha256": sel_sha,
                "fit_receipt_sha256": sha(fit_dir / "fit.json"),
                "source_predictions_sha256": sp_sha,
                "best_update": int(fit_rec["best_update"]),
                "steps": int(fit_rec["steps"]),
                "stop_reason": fit_rec["stop_reason"],
                "source_native_point_MAPE": float(sc["full"]["point_MAPE"]),
                "independent_source_replay_diff": diff,
                "source_val_masked_V_MAE": fit_rec["source_val_masked_voltage_diagnostic"]["MAE_V"],
            }
            cost_rows.append(
                {
                    "unit": uname,
                    "origin": "REUSED_R4_M10",
                    "fold": fold,
                    "arm": u["arm"],
                    "D": u["D"],
                    "V": u["V"],
                    "seed": seed,
                    "steps": int(fit_rec["steps"]),
                    "stop_reason": fit_rec["stop_reason"],
                    "best_update": int(fit_rec["best_update"]),
                    "source_val_point_MAPE": float(sc["full"]["point_MAPE"]),
                    "source_val_masked_V_MAE": fit_rec["source_val_masked_voltage_diagnostic"]["MAE_V"],
                    "parameters": int(fit_rec["parameters_trainable"]),
                    "samples": int(fit_rec["samples"]),
                    "total_seconds": float(fit_rec["timing"]["total_seconds"]),
                    "peak_allocated_mb": float(fit_rec["gpu_memory"]["peak_allocated_mb"]),
                    "gpu_name": fit_rec["gpu_memory"]["gpu_name"],
                }
            )
        else:
            fit_dir = c.P1_FITS_DIR / uname
            fit_path = fit_dir / "fit.json"
            if not fit_path.is_file():
                raise FileNotFoundError(f"BLOCKED: missing completed fit for {uname}")
            fit_rec = read(fit_path)
            if fit_rec.get("status") != "COMPLETE" or fit_rec.get("lock_sha256") != lock_sha:
                raise RuntimeError(f"BLOCKED: incomplete or lock-mismatched fit for {uname}")
            sel_sha = sha(fit_dir / "selected.pt")
            sp_sha = sha(fit_dir / "source_predictions.npz")
            if sel_sha != fit_rec["selected_checkpoint_sha256"] or sp_sha != fit_rec["source_predictions_sha256"]:
                raise RuntimeError(f"Artifact SHA mismatch for {uname}")
            with np.load(fit_dir / "source_predictions.npz", allow_pickle=False) as sp:
                q_arr = sp["queries"]
            sc, _ = scorer.score(
                scorer.dense_from_queries(q_arr),
                val_packs[fold]["target_encoded"],
                val_packs[fold]["score_mask"],
                val_packs[fold]["domains"],
                val_packs[fold]["ids"],
            )
            diff = abs(float(sc["full"]["point_MAPE"]) - float(fit_rec["source_native_point_MAPE"]))
            if diff > 1e-10:
                raise RuntimeError(f"Source replay diff {diff} for {uname}")
            max_source_replay_diff = max(max_source_replay_diff, diff)
            selected_map[uname] = {
                "origin": "NEW_P1_TRAIN",
                "fold": fold,
                "seed": seed,
                "arm": u["arm"],
                "D": u["D"],
                "V": u["V"],
                "checkpoint_sha256": sel_sha,
                "fit_receipt_sha256": sha(fit_path),
                "source_predictions_sha256": sp_sha,
                "history_sha256": fit_rec["history_sha256"],
                "best_update": int(fit_rec["best_update"]),
                "steps": int(fit_rec["steps"]),
                "stop_reason": fit_rec["stop_reason"],
                "source_native_point_MAPE": float(sc["full"]["point_MAPE"]),
                "independent_source_replay_diff": diff,
                "source_val_masked_V_MAE": fit_rec["source_val_masked_voltage_diagnostic"]["MAE_V"],
            }
            cost_rows.append(
                {
                    "unit": uname,
                    "origin": "NEW_P1_TRAIN",
                    "fold": fold,
                    "arm": u["arm"],
                    "D": u["D"],
                    "V": u["V"],
                    "seed": seed,
                    "steps": int(fit_rec["steps"]),
                    "stop_reason": fit_rec["stop_reason"],
                    "best_update": int(fit_rec["best_update"]),
                    "source_val_point_MAPE": float(sc["full"]["point_MAPE"]),
                    "source_val_masked_V_MAE": fit_rec["source_val_masked_voltage_diagnostic"]["MAE_V"],
                    "parameters": int(fit_rec["parameters_trainable"]),
                    "samples": int(fit_rec["samples"]),
                    "total_seconds": float(fit_rec["timing"]["total_seconds"]),
                    "peak_allocated_mb": float(fit_rec["gpu_memory"]["peak_allocated_mb"]),
                    "gpu_name": fit_rec["gpu_memory"]["gpu_name"],
                }
            )

    cost_sha = c.write_csv(
        c.RESEARCH_DIR / "P1_TRAINING_COST.csv",
        [
            "unit", "origin", "fold", "arm", "D", "V", "seed", "steps", "stop_reason",
            "best_update", "source_val_point_MAPE", "source_val_masked_V_MAE",
            "parameters", "samples", "total_seconds", "peak_allocated_mb", "gpu_name",
        ],
        cost_rows,
    )
    seal_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "ALL_16_SOURCE_SELECTED",
        "lock_sha256": lock_sha,
        "units_total": len(selected_map),
        "reused_r4_control_units": sum(1 for v in selected_map.values() if v["origin"] == "REUSED_R4_M10_CONTROL"),
        "new_trained_units": sum(1 for v in selected_map.values() if v["origin"] == "NEW_P1_TRAIN"),
        "max_independent_source_replay_diff": max_source_replay_diff,
        "target_reads": 0,
        "training_cost_csv_sha256": cost_sha,
        "units": selected_map,
    }
    seal_sha = c.write_json(SEAL_PATH, seal_doc)
    write(
        c.RESEARCH_DIR / "P1_RUN_MANIFEST.json",
        {
            "spec_version": c.SPEC_VERSION,
            "status": "SOURCE_SEALED",
            "lock_sha256": lock_sha,
            "p1_seal_sha256": seal_sha,
            "training_cost_csv_sha256": cost_sha,
            "units": list(selected_map.keys()),
        },
    )
    print(json.dumps({"phase": "p1_seal", "status": "ALL_16_SOURCE_SELECTED", "seal_sha256": seal_sha, "max_source_replay_diff": max_source_replay_diff}, indent=2), flush=True)


def _verify_dual_target_gate() -> Tuple[Dict[str, Any], str, Dict[str, Any], str, Dict[str, Any], str]:
    """Enforce Section 2 hard gate: BOTH P1 source seal AND P2-A source receipt+decision MUST be COMPLETE."""
    lock, lock_sha = _verify_p1_lock_and_preflight()
    if not SEAL_PATH.is_file():
        raise PermissionError("BLOCKED: P1_SOURCE_SELECTIONS_SEALED.json missing.")
    seal = read(SEAL_PATH)
    seal_sha = sha(SEAL_PATH)
    if seal.get("status") != "ALL_16_SOURCE_SELECTED" or seal.get("lock_sha256") != lock_sha or len(seal.get("units", {})) != 16:
        raise PermissionError("BLOCKED: P1 source seal invalid or incomplete.")
    if not (P2_RECEIPT_PATH.is_file() and P2_DECISION_PATH.is_file()):
        raise PermissionError("BLOCKED: P2-A source diagnostics and decision table must be sealed BEFORE P1 target access.")
    p2_rec = read(P2_RECEIPT_PATH)
    p2_dec = read(P2_DECISION_PATH)
    if p2_rec.get("status") != "COMPLETE" or p2_rec.get("target_reads") != 0 or p2_rec.get("backbone_updates") != 0:
        raise PermissionError("BLOCKED: P2_SOURCE_ONLY_RECEIPT.json is not COMPLETE with target_reads=0.")
    if not p2_dec.get("decision"):
        raise PermissionError("BLOCKED: P2_DECISION.json missing decision.")
    return lock, lock_sha, seal, seal_sha, p2_rec, sha(P2_RECEIPT_PATH)


def cmd_target(args: argparse.Namespace) -> None:
    lock, lock_sha, seal, seal_sha, p2_rec, p2_rec_sha = _verify_dual_target_gate()
    r4_gate = read(c.R4_RESEARCH_DIR / "R4_TARGET_ACCESS_GATE.json")
    r4_cache_base = (
        Path(args.r4_cache_root)
        if args.r4_cache_root
        else (ROOT.parent / "_eo_ddssm_v1_repair" / ".cache" / "eo_ddssm_v1_repair" / "r4")
    )
    r4_seal_priv_path = r4_cache_base / "SOURCE_SELECTIONS_SEALED.json"
    sibling_r4_lock = r4_cache_base.parents[2] / "research" / "eo_ddssm_v1_repair" / "R4_SOURCE_EXECUTION_LOCK.json"
    r4_lock_path = sibling_r4_lock if sibling_r4_lock.is_file() else (c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    r4_fits_dir = r4_cache_base / "fits"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)
    c.P1_PRED_DIR.mkdir(parents=True, exist_ok=True)

    target_caches_info: Dict[str, Any] = {}
    pred_shas: Dict[str, str] = {}

    for fold in c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        # Load authenticated target role via R4's verified target cache or source_data (post-seal only!)
        r4_tcache_path = r4_cache_base / "target_cache" / f"{fold}_test_clean.npz"
        if not r4_tcache_path.is_file():
            raise FileNotFoundError(f"Missing R4 target clean cache: {r4_tcache_path}")
        if sha(r4_tcache_path) != r4_gate["target_caches"][fold]["cache_sha256"]:
            raise ValueError(f"Target clean cache SHA mismatch for {fold}")
        target_clean = r1_mod.load_cache(r4_tcache_path)
        t_pack = source_data.load_role(
            fold,
            "test",
            include_physical=False,
            source_seal=r4_seal_priv_path,
            lock_path=r4_lock_path,
            fits_dir=r4_fits_dir,
        )
        t_ident = t_pack["identity"]
        if t_ident["archive_sha256"] != r4_gate["target_caches"][fold]["target_role_archive_sha256"]:
            raise ValueError(f"Target role archive SHA mismatch for {fold}")
        target_caches_info[fold] = {
            "cells": int(len(t_pack["ids"])),
            "target_role_archive_sha256": t_ident["archive_sha256"],
            "target_clean_cache_sha256": sha(r4_tcache_path),
            "score_mask_sha256": r4_gate["target_caches"][fold]["score_mask_sha256"],
        }

        for u in lock["p1_units_all"]:
            if u["fold"] != fold:
                continue
            uname = u["name"]
            seed = int(u["seed"])
            out_npz = c.P1_PRED_DIR / f"{uname}.npz"
            if u["reuse_from_r4"] and lock["p1_reuse_r4_control"]:
                _, r4_pred_npz = c.resolve_r4_m10_dir(fold, seed, r4_cache_root=args.r4_cache_root)
                r4_uname = f"{fold}__M10__{seed}"
                if sha(r4_pred_npz) != r4_gate["prediction_archives_sha256"][r4_uname]:
                    raise ValueError(f"R4 target prediction SHA mismatch for {r4_uname}")
                p_sha = c.atomic_copy(r4_pred_npz, out_npz)
                pred_shas[uname] = p_sha
                print(f"TARGET_REUSE {uname} cells={len(t_pack['ids'])}", flush=True)
            else:
                sel_pt = c.P1_FITS_DIR / uname / "selected.pt"
                if sha(sel_pt) != seal["units"][uname]["checkpoint_sha256"]:
                    raise ValueError(f"Selected checkpoint SHA mismatch for {uname}")
                saved = torch.load(sel_pt, map_location=device, weights_only=False)
                model = c.P1AblationModel(u["arm"], cal, seed=seed).to(device=device, dtype=torch.float32)
                model.core.load_state_dict(saved["model"], strict=True)
                model.eval()
                t0 = time.perf_counter()
                pred = _predict_clean_p1(model, target_clean, device)
                dt = time.perf_counter() - t0
                p_sha = c.atomic_npz_save(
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
                )
                pred_shas[uname] = p_sha
                print(f"TARGET_PRED {uname} cells={len(t_pack['ids'])} wall_s={dt:.3f}", flush=True)

    gate_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "OPENED_AFTER_P1_AND_P2_SEALED",
        "lock_sha256": lock_sha,
        "p1_source_seal_sha256": seal_sha,
        "p2_source_only_receipt_sha256": p2_rec_sha,
        "p2_decision_sha256": sha(P2_DECISION_PATH),
        "pre_seal_target_reads": 0,
        "post_seal_target_roles_opened": 2,
        "target_optimizer_updates": 0,
        "predictions_count": len(pred_shas),
        "target_caches": target_caches_info,
        "prediction_archives_sha256": pred_shas,
    }
    write(TARGET_GATE_PATH, gate_doc)
    print(json.dumps({"phase": "p1_target", "status": "COMPLETE", "predictions": len(pred_shas)}, indent=2), flush=True)


def _score_and_decompose_unit(
    queries_enc: np.ndarray,
    anchor_enc: np.ndarray,
    arr: Mapping[str, np.ndarray],
    fold: str,
    scorer: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], float, float]:
    """Score full cohort + decompose paired anchor/change/cross/oracle with exact MSE identity check."""
    dense_enc = scorer.dense_from_queries(queries_enc)
    agg_cert, _ = scorer.score(dense_enc, arr["target_encoded"], arr["score_mask"], arr["domains"], arr["ids"])

    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * arr["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(0.8) + np.float32(0.2) * np.asarray(anchor_enc, np.float32)).astype(np.float64)
    a_true = (np.float32(0.8) + np.float32(0.2) * arr["anchor_label_encoded"].astype(np.float32)).astype(np.float64)

    base_mask = arr["score_mask"] & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    anchor_valid = (arr["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)

    max_sq = SOURCE_MAX_QUERY[fold]
    bounds = dict(scorer.WINDOWS)
    bounds["inside_source_query_range"] = (101, max_sq)
    bounds["outside_source_query_range"] = (max_sq + 1, 5000)

    full_cells: Dict[str, List[Dict[str, Any]]] = {}
    decomp_cells: Dict[str, List[Dict[str, Any]]] = {}
    max_id_err = 0.0
    max_cert_diff = 0.0

    for w in WINDOWS_ORDER:
        left, right = bounds[w]
        ww = base_mask.copy()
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


def _agg_seeds(by_seed: Mapping[int, Sequence[Mapping[str, Any]]], keys: Sequence[str], *, count_neg_cross: bool = False) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for s in c.SEEDS:
        rows = by_seed[s]
        if not rows:
            out[f"seed_{s}"] = {"cells": 0, "points": 0}
        else:
            rec: Dict[str, Any] = {"cells": len(rows), "points": int(sum(r["points"] for r in rows))}
            for k in keys:
                rec[k] = float(np.mean([r[k] for r in rows]))
            if count_neg_cross:
                rec["neg_cross_cells"] = sum(1 for r in rows if r["cross_term"] < 0.0)
            out[f"seed_{s}"] = rec
    m1 = {r["cell_idx"]: r for r in by_seed[2024]}
    m2 = {r["cell_idx"]: r for r in by_seed[1234]}
    idxs = sorted(set(m1) & set(m2))
    if not idxs:
        out["paired_seed_mean"] = {"cells": 0, "points": 0}
    else:
        paired = []
        for idx in idxs:
            p = {"cell_idx": idx, "points": m1[idx]["points"]}
            for k in keys:
                p[k] = 0.5 * (m1[idx][k] + m2[idx][k])
            paired.append(p)
        rec = {"cells": len(paired), "points": int(sum(r["points"] for r in paired))}
        for k in keys:
            rec[k] = float(np.mean([r[k] for r in paired]))
        if count_neg_cross:
            rec["neg_cross_cells"] = sum(1 for r in paired if r["cross_term"] < 0.0)
        out["paired_seed_mean"] = rec
    return out


def cmd_evaluate(args: argparse.Namespace) -> None:
    lock, lock_sha, seal, seal_sha, p2_rec, p2_rec_sha = _verify_dual_target_gate()
    if not TARGET_GATE_PATH.is_file():
        raise FileNotFoundError("Missing P1_TARGET_ACCESS_GATE.json; run target phase first.")
    gate = read(TARGET_GATE_PATH)
    if gate.get("status") != "OPENED_AFTER_P1_AND_P2_SEALED" or gate.get("p1_source_seal_sha256") != seal_sha:
        raise RuntimeError("Target gate mismatch.")

    scorer = t_r3.load_certified_scorer()
    full_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    decomp_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    replay_units: List[Dict[str, Any]] = []
    max_id_err = 0.0
    max_cert_diff = 0.0

    for u in lock["p1_units_all"]:
        uname = u["name"]
        arm = u["arm"]
        fold = u["fold"]
        seed = int(u["seed"])
        npz_path = c.P1_PRED_DIR / f"{uname}.npz"
        if sha(npz_path) != gate["prediction_archives_sha256"][uname]:
            raise RuntimeError(f"Prediction archive SHA mismatch for {uname}")
        with np.load(npz_path, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        fc, dc, id_err, c_diff = _score_and_decompose_unit(arr["prediction_encoded"], arr["anchor_encoded"], arr, fold, scorer)
        max_id_err = max(max_id_err, id_err)
        max_cert_diff = max(max_cert_diff, c_diff)
        replay_units.append({"unit": uname, "max_cert_diff": c_diff, "max_mse_identity_err": id_err})
        for w in WINDOWS_ORDER:
            full_store.setdefault((arm, fold, w), {})[seed] = fc[w]
            decomp_store.setdefault((arm, fold, w), {})[seed] = dc[w]

    # 1. Write P1_METRICS.csv (full 245-cell cohort)
    full_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    metrics_rows: List[Dict[str, Any]] = []
    metrics_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for arm in c.P1_ARM_NAMES:
        spec = c.P1_ARM_BY_NAME[arm]
        for w in WINDOWS_ORDER:
            by_f = {f: _agg_seeds(full_store[(arm, f, w)], full_keys) for f in c.FOLDS}
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in c.FOLDS:
                    rec = by_f[f][scope]
                    row = {"arm": arm, "D": spec["D"], "V": spec["V"], "scope": scope, "fold": f, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in full_keys:
                        row[k] = rec.get(k, "NA")
                    metrics_rows.append(row)
                    metrics_lookup[(arm, scope, f, w)] = row
                r0, r1 = by_f["ISU_ILCC"][scope], by_f["MATR"][scope]
                eq = {"arm": arm, "D": spec["D"], "V": spec["V"], "scope": scope, "fold": "equal_domain", "window": w, "cells": r0["cells"] + r1["cells"], "points": r0["points"] + r1["points"]}
                for k in full_keys:
                    eq[k] = 0.5 * (r0[k] + r1[k]) if (r0["cells"] > 0 and r1["cells"] > 0) else "NA"
                metrics_rows.append(eq)
                metrics_lookup[(arm, scope, "equal_domain", w)] = eq

    m_sha = c.write_csv(c.RESEARCH_DIR / "P1_METRICS.csv", ["arm", "D", "V", "scope", "fold", "window", "cells", "points", *full_keys], metrics_rows)

    # 2. Write P1_ANCHOR_CHANGE_DECOMPOSITION.csv (233-cell paired intersection)
    dc_keys = (
        "traj_MAPE", "traj_MAE", "traj_RMSE", "traj_bias", "traj_MSE",
        "anchor_MAPE", "anchor_MAE", "anchor_bias", "anchor_MSE",
        "change_MAE", "change_RMSE", "change_bias", "change_MSE", "cross_term",
    )
    dc_rows: List[Dict[str, Any]] = []
    dc_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for arm in c.P1_ARM_NAMES:
        spec = c.P1_ARM_BY_NAME[arm]
        for w in WINDOWS_ORDER:
            by_f = {f: _agg_seeds(decomp_store[(arm, f, w)], dc_keys, count_neg_cross=True) for f in c.FOLDS}
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in c.FOLDS:
                    rec = by_f[f][scope]
                    row = {"arm": arm, "D": spec["D"], "V": spec["V"], "scope": scope, "fold": f, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in dc_keys:
                        row[k] = rec.get(k, "NA")
                    row["neg_cross_cells"] = rec.get("neg_cross_cells", 0)
                    row["mse_decomp_gap"] = abs(rec["traj_MSE"] - (rec["anchor_MSE"] + rec["change_MSE"] + rec["cross_term"])) if rec["cells"] > 0 else "NA"
                    dc_rows.append(row)
                    dc_lookup[(arm, scope, f, w)] = row
                r0, r1 = by_f["ISU_ILCC"][scope], by_f["MATR"][scope]
                eq = {"arm": arm, "D": spec["D"], "V": spec["V"], "scope": scope, "fold": "equal_domain", "window": w, "cells": r0["cells"] + r1["cells"], "points": r0["points"] + r1["points"]}
                if r0["cells"] > 0 and r1["cells"] > 0:
                    for k in dc_keys:
                        eq[k] = 0.5 * (r0[k] + r1[k])
                    eq["neg_cross_cells"] = int(r0["neg_cross_cells"]) + int(r1["neg_cross_cells"])
                    eq["mse_decomp_gap"] = abs(eq["traj_MSE"] - (eq["anchor_MSE"] + eq["change_MSE"] + eq["cross_term"]))
                else:
                    for k in dc_keys:
                        eq[k] = "NA"
                    eq["neg_cross_cells"] = "NA"
                    eq["mse_decomp_gap"] = "NA"
                dc_rows.append(eq)
                dc_lookup[(arm, scope, "equal_domain", w)] = eq

    dc_sha = c.write_csv(
        c.RESEARCH_DIR / "P1_ANCHOR_CHANGE_DECOMPOSITION.csv",
        ["arm", "D", "V", "scope", "fold", "window", "cells", "points", *dc_keys, "neg_cross_cells", "mse_decomp_gap"],
        dc_rows,
    )

    # 3. Write P1_FACTORIAL_EFFECTS.csv (negative delta = error reduction; interaction = E11 - E10 - E01 + E00)
    # E11 = M10-Control, E01 = M10-NoFeedbackReadout (D=0,V=1), E10 = M10-NoVoltageLoss (D=1,V=0), E00 = M10-DoubleOff (D=0,V=0)
    fact_rows: List[Dict[str, Any]] = []
    metric_sources = [
        ("full_cohort_MAPE", metrics_lookup, "MAPE"),
        ("full_cohort_MAE", metrics_lookup, "MAE"),
        ("paired_traj_MAPE", dc_lookup, "traj_MAPE"),
        ("paired_traj_MAE", dc_lookup, "traj_MAE"),
        ("paired_anchor_MAE", dc_lookup, "anchor_MAE"),
        ("paired_change_MAE", dc_lookup, "change_MAE"),
        ("paired_cross_term", dc_lookup, "cross_term"),
    ]
    for m_label, table, col in metric_sources:
        for w in WINDOWS_ORDER:
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in ("ISU_ILCC", "MATR", "equal_domain"):
                    v11 = table[("M10-Control", scope, f, w)][col]
                    v01 = table[("M10-NoFeedbackReadout", scope, f, w)][col]
                    v10 = table[("M10-NoVoltageLoss", scope, f, w)][col]
                    v00 = table[("M10-DoubleOff", scope, f, w)][col]
                    if "NA" in (v11, v01, v10, v00):
                        continue
                    e11, e01, e10, e00 = float(v11), float(v01), float(v10), float(v00)
                    d_at_v1 = e11 - e01
                    d_at_v0 = e10 - e00
                    d_main = 0.5 * (d_at_v1 + d_at_v0)
                    v_at_d1 = e11 - e10
                    v_at_d0 = e01 - e00
                    v_main = 0.5 * (v_at_d1 + v_at_d0)
                    inter = e11 - e10 - e01 + e00
                    fact_rows.append(
                        {
                            "metric": m_label,
                            "scope": scope,
                            "fold": f,
                            "window": w,
                            "cells": table[("M10-Control", scope, f, w)]["cells"],
                            "E11_Control": e11,
                            "E01_NoFeedbackReadout": e01,
                            "E10_NoVoltageLoss": e10,
                            "E00_DoubleOff": e00,
                            "D_effect_at_V1_E11_minus_E01": d_at_v1,
                            "D_effect_at_V0_E10_minus_E00": d_at_v0,
                            "D_main_effect": d_main,
                            "V_effect_at_D1_E11_minus_E10": v_at_d1,
                            "V_effect_at_D0_E01_minus_E00": v_at_d0,
                            "V_main_effect": v_main,
                            "interaction_E11_mE10_mE01_pE00": inter,
                            "total_E11_minus_E00": e11 - e00,
                            "sign_convention": "negative_means_error_reduction_when_factor_turned_on",
                        }
                    )

    f_sha = c.write_csv(
        c.RESEARCH_DIR / "P1_FACTORIAL_EFFECTS.csv",
        [
            "metric", "scope", "fold", "window", "cells",
            "E11_Control", "E01_NoFeedbackReadout", "E10_NoVoltageLoss", "E00_DoubleOff",
            "D_effect_at_V1_E11_minus_E01", "D_effect_at_V0_E10_minus_E00", "D_main_effect",
            "V_effect_at_D1_E11_minus_E10", "V_effect_at_D0_E01_minus_E00", "V_main_effect",
            "interaction_E11_mE10_mE01_pE00", "total_E11_minus_E00", "sign_convention",
        ],
        fact_rows,
    )

    replay_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "VERIFIED" if (max_cert_diff <= 1e-10 and max_id_err <= 1e-10) else "FAILED",
        "lock_sha256": lock_sha,
        "p1_source_seal_sha256": seal_sha,
        "historical_scorer_sha256": sha(Path(scorer.__file__)),
        "units_replayed": len(replay_units),
        "max_abs_certified_scorer_diff": max_cert_diff,
        "max_abs_mse_identity_err": max_id_err,
        "tolerance": 1e-10,
        "target_optimizer_updates": 0,
        "units": replay_units,
    }
    rep_sha = c.write_json(c.RESEARCH_DIR / "P1_INDEPENDENT_SCORE_REPLAY.json", replay_doc)
    write(
        c.RESEARCH_DIR / "P1_TARGET_SCORING_RECEIPT.json",
        {
            "spec_version": c.SPEC_VERSION,
            "status": "COMPLETE",
            "lock_sha256": lock_sha,
            "p1_source_seal_sha256": seal_sha,
            "p2_source_only_receipt_sha256": p2_rec_sha,
            "target_optimizer_updates": 0,
            "output_sha256": {
                "P1_METRICS.csv": m_sha,
                "P1_ANCHOR_CHANGE_DECOMPOSITION.csv": dc_sha,
                "P1_FACTORIAL_EFFECTS.csv": f_sha,
                "P1_INDEPENDENT_SCORE_REPLAY.json": rep_sha,
            },
        },
    )
    print(json.dumps({"phase": "p1_evaluate", "status": "COMPLETE", "max_cert_diff": max_cert_diff, "max_mse_identity_err": max_id_err}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "seal", "target", "evaluate"))
    parser.add_argument("--units", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    parser.add_argument("--r4-cache-root", type=Path, default=None)
    args = parser.parse_args()
    if args.phase == "source":
        cmd_source(args)
    elif args.phase == "seal":
        cmd_seal(args)
    elif args.phase == "target":
        cmd_target(args)
    elif args.phase == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
