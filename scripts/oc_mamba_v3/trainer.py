"""Source-only formal training runner for the 8 new OC-Mamba V3 units (strictly target_reads = 0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import time
from typing import Any, Dict, List, Mapping

import numpy as np
import torch

from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import read
from scripts.sr_psm_v2 import common as v2_c
from . import common as c
from .model import OCMambaV3Model


def _frozen_state_sha256(model: OCMambaV3Model) -> str:
    h = hashlib.sha256()
    for name, val in sorted(model.frozen_anchor_model.state_dict().items()):
        h.update(name.encode("utf-8"))
        arr = val.detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _capture_rng() -> Dict[str, Any]:
    out: Dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def verify_execution_lock() -> tuple[Dict[str, Any], str]:
    if not c.LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {c.LOCK_PATH}; run python -m scripts.oc_mamba_v3.preflight first.")
    lock = read(c.LOCK_PATH)
    lock_sha = v2_c.sha256_file(c.LOCK_PATH)
    for rel, expected_sha in lock["code_sha256"].items():
        actual = v2_c.sha256_file(v2_c.ROOT / rel)
        if actual != expected_sha:
            raise RuntimeError(f"LOCK VIOLATION: {rel} SHA256 changed ({actual} != {expected_sha})")
    if int(lock.get("target_reads_during_preflight_and_lock", -1)) != 0:
        raise RuntimeError("LOCK VIOLATION: target_reads_during_preflight_and_lock != 0")
    return lock, lock_sha


@torch.no_grad()
def _eval_val_clean_live(
    model: OCMambaV3Model,
    val_clean: Mapping[str, np.ndarray],
    val_pack: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Strictly live end-to-end source-val inference through full model.forward()."""
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(val_clean["q"].shape[0])
    q_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = obs_r2.extract_forward_inputs(val_clean, slice(s, e), cutoff=100, device=device)
        out = model(fwd, cutoff=100)
        q_parts.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_parts.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
    q_enc = np.concatenate(q_parts, axis=0)
    a_enc = np.concatenate(a_parts, axis=0)
    if not (np.isfinite(q_enc).all() and np.isfinite(a_enc).all()):
        raise FloatingPointError(f"Nonfinite source-val predictions on {model.arm}")
    sc = t_r3.evaluate_val_clean_point_mape(q_enc, val_pack)
    if (not sc["finite"]) or (sc["abs_diff"] > 1e-10):
        raise RuntimeError(f"Certified val replay mismatch: {sc}")
    return {
        "queries": q_enc,
        "anchor": a_enc,
        "cert_point_MAPE": float(sc["certified_point_MAPE"]),
        "cert_macro_MAPE": float(sc["macro_domain_MAPE"]),
    }


@torch.no_grad()
def _precompute_train_frozen_cache(
    model: OCMambaV3Model,
    train_masked: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Pre-extract deterministic frozen Route-10 outputs + causal inputs for train_masked.

    Proven in Preflight G5 to match live end-to-end forward() to <= 1e-6 loss / <= 1e-5 grad.
    """
    model.eval()
    n = int(train_masked["q"].shape[0])
    tok_list: List[torch.Tensor] = []
    rv_list: List[torch.Tensor] = []
    a0_lists: Dict[int, List[torch.Tensor]] = {k: [] for k in c.CUTOFFS}
    a1_lists: Dict[int, List[torch.Tensor]] = {k: [] for k in c.CUTOFFS}
    fwd_all: Dict[str, List[torch.Tensor]] = {}
    need_keys = ("S_dis", "S_dis_valid", "integrated_dq", "integrated_dq_valid", "V_visible", "visible_v_mask", "iq_valid", "feedback_mask")

    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = obs_r2.extract_forward_inputs(train_masked, slice(s, e), cutoff=100, device=device)
        b_out = model.extract_frozen_anchor_bundle(fwd, cutoffs=c.CUTOFFS)
        tok_list.append(b_out["tokens_h0"].detach())
        rv_list.append(b_out["record_valid"].detach())
        for k in c.CUTOFFS:
            a0_lists[k].append(b_out["a0_by_k"][k].detach())
            a1_lists[k].append(b_out["a1_by_k"][k].detach())
        for key in need_keys:
            fwd_all.setdefault(key, []).append(fwd[key].detach())

    return {
        "tokens_h0": torch.cat(tok_list, dim=0),
        "record_valid": torch.cat(rv_list, dim=0),
        "a0_by_k": {k: torch.cat(a0_lists[k], dim=0) for k in c.CUTOFFS},
        "a1_by_k": {k: torch.cat(a1_lists[k], dim=0) for k in c.CUTOFFS},
        "fwd_tensors": {key: torch.cat(fwd_all[key], dim=0) for key in need_keys},
    }


def _slice_frozen_cache(cache: Mapping[str, Any], mb_idx: np.ndarray, device: torch.device) -> tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    idx_t = torch.as_tensor(mb_idx, dtype=torch.long, device=device)
    bundle = {
        "tokens_h0": cache["tokens_h0"].index_select(0, idx_t),
        "record_valid": cache["record_valid"].index_select(0, idx_t),
        "a0_by_k": {k: cache["a0_by_k"][k].index_select(0, idx_t) for k in c.CUTOFFS},
        "a1_by_k": {k: cache["a1_by_k"][k].index_select(0, idx_t) for k in c.CUTOFFS},
    }
    fwd_mb = {key: val.index_select(0, idx_t) for key, val in cache["fwd_tensors"].items()}
    return bundle, fwd_mb


def _train_step(
    model: OCMambaV3Model,
    optimizer: torch.optim.AdamW,
    train_pack: Mapping[str, np.ndarray],
    train_masked: Mapping[str, np.ndarray],
    frozen_cache: Mapping[str, Any],
    batch_idx: np.ndarray,
    aux_cutoff: int,
    device: torch.device,
) -> Dict[str, Any]:
    t_r3.configure_fp32_precision(device)
    denoms = t_r3.compute_effective_batch_denominators(train_pack, train_masked, batch_idx, aux_cutoff)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    totals = {"L_Q100": 0.0, "L_A100": 0.0, "L_QK": 0.0, "L_AK": 0.0, "L_SOH": 0.0}
    micro_slices = [batch_idx[s : s + c.MICROBATCH] for s in range(0, len(batch_idx), c.MICROBATCH)]
    for mb_idx in micro_slices:
        bundle_mb, fwd_mb = _slice_frozen_cache(frozen_cache, mb_idx, device)
        targets = t_r3.extract_microbatch_targets(train_pack, train_masked, mb_idx, aux_cutoff, device)

        main_out = model.forecast_from_frozen_bundle(bundle_mb, fwd_mb, cutoff=100)
        aux_out = model.forecast_from_frozen_bundle(bundle_mb, fwd_mb, cutoff=aux_cutoff)

        l_q100 = t_r3._masked_sq_sum_diff(main_out["queries"], targets["q_target"], targets["q_mask"], denoms["q_den"])
        l_a100 = t_r3._masked_sq_sum_diff(main_out["anchor"], targets["a100_target"], targets["a100_mask"], denoms["a_den100"])
        l_qk = t_r3._masked_sq_sum_diff(aux_out["queries"], targets["q_target"], targets["q_mask"], denoms["q_den"])
        l_ak = t_r3._masked_sq_sum_diff(aux_out["anchor"], targets["aK_target"], targets["aK_mask"], denoms["a_denK"])
        l_soh = l_q100 + l_a100 + c.AUX_WEIGHT * (l_qk + l_ak)
        if not torch.isfinite(l_soh):
            raise FloatingPointError(f"Nonfinite loss on {model.arm}: {float(l_soh.item())}")
        l_soh.backward()

        totals["L_Q100"] += float(l_q100.detach().item())
        totals["L_A100"] += float(l_a100.detach().item())
        totals["L_QK"] += float(l_qk.detach().item())
        totals["L_AK"] += float(l_ak.detach().item())
        totals["L_SOH"] += float(l_soh.detach().item())

    grad_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), c.GRAD_CLIP, error_if_nonfinite=True)
    optimizer.step()
    for pname, p in model.named_parameters():
        if p.requires_grad and not torch.isfinite(p).all():
            raise FloatingPointError(f"Nonfinite trainable parameter {pname} after optimizer.step()")

    return {
        "denoms": denoms,
        "losses": totals,
        "grad_norm_pre_clip": float(grad_norm.item()),
    }


def train_unit(
    unit: Mapping[str, Any],
    *,
    lock: Mapping[str, Any],
    lock_sha: str,
    cal: Mapping[str, Any],
    train_pack: Mapping[str, np.ndarray],
    val_pack: Mapping[str, np.ndarray],
    train_masked: Mapping[str, np.ndarray],
    val_clean: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    uname = str(unit["name"])
    arm = str(unit["arm"])
    fold = str(unit["fold"])
    seed = int(unit["seed"])
    r10_meta = c.get_r10_checkpoint_meta(fold, seed)

    fit_dir = c.FITS_DIR / uname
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
            and v2_c.sha256_file(selected_path) == existing["selected_checkpoint_sha256"]
            and v2_c.sha256_file(preds_path) == existing["source_predictions_sha256"]
            and v2_c.sha256_file(hist_path) == existing["history_sha256"]
        ):
            print(f"SKIP COMPLETE {uname} best_u={existing['best_update']} val_MAPE={existing['source_native_point_MAPE']:.6f}", flush=True)
            return existing
        raise RuntimeError(f"Existing fit.json for {uname} failed integrity verification.")

    t_r3.configure_fp32_precision(device)
    model = OCMambaV3Model(arm, cal, r10_meta["checkpoint_path"], seed=seed).to(device=device, dtype=torch.float32)
    other_arm = "V3-A2" if arm == "V3-A1" else "V3-A1"
    ctrl_model = OCMambaV3Model(other_arm, cal, r10_meta["checkpoint_path"], seed=seed).to(device=device, dtype=torch.float32)
    init_sha = v2_c.model_state_sha256(model)
    ctrl_sha = v2_c.model_state_sha256(ctrl_model)
    if init_sha != ctrl_sha:
        raise RuntimeError(f"Init state SHA mismatch vs {other_arm} for {uname}: {init_sha} != {ctrl_sha}")
    del ctrl_model

    frozen_sha_before = _frozen_state_sha256(model)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **c.ADAMW_KWARGS)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    t_fc0 = time.perf_counter()
    frozen_cache = _precompute_train_frozen_cache(model, train_masked, device)
    frozen_precompute_sec = time.perf_counter() - t_fc0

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

    if resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("lock_sha256") != lock_sha or ckpt.get("unit") != dict(unit):
            raise RuntimeError(f"Resume identity mismatch for {uname}")
        model.load_trainable_state_dict(ckpt["trainable_model"])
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
        print(f"RESUME {uname} from_u={start_update} best_u={best_update} best_MAPE={best_score:.6f}", flush=True)
    else:
        tv0 = time.perf_counter()
        v0 = _eval_val_clean_live(model, val_clean, val_pack, device)
        val_sec_accum += time.perf_counter() - tv0
        print(f"INIT {uname} u=0 val_MAPE={v0['cert_point_MAPE']:.6f} (frozen_cache={frozen_precompute_sec:.2f}s)", flush=True)

    stop_requested = {"flag": False, "reason": ""}

    def _handle_sig(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    n_train = len(train_pack["ids"])
    batch_iter = t_r3.fair_batch_iterator(n_train, seed, start_update=start_update, effective_batch=c.EFFECTIVE_BATCH)
    loss_win = np.zeros(5, dtype=np.float64)
    loss_win_n = 0
    stop_reason = "max_steps_4000"
    update = start_update

    def _save_resume(cur_u: int) -> None:
        nonlocal io_sec_accum
        t0 = time.perf_counter()
        v2_c.atomic_torch_save(
            resume_path,
            {
                "lock_sha256": lock_sha,
                "unit": dict(unit),
                "update": int(cur_u),
                "trainable_model": model.trainable_state_dict(),
                "r10_checkpoint_sha256": r10_meta["checkpoint_sha256"],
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
            },
        )
        io_sec_accum += time.perf_counter() - t0

    try:
        for update in range(start_update + 1, c.MAX_STEPS + 1):
            batch_idx = next(batch_iter)
            aux_k = t_r3.aux_cutoff_for_update(update)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts0 = time.perf_counter()
            step_res = _train_step(model, optimizer, train_pack, train_masked, frozen_cache, batch_idx, aux_k, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - ts0
            train_sec_accum += dt_s
            step_ms_samples.append(dt_s * 1000.0)

            samples_seen += int(step_res["denoms"]["batch_size"])
            ls = step_res["losses"]
            loss_win += np.array([ls["L_Q100"], ls["L_A100"], ls["L_QK"], ls["L_AK"], ls["L_SOH"]], dtype=np.float64)
            loss_win_n += 1

            if update % c.VALIDATE_EVERY == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                vd = _eval_val_clean_live(model, val_clean, val_pack, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                val_sec_accum += time.perf_counter() - tv0

                mape = vd["cert_point_MAPE"]
                improved = (best_update == 0) or (mape < best_score - c.SOURCE_TIE_TOL)
                if improved:
                    best_score = mape
                    best_update = int(update)
                    no_improve_count = 0
                else:
                    if update <= c.EARLY_STOP_START:
                        no_improve_count = 0
                    else:
                        no_improve_count += 1

                should_stop = (update >= c.EARLY_STOP_MIN_STEP) and (no_improve_count >= c.EARLY_STOP_PATIENCE)
                if improved:
                    tio = time.perf_counter()
                    cand_name = f"best_u{update:04d}.pt"
                    cand_sha = v2_c.atomic_torch_save(
                        fit_dir / cand_name,
                        {
                            "lock_sha256": lock_sha,
                            "unit": dict(unit),
                            "update": int(update),
                            "source_native_point_MAPE": float(best_score),
                            "r10_checkpoint_sha256": r10_meta["checkpoint_sha256"],
                            "trainable_model": model.trainable_state_dict(),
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
                        "source_macro_MAPE": vd["cert_macro_MAPE"],
                        "best_update": int(best_update),
                        "best_source_native_point_MAPE": float(best_score),
                        "no_improve_count": int(no_improve_count),
                        "improved": bool(improved),
                        "samples": int(samples_seen),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "last_grad_norm_pre_clip": float(step_res["grad_norm_pre_clip"]),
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
                _save_resume(update)
                print(
                    f"UNIT {uname} u={update} val_MAPE={mape:.6f} (macro={vd['cert_macro_MAPE']:.4f}) "
                    f"best_u={best_update} best_MAPE={best_score:.6f} pat={no_improve_count} "
                    f"t_tr={train_sec_accum:.1f}s mem={alloc_mb:.0f}MB",
                    flush=True,
                )
                if should_stop:
                    stop_reason = "early_stop_patience_10_after_1500_min_2500"
                    break

            if stop_requested["flag"]:
                _save_resume(update)
                raise SystemExit(f"PAUSED:{uname}:u={update}:{stop_requested['reason']}")

        if best_ckpt_name is None or best_update <= 0:
            raise RuntimeError(f"No valid best checkpoint selected for {uname}")

        frozen_sha_after = _frozen_state_sha256(model)
        if frozen_sha_after != frozen_sha_before:
            raise RuntimeError(f"CRITICAL: Frozen anchor state mutated during training for {uname}")

        tio = time.perf_counter()
        last_sha = v2_c.atomic_torch_save(
            last_path,
            {
                "lock_sha256": lock_sha,
                "unit": dict(unit),
                "update": int(update),
                "r10_checkpoint_sha256": r10_meta["checkpoint_sha256"],
                "trainable_model": model.trainable_state_dict(),
            },
        )
        sel_obj = torch.load(fit_dir / best_ckpt_name, map_location="cpu", weights_only=False)
        sel_sha = v2_c.atomic_torch_save(selected_path, sel_obj)
        io_sec_accum += time.perf_counter() - tio

        model.load_trainable_state_dict(torch.load(selected_path, map_location=device, weights_only=False)["trainable_model"])
        tv0 = time.perf_counter()
        sel_vd = _eval_val_clean_live(model, val_clean, val_pack, device)
        val_sec_accum += time.perf_counter() - tv0
        replay_diff = abs(float(sel_vd["cert_point_MAPE"]) - float(best_score))
        if replay_diff > 1e-10:
            raise RuntimeError(f"Source replay diff {replay_diff} > 1e-10 for {uname}")

        tio = time.perf_counter()
        preds_sha = v2_c.atomic_npz_save(
            preds_path,
            queries=sel_vd["queries"],
            anchor=sel_vd["anchor"],
            ids=val_pack["ids"],
        )
        hist_sha = c.write_strict_json_atomic(hist_path, intervals)
        io_sec_accum += time.perf_counter() - tio

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        pb = model.parameter_breakdown()

        receipt = {
            "status": "COMPLETE",
            "spec_version": c.SPEC_VERSION,
            "unit": dict(unit),
            "lock_sha256": lock_sha,
            "init_state_sha256": init_sha,
            "r10_checkpoint_sha256": r10_meta["checkpoint_sha256"],
            "frozen_anchor_sha256_before": frozen_sha_before,
            "frozen_anchor_sha256_after": frozen_sha_after,
            "frozen_anchor_unchanged": frozen_sha_before == frozen_sha_after,
            "steps": int(update),
            "stop_reason": stop_reason,
            "samples": int(samples_seen),
            "parameters": pb,
            "best_update": int(best_update),
            "source_native_point_MAPE": float(best_score),
            "source_macro_MAPE": float(sel_vd["cert_macro_MAPE"]),
            "source_replay_diff": float(replay_diff),
            "best_ckpt_name": best_ckpt_name,
            "selected_checkpoint_sha256": sel_sha,
            "last_checkpoint_sha256": last_sha,
            "source_predictions_sha256": preds_sha,
            "history_sha256": hist_sha,
            "resume_count": int(resume_count),
            "target_reads": 0,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "precision": "fp32_tf32_off",
            "timing_sec": {
                "frozen_cache_precompute": round(frozen_precompute_sec, 3),
                "train": round(train_sec_accum, 3),
                "val": round(val_sec_accum, 3),
                "io": round(io_sec_accum, 3),
                "total": round(frozen_precompute_sec + train_sec_accum + val_sec_accum + io_sec_accum, 3),
                "mean_step_ms": round(float(np.mean(step_ms_samples)) if step_ms_samples else 0.0, 2),
            },
            "peak_vram_mb": {
                "allocated": round(peak_alloc, 2),
                "reserved": round(peak_res, 2),
            },
        }
        c.write_strict_json_atomic(fit_path, receipt)
        print(
            f"COMPLETE {uname} steps={update} best_u={best_update} val_MAPE={best_score:.6f} "
            f"total_s={receipt['timing_sec']['total']:.1f}s peak_MB={peak_alloc:.1f}",
            flush=True,
        )
        return receipt
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal source-only trainer for 8 OC-Mamba V3 units.")
    parser.add_argument("--folds", nargs="+", default=list(c.FOLDS), choices=list(c.FOLDS))
    parser.add_argument("--arms", nargs="+", default=list(c.NEW_ARMS), choices=list(c.NEW_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(c.SEEDS), choices=list(c.SEEDS))
    args = parser.parse_args()

    lock, lock_sha = verify_execution_lock()
    device = v2_c.get_device()
    t_r3.configure_fp32_precision(device)

    all_units = c.scheduled_units(include_a0=False)
    sel_units = [u for u in all_units if u["fold"] in args.folds and u["arm"] in args.arms and u["seed"] in args.seeds]
    if not sel_units:
        raise RuntimeError("No units selected.")

    data_cache: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    for unit in sel_units:
        fold = unit["fold"]
        if fold not in data_cache:
            data_cache[fold] = {
                "cal": obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH),
                "train_pack": v2_c.load_fold_data(fold, "train", allow_target=False),
                "val_pack": v2_c.load_fold_data(fold, "val", allow_target=False),
                "train_masked": v2_c.load_fold_static_cache(fold, "train", allow_target=False),
                "val_clean": v2_c.load_fold_static_cache(fold, "val", allow_target=False),
            }
        dc = data_cache[fold]
        receipt = train_unit(
            unit,
            lock=lock,
            lock_sha=lock_sha,
            cal=dc["cal"],
            train_pack=dc["train_pack"],
            val_pack=dc["val_pack"],
            train_masked=dc["train_masked"],
            val_clean=dc["val_clean"],
            device=device,
        )
        summary[unit["name"]] = {
            "best_update": receipt["best_update"],
            "steps": receipt["steps"],
            "val_point_MAPE": receipt["source_native_point_MAPE"],
            "val_macro_MAPE": receipt["source_macro_MAPE"],
            "total_seconds": receipt["timing_sec"]["total"],
        }

    print(json.dumps({"status": "ALL_SELECTED_COMPLETE", "units": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
