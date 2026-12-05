"""Source-only formal trainer and EXECUTION_LOCK writer for PSC-Mamba2 V4 (strictly target_reads = 0)."""
from __future__ import annotations

import argparse
import gc
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.mamba_flow_fair_confirmation.train import epoch_order, update_selection
from scripts.shared_degradation_state_v1.data import ROOT, read, sha
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import seed_training
from . import common as c
from .model import PSCMamba2V4Model, build_model, extract_model_inputs
from .observations import calibrate_source_scales, compute_observations_and_clock
from .preflight import compute_v4_batch_loss


LOCKED_SOURCE_FILES: Tuple[str, ...] = (
    "scripts/psc_mamba2_v4/common.py",
    "scripts/psc_mamba2_v4/observations.py",
    "scripts/psc_mamba2_v4/ssm.py",
    "scripts/psc_mamba2_v4/model.py",
    "scripts/psc_mamba2_v4/trainer.py",
)

FAIR_CFG: Dict[str, Any] = {
    "optimizer": "AdamW",
    "learning_rate": c.LR,
    "weight_decay": c.WEIGHT_DECAY,
    "betas": list(c.BETAS),
    "eps": c.ADAM_EPS,
    "gradient_clip": c.GRAD_CLIP,
    "precision": "FP32",
    "tf32_allowed": False,
    "batch_size": c.EFFECTIVE_BATCH,
    "microbatch": c.MICROBATCH,
    "max_successful_updates": c.MAX_UPDATES,
    "validation_every_successful_updates": c.VALIDATE_EVERY,
    "minimum_successful_updates": c.EARLY_STOP_MIN_STEP,
    "patience_validations": c.EARLY_STOP_PATIENCE,
    "checkpoint_tie_tolerance": c.SOURCE_TIE_TOL,
    "shuffle_seed_tag": c.SHUFFLE_TAG,
    "source_selection": "full_K100_native_point_weighted_MAPE",
}


def write_execution_lock(*, required_gpu_model: str = "NVIDIA RTX A6000") -> Dict[str, Any]:
    """Verify preflight PASS, hash all source/init artifacts, and write EXECUTION_LOCK.json."""
    preflight_path = c.RESEARCH_DIR / "PREFLIGHT_SUMMARY.json"
    if not preflight_path.is_file():
        raise FileNotFoundError("Run python -m scripts.psc_mamba2_v4.preflight before locking.")
    pf = read(preflight_path)
    if pf.get("overall_status") != "PASS_CORE_GATES_READY_FOR_LOCK_AUDIT":
        raise RuntimeError(f"Cannot lock: preflight status={pf.get('overall_status')!r}")
    if int(pf.get("target_reads", -1)) != 0:
        raise RuntimeError("Preflight recorded nonzero target_reads.")

    code_shas = {rel: sha(ROOT / rel) for rel in LOCKED_SOURCE_FILES}
    scales_shas = {fold: sha(c.OBS_CACHE_DIR / f"{fold}_scales.json") for fold in c.FOLDS}
    obs_shas = {
        f"{fold}/{role}": sha(c.OBS_CACHE_DIR / f"{fold}_{role}_obs.npz")
        for fold in c.FOLDS
        for role in ("train", "val")
    }

    init_shas: Dict[str, Any] = {}
    for arm in c.ARMS:
        for seed in c.SEEDS:
            _, meta = build_model(arm, seed=int(seed))
            init_shas[f"{arm}/{int(seed)}"] = {
                "parameters": meta["parameters"],
                "trainable_parameters": meta["trainable_parameters"],
                "initial_state_sha256": meta["initial_state_sha256"],
            }

    lock_obj = {
        "spec_version": c.SPEC_VERSION,
        "status": "LOCKED_FOR_FORMAL_SOURCE_TRAINING",
        "target_reads_during_preflight_and_lock": 0,
        "required_gpu_model": required_gpu_model,
        "code_sha256": code_shas,
        "preflight_summary_sha256": sha(preflight_path),
        "source_scales_sha256": scales_shas,
        "source_obs_cache_sha256": obs_shas,
        "scorer_sha256": c.EXPECTED_SCORER_SHA256,
        "initial_models": init_shas,
        "training_contract": FAIR_CFG,
        "subgroups_source_val": {
            "plateau": "0.96 <= anchor_SOH_100 <= 1.02",
            "significant_early_decay": "anchor_SOH_100 < 0.96",
            "capacity_recovery": "anchor_SOH_100 > 1.02",
            "RWTH": "domain == 'RWTH'",
            "sample_sufficiency_min_cells": 10,
            "early_decay_risk_threshold_vs_m0": 0.05,
        },
        "decision_gates": {
            "gate_A": {
                "min_mean_change_mae_rel_gain_vs_const": 0.03,
                "min_mean_change_mae_rel_gain_vs_learned": 0.03,
                "min_unit_wins_of_4": 3,
                "require_non_worsening_mean_change_mse": True,
                "max_domain_2seed_change_mae_worsening": 0.05,
            },
            "gate_B": {
                "min_mean_full_mape_rel_gain_vs_m0": 0.05,
                "min_mean_full_mape_rel_gain_vs_m1g": 0.03,
                "min_mean_full_mape_rel_gain_vs_const": 0.03,
                "min_mean_full_mape_rel_gain_vs_learned": 0.03,
                "max_domain_2seed_full_mape_worsening_vs_m0": 0.05,
            },
        },
        "units": c.scheduled_units(),
    }
    lock_sha = c.write_strict_json_atomic(c.LOCK_PATH, lock_obj)
    print(f"[Lock] Wrote {c.LOCK_PATH} sha256={lock_sha[:16]}...", flush=True)
    return lock_obj


def verify_lock() -> tuple[Dict[str, Any], str]:
    if not c.LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {c.LOCK_PATH}; run with --write-lock first.")
    lock = read(c.LOCK_PATH)
    lock_sha = sha(c.LOCK_PATH)
    for rel, expected in lock["code_sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"LOCK_CODE_MISMATCH: {rel} {actual} != {expected}")
    if int(lock.get("target_reads_during_preflight_and_lock", -1)) != 0:
        raise RuntimeError("LOCK_VIOLATION: target_reads != 0")
    return lock, lock_sha


def _load_or_build_source_obs(fold: str, role: str, pack: Mapping[str, np.ndarray], lock: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    scales_path = c.OBS_CACHE_DIR / f"{fold}_scales.json"
    obs_path = c.OBS_CACHE_DIR / f"{fold}_{role}_obs.npz"
    if obs_path.is_file():
        if sha(obs_path) == lock["source_obs_cache_sha256"][f"{fold}/{role}"]:
            with np.load(obs_path, allow_pickle=False) as zf:
                return {k: zf[k] for k in zf.files}
    if scales_path.is_file() and sha(scales_path) == lock["source_scales_sha256"][fold]:
        scales = read(scales_path)
    elif role == "train":
        scales = calibrate_source_scales(pack["physical"], pack["point_mask"])
    else:
        raise FileNotFoundError(f"Missing source scales at {scales_path}")
    return compute_observations_and_clock(pack["physical"], pack["point_mask"], scales, cutoff=100)


@torch.no_grad()
def evaluate_source_val(
    model: PSCMamba2V4Model,
    val_pack: Mapping[str, np.ndarray],
    val_obs: Mapping[str, np.ndarray] | None,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    n = len(val_pack["raw"])
    qr_t = torch.as_tensor(val_pack["query_records"], device=device)
    queries_list: List[np.ndarray] = []
    anchors_list: List[np.ndarray] = []
    for st in range(0, n, c.MICROBATCH):
        en = min(st + c.MICROBATCH, n)
        inp = extract_model_inputs(val_pack, val_obs, slice(st, en), device, arm=model.arm)
        out = model(**inp, query_records=qr_t, cutoff=100)
        queries_list.append(out["queries"].float().cpu().numpy().astype(np.float64))
        anchors_list.append(out["anchor"].float().cpu().numpy().astype(np.float64))

    q = np.concatenate(queries_list, axis=0)
    a = np.concatenate(anchors_list, axis=0)
    if not (np.isfinite(q).all() and np.isfinite(a).all()):
        raise FloatingPointError("Nonfinite validation predictions")
    dense = metrics.dense_from_queries(q)
    scores, _ = metrics.score(dense, val_pack["target_encoded"], val_pack["score_mask"], val_pack["domains"], val_pack["ids"])
    return {
        "queries": q,
        "learned_anchor": a,
        "prediction": dense,
        "point_MAPE": float(scores["full"]["point_MAPE"]),
        "macro_MAPE": float(scores["full"]["MAPE"]),
        "scores": scores,
    }


def train_unit(unit: Dict[str, Any], *, allow_non_a6000: bool = False) -> Dict[str, Any]:
    lock, lock_sha = verify_lock()
    device = c.get_device()
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for formal training")
    c.configure_fp32_determinism(device)
    gpu_name = torch.cuda.get_device_name(device)
    req_gpu = str(lock.get("required_gpu_model", "NVIDIA RTX A6000"))
    if (not allow_non_a6000) and (req_gpu not in gpu_name):
        raise RuntimeError(f"GPU_MODEL_MISMATCH: got {gpu_name!r}, locked {req_gpu!r}")

    name = unit["name"]
    fold = unit["fold"]
    arm = unit["arm"]
    seed = int(unit["seed"])

    fit_dir = c.FITS_DIR / name
    fit_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = fit_dir / "fit.json"
    selected_path = fit_dir / "selected.pt"
    if receipt_path.is_file() and selected_path.is_file():
        old = read(receipt_path)
        if (
            old.get("status") == "COMPLETE"
            and old.get("lock_sha256") == lock_sha
            and sha(selected_path) == old.get("selected_checkpoint_sha256")
        ):
            print(f"[Train] Skipping already COMPLETE {name} (selected_update={old['selected_update']})", flush=True)
            return old

    # Strictly source-only packs
    train_pack = c.load_fold_pack(fold, "train", allow_target=False)
    val_pack = c.load_fold_pack(fold, "val", allow_target=False)
    train_obs = _load_or_build_source_obs(fold, "train", train_pack, lock) if arm != "M0" else None
    val_obs = _load_or_build_source_obs(fold, "val", val_pack, lock) if arm != "M0" else None

    model, meta = build_model(arm=arm, seed=seed)
    expected_init = lock["initial_models"][f"{arm}/{seed}"]["initial_state_sha256"]
    if meta["initial_state_sha256"] != expected_init:
        raise RuntimeError(f"Init SHA256 mismatch for {name}: {meta['initial_state_sha256']} != {expected_init}")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=c.LR,
        betas=c.BETAS,
        eps=c.ADAM_EPS,
        weight_decay=c.WEIGHT_DECAY,
    )
    seed_training(seed)

    qidx = np.asarray(train_pack["query_records"], dtype=np.int64) - 1
    valid_all = np.asarray(train_pack["loss_mask"][:, qidx], dtype=bool)
    amask_all = np.asarray(train_pack["anchor_capacity_state"] == 1, dtype=bool)
    n_train = len(train_pack["raw"])

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    updates = 0
    epoch = 1
    cursor = 0
    best_score = float("inf")
    best_update = 0
    stale = 0
    history: List[Dict[str, Any]] = []
    stop_reason = "max_steps_4000"
    last_val_out: Dict[str, Any] | None = None

    while updates < c.MAX_UPDATES:
        model.train()
        order = epoch_order(n_train, seed, epoch, c.SHUFFLE_TAG)
        if cursor >= n_train:
            epoch += 1
            cursor = 0
            order = epoch_order(n_train, seed, epoch, c.SHUFFLE_TAG)
        batch = order[cursor : cursor + c.EFFECTIVE_BATCH]
        cursor += len(batch)
        if cursor >= n_train:
            epoch += 1
            cursor = 0

        q_den = int(valid_all[batch].sum())
        a_den = int(amask_all[batch].sum())
        aux_cut = c.AUX_CUTOFFS[updates % len(c.AUX_CUTOFFS)]
        aux_amask = train_pack["capacity_state"][:, aux_cut - 1] == 1
        aux_a_den = int(aux_amask[batch].sum())

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for st in range(0, len(batch), c.MICROBATCH):
            mb = batch[st : st + c.MICROBATCH]
            tot_l, _, _ = compute_v4_batch_loss(
                model, train_pack, train_obs, mb, aux_cut, q_den, a_den, aux_a_den, device
            )
            if not bool(torch.isfinite(tot_l)):
                raise RuntimeError(f"Nonfinite loss on {name} at update {updates + 1}")
            tot_l.backward()
            step_loss += float(tot_l.detach().item())

        all_finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if not all_finite:
            raise RuntimeError(f"Nonfinite FP32 gradient on {name} at update {updates + 1}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
        optimizer.step()
        updates += 1

        if updates % c.VALIDATE_EVERY == 0:
            val_out = evaluate_source_val(model, val_pack, val_obs, device)
            score = val_out["point_MAPE"]
            best_score, best_update, stale, improved = update_selection(
                score,
                updates,
                best_score,
                best_update,
                stale,
                {
                    "checkpoint_tie_tolerance": c.SOURCE_TIE_TOL,
                    "minimum_successful_updates": c.EARLY_STOP_MIN_STEP,
                },
            )
            history.append(
                {
                    "update": int(updates),
                    "train_loss": float(step_loss),
                    "val_point_MAPE": float(score),
                    "val_macro_MAPE": float(val_out["macro_MAPE"]),
                    "selected": bool(improved),
                    "best_update": int(best_update),
                    "stale": int(stale),
                }
            )
            if improved:
                c.atomic_torch_save(
                    selected_path,
                    {
                        "unit": unit,
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "selected_update": int(best_update),
                        "best_val_point_MAPE": float(best_score),
                        "initial_state_sha256": meta["initial_state_sha256"],
                        "lock_sha256": lock_sha,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                )
                last_val_out = val_out
                print(
                    f"[Train] {name} u={updates:4d} NEW BEST point_MAPE={score:.5f} macro={val_out['macro_MAPE']:.5f}",
                    flush=True,
                )
            elif updates % 500 == 0:
                print(
                    f"[Train] {name} u={updates:4d} point_MAPE={score:.5f} (best={best_score:.5f}@{best_update}, stale={stale})",
                    flush=True,
                )

            if updates > c.EARLY_STOP_MIN_STEP and stale >= c.EARLY_STOP_PATIENCE:
                stop_reason = "early_stop_patience_10_after_1500_min_2500"
                break

    train_seconds = float(time.perf_counter() - t_start)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    # Reload selected checkpoint and re-verify source_validation.npz
    ckpt = torch.load(selected_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    final_val = evaluate_source_val(model, val_pack, val_obs, device)
    assert abs(final_val["point_MAPE"] - best_score) <= 1e-9

    val_npz_path = fit_dir / "source_validation.npz"
    val_npz_sha = c.atomic_npz_save(
        val_npz_path,
        queries=final_val["queries"],
        learned_anchor=final_val["learned_anchor"],
        prediction=final_val["prediction"],
        target_encoded=val_pack["target_encoded"],
        score_mask=val_pack["score_mask"],
        ids=val_pack["ids"],
        domains=val_pack["domains"],
    )
    hist_sha = c.write_strict_json_atomic(fit_dir / "history.json", history)
    sel_sha = sha(selected_path)

    receipt = {
        "status": "COMPLETE",
        "target_reads": 0,
        "unit": unit,
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "device_name": gpu_name,
        "precision": "FP32",
        "tf32_allowed": False,
        "parameters": int(meta["parameters"]),
        "trainable_parameters": int(meta["trainable_parameters"]),
        "selected_update": int(best_update),
        "total_updates": int(updates),
        "stop_reason": stop_reason,
        "best_val_point_MAPE": float(final_val["point_MAPE"]),
        "best_val_macro_MAPE": float(final_val["macro_MAPE"]),
        "train_seconds": train_seconds,
        "sec_per_update": float(train_seconds / max(updates, 1)),
        "peak_vram_mb": peak_vram_mb,
        "initial_state_sha256": meta["initial_state_sha256"],
        "selected_checkpoint_sha256": sel_sha,
        "source_validation_sha256": val_npz_sha,
        "history_sha256": hist_sha,
        "lock_sha256": lock_sha,
    }
    c.write_strict_json_atomic(receipt_path, receipt)
    del model, optimizer, ckpt, train_pack, val_pack, train_obs, val_obs, last_val_out
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Train] COMPLETE {name} sel_u={best_update} best_val={final_val['point_MAPE']:.5f} time={train_seconds:.1f}s", flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-lock", action="store_true")
    parser.add_argument("--folds", nargs="+", default=list(c.FOLDS))
    parser.add_argument("--arms", nargs="+", default=list(c.ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(c.SEEDS))
    parser.add_argument("--allow-non-a6000", action="store_true")
    args = parser.parse_args()

    if args.write_lock:
        write_execution_lock()
        return

    for u in c.scheduled_units():
        if u["fold"] in args.folds and u["arm"] in args.arms and u["seed"] in args.seeds:
            train_unit(u, allow_non_a6000=args.allow_non_a6000)


if __name__ == "__main__":
    main()
