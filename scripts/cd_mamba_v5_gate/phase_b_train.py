"""Source-only GPU trainer & 4-worker parallel launcher for Streamlined Phase B (24 units, target_reads=0)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping

warnings.filterwarnings("ignore")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mamba_flow_fair_confirmation.train import epoch_order, update_selection
from scripts.psc_mamba2_v4 import common as v4c
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import seed_training
from scripts.degradation_information_audit import common as dc
from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import phase_b_data as pbd
from scripts.cd_mamba_v5_gate import phase_b_model as pbm

PHASE_B_MICROBATCH = 16


def scheduled_units() -> List[Dict[str, Any]]:
    units = []
    for fold in pbd.PHASE_B_DOMAINS:
        for arm in pbm.PHASE_B_ARMS:
            for seed in pbd.PHASE_B_SEEDS:
                units.append({
                    "name": f"{fold}__{arm}__{seed}",
                    "fold": fold,
                    "arm": arm,
                    "seed": int(seed),
                })
    return units


@torch.no_grad()
def evaluate_source_val(
    model: pbm.CDMambaV5StaticModel,
    val_pack: Mapping[str, np.ndarray],
    val_static: Mapping[str, np.ndarray] | None,
    scales: Mapping[str, Any] | None,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    n = len(val_pack["raw"])
    qr_t = torch.as_tensor(val_pack["query_records"], device=device)
    queries_list: List[np.ndarray] = []
    anchors_list: List[np.ndarray] = []
    for st in range(0, n, PHASE_B_MICROBATCH):
        en = min(st + PHASE_B_MICROBATCH, n)
        inp = pbm.extract_phase_b_inputs(val_pack, val_static, scales, slice(st, en), 100, device, arm=model.arm)
        out = model(**inp, query_records=qr_t, cutoff=100)
        queries_list.append(out["queries"].float().cpu().numpy().astype(np.float64))
        anchors_list.append(out["anchor"].float().cpu().numpy().astype(np.float64))

    q = np.concatenate(queries_list, axis=0)
    a = np.concatenate(anchors_list, axis=0)
    if not (np.isfinite(q).all() and np.isfinite(a).all()):
        raise FloatingPointError("Nonfinite validation predictions")
    dense = vc.dense_from_queries_with_anchor(q, a)
    scores, per_cell = metrics.score(
        dense, val_pack["target_encoded"], val_pack["score_mask"], val_pack["domains"], val_pack["ids"]
    )
    traj = dc.compute_trajectory_cell_metrics(dense, val_pack)
    anc_true = dc.encoded_to_native_soh(val_pack["target_encoded"])[:, dc.ANCHOR_IDX]
    anc_valid = np.asarray(val_pack["anchor_capacity_state"] == 1, dtype=bool)
    early_mask = anc_valid & (anc_true < 0.96)
    return {
        "queries": q,
        "learned_anchor": a,
        "prediction": dense,
        "point_MAPE": float(scores["full"]["point_MAPE"]),
        "macro_MAPE": float(scores["full"]["MAPE"]),
        "anchor_MAE": float(np.nanmean(traj["anchor_mae"])),
        "change_MAE": float(np.nanmean(traj["change_mae"])),
        "early_decay_n": int(np.sum(early_mask)),
        "early_decay_full_MAPE": float(np.nanmean(traj["full_mape"][early_mask])) if np.any(early_mask) else None,
        "early_decay_change_MAE": float(np.nanmean(traj["change_mae"][early_mask])) if np.any(early_mask) else None,
    }


def train_unit(fold: str, arm: str, seed: int) -> Dict[str, Any]:
    name = f"{fold}__{arm}__{seed}"
    fit_dir = pbd.PHASE_B_FITS / name
    fit_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = fit_dir / "fit.json"
    selected_path = fit_dir / "selected.pt"

    if receipt_path.is_file() and selected_path.is_file():
        old = v4c.read(receipt_path)
        if old.get("status") == "COMPLETE" and v4c.sha(selected_path) == old.get("selected_checkpoint_sha256"):
            print(f"[Train] Skipping COMPLETE {name} (u={old['selected_update']})", flush=True)
            return old

    pf = v4c.read(pbd.PHASE_B_CACHE / "preflight_summary.json")
    if pf.get("status") != "PASS":
        raise RuntimeError("Preflight has not passed; run phase_b_preflight.py first.")

    device = v4c.get_device()
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase B training")
    v4c.configure_fp32_determinism(device)

    train_pack = pbd.load_fold_pack(fold, "train", allow_target=False)
    val_pack = pbd.load_fold_pack(fold, "val", allow_target=False)
    train_static = pbd.load_static_cache(fold, "train") if arm != "Clean-Base" else None
    val_static = pbd.load_static_cache(fold, "val") if arm != "Clean-Base" else None
    scales = pbd.load_static_scales(fold) if arm != "Clean-Base" else None

    model, meta = pbm.build_phase_b_model(arm=arm, seed=seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=v4c.LR, betas=v4c.BETAS, eps=v4c.ADAM_EPS, weight_decay=v4c.WEIGHT_DECAY
    )
    seed_training(seed)

    qidx = np.asarray(train_pack["query_records"], dtype=np.int64) - 1
    valid_all = np.asarray(train_pack["loss_mask"][:, qidx], dtype=bool)
    amask_all = np.asarray(train_pack["anchor_capacity_state"] == 1, dtype=bool)
    bmask_all = valid_all & amask_all[:, None]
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
    stop_reason = f"max_steps_{v4c.MAX_UPDATES}"

    while updates < v4c.MAX_UPDATES:
        model.train()
        order = epoch_order(n_train, seed, epoch, v4c.SHUFFLE_TAG)
        if cursor >= n_train:
            epoch += 1
            cursor = 0
            order = epoch_order(n_train, seed, epoch, v4c.SHUFFLE_TAG)
        batch = order[cursor : cursor + v4c.EFFECTIVE_BATCH]
        cursor += len(batch)
        if cursor >= n_train:
            epoch += 1
            cursor = 0

        q_den = int(valid_all[batch].sum())
        a_den = int(amask_all[batch].sum())
        b_den = int(bmask_all[batch].sum())
        aux_cut = v4c.AUX_CUTOFFS[updates % len(v4c.AUX_CUTOFFS)]
        aux_amask = train_pack["capacity_state"][:, aux_cut - 1] == 1
        aux_a_den = int(aux_amask[batch].sum())
        aux_b_den = int((valid_all[batch] & aux_amask[batch][:, None]).sum())

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for st in range(0, len(batch), PHASE_B_MICROBATCH):
            mb = batch[st : st + PHASE_B_MICROBATCH]
            tot_l, _ = pbm.compute_b2_loss(
                model,
                train_pack,
                train_static,
                scales,
                mb,
                aux_cut,
                q_den,
                a_den,
                b_den,
                q_den,
                aux_a_den,
                aux_b_den,
                device,
            )
            if not bool(torch.isfinite(tot_l)):
                raise RuntimeError(f"Nonfinite loss on {name} at update {updates + 1}")
            tot_l.backward()
            step_loss += float(tot_l.detach().item())

        all_finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if not all_finite:
            raise RuntimeError(f"Nonfinite gradient on {name} at update {updates + 1}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), v4c.GRAD_CLIP)
        optimizer.step()
        updates += 1

        if updates % v4c.VALIDATE_EVERY == 0:
            val_out = evaluate_source_val(model, val_pack, val_static, scales, device)
            score = val_out["point_MAPE"]
            best_score, best_update, stale, improved = update_selection(
                score,
                updates,
                best_score,
                best_update,
                stale,
                {
                    "checkpoint_tie_tolerance": v4c.SOURCE_TIE_TOL,
                    "minimum_successful_updates": v4c.EARLY_STOP_MIN_STEP,
                },
            )
            history.append({
                "update": int(updates),
                "train_loss": float(step_loss),
                "val_point_MAPE": float(score),
                "val_macro_MAPE": float(val_out["macro_MAPE"]),
                "val_anchor_MAE": float(val_out["anchor_MAE"]),
                "val_change_MAE": float(val_out["change_MAE"]),
                "selected": bool(improved),
                "best_update": int(best_update),
                "stale": int(stale),
            })
            if improved:
                v4c.atomic_torch_save(
                    selected_path,
                    {
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "selected_update": int(best_update),
                        "best_val_point_MAPE": float(best_score),
                        "initial_state_sha256": meta["initial_state_sha256"],
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                )
                print(
                    f"[Train] {name} u={updates:4d} NEW BEST pMAPE={score:.5f} ancMAE={val_out['anchor_MAE']:.5f} chgMAE={val_out['change_MAE']:.5f}",
                    flush=True,
                )
            elif updates % 500 == 0:
                print(
                    f"[Train] {name} u={updates:4d} pMAPE={score:.5f} (best={best_score:.5f}@{best_update}, stale={stale})",
                    flush=True,
                )

            if updates > v4c.EARLY_STOP_MIN_STEP and stale >= v4c.EARLY_STOP_PATIENCE:
                stop_reason = "early_stop_patience_10_after_1500_min_2500"
                break

    train_seconds = float(time.perf_counter() - t_start)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    ckpt = torch.load(selected_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    final_val = evaluate_source_val(model, val_pack, val_static, scales, device)
    assert abs(final_val["point_MAPE"] - best_score) <= 1e-9

    val_npz_sha = v4c.atomic_npz_save(
        fit_dir / "source_validation.npz",
        queries=final_val["queries"],
        learned_anchor=final_val["learned_anchor"],
        prediction=final_val["prediction"],
    )
    hist_sha = v4c.write_strict_json_atomic(fit_dir / "history.json", history)

    receipt = {
        "status": "COMPLETE",
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "device_name": torch.cuda.get_device_name(device),
        "precision": "FP32",
        "tf32_allowed": False,
        "target_reads": 0,
        "parameters": meta["parameters"],
        "trainable_parameters": meta["trainable_parameters"],
        "initial_state_sha256": meta["initial_state_sha256"],
        "selected_update": int(best_update),
        "total_updates": int(updates),
        "stop_reason": stop_reason,
        "train_seconds": train_seconds,
        "sec_per_update": train_seconds / max(updates, 1),
        "peak_vram_mb": peak_vram_mb,
        "best_val_point_MAPE": float(final_val["point_MAPE"]),
        "best_val_macro_MAPE": float(final_val["macro_MAPE"]),
        "val_anchor_MAE": float(final_val["anchor_MAE"]),
        "val_change_MAE": float(final_val["change_MAE"]),
        "val_early_decay_n": int(final_val["early_decay_n"]),
        "val_early_decay_full_MAPE": final_val["early_decay_full_MAPE"],
        "val_early_decay_change_MAE": final_val["early_decay_change_MAE"],
        "selected_checkpoint_sha256": v4c.sha(selected_path),
        "source_validation_sha256": val_npz_sha,
        "history_sha256": hist_sha,
    }
    v4c.write_strict_json_atomic(receipt_path, receipt)
    print(f"[Train] DONE {name} in {train_seconds:.1f}s (best@{best_update}, pMAPE={best_score:.5f}, vram={peak_vram_mb:.1f}MB)", flush=True)
    return receipt


def _run_subprocess(unit: Dict[str, Any]) -> int:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--fold", unit["fold"],
        "--arm", unit["arm"],
        "--seed", str(unit["seed"]),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Unit failed: {unit['name']} rc={res.returncode}")
    return res.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=str, default=None)
    parser.add_argument("--arm", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4, help="Concurrent GPU worker processes on cuda:0")
    args = parser.parse_args()

    if args.fold and args.arm and args.seed is not None:
        train_unit(args.fold, args.arm, args.seed)
        return

    units = scheduled_units()
    print(f"[PhaseBTrain] Launching {len(units)} units across workers={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_run_subprocess, u): u["name"] for u in units}
        for fut in as_completed(futs):
            uname = futs[fut]
            fut.result()
            print(f"[PhaseBTrain] Confirmed completion of {uname}", flush=True)


if __name__ == "__main__":
    main()
