"""P1-B4 source-only runner for C0, C1 NoSin and C2 KRH-NoKnee."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_p1b3 import core as b3_c
from scripts.eo_ddssm_p1b3 import preflight as b3_pf
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write

RESEARCH_DIR = ROOT / "research" / "eo_ddssm_p1b4"
CACHE_DIR = ROOT / ".cache" / "eo_ddssm_p1b4"
FITS_DIR = CACHE_DIR / "fits"
LOCK_PATH = RESEARCH_DIR / "P1B4_EXECUTION_LOCK.json"
MANIFEST_PATH = RESEARCH_DIR / "P1B4_SPLIT_MANIFEST.json"
PREFLIGHT_PATH = RESEARCH_DIR / "P1B4_PREFLIGHT.json"
SEAL_PATH = RESEARCH_DIR / "P1B4_SOURCE_SELECTIONS_SEALED.json"
FOLDS = ("ISU_ILCC", "MATR")
SEEDS = (2024, 1234)
ARMS = ("B4-C0", "B4-C1", "B4-C2")


def units() -> list[dict[str, Any]]:
    return [
        {
            "name": f"{fold}__{arm}__{seed}",
            "fold": fold,
            "arm": arm,
            "seed": int(seed),
            "time_mode": "no_sin" if arm == "B4-C1" else "original",
            "dynamics_mode": "krh_no_knee" if arm == "B4-C2" else "query",
        }
        for fold in FOLDS for seed in SEEDS for arm in ARMS
    ]


def split_spec(fold: str, pack: Mapping[str, np.ndarray]) -> dict[str, Any]:
    from scripts.eo_ddssm_p1b4_0_coverage_audit import split_indices

    fit, sel, ev, by_domain = split_indices(pack, fold)
    qrec = np.asarray(pack["query_records"], dtype=np.int64)
    qm = np.asarray(pack["query_loss_mask"], dtype=bool)
    am = np.asarray(pack["anchor_mask"], dtype=bool)
    cand = b3_c._evaluate_quantile_candidate(70.0, qrec, qm[fit], am[fit], qm[sel])
    expected_cut = 680 if fold == "ISU_ILCC" else 911
    if int(cand["c_cut_abs_cycle"]) != expected_cut:
        raise RuntimeError(f"registered C_cut mismatch for {fold}: {cand}")
    return {
        "fold": fold, "split_seed": 20261129, "fit_indices": fit.tolist(),
        "select_indices": sel.tolist(), "eval_indices": ev.tolist(),
        "fit_cells": int(len(fit)), "select_cells": int(len(sel)), "eval_cells": int(len(ev)),
        "by_domain": by_domain, "selected_quantile_pct": 70.0,
        "c_cut_abs_cycle": int(cand["c_cut_abs_cycle"]),
        "strict_outside_min_abs_cycle_at_K100": int(cand["strict_rel_outside_min_abs_cycle_at_K100"]),
        "candidate": cand,
        "fit_select_eval_disjoint": len(set(fit.tolist()) & set(sel.tolist()) | set(fit.tolist()) & set(ev.tolist()) | set(sel.tolist()) & set(ev.tolist())) == 0,
    }


def slice_cache(cache: Mapping[str, Any], indices: Sequence[int]) -> dict[str, np.ndarray]:
    return b3_c.slice_static_cache(cache, np.asarray(indices, dtype=np.int64))


def slice_role_pack_full(pack: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    """Slice a role pack without truncating labels for post-seal scoring."""
    idx = np.asarray(indices, dtype=np.int64)
    n = int(np.asarray(pack["ids"]).shape[0])
    out: dict[str, Any] = {}
    for key, value in pack.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
            out[key] = np.ascontiguousarray(value[idx])
        elif isinstance(value, np.ndarray):
            out[key] = value.copy()
        else:
            out[key] = value
    return out


def postseal_eval_metrics(model: r_mod.P1BAsymmetricModel, clean: Mapping[str, np.ndarray], pack: Mapping[str, Any], c_cut: int, strict_boundary: int, device: torch.device) -> dict[str, float]:
    """Score full held-out labels after source selection, including strict outside."""
    pred = p1b1._predict_clean_p1b(model, clean, device)
    scorer = t_r3.load_certified_scorer()
    dense_enc = scorer.dense_from_queries(pred["queries"])
    native_pred = 0.8 + 0.2 * dense_enc.astype(np.float64)
    native_true = 0.8 + 0.2 * np.asarray(pack["target_encoded"], dtype=np.float64)
    cycles = np.arange(native_true.shape[1], dtype=np.int64) + 1
    base = np.asarray(pack["score_mask"], dtype=bool) & np.isfinite(native_true) & (native_true > 0.01)
    inside = base & (cycles[None, :] >= 101) & (cycles[None, :] <= int(c_cut))
    outside = base & (cycles[None, :] > int(strict_boundary))
    anchor_true = 0.8 + 0.2 * np.asarray(pack["anchor_label_encoded"], dtype=np.float64)
    anchor_pred = 0.8 + 0.2 * pred["anchor"].astype(np.float64)
    anchor_valid = np.asarray(pack["anchor_capacity_state"], dtype=bool) & np.isfinite(anchor_true)

    def aggregate(mask: np.ndarray) -> dict[str, float]:
        err = native_pred - native_true
        rel = np.abs(err) / np.maximum(np.abs(native_true), 1e-8) * 100.0
        cell_abs: list[float] = []
        cell_sq: list[float] = []
        cell_mape: list[float] = []
        change_abs: list[float] = []
        change_bias: list[float] = []
        for i in range(mask.shape[0]):
            mi = mask[i]
            if mi.any():
                cell_abs.append(float(np.abs(err[i, mi]).mean()))
                cell_sq.append(float((err[i, mi] ** 2).mean()))
                cell_mape.append(float(rel[i, mi].mean()))
                ce = (native_pred[i, mi] - anchor_pred[i]) - (native_true[i, mi] - anchor_true[i])
                change_abs.append(float(np.abs(ce).mean()))
                change_bias.append(float(ce.mean()))
        if not cell_abs:
            return {"cells": 0.0, "points": 0.0, "MAPE_point": float("nan"), "MAPE_cell": float("nan"), "MAE_cell": float("nan"), "RMSE_cell": float("nan"), "change_MAE_cell": float("nan"), "change_bias_cell": float("nan")}
        return {"cells": float(len(cell_abs)), "points": float(mask.sum()), "MAPE_point": float(rel[mask].mean()), "MAPE_cell": float(np.mean(cell_mape)), "MAE_cell": float(np.mean(cell_abs)), "RMSE_cell": float(np.sqrt(np.mean(cell_sq))), "change_MAE_cell": float(np.mean(change_abs)), "change_bias_cell": float(np.mean(change_bias))}

    cell_rows: list[dict[str, Any]] = []
    err = native_pred - native_true
    rel = np.abs(err) / np.maximum(np.abs(native_true), 1e-8) * 100.0
    for i in range(base.shape[0]):
        row: dict[str, Any] = {"cell_index": int(i)}
        for label, mask in (("inside", inside), ("strict_outside", outside)):
            mi = mask[i]
            if mi.any():
                row[f"{label}_MAPE"] = float(rel[i, mi].mean())
                row[f"{label}_MAE"] = float(np.abs(err[i, mi]).mean())
                ce = (native_pred[i, mi] - anchor_pred[i]) - (native_true[i, mi] - anchor_true[i])
                row[f"{label}_change_MAE"] = float(np.abs(ce).mean())
                row[f"{label}_change_bias"] = float(ce.mean())
                row[f"{label}_points"] = int(mi.sum())
            else:
                row[f"{label}_MAPE"] = float("nan")
                row[f"{label}_MAE"] = float("nan")
                row[f"{label}_change_MAE"] = float("nan")
                row[f"{label}_change_bias"] = float("nan")
                row[f"{label}_points"] = 0
        row["anchor_MAE"] = float(abs(anchor_pred[i] - anchor_true[i])) if anchor_valid[i] else float("nan")
        row["anchor_bias"] = float(anchor_pred[i] - anchor_true[i]) if anchor_valid[i] else float("nan")
        cell_rows.append(row)

    out: dict[str, Any] = {}
    for label, mask in (("inside", inside), ("strict_outside", outside)):
        for key, value in aggregate(mask).items():
            out[f"{label}_{key}"] = value
    out["anchor_MAE_native"] = float(np.mean(np.abs(anchor_pred[anchor_valid] - anchor_true[anchor_valid]))) if anchor_valid.any() else float("nan")
    out["anchor_bias_native"] = float(np.mean(anchor_pred[anchor_valid] - anchor_true[anchor_valid])) if anchor_valid.any() else float("nan")
    out["_cell_rows"] = cell_rows
    return out


def cmd_lock(args: argparse.Namespace) -> None:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    folds: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        pack = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        sp = split_spec(fold, pack)
        folds[fold] = sp
        rows.append({"fold": fold, "train_cells": len(pack["ids"]), "fit_cells": sp["fit_cells"], "select_cells": sp["select_cells"], "eval_cells": sp["eval_cells"], "disjoint": sp["fit_select_eval_disjoint"], "target_reads": 0})
    manifest = {"spec_version": "eo_ddssm_p1b4_v1", "target_reads": 0, "folds": folds}
    p1a_c.write_json(MANIFEST_PATH, manifest)
    head, branch = p1a_c.git_head_and_branch()
    lock = {
        "spec_version": "eo_ddssm_p1b4_v1", "branch": branch, "base_commit": head,
        "folds": list(FOLDS), "seeds": list(SEEDS), "arms": list(ARMS), "units": units(),
        "manifest_sha256": sha(MANIFEST_PATH), "target_reads": 0, "source_val_reads_before_seal": 0,
        "fixed_split": "source-train domain-stratified 65/15/20, seed 20261129, 70th-percentile fit-only cutoff",
        "training_contract": {"optimizer": "AdamW", **t_r3.ADAMW_KWARGS, "effective_batch": t_r3.EFFECTIVE_BATCH, "microbatch": t_r3.MICROBATCH, "max_steps": t_r3.MAX_STEPS, "validate_every": t_r3.VALIDATE_EVERY, "early_stop_start": t_r3.EARLY_STOP_START, "early_stop_min_step": t_r3.EARLY_STOP_MIN_STEP, "early_stop_patience": t_r3.EARLY_STOP_PATIENCE, "aux_cutoffs": list(t_r3.AUX_CUTOFFS), "aux_weight": t_r3.AUX_WEIGHT, "selection": "internal source-train select K100 native point-weighted MAPE", "exclude_update_0": True, "lambda_V": 0.0, "precision": "FP32_TF32_OFF"},
        "parameter_contract": {"B4-C0": 101459, "B4-C1": 101459, "B4-C2": 109974, "C2_added_controller": 8515},
        "checks": rows,
    }
    lock_sha = p1a_c.write_json(LOCK_PATH, lock)
    print(json.dumps({"status": "LOCKED", "lock_sha256": lock_sha, "target_reads": 0, "checks": rows}, indent=2), flush=True)


def make_model(unit: Mapping[str, Any], cal: Mapping[str, Any], device: torch.device) -> r_mod.P1BAsymmetricModel:
    model = r_mod.P1BAsymmetricModel("Route-10", cal, seed=int(unit["seed"]), time_mode=str(unit["time_mode"]), dynamics_mode=str(unit["dynamics_mode"])).to(device=device, dtype=torch.float32)
    expected = 109974 if unit["arm"] == "B4-C2" else 101459
    if model.parameter_count() != expected:
        raise RuntimeError(f"{unit['name']} parameters {model.parameter_count()} != {expected}")
    return model


def select_metric(model: r_mod.P1BAsymmetricModel, clean: Mapping[str, np.ndarray], pack: Mapping[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    return b3_pf._eval_trunc_select_metrics(model, clean, pack, t_r3.load_certified_scorer(), device)


def rng_state() -> dict[str, Any]:
    out: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available(): out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and "cuda" in state: torch.cuda.set_rng_state_all(state["cuda"])


def train_unit(
    unit: Mapping[str, Any], *, lock_sha: str, cal: Mapping[str, Any],
    fit_pack: Mapping[str, Any], sel_pack: Mapping[str, Any],
    fit_masked: Mapping[str, Any], sel_clean: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    uname = str(unit["name"])
    fdir = FITS_DIR / uname
    fdir.mkdir(parents=True, exist_ok=True)
    receipt_path = fdir / "fit.json"
    selected_path = fdir / "selected.pt"
    resume_path = fdir / "resume.pt"
    history_path = fdir / "history.json"
    if receipt_path.is_file() and selected_path.is_file():
        rec = read(receipt_path)
        if rec.get("status") == "COMPLETE" and rec.get("lock_sha256") == lock_sha:
            print(f"SKIP COMPLETE {uname} best_u={rec['best_update']} select_MAPE={rec['select_MAPE']:.6f}", flush=True)
            return rec
        raise RuntimeError(f"existing receipt is incomplete or mismatched: {receipt_path}")

    t_r3.configure_fp32_precision(device)
    model = make_model(unit, cal, device)
    init_sha = p1a_c.model_state_sha256(model)
    optimizer = t_r3.build_optimizer(model)
    torch.manual_seed(int(unit["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(unit["seed"]))
        torch.cuda.reset_peak_memory_stats(device)

    start = 0
    best_score = float("inf")
    best_update = 0
    no_improve = 0
    samples_seen = 0
    train_seconds = 0.0
    val_seconds = 0.0
    history: list[dict[str, Any]] = []
    if resume_path.is_file():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if ck.get("lock_sha256") != lock_sha or ck.get("unit") != dict(unit):
            raise RuntimeError(f"resume identity mismatch for {uname}")
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        start = int(ck["update"])
        best_score = float(ck["best_score"])
        best_update = int(ck["best_update"])
        no_improve = int(ck["no_improve"])
        samples_seen = int(ck["samples_seen"])
        train_seconds = float(ck["train_seconds"])
        val_seconds = float(ck["val_seconds"])
        history = list(ck["history"])
        print(f"RESUME {uname} update={start} best={best_update}", flush=True)

    batch_iter = t_r3.fair_batch_iterator(len(fit_pack["ids"]), int(unit["seed"]), start_update=start, effective_batch=t_r3.EFFECTIVE_BATCH)
    stop_reason = "max_steps_4000"
    for update in range(start + 1, t_r3.MAX_STEPS + 1):
        batch = next(batch_iter)
        aux_cutoff = t_r3.aux_cutoff_for_update(update)
        if device.type == "cuda": torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        step = b3_c.train_step_b3(model, optimizer, fit_pack, fit_masked, batch, aux_cutoff, device, lambda_delta=0.0)
        if device.type == "cuda": torch.cuda.synchronize(device)
        train_seconds += time.perf_counter() - t0
        samples_seen += int(step["denoms"]["batch_size"])

        if update % t_r3.VALIDATE_EVERY != 0:
            continue
        if device.type == "cuda": torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        metric = select_metric(model, sel_clean, sel_pack, device)
        val_seconds += time.perf_counter() - t1
        score = float(metric["cert_point_MAPE"])
        improved = score < best_score - t_r3.SOURCE_TIE_TOL
        if improved:
            best_score = score
            best_update = int(update)
            no_improve = 0
            p1a_c.atomic_torch_save(
                fdir / f"best_u{update:04d}.pt",
                {"lock_sha256": lock_sha, "unit": dict(unit), "update": int(update), "select_MAPE": best_score, "model": model.state_dict()},
            )
        elif update <= t_r3.EARLY_STOP_START:
            no_improve = 0
        else:
            no_improve += 1
        row = {
            "update": int(update), "select_MAPE": score,
            "select_macro_MAPE": float(metric["cert_macro_MAPE"]),
            "best_update": int(best_update), "best_MAPE": float(best_score),
            "no_improve": int(no_improve), "samples": int(samples_seen),
            "grad_norm": float(step["grad_norm_pre_clip"]),
            "loss_total": float(step["losses"]["L_total"]),
            "train_seconds": float(train_seconds), "val_seconds": float(val_seconds),
        }
        history.append(row)
        p1a_c.atomic_torch_save(
            resume_path,
            {"lock_sha256": lock_sha, "unit": dict(unit), "update": int(update),
             "best_score": float(best_score), "best_update": int(best_update),
             "no_improve": int(no_improve), "samples_seen": int(samples_seen),
             "train_seconds": float(train_seconds), "val_seconds": float(val_seconds),
             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "rng": rng_state(), "history": history},
        )
        print(f"UNIT {uname} u={update} select_MAPE={score:.6f} best={best_score:.6f} pat={no_improve}", flush=True)
        if update >= t_r3.EARLY_STOP_MIN_STEP and no_improve >= t_r3.EARLY_STOP_PATIENCE:
            stop_reason = "early_stop_patience_10_after_1500_min_2500"
            break

    if best_update <= 0:
        raise RuntimeError(f"no selected checkpoint for {uname}")
    best_path = fdir / f"best_u{best_update:04d}.pt"
    selected_sha = p1a_c.atomic_copy(best_path, selected_path)
    selected = torch.load(selected_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model"], strict=True)
    model.eval()
    final_metric = select_metric(model, sel_clean, sel_pack, device)
    pred = p1b1._predict_clean_p1b(model, sel_clean, device)
    p1a_c.atomic_npz_save(fdir / "select_predictions.npz", queries=pred["queries"], anchor=pred["anchor"], a0=pred["a0"], a1=pred["a1"], ids=sel_pack["ids"])
    p1a_c.write_json(history_path, history)
    peak = float(torch.cuda.max_memory_allocated(device) / 1048576.0) if device.type == "cuda" else 0.0
    rec = {
        "status": "COMPLETE", "unit": dict(unit), "lock_sha256": lock_sha,
        "init_state_sha256": init_sha, "steps": int(update), "best_update": int(best_update),
        "stop_reason": stop_reason, "parameters_trainable": model.parameter_count(),
        "select_MAPE": float(final_metric["cert_point_MAPE"]), "select_macro_MAPE": float(final_metric["cert_macro_MAPE"]),
        "selected_checkpoint_sha256": selected_sha, "history_sha256": sha(history_path),
        "target_reads": 0, "source_val_reads": 0,
        "timing": {"train_seconds": train_seconds, "val_seconds": val_seconds, "total_seconds": train_seconds + val_seconds},
        "peak_allocated_mb": peak,
    }
    write(receipt_path, rec)
    print(f"COMPLETE {uname} steps={update} best_u={best_update} select_MAPE={rec['select_MAPE']:.6f}", flush=True)
    return rec


def cmd_preflight(args: argparse.Namespace) -> None:
    from scripts.eo_ddssm_p1b4_0.krh_no_knee_preflight import run as krh_run

    krh = krh_run()
    if krh.get("status") != "PASS":
        raise RuntimeError(f"KRH preflight failed: {krh}")
    manifest = read(MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        pack = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        sp = manifest["folds"][fold]
        qmask = np.asarray(pack["query_loss_mask"], dtype=bool)
        qrec = np.asarray(pack["query_records"], dtype=np.int64)
        rows.append({
            "fold": fold, "fit_cells": sp["fit_cells"], "select_cells": sp["select_cells"],
            "eval_cells": sp["eval_cells"], "c_cut": sp["c_cut_abs_cycle"],
            "strict_outside": sp["strict_outside_min_abs_cycle_at_K100"],
            "disjoint": sp["fit_select_eval_disjoint"],
            "post_cut_mask_points_before_truncation": int((qmask & (qrec[None, :] > int(sp["c_cut_abs_cycle"]))).sum()),
            "target_reads": 0,
        })
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_PREFLIGHT_SUPPORT.csv", list(rows[0]), rows)
    doc = {"status": "PASS", "krh": krh, "support": rows, "target_reads": 0, "optimizer_updates": 0}
    p1a_c.write_json(PREFLIGHT_PATH, doc)
    print(json.dumps(doc, indent=2), flush=True)


def cmd_train(args: argparse.Namespace) -> None:
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    manifest = read(MANIFEST_PATH)
    preflight = read(PREFLIGHT_PATH)
    if preflight.get("status") != "PASS":
        raise RuntimeError("P1-B4 preflight is not PASS")
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    plan = units()
    if args.units:
        wanted = {x.strip() for x in args.units.split(",") if x.strip()}
        known = {u["name"] for u in plan}
        if not wanted <= known:
            raise KeyError(sorted(wanted - known))
        plan = [u for u in plan if u["name"] in wanted]
    for fold in FOLDS:
        fold_units = [u for u in plan if u["fold"] == fold]
        if not fold_units:
            continue
        cal = obs_r2.load_fold_calibration(fold)
        sp = manifest["folds"][fold]
        raw = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        masked = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        clean = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=args.static_cache_root))
        fit_idx = np.asarray(sp["fit_indices"], dtype=np.int64)
        select_idx = np.asarray(sp["select_indices"], dtype=np.int64)
        c_cut = int(sp["c_cut_abs_cycle"])
        fit_pack = b3_c.build_truncated_subpack(raw, fit_idx, c_cut)
        select_pack = b3_c.build_truncated_subpack(raw, select_idx, c_cut)
        fit_masked = slice_cache(masked, fit_idx)
        select_clean = slice_cache(clean, select_idx)
        for unit in fold_units:
            train_unit(unit, lock_sha=lock_sha, cal=cal, fit_pack=fit_pack, sel_pack=select_pack, fit_masked=fit_masked, sel_clean=select_clean, device=device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del raw, masked, clean, fit_pack, select_pack, fit_masked, select_clean
        gc.collect()


def cmd_seal(args: argparse.Namespace) -> None:
    lock_sha = sha(LOCK_PATH)
    records: dict[str, Any] = {}
    for unit in units():
        rec = read(FITS_DIR / unit["name"] / "fit.json")
        if rec.get("status") != "COMPLETE" or rec.get("lock_sha256") != lock_sha:
            raise RuntimeError(f"unsealed unit {unit['name']}")
        records[unit["name"]] = rec
    doc = {"status": "ALL_12_SOURCE_SELECTED", "lock_sha256": lock_sha, "units": records, "target_reads": 0, "source_val_reads": 0}
    write(SEAL_PATH, doc)
    print(json.dumps({"status": doc["status"], "units": len(records), "target_reads": 0}, indent=2), flush=True)


def cmd_evaluate(args: argparse.Namespace) -> None:
    seal = read(SEAL_PATH)
    if seal.get("status") != "ALL_12_SOURCE_SELECTED":
        raise PermissionError("all source selections must be sealed before evaluation")
    manifest = read(MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        sp = manifest["folds"][fold]
        raw = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        clean = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=args.static_cache_root))
        eval_idx = np.asarray(sp["eval_indices"], dtype=np.int64)
        # Keep all labels in the held-out source-train eval batteries.  The
        # strict outside mask is applied only inside postseal_eval_metrics.
        eval_pack = slice_role_pack_full(raw, eval_idx)
        eval_clean = slice_cache(clean, eval_idx)
        for unit in [u for u in units() if u["fold"] == fold]:
            model = make_model(unit, cal, device)
            selected = torch.load(FITS_DIR / unit["name"] / "selected.pt", map_location=device, weights_only=False)
            model.load_state_dict(selected["model"], strict=True)
            metric = postseal_eval_metrics(model, eval_clean, eval_pack, int(sp["c_cut_abs_cycle"]), int(sp["strict_outside_min_abs_cycle_at_K100"] - 1), device)
            for cr in metric.pop("_cell_rows"):
                cr.update({"unit": unit["name"], "fold": fold, "arm": unit["arm"], "seed": unit["seed"], "id": str(eval_pack["ids"][int(cr["cell_index"])]), "target_reads": 0})
                cell_rows.append(cr)
            rows.append({"unit": unit["name"], "fold": fold, "arm": unit["arm"], "seed": unit["seed"], "strict_outside_MAPE_point": metric["strict_outside_MAPE_point"], "strict_outside_MAPE_cell": metric["strict_outside_MAPE_cell"], "strict_outside_MAE_cell": metric["strict_outside_MAE_cell"], "strict_outside_RMSE_cell": metric["strict_outside_RMSE_cell"], "strict_outside_cells": metric["strict_outside_cells"], "strict_outside_points": metric["strict_outside_points"], "strict_outside_change_MAE": metric["strict_outside_change_MAE_cell"], "strict_outside_change_bias": metric["strict_outside_change_bias_cell"], "inside_MAPE_point": metric["inside_MAPE_point"], "inside_MAPE_cell": metric["inside_MAPE_cell"], "inside_MAE_cell": metric["inside_MAE_cell"], "inside_RMSE_cell": metric["inside_RMSE_cell"], "anchor_MAE_native": metric["anchor_MAE_native"], "anchor_bias_native": metric["anchor_bias_native"], "target_reads": 0})
        del raw, clean, eval_pack, eval_clean
        gc.collect()
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_INTERNAL_EVAL.csv", list(rows[0]), rows)
    p1a_c.write_csv(RESEARCH_DIR / "P1B4_INTERNAL_EVAL_CELL.csv", list(cell_rows[0]), cell_rows)
    # Equal-fold aggregate and conservative decision record. The file remains a
    # source-train internal evaluation, not a blind target result.
    by_arm: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for row in rows:
        by_arm[row["arm"]].append(float(row["strict_outside_MAPE_cell"]))
    means = {arm: float(np.mean(vals)) for arm, vals in by_arm.items()}
    c0 = means["B4-C0"]
    summary = {"arm_mean_strict_outside_MAPE": means, "C0": c0, "target_reads": 0}
    for arm in ("B4-C1", "B4-C2"):
        summary[f"{arm}_improves_vs_C0"] = bool(means[arm] < c0)
    # Paired battery bootstrap: average the two registered seeds per battery
    # first, then average fold means. This remains an internal source-train
    # eval and does not treat time points as independent samples.
    import pandas as pd
    cell_df = pd.DataFrame(cell_rows)
    boot_rng = np.random.default_rng(20261129)
    boot: dict[str, dict[str, float]] = {}
    for arm in ("B4-C1", "B4-C2"):
        diffs_by_fold: dict[str, np.ndarray] = {}
        for fold in FOLDS:
            c0f = cell_df[(cell_df.fold == fold) & (cell_df.arm == "B4-C0")].groupby("id")["strict_outside_MAPE"].mean()
            cf = cell_df[(cell_df.fold == fold) & (cell_df.arm == arm)].groupby("id")["strict_outside_MAPE"].mean()
            paired = pd.concat([c0f.rename("c0"), cf.rename("cand")], axis=1).dropna()
            diffs_by_fold[fold] = (paired["cand"] - paired["c0"]).to_numpy(dtype=float)
        reps = np.empty(10000, dtype=float)
        for b in range(len(reps)):
            fold_means = []
            for fold in FOLDS:
                x = diffs_by_fold[fold]
                fold_means.append(float(x[boot_rng.integers(0, len(x), size=len(x))].mean()) if len(x) else float("nan"))
            reps[b] = float(np.nanmean(fold_means))
        boot[arm] = {"difference_candidate_minus_C0": float(np.nanmean(reps)), "ci95_low": float(np.nanpercentile(reps, 2.5)), "ci95_high": float(np.nanpercentile(reps, 97.5)), "paired_batteries_ISU": int(len(diffs_by_fold["ISU_ILCC"])), "paired_batteries_MATR": int(len(diffs_by_fold["MATR"]))}
    summary["paired_battery_bootstrap_10000_seed_20261129"] = boot
    write(RESEARCH_DIR / "P1B4_INTERNAL_EVAL_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "preflight", "train", "seal", "evaluate"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--units", default=None)
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    args = parser.parse_args()
    {"lock": cmd_lock, "preflight": cmd_preflight, "train": cmd_train, "seal": cmd_seal, "evaluate": cmd_evaluate}[args.phase](args)


if __name__ == "__main__":
    main()

