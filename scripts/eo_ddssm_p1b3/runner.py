"""End-to-end runner for EO-DDSSM P1-B3 rev2: lock, preflight, train, seal, and post-seal pseudo-extrapolation evaluation."""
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

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1a_p2a import p1_runner as p1a_r
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_p1b import p1b2_diagnosis as p1b2
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from . import core as b3_c
from . import preflight as b3_pf

EVAL_WINDOWS_ORDER: Tuple[str, ...] = (
    "strict_outside_rel_time",
    "outside_abs_support",
    "inside_support",
    "transition_band",
    "full_source_val",
)


def _capture_rng() -> Dict[str, Any]:
    out: Dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


# =============================================================================
# Phase 1: Lock Protocol & Inner Split Manifest (val_reads = 0, target_reads = 0)
# =============================================================================
def cmd_lock(args: argparse.Namespace) -> None:
    b3_c.P1B3_RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    sel_clean_dir = b3_c.P1B3_CACHE_DIR / "inner_select_clean"
    sel_clean_dir.mkdir(parents=True, exist_ok=True)
    head, branch = p1a_c.git_head_and_branch()
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")

    split_specs: Dict[str, Any] = {}
    scale_checks: Dict[str, Any] = {}
    audit_rows: List[Dict[str, Any]] = []

    for fold in p1a_c.FOLDS:
        # STRICTLY load ONLY source-train (role='train'); ZERO reads of source-val or target!
        tr = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        sp = b3_c.compute_inner_split_spec(fold, tr)

        # Authenticate full R1 train_clean static cache and export SHA-locked inner-select clean slice
        tc_path = p1a_c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=args.static_cache_root)
        raw_tc = r1_mod.load_cache(tc_path)
        sel_tc = b3_c.slice_static_cache(raw_tc, np.asarray(sp["select_indices"], dtype=np.int64))
        sel_tc_out = sel_clean_dir / f"{fold}_select_clean.npz"
        sp["parent_train_clean_cache_sha256"] = r4_lock["static_caches"][f"{fold}__train__clean"]["cache_sha256"]
        sp["select_clean_cache_sha256"] = p1a_c.atomic_npz_save(sel_tc_out, **sel_tc)
        del raw_tc, sel_tc

        split_specs[fold] = sp

        t_enc = tr["target_encoded"]
        am = np.asarray(tr["anchor_mask"], dtype=bool)
        qm = np.asarray(tr["query_loss_mask"], dtype=bool)
        q_rec = np.asarray(tr["query_records"], dtype=np.int64)
        a_diff = float(np.max(np.abs(tr["anchor_targets"][am] - t_enc[:, [39, 59, 79, 99]][am])))
        q_diff = float(np.max(np.abs(tr["query_targets"][qm] - t_enc[:, q_rec - 1][qm])))
        if a_diff > 0.0 or q_diff > 0.0:
            raise ValueError(f"Anchor/Query label scale mismatch on {fold}: a_diff={a_diff}, q_diff={q_diff}")
        scale_checks[fold] = {
            "encoded_formula": "encoded = (native_SOH - 0.8) / 0.2; native_SOH = 0.8 + 0.2 * encoded",
            "delta_formula": "delta_encoded = q_encoded - anchor_encoded = (SOH_q - SOH_K) / 0.2",
            "valid_anchor_vs_target_encoded_max_diff": a_diff,
            "valid_query_vs_target_encoded_max_diff": q_diff,
        }

        for cand_tag, cand in (("preset_80pct", sp["candidate_80pct"]), ("fallback_70pct", sp["candidate_70pct"])):
            audit_rows.append(
                {
                    "fold": fold,
                    "candidate": cand_tag,
                    "selected_for_lock": cand["quantile_pct"] == sp["selected_quantile_pct"],
                    "quantile_pct": cand["quantile_pct"],
                    "raw_quantile_cycle": cand["raw_quantile_cycle"],
                    "c_cut_abs_cycle": cand["c_cut_abs_cycle"],
                    "max_rel_dist_K100": cand["max_rel_dist_K100"],
                    "max_rel_dist_all_K_at_K40": cand["max_rel_dist_all_K_at_K40"],
                    "max_t_head_K100": cand["max_t_head_K100"],
                    "max_t_head_all_K": cand["max_t_head_all_K"],
                    "strict_outside_min_abs_cycle_at_K100": cand["strict_rel_outside_min_abs_cycle_at_K100"],
                    "fit_in_cells": cand["fit_in_cells"],
                    "fit_in_query_points": cand["fit_in_query_points"],
                    "fit_in_delta100_points": cand["fit_in_delta100_points"],
                    "select_in_cells": cand["select_in_cells"],
                    "select_in_query_points": cand["select_in_query_points"],
                    "select_abs_out_cells": cand["select_abs_out_cells"],
                    "select_abs_out_query_points": cand["select_abs_out_query_points"],
                    "select_strict_out_cells": cand["select_strict_out_cells"],
                    "select_strict_out_query_points": cand["select_strict_out_query_points"],
                    "feasible": cand["feasible"],
                }
            )

    manifest_doc = {
        "spec_version": b3_c.P1B3_SPEC_VERSION,
        "inner_split_seed": b3_c.INNER_SPLIT_SEED,
        "inner_select_fraction": b3_c.INNER_SELECT_FRAC,
        "primary_quantile_pct": b3_c.PRIMARY_QUANTILE_PCT,
        "fallback_quantile_pct": b3_c.FALLBACK_QUANTILE_PCT,
        "feasibility_thresholds_on_source_train": b3_c.FEASIBILITY_THRESHOLDS,
        "source_val_reads_during_lock": 0,
        "target_reads": 0,
        "folds": split_specs,
    }
    manifest_sha = p1a_c.write_json(b3_c.SPLIT_MANIFEST_PATH, manifest_doc)
    trunc_csv_sha = p1a_c.write_csv(
        b3_c.P1B3_RESEARCH_DIR / "P1B3_SUPPORT_TRUNCATION_AUDIT.csv",
        list(audit_rows[0].keys()),
        audit_rows,
    )

    code_files = [
        "scripts/eo_ddssm_v1/model_r3.py",
        "scripts/eo_ddssm_v1/training_r3.py",
        "scripts/signal_only_4lodo_epo/metrics.py",
        "scripts/eo_ddssm_p1b/router.py",
        "scripts/eo_ddssm_p1b3/core.py",
        "scripts/eo_ddssm_p1b3/preflight.py",
        "scripts/eo_ddssm_p1b3/runner.py",
    ]
    lock_doc = {
        "spec_version": b3_c.P1B3_SPEC_VERSION,
        "branch": branch,
        "base_commit": head,
        "p1b2_commit": "096ef42ba1401e13e1001dd2e8d51d7c51881b88",
        "p1b1_commit": "b6008c4833d2ca6e6ace184c3c558606bd64e03d",
        "expected_trainable_params": r_mod.P1B_EXPECTED_PARAMS,
        "lambda_V": 0.0,
        "arms": list(b3_c.P1B3_ARMS),
        "units_all_8": b3_c.scheduled_p1b3_units(),
        "inner_split_manifest_sha256": manifest_sha,
        "support_truncation_audit_csv_sha256": trunc_csv_sha,
        "label_scale_compatibility": scale_checks,
        "locked_truncation_bounds": {
            f: {
                "selected_quantile_pct": split_specs[f]["selected_quantile_pct"],
                "fallback_triggered": split_specs[f]["fallback_triggered"],
                "c_cut_abs_cycle": split_specs[f]["c_cut_abs_cycle"],
                "max_t_head_K100": split_specs[f]["max_t_head_K100"],
                "max_t_head_all_K_at_K40": split_specs[f]["max_t_head_all_K"],
                "strict_outside_min_abs_cycle_at_K100": split_specs[f]["strict_outside_min_abs_cycle_at_K100"],
            }
            for f in p1a_c.FOLDS
        },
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
            "selection_split": "inner_select_truncated_to_c_cut",
            "selection_metric": "truncated_in_support_K100_native_point_weighted_MAPE",
            "evaluation_split": "original_source_val_held_out_until_all_8_sealed",
            "formal_init_only_no_full_traj_checkpoints": True,
            "forbidden_modifications": ["KRH", "LayerNorm", "Adapter", "detach", "view_consistency_loss", "lambda_delta_tuning"],
        },
        "promotion_criteria": {
            "primary_endpoint": "strict_outside_rel_time_MAPE_improves_on_both_folds_paired_seed_mean",
            "max_relative_degradation_inside_support_MAPE": 0.05,
            "max_relative_degradation_anchor_MAE": 0.05,
            "representation_scale_recovery_is_diagnostic_only": True,
        },
        "source_val_reads_during_lock": 0,
        "target_reads": 0,
        "code_sha256": {rel: sha(ROOT / rel) for rel in sorted(code_files)},
    }
    lock_sha = p1a_c.write_json(b3_c.LOCK_PATH, lock_doc)

    protocol_md = f"""# EO-DDSSM P1-B3 rev2 协议锁定说明

- **协议版本**：`{b3_c.P1B3_SPEC_VERSION}`
- **锁文件 SHA256**：`{lock_sha}`
- **参数量硬锁**：`101,459`（保持共享骨干、电化学观测器、`FutureReadoutHead`、`Route-10` 非对称路由及 `lambda_V = 0`；无 KRH、LayerNorm、Adapter、detach 或视图一致性损失）
- **实验矩阵（8 新增正式训练单元）**：
  - `B3-C0`：原始 `Route-10`（`lambda_delta = 0.0`）
  - `B3-C1`：`Route-10 + Direct Degradation Supervision`（`lambda_delta = 1.0`）
  - 双折 `ISU_ILCC` / `MATR` × 双种子 `2024` / `1234`，全部从正式初始化重训。
- **真实源域伪外推锁定边界（锁定前 `source_val_reads = 0`、`target_reads = 0`）**：
  - `source-train` 按电池做确定性域分层 80/20 划分（`INNER_SPLIT_SEED = 20261128`）：
    - `ISU_ILCC`：`inner_fit = {split_specs['ISU_ILCC']['fit_cells']}`，`inner_select = {split_specs['ISU_ILCC']['select_cells']}`；预设 `80%` 分位数通过全部样本可行性门槛，锁定 **`C_cut = {split_specs['ISU_ILCC']['c_cut_abs_cycle']}`**（`K40` 最大 `t_head = {split_specs['ISU_ILCC']['max_t_head_all_K']}`，`K100` 严格相对时间支持外为 **`c >= {split_specs['ISU_ILCC']['strict_outside_min_abs_cycle_at_K100']}`**）。
    - `MATR`：`inner_fit = {split_specs['MATR']['fit_cells']}`，`inner_select = {split_specs['MATR']['select_cells']}`；预设 `80%` 分位数通过全部样本可行性门槛，锁定 **`C_cut = {split_specs['MATR']['c_cut_abs_cycle']}`**（`K40` 最大 `t_head = {split_specs['MATR']['max_t_head_all_K']}`，`K100` 严格相对时间支持外为 **`c >= {split_specs['MATR']['strict_outside_min_abs_cycle_at_K100']}`**）。
  - 主任务与全部辅助前缀在训练与 `inner_select` 选模中均严禁读取 `c > C_cut` 的标签；原始 `source-val` 全程封存，仅在全部 8 个单元完成选模封存后做一次性伪外推评价；全程 `target_reads = 0`。
"""
    (b3_c.P1B3_RESEARCH_DIR / "P1B3_PROTOCOL_ZH.md").write_text(protocol_md, encoding="utf-8")
    print(json.dumps({"phase": "p1b3_lock", "status": "LOCKED", "lock_sha256": lock_sha, "val_reads": 0, "target_reads": 0}, indent=2), flush=True)


def _load_authenticated_select_clean(
    fold: str,
    sp: Mapping[str, Any],
    r4_lock: Mapping[str, Any],
    static_cache_root: Path | None,
) -> Dict[str, np.ndarray]:
    sliced_path = b3_c.P1B3_CACHE_DIR / "inner_select_clean" / f"{fold}_select_clean.npz"
    if sliced_path.is_file():
        actual = sha(sliced_path)
        if actual != sp["select_clean_cache_sha256"]:
            raise ValueError(f"Inner-select clean cache SHA mismatch for {fold}: {actual} != {sp['select_clean_cache_sha256']}")
        with np.load(sliced_path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    raw_tc = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=static_cache_root))
    return b3_c.slice_static_cache(raw_tc, np.asarray(sp["select_indices"], dtype=np.int64))


# =============================================================================
# Phase 2: Preflight (val_reads = 0, target_reads = 0)
# =============================================================================
def cmd_preflight(args: argparse.Namespace) -> None:
    if not (b3_c.LOCK_PATH.is_file() and b3_c.SPLIT_MANIFEST_PATH.is_file()):
        raise FileNotFoundError("Run lock before preflight.")
    manifest = read(b3_c.SPLIT_MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = t_r3.load_certified_scorer()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    raw_tr, raw_tm, raw_tc, cals = {}, {}, {}, {}
    for fold in p1a_c.FOLDS:
        cals[fold] = obs_r2.load_fold_calibration(fold)
        raw_tr[fold] = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        raw_tm[fold] = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        raw_tc[fold] = _load_authenticated_select_clean(fold, manifest["folds"][fold], r4_lock, args.static_cache_root)

    checks, summary = b3_pf.run_all_preflight_checks(
        raw_tr, raw_tm, raw_tc, manifest["folds"], cals, scorer, device
    )
    csv_sha = p1a_c.write_csv(b3_c.P1B3_RESEARCH_DIR / "P1B3_PREFLIGHT_CHECKS.csv", list(checks[0].keys()), checks)
    summary["lock_sha256"] = sha(b3_c.LOCK_PATH)
    summary["checks_csv_sha256"] = csv_sha
    p1a_c.write_json(b3_c.PREFLIGHT_SUMMARY_PATH, summary)
    print(json.dumps({"phase": "p1b3_preflight", **summary}, indent=2), flush=True)
    if summary["status"] != "PASS":
        raise RuntimeError("BLOCKED: P1-B3 Preflight FAILED.")


# =============================================================================
# Phase 3: Formal Training on Truncated Inner-Fit & Inner-Select (val_reads=0, target_reads=0)
# =============================================================================
def _train_b3_unit(
    unit: Mapping[str, Any],
    *,
    lock_sha: str,
    cal: Mapping[str, Any],
    fit_pack: Mapping[str, np.ndarray],
    sel_pack: Mapping[str, np.ndarray],
    fit_masked: Mapping[str, np.ndarray],
    sel_clean: Mapping[str, np.ndarray],
    c_cut: int,
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    uname = unit["name"]
    arm = unit["arm"]
    seed = int(unit["seed"])
    lam_delta = float(unit["lambda_delta"])
    fit_dir = b3_c.P1B3_FITS_DIR / uname
    fit_dir.mkdir(parents=True, exist_ok=True)
    fit_path = fit_dir / "fit.json"
    resume_path = fit_dir / "resume.pt"
    selected_path = fit_dir / "selected.pt"
    last_path = fit_dir / "last.pt"
    preds_path = fit_dir / "inner_select_predictions.npz"
    hist_path = fit_dir / "history.json"
    drift_path = fit_dir / "drift.json"

    if fit_path.is_file():
        ex = read(fit_path)
        if (
            ex.get("status") == "COMPLETE"
            and ex.get("lock_sha256") == lock_sha
            and selected_path.is_file()
            and preds_path.is_file()
            and sha(selected_path) == ex["selected_checkpoint_sha256"]
            and sha(preds_path) == ex["inner_select_predictions_sha256"]
        ):
            print(f"SKIP COMPLETE {uname} best_u={ex['best_update']} sel_MAPE={ex['inner_select_point_MAPE']:.6f}", flush=True)
            return ex
        raise RuntimeError(f"BLOCKED: corrupted existing fit.json for {uname}")

    t_r3.configure_fp32_precision(device)
    model = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
    if model.parameter_count() != r_mod.P1B_EXPECTED_PARAMS:
        raise RuntimeError(f"Param count mismatch: {model.parameter_count()}")
    init_sha = p1a_c.model_state_sha256(model.core)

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
    resume_count = 0
    train_sec_accum = 0.0
    val_sec_accum = 0.0
    io_sec_accum = 0.0
    step_ms_samples: List[float] = []
    all_grad_norms: List[float] = []
    intervals: List[Dict[str, Any]] = []
    drift_records: List[Dict[str, Any]] = []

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
        all_grad_norms = list(ckpt["all_grad_norms"])
        intervals = list(ckpt["intervals"])
        drift_records = list(ckpt["drift_records"])
        print(f"RESUME {uname} from_u={start_update} best_u={best_update}", flush=True)
    else:
        tv0 = time.perf_counter()
        d0 = b3_pf._eval_trunc_select_metrics(model, sel_clean, sel_pack, scorer, device)
        val_sec_accum += time.perf_counter() - tv0
        drift_records.append(
            {
                "update": 0,
                **d0,
                "win_grad_norm_mean": 0.0,
                "win_grad_norm_p95": 0.0,
                "win_grad_norm_max": 0.0,
                "win_grad_clip_rate": 0.0,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_seconds": 0.0,
                "val_seconds": round(val_sec_accum, 3),
                "peak_allocated_mb": 0.0,
            }
        )

    stop_requested = {"flag": False, "reason": ""}

    def _handle_sig(signum, _frame):
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)

    n_fit = len(fit_pack["ids"])
    batch_iter = t_r3.fair_batch_iterator(n_fit, seed, start_update=start_update, effective_batch=t_r3.EFFECTIVE_BATCH)
    loss_win = np.zeros(7, dtype=np.float64)
    loss_win_n = 0
    win_gnorms: List[float] = []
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
                "all_grad_norms": all_grad_norms,
                "intervals": intervals,
                "drift_records": drift_records,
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
            step_res = b3_c.train_step_b3(
                model, optimizer, fit_pack, fit_masked, batch_idx, aux_k, device, lambda_delta=lam_delta
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - ts0
            train_sec_accum += dt_s
            step_ms_samples.append(dt_s * 1000.0)

            gn = float(step_res["grad_norm_pre_clip"])
            all_grad_norms.append(gn)
            win_gnorms.append(gn)
            samples_seen += int(step_res["denoms"]["batch_size"])
            ls = step_res["losses"]
            loss_win += np.array(
                [ls["L_Q100"], ls["L_A100"], ls["L_delta100"], ls["L_QK"], ls["L_AK"], ls["L_deltaK"], ls["L_total"]],
                dtype=np.float64,
            )
            loss_win_n += 1

            if update % t_r3.VALIDATE_EVERY == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                vd = b3_pf._eval_trunc_select_metrics(model, sel_clean, sel_pack, scorer, device)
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
                    if update <= t_r3.EARLY_STOP_START:
                        no_improve_count = 0
                    else:
                        no_improve_count += 1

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
                            "inner_select_point_MAPE": float(best_score),
                            "model": model.core.state_dict(),
                        },
                    )
                    best_ckpt_name = cand_name
                    best_ckpt_sha = cand_sha
                    io_sec_accum += time.perf_counter() - tio

                mean_terms = (loss_win / max(loss_win_n, 1)).tolist()
                loss_win.fill(0.0)
                loss_win_n = 0
                w_gn_mean = float(np.mean(win_gnorms))
                w_gn_p95 = float(np.percentile(win_gnorms, 95.0))
                w_gn_max = float(np.max(win_gnorms))
                w_clip_rate = float(np.mean([g > t_r3.GRAD_CLIP for g in win_gnorms]))
                win_gnorms.clear()

                alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
                cur_lr = float(optimizer.param_groups[0]["lr"])

                intervals.append(
                    {
                        "update": int(update),
                        "inner_select_point_MAPE": mape,
                        "inner_select_macro_MAPE": vd["cert_macro_MAPE"],
                        "best_update": int(best_update),
                        "best_inner_select_point_MAPE": float(best_score),
                        "no_improve_count": int(no_improve_count),
                        "improved": bool(improved),
                        "samples": int(samples_seen),
                        "lr": cur_lr,
                        "last_grad_norm_pre_clip": gn,
                        "win_grad_norm_mean": w_gn_mean,
                        "win_grad_norm_p95": w_gn_p95,
                        "win_grad_norm_max": w_gn_max,
                        "win_grad_clip_rate": w_clip_rate,
                        "mean_loss_q100": float(mean_terms[0]),
                        "mean_loss_a100": float(mean_terms[1]),
                        "mean_loss_delta100": float(mean_terms[2]),
                        "mean_loss_qk": float(mean_terms[3]),
                        "mean_loss_ak": float(mean_terms[4]),
                        "mean_loss_deltak": float(mean_terms[5]),
                        "mean_loss_total": float(mean_terms[6]),
                        "train_seconds": round(train_sec_accum, 3),
                        "val_seconds": round(val_sec_accum, 3),
                        "peak_allocated_mb": round(alloc_mb, 2),
                    }
                )
                drift_records.append(
                    {
                        "update": int(update),
                        **vd,
                        "win_grad_norm_mean": w_gn_mean,
                        "win_grad_norm_p95": w_gn_p95,
                        "win_grad_norm_max": w_gn_max,
                        "win_grad_clip_rate": w_clip_rate,
                        "lr": cur_lr,
                        "train_seconds": round(train_sec_accum, 3),
                        "val_seconds": round(val_sec_accum, 3),
                        "peak_allocated_mb": round(alloc_mb, 2),
                    }
                )
                _save_resume(update)
                print(
                    f"UNIT {uname} u={update} sel_MAPE={mape:.6f} best_u={best_update} best_MAPE={best_score:.6f} "
                    f"pat={no_improve_count} H0n={vd['H0_norm_mean']:.3f} gMean={w_gn_mean:.3f} clip={100*w_clip_rate:.1f}% t={train_sec_accum:.1f}s",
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
        if sel_sha != best_ckpt_sha:
            raise RuntimeError(f"Selected checkpoint SHA mismatch for {uname}")
        io_sec_accum += time.perf_counter() - tio

        sel_obj = torch.load(selected_path, map_location=device, weights_only=False)
        model.core.load_state_dict(sel_obj["model"], strict=True)
        model.eval()
        pred_sel = p1b1._predict_clean_p1b(model, sel_clean, device)
        sel_vd = b3_pf._eval_trunc_select_metrics(model, sel_clean, sel_pack, scorer, device)
        replay_diff = abs(float(sel_vd["cert_point_MAPE"]) - float(best_score))
        if replay_diff > 1e-10:
            raise RuntimeError(f"Inner-select replay diff {replay_diff} > 1e-10 for {uname}")

        tio = time.perf_counter()
        preds_sha = p1a_c.atomic_npz_save(
            preds_path,
            queries=pred_sel["queries"],
            anchor=pred_sel["anchor"],
            a0=pred_sel["a0"],
            a1=pred_sel["a1"],
            ids=sel_pack["ids"],
        )
        hist_sha = p1a_c.write_json(hist_path, intervals)
        drift_sha = p1a_c.write_json(drift_path, drift_records)
        io_sec_accum += time.perf_counter() - tio

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        gn_arr = np.asarray(all_grad_norms, dtype=np.float64)
        gn_best = gn_arr[:best_update]

        receipt = {
            "status": "COMPLETE",
            "spec_version": b3_c.P1B3_SPEC_VERSION,
            "unit": dict(unit),
            "c_cut_abs_cycle": int(c_cut),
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
            "inner_select_point_MAPE": float(sel_vd["cert_point_MAPE"]),
            "inner_select_macro_MAPE": float(sel_vd["cert_macro_MAPE"]),
            "inner_select_replay_abs_diff": float(replay_diff),
            "inner_select_predictions_sha256": preds_sha,
            "history_sha256": hist_sha,
            "drift_sha256": drift_sha,
            "grad_clip_summary": {
                "all_steps_mean_grad_norm": float(gn_arr.mean()),
                "all_steps_p95_grad_norm": float(np.percentile(gn_arr, 95.0)),
                "all_steps_max_grad_norm": float(gn_arr.max()),
                "all_steps_clip_rate": float((gn_arr > t_r3.GRAD_CLIP).mean()),
                "up_to_best_mean_grad_norm": float(gn_best.mean()),
                "up_to_best_clip_rate": float((gn_best > t_r3.GRAD_CLIP).mean()),
            },
            "selected_inner_snapshot": sel_vd,
            "resume_count": int(resume_count),
            "source_val_reads": 0,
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
            f"sel_MAPE={receipt['inner_select_point_MAPE']:.6f} clip={100*receipt['grad_clip_summary']['all_steps_clip_rate']:.2f}%",
            flush=True,
        )
        return receipt
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def cmd_train(args: argparse.Namespace) -> None:
    if not (b3_c.LOCK_PATH.is_file() and b3_c.SPLIT_MANIFEST_PATH.is_file() and b3_c.PREFLIGHT_SUMMARY_PATH.is_file()):
        raise FileNotFoundError("Missing lock, split manifest, or preflight summary; run lock & preflight first.")
    pf = read(b3_c.PREFLIGHT_SUMMARY_PATH)
    if pf.get("status") != "PASS":
        raise RuntimeError(f"BLOCKED: Preflight status is {pf.get('status')!r}, not PASS.")
    lock = read(b3_c.LOCK_PATH)
    lock_sha = sha(b3_c.LOCK_PATH)
    manifest = read(b3_c.SPLIT_MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = t_r3.load_certified_scorer()

    units_plan = lock["units_all_8"]
    by_name = {u["name"]: u for u in units_plan}
    selected = [by_name[x.strip()] for x in args.units.split(",") if x.strip()] if args.units else units_plan
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for u in selected:
        by_fold.setdefault(u["fold"], []).append(u)

    for fold, fold_units in by_fold.items():
        cal = obs_r2.load_fold_calibration(fold)
        sp = manifest["folds"][fold]
        c_cut = int(sp["c_cut_abs_cycle"])
        fit_idx = np.asarray(sp["fit_indices"], dtype=np.int64)
        sel_idx = np.asarray(sp["select_indices"], dtype=np.int64)

        raw_tr = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        raw_tm = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        sel_clean = _load_authenticated_select_clean(fold, sp, r4_lock, args.static_cache_root)

        fit_pack = b3_c.build_truncated_subpack(raw_tr, fit_idx, c_cut)
        sel_pack = b3_c.build_truncated_subpack(raw_tr, sel_idx, c_cut)
        fit_masked = b3_c.slice_static_cache(raw_tm, fit_idx)
        del raw_tr, raw_tm
        gc.collect()

        for u in fold_units:
            _train_b3_unit(
                u,
                lock_sha=lock_sha,
                cal=cal,
                fit_pack=fit_pack,
                sel_pack=sel_pack,
                fit_masked=fit_masked,
                sel_clean=sel_clean,
                c_cut=c_cut,
                scorer=scorer,
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del fit_pack, sel_pack, fit_masked, sel_clean
        gc.collect()


# =============================================================================
# Phase 4: Seal All 8 Inner Selections (val_reads = 0, target_reads = 0)
# =============================================================================
def cmd_seal(args: argparse.Namespace) -> None:
    lock = read(b3_c.LOCK_PATH)
    lock_sha = sha(b3_c.LOCK_PATH)
    manifest = read(b3_c.SPLIT_MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = t_r3.load_certified_scorer()

    sel_packs: Dict[str, Dict[str, np.ndarray]] = {}
    for fold in p1a_c.FOLDS:
        sp = manifest["folds"][fold]
        raw_tr = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        sel_packs[fold] = b3_c.build_truncated_subpack(raw_tr, sp["select_indices"], int(sp["c_cut_abs_cycle"]))

    selected_map: Dict[str, Any] = {}
    cost_rows: List[Dict[str, Any]] = []
    hist_rows: List[Dict[str, Any]] = []
    drift_rows: List[Dict[str, Any]] = []
    max_replay_diff = 0.0

    for u in lock["units_all_8"]:
        uname = u["name"]
        fold = u["fold"]
        arm = u["arm"]
        seed = int(u["seed"])
        fit_dir = b3_c.P1B3_FITS_DIR / uname
        fit_path = fit_dir / "fit.json"
        if not fit_path.is_file():
            raise FileNotFoundError(f"BLOCKED: missing completed fit for {uname}")
        fit_rec = read(fit_path)
        if (
            fit_rec.get("status") != "COMPLETE"
            or fit_rec.get("lock_sha256") != lock_sha
            or fit_rec.get("source_val_reads") != 0
            or fit_rec.get("target_reads") != 0
        ):
            raise RuntimeError(f"BLOCKED: invalid fit receipt for {uname}")

        sel_sha = sha(fit_dir / "selected.pt")
        sp_sha = sha(fit_dir / "inner_select_predictions.npz")
        h_sha = sha(fit_dir / "history.json")
        d_sha = sha(fit_dir / "drift.json")
        if (
            sel_sha != fit_rec["selected_checkpoint_sha256"]
            or sp_sha != fit_rec["inner_select_predictions_sha256"]
            or h_sha != fit_rec["history_sha256"]
            or d_sha != fit_rec["drift_sha256"]
        ):
            raise RuntimeError(f"Artifact SHA mismatch for {uname}")

        with np.load(fit_dir / "inner_select_predictions.npz", allow_pickle=False) as z:
            q_arr = z["queries"]
        sp_trunc = sel_packs[fold]
        sc, _ = scorer.score(scorer.dense_from_queries(q_arr), sp_trunc["target_encoded"], sp_trunc["score_mask"], sp_trunc["domains"], sp_trunc["ids"])
        diff = abs(float(sc["full"]["point_MAPE"]) - float(fit_rec["inner_select_point_MAPE"]))
        if diff > 1e-10:
            raise RuntimeError(f"Inner-select replay diff {diff} for {uname}")
        max_replay_diff = max(max_replay_diff, diff)

        selected_map[uname] = {
            "fold": fold,
            "arm": arm,
            "lambda_delta": float(u["lambda_delta"]),
            "seed": seed,
            "c_cut_abs_cycle": int(fit_rec["c_cut_abs_cycle"]),
            "checkpoint_sha256": sel_sha,
            "fit_receipt_sha256": sha(fit_path),
            "inner_select_predictions_sha256": sp_sha,
            "history_sha256": h_sha,
            "drift_sha256": d_sha,
            "best_update": int(fit_rec["best_update"]),
            "steps": int(fit_rec["steps"]),
            "stop_reason": fit_rec["stop_reason"],
            "inner_select_point_MAPE": float(sc["full"]["point_MAPE"]),
            "inner_select_macro_MAPE": float(sc["full"]["MAPE"]),
            "independent_replay_diff": diff,
            "grad_clip_summary": fit_rec["grad_clip_summary"],
            "selected_inner_snapshot": fit_rec["selected_inner_snapshot"],
        }
        gcs = fit_rec["grad_clip_summary"]
        cost_rows.append(
            {
                "unit": uname,
                "fold": fold,
                "arm": arm,
                "lambda_delta": float(u["lambda_delta"]),
                "seed": seed,
                "c_cut_abs_cycle": int(fit_rec["c_cut_abs_cycle"]),
                "steps": int(fit_rec["steps"]),
                "stop_reason": fit_rec["stop_reason"],
                "best_update": int(fit_rec["best_update"]),
                "inner_select_point_MAPE": float(sc["full"]["point_MAPE"]),
                "inner_select_macro_MAPE": float(sc["full"]["MAPE"]),
                "parameters": int(fit_rec["parameters_trainable"]),
                "samples": int(fit_rec["samples"]),
                "all_steps_mean_grad_norm": gcs["all_steps_mean_grad_norm"],
                "all_steps_p95_grad_norm": gcs["all_steps_p95_grad_norm"],
                "all_steps_max_grad_norm": gcs["all_steps_max_grad_norm"],
                "all_steps_clip_rate": gcs["all_steps_clip_rate"],
                "up_to_best_mean_grad_norm": gcs["up_to_best_mean_grad_norm"],
                "up_to_best_clip_rate": gcs["up_to_best_clip_rate"],
                "total_seconds": float(fit_rec["timing"]["total_seconds"]),
                "mean_step_ms": float(fit_rec["timing"]["mean_step_ms"]),
                "peak_allocated_mb": float(fit_rec["gpu_memory"]["peak_allocated_mb"]),
                "gpu_name": fit_rec["gpu_memory"]["gpu_name"],
            }
        )
        for hr in read(fit_dir / "history.json"):
            hist_rows.append({"unit": uname, "fold": fold, "arm": arm, "lambda_delta": float(u["lambda_delta"]), "seed": seed, **hr})
        for dr in read(fit_dir / "drift.json"):
            drift_rows.append({"unit": uname, "fold": fold, "arm": arm, "lambda_delta": float(u["lambda_delta"]), "seed": seed, **dr})

    cost_sha = p1a_c.write_csv(b3_c.P1B3_RESEARCH_DIR / "P1B3_TRAINING_COST.csv", list(cost_rows[0].keys()), cost_rows)
    hist_sha = p1a_c.write_csv(b3_c.P1B3_RESEARCH_DIR / "P1B3_TRAINING_HISTORY.csv", list(hist_rows[0].keys()), hist_rows)
    drift_sha = p1a_c.write_csv(b3_c.P1B3_RESEARCH_DIR / "P1B3_DRIFT_MONITORING.csv", list(drift_rows[0].keys()), drift_rows)

    seal_doc = {
        "spec_version": b3_c.P1B3_SPEC_VERSION,
        "status": "ALL_8_INNER_SELECTED",
        "lock_sha256": lock_sha,
        "units_total": len(selected_map),
        "max_independent_inner_replay_diff": max_replay_diff,
        "source_val_reads": 0,
        "target_reads": 0,
        "training_cost_csv_sha256": cost_sha,
        "training_history_csv_sha256": hist_sha,
        "drift_monitoring_csv_sha256": drift_sha,
        "units": selected_map,
    }
    seal_sha = p1a_c.write_json(b3_c.SEAL_PATH, seal_doc)
    print(json.dumps({"phase": "p1b3_seal", "status": "ALL_8_INNER_SELECTED", "seal_sha256": seal_sha, "max_replay_diff": max_replay_diff, "val_reads": 0, "target_reads": 0}, indent=2), flush=True)


# =============================================================================
# Phase 5: Single-Pass Post-Seal Pseudo-Extrapolation Evaluation on Held-Out source-val (target_reads = 0!)
# =============================================================================
def _verify_b3_seal() -> Tuple[Dict[str, Any], str, Dict[str, Any], str]:
    if not (b3_c.LOCK_PATH.is_file() and b3_c.SEAL_PATH.is_file() and b3_c.PREFLIGHT_SUMMARY_PATH.is_file()):
        raise PermissionError("BLOCKED: lock, preflight PASS, and inner selection seal required before source-val evaluation.")
    lock = read(b3_c.LOCK_PATH)
    lock_sha = sha(b3_c.LOCK_PATH)
    pf = read(b3_c.PREFLIGHT_SUMMARY_PATH)
    seal = read(b3_c.SEAL_PATH)
    seal_sha = sha(b3_c.SEAL_PATH)
    if (
        pf.get("status") != "PASS"
        or seal.get("status") != "ALL_8_INNER_SELECTED"
        or seal.get("lock_sha256") != lock_sha
        or len(seal.get("units", {})) != 8
        or seal.get("source_val_reads") != 0
        or seal.get("target_reads") != 0
    ):
        raise PermissionError("BLOCKED: invalid P1B3 inner selection seal.")
    return lock, lock_sha, seal, seal_sha


def _score_pseudo_extrap_unit(
    queries_enc: np.ndarray,
    anchor_enc: np.ndarray,
    val_pack: Mapping[str, np.ndarray],
    c_cut: int,
    scorer: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], float]:
    dense_enc = scorer.dense_from_queries(queries_enc)
    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * val_pack["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(0.8) + np.float32(0.2) * np.asarray(anchor_enc, np.float32)).astype(np.float64)
    a_true = (np.float32(0.8) + np.float32(0.2) * val_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)

    base_mask = np.asarray(val_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    anchor_valid = (val_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
    doms = np.asarray(val_pack["domains"], dtype=str)

    strict_cut = int(c_cut + b3_c.MAX_AUX_SHIFT_CYCLES)
    bounds = {
        "strict_outside_rel_time": (strict_cut + 1, 5000),
        "outside_abs_support": (c_cut + 1, 5000),
        "inside_support": (101, c_cut),
        "transition_band": (c_cut + 1, strict_cut),
        "full_source_val": (101, 5000),
    }

    full_cells: Dict[str, List[Dict[str, Any]]] = {}
    decomp_cells: Dict[str, List[Dict[str, Any]]] = {}
    max_id_err = 0.0

    for w in EVAL_WINDOWS_ORDER:
        left, right = bounds[w]
        ww = base_mask.copy()
        ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False
        fc_l, dc_l = [], []
        for i in range(len(native_y)):
            valid = ww[i]
            if not valid.any():
                continue
            y = native_y[i, valid]
            yh = native_p[i, valid]
            e = yh - y
            bias = float(e.mean())
            mse = float(np.mean(e * e))
            fc_l.append(
                {
                    "cell_idx": i,
                    "domain": str(doms[i]),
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
                ea = ahat - a
                ed = (yh - ahat) - (y - a)
                cb = float(np.mean(ed))
                cmse = float(np.mean(ed * ed))
                amse = float(ea * ea)
                cross = float(2.0 * ea * cb)
                max_id_err = max(max_id_err, abs(mse - (amse + cmse + cross)))
                dc_l.append(
                    {
                        "cell_idx": i,
                        "domain": str(doms[i]),
                        "points": int(valid.sum()),
                        "traj_MAPE": float(100.0 * np.mean(np.abs(e) / y)),
                        "traj_MAE": float(np.mean(np.abs(e))),
                        "traj_RMSE": float(math.sqrt(mse)),
                        "traj_bias": bias,
                        "traj_MSE": mse,
                        "anchor_MAPE": float(100.0 * abs(ea) / a),
                        "anchor_MAE": float(abs(ea)),
                        "anchor_bias": float(ea),
                        "anchor_MSE": amse,
                        "change_MAE": float(np.mean(np.abs(ed))),
                        "change_RMSE": float(math.sqrt(cmse)),
                        "change_bias": cb,
                        "change_MSE": cmse,
                        "cross_term": cross,
                    }
                )
        full_cells[w] = fc_l
        decomp_cells[w] = dc_l
    return full_cells, decomp_cells, max_id_err


def _agg_eval_cells(by_seed: Mapping[int, Sequence[Mapping[str, Any]]], keys: Sequence[str], *, is_decomp: bool = False) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}

    def _summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"cells": 0, "points": 0}
        rec: Dict[str, Any] = {"cells": len(rows), "points": int(sum(r["points"] for r in rows))}
        for k in keys:
            rec[k] = float(np.mean([r[k] for r in rows]))
        if not is_decomp:
            tot_pts = sum(r["points"] for r in rows)
            rec["point_MAPE"] = float(sum(r["MAPE"] * r["points"] for r in rows) / tot_pts)
            by_d: Dict[str, List[float]] = {}
            for r in rows:
                by_d.setdefault(str(r["domain"]), []).append(float(r["MAPE"]))
            rec["domain_macro_MAPE"] = float(np.mean([np.mean(vs) for vs in by_d.values()]))
        else:
            rec["neg_cross_cells"] = int(sum(1 for r in rows if r["cross_term"] < 0.0))
        return rec

    for s in p1a_c.SEEDS:
        out[f"seed_{s}"] = _summarize(by_seed[s])

    m1 = {r["cell_idx"]: r for r in by_seed[2024]}
    m2 = {r["cell_idx"]: r for r in by_seed[1234]}
    idxs = sorted(set(m1) & set(m2))
    if not idxs:
        out["paired_seed_mean"] = {"cells": 0, "points": 0}
    else:
        paired = []
        for idx in idxs:
            p: Dict[str, Any] = {"cell_idx": idx, "domain": m1[idx]["domain"], "points": m1[idx]["points"]}
            for k in keys:
                p[k] = 0.5 * (m1[idx][k] + m2[idx][k])
            paired.append(p)
        out["paired_seed_mean"] = _summarize(paired)
    return out


def _run_b3_grad_coupling_audit(
    model: r_mod.P1BAsymmetricModel,
    fit_pack: Mapping[str, np.ndarray],
    fit_masked: Mapping[str, np.ndarray],
    fixed_batches: Sequence[np.ndarray],
    cutoff: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Compute grouped norms & cosines comparing L_delta vs L_A, L_Q, L_Q_add_a, L_Q_delta (zero updates)."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = p1b2._param_group_map(model)
    modes = ("anchor", "query_total", "query_add_a", "query_delta", "direct_delta")
    c_idx = t_r3.CUTOFFS.index(cutoff)
    head = model.core.head

    stats: Dict[str, Dict[str, List[float]]] = {
        gn: {
            "norm_A": [], "norm_Q": [], "norm_Q_delta": [], "norm_L_delta": [],
            "cos_A_Q": [], "cos_A_Qdelta": [], "cos_A_Ldelta": [], "cos_Q_Ldelta": [], "cos_Qdelta_Ldelta": [],
        }
        for gn in p1b2.PARAM_GROUP_ORDER
    }

    for b_idx in fixed_batches:
        den = b3_c.compute_b3_effective_batch_denominators(fit_pack, fit_masked, b_idx, 40 if cutoff == 100 else cutoff)
        d_den = den["delta_den100"] if cutoff == 100 else den["delta_denK"]
        a_den = int(np.asarray(fit_pack["anchor_mask"][b_idx, c_idx], dtype=bool).sum())
        q_den = den["q_den"]

        acc = {m: {id(p): torch.zeros_like(p, dtype=torch.float64) for p in params} for m in modes}
        model.zero_grad(set_to_none=True)
        for mb_idx in [b_idx[s : s + t_r3.MICROBATCH] for s in range(0, len(b_idx), t_r3.MICROBATCH)]:
            fi = m_r3.extract_arm_forward_inputs(fit_masked, "M10", mb_idx, cutoff=100, device=device)
            tmb = b3_c.extract_b3_microbatch_targets(fit_pack, fit_masked, mb_idx, 40 if cutoff == 100 else cutoff, device)
            a_tgt = torch.where(
                torch.from_numpy(np.ascontiguousarray(fit_pack["anchor_mask"][mb_idx, c_idx])).to(device=device, dtype=torch.bool),
                torch.from_numpy(np.ascontiguousarray(fit_pack["anchor_targets"][mb_idx, c_idx])).to(device=device, dtype=torch.float32),
                torch.zeros(len(mb_idx), device=device, dtype=torch.float32),
            )
            a_msk = torch.from_numpy(np.ascontiguousarray(fit_pack["anchor_mask"][mb_idx, c_idx])).to(device=device, dtype=torch.bool)
            d_tgt = tmb["delta_target100"] if cutoff == 100 else tmb["delta_targetK"]
            d_msk = tmb["delta_mask100"] if cutoff == 100 else tmb["delta_maskK"]

            enc = model.encode_views(fi)
            fc = model.forecast_from_views(enc, cutoff=cutoff, return_diagnostics=True)
            a, q, d = fc["anchor"], fc["queries"], fc["delta"]

            l_map = {
                "anchor": t_r3._masked_sq_sum_diff(a, a_tgt, a_msk, a_den),
                "query_total": t_r3._masked_sq_sum_diff(q, tmb["q_target"], tmb["q_mask"], q_den),
                "query_add_a": t_r3._masked_sq_sum_diff(a.unsqueeze(-1) + d.detach(), tmb["q_target"], tmb["q_mask"], q_den),
                "query_delta": t_r3._masked_sq_sum_diff(a.detach().unsqueeze(-1) + d, tmb["q_target"], tmb["q_mask"], q_den),
                "direct_delta": t_r3._masked_sq_sum_diff(d, d_tgt, d_msk, d_den),
            }
            for mi, m in enumerate(modes):
                gs = torch.autograd.grad(l_map[m], params, retain_graph=(mi < len(modes) - 1), allow_unused=True)
                for p, g in zip(params, gs):
                    if g is not None:
                        acc[m][id(p)] += g.detach().double()

        for gn in p1b2.PARAM_GROUP_ORDER:
            gp = groups[gn]
            va = p1b2._flatten_group_grads(acc["anchor"], gp)
            vq = p1b2._flatten_group_grads(acc["query_total"], gp)
            vqd = p1b2._flatten_group_grads(acc["query_delta"], gp)
            vld = p1b2._flatten_group_grads(acc["direct_delta"], gp)
            na, nq, nqd, nld = float(va.norm()), float(vq.norm()), float(vqd.norm()), float(vld.norm())

            def _c(x: torch.Tensor, y: torch.Tensor, nx: float, ny: float) -> float:
                return float(torch.dot(x, y).item() / (nx * ny)) if (nx > 1e-15 and ny > 1e-15) else float("nan")

            st = stats[gn]
            st["norm_A"].append(na)
            st["norm_Q"].append(nq)
            st["norm_Q_delta"].append(nqd)
            st["norm_L_delta"].append(nld)
            st["cos_A_Q"].append(_c(va, vq, na, nq))
            st["cos_A_Qdelta"].append(_c(va, vqd, na, nqd))
            st["cos_A_Ldelta"].append(_c(va, vld, na, nld))
            st["cos_Q_Ldelta"].append(_c(vq, vld, nq, nld))
            st["cos_Qdelta_Ldelta"].append(_c(vqd, vld, nqd, nld))

    out_rows = []
    for gn in p1b2.PARAM_GROUP_ORDER:
        st = stats[gn]

        def _m(vals: List[float]) -> Any:
            vv = [x for x in vals if math.isfinite(x)]
            return float(np.mean(vv)) if vv else "NA"

        out_rows.append(
            {
                "cutoff_K": cutoff,
                "param_group": gn,
                "num_params": int(sum(p.numel() for p in groups[gn])),
                "norm_g_anchor": float(np.mean(st["norm_A"])),
                "norm_g_query": float(np.mean(st["norm_Q"])),
                "norm_g_query_delta": float(np.mean(st["norm_Q_delta"])),
                "norm_g_direct_L_delta": float(np.mean(st["norm_L_delta"])),
                "cos_anchor_vs_query": _m(st["cos_A_Q"]),
                "cos_anchor_vs_query_delta": _m(st["cos_A_Qdelta"]),
                "cos_anchor_vs_direct_L_delta": _m(st["cos_A_Ldelta"]),
                "cos_query_vs_direct_L_delta": _m(st["cos_Q_Ldelta"]),
                "cos_query_delta_vs_direct_L_delta": _m(st["cos_Qdelta_Ldelta"]),
            }
        )
    return out_rows


def cmd_evaluate(args: argparse.Namespace) -> None:
    lock, lock_sha, seal, seal_sha = _verify_b3_seal()
    manifest = read(b3_c.SPLIT_MANIFEST_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = t_r3.load_certified_scorer()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    t_r3.configure_fp32_precision(device)
    b3_c.P1B3_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    p1a_fits_dir, _ = p1b1._resolve_p1a_dirs(args.p1a_cache_root)
    p1b1_fits_dir = Path(args.p1b1_fits_root) if args.p1b1_fits_root else p1b1.P1B1_FITS_DIR

    full_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    decomp_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    dyn_rep_rows: List[Dict[str, Any]] = []
    grad_rows: List[Dict[str, Any]] = []
    pred_shas: Dict[str, str] = {}
    max_id_err = 0.0

    for fold in p1a_c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        sp = manifest["folds"][fold]
        c_cut = int(sp["c_cut_abs_cycle"])
        strict_cut = int(c_cut + b3_c.MAX_AUX_SHIFT_CYCLES)
        fit_idx = np.asarray(sp["fit_indices"], dtype=np.int64)

        # Open held-out source-val ONCE after seal verification (target_reads remains strictly 0!)
        val_pack = p1a_c.load_authenticated_source_role(fold, "val", r4_lock, source_archive_root=args.source_archive_root)
        val_clean = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock, static_cache_root=args.static_cache_root))
        raw_tr = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        raw_tm = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        fit_pack = b3_c.build_truncated_subpack(raw_tr, fit_idx, c_cut)
        fit_masked = b3_c.slice_static_cache(raw_tm, fit_idx)
        it_grad = t_r3.fair_batch_iterator(len(fit_idx), seed=2024, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)
        fixed_batches = [next(it_grad) for _ in range(8)]

        # Optional reference H0 representations on source_val_clean from sealed P1-A Route-00 & P1-B1 Route-10
        ref_h0_r00: Dict[int, np.ndarray] = {}
        ref_h0_r10: Dict[int, np.ndarray] = {}
        for seed in p1a_c.SEEDS:
            r00_pt = p1a_fits_dir / f"{fold}__M10-DoubleOff__{seed}" / "selected.pt"
            if r00_pt.is_file():
                m00 = r_mod.P1BAsymmetricModel("Route-00", cal, seed=seed).to(device=device, dtype=torch.float32)
                m00.core.load_state_dict(torch.load(r00_pt, map_location=device, weights_only=False)["model"], strict=True)
                ref_h0_r00[seed] = p1b2._extract_both_views_summary_and_anchor(m00, val_clean, device)["H0"]
            r10_pt = p1b1_fits_dir / f"{fold}__Route-10__{seed}" / "selected.pt"
            if r10_pt.is_file():
                m10 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
                m10.core.load_state_dict(torch.load(r10_pt, map_location=device, weights_only=False)["model"], strict=True)
                ref_h0_r10[seed] = p1b2._extract_both_views_summary_and_anchor(m10, val_clean, device)["H0"]

        loaded_views: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
        loaded_models: Dict[Tuple[str, int], r_mod.P1BAsymmetricModel] = {}

        for u in lock["units_all_8"]:
            if u["fold"] != fold:
                continue
            uname = u["name"]
            arm = u["arm"]
            seed = int(u["seed"])
            sel_pt = b3_c.P1B3_FITS_DIR / uname / "selected.pt"
            if sha(sel_pt) != seal["units"][uname]["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint SHA mismatch for {uname}")
            model = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            model.core.load_state_dict(torch.load(sel_pt, map_location=device, weights_only=False)["model"], strict=True)
            model.eval()
            loaded_models[(arm, seed)] = model

            pred = p1b1._predict_clean_p1b(model, val_clean, device)
            pred_shas[uname] = p1a_c.atomic_npz_save(
                b3_c.P1B3_EVAL_DIR / f"{uname}.npz",
                ids=val_pack["ids"],
                queries=pred["queries"],
                anchor=pred["anchor"],
                a0=pred["a0"],
                a1=pred["a1"],
            )
            fc, dc, id_err = _score_pseudo_extrap_unit(pred["queries"], pred["anchor"], val_pack, c_cut, scorer)
            max_id_err = max(max_id_err, id_err)
            for w in EVAL_WINDOWS_ORDER:
                full_store.setdefault((arm, fold, w), {})[seed] = fc[w]
                decomp_store.setdefault((arm, fold, w), {})[seed] = dc[w]

            loaded_views[(arm, seed)] = p1b2._extract_both_views_summary_and_anchor(model, val_clean, device)

            # Gradient coupling audit on 8 fixed truncated inner-fit batches across K=100,80,60,40
            w_before = p1a_c.model_state_sha256(model.core)
            for ck in (100, 80, 60, 40):
                for gr in _run_b3_grad_coupling_audit(model, fit_pack, fit_masked, fixed_batches, ck, device):
                    grad_rows.append({"unit": uname, "fold": fold, "arm": arm, "lambda_delta": float(u["lambda_delta"]), "seed": seed, **gr})
            if p1a_c.model_state_sha256(model.core) != w_before:
                raise RuntimeError(f"Weight mutation detected during B3 gradient audit on {uname}")

        # Time dynamics + view drift + H0/H1 representation & cross-model CKA on source_val_clean
        eval_cycles = (500, c_cut, strict_cut + 1, 1500, 2000, 3187, 5000)
        a_true_nat = (np.float32(0.8) + np.float32(0.2) * val_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
        a_valid = (val_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true_nat) & (a_true_nat > 0.01)
        q_mask_full = np.asarray(val_pack["query_loss_mask"], dtype=bool)

        for seed in p1a_c.SEEDS:
            h0_c0 = loaded_views[("B3-C0", seed)]["H0"].astype(np.float64)
            h0_c1 = loaded_views[("B3-C1", seed)]["H0"].astype(np.float64)
            cka_c1_vs_c0 = p1b2._linear_cka(h0_c1, h0_c0)

            for arm in b3_c.P1B3_ARM_NAMES:
                uname = f"{fold}__{arm}__{seed}"
                model = loaded_models[(arm, seed)]
                vw = loaded_views[(arm, seed)]
                h0, a0, h1, a1 = vw["H0"], vw["a0"], vw["H1"], vw["a1"]

                # Sa_10 on full source-val query_loss_mask
                t_grid = r_mod.query_time_grid(model.core.head, cutoff=100, dtype=torch.float32).to(device)
                with torch.no_grad():
                    h0_t = torch.from_numpy(h0).to(device=device, dtype=torch.float32)
                    a0_t = torch.from_numpy(a0).to(device=device, dtype=torch.float32)
                    a1_t = torch.from_numpy(a1).to(device=device, dtype=torch.float32)
                    d_end = r_mod.head_delta_at_t(model.core.head, h0_t, a0_t, t_grid).cpu().numpy()
                    d_swp = r_mod.head_delta_at_t(model.core.head, h0_t, a1_t, t_grid).cpu().numpy()
                sa_vals = (0.2 * np.abs(d_end.astype(np.float64) - d_swp.astype(np.float64)))[q_mask_full]

                a0_nat = 0.8 + 0.2 * a0.astype(np.float64)
                a1_nat = 0.8 + 0.2 * a1.astype(np.float64)
                n0 = np.linalg.norm(h0.astype(np.float64), axis=-1)
                n1 = np.linalg.norm(h1.astype(np.float64), axis=-1)
                cos_01 = float(np.mean(np.sum(h0 * h1, axis=-1) / np.maximum(n0 * n1, 1e-12)))
                cka_01 = p1b2._linear_cka(h0, h1)
                cka_vs_p1a_r00 = p1b2._linear_cka(h0, ref_h0_r00[seed]) if seed in ref_h0_r00 else "NA"
                cka_vs_p1b1_r10 = p1b2._linear_cka(h0, ref_h0_r10[seed]) if seed in ref_h0_r10 else "NA"

                dyn = p1b2._compute_time_dynamics_for_views(model.core.head, h0, a0, eval_cycles, device)
                for ti, cyc in enumerate(eval_cycles):
                    dyn_rep_rows.append(
                        {
                            "unit": uname,
                            "fold": fold,
                            "arm": arm,
                            "seed": seed,
                            "c_cut_abs_cycle": c_cut,
                            "abs_cycle": int(cyc),
                            "t_head": round((cyc - 100.0) / 1000.0, 6),
                            "D_nat_mean": float(dyn["D_nat"][:, ti].mean()),
                            "dD_dt_nat_mean": float(dyn["d1_nat"][:, ti].mean()),
                            "d2D_dt2_nat_mean": float(dyn["d2_nat"][:, ti].mean()),
                            "J_a_abs_mean": float(np.abs(dyn["J_a"][:, ti]).mean()),
                            "frac_pos_slope": float((dyn["d1_nat"][:, ti] > 0.0).mean()),
                            "frac_steep_neg_lt_m0p10": float((dyn["d1_nat"][:, ti] < -0.10).mean()),
                            "attr_t_div_5": float(dyn["attr_phi"][:, ti, 0].mean()),
                            "attr_log1p_t": float(dyn["attr_phi"][:, ti, 1].mean()),
                            "attr_sin_t": float(dyn["attr_phi"][:, ti, 2].mean()),
                            "attr_exp_2p00": float(dyn["attr_phi"][:, ti, 5].mean()),
                            "G_view_val": float(np.mean(np.abs(a0_nat - a1_nat))),
                            "E0_val": float(np.mean(np.abs(a0_nat[a_valid] - a_true_nat[a_valid]))),
                            "E1_val": float(np.mean(np.abs(a1_nat[a_valid] - a_true_nat[a_valid]))),
                            "Sa10_mean_val": float(np.mean(sa_vals)),
                            "Sa10_p95_val": float(np.percentile(sa_vals, 95.0)),
                            "Sa10_max_val": float(np.max(sa_vals)),
                            "H0_norm_mean": float(n0.mean()),
                            "H1_norm_mean": float(n1.mean()),
                            "cos_H0_H1": cos_01,
                            "CKA_H0_H1": cka_01,
                            "CKA_C1_vs_C0_H0": cka_c1_vs_c0,
                            "CKA_H0_vs_P1A_Route00": cka_vs_p1a_r00,
                            "CKA_H0_vs_P1B1_Route10": cka_vs_p1b1_r10,
                        }
                    )

    # Export P1B3_PSEUDO_EXTRAP_METRICS.csv & P1B3_DECOMPOSITION.csv
    full_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    extra_full_keys = ("point_MAPE", "domain_macro_MAPE")
    metrics_rows: List[Dict[str, Any]] = []
    m_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for arm in b3_c.P1B3_ARM_NAMES:
        lam = b3_c.P1B3_ARM_BY_NAME[arm]["lambda_delta"]
        for w in EVAL_WINDOWS_ORDER:
            by_f = {f: _agg_eval_cells(full_store[(arm, f, w)], full_keys, is_decomp=False) for f in p1a_c.FOLDS}
            for sc in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in p1a_c.FOLDS:
                    rec = by_f[f][sc]
                    row = {"arm": arm, "lambda_delta": lam, "scope": sc, "fold": f, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in (*full_keys, *extra_full_keys):
                        row[k] = rec.get(k, "NA")
                    metrics_rows.append(row)
                    m_lookup[(arm, sc, f, w)] = row
                r0, r1 = by_f["ISU_ILCC"][sc], by_f["MATR"][sc]
                eq = {"arm": arm, "lambda_delta": lam, "scope": sc, "fold": "equal_fold", "window": w, "cells": r0["cells"] + r1["cells"], "points": r0["points"] + r1["points"]}
                for k in (*full_keys, *extra_full_keys):
                    eq[k] = 0.5 * (r0[k] + r1[k]) if (r0["cells"] > 0 and r1["cells"] > 0) else "NA"
                metrics_rows.append(eq)
                m_lookup[(arm, sc, "equal_fold", w)] = eq

    m_csv_sha = p1a_c.write_csv(
        b3_c.P1B3_RESEARCH_DIR / "P1B3_PSEUDO_EXTRAP_METRICS.csv",
        ["arm", "lambda_delta", "scope", "fold", "window", "cells", "points", *full_keys, *extra_full_keys],
        metrics_rows,
    )

    dc_keys = (
        "traj_MAPE", "traj_MAE", "traj_RMSE", "traj_bias", "traj_MSE",
        "anchor_MAPE", "anchor_MAE", "anchor_bias", "anchor_MSE",
        "change_MAE", "change_RMSE", "change_bias", "change_MSE", "cross_term",
    )
    dc_rows: List[Dict[str, Any]] = []
    dc_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for arm in b3_c.P1B3_ARM_NAMES:
        lam = b3_c.P1B3_ARM_BY_NAME[arm]["lambda_delta"]
        for w in EVAL_WINDOWS_ORDER:
            by_f = {f: _agg_eval_cells(decomp_store[(arm, f, w)], dc_keys, is_decomp=True) for f in p1a_c.FOLDS}
            for sc in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in p1a_c.FOLDS:
                    rec = by_f[f][sc]
                    row = {"arm": arm, "lambda_delta": lam, "scope": sc, "fold": f, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in dc_keys:
                        row[k] = rec.get(k, "NA")
                    row["neg_cross_cells"] = rec.get("neg_cross_cells", 0)
                    row["mse_decomp_gap"] = abs(rec["traj_MSE"] - (rec["anchor_MSE"] + rec["change_MSE"] + rec["cross_term"])) if rec["cells"] > 0 else "NA"
                    dc_rows.append(row)
                    dc_lookup[(arm, sc, f, w)] = row
                r0, r1 = by_f["ISU_ILCC"][sc], by_f["MATR"][sc]
                eq = {"arm": arm, "lambda_delta": lam, "scope": sc, "fold": "equal_fold", "window": w, "cells": r0["cells"] + r1["cells"], "points": r0["points"] + r1["points"]}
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
                dc_lookup[(arm, sc, "equal_fold", w)] = eq

    dc_csv_sha = p1a_c.write_csv(
        b3_c.P1B3_RESEARCH_DIR / "P1B3_DECOMPOSITION.csv",
        ["arm", "lambda_delta", "scope", "fold", "window", "cells", "points", *dc_keys, "neg_cross_cells", "mse_decomp_gap"],
        dc_rows,
    )
    dyn_csv_sha = p1a_c.write_csv(b3_c.P1B3_RESEARCH_DIR / "P1B3_TIME_AND_REP_DIAGNOSTICS.csv", list(dyn_rep_rows[0].keys()), dyn_rep_rows)
    grad_csv_sha = p1a_c.write_csv(b3_c.P1B3_RESEARCH_DIR / "P1B3_GRADIENT_COUPLING.csv", list(grad_rows[0].keys()), grad_rows)

    # Automated Section 6 Promotion Decision
    fold_decisions: Dict[str, Any] = {}
    all_promote = True
    for f in p1a_c.FOLDS:
        c0_out = float(m_lookup[("B3-C0", "paired_seed_mean", f, "strict_outside_rel_time")]["MAPE"])
        c1_out = float(m_lookup[("B3-C1", "paired_seed_mean", f, "strict_outside_rel_time")]["MAPE"])
        c0_in = float(m_lookup[("B3-C0", "paired_seed_mean", f, "inside_support")]["MAPE"])
        c1_in = float(m_lookup[("B3-C1", "paired_seed_mean", f, "inside_support")]["MAPE"])
        c0_amae = float(dc_lookup[("B3-C0", "paired_seed_mean", f, "full_source_val")]["anchor_MAE"])
        c1_amae = float(dc_lookup[("B3-C1", "paired_seed_mean", f, "full_source_val")]["anchor_MAE"])

        strict_improves = c1_out < c0_out
        in_rel_deg = (c1_in - c0_in) / c0_in
        amae_rel_deg = (c1_amae - c0_amae) / c0_amae
        in_ok = in_rel_deg <= 0.05
        amae_ok = amae_rel_deg <= 0.05
        fold_pass = strict_improves and in_ok and amae_ok
        all_promote = all_promote and fold_pass
        fold_decisions[f] = {
            "strict_outside_MAPE_C0": c0_out,
            "strict_outside_MAPE_C1": c1_out,
            "strict_outside_delta_pp": c1_out - c0_out,
            "strict_outside_improves": strict_improves,
            "inside_support_MAPE_C0": c0_in,
            "inside_support_MAPE_C1": c1_in,
            "inside_support_rel_change": in_rel_deg,
            "inside_support_le_5pct_deg": in_ok,
            "anchor_MAE_C0": c0_amae,
            "anchor_MAE_C1": c1_amae,
            "anchor_MAE_rel_change": amae_rel_deg,
            "anchor_MAE_le_5pct_deg": amae_ok,
            "fold_pass": fold_pass,
        }

    gate_doc = {
        "spec_version": b3_c.P1B3_SPEC_VERSION,
        "status": "OPENED_SOURCE_VAL_ONCE_AFTER_8_INNER_SEALED",
        "lock_sha256": lock_sha,
        "inner_seal_sha256": seal_sha,
        "pre_seal_source_val_reads": 0,
        "post_seal_source_val_folds_opened": 2,
        "target_reads": 0,
        "optimizer_updates_during_eval": 0,
        "max_abs_mse_identity_err": max_id_err,
        "prediction_archives_sha256": pred_shas,
        "output_csv_sha256": {
            "P1B3_PSEUDO_EXTRAP_METRICS.csv": m_csv_sha,
            "P1B3_DECOMPOSITION.csv": dc_csv_sha,
            "P1B3_TIME_AND_REP_DIAGNOSTICS.csv": dyn_csv_sha,
            "P1B3_GRADIENT_COUPLING.csv": grad_csv_sha,
        },
    }
    p1a_c.write_json(b3_c.EVAL_GATE_PATH, gate_doc)

    decision_doc = {
        "spec_version": b3_c.P1B3_SPEC_VERSION,
        "promotion_status": "PROMOTE_B3_C1" if all_promote else "DO_NOT_PROMOTE_B3_C1",
        "all_criteria_met": all_promote,
        "target_reads": 0,
        "folds": fold_decisions,
    }
    p1a_c.write_json(b3_c.P1B3_RESEARCH_DIR / "P1B3_PROMOTION_DECISION.json", decision_doc)
    print(json.dumps({"phase": "p1b3_evaluate", **decision_doc, "max_mse_identity_err": max_id_err}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "preflight", "train", "seal", "evaluate"))
    parser.add_argument("--units", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    parser.add_argument("--p1a-cache-root", type=Path, default=None)
    parser.add_argument("--p1b1-fits-root", type=Path, default=None)
    args = parser.parse_args()

    if args.phase == "lock":
        cmd_lock(args)
    elif args.phase == "preflight":
        cmd_preflight(args)
    elif args.phase == "train":
        cmd_train(args)
    elif args.phase == "seal":
        cmd_seal(args)
    elif args.phase == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
