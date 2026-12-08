"""Phase 6 Runner for CE-Mamba Main Architecture & Ablation Matrix (CE0..CE4, CE4-Pool, CE4-NoPhysics).

Supports partial execution (--arms, --splits, --folds, --seeds) and smoke testing (--smoke)
so Local RTX 4060 and Remote RTX A6000 can run disjoint arms/splits in parallel.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.ce_mamba_models import (
    CAL_LR,
    CAL_STEPS,
    CAL_WD,
    CE_ARMS,
    EVO_BATCH,
    EVO_EPOCHS,
    EVO_LR,
    EVO_WD,
    CalibrationStream,
    EvolutionStream,
    compute_oof_calibration_predictions,
    train_and_eval_evolution_arm,
)
from scripts.phase6.common import (
    K_BINS,
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_ordered_id_sha256,
    compute_run_config_hash,
    load_phase6_bundle,
    measure_flops_torch_module,
    prepare_fold_calibration_tensors,
    resolve_and_verify_device,
    save_verified_prediction_npz,
    set_strict_fp32_determinism,
    validate_cached_prediction_npz,
    write_strict_json,
)


def _compute_vrcss_eval_metrics(
    q_pred_ev: np.ndarray,    # [N_ev, 4, 5000, 8]
    ev_sp: Dict[str, Any],
    ev_sel: np.ndarray,
) -> Dict[str, float]:
    """Evaluate predicted bin capacities q_pred_ev against true q_future_fp16 over vrcss_future_valid."""
    q_true = ev_sp["q_future_fp16"][ev_sel].numpy().astype(np.float64)   # [N, 5000, 8]
    vv = ev_sp["vrcss_future_valid"][ev_sel].numpy().astype(bool)       # [N, 5000]
    sq_sum = 0.0
    abs_sum = 0.0
    cnt = 0
    for si, S in enumerate(PREFIX_GRID):
        mv = vv[:, S:]  # [N, 5000-S]
        if not np.any(mv):
            continue
        qp = q_pred_ev[:, si, : MAX_TARGET_LEN - S, :].astype(np.float64)
        qt = q_true[:, S:, :]
        diff = qp[mv] - qt[mv]
        sq_sum += float(np.sum(diff * diff))
        abs_sum += float(np.sum(np.abs(diff)))
        cnt += int(diff.size)
    if cnt == 0:
        return {"vrcss_bin_mse": float("nan"), "vrcss_bin_mae": float("nan"), "vrcss_eval_bins": 0}
    return {
        "vrcss_bin_mse": sq_sum / float(cnt),
        "vrcss_bin_mae": abs_sum / float(cnt),
        "vrcss_eval_bins": int(cnt),
    }


def _compute_anchor_dict(raw_sp: Dict[int, Dict[str, Any]], sel: Optional[np.ndarray] = None) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for S in PREFIX_GRID:
        arr = raw_sp[S]["common_anchor"][:, 1].astype(np.float64)
        out[S] = arr if sel is None else arr[sel]
    return out


def _measure_ce_arm_flops(arm: str, device: torch.device, M_B3_dev: torch.Tensor) -> Dict[str, int]:
    """Measure exact per-(cell, S=100) forward FLOPs for Calibration + Evolution streams."""
    cal = CalibrationStream().to(device).eval()
    x_r3 = torch.randn(1, 78, device=device)
    x_v = torch.randn(1, 24, device=device)
    mv = torch.ones(1, dtype=torch.bool, device=device)
    p_obs = torch.full((1, K_BINS), 1.0 / K_BINS, device=device)
    fl_cal = measure_flops_torch_module(lambda: cal.forward_endpoint_knots(x_r3, x_v, mv, x_v, mv, 100, p_obs=p_obs))
    cal_params = sum(p.numel() for p in cal.core.parameters())
    cal_vrcss_params = sum(p.numel() for p in cal.parameters())
    if arm == "CE0":
        return {"cal_params": int(cal_params), "cal_vrcss_params": int(cal_vrcss_params), "evo_params": 0, "total_params": int(cal_params), "flops_s100": int(fl_cal)}

    evo = EvolutionStream(arm=arm).to(device).eval()
    d_cyc = 14 if evo.use_vrcss_inputs else 5
    R1 = torch.randn(1, 100, 2, 2, 101, device=device)
    Rm1 = torch.ones(1, 100, 2, 101, dtype=torch.bool, device=device)
    cf1 = torch.randn(1, 100, d_cyc, device=device)
    cv1 = torch.ones(1, 100, dtype=torch.bool, device=device)
    fl_evo = measure_flops_torch_module(
        lambda: evo.forward_from_cycle_tokens(evo.encode_cycle_tokens(R1, Rm1, cf1, cv1), cv1, 3, 100, M_B3_dev)
    )
    evo_params = sum(p.numel() for p in evo.parameters())
    tot_params = (cal_vrcss_params if evo.use_vrcss_physics else cal_params) + evo_params
    tot_flops = (fl_cal + fl_evo) if (fl_cal > 0 and fl_evo > 0) else -1
    return {
        "cal_params": int(cal_params),
        "cal_vrcss_params": int(cal_vrcss_params),
        "evo_params": int(evo_params),
        "total_params": int(tot_params),
        "flops_s100": int(tot_flops),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 CE-Mamba ablation matrix")
    parser.add_argument("--bundle", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "reports" / "phase6" / "runs"))
    parser.add_argument("--arms", type=str, default=",".join(CE_ARMS))
    parser.add_argument("--splits", type=str, default="lodo,val")
    parser.add_argument("--seeds", type=str, default="42,2024")
    parser.add_argument("--folds", type=str, default="all", help="Comma list of LODO fold indices 0..9 or 'all'")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--require-gpu", action="store_true", help="Fail if CUDA is unavailable (never fall back to CPU)")
    parser.add_argument("--expected-gpu", type=str, default=None, help="Required substring in CUDA device name (e.g. A6000)")
    parser.add_argument("--cal-steps", type=int, default=CAL_STEPS)
    parser.add_argument("--evo-epochs", type=int, default=EVO_EPOCHS)
    parser.add_argument("--evo-wd", type=float, default=EVO_WD)
    parser.add_argument("--batch-size", type=int, default=EVO_BATCH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Quick 1-fold, 1-seed, 10-epoch smoke test")
    args = parser.parse_args()

    set_strict_fp32_determinism()
    dev = resolve_and_verify_device(
        args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "ce_mamba"
    preds_dir.mkdir(parents=True, exist_ok=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        assert a in CE_ARMS, f"Unknown arm {a}"
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cal_steps = 80 if args.smoke else args.cal_steps
    evo_epochs = 10 if args.smoke else args.evo_epochs

    bundle = load_phase6_bundle(Path(args.bundle) if args.bundle else None)
    assert bundle.get("test_accessed") is False
    pre = build_raw_r3_and_seq(bundle)
    tr_sp = bundle["train"]
    va_sp = bundle["val"]
    M_B3 = pre["M_B3"]
    M_B3_dev = torch.from_numpy(M_B3.astype(np.float32)).to(dev)
    tr_id_sha = str(bundle.get("train_ordered_id_sha256") or compute_ordered_id_sha256(tr_sp["file_name"]))
    va_id_sha = str(bundle.get("val_ordered_id_sha256") or compute_ordered_id_sha256(va_sp["file_name"]))
    data_ver_h = str(bundle.get("data_version_hash") or "")
    prep_ver_h = str(bundle.get("preprocess_version_hash") or "")
    vrcss_scheme = str(bundle.get("vrcss_scheme") or "scheme_a_spec_open")

    if args.smoke:
        seeds = [42]
        fold_ids = [0]
        splits = ["lodo", "val"]
    elif args.folds == "all":
        fold_ids = list(range(len(pre["lodo_folds"])))
    else:
        fold_ids = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    expected_n_folds = len(pre["lodo_folds"])
    is_full_lodo = (sorted(set(fold_ids)) == list(range(expected_n_folds)))

    def _arm_cfg_hash(arm: str, split_lbl: str, sd: int) -> str:
        return compute_run_config_hash({
            "arm": arm,
            "split": split_lbl,
            "seed": int(sd),
            "cal_lr": CAL_LR,
            "cal_wd": CAL_WD,
            "cal_steps": int(cal_steps),
            "evo_lr": EVO_LR,
            "evo_wd": float(args.evo_wd),
            "evo_epochs": int(evo_epochs),
            "batch_size": int(args.batch_size),
            "vrcss_scheme": vrcss_scheme,
            "data_version_hash": data_ver_h,
            "preprocess_version_hash": prep_ver_h,
            "ordered_id_sha256": tr_id_sha if split_lbl == "lodo" else va_id_sha,
            "smoke": bool(args.smoke),
        })

    # Log param counts & FLOPs once
    cost_rows: List[Dict[str, Any]] = []
    for arm in arms:
        cm = _measure_ce_arm_flops(arm, dev, M_B3_dev)
        cost_rows.append({"arm": arm, **cm})
        print(f"[SPEC] {arm:14s} cal_p={cm['cal_params']} evo_p={cm['evo_params']} tot_p={cm['total_params']} flops_s100={cm['flops_s100']}")

    # Run LODO folds
    if "lodo" in splits:
        n_tr = len(tr_sp["file_name"])
        for sd in seeds:
            tag = "_smoke" if args.smoke else ("" if is_full_lodo else f"_partial_{'_'.join(str(x) for x in fold_ids)}")
            pending_arms: List[str] = []
            for a in arms:
                npz_c = preds_dir / f"lodo_{a}_seed{sd}{tag}.npz"
                if args.overwrite or args.smoke or not is_full_lodo:
                    pending_arms.append(a)
                else:
                    ok_c, _ = validate_cached_prediction_npz(
                        npz_c,
                        expected_config_hash=_arm_cfg_hash(a, "lodo", sd),
                        expected_n_folds=expected_n_folds,
                        expected_ordered_id_sha256=tr_id_sha,
                        require_complete=True,
                    )
                    if not ok_c:
                        pending_arms.append(a)
            if not pending_arms:
                print(f"[LODO seed={sd}] All requested arms verified in cache, skipping.", flush=True)
                continue
            # Per-arm OOF accumulators across selected folds
            arm_oof_delta = {
                arm: {S: np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64) for S in PREFIX_GRID}
                for arm in pending_arms
            }
            arm_oof_q = {
                arm: np.zeros((n_tr, 4, MAX_TARGET_LEN, K_BINS), dtype=np.float32)
                for arm in pending_arms if arm in ("CE4", "CE4-Pool")
            }
            arm_fold_telem: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in pending_arms}
            covered_idx: List[int] = []

            for fi in fold_ids:
                fd_info = pre["lodo_folds"][fi]
                fname = fd_info["fold_name"]
                tr_idx = fd_info["tr_idx"]
                va_idx = fd_info["va_idx"]
                covered_idx.extend(va_idx.tolist())
                print(f"[LODO seed={sd}] Fold {fi}/{len(pre['lodo_folds'])-1}: target={fname} (N_tr={len(tr_idx)}, N_va={len(va_idx)})", flush=True)

                fold_data = prepare_fold_calibration_tensors(
                    bundle, pre,
                    tr_sp=tr_sp, ev_sp=tr_sp,
                    raw_tr_sp=pre["raw_tr"], raw_ev_sp=pre["raw_tr"],
                    V_seq_tr_raw=pre["V_seq_tr"], V_val_tr_raw=pre["V_val_tr"],
                    V_seq_ev_raw=pre["V_seq_tr"], V_val_ev_raw=pre["V_val_tr"],
                    tr_idx=tr_idx, ev_idx=va_idx,
                )
                _, soh_oof, q_oof, soh_cal_ev, q_cal_ev, cal_t = compute_oof_calibration_predictions(
                    fold_data, M_B3_dev, dev, seed=sd, steps=cal_steps,
                )
                a_ev_np = fold_data["a_ev"].cpu().numpy().astype(np.float64)

                if "CE0" in pending_arms:
                    soh_np = soh_cal_ev.cpu().numpy().astype(np.float64)
                    for si, S in enumerate(PREFIX_GRID):
                        arm_oof_delta["CE0"][S][va_idx] = soh_np[:, si, :] - a_ev_np[:, si : si + 1]
                    v_m = _compute_vrcss_eval_metrics(q_cal_ev.cpu().numpy(), tr_sp, va_idx)
                    arm_fold_telem["CE0"].append({
                        "fold": fname, "n_ev": len(va_idx), "train_time_s": cal_t,
                        "beta_10": 0.0, "beta_25": 0.0, "beta_50": 0.0, "beta_100": 0.0,
                        "resid_mean": 0.0, "resid_rms": 0.0, "resid_abs_p95": 0.0, "sat_rate": 0.0,
                        "sum_consistency_max_err": 0.0, **v_m,
                    })

                for arm in pending_arms:
                    if arm == "CE0":
                        continue
                    out = train_and_eval_evolution_arm(
                        arm, fold_data, soh_oof, q_oof, soh_cal_ev, q_cal_ev, M_B3_dev, dev,
                        seed=sd, epochs=evo_epochs, batch_size=args.batch_size, weight_decay=args.evo_wd,
                    )
                    for S in PREFIX_GRID:
                        arm_oof_delta[arm][S][va_idx] = out["delta_ev"][S]
                    telem = dict(out["telemetry"])
                    telem["fold"] = fname
                    telem["n_ev"] = len(va_idx)
                    if out["q_pred_ev"] is not None:
                        arm_oof_q[arm][va_idx] = out["q_pred_ev"]
                        telem.update(_compute_vrcss_eval_metrics(out["q_pred_ev"], tr_sp, va_idx))
                    else:
                        telem.update({"vrcss_bin_mse": float("nan"), "vrcss_bin_mae": float("nan"), "vrcss_eval_bins": 0})
                    arm_fold_telem[arm].append(telem)
                    print(
                        f"  {arm:14s} time={telem['train_time_s']:.2f}s betas=[{telem['beta_10']:.3f},{telem['beta_25']:.3f},{telem['beta_50']:.3f},{telem['beta_100']:.3f}] "
                        f"r_mean={telem['resid_mean']:+.4f} r_rms={telem['resid_rms']:.4f} sat={telem['sat_rate']:.3f} sum_err={telem['sum_consistency_max_err']:.1e}",
                        flush=True,
                    )

            for arm in pending_arms:
                npz_path = preds_dir / f"lodo_{arm}_seed{sd}{tag}.npz"
                save_dict = {f"delta_{S}": arm_oof_delta[arm][S] for S in PREFIX_GRID}
                if arm in arm_oof_q:
                    save_dict.update(_compute_vrcss_eval_metrics(arm_oof_q[arm][covered_idx], tr_sp, np.asarray(covered_idx)))
                save_verified_prediction_npz(
                    npz_path, save_dict,
                    config_hash=_arm_cfg_hash(arm, "lodo", sd),
                    covered_folds=fold_ids,
                    expected_n_folds=expected_n_folds,
                    ordered_id_sha256=tr_id_sha,
                    data_version_hash=data_ver_h,
                    preprocess_version_hash=prep_ver_h,
                )
                write_strict_json(
                    preds_dir / f"lodo_{arm}_seed{sd}{tag}_telemetry.json",
                    {"arm": arm, "seed": sd, "is_complete": is_full_lodo, "folds": arm_fold_telem[arm]},
                )

    # Run VAL_183
    if "val" in splits:
        n_va = len(va_sp["file_name"])
        va_idx_all = np.arange(n_va, dtype=np.int64)
        for sd in seeds:
            tag = "_smoke" if args.smoke else ""
            pending_arms = []
            for a in arms:
                npz_c = preds_dir / f"val_{a}_seed{sd}{tag}.npz"
                if args.overwrite or args.smoke:
                    pending_arms.append(a)
                else:
                    ok_c, _ = validate_cached_prediction_npz(
                        npz_c,
                        expected_config_hash=_arm_cfg_hash(a, "val", sd),
                        expected_n_folds=1,
                        expected_ordered_id_sha256=va_id_sha,
                        require_complete=True,
                    )
                    if not ok_c:
                        pending_arms.append(a)
            if not pending_arms:
                print(f"[VAL_183 seed={sd}] All requested arms verified in cache, skipping.", flush=True)
                continue
            print(f"[VAL_183 seed={sd}] Training on 578 train -> evaluating 183 val", flush=True)
            fold_data = prepare_fold_calibration_tensors(
                bundle, pre,
                tr_sp=tr_sp, ev_sp=va_sp,
                raw_tr_sp=pre["raw_tr"], raw_ev_sp=pre["raw_va"],
                V_seq_tr_raw=pre["V_seq_tr"], V_val_tr_raw=pre["V_val_tr"],
                V_seq_ev_raw=pre["V_seq_va"], V_val_ev_raw=pre["V_val_va"],
                tr_idx=None, ev_idx=None,
            )
            _, soh_oof, q_oof, soh_cal_ev, q_cal_ev, cal_t = compute_oof_calibration_predictions(
                fold_data, M_B3_dev, dev, seed=sd, steps=cal_steps,
            )
            a_ev_np = fold_data["a_ev"].cpu().numpy().astype(np.float64)

            if "CE0" in pending_arms:
                soh_np = soh_cal_ev.cpu().numpy().astype(np.float64)
                d_ce0 = {f"delta_{S}": soh_np[:, si, :] - a_ev_np[:, si : si + 1] for si, S in enumerate(PREFIX_GRID)}
                v_m = _compute_vrcss_eval_metrics(q_cal_ev.cpu().numpy(), va_sp, va_idx_all)
                save_verified_prediction_npz(
                    preds_dir / f"val_CE0_seed{sd}{tag}.npz", {**d_ce0, **v_m},
                    config_hash=_arm_cfg_hash("CE0", "val", sd),
                    covered_folds=[0], expected_n_folds=1,
                    ordered_id_sha256=va_id_sha,
                    data_version_hash=data_ver_h, preprocess_version_hash=prep_ver_h,
                )
                write_strict_json(
                    preds_dir / f"val_CE0_seed{sd}{tag}_telemetry.json",
                    {"arm": "CE0", "seed": sd, "train_time_s": cal_t, **v_m},
                )

            for arm in pending_arms:
                if arm == "CE0":
                    continue
                out = train_and_eval_evolution_arm(
                    arm, fold_data, soh_oof, q_oof, soh_cal_ev, q_cal_ev, M_B3_dev, dev,
                    seed=sd, epochs=evo_epochs, batch_size=args.batch_size, weight_decay=args.evo_wd,
                )
                save_dict = {f"delta_{S}": out["delta_ev"][S] for S in PREFIX_GRID}
                telem = dict(out["telemetry"])
                if out["q_pred_ev"] is not None:
                    v_m = _compute_vrcss_eval_metrics(out["q_pred_ev"], va_sp, va_idx_all)
                    telem.update(v_m)
                    save_dict.update(v_m)
                save_verified_prediction_npz(
                    preds_dir / f"val_{arm}_seed{sd}{tag}.npz", save_dict,
                    config_hash=_arm_cfg_hash(arm, "val", sd),
                    covered_folds=[0], expected_n_folds=1,
                    ordered_id_sha256=va_id_sha,
                    data_version_hash=data_ver_h, preprocess_version_hash=prep_ver_h,
                )
                write_strict_json(
                    preds_dir / f"val_{arm}_seed{sd}{tag}_telemetry.json",
                    {"arm": arm, "seed": sd, **telem},
                )
                print(
                    f"  VAL {arm:14s} time={telem['train_time_s']:.2f}s betas=[{telem['beta_10']:.3f},{telem['beta_25']:.3f},{telem['beta_50']:.3f},{telem['beta_100']:.3f}] "
                    f"r_mean={telem['resid_mean']:+.4f} r_rms={telem['resid_rms']:.4f} sat={telem['sat_rate']:.3f} sum_err={telem['sum_consistency_max_err']:.1e}",
                    flush=True,
                )

    with (preds_dir / ("ce_mamba_specs_smoke.csv" if args.smoke else "ce_mamba_specs.csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cost_rows[0].keys()))
        w.writeheader()
        w.writerows(cost_rows)


if __name__ == "__main__":
    main()
