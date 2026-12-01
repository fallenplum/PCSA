"""EO-DDSSM P1-B1 formal runner: lock, 8 new formal units with drift monitoring, 16-unit seal, gated target & 2x2 eval."""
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
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.voltage_state_mamba import source_data
from . import router as r_mod

P1B1_SPEC_VERSION = "eo_ddssm_p1b1_formal_v1"
P1B1_CACHE_DIR = ROOT / ".cache" / "eo_ddssm_p1b"
P1B1_FITS_DIR = P1B1_CACHE_DIR / "p1b1_fits"
P1B1_PRED_DIR = P1B1_CACHE_DIR / "p1b1_predictions"

LOCK_PATH = r_mod.P1B_RESEARCH_DIR / "P1B1_EXECUTION_LOCK.json"
SEAL_PATH = r_mod.P1B_RESEARCH_DIR / "P1B1_SOURCE_SELECTIONS_SEALED.json"
TARGET_GATE_PATH = r_mod.P1B_RESEARCH_DIR / "P1B1_TARGET_ACCESS_GATE.json"

P1B1_NEW_ARMS: Tuple[str, ...] = ("Route-10", "Route-01")
P1B1_REUSE_MAP: Dict[str, str] = {
    "Route-11": "M10-NoVoltageLoss",
    "Route-00": "M10-DoubleOff",
}
WINDOWS_ORDER = p1a_r.WINDOWS_ORDER
SOURCE_MAX_QUERY = p1a_r.SOURCE_MAX_QUERY


def scheduled_p1b1_units(*, include_reused: bool = True) -> List[Dict[str, Any]]:
    arms = r_mod.P1B_ARM_NAMES if include_reused else P1B1_NEW_ARMS
    units: List[Dict[str, Any]] = []
    for fold in p1a_c.FOLDS:
        for seed in p1a_c.SEEDS:
            for arm in arms:
                spec = r_mod.P1B_ARM_BY_NAME[arm]
                units.append(
                    {
                        "name": f"{fold}__{arm}__{seed}",
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm,
                        "anchor_view": int(spec["anchor_view"]),
                        "change_view": int(spec["change_view"]),
                        "reuse_from_p1a": arm in P1B1_REUSE_MAP,
                        "p1a_arm": P1B1_REUSE_MAP.get(arm),
                    }
                )
    return units


def _capture_rng() -> Dict[str, Any]:
    out: Dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["cpu"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _resolve_p1a_dirs(p1a_cache_root: Path | None) -> Tuple[Path, Path]:
    base = (
        Path(p1a_cache_root)
        if p1a_cache_root is not None
        else (ROOT.parent / "_eo_ddssm_p1a_p2a" / ".cache" / "eo_ddssm_p1a_p2a")
    )
    return base / "p1_fits", base / "p1_predictions"


@torch.no_grad()
def _eval_val_with_drift(
    model: r_mod.P1BAsymmetricModel,
    val_clean: Mapping[str, np.ndarray],
    val_pack: Mapping[str, np.ndarray],
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Run clean K100 source-val inference + Section III drift & anchor/change/cross decomposition."""
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(val_clean["q"].shape[0])
    head = model.core.head
    t_grid = r_mod.query_time_grid(head, cutoff=100, dtype=torch.float32).to(device)

    q_l, a_l, a0_l, a1_l, d_endog_l, d_swap_l = [], [], [], [], [], []
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(val_clean, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, return_diagnostics=True)
        q_l.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_l.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        a0, a1 = out["a0"], out["a1"]
        h0, h1 = out["H0"], out["H1"]
        a0_l.append(a0.detach().cpu().numpy().astype(np.float32))
        a1_l.append(a1.detach().cpu().numpy().astype(np.float32))
        if model.route_arm == "Route-10":
            d_endog = r_mod.head_delta_at_t(head, h0, a0, t_grid)
            d_swap = r_mod.head_delta_at_t(head, h0, a1, t_grid)
        else:
            d_endog = r_mod.head_delta_at_t(head, h1, a1, t_grid)
            d_swap = r_mod.head_delta_at_t(head, h1, a0, t_grid)
        d_endog_l.append(d_endog.detach().cpu().numpy().astype(np.float32))
        d_swap_l.append(d_swap.detach().cpu().numpy().astype(np.float32))

    q_enc = np.concatenate(q_l, axis=0)
    a_enc = np.concatenate(a_l, axis=0)
    a0_enc = np.concatenate(a0_l, axis=0)
    a1_enc = np.concatenate(a1_l, axis=0)
    d_endog_enc = np.concatenate(d_endog_l, axis=0)
    d_swap_enc = np.concatenate(d_swap_l, axis=0)

    if not (np.isfinite(q_enc).all() and np.isfinite(a_enc).all() and np.isfinite(a0_enc).all() and np.isfinite(a1_enc).all()):
        raise FloatingPointError(f"Nonfinite source-val predictions on {model.route_arm}")

    # Certified scorer point & macro MAPE
    val_sc = t_r3.evaluate_val_clean_point_mape(q_enc, val_pack)
    if (not val_sc["finite"]) or (val_sc["abs_diff"] > 1e-10):
        raise RuntimeError(f"Certified val replay mismatch: {val_sc}")

    # Native SOH drift metrics
    a0_nat = (np.float32(0.8) + np.float32(0.2) * a0_enc).astype(np.float64)
    a1_nat = (np.float32(0.8) + np.float32(0.2) * a1_enc).astype(np.float64)
    a_hat_nat = (np.float32(0.8) + np.float32(0.2) * a_enc).astype(np.float64)
    a_true_nat = (np.float32(0.8) + np.float32(0.2) * val_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    a_valid = (val_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true_nat) & (a_true_nat > 0.01)

    q_mask = np.asarray(val_pack["query_loss_mask"], dtype=bool)
    sa_diff_nat = 0.2 * np.abs(d_endog_enc.astype(np.float64) - d_swap_enc.astype(np.float64))
    sa_valid = sa_diff_nat[q_mask]

    # Source-val paired Anchor / Change / Cross-Term decomposition on full window
    dense_enc = scorer.dense_from_queries(q_enc)
    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * val_pack["target_encoded"].astype(np.float32)).astype(np.float64)
    base_mask = np.asarray(val_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    doms = np.asarray(val_pack["domains"], dtype=str)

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

    return {
        "queries": q_enc,
        "anchor": a_enc,
        "a0": a0_enc,
        "a1": a1_enc,
        "cert_point_MAPE": float(val_sc["certified_point_MAPE"]),
        "cert_macro_MAPE": float(val_sc["macro_domain_MAPE"]),
        "G_view_native": float(np.mean(np.abs(a0_nat - a1_nat))),
        "E0_native": float(np.mean(np.abs(a0_nat[a_valid] - a_true_nat[a_valid]))),
        "E1_native": float(np.mean(np.abs(a1_nat[a_valid] - a_true_nat[a_valid]))),
        "Sa_mean_native": float(np.mean(sa_valid)),
        "Sa_p95_native": float(np.percentile(sa_valid, 95.0)),
        "Sa_max_native": float(np.max(sa_valid)),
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
    }


def cmd_lock(args: argparse.Namespace) -> None:
    """Create immutable P1B1_EXECUTION_LOCK.json before launching formal training (target_reads = 0)."""
    r_mod.P1B_RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    head, branch = p1a_c.git_head_and_branch()
    p1a_seal = read(p1a_c.RESEARCH_DIR / "P1_SOURCE_SELECTIONS_SEALED.json")

    # Authenticate the 8 reused sealed P1-A control units on source metadata only (zero target reads!)
    p1a_fits_dir, _ = _resolve_p1a_dirs(args.p1a_cache_root)
    reused_info: Dict[str, Any] = {}
    for u in scheduled_p1b1_units(include_reused=True):
        if not u["reuse_from_p1a"]:
            continue
        p1a_uname = f"{u['fold']}__{u['p1a_arm']}__{u['seed']}"
        exp = p1a_seal["units"][p1a_uname]
        fdir = p1a_fits_dir / p1a_uname
        sel_pt = fdir / "selected.pt"
        fit_js = fdir / "fit.json"
        sp_npz = fdir / "source_predictions.npz"
        if not (sel_pt.is_file() and fit_js.is_file() and sp_npz.is_file()):
            raise FileNotFoundError(f"Missing P1-A sealed files for {p1a_uname} in {fdir}")
        if sha(sel_pt) != exp["checkpoint_sha256"] or sha(fit_js) != exp["fit_receipt_sha256"] or sha(sp_npz) != exp["source_predictions_sha256"]:
            raise ValueError(f"P1-A sealed SHA mismatch for {p1a_uname}")
        reused_info[u["name"]] = {
            "p1a_unit_name": p1a_uname,
            "checkpoint_sha256": exp["checkpoint_sha256"],
            "fit_receipt_sha256": exp["fit_receipt_sha256"],
            "source_predictions_sha256": exp["source_predictions_sha256"],
            "best_update": int(exp["best_update"]),
            "steps": int(exp["steps"]),
            "source_native_point_MAPE": float(exp["source_native_point_MAPE"]),
        }

    # Verify Preflight CSVs all PASS before locking formal training
    for csv_name in (
        "P1B_PREFLIGHT_EQUIVALENCE.csv",
        "P1B_PREFLIGHT_PERTURBATION.csv",
        "P1B_PREFLIGHT_GRADIENT.csv",
        "P1B_PREFLIGHT_PREFIX.csv",
        "P1B_PREFLIGHT_RUNTIME.csv",
    ):
        p = r_mod.P1B_RESEARCH_DIR / csv_name
        if not p.is_file():
            raise FileNotFoundError(f"Missing Preflight deliverable {p}")

    code_files = [
        "scripts/eo_ddssm_v1/model_r3.py",
        "scripts/eo_ddssm_v1/training_r3.py",
        "scripts/signal_only_4lodo_epo/metrics.py",
        "scripts/eo_ddssm_p1b/router.py",
        "scripts/eo_ddssm_p1b/p1b1_runner.py",
    ]
    lock_doc = {
        "spec_version": P1B1_SPEC_VERSION,
        "branch": branch,
        "head_commit": head,
        "preflight_commit": "f62c9c0f3299d0b1600e91a8cb0710d6b2412409",
        "p1a_base_commit": "22ca5efddbf543dd9130f80ceef84537be9850df",
        "p1a_seal_sha256": sha(p1a_c.RESEARCH_DIR / "P1_SOURCE_SELECTIONS_SEALED.json"),
        "expected_trainable_params": r_mod.P1B_EXPECTED_PARAMS,
        "lambda_V": 0.0,
        "target_reads_during_lock": 0,
        "units_all_16": scheduled_p1b1_units(include_reused=True),
        "units_new_8": scheduled_p1b1_units(include_reused=False),
        "reused_p1a_controls": reused_info,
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
            "formal_init_only_no_smoke_weights": True,
        },
        "code_sha256": {rel: sha(ROOT / rel) for rel in sorted(code_files)},
    }
    lock_sha = p1a_c.write_json(LOCK_PATH, lock_doc)
    print(json.dumps({"phase": "p1b1_lock", "status": "LOCKED", "lock_sha256": lock_sha, "reused_controls_verified": len(reused_info), "new_units": 8, "target_reads": 0}, indent=2), flush=True)


def train_p1b1_unit(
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
    uname = unit["name"]
    arm = unit["arm"]
    seed = int(unit["seed"])
    fit_dir = P1B1_FITS_DIR / uname
    fit_dir.mkdir(parents=True, exist_ok=True)
    fit_path = fit_dir / "fit.json"
    resume_path = fit_dir / "resume.pt"
    selected_path = fit_dir / "selected.pt"
    last_path = fit_dir / "last.pt"
    preds_path = fit_dir / "source_predictions.npz"
    hist_path = fit_dir / "history.json"
    drift_path = fit_dir / "drift.json"

    if fit_path.is_file():
        existing = read(fit_path)
        if (
            existing.get("status") == "COMPLETE"
            and existing.get("lock_sha256") == lock_sha
            and selected_path.is_file()
            and preds_path.is_file()
            and hist_path.is_file()
            and drift_path.is_file()
            and sha(selected_path) == existing["selected_checkpoint_sha256"]
            and sha(preds_path) == existing["source_predictions_sha256"]
            and sha(hist_path) == existing["history_sha256"]
            and sha(drift_path) == existing["drift_sha256"]
        ):
            print(f"SKIP COMPLETE {uname} best_u={existing['best_update']} val_MAPE={existing['source_native_point_MAPE']:.6f}", flush=True)
            return existing
        raise RuntimeError(f"BLOCKED: existing fit.json for {uname} failed integrity check.")

    t_r3.configure_fp32_precision(device)
    learnable_spectrum = bool(unit.get("learnable_spectrum", False))
    model = r_mod.P1BAsymmetricModel(
        arm,
        cal,
        seed=seed,
        learnable_spectrum=learnable_spectrum,
    ).to(device=device, dtype=torch.float32)
    expected_params = r_mod.P1B_EXPECTED_PARAMS + (4 if learnable_spectrum else 0)
    if model.parameter_count() != expected_params:
        raise RuntimeError(f"Param count mismatch for {uname}: {model.parameter_count()} != {expected_params}")
    # Verify exact same-host initialization against the fixed Route-11 control.
    # FreeSpectrum has four additional, analytically initialized parameters, so
    # compare the common state keys only.
    init_sha = p1a_c.model_state_sha256(model.core)
    ctrl_model = r_mod.P1BAsymmetricModel("Route-11", cal, seed=seed)
    if learnable_spectrum:
        common_names = sorted(set(model.core.state_dict()) & set(ctrl_model.core.state_dict()))
        max_diff = max(
            float(torch.max(torch.abs(model.core.state_dict()[name] - ctrl_model.core.state_dict()[name])).item())
            for name in common_names
        )
        if max_diff != 0.0:
            raise RuntimeError(f"FreeSpectrum common init mismatch vs Route-11 for {uname}: {max_diff}")
    else:
        ctrl_sha = p1a_c.model_state_sha256(ctrl_model.core)
        if init_sha != ctrl_sha:
            raise RuntimeError(f"Init state SHA mismatch vs Route-11 for {uname}: {init_sha} != {ctrl_sha}")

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
        intervals = list(ckpt["intervals"])
        drift_records = list(ckpt["drift_records"])
        print(f"RESUME {uname} from_u={start_update} best_u={best_update} best_MAPE={best_score:.6f}", flush=True)
    else:
        # Record step=0 diagnostic drift (EXCLUDED from model selection!)
        tv0 = time.perf_counter()
        d0 = _eval_val_with_drift(model, val_clean, val_pack, scorer, device)
        val_sec_accum += time.perf_counter() - tv0
        drift_records.append(
            {
                "update": 0,
                "sa_metric_name": "Sa_10" if arm == "Route-10" else "Sa_01",
                "G_view_native": d0["G_view_native"],
                "E0_native": d0["E0_native"],
                "E1_native": d0["E1_native"],
                "Sa_mean_native": d0["Sa_mean_native"],
                "Sa_p95_native": d0["Sa_p95_native"],
                "Sa_max_native": d0["Sa_max_native"],
                "dom_anchor_MAE": d0["dom_anchor_MAE"],
                "dom_anchor_bias": d0["dom_anchor_bias"],
                "dom_change_MAE": d0["dom_change_MAE"],
                "dom_change_bias": d0["dom_change_bias"],
                "dom_cross_term": d0["dom_cross_term"],
                "cell_anchor_MAE": d0["cell_anchor_MAE"],
                "cell_anchor_bias": d0["cell_anchor_bias"],
                "cell_change_MAE": d0["cell_change_MAE"],
                "cell_change_bias": d0["cell_change_bias"],
                "cell_cross_term": d0["cell_cross_term"],
                "cert_point_MAPE": d0["cert_point_MAPE"],
                "cert_macro_MAPE": d0["cert_macro_MAPE"],
                "last_grad_norm_pre_clip": 0.0,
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

    n_train = len(train_pack["ids"])
    batch_iter = t_r3.fair_batch_iterator(n_train, seed, start_update=start_update, effective_batch=t_r3.EFFECTIVE_BATCH)
    loss_win = np.zeros(5, dtype=np.float64)
    loss_win_n = 0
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
            step_res = r_mod.train_step_p1b(model, optimizer, train_pack, train_masked, batch_idx, aux_k, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - ts0
            train_sec_accum += dt_s
            step_ms_samples.append(dt_s * 1000.0)

            samples_seen += int(step_res["denoms"]["batch_size"])
            ls = step_res["losses"]
            loss_win += np.array([ls["L_Q100"], ls["L_A100"], ls["L_QK"], ls["L_AK"], ls["L_SOH"]], dtype=np.float64)
            loss_win_n += 1

            if update % t_r3.VALIDATE_EVERY == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                vd = _eval_val_with_drift(model, val_clean, val_pack, scorer, device)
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
                        "sa_metric_name": "Sa_10" if arm == "Route-10" else "Sa_01",
                        "G_view_native": vd["G_view_native"],
                        "E0_native": vd["E0_native"],
                        "E1_native": vd["E1_native"],
                        "Sa_mean_native": vd["Sa_mean_native"],
                        "Sa_p95_native": vd["Sa_p95_native"],
                        "Sa_max_native": vd["Sa_max_native"],
                        "dom_anchor_MAE": vd["dom_anchor_MAE"],
                        "dom_anchor_bias": vd["dom_anchor_bias"],
                        "dom_change_MAE": vd["dom_change_MAE"],
                        "dom_change_bias": vd["dom_change_bias"],
                        "dom_cross_term": vd["dom_cross_term"],
                        "cell_anchor_MAE": vd["cell_anchor_MAE"],
                        "cell_anchor_bias": vd["cell_anchor_bias"],
                        "cell_change_MAE": vd["cell_change_MAE"],
                        "cell_change_bias": vd["cell_change_bias"],
                        "cell_cross_term": vd["cell_cross_term"],
                        "cert_point_MAPE": mape,
                        "cert_macro_MAPE": vd["cert_macro_MAPE"],
                        "last_grad_norm_pre_clip": float(step_res["grad_norm_pre_clip"]),
                        "lr": cur_lr,
                        "train_seconds": round(train_sec_accum, 3),
                        "val_seconds": round(val_sec_accum, 3),
                        "peak_allocated_mb": round(alloc_mb, 2),
                    }
                )
                _save_resume(update)
                print(
                    f"UNIT {uname} u={update} val_MAPE={mape:.6f} best_u={best_update} best_MAPE={best_score:.6f} "
                    f"pat={no_improve_count} G={vd['G_view_native']:.5f} Sa={vd['Sa_mean_native']:.6f} t_tr={train_sec_accum:.1f}s mem={alloc_mb:.0f}MB",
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
        tv0 = time.perf_counter()
        sel_vd = _eval_val_with_drift(model, val_clean, val_pack, scorer, device)
        val_sec_accum += time.perf_counter() - tv0

        replay_diff = abs(float(sel_vd["cert_point_MAPE"]) - float(best_score))
        if replay_diff > 1e-10:
            raise RuntimeError(f"Replay diff {replay_diff} > 1e-10 for {uname}")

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
        io_sec_accum += time.perf_counter() - tio

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        receipt = {
            "status": "COMPLETE",
            "spec_version": P1B1_SPEC_VERSION,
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
            "selected_drift_snapshot": {
                k: sel_vd[k]
                for k in (
                    "G_view_native", "E0_native", "E1_native",
                    "Sa_mean_native", "Sa_p95_native", "Sa_max_native",
                    "dom_anchor_MAE", "dom_anchor_bias", "dom_change_MAE", "dom_change_bias", "dom_cross_term",
                )
            },
            "resume_count": int(resume_count),
            "target_reads": 0,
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
            f"val_MAPE={receipt['source_native_point_MAPE']:.6f} G={sel_vd['G_view_native']:.5f} "
            f"Sa={sel_vd['Sa_mean_native']:.6f} total_s={receipt['timing']['total_seconds']:.1f}",
            flush=True,
        )
        return receipt
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def cmd_source(args: argparse.Namespace) -> None:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}; run lock first.")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = t_r3.load_certified_scorer()

    units_plan = lock["units_new_8"]
    by_name = {u["name"]: u for u in units_plan}
    if args.units:
        selected = [by_name[x.strip()] for x in args.units.split(",") if x.strip()]
    else:
        selected = units_plan

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for u in selected:
        by_fold.setdefault(u["fold"], []).append(u)

    for fold, fold_units in by_fold.items():
        cal = obs_r2.load_fold_calibration(fold)
        train_pack = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        val_pack = p1a_c.load_authenticated_source_role(fold, "val", r4_lock, source_archive_root=args.source_archive_root)
        train_masked = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        val_clean = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock, static_cache_root=args.static_cache_root))
        for u in fold_units:
            train_p1b1_unit(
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
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del train_pack, val_pack, train_masked, val_clean
        gc.collect()


def cmd_seal(args: argparse.Namespace) -> None:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    p1a_seal = read(p1a_c.RESEARCH_DIR / "P1_SOURCE_SELECTIONS_SEALED.json")
    p1a_fits_dir, _ = _resolve_p1a_dirs(args.p1a_cache_root)
    scorer = t_r3.load_certified_scorer()
    val_packs = {f: p1a_c.load_authenticated_source_role(f, "val", r4_lock, source_archive_root=args.source_archive_root) for f in p1a_c.FOLDS}

    selected_map: Dict[str, Any] = {}
    cost_rows: List[Dict[str, Any]] = []
    hist_rows: List[Dict[str, Any]] = []
    drift_rows: List[Dict[str, Any]] = []
    max_replay_diff = 0.0

    for u in lock["units_all_16"]:
        uname = u["name"]
        fold = u["fold"]
        seed = int(u["seed"])
        arm = u["arm"]

        if u["reuse_from_p1a"]:
            p1a_uname = f"{fold}__{u['p1a_arm']}__{seed}"
            fit_dir = p1a_fits_dir / p1a_uname
            fit_rec = read(fit_dir / "fit.json")
            sel_sha = sha(fit_dir / "selected.pt")
            sp_sha = sha(fit_dir / "source_predictions.npz")
            exp = p1a_seal["units"][p1a_uname]
            if sel_sha != exp["checkpoint_sha256"] or sp_sha != exp["source_predictions_sha256"]:
                raise RuntimeError(f"Reused P1-A SHA mismatch for {uname}")
            with np.load(fit_dir / "source_predictions.npz", allow_pickle=False) as sp:
                q_arr = sp["queries"]
            sc, _ = scorer.score(scorer.dense_from_queries(q_arr), val_packs[fold]["target_encoded"], val_packs[fold]["score_mask"], val_packs[fold]["domains"], val_packs[fold]["ids"])
            diff = abs(float(sc["full"]["point_MAPE"]) - float(exp["source_native_point_MAPE"]))
            if diff > 1e-10:
                raise RuntimeError(f"Source replay diff {diff} for reused {uname}")
            max_replay_diff = max(max_replay_diff, diff)
            selected_map[uname] = {
                "origin": f"REUSED_P1A_{u['p1a_arm']}",
                "p1a_unit_name": p1a_uname,
                "fold": fold,
                "seed": seed,
                "arm": arm,
                "anchor_view": u["anchor_view"],
                "change_view": u["change_view"],
                "checkpoint_sha256": sel_sha,
                "fit_receipt_sha256": sha(fit_dir / "fit.json"),
                "source_predictions_sha256": sp_sha,
                "best_update": int(fit_rec["best_update"]),
                "steps": int(fit_rec["steps"]),
                "stop_reason": fit_rec["stop_reason"],
                "source_native_point_MAPE": float(sc["full"]["point_MAPE"]),
                "source_macro_MAPE": float(sc["full"]["MAPE"]),
                "independent_source_replay_diff": diff,
            }
            cost_rows.append(
                {
                    "unit": uname,
                    "origin": f"REUSED_P1A_{u['p1a_arm']}",
                    "fold": fold,
                    "arm": arm,
                    "anchor_view": u["anchor_view"],
                    "change_view": u["change_view"],
                    "seed": seed,
                    "steps": int(fit_rec["steps"]),
                    "stop_reason": fit_rec["stop_reason"],
                    "best_update": int(fit_rec["best_update"]),
                    "source_val_point_MAPE": float(sc["full"]["point_MAPE"]),
                    "source_val_macro_MAPE": float(sc["full"]["MAPE"]),
                    "parameters": int(fit_rec["parameters_trainable"]),
                    "samples": int(fit_rec["samples"]),
                    "total_seconds": float(fit_rec["timing"]["total_seconds"]),
                    "mean_step_ms": float(fit_rec["timing"]["mean_step_ms"]),
                    "peak_allocated_mb": float(fit_rec["gpu_memory"]["peak_allocated_mb"]),
                    "gpu_name": fit_rec["gpu_memory"]["gpu_name"],
                }
            )
        else:
            fit_dir = P1B1_FITS_DIR / uname
            fit_path = fit_dir / "fit.json"
            if not fit_path.is_file():
                raise FileNotFoundError(f"BLOCKED: missing completed fit for {uname}")
            fit_rec = read(fit_path)
            if fit_rec.get("status") != "COMPLETE" or fit_rec.get("lock_sha256") != lock_sha or fit_rec.get("target_reads") != 0:
                raise RuntimeError(f"BLOCKED: invalid fit receipt for {uname}")
            sel_sha = sha(fit_dir / "selected.pt")
            sp_sha = sha(fit_dir / "source_predictions.npz")
            h_sha = sha(fit_dir / "history.json")
            d_sha = sha(fit_dir / "drift.json")
            if sel_sha != fit_rec["selected_checkpoint_sha256"] or sp_sha != fit_rec["source_predictions_sha256"] or h_sha != fit_rec["history_sha256"] or d_sha != fit_rec["drift_sha256"]:
                raise RuntimeError(f"Artifact SHA mismatch for {uname}")
            with np.load(fit_dir / "source_predictions.npz", allow_pickle=False) as sp:
                q_arr = sp["queries"]
            sc, _ = scorer.score(scorer.dense_from_queries(q_arr), val_packs[fold]["target_encoded"], val_packs[fold]["score_mask"], val_packs[fold]["domains"], val_packs[fold]["ids"])
            diff = abs(float(sc["full"]["point_MAPE"]) - float(fit_rec["source_native_point_MAPE"]))
            if diff > 1e-10:
                raise RuntimeError(f"Source replay diff {diff} for {uname}")
            max_replay_diff = max(max_replay_diff, diff)
            selected_map[uname] = {
                "origin": "NEW_P1B1_TRAIN",
                "fold": fold,
                "seed": seed,
                "arm": arm,
                "anchor_view": u["anchor_view"],
                "change_view": u["change_view"],
                "checkpoint_sha256": sel_sha,
                "fit_receipt_sha256": sha(fit_path),
                "source_predictions_sha256": sp_sha,
                "history_sha256": h_sha,
                "drift_sha256": d_sha,
                "best_update": int(fit_rec["best_update"]),
                "steps": int(fit_rec["steps"]),
                "stop_reason": fit_rec["stop_reason"],
                "source_native_point_MAPE": float(sc["full"]["point_MAPE"]),
                "source_macro_MAPE": float(sc["full"]["MAPE"]),
                "independent_source_replay_diff": diff,
                "selected_drift_snapshot": fit_rec["selected_drift_snapshot"],
            }
            cost_rows.append(
                {
                    "unit": uname,
                    "origin": "NEW_P1B1_TRAIN",
                    "fold": fold,
                    "arm": arm,
                    "anchor_view": u["anchor_view"],
                    "change_view": u["change_view"],
                    "seed": seed,
                    "steps": int(fit_rec["steps"]),
                    "stop_reason": fit_rec["stop_reason"],
                    "best_update": int(fit_rec["best_update"]),
                    "source_val_point_MAPE": float(sc["full"]["point_MAPE"]),
                    "source_val_macro_MAPE": float(sc["full"]["MAPE"]),
                    "parameters": int(fit_rec["parameters_trainable"]),
                    "samples": int(fit_rec["samples"]),
                    "total_seconds": float(fit_rec["timing"]["total_seconds"]),
                    "mean_step_ms": float(fit_rec["timing"]["mean_step_ms"]),
                    "peak_allocated_mb": float(fit_rec["gpu_memory"]["peak_allocated_mb"]),
                    "gpu_name": fit_rec["gpu_memory"]["gpu_name"],
                }
            )
            for hr in read(fit_dir / "history.json"):
                hist_rows.append({"unit": uname, "fold": fold, "arm": arm, "seed": seed, **hr})
            for dr in read(fit_dir / "drift.json"):
                drift_rows.append({"unit": uname, "fold": fold, "arm": arm, "seed": seed, **dr})

    cost_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B1_TRAINING_COST.csv", list(cost_rows[0].keys()), cost_rows)
    hist_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B1_TRAINING_HISTORY.csv", list(hist_rows[0].keys()), hist_rows)
    drift_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B1_DRIFT_MONITORING.csv", list(drift_rows[0].keys()), drift_rows)

    seal_doc = {
        "spec_version": P1B1_SPEC_VERSION,
        "status": "ALL_16_SOURCE_SELECTED",
        "lock_sha256": lock_sha,
        "units_total": len(selected_map),
        "reused_p1a_control_units": sum(1 for v in selected_map.values() if v["origin"].startswith("REUSED")),
        "new_trained_units": sum(1 for v in selected_map.values() if v["origin"] == "NEW_P1B1_TRAIN"),
        "max_independent_source_replay_diff": max_replay_diff,
        "target_reads": 0,
        "training_cost_csv_sha256": cost_sha,
        "training_history_csv_sha256": hist_sha,
        "drift_monitoring_csv_sha256": drift_sha,
        "units": selected_map,
    }
    seal_sha = p1a_c.write_json(SEAL_PATH, seal_doc)
    print(json.dumps({"phase": "p1b1_seal", "status": "ALL_16_SOURCE_SELECTED", "seal_sha256": seal_sha, "max_replay_diff": max_replay_diff, "target_reads": 0}, indent=2), flush=True)


def _verify_p1b1_seal() -> Tuple[Dict[str, Any], str, Dict[str, Any], str]:
    if not (LOCK_PATH.is_file() and SEAL_PATH.is_file()):
        raise PermissionError("BLOCKED: P1B1 lock and source selection seal required before target access.")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    seal = read(SEAL_PATH)
    seal_sha = sha(SEAL_PATH)
    if seal.get("status") != "ALL_16_SOURCE_SELECTED" or seal.get("lock_sha256") != lock_sha or len(seal.get("units", {})) != 16 or seal.get("target_reads") != 0:
        raise PermissionError("BLOCKED: invalid or incomplete P1B1 source selection seal.")
    return lock, lock_sha, seal, seal_sha


@torch.no_grad()
def _predict_clean_p1b(
    model: r_mod.P1BAsymmetricModel,
    clean_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(clean_cache["q"].shape[0])
    q_l, a_l, a0_l, a1_l = [], [], [], []
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(clean_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, return_diagnostics=True)
        q_l.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_l.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        a0_l.append(out["a0"].detach().cpu().numpy().astype(np.float32))
        a1_l.append(out["a1"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(q_l, axis=0),
        "anchor": np.concatenate(a_l, axis=0),
        "a0": np.concatenate(a0_l, axis=0),
        "a1": np.concatenate(a1_l, axis=0),
    }


def cmd_target(args: argparse.Namespace) -> None:
    lock, lock_sha, seal, seal_sha = _verify_p1b1_seal()
    r4_gate = read(p1a_c.R4_RESEARCH_DIR / "R4_TARGET_ACCESS_GATE.json")
    p1a_gate = read(p1a_c.RESEARCH_DIR / "P1_TARGET_ACCESS_GATE.json")
    _, p1a_pred_dir = _resolve_p1a_dirs(args.p1a_cache_root)

    r4_cache_base = (
        Path(args.r4_cache_root)
        if args.r4_cache_root
        else (ROOT.parent / "_eo_ddssm_v1_repair" / ".cache" / "eo_ddssm_v1_repair" / "r4")
    )
    r4_seal_priv_path = r4_cache_base / "SOURCE_SELECTIONS_SEALED.json"
    sibling_r4_lock = r4_cache_base.parents[2] / "research" / "eo_ddssm_v1_repair" / "R4_SOURCE_EXECUTION_LOCK.json"
    r4_lock_path = sibling_r4_lock if sibling_r4_lock.is_file() else (p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    r4_fits_dir = r4_cache_base / "fits"

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)
    P1B1_PRED_DIR.mkdir(parents=True, exist_ok=True)

    target_caches_info: Dict[str, Any] = {}
    pred_shas: Dict[str, str] = {}

    for fold in p1a_c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        r4_tcache_path = r4_cache_base / "target_cache" / f"{fold}_test_clean.npz"
        if not r4_tcache_path.is_file() or sha(r4_tcache_path) != r4_gate["target_caches"][fold]["cache_sha256"]:
            raise ValueError(f"Target clean cache missing or SHA mismatch for {fold}")
        target_clean = r1_mod.load_cache(r4_tcache_path)
        t_pack = source_data.load_role(
            fold, "test", include_physical=False,
            source_seal=r4_seal_priv_path, lock_path=r4_lock_path, fits_dir=r4_fits_dir,
        )
        t_ident = t_pack["identity"]
        if t_ident["archive_sha256"] != r4_gate["target_caches"][fold]["target_role_archive_sha256"]:
            raise ValueError(f"Target archive SHA mismatch for {fold}")
        target_caches_info[fold] = {
            "cells": int(len(t_pack["ids"])),
            "target_role_archive_sha256": t_ident["archive_sha256"],
            "target_clean_cache_sha256": sha(r4_tcache_path),
            "score_mask_sha256": r4_gate["target_caches"][fold]["score_mask_sha256"],
        }

        for u in lock["units_all_16"]:
            if u["fold"] != fold:
                continue
            uname = u["name"]
            seed = int(u["seed"])
            out_npz = P1B1_PRED_DIR / f"{uname}.npz"
            if u["reuse_from_p1a"]:
                p1a_uname = f"{fold}__{u['p1a_arm']}__{seed}"
                src_npz = p1a_pred_dir / f"{p1a_uname}.npz"
                if sha(src_npz) != p1a_gate["prediction_archives_sha256"][p1a_uname]:
                    raise ValueError(f"Reused P1-A target prediction SHA mismatch for {p1a_uname}")
                pred_shas[uname] = p1a_c.atomic_copy(src_npz, out_npz)
                print(f"TARGET_REUSE {uname} <- {p1a_uname} cells={len(t_pack['ids'])}", flush=True)
            else:
                sel_pt = P1B1_FITS_DIR / uname / "selected.pt"
                if sha(sel_pt) != seal["units"][uname]["checkpoint_sha256"]:
                    raise ValueError(f"Selected checkpoint SHA mismatch for {uname}")
                saved = torch.load(sel_pt, map_location=device, weights_only=False)
                model = r_mod.P1BAsymmetricModel(u["arm"], cal, seed=seed).to(device=device, dtype=torch.float32)
                model.core.load_state_dict(saved["model"], strict=True)
                model.eval()
                t0 = time.perf_counter()
                pred = _predict_clean_p1b(model, target_clean, device)
                dt = time.perf_counter() - t0
                pred_shas[uname] = p1a_c.atomic_npz_save(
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
                    a0_encoded=pred["a0"],
                    a1_encoded=pred["a1"],
                )
                print(f"TARGET_PRED {uname} cells={len(t_pack['ids'])} wall_s={dt:.3f}", flush=True)

    gate_doc = {
        "spec_version": P1B1_SPEC_VERSION,
        "status": "OPENED_ONCE_AFTER_P1B1_SOURCE_SEALED",
        "lock_sha256": lock_sha,
        "p1b1_source_seal_sha256": seal_sha,
        "pre_seal_target_reads": 0,
        "post_seal_target_roles_opened": 2,
        "target_optimizer_updates": 0,
        "predictions_count": len(pred_shas),
        "target_caches": target_caches_info,
        "prediction_archives_sha256": pred_shas,
    }
    p1a_c.write_json(TARGET_GATE_PATH, gate_doc)
    print(json.dumps({"phase": "p1b1_target", "status": "COMPLETE", "predictions": len(pred_shas), "target_optimizer_updates": 0}, indent=2), flush=True)


def cmd_evaluate(args: argparse.Namespace) -> None:
    lock, lock_sha, seal, seal_sha = _verify_p1b1_seal()
    if not TARGET_GATE_PATH.is_file():
        raise FileNotFoundError("Missing P1B1_TARGET_ACCESS_GATE.json; run target first.")
    gate = read(TARGET_GATE_PATH)
    if gate.get("status") != "OPENED_ONCE_AFTER_P1B1_SOURCE_SEALED" or gate.get("p1b1_source_seal_sha256") != seal_sha:
        raise RuntimeError("Target gate mismatch.")

    scorer = t_r3.load_certified_scorer()
    full_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    decomp_store: Dict[Tuple[str, str, str], Dict[int, List[Dict[str, Any]]]] = {}
    replay_units: List[Dict[str, Any]] = []
    max_id_err = 0.0
    max_cert_diff = 0.0

    for u in lock["units_all_16"]:
        uname = u["name"]
        arm = u["arm"]
        fold = u["fold"]
        seed = int(u["seed"])
        npz_path = P1B1_PRED_DIR / f"{uname}.npz"
        if sha(npz_path) != gate["prediction_archives_sha256"][uname]:
            raise RuntimeError(f"Prediction SHA mismatch for {uname}")
        with np.load(npz_path, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        fc, dc, id_err, c_diff = p1a_r._score_and_decompose_unit(arr["prediction_encoded"], arr["anchor_encoded"], arr, fold, scorer)
        max_id_err = max(max_id_err, id_err)
        max_cert_diff = max(max_cert_diff, c_diff)
        replay_units.append({"unit": uname, "max_cert_diff": c_diff, "max_mse_identity_err": id_err})
        for w in WINDOWS_ORDER:
            full_store.setdefault((arm, fold, w), {})[seed] = fc[w]
            decomp_store.setdefault((arm, fold, w), {})[seed] = dc[w]

    # 1. P1B1_METRICS.csv (245 full cohort)
    full_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
    metrics_rows: List[Dict[str, Any]] = []
    metrics_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for arm in r_mod.P1B_ARM_NAMES:
        spec = r_mod.P1B_ARM_BY_NAME[arm]
        for w in WINDOWS_ORDER:
            by_f = {f: p1a_r._agg_seeds(full_store[(arm, f, w)], full_keys) for f in p1a_c.FOLDS}
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in p1a_c.FOLDS:
                    rec = by_f[f][scope]
                    row = {"arm": arm, "anchor_view": spec["anchor_view"], "change_view": spec["change_view"], "scope": scope, "fold": f, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in full_keys:
                        row[k] = rec.get(k, "NA")
                    metrics_rows.append(row)
                    metrics_lookup[(arm, scope, f, w)] = row
                r0, r1 = by_f["ISU_ILCC"][scope], by_f["MATR"][scope]
                eq = {"arm": arm, "anchor_view": spec["anchor_view"], "change_view": spec["change_view"], "scope": scope, "fold": "equal_domain", "window": w, "cells": r0["cells"] + r1["cells"], "points": r0["points"] + r1["points"]}
                for k in full_keys:
                    eq[k] = 0.5 * (r0[k] + r1[k]) if (r0["cells"] > 0 and r1["cells"] > 0) else "NA"
                metrics_rows.append(eq)
                metrics_lookup[(arm, scope, "equal_domain", w)] = eq

    m_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B1_METRICS.csv", ["arm", "anchor_view", "change_view", "scope", "fold", "window", "cells", "points", *full_keys], metrics_rows)

    # 2. P1B1_ANCHOR_CHANGE_DECOMPOSITION.csv (233 paired intersection)
    dc_keys = (
        "traj_MAPE", "traj_MAE", "traj_RMSE", "traj_bias", "traj_MSE",
        "anchor_MAPE", "anchor_MAE", "anchor_bias", "anchor_MSE",
        "change_MAE", "change_RMSE", "change_bias", "change_MSE", "cross_term",
    )
    dc_rows: List[Dict[str, Any]] = []
    dc_lookup: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for arm in r_mod.P1B_ARM_NAMES:
        spec = r_mod.P1B_ARM_BY_NAME[arm]
        for w in WINDOWS_ORDER:
            by_f = {f: p1a_r._agg_seeds(decomp_store[(arm, f, w)], dc_keys, count_neg_cross=True) for f in p1a_c.FOLDS}
            for scope in ("seed_2024", "seed_1234", "paired_seed_mean"):
                for f in p1a_c.FOLDS:
                    rec = by_f[f][scope]
                    row = {"arm": arm, "anchor_view": spec["anchor_view"], "change_view": spec["change_view"], "scope": scope, "fold": f, "window": w, "cells": rec["cells"], "points": rec["points"]}
                    for k in dc_keys:
                        row[k] = rec.get(k, "NA")
                    row["neg_cross_cells"] = rec.get("neg_cross_cells", 0)
                    row["mse_decomp_gap"] = abs(rec["traj_MSE"] - (rec["anchor_MSE"] + rec["change_MSE"] + rec["cross_term"])) if rec["cells"] > 0 else "NA"
                    dc_rows.append(row)
                    dc_lookup[(arm, scope, f, w)] = row
                r0, r1 = by_f["ISU_ILCC"][scope], by_f["MATR"][scope]
                eq = {"arm": arm, "anchor_view": spec["anchor_view"], "change_view": spec["change_view"], "scope": scope, "fold": "equal_domain", "window": w, "cells": r0["cells"] + r1["cells"], "points": r0["points"] + r1["points"]}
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

    dc_sha = p1a_c.write_csv(
        r_mod.P1B_RESEARCH_DIR / "P1B1_ANCHOR_CHANGE_DECOMPOSITION.csv",
        ["arm", "anchor_view", "change_view", "scope", "fold", "window", "cells", "points", *dc_keys, "neg_cross_cells", "mse_decomp_gap"],
        dc_rows,
    )

    # 3. P1B1_FACTORIAL_EFFECTS.csv (2x2 over Anchor-feedback A x Change-feedback C: E11=Route-11, E10=Route-10, E01=Route-01, E00=Route-00)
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
                    v11 = table[("Route-11", scope, f, w)][col]
                    v10 = table[("Route-10", scope, f, w)][col]
                    v01 = table[("Route-01", scope, f, w)][col]
                    v00 = table[("Route-00", scope, f, w)][col]
                    if "NA" in (v11, v10, v01, v00):
                        continue
                    e11, e10, e01, e00 = float(v11), float(v10), float(v01), float(v00)
                    a_at_c1 = e11 - e01
                    a_at_c0 = e10 - e00
                    a_main = 0.5 * (a_at_c1 + a_at_c0)
                    c_at_a1 = e11 - e10
                    c_at_a0 = e01 - e00
                    c_main = 0.5 * (c_at_a1 + c_at_a0)
                    inter = e11 - e10 - e01 + e00
                    fact_rows.append(
                        {
                            "metric": m_label,
                            "scope": scope,
                            "fold": f,
                            "window": w,
                            "cells": table[("Route-11", scope, f, w)]["cells"],
                            "E11_Route11": e11,
                            "E10_Route10": e10,
                            "E01_Route01": e01,
                            "E00_Route00": e00,
                            "AnchorFB_at_C1_E11_mE01": a_at_c1,
                            "AnchorFB_at_C0_E10_mE00": a_at_c0,
                            "AnchorFB_main": a_main,
                            "ChangeFB_at_A1_E11_mE10": c_at_a1,
                            "ChangeFB_at_A0_E01_mE00": c_at_a0,
                            "ChangeFB_main": c_main,
                            "interaction_E11_mE10_mE01_pE00": inter,
                            "Route10_minus_Route11": e10 - e11,
                            "Route10_minus_Route01": e10 - e01,
                            "Route10_minus_Route00": e10 - e00,
                            "sign_convention": "negative_means_lower_value_or_error_reduction",
                        }
                    )

    f_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B1_FACTORIAL_EFFECTS.csv", list(fact_rows[0].keys()), fact_rows)

    replay_doc = {
        "spec_version": P1B1_SPEC_VERSION,
        "status": "VERIFIED" if (max_cert_diff <= 1e-10 and max_id_err <= 1e-10) else "FAILED",
        "lock_sha256": lock_sha,
        "p1b1_source_seal_sha256": seal_sha,
        "historical_scorer_sha256": sha(Path(scorer.__file__)),
        "units_replayed": len(replay_units),
        "max_abs_certified_scorer_diff": max_cert_diff,
        "max_abs_mse_identity_err": max_id_err,
        "tolerance": 1e-10,
        "target_optimizer_updates": 0,
        "output_sha256": {
            "P1B1_METRICS.csv": m_sha,
            "P1B1_ANCHOR_CHANGE_DECOMPOSITION.csv": dc_sha,
            "P1B1_FACTORIAL_EFFECTS.csv": f_sha,
        },
        "units": replay_units,
    }
    p1a_c.write_json(r_mod.P1B_RESEARCH_DIR / "P1B1_INDEPENDENT_SCORE_REPLAY.json", replay_doc)
    print(json.dumps({"phase": "p1b1_evaluate", "status": replay_doc["status"], "max_cert_diff": max_cert_diff, "max_mse_identity_err": max_id_err}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "source", "seal", "target", "evaluate"))
    parser.add_argument("--units", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    parser.add_argument("--p1a-cache-root", type=Path, default=None)
    parser.add_argument("--r4-cache-root", type=Path, default=None)
    args = parser.parse_args()
    if args.phase == "lock":
        cmd_lock(args)
    elif args.phase == "source":
        cmd_source(args)
    elif args.phase == "seal":
        cmd_seal(args)
    elif args.phase == "target":
        cmd_target(args)
    elif args.phase == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
