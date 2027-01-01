"""Server/CPU pipeline for PCSA W4 (rescore), W5 (bug-fix refits), W6 (controls), and aggregation.

Strictly Train_578 ONLY. Zero VAL_183 / Test_171 / mixed *_notest.* access. Zero NN training.
Every cache file records content hashes, code version, fold, target, arm, inner_cv_mode, perm_seed.
All simultaneous() bootstrap calls sort groups ascending by fixed anon_group key for bit-exact offline verification.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import gzip
import hashlib
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_wave_increment.eval_pipeline import (
    ARMS_V5B,
    H200_SL,
    H500_SL,
    S50_IDX,
    SEEDS,
    W2_FAMILY,
    W3_FAMILY,
    _build_stage_masks,
    _deterministic_disjoint_pairs,
    _load_assignment_checked,
    _load_v5b_features_only,
    _load_v5b_labels_for_scorer,
    _pair_metrics_by_group,
    _verify_pair_metrics_with_core,
    sha256_file,
    write_csv,
)
from scripts.phase_wave_increment.krr_engine import (
    GAMMA_GRID,
    INNER_FALLBACK_CFG,
    INNER_FALLBACK_MIN_GROUPS,
    INNER_SEED,
    LAMBDA_GRID,
    _median_nonzero_d2,
    _single_cell_weighted_krr_grid,
    _sq_dists,
    _kernel_eff_rank,
    fit_transform_blocks,
    make_balanced_inner_folds,
)
from scripts.phase_wave_increment.local_raw_features import EVENT_TYPES, W3_EPI_SEEDS
from scripts.phase_wave_increment.w2_features import W_PI_SEEDS
from scripts.phase_wave_increment.wave_pair_core import edges, group_loss, pair_krr_grid, simultaneous
from scripts.phase_wave_info.w4_rescore import (
    ANON_SEED,
    compute_full_decomposition,
    cut_five_subsets,
    make_anon_group_map,
    rescore_oof_version,
)
from scripts.phase_wave_info.wave_controls import (
    B0_BINARY,
    audit_iq_eta_mask_coupling,
    b0_slice,
    build_b0_no_hole,
    build_w6_views,
    verify_legacy,
)

CODE_VERSION = "phase_wave_info_v1.0.0"
W6_CONTRASTS_PATH = Path(__file__).resolve().parent / "w6_contrasts.json"
LEGACY_ASSIGN_SHA = "2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95"
LEGACY_TRAIN_PT_SHA = "5cb831745a6427dce98797026a5fb9db19c0dfbff8baa90a17d3876820738b16"
LEGACY_PREP_SHA = "a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f"
LEGACY_W2_WB_SHA = "d42c4a9b64056906bded65ed3937e6aaf65614b85692f1d24ee59156eb416e5c"

B_C0: Tuple[int, ...] = (0, 1, 2, 3, 4, 12)
B_ANC: Tuple[int, ...] = (3,)
B_I: Tuple[int, ...] = (10,)

W6_15_ARMS: Tuple[str, ...] = (
    "Z", "C0", "C", "Cabs", "I", "Q", "Bctx", "Bamp", "B0",
    "Psort", "Bsort", "BsortPi", "Bpost", "W", "Wpi",
)
F200_BASE_ARMS: Tuple[str, ...] = (
    "C", "Cabs", "I", "Q", "Bctx", "Bamp", "B0", "Psort", "Bsort", "Bpost", "W",
)
NEAR_CV_BASE_ARMS: Tuple[str, ...] = (
    "C", "Cabs", "I", "Q", "Bctx", "Bamp", "B0", "Psort", "Bsort", "Bpost", "W",
)


def load_w6_contrasts(path: Path = W6_CONTRASTS_PATH) -> List[Tuple[str, str, str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    out: List[Tuple[str, str, str]] = []
    seen = set()
    for item in obj["comparisons"]:
        cand, ctrl = str(item["candidate"]), str(item["control"])
        key = (ctrl, cand)
        assert key not in seen, f"Duplicate contrast in w6_contrasts.json: {key}"
        seen.add(key)
        out.append((f"{cand}_vs_{ctrl}", ctrl, cand))
    assert len(out) == 35, f"Expected 35 contrasts, got {len(out)}"
    return out


def fit_predict_pairwise_krr_cv_ext(
    blocks_fit: Sequence[np.ndarray],
    blocks_held: Sequence[np.ndarray],
    binary_cols: Sequence[Sequence[int]],
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    *,
    mode: str = "pair_rbf",            # "pair_rbf" | "pair_linear" | "cabs_rbf"
    inner_cv_mode: str = "all_pairs",  # "all_pairs" | "near_caliper_val"
    match_ab_fit: Optional[np.ndarray] = None,
    match_tol: float = 0.005,
    gamma_grid: Sequence[float] = GAMMA_GRID,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    n_inner: int = 4,
    inner_seed: int = INNER_SEED,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extended inner-GroupCV pairwise RBF/linear/Cabs KRR.

    When inner_cv_mode == "near_caliper_val", training still uses ALL outer-fit pairs,
    while inner validation scoring uses ONLY Near-calipered pairs (tol=0.005).
    """
    assert inner_cv_mode in ("all_pairs", "near_caliper_val")
    if inner_cv_mode == "near_caliper_val":
        assert match_ab_fit is not None and match_ab_fit.shape == (len(g_fit), 2)
    gammas_use: Sequence[float] = (1.0,) if mode == "pair_linear" else gamma_grid
    inner_f = make_balanced_inner_folds(g_fit, n_inner=n_inner, seed=inner_seed)

    def _val_edges(va_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if inner_cv_mode == "near_caliper_val":
            assert match_ab_fit is not None
            elig = np.all(np.isfinite(match_ab_fit[va_m]), axis=1)
            return edges(g_fit[va_m], eligible=elig, match=match_ab_fit[va_m], tol=match_tol)
        return edges(g_fit[va_m])

    n_inner_rep_groups = 0
    for inf in range(n_inner):
        va_m = inner_f == inf
        if va_m.any():
            ij_va = _val_edges(va_m)
            if len(ij_va[0]) > 0:
                n_inner_rep_groups += int(len(np.unique(g_fit[va_m][ij_va[0]])))

    used_fallback = False
    if n_inner_rep_groups < INNER_FALLBACK_MIN_GROUPS:
        best_cfg = (float(gammas_use[0]) if mode == "pair_linear" else INNER_FALLBACK_CFG[0], INNER_FALLBACK_CFG[1])
        used_fallback = True
    else:
        cfg_scores: Dict[Tuple[float, float], List[float]] = {
            (float(gm), float(lm)): [] for gm in gammas_use for lm in lambda_grid
        }
        for inf in range(n_inner):
            tr_m = inner_f != inf
            va_m = inner_f == inf
            if not va_m.any():
                continue
            ij_va = _val_edges(va_m)
            if len(ij_va[0]) == 0:
                continue
            if mode != "cabs_rbf" and len(edges(g_fit[tr_m])[0]) == 0:
                continue
            b_tr = [b[tr_m] for b in blocks_fit]
            b_va = [b[va_m] for b in blocks_fit]
            Z_tr, Z_va, _ = fit_transform_blocks(b_tr, b_va, binary_cols)
            if Z_tr.shape[1] == 0:
                pred0 = np.zeros(int(va_m.sum()), dtype=np.float64)
                _, mses, _, _ = group_loss(y_fit[va_m], pred0, g_fit[va_m], ij_va)
                for cfg in cfg_scores:
                    cfg_scores[cfg].extend(mses.tolist())
                continue
            if mode == "pair_linear":
                K_tr = Z_tr @ Z_tr.T
                K_va = Z_va @ Z_tr.T
                preds = pair_krr_grid(K_tr, K_va, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                for li, lm in enumerate(lambda_grid):
                    _, mses, _, _ = group_loss(y_fit[va_m], preds[:, li], g_fit[va_m], ij_va)
                    cfg_scores[(1.0, float(lm))].extend(mses.tolist())
            else:
                D2_tr = _sq_dists(Z_tr, Z_tr)
                D2_va = _sq_dists(Z_va, Z_tr)
                med_d2 = _median_nonzero_d2(D2_tr)
                for gm in gammas_use:
                    sig2 = max(2.0 * float(gm) * med_d2, 1e-12)
                    K_tr = np.exp(-D2_tr / sig2)
                    K_va = np.exp(-D2_va / sig2)
                    if mode == "pair_rbf":
                        preds = pair_krr_grid(K_tr, K_va, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                    else:
                        preds = _single_cell_weighted_krr_grid(K_tr, K_va, y_fit[tr_m], g_fit[tr_m], lambda_grid)
                    for li, lm in enumerate(lambda_grid):
                        _, mses, _, _ = group_loss(y_fit[va_m], preds[:, li], g_fit[va_m], ij_va)
                        cfg_scores[(float(gm), float(lm))].extend(mses.tolist())

        best_cfg = min(
            cfg_scores.keys(),
            key=lambda c: (float(np.mean(cfg_scores[c])), -c[1], abs(c[0] - 1.0)),
        )

    Z_fit, Z_held, prep_info = fit_transform_blocks(blocks_fit, blocks_held, binary_cols)
    if Z_fit.shape[1] == 0:
        return np.zeros(blocks_held[0].shape[0], dtype=np.float64), {
            "gamma": best_cfg[0], "lam": best_cfg[1], "n_active_cols": 0,
            "med_d2": 0.0, "eff_rank": 0.0, "n_inner_rep_groups": n_inner_rep_groups,
            "used_fallback": used_fallback, "inner_cv_mode": inner_cv_mode,
            "hit_lam_lo": bool(best_cfg[1] == min(lambda_grid)),
            "hit_lam_hi": bool(best_cfg[1] == max(lambda_grid)),
            "hit_gam_lo": bool(mode != "pair_linear" and best_cfg[0] == min(gammas_use)),
            "hit_gam_hi": bool(mode != "pair_linear" and best_cfg[0] == max(gammas_use)),
        }

    if mode == "pair_linear":
        K_f = Z_fit @ Z_fit.T
        K_h = Z_held @ Z_fit.T
        med_d2_f = float("nan")
        pred_h = pair_krr_grid(K_f, K_h, y_fit, g_fit, [best_cfg[1]])[:, 0]
    else:
        D2_f = _sq_dists(Z_fit, Z_fit)
        D2_h = _sq_dists(Z_held, Z_fit)
        med_d2_f = _median_nonzero_d2(D2_f)
        sig2_f = max(2.0 * best_cfg[0] * med_d2_f, 1e-12)
        K_f = np.exp(-D2_f / sig2_f)
        K_h = np.exp(-D2_h / sig2_f)
        if mode == "pair_rbf":
            pred_h = pair_krr_grid(K_f, K_h, y_fit, g_fit, [best_cfg[1]])[:, 0]
        else:
            pred_h = _single_cell_weighted_krr_grid(K_f, K_h, y_fit, g_fit, [best_cfg[1]])[:, 0]

    assert np.all(np.isfinite(pred_h))
    return pred_h, {
        "gamma": best_cfg[0],
        "lam": best_cfg[1],
        "n_active_cols": int(prep_info["n_active_cols"]),
        "med_d2": med_d2_f,
        "eff_rank": _kernel_eff_rank(K_f),
        "n_inner_rep_groups": n_inner_rep_groups,
        "used_fallback": used_fallback,
        "inner_cv_mode": inner_cv_mode,
        "hit_lam_lo": bool(best_cfg[1] == min(lambda_grid)),
        "hit_lam_hi": bool(best_cfg[1] == max(lambda_grid)),
        "hit_gam_lo": bool(mode != "pair_linear" and best_cfg[0] == min(gammas_use)),
        "hit_gam_hi": bool(mode != "pair_linear" and best_cfg[0] == max(gammas_use)),
    }


def _assemble_fixed_blocks(
    lb: Mapping[str, np.ndarray],
    wb: Mapping[str, np.ndarray],
    vw: Mapping[str, np.ndarray],
    arm: str,
    *,
    perm_idx: int = -1,
    v5b_tr_ev: Optional[np.ndarray] = None,
    use_iq_decoupled: bool = False,
    use_no_hole: bool = False,
) -> Tuple[List[np.ndarray], List[Sequence[int]]]:
    c0, anc, soh = lb["c0"], lb["anchor4"], lb["soh_hist"]
    I_e = wb["I_extra_no_eta"] if use_iq_decoupled else wb["I_extra"]
    Q_e = wb["Q_extra_no_eta"] if use_iq_decoupled else wb["Q_extra"]
    B0_raw = vw["B0_no_hole"] if use_no_hole else wb["B0_extra"]
    b0_arr, b0_flags = b0_slice(B0_raw, "B0")

    if arm == "C0":
        return [c0], [B_C0]
    if arm in ("C", "Cabs", "C_lin"):
        return [c0, anc, soh], [B_C0, B_ANC, ()]
    if arm == "C_v5b_compat":
        assert v5b_tr_ev is not None
        return [v5b_tr_ev], [(0, 1, 2, 3, 4, 12, 16)]
    if arm == "I":
        return [c0, anc, soh, I_e], [B_C0, B_ANC, (), B_I]
    if arm == "Q":
        return [c0, anc, soh, I_e, Q_e], [B_C0, B_ANC, (), B_I, ()]
    if arm in ("Bctx", "Bamp", "B0"):
        sl, fl = b0_slice(B0_raw, arm)
        return [c0, anc, soh, I_e, Q_e, sl], [B_C0, B_ANC, (), B_I, (), fl]
    if arm in ("Psort", "Bsort", "Bpost", "W", "W_lin"):
        key = "W" if arm == "W_lin" else arm
        return [c0, anc, soh, I_e, Q_e, b0_arr, vw[key]], [B_C0, B_ANC, (), B_I, (), b0_flags, ()]
    if arm == "Wpi":
        assert 0 <= perm_idx < vw["Wpi"].shape[0]
        return [c0, anc, soh, I_e, Q_e, b0_arr, vw["Wpi"][perm_idx]], [B_C0, B_ANC, (), B_I, (), b0_flags, ()]
    if arm == "BsortPi":
        assert 0 <= perm_idx < vw["BsortPi"].shape[0]
        return [c0, anc, soh, I_e, Q_e, b0_arr, vw["BsortPi"][perm_idx]], [B_C0, B_ANC, (), B_I, (), b0_flags, ()]
    raise ValueError(f"Unknown arm: {arm}")


def _cache_key_dict(
    *,
    train_pt_sha: str,
    local_sha: str,
    views_sha: str,
    fold: int,
    target: str,
    arm: str,
    inner_cv_mode: str,
    perm_seed: int,
    extra_tag: str = "",
) -> Dict[str, Any]:
    return {
        "code_version": CODE_VERSION,
        "train_pt_sha": train_pt_sha,
        "local_bundle_sha": local_sha,
        "wave_views_sha": views_sha,
        "fold": int(fold),
        "target": target,
        "arm": arm,
        "inner_cv_mode": inner_cv_mode,
        "perm_seed": int(perm_seed),
        "extra_tag": extra_tag,
    }


def _job_filename(tag: str, k: int, target: str, arm: str, inner_cv_mode: str) -> str:
    return f"job_{tag}_{target}_{inner_cv_mode}_{arm}_f{k}"


def _run_fit_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one fold-arm job (deterministic or 20 permutations) with versioned cache check."""
    out_npz = Path(job["out_npz"])
    out_json = Path(job["out_json"])
    meta_exp = job["cache_meta"]
    if out_npz.is_file() and out_json.is_file():
        got_meta = json.loads(out_json.read_text(encoding="utf-8"))
        if got_meta.get("cache_meta") == meta_exp:
            return {"status": "reused", "job": job["name"], "out_npz": str(out_npz), "logs": got_meta["logs"]}

    import torch

    v5_out = Path(job["v5_out"])
    lb = dict(np.load(job["local_bundle_npz"], allow_pickle=False))
    wb = dict(np.load(job["wb_npz"], allow_pickle=False))
    vw = dict(np.load(job["vw_npz"], allow_pickle=False))
    if job.get("decoupled_npz"):
        dec_d = dict(np.load(job["decoupled_npz"], allow_pickle=False))
        wb.update(dec_d)

    lbl = _load_v5b_labels_for_scorer(v5_out)
    target = job["target"]
    h_val = 500 if target == "d500" else 200
    st = _build_stage_masks(lbl, lb, h=h_val)
    y_all = st["F"] if target == "F200" else st["d"]

    k = int(job["fold"])
    f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
    fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
    held_ids = np.asarray(f_pt["held"], dtype=np.int64)
    fit_ok = st["score_ok"][fit_ids]
    f_ids = fit_ids[fit_ok]
    y_f = y_all[f_ids]
    g_f = lbl["groups"][f_ids]
    m_ab_f = st["match_ab"][f_ids] if job["inner_cv_mode"] == "near_caliper_val" else None

    arm = job["arm"]
    is_perm = arm in ("Wpi", "BsortPi")
    mode = "cabs_rbf" if arm == "Cabs" else ("pair_linear" if arm.endswith("_lin") else "pair_rbf")
    use_iq_dec = bool(job.get("use_iq_decoupled", False))
    use_nh = bool(job.get("use_no_hole", False))

    logs: List[Dict[str, Any]] = []
    if is_perm:
        preds = np.zeros((len(W_PI_SEEDS), len(held_ids)), dtype=np.float64)
        for pi in range(len(W_PI_SEEDS)):
            bl_all, bcols = _assemble_fixed_blocks(
                lb, wb, vw, arm, perm_idx=pi, use_iq_decoupled=use_iq_dec, use_no_hole=use_nh
            )
            ph, info = fit_predict_pairwise_krr_cv_ext(
                [b[f_ids] for b in bl_all],
                [b[held_ids] for b in bl_all],
                bcols,
                y_f,
                g_f,
                mode=mode,
                inner_cv_mode=job["inner_cv_mode"],
                match_ab_fit=m_ab_f,
            )
            preds[pi] = ph
            if pi == 0:
                logs.append({"fold": k, "target": target, "inner_cv_mode": job["inner_cv_mode"], "tag": job["tag"], "arm": f"{arm}_r0", **info})
    else:
        if arm == "C_v5b_compat":
            tr_v5 = f_pt["tr"].numpy().astype(np.float64)[:, S50_IDX, :]
            ev_v5 = f_pt["ev"].numpy().astype(np.float64)[:, S50_IDX, :]
            bl_f, bcols = _assemble_fixed_blocks(lb, wb, vw, arm, v5b_tr_ev=tr_v5[fit_ok])
            bl_h, _ = _assemble_fixed_blocks(lb, wb, vw, arm, v5b_tr_ev=ev_v5)
        else:
            bl_all, bcols = _assemble_fixed_blocks(
                lb, wb, vw, arm, use_iq_decoupled=use_iq_dec, use_no_hole=use_nh
            )
            bl_f = [b[f_ids] for b in bl_all]
            bl_h = [b[held_ids] for b in bl_all]
        ph, info = fit_predict_pairwise_krr_cv_ext(
            bl_f, bl_h, bcols, y_f, g_f,
            mode=mode,
            inner_cv_mode=job["inner_cv_mode"],
            match_ab_fit=m_ab_f,
        )
        preds = ph
        logs.append({"fold": k, "target": target, "inner_cv_mode": job["inner_cv_mode"], "tag": job["tag"], "arm": arm, **info})

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, pred=preds, held_ids=held_ids)
    out_json.write_text(json.dumps({"cache_meta": meta_exp, "logs": logs}, indent=2) + "\n", encoding="utf-8")
    return {"status": "computed", "job": job["name"], "out_npz": str(out_npz), "logs": logs}


def _collect_arm_preds(cache_dir: Path, tag: str, target: str, inner_cv_mode: str, arms: Sequence[str], v5_out: Path) -> Dict[str, np.ndarray]:
    import torch

    held_map = {
        k: np.asarray(torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)["held"], dtype=np.int64)
        for k in range(5)
    }
    out: Dict[str, np.ndarray] = {}
    for arm in arms:
        is_perm = arm in ("Wpi", "BsortPi")
        arr = np.full((len(W_PI_SEEDS), 578), np.nan, dtype=np.float64) if is_perm else np.full(578, np.nan, dtype=np.float64)
        for k in range(5):
            stem = _job_filename(tag, k, target, arm, inner_cv_mode)
            with np.load(cache_dir / f"{stem}.npz", allow_pickle=False) as z:
                assert np.array_equal(z["held_ids"], held_map[k])
                if is_perm:
                    arr[:, held_map[k]] = z["pred"]
                else:
                    arr[held_map[k]] = z["pred"]
        assert np.all(np.isfinite(arr)), f"Non-finite OOF for {tag}/{target}/{inner_cv_mode}/{arm}"
        out[arm] = arr
    return out


def _execute_jobs(jobs: List[Dict[str, Any]], max_workers: int = 8) -> List[Dict[str, Any]]:
    logs: List[Dict[str, Any]] = []
    if not jobs:
        return logs
    with ProcessPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as ex:
        futs = [ex.submit(_run_fit_job, j) for j in jobs]
        for n_done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            logs.extend(r["logs"])
            if n_done % 20 == 0 or n_done == len(jobs):
                print(f"[JOBS] {n_done}/{len(jobs)} done (last={r['job']}:{r['status']})", flush=True)
    return logs


def _make_jobs(
    *,
    tag: str,
    target: str,
    inner_cv_mode: str,
    arms: Sequence[str],
    v5_out: Path,
    local_bundle_npz: Path,
    wb_npz: Path,
    vw_npz: Path,
    cache_dir: Path,
    train_pt_sha: str,
    local_sha: str,
    views_sha: str,
    decoupled_npz: Optional[Path] = None,
    use_iq_decoupled: bool = False,
    use_no_hole: bool = False,
) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for arm in arms:
        for k in range(5):
            stem = _job_filename(tag, k, target, arm, inner_cv_mode)
            cm = _cache_key_dict(
                train_pt_sha=train_pt_sha,
                local_sha=local_sha,
                views_sha=views_sha,
                fold=k,
                target=target,
                arm=arm,
                inner_cv_mode=inner_cv_mode,
                perm_seed=73001 if arm in ("Wpi", "BsortPi") else 0,
                extra_tag=tag,
            )
            jobs.append({
                "name": stem,
                "tag": tag,
                "target": target,
                "inner_cv_mode": inner_cv_mode,
                "arm": arm,
                "fold": k,
                "v5_out": str(v5_out),
                "local_bundle_npz": str(local_bundle_npz),
                "wb_npz": str(wb_npz),
                "vw_npz": str(vw_npz),
                "decoupled_npz": str(decoupled_npz) if decoupled_npz else "",
                "use_iq_decoupled": use_iq_decoupled,
                "use_no_hole": use_no_hole,
                "out_npz": str(cache_dir / f"{stem}.npz"),
                "out_json": str(cache_dir / f"{stem}.json"),
                "cache_meta": cm,
            })
    return jobs


def run_preflight(
    v5_out: Path,
    old_cache_dir: Path,
    local_fixed_npz: Path,
    assignment_csv: Path,
    work_cache_dir: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    work_cache_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify upstream hashes & frozen checkpoints
    _load_assignment_checked(assignment_csv)
    prep_sha = sha256_file(v5_out / "prepared.json")
    assert prep_sha == LEGACY_PREP_SHA, f"prepared.json SHA mismatch: {prep_sha}"
    prep = json.loads((v5_out / "prepared.json").read_text(encoding="utf-8"))
    for fn, exp in prep["files"].items():
        got = sha256_file(v5_out / fn)
        assert got == exp, f"V5b file SHA mismatch ({fn}): {got} != {exp}"
    assert sha256_file(v5_out / "train.pt") == LEGACY_TRAIN_PT_SHA

    old_wb_path = old_cache_dir / "w2_wave_blocks_c50.npz"
    old_preds_path = old_cache_dir / "w2_preds_all.npz"
    assert sha256_file(old_wb_path) == LEGACY_W2_WB_SHA, "Legacy w2_wave_blocks_c50.npz SHA mismatch"
    assert old_preds_path.is_file(), f"Missing {old_preds_path}"

    n_e60 = sum(
        1 for k in range(5) for sd in SEEDS for arm in ARMS_V5B
        if (v5_out / f"f{k}_s{sd}_{arm}" / "e60.pt").is_file()
    )
    assert n_e60 == 75, f"Expected 75 e60.pt, found {n_e60}"

    # 2. Feature-only load (ZERO labels!) & B0 binary flag check
    feat = _load_v5b_features_only(v5_out)
    wave = feat["wave"]
    old_wb = dict(np.load(old_wb_path, allow_pickle=False))
    b0_arr = old_wb["B0_extra"]
    assert np.isin(b0_arr[:, B0_BINARY], (0.0, 1.0)).all(), "Legacy B0 binary columns not in {0,1}!"
    col44_std = float(np.std(b0_arr[:, 44]))
    assert col44_std > 1e-4, f"Col 44 unexpectedly constant: {col44_std}"

    # 3. Build aligned W6 views + full 20-seed permutation audit + verify_legacy <= 1e-10
    vw = build_w6_views(wave, max_s=50, seeds=W_PI_SEEDS, split_on_nonfinite=False, collect_l2=True)
    leg_diffs = verify_legacy(vw, old_wb, tol=1e-10)

    # Save views off-repo
    vw_npz = work_cache_dir / "w6_wave_views_c50.npz"
    np.savez_compressed(
        vw_npz,
        W=vw["W"], Bsort=vw["Bsort"], Psort=vw["Psort"], Bpost=vw["Bpost"],
        Wpi=vw["Wpi"], BsortPi=vw["BsortPi"],
        segment_counts=vw["segment_counts"],
    )
    vw_sha = sha256_file(vw_npz)

    # Write permutation_audit.csv (all 20 seeds + summary rows)
    perm_rows = list(vw["perm_audit_rows"])
    for stat_nm, fn in (("MEAN_20", np.mean), ("MIN_20", np.min), ("MAX_20", np.max)):
        sr: Dict[str, Any] = {"seed": stat_nm}
        for col in perm_rows[0]:
            if col == "seed":
                continue
            vals = [float(r[col]) for r in perm_rows]
            sr[col] = float(fn(vals))
        perm_rows.append(sr)
    write_csv(report_dir / "permutation_audit.csv", perm_rows)

    # 4. Audit non-finite internal holes & I/Q eta mask coupling
    iq_audit = audit_iq_eta_mask_coupling(wave, max_s=50, build_decoupled=True)
    dec_npz_path = ""
    if iq_audit["has_coupling"]:
        dp = work_cache_dir / "iq_decoupled_blocks.npz"
        np.savez_compressed(dp, I_extra_no_eta=iq_audit["I_extra_no_eta"], Q_extra_no_eta=iq_audit["Q_extra_no_eta"])
        dec_npz_path = str(dp)

    nh_npz_path = ""
    if vw["internal_holes"] > 0:
        vw_nh = build_w6_views(wave, max_s=50, seeds=(), split_on_nonfinite=True, collect_l2=False)
        b0_nh = build_b0_no_hole(wave, max_s=50)
        np_p = work_cache_dir / "w6_wave_views_no_hole.npz"
        np.savez_compressed(np_p, W=vw_nh["W"], Bsort=vw_nh["Bsort"], Psort=vw_nh["Psort"], Bpost=vw_nh["Bpost"], B0_no_hole=b0_nh)
        nh_npz_path = str(np_p)

    # 5. Quick c > 50 causality assertion on 6 cells
    n_chk = 6
    w_pert = {k: v[:n_chk].copy() for k, v in wave.items()}
    w_pert["x9"][:, 50:] = w_pert["x9"][:, 50:] * 100.0 + 9.0
    w_pert["dt_sec"][:, 50:] = 9999.0
    vw_p = build_w6_views(w_pert, max_s=50, ids=list(range(n_chk)), seeds=W_PI_SEEDS, collect_l2=False)
    max_c_diff = max(float(np.max(np.abs(vw_p[k] - (vw[k][:, :n_chk] if k in ("Wpi", "BsortPi") else vw[k][:n_chk])))) for k in ("W", "Bsort", "Psort", "Bpost", "Wpi", "BsortPi"))
    assert max_c_diff == 0.0, f"W6 views c>50 causal perturbation failed: {max_c_diff}"

    receipt = {
        "status": "PASS",
        "code_version": CODE_VERSION,
        "train_pt_sha": LEGACY_TRAIN_PT_SHA,
        "prepared_json_sha": prep_sha,
        "legacy_w2_wb_sha": LEGACY_W2_WB_SHA,
        "legacy_w2_preds_sha": sha256_file(old_preds_path),
        "local_fixed_bundle_sha": sha256_file(local_fixed_npz),
        "wave_views_sha": vw_sha,
        "v5b_e60_verified": n_e60,
        "b0_binary_cols_11": list(B0_BINARY),
        "b0_col44_std_continuous": col44_std,
        "verify_legacy_max_abs_diff": leg_diffs,
        "w6_views_c_gt_50_max_diff": max_c_diff,
        "internal_holes_runs": int(vw["internal_holes"]),
        "internal_hole_pts": int(vw["internal_hole_pts"]),
        "no_hole_npz": nh_npz_path,
        "iq_eta_mask_coupling": {k: v for k, v in iq_audit.items() if not isinstance(v, np.ndarray)},
        "decoupled_iq_npz": dec_npz_path,
        "elapsed_sec": round(time.time() - t0, 2),
        "val_accessed": False,
        "test_accessed": False,
    }
    (work_cache_dir / "preflight_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_rescore_stage(v5_out: Path, old_cache_dir: Path, local_fixed_npz: Path, work_cache_dir: Path) -> Dict[str, Any]:
    """W4 exploratory rescore & exact decomposition on legacy w2_preds_all.npz (ZERO refit)."""
    lbl = _load_v5b_labels_for_scorer(v5_out)
    anon_map = make_anon_group_map(lbl["groups"], seed=ANON_SEED)
    lb = dict(np.load(local_fixed_npz, allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)

    legacy_arms = ("Z", "C0", "C", "Cabs", "C_lin", "W_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W", "Wpi")
    with np.load(old_cache_dir / "w2_preds_all.npz", allow_pickle=False) as zp:
        preds = {a: zp[f"d200_{a}"] for a in legacy_arms}
    res = rescore_oof_version(
        lbl, st200, preds, legacy_arms,
        version="legacy_w4", target="d200", anon_map=anon_map, verify_legacy_targets=True,
    )
    decomp = compute_full_decomposition(
        res["by_case_arm"], lbl["groups"], lbl["domains"], anon_map,
        [("W_vs_C", "C", "W"), ("W_vs_Bsort", "Bsort", "W"), ("W_vs_Wpi", "Wpi", "W"), ("Bsort_vs_C", "C", "Bsort"), ("B0_vs_C", "C", "B0")],
        version="legacy_w4", target="d200",
    )
    out_j = {
        "status": "PASS",
        "legacy_parity_verified": True,
        "model_rows": res["model_rows"],
        "decomp_rows": decomp,
    }
    (work_cache_dir / "w4_legacy_rescore.json").write_text(json.dumps(out_j, indent=2) + "\n", encoding="utf-8")
    return {"status": "PASS", "n_model_rows": len(res["model_rows"]), "n_decomp_rows": len(decomp)}


def _run_w3_fixed_stage(v5_out: Path, local_fixed_npz: Path, old_wb_npz: Path, cache_dir: Path) -> Dict[str, Any]:
    import torch

    lbl = _load_v5b_labels_for_scorer(v5_out)
    lb = dict(np.load(local_fixed_npz, allow_pickle=False))
    wb = dict(np.load(old_wb_npz, allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)
    c_bl, c_bc = [lb["c0"], lb["anchor4"], lb["soh_hist"]], [B_C0, B_ANC, ()]
    b0_arr, b0_flags = b0_slice(wb["B0_extra"], "B0")
    b0_bl, b0_bc = [lb["c0"], lb["anchor4"], lb["soh_hist"], wb["I_extra"], wb["Q_extra"], b0_arr], [B_C0, B_ANC, (), B_I, (), b0_flags]

    def _run_var(tag: str, valid_mat: np.ndarray, e0_m: np.ndarray, e1_m: np.ndarray, e2_m: np.ndarray, epi_m: np.ndarray, c_val: Optional[np.ndarray], c_e1: Optional[np.ndarray], c_e2: Optional[np.ndarray]) -> Dict[str, Any]:
        arms = ["C", "B0", "W3_E0", "W3_E1", "W3_E2", "W3_Ecoarse"] if c_val is not None else ["C", "B0", "W3_E0", "W3_E1", "W3_E2"]
        preds_et = {a: np.full((3, 578), np.nan, dtype=np.float64) for a in arms}
        preds_epi = np.full((3, len(W3_EPI_SEEDS), 578), np.nan, dtype=np.float64)
        enabled = np.zeros((5, 3), dtype=bool)
        logs: List[Dict[str, Any]] = []
        for k in range(5):
            f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
            fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
            held_ids = np.asarray(f_pt["held"], dtype=np.int64)
            for ei, et in enumerate(EVENT_TYPES):
                vm_f = st200["score_ok"][fit_ids] & valid_mat[fit_ids, ei]
                if c_val is not None:
                    vm_f &= c_val[fit_ids, ei]
                f_ids = fit_ids[vm_f]
                n_rep_g = int(len(np.unique(lbl["groups"][f_ids][edges(lbl["groups"][f_ids])[0]]))) if len(edges(lbl["groups"][f_ids])[0]) > 0 else 0
                if n_rep_g < 5:
                    logs.append({"fold": k, "target": f"w3_{tag}", "event_type": et, "enabled": False, "n_fit_cells": int(f_ids.size), "n_fit_rep_groups": n_rep_g})
                    continue
                enabled[k, ei] = True
                y_f, g_f = st200["d"][f_ids], lbl["groups"][f_ids]

                def _spec(anm: str, pi_i: int = -1):
                    if anm == "C": return c_bl, c_bc
                    if anm == "B0": return b0_bl, b0_bc
                    if anm == "W3_E0": return b0_bl + [e0_m[:, ei]], b0_bc + [(0,)]
                    if anm == "W3_E1": return b0_bl + [e0_m[:, ei], e1_m[:, ei]], b0_bc + [(0,), ()]
                    if anm == "W3_E2": return b0_bl + [e0_m[:, ei], e1_m[:, ei], e2_m[:, ei]], b0_bc + [(0,), (), ()]
                    if anm == "W3_Ecoarse":
                        assert c_e1 is not None and c_e2 is not None
                        return b0_bl + [e0_m[:, ei], c_e1[:, ei], c_e2[:, ei]], b0_bc + [(0,), (), ()]
                    return b0_bl + [e0_m[:, ei], e1_m[:, ei], epi_m[:, ei, pi_i]], b0_bc + [(0,), (), ()]

                for anm in arms:
                    bl_a, bc_a = _spec(anm)
                    ph, info = fit_predict_pairwise_krr_cv_ext([b[f_ids] for b in bl_a], [b[held_ids] for b in bl_a], bc_a, y_f, g_f)
                    preds_et[anm][ei, held_ids] = ph
                    if anm in ("W3_E0", "W3_E1", "W3_E2"):
                        logs.append({"fold": k, "target": f"w3_{tag}", "event_type": et, "enabled": True, "arm": anm, "n_fit_cells": int(f_ids.size), "n_fit_rep_groups": n_rep_g, **info})
                for pi_i in range(len(W3_EPI_SEEDS)):
                    bl_p, bc_p = _spec("W3_Epi", pi_i=pi_i)
                    ph, _ = fit_predict_pairwise_krr_cv_ext([b[f_ids] for b in bl_p], [b[held_ids] for b in bl_p], bc_p, y_f, g_f)
                    preds_epi[ei, pi_i, held_ids] = ph
        return {"preds_et": preds_et, "preds_epi": preds_epi, "enabled": enabled, "logs": logs}

    dir_r = _run_var("direct", lb["w3_valid"], lb["w3_e0"], lb["w3_e1_extra"], lb["w3_e2_extra"], lb["w3_epi_extra"], lb["w3_coarse_valid"], lb["w3_coarse_e1"], lb["w3_coarse_e2"])
    rc2_r = _run_var("rc2", lb["w3_rc2_valid"], lb["w3_rc2_e0"], lb["w3_rc2_e1"], lb["w3_rc2_e2"], lb["w3_rc2_epi"], None, None, None)
    np.savez_compressed(
        cache_dir / "w3_fixed_preds_all.npz",
        **{f"dir_{a}": dir_r["preds_et"][a] for a in dir_r["preds_et"]},
        dir_W3_Epi=dir_r["preds_epi"],
        dir_enabled=dir_r["enabled"],
        **{f"rc2_{a}": rc2_r["preds_et"][a] for a in rc2_r["preds_et"]},
        rc2_W3_Epi=rc2_r["preds_epi"],
        rc2_enabled=rc2_r["enabled"],
    )
    return {"dir_enabled": dir_r["enabled"].tolist(), "rc2_enabled": rc2_r["enabled"].tolist(), "logs": dir_r["logs"] + rc2_r["logs"]}


def run_corrected_stage(
    v5_out: Path,
    old_cache_dir: Path,
    local_fixed_npz: Path,
    work_cache_dir: Path,
    *,
    max_workers: int = 8,
) -> Dict[str, Any]:
    t0 = time.time()
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    wb_npz = old_cache_dir / "w2_wave_blocks_c50.npz"
    vw_npz = work_cache_dir / "w6_wave_views_c50.npz"

    w5_d200_arms = ("C0", "C", "Cabs", "C_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W", "W_lin", "Wpi")
    w5_d500_arms = ("C", "B0", "W")
    jobs = _make_jobs(
        tag="w5", target="d200", inner_cv_mode="all_pairs", arms=w5_d200_arms,
        v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
        cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
        local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
    ) + _make_jobs(
        tag="w5", target="d500", inner_cv_mode="all_pairs", arms=w5_d500_arms,
        v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
        cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
        local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
    )
    logs = _execute_jobs(jobs, max_workers=max_workers)

    # Verify unchanged non-B0 arms match legacy predictions to <= 1e-10
    p200 = _collect_arm_preds(work_cache_dir, "w5", "d200", "all_pairs", w5_d200_arms, v5_out)
    p500 = _collect_arm_preds(work_cache_dir, "w5", "d500", "all_pairs", w5_d500_arms, v5_out)
    unchanged_diffs: Dict[str, float] = {}
    with np.load(old_cache_dir / "w2_preds_all.npz", allow_pickle=False) as zold:
        for arm in ("C0", "C", "Cabs", "C_lin", "C_v5b_compat", "I", "Q"):
            d = float(np.max(np.abs(p200[arm] - zold[f"d200_{arm}"])))
            assert d <= 1e-9, f"Unchanged arm {arm} drifted vs legacy: {d}"
            unchanged_diffs[f"d200_{arm}"] = d
        d5c = float(np.max(np.abs(p500["C"] - zold["d500_C"])))
        assert d5c <= 1e-9, f"Unchanged d500_C drifted vs legacy: {d5c}"
        unchanged_diffs["d500_C"] = d5c
        f200a = {a: zold[f"f200a_{a}"] for a in ARMS_V5B}
        f200y = {a: zold[f"f200y_{a}"] for a in ARMS_V5B}

    # Double-check frozen a50 against actual e60.pt on fold 0 seed 7 (parity spot check)
    import torch
    lbl = _load_v5b_labels_for_scorer(v5_out)
    lb = dict(np.load(local_fixed_npz, allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)
    held0 = np.asarray(torch.load(v5_out / "fold0.pt", map_location="cpu", weights_only=False)["held"], dtype=np.int64)
    dl0 = torch.load(v5_out / "f0_s7_G7" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64)
    chk_a50 = st200["B"][held0] - lb["a50"][held0] - np.mean(dl0[:, S50_IDX, H200_SL], axis=1)
    assert float(np.max(np.abs(chk_a50 - f200a["G7"][0, held0]))) < 1e-10

    w3_res = _run_w3_fixed_stage(v5_out, local_fixed_npz, wb_npz, work_cache_dir)
    logs.extend(w3_res["logs"])

    # Persist W5 combined predictions & CV logs
    np.savez_compressed(
        work_cache_dir / "w5_preds_all.npz",
        **{f"d200_{a}": p200[a] for a in w5_d200_arms},
        **{f"d500_{a}": p500[a] for a in w5_d500_arms},
        **{f"f200a_{a}": f200a[a] for a in ARMS_V5B},
        **{f"f200y_{a}": f200y[a] for a in ARMS_V5B},
    )
    (work_cache_dir / "w5_cv_logs.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    out = {
        "status": "PASS",
        "unchanged_arm_max_diff": unchanged_diffs,
        "w3_dir_enabled": w3_res["dir_enabled"],
        "w3_rc2_enabled": w3_res["rc2_enabled"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (work_cache_dir / "w5_receipt.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _compute_family_sorted(
    family_name: str,
    contrasts: Sequence[Tuple[str, str, str]],
    by_arm: Mapping[str, Dict[str, Any]],
    groups: np.ndarray,
    domains: np.ndarray,
    folds: np.ndarray,
    anon_map: Mapping[int, str],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
    include_ex5: bool = False,
) -> Tuple[List[Dict[str, Any]], float]:
    id_sets = [set(by_arm[a]["group_ids"].tolist()) for _, c, x in contrasts for a in (c, x) if a in by_arm]
    if not id_sets:
        return [], float("nan")
    common_raw = set.intersection(*id_sets)
    if len(common_raw) < 2:
        return [{
            "family": family_name, "comparison": k, "control": c, "candidate": x,
            "groups": len(common_raw), "status": "INSUFFICIENT_GROUPS",
        } for k, c, x in contrasts], float("nan")

    # Sort deterministically by anonymized group key!
    common_ids = np.array(sorted(common_raw, key=lambda g: anon_map[int(g)]), dtype=np.int64)
    g_dom = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in common_ids])
    g_fold = np.array([int(folds[np.flatnonzero(groups == int(g))[0]]) for g in common_ids])

    def _align_mse(arm: str) -> np.ndarray:
        mp = {int(g): float(v) for g, v in zip(by_arm[arm]["group_ids"], by_arm[arm]["mse"])}
        return np.array([mp[int(g)] for g in common_ids], dtype=np.float64)

    def _align_dir(arm: str) -> np.ndarray:
        mp = {int(g): float(v) for g, v in zip(by_arm[arm]["group_ids"], by_arm[arm]["dir_all"])}
        return np.array([mp[int(g)] for g in common_ids], dtype=np.float64)

    gain_mat = np.column_stack([_align_mse(ctrl) - _align_mse(cand) for _, ctrl, cand in contrasts])
    sim = simultaneous(gain_mat, n_boot=n_boot, seed=seed)
    sim_ex5 = None
    if include_ex5:
        ex5_mat = np.column_stack([0.95 * _align_mse(ctrl) - _align_mse(cand) for _, ctrl, cand in contrasts])
        sim_ex5 = simultaneous(ex5_mat, n_boot=n_boot, seed=seed)

    rows: List[Dict[str, Any]] = []
    ne_folds = sorted(set(g_fold.tolist()))
    uniq_doms = sorted(set(g_dom.tolist()))
    for ci, (cname, ctrl, cand) in enumerate(contrasts):
        gv = gain_mat[:, ci]
        cm = _align_mse(ctrl)
        xm = _align_mse(cand)
        c_mean, x_mean = float(cm.mean()), float(xm.mean())
        rel_pct = 100.0 * (c_mean - x_mean) / c_mean if c_mean > 1e-12 else float("nan")
        dc, dx = _align_dir(ctrl), _align_dir(cand)
        dm = np.isfinite(dc) & np.isfinite(dx)
        dir_pp = float(np.mean(dx[dm] - dc[dm]) * 100.0) if dm.any() else float("nan")
        pos_f = sum(1 for f in ne_folds if float(gv[g_fold == f].mean()) > 0.0)
        nd = bool(sim["nondegenerate"][ci])
        min_loo_d = min(float(gv[g_dom != d].mean()) for d in uniq_doms if (g_dom != d).any()) if len(uniq_doms) > 1 else float(gv.mean())
        min_loo_g = min(float(np.delete(gv, j).mean()) for j in range(len(gv))) if len(gv) > 1 else float(gv.mean())
        row: Dict[str, Any] = {
            "family": family_name, "comparison": cname, "control": ctrl, "candidate": cand,
            "groups": int(len(common_ids)), "domains": len(uniq_doms),
            "nonempty_folds": len(ne_folds), "folds_positive": pos_f,
            "control_mse": c_mean, "cand_mse": x_mean,
            "gain": float(sim["mean"][ci]), "rel_drop_pct": rel_pct,
            "dir_gain_pp": dir_pp,
            "group_win_rate": float(np.mean(gv > 0.0)),
            "pct95_lo": float(sim["percentile"][0, ci]), "pct95_hi": float(sim["percentile"][1, ci]),
            "sim975_lo": float(sim["lo"][ci]) if nd else float("nan"),
            "sim975_hi": float(sim["hi"][ci]) if nd else float("nan"),
            "c_crit": float(sim["critical"]) if math.isfinite(float(sim["critical"])) else float("nan"),
            "min_leave_one_domain_gain": min_loo_d,
            "min_leave_one_group_gain": min_loo_g,
            "status": "OK" if nd else "DEGENERATE_OR_IDENTITY",
        }
        if sim_ex5 is not None:
            nd5 = bool(sim_ex5["nondegenerate"][ci])
            row["ex5_gain"] = float(sim_ex5["mean"][ci])
            row["ex5_sim975_lo"] = float(sim_ex5["lo"][ci]) if nd5 else float("nan")
            row["ex5_sim975_hi"] = float(sim_ex5["hi"][ci]) if nd5 else float("nan")
            row["ex5_excluded"] = bool(nd5 and float(sim_ex5["hi"][ci]) < 0.0)
        rows.append(row)
    return rows, float(sim["critical"])


def _evaluate_w6_claim_gates(
    paired_d: Sequence[Dict[str, Any]],
    paired_f: Sequence[Dict[str, Any]],
    scenario: str,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate preregistered W6 decision gates (Section 6.3.5) for each information layer claim."""
    mp_d = {r["comparison"]: r for r in paired_d}
    mp_f = {r["comparison"]: r for r in paired_f}
    specs = {
        "Bamp_amplitude": ("Bamp", ["Bctx", "C", "Cabs", "I", "Q"], ["C", "Bctx"]),
        "B0_endpoint": ("B0", ["Bamp", "C", "Cabs", "I", "Q"], ["C", "Bamp"]),
        "Psort_fine_dist": ("Psort", ["B0", "C", "Cabs", "I", "Q"], ["C", "B0"]),
        "Bsort_local_cont": ("Bsort", ["Psort", "BsortPi", "B0", "C", "Cabs", "I", "Q"], ["C", "Psort", "B0"]),
        "W_position": ("W", ["Bsort", "Bpost", "Psort", "Wpi", "B0", "C", "Cabs", "I", "Q"], ["C", "Bsort", "Bpost", "Psort", "B0"]),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for cname, (cand, req_ctrls, f_ctrls) in specs.items():
        rows_req = [mp_d[f"{cand}_vs_{ct}"] for ct in req_ctrls if f"{cand}_vs_{ct}" in mp_d]
        if len(rows_req) != len(req_ctrls):
            out[cname] = {"verdict": "MISSING_CONTRASTS", "scenario": scenario}
            continue
        ng = int(rows_req[0]["groups"])
        nd = int(rows_req[0]["domains"])
        nf = int(rows_req[0]["nonempty_folds"])
        cov_ok = (ng >= 20 and nd >= 3 and nf >= 4)
        sim_ok = all(r.get("status") == "OK" and math.isfinite(float(r["sim975_lo"])) and float(r["sim975_lo"]) > 0.0 for r in rows_req)
        fold_ok = all(int(r["folds_positive"]) >= 4 for r in rows_req)
        loo_ok = all(float(r["min_leave_one_domain_gain"]) >= 0.0 and float(r["min_leave_one_group_gain"]) >= 0.0 for r in rows_req)

        nonperm = [r for r in rows_req if r["control"] not in ("Wpi", "BsortPi")]
        best_r = min(nonperm, key=lambda r: float(r["control_mse"]))
        rel_drop = float(best_r["rel_drop_pct"])
        dir_pp = float(best_r["dir_gain_pp"])
        eff_ok = (math.isfinite(rel_drop) and rel_drop >= 5.0 and math.isfinite(dir_pp) and dir_pp >= 3.0)

        f_checks = [mp_f[f"{cand}_vs_{fc}"]["gain"] for fc in f_ctrls if f"{cand}_vs_{fc}" in mp_f]
        f_ok = (len(f_checks) == len(f_ctrls) and all(float(v) >= 0.0 for v in f_checks))

        passed = bool(cov_ok and sim_ok and fold_ok and loo_ok and eff_ok and f_ok)
        out[cname] = {
            "scenario": scenario,
            "candidate": cand,
            "passed": passed,
            "groups": ng,
            "domains": nd,
            "nonempty_folds": nf,
            "all_sim975_lo_gt_0": sim_ok,
            "all_folds_ge_4": fold_ok,
            "no_loo_flip": loo_ok,
            "best_nonperm_ctrl": best_r["control"],
            "rel_drop_pct_vs_best": rel_drop,
            "dir_gain_pp_vs_best": dir_pp,
            "meets_5pct_and_3pp": eff_ok,
            "f200_nonneg_all_direct": f_ok,
            "verdict": "PASS" if passed else ("INSUFFICIENT_COVERAGE" if not cov_ok else "NOT_SUPPORTED"),
        }
    return out


def run_controls_stage(
    v5_out: Path,
    old_cache_dir: Path,
    local_fixed_npz: Path,
    work_cache_dir: Path,
    *,
    max_workers: int = 8,
) -> Dict[str, Any]:
    t0 = time.time()
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    wb_npz = old_cache_dir / "w2_wave_blocks_c50.npz"
    vw_npz = work_cache_dir / "w6_wave_views_c50.npz"

    w6_new_d200 = ("Bctx", "Bamp", "Psort", "Bpost", "BsortPi")
    jobs = _make_jobs(
        tag="w6", target="d200", inner_cv_mode="all_pairs", arms=w6_new_d200,
        v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
        cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
        local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
    ) + _make_jobs(
        tag="w6f", target="F200", inner_cv_mode="all_pairs", arms=F200_BASE_ARMS,
        v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
        cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
        local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
    ) + _make_jobs(
        tag="w6ncv", target="d200", inner_cv_mode="near_caliper_val", arms=NEAR_CV_BASE_ARMS + ("Wpi", "BsortPi"),
        v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
        cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
        local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
    )

    nh_ran = False
    if pre.get("no_hole_npz"):
        nh_ran = True
        jobs.extend(_make_jobs(
            tag="w6nh", target="d200", inner_cv_mode="all_pairs", arms=("B0", "Psort", "Bsort", "W"),
            v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=Path(pre["no_hole_npz"]),
            cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
            local_sha=pre["local_fixed_bundle_sha"], views_sha=sha256_file(Path(pre["no_hole_npz"])),
            use_no_hole=True,
        ))

    iq_ran = False
    if pre.get("decoupled_iq_npz"):
        iq_ran = True
        jobs.extend(_make_jobs(
            tag="w6iq", target="d200", inner_cv_mode="all_pairs", arms=("I", "Q"),
            v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
            cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
            local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
            decoupled_npz=Path(pre["decoupled_iq_npz"]), use_iq_decoupled=True,
        ))

    logs = _execute_jobs(jobs, max_workers=max_workers)

    # Check if W or Bsort passes d200 gate -> conditionally run F200 Wpi / BsortPi!
    lbl = _load_v5b_labels_for_scorer(v5_out)
    anon_map = make_anon_group_map(lbl["groups"], seed=ANON_SEED)
    lb = dict(np.load(local_fixed_npz, allow_pickle=False))
    st200 = _build_stage_masks(lbl, lb, h=200)
    w5p = dict(np.load(work_cache_dir / "w5_preds_all.npz", allow_pickle=False))
    d_new = _collect_arm_preds(work_cache_dir, "w6", "d200", "all_pairs", w6_new_d200, v5_out)
    d_all_preds: Dict[str, np.ndarray] = {"Z": np.zeros(578, dtype=np.float64)}
    for a in ("C0", "C", "Cabs", "I", "Q", "B0", "Bsort", "W", "Wpi"):
        d_all_preds[a] = w5p[f"d200_{a}"]
    for a in w6_new_d200:
        d_all_preds[a] = d_new[a]
    f_preds = _collect_arm_preds(work_cache_dir, "w6f", "F200", "all_pairs", F200_BASE_ARMS, v5_out)
    ncv_preds = _collect_arm_preds(work_cache_dir, "w6ncv", "d200", "near_caliper_val", NEAR_CV_BASE_ARMS + ("Wpi", "BsortPi"), v5_out)

    res_d = rescore_oof_version(lbl, st200, d_all_preds, W6_15_ARMS, version="check", target="d200", anon_map=anon_map)
    res_f = rescore_oof_version(lbl, st200, f_preds, F200_BASE_ARMS, version="check", target="F200", anon_map=anon_map)
    w6_cs = load_w6_contrasts()
    f_cs = [(n, c, x) for n, c, x in w6_cs if c in F200_BASE_ARMS and x in F200_BASE_ARMS]

    need_f_wpi = False
    need_f_bpi = False
    for sc in ("Near", "All"):
        pd, _ = _compute_family_sorted(f"chk_{sc}", w6_cs, res_d["by_case_arm"][sc], lbl["groups"], lbl["domains"], lbl["fold"], anon_map, n_boot=10000, seed=2026)
        pf, _ = _compute_family_sorted(f"chkF_{sc}", f_cs, res_f["by_case_arm"][sc], lbl["groups"], lbl["domains"], lbl["fold"], anon_map, n_boot=10000, seed=2026)
        gg = _evaluate_w6_claim_gates(pd, pf, sc)
        if gg["W_position"]["passed"]:
            need_f_wpi = True
        if gg["Bsort_local_cont"]["passed"]:
            need_f_bpi = True

    f_perm_arms: List[str] = []
    if need_f_wpi:
        f_perm_arms.append("Wpi")
    if need_f_bpi:
        f_perm_arms.append("BsortPi")
    if f_perm_arms:
        pjobs = _make_jobs(
            tag="w6f", target="F200", inner_cv_mode="all_pairs", arms=f_perm_arms,
            v5_out=v5_out, local_bundle_npz=local_fixed_npz, wb_npz=wb_npz, vw_npz=vw_npz,
            cache_dir=work_cache_dir, train_pt_sha=pre["train_pt_sha"],
            local_sha=pre["local_fixed_bundle_sha"], views_sha=pre["wave_views_sha"],
        )
        logs.extend(_execute_jobs(pjobs, max_workers=max_workers))
        f_preds.update(_collect_arm_preds(work_cache_dir, "w6f", "F200", "all_pairs", f_perm_arms, v5_out))

    save_d: Dict[str, Any] = {
        **{f"d200_{a}": d_new[a] for a in w6_new_d200},
        **{f"F200_{a}": f_preds[a] for a in f_preds},
        **{f"ncv_{a}": ncv_preds[a] for a in ncv_preds},
        "f_perm_arms": np.asarray(f_perm_arms, dtype="U16"),
    }
    if nh_ran:
        nh_p = _collect_arm_preds(work_cache_dir, "w6nh", "d200", "all_pairs", ("B0", "Psort", "Bsort", "W"), v5_out)
        for a, arr in nh_p.items():
            save_d[f"nh_{a}"] = arr
    if iq_ran:
        iq_p = _collect_arm_preds(work_cache_dir, "w6iq", "d200", "all_pairs", ("I", "Q"), v5_out)
        for a, arr in iq_p.items():
            save_d[f"iq_{a}"] = arr

    np.savez_compressed(work_cache_dir / "w6_preds_all.npz", **save_d)
    (work_cache_dir / "w6_cv_logs.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    out = {
        "status": "PASS",
        "f_perm_arms_triggered": f_perm_arms,
        "no_hole_sensitivity_ran": nh_ran,
        "iq_decoupled_sensitivity_ran": iq_ran,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (work_cache_dir / "w6_receipt.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _render_svgs(
    report_dir: Path,
    paired_rows: Sequence[Dict[str, Any]],
    decomp_rows: Sequence[Dict[str, Any]],
) -> None:
    # Fig 1: Near / All / Other waveform gains & CIs (selected key W6 ladder contrasts)
    keys_show = [
        "I_vs_C", "Q_vs_I", "Bctx_vs_Q", "Bamp_vs_Bctx", "B0_vs_Bamp",
        "Psort_vs_B0", "Bsort_vs_Psort", "Bsort_vs_BsortPi", "Bpost_vs_Bsort",
        "W_vs_Bsort", "W_vs_Bpost", "W_vs_Wpi", "Bsort_vs_C", "W_vs_C",
    ]
    by_fc = {(r["family"], r["comparison"]): r for r in paired_rows}
    fams = [("W6_Near_primary35", "Near (主要)", "#0284c7"), ("W6_All_exploratory35", "All (探索)", "#d97706"), ("W6_Other_exploratory35", "Other (差异)", "#0f766e")]
    xs = [0.0]
    for fn, _, _ in fams:
        for k in keys_show:
            r = by_fc.get((fn, k))
            if r:
                for ck in ("sim975_lo", "sim975_hi"):
                    v = r.get(ck)
                    if v is not None and math.isfinite(float(v)):
                        xs.append(float(v))
    x0, x1 = min(xs), max(xs)
    # Clip visual axis symmetrically if Other dwarfs Near, annotating exact numbers on right
    x0_c = max(x0, -40.0)
    x1_c = min(x1, 140.0)
    pad = max(0.06 * (x1_c - x0_c), 2.0)
    x0_c, x1_c = x0_c - pad, x1_c + pad
    def sx1(v: float) -> float: return 220.0 + (min(max(v, x0_c), x1_c) - x0_c) / max(x1_c - x0_c, 1e-9) * 510.0
    hh = 115 + len(keys_show) * 34
    s1 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{hh}" viewBox="0 0 1100 {hh}">',
        f'<rect width="1100" height="{hh}" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="17" font-weight="bold">W6 波形信息分层增益与 97.5% 同时区间 (MSE×10⁶, 正值 favors 候选, 修正版 B0)</text>',
        f'<line x1="{sx1(0):.1f}" y1="62" x2="{sx1(0):.1f}" y2="{hh-34}" stroke="#475569" stroke-dasharray="4,3" stroke-width="1.4"/>',
    ]
    for fi, (_, flbl, fcol) in enumerate(fams):
        s1.append(f'<rect x="{220+fi*135}" y="42" width="12" height="12" fill="{fcol}"/>')
        s1.append(f'<text x="{236+fi*135}" y="52" font-size="10.5">{flbl}</text>')
    for i, k in enumerate(keys_show):
        yy0 = 80 + i * 34
        s1.append(f'<line x1="20" y1="{yy0+17}" x2="1075" y2="{yy0+17}" stroke="#e2e8f0" stroke-width="0.8"/>')
        s1.append(f'<text x="22" y="{yy0+4}" font-size="11" font-weight="bold">{k}</text>')
        for fi, (fn, _, fcol) in enumerate(fams):
            yy = yy0 - 8 + fi * 8
            r = by_fc.get((fn, k))
            if r and math.isfinite(float(r.get("sim975_lo", float("nan")))):
                gm, lo, hi = float(r["gain"]), float(r["sim975_lo"]), float(r["sim975_hi"])
                s1.append(f'<line x1="{sx1(lo):.1f}" y1="{yy}" x2="{sx1(hi):.1f}" y2="{yy}" stroke="{fcol}" stroke-width="2.0"/>')
                s1.append(f'<circle cx="{sx1(gm):.1f}" cy="{yy}" r="3.2" fill="{fcol}"/>')
                tag = "N" if fi == 0 else ("A" if fi == 1 else "O")
                s1.append(f'<text x="{742 + fi*112}" y="{yy0+4}" font-size="9.5" fill="{fcol}">{tag}:{gm:+.1f}[{lo:+.0f},{hi:+.0f}]</text>')
    s1.append(f'<text x="220" y="{hh-12}" font-size="10" fill="#475569">注：横轴截断展示 [{x0_c:.0f}, {x1_c:.0f}]，右侧列给出全部精确点估计与同时区间 [lo, hi]；Near 与 All 各自独立成族 (35 项, c_crit=max-t)。</text>')
    s1.append('</g></svg>')
    (report_dir / "fig_waveform_gains.svg").write_text("\n".join(s1) + "\n", encoding="utf-8")

    # Fig 2: Domain contributions to All group-equal gain for W_vs_C and W_vs_Bsort (fixed W5/W6)
    d_rows = [r for r in decomp_rows if r.get("version") == "fixed_w5w6" and r.get("section") == "domain" and r.get("comparison") in ("W_vs_C", "W_vs_Bsort")]
    doms = sorted({str(r["key"]) for r in d_rows})
    if doms:
        m_wc = {str(r["key"]): float(r["all_group_eq_gain"]) for r in d_rows if r["comparison"] == "W_vs_C"}
        m_wb = {str(r["key"]): float(r["all_group_eq_gain"]) for r in d_rows if r["comparison"] == "W_vs_Bsort"}
        vals = [m_wc.get(d, 0.0) for d in doms] + [m_wb.get(d, 0.0) for d in doms] + [0.0]
        v0, v1 = min(vals), max(vals)
        pad2 = max(0.12 * (v1 - v0), 1.0)
        v0, v1 = v0 - pad2, v1 + pad2
        def sx2(v: float) -> float: return 150.0 + (v - v0) / max(v1 - v0, 1e-9) * 760.0
        hh2 = 110 + len(doms) * 42
        s2 = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{hh2}" viewBox="0 0 1040 {hh2}">',
            f'<rect width="1040" height="{hh2}" fill="#f8fafc"/>',
            '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
            '<text x="24" y="30" font-size="17" font-weight="bold">All (84组) 域级净贡献分解：W vs C 与 W vs Bsort (修正版, Σ域贡献=总体组等权增益)</text>',
            '<rect x="150" y="42" width="12" height="12" fill="#0284c7"/><text x="166" y="52" font-size="10.5">W vs C</text>',
            '<rect x="245" y="42" width="12" height="12" fill="#d97706"/><text x="261" y="52" font-size="10.5">W vs Bsort</text>',
            f'<line x1="{sx2(0):.1f}" y1="64" x2="{sx2(0):.1f}" y2="{hh2-30}" stroke="#334155" stroke-width="1.3"/>',
        ]
        for i, dn in enumerate(doms):
            yy = 82 + i * 42
            s2.append(f'<text x="22" y="{yy+8}" font-size="11">{dn}</text>')
            for off, mp, col, lbl in ((0, m_wc, "#0284c7", "C"), (15, m_wb, "#d97706", "B")):
                vv = mp.get(dn, 0.0)
                xa, xb = min(sx2(0), sx2(vv)), max(sx2(0), sx2(vv))
                s2.append(f'<rect x="{xa:.1f}" y="{yy-6+off}" width="{max(xb-xa, 1.5):.1f}" height="12" fill="{col}"/>')
                s2.append(f'<text x="920" y="{yy+4+off}" font-size="9.5" fill="{col}">{lbl}: {vv:+.2f}</text>')
        tot_wc = sum(m_wc.values())
        tot_wb = sum(m_wb.values())
        s2.append(f'<text x="150" y="{hh2-10}" font-size="10.5" fill="#0f172a">合计贡献：W vs C = {tot_wc:+.2f} | W vs Bsort = {tot_wb:+.2f} (单位 MSE×10⁶)</text>')
        s2.append('</g></svg>')
        (report_dir / "fig_domain_contrib.svg").write_text("\n".join(s2) + "\n", encoding="utf-8")


def run_aggregate_stage(
    v5_out: Path,
    old_cache_dir: Path,
    local_fixed_npz: Path,
    work_cache_dir: Path,
    report_dir: Path,
    *,
    kit_selftest_receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    groups, domains, folds = lbl["groups"], lbl["domains"], lbl["fold"]
    anon_map = make_anon_group_map(groups, seed=ANON_SEED)
    lb = dict(np.load(local_fixed_npz, allow_pickle=False))
    local_meta = json.loads(local_fixed_npz.with_suffix(".json").read_text(encoding="utf-8"))
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    w5_rec = json.loads((work_cache_dir / "w5_receipt.json").read_text(encoding="utf-8"))
    w6_rec = json.loads((work_cache_dir / "w6_receipt.json").read_text(encoding="utf-8"))
    st200 = _build_stage_masks(lbl, lb, h=200)
    st500 = _build_stage_masks(lbl, lb, h=500)
    ij_cal = st200["ij_cal"]
    ij_uncal = st200["ij_uncal"]

    # Load all prediction bundles
    with np.load(old_cache_dir / "w2_preds_all.npz", allow_pickle=False) as zold:
        old_p = {a: zold[f"d200_{a}"] for a in ("Z", "C0", "C", "Cabs", "C_lin", "W_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W", "Wpi")}
    w5p = dict(np.load(work_cache_dir / "w5_preds_all.npz", allow_pickle=False))
    w6p = dict(np.load(work_cache_dir / "w6_preds_all.npz", allow_pickle=False))
    w3p = dict(np.load(work_cache_dir / "w3_fixed_preds_all.npz", allow_pickle=False))

    fixed_d200: Dict[str, np.ndarray] = {"Z": np.zeros(578, dtype=np.float64)}
    for a in ("C0", "C", "Cabs", "C_lin", "W_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W", "Wpi"):
        fixed_d200[a] = w5p[f"d200_{a}"]
    for a in ("Bctx", "Bamp", "Psort", "Bpost", "BsortPi"):
        fixed_d200[a] = w6p[f"d200_{a}"]

    f_perm_arms = [str(x) for x in w6p["f_perm_arms"].tolist()]
    f_arms_all = list(F200_BASE_ARMS) + f_perm_arms
    f200_preds = {a: w6p[f"F200_{a}"] for a in f_arms_all}
    ncv_arms = list(NEAR_CV_BASE_ARMS) + ["Wpi", "BsortPi"]
    ncv_preds = {a: w6p[f"ncv_{a}"] for a in ncv_arms}

    all_model_rows: List[Dict[str, Any]] = []
    all_anon_rows: List[Dict[str, Any]] = []
    all_decomp_rows: List[Dict[str, Any]] = []
    all_paired_rows: List[Dict[str, Any]] = []

    # 1. W4 legacy rescore
    leg_arms = ("Z", "C0", "C", "Cabs", "C_lin", "W_lin", "C_v5b_compat", "I", "Q", "B0", "Bsort", "W", "Wpi")
    res_w4 = rescore_oof_version(lbl, st200, old_p, leg_arms, version="legacy_w4", target="d200", anon_map=anon_map, verify_legacy_targets=True)
    all_model_rows.extend(res_w4["model_rows"])
    all_anon_rows.extend(res_w4["anon_rows"])
    all_decomp_rows.extend(compute_full_decomposition(
        res_w4["by_case_arm"], groups, domains, anon_map,
        [("W_vs_C", "C", "W"), ("W_vs_Bsort", "Bsort", "W"), ("W_vs_Wpi", "Wpi", "W"), ("Bsort_vs_C", "C", "Bsort"), ("B0_vs_C", "C", "B0")],
        version="legacy_w4", target="d200",
    ))

    # 2. W5 + W6 fixed d200 (all 15 + lin + compat arms)
    fixed_arms_ext = tuple(list(W6_15_ARMS) + ["C_lin", "W_lin", "C_v5b_compat"])
    res_fx = rescore_oof_version(lbl, st200, fixed_d200, fixed_arms_ext, version="fixed_w5w6", target="d200", anon_map=anon_map)
    all_model_rows.extend(res_fx["model_rows"])
    all_anon_rows.extend(res_fx["anon_rows"])
    all_decomp_rows.extend(compute_full_decomposition(
        res_fx["by_case_arm"], groups, domains, anon_map,
        [("W_vs_C", "C", "W"), ("W_vs_Bsort", "Bsort", "W"), ("W_vs_Wpi", "Wpi", "W"), ("Bsort_vs_C", "C", "Bsort"), ("B0_vs_C", "C", "B0"), ("Bamp_vs_C", "C", "Bamp")],
        version="fixed_w5w6", target="d200",
    ))

    # 3. Frozen a50 neural models (5 seeds scored individually!)
    frozen_seed_mse: Dict[str, np.ndarray] = {}
    for a in ARMS_V5B:
        arr = w5p[f"f200a_{a}"]
        pms = [_verify_pair_metrics_with_core(st200["d"], arr[zi], groups, ij_cal) for zi in range(5)]
        frozen_seed_mse[f"Frozen_{a}_a50"] = np.stack([x["mse"] for x in pms], axis=1)  # [G, 5]
        g_ids_f = pms[0]["group_ids"]
        assert all(np.array_equal(g_ids_f, x["group_ids"]) for x in pms)
        all_model_rows.append({
            "version": "fixed_w5w6", "target": "d200", "case": "Near", "cells": int(len(np.unique(np.r_[ij_cal[0], ij_cal[1]]))),
            "arm": f"Frozen_{a}_a50", "groups": len(g_ids_f), "pairs": int(pms[0]["n_pairs"].sum()),
            "mse_group_eq": float(np.mean([x["mse"].mean() for x in pms])),
            "mse_domain_eq": float("nan"),
            "mse_pair_eq": float(np.mean([np.sum(x["mse"] * x["n_pairs"]) / max(int(x["n_pairs"].sum()), 1) for x in pms])),
            "mae_pp_group_eq": float(np.mean([x["mae"].mean() for x in pms])),
            "dir_all_group_eq": float(np.nanmean([np.nanmean(x["dir_all"]) for x in pms])),
        })
    # Joint (group x seed) bootstrap for 4 a50 contrasts with strict group ID order equality check
    g_ids_c = res_fx["by_case_arm"]["Near"]["C"]["group_ids"]
    ord_c = np.argsort([anon_map[int(g)] for g in g_ids_c])
    g_ids_c_sorted = g_ids_c[ord_c]
    c_mse_sorted = res_fx["by_case_arm"]["Near"]["C"]["mse"][ord_c]
    rng_gs = np.random.default_rng(2026)
    ng_c = len(g_ids_c_sorted)
    for cname, r_nm, x_nm in [
        ("Frozen_G7_a50_vs_C", "C", "Frozen_G7_a50"),
        ("Frozen_Local_a50_vs_G7", "Frozen_G7_a50", "Frozen_Local_a50"),
        ("Frozen_A0_a50_vs_Local", "Frozen_Local_a50", "Frozen_A0_a50"),
        ("Frozen_A0_a50_vs_G7", "Frozen_G7_a50", "Frozen_A0_a50"),
    ]:
        xm_raw = frozen_seed_mse[x_nm]
        assert np.array_equal(pms[0]["group_ids"], g_ids_c)
        xm = xm_raw[ord_c]
        if r_nm == "C":
            rm = c_mse_sorted[:, None].repeat(5, axis=1)
        else:
            rm = frozen_seed_mse[r_nm][ord_c]
        dm = rm - xm
        gw = rng_gs.multinomial(ng_c, np.full(ng_c, 1.0 / ng_c), size=10000) / float(ng_c)
        sw = rng_gs.multinomial(5, np.full(5, 0.2), size=10000) / 5.0
        draws = np.einsum("bg,gs,bs->b", gw, dm, sw)
        all_paired_rows.append({
            "family": "W5_frozen_a50_joint", "comparison": cname, "control": r_nm, "candidate": x_nm,
            "groups": ng_c, "domains": 7, "nonempty_folds": 5, "folds_positive": -1,
            "control_mse": float(rm.mean()), "cand_mse": float(xm.mean()),
            "gain": float(dm.mean()), "rel_drop_pct": 100.0 * float(dm.mean()) / max(float(rm.mean()), 1e-12),
            "dir_gain_pp": float("nan"), "group_win_rate": float(np.mean(dm.mean(axis=1) > 0)),
            "pct95_lo": float(np.quantile(draws, 0.025)), "pct95_hi": float(np.quantile(draws, 0.975)),
            "sim975_lo": float("nan"), "sim975_hi": float("nan"), "c_crit": float("nan"),
            "min_leave_one_domain_gain": float("nan"), "min_leave_one_group_gain": float("nan"),
            "status": "OK_JOINT_GROUP_X_SEED",
        })

    # 4. Fixed d500 aux
    if len(st500["ij_cal"][0]) > 0:
        for arm in ("Z", "C", "B0", "W"):
            pa = np.zeros(578) if arm == "Z" else w5p[f"d500_{arm}"]
            pm5 = _verify_pair_metrics_with_core(st500["d"], pa, groups, st500["ij_cal"])
            all_model_rows.append({
                "version": "fixed_w5_d500", "target": "d500", "case": "Near",
                "cells": int(len(np.unique(np.r_[st500["ij_cal"][0], st500["ij_cal"][1]]))),
                "arm": arm, "groups": len(pm5["group_ids"]), "pairs": int(pm5["n_pairs"].sum()),
                "mse_group_eq": float(pm5["mse"].mean()),
                "mse_pair_eq": float(np.sum(pm5["mse"] * pm5["n_pairs"]) / max(int(pm5["n_pairs"].sum()), 1)),
                "mae_pp_group_eq": float(pm5["mae"].mean()),
                "dir_all_group_eq": float(np.nanmean(pm5["dir_all"])),
            })

    # 5. Fixed W6 F200 control & Near-calipered inner-CV sensitivity
    res_f = rescore_oof_version(lbl, st200, f200_preds, f_arms_all, version="fixed_w6_F200", target="F200", anon_map=anon_map)
    all_model_rows.extend([r for r in res_f["model_rows"] if r["case"] in ("Near", "All")])
    all_anon_rows.extend([r for r in res_f["anon_rows"] if r["scenario"] in ("Near", "All")])

    res_ncv = rescore_oof_version(lbl, st200, ncv_preds, ncv_arms, version="fixed_w6_near_cv", target="d200", anon_map=anon_map)
    all_model_rows.extend([r for r in res_ncv["model_rows"] if r["case"] in ("Near", "All")])
    all_anon_rows.extend([r for r in res_ncv["anon_rows"] if r["scenario"] in ("Near", "All")])

    # Optional no-hole / IQ-decoupled sensitivities
    sens_rows: List[Dict[str, Any]] = []
    if "nh_W" in w6p:
        nh_p = {a: w6p[f"nh_{a}"] for a in ("B0", "Psort", "Bsort", "W")}
        res_nh = rescore_oof_version(lbl, st200, nh_p, ("B0", "Psort", "Bsort", "W"), version="fixed_w6_no_hole", target="d200", anon_map=anon_map)
        all_model_rows.extend([r for r in res_nh["model_rows"] if r["case"] in ("Near", "All")])
        all_anon_rows.extend([r for r in res_nh["anon_rows"] if r["scenario"] in ("Near", "All")])
        for sc in ("Near", "All"):
            nh_pr, _ = _compute_family_sorted(f"no_hole_{sc}", [("Bsort_vs_Psort", "Psort", "Bsort"), ("W_vs_Bsort", "Bsort", "W"), ("W_vs_B0", "B0", "W")], res_nh["by_case_arm"][sc], groups, domains, folds, anon_map)
            for rr in nh_pr:
                sens_rows.append({"sensitivity": f"no_hole_{sc}", **rr})
    if "iq_I" in w6p:
        iq_p = {"C": fixed_d200["C"], "I": w6p["iq_I"], "Q": w6p["iq_Q"]}
        res_iq = rescore_oof_version(lbl, st200, iq_p, ("C", "I", "Q"), version="fixed_w6_iq_decoupled", target="d200", anon_map=anon_map)
        all_model_rows.extend([r for r in res_iq["model_rows"] if r["case"] in ("Near", "All")])
        all_anon_rows.extend([r for r in res_iq["anon_rows"] if r["scenario"] in ("Near", "All")])
        for sc in ("Near", "All"):
            iq_pr, _ = _compute_family_sorted(f"iq_dec_{sc}", [("I_vs_C", "C", "I"), ("Q_vs_I", "I", "Q")], res_iq["by_case_arm"][sc], groups, domains, folds, anon_map)
            for rr in iq_pr:
                sens_rows.append({"sensitivity": f"iq_decoupled_{sc}", **rr})

    # 6. W5 legacy W2_primary (8) + W6 Near(35) / All(35) / Other(35) / F200 / NearCV
    w5_w2_rows, w5_w2_crit = _compute_family_sorted("W5_W2_primary8", W2_FAMILY, res_fx["by_case_arm"]["Near"], groups, domains, folds, anon_map, include_ex5=True)
    all_paired_rows.extend(w5_w2_rows)

    w6_cs = load_w6_contrasts()
    w6_near_rows, w6_near_crit = _compute_family_sorted("W6_Near_primary35", w6_cs, res_fx["by_case_arm"]["Near"], groups, domains, folds, anon_map, include_ex5=True)
    w6_all_rows, w6_all_crit = _compute_family_sorted("W6_All_exploratory35", w6_cs, res_fx["by_case_arm"]["All"], groups, domains, folds, anon_map, include_ex5=True)
    w6_oth_rows, w6_oth_crit = _compute_family_sorted("W6_Other_exploratory35", w6_cs, res_fx["by_case_arm"]["Other"], groups, domains, folds, anon_map, include_ex5=False)
    all_paired_rows.extend(w6_near_rows)
    all_paired_rows.extend(w6_all_rows)
    all_paired_rows.extend(w6_oth_rows)

    f_cs = [(n, c, x) for n, c, x in w6_cs if c in f_arms_all and x in f_arms_all]
    f_near_rows, _ = _compute_family_sorted("W6_F200_Near", f_cs, res_f["by_case_arm"]["Near"], groups, domains, folds, anon_map)
    f_all_rows, _ = _compute_family_sorted("W6_F200_All", f_cs, res_f["by_case_arm"]["All"], groups, domains, folds, anon_map)
    all_paired_rows.extend(f_near_rows)
    all_paired_rows.extend(f_all_rows)

    ncv_cs = [(n, c, x) for n, c, x in w6_cs if c in ncv_arms and x in ncv_arms]
    ncv_near_rows, _ = _compute_family_sorted("W6_NearCV_Near", ncv_cs, res_ncv["by_case_arm"]["Near"], groups, domains, folds, anon_map)
    ncv_all_rows, _ = _compute_family_sorted("W6_NearCV_All", ncv_cs, res_ncv["by_case_arm"]["All"], groups, domains, folds, anon_map)
    all_paired_rows.extend(ncv_near_rows)
    all_paired_rows.extend(ncv_all_rows)

    # 7. Fixed W3 evaluation (strict_30s_fixed)
    def _score_w3(prefix: str, valid_mat: np.ndarray, arms: Sequence[str], epi_key: str, en_key: str, fallback_to_c: bool = False):
        en = w3p[en_key]
        ii, jj = ij_cal
        keep_idx, common_ets = [], []
        for idx_p, (i, j) in enumerate(zip(ii.tolist(), jj.tolist())):
            fk = int(folds[i])
            cet = [ei for ei in range(3) if en[fk, ei] and valid_mat[i, ei] and valid_mat[j, ei]]
            if cet or fallback_to_c:
                keep_idx.append(idx_p)
                common_ets.append(cet)
        if not keep_idx:
            return {}, 0, 0
        ij_sub = (ii[keep_idx], jj[keep_idx])
        out_m: Dict[str, Dict[str, Any]] = {}
        for anm in arms:
            arr = w3p[f"{prefix}_{anm}"]
            pdiffs = np.array([
                float(np.mean([arr[ei, i] - arr[ei, j] for ei in cet])) if cet else float(fixed_d200["C"][i] - fixed_d200["C"][j])
                for i, j, cet in zip(ij_sub[0].tolist(), ij_sub[1].tolist(), common_ets)
            ], dtype=np.float64)
            pm = _pair_metrics_by_group(st200["d"], pdiffs, groups, ij_sub)
            out_m[anm] = pm
        # Epi 20 repeats scored individually
        pms_e = []
        epi_arr = w3p[epi_key]
        for pi_i in range(len(W3_EPI_SEEDS)):
            pdiffs = np.array([
                float(np.mean([epi_arr[ei, pi_i, i] - epi_arr[ei, pi_i, j] for ei in cet])) if cet else float(fixed_d200["C"][i] - fixed_d200["C"][j])
                for i, j, cet in zip(ij_sub[0].tolist(), ij_sub[1].tolist(), common_ets)
            ], dtype=np.float64)
            pms_e.append(_pair_metrics_by_group(st200["d"], pdiffs, groups, ij_sub))
        out_m["W3_Epi"] = {
            "group_ids": pms_e[0]["group_ids"], "n_pairs": pms_e[0]["n_pairs"],
            "mse": np.mean([x["mse"] for x in pms_e], axis=0),
            "mae": np.mean([x["mae"] for x in pms_e], axis=0),
            "dir_all": np.nanmean([x["dir_all"] for x in pms_e], axis=0),
            "n_dir_all": pms_e[0]["n_dir_all"],
            "dir_ge1pp": np.nanmean([x["dir_ge1pp"] for x in pms_e], axis=0),
            "n_dir_ge1pp": pms_e[0]["n_dir_ge1pp"],
        }
        return out_m, len(out_m["C"]["group_ids"]), len(keep_idx)

    w3_by, w3_ng, w3_np = _score_w3("dir", lb["w3_valid"], ("C", "B0", "W3_E0", "W3_E1", "W3_E2", "W3_Ecoarse"), "dir_W3_Epi", "dir_enabled", fallback_to_c=False)
    w3_crit = float("nan")
    w3_nd, w3_nf = 0, 0
    if w3_by:
        w3_rows, w3_crit = _compute_family_sorted("W5_W3_primary6", W3_FAMILY, w3_by, groups, domains, folds, anon_map)
        all_paired_rows.extend(w3_rows)
        w3_nd = int(w3_rows[0].get("domains", 0))
        w3_nf = int(w3_rows[0].get("nonempty_folds", 0))
        for anm, pm in w3_by.items():
            all_model_rows.append({"version": "fixed_w5_w3", "target": "d200", "case": "W3_strict_common", "arm": anm, "groups": len(pm["group_ids"]), "pairs": int(pm["n_pairs"].sum()), "mse_group_eq": float(pm["mse"].mean()), "mae_pp_group_eq": float(pm["mae"].mean()), "dir_all_group_eq": float(np.nanmean(pm["dir_all"]))})
            order = np.argsort([anon_map[int(g)] for g in pm["group_ids"]])
            for oi in order.tolist():
                rg = int(pm["group_ids"][oi])
                r0 = int(np.flatnonzero(groups == rg)[0])
                all_anon_rows.append({
                    "version": "fixed_w5_w3_direct", "scenario": "Near", "target": "d200",
                    "anon_group": anon_map[rg], "domain": str(domains[r0]), "fold": int(folds[r0]),
                    "arm": anm, "n_pairs": int(pm["n_pairs"][oi]), "n_dir_all": int(pm["n_dir_all"][oi]),
                    "group_mse_x1e6": f"{float(pm['mse'][oi]):.8f}", "group_mae_pp": f"{float(pm['mae'][oi]):.8f}",
                    "group_dir_all": "" if not math.isfinite(float(pm["dir_all"][oi])) else f"{float(pm['dir_all'][oi]):.8f}",
                    "n_dir_ge1pp": int(pm["n_dir_ge1pp"][oi]),
                    "group_dir_ge1pp": "" if not math.isfinite(float(pm["dir_ge1pp"][oi])) else f"{float(pm['dir_ge1pp'][oi]):.8f}",
                })
    fb_by, _, _ = _score_w3("dir", lb["w3_valid"], ("C", "W3_E2"), "dir_W3_Epi", "dir_enabled", fallback_to_c=True)
    if fb_by:
        fb_rows, _ = _compute_family_sorted("W5_W3_fallback_all_Near", [("W3_E2_fb_vs_C", "C", "W3_E2")], fb_by, groups, domains, folds, anon_map)
        all_paired_rows.extend(fb_rows)
    rc_by, _, _ = _score_w3("rc2", lb["w3_rc2_valid"], ("C", "B0", "W3_E0", "W3_E1", "W3_E2"), "rc2_W3_Epi", "rc2_enabled", fallback_to_c=False)
    if rc_by:
        rc_rows, _ = _compute_family_sorted("W5_W3_rc2_secondary", [("RC2_E2_vs_E1", "W3_E1", "W3_E2"), ("RC2_E2_vs_Epi", "W3_Epi", "W3_E2"), ("RC2_E2_vs_C", "C", "W3_E2")], rc_by, groups, domains, folds, anon_map)
        all_paired_rows.extend(rc_rows)

    # 8. Build original_vs_fixed.csv (W4 legacy vs W5 fixed side-by-side)
    ovf_rows: List[Dict[str, Any]] = []
    for cs in ("Near", "All", "Other"):
        for arm in ("C", "I", "Q", "B0", "Bsort", "W", "Wpi"):
            ro = next((r for r in res_w4["model_rows"] if r["case"] == cs and r["arm"] == arm), None)
            rf = next((r for r in res_fx["model_rows"] if r["case"] == cs and r["arm"] == arm), None)
            if ro and rf:
                ovf_rows.append({
                    "case": cs, "arm": arm, "groups": rf["groups"], "pairs": rf["pairs"],
                    "legacy_mse_group_eq": ro["mse_group_eq"], "fixed_mse_group_eq": rf["mse_group_eq"],
                    "diff_fixed_minus_legacy": rf["mse_group_eq"] - ro["mse_group_eq"],
                    "legacy_mse_pair_eq": ro["mse_pair_eq"], "fixed_mse_pair_eq": rf["mse_pair_eq"],
                    "legacy_dir_pct": 100.0 * ro["dir_all_group_eq"], "fixed_dir_pct": 100.0 * rf["dir_all_group_eq"],
                    "expected_unchanged": arm in ("C", "I", "Q"),
                })

    # 9. coverage.csv, by_domain_fold.csv, sensitivity.csv (RWTH/SNL/LOO/disjoint/weights)
    cov_rows: List[Dict[str, Any]] = []
    for cs, ij in res_w4["cases"].items():
        if len(ij[0]) == 0:
            continue
        gs_c = np.unique(groups[ij[0]])
        cs_c = np.unique(np.r_[ij[0], ij[1]])
        ds_c = sorted({str(domains[np.flatnonzero(groups == int(g))[0]]) for g in gs_c})
        fs_c = sorted({int(folds[np.flatnonzero(groups == int(g))[0]]) for g in gs_c})
        cov_rows.append({"subset": cs, "groups": len(gs_c), "cells": len(cs_c), "pairs": len(ij[0]), "domains": len(ds_c), "folds": len(fs_c)})
    cov_rows.append({"subset": "W3_strict_30s_common_Near", "groups": w3_ng, "cells": -1, "pairs": w3_np, "domains": w3_nd, "folds": w3_nf})
    write_csv(report_dir / "coverage.csv", cov_rows)

    df_rows: List[Dict[str, Any]] = []
    dom_list = sorted(set(domains.tolist()))
    for sc in ("Near", "All"):
        for d_nm in dom_list:
            for fk in list(range(5)) + [-1]:  # -1 = ALL folds summary
                pm_w = res_fx["by_case_arm"][sc]["W"]
                g_ids = pm_w["group_ids"]
                g_d = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in g_ids])
                g_f = np.array([int(folds[np.flatnonzero(groups == int(g))[0]]) for g in g_ids])
                mk = (g_d == d_nm) & (True if fk == -1 else (g_f == fk))
                row_df: Dict[str, Any] = {"scenario": sc, "domain": d_nm, "fold": "ALL" if fk == -1 else fk, "groups": int(mk.sum())}
                if mk.any():
                    row_df["pairs"] = int(pm_w["n_pairs"][mk].sum())
                    for a in ("Z", "C", "I", "Q", "Bctx", "Bamp", "B0", "Psort", "Bsort", "Bpost", "W", "Wpi"):
                        mp_a = {int(g): float(v) for g, v in zip(res_fx["by_case_arm"][sc][a]["group_ids"], res_fx["by_case_arm"][sc][a]["mse"])}
                        row_df[f"mse_{a}"] = float(np.mean([mp_a[int(g)] for g in g_ids[mk]]))
                else:
                    row_df["pairs"] = 0
                df_rows.append(row_df)
    write_csv(report_dir / "by_domain_fold.csv", df_rows)

    # Standard sensitivity slices (RWTH/SNL/LOO-domain/LOO-max-group/disjoint/weights)
    for sc in ("Near", "All"):
        pm_ref = res_fx["by_case_arm"][sc]["W"]
        g_ids_s = pm_ref["group_ids"]
        ord_s = np.argsort([anon_map[int(g)] for g in g_ids_s])
        g_ids_s = g_ids_s[ord_s]
        g_dom_s = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in g_ids_s])
        np_s = pm_ref["n_pairs"][ord_s]
        ij_sc = res_fx["cases"][sc]
        ij_dis = _deterministic_disjoint_pairs(ij_sc, groups, st200["match_ab"])
        for cname, ctrl, cand in [("W_vs_C", "C", "W"), ("W_vs_Bsort", "Bsort", "W"), ("W_vs_Wpi", "Wpi", "W"), ("Bsort_vs_C", "C", "Bsort"), ("Bsort_vs_Psort", "Psort", "Bsort"), ("Bsort_vs_BsortPi", "BsortPi", "Bsort"), ("Bamp_vs_Bctx", "Bctx", "Bamp"), ("B0_vs_Bamp", "Bamp", "B0")]:
            gv = res_fx["by_case_arm"][sc][ctrl]["mse"][ord_s] - res_fx["by_case_arm"][sc][cand]["mse"][ord_s]
            for snm, mk in [
                ("group_equal", np.ones(len(gv), bool)),
                ("no_RWTH", g_dom_s != "RWTH"),
                ("no_SNL", g_dom_s != "SNL"),
                ("no_RWTH_and_SNL", (g_dom_s != "RWTH") & (g_dom_s != "SNL")),
            ] + [(f"no_domain_{d}", g_dom_s != d) for d in sorted(set(g_dom_s.tolist()))]:
                if mk.any():
                    sens_rows.append({"sensitivity": f"fixed_{sc}", "comparison": cname, "subset": snm, "groups": int(mk.sum()), "gain": float(gv[mk].mean())})
            sens_rows.append({"sensitivity": f"fixed_{sc}", "comparison": cname, "subset": "domain_equal", "groups": len(gv), "gain": float(np.mean([gv[g_dom_s == d].mean() for d in sorted(set(g_dom_s.tolist()))]))})
            sens_rows.append({"sensitivity": f"fixed_{sc}", "comparison": cname, "subset": "pair_equal", "groups": len(gv), "gain": float(np.sum(gv * np_s) / max(int(np_s.sum()), 1))})
            jm = int(np.argmax(np.abs(gv - gv.mean())))
            sens_rows.append({"sensitivity": f"fixed_{sc}", "comparison": cname, "subset": f"no_max_impact_{anon_map[int(g_ids_s[jm])]}", "groups": len(gv) - 1, "gain": float(np.delete(gv, jm).mean())})
            if cand not in ("Wpi", "BsortPi") and ctrl not in ("Wpi", "BsortPi"):
                _, mc_d, _, _ = group_loss(st200["d"], fixed_d200[ctrl], groups, ij_dis)
                _, mw_d, _, _ = group_loss(st200["d"], fixed_d200[cand], groups, ij_dis)
                sens_rows.append({"sensitivity": f"fixed_{sc}", "comparison": cname, "subset": "disjoint_pairs", "groups": len(mc_d), "gain": float((mc_d - mw_d).mean())})

    # Write all CSVs
    write_csv(report_dir / "models.csv", all_model_rows)
    write_csv(report_dir / "paired.csv", all_paired_rows)
    write_csv(report_dir / "original_vs_fixed.csv", ovf_rows)
    write_csv(report_dir / "gain_decomposition.csv", all_decomp_rows)
    write_csv(report_dir / "sensitivity.csv", sens_rows)
    write_csv(report_dir / "w3_events.csv", local_meta["stage_coverage_rows"])
    cv_all = json.loads((work_cache_dir / "w5_cv_logs.json").read_text(encoding="utf-8")) + json.loads((work_cache_dir / "w6_cv_logs.json").read_text(encoding="utf-8"))
    write_csv(report_dir / "cv_diagnostics.csv", cv_all)

    # Write anon_group_metrics.csv.gz (sorted deterministically)
    anon_fields = ["version", "scenario", "target", "anon_group", "domain", "fold", "arm", "n_pairs", "n_dir_all", "group_mse_x1e6", "group_mae_pp", "group_dir_all", "n_dir_ge1pp", "group_dir_ge1pp"]
    all_anon_rows.sort(key=lambda r: (r["version"], r["scenario"], r["target"], r["arm"], r["anon_group"]))
    with gzip.open(report_dir / "anon_group_metrics.csv.gz", "wt", encoding="utf-8", newline="") as gf:
        w = csv.DictWriter(gf, fieldnames=anon_fields)
        w.writeheader()
        w.writerows(all_anon_rows)

    # Decision JSON
    w6_near_gates = _evaluate_w6_claim_gates(w6_near_rows, f_near_rows, "Near")
    w6_all_gates = _evaluate_w6_claim_gates(w6_all_rows, f_all_rows, "All")
    w3_verdict = "INSUFFICIENT_COVERAGE" if (w3_ng < 20 or w3_nd < 3 or w3_nf < 4) else "EVALUATED"
    any_near_pass = any(v.get("passed") for v in w6_near_gates.values())
    any_all_pass = any(v.get("passed") for v in w6_all_gates.values())
    decision = {
        "W5_W2_primary8_c_crit": w5_w2_crit,
        "W6_Near_primary35_c_crit": w6_near_crit,
        "W6_All_exploratory35_c_crit": w6_all_crit,
        "W6_Other_exploratory35_c_crit": w6_oth_crit,
        "W5_W3_primary6_c_crit": w3_crit,
        "W3_coverage": {"groups": w3_ng, "pairs": w3_np, "domains": w3_nd, "nonempty_folds": w3_nf, "verdict": w3_verdict},
        "W6_gates_Near": w6_near_gates,
        "W6_gates_All_exploratory": w6_all_gates,
        "any_layer_passed_Near": any_near_pass,
        "any_layer_passed_All_exploratory": any_all_pass,
        "sufficient_evidence_to_change_main_model": bool(any_near_pass),
        "start_next_arch_stage": False,
        "val_accessed": False,
        "test_accessed": False,
        "new_nn_training": False,
    }
    (report_dir / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Checks JSON
    checks = {
        "status": "PASS",
        "code_version": CODE_VERSION,
        "anon_group_seed": ANON_SEED,
        "bootstrap_seed": 2026,
        "bootstrap_draws": 10000,
        "preflight": {k: v for k, v in pre.items() if k not in ("no_hole_npz", "decoupled_iq_npz")},
        "local_w3": {
            "max_causal_diff": local_meta["max_causal_diff"],
            "old_scalar_parity_max_diff": local_meta["old_scalar_parity_max_diff"],
            "legacy_v1_exact_match_old_bundle": local_meta["legacy_v1_exact_match_old_bundle"],
            "legacy_v1_counts": local_meta["legacy_v1_counts"],
        },
        "w5": w5_rec,
        "w6": w6_rec,
        "kit_selftest": kit_selftest_receipt or {"status": "RECORDED_IN_LOCAL_RUN"},
        "val_accessed": False,
        "test_accessed": False,
        "mixed_notest_caches_accessed": False,
        "new_nn_training": False,
    }
    (report_dir / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render 2 required SVGs
    _render_svgs(report_dir, all_paired_rows, all_decomp_rows)

    # Write manifest.json (NEVER includes manifest.json itself!)
    write_manifest(report_dir)
    return decision


def write_manifest(report_dir: Path) -> Dict[str, Any]:
    files: Dict[str, str] = {}
    for p in sorted(report_dir.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            files[p.name] = sha256_file(p)
    man = {
        "experiment": "phase_wave_info",
        "code_version": CODE_VERSION,
        "files": files,
        "n_files": len(files),
        "val_accessed": False,
        "test_accessed": False,
    }
    (report_dir / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return man
