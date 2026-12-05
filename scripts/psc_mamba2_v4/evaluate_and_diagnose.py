"""Source seal, target access gate, full trajectory/anchor/change evaluation, interventions I1-I7, Sec 9.8, and Gate A/B verdict."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import read, sha
from scripts.signal_only_4lodo_epo import metrics
from . import common as c
from .model import PSCMamba2V4Model, build_model, extract_model_inputs
from .observations import MODULATION_WEIGHT, CLOCK_CLIP_MAX, compute_observations_and_clock
from .preflight import _effective_rank


def seal_and_unlock_target() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Verify all 20 RTX A6000 fits, seal source selections, and open one-time target gate."""
    if not c.LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {c.LOCK_PATH}")
    lock = read(c.LOCK_PATH)
    lock_sha = sha(c.LOCK_PATH)

    units_seal: Dict[str, Any] = {}
    for u in lock["units"]:
        uname = u["name"]
        fdir = c.FITS_DIR / uname
        fpath = fdir / "fit.json"
        spath = fdir / "selected.pt"
        vpath = fdir / "source_validation.npz"
        if not (fpath.is_file() and spath.is_file() and vpath.is_file()):
            raise FileNotFoundError(f"Missing completed fit artifacts for {uname}")
        fit = read(fpath)
        if fit.get("status") != "COMPLETE":
            raise RuntimeError(f"Fit {uname} not COMPLETE")
        if int(fit.get("target_reads", -1)) != 0:
            raise RuntimeError(f"Fit {uname} has target_reads != 0")
        if fit.get("lock_sha256") != lock_sha:
            raise RuntimeError(f"Fit {uname} lock_sha256 mismatch")
        if fit.get("device_name") != lock["required_gpu_model"]:
            raise RuntimeError(f"Fit {uname} device mismatch: {fit.get('device_name')}")
        ckpt_sha = sha(spath)
        if ckpt_sha != fit["selected_checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint SHA mismatch for {uname}")
        units_seal[uname] = {
            "unit": u,
            "checkpoint_sha256": ckpt_sha,
            "fit_receipt_sha256": sha(fpath),
            "source_validation_sha256": sha(vpath),
            "selected_update": int(fit["selected_update"]),
            "total_updates": int(fit["total_updates"]),
            "best_val_point_MAPE": float(fit["best_val_point_MAPE"]),
            "best_val_macro_MAPE": float(fit["best_val_macro_MAPE"]),
            "train_seconds": float(fit["train_seconds"]),
            "peak_vram_mb": float(fit["peak_vram_mb"]),
            "device_name": str(fit["device_name"]),
            "parameters": int(fit["parameters"]),
        }

    seal = {
        "spec_version": c.SPEC_VERSION,
        "status": "ALL_20_SOURCE_SELECTIONS_SEALED",
        "lock_sha256": lock_sha,
        "pre_seal_target_reads": 0,
        "required_gpu_model": lock["required_gpu_model"],
        "units": units_seal,
    }
    seal_sha = c.write_strict_json_atomic(c.SEAL_PATH, seal)

    gate = {
        "spec_version": c.SPEC_VERSION,
        "status": "TARGET_ACCESS_UNLOCKED_ONCE",
        "lock_sha256": lock_sha,
        "source_seal_sha256": seal_sha,
        "historical_exposure_disclosure": "ISU_ILCC and MATR have prior development exposure; not claimed as first-time blind test.",
    }
    c.write_strict_json_atomic(c.TARGET_GATE_PATH, gate)
    return lock, seal, gate


@torch.no_grad()
def run_model_inference(
    model: PSCMamba2V4Model,
    pack: Mapping[str, np.ndarray],
    obs_pack: Mapping[str, np.ndarray] | None,
    device: torch.device,
    *,
    raw_override: np.ndarray | None = None,
    A_override: np.ndarray | None = None,
    m_rec_override: np.ndarray | None = None,
    m_bal_override: np.ndarray | None = None,
    delta_phys_override: np.ndarray | None = None,
    delta_override: np.ndarray | None = None,
    point_mask_override: np.ndarray | None = None,
    half_life_perm: torch.Tensor | None = None,
    head_state_mask: torch.Tensor | None = None,
    return_diagnostics: bool = False,
) -> Dict[str, Any]:
    model.eval()
    raw_arr = pack["raw"] if raw_override is None else raw_override
    pm_arr = pack["point_mask"] if point_mask_override is None else point_mask_override
    n = len(raw_arr)
    qr_t = torch.as_tensor(pack["query_records"], device=device)

    q_list, a_list, z0_list, rate_list, mean_list = [], [], [], [], []
    diag_list = []
    for st in range(0, n, c.MICROBATCH):
        en = min(st + c.MICROBATCH, n)
        inp: Dict[str, Any] = {
            "raw": torch.as_tensor(np.ascontiguousarray(raw_arr[st:en]), dtype=torch.float32, device=device),
            "point_mask": torch.as_tensor(np.ascontiguousarray(pm_arr[st:en]), dtype=torch.bool, device=device),
        }
        if model.arm != "M0":
            assert obs_pack is not None or A_override is not None
            A_src = obs_pack["A_k"] if A_override is None else A_override
            mr_src = obs_pack["m_rec"] if m_rec_override is None else m_rec_override
            mb_src = obs_pack["m_bal"] if m_bal_override is None else m_bal_override
            inp["A_k"] = torch.as_tensor(np.ascontiguousarray(A_src[st:en]), dtype=torch.float32, device=device)
            inp["m_rec"] = torch.as_tensor(np.ascontiguousarray(mr_src[st:en]), dtype=torch.bool, device=device)
            inp["m_bal"] = torch.as_tensor(np.ascontiguousarray(mb_src[st:en]), dtype=torch.bool, device=device)
            if model.arm == "M2-Physics":
                dp_src = obs_pack["Delta"] if delta_phys_override is None else delta_phys_override
                inp["delta_phys"] = torch.as_tensor(np.ascontiguousarray(dp_src[st:en]), dtype=torch.float32, device=device)
        if delta_override is not None:
            inp["delta_override"] = torch.as_tensor(np.ascontiguousarray(delta_override[st:en]), dtype=torch.float32, device=device)

        out = model(
            **inp,
            query_records=qr_t,
            cutoff=100,
            return_context=True,
            half_life_perm=half_life_perm,
            head_state_mask=head_state_mask,
            return_diagnostics=return_diagnostics,
        )
        q_list.append(out["queries"].float().cpu().numpy().astype(np.float64))
        a_list.append(out["anchor"].float().cpu().numpy().astype(np.float64))
        ctx = out["context"]
        z0_list.append(ctx["state"].float().cpu().numpy().astype(np.float64))
        rate_list.append(ctx["theta_f"][0].float().cpu().numpy().astype(np.float64))
        mean_list.append(ctx["theta_f"][1].float().cpu().numpy().astype(np.float64))
        if return_diagnostics:
            diag_list.append(ctx)

    q = np.concatenate(q_list, axis=0)
    a = np.concatenate(a_list, axis=0)
    z0 = np.concatenate(z0_list, axis=0)
    rate = np.concatenate(rate_list, axis=0)
    mean_v = np.concatenate(mean_list, axis=0)
    dense = metrics.dense_from_queries(q)

    # Analytical asymptote at tau -> inf: z(inf) = mean_v
    with torch.no_grad():
        z0_t = torch.as_tensor(z0, dtype=torch.float32, device=device)
        mv_t = torch.as_tensor(mean_v, dtype=torch.float32, device=device)
        anc_t = torch.as_tensor(a, dtype=torch.float32, device=device)
        enc_asymp = (anc_t + (model.decoder(mv_t).squeeze(-1) - model.decoder(z0_t).squeeze(-1))).cpu().numpy().astype(np.float64)
    nat_asymp = c.encode_to_native_soh(enc_asymp)

    res: Dict[str, Any] = {
        "queries": q,
        "anchor": a,
        "prediction": dense,
        "z0": z0,
        "flow_rate": rate,
        "flow_mean": mean_v,
        "asymp_soh_native": nat_asymp,
    }
    if return_diagnostics:
        res["diag_batches"] = diag_list
    return res


def compute_detailed_cell_metrics(
    dense_enc: np.ndarray,
    anchor_enc: np.ndarray,
    pack: Mapping[str, np.ndarray],
    *,
    mask_override: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute exact native per-cell Full, Anchor, Change, Cross-Term, and Oracle-Anchor metrics."""
    n = len(pack["ids"])
    nat_p = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * dense_enc.astype(np.float32)).astype(np.float64)
    nat_y = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * pack["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * anchor_enc.astype(np.float32)).astype(np.float64)
    a_true = (np.float32(c.NATIVE_SOH_OFFSET) + np.float32(c.NATIVE_SOH_SCALE) * pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    a_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)

    cycles = np.arange(1, 5001, dtype=np.float64)
    base_m = np.asarray(pack["score_mask"], dtype=bool) & (cycles[None, :] >= 101) & np.isfinite(nat_y) & (nat_y > 0.01)
    if mask_override is not None:
        base_m = base_m & mask_override

    cell_rows: List[Dict[str, Any]] = []
    max_id_err = 0.0
    for i in range(n):
        m = base_m[i]
        if not m.any():
            continue
        pi = nat_p[i, m]
        yi = nat_y[i, m]
        ei = pi - yi
        full_mape = float(100.0 * np.mean(np.abs(ei) / yi))
        full_mae = float(np.mean(np.abs(ei)))
        full_rmse = float(np.sqrt(np.mean(ei * ei)))
        full_mse = float(np.mean(ei * ei))

        has_av = bool(a_valid[i])
        if has_av:
            ea = float(a_hat[i] - a_true[i])
            ec = (pi - a_hat[i]) - (yi - a_true[i])
            anc_mae = abs(ea)
            anc_bias = ea
            anc_mse = ea * ea
            chg_mae = float(np.mean(np.abs(ec)))
            chg_bias = float(np.mean(ec))
            chg_mse = float(np.mean(ec * ec))
            cross = float(2.0 * ea * chg_bias)
            id_err = abs(full_mse - (anc_mse + chg_mse + cross))
            max_id_err = max(max_id_err, id_err)
            pred_ora = a_true[i] + (pi - a_hat[i])
            ora_mape = float(100.0 * np.mean(np.abs(pred_ora - yi) / yi))
            ora_mae = float(np.mean(np.abs(pred_ora - yi)))
            ora_mse = float(np.mean((pred_ora - yi) ** 2))
        else:
            anc_mae = anc_bias = anc_mse = float("nan")
            chg_mae = chg_bias = chg_mse = cross = float("nan")
            ora_mape = ora_mae = ora_mse = float("nan")

        cell_rows.append(
            {
                "cell_idx": i,
                "battery_id": str(pack["ids"][i]),
                "domain": str(pack["domains"][i]),
                "points": int(m.sum()),
                "anchor_valid": has_av,
                "a_true": float(a_true[i]) if has_av else float("nan"),
                "a_hat": float(a_hat[i]),
                "full_MAPE": full_mape,
                "full_MAE": full_mae,
                "full_RMSE": full_rmse,
                "full_MSE": full_mse,
                "anchor_MAE": anc_mae,
                "anchor_Bias": anc_bias,
                "anchor_MSE": anc_mse,
                "change_MAE": chg_mae,
                "change_Bias": chg_bias,
                "change_MSE": chg_mse,
                "cross_term": cross,
                "oracle_MAPE": ora_mape,
                "oracle_MAE": ora_mae,
                "oracle_MSE": ora_mse,
            }
        )

    def _agg(rows: Sequence[Dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in rows if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    av_rows = [r for r in cell_rows if r["anchor_valid"]]
    tot_pts = sum(r["points"] for r in cell_rows)
    point_mape = float(sum(r["full_MAPE"] * r["points"] for r in cell_rows) / max(tot_pts, 1)) if cell_rows else float("nan")

    return {
        "cell_rows": cell_rows,
        "cells": len(cell_rows),
        "anchor_valid_cells": len(av_rows),
        "points": int(tot_pts),
        "max_identity_err": max_id_err,
        "macro_full_MAPE": _agg(cell_rows, "full_MAPE"),
        "point_full_MAPE": point_mape,
        "macro_full_MAE": _agg(cell_rows, "full_MAE"),
        "macro_full_RMSE": _agg(cell_rows, "full_RMSE"),
        "macro_full_MSE": _agg(cell_rows, "full_MSE"),
        "av_full_MAPE": _agg(av_rows, "full_MAPE"),
        "av_full_MSE": _agg(av_rows, "full_MSE"),
        "anchor_MAE": _agg(av_rows, "anchor_MAE"),
        "anchor_MSE": _agg(av_rows, "anchor_MSE"),
        "anchor_Bias": _agg(av_rows, "anchor_Bias"),
        "change_MAE": _agg(av_rows, "change_MAE"),
        "change_MSE": _agg(av_rows, "change_MSE"),
        "change_Bias": _agg(av_rows, "change_Bias"),
        "cross_term": _agg(av_rows, "cross_term"),
        "oracle_MAPE": _agg(av_rows, "oracle_MAPE"),
        "oracle_MAE": _agg(av_rows, "oracle_MAE"),
        "oracle_MSE": _agg(av_rows, "oracle_MSE"),
    }


def _waterfill_exposure_scale(delta_vec: np.ndarray, m_rel: np.ndarray, target_tau: float) -> Tuple[np.ndarray, bool]:
    """Scale nonnegative reliable entries within [0, 3] to match target_tau; return (scaled, exact_match)."""
    if not m_rel.any():
        return delta_vec.copy(), True
    d = np.where(m_rel, np.maximum(delta_vec, 0.0), 0.0)
    cap = 3.0 * float(m_rel.sum())
    if target_tau <= 0.0:
        return np.zeros_like(d), True
    if target_tau >= cap - 1e-6:
        out = np.where(m_rel, 3.0, 0.0)
        return out, bool(abs(float(out.sum()) - target_tau) <= 1e-4)
    if float(d.sum()) <= 1e-12:
        u = target_tau / float(m_rel.sum())
        out = np.where(m_rel, min(3.0, u), 0.0)
        return out, True
    # Binary search alpha in [0, 1e6]
    lo, hi = 0.0, 100.0
    while float(np.minimum(3.0, hi * d[m_rel]).sum()) < target_tau and hi < 1e8:
        hi *= 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        s = float(np.minimum(3.0, mid * d[m_rel]).sum())
        if s < target_tau:
            lo = mid
        else:
            hi = mid
    out = np.where(m_rel, np.minimum(3.0, 0.5 * (lo + hi) * d), 0.0)
    exact = abs(float(out.sum()) - target_tau) <= 1e-3
    return out, exact


def _infer_fold_raw_scaler(train_pack: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Recover exact fold source-train affine scaler (mean, scale) from frozen train raw & physical."""
    pm = train_pack["point_mask"]
    phys = train_pack["physical"][pm].astype(np.float64)
    raw = train_pack["raw"][pm].astype(np.float64)
    mean = np.zeros(3, dtype=np.float64)
    scale = np.zeros(3, dtype=np.float64)
    for ch in range(3):
        # raw = (phys - mean) / scale  => phys = scale * raw + mean
        A = np.column_stack([raw[:, ch], np.ones(len(raw))])
        s, m = np.linalg.lstsq(A, phys[:, ch], rcond=None)[0]
        scale[ch] = float(s)
        mean[ch] = float(m)
    recon = ((phys - mean) / scale).astype(np.float32)
    diff = float(np.max(np.abs(recon - train_pack["raw"][pm])))
    if diff > 1e-5:
        raise RuntimeError(f"Scaler recovery error too high: {diff}")
    return mean, scale


def main() -> None:
    print("[Eval] Step 1: Sealing all 20 source fits and opening target gate...", flush=True)
    lock, seal, _ = seal_and_unlock_target()
    scorer_sha = sha(c.ROOT / "scripts/signal_only_4lodo_epo/metrics.py")
    if scorer_sha != c.EXPECTED_SCORER_SHA256:
        raise RuntimeError(f"Scorer SHA mismatch: {scorer_sha} != {c.EXPECTED_SCORER_SHA256}")

    device = c.get_device()
    c.configure_fp32_determinism(device)
    c.PRED_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen target packs & source-calibrated target observation caches (POST SEAL ONLY!)
    target_packs: Dict[str, Dict[str, np.ndarray]] = {}
    target_obs: Dict[str, Dict[str, np.ndarray]] = {}
    fold_scalers: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    fold_raw_scalers: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    val_packs: Dict[str, Dict[str, np.ndarray]] = {}
    val_obs: Dict[str, Dict[str, np.ndarray]] = {}

    for fold in c.FOLDS:
        scales = read(c.OBS_CACHE_DIR / f"{fold}_scales.json")
        fold_scalers[fold] = scales
        tr_pack = c.load_fold_pack(fold, "train", allow_target=False)
        fold_raw_scalers[fold] = _infer_fold_raw_scaler(tr_pack)
        del tr_pack

        vp = c.load_fold_pack(fold, "val", allow_target=False)
        val_packs[fold] = vp
        with np.load(c.OBS_CACHE_DIR / f"{fold}_val_obs.npz", allow_pickle=False) as zf:
            val_obs[fold] = {k: zf[k] for k in zf.files}

        tp = c.load_fold_pack(fold, "test", allow_target=True)
        target_packs[fold] = tp
        to = compute_observations_and_clock(tp["physical"], tp["point_mask"], scales, cutoff=100)
        c.atomic_npz_save(c.OBS_CACHE_DIR / f"{fold}_test_obs.npz", **to)
        target_obs[fold] = to

    # Evaluate all 20 checkpoints on target + source-val replay + collect rows
    unit_metrics: Dict[str, Dict[str, Any]] = {}
    main_rows: List[Dict[str, Any]] = []
    per_cell_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    head_rows_eval: List[Dict[str, Any]] = []
    clock_rows_all: List[Dict[str, Any]] = []
    mech_rows: List[Dict[str, Any]] = []
    replay_audit: Dict[str, Any] = {}

    cycles = np.arange(1, 5001, dtype=np.int64)
    isu_qgrid = np.asarray(target_packs["ISU_ILCC"]["query_records"], dtype=np.int64)
    isu_sparse_mask = np.zeros((1, 5000), dtype=bool)
    for q in isu_qgrid:
        if q > c.ISU_SPARSE_SUPPORT_MAX:
            isu_sparse_mask[0, q - 1] = True

    print("[Eval] Step 2: Running single-pass target inference, independent replay & decompositions (20 units)...", flush=True)
    for uname, useal in seal["units"].items():
        u = useal["unit"]
        fold, arm, seed = u["fold"], u["arm"], int(u["seed"])
        model, _ = build_model(arm=arm, seed=seed)
        ckpt = torch.load(c.FITS_DIR / uname / "selected.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        model = model.to(device)

        tp = target_packs[fold]
        to = target_obs[fold]
        res = run_model_inference(model, tp, to if arm != "M0" else None, device, return_diagnostics=(arm != "M0"))
        c.atomic_npz_save(
            c.PRED_DIR / f"{uname}_target.npz",
            queries=res["queries"],
            anchor=res["anchor"],
            prediction=res["prediction"],
            z0=res["z0"],
            flow_rate=res["flow_rate"],
            flow_mean=res["flow_mean"],
            asymp_soh_native=res["asymp_soh_native"],
        )

        # Independent scorer replay verification
        rep_scores, _ = metrics.score(res["prediction"], tp["target_encoded"], tp["score_mask"], tp["domains"], tp["ids"])
        m_full = compute_detailed_cell_metrics(res["prediction"], res["anchor"], tp)
        replay_diff = abs(float(rep_scores["full"]["MAPE"]) - m_full["macro_full_MAPE"])
        replay_audit[uname] = {
            "replay_macro_MAPE": float(rep_scores["full"]["MAPE"]),
            "detail_macro_MAPE": float(m_full["macro_full_MAPE"]),
            "abs_diff": replay_diff,
            "max_mse_identity_err": float(m_full["max_identity_err"]),
            "cross_hardware_replay": "trained_on_RTX_A6000_eval_on_" + torch.cuda.get_device_name(device),
        }

        # Window metrics & ISU outside-support
        win_res: Dict[str, Any] = {}
        for wname, (lo, hi) in metrics.WINDOWS.items():
            wm = (cycles[None, :] >= lo) & (cycles[None, :] <= hi)
            win_res[wname] = compute_detailed_cell_metrics(res["prediction"], res["anchor"], tp, mask_override=wm)

        out_res: Dict[str, Any] = {}
        if fold == "ISU_ILCC":
            out_res["dense_gt3187"] = compute_detailed_cell_metrics(
                res["prediction"], res["anchor"], tp, mask_override=(cycles[None, :] > c.ISU_SPARSE_SUPPORT_MAX)
            )
            out_res["dense_gt3197"] = compute_detailed_cell_metrics(
                res["prediction"], res["anchor"], tp, mask_override=(cycles[None, :] > c.ISU_DENSE_SUPPORT_MAX)
            )
            out_res["sparse_gt3187"] = compute_detailed_cell_metrics(
                res["prediction"], res["anchor"], tp, mask_override=isu_sparse_mask
            )

        # Unit record in unit_metrics
        unit_metrics[uname] = {
            "unit": u,
            "seal": useal,
            "full": m_full,
            "windows": win_res,
            "outside": out_res,
            "pred": res,
        }

        # Collect per-cell rows
        outside_map = {r["battery_id"]: r["full_MAPE"] for r in out_res["dense_gt3187"]["cell_rows"]} if fold == "ISU_ILCC" else {}
        for r in m_full["cell_rows"]:
            ci = r["cell_idx"]
            per_cell_rows.append(
                {
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "battery_id": r["battery_id"],
                    "domain": r["domain"],
                    "points": r["points"],
                    "anchor_valid": r["anchor_valid"],
                    "a_true": r["a_true"],
                    "a_hat": r["a_hat"],
                    "full_MAPE": r["full_MAPE"],
                    "full_MAE": r["full_MAE"],
                    "full_RMSE": r["full_RMSE"],
                    "anchor_MAE": r["anchor_MAE"],
                    "anchor_Bias": r["anchor_Bias"],
                    "anchor_MSE": r["anchor_MSE"],
                    "change_MAE": r["change_MAE"],
                    "change_Bias": r["change_Bias"],
                    "change_MSE": r["change_MSE"],
                    "cross_term": r["cross_term"],
                    "oracle_MAPE": r["oracle_MAPE"],
                    "outside_dense_gt3187_MAPE": outside_map.get(r["battery_id"], float("nan")),
                    "z0_norm": float(np.linalg.norm(res["z0"][ci])),
                    "flow_rate_mean": float(np.mean(res["flow_rate"][ci])),
                    "flow_rate_min": float(np.max(res["flow_rate"][ci])),  # rate is negative! max() is slowest decay magnitude
                    "flow_mean_norm": float(np.linalg.norm(res["flow_mean"][ci])),
                    "asymp_soh_native": float(res["asymp_soh_native"][ci]),
                }
            )

        # Collect target head diagnostics for trained M1-G / M2-*
        if arm != "M0" and "diag_batches" in res:
            for li in (0, 1):
                for h in range(8):
                    H_finals = []
                    ssm_ns, d_ns, w_ns = [], [], []
                    for db in res["diag_batches"]:
                        bd = db["block_diags"][li]
                        v_b = db["valid"]
                        H_finals.append(bd["states"][:, -1, h].reshape(len(v_b), -1).cpu().numpy())
                        ssm_ns.append(float(bd["y_ssm"][:, :, h, :][v_b].norm(dim=-1).mean().item()))
                        d_ns.append(float(bd["y_D"][:, :, h, :][v_b].norm(dim=-1).mean().item()))
                        t_b = db["delta_used"].sum(dim=1) if db["delta_used"] is not None else bd["delta"].sum(dim=1)[:, h]
                        if t_b.ndim == 2:
                            t_b = t_b[:, h]
                        w_ns.append(float((1.0 - torch.exp(-bd["lam"][h] * t_b)).mean().item()))
                    hv = np.concatenate(H_finals, axis=0)
                    sh_r, pr_r = _effective_rank(hv)
                    ssm_m = float(np.mean(ssm_ns))
                    d_m = float(np.mean(d_ns))
                    head_rows_eval.append(
                        {
                            "phase": "trained_target",
                            "fold": fold,
                            "arm": arm,
                            "seed": seed,
                            "layer": li,
                            "head": h,
                            "half_life": float(c.HALF_LIVES[h]) if arm.startswith("M2") else float("nan"),
                            "state_norm_mean": float(np.linalg.norm(hv, axis=1).mean()),
                            "theo_cum_write_weight": float(np.mean(w_ns)),
                            "ssm_out_norm": ssm_m,
                            "d_skip_norm": d_m,
                            "ssm_out_share": ssm_m / max(ssm_m + d_m, 1e-12),
                            "out_proj_head_grad_norm": float("nan"),
                            "eff_rank_shannon": sh_r,
                            "eff_rank_pr": pr_r,
                            "cross_cell_state_std": float(hv.std(axis=0).mean()),
                            "within_cell_state_std": float("nan"),
                        }
                    )

        # Source-val subgroup evaluation (Section 9.7)
        vp = val_packs[fold]
        vo = val_obs[fold]
        sv_npz = np.load(c.FITS_DIR / uname / "source_validation.npz", allow_pickle=False)
        sv_dense = sv_npz["prediction"]
        sv_anc = sv_npz["learned_anchor"]
        a_nat_v = c.encode_to_native_soh(vp["anchor_label_encoded"].astype(np.float64))
        a_ok_v = vp["anchor_capacity_state"] == 1
        doms_v = vp["domains"].astype(str)
        sg_masks = {
            "ALL_val": np.ones(len(doms_v), dtype=bool),
            "significant_early_decay_lt0_96": a_ok_v & (a_nat_v < 0.96),
            "plateau_0_96_to_1_02": a_ok_v & (a_nat_v >= 0.96) & (a_nat_v <= 1.02),
            "capacity_recovery_gt1_02": a_ok_v & (a_nat_v > 1.02),
            "RWTH_val": doms_v == "RWTH",
        }
        for sg_name, sg_c in sg_masks.items():
            sg_m = np.broadcast_to(sg_c[:, None], (len(doms_v), 5000))
            sg_met = compute_detailed_cell_metrics(sv_dense, sv_anc, vp, mask_override=sg_m)
            decomp_rows.append(
                {
                    "scope": "source_val_subgroup",
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "subgroup_or_window": sg_name,
                    "cells": sg_met["cells"],
                    "sample_sufficient_N10": sg_met["cells"] >= 10,
                    "anchor_valid_cells": sg_met["anchor_valid_cells"],
                    "points": sg_met["points"],
                    "full_MAPE": sg_met["macro_full_MAPE"],
                    "full_MSE": sg_met["av_full_MSE"],
                    "anchor_MAE": sg_met["anchor_MAE"],
                    "anchor_Bias": sg_met["anchor_Bias"],
                    "anchor_MSE": sg_met["anchor_MSE"],
                    "change_MAE": sg_met["change_MAE"],
                    "change_Bias": sg_met["change_Bias"],
                    "change_MSE": sg_met["change_MSE"],
                    "cross_term": sg_met["cross_term"],
                    "oracle_MAPE": sg_met["oracle_MAPE"],
                    "max_identity_err": sg_met["max_identity_err"],
                }
            )

        # Target window & outside decomposition rows
        for wname in c.WINDOWS_ORDER:
            wm = win_res[wname]
            decomp_rows.append(
                {
                    "scope": "target_window",
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "subgroup_or_window": wname,
                    "cells": wm["cells"],
                    "sample_sufficient_N10": wm["cells"] >= 10,
                    "anchor_valid_cells": wm["anchor_valid_cells"],
                    "points": wm["points"],
                    "full_MAPE": wm["macro_full_MAPE"],
                    "full_MSE": wm["av_full_MSE"],
                    "anchor_MAE": wm["anchor_MAE"],
                    "anchor_Bias": wm["anchor_Bias"],
                    "anchor_MSE": wm["anchor_MSE"],
                    "change_MAE": wm["change_MAE"],
                    "change_Bias": wm["change_Bias"],
                    "change_MSE": wm["change_MSE"],
                    "cross_term": wm["cross_term"],
                    "oracle_MAPE": wm["oracle_MAPE"],
                    "max_identity_err": wm["max_identity_err"],
                }
            )
        for oname, om in out_res.items():
            decomp_rows.append(
                {
                    "scope": "target_isu_outside",
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "subgroup_or_window": oname,
                    "cells": om["cells"],
                    "sample_sufficient_N10": om["cells"] >= 10,
                    "anchor_valid_cells": om["anchor_valid_cells"],
                    "points": om["points"],
                    "full_MAPE": om["macro_full_MAPE"],
                    "full_MSE": om["av_full_MSE"],
                    "anchor_MAE": om["anchor_MAE"],
                    "anchor_Bias": om["anchor_Bias"],
                    "anchor_MSE": om["anchor_MSE"],
                    "change_MAE": om["change_MAE"],
                    "change_Bias": om["change_Bias"],
                    "change_MSE": om["change_MSE"],
                    "cross_term": om["cross_term"],
                    "oracle_MAPE": om["oracle_MAPE"],
                    "max_identity_err": om["max_identity_err"],
                }
            )

        # Main table row (per unit)
        main_rows.append(
            {
                "row_type": "unit",
                "fold": fold,
                "arm": arm,
                "seed": str(seed),
                "cells": m_full["cells"],
                "anchor_valid_cells": m_full["anchor_valid_cells"],
                "points": m_full["points"],
                "source_val_point_MAPE": useal["best_val_point_MAPE"],
                "source_val_macro_MAPE": useal["best_val_macro_MAPE"],
                "full_macro_MAPE": m_full["macro_full_MAPE"],
                "full_point_MAPE": m_full["point_full_MAPE"],
                "full_MAE": m_full["macro_full_MAE"],
                "full_RMSE": m_full["macro_full_RMSE"],
                "anchor_MAE": m_full["anchor_MAE"],
                "anchor_Bias": m_full["anchor_Bias"],
                "anchor_MSE": m_full["anchor_MSE"],
                "change_MAE": m_full["change_MAE"],
                "change_Bias": m_full["change_Bias"],
                "change_MSE": m_full["change_MSE"],
                "cross_term": m_full["cross_term"],
                "oracle_MAPE": m_full["oracle_MAPE"],
                "near_MAPE": win_res["near"]["macro_full_MAPE"],
                "mid_MAPE": win_res["mid"]["macro_full_MAPE"],
                "far800_MAPE": win_res["far800"]["macro_full_MAPE"],
                "far1000_MAPE": win_res["far1000"]["macro_full_MAPE"],
                "tail_MAPE": win_res["tail"]["macro_full_MAPE"],
                "isu_dense_gt3187_MAPE": out_res["dense_gt3187"]["macro_full_MAPE"] if fold == "ISU_ILCC" else float("nan"),
                "isu_dense_gt3187_cMAE": out_res["dense_gt3187"]["change_MAE"] if fold == "ISU_ILCC" else float("nan"),
                "isu_sparse_gt3187_MAPE": out_res["sparse_gt3187"]["macro_full_MAPE"] if fold == "ISU_ILCC" else float("nan"),
                "params": useal["parameters"],
                "selected_update": useal["selected_update"],
                "train_seconds": useal["train_seconds"],
                "peak_vram_mb": useal["peak_vram_mb"],
                "device_name": useal["device_name"],
            }
        )

    # Compute 2-seed per-fold averages & 2-domain x 2-seed equal-weight averages in main_rows
    num_keys = [
        "source_val_point_MAPE", "source_val_macro_MAPE", "full_macro_MAPE", "full_point_MAPE",
        "full_MAE", "full_RMSE", "anchor_MAE", "anchor_Bias", "anchor_MSE", "change_MAE",
        "change_Bias", "change_MSE", "cross_term", "oracle_MAPE", "near_MAPE", "mid_MAPE",
        "far800_MAPE", "far1000_MAPE", "tail_MAPE", "isu_dense_gt3187_MAPE",
        "isu_dense_gt3187_cMAE", "isu_sparse_gt3187_MAPE", "train_seconds", "peak_vram_mb",
    ]
    unit_list_rows = list(main_rows)
    for arm in c.ARMS:
        for fold in c.FOLDS:
            sub = [r for r in unit_list_rows if r["arm"] == arm and r["fold"] == fold]
            agg = {
                "row_type": "fold_2seed_mean",
                "fold": fold,
                "arm": arm,
                "seed": "2seed_mean",
                "cells": sub[0]["cells"],
                "anchor_valid_cells": sub[0]["anchor_valid_cells"],
                "points": sub[0]["points"],
                "params": sub[0]["params"],
                "selected_update": int(round(np.mean([x["selected_update"] for x in sub]))),
                "device_name": sub[0]["device_name"],
            }
            for k in num_keys:
                vals = [x[k] for x in sub if np.isfinite(x[k])]
                agg[k] = float(np.mean(vals)) if vals else float("nan")
            main_rows.append(agg)

        all_sub = [r for r in unit_list_rows if r["arm"] == arm]
        agg2 = {
            "row_type": "two_domain_equal_mean",
            "fold": "ALL_2DOM",
            "arm": arm,
            "seed": "2dom_2seed_mean",
            "cells": sum(x["cells"] for x in all_sub if x["seed"] == "2024"),
            "anchor_valid_cells": sum(x["anchor_valid_cells"] for x in all_sub if x["seed"] == "2024"),
            "points": sum(x["points"] for x in all_sub if x["seed"] == "2024"),
            "params": all_sub[0]["params"],
            "selected_update": int(round(np.mean([x["selected_update"] for x in all_sub]))),
            "device_name": all_sub[0]["device_name"],
        }
        for k in num_keys:
            vals = [x[k] for x in all_sub if np.isfinite(x[k])]
            agg2[k] = float(np.mean(vals)) if vals else float("nan")
        main_rows.append(agg2)

    # -----------------------------------------------------------------------
    # Step 3: Append target clock stats + M2-Learned clock stats to clock_statistics
    # -----------------------------------------------------------------------
    import csv as _csv
    with (c.REPORTS_DIR / "PSC_V4_CLOCK_STATISTICS.csv").open("r", encoding="utf-8") as f:
        existing_clock = list(_csv.DictReader(f))
    clock_rows_all.extend(existing_clock)
    for fold in c.FOLDS:
        to = target_obs[fold]
        tp = target_packs[fold]
        m_rec = to["m_rec"]
        d_vals = to["Delta_fp64"][m_rec]
        tau100 = to["tau"][:, -1]
        cell_stds = [float(to["Delta_fp64"][i, m_rec[i]].std()) for i in range(len(tp["raw"])) if m_rec[i].sum() >= 2]
        cell_cvs = [float(to["Delta_fp64"][i, m_rec[i]].std() / max(to["Delta_fp64"][i, m_rec[i]].mean(), 1e-12)) for i in range(len(tp["raw"])) if m_rec[i].sum() >= 2]
        clock_rows_all.append(
            {
                "split": "target_physics",
                "fold": fold,
                "role": "test",
                "domain": fold,
                "n_cells": len(tp["raw"]),
                "qref_valid_rate": float(to["qref_valid"].mean()),
                "qref_median": float(np.median(to["Q_ref"][to["qref_valid"]])) if to["qref_valid"].any() else float("nan"),
                "ell_bal_median": float(np.median(to["ell_bal"][to["m_bal"]])),
                "r_valid_rate": float(to["m_I"].sum() / max(int(to["m_dir"].sum()), 1)),
                "r_median_h_inv": float(np.median(to["r"][to["m_I"]])),
                "d_valid_rate": float(to["m_V"].sum() / max(int(to["m_dir"].sum()), 1)),
                "d_median_V": float(np.median(to["d"][to["m_V"]])),
                "delta_mean": float(d_vals.mean()),
                "delta_median": float(np.median(d_vals)),
                "delta_p10": float(np.percentile(d_vals, 10)),
                "delta_p90": float(np.percentile(d_vals, 90)),
                "clip3_rate": float((d_vals >= 3.0 - 1e-9).mean()),
                "fallback_rate": float(to["fallback_flag"][m_rec].mean()),
                "tau100_mean": float(tau100.mean()),
                "tau100_median": float(np.median(tau100)),
                "tau100_p10": float(np.percentile(tau100, 10)),
                "tau100_p90": float(np.percentile(tau100, 90)),
                "within_cell_delta_std_mean": float(np.mean(cell_stds)),
                "within_cell_delta_cv_mean": float(np.mean(cell_cvs)),
            }
        )

    # Append trained head diagnostics to existing preflight head diagnostics
    with (c.REPORTS_DIR / "PSC_V4_HEAD_DIAGNOSTICS.csv").open("r", encoding="utf-8") as f:
        existing_head = list(_csv.DictReader(f))
    all_head_rows = existing_head + head_rows_eval

    # -----------------------------------------------------------------------
    # Step 4: Frozen Interventions I1-I7 & Section 9.8 on M2-Physics (4 units)
    # -----------------------------------------------------------------------
    print("[Eval] Step 3: Running Frozen Interventions I1-I7 & Section 9.8 Scale Counterfactual...", flush=True)
    for fold in c.FOLDS:
        tp = target_packs[fold]
        to = target_obs[fold]
        scales = fold_scalers[fold]
        raw_mean, raw_scale = fold_raw_scalers[fold]
        s_r = float(scales["s_r"])
        s_d = float(scales["s_d"])
        s_p = float(scales["s_p"])
        m_rec = to["m_rec"]
        m_bal = to["m_bal"]
        m_dir = to["m_dir"]
        reliable = m_rec & m_bal
        ell = to["ell"].astype(np.float64)
        R_t = to["R_tilde"].astype(np.float64)
        D_t = to["D_tilde"].astype(np.float64)
        Delta_orig = to["Delta_fp64"]
        tau_orig = Delta_orig.sum(axis=1)

        # Dual-phase subset mask on target cells for I7
        both_dir_rec = m_dir[..., 0] & m_dir[..., 1] & (Delta_orig > 0.0)
        dual_cell_mask = both_dir_rec.any(axis=1)

        for seed in c.SEEDS:
            uname = f"{fold}__M2-Physics__{seed}"
            model_p, _ = build_model(arm="M2-Physics", seed=seed)
            ckpt = torch.load(c.FITS_DIR / uname / "selected.pt", map_location="cpu", weights_only=False)
            model_p.load_state_dict(ckpt["model"], strict=True)
            model_p = model_p.to(device)
            base_full = unit_metrics[uname]["full"]

            def _record_mech(name_i: str, res_i: Dict[str, Any], *, mask_cells: np.ndarray | None = None, note: str = "") -> None:
                m_ov = np.broadcast_to(mask_cells[:, None], (len(tp["raw"]), 5000)) if mask_cells is not None else None
                mi = compute_detailed_cell_metrics(res_i["prediction"], res_i["anchor"], tp, mask_override=m_ov)
                base_ref = base_full if mask_cells is None else compute_detailed_cell_metrics(
                    unit_metrics[uname]["pred"]["prediction"], unit_metrics[uname]["pred"]["anchor"], tp, mask_override=m_ov
                )
                d_pred = float(np.mean(np.abs(res_i["prediction"] - unit_metrics[uname]["pred"]["prediction"])))
                d_anc = float(np.mean(np.abs(res_i["anchor"] - unit_metrics[uname]["pred"]["anchor"])))
                mech_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "arm": "M2-Physics",
                        "intervention": name_i,
                        "cells": mi["cells"],
                        "full_macro_MAPE": mi["macro_full_MAPE"],
                        "delta_MAPE_vs_base_pp": mi["macro_full_MAPE"] - base_ref["macro_full_MAPE"],
                        "anchor_MAE": mi["anchor_MAE"],
                        "change_MAE": mi["change_MAE"],
                        "delta_cMAE_vs_base": mi["change_MAE"] - base_ref["change_MAE"],
                        "change_MSE": mi["change_MSE"],
                        "mean_abs_pred_shift": d_pred,
                        "mean_abs_anchor_shift": d_anc,
                        "note": note,
                    }
                )

            # I1: constant unit clock (Delta=1 on m_rec, 0 elsewhere)
            d_i1 = np.where(m_rec, 1.0, 0.0).astype(np.float32)
            _record_mech("I1_const_unit_clock", run_model_inference(model_p, tp, to, device, delta_override=d_i1))

            # I2: 5-seed cumulative-exposure-preserving permutation within reliable records
            i2_res_list = []
            for p_seed in (101, 202, 303, 404, 505):
                rng = np.random.default_rng(p_seed)
                d_i2 = Delta_orig.copy()
                for ci in range(len(tp["raw"])):
                    rel_idx = np.flatnonzero(reliable[ci])
                    if len(rel_idx) > 1:
                        vals = d_i2[ci, rel_idx].copy()
                        rng.shuffle(vals)
                        d_i2[ci, rel_idx] = vals
                ri2 = run_model_inference(model_p, tp, to, device, delta_override=d_i2.astype(np.float32))
                _record_mech(f"I2_perm_seed{p_seed}", ri2)
                i2_res_list.append(ri2)

            # I3: cell mean clock preserving cumulative exposure
            d_i3 = Delta_orig.copy()
            for ci in range(len(tp["raw"])):
                rel_idx = np.flatnonzero(reliable[ci])
                if len(rel_idx) > 0:
                    d_i3[ci, rel_idx] = float(d_i3[ci, rel_idx].mean())
            _record_mech("I3_cell_mean_clock", run_model_inference(model_p, tp, to, device, delta_override=d_i3.astype(np.float32)))

            # I4: swap fast & slow half-lives
            perm_hl = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.long, device=device)
            _record_mech("I4_swap_fast_slow", run_model_inference(model_p, tp, to, device, half_life_perm=perm_hl))

            # I5: mask fast / slow heads
            m_keep_slow = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float32, device=device)
            m_keep_fast = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32, device=device)
            _record_mech("I5_mask_fast_keep_slow", run_model_inference(model_p, tp, to, device, head_state_mask=m_keep_slow))
            _record_mech("I5_mask_slow_keep_fast", run_model_inference(model_p, tp, to, device, head_state_mask=m_keep_fast))

            # I6: physical modulation removal (R_tilde -> 0.5, D_tilde -> 0.5, both -> 0.5), direct & tau-matched
            for mode6, ru, du in [
                ("no_current", np.full_like(R_t, 0.5), D_t),
                ("no_vdrift", R_t, np.full_like(D_t, 0.5)),
                ("no_both", np.full_like(R_t, 0.5), np.full_like(D_t, 0.5)),
            ]:
                pb6 = ell * (1.0 + MODULATION_WEIGHT * ru + MODULATION_WEIGHT * du)
                n_dir = to["n_dir"]
                prec6 = np.where(n_dir > 0, (m_dir * pb6).sum(-1) / np.maximum(n_dir, 1), 0.0)
                d_dir6 = np.where(~m_rec, 0.0, np.where(n_dir > 0, np.minimum(CLOCK_CLIP_MAX, prec6 / s_p), 1.0))
                _record_mech(f"I6_{mode6}_direct", run_model_inference(model_p, tp, to, device, delta_override=d_dir6.astype(np.float32)))

                d_mat6 = d_dir6.copy()
                exacts = 0
                for ci in range(len(tp["raw"])):
                    rel_c = reliable[ci]
                    fb_sum = float(d_dir6[ci, m_rec[ci] & (~rel_c)].sum())
                    targ_rel_tau = max(0.0, float(tau_orig[ci]) - fb_sum)
                    scaled_ci, ex_b = _waterfill_exposure_scale(d_dir6[ci], rel_c, targ_rel_tau)
                    d_mat6[ci, rel_c] = scaled_ci[rel_c]
                    exacts += int(ex_b)
                _record_mech(
                    f"I6_{mode6}_tau_matched",
                    run_model_inference(model_p, tp, to, device, delta_override=d_mat6.astype(np.float32)),
                    note=f"exact_tau_match_cells={exacts}/{len(tp['raw'])}",
                )

            # I7: target counterfactual single-phase deletion on dual cells
            if dual_cell_mask.any():
                for dmode, del_ph in [("dis_only", 0), ("chg_only", 1)]:
                    pm_del = tp["point_mask"].copy()
                    pm_del[:, :, del_ph, :] = False
                    obs_del = compute_observations_and_clock(tp["physical"], pm_del, scales, cutoff=100)
                    # Case 1: clock-only recomputation (keep original VIQ content and A_k, update Delta only)
                    r_i7_clk = run_model_inference(model_p, tp, to, device, delta_override=obs_del["Delta"])
                    _record_mech(f"I7_{dmode}_clock_only", r_i7_clk, mask_cells=dual_cell_mask)
                    # Case 2: full input & observation recomputation
                    raw_del = np.where(pm_del[..., None], tp["raw"], np.float32(0.0))
                    r_i7_full = run_model_inference(
                        model_p, tp, obs_del, device, raw_override=raw_del, point_mask_override=pm_del
                    )
                    _record_mech(f"I7_{dmode}_full_recompute", r_i7_full, mask_cells=dual_cell_mask)

            # Section 9.8: Absolute physical scale counterfactual (I' = c*I, Q' = c*Q) comparing M2-Physics vs M0
            m0_name = f"{fold}__M0__{seed}"
            model_0, _ = build_model(arm="M0", seed=seed)
            ckpt0 = torch.load(c.FITS_DIR / m0_name / "selected.pt", map_location="cpu", weights_only=False)
            model_0.load_state_dict(ckpt0["model"], strict=True)
            model_0 = model_0.to(device)
            p0_base = unit_metrics[m0_name]["pred"]

            for c_scale in (0.5, 0.8, 1.25, 2.0):
                phys_c = tp["physical"].copy()
                phys_c[..., 1:3] *= float(c_scale)
                pm_t = tp["point_mask"]
                raw_c = np.where(pm_t[..., None], ((phys_c.astype(np.float64) - raw_mean) / raw_scale), 0.0).astype(np.float32)
                obs_c = compute_observations_and_clock(phys_c, pm_t, scales, cutoff=100)
                a_inv_err = float(np.max(np.abs(obs_c["A_k"] - to["A_k"])))
                d_inv_err = float(np.max(np.abs(obs_c["Delta_fp64"] - to["Delta_fp64"])))

                rp_c = run_model_inference(model_p, tp, obs_c, device, raw_override=raw_c)
                r0_c = run_model_inference(model_0, tp, None, device, raw_override=raw_c)

                for lbl, r_c, r_b in [
                    (f"Sec9_8_scale_{c_scale}_M2_Physics", rp_c, unit_metrics[uname]["pred"]),
                    (f"Sec9_8_scale_{c_scale}_M0", r0_c, p0_base),
                ]:
                    chg_c = r_c["prediction"] - r_c["anchor"][:, None]
                    chg_b = r_b["prediction"] - r_b["anchor"][:, None]
                    shift_anc = float(np.mean(np.abs(r_c["anchor"] - r_b["anchor"])))
                    shift_chg = float(np.mean(np.abs(chg_c - chg_b)))
                    shift_pred = float(np.mean(np.abs(r_c["prediction"] - r_b["prediction"])))
                    mi_c = compute_detailed_cell_metrics(r_c["prediction"], r_c["anchor"], tp)
                    mb_c = compute_detailed_cell_metrics(r_b["prediction"], r_b["anchor"], tp)
                    mech_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "arm": lbl.split("_M")[1].replace("2_Physics", "M2-Physics").replace("0", "M0") if False else ("M2-Physics" if "Physics" in lbl else "M0"),
                            "intervention": lbl,
                            "cells": mi_c["cells"],
                            "full_macro_MAPE": mi_c["macro_full_MAPE"],
                            "delta_MAPE_vs_base_pp": mi_c["macro_full_MAPE"] - mb_c["macro_full_MAPE"],
                            "anchor_MAE": mi_c["anchor_MAE"],
                            "change_MAE": mi_c["change_MAE"],
                            "delta_cMAE_vs_base": mi_c["change_MAE"] - mb_c["change_MAE"],
                            "change_MSE": mi_c["change_MSE"],
                            "mean_abs_pred_shift": shift_pred,
                            "mean_abs_anchor_shift": shift_anc,
                            "note": f"A_inv_err={a_inv_err:.2e};Delta_inv_err={d_inv_err:.2e};chg_shift={shift_chg:.5f}",
                        }
                    )

    # -----------------------------------------------------------------------
    # Write all CSV Deliverables
    # -----------------------------------------------------------------------
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_MAIN_RESULTS.csv", list(main_rows[0].keys()), main_rows)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_PER_CELL_RESULTS.csv", list(per_cell_rows[0].keys()), per_cell_rows)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_ERROR_DECOMPOSITION.csv", list(decomp_rows[0].keys()), decomp_rows)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_CLOCK_STATISTICS.csv", list(clock_rows_all[0].keys()), clock_rows_all)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_HEAD_DIAGNOSTICS.csv", list(all_head_rows[0].keys()), all_head_rows)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_MECHANISM_ANALYSIS.csv", list(mech_rows[0].keys()), mech_rows)

    c.write_strict_json_atomic(
        c.RESEARCH_DIR / "INDEPENDENT_SCORE_REPLAY.json",
        {
            "scorer_sha256": scorer_sha,
            "max_replay_diff": max(v["abs_diff"] for v in replay_audit.values()),
            "max_mse_identity_err": max(v["max_mse_identity_err"] for v in replay_audit.values()),
            "units": replay_audit,
        },
    )

    # -----------------------------------------------------------------------
    # Step 5: Evaluate Gate A, Gate B & Formal Verdict (Section 10)
    # -----------------------------------------------------------------------
    summary_by_arm = {r["arm"]: r for r in main_rows if r["row_type"] == "two_domain_equal_mean"}
    fold_by_arm = {(r["arm"], r["fold"]): r for r in main_rows if r["row_type"] == "fold_2seed_mean"}
    unit_by_key = {(r["arm"], r["fold"], r["seed"]): r for r in unit_list_rows}

    phys_m = summary_by_arm["M2-Physics"]
    def _rel_gain(ctrl: float, cand: float) -> float:
        return float((ctrl - cand) / ctrl) if ctrl != 0.0 else float("nan")

    # Gate A checks
    ga_cmae_const = _rel_gain(summary_by_arm["M2-Const"]["change_MAE"], phys_m["change_MAE"])
    ga_cmae_learn = _rel_gain(summary_by_arm["M2-Learned"]["change_MAE"], phys_m["change_MAE"])
    wins_vs_const = sum(
        unit_by_key[("M2-Physics", f, str(s))]["change_MAE"] < unit_by_key[("M2-Const", f, str(s))]["change_MAE"]
        for f in c.FOLDS
        for s in c.SEEDS
    )
    wins_vs_learn = sum(
        unit_by_key[("M2-Physics", f, str(s))]["change_MAE"] < unit_by_key[("M2-Learned", f, str(s))]["change_MAE"]
        for f in c.FOLDS
        for s in c.SEEDS
    )
    cmse_ok_const = phys_m["change_MSE"] <= summary_by_arm["M2-Const"]["change_MSE"]
    cmse_ok_learn = phys_m["change_MSE"] <= summary_by_arm["M2-Learned"]["change_MSE"]
    max_dom_worse_cmae = max(
        (fold_by_arm[("M2-Physics", f)]["change_MAE"] - fold_by_arm[(ctrl, f)]["change_MAE"]) / fold_by_arm[(ctrl, f)]["change_MAE"]
        for f in c.FOLDS
        for ctrl in ("M2-Const", "M2-Learned")
    )

    # I2 / I3 intervention effect
    i2_rows = [r for r in mech_rows if r["intervention"].startswith("I2_perm_seed")]
    i3_rows = [r for r in mech_rows if r["intervention"] == "I3_cell_mean_clock"]
    i2_dcmae = float(np.mean([r["delta_cMAE_vs_base"] for r in i2_rows]))
    i3_dcmae = float(np.mean([r["delta_cMAE_vs_base"] for r in i3_rows]))
    i2_dmape = float(np.mean([r["delta_MAPE_vs_base_pp"] for r in i2_rows]))
    i3_dmape = float(np.mean([r["delta_MAPE_vs_base_pp"] for r in i3_rows]))
    dynamic_interv_support = (i2_dcmae > 0.0) or (i3_dcmae > 0.0)

    # Head check
    t_slow_rows = [r for r in head_rows_eval if r["arm"] == "M2-Physics" and r["head"] in (6, 7)]
    heads_active = bool(min(r["ssm_out_share"] for r in t_slow_rows) > 0.005 and min(r["cross_cell_state_std"] for r in t_slow_rows) > 1e-4)

    gate_a_details = {
        "cMAE_rel_gain_vs_const": ga_cmae_const,
        "cMAE_rel_gain_vs_learned": ga_cmae_learn,
        "unit_wins_vs_const_of_4": wins_vs_const,
        "unit_wins_vs_learned_of_4": wins_vs_learn,
        "change_MSE_non_worsening_vs_const": cmse_ok_const,
        "change_MSE_non_worsening_vs_learned": cmse_ok_learn,
        "max_domain_2seed_cMAE_worsening": float(max_dom_worse_cmae),
        "I2_perm_mean_delta_cMAE": i2_dcmae,
        "I3_cell_mean_delta_cMAE": i3_dcmae,
        "I2_perm_mean_delta_MAPE_pp": i2_dmape,
        "I3_cell_mean_delta_MAPE_pp": i3_dmape,
        "dynamic_intervention_consistent": dynamic_interv_support,
        "slow_heads_active_no_collapse": heads_active,
        "PASS": bool(
            ga_cmae_const >= 0.03
            and ga_cmae_learn >= 0.03
            and wins_vs_const >= 3
            and wins_vs_learn >= 3
            and cmse_ok_const
            and cmse_ok_learn
            and max_dom_worse_cmae <= 0.05
            and dynamic_interv_support
            and heads_active
        ),
    }

    # Gate B checks
    gb_vs_m0 = _rel_gain(summary_by_arm["M0"]["full_macro_MAPE"], phys_m["full_macro_MAPE"])
    gb_vs_m1g = _rel_gain(summary_by_arm["M1-G"]["full_macro_MAPE"], phys_m["full_macro_MAPE"])
    gb_vs_const = _rel_gain(summary_by_arm["M2-Const"]["full_macro_MAPE"], phys_m["full_macro_MAPE"])
    gb_vs_learn = _rel_gain(summary_by_arm["M2-Learned"]["full_macro_MAPE"], phys_m["full_macro_MAPE"])
    max_dom_worse_m0 = max(
        (fold_by_arm[("M2-Physics", f)]["full_macro_MAPE"] - fold_by_arm[("M0", f)]["full_macro_MAPE"]) / fold_by_arm[("M0", f)]["full_macro_MAPE"]
        for f in c.FOLDS
    )

    # Check source-val significant early decay regression vs M0
    sg_phys = [r for r in decomp_rows if r["scope"] == "source_val_subgroup" and r["subgroup_or_window"] == "significant_early_decay_lt0_96" and r["arm"] == "M2-Physics"]
    sg_m0 = [r for r in decomp_rows if r["scope"] == "source_val_subgroup" and r["subgroup_or_window"] == "significant_early_decay_lt0_96" and r["arm"] == "M0"]
    ed_anc_m0 = float(np.mean([r["anchor_MAE"] for r in sg_m0]))
    ed_anc_ph = float(np.mean([r["anchor_MAE"] for r in sg_phys]))
    ed_mape_m0 = float(np.mean([r["full_MAPE"] for r in sg_m0]))
    ed_mape_ph = float(np.mean([r["full_MAPE"] for r in sg_phys]))
    ed_anc_reg = (ed_anc_ph - ed_anc_m0) / ed_anc_m0
    ed_mape_reg = (ed_mape_ph - ed_mape_m0) / ed_mape_m0
    no_early_decay_regression = (ed_anc_reg <= 0.05) and (ed_mape_reg <= 0.05)

    gate_b_details = {
        "full_MAPE_rel_gain_vs_M0": gb_vs_m0,
        "full_MAPE_rel_gain_vs_M1G": gb_vs_m1g,
        "full_MAPE_rel_gain_vs_const": gb_vs_const,
        "full_MAPE_rel_gain_vs_learned": gb_vs_learn,
        "max_domain_2seed_full_MAPE_worsening_vs_M0": float(max_dom_worse_m0),
        "early_decay_anchor_MAE_worsening_vs_M0": float(ed_anc_reg),
        "early_decay_full_MAPE_worsening_vs_M0": float(ed_mape_reg),
        "no_early_decay_regression": bool(no_early_decay_regression),
        "PASS": bool(
            gb_vs_m0 >= 0.05
            and gb_vs_m1g >= 0.03
            and gb_vs_const >= 0.03
            and gb_vs_learn >= 0.03
            and max_dom_worse_m0 <= 0.05
            and no_early_decay_regression
        ),
    }

    # Verdict logic strictly per Section 10
    if gate_a_details["PASS"] and gate_b_details["PASS"]:
        verdict = "GO"
        verdict_reason = "All Preflight gates, Gate A, Gate B, and dynamic clock interventions passed."
    elif gate_a_details["PASS"] or (ga_cmae_const > 0.0 and ga_cmae_learn > 0.0) or (gb_vs_m1g > 0.0 and gb_vs_m0 > 0.0):
        # Determine if NO-GO triggers jointly apply:
        no_go = (
            max_dom_worse_cmae > 0.0  # didn't beat M2-Const across both domains
            and ga_cmae_learn <= 0.0  # Learned equal or better Change MAE
            and (i2_dcmae <= 0.0 and i3_dcmae <= 0.0)  # permutation/averaging didn't degrade
        )
        if no_go and ga_cmae_const <= 0.0:
            verdict = "NO-GO"
            verdict_reason = "Explicit physics stress clock failed to outperform M2-Const and M2-Learned, and dynamic clock interventions showed no degradation."
        else:
            verdict = "CONDITIONAL GO"
            verdict_reason = "Partial / bottlenecked evidence (see Gate A & Gate B diagnostics)."
    else:
        verdict = "NO-GO"
        verdict_reason = "M2-Physics showed no independent Change or Full prediction improvement over M2-Const, M2-Learned, or M1-G."

    decision = {
        "spec_version": c.SPEC_VERSION,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "gate_A": gate_a_details,
        "gate_B": gate_b_details,
        "summary_by_arm": {k: {mk: r[mk] for mk in ("full_macro_MAPE", "full_point_MAPE", "anchor_MAE", "anchor_Bias", "change_MAE", "change_Bias", "change_MSE", "cross_term", "oracle_MAPE", "isu_dense_gt3187_MAPE")} for k, r in summary_by_arm.items()},
        "fold_by_arm": {f"{k[1]}/{k[0]}": {mk: r[mk] for mk in ("full_macro_MAPE", "anchor_MAE", "anchor_Bias", "change_MAE", "change_Bias", "change_MSE", "cross_term", "oracle_MAPE", "isu_dense_gt3187_MAPE")} for k, r in fold_by_arm.items()},
    }
    c.write_strict_json_atomic(c.RESEARCH_DIR / "RESEARCH_DECISION.json", decision)
    print(f"[Eval] DONE | Verdict={verdict} | GateA={gate_a_details['PASS']} | GateB={gate_b_details['PASS']}", flush=True)


if __name__ == "__main__":
    main()
