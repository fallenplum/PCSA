"""P1-B0: Zero-training source-val offline recombination (NoVoltageLoss x DoubleOff) & Anchor Jacobian."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import read, sha
from . import router as r_mod

B0_WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
B0_ARMS = (
    ("Offline-11", "NoVoltageLoss", "NoVoltageLoss"),
    ("Offline-00", "DoubleOff", "DoubleOff"),
    ("Offline-10", "NoVoltageLoss", "DoubleOff"),
    ("Offline-01", "DoubleOff", "NoVoltageLoss"),
)


@torch.no_grad()
def _infer_clean_val_with_summary(
    core: m_r3.EODDSSMModel,
    val_clean: Mapping[str, np.ndarray],
    zero_feedback_channels: bool,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    core.eval()
    n = int(val_clean["q"].shape[0])
    q_list, a_list, h_list = [], [], []
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(val_clean, "M10", slice(s, e), cutoff=100, device=device)
        out = core(fwd_in, cutoff=100, zero_feedback_channels=zero_feedback_channels)
        q_list.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_list.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        h_list.append(out["summary"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(q_list, axis=0),
        "anchor": np.concatenate(a_list, axis=0),
        "summary": np.concatenate(h_list, axis=0),
    }


def _score_and_decompose_val(
    queries_enc: np.ndarray,
    anchor_enc: np.ndarray,
    val_pack: Mapping[str, np.ndarray],
    scorer: Any,
) -> Tuple[Dict[str, Dict[str, Any]], float, float]:
    """Score full source-val cohort via certified scorer + paired anchor/change/cross MSE decomposition."""
    dense_enc = scorer.dense_from_queries(queries_enc)
    agg_cert, _ = scorer.score(
        dense_enc,
        val_pack["target_encoded"],
        val_pack["score_mask"],
        val_pack["domains"],
        val_pack["ids"],
    )

    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * val_pack["target_encoded"].astype(np.float32)).astype(np.float64)
    a_hat = (np.float32(0.8) + np.float32(0.2) * np.asarray(anchor_enc, dtype=np.float32)).astype(np.float64)
    a_true = (np.float32(0.8) + np.float32(0.2) * val_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)

    base_mask = np.asarray(val_pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    anchor_valid = (val_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
    doms = np.asarray(val_pack["domains"], dtype=str)

    out: Dict[str, Dict[str, Any]] = {}
    max_id_err = 0.0
    max_cert_diff = 0.0

    for w in B0_WINDOWS:
        left, right = scorer.WINDOWS[w]
        ww = base_mask.copy()
        ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False

        # Domain-equal & point-weighted check against certified scorer + paired decomposition
        by_dom_full: Dict[str, List[Dict[str, float]]] = {}
        by_dom_pair: Dict[str, List[Dict[str, float]]] = {}
        cell_full_rows: List[Dict[str, float]] = []
        cell_pair_rows: List[Dict[str, float]] = []

        for i in range(len(native_y)):
            valid = ww[i]
            if not valid.any():
                continue
            y = native_y[i, valid]
            yh = native_p[i, valid]
            e = yh - y
            pts = int(valid.sum())
            f_rec = {
                "points": pts,
                "MAPE": float(100.0 * np.mean(np.abs(e) / y)),
                "MAE": float(np.mean(np.abs(e))),
                "RMSE": float(math.sqrt(float(np.mean(e * e)))),
                "bias": float(np.mean(e)),
            }
            cell_full_rows.append(f_rec)
            by_dom_full.setdefault(str(doms[i]), []).append(f_rec)

            if anchor_valid[i]:
                ea = float(a_hat[i] - a_true[i])
                ed = (yh - a_hat[i]) - (y - a_true[i])
                c_bias = float(np.mean(ed))
                c_mse = float(np.mean(ed * ed))
                a_mse = float(ea * ea)
                t_mse = float(np.mean(e * e))
                cross = float(2.0 * ea * c_bias)
                max_id_err = max(max_id_err, abs(t_mse - (a_mse + c_mse + cross)))
                p_rec = {
                    "points": pts,
                    "traj_MAPE": f_rec["MAPE"],
                    "traj_MAE": f_rec["MAE"],
                    "traj_MSE": t_mse,
                    "anchor_MAE": abs(ea),
                    "anchor_bias": ea,
                    "anchor_MSE": a_mse,
                    "change_MAE": float(np.mean(np.abs(ed))),
                    "change_bias": c_bias,
                    "change_MSE": c_mse,
                    "cross_term": cross,
                }
                cell_pair_rows.append(p_rec)
                by_dom_pair.setdefault(str(doms[i]), []).append(p_rec)

        cert_w = agg_cert[w]
        if cell_full_rows:
            man_macro_mape = float(np.mean([np.mean([r["MAPE"] for r in rows]) for rows in by_dom_full.values()]))
            man_macro_mae = float(np.mean([np.mean([r["MAE"] for r in rows]) for rows in by_dom_full.values()]))
            tot_pts = sum(r["points"] for r in cell_full_rows)
            man_pt_mape = float(sum(r["MAPE"] * r["points"] for r in cell_full_rows) / tot_pts)
            man_pt_mae = float(sum(r["MAE"] * r["points"] for r in cell_full_rows) / tot_pts)
            max_cert_diff = max(
                max_cert_diff,
                abs(man_macro_mape - float(cert_w["MAPE"])),
                abs(man_macro_mae - float(cert_w["MAE"])),
                abs(man_pt_mape - float(cert_w["point_MAPE"])),
            )
            p_cell = {
                k: float(np.mean([r[k] for r in cell_pair_rows]))
                for k in ("traj_MAPE", "traj_MAE", "traj_MSE", "anchor_MAE", "anchor_bias", "anchor_MSE", "change_MAE", "change_bias", "change_MSE", "cross_term")
            }
            p_dom = {
                k: float(np.mean([np.mean([r[k] for r in rows]) for rows in by_dom_pair.values()]))
                for k in ("traj_MAPE", "traj_MAE", "traj_MSE", "anchor_MAE", "anchor_bias", "anchor_MSE", "change_MAE", "change_bias", "change_MSE", "cross_term")
            }
            id_gap_cell = abs(p_cell["traj_MSE"] - (p_cell["anchor_MSE"] + p_cell["change_MSE"] + p_cell["cross_term"]))
            id_gap_dom = abs(p_dom["traj_MSE"] - (p_dom["anchor_MSE"] + p_dom["change_MSE"] + p_dom["cross_term"]))
            out[w] = {
                "cells": int(cert_w["cells"]),
                "paired_cells": len(cell_pair_rows),
                "domains": len(by_dom_full),
                "points": int(cert_w["points"]),
                "cert_macro_MAPE": float(cert_w["MAPE"]),
                "cert_macro_MAE": float(cert_w["MAE"]),
                "cert_point_MAPE": float(cert_w["point_MAPE"]),
                "point_MAE": man_pt_mae,
                "cell_mean_traj_MAPE": float(np.mean([r["MAPE"] for r in cell_full_rows])),
                "cell_mean_traj_MAE": float(np.mean([r["MAE"] for r in cell_full_rows])),
                "dom_anchor_MAE": p_dom["anchor_MAE"],
                "dom_anchor_bias": p_dom["anchor_bias"],
                "dom_change_MAE": p_dom["change_MAE"],
                "dom_change_bias": p_dom["change_bias"],
                "dom_cross_term": p_dom["cross_term"],
                "dom_mse_identity_gap": id_gap_dom,
                "cell_anchor_MAE": p_cell["anchor_MAE"],
                "cell_anchor_bias": p_cell["anchor_bias"],
                "cell_change_MAE": p_cell["change_MAE"],
                "cell_change_bias": p_cell["change_bias"],
                "cell_cross_term": p_cell["cross_term"],
                "cell_mse_identity_gap": id_gap_cell,
                "neg_cross_cells": int(sum(1 for r in cell_pair_rows if r["cross_term"] < 0.0)),
            }
        else:
            out[w] = {"cells": 0, "paired_cells": 0, "domains": 0, "points": 0}

    return out, max_id_err, max_cert_diff


def _compute_val_jacobian(
    core: m_r3.EODDSSMModel,
    H_np: np.ndarray,
    a_enc_np: np.ndarray,
    scorer: Any,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Compute J_a(t) = d[f(H,a,t)-f(H,a,0)]/da on source-val with H fixed, autograd vs FD, +/-0.05 Native SOH."""
    t_r3.configure_fp32_precision(device)
    core.eval()
    head = core.head
    H = torch.from_numpy(np.ascontiguousarray(H_np, dtype=np.float32)).to(device)
    a0 = torch.from_numpy(np.ascontiguousarray(a_enc_np, dtype=np.float32)).to(device)
    t_grid = r_mod.query_time_grid(head, cutoff=100, dtype=H.dtype)
    n, nq = int(H.shape[0]), int(t_grid.shape[0])

    # Verify t=0 exact zero
    with torch.no_grad():
        t0 = torch.zeros((1,), device=device, dtype=H.dtype)
        d0 = r_mod.head_delta_at_t(head, H, a0, t0)
        t0_max_abs = float(d0.abs().max().item())

    # Exact autograd Jacobian J_a(t) [N, 128] (dD_native/da_native == dD_enc/da_enc since both scale by 0.2)
    J_auto = np.zeros((n, nq), dtype=np.float64)
    a_req = a0.detach().clone().requires_grad_(True)
    delta_base = r_mod.head_delta_at_t(head, H, a_req, t_grid)
    for qi in range(nq):
        (g_qi,) = torch.autograd.grad(
            delta_base[:, qi].sum(),
            (a_req,),
            retain_graph=(qi < nq - 1),
            create_graph=False,
        )
        J_auto[:, qi] = g_qi.detach().cpu().numpy().astype(np.float64)

    # Central finite difference eps = 1e-3 (encoded) AND +/-0.05 Native SOH (== +/-0.25 encoded) change response
    eps_fd = 1e-3
    delta_a_005_enc = 0.05 / 0.2  # 0.25 encoded == 0.05 Native SOH
    with torch.no_grad():
        d_base = r_mod.head_delta_at_t(head, H, a0, t_grid)
        d_p = r_mod.head_delta_at_t(head, H, a0 + eps_fd, t_grid)
        d_m = r_mod.head_delta_at_t(head, H, a0 - eps_fd, t_grid)
        J_fd = ((d_p - d_m) / (2.0 * eps_fd)).detach().cpu().numpy().astype(np.float64)

        d_plus005 = r_mod.head_delta_at_t(head, H, a0 + delta_a_005_enc, t_grid)
        d_minus005 = r_mod.head_delta_at_t(head, H, a0 - delta_a_005_enc, t_grid)
        # Convert delta response to Native SOH (* 0.2)
        resp_p005_nat = (0.2 * (d_plus005 - d_base).abs()).detach().cpu().numpy().astype(np.float64)
        resp_m005_nat = (0.2 * (d_minus005 - d_base).abs()).detach().cpu().numpy().astype(np.float64)

    q_rec = m_r3.QUERY_RECORDS_NP
    rows: List[Dict[str, Any]] = []
    for w in B0_WINDOWS:
        left, right = scorer.WINDOWS[w]
        qmask = (q_rec >= left) & (q_rec <= right)
        sub_j = J_auto[:, qmask]
        sub_abs = np.abs(sub_j)
        sub_fd_diff = np.abs(J_auto[:, qmask] - J_fd[:, qmask])
        sub_rp = resp_p005_nat[:, qmask]
        sub_rm = resp_m005_nat[:, qmask]
        rows.append(
            {
                "window": w,
                "queries_in_window": int(qmask.sum()),
                "cells": n,
                "t0_max_abs_delta": t0_max_abs,
                "abs_J_mean": float(np.mean(sub_abs)),
                "abs_J_median": float(np.median(sub_abs)),
                "abs_J_p95": float(np.percentile(sub_abs, 95.0)),
                "abs_J_max": float(np.max(sub_abs)),
                "J_signed_mean": float(np.mean(sub_j)),
                "autograd_vs_fd_max_abs_diff": float(np.max(sub_fd_diff)),
                "autograd_vs_fd_mean_abs_diff": float(np.mean(sub_fd_diff)),
                "delta_resp_plus0p05SOH_mean_abs": float(np.mean(sub_rp)),
                "delta_resp_plus0p05SOH_max_abs": float(np.max(sub_rp)),
                "delta_resp_minus0p05SOH_mean_abs": float(np.mean(sub_rm)),
                "delta_resp_minus0p05SOH_max_abs": float(np.max(sub_rm)),
            }
        )
    return rows


def run_b0(
    *,
    device: torch.device,
    p1a_fits_root: Path,
    source_archive_root: Path | None,
    static_cache_root: Path | None,
) -> Dict[str, Any]:
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    p1a_seal = read(p1a_c.RESEARCH_DIR / "P1_SOURCE_SELECTIONS_SEALED.json")
    scorer = t_r3.load_certified_scorer()
    r_mod.P1B_RESEARCH_DIR.mkdir(parents=True, exist_ok=True)

    recomb_rows: List[Dict[str, Any]] = []
    jac_rows: List[Dict[str, Any]] = []
    max_id_err_all = 0.0
    max_cert_diff_all = 0.0
    max_replay_vs_saved_q = 0.0
    max_replay_vs_saved_a = 0.0

    # Store per-(fold, arm, window) seed metrics for paired seed mean rows
    seed_store: Dict[Tuple[str, str, str], Dict[int, Dict[str, Any]]] = {}

    for fold in p1a_c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        # Strictly source-val ONLY (target_reads = 0!)
        val_pack = p1a_c.load_authenticated_source_role(fold, "val", r4_lock, source_archive_root=source_archive_root)
        val_clean = r1_mod.load_cache(
            p1a_c.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock, static_cache_root=static_cache_root)
        )

        for seed in p1a_c.SEEDS:
            preds_by_src: Dict[str, Dict[str, np.ndarray]] = {}
            for tag, p1a_arm, zero_fb in (
                ("NoVoltageLoss", "M10-NoVoltageLoss", False),
                ("DoubleOff", "M10-DoubleOff", True),
            ):
                uname = f"{fold}__{p1a_arm}__{seed}"
                fit_dir = p1a_fits_root / uname
                sel_pt = fit_dir / "selected.pt"
                sp_npz = fit_dir / "source_predictions.npz"
                if not (sel_pt.is_file() and sp_npz.is_file()):
                    raise FileNotFoundError(f"Missing sealed P1-A checkpoint or source_predictions for {uname} in {fit_dir}")
                sel_sha = sha(sel_pt)
                sp_sha = sha(sp_npz)
                exp = p1a_seal["units"][uname]
                if sel_sha != exp["checkpoint_sha256"] or sp_sha != exp["source_predictions_sha256"]:
                    raise ValueError(f"P1-A sealed SHA mismatch for {uname}")

                saved = torch.load(sel_pt, map_location=device, weights_only=False)
                core = m_r3.EODDSSMModel("M10", cal, seed=seed).to(device=device, dtype=torch.float32)
                core.load_state_dict(saved["model"], strict=True)
                core.eval()
                inf = _infer_clean_val_with_summary(core, val_clean, zero_feedback_channels=zero_fb, device=device)

                with np.load(sp_npz, allow_pickle=False) as sp:
                    if not np.array_equal(sp["ids"].astype(str), val_pack["ids"].astype(str)):
                        raise ValueError(f"ID alignment mismatch for {uname}")
                    q_diff = float(np.max(np.abs(inf["queries"].astype(np.float64) - sp["queries"].astype(np.float64))))
                    a_diff = float(np.max(np.abs(inf["anchor"].astype(np.float64) - sp["anchor"].astype(np.float64))))
                    max_replay_vs_saved_q = max(max_replay_vs_saved_q, q_diff)
                    max_replay_vs_saved_a = max(max_replay_vs_saved_a, a_diff)
                    if q_diff > 1e-5 or a_diff > 1e-5:
                        raise RuntimeError(f"Forward replay vs saved source_predictions diff too large for {uname}: q={q_diff}, a={a_diff}")

                preds_by_src[tag] = inf

                # Section 2.1: Jacobian for this checkpoint on source-val
                j_list = _compute_val_jacobian(core, inf["summary"], inf["anchor"], scorer, device)
                for jr in j_list:
                    jac_rows.append(
                        {
                            "fold": fold,
                            "seed": int(seed),
                            "checkpoint_arm": p1a_arm,
                            "checkpoint_sha256_12": sel_sha[:12],
                            **jr,
                        }
                    )

            # Offline recombination: a_on + d_off, etc.
            a_on = preds_by_src["NoVoltageLoss"]["anchor"]
            a_off = preds_by_src["DoubleOff"]["anchor"]
            q_on = preds_by_src["NoVoltageLoss"]["queries"]
            q_off = preds_by_src["DoubleOff"]["queries"]
            d_on = q_on - a_on[:, None]
            d_off = q_off - a_off[:, None]

            combos = {
                "Offline-11": (a_on, q_on),
                "Offline-00": (a_off, q_off),
                "Offline-10": (a_on, a_on[:, None] + d_off),
                "Offline-01": (a_off, a_off[:, None] + d_on),
            }
            for arm_name, (a_src_name, d_src_name) in [(x[0], (x[1], x[2])) for x in B0_ARMS]:
                a_vec, q_mat = combos[arm_name]
                w_metrics, id_err, c_diff = _score_and_decompose_val(q_mat, a_vec, val_pack, scorer)
                max_id_err_all = max(max_id_err_all, id_err)
                max_cert_diff_all = max(max_cert_diff_all, c_diff)
                for w in B0_WINDOWS:
                    rec = w_metrics[w]
                    seed_store.setdefault((fold, arm_name, w), {})[seed] = rec
                    if rec["cells"] == 0:
                        continue
                    recomb_rows.append(
                        {
                            "fold": fold,
                            "scope": f"seed_{seed}",
                            "arm": arm_name,
                            "anchor_source": a_src_name,
                            "change_source": d_src_name,
                            "window": w,
                            **rec,
                        }
                    )

    # Append paired_seed_mean per fold and equal_domain mean across ISU_ILCC & MATR
    num_keys = [
        "cert_macro_MAPE", "cert_macro_MAE", "cert_point_MAPE", "point_MAE",
        "cell_mean_traj_MAPE", "cell_mean_traj_MAE",
        "dom_anchor_MAE", "dom_anchor_bias", "dom_change_MAE", "dom_change_bias", "dom_cross_term", "dom_mse_identity_gap",
        "cell_anchor_MAE", "cell_anchor_bias", "cell_change_MAE", "cell_change_bias", "cell_cross_term", "cell_mse_identity_gap",
    ]
    fold_means: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for arm_name, a_src_name, d_src_name in B0_ARMS:
        for w in B0_WINDOWS:
            for fold in p1a_c.FOLDS:
                r1, r2 = seed_store[(fold, arm_name, w)][2024], seed_store[(fold, arm_name, w)][1234]
                if r1["cells"] == 0 or r2["cells"] == 0:
                    continue
                pm = {
                    "fold": fold,
                    "scope": "paired_seed_mean",
                    "arm": arm_name,
                    "anchor_source": a_src_name,
                    "change_source": d_src_name,
                    "window": w,
                    "cells": r1["cells"],
                    "paired_cells": r1["paired_cells"],
                    "domains": r1["domains"],
                    "points": r1["points"],
                    "neg_cross_cells": 0.5 * (r1["neg_cross_cells"] + r2["neg_cross_cells"]),
                }
                for k in num_keys:
                    pm[k] = 0.5 * (float(r1[k]) + float(r2[k]))
                recomb_rows.append(pm)
                fold_means[(fold, arm_name, w)] = pm

            if ("ISU_ILCC", arm_name, w) in fold_means and ("MATR", arm_name, w) in fold_means:
                f0 = fold_means[("ISU_ILCC", arm_name, w)]
                f1 = fold_means[("MATR", arm_name, w)]
                eq = {
                    "fold": "equal_fold_mean",
                    "scope": "paired_seed_mean",
                    "arm": arm_name,
                    "anchor_source": a_src_name,
                    "change_source": d_src_name,
                    "window": w,
                    "cells": f0["cells"] + f1["cells"],
                    "paired_cells": f0["paired_cells"] + f1["paired_cells"],
                    "domains": f0["domains"] + f1["domains"],
                    "points": f0["points"] + f1["points"],
                    "neg_cross_cells": f0["neg_cross_cells"] + f1["neg_cross_cells"],
                }
                for k in num_keys:
                    eq[k] = 0.5 * (float(f0[k]) + float(f1[k]))
                recomb_rows.append(eq)

    recomb_cols = [
        "fold", "scope", "arm", "anchor_source", "change_source", "window",
        "cells", "paired_cells", "domains", "points",
        *num_keys, "neg_cross_cells",
    ]
    recomb_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B0_RECOMBINATION.csv", recomb_cols, recomb_rows)

    jac_cols = [
        "fold", "seed", "checkpoint_arm", "checkpoint_sha256_12",
        "window", "queries_in_window", "cells", "t0_max_abs_delta",
        "abs_J_mean", "abs_J_median", "abs_J_p95", "abs_J_max", "J_signed_mean",
        "autograd_vs_fd_max_abs_diff", "autograd_vs_fd_mean_abs_diff",
        "delta_resp_plus0p05SOH_mean_abs", "delta_resp_plus0p05SOH_max_abs",
        "delta_resp_minus0p05SOH_mean_abs", "delta_resp_minus0p05SOH_max_abs",
    ]
    jac_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B0_JACOBIAN.csv", jac_cols, jac_rows)

    return {
        "status": "COMPLETE" if (max_id_err_all <= 1e-10 and max_cert_diff_all <= 1e-10) else "FAIL",
        "target_reads": 0,
        "max_mse_identity_err": max_id_err_all,
        "max_cert_scorer_diff": max_cert_diff_all,
        "max_replay_vs_saved_q_diff": max_replay_vs_saved_q,
        "max_replay_vs_saved_a_diff": max_replay_vs_saved_a,
        "recombination_csv_sha256": recomb_sha,
        "jacobian_csv_sha256": jac_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--p1a-fits-root", type=Path, required=True)
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    res = run_b0(
        device=device,
        p1a_fits_root=args.p1a_fits_root,
        source_archive_root=args.source_archive_root,
        static_cache_root=args.static_cache_root,
    )
    print(json.dumps(res, indent=2), flush=True)
    if res["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
