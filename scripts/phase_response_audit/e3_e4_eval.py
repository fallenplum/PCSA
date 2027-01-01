"""E3 & E4 server evaluation: baseline parity, FP64 PCG probes, RBF KRR (inner GroupCV),
true multi-output EDF, fixed w25/w50/w100 fusion on G7, 10k paired cluster x seed bootstrap,
studentized max-t simultaneous CIs, 3 SVGs, and offline anonymous verifier.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_cr_final.cr_final_edf import compute_edf_exact_small, compute_edf_slq
from scripts.phase_cr_final.cr_final_fusion import build_weight_dict, score_fusion_unit
from scripts.phase_cr_final.cr_final_stats import (
    BAND_NAMES,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_7,
    OTHER_6,
    SEEDS,
    compute_family_max_t,
    make_shared_bootstrap_weights,
    paired_stat_summary,
)
from scripts.phase_cr_probe.cr_scan import MAIN_PHASE_INDICES
from scripts.phase_cr_probe.probe_solver import (
    compute_row_weights,
    fit_apply_block_scaler,
    match_donors_fold,
    precompute_change_target_gram,
    solve_ridge_knots_pcg,
)
from scripts.phase_cr_probe.stats_and_report import (
    compute_traj_band_stats_np,
    loso_loco_ranges,
    sha256_file,
    write_csv,
)
from scripts.phase_response_audit.e3_e4_features import N_SHUFFLES, PREFIXES, e4_match_weights

COMMON_BIN_COLS: Tuple[int, ...] = (0, 1, 2, 3, 4, 12, 16, 17, 18, 19, 20, 21, 22, 23, 24)
PRIMARY_LAM = 0.01
E4_SCHEMES: Tuple[str, ...] = (
    "E4_ref_first3",
    "E4_hist_mean",
    "E4_hist_recent",
    "E4_hist_exp_decay",
    "E4_proto_kernel",
    "E4_proto_shuffle",
)
HIST_REFS = {
    "G7": 847.5655574208425,
    "M0": 1158.5790658959454,
    "F_M0_w25": 715.5605283054174,
    "F_M0_w50": 723.3944366794594,
}


def _setup_v5_lite(v5_data: Path, v5_out: Path) -> Any:
    import sys

    for p in (str(v5_data), str(v5_out)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import scripts as _scripts_pkg

    vs = str(v5_data / "scripts")
    if vs not in _scripts_pkg.__path__:
        _scripts_pkg.__path__.append(vs)
    from scripts.phase_electrossm_lite import run_electrossm_lite as lite

    return lite


def _build_e4_prefix_features_fold(
    raw_valid: np.ndarray,   # [578, 100, 3] bool
    raw_resp: np.ndarray,    # [578, 100, 3, d_r]
    raw_key: np.ndarray,     # [578, 100, 3, d_k]
    strata: np.ndarray,      # [578, 4] str
    fit_ids: np.ndarray,
    held_ids: np.ndarray,
    fold: int,
    seed: int,
    *,
    half_life: float = 10.0,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    """Compute fold-isolated E4 historical matching features & diagnostics (strictly fit-only standardization/bandwidth)."""
    d_r = raw_resp.shape[3]
    d_k = raw_key.shape[3]
    n_fit, n_held = len(fit_ids), len(held_ids)

    # Fit-only per-event-type key mean/std & median pairwise L2 bandwidth
    k_mu = np.zeros((3, d_k), dtype=np.float64)
    k_sd = np.ones((3, d_k), dtype=np.float64)
    bw_et = np.ones(3, dtype=np.float64)
    for ei in range(3):
        pts = raw_key[fit_ids, :, ei][raw_valid[fit_ids, :, ei]]
        if pts.shape[0] >= 2:
            k_mu[ei] = np.mean(pts, axis=0)
            sd = np.std(pts, axis=0, ddof=0)
            k_sd[ei] = np.where(sd >= 1e-8, sd, 1.0)
            pn = (pts - k_mu[ei][None, :]) / k_sd[ei][None, :]
            if pn.shape[0] > 400:
                rng_b = np.random.default_rng([202705, fold, seed, ei])
                sub = pn[rng_b.choice(pn.shape[0], size=400, replace=False)]
            else:
                sub = pn
            d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
            iu = np.triu_indices(sub.shape[0], k=1)
            dists = np.sqrt(np.maximum(d2[iu], 0.0))
            nz = dists[dists > 1e-8]
            bw_et[ei] = float(np.median(nz)) if nz.size > 0 else 1.0

    key_std = (raw_key - k_mu[None, None, :, :]) / k_sd[None, None, :, :]

    def _run_ids(ids: np.ndarray, collect_diag: bool) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
        n_c = len(ids)
        feats = {sc: np.zeros((n_c, 4, 3 * 3 * d_r), dtype=np.float64) for sc in E4_SCHEMES}
        masks = {sc: np.zeros((n_c, 4, 3 * 3 * d_r), dtype=bool) for sc in E4_SCHEMES}
        diags: List[Dict[str, Any]] = []
        for ri, ci in enumerate(ids):
            for si, S in enumerate(PREFIXES):
                st_lbl = str(strata[ci, si])
                for ei in range(3):
                    v_idx = np.flatnonzero(raw_valid[ci, :S, ei])
                    if v_idx.size < 2:
                        continue
                    rv = raw_resp[ci, v_idx, ei]
                    kv = key_std[ci, v_idx, ei]
                    cycs = v_idx + 1
                    n_v = v_idx.size
                    for sc in E4_SCHEMES:
                        h_list = []
                        dr_list = []
                        c_list = []
                        for pos in range(1, n_v):
                            kh = kv[:pos]
                            jh = cycs[:pos]
                            if sc == "E4_proto_shuffle":
                                rng_s = np.random.default_rng([202706, fold, seed, int(ci), S, ei, pos])
                                perm = rng_s.permutation(pos)
                                w = e4_match_weights(kh[perm], kv[pos], jh, int(cycs[pos]), "E4_proto_kernel", bandwidth=bw_et[ei], half_life=half_life)
                            else:
                                w = e4_match_weights(kh, kv[pos], jh, int(cycs[pos]), sc, bandwidth=bw_et[ei], half_life=half_life)
                            rh = w @ rv[:pos]
                            h_list.append(rh)
                            dr_list.append(rv[pos] - rh)
                            c_list.append(float(cycs[pos]) / float(S))
                        hm = np.mean(np.stack(h_list, axis=0), axis=0)
                        dr_arr = np.stack(dr_list, axis=0)
                        dr_end = dr_arr[-1]
                        if len(c_list) >= 2:
                            cx = np.asarray(c_list, dtype=np.float64)
                            cm = float(cx.mean())
                            den = float(np.sum((cx - cm) ** 2))
                            sl = ((cx - cm) @ (dr_arr - dr_arr.mean(axis=0)[None, :])) / den if den > 1e-12 else np.zeros(d_r)
                        else:
                            sl = np.zeros(d_r)
                        sl_i = slice(ei * 3 * d_r, (ei + 1) * 3 * d_r)
                        feats[sc][ri, si, sl_i] = np.concatenate([hm, dr_end, sl])
                        masks[sc][ri, si, sl_i] = True

                    # Matching diagnostics for events with >= 2 historical candidates (pos >= 2)
                    if collect_diag and n_v >= 3:
                        for pos in range(2, n_v):
                            kh = kv[:pos]
                            jh = cycs[:pos]
                            w_p = e4_match_weights(kh, kv[pos], jh, int(cycs[pos]), "E4_proto_kernel", bandwidth=bw_et[ei], half_life=half_life)
                            w_u = np.full(pos, 1.0 / float(pos), dtype=np.float64)
                            tv = 0.5 * float(np.sum(np.abs(w_p - w_u)))
                            ess = 1.0 / max(float(np.sum(w_p * w_p)), 1e-30)
                            diff_l2 = float(np.linalg.norm((w_p - w_u) @ rv[:pos]))
                            diags.append({
                                "fold": fold, "seed": seed, "S": S, "event_idx": ei,
                                "stratum": st_lbl, "n_cand": int(pos), "tv": tv, "ess": ess,
                                "readout_diff_l2": diff_l2, "bw": float(bw_et[ei]),
                            })
        out = {sc: (feats[sc].reshape(-1, 3 * 3 * d_r), masks[sc].reshape(-1, 3 * 3 * d_r)) for sc in E4_SCHEMES}
        return out, diags

    f_fit, _ = _run_ids(fit_ids, collect_diag=False)
    f_held, d_held = _run_ids(held_ids, collect_diag=True)
    combined = {sc: (f_fit[sc][0], f_held[sc][0], f_fit[sc][1], f_held[sc][1]) for sc in E4_SCHEMES}
    return combined, d_held


def rbf_krr_fit_predict(
    Z_fit_v: np.ndarray,      # [M, D] active valid fit rows
    Z_held: np.ndarray,       # [N_h, D]
    G_f: np.ndarray,          # [M, 36, 36]
    rhs_f: np.ndarray,        # [M, 36]
    c_sq_f: np.ndarray,       # [M]
    rw_f: np.ndarray,         # [M] summing to 1.0
    groups_f: np.ndarray,     # [M] int64 aging_condition_id (for inner 4-fold GroupCV)
    *,
    gamma_mults: Sequence[float] = (0.25, 1.0, 4.0),
    lams: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    n_inner: int = 4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact-map RBF Kernel Ridge via K = V diag(ev) V^T fed into solve_ridge_knots_pcg,
    with (gamma_mult, lam) selected strictly inside outer fit via inner GroupCV.
    Returns (knots_held [N_h, 36], Phi_fit [M, r], info).
    """
    M = Z_fit_v.shape[0]
    sq_f = np.sum(Z_fit_v * Z_fit_v, axis=1)
    sq_h = np.sum(Z_held * Z_held, axis=1)
    D2_ff = np.maximum(sq_f[:, None] + sq_f[None, :] - 2.0 * (Z_fit_v @ Z_fit_v.T), 0.0)
    D2_hf = np.maximum(sq_h[:, None] + sq_f[None, :] - 2.0 * (Z_held @ Z_fit_v.T), 0.0)
    iu = np.triu_indices(M, k=1)
    d2_nz = D2_ff[iu]
    d2_nz = d2_nz[d2_nz > 1e-12]
    med_d2 = float(np.median(d2_nz)) if d2_nz.size > 0 else 1.0

    # Deterministic inner GroupKFold split (by sorted unique aging_condition_id)
    uniq_g = np.unique(groups_f)
    g_fold = {int(g): gi % n_inner for gi, g in enumerate(uniq_g)}
    row_if = np.array([g_fold[int(g)] for g in groups_f], dtype=np.int64)

    best_score = float("inf")
    best_cfg = (float(gamma_mults[0]), float(lams[0]))
    best_phi: Optional[Tuple[np.ndarray, np.ndarray]] = None

    for gm in gamma_mults:
        sig2 = max(float(gm) * med_d2, 1e-12)
        K_ff = np.exp(-0.5 * D2_ff / sig2)
        K_ff = 0.5 * (K_ff + K_ff.T)
        ev, V = np.linalg.eigh(K_ff)
        ev = ev[::-1]
        V = V[:, ::-1]
        ev_max = max(float(ev[0]), 1e-30)
        keep = ev > 1e-8 * ev_max
        # Cap rank slightly only if gigantic; M ~ 1846 so exact full spectral rank fits trivially!
        s_ev = np.sqrt(ev[keep])
        Phi_f = V[:, keep] * s_ev[None, :]
        K_hf = np.exp(-0.5 * D2_hf / sig2)
        Phi_h = (K_hf @ V[:, keep]) / s_ev[None, :]

        for lam in lams:
            cv_num = 0.0
            cv_den = 0.0
            for inf in range(n_inner):
                tr_m = row_if != inf
                va_m = row_if == inf
                if not va_m.any() or not tr_m.any():
                    continue
                rw_tr = rw_f[tr_m] / max(float(rw_f[tr_m].sum()), 1e-30)
                W_i, b_i, _ = solve_ridge_knots_pcg(Phi_f[tr_m], G_f[tr_m], rhs_f[tr_m], rw_tr, lam=float(lam), tol=1e-5, max_iter=200)
                pred_k = Phi_f[va_m] @ W_i + b_i[None, :]  # [m_v, 36]
                # Exact quadratic MSE on validation fold: p^T G p - 2 p^T rhs + c_sq
                Gp = np.einsum("mk,mkj->mj", pred_k, G_f[va_m])
                row_mse = np.sum(pred_k * Gp, axis=1) - 2.0 * np.sum(pred_k * rhs_f[va_m], axis=1) + c_sq_f[va_m]
                cv_num += float(np.sum(rw_f[va_m] * np.maximum(row_mse, 0.0)))
                cv_den += float(np.sum(rw_f[va_m]))
            sc = cv_num / max(cv_den, 1e-30)
            if sc < best_score:
                best_score = sc
                best_cfg = (float(gm), float(lam))
                best_phi = (Phi_f, Phi_h)

    assert best_phi is not None
    Phi_f_b, Phi_h_b = best_phi
    W_b, b_b, info = solve_ridge_knots_pcg(Phi_f_b, G_f, rhs_f, rw_f, lam=best_cfg[1], tol=1e-9, max_iter=3000)
    assert info["converged"], f"KRR final PCG failed: rel_res={info['rel_res']}"
    knots_h = Phi_h_b @ W_b + b_b[None, :]
    return knots_h, Phi_f_b, {
        "gamma_mult": best_cfg[0], "lam": best_cfg[1], "inner_cv_mse": best_score,
        "rank": int(Phi_f_b.shape[1]), "rel_res": info["rel_res"], "iters": info["iters"],
        "med_d2": med_d2,
    }


def _render_svgs(
    report_dir: Path,
    cov_s100: List[Dict[str, Any]],
    e2_basis: List[Dict[str, Any]],
    e3_fam: Dict[str, Dict[str, Any]],
    e4_fam: Dict[str, Dict[str, Any]],
) -> None:
    # Fig 1: E1 S=100 cell coverage by event type across domains (ALL bar)
    all_c = next(r for r in cov_s100 if r["domain"] == "ALL")
    bars = [
        ("low_sample", int(all_c["low_sample_cells"])),
        ("low_run(≥30s)", int(all_c["low_run_cells"])),
        ("after_load", int(all_c["after_load_cells"])),
        ("chg_stop", int(all_c["chg_stop_cells"])),
        ("dis_stop", int(all_c["dis_stop_cells"])),
        ("loaded_step", int(all_c["loaded_step_cells"])),
        ("cc_to_cv", int(all_c["cc_to_cv_cells"])),
        ("rep2_any", int(all_c["rep2_any_event_cells"])),
    ]
    svg1 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="320" viewBox="0 0 960 320">',
        '<rect width="960" height="320" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">E1 事件覆盖率总览 (Train_578, S=100, 电芯数 / 578)</text>',
    ]
    for i, (lbl, cnt) in enumerate(bars):
        bx = 70 + i * 105
        h = 180.0 * cnt / 578.0
        yt = 250.0 - h
        svg1.append(f'<rect x="{bx}" y="{yt:.1f}" width="68" height="{h:.1f}" fill="#0284c7"/>')
        svg1.append(f'<text x="{bx+34}" y="{yt-6:.1f}" font-size="11" text-anchor="middle">{cnt}</text>')
        svg1.append(f'<text x="{bx+34}" y="270" font-size="10" text-anchor="middle">{lbl}</text>')
    svg1.append('<line x1="55" y1="250" x2="915" y2="250" stroke="#64748b"/>')
    svg1.append('</g></svg>')
    (report_dir / "fig_e1_coverage.svg").write_text("\n".join(svg1) + "\n", encoding="utf-8")

    # Fig 2: E2 median condition number (log10) by basis family & event type
    fams = sorted({r["family"] for r in e2_basis})
    ets = sorted({r["event_type"] for r in e2_basis})
    vals = [math.log10(max(float(r["cond_med"]), 1.0)) for r in e2_basis]
    ymax = max(vals + [2.0]) * 1.15
    svg2 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="320" viewBox="0 0 960 320">',
        '<rect width="960" height="320" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">E2 响应基矩阵条件数中位数 (log10, 虚线为门禁阈值 cond=25)</text>',
    ]
    thr_y = 250.0 - 175.0 * (math.log10(25.0) / ymax)
    svg2.append(f'<line x1="65" y1="{thr_y:.1f}" x2="910" y2="{thr_y:.1f}" stroke="#b91c1c" stroke-dasharray="5,4" stroke-width="1.5"/>')
    cols = ("#0284c7", "#0f766e", "#d97706")
    bw_w = 42
    for fi, fm in enumerate(fams):
        gx = 95 + fi * 210
        for ei, et in enumerate(ets):
            match = [r for r in e2_basis if r["family"] == fm and r["event_type"] == et]
            if not match:
                continue
            cv = float(match[0]["cond_med"])
            lv = math.log10(max(cv, 1.0))
            hh = 175.0 * lv / ymax
            yt = 250.0 - hh
            xx = gx + ei * 48
            svg2.append(f'<rect x="{xx}" y="{yt:.1f}" width="{bw_w}" height="{hh:.1f}" fill="{cols[ei % 3]}"/>')
            svg2.append(f'<text x="{xx+21}" y="{yt-5:.1f}" font-size="9" text-anchor="middle">{cv:.1f}</text>')
        svg2.append(f'<text x="{gx+70}" y="272" font-size="11" text-anchor="middle">{fm}</text>')
    for ei, et in enumerate(ets):
        svg2.append(f'<rect x="{680+ei*90}" y="42" width="10" height="10" fill="{cols[ei % 3]}"/>')
        svg2.append(f'<text x="{694+ei*90}" y="51" font-size="10">{et}</text>')
    svg2.append('<line x1="65" y1="250" x2="910" y2="250" stroke="#64748b"/>')
    svg2.append('</g></svg>')
    (report_dir / "fig_e2_identifiability.svg").write_text("\n".join(svg2) + "\n", encoding="utf-8")

    # Fig 3: E3 & E4 primary w25 simultaneous 95% CIs
    entries = [(f"E3: {k}", v, "#0284c7") for k, v in e3_fam.items()] + [(f"E4: {k}", v, "#0f766e") for k, v in e4_fam.items()]
    xs = [0.0]
    for _, r, _ in entries:
        xs.extend([r["sim95_lo"], r["sim95_hi"]])
    x0, x1 = min(xs) - 10.0, max(xs) + 10.0

    def sx(v: float) -> float:
        return 260.0 + (v - x0) / max(x1 - x0, 1e-9) * 560.0

    hh3 = 105 + len(entries) * 26
    svg3 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{hh3}" viewBox="0 0 1060 {hh3}">',
        f'<rect width="1060" height="{hh3}" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">E3 &amp; E4 主融合权重 (0.75 G7 + 0.25 X) 同时 95% 区间 (×10⁶, 正值表示后者更优)</text>',
        f'<line x1="{sx(0):.1f}" y1="58" x2="{sx(0):.1f}" y2="{hh3-30}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.4"/>',
    ]
    for i, (lbl, r, col) in enumerate(entries):
        yy = 74 + i * 26
        svg3.append(f'<text x="20" y="{yy+4}" font-size="10">{lbl}</text>')
        svg3.append(f'<line x1="{sx(r["sim95_lo"]):.1f}" y1="{yy}" x2="{sx(r["sim95_hi"]):.1f}" y2="{yy}" stroke="{col}" stroke-width="2.5"/>')
        svg3.append(f'<circle cx="{sx(r["gain"]):.1f}" cy="{yy}" r="4" fill="{col}"/>')
        svg3.append(f'<text x="830" y="{yy+4}" font-size="9.5" fill="{col}">{r["gain"]:+.2f} [{r["sim95_lo"]:+.1f},{r["sim95_hi"]:+.1f}]</text>')
    svg3.append('</g></svg>')
    (report_dir / "fig_e3_e4_fusion.svg").write_text("\n".join(svg3) + "\n", encoding="utf-8")


def run_e3_e4_eval(
    *,
    v5_out: Path,
    v5_data: Path,
    cr_out: Path,
    cr_final_out: Path,
    bundle_npz: Path,
    report_dir: Path,
    unit_cache_dir: Optional[Path] = None,
    only_fold: Optional[int] = None,
    only_seed: Optional[int] = None,
    aggregate_only: bool = False,
) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    report_dir.mkdir(parents=True, exist_ok=True)
    if unit_cache_dir is not None:
        unit_cache_dir.mkdir(parents=True, exist_ok=True)
    lite = _setup_v5_lite(v5_data, v5_out)
    cr_cache = cr_out / "cache" if (cr_out / "cache" / "extract_f0_s7.npz").is_file() else cr_out
    cf_cache = cr_final_out / "cache"

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    y_all = data["labels"]["soh_target"].numpy().astype(np.float64)
    v_all = data["labels"]["soh_label_valid"].numpy().astype(bool)
    eol_all = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
    groups_all = np.asarray(data["groups"], dtype=np.int64)
    folds_all = np.asarray(data["fold"], dtype=np.int64)
    domains_all = np.asarray(data["domains"], dtype=str)
    with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as f:
        hmap = {int(r["index"]): r["name_sha256"] for r in csv.DictReader(f)}
    hashes_all = [hmap[i] for i in range(578)]
    M_B3 = lite.build_b3_interp_matrix_fp64()
    gram_all = precompute_change_target_gram(y_all, v_all, eol_all, M_B3, PREFIXES)
    w_dict = build_weight_dict(5000)
    w_sub = {"w25": w_dict["w25"], "w50": w_dict["w50"], "w100": w_dict["w100"]}

    with np.load(bundle_npz, allow_pickle=False) as zb:
        feat_mode = str(zb["mode"][0])
        raw_valid = zb["raw_valid"].astype(bool)
        raw_resp = zb["raw_resp"].astype(np.float64)
        raw_key = zb["raw_key"].astype(np.float64)
        strata = zb["strata"]
        U_all = zb["U"].astype(np.float64)
        U_m_all = zb["U_mask"].astype(bool)
        R_all = zb["R"].astype(np.float64)
        R_m_all = zb["R_mask"].astype(bool)
        D_all = zb["D"].astype(np.float64)
        D_m_all = zb["D_mask"].astype(bool)
        D_eqwt_all = zb["D_eqwt"].astype(np.float64)
        D_4stat_all = zb["D_4stat"].astype(np.float64)
        D_shuf_all = zb["D_shuffle"].astype(np.float64)

    arm_names_main = ["M0", "U", "R", "D", "D_eqwt", "D_4stat", "KRR_M0", "KRR_R", "KRR_D"] + list(E4_SCHEMES)
    arm_names_all = arm_names_main + [f"D_shuf_{s}" for s in range(N_SHUFFLES)]
    n_a = len(arm_names_all)
    ai_map = {a: i for i, a in enumerate(arm_names_all)}

    g7_bsq = np.zeros((578, 5, 4, 4), dtype=np.float64)
    br_bsq = np.zeros((n_a, 3, 578, 5, 4, 4), dtype=np.float64)  # w25, w50, w100
    b_n = np.zeros((578, 4, 4), dtype=np.int32)
    row_valid = np.zeros((578, 4), dtype=bool)
    seen = np.zeros((578, 5), dtype=np.int32)

    edf_records: List[Dict[str, Any]] = []
    krr_cfgs: List[Dict[str, Any]] = []
    e4_diags_all: List[Dict[str, Any]] = []
    max_pcg_res = 0.0
    m0_cf_max_diff = 0.0

    fold_list = [only_fold] if only_fold is not None else list(range(5))
    for k in fold_list:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
        held_ids = np.asarray(f_pt["held"], dtype=np.int64)
        n_fit, n_held = len(fit_ids), len(held_ids)
        tr_mac = f_pt["tr"].numpy().astype(np.float64)[:, :, :17]
        ev_mac = f_pt["ev"].numpy().astype(np.float64)[:, :, :17]
        rv_fit = gram_all["row_valid"][fit_ids]
        rw_mat = compute_row_weights(rv_fit)
        vf_flat = rv_fit.reshape(-1)
        G_f = gram_all["G"][fit_ids].reshape(-1, 36, 36)[vf_flat]
        rhs_f = gram_all["rhs"][fit_ids].reshape(-1, 36)[vf_flat]
        c_sq_f = gram_all["c_sq"][fit_ids].reshape(-1)[vf_flat]
        rw_f = rw_mat.reshape(-1)[vf_flat]
        g_fit, g_held = groups_all[fit_ids], groups_all[held_ids]
        g_fit_rows = np.repeat(g_fit, 4)[vf_flat]
        h_fit = [hashes_all[i] for i in fit_ids]
        y_h, v_h, e_h = y_all[held_ids], v_all[held_ids], eol_all[held_ids]
        mp = list(MAIN_PHASE_INDICES)

        seed_pairs = [(SEEDS.index(only_seed), only_seed)] if only_seed is not None else list(enumerate(SEEDS))
        for zi, sd in seed_pairs:
            u_npz = (unit_cache_dir / f"eval_f{k}_s{sd}.npz") if unit_cache_dir is not None else None
            u_json = (unit_cache_dir / f"eval_f{k}_s{sd}.json") if unit_cache_dir is not None else None
            if (aggregate_only or (only_fold is not None and only_seed is not None)) and u_npz is not None and u_npz.is_file() and u_json is not None and u_json.is_file():
                uj = json.loads(u_json.read_text(encoding="utf-8"))
                with np.load(u_npz, allow_pickle=False) as zu:
                    h_i = zu["held_ids"]
                    seen[h_i, zi] += 1
                    if zi == 0:
                        b_n[h_i] = zu["b_n"]
                        row_valid[h_i] = zu["valid_cp"]
                    g7_bsq[h_i, zi] = zu["g7_bsq"]
                    u_br = zu["br_fuse_bsq"]
                    for bi, bnm in enumerate([str(x) for x in zu["branch_names"]]):
                        for wi_i in range(3):
                            br_bsq[ai_map[bnm], wi_i, h_i, zi] = u_br[bi, wi_i]
                edf_records.extend(uj["edf_records"])
                krr_cfgs.extend(uj["krr_cfgs"])
                e4_diags_all.extend(uj["e4_diags"])
                max_pcg_res = max(max_pcg_res, float(uj["max_pcg_res"]))
                m0_cf_max_diff = max(m0_cf_max_diff, float(uj["m0_cf_max_diff"]))
                if only_fold is not None and only_seed is not None:
                    return {"status": "REUSED", "fold": k, "seed": sd}
                continue
            if aggregate_only:
                raise FileNotFoundError(f"Missing unit cache: {u_npz}")
            tu = time.time()
            u_edf: List[Dict[str, Any]] = []
            u_krr: List[Dict[str, Any]] = []
            u_max_res = 0.0
            u_m0_diff = 0.0
            with np.load(cr_cache / f"extract_f{k}_s{sd}.npz", allow_pickle=False) as zex:
                avail_all = zex["avail_re"].astype(bool)
            with np.load(cf_cache / f"basis_f{k}_s{sd}.npz", allow_pickle=False) as zba:
                vb_all = zba["valid_basis"].astype(bool)
            # Rebuild EXACT CR-Final 25-dim common block (guarantees exact M0 = 1158.5791)
            av_f_raw = avail_all[fit_ids][:, :, mp]
            av_h_raw = avail_all[held_ids][:, :, mp]
            av_f = np.zeros_like(av_f_raw)
            av_h = np.zeros_like(av_h_raw)
            for si in range(4):
                _, dm_f, _ = match_donors_fold(tr_mac[:, si, :13], tr_mac[:, si, :13], g_fit, g_fit, av_f_raw[:, si], av_f_raw[:, si], h_fit, is_fit_target=True)
                _, dm_h, _ = match_donors_fold(tr_mac[:, si, :13], ev_mac[:, si, :13], g_fit, g_held, av_f_raw[:, si], av_h_raw[:, si], h_fit, is_fit_target=False)
                av_f[:, si] = av_f_raw[:, si] & dm_f & vb_all[si, mp][None, :]
                av_h[:, si] = av_h_raw[:, si] & dm_h & vb_all[si, mp][None, :]
            s_oh_f = np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (n_fit, 4, 4)).copy()
            s_oh_h = np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (n_held, 4, 4)).copy()
            comm_f = np.concatenate([tr_mac, s_oh_f, av_f.astype(np.float64)], axis=2).reshape(-1, 25)
            comm_h = np.concatenate([ev_mac, s_oh_h, av_h.astype(np.float64)], axis=2).reshape(-1, 25)

            Uf, Uh = U_all[fit_ids].reshape(-1, U_all.shape[2]), U_all[held_ids].reshape(-1, U_all.shape[2])
            Umf, Umh = U_m_all[fit_ids].reshape(-1, U_m_all.shape[2]), U_m_all[held_ids].reshape(-1, U_m_all.shape[2])
            Rf, Rh = R_all[fit_ids].reshape(-1, R_all.shape[2]), R_all[held_ids].reshape(-1, R_all.shape[2])
            Rmf, Rmh = R_m_all[fit_ids].reshape(-1, R_m_all.shape[2]), R_m_all[held_ids].reshape(-1, R_m_all.shape[2])
            Df, Dh = D_all[fit_ids].reshape(-1, D_all.shape[2]), D_all[held_ids].reshape(-1, D_all.shape[2])
            Dmf, Dmh = D_m_all[fit_ids].reshape(-1, D_m_all.shape[2]), D_m_all[held_ids].reshape(-1, D_m_all.shape[2])
            Deqf, Deqh = D_eqwt_all[fit_ids].reshape(-1, D_eqwt_all.shape[2]), D_eqwt_all[held_ids].reshape(-1, D_eqwt_all.shape[2])
            D4f, D4h = D_4stat_all[fit_ids].reshape(-1, D_4stat_all.shape[2]), D_4stat_all[held_ids].reshape(-1, D_4stat_all.shape[2])

            specs: Dict[str, Tuple[List[np.ndarray], List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]], List[Sequence[int]]]] = {
                "M0": ([comm_f], [comm_h], [None], [None], [COMMON_BIN_COLS]),
                "U": ([comm_f, Uf], [comm_h, Uh], [None, Umf], [None, Umh], [COMMON_BIN_COLS, (0, 12, 24)]),
                "R": ([comm_f, Uf, Rf], [comm_h, Uh, Rh], [None, Umf, Rmf], [None, Umh, Rmh], [COMMON_BIN_COLS, (0, 12, 24), ()]),
                "D": ([comm_f, Uf, Rf, Df], [comm_h, Uh, Rh, Dh], [None, Umf, Rmf, Dmf], [None, Umh, Rmh, Dmh], [COMMON_BIN_COLS, (0, 12, 24), (), ()]),
                "D_eqwt": ([comm_f, Uf, Rf, Deqf], [comm_h, Uh, Rh, Deqh], [None, Umf, Rmf, Dmf], [None, Umh, Rmh, Dmh], [COMMON_BIN_COLS, (0, 12, 24), (), ()]),
                "D_4stat": ([comm_f, Uf, D4f], [comm_h, Uh, D4h], [None, Umf, np.repeat(Dmf[:, ::2], 2, axis=1) if False else np.concatenate([Dmf[:, i*Dmf.shape[1]//3:(i+1)*Dmf.shape[1]//3] for i in range(3) for _ in range(2)], axis=1)], [None, Umh, np.concatenate([Dmh[:, i*Dmh.shape[1]//3:(i+1)*Dmh.shape[1]//3] for i in range(3) for _ in range(2)], axis=1)], [COMMON_BIN_COLS, (0, 12, 24), ()]),
            }
            for sh in range(N_SHUFFLES):
                sf = D_shuf_all[fit_ids, :, sh].reshape(-1, D_all.shape[2])
                sh_a = D_shuf_all[held_ids, :, sh].reshape(-1, D_all.shape[2])
                specs[f"D_shuf_{sh}"] = ([comm_f, Uf, Rf, sf], [comm_h, Uh, Rh, sh_a], [None, Umf, Rmf, Dmf], [None, Umh, Rmh, Dmh], [COMMON_BIN_COLS, (0, 12, 24), (), ()])

            e4_feats, e4_diag = _build_e4_prefix_features_fold(raw_valid, raw_resp, raw_key, strata, fit_ids, held_ids, k, sd)
            for sc in E4_SCHEMES:
                ef, eh, emf, emh = e4_feats[sc]
                specs[sc] = ([comm_f, Uf, ef], [comm_h, Uh, eh], [None, Umf, emf], [None, Umh, emh], [COMMON_BIN_COLS, (0, 12, 24), ()])

            branches: Dict[str, np.ndarray] = {}
            scaled_for_krr: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for anm, (bf, bh, mf, mh, bins) in specs.items():
                zf, zh, _ = fit_apply_block_scaler(bf, bh, mf, mh, bins, vf_flat)
                W, b, info = solve_ridge_knots_pcg(zf[vf_flat], G_f, rhs_f, rw_f, lam=PRIMARY_LAM, tol=1e-9, max_iter=3000)
                assert info["converged"], f"PCG failed on {anm} f{k}_s{sd}: {info['rel_res']}"
                u_max_res = max(u_max_res, float(info["rel_res"]))
                kh = (zh @ W + b[None, :]).reshape(n_held, 4, 36)
                branches[anm] = kh @ M_B3
                if anm in ("M0", "R", "D"):
                    scaled_for_krr[anm] = (zf[vf_flat], zh)
                if anm in arm_names_main:
                    act = np.max(np.abs(zf[vf_flat]), axis=0) > 1e-12
                    Za = zf[vf_flat][:, act]
                    if Za.shape[1] <= 128:
                        eo = compute_edf_exact_small(Za, G_f, rw_f, (PRIMARY_LAM,))
                    else:
                        eo = compute_edf_slq(Za, G_f, rw_f, (PRIMARY_LAM,), rng_seed=202709 + k * 1000 + sd, primary_lam=PRIMARY_LAM)
                    u_edf.append({"fold": k, "seed": sd, "arm": anm, "lam": PRIMARY_LAM, "d_act": eo["d_act"], "edf": eo["edf"][PRIMARY_LAM], "method": eo["method"]})

            # Cross-check M0 knots parity vs CR-Final fit_f{k}_s{sd}.npz
            with np.load(cf_cache / f"fit_f{k}_s{sd}.npz", allow_pickle=False) as zcf:
                cf_names = [str(x) for x in zcf["arm_names"]]
                m0_cf_d = zcf["knots_main"][cf_names.index("M0")] @ M_B3
                u_m0_diff = max(u_m0_diff, float(np.max(np.abs(branches["M0"] - m0_cf_d))))

            # RBF Kernel Ridge (inner 4-fold GroupCV) on M0, R, D
            for base_nm in ("M0", "R", "D"):
                knm = f"KRR_{base_nm}"
                zf_k, zh_k = scaled_for_krr[base_nm]
                kh_k, Phi_f_k, kinfo = rbf_krr_fit_predict(zf_k, zh_k, G_f, rhs_f, c_sq_f, rw_f, g_fit_rows)
                branches[knm] = kh_k.reshape(n_held, 4, 36) @ M_B3
                u_krr.append({"fold": k, "seed": sd, "arm": knm, **kinfo})
                # Compute KRR EDF using dual/primal SLQ on Phi_f_k
                eo_k = compute_edf_slq(
                    Phi_f_k, G_f, rw_f, (kinfo["lam"],), rng_seed=202711 + k * 1000 + sd,
                    primary_lam=kinfo["lam"], probe_schedule=(16, 32), m_step_init=40, m_step_ext=60,
                )
                u_edf.append({"fold": k, "seed": sd, "arm": knm, "lam": kinfo["lam"], "d_act": int(Phi_f_k.shape[1]), "edf": eo_k["edf"][kinfo["lam"]], "method": eo_k["method"]})

            # Score exact fusion on G7 (w25, w50, w100)
            g7_d = torch.load(v5_out / f"f{k}_s{sd}_G7" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64)
            f_res = score_fusion_unit(y_h, v_h, e_h, g7_d, branches["M0"], branches, w_sub, PREFIXES, decompose_weights=())
            elapsed_u = round(time.time() - tu, 2)
            if u_npz is not None and u_json is not None:
                tmp_npz = u_npz.with_name(u_npz.stem + ".tmp.npz")
                tmp_json = u_json.with_name(u_json.stem + ".tmp.json")
                np.savez(
                    tmp_npz,
                    held_ids=held_ids,
                    b_n=f_res["b_n"],
                    valid_cp=f_res["valid_cp"],
                    g7_bsq=f_res["g7_bsq"],
                    branch_names=np.asarray(f_res["branch_names"], dtype=str),
                    br_fuse_bsq=f_res["br_fuse_bsq"],
                )
                os.replace(tmp_npz, u_npz)
                tmp_json.write_text(
                    json.dumps(
                        {
                            "fold": k, "seed": sd,
                            "edf_records": u_edf, "krr_cfgs": u_krr, "e4_diags": e4_diag,
                            "max_pcg_res": u_max_res, "m0_cf_max_diff": u_m0_diff,
                            "elapsed_sec": elapsed_u,
                        },
                        default=lambda o: o.item() if hasattr(o, "item") else str(o),
                    ) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp_json, u_json)
            print(f"[EVAL] f{k}_s{sd} done in {elapsed_u:.1f}s | max_res={u_max_res:.2e} | M0_cf_diff={u_m0_diff:.2e}", flush=True)
            if only_fold is not None and only_seed is not None:
                return {"status": "DONE", "fold": k, "seed": sd, "max_pcg_res": u_max_res, "m0_cf_max_diff": u_m0_diff, "elapsed_sec": elapsed_u}
            edf_records.extend(u_edf)
            krr_cfgs.extend(u_krr)
            e4_diags_all.extend(e4_diag)
            max_pcg_res = max(max_pcg_res, u_max_res)
            m0_cf_max_diff = max(m0_cf_max_diff, u_m0_diff)
            seen[held_ids, zi] += 1
            if zi == 0:
                b_n[held_ids] = f_res["b_n"]
                row_valid[held_ids] = f_res["valid_cp"]
            g7_bsq[held_ids, zi] = f_res["g7_bsq"]
            for bi, bnm in enumerate(f_res["branch_names"]):
                for wi_i in range(3):
                    br_bsq[ai_map[bnm], wi_i, held_ids, zi] = f_res["br_fuse_bsq"][bi, wi_i]

    assert bool((seen == 1).all()) and int(row_valid.sum()) == 2309
    assert [int(row_valid[:, i].sum()) for i in range(4)] == [578, 578, 575, 578]
    n_tot = np.maximum(b_n.sum(axis=-1), 1)
    cnt_p = row_valid.sum(axis=1)

    def _cs(bsq: np.ndarray) -> np.ndarray:
        return np.where(row_valid[:, None, :, None], bsq / n_tot[:, None, :, None], 0.0).sum(axis=(2, 3)) / cnt_p[:, None]

    g7_cs = _cs(g7_bsq)
    w_cs = {(nm, wi): _cs(br_bsq[ai_map[nm], wi]) for nm in arm_names_all for wi in range(3)}

    # Hard baseline parity check (tol = 0.01)
    got_g7 = float(g7_cs.mean())
    got_m0 = float(w_cs[("M0", 2)].mean())
    got_w25 = float(w_cs[("M0", 0)].mean())
    got_w50 = float(w_cs[("M0", 1)].mean())
    for lbl, gval, rval in (("G7", got_g7, HIST_REFS["G7"]), ("M0", got_m0, HIST_REFS["M0"]), ("F_M0_w25", got_w25, HIST_REFS["F_M0_w25"]), ("F_M0_w50", got_w50, HIST_REFS["F_M0_w50"])):
        assert abs(gval - rval) <= 0.01, f"Baseline parity FAIL {lbl}: got={gval:.6f} vs ref={rval:.6f}"
    (report_dir / "e3_baseline_check.json").write_text(json.dumps({
        "status": "PASS", "tol": 0.01, "valid_prefix_pairs": 2309,
        "valid_by_S": [578, 578, 575, 578],
        "G7": got_g7, "M0_raw": got_m0, "F_M0_w25": got_w25, "F_M0_w50": got_w50,
        "m0_vs_cr_final_delta_max_abs": m0_cf_max_diff, "max_pcg_rel_res": max_pcg_res,
    }, indent=2) + "\n", encoding="utf-8")

    # Shared 10,000-draw paired cluster x seed bootstrap
    bw = make_shared_bootstrap_weights(groups_all, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, n_seeds=5)
    shuf_w25 = np.mean([w_cs[(f"D_shuf_{s}", 0)] for s in range(N_SHUFFLES)], axis=0)
    shuf_w50 = np.mean([w_cs[(f"D_shuf_{s}", 1)] for s in range(N_SHUFFLES)], axis=0)
    shuf_w100 = np.mean([w_cs[(f"D_shuf_{s}", 2)] for s in range(N_SHUFFLES)], axis=0)

    def _mk(defs: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, Any]]:
        return {k: paired_stat_summary(c - x, c, bw) for k, (c, x) in defs.items()}

    famE3_raw = _mk({
        "F_D_vs_F_M0": (w_cs[("M0", 0)], w_cs[("D", 0)]),
        "F_D_vs_F_U": (w_cs[("U", 0)], w_cs[("D", 0)]),
        "F_D_vs_F_R": (w_cs[("R", 0)], w_cs[("D", 0)]),
        "F_D_vs_G7": (g7_cs, w_cs[("D", 0)]),
        "F_D_vs_F_Dshuf": (shuf_w25, w_cs[("D", 0)]),
    })
    cE3, sE3 = compute_family_max_t(famE3_raw)

    famE3_sec = _mk({
        "w50_D_vs_M0": (w_cs[("M0", 1)], w_cs[("D", 1)]),
        "w50_D_vs_R": (w_cs[("R", 1)], w_cs[("D", 1)]),
        "w50_D_vs_Dshuf": (shuf_w50, w_cs[("D", 1)]),
        "raw_D_vs_M0": (w_cs[("M0", 2)], w_cs[("D", 2)]),
        "w25_KRR_D_vs_KRR_M0": (w_cs[("KRR_M0", 0)], w_cs[("KRR_D", 0)]),
        "w25_KRR_D_vs_KRR_R": (w_cs[("KRR_R", 0)], w_cs[("KRR_D", 0)]),
        "w25_KRR_M0_vs_M0": (w_cs[("M0", 0)], w_cs[("KRR_M0", 0)]),
        "w25_R_vs_U": (w_cs[("U", 0)], w_cs[("R", 0)]),
        "w25_D_vs_Deqwt": (w_cs[("D_eqwt", 0)], w_cs[("D", 0)]),
        "w25_D_vs_D4stat": (w_cs[("D_4stat", 0)], w_cs[("D", 0)]),
    })

    famE4_raw = _mk({
        "F_proto_vs_ref3": (w_cs[("E4_ref_first3", 0)], w_cs[("E4_proto_kernel", 0)]),
        "F_proto_vs_mean": (w_cs[("E4_hist_mean", 0)], w_cs[("E4_proto_kernel", 0)]),
        "F_proto_vs_recent": (w_cs[("E4_hist_recent", 0)], w_cs[("E4_proto_kernel", 0)]),
        "F_proto_vs_exp": (w_cs[("E4_hist_exp_decay", 0)], w_cs[("E4_proto_kernel", 0)]),
        "F_proto_vs_shuf": (w_cs[("E4_proto_shuffle", 0)], w_cs[("E4_proto_kernel", 0)]),
        "F_proto_vs_M0": (w_cs[("M0", 0)], w_cs[("E4_proto_kernel", 0)]),
        "F_proto_vs_G7": (g7_cs, w_cs[("E4_proto_kernel", 0)]),
    })
    cE4, sE4 = compute_family_max_t(famE4_raw)

    # Save summaries
    def _emit_paired(path: Path, fam: str, raw_d: Dict[str, Any], sim_d: Optional[Dict[str, Any]]) -> None:
        rows = []
        for k, v in raw_d.items():
            sr = sim_d[k] if sim_d is not None else {"sim95_lo": v["ci95_lo"], "sim95_hi": v["ci95_hi"], "p_adj": float("nan"), "c_crit": float("nan"), "classification": "EXPLORATORY"}
            rows.append({
                "family": fam, "comparison": k, "cells": v["n_cells"],
                "gain": v["gain"], "rel_drop_pct": v["rel_drop_pct"],
                "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"],
                "sim95_lo": sr["sim95_lo"], "sim95_hi": sr["sim95_hi"],
                "p_adj": sr["p_adj"], "c_crit": sr["c_crit"],
                "seeds_positive": v["seeds_positive"], "cells_positive": v["cells_positive"],
                "s7": v["s7"], "s42": v["s42"], "s123": v["s123"], "s2024": v["s2024"], "s3407": v["s3407"],
                "classification": sr["classification"],
            })
        write_csv(path, rows)

    _emit_paired(report_dir / "e3_paired.csv", "E3_primary", famE3_raw, sE3)
    # Append secondary rows
    with (report_dir / "e3_paired.csv").open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["family", "comparison", "cells", "gain", "rel_drop_pct", "ci95_lo", "ci95_hi", "sim95_lo", "sim95_hi", "p_adj", "c_crit", "seeds_positive", "cells_positive", "s7", "s42", "s123", "s2024", "s3407", "classification"])
        for k, v in famE3_sec.items():
            w.writerow({
                "family": "E3_secondary", "comparison": k, "cells": v["n_cells"],
                "gain": v["gain"], "rel_drop_pct": v["rel_drop_pct"],
                "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"],
                "sim95_lo": v["ci95_lo"], "sim95_hi": v["ci95_hi"],
                "p_adj": float("nan"), "c_crit": float("nan"),
                "seeds_positive": v["seeds_positive"], "cells_positive": v["cells_positive"],
                "s7": v["s7"], "s42": v["s42"], "s123": v["s123"], "s2024": v["s2024"], "s3407": v["s3407"],
                "classification": "EXPLORATORY",
            })
    _emit_paired(report_dir / "e4_paired.csv", "E4_primary", famE4_raw, sE4)

    # Model summary tables + EDF
    edf_map: Dict[str, List[float]] = defaultdict(list)
    dact_map: Dict[str, List[int]] = defaultdict(list)
    for r in edf_records:
        edf_map[r["arm"]].append(float(r["edf"]))
        dact_map[r["arm"]].append(int(r["d_act"]))
    e3_ms = [{"arm": "G7", "w25_mse": got_g7, "w50_mse": got_g7, "raw_mse": got_g7, "d_act": "N/A", "edf_mean": "N/A"}]
    for nm in ("M0", "U", "R", "D", "D_eqwt", "D_4stat", "KRR_M0", "KRR_R", "KRR_D"):
        e3_ms.append({
            "arm": nm,
            "w25_mse": float(w_cs[(nm, 0)].mean()),
            "w50_mse": float(w_cs[(nm, 1)].mean()),
            "raw_mse": float(w_cs[(nm, 2)].mean()),
            "d_act": float(np.mean(dact_map[nm])) if dact_map[nm] else float("nan"),
            "edf_mean": float(np.mean(edf_map[nm])) if edf_map[nm] else float("nan"),
        })
    e3_ms.append({"arm": "D_shuf_mean20", "w25_mse": float(shuf_w25.mean()), "w50_mse": float(shuf_w50.mean()), "raw_mse": float(shuf_w100.mean()), "d_act": float(np.mean(dact_map["D"])), "edf_mean": float(np.mean(edf_map["D"]))})
    write_csv(report_dir / "e3_models_summary.csv", e3_ms)
    write_csv(report_dir / "e3_edf.csv", edf_records)
    write_csv(report_dir / "e3_krr_inner_cv.csv", krr_cfgs)

    e4_ms = []
    for nm in ("M0",) + E4_SCHEMES:
        e4_ms.append({
            "arm": nm, "w25_mse": float(w_cs[(nm, 0)].mean()),
            "w50_mse": float(w_cs[(nm, 1)].mean()),
            "raw_mse": float(w_cs[(nm, 2)].mean()),
            "edf_mean": float(np.mean(edf_map[nm])) if edf_map[nm] else float("nan"),
        })
    write_csv(report_dir / "e4_models_summary.csv", e4_ms)

    # E4 matching diagnostics aggregated by stratum
    ed_rows = []
    for st_nm in ("ALL", "same_proxy", "changed_proxy", "unknown"):
        sub = e4_diags_all if st_nm == "ALL" else [r for r in e4_diags_all if r["stratum"] == st_nm]
        if not sub:
            ed_rows.append({"stratum": st_nm, "n_events_ge2hist": 0, "n_cand_med": float("nan"), "tv_med": float("nan"), "tv_p90": float("nan"), "ess_med": float("nan"), "readout_diff_l2_med": float("nan")})
        else:
            ed_rows.append({
                "stratum": st_nm, "n_events_ge2hist": len(sub),
                "n_cand_med": float(np.median([r["n_cand"] for r in sub])),
                "tv_med": float(np.median([r["tv"] for r in sub])),
                "tv_p90": float(np.percentile([r["tv"] for r in sub], 90)),
                "ess_med": float(np.median([r["ess"] for r in sub])),
                "readout_diff_l2_med": float(np.median([r["readout_diff_l2"] for r in sub])),
            })
    write_csv(report_dir / "e4_matching_diagnostics.csv", ed_rows)

    # Domains, Bands, Sensitivity
    dom_rows = []
    for d in ["ALL"] + sorted(set(domains_all.tolist())):
        m = np.ones(578, dtype=bool) if d == "ALL" else (domains_all == d)
        for nm in ("G7", "M0", "U", "R", "D", "KRR_D", "E4_proto_kernel", "E4_ref_first3"):
            arr = g7_cs if nm == "G7" else w_cs[(nm, 0)]
            dom_rows.append({"domain": d, "cells": int(m.sum()), "arm": nm, "w25_mse": float(arr[m].mean()), "gain_vs_M0_w25": float((w_cs[("M0", 0)][m] - arr[m]).mean())})
    write_csv(report_dir / "e3_domains.csv", dom_rows)

    band_rows = []
    for lbl, c_b, x_b in (
        ("F_w25(D)_vs_F_w25(M0)", br_bsq[ai_map["M0"], 0], br_bsq[ai_map["D"], 0]),
        ("F_w25(D)_vs_F_w25(R)", br_bsq[ai_map["R"], 0], br_bsq[ai_map["D"], 0]),
        ("F_w25(D)_vs_G7", g7_bsq, br_bsq[ai_map["D"], 0]),
        ("F_w25(E4_proto)_vs_ref3", br_bsq[ai_map["E4_ref_first3"], 0], br_bsq[ai_map["E4_proto_kernel"], 0]),
    ):
        cc = np.where(row_valid[:, None, :, None], (c_b - x_b) / n_tot[:, None, :, None], 0.0).sum(axis=2) / cnt_p[:, None, None]
        for bi, bn in enumerate(BAND_NAMES):
            band_rows.append({"comparison": lbl, "band": bn, "contribution": float(cc[:, :, bi].mean())})
    write_csv(report_dir / "e3_bands.csv", band_rows)

    # Sensitivity: drops (no_SNL, no_RWTH, no_SNL_and_RWTH, no_group_89), per-S, worst domain, LOSO/LOCO
    sens_rows = []
    drops = [
        ("no_SNL", domains_all != "SNL"),
        ("no_RWTH", domains_all != "RWTH"),
        ("no_SNL_and_RWTH", (domains_all != "SNL") & (domains_all != "RWTH")),
        ("no_group_89", groups_all != 89),
    ]
    for dnm, dm in drops:
        for cnm, mat in (
            ("F_D_vs_F_M0", w_cs[("M0", 0)] - w_cs[("D", 0)]),
            ("F_D_vs_F_R", w_cs[("R", 0)] - w_cs[("D", 0)]),
            ("F_D_vs_G7", g7_cs - w_cs[("D", 0)]),
            ("F_proto_vs_ref3", w_cs[("E4_ref_first3", 0)] - w_cs[("E4_proto_kernel", 0)]),
        ):
            ps = mat[dm].mean(axis=0)
            sens_rows.append({"kind": "drop", "label": dnm, "comparison": cnm, "cells": int(dm.sum()), "gain": float(ps.mean()), "seeds_positive": int((ps > 0).sum())})
    # Per prefix S
    for si, S in enumerate(PREFIXES):
        vm = row_valid[:, si]
        for cnm, cb, xb in (("F_D_vs_F_M0", br_bsq[ai_map["M0"], 0], br_bsq[ai_map["D"], 0]), ("F_D_vs_F_R", br_bsq[ai_map["R"], 0], br_bsq[ai_map["D"], 0]), ("F_proto_vs_ref3", br_bsq[ai_map["E4_ref_first3"], 0], br_bsq[ai_map["E4_proto_kernel"], 0])):
            cs_s = np.where(vm[:, None], (cb[:, :, si].sum(axis=2) - xb[:, :, si].sum(axis=2)) / n_tot[:, None, si], 0.0)
            ps = cs_s[vm].mean(axis=0)
            sens_rows.append({"kind": "per_S", "label": f"S={S}", "comparison": cnm, "cells": int(vm.sum()), "gain": float(ps.mean()), "seeds_positive": int((ps > 0).sum())})
    # Worst domain & LOSO/LOCO
    for cnm, mat in (("F_D_vs_F_M0", w_cs[("M0", 0)] - w_cs[("D", 0)]), ("F_D_vs_F_R", w_cs[("R", 0)] - w_cs[("D", 0)]), ("F_proto_vs_ref3", w_cs[("E4_ref_first3", 0)] - w_cs[("E4_proto_kernel", 0)])):
        dw = sorted((float(mat[domains_all == d].mean()), d) for d in set(domains_all.tolist()))[0]
        sens_rows.append({"kind": "worst_domain", "label": dw[1], "comparison": cnm, "cells": int((domains_all == dw[1]).sum()), "gain": dw[0], "seeds_positive": int((mat[domains_all == dw[1]].mean(axis=0) > 0).sum())})
        lo_s, hi_s, lo_g, hi_g = loso_loco_ranges(mat, groups_all)
        sens_rows.append({"kind": "loso_loco", "label": f"LOSO[{lo_s:.2f},{hi_s:.2f}]_LOCO[{lo_g:.2f},{hi_g:.2f}]", "comparison": cnm, "cells": 578, "gain": float(mat.mean()), "seeds_positive": int((mat.mean(axis=0) > 0).sum())})
    write_csv(report_dir / "e3_sensitivity.csv", sens_rows)

    # Save compact anonymous verification table (zero IDs, waveforms, or weights)
    anon_arms = ["G7", "M0", "U", "R", "D", "D_eqwt", "D_4stat", "KRR_M0", "KRR_R", "KRR_D"] + list(E4_SCHEMES)
    with gzip.open(report_dir / "anon_e3_e4_grid.csv.gz", "wt", encoding="utf-8", newline="") as gf:
        w = csv.writer(gf)
        w.writerow(["anon_cell", "seed", "arm", "weight", "mse_x1e6"])
        for anm in anon_arms:
            for wi, wn in enumerate(("w25", "w50", "w100")):
                arr = g7_cs if anm == "G7" else w_cs[(anm, wi)]
                for ci in range(578):
                    for zi, sd in enumerate(SEEDS):
                        w.writerow([ci, sd, anm, wn, f"{arr[ci, zi]:.6f}"])
        for ci in range(578):
            for zi, sd in enumerate(SEEDS):
                w.writerow([ci, sd, "D_shuf_mean20", "w25", f"{shuf_w25[ci, zi]:.6f}"])

    # Verdicts (strictly following prompt E3 & E4 criteria)
    e3_pass_all = all(sE3[k]["classification"] == "SUPPORTED" for k in ("F_D_vs_F_M0", "F_D_vs_F_U", "F_D_vs_F_R", "F_D_vs_G7", "F_D_vs_F_Dshuf"))
    e3_beat_m0 = sE3["F_D_vs_F_M0"]["classification"] == "SUPPORTED"
    e3_beat_r = sE3["F_D_vs_F_R"]["classification"] == "SUPPORTED"
    e3_beat_u = sE3["F_D_vs_F_U"]["classification"] == "SUPPORTED"
    if e3_pass_all:
        e3_verdict = "SUPPORTED_RESPONSE_EVOLUTION_INCREMENT"
    elif (not e3_beat_m0) and sE3["F_D_vs_G7"]["classification"] == "SUPPORTED":
        e3_verdict = "PAUSE_PHYSICS_G7_ONLY_NOT_M0"
    elif e3_beat_u and (not e3_beat_r):
        e3_verdict = "RESPONSE_LEVEL_ONLY_NOT_EVOLUTION"
    else:
        e3_verdict = "HOLD_INSUFFICIENT"

    e4_pass = all(sE4[k]["classification"] == "SUPPORTED" for k in ("F_proto_vs_ref3", "F_proto_vs_mean", "F_proto_vs_recent", "F_proto_vs_exp", "F_proto_vs_shuf"))
    e4_verdict = "SUPPORTED_CROSS_CYCLE_MATCHING" if e4_pass else "STOP_CROSS_ATTENTION_HOLD"

    dec = {
        "e3_feature_mode": feat_mode,
        "e3_verdict": e3_verdict,
        "e4_verdict": e4_verdict,
        "e3_primary_cls": {k: v["classification"] for k, v in sE3.items()},
        "e4_primary_cls": {k: v["classification"] for k, v in sE4.items()},
        "critical_values": {"E3": cE3, "E4": cE4},
        "start_next_arch_stage": False,
        "val_accessed": False,
        "test_accessed": False,
        "elapsed_eval_sec": round(time.time() - t0, 2),
    }
    (report_dir / "decision.json").write_text(json.dumps(dec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render 3 SVGs (if e1_coverage_matrix.csv and e2_basis_identifiability.csv are present in report_dir)
    cov_p = report_dir / "e1_coverage_matrix.csv"
    e2_p = report_dir / "e2_basis_identifiability.csv"
    if cov_p.is_file() and e2_p.is_file():
        with cov_p.open(encoding="utf-8") as f:
            cov_s100 = [r for r in csv.DictReader(f) if int(r["S"]) == 100]
        with e2_p.open(encoding="utf-8") as f:
            e2_b = list(csv.DictReader(f))
        _render_svgs(
            report_dir, cov_s100, e2_b,
            {k: {**famE3_raw[k], **sE3[k]} for k in famE3_raw},
            {k: {**famE4_raw[k], **sE4[k]} for k in famE4_raw},
        )
    return dec


def verify_offline(report_dir: Path, assignment_csv: Path) -> Dict[str, Any]:
    """Offline independent recomputation from anon_e3_e4_grid.csv.gz + manifest SHA256 audit."""
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = {int(r["index"]): int(r["group"]) for r in csv.DictReader(f)}
    assert len(assign) == 578
    groups = np.array([assign[i] for i in range(578)], dtype=np.int64)
    assert len(np.unique(groups)) == 271

    man = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    for fn, exp_sha in man["files"].items():
        fp = report_dir / fn
        assert fp.is_file(), f"Missing manifest file: {fn}"
        assert sha256_file(fp) == exp_sha, f"SHA mismatch: {fn}"

    s2i = {s: i for i, s in enumerate(SEEDS)}
    grid: Dict[Tuple[str, str], np.ndarray] = {}
    with gzip.open(report_dir / "anon_e3_e4_grid.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            k = (r["arm"], r["weight"])
            if k not in grid:
                grid[k] = np.full((578, 5), np.nan, dtype=np.float64)
            grid[k][int(r["anon_cell"]), s2i[int(r["seed"])]] = float(r["mse_x1e6"])
    for k, arr in grid.items():
        assert np.all(np.isfinite(arr)), f"NaN in anon grid for {k}"

    # Verify baseline parity
    assert abs(float(grid[("G7", "w100")].mean()) - HIST_REFS["G7"]) <= 0.01
    assert abs(float(grid[("M0", "w100")].mean()) - HIST_REFS["M0"]) <= 0.01
    assert abs(float(grid[("M0", "w25")].mean()) - HIST_REFS["F_M0_w25"]) <= 0.01
    assert abs(float(grid[("M0", "w50")].mean()) - HIST_REFS["F_M0_w50"]) <= 0.01

    bw = make_shared_bootstrap_weights(groups, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, n_seeds=5)
    def _mk(defs):
        return {k: paired_stat_summary(c - x, c, bw) for k, (c, x) in defs.items()}

    fE3 = _mk({
        "F_D_vs_F_M0": (grid[("M0", "w25")], grid[("D", "w25")]),
        "F_D_vs_F_U": (grid[("U", "w25")], grid[("D", "w25")]),
        "F_D_vs_F_R": (grid[("R", "w25")], grid[("D", "w25")]),
        "F_D_vs_G7": (grid[("G7", "w25")], grid[("D", "w25")]),
        "F_D_vs_F_Dshuf": (grid[("D_shuf_mean20", "w25")], grid[("D", "w25")]),
    })
    _, sE3 = compute_family_max_t(fE3)
    fE4 = _mk({
        "F_proto_vs_ref3": (grid[("E4_ref_first3", "w25")], grid[("E4_proto_kernel", "w25")]),
        "F_proto_vs_mean": (grid[("E4_hist_mean", "w25")], grid[("E4_proto_kernel", "w25")]),
        "F_proto_vs_recent": (grid[("E4_hist_recent", "w25")], grid[("E4_proto_kernel", "w25")]),
        "F_proto_vs_exp": (grid[("E4_hist_exp_decay", "w25")], grid[("E4_proto_kernel", "w25")]),
        "F_proto_vs_shuf": (grid[("E4_proto_shuffle", "w25")], grid[("E4_proto_kernel", "w25")]),
        "F_proto_vs_M0": (grid[("M0", "w25")], grid[("E4_proto_kernel", "w25")]),
        "F_proto_vs_G7": (grid[("G7", "w25")], grid[("E4_proto_kernel", "w25")]),
    })
    _, sE4 = compute_family_max_t(fE4)

    for fn, sd in (("e3_paired.csv", sE3), ("e4_paired.csv", sE4)):
        with (report_dir / fn).open(encoding="utf-8", newline="") as f:
            pub = {r["comparison"]: r for r in csv.DictReader(f) if "primary" in r["family"]}
        for k, sr in sd.items():
            pr = pub[k]
            np.testing.assert_allclose(sr["sim95_lo"], float(pr["sim95_lo"]), atol=1e-4)
            np.testing.assert_allclose(sr["sim95_hi"], float(pr["sim95_hi"]), atol=1e-4)
            assert sr["classification"] == pr["classification"]

    dec_pub = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))
    for k, sr in sE3.items():
        assert sr["classification"] == dec_pub["e3_primary_cls"][k]
    for k, sr in sE4.items():
        assert sr["classification"] == dec_pub["e4_primary_cls"][k]

    return {"status": "PASS", "e3_verdict": dec_pub["e3_verdict"], "e4_verdict": dec_pub["e4_verdict"], "grid_pairs": len(grid)}
