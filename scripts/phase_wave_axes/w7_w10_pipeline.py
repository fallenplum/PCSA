"""Parallel, resumable CPU pipeline for PCSA W7-W10 (Train_578 only; zero NN training)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import gzip
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_cr_probe.probe_solver import precompute_change_target_gram
from scripts.phase_cr_probe.stats_and_report import BAND_EDGES, BAND_NAMES, compute_traj_band_stats_np

B3_KNOTS_36: Tuple[int, ...] = tuple(range(5, 101, 5)) + tuple(range(125, 401, 25)) + (500, 1000, 2000, 5000)


def build_b3_interp_matrix_np(max_h: int = 5000) -> np.ndarray:
    """Pure-NumPy B3 [36, 5000] piecewise-linear interpolation matrix matching decoders.py (float32->float64)."""
    ks = B3_KNOTS_36
    K = len(ks)
    M = np.zeros((K, max_h), dtype=np.float32)
    for h in range(1, max_h + 1):
        col = h - 1
        if h <= ks[0]:
            M[0, col] = float(h) / float(ks[0])
        elif h <= ks[-1]:
            for j in range(1, K):
                if h <= ks[j]:
                    span = float(ks[j] - ks[j - 1])
                    w1 = float(h - ks[j - 1]) / span
                    M[j - 1, col] = 1.0 - w1
                    M[j, col] = w1
                    break
        else:
            M[K - 1, col] = 1.0
    return M.astype(np.float64)
from scripts.phase_wave_axes.io_guard import (
    assert_train578_path_allowed,
    atomic_write_npz,
    load_assignment_verified,
    sha256_file,
    write_csv_lf,
    write_gzip_csv_lf,
    write_json_lf,
    write_text_lf,
)
from scripts.phase_wave_axes.krr_fusion import (
    ADDCV_ALPHAS,
    GAMMA_SENS_P,
    NYSTROM_LANDMARKS,
    P_LAM_GRID,
    STAGE1_GAMMA,
    STAGE1_P_LAM,
    STAGE1_T_LAM,
    T_LAM_GRID,
    fit_predict_p_arm,
    fit_predict_t_arm,
    fit_transform_blocks_list,
)
from scripts.phase_wave_axes.raw_axes_extract import (
    BQUAL_BINARY_COLS,
    C39_BINARY_COLS,
    PREFIXES,
    extract_all_train578_blind,
    sign_swap_mean,
)
from scripts.phase_wave_axes.stats_and_svg import (
    ANON_GROUP_SEED,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    compute_family_from_group_records,
    evaluate_decision,
    make_anon_group_map,
    render_fig1_axes_fusion_svg,
    render_fig2_domain_horizon_coverage_svg,
)
from scripts.phase_wave_increment.eval_pipeline import (
    S50_IDX,
    _build_stage_masks,
    _deterministic_disjoint_pairs,
    _load_v5b_labels_for_scorer,
    _pair_metrics_by_group,
    _verify_pair_metrics_with_core,
)
from scripts.phase_wave_increment.krr_engine import _sq_dists
from scripts.phase_wave_increment.w2_features import N_BLOCKS, _contiguous_runs_for_dir, _cycle_agg_med
from scripts.phase_wave_info.w4_rescore import cut_five_subsets, rescore_oof_version
from scripts.phase_wave_info.wave_controls import b0_slice

CODE_VERSION = "phase_wave_axes_v1.0.0"
TRAIN_PT_SHA = "5cb831745a6427dce98797026a5fb9db19c0dfbff8baa90a17d3876820738b16"
PREPARED_SHA = "a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f"
W2_WB_SHA = "d42c4a9b64056906bded65ed3937e6aaf65614b85692f1d24ee59156eb416e5c"
W6_VW_SHA = "87fdc609d36792b0dcab53e197b96770459963a7d946d938e40b885e64aefd99"
W5_LB_SHA = "42f920d4e672d621c7771b0fd6eb9332de77a408862ebb4775199ca70de3fec1"
B_C0: Tuple[int, ...] = (0, 1, 2, 3, 4, 12)
B_ANC: Tuple[int, ...] = (3,)
B_I: Tuple[int, ...] = (10,)
C54_BIN: Tuple[Sequence[int], ...] = (B_C0, B_ANC, ())
W10_SEEDS: Tuple[int, ...] = tuple(range(81001, 81021))
CONTRASTS_FILE = Path(__file__).resolve().parent / "contrasts.json"

W8_W9_ARMS: Tuple[str, ...] = (
    "C", "B_qual", "B_D", "B", "X", "X_fixed", "X_E", "X_M",
    "concat_X_VZ", "add1_X_VZ", "addcv_X_VZ", "resid_X_VZ",
    "concat_X_QV", "add1_X_QV", "addcv_X_QV", "resid_X_QV",
    "concat_X_U", "add1_X_U", "addcv_X_U", "resid_X_U",
    "addcv_XE_U", "addcv_XM_U",
)


def _load_contrasts() -> List[Dict[str, Any]]:
    return list(json.loads(CONTRASTS_FILE.read_text(encoding="utf-8"))["shared_contrasts"])


def _load_bundle(path: Path) -> Dict[str, np.ndarray]:
    assert_train578_path_allowed(path)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _load_fold_indices(v5_out: Path) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    import torch

    fits, helds = [], []
    for k in range(5):
        fp = assert_train578_path_allowed(v5_out / f"fold{k}.pt")
        obj = torch.load(fp, map_location="cpu", weights_only=False)
        fits.append(np.asarray(obj["fit"], dtype=np.int64))
        helds.append(np.asarray(obj["held"], dtype=np.int64))
    return fits, helds


def _build_coarse_q_and_psort_cycperm(
    wave: Mapping[str, np.ndarray],
    *,
    max_s: int = 50,
    perm_seeds: Sequence[int] = (),
) -> Dict[str, Any]:
    """Build CoarseQ (5 quantiles, same cycle selection/masks as Psort) and optional whole-cycle Psort permutations."""
    x9 = wave["x9"]
    st = wave["step_id"]
    cv = wave["cyc_valid"]
    n_cells = int(x9.shape[0])
    coarse = np.zeros((n_cells, 30), dtype=np.float64)
    psort_real = np.zeros((n_cells, 48), dtype=np.float64)
    psort_perms = np.zeros((len(perm_seeds), n_cells, 48), dtype=np.float64) if perm_seeds else np.zeros((0, n_cells, 48), dtype=np.float64)
    valid_both_dirs = np.zeros(n_cells, dtype=bool)
    ep_chg_rates: List[float] = []

    edges8 = np.linspace(0, 1, N_BLOCKS + 1)
    qs5 = [10.0, 25.0, 50.0, 75.0, 90.0]

    for ci in range(n_cells):
        per_cyc_ps: List[Tuple[int, List[Optional[np.ndarray]]]] = []  # (c, [chg_8 or None, dis_8 or None])
        cq_dirs: List[List[np.ndarray]] = [[], []]
        ps_dirs: List[List[np.ndarray]] = [[], []]
        for c in range(max_s):
            if not bool(cv[ci, c]):
                per_cyc_ps.append((c, [None, None]))
                continue
            st_c = st[ci, c]
            c_pair: List[Optional[np.ndarray]] = [None, None]
            for di, dir_id in enumerate((0, 2)):
                runs = _contiguous_runs_for_dir(st_c, dir_id)
                seg_cq, seg_ps = [], []
                for u, v in runs:
                    i_s = x9[ci, c, u:v, 0]
                    eta_s = x9[ci, c, u:v, 1]
                    ui_s = x9[ci, c, u:v, 4]
                    rc_s = x9[ci, c, u:v, 5:9]
                    ok = np.isfinite(i_s) & np.isfinite(eta_s) & np.isfinite(ui_s) & np.all(np.isfinite(rc_s), axis=1)
                    if int(ok.sum()) < N_BLOCKS:
                        continue
                    es = np.asarray(eta_s[ok], dtype=np.float64)
                    mu = float(np.mean(es))
                    es_s = np.sort(es)
                    L = es_s.size
                    eb = np.linspace(0, L, N_BLOCKS + 1, dtype=np.int64)
                    for b in range(N_BLOCKS):
                        if eb[b + 1] <= eb[b]:
                            eb[b + 1] = eb[b] + 1
                    eb[-1] = L
                    p8 = np.array([float(np.median(es_s[eb[b] : eb[b + 1]])) - mu for b in range(N_BLOCKS)], dtype=np.float64)
                    c5 = np.percentile(es, qs5) - mu
                    seg_ps.append(p8)
                    seg_cq.append(c5)
                if seg_ps:
                    med_p = np.median(np.stack(seg_ps, axis=0), axis=0)
                    med_c = np.median(np.stack(seg_cq, axis=0), axis=0)
                    c_pair[di] = med_p
                    ps_dirs[di].append(med_p)
                    cq_dirs[di].append(med_c)
            per_cyc_ps.append((c, c_pair))

        valid_both_dirs[ci] = bool(len(ps_dirs[0]) >= 3 and len(ps_dirs[1]) >= 3)
        for di in range(2):
            coarse[ci, di * 15 : (di + 1) * 15] = _cycle_agg_med(cq_dirs[di], (5,))
            psort_real[ci, di * 24 : (di + 1) * 24] = _cycle_agg_med(ps_dirs[di], (N_BLOCKS,))

        # Whole-cycle permutation across c=0..max_s-1 (moving chg+dis together per cycle)
        for si_p, sd in enumerate(perm_seeds):
            rng = np.random.default_rng(np.random.SeedSequence([int(sd), int(ci), 99]))
            perm_ord = rng.permutation(max_s)
            d0_list = [per_cyc_ps[int(idx)][1][0] for idx in perm_ord if per_cyc_ps[int(idx)][1][0] is not None]
            d1_list = [per_cyc_ps[int(idx)][1][1] for idx in perm_ord if per_cyc_ps[int(idx)][1][1] is not None]
            psort_perms[si_p, ci, :24] = _cycle_agg_med(d0_list, (N_BLOCKS,))
            psort_perms[si_p, ci, 24:] = _cycle_agg_med(d1_list, (N_BLOCKS,))
            if si_p == 0 and len(ps_dirs[0]) >= 1:
                orig_f = psort_real[ci, :8]
                perm_f = psort_perms[si_p, ci, :8]
                ep_chg_rates.append(float(np.linalg.norm(perm_f - orig_f) > 1e-10))

    return {
        "coarse_q": coarse,
        "psort_real": psort_real,
        "psort_perms": psort_perms,
        "valid_both_dirs": valid_both_dirs,
        "endpoint_changed_frac_seed0": float(np.mean(ep_chg_rates)) if ep_chg_rates else 0.0,
    }


def _recompute_historical_replay(
    repo_root: Path,
    v5_out: Path,
    w6_cache_dir: Path,
    local_fixed_npz: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Replay W7.1 historical P & T figures and distinguish recomputed vs cited."""
    rows: List[Dict[str, Any]] = []
    # T replay from repo reports/phase_response_audit/anon_e3_e4_grid.csv.gz & phase_v5b
    assign = load_assignment_verified(repo_root / "reports" / "phase_v5b" / "assignment.csv")
    groups = np.array([int(r["group"]) for r in assign], dtype=np.int64)
    grid_p = repo_root / "reports" / "phase_response_audit" / "anon_e3_e4_grid.csv.gz"
    vals: Dict[Tuple[str, str], np.ndarray] = {}
    tmp: Dict[Tuple[str, str], List[Tuple[int, int, float]]] = defaultdict(list)
    with gzip.open(grid_p, "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            k = (r["arm"], r["weight"])
            if k in {("G7", "w100"), ("M0", "w100"), ("KRR_M0", "w100"), ("M0", "w25"), ("KRR_M0", "w50")}:
                tmp[k].append((int(r["anon_cell"]), int(r["seed"]), float(r["mse_x1e6"])))
    for k, lst in tmp.items():
        lst.sort()
        arr = np.array([x[2] for x in lst], dtype=np.float64).reshape(578, 5)
        vals[k] = arr.mean(axis=1)

    v5_ov = {r["scope"]: r for r in csv.DictReader((repo_root / "reports" / "phase_v5b" / "summaries" / "overall.csv").open(encoding="utf-8"))}
    t_refs = [
        ("A0_cell_eq", float(v5_ov["Train_578"]["A0"]), 1000.25, "v5b_overall_csv"),
        ("Local_cell_eq", float(v5_ov["Train_578"]["Local"]), 982.40, "v5b_overall_csv"),
        ("G7_cell_eq", float(vals[("G7", "w100")].mean()), 847.57, "anon_grid_recompute"),
        ("M0_linear_cell_eq", float(vals[("M0", "w100")].mean()), 1158.58, "anon_grid_recompute"),
        ("KRR_M0_cell_eq", float(vals[("KRR_M0", "w100")].mean()), 772.84, "anon_grid_recompute"),
        ("G7_75_M0_25_cell_eq", float(vals[("M0", "w25")].mean()), 715.56, "anon_grid_recompute"),
        ("G7_50_KRR_50_cell_eq", float(vals[("KRR_M0", "w50")].mean()), 675.56, "anon_grid_recompute"),
    ]
    g_u, g_inv = np.unique(groups, return_inverse=True)
    def _gmean(x: np.ndarray) -> float:
        s = np.zeros(len(g_u), dtype=np.float64)
        c = np.zeros(len(g_u), dtype=np.float64)
        np.add.at(s, g_inv, x)
        np.add.at(c, g_inv, 1.0)
        return float(np.mean(s / c))

    g7_c = vals[("G7", "w100")]
    krr_c = vals[("KRR_M0", "w100")]
    krr_win_cells = int((krr_c < g7_c).sum())
    diff_g = np.zeros(len(g_u), dtype=np.float64)
    np.add.at(diff_g, g_inv, krr_c - g7_c)
    krr_win_groups = int((diff_g < 0.0).sum())
    t_refs.extend([
        ("G7_cond_eq", _gmean(g7_c), 720.95, "anon_grid_recompute"),
        ("KRR_M0_cond_eq", _gmean(krr_c), 900.68, "anon_grid_recompute"),
        ("KRR_beats_G7_cells", float(krr_win_cells), 215.0, "anon_grid_recompute"),
        ("KRR_beats_G7_groups", float(krr_win_groups), 83.0, "anon_grid_recompute"),
    ])
    for metric, got, ref, src in t_refs:
        rows.append({
            "task": "T", "subset": "Train_578", "metric": metric,
            "recomputed": f"{got:.6f}", "historical_ref": f"{ref:.6f}",
            "abs_diff": f"{abs(got - ref):.6f}",
            "status": "MATCH" if abs(got - ref) <= 0.02 else "CHECK",
            "source": src,
        })

    # P replay from W6 saved OOF predictions
    w5p = _load_bundle(w6_cache_dir / "w5_preds_all.npz")
    w6p = _load_bundle(w6_cache_dir / "w6_preds_all.npz")
    lb = _load_bundle(local_fixed_npz)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    st = _build_stage_masks(lbl, lb, h=200)
    anon_map = make_anon_group_map(lbl["groups"], seed=ANON_GROUP_SEED)
    preds_p: Dict[str, np.ndarray] = {
        "C": w5p["d200_C"],
        "C_v5b_compat": w5p["d200_C_v5b_compat"],
        "B0": w5p["d200_B0"],
        "Psort": w6p["d200_Psort"],
        "Bsort": w5p["d200_Bsort"],
        "W": w5p["d200_W"],
    }
    res_p = rescore_oof_version(lbl, st, preds_p, list(preds_p.keys()), version="w6_replay", target="d200", anon_map=anon_map)
    p_refs = [
        ("Near", "C", 31.2958, 0.01),
        ("Near", "C_v5b_compat", 30.91, 0.02),
        ("Near", "B0", 29.0709, 0.01),
        ("Near", "Psort", 28.00, 0.02),
        ("Near", "Bsort", 27.61, 0.02),
        ("Near", "W", 28.57, 0.02),
        ("All", "C_v5b_compat", 107.29, 0.02),
        ("All", "C", 162.20, 0.02),
        ("All", "Psort", 110.83, 0.02),
        ("All", "Bsort", 109.36, 0.02),
        ("All", "W", 113.61, 0.02),
    ]
    for sc, arm, ref, tol in p_refs:
        got = float(res_p["by_case_arm"][sc][arm]["mse"].mean())
        rows.append({
            "task": "P", "subset": sc, "metric": f"{arm}_group_eq",
            "recomputed": f"{got:.6f}", "historical_ref": f"{ref:.6f}",
            "abs_diff": f"{abs(got - ref):.6f}",
            "status": "MATCH" if abs(got - ref) <= tol else "DIFF",
            "source": "w5_w6_oof_recompute",
        })

    # Deterministic disjoint pairs from W6 OOF predictions (Psort vs B0, Psort vs legacy C)
    disj_rows = []
    cases = cut_five_subsets(lbl["groups"], st, expect_train578=True)
    for sc in ("Near", "All"):
        ij_d = _deterministic_disjoint_pairs(cases[sc], lbl["groups"], st["match_ab"])
        pm_ps = _verify_pair_metrics_with_core(st["d"], preds_p["Psort"], lbl["groups"], ij_d)
        pm_b0 = _verify_pair_metrics_with_core(st["d"], preds_p["B0"], lbl["groups"], ij_d)
        pm_c = _verify_pair_metrics_with_core(st["d"], preds_p["C"], lbl["groups"], ij_d)
        disj_rows.append({
            "subset": sc, "n_groups": int(len(pm_ps["group_ids"])), "n_pairs": int(pm_ps["n_pairs"].sum()),
            "Psort_mse": float(pm_ps["mse"].mean()), "B0_mse": float(pm_b0["mse"].mean()), "C_legacy_mse": float(pm_c["mse"].mean()),
            "B0_minus_Psort": float((pm_b0["mse"] - pm_ps["mse"]).mean()),
            "C_minus_Psort": float((pm_c["mse"] - pm_ps["mse"]).mean()),
        })
    return rows, {"disjoint_pairs_w6": disj_rows, "p_anchor_counts": {k: int(len(v[0])) for k, v in cases.items()}}


def run_preflight(
    repo_root: Path,
    v5_out: Path,
    old_cache_dir: Path,
    w6_cache_dir: Path,
    local_fixed_npz: Path,
    axes_bundle_npz: Path,
    work_cache_dir: Path,
) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    work_cache_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        "train_pt_sha": sha256_file(v5_out / "train.pt"),
        "prepared_json_sha": sha256_file(v5_out / "prepared.json"),
        "w2_wb_sha": sha256_file(old_cache_dir / "w2_wave_blocks_c50.npz"),
        "w6_vw_sha": sha256_file(w6_cache_dir / "w6_wave_views_c50.npz"),
        "local_fixed_sha": sha256_file(local_fixed_npz),
        "axes_bundle_sha": sha256_file(axes_bundle_npz),
    }
    assert hashes["train_pt_sha"] == TRAIN_PT_SHA, f"train.pt mismatch: {hashes['train_pt_sha']}"
    assert hashes["prepared_json_sha"] == PREPARED_SHA, f"prepared.json mismatch: {hashes['prepared_json_sha']}"
    assert hashes["w2_wb_sha"] == W2_WB_SHA, f"w2_wb mismatch: {hashes['w2_wb_sha']}"
    assert hashes["w6_vw_sha"] == W6_VW_SHA, f"w6_vw mismatch: {hashes['w6_vw_sha']}"
    assert hashes["local_fixed_sha"] == W5_LB_SHA, f"local_fixed mismatch: {hashes['local_fixed_sha']}"

    hist_rows, hist_extra = _recompute_historical_replay(repo_root, v5_out, w6_cache_dir, local_fixed_npz)

    # Audit C39_clean parity against fold0.pt['tr'] (binary cols unscaled, continuous cols raw AND outer-train z-score clipped [-5,5])
    axes_b = _load_bundle(axes_bundle_npz)
    c39 = axes_b["c39"]  # [578, 4, 39]
    f0 = torch.load(assert_train578_path_allowed(v5_out / "fold0.pt"), map_location="cpu", weights_only=False)
    fit0 = np.asarray(f0["fit"], dtype=np.int64)
    tr0 = f0["tr"].numpy().astype(np.float64)  # [N_fit, 4, 39]
    corrs_raw: List[float] = []
    corrs_clip: List[float] = []
    exact_bin_err = 0.0
    for j in range(39):
        a_col = c39[fit0, :, j].ravel()
        b_col = tr0[:, :, j].ravel()
        if j in C39_BINARY_COLS or j == 13:
            if j in C39_BINARY_COLS:
                ok = np.isfinite(a_col) & np.isfinite(b_col)
                if ok.any():
                    exact_bin_err = max(exact_bin_err, float(np.max(np.abs(a_col[ok] - b_col[ok]))))
            val = 1.0 if np.allclose(a_col, b_col, atol=1e-5) else (float(np.corrcoef(a_col, b_col)[0, 1]) if (np.std(a_col) > 1e-12 and np.std(b_col) > 1e-12) else 1.0)
            corrs_raw.append(val)
            corrs_clip.append(val)
        else:
            fin = np.isfinite(a_col) & np.isfinite(b_col)
            if fin.sum() >= 10 and np.std(a_col[fin]) > 1e-12 and np.std(b_col[fin]) > 1e-12:
                corrs_raw.append(float(np.corrcoef(a_col[fin], b_col[fin])[0, 1]))
                med = float(np.median(a_col[fin]))
                imp = np.where(np.isfinite(a_col), a_col, med)
                mu, sd = float(np.mean(imp)), float(np.std(imp, ddof=0))
                a_cl = np.clip((imp - mu) / max(sd, 1e-12), -5.0, 5.0)
                corrs_clip.append(float(np.corrcoef(a_cl[fin], b_col[fin])[0, 1]))
            else:
                corrs_raw.append(float("nan"))
                corrs_clip.append(float("nan"))
    c39_parity = {
        "n_cols": 39,
        "exact_bin_max_err": exact_bin_err,
        "col_corrs_raw_min_finite": float(np.nanmin(corrs_raw)),
        "col_corrs_raw_median_finite": float(np.nanmedian(corrs_raw)),
        "col_corrs_clipped_min_finite": float(np.nanmin(corrs_clip)),
        "col_corrs_clipped_median_finite": float(np.nanmedian(corrs_clip)),
        "col_corrs_raw": [None if not math.isfinite(x) else round(x, 6) for x in corrs_raw],
        "col_corrs_clipped": [None if not math.isfinite(x) else round(x, 6) for x in corrs_clip],
        "c39_eligible_primary": bool(exact_bin_err < 1e-6 and float(np.nanmin(corrs_clip)) >= 0.90),
    }

    # Build T Gram cache (labels touched strictly AFTER preregistration commit!)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    M_B3 = build_b3_interp_matrix_np()
    gram = precompute_change_target_gram(
        lbl["soh_target"], lbl["soh_label_valid"], lbl["eol_cycle_number"], M_B3, PREFIXES,
    )
    n_valid_rows = int(gram["row_valid"].sum())
    assert n_valid_rows == 2309, f"Expected 2309 valid T rows, got {n_valid_rows}"
    atomic_write_npz(
        work_cache_dir / "t_gram_cache.npz",
        G=gram["G"], rhs=gram["rhs"], c_sq=gram["c_sq"],
        row_valid=gram["row_valid"], n_pts=gram["n_pts"], M_B3=M_B3,
    )

    # Also extract CoarseQ + real/permuted Psort from train.pt['wave'] (zero labels!)
    t_pt = torch.load(assert_train578_path_allowed(v5_out / "train.pt"), map_location="cpu", weights_only=False)
    wave = {k: v.numpy() for k, v in t_pt["wave"].items()}
    del t_pt
    cq_ps = _build_coarse_q_and_psort_cycperm(wave, max_s=50, perm_seeds=W10_SEEDS)
    # Verify reconstructed Psort matches W6 Psort
    vw = _load_bundle(w6_cache_dir / "w6_wave_views_c50.npz")
    ps_diff = float(np.max(np.abs(cq_ps["psort_real"] - vw["Psort"])))
    assert ps_diff < 1e-10, f"Psort reconstruction mismatch vs W6: {ps_diff}"
    atomic_write_npz(
        work_cache_dir / "w7_w10_old_views.npz",
        coarse_q=cq_ps["coarse_q"],
        psort_real=cq_ps["psort_real"],
        psort_perms=cq_ps["psort_perms"],
        valid_both_dirs=cq_ps["valid_both_dirs"],
        endpoint_changed_frac_seed0=np.asarray([cq_ps["endpoint_changed_frac_seed0"]], dtype=np.float64),
        psort_w6_max_diff=np.asarray([ps_diff], dtype=np.float64),
    )

    receipt = {
        "status": "PASS",
        "code_version": CODE_VERSION,
        "hashes": hashes,
        "n_valid_T_rows": n_valid_rows,
        "c39_parity": c39_parity,
        "psort_w6_max_diff": ps_diff,
        "psort_cycperm_endpoint_changed_frac_seed0": cq_ps["endpoint_changed_frac_seed0"],
        "hist_rows": hist_rows,
        "hist_extra": hist_extra,
        "elapsed_sec": round(time.time() - t0, 2),
        "val_accessed": False,
        "test_accessed": False,
    }
    write_json_lf(work_cache_dir / "preflight_receipt.json", receipt)
    return receipt


def _p_assemble_base(axes_b: Mapping[str, np.ndarray], base_name: str) -> Tuple[List[np.ndarray], List[Sequence[int]]]:
    if base_name == "C39_clean":
        return [axes_b["c39"][:, S50_IDX, :]], [C39_BINARY_COLS]
    if base_name == "C54":
        c54 = axes_b["c54"]
        return [c54[:, :13], c54[:, 13:17], c54[:, 17:]], list(C54_BIN)
    raise ValueError(f"Unknown base: {base_name}")


def _p_worker_w7(job: Dict[str, Any]) -> Dict[str, Any]:
    out_p = Path(job["out_npz"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return {"name": job["name"], "pred": z["pred"], "log": json.loads(str(z["log_json"]))}
    axes_b = _load_bundle(Path(job["axes_bundle"]))
    wb = _load_bundle(Path(job["w2_wb"]))
    vw = _load_bundle(Path(job["w6_vw"]))
    oldv = _load_bundle(Path(job["old_views"]))
    lb = _load_bundle(Path(job["local_fixed"]))
    lbl = _load_v5b_labels_for_scorer(Path(job["v5_out"]))
    st = _build_stage_masks(lbl, lb, h=200)
    fits, helds = _load_fold_indices(Path(job["v5_out"]))
    k = int(job["fold"])
    f_ids = fits[k][st["score_ok"][fits[k]]]
    h_ids = helds[k]

    base_blocks, base_bin = _p_assemble_base(axes_b, job["base_name"])
    b0_arr, b0_flags = b0_slice(wb["B0_extra"], "B0")
    I_e, Q_e = wb["I_extra"], wb["Q_extra"]
    step = job["step"]
    f_blk: Optional[np.ndarray] = None
    x_blocks = list(base_blocks)
    x_bin = list(base_bin)
    if step == "Base":
        pass
    elif step == "+I":
        x_blocks += [I_e]; x_bin += [B_I]
    elif step == "+I+Q":
        x_blocks += [I_e, Q_e]; x_bin += [B_I, ()]
    elif step in ("+I+Q+B0", "bridge_X_old", "bridge_X_old_fixed"):
        x_blocks += [I_e, Q_e, b0_arr]; x_bin += [B_I, (), b0_flags]
    elif step == "+Psort_all_rep3":
        ps = vw["Psort"]
        ps_all_16 = np.concatenate([ps[:, 16:24], ps[:, 40:48]], axis=1)
        ps_rep3 = np.concatenate([ps[:, 16:24], ps[:, 16:24], ps[:, 16:24], ps[:, 40:48], ps[:, 40:48], ps[:, 40:48]], axis=1)
        # Verify scaled distance parity on first 20 train cells
        zt1, _, _ = fit_transform_blocks_list([ps_all_16[f_ids[:20]]], [ps_all_16[f_ids[:20]]], [()])
        zt3, _, _ = fit_transform_blocks_list([ps_rep3[f_ids[:20]]], [ps_rep3[f_ids[:20]]], [()])
        rep_err = float(np.max(np.abs(_sq_dists(zt1[0], zt1[0]) - _sq_dists(zt3[0], zt3[0]))))
        assert rep_err < 1e-12, f"Psort_all rep3 distance mismatch: {rep_err}"
        x_blocks += [I_e, Q_e, b0_arr, ps_rep3]; x_bin += [B_I, (), b0_flags, ()]
    elif step == "+Psort":
        x_blocks += [I_e, Q_e, b0_arr, vw["Psort"]]; x_bin += [B_I, (), b0_flags, ()]
    elif step == "+CoarseQ_early_late_all":
        x_blocks += [I_e, Q_e, b0_arr, oldv["coarse_q"]]; x_bin += [B_I, (), b0_flags, ()]
    elif step == "+Bsort":
        x_blocks += [I_e, Q_e, b0_arr, vw["Bsort"]]; x_bin += [B_I, (), b0_flags, ()]
    elif step == "+W":
        x_blocks += [I_e, Q_e, b0_arr, vw["W"]]; x_bin += [B_I, (), b0_flags, ()]
    elif step.startswith("bridge_"):
        # bridge_<kind>_<F>
        _, kind, f_name = step.split("_", 2)
        x_blocks += [I_e, Q_e, b0_arr]; x_bin += [B_I, (), b0_flags]
        f_blk = vw[f_name]
    elif step.startswith("psort_cycperm_"):
        pi = int(step.split("_")[-1])
        x_blocks += [I_e, Q_e, b0_arr, oldv["psort_perms"][pi]]; x_bin += [B_I, (), b0_flags, ()]
    else:
        raise ValueError(f"Unknown W7 step: {step}")

    arm_kind = job.get("arm_kind", "single")
    fixed_cfg = (STAGE1_GAMMA, STAGE1_P_LAM) if step == "bridge_X_old_fixed" else None
    pred_h, info = fit_predict_p_arm(
        [b[f_ids] for b in x_blocks], [b[h_ids] for b in x_blocks], x_bin,
        (f_blk[f_ids] if f_blk is not None else None),
        (f_blk[h_ids] if f_blk is not None else None),
        st["d"][f_ids], lbl["groups"][f_ids],
        arm_kind=arm_kind, gamma_grid=tuple(job.get("gamma_grid", (1.0,))),
        fixed_single_cfg=fixed_cfg,
    )
    log_d = {"stage": job["stage_tag"], "task": "P", "base_name": job["base_name"], "step": step, "fold": k, **info}
    atomic_write_npz(out_p, pred=pred_h, held_ids=h_ids, log_json=np.asarray(json.dumps(log_d)))
    return {"name": job["name"], "pred": pred_h, "log": log_d}


def _p_worker_w8w9(job: Dict[str, Any]) -> Dict[str, Any]:
    out_p = Path(job["out_npz"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return {"name": job["name"], "pred": z["pred"], "log": json.loads(str(z["log_json"]))}
    axes_b = _load_bundle(Path(job["axes_bundle"]))
    lb = _load_bundle(Path(job["local_fixed"]))
    lbl = _load_v5b_labels_for_scorer(Path(job["v5_out"]))
    st = _build_stage_masks(lbl, lb, h=200)
    fits, helds = _load_fold_indices(Path(job["v5_out"]))
    k = int(job["fold"])
    use_sens = bool(job.get("use_sens_plateau", False))
    matched_s = axes_b["sens_matched" if use_sens else "matched"][:, S50_IDX]
    b_d = axes_b["sens_b_d" if use_sens else "b_d"][:, S50_IDX, :]
    b_q = axes_b["sens_b_qual" if use_sens else "b_qual"][:, S50_IDX, :]
    c39 = axes_b["c39"][:, S50_IDX, :]
    c_base = ([c39], [C39_BINARY_COLS]) if job["use_c39"] else _p_assemble_base(axes_b, "C54")

    arm = job["arm"]
    is_full_pop_arm = arm in ("C", "B_qual", "B_D", "B")
    f_all = fits[k][st["score_ok"][fits[k]]]
    h_all = helds[k]
    f_ids = f_all if is_full_pop_arm else f_all[matched_s[f_all]]
    h_eval_mask = np.ones(len(h_all), dtype=bool) if is_full_pop_arm else matched_s[h_all]
    h_ids = h_all[h_eval_mask]

    x_blocks, x_bin = list(c_base[0]), list(c_base[1])
    if arm == "C":
        pass
    elif arm == "B_qual":
        x_blocks += [b_q]; x_bin += [BQUAL_BINARY_COLS]
    elif arm == "B_D":
        x_blocks += [b_d]; x_bin += [()]
    else:
        x_blocks += [b_q, b_d]; x_bin += [BQUAL_BINARY_COLS, ()]

    if arm in ("X_E", "addcv_XE_U"):
        x_blocks += [axes_b["E"][:, S50_IDX, :]]; x_bin += [()]
    elif arm in ("X_M", "addcv_XM_U", "w10_swap"):
        x_blocks += [axes_b["sens_M" if use_sens else "M"][:, S50_IDX, :]]; x_bin += [()]

    f_blk: Optional[np.ndarray] = None
    arm_kind = "single"
    fixed_cfg = None
    if arm == "X_fixed":
        fixed_cfg = (STAGE1_GAMMA, STAGE1_P_LAM)
    elif arm == "w10_swap":
        arm_kind = "addcv"
        seed = int(job["perm_seed"])
        f_blk = np.full((578, 16), np.nan, dtype=np.float64)
        for ci in range(578):
            if matched_s[ci]:
                np_c = int(axes_b["n_pairs"][ci, S50_IDX])
                pairs_c = axes_b["pairs"][ci, S50_IDX, :np_c]
                pu = axes_b["pair_U"][ci, S50_IDX, :np_c]
                u_sw, _ = sign_swap_mean(pu, seed, ci, pairs_c)
                f_blk[ci] = u_sw
    elif arm in ("addcv_XE_U", "addcv_XM_U"):
        arm_kind = "addcv"
        f_blk = axes_b["sens_U" if use_sens else "U"][:, S50_IDX, :]
    elif "_" in arm and arm.split("_")[0] in ("concat", "add1", "addcv", "resid"):
        parts = arm.split("_")
        arm_kind = "residual" if parts[0] == "resid" else parts[0]
        f_key = parts[2]
        f_blk = axes_b["sens_U" if (use_sens and f_key == "U") else f_key][:, S50_IDX, :]

    pred_full_held = np.full(len(h_all), np.nan, dtype=np.float64)
    if len(h_ids) > 0:
        ph, info = fit_predict_p_arm(
            [b[f_ids] for b in x_blocks], [b[h_ids] for b in x_blocks], x_bin,
            (f_blk[f_ids] if f_blk is not None else None),
            (f_blk[h_ids] if f_blk is not None else None),
            st["d"][f_ids], lbl["groups"][f_ids],
            arm_kind=arm_kind, gamma_grid=tuple(job.get("gamma_grid", (1.0,))),
            inner_cv_mode=job.get("inner_cv_mode", "all_pairs"),
            match_ab_fit=(st["match_ab"][f_ids] if job.get("inner_cv_mode") == "near_caliper_val" else None),
            fixed_single_cfg=fixed_cfg,
        )
        pred_full_held[h_eval_mask] = ph
    else:
        info = {"arm_kind": arm_kind, "used_fallback": True, "reason": "no_held_matched"}
    log_d = {"stage": job["stage_tag"], "stage_tag": job["stage_tag"], "task": "P", "arm": arm, "fold": k, "n_fit": int(len(f_ids)), "n_held_matched": int(len(h_ids)), **info}
    atomic_write_npz(out_p, pred=pred_full_held, held_ids=h_all, held_matched=h_eval_mask, log_json=np.asarray(json.dumps(log_d)))
    return {"name": job["name"], "pred": pred_full_held, "held_matched": h_eval_mask, "log": log_d}


def _t_worker_w8w9(job: Dict[str, Any]) -> Dict[str, Any]:
    out_p = Path(job["out_npz"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return {
                "name": job["name"], "pred_knots": z["pred_knots"],
                "held_cells": z["held_cells"], "held_prefixes": z["held_prefixes"],
                "held_matched": z["held_matched"], "log": json.loads(str(z["log_json"])),
            }
    axes_b = _load_bundle(Path(job["axes_bundle"]))
    gram = _load_bundle(Path(job["t_gram_npz"]))
    lbl = _load_v5b_labels_for_scorer(Path(job["v5_out"]))
    fits, helds = _load_fold_indices(Path(job["v5_out"]))
    k = int(job["fold"])
    row_valid = gram["row_valid"]  # [578, 4]
    matched = axes_b["matched"]    # [578, 4]
    use_c39 = bool(job["use_c39"])
    c_arr = axes_b["c39"] if use_c39 else axes_b["c37fb"]
    c_bin = C39_BINARY_COLS if use_c39 else (0, 1, 2, 3, 4, 12, 16)
    arm = job["arm"]
    is_full = arm in ("C", "B_qual", "B_D", "B")

    def _flatten_rows(cell_ids: np.ndarray, require_matched: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cs, ss = [], []
        for ci in cell_ids.tolist():
            for si in range(4):
                if bool(row_valid[ci, si]) and ((not require_matched) or bool(matched[ci, si])):
                    cs.append(ci)
                    ss.append(si)
        ca = np.asarray(cs, dtype=np.int64)
        sa = np.asarray(ss, dtype=np.int64)
        ga = lbl["groups"][ca]
        return ca, sa, ga

    c_f, s_f, g_f = _flatten_rows(fits[k], require_matched=(not is_full))
    c_h_all, s_h_all, _ = _flatten_rows(helds[k], require_matched=False)
    hm_mask = np.ones(len(c_h_all), dtype=bool) if is_full else matched[c_h_all, s_h_all]
    c_h = c_h_all[hm_mask]
    s_h = s_h_all[hm_mask]

    def _pick_xb(ca: np.ndarray, sa: np.ndarray) -> Tuple[List[np.ndarray], List[Sequence[int]]]:
        bl = [c_arr[ca, sa, :]]
        bn: List[Sequence[int]] = [c_bin]
        if arm == "C":
            return bl, bn
        if arm == "B_qual":
            return bl + [axes_b["b_qual"][ca, sa, :]], bn + [BQUAL_BINARY_COLS]
        if arm == "B_D":
            return bl + [axes_b["b_d"][ca, sa, :]], bn + [()]
        bl += [axes_b["b_qual"][ca, sa, :], axes_b["b_d"][ca, sa, :]]
        bn += [BQUAL_BINARY_COLS, ()]
        if arm in ("X_E", "addcv_XE_U"):
            bl += [axes_b["E"][ca, sa, :]]; bn += [()]
        elif arm in ("X_M", "addcv_XM_U", "w10_swap"):
            bl += [axes_b["M"][ca, sa, :]]; bn += [()]
        return bl, bn

    def _pick_fb(ca: np.ndarray, sa: np.ndarray) -> Optional[np.ndarray]:
        if arm == "w10_swap":
            seed = int(job["perm_seed"])
            out_u = np.zeros((len(ca), 16), dtype=np.float64)
            for ri, (ci, si) in enumerate(zip(ca.tolist(), sa.tolist())):
                np_c = int(axes_b["n_pairs"][ci, si])
                pairs_c = axes_b["pairs"][ci, si, :np_c]
                pu = axes_b["pair_U"][ci, si, :np_c]
                out_u[ri], _ = sign_swap_mean(pu, seed, ci, pairs_c)
            return out_u
        if arm in ("addcv_XE_U", "addcv_XM_U"):
            return axes_b["U"][ca, sa, :]
        if "_" in arm and arm.split("_")[0] in ("concat", "add1", "addcv", "resid"):
            return axes_b[arm.split("_")[2]][ca, sa, :]
        return None

    xb_f, xbin = _pick_xb(c_f, s_f)
    xb_h, _ = _pick_xb(c_h, s_h)
    fb_f = _pick_fb(c_f, s_f)
    fb_h = _pick_fb(c_h, s_h) if len(c_h) > 0 else (np.zeros((0, 16)) if fb_f is not None else None)
    arm_kind = "single"
    fixed_lam = None
    if arm == "X_fixed":
        fixed_lam = STAGE1_T_LAM
    elif arm in ("w10_swap", "addcv_XE_U", "addcv_XM_U"):
        arm_kind = "addcv"
    elif "_" in arm and arm.split("_")[0] in ("concat", "add1", "addcv", "resid"):
        arm_kind = "residual" if arm.split("_")[0] == "resid" else arm.split("_")[0]

    pred_knots_all = np.full((len(c_h_all), 36), np.nan, dtype=np.float64)
    if len(c_h) > 0:
        ph, info = fit_predict_t_arm(
            xb_f, xb_h, xbin, fb_f, fb_h, s_f, s_h, c_f, g_f,
            gram["G"][c_f, s_f], gram["rhs"][c_f, s_f], gram["c_sq"][c_f, s_f],
            arm_kind=arm_kind, n_landmarks=NYSTROM_LANDMARKS, exact_kernel=bool(job.get("exact_kernel", False)),
            fixed_single_lam=fixed_lam,
        )
        pred_knots_all[hm_mask] = ph
    else:
        info = {"arm_kind": arm_kind, "used_fallback": True, "reason": "no_held_matched"}
    log_d = {"stage": job["stage_tag"], "stage_tag": job["stage_tag"], "task": "T", "arm": arm, "fold": k, "n_fit": int(len(c_f)), "n_held_matched": int(len(c_h)), **info}
    atomic_write_npz(out_p, pred_knots=pred_knots_all, held_cells=c_h_all, held_prefixes=s_h_all, held_matched=hm_mask, log_json=np.asarray(json.dumps(log_d)))
    return {"name": job["name"], "pred_knots": pred_knots_all, "held_cells": c_h_all, "held_prefixes": s_h_all, "held_matched": hm_mask, "log": log_d}


def _exec_parallel(fn: Any, jobs: List[Dict[str, Any]], max_workers: int, label: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not jobs:
        return out
    t0 = time.time()
    w = max(1, min(max_workers, len(jobs)))
    with ProcessPoolExecutor(max_workers=w) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            out.append(fut.result())
            if done % 25 == 0 or done == len(jobs):
                print(f"[{label}] {done}/{len(jobs)} elapsed={time.time()-t0:.1f}s", flush=True)
    return out


def _score_p_pairs_with_fallback(
    y: np.ndarray,
    pred_arm: np.ndarray,      # [578], NaN on unmatched held cells
    pred_B: np.ndarray,        # [578], full-train B fallback
    groups: np.ndarray,
    ij: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    """If EITHER cell in a pair lacks waveform prediction, the ENTIRE pair uses B's difference."""
    ii, jj = ij
    ok_pair = np.isfinite(pred_arm[ii]) & np.isfinite(pred_arm[jj])
    p_diff = np.where(ok_pair, pred_arm[ii] - pred_arm[jj], pred_B[ii] - pred_B[jj])
    pm = _pair_metrics_by_group(y, p_diff, groups, ij)
    ids, gi = np.unique(groups[ii], return_inverse=True)
    n_fb = np.bincount(gi, weights=(~ok_pair).astype(np.int64), minlength=len(ids)).astype(np.int64)
    return {**pm, "n_fallback": n_fb, "ok_pair_mask": ok_pair}


def _score_t_knots_with_fallback(
    knots_arm: np.ndarray,     # [578, 4, 36], NaN on unmatched held rows
    knots_B: np.ndarray,       # [578, 4, 36]
    gram: Mapping[str, np.ndarray],
    lbl: Mapping[str, np.ndarray],
    *,
    verify_direct: bool = False,
) -> Dict[str, Any]:
    """Score T knots via Gram quadratic (and optionally verify direct 36-knot interpolation)."""
    rv = gram["row_valid"]
    M_B3 = gram["M_B3"]
    row_mse = np.full((578, 4), np.nan, dtype=np.float64)
    row_fb = np.zeros((578, 4), dtype=np.int64)
    band_sq = np.zeros((578, 4, 4), dtype=np.float64)
    band_n = np.zeros((578, 4, 4), dtype=np.int64)
    max_direct_err = 0.0
    used_knots = np.zeros((578, 4, 36), dtype=np.float64)

    for ci in range(578):
        for si, S in enumerate(PREFIXES):
            if not bool(rv[ci, si]):
                continue
            k_a = knots_arm[ci, si]
            if np.all(np.isfinite(k_a)):
                ku = k_a
                row_fb[ci, si] = 0
            else:
                ku = knots_B[ci, si]
                row_fb[ci, si] = 1
            used_knots[ci, si] = ku
            g_m = gram["G"][ci, si]
            r_m = gram["rhs"][ci, si]
            c_m = float(gram["c_sq"][ci, si])
            mse_val = max(float(ku @ g_m @ ku - 2.0 * np.dot(ku, r_m) + c_m), 0.0) * 1e6
            row_mse[ci, si] = mse_val

            # Compute 4-band SSE via direct interpolation (fast: only 1 cell x S!)
            d_pred = ku @ M_B3  # [5000]
            bs = compute_traj_band_stats_np(
                lbl["soh_target"][ci], lbl["soh_label_valid"][ci], int(lbl["eol_cycle_number"][ci]), S, d_pred,
            )
            assert bs is not None
            band_sq[ci, si] = bs["band_sq"]
            band_n[ci, si] = bs["band_n"]
            if verify_direct:
                max_direct_err = max(max_direct_err, abs(mse_val - float(bs["mse"])))

    cell_cnt = rv.sum(axis=1)
    cell_mse = np.nansum(np.where(rv, row_mse, 0.0), axis=1) / cell_cnt
    cell_fb = row_fb.sum(axis=1)
    return {
        "row_mse": row_mse, "row_fb": row_fb,
        "cell_mse": cell_mse, "cell_fb": cell_fb,
        "band_sq": band_sq, "band_n": band_n,
        "max_direct_err": max_direct_err,
    }


def run_w7(
    v5_out: Path, old_cache_dir: Path, w6_cache_dir: Path, local_fixed_npz: Path, axes_bundle_npz: Path, work_cache_dir: Path, max_workers: int,
) -> Dict[str, Any]:
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    steps_base = ("Base", "+I", "+I+Q", "+I+Q+B0", "+Psort_all_rep3", "+Psort", "+CoarseQ_early_late_all", "+Bsort", "+W")
    bases = ("C39_clean", "C54")
    c_prim = "C39_clean" if pre["c39_parity"]["c39_eligible_primary"] else "C54"
    jobs: List[Dict[str, Any]] = []
    job_dir = work_cache_dir / "jobs_w7"
    job_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz),
        "w2_wb": str(old_cache_dir / "w2_wave_blocks_c50.npz"),
        "w6_vw": str(w6_cache_dir / "w6_wave_views_c50.npz"),
        "old_views": str(work_cache_dir / "w7_w10_old_views.npz"),
        "local_fixed": str(local_fixed_npz),
    }
    for bname in bases:
        for stp in steps_base:
            for k in range(5):
                nm = f"w7_{bname}_{stp}_f{k}"
                jobs.append({**common, "name": nm, "stage_tag": "w7_same_base", "base_name": bname, "step": stp, "fold": k, "arm_kind": "single", "out_npz": str(job_dir / f"{nm}.npz")})
    # W6 old-feature bridge on P
    bridge_specs = [("bridge_X_old_fixed", "single")]
    for f_nm in ("Psort", "W"):
        for kind in ("concat", "add1", "addcv", "residual"):
            bridge_specs.append((f"bridge_{kind}_{f_nm}", kind))
    for stp, kind in bridge_specs:
        for k in range(5):
            nm = f"w6br_{stp}_f{k}"
            jobs.append({**common, "name": nm, "stage_tag": "w6_bridge_P", "base_name": c_prim, "step": stp, "fold": k, "arm_kind": kind, "out_npz": str(job_dir / f"{nm}.npz")})

    res = _exec_parallel(_p_worker_w7, jobs, max_workers, "W7")
    fits, helds = _load_fold_indices(v5_out)
    preds: Dict[str, np.ndarray] = {}
    logs: List[Dict[str, Any]] = []
    for r in res:
        lg = r["log"]
        logs.append(lg)
        key = f"{lg['stage']}|{lg['base_name']}|{lg['step']}"
        arr = preds.setdefault(key, np.full(578, np.nan, dtype=np.float64))
        arr[helds[int(lg["fold"])]] = r["pred"]
    for k, a in preds.items():
        assert np.all(np.isfinite(a)), f"Non-finite W7 pred: {k}"
    atomic_write_npz(work_cache_dir / "w7_preds.npz", **preds)
    write_json_lf(work_cache_dir / "w7_logs.json", logs)
    return {"status": "PASS", "n_arms": len(preds), "n_jobs": len(jobs), "primary_base_P": c_prim}


def run_w8_w9(
    v5_out: Path, local_fixed_npz: Path, axes_bundle_npz: Path, work_cache_dir: Path, max_workers: int,
) -> Dict[str, Any]:
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    axes_b = _load_bundle(axes_bundle_npz)
    lb = _load_bundle(local_fixed_npz)
    lbl = _load_v5b_labels_for_scorer(v5_out)
    gram = _load_bundle(work_cache_dir / "t_gram_cache.npz")
    st = _build_stage_masks(lbl, lb, h=200)
    cases = cut_five_subsets(lbl["groups"], st, expect_train578=True)
    use_c39 = bool(pre["c39_parity"]["c39_eligible_primary"])

    # Compute scored coverage BEFORE deciding whether primary arms pass minimum gate
    ni, nj = cases["Near"]
    m50 = axes_b["matched"][:, S50_IDX]
    ok_np = m50[ni] & m50[nj]
    p_cov = {
        "total_groups": int(len(np.unique(lbl["groups"][ni]))),
        "total_pairs": int(len(ni)),
        "groups": int(len(np.unique(lbl["groups"][ni[ok_np]]))) if ok_np.any() else 0,
        "pairs": int(ok_np.sum()),
        "domains": int(len(set(lbl["domains"][ni[ok_np]].tolist()))) if ok_np.any() else 0,
        "folds": int(len(set(lbl["fold"][ni[ok_np]].tolist()))) if ok_np.any() else 0,
        "matched_cells_S50_all578": int(m50.sum()),
    }
    rv = gram["row_valid"]
    mt = axes_b["matched"] & rv
    t_cells_ok = mt.any(axis=1)
    t_cov = {
        "total_rows": int(rv.sum()),
        "rows": int(mt.sum()),
        "total_cells": 578,
        "cells_with_ge1_matched_S": int(t_cells_ok.sum()),
        "groups": int(len(np.unique(lbl["groups"][t_cells_ok]))) if t_cells_ok.any() else 0,
        "domains": int(len(set(lbl["domains"][t_cells_ok].tolist()))) if t_cells_ok.any() else 0,
        "folds": int(len(set(lbl["fold"][t_cells_ok].tolist()))) if t_cells_ok.any() else 0,
    }
    p_cov_ok = p_cov["groups"] >= 20 and p_cov["domains"] >= 3 and p_cov["folds"] >= 4
    t_cov_ok = t_cov["groups"] >= 20 and t_cov["domains"] >= 3 and t_cov["folds"] >= 4
    print(f"[COV] P_Near={p_cov} gate={p_cov_ok}", flush=True)
    print(f"[COV] T_All={t_cov} gate={t_cov_ok}", flush=True)

    fits, helds = _load_fold_indices(v5_out)
    p_jobs, t_jobs = [], []
    jd_p = work_cache_dir / "jobs_w8w9_p"
    jd_t = work_cache_dir / "jobs_w8w9_t"
    jd_p.mkdir(parents=True, exist_ok=True)
    jd_t.mkdir(parents=True, exist_ok=True)

    for arm in W8_W9_ARMS:
        for k in range(5):
            nm = f"p_{arm}_f{k}"
            p_jobs.append({
                "name": nm, "stage_tag": "w8w9_primary", "arm": arm, "fold": k, "use_c39": use_c39,
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "local_fixed": str(local_fixed_npz),
                "out_npz": str(jd_p / f"{nm}.npz"),
            })
    # P sensitivities: Near-inner-CV, gamma grid, plateau sensitivity
    for arm in ("B", "X", "addcv_X_U", "addcv_XM_U"):
        for k in range(5):
            nm = f"p_ncv_{arm}_f{k}"
            p_jobs.append({
                "name": nm, "stage_tag": "w9_ncv_P", "arm": arm, "fold": k, "use_c39": use_c39,
                "inner_cv_mode": "near_caliper_val",
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "local_fixed": str(local_fixed_npz),
                "out_npz": str(jd_p / f"{nm}.npz"),
            })
    for arm in ("B", "X", "concat_X_VZ", "concat_X_QV", "concat_X_U", "add1_X_VZ", "add1_X_QV", "add1_X_U"):
        for k in range(5):
            nm = f"p_gam_{arm}_f{k}"
            p_jobs.append({
                "name": nm, "stage_tag": "w9_gamma_sens_P", "arm": arm, "fold": k, "use_c39": use_c39,
                "gamma_grid": list(GAMMA_SENS_P),
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "local_fixed": str(local_fixed_npz),
                "out_npz": str(jd_p / f"{nm}.npz"),
            })
    for arm in ("B", "X", "addcv_X_U"):
        for k in range(5):
            nm = f"p_plat_{arm}_f{k}"
            p_jobs.append({
                "name": nm, "stage_tag": "w8_plateau_sens_P", "arm": arm, "fold": k, "use_c39": use_c39,
                "use_sens_plateau": True,
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "local_fixed": str(local_fixed_npz),
                "out_npz": str(jd_p / f"{nm}.npz"),
            })

    for arm in W8_W9_ARMS:
        for k in range(5):
            nm = f"t_{arm}_f{k}"
            t_jobs.append({
                "name": nm, "stage_tag": "w8w9_primary", "arm": arm, "fold": k, "use_c39": use_c39,
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "t_gram_npz": str(work_cache_dir / "t_gram_cache.npz"),
                "out_npz": str(jd_t / f"{nm}.npz"),
            })
    # T Fold-0 exact-kernel check for X and addcv_X_U
    for arm in ("X", "addcv_X_U"):
        nm = f"t_f0exact_{arm}_f0"
        t_jobs.append({
            "name": nm, "stage_tag": "w9_t_fold0_exact", "arm": arm, "fold": 0, "use_c39": use_c39,
            "exact_kernel": True,
            "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "t_gram_npz": str(work_cache_dir / "t_gram_cache.npz"),
            "out_npz": str(jd_t / f"{nm}.npz"),
        })

    p_res = _exec_parallel(_p_worker_w8w9, p_jobs, max_workers, "W8W9-P")
    t_res = _exec_parallel(_t_worker_w8w9, t_jobs, max_workers, "W8W9-T")

    p_preds: Dict[str, np.ndarray] = {}
    p_logs: List[Dict[str, Any]] = []
    for r in p_res:
        lg = r["log"]
        p_logs.append(lg)
        key = f"{lg['stage_tag']}|{lg['arm']}"
        arr = p_preds.setdefault(key, np.full(578, np.nan, dtype=np.float64))
        arr[helds[int(lg["fold"])]] = r["pred"]

    t_knots: Dict[str, np.ndarray] = {}
    t_logs: List[Dict[str, Any]] = []
    for r in t_res:
        lg = r["log"]
        t_logs.append(lg)
        key = f"{lg['stage_tag']}|{lg['arm']}"
        arr = t_knots.setdefault(key, np.full((578, 4, 36), np.nan, dtype=np.float64))
        arr[r["held_cells"], r["held_prefixes"]] = r["pred_knots"]

    atomic_write_npz(work_cache_dir / "w8w9_p_preds.npz", **p_preds)
    atomic_write_npz(work_cache_dir / "w8w9_t_knots.npz", **t_knots)
    write_json_lf(work_cache_dir / "w8w9_logs.json", {"p_cov": p_cov, "t_cov": t_cov, "p_cov_ok": p_cov_ok, "t_cov_ok": t_cov_ok, "p_logs": p_logs, "t_logs": t_logs})
    return {"status": "PASS", "p_cov": p_cov, "t_cov": t_cov, "p_cov_ok": p_cov_ok, "t_cov_ok": t_cov_ok}


def run_w10(
    v5_out: Path, old_cache_dir: Path, w6_cache_dir: Path, local_fixed_npz: Path, axes_bundle_npz: Path, work_cache_dir: Path, max_workers: int,
) -> Dict[str, Any]:
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    use_c39 = bool(pre["c39_parity"]["c39_eligible_primary"])
    c_prim = "C39_clean" if use_c39 else "C54"
    fits, helds = _load_fold_indices(v5_out)

    # 1. P 20-seed U pair sign swaps (refit from scratch)
    jd_p = work_cache_dir / "jobs_w10_p"
    jd_t = work_cache_dir / "jobs_w10_t"
    jd_ps = work_cache_dir / "jobs_w10_psort"
    for d in (jd_p, jd_t, jd_ps):
        d.mkdir(parents=True, exist_ok=True)

    p_jobs = []
    t_jobs = []
    ps_jobs = []
    for sd in W10_SEEDS:
        for k in range(5):
            nm_p = f"w10_p_s{sd}_f{k}"
            p_jobs.append({
                "name": nm_p, "stage_tag": f"w10_swap_s{sd}", "arm": "w10_swap", "fold": k, "use_c39": use_c39, "perm_seed": sd,
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "local_fixed": str(local_fixed_npz),
                "out_npz": str(jd_p / f"{nm_p}.npz"),
            })
            nm_t = f"w10_t_s{sd}_f{k}"
            t_jobs.append({
                "name": nm_t, "stage_tag": f"w10_swap_s{sd}", "arm": "w10_swap", "fold": k, "use_c39": use_c39, "perm_seed": sd,
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz), "t_gram_npz": str(work_cache_dir / "t_gram_cache.npz"),
                "out_npz": str(jd_t / f"{nm_t}.npz"),
            })
            nm_ps = f"w10_psort_s{sd}_f{k}"
            ps_jobs.append({
                "name": nm_ps, "stage_tag": "w10_psort_cycperm", "base_name": c_prim, "step": f"psort_cycperm_{sd - W10_SEEDS[0]}",
                "fold": k, "arm_kind": "single",
                "v5_out": str(v5_out), "axes_bundle": str(axes_bundle_npz),
                "w2_wb": str(old_cache_dir / "w2_wave_blocks_c50.npz"),
                "w6_vw": str(w6_cache_dir / "w6_wave_views_c50.npz"),
                "old_views": str(work_cache_dir / "w7_w10_old_views.npz"),
                "local_fixed": str(local_fixed_npz),
                "out_npz": str(jd_ps / f"{nm_ps}.npz"),
            })

    p_res = _exec_parallel(_p_worker_w8w9, p_jobs, max_workers, "W10-P-swap")
    t_res = _exec_parallel(_t_worker_w8w9, t_jobs, max_workers, "W10-T-swap")
    ps_res = _exec_parallel(_p_worker_w7, ps_jobs, max_workers, "W10-P-PsortPerm")

    p_swap = np.full((len(W10_SEEDS), 578), np.nan, dtype=np.float64)
    for r in p_res:
        lg = r["log"]
        si = int(lg["stage_tag"].split("_s")[-1]) - W10_SEEDS[0]
        p_swap[si, helds[int(lg["fold"])]] = r["pred"]

    t_swap = np.full((len(W10_SEEDS), 578, 4, 36), np.nan, dtype=np.float64)
    for r in t_res:
        lg = r["log"]
        si = int(lg["stage_tag"].split("_s")[-1]) - W10_SEEDS[0]
        t_swap[si, r["held_cells"], r["held_prefixes"]] = r["pred_knots"]

    ps_perm = np.full((len(W10_SEEDS), 578), np.nan, dtype=np.float64)
    for r in ps_res:
        lg = r["log"]
        si = int(lg["step"].split("_")[-1])
        ps_perm[si, helds[int(lg["fold"])]] = r["pred"]
    assert np.all(np.isfinite(ps_perm))

    # Measure real U sign-flip rates on matched cells
    axes_b = _load_bundle(axes_bundle_npz)
    flip_rates_p, flip_rates_t = [], []
    for sd in W10_SEEDS:
        fp_l, ft_l = [], []
        for ci in range(578):
            for si in range(4):
                if bool(axes_b["matched"][ci, si]):
                    np_c = int(axes_b["n_pairs"][ci, si])
                    pairs_c = axes_b["pairs"][ci, si, :np_c]
                    pu = axes_b["pair_U"][ci, si, :np_c]
                    u_sw, sg = sign_swap_mean(pu, sd, ci, pairs_c)
                    changed = float(np.linalg.norm(u_sw - axes_b["U"][ci, si]) > 1e-12)
                    ft_l.append(changed)
                    if si == S50_IDX:
                        fp_l.append(changed)
        flip_rates_p.append(float(np.mean(fp_l)) if fp_l else 0.0)
        flip_rates_t.append(float(np.mean(ft_l)) if ft_l else 0.0)

    atomic_write_npz(
        work_cache_dir / "w10_preds.npz",
        p_swap=p_swap, t_swap=t_swap, ps_perm=ps_perm,
        flip_rates_p=np.asarray(flip_rates_p, dtype=np.float64),
        flip_rates_t=np.asarray(flip_rates_t, dtype=np.float64),
    )
    return {
        "status": "PASS",
        "mean_flip_rate_P": float(np.mean(flip_rates_p)),
        "mean_flip_rate_T": float(np.mean(flip_rates_t)),
    }


def _generate_manifest(report_dir: Path) -> None:
    files: Dict[str, str] = {}
    for p in sorted(report_dir.iterdir()):
        if not p.is_file() or p.name == "manifest.json":
            continue
        files[p.name] = sha256_file(p)
    write_json_lf(report_dir / "manifest.json", {"schema": 1, "files": files})


def run_summarize(
    repo_root: Path,
    v5_out: Path,
    local_fixed_npz: Path,
    axes_bundle_npz: Path,
    axes_cov_csv: Path,
    work_cache_dir: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    pre = json.loads((work_cache_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    w7_p = _load_bundle(work_cache_dir / "w7_preds.npz")
    w7_logs = json.loads((work_cache_dir / "w7_logs.json").read_text(encoding="utf-8"))
    w89_p = _load_bundle(work_cache_dir / "w8w9_p_preds.npz")
    w89_t = _load_bundle(work_cache_dir / "w8w9_t_knots.npz")
    w89_meta = json.loads((work_cache_dir / "w8w9_logs.json").read_text(encoding="utf-8"))
    w10 = _load_bundle(work_cache_dir / "w10_preds.npz")
    axes_b = _load_bundle(axes_bundle_npz)
    lb = _load_bundle(local_fixed_npz)
    gram = _load_bundle(work_cache_dir / "t_gram_cache.npz")
    oldv = _load_bundle(work_cache_dir / "w7_w10_old_views.npz")
    lbl = _load_v5b_labels_for_scorer(v5_out)
    st = _build_stage_masks(lbl, lb, h=200)
    cases = cut_five_subsets(lbl["groups"], st, expect_train578=True)
    anon_map = make_anon_group_map(lbl["groups"], seed=ANON_GROUP_SEED)
    shared_c = _load_contrasts()

    # 1. Historical replay CSV
    write_csv_lf(report_dir / "historical_replay.csv", pre["hist_rows"])

    # 2. Feature provenance CSV (39d C39_clean + C54 + W8 blocks)
    prov_rows = [
        {"block": "C39_clean_Z_S", "cols": "0..12", "dims": 13, "max_cycle": "S (cr<=min(S,10))", "binary_cols": "0,1,2,3,4,12", "audit_status": "PASS" if pre["c39_parity"]["c39_eligible_primary"] else "FAIL"},
        {"block": "C39_clean_anchor", "cols": "13..16", "dims": 4, "max_cycle": "S", "binary_cols": "16", "audit_status": "PASS"},
        {"block": "C39_clean_soh_dyn", "cols": "17..38", "dims": 22, "max_cycle": "S", "binary_cols": "", "audit_status": "PASS"},
        {"block": "C54_S50", "cols": "0..53", "dims": 54, "max_cycle": "50", "binary_cols": "0,1,2,3,4,12,16", "audit_status": "PASS"},
        {"block": "B_D_scalars", "cols": "0..6", "dims": 7, "max_cycle": "S", "binary_cols": "", "audit_status": "PASS"},
        {"block": "B_qual_scalars", "cols": "0..36", "dims": 37, "max_cycle": "S", "binary_cols": ",".join(str(x) for x in BQUAL_BINARY_COLS), "audit_status": "PASS"},
        {"block": "W8_VZ_QV_U_E_M", "cols": "0..15 each", "dims": 16, "max_cycle": "S (early 1..w, late S-w+1..S)", "binary_cols": "", "audit_status": "PASS"},
    ]
    write_csv_lf(report_dir / "feature_provenance.csv", prov_rows)

    # 3. Blind + scored coverage CSV
    cov_blind = list(csv.DictReader(axes_cov_csv.open(encoding="utf-8")))
    for r in cov_blind:
        r["table_kind"] = "blind_raw_extraction"
    p_cov = w89_meta["p_cov"]
    t_cov = w89_meta["t_cov"]
    cov_blind.append({
        "S": 50, "domain": "SCORED_P_NEAR", "cells": p_cov["matched_cells_S50_all578"],
        "raw_window_cycles": p_cov["total_pairs"], "prim_segs": p_cov["pairs"], "sens_segs": 0,
        "matched_cells_prim": p_cov["groups"], "matched_pct_prim": round(100.0 * p_cov["pairs"] / max(p_cov["total_pairs"], 1), 2),
        "matched_cells_sens": 0, "matched_cells_temp_complete": 0, "mean_pairs_if_matched": 0,
        "dup_ts_total": 0, "max_dup_v_span_V": "", "max_trap_rel_diff": "", "max_dev_cap_rel_err": "",
        "max_identity_err_ah": "", "top_match_fail": f"domains={p_cov['domains']};folds={p_cov['folds']}",
        "cap_status": "", "top_seg_rej": "", "table_kind": "scored_gate_P",
    })
    cov_blind.append({
        "S": 0, "domain": "SCORED_T_ALL", "cells": t_cov["total_cells"],
        "raw_window_cycles": t_cov["total_rows"], "prim_segs": t_cov["rows"], "sens_segs": 0,
        "matched_cells_prim": t_cov["cells_with_ge1_matched_S"], "matched_pct_prim": round(100.0 * t_cov["rows"] / max(t_cov["total_rows"], 1), 2),
        "matched_cells_sens": 0, "matched_cells_temp_complete": 0, "mean_pairs_if_matched": 0,
        "dup_ts_total": 0, "max_dup_v_span_V": "", "max_trap_rel_diff": "", "max_dev_cap_rel_err": "",
        "max_identity_err_ah": "", "top_match_fail": f"groups={t_cov['groups']};domains={t_cov['domains']};folds={t_cov['folds']}",
        "cap_status": "", "top_seg_rej": "", "table_kind": "scored_gate_T",
    })
    write_csv_lf(report_dir / "coverage_and_rejections.csv", cov_blind)

    # 4. W7 same-base controls & W6 bridge CSV
    w7_rows = []
    for k_arr in sorted(w7_p.files if hasattr(w7_p, "files") else w7_p.keys()):
        stage, bname, stp = k_arr.split("|", 2)
        for sc in ("Near", "All", "Other"):
            pm = _verify_pair_metrics_with_core(st["d"], w7_p[k_arr], lbl["groups"], cases[sc])
            da = pm["dir_all"]
            dok = np.isfinite(da)
            sub_logs = [lg for lg in w7_logs if lg["stage"] == stage and lg["base_name"] == bname and lg["step"] == stp]
            w7_rows.append({
                "stage": stage, "base_name": bname, "step": stp, "subset": sc,
                "n_groups": int(len(pm["group_ids"])), "n_pairs": int(pm["n_pairs"].sum()),
                "mse_group_eq_x1e6": float(pm["mse"].mean()),
                "mae_pp_group_eq": float(pm["mae"].mean()),
                "dir_all_pct": float(da[dok].mean() * 100.0) if dok.any() else float("nan"),
                "mean_active_cols": float(np.mean([x.get("n_active_cols", 0) for x in sub_logs])),
                "mean_eff_rank": float(np.mean([x.get("eff_rank", 0.0) for x in sub_logs])),
                "mean_last_block_d2_share": float(np.mean([x["d2_shares"][-1] for x in sub_logs if x.get("d2_shares")])) if any(x.get("d2_shares") for x in sub_logs) else float("nan"),
            })
    write_csv_lf(report_dir / "w7_same_base_controls.csv", w7_rows)

    # 5. W8 axes identity & stats summary
    m_all = axes_b["matched"]
    id_rows = []
    for si, S in enumerate(PREFIXES):
        ms = m_all[:, si]
        if not ms.any():
            continue
        id_rows.append({
            "S": S, "n_matched_cells": int(ms.sum()),
            "VZ_mean_abs": float(np.mean(np.abs(axes_b["VZ"][ms, si]))),
            "QV_mean_abs": float(np.mean(np.abs(axes_b["QV"][ms, si]))),
            "U_mean_abs": float(np.mean(np.abs(axes_b["U"][ms, si]))),
            "E_mean": float(np.mean(axes_b["E"][ms, si])),
            "M_mean": float(np.mean(axes_b["M"][ms, si])),
            "span_frac_median": float(np.median(axes_b["span_frac"][ms, si])),
            "v_span_median_V": float(np.median(axes_b["v_hi"][ms, si] - axes_b["v_lo"][ms, si])),
            "temp_complete_cells": int((ms & axes_b["temp_all_finite"][:, si]).sum()),
        })
    write_csv_lf(report_dir / "w8_axes_identity.csv", id_rows)

    # 6. W9 CV lineage CSV
    lin_rows = []
    for lg in (w7_logs + w89_meta["p_logs"] + w89_meta["t_logs"]):
        lin_rows.append({
            "task": lg.get("task", "P"), "stage": lg.get("stage", lg.get("stage_tag", "")),
            "arm": lg.get("arm", lg.get("step", "")), "fold": int(lg["fold"]),
            "arm_kind": lg.get("arm_kind", ""), "alpha": lg.get("alpha", ""), "lam": lg.get("lam", ""),
            "gamma": lg.get("gamma", 1.0), "zero_corr": lg.get("zero_corr", False),
            "n_active_cols": lg.get("n_active_cols", ""), "n_eff_dims": lg.get("n_eff_dims", ""),
            "approx_rel_frob_err": lg.get("approx_rel_frob_err", ""),
            "iters": lg.get("iters", ""), "rel_res": lg.get("rel_res", ""), "converged": lg.get("converged", ""),
            "used_fallback": lg.get("used_fallback", False),
        })
    write_csv_lf(report_dir / "w9_cv_lineage.csv", lin_rows)

    # 7. Score P and T main arms + W10 20-seed swaps (score EACH seed first, then average!)
    anon_stat_rows: List[Dict[str, Any]] = []
    main_rows: List[Dict[str, Any]] = []
    p_group_records: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    t_group_records: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    pred_B_p = w89_p["w8w9_primary|B"]
    ij_near = cases["Near"]
    ij_all = cases["All"]
    ij_other = cases["Other"]
    m50 = axes_b["matched"][:, S50_IDX]
    ok_near_mask = m50[ij_near[0]] & m50[ij_near[1]]
    ij_near_common = (ij_near[0][ok_near_mask], ij_near[1][ok_near_mask])
    ok_other_mask = m50[ij_other[0]] & m50[ij_other[1]]
    ij_other_common = (ij_other[0][ok_other_mask], ij_other[1][ok_other_mask])
    temp_ok_p = ok_near_mask & axes_b["temp_all_finite"][ij_near[0], S50_IDX] & axes_b["temp_all_finite"][ij_near[1], S50_IDX]
    ij_near_temp = (ij_near[0][temp_ok_p], ij_near[1][temp_ok_p])

    p_subsets = [
        ("Near", ij_near), ("Near_common", ij_near_common), ("All", ij_all), ("Other", ij_other),
        ("SameGroups_Near", cases["SameGroups_Near"]), ("SameGroups_Other", cases["SameGroups_Other"]),
        ("Near_temp_complete", ij_near_temp),
    ]
    p_arm_preds_map = {a: w89_p[f"w8w9_primary|{a}"] for a in W8_W9_ARMS if f"w8w9_primary|{a}" in w89_p}

    for sub_nm, ij_s in p_subsets:
        if len(ij_s[0]) == 0:
            continue
        for arm in list(W8_W9_ARMS) + ["mean20_loss_addcv_XM_Uswap"]:
            if arm == "mean20_loss_addcv_XM_Uswap":
                reps = [_score_p_pairs_with_fallback(st["d"], w10["p_swap"][si], pred_B_p, lbl["groups"], ij_s) for si in range(len(W10_SEEDS))]
                gids = reps[0]["group_ids"]
                mse_g = np.mean([r["mse"] for r in reps], axis=0)
                mae_g = np.mean([r["mae"] for r in reps], axis=0)
                with np.errstate(invalid="ignore"):
                    dir_g = np.nanmean([r["dir_all"] for r in reps], axis=0)
                n_p = reps[0]["n_pairs"]
                n_fb = reps[0]["n_fallback"]
            else:
                pm = _score_p_pairs_with_fallback(st["d"], p_arm_preds_map[arm], pred_B_p, lbl["groups"], ij_s)
                gids, mse_g, mae_g, dir_g, n_p, n_fb = pm["group_ids"], pm["mse"], pm["mae"], pm["dir_all"], pm["n_pairs"], pm["n_fallback"]
            g_dom = np.array([str(lbl["domains"][np.flatnonzero(lbl["groups"] == int(g))[0]]) for g in gids])
            dok = np.isfinite(dir_g)
            main_rows.append({
                "task": "P", "subset": sub_nm, "arm": arm, "n_groups": int(len(gids)), "n_units": int(n_p.sum()),
                "primary_mse_x1e6": float(mse_g.mean()),
                "pair_eq_mse_x1e6": float(np.sum(mse_g * n_p) / max(int(n_p.sum()), 1)),
                "domain_eq_mse_x1e6": float(np.mean([mse_g[g_dom == d].mean() for d in sorted(set(g_dom.tolist()))])),
                "mae_pp": float(mae_g.mean()),
                "dir_all_pct": float(dir_g[dok].mean() * 100.0) if dok.any() else float("nan"),
                "n_fallback": int(n_fb.sum()),
            })
            if sub_nm == "Near":
                order = np.argsort([anon_map[int(g)] for g in gids])
                for oi in order.tolist():
                    rg = int(gids[oi])
                    r0 = int(np.flatnonzero(lbl["groups"] == rg)[0])
                    dm = None if not math.isfinite(float(dir_g[oi])) else float(dir_g[oi])
                    rec = {
                        "task": "P", "subset": "Near", "arm": arm, "anon_group": anon_map[rg],
                        "domain": str(lbl["domains"][r0]), "fold": int(lbl["fold"][r0]),
                        "n_units": 1, "n_pairs": int(n_p[oi]),
                        "loss_sum": f"{float(mse_g[oi]):.10f}", "loss_mean": f"{float(mse_g[oi]):.10f}",
                        "dir_all_mean": "" if dm is None else f"{dm:.10f}",
                        "n_fallback": int(n_fb[oi]),
                    }
                    anon_stat_rows.append(rec)
                    p_group_records[arm][anon_map[rg]] = {
                        "domain": rec["domain"], "fold": rec["fold"], "n_units": 1.0,
                        "n_pairs": int(n_p[oi]), "loss_sum": float(mse_g[oi]), "loss_mean": float(mse_g[oi]),
                        "dir_all_mean": dm, "n_fallback": int(n_fb[oi]),
                    }

    # Score T main arms + W10 swaps + direct-interpolation check
    knots_B_t = w89_t["w8w9_primary|B"]
    t_scored: Dict[str, Dict[str, Any]] = {}
    max_t_direct_err = 0.0
    for arm in W8_W9_ARMS:
        sc = _score_t_knots_with_fallback(w89_t[f"w8w9_primary|{arm}"], knots_B_t, gram, lbl, verify_direct=(arm in ("B", "X", "addcv_X_U", "addcv_XM_U")))
        t_scored[arm] = sc
        max_t_direct_err = max(max_t_direct_err, float(sc["max_direct_err"]))
    t_swap_reps = [_score_t_knots_with_fallback(w10["t_swap"][si], knots_B_t, gram, lbl, verify_direct=(si == 0)) for si in range(len(W10_SEEDS))]
    max_t_direct_err = max(max_t_direct_err, float(t_swap_reps[0]["max_direct_err"]))
    t_swap_cell_mse = np.mean([r["cell_mse"] for r in t_swap_reps], axis=0)
    t_swap_row_mse = np.mean([r["row_mse"] for r in t_swap_reps], axis=0)
    t_swap_cell_fb = t_swap_reps[0]["cell_fb"]
    t_swap_band_sq = np.mean([r["band_sq"] for r in t_swap_reps], axis=0)
    t_swap_band_n = t_swap_reps[0]["band_n"]

    # T common-available cell mask (cells with >=1 matched S, and matched-row subset)
    t_rv = gram["row_valid"]
    t_mt = axes_b["matched"] & t_rv
    uniq_g = np.unique(lbl["groups"])
    for arm in list(W8_W9_ARMS) + ["mean20_loss_addcv_XM_Uswap"]:
        if arm == "mean20_loss_addcv_XM_Uswap":
            cmse, rmse, cfb = t_swap_cell_mse, t_swap_row_mse, t_swap_cell_fb
        else:
            cmse, rmse, cfb = t_scored[arm]["cell_mse"], t_scored[arm]["row_mse"], t_scored[arm]["cell_fb"]
        g_mses = [float(cmse[lbl["groups"] == g].mean()) for g in uniq_g]
        d_mses = [float(cmse[lbl["domains"] == d].mean()) for d in sorted(set(lbl["domains"].tolist()))]
        main_rows.append({
            "task": "T", "subset": "All_578", "arm": arm, "n_groups": int(len(uniq_g)), "n_units": 578,
            "primary_mse_x1e6": float(cmse.mean()),
            "pair_eq_mse_x1e6": float(np.nanmean(np.where(t_rv, rmse, np.nan))),
            "domain_eq_mse_x1e6": float(np.mean(d_mses)),
            "mae_pp": float("nan"), "dir_all_pct": float("nan"),
            "n_fallback": int(cfb.sum()),
        })
        # Also matched-row-only T subset (per-cell mean over matched S only)
        mcnt = t_mt.sum(axis=1)
        cok = mcnt > 0
        if cok.any():
            cmse_m = np.nansum(np.where(t_mt[cok], rmse[cok], 0.0), axis=1) / mcnt[cok]
            main_rows.append({
                "task": "T", "subset": "Matched_rows_only", "arm": arm,
                "n_groups": int(len(np.unique(lbl["groups"][cok]))), "n_units": int(cok.sum()),
                "primary_mse_x1e6": float(cmse_m.mean()),
                "pair_eq_mse_x1e6": float(np.nanmean(np.where(t_mt, rmse, np.nan))),
                "domain_eq_mse_x1e6": float(np.mean([cmse_m[lbl["domains"][cok] == d].mean() for d in sorted(set(lbl["domains"][cok].tolist()))])),
                "mae_pp": float("nan"), "dir_all_pct": float("nan"), "n_fallback": 0,
            })
        # Anon per-group sufficient stats for All_578
        order_g = sorted(uniq_g.tolist(), key=lambda g: anon_map[int(g)])
        for rg in order_g:
            mask_g = lbl["groups"] == rg
            r0 = int(np.flatnonzero(mask_g)[0])
            nc = int(mask_g.sum())
            ls = float(cmse[mask_g].sum())
            rec = {
                "task": "T", "subset": "All_578", "arm": arm, "anon_group": anon_map[rg],
                "domain": str(lbl["domains"][r0]), "fold": int(lbl["fold"][r0]),
                "n_units": nc, "n_pairs": 0,
                "loss_sum": f"{ls:.10f}", "loss_mean": f"{ls / nc:.10f}",
                "dir_all_mean": "", "n_fallback": int(cfb[mask_g].sum()),
            }
            anon_stat_rows.append(rec)
            t_group_records[arm][anon_map[rg]] = {
                "domain": rec["domain"], "fold": rec["fold"], "n_units": float(nc),
                "n_pairs": 0, "loss_sum": ls, "loss_mean": ls / nc,
                "dir_all_mean": None, "n_fallback": int(cfb[mask_g].sum()),
            }

    write_csv_lf(report_dir / "main_results.csv", main_rows)
    write_gzip_csv_lf(
        report_dir / "anon_group_sufficient_stats.csv.gz", anon_stat_rows,
        fieldnames=["task", "subset", "arm", "anon_group", "domain", "fold", "n_units", "n_pairs", "loss_sum", "loss_mean", "dir_all_mean", "n_fallback"],
    )

    # 8. W10 20-seed table (new U swaps + old Psort whole-cycle perm)
    w10_rows = []
    p_xm_ref = _score_p_pairs_with_fallback(st["d"], p_arm_preds_map["addcv_XM_U"], pred_B_p, lbl["groups"], ij_near)
    t_xm_ref = float(t_scored["addcv_XM_U"]["cell_mse"].mean())
    for si, sd in enumerate(W10_SEEDS):
        rp = _score_p_pairs_with_fallback(st["d"], w10["p_swap"][si], pred_B_p, lbl["groups"], ij_near)
        w10_rows.append({
            "task": "P", "kind": "U_pair_swap", "seed": sd,
            "mse_x1e6": float(rp["mse"].mean()), "ref_real_mse_x1e6": float(p_xm_ref["mse"].mean()),
            "real_gain_vs_perm": float(rp["mse"].mean() - p_xm_ref["mse"].mean()),
            "flip_rate": float(w10["flip_rates_p"][si]),
        })
        w10_rows.append({
            "task": "T", "kind": "U_pair_swap", "seed": sd,
            "mse_x1e6": float(t_swap_reps[si]["cell_mse"].mean()), "ref_real_mse_x1e6": t_xm_ref,
            "real_gain_vs_perm": float(t_swap_reps[si]["cell_mse"].mean() - t_xm_ref),
            "flip_rate": float(w10["flip_rates_t"][si]),
        })
    # Old Psort whole-cycle permutation on P
    c_prim = "C39_clean" if pre["c39_parity"]["c39_eligible_primary"] else "C54"
    psort_real_key = f"w7_same_base|{c_prim}|+Psort"
    psort_all_key = f"w7_same_base|{c_prim}|+Psort_all_rep3"
    vb = oldv["valid_both_dirs"]
    vb_mask = vb[ij_near[0]] & vb[ij_near[1]]
    ij_near_vb = (ij_near[0][vb_mask], ij_near[1][vb_mask])
    pm_psr = _verify_pair_metrics_with_core(st["d"], w7_p[psort_real_key], lbl["groups"], ij_near)
    pm_psa = _verify_pair_metrics_with_core(st["d"], w7_p[psort_all_key], lbl["groups"], ij_near)
    for si, sd in enumerate(W10_SEEDS):
        rp_old = _verify_pair_metrics_with_core(st["d"], w10["ps_perm"][si], lbl["groups"], ij_near)
        rp_vb = _verify_pair_metrics_with_core(st["d"], w10["ps_perm"][si], lbl["groups"], ij_near_vb)
        w10_rows.append({
            "task": "P_old", "kind": "Psort_whole_cycle_perm_Near", "seed": sd,
            "mse_x1e6": float(rp_old["mse"].mean()), "ref_real_mse_x1e6": float(pm_psr["mse"].mean()),
            "real_gain_vs_perm": float(rp_old["mse"].mean() - pm_psr["mse"].mean()),
            "flip_rate": float(oldv["endpoint_changed_frac_seed0"][0]),
        })
        w10_rows.append({
            "task": "P_old", "kind": "Psort_whole_cycle_perm_ValidBoth", "seed": sd,
            "mse_x1e6": float(rp_vb["mse"].mean()), "ref_real_mse_x1e6": float(_verify_pair_metrics_with_core(st["d"], w7_p[psort_real_key], lbl["groups"], ij_near_vb)["mse"].mean()),
            "real_gain_vs_perm": float(rp_vb["mse"].mean() - _verify_pair_metrics_with_core(st["d"], w7_p[psort_real_key], lbl["groups"], ij_near_vb)["mse"].mean()),
            "flip_rate": float(oldv["endpoint_changed_frac_seed0"][0]),
        })
    write_csv_lf(report_dir / "w10_permutations.csv", w10_rows)

    # 9. Primary 7-contrast families
    p_rows, p_info = compute_family_from_group_records(p_group_records, shared_c, task="P", n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    t_rows, t_info = compute_family_from_group_records(t_group_records, shared_c, task="T", n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    write_csv_lf(report_dir / "primary_contrasts.csv", p_rows + t_rows)

    # 10. Domain / fold / 4-band additive breakdown
    breakdown_rows: List[Dict[str, Any]] = []
    # P domain contributions for Contrast #1 (B - addcv_X_U)
    p_dom_plot_rows = []
    if p_rows:
        g_b = p_group_records["B"]
        g_u = p_group_records["addcv_X_U"]
        g_keys = sorted(g_b.keys())
        n_g_all = len(g_keys)
        for d in sorted({g_b[g]["domain"] for g in g_keys}):
            gd = [g for g in g_keys if g_b[g]["domain"] == d]
            contrib = sum(g_b[g]["loss_mean"] - g_u[g]["loss_mean"] for g in gd) / float(n_g_all)
            rec_d = {
                "kind": "P_domain_gain", "arm_pair": "B-addcv_X_U", "scope": "Near",
                "domain": d, "band": "", "n_units": len(gd),
                "contrib_gain_mse_x1e6": contrib,
                "total_gain_mse_x1e6": float(p_rows[0]["gain_mse_x1e6"]),
                "cond_mse_base": float(np.mean([g_b[g]["loss_mean"] for g in gd])),
                "cond_mse_cand": float(np.mean([g_u[g]["loss_mean"] for g in gd])),
            }
            breakdown_rows.append(rec_d)
            p_dom_plot_rows.append(rec_d)

    # T 4-band additive contributions for (B - addcv_X_U) and (X - addcv_X_U) and (X_M - addcv_XM_U)
    t_band_plot_rows = []
    for pair_nm, ba, ca in (("B-addcv_X_U", "B", "addcv_X_U"), ("X-addcv_X_U", "X", "addcv_X_U"), ("X_M-addcv_XM_U", "X_M", "addcv_XM_U")):
        bs_b, bn_b = t_scored[ba]["band_sq"], t_scored[ba]["band_n"]
        bs_c, bn_c = t_scored[ca]["band_sq"], t_scored[ca]["band_n"]
        tot_n_row = np.maximum(bn_b.sum(axis=2), 1)
        n_val_s = np.maximum(t_rv.sum(axis=1), 1)
        tot_g = float((t_scored[ba]["cell_mse"] - t_scored[ca]["cell_mse"]).mean())
        for bi, bnm in enumerate(BAND_NAMES):
            # Exact additive contribution: cell-equal -> valid-S-equal -> (band_SSE_diff / L_row)
            contrib_row = np.where(t_rv, (bs_b[:, :, bi] - bs_c[:, :, bi]) / tot_n_row, 0.0)
            contrib = float(np.mean(contrib_row.sum(axis=1) / n_val_s))
            has_b = bn_b[:, :, bi] > 0
            b_mse_base = float(np.sum(bs_b[:, :, bi]) / max(int(bn_b[:, :, bi].sum()), 1))
            b_mse_cand = float(np.sum(bs_c[:, :, bi]) / max(int(bn_c[:, :, bi].sum()), 1))
            rec_b = {
                "kind": "T_band_gain", "arm_pair": pair_nm, "scope": "All_578",
                "domain": "", "band": bnm, "n_units": int(has_b.any(axis=1).sum()),
                "contrib_gain_mse_x1e6": contrib, "total_gain_mse_x1e6": tot_g,
                "cond_mse_base": b_mse_base, "cond_mse_cand": b_mse_cand,
            }
            breakdown_rows.append(rec_b)
            if pair_nm == "B-addcv_X_U":
                t_band_plot_rows.append(rec_b)
        # T domain contributions
        for d in sorted(set(lbl["domains"].tolist())):
            dm = lbl["domains"] == d
            breakdown_rows.append({
                "kind": "T_domain_gain", "arm_pair": pair_nm, "scope": "All_578",
                "domain": d, "band": "", "n_units": int(dm.sum()),
                "contrib_gain_mse_x1e6": float((t_scored[ba]["cell_mse"][dm] - t_scored[ca]["cell_mse"][dm]).sum() / 578.0),
                "total_gain_mse_x1e6": tot_g,
                "cond_mse_base": float(t_scored[ba]["cell_mse"][dm].mean()),
                "cond_mse_cand": float(t_scored[ca]["cell_mse"][dm].mean()),
            })
    # T per-S breakdown
    for si, S in enumerate(PREFIXES):
        ok_s = t_rv[:, si]
        breakdown_rows.append({
            "kind": "T_prefix_S", "arm_pair": "B-addcv_X_U", "scope": f"S={S}",
            "domain": "", "band": "", "n_units": int(ok_s.sum()),
            "contrib_gain_mse_x1e6": float((t_scored["B"]["row_mse"][ok_s, si] - t_scored["addcv_X_U"]["row_mse"][ok_s, si]).mean()),
            "total_gain_mse_x1e6": float((t_scored["B"]["cell_mse"] - t_scored["addcv_X_U"]["cell_mse"]).mean()),
            "cond_mse_base": float(t_scored["B"]["row_mse"][ok_s, si].mean()),
            "cond_mse_cand": float(t_scored["addcv_X_U"]["row_mse"][ok_s, si].mean()),
        })
    write_csv_lf(report_dir / "domain_fold_band_breakdown.csv", breakdown_rows)

    # 11. Sensitivity & robustness (Fold-0 exact-kernel check, P NCV, P gamma, P plateau, disjoint pairs, P RWTH/MATR)
    sens_rows: List[Dict[str, Any]] = []
    # T Fold-0 exact-kernel check
    f0_exact_flip = False
    f0_exact_checked = False
    if "w9_t_fold0_exact|X" in w89_t and "w9_t_fold0_exact|addcv_X_U" in w89_t:
        f0_exact_checked = True
        _, helds = _load_fold_indices(v5_out)
        h0 = helds[0]
        sc_nx = _score_t_knots_with_fallback(w89_t["w8w9_primary|X"], knots_B_t, gram, lbl)
        sc_nu = _score_t_knots_with_fallback(w89_t["w8w9_primary|addcv_X_U"], knots_B_t, gram, lbl)
        sc_ex = _score_t_knots_with_fallback(w89_t["w9_t_fold0_exact|X"], knots_B_t, gram, lbl)
        sc_eu = _score_t_knots_with_fallback(w89_t["w9_t_fold0_exact|addcv_X_U"], knots_B_t, gram, lbl)
        g_nys = float((sc_nx["cell_mse"][h0] - sc_nu["cell_mse"][h0]).mean())
        g_exa = float((sc_ex["cell_mse"][h0] - sc_eu["cell_mse"][h0]).mean())
        f0_exact_flip = bool((g_nys > 0.0 and g_exa <= 0.0) or (g_nys < 0.0 and g_exa >= 0.0))
        sens_rows.append({
            "task": "T", "sensitivity": "fold0_exact_vs_nystrom_X_minus_addcvXU",
            "metric_primary": g_nys, "metric_sens": g_exa,
            "note": f"sign_flip={f0_exact_flip}",
        })
    # P NCV, gamma, plateau (use matching sensitivity B fallback when present)
    for tag, prefix_k in (("near_inner_cv", "w9_ncv_P"), ("gamma_sens", "w9_gamma_sens_P"), ("plateau_relaxed", "w8_plateau_sens_P")):
        b_fb = w89_p[f"{prefix_k}|B"] if f"{prefix_k}|B" in w89_p else pred_B_p
        for k_arr in sorted(w89_p.files if hasattr(w89_p, "files") else w89_p.keys()):
            if k_arr.startswith(prefix_k + "|"):
                arm = k_arr.split("|", 1)[1]
                if arm not in p_arm_preds_map:
                    continue
                pm_s = _score_p_pairs_with_fallback(st["d"], w89_p[k_arr], b_fb, lbl["groups"], ij_near)
                pm_p = _score_p_pairs_with_fallback(st["d"], p_arm_preds_map[arm], pred_B_p, lbl["groups"], ij_near)
                sens_rows.append({
                    "task": "P", "sensitivity": f"{tag}:{arm}",
                    "metric_primary": float(pm_p["mse"].mean()), "metric_sens": float(pm_s["mse"].mean()),
                    "note": f"delta={float(pm_p['mse'].mean() - pm_s['mse'].mean()):+.4f}",
                })
    # Top-3 positive & top-3 negative anonymized groups for Contrast #1 (B - addcv_X_U)
    if p_rows and "B" in p_group_records and "addcv_X_U" in p_group_records:
        pg_gains = sorted(
            [(p_group_records["B"][g]["loss_mean"] - p_group_records["addcv_X_U"][g]["loss_mean"], g, p_group_records["B"][g]["domain"]) for g in p_group_records["B"]],
            key=lambda x: x[0],
        )
        for rank_lbl, item in [("neg1", pg_gains[0]), ("neg2", pg_gains[1]), ("neg3", pg_gains[2]), ("pos1", pg_gains[-1]), ("pos2", pg_gains[-2]), ("pos3", pg_gains[-3])]:
            sens_rows.append({
                "task": "P", "sensitivity": f"extreme_group_c1_{rank_lbl}",
                "metric_primary": float(item[0]), "metric_sens": float("nan"),
                "note": f"anon_group={item[1]},domain={item[2]}",
            })
    if t_rows and "B" in t_group_records and "addcv_X_U" in t_group_records:
        tg_gains = sorted(
            [(t_group_records["B"][g]["loss_mean"] - t_group_records["addcv_X_U"][g]["loss_mean"], g, t_group_records["B"][g]["domain"], int(t_group_records["B"][g]["n_units"])) for g in t_group_records["B"]],
            key=lambda x: x[0],
        )
        for rank_lbl, item in [("neg1", tg_gains[0]), ("neg2", tg_gains[1]), ("neg3", tg_gains[2]), ("pos1", tg_gains[-1]), ("pos2", tg_gains[-2]), ("pos3", tg_gains[-3])]:
            sens_rows.append({
                "task": "T", "sensitivity": f"extreme_group_c1_{rank_lbl}",
                "metric_primary": float(item[0]), "metric_sens": float("nan"),
                "note": f"anon_group={item[1]},domain={item[2]},cells={item[3]}",
            })
    # P leave RWTH / MATR / disjoint pairs
    for ex_d in ("RWTH", "MATR"):
        m_ex = (lbl["domains"][ij_near[0]] != ex_d)
        ij_ex = (ij_near[0][m_ex], ij_near[1][m_ex])
        if len(ij_ex[0]) > 0:
            mb = _score_p_pairs_with_fallback(st["d"], pred_B_p, pred_B_p, lbl["groups"], ij_ex)
            mu = _score_p_pairs_with_fallback(st["d"], p_arm_preds_map["addcv_X_U"], pred_B_p, lbl["groups"], ij_ex)
            sens_rows.append({
                "task": "P", "sensitivity": f"leave_{ex_d}_B_minus_addcvXU",
                "metric_primary": float(p_rows[0]["gain_mse_x1e6"]) if p_rows else float("nan"),
                "metric_sens": float((mb["mse"] - mu["mse"]).mean()),
                "note": f"n_groups={len(mb['group_ids'])},n_pairs={int(mb['n_pairs'].sum())}",
            })
    ij_disj_n = _deterministic_disjoint_pairs(ij_near, lbl["groups"], st["match_ab"])
    mb_dn = _score_p_pairs_with_fallback(st["d"], pred_B_p, pred_B_p, lbl["groups"], ij_disj_n)
    mu_dn = _score_p_pairs_with_fallback(st["d"], p_arm_preds_map["addcv_X_U"], pred_B_p, lbl["groups"], ij_disj_n)
    sens_rows.append({
        "task": "P", "sensitivity": "disjoint_pairs_Near_B_minus_addcvXU",
        "metric_primary": float(p_rows[0]["gain_mse_x1e6"]) if p_rows else float("nan"),
        "metric_sens": float((mb_dn["mse"] - mu_dn["mse"]).mean()),
        "note": f"n_groups={len(mb_dn['group_ids'])},n_pairs={int(mb_dn['n_pairs'].sum())}",
    })
    for dr in pre["hist_extra"]["disjoint_pairs_w6"]:
        sens_rows.append({
            "task": "P", "sensitivity": f"W6_disjoint_{dr['subset']}_B0_minus_Psort",
            "metric_primary": float(dr["B0_minus_Psort"]), "metric_sens": float(dr["C_minus_Psort"]),
            "note": f"n_groups={dr['n_groups']},n_pairs={dr['n_pairs']}",
        })
    write_csv_lf(report_dir / "sensitivity_and_robustness.csv", sens_rows)

    # 12. Decision JSON
    dec = evaluate_decision(
        p_rows, t_rows, p_cov, t_cov,
        t_fold0_exact_flip=f0_exact_flip, t_fold0_exact_checked=f0_exact_checked,
    )
    write_json_lf(report_dir / "decision.json", dec)

    # 13. SVGs
    write_text_lf(report_dir / "fig1_axes_and_fusion.svg", render_fig1_axes_fusion_svg(p_rows, t_rows))
    write_text_lf(report_dir / "fig2_domain_horizon_coverage.svg", render_fig2_domain_horizon_coverage_svg(cov_blind, t_band_plot_rows, p_dom_plot_rows))

    # 14. Checks JSON
    checks = {
        "status": "PASS",
        "code_version": CODE_VERSION,
        "preflight_hashes": pre["hashes"],
        "c39_parity": pre["c39_parity"],
        "psort_w6_max_diff": pre["psort_w6_max_diff"],
        "max_t_gram_vs_direct_err": max_t_direct_err,
        "w10_mean_flip_rate_P": float(np.mean(w10["flip_rates_p"])),
        "w10_mean_flip_rate_T": float(np.mean(w10["flip_rates_t"])),
        "psort_cycperm_endpoint_changed_frac_seed0": pre["psort_cycperm_endpoint_changed_frac_seed0"],
        "t_fold0_exact_checked": f0_exact_checked,
        "t_fold0_exact_flip": f0_exact_flip,
        "pre_scoring_bugfixes": [
            {
                "id": "rest_cadence_end_ok",
                "stage": "blind_extraction_before_labels",
                "description": "Allow non-negative transition into rest/charge at discharge end when voltage already hit vmin + 0.10V (Tongji 120s rest cadence and SNL 60s rest cadence exceed 5x discharge dt=50s).",
                "affected_modules": ["scripts/phase_wave_axes/raw_axes_extract.py"],
                "regression_test": "test_raw_discharge_edge_cases",
            }
        ],
        "p_coverage": p_cov,
        "t_coverage": t_cov,
        "overall_verdict": dec["overall_verdict"],
        "val_accessed": False,
        "test_accessed": False,
    }
    write_json_lf(report_dir / "checks.json", checks)
    _generate_manifest(report_dir)
    return checks
