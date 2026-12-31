"""Statistical evaluation, paired cluster x seed bootstrap, SVG plots, decision logic, and offline verifier."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CORE_7 = ("CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Stanford_2", "Tongji")
OTHER_6 = ("CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Tongji")
PREFIXES: Tuple[int, ...] = (10, 25, 50, 100)
SEEDS: Tuple[int, ...] = (7, 42, 123, 2024, 3407)
BAND_NAMES: Tuple[str, ...] = ("1-200", "201-500", "501-1000", "1001+")
BAND_EDGES: Tuple[Tuple[int, Optional[int]], ...] = ((1, 200), (201, 500), (501, 1000), (1001, None))
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 2026

MAIN_ARMS_10: Tuple[str, ...] = ("M0", "P0", "P0-pool", "P1", "P2", "P3", "P4", "P5-noOld", "P5", "N-noOld")
PRIMARY_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("G1", "P0", "P1"),
    ("G2", "P2", "P1"),
    ("G3", "P3", "P1"),
    ("G4", "P5-noOld", "P1"),
)
EXTRA_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("P0-P0_pool", "P0", "P0-pool"),
    ("P0_pool-P1", "P0-pool", "P1"),
    ("P4-P5_noOld", "P4", "P5-noOld"),
    ("P4-P1", "P4", "P1"),
    ("N_noOld-P0", "N-noOld", "P0"),
    ("M0-P1", "M0", "P1"),
    ("P2-P0", "P2", "P0"),
    ("P3-P0", "P3", "P0"),
    ("Q0-Q1", "Q0", "Q1"),
    ("U0-U1", "U0", "U1"),
    ("U0-P0", "U0", "P0"),
    ("U1-P1", "U1", "P1"),
    ("frozen_P5noOld-P1", "frozen_head_P5noOld_on_P1", "P1"),
    ("K16_noOld-P1", "K16-noOld", "P1"),
    ("K32_noOld-P1", "K32-noOld", "P1"),
    ("R2c_P0-R2c_P1", "R2c_P0", "R2c_P1"),
    ("R2c_P5noOld-R2c_P1", "R2c_P5-noOld", "R2c_P1"),
    ("lam0001_G1", "lam0001_P0", "lam0001_P1"),
    ("lam0001_G2", "lam0001_P2", "lam0001_P1"),
    ("lam0001_G3", "lam0001_P3", "lam0001_P1"),
    ("lam0001_G4", "lam0001_P5-noOld", "lam0001_P1"),
    ("lam01_G1", "lam01_P0", "lam01_P1"),
    ("lam01_G2", "lam01_P2", "lam01_P1"),
    ("lam01_G3", "lam01_P3", "lam01_P1"),
    ("lam01_G4", "lam01_P5-noOld", "lam01_P1"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compute_traj_band_stats_np(
    y_cell: np.ndarray,      # [5000] float64
    v_cell: np.ndarray,      # [5000] bool
    stop_c: int,
    S: int,
    delta_pred: np.ndarray,  # [5000] float64 (0-based h-1)
) -> Optional[Dict[str, Any]]:
    """Compute exact Cell Change MSE x 1e6 and 4-band SSE sums & counts for one (cell, S, seed)."""
    end = min(int(stop_c), y_cell.shape[0])
    if S >= end or not bool(v_cell[S - 1]):
        return None
    idx = np.flatnonzero(v_cell[S:end])
    if idx.size == 0:
        return None
    target = y_cell[S + idx] - y_cell[S - 1]
    err_sq = (delta_pred[idx] - target) ** 2 * 1e6
    if not np.all(np.isfinite(err_sq)):
        raise ValueError("Non-finite prediction error encountered")
    h = idx + 1
    b_sq = np.zeros(4, dtype=np.float64)
    b_n = np.zeros(4, dtype=np.int32)
    for b_i, (lo, hi) in enumerate(BAND_EDGES):
        sel = h >= lo if hi is None else ((h >= lo) & (h <= hi))
        b_n[b_i] = int(sel.sum())
        if sel.any():
            b_sq[b_i] = float(err_sq[sel].sum())
    n_tot = int(idx.size)
    assert int(b_n.sum()) == n_tot
    return {
        "mse": float(b_sq.sum() / float(n_tot)),
        "n_tot": n_tot,
        "band_sq": b_sq,
        "band_n": b_n,
    }


def _reduce_cell_from_prefix(
    mse_csp: np.ndarray,     # [N, 5, 4] float64 (NaN on invalid)
    valid_cp: np.ndarray,    # [N, 4] bool
) -> np.ndarray:
    """Average equally over valid prefixes per (cell, seed) -> [N, 5]."""
    cnt = valid_cp.sum(axis=1)  # [N]
    assert np.all(cnt > 0)
    num = np.where(valid_cp[:, None, :], mse_csp, 0.0).sum(axis=2)
    assert num.shape == (mse_csp.shape[0], mse_csp.shape[1])
    return num / cnt[:, None]


def paired_cluster_seed_bootstrap(
    x: np.ndarray,             # [N, 5] float64 (per cell x seed gain or metric)
    groups: np.ndarray,        # [N] int64
    domains: np.ndarray,       # [N] str
    equal_domain: bool,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_mean, per_seed_means[5], ci95[2], ci9875[2]) matching V5b analyze_oof.py::paired."""
    assert np.all(np.isfinite(x))
    rng = np.random.default_rng(seed)
    ns = x.shape[1]
    seed_w = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=n_draws) / float(ns)  # [B, 5]
    draws = np.zeros(n_draws, dtype=np.float64)
    strata = np.unique(domains) if equal_domain else [None]
    per_seed_acc = np.zeros(ns, dtype=np.float64)

    for d in strata:
        keep = (domains == d) if equal_domain else np.ones(len(groups), dtype=bool)
        blk = x[keep]
        per_seed_acc += blk.mean(axis=0)
        _, inv, cnt = np.unique(groups[keep], return_inverse=True, return_counts=True)
        g = len(cnt)
        totals = np.zeros((g, ns), dtype=np.float64)
        np.add.at(totals, inv, blk)
        for st in range(0, n_draws, 500):
            ed = min(n_draws, st + 500)
            w = rng.multinomial(g, np.full(g, 1.0 / g), size=ed - st)  # [chunk, g]
            num = w @ totals                                            # [chunk, ns]
            den = w @ cnt                                               # [chunk]
            draws[st:ed] += np.sum(seed_w[st:ed] * num, axis=1) / den

    per_seed = per_seed_acc / float(len(strata))
    draws /= float(len(strata))
    ci95 = np.quantile(draws, [0.025, 0.975])
    ci9875 = np.quantile(draws, [0.00625, 0.99375])
    return float(per_seed.mean()), per_seed, ci95, ci9875


def loso_loco_ranges(x: np.ndarray, groups: np.ndarray) -> Tuple[float, float, float, float]:
    """Leave-one-seed-out and leave-one-cluster-out point-mean ranges on cell-equal scope."""
    ns = x.shape[1]
    loso = [float(np.delete(x, z, axis=1).mean()) for z in range(ns)]
    ug = np.unique(groups)
    if len(ug) <= 1:
        return min(loso), max(loso), float("nan"), float("nan")
    tot_all = float(x.mean(axis=1).sum())
    n_all = len(x)
    cm = x.mean(axis=1)
    loco = []
    for g in ug:
        m = groups == g
        loco.append((tot_all - float(cm[m].sum())) / float(n_all - int(m.sum())))
    return min(loso), max(loso), min(loco), max(loco)


def classify_gain(ci9875_lo: float, ci9875_hi: float, seeds_pos: int) -> str:
    if ci9875_lo > 0.0 and seeds_pos >= 4:
        return "SUPPORTED"
    if ci9875_hi < 0.0:
        return "REVERSE_EVIDENCE"
    return "INSUFFICIENT"


def compute_decision(
    paired_main: Dict[str, Dict[str, Any]],
    incomplete_reasons: List[str],
) -> Dict[str, Any]:
    if incomplete_reasons:
        return {
            "verdict": "INCOMPLETE",
            "incomplete_reasons": incomplete_reasons,
            "query_passed": False,
            "memory_passed": False,
        }
    g_cls = {
        k: classify_gain(paired_main[k]["ci9875_lo"], paired_main[k]["ci9875_hi"], paired_main[k]["seeds_positive"])
        for k in ("G1", "G2", "G3", "G4")
    }
    extra_pos = {
        k: bool(paired_main[k]["gain"] > 0.0)
        for k in ("M0-P1", "P0_pool-P1", "Q0-Q1")
    }
    query_passed = all(g_cls[k] == "SUPPORTED" for k in ("G1", "G2", "G3")) and all(extra_pos.values())
    memory_passed = g_cls["G4"] == "SUPPORTED"

    if query_passed and memory_passed:
        verdict = "GO-BOTH"
    elif query_passed:
        verdict = "GO-QUERY"
    elif memory_passed:
        verdict = "GO-MEMORY"
    else:
        m0_rev = paired_main["M0-P1"]["ci95_hi"] < 0.0
        any_rev = any(g_cls[k] == "REVERSE_EVIDENCE" for k in ("G1", "G4")) or m0_rev
        verdict = "NO-GO" if any_rev else "HOLD"

    return {
        "verdict": verdict,
        "incomplete_reasons": [],
        "primary_classifications": g_cls,
        "query_extra_positive_checks": extra_pos,
        "query_passed": query_passed,
        "memory_passed": memory_passed,
        "m0_minus_p1_ci95_hi": paired_main["M0-P1"]["ci95_hi"],
        "single_domain_or_sensitivity_note": "See sensitivity.csv and domains.csv for R2_chg, lambda, domain-drop, and LOCO checks.",
    }


def make_scope_defs(domains: np.ndarray) -> List[Tuple[str, bool, np.ndarray]]:
    all_m = np.ones(len(domains), dtype=bool)
    defs: List[Tuple[str, bool, np.ndarray]] = [
        ("Train_578", False, all_m),
        ("10_domains", True, all_m),
        ("core7_cell", False, np.isin(domains, CORE_7)),
        ("core7_domain", True, np.isin(domains, CORE_7)),
        ("other6_cell", False, np.isin(domains, OTHER_6)),
        ("other6_domain", True, np.isin(domains, OTHER_6)),
        ("no_SNL_cell", False, domains != "SNL"),
        ("no_Stanford2_cell", False, domains != "Stanford_2"),
    ]
    for d in sorted(set(domains.tolist())):
        defs.append((str(d), False, domains == d))
    return defs


def compute_all_tables(
    arms_mse: Dict[str, np.ndarray],          # arm -> [578, 5, 4]
    arms_band_sq: Dict[str, np.ndarray],      # arm -> [578, 5, 4, 4]
    arms_band_n: np.ndarray,                  # [578, 4, 4]
    row_valid: np.ndarray,                    # [578, 4] bool
    domains: np.ndarray,                      # [578] str
    groups: np.ndarray,                       # [578] int64
    *,
    extra_arm_names: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compute overall, paired, seeds, domains, bands, per_prefix, and fixed-cohort tables."""
    all_arms = list(arms_mse.keys())
    cell_mse = {a: _reduce_cell_from_prefix(arms_mse[a], row_valid) for a in all_arms}
    # Precompute valid-prefix-averaged per-(cell, seed, band) contributions: b_sq / n_tot
    n_tot_cp = np.maximum(arms_band_n.sum(axis=-1), 1)  # [578, 4]
    cell_contrib = {}
    for a in all_arms:
        c_raw = np.where(
            row_valid[:, None, :, None],
            arms_band_sq[a] / n_tot_cp[:, None, :, None],
            0.0,
        )
        # Verify sum of 4 bands equals mse on every valid row
        np.testing.assert_allclose(
            c_raw.sum(axis=-1)[row_valid[:, None, :].repeat(5, axis=1)],
            arms_mse[a][row_valid[:, None, :].repeat(5, axis=1)],
            atol=1e-6, rtol=1e-9,
        )
        cnt_p = row_valid.sum(axis=1)
        cell_contrib[a] = c_raw.sum(axis=2) / cnt_p[:, None, None]  # [578, 5, 4]

    # Precompute per-(cell, seed, band) conditional MSE (NaN where cell has zero coverage in that band)
    cell_band_cond = {}
    band_cov_cp = arms_band_n > 0  # [578, 4, 4]
    for a in all_arms:
        cond_cp = np.where(
            band_cov_cp[:, None, :, :],
            arms_band_sq[a] / np.maximum(arms_band_n[:, None, :, :], 1),
            np.nan,
        )
        num_c = np.where(np.isfinite(cond_cp), cond_cp, 0.0).sum(axis=2)
        den_c = band_cov_cp.sum(axis=1)  # [578, 4]
        cell_band_cond[a] = np.where(den_c[:, None, :] > 0, num_c / np.maximum(den_c[:, None, :], 1), np.nan)

    overall_rows: List[Dict[str, Any]] = []
    domain_rows: List[Dict[str, Any]] = []
    seed_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    band_rows: List[Dict[str, Any]] = []
    scope_defs = make_scope_defs(domains)

    # All pairs whose arms exist
    cand_pairs = list(PRIMARY_PAIRS) + list(EXTRA_PAIRS)
    active_pairs = [(nm, ctrl, cand) for nm, ctrl, cand in cand_pairs if ctrl in cell_mse and cand in cell_mse]
    # Add G4 - (N_noOld - P0) difference-in-differences if present
    did_ok = all(a in cell_mse for a in ("P5-noOld", "P1", "N-noOld", "P0"))

    paired_main_t578: Dict[str, Dict[str, Any]] = {}

    for sc_name, eq_dom, mask in scope_defs:
        ds_s, g_s = domains[mask], groups[mask]
        n_cells = int(mask.sum())
        n_groups = int(len(np.unique(g_s)))
        n_doms = int(len(np.unique(ds_s)))

        def _agg_cs(arr_cs: np.ndarray) -> np.ndarray:
            sub = arr_cs[mask]
            if eq_dom:
                return np.mean([sub[ds_s == d].mean(axis=0) for d in np.unique(ds_s)], axis=0)
            return sub.mean(axis=0)

        # Overall / domain arm table
        for a in MAIN_ARMS_10 + tuple(extra_arm_names):
            if a not in cell_mse:
                continue
            ps = _agg_cs(cell_mse[a])
            rec = {
                "scope": sc_name,
                "weighting": "domain" if eq_dom else "cell",
                "arm": a,
                "cells": n_cells,
                "groups": n_groups,
                "domains": n_doms,
                "mse_x1e6": float(ps.mean()),
                "sd_across_seeds": float(ps.std(ddof=1)),
                "is_identity_copy": (a == "P5"),
            }
            if sc_name in set(domains.tolist()):
                domain_rows.append(rec)
            else:
                overall_rows.append(rec)
            if sc_name in ("Train_578", "10_domains", "core7_cell", "other6_cell", "SNL", "MATR", "Stanford_2", "RWTH"):
                for zi, sd in enumerate(SEEDS):
                    seed_rows.append({"scope": sc_name, "arm": a, "seed": sd, "mse_x1e6": float(ps[zi])})

        # Paired gains (only full bootstrap on main scopes & primary pairs; fast bootstrap across all 10 domains for G1..G4)
        pairs_here = active_pairs if sc_name == "Train_578" else (
            [p for p in active_pairs if p[0] in ("G1", "G2", "G3", "G4", "M0-P1", "P0-P0_pool", "P0_pool-P1", "Q0-Q1", "U0-U1", "N_noOld-P0", "P4-P5_noOld", "P4-P1", "R2c_P0-R2c_P1", "R2c_P5noOld-R2c_P1", "lam0001_G1", "lam0001_G4", "lam01_G1", "lam01_G4")]
            if sc_name in ("10_domains", "core7_cell", "core7_domain", "other6_cell", "other6_domain", "no_SNL_cell", "no_Stanford2_cell")
            else [p for p in active_pairs if p[0] in ("G1", "G2", "G3", "G4", "M0-P1", "P0_pool-P1", "Q0-Q1")]
        )
        for pnm, ctrl, cand in pairs_here:
            gain_cs = (cell_mse[ctrl] - cell_mse[cand])[mask]
            pt, ps, ci95, ci9875 = paired_cluster_seed_bootstrap(gain_cs, g_s, ds_s, eq_dom)
            ctrl_m = float(_agg_cs(cell_mse[ctrl]).mean())
            lo_s, hi_s, lo_g, hi_g = loso_loco_ranges(gain_cs, g_s) if not eq_dom else (float("nan"), float("nan"), float("nan"), float("nan"))
            row = {
                "scope": sc_name,
                "weighting": "domain" if eq_dom else "cell",
                "comparison": pnm,
                "control": ctrl,
                "candidate": cand,
                "cells": n_cells,
                "groups": n_groups,
                "gain": pt,
                "rel_drop_pct": 100.0 * pt / ctrl_m if abs(ctrl_m) > 1e-12 else float("nan"),
                "ci95_lo": float(ci95[0]),
                "ci95_hi": float(ci95[1]),
                "ci9875_lo": float(ci9875[0]),
                "ci9875_hi": float(ci9875[1]),
                "seeds_positive": int((ps > 0.0).sum()),
                "s7": float(ps[0]), "s42": float(ps[1]), "s123": float(ps[2]), "s2024": float(ps[3]), "s3407": float(ps[4]),
                "loso_min": lo_s, "loso_max": hi_s,
                "loco_min": lo_g, "loco_max": hi_g,
                "classification": classify_gain(float(ci9875[0]), float(ci9875[1]), int((ps > 0.0).sum())) if pnm in ("G1", "G2", "G3", "G4") else "",
            }
            paired_rows.append(row)
            if sc_name == "Train_578":
                paired_main_t578[pnm] = row

        # DiD: G4 - (N_noOld - P0)
        if did_ok and sc_name in ("Train_578", "10_domains", "core7_cell", "other6_cell", "SNL", "Stanford_2", "RWTH"):
            g4_cs = (cell_mse["P5-noOld"] - cell_mse["P1"])[mask]
            dn_cs = (cell_mse["N-noOld"] - cell_mse["P0"])[mask]
            did_cs = g4_cs - dn_cs
            pt, ps, ci95, ci9875 = paired_cluster_seed_bootstrap(did_cs, g_s, ds_s, eq_dom)
            lo_s, hi_s, lo_g, hi_g = loso_loco_ranges(did_cs, g_s) if not eq_dom else (float("nan"), float("nan"), float("nan"), float("nan"))
            paired_rows.append({
                "scope": sc_name, "weighting": "domain" if eq_dom else "cell",
                "comparison": "G4_minus_N_diff", "control": "N_noOld-P0", "candidate": "G4(P5-noOld-P1)",
                "cells": n_cells, "groups": n_groups,
                "gain": pt, "rel_drop_pct": float("nan"),
                "ci95_lo": float(ci95[0]), "ci95_hi": float(ci95[1]),
                "ci9875_lo": float(ci9875[0]), "ci9875_hi": float(ci9875[1]),
                "seeds_positive": int((ps > 0.0).sum()),
                "s7": float(ps[0]), "s42": float(ps[1]), "s123": float(ps[2]), "s2024": float(ps[3]), "s3407": float(ps[4]),
                "loso_min": lo_s, "loso_max": hi_s, "loco_min": lo_g, "loco_max": hi_g,
                "classification": "",
            })

        # 4-band attribution for primary gains on key scopes
        if sc_name in ("Train_578", "10_domains", "core7_cell", "other6_cell", "no_SNL_cell", "no_Stanford2_cell", "SNL", "MATR", "Stanford_2", "HUST", "ISU_ILCC", "RWTH"):
            for pnm, ctrl, cand in PRIMARY_PAIRS:
                if ctrl not in cell_contrib or cand not in cell_contrib:
                    continue
                for bi, bname in enumerate(BAND_NAMES):
                    c_cs = (cell_contrib[ctrl][:, :, bi] - cell_contrib[cand][:, :, bi])[mask]
                    pt, ps, ci95, _ = paired_cluster_seed_bootstrap(c_cs, g_s, ds_s, eq_dom)
                    cov_m = mask & (arms_band_n[:, :, bi].sum(axis=1) > 0)
                    if cov_m.any():
                        ctrl_cond = float(cell_band_cond[ctrl][cov_m, :, bi].mean())
                        cand_cond = float(cell_band_cond[cand][cov_m, :, bi].mean())
                        cond_gap = ctrl_cond - cand_cond
                    else:
                        ctrl_cond = cand_cond = cond_gap = float("nan")
                    band_rows.append({
                        "scope": sc_name,
                        "weighting": "domain" if eq_dom else "cell",
                        "comparison": pnm,
                        "band": bname,
                        "cells_covered": int(cov_m.sum()),
                        "groups_covered": int(len(np.unique(groups[cov_m]))) if cov_m.any() else 0,
                        "domains_covered": int(len(np.unique(domains[cov_m]))) if cov_m.any() else 0,
                        "contribution": pt,
                        "ci95_lo": float(ci95[0]),
                        "ci95_hi": float(ci95[1]),
                        "ctrl_cond_mse": ctrl_cond,
                        "cand_cond_mse": cand_cond,
                        "cond_gap": cond_gap,
                    })

    # Per-prefix S breakdown on Train_578
    prefix_rows: List[Dict[str, Any]] = []
    for si, S in enumerate(PREFIXES):
        vm = row_valid[:, si]
        for pnm, ctrl, cand in PRIMARY_PAIRS:
            if ctrl not in arms_mse or cand not in arms_mse:
                continue
            gcs = (arms_mse[ctrl][vm, :, si] - arms_mse[cand][vm, :, si])
            pt, ps, ci95, _ = paired_cluster_seed_bootstrap(gcs, groups[vm], domains[vm], False)
            prefix_rows.append({
                "S": S,
                "comparison": pnm,
                "cells": int(vm.sum()),
                "groups": int(len(np.unique(groups[vm]))),
                "ctrl_mse": float(arms_mse[ctrl][vm, :, si].mean()),
                "cand_mse": float(arms_mse[cand][vm, :, si].mean()),
                "gain": pt,
                "ci95_lo": float(ci95[0]),
                "ci95_hi": float(ci95[1]),
                "seeds_positive": int((ps > 0.0).sum()),
            })

    # Fixed-cohort comparison (1-500 vs 1001+ on SAME (cell, S) pairs having all 4 bands valid)
    fc_mask = row_valid & np.all(arms_band_n > 0, axis=2)  # [578, 4]
    fc_cells = np.any(fc_mask, axis=1)
    fc_info = {
        "cells": int(fc_cells.sum()),
        "groups": int(len(np.unique(groups[fc_cells]))) if fc_cells.any() else 0,
        "domains": int(len(np.unique(domains[fc_cells]))) if fc_cells.any() else 0,
        "prefix_pairs": int(fc_mask.sum()),
    }
    fc_rows: List[Dict[str, Any]] = []
    if fc_cells.any():
        fc_idx = np.flatnonzero(fc_cells)
        for pnm, ctrl, cand in PRIMARY_PAIRS:
            if ctrl not in arms_band_sq or cand not in arms_band_sq:
                continue
            def _fc_band_cs(a_nm: str, b_slice: slice) -> np.ndarray:
                sq = arms_band_sq[a_nm][:, :, :, b_slice].sum(axis=3)  # [578, 5, 4]
                nn = np.maximum(arms_band_n[:, :, b_slice].sum(axis=2), 1)  # [578, 4]
                vals = np.where(fc_mask[:, None, :], sq / nn[:, None, :], 0.0)
                cnt_c = np.maximum(fc_mask.sum(axis=1), 1)
                return vals[fc_idx].sum(axis=2) / cnt_c[fc_idx, None]  # [n_fc, 5]

            g_near = _fc_band_cs(ctrl, slice(0, 2)) - _fc_band_cs(cand, slice(0, 2))
            g_far = _fc_band_cs(ctrl, slice(3, 4)) - _fc_band_cs(cand, slice(3, 4))
            g_shift = g_far - g_near
            for tag, mat in (("1-500", g_near), ("1001+", g_far), ("1001+_minus_1-500", g_shift)):
                pt, ps, ci95, _ = paired_cluster_seed_bootstrap(mat, groups[fc_idx], domains[fc_idx], False)
                fc_rows.append({
                    "comparison": pnm,
                    "band": tag,
                    **fc_info,
                    "gain": pt,
                    "ci95_lo": float(ci95[0]),
                    "ci95_hi": float(ci95[1]),
                    "seeds_positive": int((ps > 0.0).sum()),
                })

    return {
        "overall": overall_rows,
        "domains": domain_rows,
        "seeds": seed_rows,
        "paired": paired_rows,
        "bands": band_rows,
        "prefix": prefix_rows,
        "fixed_cohort_info": fc_info,
        "fixed_cohort_rows": fc_rows,
        "paired_main_t578": paired_main_t578,
    }


def render_svgs(report_dir: Path, paired_rows: List[Dict[str, Any]], band_rows: List[Dict[str, Any]]) -> None:
    """Render two crisp, dependency-free SVG figures: primary gains & 4-band contributions."""
    # Fig 1: Four primary gains G1..G4 with 95% and 98.75% CIs + per-seed markers
    prim = {r["comparison"]: r for r in paired_rows if r["scope"] == "Train_578" and r["comparison"] in ("G1", "G2", "G3", "G4")}
    labels = [
        ("G1", "G1: P0 − P1 (本电池 vs 原生)"),
        ("G2", "G2: P2 − P1 (本电池 vs 全局)"),
        ("G3", "G3: P3 − P1 (本电池 vs 供体)"),
        ("G4", "G4: P5-noOld − P1 (滞后≥7增量)"),
    ]
    vals_all = [0.0]
    for k, _ in labels:
        r = prim[k]
        vals_all.extend([r["ci9875_lo"], r["ci9875_hi"], r["s7"], r["s42"], r["s123"], r["s2024"], r["s3407"]])
    lo_x = min(vals_all)
    hi_x = max(vals_all)
    pad = max((hi_x - lo_x) * 0.12, 1.0)
    x_min, x_max = lo_x - pad, hi_x + pad

    def sx(v: float) -> float:
        return 300.0 + (v - x_min) / max(x_max - x_min, 1e-9) * 560.0

    svg1 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="310" viewBox="0 0 960 310">',
        '<rect width="960" height="310" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">ElectroSSM-CR 第一阶段：四个主差值与配对区间 (Train_578, ×10⁶)</text>',
        '<text x="24" y="52" font-size="12" fill="#475569">正值表示候选更好；细线=98.75% Bonferroni 区间，粗线=95% 区间，圆点=5 个单种子</text>',
        f'<line x1="{sx(0):.1f}" y1="74" x2="{sx(0):.1f}" y2="255" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.5"/>',
        f'<text x="{sx(0):.1f}" y="272" font-size="11" text-anchor="middle" fill="#475569">0</text>',
    ]
    for idx, (k, lbl) in enumerate(labels):
        r = prim[k]
        y = 104 + idx * 42
        col = "#0f766e" if r["ci9875_lo"] > 0 else ("#b91c1c" if r["ci9875_hi"] < 0 else "#475569")
        svg1.append(f'<text x="24" y="{y+5}" font-size="13">{lbl}</text>')
        svg1.append(f'<line x1="{sx(r["ci9875_lo"]):.1f}" y1="{y}" x2="{sx(r["ci9875_hi"]):.1f}" y2="{y}" stroke="{col}" stroke-width="2"/>')
        svg1.append(f'<line x1="{sx(r["ci95_lo"]):.1f}" y1="{y}" x2="{sx(r["ci95_hi"]):.1f}" y2="{y}" stroke="{col}" stroke-width="6" opacity="0.65"/>')
        for sk in ("s7", "s42", "s123", "s2024", "s3407"):
            svg1.append(f'<circle cx="{sx(r[sk]):.1f}" cy="{y}" r="3.2" fill="#1e293b" opacity="0.65"/>')
        svg1.append(f'<circle cx="{sx(r["gain"]):.1f}" cy="{y}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        svg1.append(f'<text x="872" y="{y+5}" font-size="12" fill="{col}">{r["gain"]:+.2f}</text>')
    svg1.append(f'<text x="300" y="294" font-size="11" fill="#64748b">{x_min:.1f}</text>')
    svg1.append(f'<text x="860" y="294" font-size="11" text-anchor="end" fill="#64748b">{x_max:.1f}</text>')
    svg1.append('</g></svg>')
    (report_dir / "fig_primary_gains.svg").write_text("\n".join(svg1) + "\n", encoding="utf-8")

    # Fig 2: 4-band contributions for G1..G4 on Train_578
    bmap = {(r["comparison"], r["band"]): r["contribution"] for r in band_rows if r["scope"] == "Train_578"}
    bvals = [0.0] + [bmap[(k, b)] for k in ("G1", "G2", "G3", "G4") for b in BAND_NAMES if (k, b) in bmap]
    by_min = min(bvals)
    by_max = max(bvals)
    bpad = max((by_max - by_min) * 0.15, 0.5)
    y0, y1 = by_min - bpad, by_max + bpad

    def sy(v: float) -> float:
        return 250.0 - (v - y0) / max(y1 - y0, 1e-9) * 170.0

    bcols = ("#0284c7", "#0f766e", "#d97706", "#b91c1c")
    svg2 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="320" viewBox="0 0 960 320">',
        '<rect width="960" height="320" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">ElectroSSM-CR 第一阶段：四个预测跨度对主差值的贡献 (Train_578, ×10⁶)</text>',
        '<text x="24" y="52" font-size="12" fill="#475569">正值表示候选在该跨度降低全轨迹 MSE；每组 4 柱之和等于对应主差值</text>',
        f'<line x1="70" y1="{sy(0):.1f}" x2="910" y2="{sy(0):.1f}" stroke="#64748b" stroke-width="1.5"/>',
        f'<text x="62" y="{sy(0)+4:.1f}" font-size="11" text-anchor="end" fill="#475569">0</text>',
    ]
    for gi, (gk, _) in enumerate(labels):
        cx = 175 + gi * 205
        svg2.append(f'<text x="{cx}" y="274" font-size="13" font-weight="bold" text-anchor="middle">{gk}</text>')
        for bi, bname in enumerate(BAND_NAMES):
            val = bmap.get((gk, bname), 0.0)
            bx = cx - 64 + bi * 32
            yt, yb = min(sy(val), sy(0)), max(sy(val), sy(0))
            bh = max(yb - yt, 1.0)
            svg2.append(f'<rect x="{bx}" y="{yt:.1f}" width="26" height="{bh:.1f}" fill="{bcols[bi]}" opacity="0.88"/>')
    for bi, bname in enumerate(BAND_NAMES):
        lx = 220 + bi * 145
        svg2.append(f'<rect x="{lx}" y="294" width="14" height="10" fill="{bcols[bi]}"/>')
        svg2.append(f'<text x="{lx+20}" y="303" font-size="12">{bname} 圈</text>')
    svg2.append('</g></svg>')
    (report_dir / "fig_horizon_bands.svg").write_text("\n".join(svg2) + "\n", encoding="utf-8")


def verify_from_anonymous_csv(report_dir: Path, assignment_csv: Path) -> Dict[str, Any]:
    """Offline independent verifier using ONLY anon_cell_prefix_metrics.csv.gz + assignment.csv (ZERO GPU/raw data)."""
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = {int(r["index"]): (r["domain"], int(r["group"]), int(r["fold"])) for r in csv.DictReader(f)}
    assert len(assign) == 578

    # Check manifest hashes if present
    man_p = report_dir / "manifest.json"
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for fn, expected in man.get("files", {}).items():
            fp = report_dir / fn
            assert fp.is_file(), f"Missing manifest file: {fn}"
            got = sha256_file(fp)
            assert got == expected, f"Manifest SHA256 mismatch for {fn}: {got} != {expected}"

    # Read anonymous per-(cell, seed, S) table
    anon_p = report_dir / "anon_cell_prefix_metrics.csv.gz"
    arms_mse: Dict[str, np.ndarray] = {}
    arms_bsq: Dict[str, np.ndarray] = {}
    arms_bn = np.zeros((578, 4, 4), dtype=np.int32)
    row_valid = np.zeros((578, 4), dtype=bool)
    seed_to_i = {s: i for i, s in enumerate(SEEDS)}
    pref_to_i = {p: i for i, p in enumerate(PREFIXES)}

    seen_rows = 0
    with gzip.open(anon_p, "rt", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            ci = int(r["anon_cell"])
            zi = seed_to_i[int(r["seed"])]
            si = pref_to_i[int(r["S"])]
            arm = r["arm"]
            if arm not in arms_mse:
                arms_mse[arm] = np.full((578, 5, 4), np.nan, dtype=np.float64)
                arms_bsq[arm] = np.zeros((578, 5, 4, 4), dtype=np.float64)
            arms_mse[arm][ci, zi, si] = float(r["mse_x1e6"])
            b_sq_sum = 0.0
            b_n_sum = 0
            for bi in range(4):
                bs_v = float(r[f"b{bi}_sq"])
                bn_v = int(r[f"b{bi}_n"])
                arms_bsq[arm][ci, zi, si, bi] = bs_v
                b_sq_sum += bs_v
                b_n_sum += bn_v
                if arm == "P1" and zi == 0:
                    arms_bn[ci, si, bi] = bn_v
            assert b_n_sum > 0
            np.testing.assert_allclose(b_sq_sum / float(b_n_sum), float(r["mse_x1e6"]), atol=1e-5, rtol=1e-9)
            if arm == "P1" and zi == 0:
                row_valid[ci, si] = True
            seen_rows += 1

    assert int(row_valid.sum()) == 2309, f"Expected 2309 valid (cell,S) pairs, got {int(row_valid.sum())}"
    assert [int(row_valid[:, i].sum()) for i in range(4)] == [578, 578, 575, 578]
    domains = np.array([assign[i][0] for i in range(578)])
    groups = np.array([assign[i][1] for i in range(578)], dtype=np.int64)
    assert len(np.unique(groups)) == 271

    # Recompute overall means, seeds, paired primary gains & decision independently
    with (report_dir / "overall.csv").open(encoding="utf-8", newline="") as f:
        ov_pub = {(r["scope"], r["arm"]): float(r["mse_x1e6"]) for r in csv.DictReader(f)}
    with (report_dir / "seeds.csv").open(encoding="utf-8", newline="") as f:
        sd_pub = [r for r in csv.DictReader(f) if r["scope"] == "Train_578"]
    with (report_dir / "paired.csv").open(encoding="utf-8", newline="") as f:
        pr_pub = {(r["scope"], r["comparison"]): r for r in csv.DictReader(f)}
    dec_pub = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))

    re_cell = {a: _reduce_cell_from_prefix(arms_mse[a], row_valid) for a in arms_mse}
    for (sc, a), val in ov_pub.items():
        if sc == "Train_578":
            got = float(re_cell[a].mean())
            np.testing.assert_allclose(got, val, atol=1e-6, rtol=1e-9)
        elif sc == "10_domains":
            got = float(np.mean([re_cell[a][domains == d].mean() for d in np.unique(domains)]))
            np.testing.assert_allclose(got, val, atol=1e-6, rtol=1e-9)

    for r in sd_pub:
        a = r["arm"]
        zi = seed_to_i[int(r["seed"])]
        got = float(re_cell[a][:, zi].mean())
        np.testing.assert_allclose(got, float(r["mse_x1e6"]), atol=1e-6, rtol=1e-9)

    re_main: Dict[str, Dict[str, Any]] = {}
    for pnm, ctrl, cand in list(PRIMARY_PAIRS) + [("M0-P1", "M0", "P1"), ("P0_pool-P1", "P0-pool", "P1"), ("Q0-Q1", "Q0", "Q1")]:
        gcs = re_cell[ctrl] - re_cell[cand]
        pt, ps, ci95, ci9875 = paired_cluster_seed_bootstrap(gcs, groups, domains, False)
        pub = pr_pub[("Train_578", pnm)]
        np.testing.assert_allclose(pt, float(pub["gain"]), atol=1e-6, rtol=1e-9)
        np.testing.assert_allclose(ci95[0], float(pub["ci95_lo"]), atol=1e-6, rtol=1e-9)
        np.testing.assert_allclose(ci95[1], float(pub["ci95_hi"]), atol=1e-6, rtol=1e-9)
        np.testing.assert_allclose(ci9875[0], float(pub["ci9875_lo"]), atol=1e-6, rtol=1e-9)
        np.testing.assert_allclose(ci9875[1], float(pub["ci9875_hi"]), atol=1e-6, rtol=1e-9)
        re_main[pnm] = {
            "gain": pt,
            "ci95_lo": float(ci95[0]), "ci95_hi": float(ci95[1]),
            "ci9875_lo": float(ci9875[0]), "ci9875_hi": float(ci9875[1]),
            "seeds_positive": int((ps > 0.0).sum()),
        }

    # Check 4-band contribution sums equal primary gains on Train_578
    with (report_dir / "bands.csv").open(encoding="utf-8", newline="") as f:
        bd_pub = [r for r in csv.DictReader(f) if r["scope"] == "Train_578"]
    for pnm, _, _ in PRIMARY_PAIRS:
        parts = [float(r["contribution"]) for r in bd_pub if r["comparison"] == pnm]
        assert len(parts) == 4
        np.testing.assert_allclose(sum(parts), re_main[pnm]["gain"], atol=1e-6, rtol=1e-9)

    re_dec = compute_decision(re_main, dec_pub.get("incomplete_reasons", []))
    assert re_dec["verdict"] == dec_pub["verdict"], f"Decision mismatch: {re_dec['verdict']} != {dec_pub['verdict']}"
    return {"status": "PASS", "seen_rows": seen_rows, "verdict": re_dec["verdict"], "primary_verified": True}
