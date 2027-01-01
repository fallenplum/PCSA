"""W4 exploratory rescore & exact All = Near + Other contribution decomposition.

Zero fitting. Operates strictly on Train_578 OOF predictions sorted by randomized anon_group.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from scripts.phase_wave_increment.eval_pipeline import _verify_pair_metrics_with_core
from scripts.phase_wave_info.wave_controls import decompose_all_pairs

ANON_SEED = 20261231


def make_anon_group_map(groups: np.ndarray, seed: int = ANON_SEED) -> Dict[int, str]:
    """Deterministic anonymized group keys G000..G270 shared identically across all scenarios."""
    uniq = np.unique(np.asarray(groups, dtype=np.int64))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return {int(uniq[old]): f"G{new:03d}" for new, old in enumerate(perm)}


def cut_five_subsets(
    groups: np.ndarray,
    st: Dict[str, Any],
    *,
    expect_train578: bool = True,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Split All pairs into Near, Other, SameGroups_Near, SameGroups_Other."""
    i, j = st["ij_uncal"]
    n = len(groups)
    assert np.all(groups[i] == groups[j])
    keys = i * n + j
    a, b = st["ij_cal"]
    close = np.isin(keys, a * n + b)
    assert int(close.sum()) == len(a)
    same = np.intersect1d(groups[i[close]], groups[i[~close]])
    both = np.isin(groups[i], same)
    cases = {
        "All": (i, j),
        "Near": (i[close], j[close]),
        "Other": (i[~close], j[~close]),
        "SameGroups_Near": (i[both & close], j[both & close]),
        "SameGroups_Other": (i[both & ~close], j[both & ~close]),
    }
    if expect_train578:
        assert len(groups) == 578 and len(np.unique(groups)) == 271
        assert [len(cases[k][0]) for k in ("All", "Near", "Other")] == [2038, 951, 1087]
    return cases


def _score_arm_on_subset(
    y: np.ndarray,
    pred_arr: np.ndarray,
    groups: np.ndarray,
    ij: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    """Score [R, N] or [N] prediction individually per replicate, then average per-group losses."""
    arr = np.asarray(pred_arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    assert arr.ndim == 2 and arr.shape[1] == len(groups)
    reps = [_verify_pair_metrics_with_core(y, p, groups, ij) for p in arr]
    gids = reps[0]["group_ids"]
    assert all(np.array_equal(gids, r["group_ids"]) for r in reps)
    mse = np.mean([r["mse"] for r in reps], axis=0)
    mae = np.mean([r["mae"] for r in reps], axis=0)
    with np.errstate(invalid="ignore"):
        dir_all = np.nanmean([r["dir_all"] for r in reps], axis=0)
        dir_ge1 = np.nanmean([r["dir_ge1pp"] for r in reps], axis=0)
    return {
        "group_ids": gids,
        "n_pairs": reps[0]["n_pairs"],
        "mse": mse,
        "mae": mae,
        "dir_all": dir_all,
        "n_dir_all": reps[0]["n_dir_all"],
        "dir_ge1pp": dir_ge1,
        "n_dir_ge1pp": reps[0]["n_dir_ge1pp"],
    }


def _summarize_pm(pm: Dict[str, np.ndarray], groups: np.ndarray, domains: np.ndarray) -> Dict[str, Any]:
    gids = pm["group_ids"]
    g_dom = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in gids])
    n_p = pm["n_pairs"]
    da = pm["dir_all"]
    dg1 = pm["dir_ge1pp"]
    da_ok = np.isfinite(da)
    dg1_ok = np.isfinite(dg1)
    return {
        "groups": int(len(gids)),
        "pairs": int(n_p.sum()),
        "mse_group_eq": float(pm["mse"].mean()),
        "mse_domain_eq": float(np.mean([pm["mse"][g_dom == d].mean() for d in sorted(set(g_dom.tolist()))])),
        "mse_pair_eq": float(np.sum(pm["mse"] * n_p) / max(int(n_p.sum()), 1)),
        "mae_pp_group_eq": float(pm["mae"].mean()),
        "dir_all_group_eq": float(da[da_ok].mean()) if da_ok.any() else float("nan"),
        "dir_all_n_groups": int(da_ok.sum()),
        "dir_ge1pp_group_eq": float(dg1[dg1_ok].mean()) if dg1_ok.any() else float("nan"),
        "dir_ge1pp_n_groups": int(dg1_ok.sum()),
        "dir_ge1pp_n_pairs": int(pm["n_dir_ge1pp"].sum()),
    }


def rescore_oof_version(
    lbl: Dict[str, np.ndarray],
    st: Dict[str, Any],
    preds: Mapping[str, np.ndarray],
    arms: Sequence[str],
    *,
    version: str,
    target: str,
    anon_map: Mapping[int, str],
    verify_legacy_targets: bool = False,
    expect_train578: bool = True,
) -> Dict[str, Any]:
    """Score all specified arms over all 5 subsets, returning model rows and per-group anon records."""
    groups, domains, folds = lbl["groups"], lbl["domains"], lbl["fold"]
    y = st["F"] if target.upper().startswith("F") else st["d"]
    cases = cut_five_subsets(groups, st, expect_train578=expect_train578)

    model_rows: List[Dict[str, Any]] = []
    anon_rows: List[Dict[str, Any]] = []
    by_case_arm: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for case_nm, ij in cases.items():
        if len(ij[0]) == 0:
            continue
        by_case_arm[case_nm] = {}
        n_cells = int(len(np.unique(np.r_[ij[0], ij[1]])))
        for arm in arms:
            pm = _score_arm_on_subset(y, preds[arm], groups, ij)
            by_case_arm[case_nm][arm] = pm
            summ = _summarize_pm(pm, groups, domains)
            model_rows.append({"version": version, "target": target, "case": case_nm, "cells": n_cells, "arm": arm, **summ})
            # Sort anon records deterministically by anon_group
            order = np.argsort([anon_map[int(g)] for g in pm["group_ids"]])
            for oi in order.tolist():
                raw_g = int(pm["group_ids"][oi])
                row0 = int(np.flatnonzero(groups == raw_g)[0])
                anon_rows.append({
                    "version": version,
                    "scenario": case_nm,
                    "target": target,
                    "anon_group": anon_map[raw_g],
                    "domain": str(domains[row0]),
                    "fold": int(folds[row0]),
                    "arm": arm,
                    "n_pairs": int(pm["n_pairs"][oi]),
                    "n_dir_all": int(pm["n_dir_all"][oi]),
                    "group_mse_x1e6": f"{float(pm['mse'][oi]):.8f}",
                    "group_mae_pp": f"{float(pm['mae'][oi]):.8f}",
                    "group_dir_all": "" if not math.isfinite(float(pm["dir_all"][oi])) else f"{float(pm['dir_all'][oi]):.8f}",
                    "n_dir_ge1pp": int(pm["n_dir_ge1pp"][oi]),
                    "group_dir_ge1pp": "" if not math.isfinite(float(pm["dir_ge1pp"][oi])) else f"{float(pm['dir_ge1pp'][oi]):.8f}",
                })

    if verify_legacy_targets:
        checks = [
            ("Near", "C", "mse_group_eq", 31.2958),
            ("Near", "B0", "mse_group_eq", 28.8840),
            ("Near", "Bsort", "mse_group_eq", 27.4063),
            ("Near", "W", "mse_group_eq", 28.3879),
            ("Near", "Wpi", "mse_group_eq", 28.2559),
            ("All", "C", "mse_group_eq", 162.2048),
            ("All", "B0", "mse_group_eq", 153.2777),
            ("All", "W", "mse_group_eq", 115.0626),
            ("All", "C", "mse_pair_eq", 78.4884),
            ("All", "B0", "mse_pair_eq", 78.2858),
            ("All", "W", "mse_pair_eq", 77.5453),
        ]
        for cs, arm, col, exp in checks:
            got = next(r[col] for r in model_rows if r["case"] == cs and r["arm"] == arm)
            assert abs(got - exp) <= 0.01, f"Legacy parity FAIL ({cs}, {arm}, {col}): got={got:.6f}, exp={exp}"

    return {"model_rows": model_rows, "anon_rows": anon_rows, "by_case_arm": by_case_arm, "cases": cases}


def compute_full_decomposition(
    by_case_arm: Dict[str, Dict[str, Dict[str, Any]]],
    groups: np.ndarray,
    domains: np.ndarray,
    anon_map: Mapping[int, str],
    contrasts: Sequence[Tuple[str, str, str]],
    *,
    version: str,
    target: str = "d200",
    n_boot: int = 10000,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Exact All = Near + Other decomposition, 3 strata, Both paired CI, domain & pair-count strata, top/worst anon groups."""
    rows: List[Dict[str, Any]] = []
    all_case = by_case_arm["All"]
    near_case = by_case_arm["Near"]
    other_case = by_case_arm["Other"]

    for cname, ctrl, cand in contrasts:
        if ctrl not in all_case or cand not in all_case:
            continue
        # Align strictly on anon_group order
        g_all = all_case[ctrl]["group_ids"]
        order = np.argsort([anon_map[int(g)] for g in g_all])
        g_all = g_all[order]
        n_g = len(g_all)

        def _map_pm(pm: Dict[str, np.ndarray]) -> Dict[int, Tuple[int, float]]:
            return {int(g): (int(n), float(m)) for g, n, m in zip(pm["group_ids"], pm["n_pairs"], pm["mse"])}

        mc_n, mx_n = _map_pm(near_case[ctrl]), _map_pm(near_case[cand])
        mc_o, mx_o = _map_pm(other_case[ctrl]), _map_pm(other_case[cand])
        mc_a, mx_a = _map_pm(all_case[ctrl]), _map_pm(all_case[cand])

        n_near = np.array([mc_n[int(g)][0] if int(g) in mc_n else 0 for g in g_all], dtype=np.int64)
        n_other = np.array([mc_o[int(g)][0] if int(g) in mc_o else 0 for g in g_all], dtype=np.int64)
        n_all = np.array([mc_a[int(g)][0] for g in g_all], dtype=np.int64)
        assert np.array_equal(n_near + n_other, n_all)

        d_near = np.array([mc_n[int(g)][1] - mx_n[int(g)][1] if int(g) in mc_n else np.nan for g in g_all], dtype=np.float64)
        d_other = np.array([mc_o[int(g)][1] - mx_o[int(g)][1] if int(g) in mc_o else np.nan for g in g_all], dtype=np.float64)
        d_all_direct = np.array([mc_a[int(g)][1] - mx_a[int(g)][1] for g in g_all], dtype=np.float64)

        dec = decompose_all_pairs(g_all, n_near, n_other, d_near, d_other)
        assert abs(dec["all_gain"] - float(d_all_direct.mean())) < 1e-6
        assert abs(float(np.max(np.abs(dec["per_group"] - d_all_direct)))) < 1e-6

        g_dom = np.array([str(domains[np.flatnonzero(groups == int(g))[0]]) for g in g_all])
        g_anon = np.array([anon_map[int(g)] for g in g_all])

        c_all_mean = float(np.mean([mc_a[int(g)][1] for g in g_all]))
        x_all_mean = float(np.mean([mx_a[int(g)][1] for g in g_all]))
        c_pair_eq = float(np.average([mc_a[int(g)][1] for g in g_all], weights=n_all))
        x_pair_eq = float(np.average([mx_a[int(g)][1] for g in g_all], weights=n_all))

        # Summary row
        rows.append({
            "version": version, "target": target, "comparison": cname,
            "control": ctrl, "candidate": cand,
            "section": "summary", "key": "ALL",
            "groups": n_g, "pairs_total": int(n_all.sum()),
            "pairs_near": int(n_near.sum()), "pairs_other": int(n_other.sum()),
            "control_group_eq": c_all_mean, "cand_group_eq": x_all_mean,
            "all_group_eq_gain": dec["all_gain"],
            "rel_drop_group_eq_pct": 100.0 * dec["all_gain"] / max(c_all_mean, 1e-12),
            "near_contrib": dec["close_contrib"], "other_contrib": dec["other_contrib"],
            "sum_check_abs_err": abs((dec["close_contrib"] + dec["other_contrib"]) - dec["all_gain"]),
            "control_pair_eq": c_pair_eq, "cand_pair_eq": x_pair_eq,
            "pair_eq_gain": dec["pair_eq_gain"],
            "rel_drop_pair_eq_pct": 100.0 * dec["pair_eq_gain"] / max(c_pair_eq, 1e-12),
            "ci95_lo": float("nan"), "ci95_hi": float("nan"),
        })

        # 3 disjoint strata: Near_only, Other_only, Both
        m_no = (n_near > 0) & (n_other == 0)
        m_oo = (n_near == 0) & (n_other > 0)
        m_bo = (n_near > 0) & (n_other > 0)
        for snm, mk in (("Near_only", m_no), ("Other_only", m_oo), ("Both", m_bo)):
            rows.append({
                "version": version, "target": target, "comparison": cname,
                "control": ctrl, "candidate": cand,
                "section": "stratum", "key": snm,
                "groups": int(mk.sum()), "pairs_total": int(n_all[mk].sum()),
                "pairs_near": int(n_near[mk].sum()), "pairs_other": int(n_other[mk].sum()),
                "all_group_eq_gain": float(dec["per_group"][mk].sum() / n_g) if mk.any() else 0.0,
                "stratum_mean_gain": float(dec["per_group"][mk].mean()) if mk.any() else float("nan"),
                "near_contrib": float(dec["close_by_group"][mk].sum() / n_g) if mk.any() else 0.0,
                "other_contrib": float(dec["other_by_group"][mk].sum() / n_g) if mk.any() else 0.0,
                "pair_eq_gain": float(np.average(dec["per_group"][mk], weights=n_all[mk])) if mk.any() else float("nan"),
                "ci95_lo": float("nan"), "ci95_hi": float("nan"),
            })

        # Within-Both paired bootstrap 95% CI of (dO - dN)
        if int(m_bo.sum()) >= 2:
            diff_bo = d_other[m_bo] - d_near[m_bo]
            nb = len(diff_bo)
            freq = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1.0 / nb), size=n_boot)
            b_vals = (freq @ diff_bo) / float(nb)
            lo95, hi95 = float(np.quantile(b_vals, 0.025)), float(np.quantile(b_vals, 0.975))
            rows.append({
                "version": version, "target": target, "comparison": cname,
                "control": ctrl, "candidate": cand,
                "section": "both_diff_dO_minus_dN", "key": "Both_dO_minus_dN",
                "groups": nb, "pairs_total": int(n_all[m_bo].sum()),
                "pairs_near": int(n_near[m_bo].sum()), "pairs_other": int(n_other[m_bo].sum()),
                "stratum_mean_gain": float(diff_bo.mean()),
                "near_contrib": float(d_near[m_bo].mean()),
                "other_contrib": float(d_other[m_bo].mean()),
                "ci95_lo": lo95, "ci95_hi": hi95,
            })

        # Domain contributions (sum_{g in d} c_g / n_g)
        dom_sum = 0.0
        for dn in sorted(set(g_dom.tolist())):
            mk = g_dom == dn
            dc_d = float(dec["per_group"][mk].sum() / n_g)
            dom_sum += dc_d
            rows.append({
                "version": version, "target": target, "comparison": cname,
                "control": ctrl, "candidate": cand,
                "section": "domain", "key": dn,
                "groups": int(mk.sum()), "pairs_total": int(n_all[mk].sum()),
                "pairs_near": int(n_near[mk].sum()), "pairs_other": int(n_other[mk].sum()),
                "all_group_eq_gain": dc_d,
                "stratum_mean_gain": float(dec["per_group"][mk].mean()),
                "near_contrib": float(dec["close_by_group"][mk].sum() / n_g),
                "other_contrib": float(dec["other_by_group"][mk].sum() / n_g),
                "pair_eq_gain": float(np.sum(dec["per_group"][mk] * n_all[mk]) / max(int(n_all.sum()), 1)),
                "ci95_lo": float("nan"), "ci95_hi": float("nan"),
            })
        assert abs(dom_sum - dec["all_gain"]) < 1e-6, f"Domain sum err: {dom_sum} vs {dec['all_gain']}"

        # Pair-count strata: 1 pair, 2-5 pairs, >=6 pairs
        for pnm, mk in (("1_pair", n_all == 1), ("2_to_5_pairs", (n_all >= 2) & (n_all <= 5)), ("ge_6_pairs", n_all >= 6)):
            rows.append({
                "version": version, "target": target, "comparison": cname,
                "control": ctrl, "candidate": cand,
                "section": "pair_count_stratum", "key": pnm,
                "groups": int(mk.sum()), "pairs_total": int(n_all[mk].sum()),
                "pairs_near": int(n_near[mk].sum()), "pairs_other": int(n_other[mk].sum()),
                "all_group_eq_gain": float(dec["per_group"][mk].sum() / n_g) if mk.any() else 0.0,
                "stratum_mean_gain": float(dec["per_group"][mk].mean()) if mk.any() else float("nan"),
                "near_contrib": float(dec["close_by_group"][mk].sum() / n_g) if mk.any() else 0.0,
                "other_contrib": float(dec["other_by_group"][mk].sum() / n_g) if mk.any() else 0.0,
                "pair_eq_gain": float(np.sum(dec["per_group"][mk] * n_all[mk]) / max(int(n_all.sum()), 1)) if mk.any() else 0.0,
                "ci95_lo": float("nan"), "ci95_hi": float("nan"),
            })

        # Top positive group, worst negative group, Top-3 net contribution (anon_group ONLY!)
        contrib_g = dec["per_group"] / n_g
        ord_desc = np.argsort(-contrib_g)
        ord_asc = np.argsort(contrib_g)
        i_best, i_worst = int(ord_desc[0]), int(ord_asc[0])
        top3 = ord_desc[: min(3, n_g)]
        for lnm, ii_idx, cval, g_lbl in [
            ("max_positive_group", [i_best], float(contrib_g[i_best]), str(g_anon[i_best])),
            ("worst_negative_group", [i_worst], float(contrib_g[i_worst]), str(g_anon[i_worst])),
            ("top3_positive_net", top3.tolist(), float(contrib_g[top3].sum()), "+".join(str(g_anon[t]) for t in top3)),
        ]:
            rows.append({
                "version": version, "target": target, "comparison": cname,
                "control": ctrl, "candidate": cand,
                "section": "extreme_group", "key": f"{lnm}:{g_lbl}",
                "groups": len(ii_idx), "pairs_total": int(n_all[ii_idx].sum()),
                "pairs_near": int(n_near[ii_idx].sum()), "pairs_other": int(n_other[ii_idx].sum()),
                "all_group_eq_gain": cval,
                "stratum_mean_gain": float(dec["per_group"][ii_idx].mean()),
                "near_contrib": float(dec["close_by_group"][ii_idx].sum() / n_g),
                "other_contrib": float(dec["other_by_group"][ii_idx].sum() / n_g),
                "pair_eq_gain": float(np.sum(dec["per_group"][ii_idx] * n_all[ii_idx]) / max(int(n_all.sum()), 1)),
                "ci95_lo": float("nan"), "ci95_hi": float("nan"),
            })
    return rows
