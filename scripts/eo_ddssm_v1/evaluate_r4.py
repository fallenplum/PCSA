"""EO-DDSSM V1 R4 unified target evaluation, independent replay, factorial/decision tables, and Section 7.1 post-fit diagnostics."""
from __future__ import annotations

import csv
import gc
import hashlib
import math
import os
import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.voltage_state_mamba import source_data
from . import model_r3 as m_r3
from . import observer_r2 as obs_r2
from . import r1_pipeline as r1_mod
from . import run_r4 as r4_mod
from . import training_r3 as t_r3

WINDOWS_ORDER: Tuple[str, ...] = ("full", "near", "mid", "far800", "far1000", "tail")
METRICS_ORDER: Tuple[str, ...] = ("MAPE", "MAE", "RMSE")
TIE_TOL_CELL = 1e-10
REPLAY_TOL = 1e-10

EVAL_DIR = r4_mod.PRIVATE_DIR / "scoring"
POSTFIT_DIR = r4_mod.PRIVATE_DIR / "postfit_feedback"
POSTFIT_LOCK_PATH = r4_mod.RESEARCH_DIR / "R4_POSTFIT_DIAGNOSTIC_LOCK.json"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return sha(path)


def _state_dict_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode("utf-8"))
        arr = np.ascontiguousarray(v.detach().cpu().numpy())
        h.update(arr.tobytes())
    return h.hexdigest()


def _dense_native_from_queries(queries: np.ndarray, query_coords: np.ndarray) -> np.ndarray:
    yq = np.asarray(queries, dtype=np.float64)
    coords = np.asarray(query_coords, dtype=np.float64)
    pos = np.arange(1, 5001, dtype=np.float64)
    dense = np.stack([np.interp(pos, coords, row) for row in yq], axis=0)
    return (np.float32(0.8) + np.float32(0.2) * dense.astype(np.float32)).astype(np.float64)


def _native_target(target_encoded: np.ndarray) -> np.ndarray:
    return (np.float32(0.8) + np.float32(0.2) * np.asarray(target_encoded, dtype=np.float32)).astype(np.float64)


def _independent_cell_metrics(
    pred_queries: np.ndarray,
    pack: Mapping[str, np.ndarray],
    windows: Mapping[str, Tuple[int, int]],
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    """Independent per-cell & domain-seed metric computation matching certified scorer semantics."""
    dense_p = _dense_native_from_queries(pred_queries, pack["query_records"])
    native_y = _native_target(pack["target_encoded"])
    base_mask = np.asarray(pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    ids = np.asarray(pack["ids"]).astype(str)
    domains = np.asarray(pack["domains"]).astype(str)

    cell_rows: List[Dict[str, Any]] = []
    agg_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for w_name, (left, right) in windows.items():
        w_mask = base_mask.copy()
        w_mask[:, : left - 1] = False
        w_mask[:, right:] = False
        w_cells: List[Dict[str, Any]] = []
        for i in range(len(native_y)):
            m = w_mask[i]
            if not m.any():
                continue
            err = dense_p[i, m] - native_y[i, m]
            bias = float(err.mean())
            row = {
                "window": w_name,
                "domain": str(domains[i]),
                "battery_id": str(ids[i]),
                "points": int(m.sum()),
                "MAPE": float(100.0 * np.mean(np.abs(err) / native_y[i, m])),
                "MAE": float(np.mean(np.abs(err))),
                "RMSE": float(np.sqrt(np.mean(err * err))),
                "signed_bias": bias,
                "level_MSE": bias * bias,
                "centered_MSE": float(np.mean((err - bias) ** 2)),
            }
            w_cells.append(row)
        cell_rows.extend(w_cells)

        if w_cells:
            pts_total = sum(r["points"] for r in w_cells)
            agg_rows[("ALL", w_name)] = {
                "cells": len(w_cells),
                "points": pts_total,
                "point_MAPE": float(sum(r["MAPE"] * r["points"] for r in w_cells) / pts_total),
                **{
                    k: float(np.mean([r[k] for r in w_cells]))
                    for k in ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
                },
            }
    return cell_rows, agg_rows


def _aggregate_hierarchy(
    unit_cell_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Aggregate cell risks: cell -> 2-seed cell mean -> within-fold equal -> fold-equal + cell-macro."""
    all_stat_keys = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")

    # 1. DOMAIN_SEED_METRICS: (arm, fold, seed, window)
    ds_groups: Dict[Tuple[str, str, int, str], List[Mapping[str, Any]]] = defaultdict(list)
    for r in unit_cell_rows:
        ds_groups[(r["arm"], r["fold"], int(r["seed"]), r["window"])].append(r)

    domain_seed_rows: List[Dict[str, Any]] = []
    for arm, fold, seed, win in product(t_r3.ARMS, t_r3.FOLDS, t_r3.SEEDS, WINDOWS_ORDER):
        members = ds_groups.get((arm, fold, seed, win), [])
        pts = sum(int(m["points"]) for m in members)
        domain_seed_rows.append(
            {
                "arm": arm,
                "fold": fold,
                "seed": seed,
                "window": win,
                "cells": len(members),
                "points": pts,
                "point_MAPE": float(sum(m["MAPE"] * m["points"] for m in members) / pts) if pts else None,
                **{k: (float(np.mean([m[k] for m in members])) if members else None) for k in all_stat_keys},
            }
        )

    # 2. Paired seed cell mean: average the 2 seeds per (arm, fold, window, battery_id)
    cell_pair_groups: Dict[Tuple[str, str, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for r in unit_cell_rows:
        cell_pair_groups[(r["arm"], r["fold"], r["window"], r["battery_id"])].append(r)

    paired_cells: List[Dict[str, Any]] = []
    for (arm, fold, win, bid), members in sorted(cell_pair_groups.items()):
        if {int(m["seed"]) for m in members} != set(t_r3.SEEDS) or len({m["points"] for m in members}) != 1:
            raise RuntimeError(f"Paired seed support mismatch for {(arm, fold, win, bid)}")
        paired_cells.append(
            {
                "arm": arm,
                "fold": fold,
                "window": win,
                "battery_id": bid,
                "points": int(members[0]["points"]),
                **{k: float(np.mean([m[k] for m in members])) for k in all_stat_keys},
            }
        )

    # 3. DOMAIN_METRICS: within-fold mean over paired cells + seed SD across the 2 fold seed means
    ds_lookup = {(r["arm"], r["fold"], int(r["seed"]), r["window"]): r for r in domain_seed_rows}
    dom_pair_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in paired_cells:
        dom_pair_groups[(r["arm"], r["fold"], r["window"])].append(r)

    domain_rows: List[Dict[str, Any]] = []
    for arm, fold, win in product(t_r3.ARMS, t_r3.FOLDS, WINDOWS_ORDER):
        members = dom_pair_groups.get((arm, fold, win), [])
        pts = sum(m["points"] for m in members)
        row = {
            "arm": arm,
            "fold": fold,
            "window": win,
            "cells": len(members),
            "points": pts,
            **{k: (float(np.mean([m[k] for m in members])) if members else None) for k in all_stat_keys},
        }
        for k in METRICS_ORDER:
            s_vals = [ds_lookup[(arm, fold, s, win)][k] for s in t_r3.SEEDS if ds_lookup[(arm, fold, s, win)][k] is not None]
            row[f"{k}_seed_SD"] = float(np.std(s_vals, ddof=1)) if len(s_vals) == 2 else None
        domain_rows.append(row)

    # 4. EQUAL_DOMAIN_METRICS: equal weight across ISU_ILCC & MATR + seed SD from fold-equal per seed
    eq_rows: List[Dict[str, Any]] = []
    eq_seed_lookup: Dict[Tuple[str, int, str, str], float] = {}
    for arm, seed, win in product(t_r3.ARMS, t_r3.SEEDS, WINDOWS_ORDER):
        f_rows = [ds_lookup[(arm, f, seed, win)] for f in t_r3.FOLDS if ds_lookup[(arm, f, seed, win)]["cells"] > 0]
        if len(f_rows) == len(t_r3.FOLDS):
            for k in METRICS_ORDER:
                eq_seed_lookup[(arm, seed, win, k)] = float(np.mean([fr[k] for fr in f_rows]))

    for arm, win in product(t_r3.ARMS, WINDOWS_ORDER):
        f_rows = [r for r in domain_rows if r["arm"] == arm and r["window"] == win and r["cells"] > 0]
        row = {
            "arm": arm,
            "window": win,
            "domains": len(f_rows),
            "cells": sum(fr["cells"] for fr in f_rows),
            "points": sum(fr["points"] for fr in f_rows),
            **{
                k: (float(np.mean([fr[k] for fr in f_rows])) if len(f_rows) == len(t_r3.FOLDS) else None)
                for k in all_stat_keys
            },
        }
        for k in METRICS_ORDER:
            sv = [eq_seed_lookup[(arm, s, win, k)] for s in t_r3.SEEDS if (arm, s, win, k) in eq_seed_lookup]
            row[f"{k}_seed_SD"] = float(np.std(sv, ddof=1)) if len(sv) == 2 else None
        # Secondary point_MAPE across pooled cells (equal-domain note: also report cell-macro point_MAPE)
        eq_rows.append(row)

    # 5. CELL_MACRO_METRICS: equal weight across all supported cells across both domains
    cell_macro_rows: List[Dict[str, Any]] = []
    for scope_name, src in [("paired_seed_mean", paired_cells)] + [(f"seed_{s}", [r for r in unit_cell_rows if int(r["seed"]) == s]) for s in t_r3.SEEDS]:
        by_aw: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
        for r in src:
            by_aw[(r["arm"], r["window"])].append(r)
        for arm, win in product(t_r3.ARMS, WINDOWS_ORDER):
            members = by_aw.get((arm, win), [])
            pts = sum(int(m["points"]) for m in members)
            cell_macro_rows.append(
                {
                    "scope": scope_name,
                    "arm": arm,
                    "window": win,
                    "cells": len(members),
                    "points": pts,
                    "point_MAPE": float(sum(m["MAPE"] * m["points"] for m in members) / pts) if pts else None,
                    **{k: (float(np.mean([m[k] for m in members])) if members else None) for k in all_stat_keys},
                }
            )

    return {
        "paired_cells": paired_cells,
        "DOMAIN_SEED_METRICS": domain_seed_rows,
        "DOMAIN_METRICS": domain_rows,
        "EQUAL_DOMAIN_METRICS": eq_rows,
        "CELL_MACRO_METRICS": cell_macro_rows,
    }


def _diff_counts(vals: Sequence[float], tol: float = TIE_TOL_CELL) -> Tuple[int, int, int]:
    arr = np.asarray(vals, dtype=np.float64)
    imp = int(np.sum(arr > tol))
    tie = int(np.sum(np.abs(arr) <= tol))
    wor = int(np.sum(arr < -tol))
    return imp, tie, wor


def _build_comparisons_and_factorial(
    unit_cell_rows: Sequence[Mapping[str, Any]],
    paired_cells: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute CANDIDATE_COMPARISONS.csv, FACTORIAL_EFFECTS.csv, and SAME_CELL_NEAR_TAIL.csv."""
    # Group by (scope, fold, window, battery_id)
    scopes: List[Tuple[str, Sequence[Mapping[str, Any]]]] = [("paired_seed_mean", paired_cells)] + [
        (f"seed_{s}", [r for r in unit_cell_rows if int(r["seed"]) == s]) for s in t_r3.SEEDS
    ]

    comp_rows: List[Dict[str, Any]] = []
    fact_rows: List[Dict[str, Any]] = []
    near_tail_rows: List[Dict[str, Any]] = []

    for scope_name, src in scopes:
        cell_map: Dict[Tuple[str, str, str], Dict[str, Mapping[str, Any]]] = defaultdict(dict)
        for r in src:
            cell_map[(r["fold"], r["window"], r["battery_id"])][r["arm"]] = r
        for key, arms_d in cell_map.items():
            if set(arms_d.keys()) != set(t_r3.ARMS):
                raise RuntimeError(f"Arm support mismatch at {scope_name}/{key}")

        # By fold + equal_domain
        by_fw: Dict[Tuple[str, str], List[Dict[str, Mapping[str, Any]]]] = defaultdict(list)
        for (fold, win, _bid), arms_d in cell_map.items():
            by_fw[(fold, win)].append(arms_d)

        # Candidate comparisons: M11 vs M00/M10/M01 (gain = ref - M11)
        for ref_arm in ("M00", "M10", "M01"):
            for win in WINDOWS_ORDER:
                fold_means: Dict[str, Dict[str, Any]] = {}
                for fold in t_r3.FOLDS:
                    grp = by_fw.get((fold, win), [])
                    if not grp:
                        continue
                    pts = sum(int(g["M11"]["points"]) for g in grp)
                    row = {"scope": scope_name, "comparator": f"{ref_arm}_minus_M11", "fold": fold, "window": win, "cells": len(grp), "points": pts}
                    for m in METRICS_ORDER:
                        diffs = [float(g[ref_arm][m]) - float(g["M11"][m]) for g in grp]
                        imp, tie, wor = _diff_counts(diffs)
                        row[f"{m}_gain"] = float(np.mean(diffs))
                        row[f"{m}_improved_cells"] = imp
                        row[f"{m}_tied_cells"] = tie
                        row[f"{m}_worsened_cells"] = wor
                    comp_rows.append(row)
                    fold_means[fold] = row
                if len(fold_means) == len(t_r3.FOLDS):
                    eq_row = {
                        "scope": scope_name,
                        "comparator": f"{ref_arm}_minus_M11",
                        "fold": "equal_domain",
                        "window": win,
                        "cells": sum(fr["cells"] for fr in fold_means.values()),
                        "points": sum(fr["points"] for fr in fold_means.values()),
                    }
                    for m in METRICS_ORDER:
                        eq_row[f"{m}_gain"] = float(np.mean([fr[f"{m}_gain"] for fr in fold_means.values()]))
                        eq_row[f"{m}_improved_cells"] = sum(fr[f"{m}_improved_cells"] for fr in fold_means.values())
                        eq_row[f"{m}_tied_cells"] = sum(fr[f"{m}_tied_cells"] for fr in fold_means.values())
                        eq_row[f"{m}_worsened_cells"] = sum(fr[f"{m}_worsened_cells"] for fr in fold_means.values())
                    comp_rows.append(eq_row)

        # Factorial effects per fold & equal_domain
        contrasts = (
            ("phys_cond_diss_M00_minus_M10", lambda g, m: g["M00"][m] - g["M10"][m]),
            ("phys_cond_dual_M01_minus_M11", lambda g, m: g["M01"][m] - g["M11"][m]),
            ("dual_cond_ord_M00_minus_M01", lambda g, m: g["M00"][m] - g["M01"][m]),
            ("dual_cond_phys_M10_minus_M11", lambda g, m: g["M10"][m] - g["M11"][m]),
            ("phys_main_effect", lambda g, m: 0.5 * ((g["M00"][m] - g["M10"][m]) + (g["M01"][m] - g["M11"][m]))),
            ("dual_main_effect", lambda g, m: 0.5 * ((g["M00"][m] - g["M01"][m]) + (g["M10"][m] - g["M11"][m]))),
            ("synergy_interaction_M10pM01_mM11_mM00", lambda g, m: g["M10"][m] + g["M01"][m] - g["M11"][m] - g["M00"][m]),
            ("total_gain_M00_minus_M11", lambda g, m: g["M00"][m] - g["M11"][m]),
        )
        for win in WINDOWS_ORDER:
            fold_facts: Dict[str, Dict[str, Any]] = {}
            for fold in t_r3.FOLDS:
                grp = by_fw.get((fold, win), [])
                if not grp:
                    continue
                pts = sum(int(g["M11"]["points"]) for g in grp)
                f_entry: Dict[str, Any] = {}
                for c_name, fn in contrasts:
                    row = {"scope": scope_name, "fold": fold, "window": win, "effect": c_name, "cells": len(grp), "points": pts}
                    for m in METRICS_ORDER:
                        vals = [float(fn(g, m)) for g in grp]
                        imp, tie, wor = _diff_counts(vals)
                        row[m] = float(np.mean(vals))
                        row[f"{m}_pos_cells"] = imp
                        row[f"{m}_tie_cells"] = tie
                        row[f"{m}_neg_cells"] = wor
                    fact_rows.append(row)
                    f_entry[c_name] = row
                fold_facts[fold] = f_entry
            if len(fold_facts) == len(t_r3.FOLDS):
                for c_name, _ in contrasts:
                    frs = [fold_facts[f][c_name] for f in t_r3.FOLDS]
                    eq_f = {
                        "scope": scope_name,
                        "fold": "equal_domain",
                        "window": win,
                        "effect": c_name,
                        "cells": sum(fr["cells"] for fr in frs),
                        "points": sum(fr["points"] for fr in frs),
                    }
                    for m in METRICS_ORDER:
                        eq_f[m] = float(np.mean([fr[m] for fr in frs]))
                        eq_f[f"{m}_pos_cells"] = sum(fr[f"{m}_pos_cells"] for fr in frs)
                        eq_f[f"{m}_tie_cells"] = sum(fr[f"{m}_tie_cells"] for fr in frs)
                        eq_f[f"{m}_neg_cells"] = sum(fr[f"{m}_neg_cells"] for fr in frs)
                    fact_rows.append(eq_f)

        # Same-cell near vs tail intersection
        nt_by_fold: Dict[str, List[Tuple[Dict[str, Mapping[str, Any]], Dict[str, Mapping[str, Any]]]]] = defaultdict(list)
        for fold in t_r3.FOLDS:
            near_cells = {bid: arms_d for (f, w, bid), arms_d in cell_map.items() if f == fold and w == "near"}
            tail_cells = {bid: arms_d for (f, w, bid), arms_d in cell_map.items() if f == fold and w == "tail"}
            for bid in sorted(set(near_cells.keys()) & set(tail_cells.keys())):
                nt_by_fold[fold].append((near_cells[bid], tail_cells[bid]))

        for ref_arm, tgt_arm in (("M00", "M11"), ("M10", "M11"), ("M01", "M11"), ("M00", "M10"), ("M00", "M01")):
            comp_label = f"{ref_arm}_minus_{tgt_arm}"
            f_nt_rows: Dict[str, Dict[str, Any]] = {}
            for fold in t_r3.FOLDS:
                pairs = nt_by_fold.get(fold, [])
                if not pairs:
                    continue
                row = {
                    "scope": scope_name,
                    "comparator": comp_label,
                    "fold": fold,
                    "cells": len(pairs),
                    "near_points": sum(int(n["M11"]["points"]) for n, _ in pairs),
                    "tail_points": sum(int(t["M11"]["points"]) for _, t in pairs),
                }
                for m in METRICS_ORDER:
                    near_g = np.asarray([float(n[ref_arm][m]) - float(n[tgt_arm][m]) for n, _ in pairs], dtype=np.float64)
                    tail_g = np.asarray([float(t[ref_arm][m]) - float(t[tgt_arm][m]) for _, t in pairs], dtype=np.float64)
                    row[f"{m}_near_ref"] = float(np.mean([float(n[ref_arm][m]) for n, _ in pairs]))
                    row[f"{m}_near_tgt"] = float(np.mean([float(n[tgt_arm][m]) for n, _ in pairs]))
                    row[f"{m}_tail_ref"] = float(np.mean([float(t[ref_arm][m]) for _, t in pairs]))
                    row[f"{m}_tail_tgt"] = float(np.mean([float(t[tgt_arm][m]) for _, t in pairs]))
                    row[f"{m}_near_gain"] = float(near_g.mean())
                    row[f"{m}_tail_gain"] = float(tail_g.mean())
                    row[f"{m}_opposite_sign_cells"] = int(np.sum((near_g * tail_g) < 0.0))
                near_tail_rows.append(row)
                f_nt_rows[fold] = row
            if len(f_nt_rows) == len(t_r3.FOLDS):
                eq_nt = {
                    "scope": scope_name,
                    "comparator": comp_label,
                    "fold": "equal_domain",
                    "cells": sum(r["cells"] for r in f_nt_rows.values()),
                    "near_points": sum(r["near_points"] for r in f_nt_rows.values()),
                    "tail_points": sum(r["tail_points"] for r in f_nt_rows.values()),
                }
                for m in METRICS_ORDER:
                    for suf in ("near_ref", "near_tgt", "tail_ref", "tail_tgt", "near_gain", "tail_gain"):
                        eq_nt[f"{m}_{suf}"] = float(np.mean([r[f"{m}_{suf}"] for r in f_nt_rows.values()]))
                    eq_nt[f"{m}_opposite_sign_cells"] = sum(r[f"{m}_opposite_sign_cells"] for r in f_nt_rows.values())
                near_tail_rows.append(eq_nt)

    return comp_rows, fact_rows, near_tail_rows


def _compute_anchor_and_change(
    unit_forecasts: Mapping[Tuple[str, str, int], Dict[str, Any]],
    target_packs: Mapping[str, Dict[str, np.ndarray]],
    scorer: Any,
) -> List[Dict[str, Any]]:
    """Compute anchor accuracy & change trajectory accuracy (relative to own anchor) on K=100 legal anchors."""
    cell_rows: List[Dict[str, Any]] = []
    for (fold, arm, seed), fc in unit_forecasts.items():
        pack = target_packs[fold]
        a_mask = np.asarray(pack["anchor_capacity_state"], dtype=np.int64) == 1
        a_pred_nat = _native_target(fc["anchor_encoded"])
        a_true_nat = _native_target(pack["anchor_label_encoded"])
        c_pred_nat = _dense_native_from_queries(fc["prediction_encoded"], pack["query_records"])
        c_true_nat = _native_target(pack["target_encoded"])
        score_m = np.asarray(pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (c_true_nat > 0.01)

        # Anchor row per cell
        for i in range(len(a_mask)):
            if not a_mask[i]:
                continue
            err_a = float(a_pred_nat[i] - a_true_nat[i])
            cell_rows.append(
                {
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "battery_id": str(pack["ids"][i]),
                    "window": "anchor_K100",
                    "points": 1,
                    "MAPE": float(100.0 * abs(err_a) / a_true_nat[i]),
                    "MAE": abs(err_a),
                    "RMSE": abs(err_a),
                    "signed_bias": err_a,
                }
            )
            # Change trajectory across the 6 windows
            chg_pred = c_pred_nat[i] - a_pred_nat[i]
            chg_true = c_true_nat[i] - a_true_nat[i]
            for w_name, (left, right) in scorer.WINDOWS.items():
                wm = score_m[i].copy()
                wm[: left - 1] = False
                wm[right:] = False
                if not wm.any():
                    continue
                err_c = chg_pred[wm] - chg_true[wm]
                cell_rows.append(
                    {
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "battery_id": str(pack["ids"][i]),
                        "window": f"change_{w_name}",
                        "points": int(wm.sum()),
                        "MAPE": None,
                        "MAE": float(np.mean(np.abs(err_c))),
                        "RMSE": float(np.sqrt(np.mean(err_c * err_c))),
                        "signed_bias": float(np.mean(err_c)),
                    }
                )

    out_rows: List[Dict[str, Any]] = []
    # Aggregate by seed and paired_seed_mean per fold and equal_domain
    cell_pair: Dict[Tuple[str, str, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for r in cell_rows:
        cell_pair[(r["arm"], r["fold"], r["window"], r["battery_id"])].append(r)

    paired_list: List[Dict[str, Any]] = []
    for (arm, fold, win, bid), ms in sorted(cell_pair.items()):
        paired_list.append(
            {
                "arm": arm,
                "fold": fold,
                "window": win,
                "battery_id": bid,
                "points": ms[0]["points"],
                "MAPE": float(np.mean([m["MAPE"] for m in ms])) if ms[0]["MAPE"] is not None else None,
                "MAE": float(np.mean([m["MAE"] for m in ms])),
                "RMSE": float(np.mean([m["RMSE"] for m in ms])),
                "signed_bias": float(np.mean([m["signed_bias"] for m in ms])),
            }
        )

    for scope_name, src in [("paired_seed_mean", paired_list)] + [(f"seed_{s}", [r for r in cell_rows if int(r["seed"]) == s]) for s in t_r3.SEEDS]:
        grp_fw: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = defaultdict(list)
        for r in src:
            grp_fw[(r["arm"], r["fold"], r["window"])].append(r)
        all_wins = ["anchor_K100"] + [f"change_{w}" for w in WINDOWS_ORDER]
        for arm, win in product(t_r3.ARMS, all_wins):
            fold_entries: List[Dict[str, Any]] = []
            for fold in t_r3.FOLDS:
                ms = grp_fw.get((arm, fold, win), [])
                if not ms:
                    continue
                row = {
                    "scope": scope_name,
                    "arm": arm,
                    "fold": fold,
                    "window": win,
                    "cells": len(ms),
                    "points": sum(int(m["points"]) for m in ms),
                    "MAPE": float(np.mean([m["MAPE"] for m in ms])) if ms[0]["MAPE"] is not None else None,
                    "MAE": float(np.mean([m["MAE"] for m in ms])),
                    "RMSE": float(np.mean([m["RMSE"] for m in ms])),
                    "signed_bias": float(np.mean([m["signed_bias"] for m in ms])),
                }
                out_rows.append(row)
                fold_entries.append(row)
            if len(fold_entries) == len(t_r3.FOLDS):
                out_rows.append(
                    {
                        "scope": scope_name,
                        "arm": arm,
                        "fold": "equal_domain",
                        "window": win,
                        "cells": sum(fr["cells"] for fr in fold_entries),
                        "points": sum(fr["points"] for fr in fold_entries),
                        "MAPE": float(np.mean([fr["MAPE"] for fr in fold_entries])) if fold_entries[0]["MAPE"] is not None else None,
                        "MAE": float(np.mean([fr["MAE"] for fr in fold_entries])),
                        "RMSE": float(np.mean([fr["RMSE"] for fr in fold_entries])),
                        "signed_bias": float(np.mean([fr["signed_bias"] for fr in fold_entries])),
                    }
                )
    return out_rows


@torch.no_grad()
def _collect_observer_and_cross_diagnostics(
    lock: Mapping[str, Any],
    r1_cal: Mapping[str, Any],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Lightweight Section 7 physical & cross-record state diagnostics on selected target_clean forwards."""
    diag_rows: List[Dict[str, Any]] = []
    for fold in t_r3.FOLDS:
        fold_cal = r1_cal["folds"][fold]
        t_cache = r1_mod.load_cache(r4_mod.TARGET_CACHE_DIR / f"{fold}_test_clean.npz")
        val_masked = r1_mod.load_cache(ROOT / lock["static_caches"][f"{fold}__val__masked"]["relative_cache_path"])
        n_cells = int(t_cache["Qref"].shape[0])

        log_min = math.log(float(fold_cal["tau_min_h"]))
        log_max = math.log(float(fold_cal["tau_max_h"]))
        r_max = [float(fold_cal["phases"][f"phase{s}"]["R_max_Vh"]) for s in (0, 1)]
        g_max = [float(fold_cal["phases"][f"phase{s}"]["G_max_V"]) for s in (0, 1)]

        for u in (x for x in lock["units"] if x["fold"] == fold):
            name, arm, seed = u["name"], u["arm"], int(u["seed"])
            ckpt = torch.load(r4_mod.FITS_DIR / name / "selected.pt", map_location=device, weights_only=False)
            model = m_r3.EODDSSMModel(arm, fold_cal, seed=seed).to(device)
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()

            # Target clean pass (microbatch=8)
            h0_rec_abs, h0_age_abs, h1_rec_abs, h1_age_abs = [], [], [], []
            tau_all, r_all, g_all = [], [], []
            dz_sq_sum, dz_cnt = 0.0, 0
            loge_sq_sum, loge_cnt = 0.0, 0
            fb_pts, init_pts, lk_pts, dt_pos_pts, iq_pts = 0, 0, 0, 0, 0

            for start in range(0, n_cells, t_r3.MICROBATCH):
                sl = slice(start, min(start + t_r3.MICROBATCH, n_cells))
                fwd_in = m_r3.extract_arm_forward_inputs(t_cache, arm, sl, cutoff=100, device=device)
                out = model(fwd_in, cutoff=100)
                rv = out["record_valid"]
                m2 = out["m2_out"]
                h0, h1 = m2["h0"], m2["h1"]
                h0_rec_abs.append(h0[:, :, :32][rv].abs().cpu().numpy())
                h1_rec_abs.append(h1[:, :, :32][rv].abs().cpu().numpy())
                if model.is_dual_dynamics:
                    h0_age_abs.append(h0[:, :, 32:][rv].abs().cpu().numpy())
                    h1_age_abs.append(h1[:, :, 32:][rv].abs().cpu().numpy())

                iq_pts += int(fwd_in["iq_valid"].sum().item())
                lk_pts += int(fwd_in["lookup_mask"].sum().item())
                fb_pts += int(fwd_in["feedback_mask"].sum().item())
                dt_pos_pts += int((fwd_in["edge_valid"] & (fwd_in["dt_h"] > 0)).sum().item())

                if model.is_physical:
                    obs = out["intra_out"]["obs_out"]
                    tau_all.append(obs["tau"].cpu().numpy())
                    r_all.append(obs["R"].cpu().numpy())
                    g_all.append(obs["G"].cpu().numpy())
                    init_pts += int(obs["init_feedback_mask"].sum().item())
                    iq_m = fwd_in["iq_valid"]
                    dz_sq_sum += float(obs["delta_z"][iq_m].double().square().sum().item())
                    dz_cnt += int(iq_m.sum().item()) * 5
                    ev_m = obs["E_valid"]
                    loge_t = out["intra_out"]["e_total_log1p"].view(-1, 100, 2, 5)[ev_m]
                    loge_sq_sum += float(loge_t.double().square().sum().item())
                    loge_cnt += int(ev_m.sum().item()) * 5

            val_v = r4_mod.evaluate_masked_voltage_diagnostic(model, val_masked, device, microbatch=t_r3.MICROBATCH)
            fit_rec = read(r4_mod.FITS_DIR / name / "fit.json")

            row: Dict[str, Any] = {
                "unit": name,
                "fold": fold,
                "arm": arm,
                "seed": seed,
                "target_cells": n_cells,
                "qref_fallback_cells": int(t_cache["Qref_fallback"].sum()),
                "ref_available_rate": float(t_cache["ref_available"].mean()),
                "legal_dt_rate_over_iq": round(dt_pos_pts / max(iq_pts, 1), 6),
                "lookup_rate_over_iq": round(lk_pts / max(iq_pts, 1), 6),
                "feedback_rate_over_iq": round(fb_pts / max(iq_pts, 1), 6),
                "init_feedback_rate_over_iq": round(init_pts / max(iq_pts, 1), 6) if model.is_physical else None,
                "source_val_masked_V_MAE": val_v["MAE_V"],
                "source_val_masked_V_RMSE": val_v["RMSE_V"],
                "best_source_update": int(fit_rec["best_update"]),
                "cross_h0_diss_abs_mean": float(np.concatenate(h0_rec_abs).mean()),
                "cross_h1_diss_abs_mean": float(np.concatenate(h1_rec_abs).mean()),
                "cross_h0_age_abs_mean": float(np.concatenate(h0_age_abs).mean()) if model.is_dual_dynamics else None,
                "cross_h1_age_abs_mean": float(np.concatenate(h1_age_abs).mean()) if model.is_dual_dynamics else None,
            }
            if model.is_physical:
                tau_c = np.concatenate(tau_all)
                r_c = np.concatenate(r_all, axis=0)
                g_c = np.concatenate(g_all, axis=0)
                ltau = np.log(tau_c)
                tau_sat = float(np.mean(((ltau - log_min) / (log_max - log_min) < 0.01) | ((log_max - ltau) / (log_max - log_min) < 0.01)))
                r0_sat = float(np.mean((r_c[:, 0] / r_max[0] < 0.01) | (r_c[:, 0] / r_max[0] > 0.99)))
                r1_sat = float(np.mean((r_c[:, 1] / r_max[1] < 0.01) | (r_c[:, 1] / r_max[1] > 0.99)))
                g0_sat = float(np.mean((g_c[:, 0] / g_max[0] < 0.01) | (g_c[:, 0] / g_max[0] > 0.99)))
                g1_sat = float(np.mean((g_c[:, 1] / g_max[1] < 0.01) | (g_c[:, 1] / g_max[1] > 0.99)))
                gam = torch.sigmoid(model.intra_encoder.observer.gamma_logit).detach().cpu().numpy()
                mw = torch.softmax(model.intra_encoder.observer.mode_logits, dim=-1).detach().cpu().numpy()
                row.update(
                    {
                        "tau_mean_h": float(tau_c.mean()),
                        "tau_std_h": float(tau_c.std()),
                        "tau_sat_1pct_rate": tau_sat,
                        "R_chg_mean_Vh": float(r_c[:, 0].mean()),
                        "R_dis_mean_Vh": float(r_c[:, 1].mean()),
                        "R_chg_sat_1pct_rate": r0_sat,
                        "R_dis_sat_1pct_rate": r1_sat,
                        "G_chg_mean_V": float(g_c[:, 0].mean()),
                        "G_dis_mean_V": float(g_c[:, 1].mean()),
                        "G_chg_sat_1pct_rate": g0_sat,
                        "G_dis_sat_1pct_rate": g1_sat,
                        "gamma_chg": float(gam[0]),
                        "gamma_dis": float(gam[1]),
                        "mode_w_chg_max": float(mw[0].max()),
                        "mode_w_dis_max": float(mw[1].max()),
                        "delta_z_rms_iq_valid": float(math.sqrt(dz_sq_sum / max(dz_cnt, 1))),
                        "log1p_E_total_rms": float(math.sqrt(loge_sq_sum / max(loge_cnt, 1))),
                    }
                )
            diag_rows.append(row)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del t_cache, val_masked
        gc.collect()
    return diag_rows


def _build_external_baseline_match() -> List[Dict[str, Any]]:
    """Inspect historical 10-LODO baseline deliverables strictly AFTER seal."""
    m3_dir = ROOT.parent / "_mamba3_direct_10lodo_v1" / "comparison" / "final_validated"
    ds_csv = m3_dir / "DOMAIN_SEED_WINDOW_METRICS.csv"
    rows: List[Dict[str, Any]] = []
    if not ds_csv.is_file():
        rows.append(
            {
                "external_model": "Mamba3-Direct / TimeMixerPP-VIQ",
                "match_status": "NOT_MATCHED",
                "reason": "Historical comparison worktree not present locally; protocol differs (10-domain LODO, 3 seeds [1234,2024,31415], clean-input native supervision).",
                "fold": "NA",
                "seed": "NA",
                "window": "full",
                "MAPE": None,
                "MAE": None,
                "RMSE": None,
            }
        )
        return rows

    with ds_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for r in reader:
            if (
                r["model"] in ("Mamba3-Direct", "TimeMixerPP-VIQ")
                and r["domain"] in t_r3.FOLDS
                and int(r["seed"]) in t_r3.SEEDS
                and r["window"] in WINDOWS_ORDER
            ):
                rows.append(
                    {
                        "external_model": r["model"],
                        "match_status": "NOT_MATCHED",
                        "reason": "Historical 10-domain LODO background (9 source domains vs 2-fold source cohort; 3 seeds [1234,2024,31415]; clean-only non-masked training without 0.1*L_V aux)",
                        "fold": r["domain"],
                        "seed": int(r["seed"]),
                        "window": r["window"],
                        "cells": int(r["cells"]),
                        "points": int(r["points"]),
                        "MAPE": float(r["MAPE"]),
                        "MAE": float(r["MAE"]),
                        "RMSE": float(r["RMSE"]),
                    }
                )
    return rows


def _compute_decision(
    comp_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluate pre-registered 4-gate EO-DDSSM V1 dev screen for M11 vs M00."""
    eq_full = [
        r
        for r in comp_rows
        if r["scope"] == "paired_seed_mean" and r["comparator"] == "M00_minus_M11" and r["fold"] == "equal_domain" and r["window"] == "full"
    ][0]
    eq_tail = [
        r
        for r in comp_rows
        if r["scope"] == "paired_seed_mean" and r["comparator"] == "M00_minus_M11" and r["fold"] == "equal_domain" and r["window"] == "tail"
    ][0]
    fold_paired_full = {
        r["fold"]: r
        for r in comp_rows
        if r["scope"] == "paired_seed_mean" and r["comparator"] == "M00_minus_M11" and r["fold"] in t_r3.FOLDS and r["window"] == "full"
    }
    fold_seed_full = [
        r
        for r in comp_rows
        if r["scope"] in ("seed_2024", "seed_1234") and r["comparator"] == "M00_minus_M11" and r["fold"] in t_r3.FOLDS and r["window"] == "full"
    ]

    g1_val = float(eq_full["MAPE_gain"])
    g1_pass = g1_val >= 0.10

    g2_vals = {f: float(fold_paired_full[f]["MAPE_gain"]) for f in t_r3.FOLDS}
    g2_pass = all(v > 0.0 for v in g2_vals.values())

    g3_count = sum(1 for r in fold_seed_full if float(r["MAPE_gain"]) > 0.0)
    g3_pass = g3_count >= 3

    g4_val = float(eq_tail["MAPE_gain"])
    g4_pass = g4_val >= -0.20

    all_pass = g1_pass and g2_pass and g3_pass and g4_pass
    return {
        "spec_version": r4_mod.R4_SPEC_VERSION,
        "decision": "PASS_DEV_SCREEN" if all_pass else "FAIL_DEV_SCREEN",
        "note": "Pre-registered development-cohort screen only; does not establish 10-domain generalization or superiority over external baselines.",
        "gates": {
            "gate1_equal_domain_full_MAPE_gain_ge_0p10pp": {"value": g1_val, "threshold": 0.10, "pass": g1_pass},
            "gate2_both_folds_paired_seed_full_gt_0": {"values": g2_vals, "threshold": 0.0, "pass": g2_pass},
            "gate3_at_least_3_of_4_fold_seed_full_gt_0": {
                "positive_count": g3_count,
                "total": len(fold_seed_full),
                "by_fold_seed": {f"{r['fold']}__{r['scope']}": float(r["MAPE_gain"]) for r in fold_seed_full},
                "threshold": 3,
                "pass": g3_pass,
            },
            "gate4_equal_domain_tail_MAPE_gain_ge_neg0p20pp": {"value": g4_val, "threshold": -0.20, "pass": g4_pass},
        },
    }


def _group_feature_stats(vals: np.ndarray, *, extra_zero_tol: float = 0.0) -> Dict[str, Any]:
    if vals.size == 0:
        return {"count": 0, "rms": None, "p50": None, "p90": None, "p99": None, "zero_frac": None}
    a = np.abs(vals.astype(np.float64, copy=False))
    return {
        "count": int(a.size),
        "rms": float(np.sqrt(np.mean(vals.astype(np.float64) ** 2))),
        "p50": float(np.quantile(a, 0.50)),
        "p90": float(np.quantile(a, 0.90)),
        "p99": float(np.quantile(a, 0.99)),
        "zero_frac": float(np.mean(a <= extra_zero_tol)),
    }


@torch.no_grad()
def _run_paired_postfit_view(
    model: m_r3.EODDSSMModel,
    cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Run paired zero_feedback_channels=False/True + replay control without touching weights."""
    model.eval()
    n_cells = int(cache["Qref"].shape[0])

    q_full_l, a_full_l = [], []
    q_zero_l, a_zero_l = [], []
    q_ctrl_l, a_ctrl_l = [], []

    max_ctrl_q = 0.0
    max_shared_diff = 0.0
    max_zopen_diff = 0.0
    max_vprior_diff = 0.0
    max_zeroed_dz_norm = 0.0
    max_zeroed_inn_norm = 0.0
    max_zeroed_loge = 0.0

    # Accumulators for Section 7.1 D feature scales & bias-free linear contributions
    w_pt = model.intra_encoder.point_encoder.net[0].weight.detach().cpu()  # [32, 20]
    w_rec = model.record_proj[0].weight.detach().cpu()  # [64, 488]

    pt_collect: Dict[str, List[np.ndarray]] = defaultdict(list)
    lin_pt_sq: Dict[str, float] = defaultdict(float)
    lin_pt_n: Dict[str, int] = defaultdict(int)
    lin_rec_sq: Dict[str, float] = defaultdict(float)
    lin_rec_n: Dict[str, int] = defaultdict(int)
    rec_collect: Dict[str, List[np.ndarray]] = defaultdict(list)

    t0 = time.perf_counter()
    for start in range(0, n_cells, t_r3.MICROBATCH):
        sl = slice(start, min(start + t_r3.MICROBATCH, n_cells))
        fwd_in = m_r3.extract_arm_forward_inputs(cache, model.arm, sl, cutoff=100, device=device)

        out_full = model(fwd_in, cutoff=100, zero_feedback_channels=False)
        out_zero = model(fwd_in, cutoff=100, zero_feedback_channels=True)
        out_ctrl = model(fwd_in, cutoff=100, zero_feedback_channels=False)

        q_full_l.append(out_full["queries"].cpu().numpy())
        a_full_l.append(out_full["anchor"].cpu().numpy())
        q_zero_l.append(out_zero["queries"].cpu().numpy())
        a_zero_l.append(out_zero["anchor"].cpu().numpy())
        q_ctrl_l.append(out_ctrl["queries"].cpu().numpy())
        a_ctrl_l.append(out_ctrl["anchor"].cpu().numpy())

        max_ctrl_q = max(max_ctrl_q, float((out_full["queries"] - out_ctrl["queries"]).abs().max().item()))
        max_shared_diff = max(max_shared_diff, float((out_full["shared20"] - out_zero["shared20"]).abs().max().item()))
        max_zopen_diff = max(
            max_zopen_diff,
            float((out_full["intra_out"]["obs_out"]["z_open"] - out_zero["intra_out"]["obs_out"]["z_open"]).abs().max().item()),
        )
        max_vprior_diff = max(max_vprior_diff, float((out_full["V_prior"] - out_zero["V_prior"]).abs().max().item()))

        f20_z = out_zero["intra_out"]["features20"]
        max_zeroed_dz_norm = max(max_zeroed_dz_norm, float(f20_z[..., 5:10].abs().max().item()))
        max_zeroed_inn_norm = max(max_zeroed_inn_norm, float(f20_z[..., 10].abs().max().item()))
        max_zeroed_loge = max(max_zeroed_loge, float(out_zero["intra_out"]["e_total_log1p"].abs().max().item()))

        # Capture CPU feature tensors from normal pass for Section 7.1 D scale diagnostics
        f20 = out_full["intra_out"]["features20"].cpu()  # [B, 100, 2, 150, 20]
        iq_v = fwd_in["iq_valid"].cpu()
        ev_v = fwd_in["edge_valid"].cpu()
        dyn_v = out_full["intra_out"]["obs_out"]["dynamic_feedback_mask"].cpu()

        for ph in (0, 1):
            iq_p = iq_v[:, :, ph, :]
            ev_p = ev_v[:, :, ph, :]
            dyn_p = dyn_v[:, :, ph, :]
            f_p = f20[:, :, ph, :, :]
            pt_collect[f"z_open__phase{ph}"].append(f_p[..., 0:5][iq_p].numpy().ravel())
            pt_collect[f"delta_z_read_iq__phase{ph}"].append(f_p[..., 5:10][iq_p].numpy().ravel())
            pt_collect[f"delta_z_read_edge__phase{ph}"].append(f_p[..., 5:10][ev_p].numpy().ravel())
            pt_collect[f"inn_dyn_iq__phase{ph}"].append(f_p[..., 10][iq_p].numpy().ravel())
            pt_collect[f"inn_dyn_fb__phase{ph}"].append(f_p[..., 10][dyn_p].numpy().ravel())
            pt_collect[f"masks8__phase{ph}"].append(f_p[..., 11:19][iq_p].numpy().ravel())
            pt_collect[f"phase_sign__phase{ph}"].append(f_p[..., 19][iq_p].numpy().ravel())

        # Bias-free point linear contribution ||x_g @ W_g.T|| over iq_valid
        f20_iq = f20[iq_v]  # [N_iq, 20]
        for g_name, sl_c in (
            ("lin_pt_z_open", slice(0, 5)),
            ("lin_pt_delta_z_read", slice(5, 10)),
            ("lin_pt_inn_dyn", slice(10, 11)),
            ("lin_pt_masks8", slice(11, 19)),
            ("lin_pt_phase_sign", slice(19, 20)),
        ):
            contrib = f20_iq[:, sl_c] @ w_pt[:, sl_c].T
            lin_pt_sq[g_name] += float(contrib.double().square().sum().item())
            lin_pt_n[g_name] += int(contrib.numel())

        # Record level tensors over record_valid (filtering shared fields by their explicit validity masks)
        rv = out_full["record_valid"].cpu()
        enc_pool = m_r3._ordered_phase_pooling(out_full["intra_out"]["point_out"], fwd_in["iq_valid"]).cpu()
        sh20 = out_full["shared20"].cpu()
        loge10 = out_full["intra_out"]["e_total_log1p"].cpu()
        rec488 = torch.cat((enc_pool, sh20, loge10), dim=-1)[rv]  # [N_rv, 488]

        e_v = out_full["intra_out"]["obs_out"]["E_valid"].cpu()  # [B, 100, 2]
        loge_25 = loge10.view(-1, 100, 2, 5)
        for ph in (0, 1):
            rec_collect[f"log1p_E_total__phase{ph}"].append(loge_25[:, :, ph, :][e_v[:, :, ph]].numpy().ravel())
        sh_rv = sh20[rv]
        rec_collect["S_chg"].append(sh_rv[:, 0][sh_rv[:, 2] > 0.5].numpy().ravel())
        rec_collect["S_dis"].append(sh_rv[:, 1][sh_rv[:, 3] > 0.5].numpy().ravel())
        rec_collect["integrated_dq"].append(sh_rv[:, 4:6][sh_rv[:, 6:8] > 0.5].numpy().ravel())
        rec_collect["exposure_dq"].append(sh_rv[:, 8:10][sh_rv[:, 10:12] > 0.5].numpy().ravel())
        rec_collect["ref_lookup_ratio"].append(sh_rv[:, 12:14][sh_rv[:, 14:16] > 0.5].numpy().ravel())
        rec_collect["feedback_ratio"].append(sh_rv[:, 16:18][sh_rv[:, 18:20] > 0.5].numpy().ravel())
        rec_collect["pooled458"].append(enc_pool[rv].numpy().ravel())

        for g_name, sl_c in (
            ("lin_rec_pooled458", slice(0, 458)),
            ("lin_rec_shared20", slice(458, 478)),
            ("lin_rec_shared_spans6", slice(458, 468)),
            ("lin_rec_logE10", slice(478, 488)),
        ):
            c_rec = rec488[:, sl_c] @ w_rec[:, sl_c].T
            lin_rec_sq[g_name] += float(c_rec.double().square().sum().item())
            lin_rec_n[g_name] += int(c_rec.numel())

    wall_sec = time.perf_counter() - t0
    if max(max_zeroed_dz_norm, max_zeroed_inn_norm, max_zeroed_loge) != 0.0:
        raise RuntimeError("Intervened channels were not strictly zero")

    scale_rows: List[Dict[str, Any]] = []
    # Combined + per-phase stats
    for base in ("z_open", "delta_z_read_iq", "delta_z_read_edge", "inn_dyn_iq", "inn_dyn_fb", "masks8", "phase_sign"):
        arrs = [np.concatenate(pt_collect[f"{base}__phase{ph}"]) if pt_collect[f"{base}__phase{ph}"] else np.array([]) for ph in (0, 1)]
        for label, a in ((f"{base}__phase0", arrs[0]), (f"{base}__phase1", arrs[1]), (f"{base}__all", np.concatenate(arrs))):
            st = _group_feature_stats(a)
            scale_rows.append({"level": "point", "group": label, **st})
    for base in ("log1p_E_total",):
        arrs = [np.concatenate(rec_collect[f"{base}__phase{ph}"]) if rec_collect[f"{base}__phase{ph}"] else np.array([]) for ph in (0, 1)]
        for label, a in ((f"{base}__phase0", arrs[0]), (f"{base}__phase1", arrs[1]), (f"{base}__all", np.concatenate(arrs))):
            st = _group_feature_stats(a)
            scale_rows.append({"level": "record", "group": label, **st})
    for key in ("pooled458", "S_chg", "S_dis", "integrated_dq", "exposure_dq", "ref_lookup_ratio", "feedback_ratio"):
        a = np.concatenate(rec_collect[key]) if rec_collect[key] else np.array([])
        scale_rows.append({"level": "record", "group": key, **_group_feature_stats(a)})
    for g_name, sq in lin_pt_sq.items():
        cnt = lin_pt_n[g_name]
        scale_rows.append({"level": "linear_contrib_point_no_bias", "group": g_name, "count": cnt, "rms": math.sqrt(sq / max(cnt, 1)) if cnt else None, "p50": None, "p90": None, "p99": None, "zero_frac": None})
    for g_name, sq in lin_rec_sq.items():
        cnt = lin_rec_n[g_name]
        scale_rows.append({"level": "linear_contrib_record_no_bias", "group": g_name, "count": cnt, "rms": math.sqrt(sq / max(cnt, 1)) if cnt else None, "p50": None, "p90": None, "p99": None, "zero_frac": None})

    return {
        "q_full": np.concatenate(q_full_l, axis=0),
        "a_full": np.concatenate(a_full_l, axis=0),
        "q_zero": np.concatenate(q_zero_l, axis=0),
        "a_zero": np.concatenate(a_zero_l, axis=0),
        "q_ctrl": np.concatenate(q_ctrl_l, axis=0),
        "a_ctrl": np.concatenate(a_ctrl_l, axis=0),
        "invariance": {
            "replay_control_max_abs_query_diff": max_ctrl_q,
            "shared_20d_max_abs_diff": max_shared_diff,
            "z_open_max_abs_diff": max_zopen_diff,
            "v_prior_max_abs_diff": max_vprior_diff,
        },
        "scale_rows": scale_rows,
        "wall_sec": wall_sec,
    }


def run_postfit_diagnostics(
    lock: Mapping[str, Any],
    lock_sha: str,
    seal_sha: str,
    r1_cal: Mapping[str, Any],
    target_packs: Mapping[str, Dict[str, np.ndarray]],
    unit_forecasts: Mapping[Tuple[str, str, int], Dict[str, Any]],
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Execute Section 7.1 zero-update post-fit closed-loop path intervention & feature-scale audit."""
    POSTFIT_DIR.mkdir(parents=True, exist_ok=True)
    phys_units = [u for u in lock["units"] if u["arm"] in m_r3.PHYSICAL_ARMS]

    # Bind immutable R4_POSTFIT_DIAGNOSTIC_LOCK.json BEFORE running diagnostics.
    diag_lock = {
        "spec_version": r4_mod.R4_SPEC_VERSION,
        "lock_sha256": lock_sha,
        "source_seal_sha256": seal_sha,
        "code_sha256": {
            "scripts/eo_ddssm_v1/model_r3.py": sha(ROOT / "scripts/eo_ddssm_v1/model_r3.py"),
            "scripts/eo_ddssm_v1/observer_r2.py": sha(ROOT / "scripts/eo_ddssm_v1/observer_r2.py"),
            "scripts/eo_ddssm_v1/evaluate_r4.py": sha(ROOT / "scripts/eo_ddssm_v1/evaluate_r4.py"),
            "scripts/eo_ddssm_v1/run_r4.py": sha(ROOT / "scripts/eo_ddssm_v1/run_r4.py"),
        },
        "physical_selected_checkpoints_sha256": {
            u["name"]: sha(r4_mod.FITS_DIR / u["name"] / "selected.pt") for u in phys_units
        },
        "zeroed_channels": ["delta_z_read[5]", "innovation_dynamic/sV[1]", "log1p(E_total)[10]"],
        "views": {
            "source_val_clean": ["init", "selected"],
            "source_val_masked": ["init", "selected"],
            "target_clean": ["selected"],
        },
        "zero_training_updates": True,
    }
    if POSTFIT_LOCK_PATH.exists():
        if read(POSTFIT_LOCK_PATH) != diag_lock:
            raise RuntimeError("Existing R4_POSTFIT_DIAGNOSTIC_LOCK.json mismatch")
    else:
        write(POSTFIT_LOCK_PATH, diag_lock)
    diag_lock_sha = sha(POSTFIT_LOCK_PATH)

    val_packs = {f: r4_mod.load_authenticated_source_role(f, "val", lock) for f in t_r3.FOLDS}
    caches_by_fold = {
        f: {
            "source_val_clean": r1_mod.load_cache(ROOT / lock["static_caches"][f"{f}__val__clean"]["relative_cache_path"]),
            "source_val_masked": r1_mod.load_cache(ROOT / lock["static_caches"][f"{f}__val__masked"]["relative_cache_path"]),
            "target_clean": r1_mod.load_cache(r4_mod.TARGET_CACHE_DIR / f"{f}_test_clean.npz"),
        }
        for f in t_r3.FOLDS
    }

    int_rows: List[Dict[str, Any]] = []
    sens_rows: List[Dict[str, Any]] = []
    scale_out_rows: List[Dict[str, Any]] = []
    unit_cell_int_rows: List[Dict[str, Any]] = []
    receipt_units: Dict[str, Any] = {}

    for u in phys_units:
        name, fold, arm, seed = u["name"], u["fold"], u["arm"], int(u["seed"])
        fold_cal = r1_cal["folds"][fold]

        # 1. Selected checkpoint + state immutability check
        ckpt_path = r4_mod.FITS_DIR / name / "selected.pt"
        ckpt_sha_before = sha(ckpt_path)
        ckpt_obj = torch.load(ckpt_path, map_location=device, weights_only=False)
        sel_model = m_r3.EODDSSMModel(arm, fold_cal, seed=seed).to(device)
        sel_model.load_state_dict(ckpt_obj["model"], strict=True)
        state_sha_before = _state_dict_sha(sel_model)

        # 2. Untrained init control on source_val ONLY (never target)
        init_model = m_r3.EODDSSMModel(arm, fold_cal, seed=seed).to(device)
        init_state_before = _state_dict_sha(init_model)

        unit_rec: Dict[str, Any] = {"ckpt_sha_before": ckpt_sha_before, "state_sha_before": state_sha_before, "views": {}}

        view_specs = (
            ("init", init_model, "source_val_clean", val_packs[fold]),
            ("init", init_model, "source_val_masked", val_packs[fold]),
            ("selected", sel_model, "source_val_clean", val_packs[fold]),
            ("selected", sel_model, "source_val_masked", val_packs[fold]),
            ("selected", sel_model, "target_clean", target_packs[fold]),
        )

        for model_stage, mdl, v_name, pack in view_specs:
            cache = caches_by_fold[fold][v_name]
            pair = _run_paired_postfit_view(mdl, cache, device)

            # Verify replay against official frozen prediction for selected target_clean & source_val_clean
            official_replay_diff = None
            if model_stage == "selected" and v_name == "target_clean":
                official_q = unit_forecasts[(fold, arm, seed)]["prediction_encoded"]
                official_replay_diff = float(np.max(np.abs(pair["q_full"] - official_q)))
                if official_replay_diff > 1e-5:
                    raise RuntimeError(f"Postfit target_clean replay diff {official_replay_diff} > 1e-5 for {name}")
            elif model_stage == "selected" and v_name == "source_val_clean":
                with np.load(r4_mod.FITS_DIR / name / "source_predictions.npz", allow_pickle=False) as sp:
                    official_replay_diff = float(np.max(np.abs(pair["q_full"] - sp["queries"])))
                if official_replay_diff > 1e-5:
                    raise RuntimeError(f"Postfit source_val_clean replay diff {official_replay_diff} > 1e-5 for {name}")

            # Save private paired predictions
            p_out = POSTFIT_DIR / f"{name}__{model_stage}__{v_name}.npz"
            r4_mod._atomic_npz_save(
                p_out,
                ids=pack["ids"],
                q_full=pair["q_full"],
                a_full=pair["a_full"],
                q_zero=pair["q_zero"],
                a_zero=pair["a_zero"],
                q_ctrl=pair["q_ctrl"],
                a_ctrl=pair["a_ctrl"],
            )

            # Raw encoded differences
            dq = pair["q_full"] - pair["q_zero"]
            da = pair["a_full"] - pair["a_zero"]
            dq_ctrl = pair["q_full"] - pair["q_ctrl"]

            # Dense native & certified window scoring for p_full vs p_zero
            dense_full = _dense_native_from_queries(pair["q_full"], pack["query_records"])
            dense_zero = _dense_native_from_queries(pair["q_zero"], pack["query_records"])
            native_y = _native_target(pack["target_encoded"])
            base_m = np.asarray(pack["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)

            cells_full, _ = _independent_cell_metrics(pair["q_full"], pack, scorer.WINDOWS)
            cells_zero, _ = _independent_cell_metrics(pair["q_zero"], pack, scorer.WINDOWS)
            by_wb_full = {(r["window"], r["battery_id"]): r for r in cells_full}
            by_wb_zero = {(r["window"], r["battery_id"]): r for r in cells_zero}

            for win in WINDOWS_ORDER:
                left, right = scorer.WINDOWS[win]
                wm = base_m.copy()
                wm[:, : left - 1] = False
                wm[:, right:] = False
                diff_nat = np.abs(dense_full[wm] - dense_zero[wm]) if wm.any() else np.array([0.0])

                w_keys = [k for k in sorted(by_wb_full.keys()) if k[0] == win]
                d_mape = [by_wb_zero[k]["MAPE"] - by_wb_full[k]["MAPE"] for k in w_keys]
                d_mae = [by_wb_zero[k]["MAE"] - by_wb_full[k]["MAE"] for k in w_keys]
                d_rmse = [by_wb_zero[k]["RMSE"] - by_wb_full[k]["RMSE"] for k in w_keys]
                imp, tie, wor = _diff_counts(d_mape)

                sens_rows.append(
                    {
                        "unit": name,
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "model_stage": model_stage,
                        "view": v_name,
                        "window": win,
                        "cells": len(w_keys),
                        "points": int(wm.sum()),
                        "anchor_encoded_max_abs": float(np.max(np.abs(da))),
                        "anchor_encoded_mean_abs": float(np.mean(np.abs(da))),
                        "query_encoded_max_abs": float(np.max(np.abs(dq))),
                        "query_encoded_mean_abs": float(np.mean(np.abs(dq))),
                        "query_encoded_rms": float(np.sqrt(np.mean(dq * dq))),
                        "dense_native_mean_abs": float(diff_nat.mean()),
                        "dense_native_rms": float(np.sqrt(np.mean(diff_nat * diff_nat))),
                        "dense_native_max_abs": float(diff_nat.max()),
                        "dense_soh_pp_mean_abs": float(100.0 * diff_nat.mean()),
                        "replay_ctrl_query_max_abs": float(np.max(np.abs(dq_ctrl))),
                    }
                )

                if model_stage == "selected":
                    int_rows.append(
                        {
                            "unit": name,
                            "fold": fold,
                            "arm": arm,
                            "seed": seed,
                            "view": v_name,
                            "window": win,
                            "cells": len(w_keys),
                            "points": int(wm.sum()),
                            "MAPE_full": float(np.mean([by_wb_full[k]["MAPE"] for k in w_keys])),
                            "MAPE_zero": float(np.mean([by_wb_zero[k]["MAPE"] for k in w_keys])),
                            "D_MAPE_zero_minus_full": float(np.mean(d_mape)),
                            "MAE_full": float(np.mean([by_wb_full[k]["MAE"] for k in w_keys])),
                            "MAE_zero": float(np.mean([by_wb_zero[k]["MAE"] for k in w_keys])),
                            "D_MAE_zero_minus_full": float(np.mean(d_mae)),
                            "RMSE_full": float(np.mean([by_wb_full[k]["RMSE"] for k in w_keys])),
                            "RMSE_zero": float(np.mean([by_wb_zero[k]["RMSE"] for k in w_keys])),
                            "D_RMSE_zero_minus_full": float(np.mean(d_rmse)),
                            "improved_cells": imp,
                            "tied_cells": tie,
                            "worsened_cells": wor,
                            "replay_control_max_abs_query_diff": pair["invariance"]["replay_control_max_abs_query_diff"],
                        }
                    )
                    for k in w_keys:
                        rf, rz = by_wb_full[k], by_wb_zero[k]
                        unit_cell_int_rows.append(
                            {
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "view": v_name,
                                "window": win,
                                "battery_id": k[1],
                                "points": rf["points"],
                                "MAPE_full": rf["MAPE"],
                                "MAPE_zero": rz["MAPE"],
                                "D_MAPE": rz["MAPE"] - rf["MAPE"],
                                "MAE_full": rf["MAE"],
                                "MAE_zero": rz["MAE"],
                                "D_MAE": rz["MAE"] - rf["MAE"],
                                "RMSE_full": rf["RMSE"],
                                "RMSE_zero": rz["RMSE"],
                                "D_RMSE": rz["RMSE"] - rf["RMSE"],
                            }
                        )

            for sr in pair["scale_rows"]:
                scale_out_rows.append(
                    {"unit": name, "fold": fold, "arm": arm, "seed": seed, "model_stage": model_stage, "view": v_name, **sr}
                )

            unit_rec["views"][f"{model_stage}__{v_name}"] = {
                "cells": int(len(pack["ids"])),
                "wall_sec": round(pair["wall_sec"], 4),
                "invariance": pair["invariance"],
                "official_replay_max_abs_diff": official_replay_diff,
            }

        ckpt_sha_after = sha(ckpt_path)
        state_sha_after = _state_dict_sha(sel_model)
        init_state_after = _state_dict_sha(init_model)
        if ckpt_sha_before != ckpt_sha_after or state_sha_before != state_sha_after or init_state_before != init_state_after:
            raise RuntimeError(f"Model state mutated during zero-update diagnostics for {name}")
        unit_rec["ckpt_sha_after"] = ckpt_sha_after
        unit_rec["state_sha_after"] = state_sha_after
        receipt_units[name] = unit_rec

        del sel_model, init_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Build POSTFIT_FEEDBACK_MACRO.csv (cell 2-seed risk average -> fold -> equal_domain)
    macro_rows: List[Dict[str, Any]] = []
    pair_grp: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in unit_cell_int_rows:
        pair_grp[(r["arm"], r["view"], r["fold"], r["window"], r["battery_id"])].append(r)

    paired_int_cells: List[Dict[str, Any]] = []
    for (arm, view, fold, win, bid), ms in sorted(pair_grp.items()):
        paired_int_cells.append(
            {
                "arm": arm,
                "view": view,
                "fold": fold,
                "window": win,
                "battery_id": bid,
                "points": ms[0]["points"],
                **{k: float(np.mean([m[k] for m in ms])) for k in ("MAPE_full", "MAPE_zero", "D_MAPE", "MAE_full", "MAE_zero", "D_MAE", "RMSE_full", "RMSE_zero", "D_RMSE")},
            }
        )

    for arm, view, win in product(m_r3.PHYSICAL_ARMS, ("source_val_clean", "source_val_masked", "target_clean"), WINDOWS_ORDER):
        f_entries: List[Dict[str, Any]] = []
        for fold in t_r3.FOLDS:
            ms = [r for r in paired_int_cells if r["arm"] == arm and r["view"] == view and r["fold"] == fold and r["window"] == win]
            if not ms:
                continue
            imp, tie, wor = _diff_counts([m["D_MAPE"] for m in ms])
            f_row = {
                "arm": arm,
                "view": view,
                "fold": fold,
                "window": win,
                "cells": len(ms),
                "points": sum(m["points"] for m in ms),
                **{k: float(np.mean([m[k] for m in ms])) for k in ("MAPE_full", "MAPE_zero", "D_MAPE", "MAE_full", "MAE_zero", "D_MAE", "RMSE_full", "RMSE_zero", "D_RMSE")},
                "improved_cells": imp,
                "tied_cells": tie,
                "worsened_cells": wor,
            }
            macro_rows.append(f_row)
            f_entries.append(f_row)
        if len(f_entries) == len(t_r3.FOLDS):
            macro_rows.append(
                {
                    "arm": arm,
                    "view": view,
                    "fold": "equal_domain",
                    "window": win,
                    "cells": sum(fr["cells"] for fr in f_entries),
                    "points": sum(fr["points"] for fr in f_entries),
                    **{k: float(np.mean([fr[k] for fr in f_entries])) for k in ("MAPE_full", "MAPE_zero", "D_MAPE", "MAE_full", "MAE_zero", "D_MAE", "RMSE_full", "RMSE_zero", "D_RMSE")},
                    "improved_cells": sum(fr["improved_cells"] for fr in f_entries),
                    "tied_cells": sum(fr["tied_cells"] for fr in f_entries),
                    "worsened_cells": sum(fr["worsened_cells"] for fr in f_entries),
                }
            )

    p_int_sha = _write_csv(r4_mod.RESULTS_DIR / "POSTFIT_FEEDBACK_INTERVENTION.csv", int_rows)
    p_mac_sha = _write_csv(r4_mod.RESULTS_DIR / "POSTFIT_FEEDBACK_MACRO.csv", macro_rows)
    p_sen_sha = _write_csv(r4_mod.RESULTS_DIR / "POSTFIT_FEEDBACK_SENSITIVITY.csv", sens_rows)
    p_scl_sha = _write_csv(r4_mod.RESULTS_DIR / "POSTFIT_FEATURE_SCALE.csv", scale_out_rows)

    postfit_receipt = {
        "status": "COMPLETE",
        "spec_version": r4_mod.R4_SPEC_VERSION,
        "diagnostic_lock_sha256": diag_lock_sha,
        "lock_sha256": lock_sha,
        "source_seal_sha256": seal_sha,
        "physical_units_covered": len(receipt_units),
        "views_per_unit": ["init__source_val_clean", "init__source_val_masked", "selected__source_val_clean", "selected__source_val_masked", "selected__target_clean"],
        "optimizer_updates": 0,
        "model_weights_mutated": False,
        "units": receipt_units,
        "output_sha256": {
            "POSTFIT_FEEDBACK_INTERVENTION.csv": p_int_sha,
            "POSTFIT_FEEDBACK_MACRO.csv": p_mac_sha,
            "POSTFIT_FEEDBACK_SENSITIVITY.csv": p_sen_sha,
            "POSTFIT_FEATURE_SCALE.csv": p_scl_sha,
        },
    }
    write(r4_mod.RESEARCH_DIR / "R4_POSTFIT_DIAGNOSTIC_RECEIPT.json", postfit_receipt)
    return postfit_receipt


def evaluate_all(*, device_str: str = "cuda:0") -> Dict[str, Any]:
    """Run full post-seal R4 evaluation, independent replay, decision gates, and Section 7.1 diagnostics."""
    if not r4_mod.LOCK_PATH.is_file() or not r4_mod.SEAL_PATH.is_file():
        raise PermissionError("LOCK and SEAL are required before evaluate_r4.")
    lock = read(r4_mod.LOCK_PATH)
    lock_sha = sha(r4_mod.LOCK_PATH)
    r4_mod.verify_lock_integrity(lock, require_all_caches=True)
    source_data.verify_source_seal(r4_mod.SEAL_PATH, r4_mod.LOCK_PATH, r4_mod.FITS_DIR)
    seal_sha = sha(r4_mod.SEAL_PATH)
    gate_doc = read(r4_mod.RESEARCH_DIR / "R4_TARGET_ACCESS_GATE.json")
    if gate_doc.get("status") != "OPENED_AFTER_ALL_16_SOURCE_SEALED" or gate_doc.get("lock_sha256") != lock_sha or gate_doc.get("source_seal_sha256") != seal_sha:
        raise PermissionError("Invalid R4_TARGET_ACCESS_GATE.json")

    scorer = t_r3.load_certified_scorer()
    r1_cal = read(r4_mod.RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json")
    device = torch.device(device_str)
    t_r3.configure_fp32_precision(device)

    target_packs = {
        fold: source_data.load_role(
            fold,
            "test",
            include_physical=False,
            source_seal=r4_mod.SEAL_PATH,
            lock_path=r4_mod.LOCK_PATH,
            fits_dir=r4_mod.FITS_DIR,
        )
        for fold in t_r3.FOLDS
    }

    unit_forecasts: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    all_unit_cells: List[Dict[str, Any]] = []
    replay_units: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []

    for u in lock["units"]:
        name, fold, arm, seed = u["name"], u["fold"], u["arm"], int(u["seed"])
        fit = read(r4_mod.FITS_DIR / name / "fit.json")
        cost_rows.append(
            {
                "unit": name,
                "fold": fold,
                "arm": arm,
                "seed": seed,
                "status": fit["status"],
                "steps": fit["steps"],
                "stop_reason": fit["stop_reason"],
                "best_update": fit["best_update"],
                "best_source_native_point_MAPE": fit["source_native_point_MAPE"],
                "samples": fit["samples"],
                "voltage_targets_seen": fit["voltage_targets_seen"],
                "resume_count": fit.get("resume_count", 0),
                "train_seconds": fit["timing"]["train_seconds"],
                "val_seconds": fit["timing"]["val_seconds"],
                "io_seconds": fit["timing"]["io_seconds"],
                "total_seconds": fit["timing"]["total_seconds"],
                "mean_step_ms": fit["timing"]["mean_step_ms"],
                "median_step_ms": fit["timing"]["median_step_ms"],
                "p90_step_ms": fit["timing"]["p90_step_ms"],
                "peak_allocated_mb": fit["gpu_memory"]["peak_allocated_mb"],
                "peak_reserved_mb": fit["gpu_memory"]["peak_reserved_mb"],
                "gpu_name": fit["gpu_memory"]["gpu_name"],
            }
        )

        pred_path = r4_mod.PREDICTIONS_DIR / f"{name}.npz"
        if sha(pred_path) != gate_doc["prediction_archives_sha256"][name]:
            raise RuntimeError(f"Prediction archive sha mismatch for {name}")
        with np.load(pred_path, allow_pickle=False) as stored:
            fc = {k: stored[k] for k in stored.files}
        tpack = target_packs[fold]
        if not np.array_equal(fc["ids"], tpack["ids"]) or not np.array_equal(fc["score_mask"], tpack["score_mask"]):
            raise RuntimeError(f"Target support mismatch in prediction archive for {name}")
        unit_forecasts[(fold, arm, seed)] = fc

        # Score with certified scorer + independent cell check
        dense = scorer.dense_from_queries(fc["prediction_encoded"])
        agg_cert, cert_rows = scorer.score(dense, tpack["target_encoded"], tpack["score_mask"], tpack["domains"], tpack["ids"])
        ind_rows, agg_ind = _independent_cell_metrics(fc["prediction_encoded"], tpack, scorer.WINDOWS)

        max_win_diff = 0.0
        for w_name in WINDOWS_ORDER:
            for k in ("MAPE", "MAE", "RMSE", "point_MAPE"):
                d = abs(float(agg_cert[w_name][k]) - float(agg_ind[("ALL", w_name)][k]))
                max_win_diff = max(max_win_diff, d)
        if max_win_diff > REPLAY_TOL:
            raise RuntimeError(f"Independent replay exceeded tolerance {REPLAY_TOL} on {name}: {max_win_diff}")

        replay_units.append(
            {
                "unit": name,
                "full_cells": int(agg_cert["full"]["cells"]),
                "full_points": int(agg_cert["full"]["points"]),
                "tail_cells": int(agg_cert["tail"]["cells"]),
                "tail_points": int(agg_cert["tail"]["points"]),
                "full_MAPE_certified": float(agg_cert["full"]["MAPE"]),
                "max_abs_replay_diff": max_win_diff,
            }
        )

        for r in cert_rows:
            all_unit_cells.append({"arm": arm, "fold": fold, "seed": seed, **r})

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(EVAL_DIR / "CELL_RISKS_PRIVATE.csv", all_unit_cells)

    hier = _aggregate_hierarchy(all_unit_cells)
    comp_rows, fact_rows, nt_rows = _build_comparisons_and_factorial(all_unit_cells, hier["paired_cells"])
    anchor_rows = _compute_anchor_and_change(unit_forecasts, target_packs, scorer)
    obs_diag_rows = _collect_observer_and_cross_diagnostics(lock, r1_cal, device)
    ext_rows = _build_external_baseline_match()
    decision_doc = _compute_decision(comp_rows)
    source_audit = read(r4_mod.RESEARCH_DIR / "R4_SOURCE_EXECUTION_AUDIT.json")

    output_shas = {
        "EQUAL_DOMAIN_METRICS.csv": _write_csv(r4_mod.RESULTS_DIR / "EQUAL_DOMAIN_METRICS.csv", hier["EQUAL_DOMAIN_METRICS"]),
        "DOMAIN_METRICS.csv": _write_csv(r4_mod.RESULTS_DIR / "DOMAIN_METRICS.csv", hier["DOMAIN_METRICS"]),
        "DOMAIN_SEED_METRICS.csv": _write_csv(r4_mod.RESULTS_DIR / "DOMAIN_SEED_METRICS.csv", hier["DOMAIN_SEED_METRICS"]),
        "CELL_MACRO_METRICS.csv": _write_csv(r4_mod.RESULTS_DIR / "CELL_MACRO_METRICS.csv", hier["CELL_MACRO_METRICS"]),
        "CANDIDATE_COMPARISONS.csv": _write_csv(r4_mod.RESULTS_DIR / "CANDIDATE_COMPARISONS.csv", comp_rows),
        "FACTORIAL_EFFECTS.csv": _write_csv(r4_mod.RESULTS_DIR / "FACTORIAL_EFFECTS.csv", fact_rows),
        "SAME_CELL_NEAR_TAIL.csv": _write_csv(r4_mod.RESULTS_DIR / "SAME_CELL_NEAR_TAIL.csv", nt_rows),
        "ANCHOR_AND_CHANGE_DOMAIN.csv": _write_csv(r4_mod.RESULTS_DIR / "ANCHOR_AND_CHANGE_DOMAIN.csv", anchor_rows),
        "OBSERVER_DIAGNOSTICS.csv": _write_csv(r4_mod.RESULTS_DIR / "OBSERVER_DIAGNOSTICS.csv", obs_diag_rows),
        "TRAINING_COST.csv": _write_csv(r4_mod.RESULTS_DIR / "TRAINING_COST.csv", cost_rows),
        "EXTERNAL_BASELINE_MATCH.csv": _write_csv(r4_mod.RESULTS_DIR / "EXTERNAL_BASELINE_MATCH.csv", ext_rows),
    }

    replay_doc = {
        "status": "VERIFIED",
        "spec_version": r4_mod.R4_SPEC_VERSION,
        "lock_sha256": lock_sha,
        "source_seal_sha256": seal_sha,
        "historical_scorer_sha256": sha(Path(scorer.__file__)),
        "source_units_replayed": len(source_audit["units"]),
        "source_max_abs_replay_diff": max(r["independent_replay_abs_diff"] for r in source_audit["units"]),
        "source_units": [
            {
                "unit": r["name"],
                "best_update": r["best_update"],
                "steps": r["steps"],
                "source_native_point_MAPE": r["source_native_point_MAPE"],
                "abs_replay_diff": r["independent_replay_abs_diff"],
            }
            for r in source_audit["units"]
        ],
        "units_replayed": len(replay_units),
        "max_abs_replay_diff": max(r["max_abs_replay_diff"] for r in replay_units),
        "tolerance": REPLAY_TOL,
        "target_optimizer_updates": 0,
        "units": replay_units,
    }
    write(r4_mod.RESEARCH_DIR / "R4_INDEPENDENT_SCORE_REPLAY.json", replay_doc)
    write(r4_mod.RESEARCH_DIR / "R4_DECISION.json", decision_doc)

    # Part B: Section 7.1 Post-fit closed-loop path intervention & feature-scale diagnostics
    postfit_doc = run_postfit_diagnostics(
        lock, lock_sha, seal_sha, r1_cal, target_packs, unit_forecasts, scorer, device
    )
    output_shas.update(postfit_doc["output_sha256"])

    scoring_receipt = {
        "status": "COMPLETE",
        "spec_version": r4_mod.R4_SPEC_VERSION,
        "lock_sha256": lock_sha,
        "source_seal_sha256": seal_sha,
        "decision": decision_doc["decision"],
        "postfit_diagnostics_status": postfit_doc["status"],
        "output_sha256": output_shas,
    }
    write(r4_mod.RESULTS_DIR / "SCORING_RECEIPT.json", scoring_receipt)
    print(
        json.dumps(
            {
                "phase": "evaluate_r4",
                "status": "COMPLETE",
                "decision": decision_doc["decision"],
                "postfit_status": postfit_doc["status"],
                "max_replay_diff": replay_doc["max_abs_replay_diff"],
            }
        ),
        flush=True,
    )
    return scoring_receipt


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    evaluate_all(device_str=args.device)


if __name__ == "__main__":
    main()
