"""X4: Conditional Future Ambiguity Audit (CPU nearest-neighbor dispersion proxy).

Strict methodology:
  - Evaluates within same-chemistry & comparable-protocol subgroups across BOTH:
      1. `train -> train` (`same_aging_cond` identical-protocol replicates & `comparable_protocol`)
      2. `val -> train` (`comparable_protocol` queries against full 578-cell train pool)
    (plus diagnostic note on `val -> val` sparsity).
  - Controls for:
      - Measurement noise floor (`sigma_noise_i^2 + sigma_noise_j^2` from prefix second-diffs)
      - Operating protocol differences (C-rate, DoD, temperature, voltage window)
      - Right-censoring (reports uncensored rate & separate `uncensored_only` slice)
      - Common valid future horizon overlap `H_common(i, j)` (`c > 100 & c <= min(eol_i, eol_j)`)
  - Reports effective cell coverage rate AND pair count for EVERY distance bin.
  - Explicit disclaimer: neighbor future dispersion is ONLY an empirical proxy for
    conditional uncertainty, NOT a strict physical irreducible error estimate.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase3x.x3_observation_probe import extract_raw_physical_features_s100, fit_transform_block

OUT_DIR = REPO_ROOT / "reports" / "phase3x"

# Standardized prefix feature distance bins (in RMS sigma units)
PHYS_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("[0.00, 0.35)", 0.00, 0.35),
    ("[0.35, 0.60)", 0.35, 0.60),
    ("[0.60, 0.90)", 0.60, 0.90),
    ("[0.90, 1.30)", 0.90, 1.30),
    ("[1.30, inf)", 1.30, float("inf")),
)

# SOH-only prefix distance bins (in SOH RMSE units)
SOH_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("[0.000, 0.005)", 0.000, 0.005),
    ("[0.005, 0.015)", 0.005, 0.015),
    ("[0.015, 0.030)", 0.015, 0.030),
    ("[0.030, inf)", 0.030, float("inf")),
)

# Horizon buckets matching B1/B3 evaluation
X4_HORIZONS: Tuple[Tuple[str, int, int, int], ...] = (
    ("H1_[1,100]", 1, 100, 20),
    ("H2_[101,500]", 101, 500, 50),
    ("H34_[501,5000]", 501, 5000, 50),
    ("ALL_[1,5000]", 1, 5000, 30),
)


def _extract_cell_descriptors(split_data: Dict[str, Any], raw_meta_split: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build causal subgroup + protocol descriptors for each cell (cycles <= 100 ONLY)."""
    n = len(split_data["file_name"])
    E_arr = split_data["E"][:, :PREFIX_LEN].numpy().astype(np.float64)
    E_m = split_data["E_mask"][:, :PREFIX_LEN].numpy()
    qd = split_data["qd_slot"][:, :PREFIX_LEN].numpy().astype(np.float64)

    out: List[Dict[str, Any]] = []
    for i in range(n):
        c0 = E_arr[i, :, 0][E_m[i, :, 0]]
        c1 = E_arr[i, :, 1][E_m[i, :, 1]]
        c_chg = float(np.median(c0)) if c0.size > 0 else float("nan")
        c_dis = float(np.median(c1)) if c1.size > 0 else float("nan")
        subgroup = (
            raw_meta_split["dataset"][i],
            raw_meta_split["cathode_canon"][i],
            raw_meta_split["anode_canon"][i],
            raw_meta_split["form_factor"][i],
            round(float(raw_meta_split["nom_q_ah"][i]), 2),
            round(float(raw_meta_split["vmin_v"][i]), 2),
            round(float(raw_meta_split["vmax_v"][i]), 2),
        )
        out.append({
            "subgroup": subgroup,
            "dataset": raw_meta_split["dataset"][i],
            "cathode": raw_meta_split["cathode_canon"][i],
            "anode": raw_meta_split["anode_canon"][i],
            "aging_condition_id": int(raw_meta_split["aging_condition_id"][i]),
            "dod": float(raw_meta_split["dod"][i]),
            "c_chg": c_chg,
            "c_dis": c_dis,
            "temp_c": float(raw_meta_split["temp_med_c_le100"][i]),
            "qd_100": qd[i],
            "right_censored": bool(split_data["right_censored"][i].item()),
            "eol": int(split_data["eol_cycle_number"][i].item()),
        })
    return out


def _is_comparable_protocol(a: Dict[str, Any], b: Dict[str, Any], tier: str) -> bool:
    if a["subgroup"] != b["subgroup"]:
        return False
    if tier == "same_aging_cond":
        return a["aging_condition_id"] == b["aging_condition_id"]
    # comparable_protocol: match DoD (within 0.05), charge/discharge C-rate, and temperature (if observed)
    if abs(a["dod"] - b["dod"]) > 0.05:
        return False
    for k in ("c_chg", "c_dis"):
        va, vb = a[k], b[k]
        if math.isfinite(va) and math.isfinite(vb):
            tol = max(0.5, 0.25 * max(va, vb))
            if abs(va - vb) > tol:
                return False
    if math.isfinite(a["temp_c"]) and math.isfinite(b["temp_c"]):
        if abs(a["temp_c"] - b["temp_c"]) > 5.0:
            return False
    return True


def _soh_prefix_rmse(qd_a: np.ndarray, qd_b: np.ndarray) -> float:
    both = np.isfinite(qd_a) & (qd_a > 0) & np.isfinite(qd_b) & (qd_b > 0)
    if int(both.sum()) < 10:
        return float("nan")
    diff = qd_a[both] - qd_b[both]
    return float(math.sqrt(float(np.mean(diff * diff))))


def _build_pair_table(
    q_sp: Dict[str, Any],
    p_sp: Dict[str, Any],
    q_desc: List[Dict[str, Any]],
    p_desc: List[Dict[str, Any]],
    X_q_std: np.ndarray,
    X_p_std: np.ndarray,
    L_q_std: np.ndarray,
    L_p_std: np.ndarray,
    sig_q: np.ndarray,
    sig_p: np.ndarray,
    *,
    tier: str,
    same_pool: bool,
    pool_name: str,
) -> List[Dict[str, Any]]:
    """Build directed (query -> pool) compatible pairs with strictly masked common future horizon metrics."""
    nq = len(q_desc)
    np_len = len(p_desc)
    y_q = q_sp["soh_target"].numpy().astype(np.float64)
    lv_q = q_sp["soh_label_valid"].numpy()
    y_p = p_sp["soh_target"].numpy().astype(np.float64)
    lv_p = p_sp["soh_label_valid"].numpy()

    d_phys_dim = X_q_std.shape[1]
    d_lat_dim = L_q_std.shape[1]
    pairs: List[Dict[str, Any]] = []

    for i in range(nq):
        di = q_desc[i]
        # Skip query cell if c=100 label is missing (needed for exact Delta_i(h) = y(100+h) - y(100))
        if not bool(lv_q[i, PREFIX_LEN - 1]):
            continue
        yi_100 = float(y_q[i, PREFIX_LEN - 1])
        eol_i = di["eol"]

        for j in range(np_len):
            if same_pool and i == j:
                continue
            dj = p_desc[j]
            if not _is_comparable_protocol(di, dj, tier):
                continue
            if not bool(lv_p[j, PREFIX_LEN - 1]):
                continue
            eol_j = dj["eol"]
            c_end = min(eol_i, eol_j)
            if c_end <= PREFIX_LEN + 10:
                continue

            # Strictly common observed future horizon (zero extrapolation beyond min(eol_i, eol_j))
            common_m = lv_q[i, PREFIX_LEN:c_end] & lv_p[j, PREFIX_LEN:c_end]
            h_rel = np.nonzero(common_m)[0] + 1  # 1-based horizon h = c - 100
            if len(h_rel) < 30:
                continue

            yj_100 = float(y_p[j, PREFIX_LEN - 1])
            c_idx = PREFIX_LEN - 1 + h_rel
            yi_f = y_q[i, c_idx]
            yj_f = y_p[j, c_idx]
            del_i = yi_f - yi_100
            del_j = yj_f - yj_100
            diff = del_i - del_j
            abs_diff = np.abs(diff)
            y_mid = np.maximum(0.5 * (yi_f + yj_f), 0.01)

            d_phys = float(math.sqrt(float(np.sum((X_q_std[i] - X_p_std[j]) ** 2)) / max(d_phys_dim, 1)))
            d_lat = float(math.sqrt(float(np.sum((L_q_std[i] - L_p_std[j]) ** 2)) / max(d_lat_dim, 1)))
            d_soh = _soh_prefix_rmse(di["qd_100"], dj["qd_100"])
            var_noise = float(sig_q[i] ** 2 + sig_p[j] ** 2)

            rec: Dict[str, Any] = {
                "pool": pool_name,
                "q_idx": i,
                "p_idx": j,
                "subgroup": str(di["subgroup"]),
                "d_phys": d_phys,
                "d_lat": d_lat,
                "d_soh": d_soh,
                "var_noise_floor": var_noise,
                "both_uncensored": (not di["right_censored"]) and (not dj["right_censored"]),
                "n_common_all": int(len(h_rel)),
                "max_common_h": int(h_rel[-1]),
                "eol_ratio": float(min(eol_i, eol_j)) / float(max(eol_i, eol_j)),
            }

            for hn, lo_h, hi_h, min_pts in X4_HORIZONS:
                hsel = (h_rel >= lo_h) & (h_rel <= hi_h)
                cnt = int(hsel.sum())
                if cnt >= min_pts:
                    mse_proxy = 0.5 * float(np.mean(diff[hsel] ** 2))
                    mape_proxy = 100.0 * float(np.mean(abs_diff[hsel] / y_mid[hsel])) / math.sqrt(2.0)
                    rec[f"{hn}_mse"] = mse_proxy
                    rec[f"{hn}_mse_noise_adj"] = max(0.0, mse_proxy - var_noise)
                    rec[f"{hn}_mape"] = mape_proxy
                    rec[f"{hn}_n"] = cnt
                else:
                    rec[f"{hn}_mse"] = float("nan")
                    rec[f"{hn}_mse_noise_adj"] = float("nan")
                    rec[f"{hn}_mape"] = float("nan")
                    rec[f"{hn}_n"] = 0

            pairs.append(rec)
    return pairs


def _aggregate_bins(
    pairs: List[Dict[str, Any]],
    n_query_total: int,
    pool_name: str,
    dist_key: str,
    bins: Sequence[Tuple[str, float, float]],
    *,
    uncensored_only: bool = False,
) -> List[Dict[str, Any]]:
    sub_pairs = [p for p in pairs if (not uncensored_only or p["both_uncensored"]) and math.isfinite(p[dist_key])]
    by_q: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in sub_pairs:
        by_q[p["q_idx"]].append(p)
    for q in by_q:
        by_q[q].sort(key=lambda r: r[dist_key])

    rows: List[Dict[str, Any]] = []
    slice_tag = "uncensored_only" if uncensored_only else "all_legal"

    # Fixed distance bins
    for bname, lo_d, hi_d in bins:
        bp = [p for p in sub_pairs if lo_d <= p[dist_key] < hi_d]
        rows.append(_summarize_pair_subset(bp, n_query_total, pool_name, slice_tag, dist_key, bname))

    # Top-1 NN & Top-3 NN rows (per query cell)
    nn1 = [lst[0] for lst in by_q.values() if len(lst) >= 1]
    nn3 = [r for lst in by_q.values() for r in lst[:3]]
    rows.append(_summarize_pair_subset(nn1, n_query_total, pool_name, slice_tag, dist_key, "top1_NN"))
    rows.append(_summarize_pair_subset(nn3, n_query_total, pool_name, slice_tag, dist_key, "top3_NN"))
    return rows


def _summarize_pair_subset(
    bp: List[Dict[str, Any]],
    n_query_total: int,
    pool_name: str,
    slice_tag: str,
    dist_key: str,
    bin_label: str,
) -> Dict[str, Any]:
    n_pairs = len(bp)
    q_cov = len(set(p["q_idx"] for p in bp))
    cov_pct = 100.0 * q_cov / max(n_query_total, 1)
    n_sub = len(set(p["subgroup"] for p in bp))

    row: Dict[str, Any] = {
        "pool": pool_name,
        "censoring_slice": slice_tag,
        "distance_metric": dist_key,
        "distance_bin": bin_label,
        "n_query_total": n_query_total,
        "n_query_covered": q_cov,
        "cell_coverage_pct": round(cov_pct, 2),
        "n_pairs": n_pairs,
        "n_subgroups": n_sub,
        "dist_median": round(float(np.median([p[dist_key] for p in bp])), 4) if bp else float("nan"),
        "both_uncensored_pct": round(100.0 * float(np.mean([p["both_uncensored"] for p in bp])), 1) if bp else float("nan"),
        "median_common_h": int(np.median([p["n_common_all"] for p in bp])) if bp else 0,
        "median_eol_ratio": round(float(np.median([p["eol_ratio"] for p in bp])), 3) if bp else float("nan"),
        "noise_floor_var_med": round(float(np.median([p["var_noise_floor"] for p in bp])), 8) if bp else float("nan"),
    }

    for hn, _, _, _ in X4_HORIZONS:
        valid_h = [p for p in bp if math.isfinite(p[f"{hn}_mse"])]
        if valid_h:
            mses = np.array([p[f"{hn}_mse"] for p in valid_h], dtype=np.float64)
            adjs = np.array([p[f"{hn}_mse_noise_adj"] for p in valid_h], dtype=np.float64)
            mapes = np.array([p[f"{hn}_mape"] for p in valid_h], dtype=np.float64)
            row[f"{hn}_pairs"] = len(valid_h)
            row[f"{hn}_cond_rmse"] = round(float(math.sqrt(float(np.mean(mses)))), 5)
            row[f"{hn}_cond_chgmse"] = round(float(np.mean(mses)), 7)
            row[f"{hn}_cond_chgmse_noise_adj"] = round(float(np.mean(adjs)), 7)
            row[f"{hn}_cond_mape_pct"] = round(float(np.mean(mapes)), 4)
            row[f"{hn}_cond_mape_p90_pct"] = round(float(np.quantile(mapes, 0.90)), 4)
        else:
            row[f"{hn}_pairs"] = 0
            row[f"{hn}_cond_rmse"] = float("nan")
            row[f"{hn}_cond_chgmse"] = float("nan")
            row[f"{hn}_cond_chgmse_noise_adj"] = float("nan")
            row[f"{hn}_cond_mape_pct"] = float("nan")
            row[f"{hn}_cond_mape_p90_pct"] = float("nan")
    return row


def run_x4(
    p2b_cpu: Dict[str, Any],
    raw_meta: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run X4 conditional future ambiguity audit across train->train and val->train pools."""
    assert p2b_cpu["test_accessed"] is False
    tr_sp, va_sp = p2b_cpu["train"], p2b_cpu["val"]
    tr_rm, va_rm = raw_meta["train"], raw_meta["val"]

    raw_tr = extract_raw_physical_features_s100(tr_sp, tr_rm)
    raw_va = extract_raw_physical_features_s100(va_sp, va_rm)

    # Drop sparse IR block from pairwise physical distance so LFP MATR vs non-IR datasets stay uniform
    keep_idx = [j for j in range(raw_tr["X_raw"].shape[1]) if j != raw_tr["ir_flag_index"] and j not in set(raw_tr["ir_nonflag_indices"])]
    X_tr_std, X_va_std = fit_transform_block(raw_tr["X_raw"][:, keep_idx], raw_va["X_raw"][:, keep_idx])

    # Average standardized latent distance coordinates across seeds 42 & 2024 (first 128 dims z_p+meta)
    l42_tr = feats_by_seed[42]["train_feat_s100"][:, :128].numpy().astype(np.float64)
    l42_va = feats_by_seed[42]["val_feat"][:, PREFIX_LEN - 1, :128].numpy().astype(np.float64)
    l24_tr = feats_by_seed[2024]["train_feat_s100"][:, :128].numpy().astype(np.float64)
    l24_va = feats_by_seed[2024]["val_feat"][:, PREFIX_LEN - 1, :128].numpy().astype(np.float64)
    L42_tr_s, L42_va_s = fit_transform_block(l42_tr, l42_va)
    L24_tr_s, L24_va_s = fit_transform_block(l24_tr, l24_va)
    L_tr_std = np.concatenate([L42_tr_s, L24_tr_s], axis=1)
    L_va_std = np.concatenate([L42_va_s, L24_va_s], axis=1)

    tr_desc = _extract_cell_descriptors(tr_sp, tr_rm)
    va_desc = _extract_cell_descriptors(va_sp, va_rm)
    sig_tr = raw_tr["sigma_noise_soh"]
    sig_va = raw_va["sigma_noise_soh"]

    p_tr_same = _build_pair_table(
        tr_sp, tr_sp, tr_desc, tr_desc, X_tr_std, X_tr_std, L_tr_std, L_tr_std, sig_tr, sig_tr,
        tier="same_aging_cond", same_pool=True, pool_name="train->train (same_aging_cond)",
    )
    p_tr_comp = _build_pair_table(
        tr_sp, tr_sp, tr_desc, tr_desc, X_tr_std, X_tr_std, L_tr_std, L_tr_std, sig_tr, sig_tr,
        tier="comparable_protocol", same_pool=True, pool_name="train->train (comparable_protocol)",
    )
    p_va_tr = _build_pair_table(
        va_sp, tr_sp, va_desc, tr_desc, X_va_std, X_tr_std, L_va_std, L_tr_std, sig_va, sig_tr,
        tier="comparable_protocol", same_pool=False, pool_name="val->train (comparable_protocol)",
    )
    # Diagnostic only: val -> val sparsity check (93 clusters / 183 cells)
    p_va_va = _build_pair_table(
        va_sp, va_sp, va_desc, va_desc, X_va_std, X_va_std, L_va_std, L_va_std, sig_va, sig_va,
        tier="comparable_protocol", same_pool=True, pool_name="val->val_diag (comparable_protocol)",
    )

    all_rows: List[Dict[str, Any]] = []
    for pname, plist, n_q in (
        ("train->train (same_aging_cond)", p_tr_same, len(tr_desc)),
        ("train->train (comparable_protocol)", p_tr_comp, len(tr_desc)),
        ("val->train (comparable_protocol)", p_va_tr, len(va_desc)),
        ("val->val_diag (comparable_protocol)", p_va_va, len(va_desc)),
    ):
        all_rows.extend(_aggregate_bins(plist, n_q, pname, "d_phys", PHYS_BINS, uncensored_only=False))
        if pname != "val->val_diag (comparable_protocol)":
            all_rows.extend(_aggregate_bins(plist, n_q, pname, "d_phys", PHYS_BINS, uncensored_only=True))
            all_rows.extend(_aggregate_bins(plist, n_q, pname, "d_soh", SOH_BINS, uncensored_only=False))

    # Subgroup summary table
    sub_map: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n_train": 0, "n_val": 0, "p_tr_same": 0, "p_tr_comp": 0, "p_va_tr": 0})
    for d in tr_desc:
        sub_map[str(d["subgroup"])]["n_train"] += 1
    for d in va_desc:
        sub_map[str(d["subgroup"])]["n_val"] += 1
    for p in p_tr_same:
        sub_map[p["subgroup"]]["p_tr_same"] += 1
    for p in p_tr_comp:
        sub_map[p["subgroup"]]["p_tr_comp"] += 1
    for p in p_va_tr:
        sub_map[p["subgroup"]]["p_va_tr"] += 1

    sub_rows = [
        {"subgroup": k, **v}
        for k, v in sorted(sub_map.items(), key=lambda kv: -(kv[1]["n_train"] + kv[1]["n_val"]))
    ]

    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname, rlist in (
        ("x4_neighbor_ambiguity.csv", all_rows),
        ("x4_subgroup_summary.csv", sub_rows),
    ):
        with (dest_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    return {
        "rows": all_rows,
        "subgroup_rows": sub_rows,
        "counts": {
            "p_tr_same": len(p_tr_same),
            "p_tr_comp": len(p_tr_comp),
            "p_va_tr": len(p_va_tr),
            "p_va_va_diag": len(p_va_va),
        },
        "disclaimer": (
            "IMPORTANT: Nearest-neighbor future dispersion reported in X4 is strictly an empirical proxy "
            "for conditional future uncertainty given prefix covariates and comparable operating conditions; "
            "it MUST NOT be interpreted as a strict physical irreducible error bound."
        ),
    }


if __name__ == "__main__":
    from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
    from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    rm = load_or_build_raw_meta_ir_cache(p2b)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    res = run_x4(p2b, rm, feats)
    print("X4 counts:", res["counts"])
    for r in res["rows"]:
        if r["censoring_slice"] == "all_legal" and r["distance_metric"] == "d_phys" and r["distance_bin"] in ("[0.00, 0.35)", "[0.35, 0.60)", "top1_NN"):
            print(r["pool"], r["distance_bin"], f"cov={r['cell_coverage_pct']}% ({r['n_query_covered']}/{r['n_query_total']})", "pairs=", r["n_pairs"], "ALL_mape=", r["ALL_[1,5000]_cond_mape_pct"], "H34_chgmse=", r["H34_[501,5000]_cond_chgmse"])
