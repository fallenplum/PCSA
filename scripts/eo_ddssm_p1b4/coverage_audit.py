"""Source-only long-life coverage audit for P1-B4-0.
Never loads target role. Uses authenticated source_data train/val packs only.
"""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np
from scripts.voltage_state_mamba import source_data
from scripts.eo_ddssm_p1b3 import core

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "eo_ddssm_p1b4"
SPLIT_SEED = 20261129
FOLDS = ("ISU_ILCC", "MATR")


def qrow(v):
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    return {f"q{q}": (float(np.percentile(a, q)) if len(a) else None) for q in (50,70,80,90,95,99)}


def lengths(pack):
    m = np.asarray(pack["loss_mask"], dtype=bool)
    idx = np.arange(m.shape[1], dtype=np.int64)[None, :] + 1
    return np.where(m.any(1), np.max(np.where(m, idx, 0), axis=1), 0).astype(np.int64)


def split_indices(pack, fold):
    d = np.asarray(pack["domains"], dtype=str)
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, 0 if fold == "ISU_ILCC" else 1]))
    fit, sel, ev, by = [], [], [], {}
    for dom in sorted(set(d)):
        ix = np.where(d == dom)[0]
        p = rng.permutation(ix)
        n = len(ix)
        n_eval = max(1, int(round(0.20*n))) if n >= 3 else 0
        n_sel = max(1, int(round(0.15*n))) if n >= 3 else (1 if n >= 2 else 0)
        if n_eval + n_sel >= n:
            n_sel = max(0, n - n_eval - 1)
        fs = sorted(p[:n-n_eval-n_sel].tolist())
        ss = sorted(p[n-n_eval-n_sel:n-n_eval].tolist())
        es = sorted(p[n-n_eval:].tolist()) if n_eval else []
        fit.extend(fs); sel.extend(ss); ev.extend(es)
        by[dom] = {"total": n, "fit": len(fs), "select": len(ss), "eval": len(es)}
    return (np.array(sorted(fit), dtype=np.int64), np.array(sorted(sel), dtype=np.int64), np.array(sorted(ev), dtype=np.int64), by)


def support(pack, indices, boundary):
    qm = np.asarray(pack["query_loss_mask"], dtype=bool)[indices]
    qr = np.asarray(pack["query_records"], dtype=np.int64)
    out = qm & (qr[None, :] > int(boundary))
    return int(out.any(1).sum()), int(out.sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cov_rows = []
    split_rows = []
    for fold in FOLDS:
        train = source_data.load_role(fold, "train", include_physical=False)
        val = source_data.load_role(fold, "val", include_physical=False)
        dom = np.asarray(train["domains"], dtype=str)
        train_len = lengths(train)
        fit, sel, ev, by = split_indices(train, fold)
        qrec = np.asarray(train["query_records"], dtype=np.int64)
        qm = np.asarray(train["query_loss_mask"], dtype=bool)
        am = np.asarray(train["anchor_mask"], dtype=bool)
        # Quantile and cut are source-fit-only. 70% is fixed before use of any source-val label.
        cand = core._evaluate_quantile_candidate(70.0, qrec, qm[fit], am[fit], qm[sel])
        boundary = int(cand["strict_rel_outside_min_abs_cycle_at_K100"] - 1)
        split_rows.append({
            "fold": fold, "split_seed": SPLIT_SEED, "fit_fraction": 0.65,
            "select_fraction": 0.15, "eval_fraction": 0.20,
            "fit_cells": len(fit), "select_cells": len(sel), "eval_cells": len(ev),
            "cut_quantile_pct": 70.0, "raw_quantile_cycle": cand["raw_quantile_cycle"],
            "c_cut_abs_cycle": cand["c_cut_abs_cycle"], "strict_outside_min_abs_cycle": boundary + 1,
            "fit_query_points": cand["fit_in_query_points"], "fit_delta100_points": cand["fit_in_delta100_points"],
            "select_query_points": cand["select_in_query_points"],
            "select_strict_out_cells": cand["select_strict_out_cells"],
            "select_strict_out_query_points": cand["select_strict_out_query_points"],
            "eval_strict_out_cells": support(train, ev, boundary)[0],
            "eval_strict_out_query_points": support(train, ev, boundary)[1],
            "eval_strict_domains": sum(int(support(train, ev[dom[ev] == d], boundary)[0] > 0) for d in sorted(set(dom[ev]))),
            "source_val_strict_out_cells": support(val, np.arange(len(val["domains"]), dtype=np.int64), boundary)[0],
            "source_val_strict_out_query_points": support(val, np.arange(len(val["domains"]), dtype=np.int64), boundary)[1],
            "source_val_strict_domains": sum(int(support(val, np.where(np.asarray(val["domains"], dtype=str) == d)[0], boundary)[0] > 0) for d in sorted(set(np.asarray(val["domains"], dtype=str)))),
            "fit_select_eval_disjoint": len(set(fit.tolist()) & set(sel.tolist()) | set(fit.tolist()) & set(ev.tolist()) | set(sel.tolist()) & set(ev.tolist())) == 0,
            "operating_group_count": "NA",
            "operating_group_note": "Authenticated pack exposes source domain only; operating-group metadata unavailable",
            "source_only": True, "target_reads": 0,
        })
        # Per-domain rows for all source roles and internal split subsets.
        # ``train`` is a dict-like pack; use the battery row count from ``dom``,
        # never ``len(train)`` which is the dict key count.
        role_indices = {"train_all": np.arange(len(dom), dtype=np.int64), "fit": fit, "select": sel, "eval": ev}
        for role, ix in role_indices.items():
            for d in sorted(set(dom)):
                di = ix[dom[ix] == d]
                ll = train_len[di]
                sc, sp = support(train, di, boundary)
                row = {"fold": fold, "role": role, "domain": d, "n_batteries": len(di),
                       "operating_group_count": "NA", "operating_group_note": "domain is the only grouping field in authenticated pack",
                       "strict_out_cells": sc, "strict_out_query_points": sp,
                       "strict_boundary_abs_cycle": boundary + 1,
                       "source_only": True, "target_reads": 0}
                row.update(qrow(ll)); row["max_legal_cycle"] = int(ll.max()) if len(ll) else None
                cov_rows.append(row)
        # Source-val is an independently exposed source role, not a blind target.
        vd = np.asarray(val["domains"], dtype=str); vl = lengths(val)
        for d in sorted(set(vd)):
            di = np.where(vd == d)[0]
            sc, sp = support(val, di, boundary)
            row = {"fold": fold, "role": "source_val_exposed", "domain": d, "n_batteries": len(di),
                   "operating_group_count": "NA", "operating_group_note": "domain is the only grouping field in authenticated pack",
                   "strict_out_cells": sc, "strict_out_query_points": sp,
                   "strict_boundary_abs_cycle": boundary + 1,
                   "source_only": True, "target_reads": 0}
            row.update(qrow(vl[di])); row["max_legal_cycle"] = int(vl[di].max()) if len(di) else None
            cov_rows.append(row)
    with (OUT / "P1B4_LONG_LIFE_COVERAGE.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in cov_rows for k in r})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(cov_rows)
    with (OUT / "P1B4_SPLIT_FEASIBILITY.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in split_rows for k in r})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(split_rows)
    summary = {"source_only": True, "target_reads": 0, "split_seed": SPLIT_SEED, "folds": split_rows,
               "note": "No target role loaded. Source-val is historically exposed and not a new blind evaluation."}
    (OUT / "coverage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
