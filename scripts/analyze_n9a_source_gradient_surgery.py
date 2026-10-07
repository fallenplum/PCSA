"""Paired, fail-closed analysis for the completed N9A source-gradient surgery run.

The control is the exact reused H0D0 row from SAED3R's parameter-matched
multi-seed audit.  This script refuses to compare rows unless each N9A
fold/seed is present, COMPLETE, and its initial state hash matches H0D0.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
N9A = ROOT / "results" / "n9a_source_gradient_surgery"
H0_PATH = ROOT / "results" / "saed3r_h1d0_parammatch_multiseed" / "summary_per_cell_fold_seed.csv"
OUT = N9A / "paired_analysis.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mean(xs: list[float]) -> float:
    return float(np.mean(np.asarray(xs, dtype=np.float64)))


def bootstrap_ci(xs: list[float], seed: int = 20261007, n: int = 20_000) -> list[float]:
    arr = np.asarray(xs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    means = arr[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summary(values: list[float]) -> dict[str, object]:
    return {
        "n": len(values),
        "mean_gain_pp": mean(values),
        "std_gain_pp": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "positive_count": int(sum(v > 0 for v in values)),
        "nonnegative_count": int(sum(v >= 0 for v in values)),
        "bootstrap95_ci_pp": bootstrap_ci(values),
    }


def main() -> None:
    completion = json.loads((N9A / "N9A_COMPLETION.json").read_text(encoding="utf-8"))
    if completion.get("status") != "COMPLETE" or completion.get("outer_test_accessed") is not False:
        raise SystemExit("N9A completion gate failed")
    n9a_rows = read_csv(N9A / "summary_per_fold_seed.csv")
    h0_rows = [r for r in read_csv(H0_PATH) if r.get("cell") == "H0D0"]
    key = lambda r: (r["fold"], int(r["seed"]))
    n9a_keys = {(r["fold"], int(r["seed"])) for r in n9a_rows}
    h0 = {key(r): r for r in h0_rows}
    expected = {(f, s) for f in completion["folds"] for s in completion["seeds"]}
    if n9a_keys != expected:
        raise SystemExit(f"N9A pair coverage mismatch: {sorted(n9a_keys ^ expected)}")
    if len(n9a_rows) != 24 or any(r.get("status") != "COMPLETE" for r in n9a_rows):
        raise SystemExit("N9A rows are not 24 COMPLETE fits")
    if set(h0) != expected:
        raise SystemExit(f"H0D0 pair coverage mismatch: {sorted(set(h0) ^ expected)}")

    paired: list[dict[str, object]] = []
    initial_hash_checks: list[dict[str, object]] = []
    for r in n9a_rows:
        k = key(r)
        c0 = h0[k]
        if r["initial_model_state_hash"] != c0["initial_model_state_hash"]:
            raise SystemExit(f"initial state hash mismatch at {k}")
        initial_hash_checks.append({
            "fold": k[0], "seed": k[1],
            "n9a_initial_hash": r["initial_model_state_hash"],
            "h0_initial_hash": c0["initial_model_state_hash"],
            "match": True,
        })
        paired.append({
            "cell": r["cell"], "fold": k[0], "seed": k[1],
            "h0_mape_percent": float(c0["dataset_macro_mape_percent"]),
            "n9a_mape_percent": float(r["dataset_macro_mape_percent"]),
            "gain_pp": float(c0["dataset_macro_mape_percent"]) - float(r["dataset_macro_mape_percent"]),
            "n9a_conflict_fraction": float(r["mean_batch_conflict_fraction"]),
        })

    out_cells: dict[str, object] = {}
    for cell in sorted({str(x["cell"]) for x in paired}):
        rows = [x for x in paired if x["cell"] == cell]
        gains = [float(x["gain_pp"]) for x in rows]
        by_seed = {}
        for seed in sorted({int(x["seed"]) for x in rows}):
            by_seed[str(seed)] = summary([float(x["gain_pp"]) for x in rows if int(x["seed"]) == seed])
        by_fold = {}
        for fold in sorted({str(x["fold"]) for x in rows}):
            by_fold[fold] = summary([float(x["gain_pp"]) for x in rows if str(x["fold"]) == fold])
        out_cells[cell] = {
            "n": len(rows),
            "n9a_mean_mape_percent": mean([float(x["n9a_mape_percent"]) for x in rows]),
            "h0_reused_mean_mape_percent": mean([float(x["h0_mape_percent"]) for x in rows]),
            "paired_gain": summary(gains),
            "mean_batch_conflict_fraction": mean([float(x["n9a_conflict_fraction"]) for x in rows]),
            "by_seed": by_seed,
            "by_fold": by_fold,
        }

    c1 = [float(x["gain_pp"]) for x in paired if x["cell"] == "C1_ENCODER_HISTORY_PCGRAD"]
    c2 = [float(x["gain_pp"]) for x in paired if x["cell"] == "C2_ALL_BLOCK_PCGRAD"]
    c1_c2 = [a - b for a, b in zip(c1, c2)]
    result = {
        "protocol": "N9A source-gradient surgery; H0D0 exact reused control",
        "completion": completion,
        "n9a_summary_sha256": hashlib.sha256((N9A / "summary_per_fold_seed.csv").read_bytes()).hexdigest(),
        "h0_summary_path": str(H0_PATH.relative_to(ROOT)),
        "initial_state_hash_all_24_match": True,
        "initial_state_hash_checks": initial_hash_checks,
        "paired_rows": paired,
        "cells": out_cells,
        "c1_minus_c2_gain_summary": summary(c1_c2),
        "interpretation_gate": {
            "C1_positive_pairs_at_least_9_of_12": int(sum(v > 0 for v in c1)) >= 9,
            "C2_positive_pairs_at_least_9_of_12": int(sum(v > 0 for v in c2)) >= 9,
            "C1_is_preferred_over_C2_by_mean_gain": mean(c1) > mean(c2),
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "cells": out_cells, "c1_minus_c2": result["c1_minus_c2_gain_summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
