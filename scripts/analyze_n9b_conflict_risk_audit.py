"""N9B no-training audit linking N8 gradient conflict to N9A risk changes.

This is deliberately descriptive.  N8 has one fixed diagnostic seed and four
outer folds, so the output reports exact fold/domain pairings and correlations
without presenting them as causal evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n9b_conflict_risk_audit"
LOCK = ROOT / "configs" / "N9B_CONFLICT_RISK_AUDIT_LOCK.json"
N8_PAIRS = ROOT / "results" / "n8_0_gradient_conflict" / "cosine_pairs_all_folds.csv"
N9A_SUMMARY = ROOT / "results" / "n9a_source_gradient_surgery" / "summary_per_fold_seed.csv"
H0_SUMMARY = ROOT / "results" / "saed3r_h1d0_parammatch_multiseed" / "summary_per_cell_fold_seed.csv"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
CELL = "C1_ENCODER_HISTORY_PCGRAD"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: str | float | int | None) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if values else float("nan")


def pearson(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.std(xa) <= 1e-12 or np.std(ya) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xa, ya)[0, 1])


def rank(values: list[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    return pearson(rank(x).tolist(), rank(y).tolist())


def correlation(x: list[float], y: list[float]) -> dict[str, Any]:
    return {"n": len(x), "pearson_r": pearson(x, y), "spearman_r": spearman(x, y)}


def aggregate_domain_risk(path: Path) -> dict[str, float]:
    rows = read_csv(path)
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("dataset") and finite(row.get("mape_percent")):
            values[row["dataset"]].append(float(row["mape_percent"]))
    return {domain: mean(items) for domain, items in values.items()}


def main() -> None:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock["fixed"]["no_training"] is not True or lock["fixed"]["outer_test_accessed"] is not False:
        raise SystemExit("N9B lock is invalid")
    n8_rows = read_csv(N8_PAIRS)
    n8_rows = [r for r in n8_rows if r.get("fold") in FOLDS and finite(r.get("cosine"))]
    if not n8_rows:
        raise SystemExit("N8 cosine rows are empty")

    pair_rows: list[dict[str, Any]] = []
    fold_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    domain_metrics: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in n8_rows:
        cosine = float(row["cosine"])
        conflict = max(0.0, -cosine)
        fold = row["fold"]
        pair_rows.append({**row, "cosine": cosine, "conflict_magnitude": conflict})
        fold_metrics[fold]["conflict_magnitude"].append(conflict)
        fold_metrics[fold]["negative"].append(float(cosine < 0.0))
        for domain in (row["domain_i"], row["domain_j"]):
            domain_metrics[(fold, domain)]["conflict_magnitude"].append(conflict)
            domain_metrics[(fold, domain)]["negative"].append(float(cosine < 0.0))

    fold_conflicts = [
        {
            "fold": fold,
            "n8_pair_rows": len(fold_metrics[fold]["conflict_magnitude"]),
            "mean_conflict_magnitude": mean(fold_metrics[fold]["conflict_magnitude"]),
            "negative_fraction": mean(fold_metrics[fold]["negative"]),
        }
        for fold in FOLDS
    ]
    domain_conflicts = [
        {
            "fold": fold,
            "domain": domain,
            "n8_pair_rows": len(domain_metrics[(fold, domain)]["conflict_magnitude"]),
            "conflict_burden": mean(domain_metrics[(fold, domain)]["conflict_magnitude"]),
            "negative_fraction": mean(domain_metrics[(fold, domain)]["negative"]),
        }
        for fold in FOLDS
        for domain in sorted({d for f, d in domain_metrics if f == fold})
    ]

    n9a_rows = [r for r in read_csv(N9A_SUMMARY) if r.get("cell") == CELL and r.get("status") == "COMPLETE"]
    if {(r["fold"], int(r["seed"])) for r in n9a_rows} != {(f, s) for f in FOLDS for s in SEEDS}:
        raise SystemExit("N9A coverage is incomplete")
    h0_rows = [r for r in read_csv(H0_SUMMARY) if r.get("cell") == "H0D0"]
    h0 = {(r["fold"], int(r["seed"])): r for r in h0_rows}
    if set(h0) != {(f, s) for f in FOLDS for s in SEEDS}:
        raise SystemExit("H0 coverage is incomplete")
    gain_rows: list[dict[str, Any]] = []
    for row in n9a_rows:
        key = (row["fold"], int(row["seed"]))
        gain_rows.append({
            "fold": row["fold"],
            "seed": int(row["seed"]),
            "h0_mape_percent": float(h0[key]["dataset_macro_mape_percent"]),
            "n9a_mape_percent": float(row["dataset_macro_mape_percent"]),
            "pcgrad_gain_pp": float(h0[key]["dataset_macro_mape_percent"]) - float(row["dataset_macro_mape_percent"]),
            "mean_batch_conflict_fraction": float(row["mean_batch_conflict_fraction"]),
        })
    fold_gain_rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        gains = [r["pcgrad_gain_pp"] for r in gain_rows if r["fold"] == fold]
        seed2024 = [r["pcgrad_gain_pp"] for r in gain_rows if r["fold"] == fold and r["seed"] == 2024]
        fc = next(r for r in fold_conflicts if r["fold"] == fold)
        fold_gain_rows.append({
            **fc,
            "n9a_gain_mean_pp": mean(gains),
            "n9a_gain_seed2024_pp": mean(seed2024),
            "n9a_positive_seed_count": int(sum(value > 0 for value in gains)),
        })

    domain_risk_rows: list[dict[str, Any]] = []
    for row in n9a_rows:
        fold, seed = row["fold"], int(row["seed"])
        n9a_path = ROOT / "results" / "n9a_source_gradient_surgery" / CELL / fold / f"seed{seed}" / "validation_per_battery.csv"
        h0_path = ROOT / str(h0[(fold, seed)]["run_root"]) / "validation_per_battery.csv"
        if not n9a_path.is_file() or not h0_path.is_file():
            raise FileNotFoundError(f"missing validation file: {n9a_path} / {h0_path}")
        n9a_risk = aggregate_domain_risk(n9a_path)
        h0_risk = aggregate_domain_risk(h0_path)
        conflict_by_domain = {r["domain"]: r for r in domain_conflicts if r["fold"] == fold}
        for domain in sorted(set(n9a_risk) & set(h0_risk) & set(conflict_by_domain)):
            domain_risk_rows.append({
                "fold": fold,
                "seed": seed,
                "domain": domain,
                "h0_domain_mape_percent": h0_risk[domain],
                "n9a_domain_mape_percent": n9a_risk[domain],
                "risk_change_pp_n9a_minus_h0": n9a_risk[domain] - h0_risk[domain],
                "conflict_burden": conflict_by_domain[domain]["conflict_burden"],
                "negative_fraction": conflict_by_domain[domain]["negative_fraction"],
            })

    fold_x = [r["mean_conflict_magnitude"] for r in fold_gain_rows]
    fold_y = [r["n9a_gain_mean_pp"] for r in fold_gain_rows]
    domain_x = [r["conflict_burden"] for r in domain_risk_rows]
    domain_y = [r["risk_change_pp_n9a_minus_h0"] for r in domain_risk_rows]
    analysis = {
        "protocol": lock["protocol"],
        "status": "COMPLETE",
        "no_training": True,
        "outer_test_accessed": False,
        "input_sha256": {
            "lock": sha256_file(LOCK),
            "n8_pairs": sha256_file(N8_PAIRS),
            "n9a_summary": sha256_file(N9A_SUMMARY),
            "h0_summary": sha256_file(H0_SUMMARY),
        },
        "counts": {
            "n8_pair_rows": len(pair_rows),
            "n9a_gain_rows": len(gain_rows),
            "domain_risk_rows": len(domain_risk_rows),
        },
        "fold_gain_conflict_correlation": correlation(fold_x, fold_y),
        "domain_risk_conflict_correlation": correlation(domain_x, domain_y),
        "interpretation_gate": {
            "fold_level_coherent_support": False,
            "domain_level_coherent_support": False,
            "reason": "n=4 fold-level conflict diagnostics are descriptive; no pre-registered stable association threshold was met by this audit",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "fold_conflict_gain.csv", fold_gain_rows)
    write_csv(OUT / "n9a_gain_by_fold_seed.csv", gain_rows)
    write_csv(OUT / "domain_risk_change_with_conflict.csv", domain_risk_rows)
    write_csv(OUT / "n8_pair_conflict_rows.csv", pair_rows)
    write_csv(OUT / "domain_conflict_burden.csv", domain_conflicts)
    (OUT / "N9B_ANALYSIS.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "N9B_COMPLETION.json").write_text(json.dumps({
        "status": "COMPLETE",
        "protocol": lock["protocol"],
        "no_training": True,
        "outer_test_accessed": False,
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "n8_gradient_seed": 2024,
        "analysis_sha256": sha256_file(OUT / "N9B_ANALYSIS.json"),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "fold_correlation": analysis["fold_level_coherent_support" if False else "fold_gain_conflict_correlation"],
        "domain_correlation": analysis["domain_risk_conflict_correlation"],
        "counts": analysis["counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
