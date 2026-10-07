"""Audit the optimal linear state anchor lambda without training."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_saed0 as saed0
import run_saed3r_attribution as parent

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
HORIZONS = (50, 100, 200, 500, 1000)
K = 100
PRIMARY_MIN_N = 10
SENSITIVITY_MIN_N = 3
OUT = ROOT / "results/t0r_state_alignment_lambda"
LOCK = ROOT / "configs/T0R_STATE_ALIGNMENT_LAMBDA_LOCK.json"
PROTOCOL = "T0R_STATE_ALIGNMENT_LAMBDA_AUDIT"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def fit_lambda(domain_means: dict[str, tuple[float, float]], domains: list[str]) -> dict[str, Any]:
    y = np.asarray([domain_means[d][0] for d in domains], dtype=np.float64)
    k = np.asarray([domain_means[d][1] for d in domains], dtype=np.float64)
    y_mean = float(y.mean())
    k_mean = float(k.mean())
    b0 = float(np.mean((y - y_mean) ** 2))
    vk = float(np.mean((k - k_mean) ** 2))
    cov = float(np.mean((y - y_mean) * (k - k_mean)))
    lambda_star = cov / vk if vk > 1e-15 else float("nan")

    def b(lam: float) -> float:
        residual = y - float(lam) * k
        return float(np.mean((residual - residual.mean()) ** 2))

    b1 = b(1.0)
    bstar = b(lambda_star) if np.isfinite(lambda_star) else float("nan")
    return {
        "n_domains": len(domains),
        "domains": ";".join(domains),
        "mu_Y_mean": y_mean,
        "mu_K_mean": k_mean,
        "B_0": b0,
        "V_K": vk,
        "C_YK": cov,
        "lambda_star": safe_float(lambda_star),
        "B_lambda_1": b1,
        "B_lambda_star": safe_float(bstar),
        "contraction_lambda_1": safe_float(1.0 - b1 / b0) if b0 > 1e-15 else None,
        "contraction_lambda_star": safe_float(1.0 - bstar / b0) if b0 > 1e-15 and np.isfinite(bstar) else None,
        "abs_lambda_star_minus_1": safe_float(abs(lambda_star - 1.0)) if np.isfinite(lambda_star) else None,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    per_domain: list[dict[str, Any]] = []
    estimates: list[dict[str, Any]] = []
    fold_counts: list[dict[str, Any]] = []
    for fold in FOLDS:
        corpus, data, split_path, train_idx, _val_idx, _stats, _global = saed0.fold_setup(fold)
        records: list[dict[str, Any]] = []
        for index in train_idx:
            index = int(index)
            domain = str(data["canonical_dataset_id"][index])
            anchor = 0.8 + 0.2 * float(data["soh_input"][index, K - 1])
            for h in HORIZONS:
                position = K + h
                valid = bool(data["trajectory_mask"][index, position]) and np.isfinite(float(data["soh_trajectory"][index, position]))
                if valid:
                    y = 0.8 + 0.2 * float(data["soh_trajectory"][index, position])
                    records.append({"domain": domain, "horizon": h, "Y": y, "K": anchor, "battery_id": str(data["file_name"][index])})
        for h in HORIZONS:
            rows_h = [row for row in records if row["horizon"] == h]
            by_domain: dict[str, list[dict[str, Any]]] = {}
            for row in rows_h:
                by_domain.setdefault(row["domain"], []).append(row)
            primary = sorted(domain for domain, values in by_domain.items() if len(values) >= PRIMARY_MIN_N)
            sensitivity = sorted(domain for domain, values in by_domain.items() if len(values) >= SENSITIVITY_MIN_N)
            fold_counts.append({"fold": fold, "horizon": h, "source_train_count": int(len(train_idx)), "valid_battery_count": len(rows_h), "primary_domain_count": len(primary), "primary_domains": ";".join(primary), "sensitivity_domain_count": len(sensitivity), "sensitivity_domains": ";".join(sensitivity), "outer_test_accessed": False})
            for domain in sorted(by_domain):
                values = by_domain[domain]
                per_domain.append({"fold": fold, "horizon": h, "domain": domain, "valid_battery_count": len(values), "mu_Y": float(np.mean([row["Y"] for row in values])), "mu_K": float(np.mean([row["K"] for row in values])), "primary_eligible": len(values) >= PRIMARY_MIN_N, "sensitivity_eligible": len(values) >= SENSITIVITY_MIN_N, "outer_test_accessed": False})
            for set_name, domains in (("primary_n_ge_10", primary), ("sensitivity_n_ge_3", sensitivity)):
                if len(domains) < 2:
                    continue
                means = {domain: (float(np.mean([row["Y"] for row in by_domain[domain]])), float(np.mean([row["K"] for row in by_domain[domain]]))) for domain in domains}
                estimates.append({"fold": fold, "horizon": h, "domain_set": set_name, **fit_lambda(means, domains), "outer_test_accessed": False})

    primary_rows = [row for row in estimates if row["domain_set"] == "primary_n_ge_10"]
    summary: list[dict[str, Any]] = []
    for h in HORIZONS:
        values = [row for row in primary_rows if int(row["horizon"]) == h and row.get("lambda_star") is not None]
        lambdas = np.asarray([float(row["lambda_star"]) for row in values], dtype=float)
        summary.append({"horizon": h, "fold_count": len(values), "mean_lambda_star": safe_float(lambdas.mean()) if len(lambdas) else None, "median_lambda_star": safe_float(np.median(lambdas)) if len(lambdas) else None, "std_lambda_star": safe_float(lambdas.std()) if len(lambdas) else None, "mean_abs_lambda_star_minus_1": safe_float(np.mean(np.abs(lambdas - 1.0))) if len(lambdas) else None, "folds_with_abs_diff_le_0p1": int(np.sum(np.abs(lambdas - 1.0) <= 0.1)) if len(lambdas) else 0, "mean_B_lambda_1": safe_float(np.mean([float(row["B_lambda_1"]) for row in values])) if values else None, "mean_B_lambda_star": safe_float(np.mean([float(row["B_lambda_star"]) for row in values])) if values else None, "mean_contraction_lambda_1": safe_float(np.mean([float(row["contraction_lambda_1"]) for row in values])) if values else None, "mean_contraction_lambda_star": safe_float(np.mean([float(row["contraction_lambda_star"]) for row in values])) if values else None})

    write_csv(OUT / "per_domain_means.csv", per_domain)
    write_csv(OUT / "lambda_estimates.csv", estimates)
    write_csv(OUT / "horizon_summary.csv", summary)
    write_csv(OUT / "eligibility_counts.csv", fold_counts)
    provenance = {"protocol": PROTOCOL, "lock_sha256": parent.file_sha256(LOCK), "source_only": True, "folds": list(FOLDS), "horizons": list(HORIZONS), "context_cycles": K, "decoded_real_soh": True, "outer_test_accessed": False, "target_domain_labels_used": False, "corpus_and_split_sources": "run_saed0.fold_setup per LODO fold", "status": "COMPLETE"}
    write_json(OUT / "provenance.json", provenance)
    decision = {"protocol": PROTOCOL, "status": "COMPLETE", "primary_domain_minimum": PRIMARY_MIN_N, "key_question": "Is lambda=1 approximately the cross-domain variance-minimizing linear anchor?", "horizon_summary": summary, "interpretation_rule": "report lambda_star directly; no threshold is used to force a positive conclusion", "outer_test_accessed": False, "target_domain_labels_used": False}
    write_json(OUT / "decision.json", decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
