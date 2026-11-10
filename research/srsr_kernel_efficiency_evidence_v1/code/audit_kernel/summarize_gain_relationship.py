"""Within-domain, seed-repeated association of real local kernels with gain.

Input JSON rows contain one battery-fold-seed-role observation with the fields
battery_hash, fold, domain, seed, role, reference_valid, baseline_kernel_sensitivity,
baseline_MAPE, sr111_MAPE. Hashes must be stable across overlapping source folds.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def association(rows):
    values = np.asarray([
        (row["baseline_kernel_sensitivity"], row["baseline_MAPE"] - row["sr111_MAPE"])
        for row in rows
    ], dtype=np.float64)
    valid = np.isfinite(values).all(-1)
    values = values[valid]
    result = {"battery_observations": len(values), "rho": None, "p_descriptive": None}
    if len(values) < 5 or np.ptp(values[:, 0]) <= 1e-12 or np.ptp(values[:, 1]) <= 1e-12:
        result["status"] = "INSUFFICIENT_SUPPORT_OR_VARIATION"
        return result
    rho, p = spearmanr(values[:, 0], values[:, 1])
    result.update(status="DESCRIPTIVE", rho=float(rho), p_descriptive=float(p))
    return result


def summarize(rows, bootstrap_replicates=10000, seed=20261110):
    groups = defaultdict(list)
    valid = []
    for row in rows:
        if row["reference_valid"]:
            valid.append(row)
            groups[(row["role"], row["fold"], row["domain"], int(row["seed"]))].append(row)
    grouped = [dict(role=key[0], fold=key[1], domain=key[2], seed=key[3], **association(values)) for key, values in sorted(groups.items())]
    # Average seeds for the same observed battery-fold-role, retaining folds.
    pairs = defaultdict(list)
    for row in valid:
        pairs[(row["role"], row["fold"], row["domain"], row["battery_hash"])].append(row)
    averaged = []
    for key, values in pairs.items():
        averaged.append(dict(
            role=key[0], fold=key[1], domain=key[2], battery_hash=key[3],
            baseline_kernel_sensitivity=float(np.mean([r["baseline_kernel_sensitivity"] for r in values])),
            baseline_MAPE=float(np.mean([r["baseline_MAPE"] for r in values])),
            sr111_MAPE=float(np.mean([r["sr111_MAPE"] for r in values])),
            seed_count=len(values),
        ))
    per_fold = defaultdict(list)
    for row in averaged:
        per_fold[(row["role"], row["fold"], row["domain"])].append(row)
    seed_averaged = [dict(role=key[0], fold=key[1], domain=key[2], **association(values)) for key, values in sorted(per_fold.items())]
    # Battery-level bootstrap weights shared across all appearances and seeds.
    # Each replicate aggregates valid fold-specific Spearman coefficients equally.
    rng = np.random.default_rng(seed)
    bootstrap = {}
    for role in sorted({r["role"] for r in averaged}):
        role_rows = [r for r in averaged if r["role"] == role]
        ids = sorted({r["battery_hash"] for r in role_rows})
        by_id = defaultdict(list)
        for row in role_rows:
            by_id[row["battery_hash"]].append(row)
        estimates = []
        for _ in range(bootstrap_replicates):
            sample = rng.choice(ids, len(ids), replace=True)
            folds = defaultdict(list)
            for identifier in sample:
                for row in by_id[identifier]:
                    folds[(row["fold"], row["domain"])].append(row)
            correlations = [association(values)["rho"] for values in folds.values()]
            correlations = [value for value in correlations if value is not None]
            if correlations:
                estimates.append(float(np.mean(correlations)))
        observed = [row["rho"] for row in seed_averaged if row["role"] == role and row["rho"] is not None]
        bootstrap[role] = {
            "statistic": "equal-context mean within-domain Spearman rho after battery-seed averaging; context=fold/domain",
            "estimate": float(np.mean(observed)) if observed else None,
            "conditional_95_interval": np.quantile(estimates, [0.025, 0.975]).tolist() if estimates else None,
            "bootstrap_replicates": bootstrap_replicates,
            "valid_replicates": len(estimates),
            "resampling_unit": "unique battery, shared multiplicity across repeated source-fold appearances",
            "distinct_batteries": len(ids),
            "battery_fold_appearances": len(role_rows),
        }
    replication = []
    for role, fold, domain in sorted(per_fold):
        observations = [r for r in grouped if r["role"] == role and r["fold"] == fold and r["domain"] == domain and r["rho"] is not None]
        positive = sum(r["rho"] > 0 for r in observations)
        negative = sum(r["rho"] < 0 for r in observations)
        replication.append(dict(role=role, fold=fold, domain=domain, supported_seeds=len(observations), positive_seeds=positive, negative_seeds=negative, sign_repeated_across_all_supported_seeds=len(observations) >= 2 and (positive == len(observations) or negative == len(observations))))
    return {
        "status": "DESCRIPTIVE_POSTHOC_ASSOCIATION",
        "new_training_units": 0,
        "predictor": "original PM16 per-battery local-kernel common-scale sensitivity",
        "outcome": "same-battery PM16 MAPE minus SR111 MAPE, positive favors SR111",
        "reference_valid_only": True,
        "source_target_separately": True,
        "seed_rows": grouped,
        "seed_averaged_fold_rows": seed_averaged,
        "seed_sign_replication": replication,
        "battery_cluster_bootstrap": bootstrap,
        "bootstrap_seed": seed,
        "interpretation": "association and repeatability only; scale invariance is structural and does not itself establish predictive gain",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    rows = payload["rows"] if isinstance(payload, dict) else payload
    report = summarize(rows, args.bootstrap_replicates)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
