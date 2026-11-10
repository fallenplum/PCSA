"""Bounded post-hoc kernel/gain associations with fast battery-cluster intervals.

Observed context correlations use Spearman ranks. Bootstrap intervals condition
on the original within-context rank values, resample unique batteries with shared
multiplicity across contexts, and recompute weighted Pearson correlations of the
fixed ranks. These are conditional fixed-rank intervals, not reranked bootstrap
Spearman intervals. No model fitting, routing, or threshold selection occurs.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def pearson(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 1e-12 else None


def context_statistics(rows):
    finite = [row for row in rows if all(np.isfinite(row[key]) for key in (
        "baseline_kernel_sensitivity", "baseline_MAPE", "sr111_MAPE"
    ))]
    result = {"battery_observations": len(finite), "rho": None}
    if len(finite) < 5:
        return dict(result, status="INSUFFICIENT_SUPPORT")
    kernel = np.asarray([row["baseline_kernel_sensitivity"] for row in finite])
    baseline = np.asarray([row["baseline_MAPE"] for row in finite])
    gain = baseline - np.asarray([row["sr111_MAPE"] for row in finite])
    kernel_ranks, gain_ranks, baseline_ranks = map(rankdata, (kernel, gain, baseline))
    rho = pearson(kernel_ranks, gain_ranks)
    kernel_baseline = pearson(kernel_ranks, baseline_ranks)
    gain_baseline = pearson(gain_ranks, baseline_ranks)
    partial = None
    if rho is not None and kernel_baseline is not None and gain_baseline is not None:
        denominator = np.sqrt(max(0.0, (1.0 - kernel_baseline ** 2) * (1.0 - gain_baseline ** 2)))
        if denominator > 1e-12:
            partial = float((rho - kernel_baseline * gain_baseline) / denominator)
    result.update(
        status="DESCRIPTIVE" if rho is not None else "NO_WITHIN_CONTEXT_VARIATION",
        rho=rho,
        kernel_vs_baseline_error_rho=kernel_baseline,
        gain_vs_baseline_error_rho=gain_baseline,
        baseline_error_partial_rank_correlation=partial,
        mean_gain_percentage_points=float(gain.mean()),
    )
    return result


def weighted_fixed_rank_correlations(weights, left, right):
    """Each row is one cluster-bootstrap multiplicity vector for this context."""
    total = weights.sum(1)
    safe_total = np.maximum(total, 1.0)
    left_sum = weights @ left
    right_sum = weights @ right
    covariance = weights @ (left * right) - left_sum * right_sum / safe_total
    left_variance = weights @ (left * left) - left_sum ** 2 / safe_total
    right_variance = weights @ (right * right) - right_sum ** 2 / safe_total
    denominator = np.sqrt(np.maximum(left_variance, 0.0) * np.maximum(right_variance, 0.0))
    result = np.full(len(weights), np.nan)
    valid = (total >= 5) & (denominator > 1e-12)
    result[valid] = covariance[valid] / denominator[valid]
    return result


def conditional_intervals(rows, replicates, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for role in sorted({row["role"] for row in rows}):
        role_rows = [row for row in rows if row["role"] == role]
        identifiers = sorted({row["battery_hash"] for row in role_rows})
        index = {identifier: number for number, identifier in enumerate(identifiers)}
        cluster_weights = rng.multinomial(
            len(identifiers), np.full(len(identifiers), 1.0 / len(identifiers)), size=replicates
        )
        contexts = defaultdict(list)
        for row in role_rows:
            contexts[(row["fold"], row["domain"])].append(row)
        correlation_sum = np.zeros(replicates)
        correlation_count = np.zeros(replicates, dtype=int)
        gain_sum = np.zeros(replicates)
        gain_count = np.zeros(replicates, dtype=int)
        observed_rho, observed_gain = [], []
        supported_contexts = 0
        for context_rows in contexts.values():
            baseline = np.asarray([row["baseline_MAPE"] for row in context_rows], dtype=np.float64)
            gain = baseline - np.asarray([row["sr111_MAPE"] for row in context_rows], dtype=np.float64)
            take = [index[row["battery_hash"]] for row in context_rows]
            weights = cluster_weights[:, take].astype(np.float64)
            total = weights.sum(1)
            has_support = total > 0
            gain_values = weights @ gain / np.maximum(total, 1.0)
            gain_sum[has_support] += gain_values[has_support]
            gain_count[has_support] += 1
            observed_gain.append(float(gain.mean()))
            statistics = context_statistics(context_rows)
            if statistics["rho"] is None:
                continue
            supported_contexts += 1
            left = rankdata([row["baseline_kernel_sensitivity"] for row in context_rows])
            right = rankdata(gain)
            correlations = weighted_fixed_rank_correlations(weights, left, right)
            finite = np.isfinite(correlations)
            correlation_sum[finite] += correlations[finite]
            correlation_count[finite] += 1
            observed_rho.append(statistics["rho"])
        valid_rho = correlation_count > 0
        valid_gain = gain_count > 0
        rho_values = correlation_sum[valid_rho] / correlation_count[valid_rho]
        gain_values = gain_sum[valid_gain] / gain_count[valid_gain]
        result[role] = {
            "distinct_batteries": len(identifiers),
            "battery_fold_domain_appearances": len(role_rows),
            "supported_correlation_contexts": supported_contexts,
            "total_contexts": len(contexts),
            "bootstrap_replicates": replicates,
            "resampling_unit": "unique battery, shared count across overlapping source contexts",
            "conditional_fixed_rank_mean_rho": {
                "estimate": float(np.mean(observed_rho)) if observed_rho else None,
                "interval_95": np.quantile(rho_values, [0.025, 0.975]).tolist() if len(rho_values) else None,
                "valid_replicates": int(valid_rho.sum()),
                "rank_policy": "original within-context average-tie ranks kept fixed; weighted means and covariance recomputed",
                "aggregation": "equal fold/domain context mean across supported contexts",
            },
            "context_equal_mean_gain_percentage_points": {
                "estimate": float(np.mean(observed_gain)) if observed_gain else None,
                "interval_95": np.quantile(gain_values, [0.025, 0.975]).tolist() if len(gain_values) else None,
                "valid_replicates": int(valid_gain.sum()),
            },
        }
    return result


def summarize(rows, replicates=10000, seed=20261110):
    valid_rows = [row for row in rows if row["reference_valid"] and all(
        np.isfinite(row[key]) for key in ("baseline_kernel_sensitivity", "baseline_MAPE", "sr111_MAPE")
    )]
    by_seed = defaultdict(list)
    by_battery = defaultdict(list)
    for row in valid_rows:
        by_seed[(row["role"], row["fold"], row["domain"], int(row["seed"]))].append(row)
        by_battery[(row["role"], row["fold"], row["domain"], row["battery_hash"])].append(row)
    seed_rows = [dict(role=key[0], fold=key[1], domain=key[2], seed=key[3], **context_statistics(values))
                 for key, values in sorted(by_seed.items())]
    averaged = []
    for key, values in by_battery.items():
        seeds = [int(value["seed"]) for value in values]
        assert len(set(seeds)) == len(seeds), "DUPLICATE_BATTERY_FOLD_ROLE_SEED"
        averaged.append(dict(
            role=key[0], fold=key[1], domain=key[2], battery_hash=key[3], reference_valid=True,
            baseline_kernel_sensitivity=float(np.mean([value["baseline_kernel_sensitivity"] for value in values])),
            baseline_MAPE=float(np.mean([value["baseline_MAPE"] for value in values])),
            sr111_MAPE=float(np.mean([value["sr111_MAPE"] for value in values])),
            seed_count=len(seeds),
        ))
    contexts = defaultdict(list)
    for row in averaged:
        contexts[(row["role"], row["fold"], row["domain"])].append(row)
    context_rows = [dict(role=key[0], fold=key[1], domain=key[2], **context_statistics(values))
                    for key, values in sorted(contexts.items())]
    repeatability = []
    for role, fold, domain in sorted(contexts):
        supported = [row for row in seed_rows if (row["role"], row["fold"], row["domain"]) ==
                     (role, fold, domain) and row["rho"] is not None]
        positive = sum(row["rho"] > 0 for row in supported)
        negative = sum(row["rho"] < 0 for row in supported)
        repeatability.append(dict(
            role=role, fold=fold, domain=domain, supported_seeds=len(supported),
            positive_seeds=positive, negative_seeds=negative,
            sign_repeats=len(supported) >= 2 and (positive == len(supported) or negative == len(supported)),
        ))
    return {
        "status": "DESCRIPTIVE_POSTHOC_RELATIONSHIP",
        "new_training_units": 0,
        "source_target_separated": True,
        "reference_valid_only": True,
        "minimum_context_support": 5,
        "seed_rows": seed_rows,
        "seed_averaged_context_rows": context_rows,
        "seed_sign_repeatability": repeatability,
        "conditional_intervals": conditional_intervals(averaged, replicates, seed),
        "bootstrap_seed": seed,
        "baseline_error_confound": (
            "Gain equals baseline error minus SR111 error and mechanically includes baseline error. "
            "Kernel sensitivity may also track baseline error or domain difficulty. Report kernel-versus-baseline "
            "error rank correlation and partial rank correlation conditional on baseline error alongside raw rho. "
            "The partial association remains descriptive and does not identify the cause of prediction gains."
        ),
        "interval_scope": (
            "Fixed-rank conditional intervals cover battery resampling for already-fitted models. "
            "They keep the original empirical rank representation and do not rerank bootstrap samples. "
            "They do not include training-search randomness or historical target exposure."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    rows = payload["rows"] if isinstance(payload, dict) else payload
    result = summarize(rows, args.bootstrap_replicates)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
