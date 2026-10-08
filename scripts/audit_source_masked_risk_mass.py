"""Audit source-domain coefficient mass of the existing masked query loss.

No model is trained, no prediction is evaluated, and no outer-test mask is
indexed. The calculation concerns risk-estimator coefficients, not gradient
magnitudes or a claim that a different loss will improve forecasting.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "source_masked_risk_mass_audit"
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
QUERY_INDICES = np.rint(np.linspace(100, 4999, 128)).astype(np.int64)
BATCH_SIZE = 32
MONTE_CARLO_BATCHES = 20000


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = []
    summaries = []
    for fold in FOLDS:
        with np.load(ROOT / "cache" / "fold_corpora" / f"{fold}.npz", allow_pickle=False) as pack:
            split = pack["split"].astype(str)
            train = np.flatnonzero(split == "train")
            domains = pack["canonical_dataset_id"][train].astype(str)
            # Only source-training masks contribute to this audit.
            masks = pack["trajectory_mask"][train][:, QUERY_INDICES].astype(bool)
        valid_counts = masks.sum(axis=1).astype(float)
        if np.any(valid_counts < 1) or np.any(domains == fold):
            raise RuntimeError(f"invalid source risk support at {fold}")
        names = sorted(set(domains))
        domain_index = np.asarray([names.index(v) for v in domains])
        domain_counts = np.bincount(domain_index, minlength=len(names))
        p_sample = np.full(len(train), 1.0 / len(train))
        p_domain = 1.0 / (len(names) * domain_counts[domain_index])
        for sampling, probs in (("sample_uniform", p_sample), ("domain_uniform", p_domain)):
            rng = np.random.default_rng(20261008)
            draw = rng.choice(len(train), size=(MONTE_CARLO_BATCHES, BATCH_SIZE), replace=True, p=probs)
            sampled_domains = domain_index[draw]
            sampled_valid = valid_counts[draw]
            denom = sampled_valid.sum(axis=1)
            point_mass, battery_mass = [], []
            for d, name in enumerate(names):
                membership = sampled_domains == d
                alpha_point = (membership * sampled_valid).sum(axis=1) / denom
                alpha_battery = membership.mean(axis=1)
                pm, bm = float(alpha_point.mean()), float(alpha_battery.mean())
                nominal = float(domain_counts[d] / len(train)) if sampling == "sample_uniform" else 1.0 / len(names)
                point_mass.append(pm)
                battery_mass.append(bm)
                rows.append({"outer_fold": fold, "sampler": sampling, "domain": name, "source_train_batteries": int(domain_counts[d]),
                             "mean_valid_query_count": float(valid_counts[domain_index == d].mean()),
                             "nominal_sampling_mass": nominal, "point_normalized_loss_coefficient_mass": pm,
                             "per_battery_normalized_loss_coefficient_mass": bm,
                             "point_mass_to_sampling_mass_ratio": pm / nominal,
                             "point_minus_sampling_mass": pm - nominal,
                             "mc_standard_error_point_mass": float(alpha_point.std(ddof=1) / np.sqrt(MONTE_CARLO_BATCHES))})
            summaries.append({"outer_fold": fold, "sampler": sampling, "source_domain_count": len(names),
                              "min_point_to_sampling_mass_ratio": min(r["point_mass_to_sampling_mass_ratio"] for r in rows if r["outer_fold"] == fold and r["sampler"] == sampling),
                              "max_point_to_sampling_mass_ratio": max(r["point_mass_to_sampling_mass_ratio"] for r in rows if r["outer_fold"] == fold and r["sampler"] == sampling),
                              "point_coefficient_mass_sum": float(sum(point_mass)), "battery_coefficient_mass_sum": float(sum(battery_mass))})
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "domain_coefficient_mass.csv", rows)
    write_csv(OUT / "fold_summary.csv", summaries)
    uniform = [r for r in rows if r["sampler"] == "domain_uniform"]
    small = [r for r in uniform if r["domain"] in ("UL_PUR", "CALCE")]
    summary = {"status": "COMPLETE", "source_train_only": True, "outer_target_accessed": False,
               "models_trained": 0, "batch_size": BATCH_SIZE, "monte_carlo_batches": MONTE_CARLO_BATCHES,
               "monte_carlo_note": "with-replacement sampling; exact for a replacement domain sampler, descriptive large-sample approximation for shuffled sample ERM",
               "current_loss": "sum_i sum_q mask_iq * err_iq^2 / sum_i sum_q mask_iq",
               "identity": "current batch loss = sum_i valid_query_count_i / batch_total_valid_queries * per_battery_mean_squared_error_i",
               "domain_uniform_sampling_does_not_make_current_loss_domain_equal": True,
               "domain_uniform_point_mass_to_sampling_ratio_range": [min(r["point_mass_to_sampling_mass_ratio"] for r in uniform), max(r["point_mass_to_sampling_mass_ratio"] for r in uniform)],
               "small_domain_ratios": [{"outer_fold": r["outer_fold"], "domain": r["domain"], "ratio": r["point_mass_to_sampling_mass_ratio"]} for r in small],
               "next_hypothesis": "Compare existing point-normalized loss with per-battery masked MSE under unchanged sample-uniform sampling, architecture and optimizer, using unseen source-internal domains.",
               "limitations": ["Coefficient mass is not gradient norm or causal attribution of error.", "A mismatched risk target is not an implementation bug by itself.", "Per-battery MSE is still different from equal-dataset MAPE; prediction value requires a matched experiment."]}
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
