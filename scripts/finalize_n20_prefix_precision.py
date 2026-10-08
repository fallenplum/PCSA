"""Independently reaggregate the completed source-only precision diagnostic."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n20_prefix_precision"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    lock_path = ROOT / "configs/N20_PREFIX_PRECISION_AUDIT_LOCK.json"
    lock = json.loads(lock_path.read_text())
    audit = json.loads((OUT / "AUDIT.json").read_text())
    selected = json.loads((OUT / "SELECTED_SOURCE_TRAIN.json").read_text())
    reconstructed = json.loads((OUT / "RECONSTRUCTION_AUDIT.json").read_text())
    identity = json.loads((OUT / "RAW_CONTENT_IDENTITY.json").read_text())
    completed = json.loads((OUT / "COMPLETION.json").read_text())
    amp = json.loads((OUT / "AMP_DTYPE_AUDIT.json").read_text())
    with (OUT / "per_battery_channel_precision.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    source = ROOT / "cache/fold_corpora" / f"{lock['development_task']['outer_fold']}.npz"
    with np.load(source, allow_pickle=False) as z:
        names, domains, roles = (z[k].astype(str) for k in ("file_name", "canonical_dataset_id", "split"))
    allowed = {n: d for n, d, r in zip(names, domains, roles)
               if r == "train" and d not in tuple(lock["development_task"].values())}
    n = len(selected)
    feature_ids = {r["file_name"] for r in rows}
    selected_ids = {r["file_name"] for r in selected}
    voltage = [r for r in rows if r["channel"] == "voltage" and r["comparison"] == "lag1"]
    threshold = lock["numerical_followup_gate"]["voltage_lag1_relative_rms_error_min"]
    fraction = float(np.mean([bool(r["relative_rms_error"]) and float(r["relative_rms_error"]) >= threshold for r in voltage]))
    grouped = defaultdict(list)
    for row in voltage:
        if row["relative_rms_error"]:
            grouped[row["domain"]].append(float(row["relative_rms_error"]))
    n_domains = sum(float(np.median(values)) >= threshold for values in grouped.values())
    numerical_pass = (fraction >= lock["numerical_followup_gate"]["battery_fraction_above_threshold_min"] and
                      n_domains >= lock["numerical_followup_gate"]["source_domains_with_median_above_threshold_min"])
    reconstruction_pass = all(r["exact_fraction"] >= 0.999 for r in reconstructed)
    decision = "REPAIR_RAW_TO_CANONICAL_PROVENANCE_FIRST" if not reconstruction_pass else (
        "PERMIT_ONE_MATCHED_PRECISION_SCREEN" if numerical_pass else "STOP_PRECISION_SPECIFIC_DEVELOPMENT")
    checks = {
        "completion": completed["status"] == "COMPLETE",
        "runner_hash": audit["script_sha256"] == digest(ROOT / "scripts/audit_n20_prefix_precision.py"),
        "lock_hash": audit["lock_sha256"] == digest(lock_path),
        "loader_hash": audit["loader_sha256"] == digest(ROOT / lock["loader"]),
        "corpus_hash": audit["corpus_sha256"] == digest(source),
        "unique_source_train_batteries": n == len(selected_ids) == lock["expected_batteries"] and
            all(r["role"] == "train" and allowed.get(r["file_name"]) == r["domain"] for r in selected),
        "coverage": len(rows) == n * 3 * 4 and feature_ids == selected_ids and
            len({(r["file_name"], r["channel"], r["comparison"]) for r in rows}) == n * 3 * 4,
        "reconstruction_coverage": len(reconstructed) == n and {r["file_name"] for r in reconstructed} == selected_ids,
        "raw_content_hash_records": len(identity) == n and {r["file_name"] for r in identity} == selected_ids and
            all(len(r["sha256"]) == 64 for r in identity),
        "reaggregate": abs(fraction - audit["voltage_lag1_fraction_above_locked_threshold"]) < 1e-12 and
            n_domains == audit["voltage_lag1_domains_above_locked_threshold"] and
            numerical_pass == audit["numerical_followup_gate_passes"] and reconstruction_pass == audit["reconstruction_gate_passes"],
        "decision": audit["decision"] == completed["decision"] == decision,
        "no_labels_or_validation": not any(audit[k] for k in ("future_labels_accessed", "source_validation_accessed",
                                                             "outer_target_used", "inner_holdout_used")),
        "no_training_claim": completed["trained_models"] == 0 and not audit["forecasting_gain_established"],
    }
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps({"status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks, "limitation": "Reaggregation of recorded diagnostics; does not independently repeat every raw reconstruction."}, indent=2) + "\n")
    if not all(checks.values()):
        raise RuntimeError([k for k, value in checks.items() if not value])
    failed = [r for r in reconstructed if not r["gate_passes"]]
    failures = "\n".join(f"| {r['file_name']} | {r['exact_fraction'] * 100:.4f} | {r['canonical_rms_difference']:.7g} | {r['canonical_max_absolute_difference']:.7g} |" for r in failed)
    median_rows = []
    for channel in ("voltage", "current", "capacity"):
        for comparison in ("lag1", "lag5", "lag20", "cycle100_minus_cycle10"):
            subset = [r for r in rows if r["channel"] == channel and r["comparison"] == comparison]
            relative = [float(r["relative_rms_error"]) for r in subset if r["relative_rms_error"]]
            erased = [float(r["nonzero_erased_fraction"]) for r in subset if r["nonzero_erased_fraction"]]
            median_rows.append(f"| {channel} | {comparison} | {np.median(relative):.6f} | {np.median(erased) * 100:.3f} |")
    medians = "\n".join(median_rows)
    report = f"""# N20 — Source-Train Prefix Precision and Reconstruction Audit

## Scope and rationale

Twenty-three deterministic source-train batteries from eight source domains
of outer-HUST/inner-ISU development task. No forecasting training, future SOH,
EOL, source-validation or held-out-domain feature statistics are used.
Only raw cycles 1–100 enter the fixed existing SOC-aligned curve routine.
A sentinel after cycle100 addresses its length check without passing cycle101.
Raw files have recorded content hashes. Reconstructed arrays are not retained.

The canonical curve cache is float16; [NumPy](https://numpy.org/doc/stable/user/basics.types.html)
documents its 10-bit mantissa. Local CUDA observation also gives float16
outputs at both cycle-encoder convolutions: {amp.get('first_convolution_uses_float16_output')}.
This is consistent with the [official PyTorch autocast reference](https://github.com/pytorch/pytorch/blob/main/docs/source/amp.md).
It does not show that storage or AMP causes any forecasting error.

[Severson et al.](https://doi.org/10.1038/s41560-019-0356-8) provide primary evidence
that early discharge-curve differences can predict cycle life in their LFP
setting. Their task is not this zero-shot full-trajectory benchmark; that
paper supplies a reason to inspect fine differences, not a gain guarantee.

## Recorded numerical diagnostic

These are reconstructed float32 versus its float16 round trip, not a
forecasting score. Relative RMS is difference-rounding RMS divided by
float32 cross-cycle difference RMS. Medians pool the sampled batteries;
full domain results remain in CSV. Current is C-rate; capacity is Ah.

| Channel | Difference | Median relative RMS error | Median nonzero differences erased (%) |
|---|---|---:|---:|
{medians}

Voltage lag1 exceeds the prelocked 0.2 relative-error threshold in
{fraction * 100:.4f}% of batteries (required 60%) and {n_domains} domains
(required 3). The numerical follow-up gate therefore passes: **{numerical_pass}**.
No matched precision training or precision-specific module is authorized by
this result.

## Raw-to-canonical reproduction boundary

The prelocked 99.9% pixel equality gate passes in {n-len(failed)}/{n} batteries.
Below-gate cases are:

| Battery | Exact equality (%) | RMS mismatch across V/I/Q | Max absolute mismatch |
|---|---:|---:|---:|
{failures}

The combined-channel RMS is a provenance diagnostic mixing three units;
it is not a physical error measure or a threshold for forecasting quality.
Until these differences are localized, precision alone cannot explain the
canonical data. The canonical corpus and every historical result remain
unchanged. A separate read-only provenance follow-up is required before any
proposed replacement of inputs.

## Decision and confidence

**{decision}**. Artifact reaggregation passes. Stop precision-specific
architecture development because the numerical gate also fails. Investigate
the reconstruction mismatch separately without training or changing data.

Advantage: directly separates archival rounding from preprocessing drift
and protects existing experiments from an unnoticed input-protocol change.
Risk: only 23 source-train cells, no independent physical measurement ground
truth, and reconstruction differences prevent a precision-only attribution.
Confidence is high in the recorded numerical diagnostic and low in any
claim that it identifies the forecasting bottleneck. No final innovative
architecture has been established.
"""
    (ROOT / "reports/N20_PREFIX_PRECISION_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": "PASS", "batteries": n, "reconstruction_gate": reconstruction_pass,
                      "numerical_gate": bool(numerical_pass), "decision": decision}))


if __name__ == "__main__":
    main()
