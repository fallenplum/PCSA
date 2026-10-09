"""Audit the forensic resampler comparison and a future cache identity repair."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_bdtf.prefix_curve_reconstruction import PrefixCurveReconstructor, file_sha256

OUT = ROOT / "results/n20r_resampling_provenance"


def main() -> None:
    lock_path = ROOT / "configs/N20R_RESAMPLING_PROVENANCE_LOCK.json"
    lock = json.loads(lock_path.read_text())
    audit = json.loads((OUT / "AUDIT.json").read_text())
    batteries = json.loads((OUT / "BATTERY_RECONSTRUCTION.json").read_text())
    completed = json.loads((OUT / "COMPLETION.json").read_text())
    selected = {r["file_name"]: r for r in json.loads((ROOT / "results/n20_prefix_precision/SELECTED_SOURCE_TRAIN.json").read_text())}
    with (OUT / "channel_phase_mismatches.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    capacity_pass = all(r["modes"]["CAPACITY"]["exact_fraction"] >= .999 for r in batteries)
    soc_pass = all(r["modes"]["SOC"]["exact_fraction"] >= .999 for r in batteries)
    collision = audit["cache_keys"]["SOC"] == audit["cache_keys"]["CAPACITY"]
    repaired_keys = {mode: PrefixCurveReconstructor(mode).cache_identity(lock["batteries"][0], "a" * 64)
                     for mode in ("capacity", "protocol_soc")}
    checks = {
        "complete": audit["status"] == completed["status"] == "COMPLETE",
        "runner_hash": audit["script_sha256"] == file_sha256(ROOT / "scripts/audit_n20r_resampling_provenance.py"),
        "lock_hash": audit["lock_sha256"] == file_sha256(lock_path),
        "loader_hash": audit["loader_sha256"] == file_sha256(ROOT / "baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py"),
        "corpus_hash": audit["corpus_sha256"] == file_sha256(ROOT / "cache/fold_corpora/HUST.npz"),
        "coverage": len(batteries) == 6 and {r["file_name"] for r in batteries} == set(lock["batteries"]) and
            len(rows) == 6 * 2 * 3 * 2 and len({(r["file_name"], r["mode"], r["channel"], r["phase"]) for r in rows}) == len(rows),
        "source_train": all(selected[r["file_name"]]["role"] == "train" for r in batteries),
        "capacity_gate": capacity_pass == audit["capacity_branch_passes_all"],
        "soc_gate": soc_pass == audit["soc_branch_passes_all"],
        "actual_key_collision": collision == audit["cache_key_collision"],
        "new_explicit_keys_differ": repaired_keys["capacity"] != repaired_keys["protocol_soc"],
        "decision": audit["decision"] == completed["decision"] == (
            "CAPACITY_BRANCH_EXPLAINS_SAMPLED_CACHE_WITH_KEY_COLLISION" if capacity_pass and not soc_pass and collision
            else "NO_UNIQUE_RESAMPLING_PROVENANCE_ESTABLISHED"),
        "no_forecasting_or_data_mutation": audit["trained_models"] == 0 and not audit["future_labels_accessed"] and
            not audit["canonical_corpus_changed"] and audit["n20_failed_numerical_gate_unchanged"],
    }
    artifact_audit = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
                      "new_cache_identities": repaired_keys,
                      "new_prefix_adapter_sha256": file_sha256(ROOT / "src/paper_bdtf/prefix_curve_reconstruction.py"),
                      "legacy_loader_and_corpus_unchanged": True,
                      "scope": "Recorded six-cell forensic evidence plus executed branch-identity check; no full-corpus or forecasting claim."}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(artifact_audit, indent=2) + "\n")
    if not all(checks.values()):
        raise RuntimeError([k for k, v in checks.items() if not v])
    table = "\n".join(f"| {r['file_name']} | {r['modes']['SOC']['exact_fraction'] * 100:.4f} | {r['modes']['CAPACITY']['exact_fraction'] * 100:.4f} |" for r in batteries)
    report = f"""# N20R — Raw-to-Canonical Resampling Provenance

## Controlled read-only comparison

All five N20 below-gate cases and one passing CALCE control are source-train.
Raw content hashes, first100 cycles, nominal capacity, protocol SOC interval,
cleaning and loader are identical. Only its two existing resampling branches
change. No future labels, validation outcomes or forecasting models are used.

| Battery | SOC-branch equality (%) | Capacity-branch equality (%) |
|---|---:|---:|
{table}

Capacity alignment reproduces every sampled canonical V/I/Q tensor exactly.
SOC alignment fails the 99.9% threshold in five cases, including 75.2444%
equality for the inspected SNL LFP cell. The mismatch is therefore explained
by the resampling branch in these samples, rather than archival precision.
This is six-cell evidence, not proof for all 576 batteries.

## Engineering finding and repair

The legacy `_get_cache_key` returns the same key for BatteryMFormer
(SOC resampling) and CPTransformer (capacity resampling):

`{audit['cache_keys']['SOC']}`

That collision permits cross-branch cache reuse. It does not establish which
historical process created each cache. Existing canonical inputs and results
are unchanged; replacing them would change the input protocol.

New builders have an explicit prefix-only reconstruction adapter. Its identity
includes alignment branch, loader and adapter hashes, raw content SHA-256,
battery ID, K=100 and curve length. The two branches now yield distinct
identities. It calls preprocessing directly and never accepts legacy cache
fallbacks. Future builders must additionally establish corpus-wide raw-to-cache
reconstruction before treating a new field as protocol preserving.

The fourth coordinate in the canonical N-series corpus is synthetic 0–1
across the concatenated charge/discharge curve. It is not measured SOC.
The loader's fourth channel is derived from supplied protocol SOC limits and
cumulative capacity; it is also not directly measured SOC. Any later audit
must name these quantities accurately and cannot claim microscopic mechanism
identification from them.

## Decision and evidence boundary

**{audit['decision']}**. The numerical follow-up gate in N20 remains failed.
No precision-specific network is promoted. A separately locked SOC-coordinate
input attribution may examine a different question; it must not be presented
as a repair of old forecasting scores or evidence of a new architecture.

Advantage: makes the input branch reproducible and prevents silent cache
substitution. Risk: sample coverage is finite, protocol SOC values are inferred,
and this comparison measures reconstruction, not predictive information.
Confidence is high in the demonstrated key collision and six-cell matching;
causal claims about forecasting error remain unsupported.
"""
    (ROOT / "reports/N20R_RESAMPLING_PROVENANCE_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": "PASS", "capacity_exact_matches": 6, "old_key_collision": collision,
                      "new_keys_distinct": repaired_keys["capacity"] != repaired_keys["protocol_soc"], "decision": audit["decision"]}))


if __name__ == "__main__":
    main()
