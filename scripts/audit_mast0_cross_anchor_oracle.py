"""Audit MAST-0 oracle artifacts and their leakage boundary."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mast0_cross_anchor_oracle"
LOCK = ROOT / "configs" / "MAST0_CROSS_ANCHOR_ORACLE_LOCK.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    decision = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    with (OUT / "identity_rows.csv").open(newline="", encoding="utf-8") as f:
        identity_rows = list(csv.DictReader(f))
    with (OUT / "identity_coverage.csv").open(newline="", encoding="utf-8") as f:
        coverage_rows = list(csv.DictReader(f))
    with (OUT / "basis_rank_summary.csv").open(newline="", encoding="utf-8") as f:
        basis_rows = list(csv.DictReader(f))

    if provenance.get("status") != "COMPLETE":
        errors.append("provenance.status is not COMPLETE")
    if provenance.get("lock_sha256") != sha256(LOCK):
        errors.append("lock hash mismatch")
    if provenance.get("source_train_only") is not True:
        errors.append("source_train_only is not true")
    if provenance.get("training_performed") is not False:
        errors.append("training_performed is not false")
    if provenance.get("outer_test_accessed") is not False:
        errors.append("outer_test_accessed is not false")
    if provenance.get("target_domain_labels_used") is not False:
        errors.append("target_domain_labels_used is not false")
    if decision.get("status") != "MAST0_ORACLE_PASS":
        errors.append("runner decision is not MAST0_ORACLE_PASS")
    if len(identity_rows) == 0 or len(coverage_rows) != 120 or len(basis_rows) != 16:
        errors.append(f"unexpected artifact sizes: identity={len(identity_rows)} coverage={len(coverage_rows)} basis={len(basis_rows)}")

    for row in identity_rows:
        value = float(row["identity_abs_residual"])
        if not math.isfinite(value) or value > 1e-6:
            errors.append(f"identity residual exceeds tolerance for {row['fold']} {row['battery_id']}")
            break
        if row["outer_test_accessed"].lower() != "false":
            errors.append("identity row marks outer test access")
            break
    for row in coverage_rows:
        if int(row["valid_battery_count"]) <= 0:
            errors.append(f"empty coverage cell {row['fold']} {row['K_a']} {row['K_b']} {row['target_cycle']}")
            break
    for row in basis_rows:
        for key in ("rank1_explained_variance", "rank2_explained_variance", "rank4_explained_variance"):
            if row[key] and not math.isfinite(float(row[key])):
                errors.append(f"non-finite basis diagnostic {row['fold']} cutoff={row['cutoff']}")
                break

    payload = {
        "protocol": lock["protocol"],
        "status": "PASS" if not errors else "FAIL",
        "checks": {
            "lock_hash_matches": provenance.get("lock_sha256") == sha256(LOCK),
            "source_train_only": provenance.get("source_train_only") is True,
            "training_not_performed": provenance.get("training_performed") is False,
            "outer_test_not_accessed": provenance.get("outer_test_accessed") is False,
            "target_domain_labels_not_used": provenance.get("target_domain_labels_used") is False,
            "identity_rows": len(identity_rows),
            "coverage_cells": len(coverage_rows),
            "basis_rows": len(basis_rows),
            "identity_residuals_within_tolerance": not any("identity residual" in e for e in errors),
        },
        "errors": errors,
    }
    (OUT / "MAST0_AUDIT.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
