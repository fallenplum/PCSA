"""Audit the T0R state-alignment lambda calculation and provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "t0r_state_alignment_lambda"
LOCK = ROOT / "configs" / "T0R_STATE_ALIGNMENT_LAMBDA_LOCK.json"
AUDIT = OUT / "T0R_AUDIT.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def main() -> int:
    errors: list[str] = []
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    decision = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))

    if provenance.get("status") != "COMPLETE":
        errors.append("provenance.status is not COMPLETE")
    if not provenance.get("source_only"):
        errors.append("source_only is not true")
    if provenance.get("outer_test_accessed") is not False:
        errors.append("outer_test_accessed is not false")
    if provenance.get("target_domain_labels_used") is not False:
        errors.append("target_domain_labels_used is not false")
    if provenance.get("lock_sha256") != sha256(LOCK):
        errors.append("lock_sha256 does not match the committed lock file")
    if decision.get("status") != "COMPLETE":
        errors.append("decision.status is not COMPLETE")

    with (OUT / "lambda_estimates.csv").open(newline="", encoding="utf-8") as fobj:
        rows = list(csv.DictReader(fobj))
    primary = [r for r in rows if r["domain_set"] == "primary_n_ge_10"]
    sensitivity = [r for r in rows if r["domain_set"] == "sensitivity_n_ge_3"]
    if not primary:
        errors.append("no primary lambda estimates")
    if not sensitivity:
        errors.append("no sensitivity lambda estimates")

    # The first four horizons are expected to have all four LODO folds in the
    # primary analysis. At 1000 cycles, the lock permits reduced eligibility.
    for horizon in (50, 100, 200, 500):
        n = sum(int(r["horizon"]) == horizon for r in primary)
        if n != 4:
            errors.append(f"primary horizon {horizon} has {n} folds, expected 4")
    if sum(int(r["horizon"]) == 1000 for r in primary) < 2:
        errors.append("horizon 1000 has fewer than two primary folds")

    for row in rows:
        if row["outer_test_accessed"].lower() != "false":
            errors.append(f"outer_test_accessed=true in {row['fold']} h={row['horizon']}")
        vals = [f(row, k) for k in ("B_0", "V_K", "C_YK", "lambda_star", "B_lambda_1", "B_lambda_star")]
        if not all(math.isfinite(v) for v in vals):
            errors.append(f"non-finite estimate in {row['fold']} h={row['horizon']} {row['domain_set']}")
        if f(row, "B_lambda_star") > f(row, "B_lambda_1") + 1e-12:
            errors.append(f"B_lambda_star > B_lambda_1 in {row['fold']} h={row['horizon']} {row['domain_set']}")
        # Recompute the two reported variances from the reported moments.
        b1 = f(row, "B_0") + f(row, "V_K") - 2.0 * f(row, "C_YK")
        if abs(b1 - f(row, "B_lambda_1")) > 1e-10:
            errors.append(f"B_lambda_1 formula mismatch in {row['fold']} h={row['horizon']} {row['domain_set']}")

    status = "PASS" if not errors else "FAIL"
    payload = {
        "protocol": lock["protocol"],
        "status": status,
        "checks": {
            "lock_hash_matches": provenance.get("lock_sha256") == sha256(LOCK),
            "source_only": provenance.get("source_only") is True,
            "outer_test_accessed": provenance.get("outer_test_accessed") is False,
            "target_domain_labels_used": provenance.get("target_domain_labels_used") is False,
            "primary_rows": len(primary),
            "sensitivity_rows": len(sensitivity),
            "first_four_horizons_have_four_primary_folds": all(
                sum(int(r["horizon"]) == h for r in primary) == 4 for h in (50, 100, 200, 500)
            ),
            "horizon_1000_has_at_least_two_primary_folds": sum(int(r["horizon"]) == 1000 for r in primary) >= 2,
            "finite_and_formula_consistent": not any("non-finite" in e or "formula mismatch" in e or "B_lambda_star >" in e for e in errors),
        },
        "errors": errors,
    }
    AUDIT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
