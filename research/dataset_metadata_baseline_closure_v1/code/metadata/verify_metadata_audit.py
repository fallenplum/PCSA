"""Verify public aggregate consistency and the private exact-cohort join."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    authentication = read_json(root / "COHORT_AUTHENTICATION.json")
    public = read_json(root / "DOMAIN_METADATA_SUMMARY.json")["domains"]
    private = read_json(args.private_root / "CELL_METADATA_PRIVATE.json")["cells"]
    with (root / "FIELD_SOURCE_MISSINGNESS.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        matrix = list(csv.DictReader(stream))
    checks = {}
    checks["frozen_count"] = (
        len(private) == 576 and sum(d["n_cells"] for d in public) == 576
    )
    checks["unique_exact_cell_names"] = len({c["cell_file"] for c in private}) == 576
    checks["matrix_shape"] = len(matrix) == 130 and len(public) == 10
    checks["domain_counts"] = all(
        sum(c["domain"] == d["domain"] for c in private) == d["n_cells"] for d in public
    )
    checks["field_support_sums"] = all(
        info["known"] + info["missing"] == domain["n_cells"]
        for domain in public
        for info in domain["metadata"].values()
    )
    checks["distribution_support_sums"] = all(
        sum(row["n_cells"] for row in info["distribution"]) == info["known"]
        for domain in public
        for info in domain["metadata"].values()
    )
    checks["private_artifact_sha"] = all(
        digest(args.private_root / name) == sha
        for name, sha in authentication["private_outputs"].items()
    )
    checks["missing_is_explicit_null"] = all(
        entry["value"] is None
        for cell in private
        for entry in cell["metadata"].values()
        if entry["status"] == "missing"
    )
    checks["no_false_part_number_for_isu"] = all(
        c["metadata"]["model"]["status"] == "missing"
        for c in private
        if c["domain"] == "ISU_ILCC"
    )
    checks["no_inferred_calce_temperature"] = all(
        c["metadata"]["temperature_setpoint_C"]["status"] == "missing"
        for c in private
        if c["domain"] == "CALCE"
    )
    checks["matr_missing_policy_count"] = (
        sum(
            c["metadata"]["charge_protocol"]["status"] == "missing"
            for c in private
            if c["domain"] == "MATR"
        )
        == 31
    )
    checks["no_unverified_event_mappings"] = all(
        c["metadata"][field]["status"] == "missing"
        for c in private
        for field in (
            "formation_protocol",
            "rpt_event_mapping",
            "raw_cycle_to_processed_mapping",
        )
    )
    public_files = (
        sorted(root.glob("*.json"))
        + sorted(root.glob("*.csv"))
        + sorted(root.glob("*.md"))
    )
    public_files = [p for p in public_files if p.name != "AUDIT_QA.json"]
    checks["public_no_absolute_windows_path"] = all(
        not re.search(r"\b[A-Za-z]:[\\/]", p.read_text(encoding="utf-8-sig"))
        for p in public_files
    )
    checks["public_no_cell_pickle_filename"] = all(
        not re.search(
            r"(?:CALCE|HUST|ISU-ILCC|MATR|MICH|RWTH|SNL|Stanford|Tongji|UL-PUR)_[^\s\"/]*\.pkl",
            p.read_text(encoding="utf-8-sig"),
        )
        for p in public_files
    )
    result = dict(
        status="PASS" if all(checks.values()) else "FAIL",
        checks=checks,
        scope="metadata-only exact-cohort audit; no raw pickle loading or future SOH arrays",
        public_artifact_sha256={p.name: digest(p) for p in public_files},
        training_updates=0,
        raw_pickle_files_deserialized=0,
    )
    (root / "AUDIT_QA.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
