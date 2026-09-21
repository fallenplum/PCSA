from __future__ import annotations

import json

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, read_json, sha256, write_json


def main() -> int:
    pack = read_json(ROOT / "dist/SERVER_PACK_MANIFEST.json")
    archives_ok = all((ROOT / "dist" / name).is_file() and sha256(ROOT / "dist" / name) == record["sha256"] for name, record in pack["archives"].items())
    gates = {
        "dataset_identity_gate": read_json(ROOT / "audit/DATASET_IDENTITY_AUDIT.json")["status"],
        "canonical_corpus_gate": "PASS" if read_json(DATA / "MANIFEST.json")["status"] == "complete" else "FAIL",
        "baseline_dependency_gate": read_json(ROOT / "audit/BASELINE_DATA_DEPENDENCY_AUDIT.json")["status"],
        "paper_repo_gate": "PASS" if (ROOT / "report/PAPER_EXPERIMENT_PLAN_AND_MIGRATION_REPORT.md").is_file() else "FAIL",
        "git_safety_gate": read_json(ROOT / "audit/GIT_SAFETY_AUDIT.json")["status"],
        "server_pack_gate": "PASS" if archives_ok else "FAIL",
        "smoke_test_gate": read_json(ROOT / "audit/SMOKE_TEST_AUDIT.json")["status"],
    }
    ready = all(value == "PASS" for value in gates.values())
    payload = {
        **gates,
        "ready_for_server": ready,
        "status": "READY-FOR-SERVER-FULL-PAPER-MATRIX" if ready else "NOT-READY",
        "server_hardware_gate": "DEFERRED_SERVER_OFFLINE",
        "next_command": "python scripts/audit_server_hardware.py --output audit/SERVER_HARDWARE.json && python scripts/preflight_paper_matrix.py --mode server",
    }
    write_json(ROOT / "results/PROJECT_MIGRATION_DECISION.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())

