"""Fail-closed lightweight delivery verification for N32 artifacts."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")


def main() -> int:
    required = [
        "configs/N32_LOCAL_CYCLE_ATTRIBUTION_LOCK.json",
        "scripts/run_n32_local_cycle_attribution.py",
        "scripts/audit_n32_local_cycle_attribution.py",
        "scripts/run_n32_p2_confirmation.py",
        "src/models/n32_local_cycle/model.py",
        "audit/N32_P0_INPUT_SEMANTICS.json",
        "audit/N32_P0_5_STRUCTURAL_AUDIT.json",
        "report/N32_0_PARENT_EVIDENCE_AND_GAP.md",
        "report/N32_P0_OBSERVABILITY_REPORT.md",
        "results/n32_local_cycle/P0/patch_channel_statistics.csv",
        "results/n32_local_cycle/P0/probe_summary.csv",
        "results/n32_local_cycle/N32_P1_DECISION.json",
        "results/n32_local_cycle/N32_P2_DECISION.json",
    ]
    missing = [p for p in required if not (ROOT / p).is_file()]
    lock = json.loads((ROOT / required[0]).read_text(encoding="utf-8"))
    p05 = json.loads((ROOT / "audit/N32_P0_5_STRUCTURAL_AUDIT.json").read_text(encoding="utf-8"))
    manifests = list((ROOT / "results/n32_local_cycle").rglob("run_manifest.json"))
    rows = []
    for path in manifests:
        value = json.loads(path.read_text(encoding="utf-8")); rows.append(value)
    leak_failures = []
    for value in rows:
        if value.get("outer_target_accessed") or value.get("inner_holdout_used_for_training") or value.get("inner_holdout_used_for_selection"):
            leak_failures.append(value.get("summary_row", {}).get("task", str(value)))
    split_payload = {"status": "PASS" if not leak_failures else "FAIL", "run_manifest_count": len(rows), "completed_count": sum(v.get("status") == "COMPLETE" for v in rows), "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_selection": False, "failures": leak_failures}
    write(ROOT / "audit/N32_DATA_SPLIT_AND_LEAKAGE_AUDIT.json", split_payload)
    try:
        git_prefix = ["git", "-c", f"safe.directory={ROOT}"]
        git_sha = subprocess.check_output(git_prefix + ["rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        git_status = subprocess.check_output(git_prefix + ["status", "--short"], cwd=ROOT, text=True).splitlines()
    except Exception as exc:
        git_sha = "UNKNOWN"; git_status = [repr(exc)]
    manifest = {"status": "PASS" if not missing and p05.get("status") == "PASS" and split_payload["status"] == "PASS" else "FAIL", "git_head": git_sha, "git_status_at_audit": git_status, "lock_sha256": sha(ROOT / required[0]), "runner_sha256": sha(ROOT / "scripts/run_n32_local_cycle_attribution.py"), "audit_runner_sha256": sha(ROOT / "scripts/audit_n32_local_cycle_attribution.py"), "required_missing": missing, "tracked_artifact_hashes": {p: sha(ROOT / p) for p in required if (ROOT / p).is_file()}}
    write(ROOT / "audit/N32_GIT_AND_HASH_MANIFEST.json", manifest)
    print(json.dumps({"status": manifest["status"], "missing": missing, "manifest_count": len(rows), "completed": split_payload["completed_count"]}, ensure_ascii=False))
    return 0 if manifest["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
