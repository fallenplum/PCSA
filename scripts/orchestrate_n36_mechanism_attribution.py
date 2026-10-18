"""Serial 32-unit execution with an explicit PCSA push after every source fit.

No automatic failed-fit retries, no outer evaluation, and no second-stage
prefix-causal experiment. This controller is itself part of the frozen lock.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import run_n36_mechanism_attribution as run

BRANCH = "research/n36-mechanism-attribution"
REMOTE = "https://github.com/fallenplum/PCSA.git"
STATUS_FILE = run.PUBLIC / "RUN_STATUS.json"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=run.ROOT, check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout.strip()


def update_status(lock: dict, lock_sha: str, phase: str) -> dict:
    completed, failed, running, evaluated = [], [], [], []
    for unit in lock["units"]:
        source = run.public_run(unit) / "source_receipt.json"
        inner = run.public_run(unit) / "inner_receipt.json"
        if source.exists():
            state = json.loads(source.read_text(encoding="utf-8")).get("status")
            if state == "COMPLETE":
                completed.append(unit["unit_id"])
            elif state == "FAILED":
                failed.append(unit["unit_id"])
            else:
                running.append(unit["unit_id"])
        if inner.exists() and json.loads(inner.read_text(encoding="utf-8")).get("status") == "COMPLETE":
            evaluated.append(unit["unit_id"])
    status = {"phase": phase, "scope": "RETROSPECTIVE_EXISTING_L_ONLY", "lock_sha256": lock_sha,
              "formal_planned": 32, "formal_completed": len(completed),
              "formal_failed": len(failed), "formal_running": len(running),
              "formal_not_started": 32 - len(completed) - len(failed) - len(running),
              "completed_unit_ids": completed, "failed_unit_ids": failed,
              "inner_evaluations_complete": len(evaluated), "outer_evaluations": 0,
              "debug_optimizer_updates": lock["debug_optimizer_updates"],
              "automatic_fit_retries": 0}
    run.jwrite(STATUS_FILE, status)
    return status


def publish(message: str, *, final: bool = False) -> str:
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("WRONG_BRANCH_FOR_PCSA_DELIVERY")
    report = "report/n36_mechanism_attribution/RETROSPECTIVE_REPORT.md"
    changed = git("diff", "--cached", "--name-only").splitlines()
    if any(not (p.startswith("results/n36_mechanism_attribution/") or (final and p == report)) for p in changed):
        raise RuntimeError("UNRELATED_STAGED_FILES_PUBLICATION_REFUSED")
    old = json.loads((run.ROOT / "configs/N36_LOCK.json").read_text(encoding="utf-8"))
    private_ids = {str(identity) for contract in old["source_contracts"].values()
                   for group in contract["ids"].values() for identity in group}

    def string_values(value):
        if isinstance(value, dict):
            return [s for item in value.values() for s in string_values(item)]
        if isinstance(value, list):
            return [s for item in value for s in string_values(item)]
        return [value] if isinstance(value, str) else []
    # Only compact aggregates/receipts created by the frozen code are allowed.
    for path in run.PUBLIC.rglob("*"):
        if path.is_file():
            if path.suffix not in {".json", ".csv"} or path.stat().st_size > 2 * 1024 * 1024:
                raise RuntimeError("NONCOMPACT_PUBLIC_ARTIFACT_REFUSED")
            content = path.read_text(encoding="utf-8-sig")
            bad_header = path.suffix == ".csv" and any(
                name in {"battery_id", "recipient_id", "donor_id"}
                for name in (csv.DictReader(io.StringIO(content)).fieldnames or []))
            values = (string_values(json.loads(content)) if path.suffix == ".json"
                      else [v for row in csv.DictReader(io.StringIO(content)) for v in row.values()])
            if bad_header or private_ids.intersection(values) or re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", content):
                raise RuntimeError("PRIVATE_METADATA_IN_PUBLIC_RECEIPT")
    git("add", "--", "results/n36_mechanism_attribution")
    if final:
        git("add", "--", report)
    if git("diff", "--cached", "--name-only"):
        git("diff", "--cached", "--check")
        git("commit", "-m", message)
    commit = git("rev-parse", "HEAD")
    git("push", REMOTE, f"HEAD:refs/heads/{BRANCH}")
    remote = git("ls-remote", REMOTE, f"refs/heads/{BRANCH}").split()[0]
    if remote != commit:
        raise RuntimeError("REMOTE_PCSA_SHA_MISMATCH")
    print(json.dumps({"published": commit, "message": message}), flush=True)
    return commit


def child(script: str, *arguments: str) -> None:
    subprocess.run([sys.executable, "-u", str(run.ROOT / "scripts" / script), *arguments],
                   cwd=run.ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True,
                        help="explicitly perform the user-authorized PCSA publication")
    args = parser.parse_args()
    lock, lock_sha = run.verify_lock()
    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain"):
        raise RuntimeError("REQUIRES_CLEAN_FROZEN_DEDICATED_BRANCH")
    try:
        for position, unit in enumerate(lock["units"], 1):
            receipt = run.public_run(unit) / "source_receipt.json"
            if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "COMPLETE":
                raise RuntimeError("FAILED_OR_INTERRUPTED_FORMAL_FIT_NO_AUTOMATIC_RETRY")
            try:
                child("run_n36_mechanism_attribution.py", "train", "--unit", unit["unit_id"])
            except Exception:
                update_status(lock, lock_sha, "STOPPED_FORMAL_FAILURE")
                publish(f"N36: retain failed formal receipt and stop at {unit['unit_id']}")
                raise
            run.checked_receipt(unit, lock_sha)
            update_status(lock, lock_sha, "SOURCE_SELECTION")
            publish(f"N36 retrospective source {position:02d}/32: {unit['unit_id']}")
        run.source_barrier(lock, lock_sha)
        update_status(lock, lock_sha, "ALL_SOURCE_SELECTIONS_COMPLETE_BEFORE_INNER")
        publish("N36: freeze all 32 source selections before inner assessment")
        child("run_n36_mechanism_attribution.py", "evaluate", "--all")
        update_status(lock, lock_sha, "ALL_INNER_ASSESSMENTS_COMPLETE")
        publish("N36: retain all 32 frozen retrospective inner assessments")
        child("diagnose_n36_mechanism_correspondence.py")
        child("finalize_n36_mechanism_attribution.py")
        update_status(lock, lock_sha, "COMPLETE_RETROSPECTIVE_ONLY_STOP")
        publish("N36: finalize matched retrospective attribution and frozen delta diagnosis", final=True)
    except Exception:
        previous = json.loads(STATUS_FILE.read_text(encoding="utf-8")) if STATUS_FILE.exists() else {}
        if previous.get("phase") != "STOPPED_FORMAL_FAILURE":
            update_status(lock, lock_sha, "STOPPED_FAILURE_OR_PUBLICATION_BLOCK")
        # Keep completed/failed receipts locally. Do not continue training or
        # retry publication through a different account, remote or directory.
        raise


if __name__ == "__main__":
    main()
