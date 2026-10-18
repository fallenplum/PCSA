"""Serial 24-head run; push each fit and publish a source barrier before inner."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import sys

import torch

import run_n36_frozen_reference_readout as run

BRANCH = "codex/n36-frozen-reference-readout"
REMOTE = "https://github.com/fallenplum/PCSA.git"
STATUS_FILE = run.PUBLIC / "RUN_STATUS.json"


def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=run.ROOT, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def update_status(lock, lock_sha, phase):
    complete, failed, running, assessed = [], [], [], []
    for unit in lock["units"]:
        source, inner = run.public_run(unit) / "source_receipt.json", run.public_run(unit) / "inner_receipt.json"
        if source.exists():
            state = json.loads(source.read_text(encoding="utf-8")).get("status")
            (complete if state == "COMPLETE" else failed if state == "FAILED" else running).append(unit["unit_id"])
        if inner.exists() and json.loads(inner.read_text(encoding="utf-8")).get("status") == "COMPLETE":
            assessed.append(unit["unit_id"])
    content = {"phase": phase, "scope": run.SCOPE, "lock_sha256": lock_sha, "formal_planned": 24,
               "formal_completed": len(complete), "formal_failed": len(failed), "formal_running": len(running),
               "formal_not_started": 24 - len(complete) - len(failed) - len(running),
               "completed_unit_ids": complete, "failed_unit_ids": failed,
               "inner_evaluations_complete": len(assessed), "outer_evaluations": 0,
               "A_checkpoints_reused": 8, "A_new_training_units": 0,
               "debug_optimizer_updates": lock["debug_optimizer_updates"],
               "synthetic_optimizer_updates": lock["synthetic_optimizer_updates"],
               "automatic_fit_retries": 0, "joint_backbone_finetuning": False}
    run.jwrite(STATUS_FILE, content)
    return content


def _strings(value):
    if isinstance(value, dict):
        return [s for item in value.values() for s in _strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return [value] if isinstance(value, str) else []


def validate_public_files(directory):
    old = json.loads((run.ROOT / "configs/N36_LOCK.json").read_text(encoding="utf-8"))
    private_ids = {str(identity) for contract in old["source_contracts"].values()
                   for group in contract["ids"].values() for identity in group}
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".json", ".csv"} or path.stat().st_size > 10 * 1024 * 1024:
            raise RuntimeError("NONAGGREGATE_PUBLIC_ARTIFACT_REFUSED")
        content = path.read_text(encoding="utf-8-sig")
        columns = (csv.DictReader(io.StringIO(content)).fieldnames or []) if path.suffix == ".csv" else []
        if any(c in {"battery_id", "recipient_id", "donor_id"} for c in columns):
            raise RuntimeError("PRIVATE_IDENTIFIER_COLUMN_REFUSED")
        values = (_strings(json.loads(content)) if path.suffix == ".json" else
                  [v for row in csv.DictReader(io.StringIO(content)) for v in row.values()])
        if private_ids.intersection(values) or re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", content):
            raise RuntimeError("PRIVATE_IDENTIFIER_OR_ABSOLUTE_PATH_REFUSED")


def publish(message, *, final=False):
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("WRONG_BRANCH_FOR_FROZEN_READOUT_DELIVERY")
    report = "report/n36_frozen_reference_readout/RESULTS_REPORT.md"
    staged = git("diff", "--cached", "--name-only").splitlines()
    if any(not (p.startswith("results/n36_frozen_reference_readout/") or (final and p == report)) for p in staged):
        raise RuntimeError("UNRELATED_STAGED_FILES_PUBLICATION_REFUSED")
    validate_public_files(run.PUBLIC)
    git("add", "--", "results/n36_frozen_reference_readout")
    if final:
        git("add", "--", report)
    if git("diff", "--cached", "--name-only"):
        git("diff", "--cached", "--check")
        git("commit", "-m", message)
    commit = git("rev-parse", "HEAD")
    git("push", REMOTE, f"HEAD:refs/heads/{BRANCH}")
    if git("ls-remote", REMOTE, f"refs/heads/{BRANCH}").split()[0] != commit:
        raise RuntimeError("REMOTE_PCSA_SHA_MISMATCH")
    print(json.dumps({"published": commit, "message": message}), flush=True)
    return commit


def child(script, *arguments):
    subprocess.run([sys.executable, "-u", str(run.ROOT / "scripts" / script), *arguments], cwd=run.ROOT, check=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    lock, lock_sha = run.verify_lock()
    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain"):
        raise RuntimeError("REQUIRES_CLEAN_FROZEN_DEDICATED_BRANCH")
    device = torch.device(args.device)
    try:
        for position, unit in enumerate(lock["units"], 1):
            receipt = run.public_run(unit) / "source_receipt.json"
            if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "COMPLETE":
                raise RuntimeError("FAILED_OR_INTERRUPTED_FIT_NO_AUTOMATIC_RETRY")
            try:
                run.train_unit(unit, lock, lock_sha, device)
            except Exception:
                update_status(lock, lock_sha, "STOPPED_FORMAL_FAILURE")
                publish(f"N36 frozen readout: retain failed unit and stop at {unit['unit_id']}")
                raise
            run.checked_receipt(unit, lock_sha)
            update_status(lock, lock_sha, "SOURCE_SELECTION")
            publish(f"N36 frozen readout source {position:02d}/24: {unit['unit_id']}")
        run.source_barrier(lock, lock_sha)
        update_status(lock, lock_sha, "ALL_SOURCE_SELECTIONS_COMPLETE_BEFORE_INNER")
        commit = publish("N36 frozen readout: freeze all 24 source selections before inner")
        marker = run.PUBLIC / "SOURCE_BARRIER_PUBLICATION.json"
        if not marker.exists():
            run.jwrite(marker, {"lock_sha256": lock_sha,
                               "barrier_sha256": run.sha(run.PUBLIC / "SOURCE_COMPLETION_BARRIER.json"),
                               "published_commit": commit})
        run.checked_published_barrier(lock, lock_sha)
        publish("N36 frozen readout: retain verified remote source barrier identity")
        child("prepare_n36_frozen_reference_readout.py", "inner-features")
        publish("N36 frozen readout: publish source-bound inner feature manifest")
        for unit in lock["units"]:
            run.evaluate_inner(unit, lock, lock_sha, device)
        update_status(lock, lock_sha, "ALL_INNER_ASSESSMENTS_COMPLETE")
        publish("N36 frozen readout: retain all 24 frozen inner assessments and reused A")
        child("finalize_n36_frozen_reference_readout.py")
        update_status(lock, lock_sha, "COMPLETE_RETROSPECTIVE_ONLY_STOP")
        publish("N36 frozen readout: finalize matched head comparisons and stop", final=True)
    except Exception:
        prior = json.loads(STATUS_FILE.read_text(encoding="utf-8")) if STATUS_FILE.exists() else {}
        if prior.get("phase") != "STOPPED_FORMAL_FAILURE":
            update_status(lock, lock_sha, "STOPPED_FAILURE_OR_PUBLICATION_BLOCK")
        # Publication failure never causes a different remote/account, retries,
        # additional training, or an unrecorded continuation into inner.
        raise


if __name__ == "__main__":
    main()
