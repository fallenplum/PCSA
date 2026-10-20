"""Run the frozen source-only matrix serially; publish every completed unit."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess

# These must be set before importing NumPy/PyTorch through the runner.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import torch
import run_autonomous_capacity_baselines as run

BRANCH = "codex/autonomous-research-20261020"
REMOTE = "https://github.com/fallenplum/PCSA.git"
STATUS_FILE = run.PUBLIC / "RUN_STATUS.json"


def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=run.ROOT, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def _strings(value):
    if isinstance(value, dict):
        return [item for child in value.values() for item in _strings(child)]
    if isinstance(value, list):
        return [item for child in value for item in _strings(child)]
    return [value] if isinstance(value, str) else []


def private_identifiers(lock, data_root):
    identifiers = set()
    for task in run.TASKS:
        entry = run.task_entry(lock, task)
        for role in ("train", "val"):
            path = run.source_path(data_root, task, role, entry)
            if run.sha(path) != entry[role]["sha256"]:
                raise RuntimeError("SOURCE_IDENTITY_CHANGED_BEFORE_PUBLICATION")
            # Publication filtering reads identities only, never RAW or target arrays.
            with run.np.load(path, allow_pickle=False) as archive:
                identifiers.update(archive["ids"].astype(str).tolist())
    return identifiers


def validate_public_files(directory, identifiers):
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".json", ".csv"} or path.stat().st_size > 15 * 1024 * 1024:
            raise RuntimeError("PRIVATE_OR_NONAGGREGATE_PUBLIC_FILE_REFUSED")
        text = path.read_text(encoding="utf-8-sig")
        if re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text):
            raise RuntimeError("PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_ARTIFACT")
        if path.suffix == ".json":
            parsed = json.loads(text)
            values = _strings(parsed)
            def keys(value):
                if isinstance(value, dict):
                    return set(value) | {key for child in value.values() for key in keys(child)}
                if isinstance(value, list):
                    return {key for child in value for key in keys(child)}
                return set()
            forbidden = {"ids", "battery_id", "recipient_id", "donor_id", "target", "prediction",
                         "model_state", "optimizer_state", "soh_std", "soh_mean", "raw_mean", "raw_std"}
            if keys(parsed).intersection(forbidden):
                raise RuntimeError("PRIVATE_PUBLIC_JSON_KEY_REFUSED")
        else:
            table = csv.DictReader(io.StringIO(text))
            if set(table.fieldnames or []).intersection({"ids", "battery_id", "recipient_id", "donor_id"}):
                raise RuntimeError("PRIVATE_IDENTIFIER_COLUMN_REFUSED")
            values = [value for row in table for value in row.values()]
        if identifiers.intersection(values):
            raise RuntimeError("PRIVATE_SOURCE_BATTERY_ID_REFUSED")


def publish(message, identifiers):
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("WRONG_BRANCH_FOR_AUTONOMOUS_SOURCE_BASELINES")
    prefix = "results/autonomous_research_20261020/baselines/"
    staged = git("diff", "--cached", "--name-only").splitlines()
    if any(not filename.startswith(prefix) for filename in staged):
        raise RuntimeError("UNRELATED_STAGED_CHANGE_REFUSED")
    validate_public_files(run.PUBLIC, identifiers)
    git("add", "--", "results/autonomous_research_20261020/baselines")
    if git("diff", "--cached", "--name-only"):
        git("diff", "--cached", "--check")
        git("commit", "-m", message)
    head = git("rev-parse", "HEAD")
    git("push", REMOTE, f"HEAD:refs/heads/{BRANCH}")
    remote = git("ls-remote", REMOTE, f"refs/heads/{BRANCH}").split()
    if not remote or remote[0] != head:
        raise RuntimeError("REMOTE_PCSA_COMMIT_SHA_MISMATCH")
    print(json.dumps(dict(published=head, message=message)), flush=True)
    return head


def update_status(lock, lock_sha, phase):
    report = run.status(lock, lock_sha)
    report["phase"] = phase
    run.jwrite(STATUS_FILE, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--data-root", type=run.Path, default=run.DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lock, lock_sha = run.verify_lock()
    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain"):
        raise RuntimeError("REQUIRES_CLEAN_FROZEN_DEDICATED_BRANCH")
    identifiers = private_identifiers(lock, args.data_root)
    try:
        # Exact order is frozen in the lock/protocol; no model is changed after results.
        for task in run.TASKS:
            for arm in run.FUNCTIONAL_ARMS:
                identifier = f"{task}__{arm}"
                run.run_functional(task, arm, lock, lock_sha, args.data_root)
                update_status(lock, lock_sha, "SOURCE_FUNCTIONAL_BASELINES")
                publish(f"Autonomous capacity source baseline: {identifier}", identifiers)
        for number, unit in enumerate(run.ridge_units(), 1):
            run.run_ridge(unit, lock, lock_sha, args.data_root)
            update_status(lock, lock_sha, "SOURCE_RIDGE_SEARCH_FIXED_20")
            publish(f"Autonomous capacity source Ridge {number:02d}/20: {unit['unit_id']}", identifiers)
        for number, unit in enumerate(lock["units"], 1):
            run.train_unit(unit, lock, lock_sha, args.data_root)
            run.checked_receipt(unit["unit_id"], lock_sha)
            update_status(lock, lock_sha, "SOURCE_NEURAL_BASELINES_FIXED_32")
            publish(f"Autonomous capacity source neural {number:02d}/32: {unit['unit_id']}", identifiers)
        run.summarize(lock, lock_sha)
        update_status(lock, lock_sha, "COMPLETE_SOURCE_ONLY_STOP")
        publish("Autonomous capacity: retain all source baselines and stop before inner", identifiers)
    except BaseException:
        update_status(lock, lock_sha, "STOPPED_FAILURE_OR_PUBLICATION_BLOCK")
        # Preserve the local failure/status. A failed push is never retried here,
        # and no alternate remote, account, route or extra fit is attempted.
        raise


if __name__ == "__main__":
    main()
