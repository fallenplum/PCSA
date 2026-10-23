"""Serial, bounded HCR execution with external exit receipts and safe publication.

No retries, resume, outer evaluator, parameter search or successor stage exists.
The fixed source matrix must be independently prepared, qualified and published.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from scripts.hcr_v1.data import need, sha
from scripts.hcr_v1.train import (ROOT, BASE_SHA, ARMS, FOLDS, SEEDS, REQUIRED_SOURCE_FILES,
    TrainingOptions, FitAuthorization, fit_unit, _json_write)

REMOTE = "https://github.com/fallenplum/PCSA.git"
BRANCH = "codex/hcr-v1"
LOCK_RELATIVE = "configs/hcr_v1/protocol_lock.json"
PRIVATE = ROOT / "outputs/hcr_v1/P2"
PUBLIC = ROOT / "results/hcr_v1/P2"
COMPLETE = "COMPLETE_SOURCE_ONLY_SELECTED_CHECKPOINT_REPLAYED"


def git(*args):
    result = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
        "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2", *args], cwd=ROOT,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), capture_output=True, check=False)
    need(result.returncode == 0, "GIT_COMMAND_FAILED_" + str(args[0]) + "_" + str(result.returncode))
    return result.stdout


def checked_lock(path):
    path = Path(path).resolve()
    need(path == (ROOT / LOCK_RELATIVE).resolve(), "EXACT_FORMAL_LOCK_REQUIRED")
    lock = json.loads(path.read_text(encoding="utf-8"))
    need(lock["status"] == "FROZEN_HCR_P2_SOURCE_ONLY" and lock["max_formal_fits"] == 20 and
         lock["outer_allowed"] is False and lock["source_only"] is True and lock["base_sha"] == BASE_SHA and
         lock["p1_status"] == "PASS", "FORMAL_SOURCE_ONLY_LOCK_REQUIRED")
    need(len(lock["units"]) == len({u["unit_id"] for u in lock["units"]}) == 20,
         "EXACT_20_UNITS_REQUIRED")
    need({(u["fold"], u["arm"], u["seed"]) for u in lock["units"]} ==
         {(f, a, s) for f in FOLDS for a in ARMS for s in SEEDS}, "EXACT_20_FIT_MATRIX_REQUIRED")
    for unit in lock["units"]:
        need(re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", unit["unit_id"]) is not None and
             unit["output"] == "outputs/hcr_v1/P2/" + unit["unit_id"], "SAFE_UNIT_PATH_REQUIRED")
    need(REQUIRED_SOURCE_FILES <= set(lock["source_sha256"]), "REQUIRED_IMPLEMENTATION_SOURCES_MISSING")
    for relative, digest in lock["source_sha256"].items():
        local = (ROOT / relative).resolve()
        need(local.is_relative_to(ROOT) and sha(local) == digest, "FROZEN_IMPLEMENTATION_CHANGED")
    return lock, sha(path)


def remote_head():
    response = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
    need(len(response) == 2, "EXISTING_SINGLE_REMOTE_REF_REQUIRED")
    return response[0]


def verify_published_lock(lock_path):
    need(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    head = git("rev-parse", "HEAD").decode().strip()
    need(remote_head() == head, "REMOTE_REF_NOT_LOCAL_HEAD")
    need(git("show", "HEAD:" + LOCK_RELATIVE) == Path(lock_path).read_bytes(),
         "FORMAL_LOCK_NOT_COMMITTED_AND_PUBLISHED")
    need(not git("diff", "--name-only").strip() and not git("diff", "--cached", "--name-only").strip(),
         "TRACKED_CHANGES_AFTER_FREEZE")
    return head


def publish(paths, *, receipt_path, message):
    """Publish precisely supplied safe text paths; verify blobs and remote SHA."""
    receipt_path = Path(receipt_path)
    claim = receipt_path.with_suffix(".claim.json")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with claim.open("x", encoding="utf-8") as stream:
        json.dump({"status": "CLAIMED_NO_AUTOMATIC_RETRY"}, stream)
    planned = []
    for relative in paths:
        need(isinstance(relative, str) and "\\" not in relative and relative and
             not Path(relative).is_absolute() and all(p not in ("", ".", "..") for p in relative.split("/")),
             "RELATIVE_PUBLIC_PATH_REQUIRED")
        path = (ROOT / relative).resolve()
        need(path.is_relative_to(ROOT) and path.suffix in (".json", ".md", ".txt", ".py", ".csv"),
             "SAFE_TEXT_PATH_REQUIRED")
        need(path.relative_to(ROOT).as_posix() == relative, "CANONICAL_PUBLIC_PATH_REQUIRED")
        need(any(relative.startswith(prefix) for prefix in (
            "scripts/hcr_v1/", "src/models/hcr_v1/", "tests/test_hcr_v1_", "configs/hcr_v1/",
            "results/hcr_v1/", "reports/hcr_v1/", "research/hcr_v1/")), "PUBLIC_ALLOWLIST_REQUIRED")
        body = path.read_bytes()
        text = body.decode("utf-8")
        need(not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_TEXT")
        need(not re.search(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)",
                           text), "CREDENTIAL_PATTERN_IN_PUBLIC_TEXT")
        need(not re.search(r"(?:^|[\s\"'])/(?:home|Users|mnt|tmp|root)/", text), "PRIVATE_POSIX_PATH_IN_PUBLIC_TEXT")
        if relative.startswith("results/") and path.suffix == ".json":
            sensitive = {"battery_id", "battery_ids", "file_name", "prediction_native", "target_native",
                         "label_valid", "future_mask", "password", "access_token", "api_key"}
            def safe(value):
                if isinstance(value, dict):
                    need(not (sensitive & set(value)), "PRIVATE_ARRAY_OR_ID_KEY_IN_PUBLIC_JSON")
                    for child in value.values(): safe(child)
                elif isinstance(value, list):
                    for child in value: safe(child)
            safe(json.loads(text))
        if relative.startswith("results/") and path.suffix == ".csv":
            import csv
            header = next(csv.reader(text.splitlines()), [])
            need(not ({"battery_id", "battery_ids", "file_name", "prediction_native", "target_native",
                       "label_valid", "future_mask", "password", "access_token", "api_key"} & set(header)),
                 "PRIVATE_COLUMN_IN_PUBLIC_CSV")
        planned.append({"path": relative, "sha256": hashlib.sha256(body).hexdigest()})
    need(len(planned) == len({item["path"] for item in planned}) > 0, "UNIQUE_PUBLIC_PATHS_REQUIRED")
    need(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    parent = git("rev-parse", "HEAD").decode().strip()
    need(remote_head() == parent, "REMOTE_PARENT_CHANGED")
    need(not git("diff", "--cached", "--name-only").strip(), "STAGED_CHANGES_PRESENT")
    tracked = set(git("diff", "--name-only").decode().splitlines())
    need(tracked <= {item["path"] for item in planned}, "UNRELATED_TRACKED_CHANGE")
    git("add", "--", *[item["path"] for item in planned])
    need(set(git("diff", "--cached", "--name-only").decode().splitlines()) == set(paths),
         "STAGED_PATH_SET_CHANGED")
    for item in planned:
        need(hashlib.sha256(git("show", ":" + item["path"])).hexdigest() == item["sha256"],
             "INDEX_BYTES_CHANGED")
    git("commit", "-m", message)
    commit = git("rev-parse", "HEAD").decode().strip()
    need(set(git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).decode().splitlines()) ==
         set(paths), "COMMIT_PATH_SET_CHANGED")
    for item in planned:
        need(hashlib.sha256(git("show", commit + ":" + item["path"])).hexdigest() == item["sha256"],
             "COMMIT_BYTES_CHANGED")
    git("push", REMOTE, "HEAD:refs/heads/" + BRANCH)
    need(remote_head() == commit, "REMOTE_SHA_NOT_MATCHED")
    value = {"status": "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED", "commit": commit,
        "parent": parent, "remote_ref_sha": commit, "remote": REMOTE, "branch": BRANCH, "files": planned}
    _json_write(receipt_path, value)
    return value


def run_worker(lock_path, unit_id):
    from scripts.hcr_v1.prepare_formal import load_prepared_fold
    lock, lock_hash = checked_lock(lock_path)
    unit = next((item for item in lock["units"] if item["unit_id"] == unit_id), None)
    need(unit is not None, "UNKNOWN_UNIT")
    permit_path = PRIVATE / "permits" / (unit_id + ".json")
    permit = json.loads(permit_path.read_text(encoding="utf-8"))
    need(permit["unit_id"] == unit_id and permit["protocol_lock_sha256"] == lock_hash and
         permit["published_code_commit"], "EXTERNAL_DRIVER_PERMIT_REQUIRED")
    claim = json.loads((PRIVATE / "PIPELINE_CLAIM.json").read_text(encoding="utf-8"))
    need(claim["protocol_lock_sha256"] == lock_hash and
         claim["published_code_commit"] == permit["published_code_commit"], "DRIVER_PUBLICATION_IDENTITY_CHANGED")
    need(git("show", permit["published_code_commit"] + ":" + LOCK_RELATIVE) == Path(lock_path).read_bytes(),
         "PERMIT_COMMIT_DOES_NOT_CONTAIN_LOCK")
    git("merge-base", "--is-ancestor", permit["published_code_commit"], "HEAD")
    with permit_path.with_suffix(".consumed.json").open("x", encoding="utf-8") as stream:
        json.dump({"unit_id": unit_id, "protocol_lock_sha256": lock_hash, "pid": os.getpid()}, stream)
    arrays, roles = load_prepared_fold(unit["fold"], protocol_lock_path=lock_path)
    return fit_unit(arrays, roles, ROOT / unit["output"], authorization=FitAuthorization(
        Path(lock_path), lock_hash, unit_id), options=TrainingOptions(**lock["runtime"]))


def verify_completed(unit, receipt, lock_hash):
    need(receipt["status"] == "COMPLETED_EXTERNAL_PROCESS" and receipt["returncode"] == 0 and
         receipt["unit_id"] == unit["unit_id"] and receipt["output"] == unit["output"] and
         receipt["protocol_lock_sha256"] == lock_hash, "ACTUAL_SUCCESSFUL_PROCESS_RECEIPT_REQUIRED")
    directory = ROOT / unit["output"]
    need(not (directory / "FAILED.json").exists(), "FAILED_UNIT_CANNOT_COUNT_AS_COMPLETE")
    need(sha(directory / "DONE.json") == receipt["done_sha256"], "DONE_BYTES_CHANGED")
    done = json.loads((directory / "DONE.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    need(done["status"] == manifest["status"] == COMPLETE and done["unit_id"] == unit["unit_id"] and
         done["protocol_lock_sha256"] == lock_hash and manifest["unit"] == unit and
         manifest["protocol_lock_sha256"] == lock_hash and
         done["manifest_sha256"] == sha(directory / "run_manifest.json") and
         done["history_sha256"] == sha(directory / "history.json") and
         done["checkpoint_sha256"] == sha(directory / "selected_checkpoint.pt"), "COMPLETION_ARTIFACT_MISMATCH")
    need(manifest["selected_checkpoint_sha256"] == done["checkpoint_sha256"], "SELECTED_CHECKPOINT_IDENTITY_CHANGED")
    need(manifest["outer_evaluated"] is False and manifest["K100_gate_evaluated"] is False and
         manifest["checkpoint_restore_matches_selection"] is True, "SOURCE_ONLY_SELECTION_REPLAY_REQUIRED")
    return manifest


def public_unit(unit, manifest, receipt):
    counters = manifest["counters"]
    return {"status": COMPLETE, "unit_id": unit["unit_id"], "fold": unit["fold"],
        "arm": unit["arm"], "seed": unit["seed"], "external_returncode": receipt["returncode"],
        "protocol_lock_sha256": receipt["protocol_lock_sha256"], "completed_epochs": manifest["completed_epochs"],
        "best_epoch": manifest["best_epoch"], "early_stopped": manifest["early_stopped"],
        "selection_all_K": manifest["selection_all_K"], "parameters": manifest["parameters"],
        "flops_estimate": manifest["flops_estimate"], "counters": counters,
        "runtime": manifest["runtime"], "initial_state_hash": manifest["initial_state_hash"],
        "common_history_initial_state_hash": manifest["common_history_initial_state_hash"],
        "sample_order_hash": manifest["sample_order_hash"],
        "walltime_seconds": manifest["walltime_seconds"], "peak_allocated_bytes": manifest["peak_allocated_bytes"],
        "peak_reserved_bytes": manifest["peak_reserved_bytes"], "outer_evaluated": False,
        "K100_gate_evaluated": False, "selected_checkpoint_sha256": manifest["selected_checkpoint_sha256"]}


def run_pipeline(lock_path):
    lock, lock_hash = checked_lock(lock_path)
    published = verify_published_lock(lock_path)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "PIPELINE_CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump({"status": "CLAIMED_EXACT_20_SOURCE_FITS_NO_AUTOMATIC_RETRY", "pid": os.getpid(),
                   "protocol_lock_sha256": lock_hash, "published_code_commit": published}, stream)
    receipts = {}
    started_units = []
    started = time.time()
    try:
        for index, unit in enumerate(lock["units"]):
            checked_lock(lock_path)
            unit_id = unit["unit_id"]
            permit_path = PRIVATE / "permits" / (unit_id + ".json")
            permit_path.parent.mkdir(parents=True, exist_ok=True)
            need(not permit_path.exists() and not (ROOT / unit["output"]).exists(), "UNIT_ALREADY_ATTEMPTED")
            _json_write(permit_path, {"unit_id": unit_id, "protocol_lock_sha256": lock_hash,
                                   "published_code_commit": published})
            logs = PRIVATE / "process_logs"
            logs.mkdir(exist_ok=True)
            unit_started = time.time()
            started_units.append(unit_id)
            with (logs / (unit_id + ".stdout.txt")).open("x", encoding="utf-8") as out, \
                 (logs / (unit_id + ".stderr.txt")).open("x", encoding="utf-8") as err:
                result = subprocess.run([sys.executable, "-m", "scripts.hcr_v1.pipeline", "worker",
                    "--lock", str(lock_path), "--unit", unit_id], cwd=ROOT, stdout=out, stderr=err,
                    env=dict(os.environ, PYTHONUNBUFFERED="1"), check=False)
            directory = ROOT / unit["output"]
            receipt = {"status": "COMPLETED_EXTERNAL_PROCESS" if result.returncode == 0 else "FAILED_EXTERNAL_PROCESS",
                "unit_id": unit_id, "output": unit["output"], "returncode": result.returncode,
                "protocol_lock_sha256": lock_hash, "done_sha256": sha(directory / "DONE.json")
                    if (directory / "DONE.json").is_file() else None,
                "walltime_seconds": time.time() - unit_started}
            receipt_path = PRIVATE / "receipts" / (unit_id + ".json")
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            _json_write(receipt_path, receipt)
            manifest = verify_completed(unit, receipt, lock_hash)
            receipts[unit_id] = receipt
            public_path = PUBLIC / "units" / (unit_id + ".json")
            public_path.parent.mkdir(parents=True, exist_ok=True)
            _json_write(public_path, public_unit(unit, manifest, receipt))
            publish([public_path.relative_to(ROOT).as_posix()],
                receipt_path=PRIVATE / "publication" / (unit_id + ".json"),
                message="research: record completed HCR source fit " + unit_id)
            _json_write(PRIVATE / "PROGRESS.json", {"status": "RUNNING_SOURCE_ONLY",
                "completed": len(receipts), "failed": 0, "not_started": 20 - len(receipts),
                "last_unit": unit_id, "walltime_seconds": time.time() - started})
        for unit in lock["units"]:
            verify_completed(unit, receipts[unit["unit_id"]], lock_hash)
        barrier = {"status": "ALL_20_SOURCE_FITS_COMPLETED_AND_PUBLISHED_BEFORE_K100_GATES",
            "completed": 20, "failed": 0, "not_started": 0, "protocol_lock_sha256": lock_hash,
            "outer_evaluated": False, "next": "uniform_frozen_K100_analysis_then_STOP"}
        _json_write(PUBLIC / "TRAINING_COMPLETION.json", barrier)
        publish(["results/hcr_v1/P2/TRAINING_COMPLETION.json"], receipt_path=PRIVATE / "publication/barrier.json",
                message="research: seal all 20 HCR source fits before uniform scoring")
        from scripts.hcr_v1.finalize import finalize
        fold_path = ROOT / "outputs/hcr_v1/P2_PREPARATION/finalization_folds.json"
        folds = json.loads(fold_path.read_text(encoding="utf-8"))
        finalized = finalize(ROOT, Path(lock_path), receipts=receipts, folds=folds)
        result_paths = finalized["public_paths"]
        need(result_paths, "FINAL_PUBLIC_RESULTS_REQUIRED")
        publish(result_paths, receipt_path=PRIVATE / "publication/final.json",
                message="research: publish frozen HCR P2 verdict and stop before expansion")
        _json_write(PRIVATE / "PIPELINE_DONE.json", {"status": "COMPLETE_P2_STOP_NO_P3_P4_OUTER",
            "completed": 20, "failed": 0, "not_started": 0, "protocol_lock_sha256": lock_hash,
            "walltime_seconds": time.time() - started})
        return finalized
    except BaseException as error:
        _json_write(PRIVATE / "PIPELINE_FAILED.json", {"status": "STOPPED_NO_AUTOMATIC_RETRY",
            "completed": len(receipts), "failed_or_unconfirmed_started": len(started_units) - len(receipts),
            "not_started": 20 - len(started_units), "started_units": started_units,
            "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "protocol_lock_sha256": lock_hash})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("--lock", type=Path, default=ROOT / LOCK_RELATIVE)
    parser.add_argument("--unit")
    arguments = parser.parse_args()
    if arguments.action == "worker":
        need(bool(arguments.unit), "UNIT_REQUIRED")
        run_worker(arguments.lock, arguments.unit)
    else:
        need(arguments.unit is None, "PIPELINE_FIXED_QUEUE_ONLY")
        run_pipeline(arguments.lock)


if __name__ == "__main__":
    main()
