"""Publish 44 frozen-prefix prediction packs, then score exposed C-v1 inner.

This controller has no fitting, optimizer or automatic retry path.  The inner
runner and its ten-test acceptance remain untouched.  Before use, this file
must itself exist byte-for-byte in the inner lock's reviewed implementation
commit, even though the original four-file inner lock schema is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

# These are set before importing NumPy/PyTorch through the existing modules.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import torch
import run_autonomous_capacity_baseline_inner as inner
import orchestrate_autonomous_capacity_baselines as source_controller

ROOT = inner.ROOT
BRANCH = "codex/autonomous-research-20261020"
REMOTE = "https://github.com/fallenplum/PCSA.git"
PUBLIC_RELATIVE = "results/autonomous_research_20261020/baseline_inner"
STATUS_FILE = inner.PUBLIC / "RUN_STATUS.json"
PRIVATE_LOG = inner.PRIVATE / "controller/FAILURE_PRIVATE.json"
PHASE = "STARTUP"


def private_failure(error, phase, operation=None):
    """Never print captured Git stdout/stderr, exception text or traceback."""
    payload = {"phase": phase, "error_type": type(error).__name__,
               "exception_text": str(error), "traceback": traceback.format_exc()}
    if isinstance(error, subprocess.CalledProcessError):
        decode = lambda value: value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
        payload.update(operation=operation, returncode=error.returncode,
                       captured_stdout=decode(error.stdout), captured_stderr=decode(error.stderr))
    inner.jwrite(PRIVATE_LOG, payload)


def git_bytes(*arguments):
    try:
        return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        private_failure(error, PHASE, list(arguments))
        raise


def git(*arguments):
    return git_bytes(*arguments).decode("utf-8", errors="strict").strip()


def verify_controller_commit(lock):
    commit = lock.get("reviewed_implementation_commit", "")
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise RuntimeError("REVIEWED_FULL_IMPLEMENTATION_COMMIT_REQUIRED")
    path = Path(__file__).resolve()
    relative = path.relative_to(ROOT).as_posix()
    # A missing/untracked file causes git show to fail closed before any model
    # forward or publication. No lock schema expansion or code monkeypatching.
    committed = git_bytes("show", f"{commit}:{relative}")
    if hashlib.sha256(committed).hexdigest() != inner.sha(path):
        raise RuntimeError("INNER_CONTROLLER_NOT_IDENTICAL_TO_REVIEWED_COMMIT")
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("DEDICATED_INNER_BRANCH_REQUIRED")


def private_identifiers(lock):
    """Only ids from private prefix-only projections; no future/source arrays."""
    identifiers = set()
    for task in lock["tasks"]:
        path = inner.bound_file(inner.PRIVATE, task["private_prefix_projection"])
        with inner.np.load(path, allow_pickle=False) as archive:
            ids = archive["ids"].copy()
        if ids.shape != (task["count"],) or ids.dtype.kind not in "US":
            raise RuntimeError("PRIVATE_PREFIX_IDENTITY_SHAPE_CHANGED")
        values = ids.astype(str).tolist()
        if len(set(values)) != len(values):
            raise RuntimeError("DUPLICATE_PRIVATE_PREFIX_IDENTITY")
        identifiers.update(values)
    return identifiers


def staged_paths():
    return [path for path in git_bytes("diff", "--cached", "--name-only", "-z").decode("utf-8").split("\0") if path]


def verify_stage_scope():
    if any(not name.startswith(PUBLIC_RELATIVE + "/") for name in staged_paths()):
        raise RuntimeError("ONLY_INNER_PUBLIC_DIRECTORY_MAY_BE_STAGED")


def publish(message, identifiers):
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("WRONG_BRANCH_BEFORE_INNER_PUBLICATION")
    verify_stage_scope()
    if any(path.is_symlink() for path in inner.PUBLIC.rglob("*")):
        raise RuntimeError("SYMLINK_PUBLICATION_REFUSED")
    # Reuse its pure scanner with explicit arguments, never overwrite its
    # PUBLIC/ROOT, remote or any other module/global Git configuration.
    source_controller.validate_public_files(inner.PUBLIC, identifiers)
    git("add", "--", PUBLIC_RELATIVE)
    verify_stage_scope()
    if staged_paths():
        git("diff", "--cached", "--check")
        git("commit", "-m", message)
    head = git("rev-parse", "HEAD")
    git("push", REMOTE, f"HEAD:refs/heads/{BRANCH}")
    remote = git("ls-remote", "--heads", REMOTE, f"refs/heads/{BRANCH}").split()
    if len(remote) != 2 or remote != [head, f"refs/heads/{BRANCH}"]:
        raise RuntimeError("REMOTE_PCSA_INNER_PUBLICATION_SHA_MISMATCH")
    print(json.dumps({"published": head, "phase": PHASE, "message": message}), flush=True)
    return head


def update_status(lock, digest, phase):
    complete, forward_calls, ols_estimations = 0, 0, 0
    for unit in lock["units"]:
        path = inner.PUBLIC / unit["unit_id"] / "prediction_receipt.json"
        if path.is_file():
            receipt = inner.checked_prediction(unit, digest)
            complete += 1
            forward_calls += int(receipt["model_forward_calls"])
            ols_estimations += int(receipt["prefix_local_OLS_estimations"])
    payload = {"scope": inner.SCOPE, "lock_sha256": digest, "phase": phase,
               "prediction_packs_complete": complete, "prediction_packs_budget": 44,
               "model_forward_calls": forward_calls, "prefix_local_OLS_estimations": ols_estimations,
               "predictor_fits": 0, "optimizer_updates": 0, "automatic_forward_retries": 0,
               "automatic_network_retries": 0, "outer_evaluations": 0,
               "future_arrays_decoded_before_published_barrier": 0}
    inner.jwrite(STATUS_FILE, payload)
    return payload


def verify_existing_completion(lock, digest):
    """Read hashes only on completed-stage restart; never re-forward/re-score."""
    path = inner.PUBLIC / "INNER_COMPLETION.json"
    if not path.is_file():
        return False
    done = inner.read(path)
    if (done.get("status") != "COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP"
            or done.get("lock_sha256") != digest or done.get("prediction_packs") != 44
            or done.get("predictor_fits") != 0 or done.get("optimizer_updates") != 0
            or done.get("scoring_model_forward_calls") != 0 or done.get("outer_evaluations") != 0):
        raise RuntimeError("EXISTING_INNER_COMPLETION_IDENTITY_INVALID")
    inner.score_gate(lock, digest, done["barrier_publication_commit"])
    if set(done["scored_prediction_pack_sha256"]) != {u["unit_id"] for u in lock["units"]}:
        raise RuntimeError("EXISTING_INNER_SCORED_PACK_SET_CHANGED")
    for unit in lock["units"]:
        inner.checked_prediction(unit, digest)
        scored = inner.pack_path(unit).parent / "scored_predictions_labels_masks.npz"
        if inner.sha(scored) != done["scored_prediction_pack_sha256"][unit["unit_id"]]:
            raise RuntimeError("EXISTING_SCORED_PRIVATE_PACK_CHANGED")
    for relative, expected in done["public_output_sha256"].items():
        if inner.sha(inner.confined(ROOT, relative)) != expected:
            raise RuntimeError("EXISTING_INNER_AGGREGATE_CHANGED")
    if inner.sha(inner.PRIVATE / "PER_BATTERY_METRICS.csv") != done["private_per_battery_metrics_sha256"]:
        raise RuntimeError("EXISTING_PRIVATE_METRICS_CHANGED")
    return True


def execute(data_root):
    global PHASE
    torch.set_num_threads(1)
    PHASE = "FROZEN_SOURCE_AND_INNER_LOCK_GATES"
    lock, digest = inner.verify_lock(data_root)
    PHASE = "REVIEWED_CONTROLLER_IDENTITY"
    verify_controller_commit(lock)
    verify_stage_scope()
    PHASE = "PRIVATE_PREFIX_PUBLICATION_GUARD"
    identifiers = private_identifiers(lock)
    PHASE = "EXISTING_COMPLETION_CHECK"
    if verify_existing_completion(lock, digest):
        print(json.dumps({"status": "ALREADY_COMPLETE_HASH_VERIFIED_NO_FORWARD_OR_SCORE",
                          "prediction_packs": 44, "predictor_fits": 0, "optimizer_updates": 0}), flush=True)
        return
    # The order is already frozen; no scores are computed or read in this loop.
    for number, unit in enumerate(lock["units"], 1):
        PHASE = "PREFIX_PREDICTION"
        # predict_one verifies its lock on each call. Existing COMPLETE packs
        # are byte-hash checked and skipped; FAILED/RUNNING are never retried.
        inner.predict_one(unit["unit_id"], data_root)
        inner.checked_prediction(unit, digest)
        update_status(lock, digest, "PREFIX_PREDICTION")
        PHASE = "PER_PACK_PUBLICATION"
        publish(f"C-v1 fixed inner prefix prediction {number:02d}/44: {unit['unit_id']}", identifiers)
    PHASE = "ALL_44_PREDICTION_BARRIER"
    if not inner.seal_prediction_completion(lock, digest):
        raise RuntimeError("ALL_44_PREFIX_PACKS_REQUIRED_BEFORE_BARRIER_PUBLICATION")
    update_status(lock, digest, "ALL_44_PREFIX_PREDICTIONS_FROZEN")
    PHASE = "BARRIER_PUBLICATION"
    head = publish("C-v1 inner: freeze all 44 prefix predictions before scoring", identifiers)
    # Explicitly repeat the read-only gate here; score_all applies its own gate
    # before future decoding. No alternative remote or retries on any failure.
    PHASE = "PUBLISHED_BARRIER_VERIFICATION"
    inner.score_gate(lock, digest, head)
    PHASE = "UNIFIED_INNER_SCORING_AFTER_PUBLISHED_BARRIER"
    inner.score_all(head, data_root)
    update_status(lock, digest, "COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP")
    PHASE = "FINAL_AGGREGATE_PUBLICATION"
    final_head = publish("C-v1 inner: retain seven fixed baseline risks and stop", identifiers)
    print(json.dumps({"status": "COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP",
                      "prediction_packs": 44, "predictor_fits": 0, "optimizer_updates": 0,
                      "published_results_commit": final_head,
                      "report_publication": "root_separate_commit_report_not_staged_by_controller"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--data-root", type=Path, default=inner.source.DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    try:
        execute(args.data_root)
    except BaseException as error:
        # Git failures remain private. Do not allow a traceback or stderr with
        # private paths/credentials to escape to shared logs or result files.
        try:
            private_failure(error, PHASE)
        except BaseException:
            pass
        failure = {"error_type": type(error).__name__, "phase": PHASE}
        try:
            inner.jwrite(inner.PUBLIC / "CONTROLLER_FAILURE.json", failure)
        except BaseException:
            pass
        print(json.dumps(failure), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
