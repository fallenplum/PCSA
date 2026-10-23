"""Serial parent process: observe exits, publish exact receipts, never retry fits.

No direct array/label/checkpoint I/O or in-process training calls occur here.
The deferred receipt verifier imports worker/Torch definitions, then checks
metadata and artifact bytes without fitting. An explicit publish-only command
cannot launch a fit again. Git uses only the authorized repository/ref.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STAGE = "native_curve_information_probe_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / STAGE
PUBLIC = ROOT / "results/autonomous_research_20261020" / STAGE
BRANCH = "codex/autonomous-research-20261020"
REMOTE = "https://github.com/fallenplum/PCSA.git"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
UNIT_ID = re.compile(r"^F\d{3}__(Z|C|F)__seed(42|3407)$")
DENIED_KEYS = frozenset({"ids", "battery_ids", "cell_ids", "labels", "targets",
                         "predictions", "mask", "scaler_values", "credentials",
                         "password", "access_token", "private_path"})


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def common():
    # Deferred: importing this file for pure orchestration tests has no data I/O.
    return importlib.import_module("scripts.autonomous_research_20261020.native_curve_probe_common")


def checked_worker_receipt(unit, lock_sha, *, require_publication):
    runner = importlib.import_module("scripts.autonomous_research_20261020.run_native_curve_probe_formal")
    return runner.checked_receipt(unit, lock_sha, require_exit=True,
                                  require_publication=require_publication)


def safe_public_receipt(value):
    """Fail closed on obvious private arrays/paths; schema review remains required."""
    need(isinstance(value, dict), "PUBLIC_RECEIPT_OBJECT_REQUIRED")

    def visit(item):
        if isinstance(item, dict):
            for key, sub in item.items():
                need(isinstance(key, str) and key.lower() not in DENIED_KEYS,
                     "PRIVATE_RECEIPT_FIELD")
                visit(sub)
        elif isinstance(item, list):
            need(not (len(item) > 16 and all(isinstance(x, (int, float)) for x in item)),
                 "NUMERICAL_ARRAY_IN_PUBLIC_RECEIPT")
            for sub in item:
                visit(sub)
        elif isinstance(item, str):
            need(not re.search(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|mnt|tmp)/)", item),
                 "ABSOLUTE_PRIVATE_PATH_IN_RECEIPT")
        else:
            need(item is None or isinstance(item, (bool, int, float)), "UNSUPPORTED_RECEIPT_VALUE")
    visit(value)
    # Also rejects NaN/Infinity, independent of downstream JSON tooling.
    json.dumps(value, allow_nan=False)


def git(*args):
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
         "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2", *args],
        cwd=ROOT, env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
        capture_output=True, check=False)
    need(result.returncode == 0, "GIT_COMMAND_FAILED_" + str(result.returncode))
    return result.stdout


def publication_preflight(paths):
    need(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    need(not git("diff", "--cached", "--name-only").strip(), "STAGED_CHANGES_PRESENT")
    relative = {str(p.resolve().relative_to(ROOT)).replace("\\", "/") for p in paths}
    changed = set(git("diff", "--name-only").decode().splitlines())
    need(changed <= relative, "UNRELATED_TRACKED_CHANGE")
    head = git("rev-parse", "HEAD").decode().strip()
    remote = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
    need(HEX40.fullmatch(head) and remote and remote[0] == head, "REMOTE_PARENT_CHANGED")
    return head


def checked_public_paths(unit):
    uid = unit["unit_id"]
    need(UNIT_ID.fullmatch(uid), "BAD_UNIT_ID")
    directory = PUBLIC / uid
    paths = [directory / name for name in
             ("source_receipt.json", "execution_receipt.json", "PROCESS_EXIT_RECEIPT.json")]
    for path in paths:
        need(path.is_file() and path.stat().st_size < 2 * 1024 * 1024, "MISSING_OR_LARGE_PUBLIC_RECEIPT")
        safe_public_receipt(read_json(path))
    return paths


def recover_committed_publication(private, planned):
    """Explicit publication-only recovery: verify an existing exact local commit."""
    records = sorted(private.glob("LOCAL_COMMIT_*.json"))
    need(records, "NO_COMMITTED_PUBLICATION_TO_RECOVER")
    record = read_json(records[-1])
    need(record.get("status") == "EXACT_RECEIPTS_COMMITTED" and record.get("files") == planned,
         "RECOVERY_MANIFEST_CHANGED")
    commit, parent = record.get("commit"), record.get("parent")
    need(HEX40.fullmatch(commit or "") and HEX40.fullmatch(parent or ""), "INVALID_RECOVERY_COMMIT")
    need(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    need(git("rev-parse", "HEAD").decode().strip() == commit, "RECOVERY_HEAD_CHANGED")
    need(not git("diff", "--cached", "--name-only").strip(), "STAGED_CHANGES_PRESENT")
    need(not git("diff", "--name-only").strip(), "TRACKED_CHANGES_DURING_RECOVERY")
    paths = [row["path"] for row in planned]
    need(set(git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).decode().splitlines())
         == set(paths), "RECOVERY_COMMIT_PATHS_CHANGED")
    for row in planned:
        need(hashlib.sha256(git("show", commit + ":" + row["path"])).hexdigest() == row["sha256"],
             "RECOVERY_COMMIT_BYTES_CHANGED")
    remote = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
    need(remote and remote[0] in (parent, commit), "RECOVERY_REMOTE_DIVERGED")
    if remote[0] == parent:
        git("push", REMOTE, "HEAD:refs/heads/" + BRANCH)
    remote = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
    need(remote and remote[0] == commit, "REMOTE_SHA_NOT_MATCHED")
    return commit


def publish_unit(lock, lock_sha, unit, *, recover=False):
    """One publication attempt, explicit whitelist; never executes a worker."""
    c = common()
    uid = unit["unit_id"]
    checked_worker_receipt(unit, lock_sha, require_publication=False)
    private = PRIVATE / "runs" / uid
    proof_path = private / "UNIT_PUBLICATION.json"
    need(not proof_path.exists(), "UNIT_ALREADY_PUBLISHED")
    paths = checked_public_paths(unit)
    attempt = private / "PUBLICATION_ATTEMPTS"
    attempt.mkdir(parents=True, exist_ok=True)
    index = len(list(attempt.glob("attempt_*.json"))) + 1
    claim_path = attempt / ("attempt_%03d.json" % index)
    planned = [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": digest(p)}
               for p in paths]
    parent = None if recover else publication_preflight(paths)
    write_new(claim_path, {"status": "CLAIMED", "unit_id": uid, "lock_sha256": lock_sha,
                           "parent": parent, "files": planned, "fit_restarted": False})
    stage = "STAGE"
    try:
        relative = [row["path"] for row in planned]
        if recover:
            stage = "EXPLICIT_RECOVER_PUBLICATION_ONLY"
            commit = recover_committed_publication(private, planned)
        else:
            need(not list(private.glob("LOCAL_COMMIT_*.json")), "EXISTING_COMMIT_REQUIRES_EXPLICIT_RECOVERY")
            git("add", "--", *relative)
            need(set(git("diff", "--cached", "--name-only").decode().splitlines()) == set(relative),
                 "STAGED_SET_CHANGED")
            for row in planned:
                need(hashlib.sha256(git("show", ":" + row["path"])).hexdigest() == row["sha256"],
                     "INDEX_BYTES_CHANGED")
            stage = "COMMIT"
            git("commit", "-m", "research: retain native curve source unit " + uid)
            commit = git("rev-parse", "HEAD").decode().strip()
            need(HEX40.fullmatch(commit), "BAD_COMMIT_ID")
            need(set(git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).decode().splitlines())
                 == set(relative), "COMMIT_PATH_SET_CHANGED")
            for row in planned:
                need(hashlib.sha256(git("show", commit + ":" + row["path"])).hexdigest() == row["sha256"],
                     "COMMIT_BYTES_CHANGED")
            write_new(private / ("LOCAL_COMMIT_%03d.json" % index),
                      {"status": "EXACT_RECEIPTS_COMMITTED", "parent": parent,
                       "commit": commit, "files": planned, "unit_id": uid})
            stage = "PUSH"
            git("push", REMOTE, "HEAD:refs/heads/" + BRANCH)
        stage = "VERIFY_REMOTE"
        remote = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
        need(remote and remote[0] == commit, "REMOTE_SHA_NOT_MATCHED")
        proof = {"status": "REMOTE_VERIFIED", "unit_id": uid, "lock_sha256": lock_sha,
                 "remote_commit": commit, "remote_ref_sha": remote[0],
                 "published_repository": "fallenplum/PCSA", "branch": BRANCH,
                 "source_receipt_sha256": digest(paths[0]),
                 "execution_receipt_sha256": digest(paths[1]),
                 "process_exit_receipt_sha256": digest(paths[2]),
                 "files": planned, "remote_verification_scope": "ref_identity_plus_exact_local_commit_blobs"}
        write_new(proof_path, proof)
        return proof
    except BaseException as error:
        write_new(private / ("PUBLICATION_FAILURE_%03d.json" % index),
                  {"status": "FAILED", "unit_id": uid, "stage": stage,
                   "error_type": type(error).__name__, "fit_restarted": False})
        raise


def run_worker(lock, lock_sha, unit, *, run=subprocess.run):
    """Observe one child exit; a failed child is never automatically retried."""
    c = common()
    uid = unit["unit_id"]
    need(UNIT_ID.fullmatch(uid), "BAD_UNIT_ID")
    # Parent bookkeeping must not pre-create the worker's exclusive run path.
    private = PRIVATE / "driver_runs" / uid
    private.mkdir(parents=True, exist_ok=True)
    claim = private / "DRIVER_ATTEMPT.json"
    need(not claim.exists(), "DRIVER_FIT_ATTEMPT_ALREADY_EXISTS")
    # Refuse both incomplete/failed and completed worker attempts, even if no
    # driver claim remains. Publication-only is the only supported recovery.
    need(not (c.receipt_path(unit)).exists(), "WORKER_RECEIPT_ALREADY_EXISTS")
    need(not c.private_run(unit).exists(), "WORKER_ATTEMPT_ALREADY_EXISTS")
    publication_preflight([])
    write_new(claim, {"status": "CLAIMED", "unit_id": uid, "lock_sha256": lock_sha,
                      "automatic_fit_retries": 0})
    command = [sys.executable, "-Xutf8", str(ROOT / "scripts/autonomous_research_20261020/run_native_curve_probe_formal.py"),
               "train", "--unit-id", uid, "--lock-sha256", lock_sha]
    log_path = private / "worker_process.log"
    try:
        with log_path.open("xb") as stream:
            completed = run(command, cwd=ROOT, env=dict(os.environ),
                            stdout=stream, stderr=subprocess.STDOUT, check=False)
    except BaseException as error:
        write_new(private / "DRIVER_PROCESS_LAUNCH_FAILURE.json",
                  {"status": "FAILED", "unit_id": uid, "error_type": type(error).__name__,
                   "worker_exit_observed": False, "automatic_fit_retries": 0})
        raise
    code = completed.returncode
    need(isinstance(code, int), "WORKER_EXIT_NOT_OBSERVED")
    result = {"status": "COMPLETE_EXIT_0" if code == 0 else "FAILED_EXIT",
              "exit_code": code, "unit_id": uid, "lock_sha256": lock_sha,
              "observation": "parent_subprocess_run_returned_actual_child_exit",
              "automatic_fit_retries": 0}
    write_new(private / "ACTUAL_PROCESS_EXIT.json", dict(result, log_sha256=digest(log_path)))
    if code != 0:
        raise RuntimeError("FORMAL_WORKER_FAILED_EXIT_" + str(code))
    paths = [c.receipt_path(unit), c.receipt_path(unit).with_name("execution_receipt.json")]
    need(all(path.is_file() for path in paths), "EXIT_ZERO_WITHOUT_COMPLETE_RECEIPTS")
    result.update(source_receipt_sha256=digest(paths[0]), execution_receipt_sha256=digest(paths[1]))
    # Exit is observed independently before writing the public exit evidence.
    write_new(c.receipt_path(unit).with_name("PROCESS_EXIT_RECEIPT.json"), result)
    checked_worker_receipt(unit, lock_sha, require_publication=False)
    return result


def run_phase(lock_sha, phase):
    c = common()
    lock, actual = c.verify_lock(require_publication=True)
    need(actual == lock_sha, "EXECUTION_LOCK_SHA_CHANGED")
    c.assert_phase_authorized(lock, phase)
    units = lock["P0_units" if phase == "P0" else "P1_conditional_units"]
    need(len(units) == 96 and len({u["unit_id"] for u in units}) == 96, "EXACT_96_UNITS_REQUIRED")
    for unit in units:
        need(unit["phase"] == phase, "UNIT_PHASE_MISMATCH")
        proof = PRIVATE / "runs" / unit["unit_id"] / "UNIT_PUBLICATION.json"
        if proof.exists():
            checked_worker_receipt(unit, lock_sha, require_publication=True)
            continue  # Verified complete units are not launched again.
        run_worker(lock, lock_sha, unit)
        publication = publish_unit(lock, lock_sha, unit)
        print(json.dumps({"status": "UNIT_EXIT_AND_REMOTE_VERIFIED", "unit_id": unit["unit_id"],
                          "commit": publication["remote_commit"]}), flush=True)
    # Barrier and scoring are separate explicit commands, never implicit here.
    print(json.dumps({"status": "PHASE_SOURCE_UNITS_PUBLISHED_BARRIER_NOT_CREATED", "phase": phase,
                      "formal_units": 96}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    phase = sub.add_parser("run-phase")
    phase.add_argument("--phase", choices=("P0", "P1"), required=True)
    phase.add_argument("--lock-sha256", required=True)
    publish = sub.add_parser("publish-completed-unit")
    publish.add_argument("--unit-id", required=True)
    publish.add_argument("--lock-sha256", required=True)
    args = parser.parse_args(argv)
    need(HEX64.fullmatch(args.lock_sha256), "BAD_LOCK_SHA")
    if args.command == "run-phase":
        run_phase(args.lock_sha256, args.phase)
    else:
        c = common()
        lock, actual = c.verify_lock(require_publication=True)
        need(actual == args.lock_sha256, "EXECUTION_LOCK_SHA_CHANGED")
        rows = [u for u in lock["P0_units"] + lock["P1_conditional_units"] if u["unit_id"] == args.unit_id]
        need(len(rows) == 1, "UNREGISTERED_UNIT")
        c.assert_phase_authorized(lock, rows[0]["phase"])
        # This command must never invoke run_worker or any training subprocess.
        private = PRIVATE / "runs" / args.unit_id
        proof = publish_unit(lock, actual, rows[0], recover=bool(list(private.glob("LOCAL_COMMIT_*.json"))))
        print(json.dumps({"status": proof["status"], "unit_id": args.unit_id,
                          "commit": proof["remote_commit"]}), flush=True)


if __name__ == "__main__":
    main()
