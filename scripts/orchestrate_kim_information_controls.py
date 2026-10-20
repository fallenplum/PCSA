"""Serial source fits, per-unit PCSA publication, then prediction barrier.

No target decoding/scoring in this controller. No fit or publication retries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "https://github.com/fallenplum/PCSA.git"
BRANCH = "codex/autonomous-research-20261020"
REF = "refs/heads/" + BRANCH
PUBLIC = ROOT / "results/autonomous_research_20261020/kim_information_controls_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/kim_information_controls_v1"
PRODUCTS = ROOT / ".cache/autonomous_research_20261020/kim_operation_source_v1/full_record_v2/products"
BOUND = ["scripts/run_kim_information_controls.py", "scripts/kim_information_training.py",
         "scripts/kim_information_features.py", "scripts/kim_operation_metrics.py", "scripts/score_kim_information_controls.py",
         "scripts/orchestrate_kim_information_controls.py",
         "report/autonomous_research_20261020/kim_information_controls_v1/PROTOCOL.md"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def command(args, directory, label):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (directory / (label + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
    (directory / (label + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(label + "_EXIT_" + str(result.returncode))
    return result.stdout.strip()


def verify_remote(directory, label):
    head = command(["git", "rev-parse", "HEAD"], directory, label+"_head")
    if command(["git", "ls-remote", REMOTE, REF], directory, label+"_remote").split() != [head, REF]:
        raise RuntimeError("EXPLICIT_PCSA_REMOTE_HEAD_MISMATCH")
    return head


def publish(path, directory, label):
    relative = path.relative_to(ROOT).as_posix()
    command(["git", "add", "--", relative], directory, label+"_add")
    staged = command(["git", "diff", "--cached", "--name-only"], directory, label+"_staged").splitlines()
    if staged != [relative]:
        raise RuntimeError("UNEXPECTED_STAGING_NO_COMMIT")
    command(["git", "diff", "--cached", "--check"], directory, label+"_diffcheck")
    command(["git", "commit", "-m", "Record locked Kim information control unit " + label], directory, label+"_commit")
    command(["git", "push", REMOTE, "HEAD:"+REF], directory, label+"_push")
    return verify_remote(directory, label+"_verified")


def runner_arguments():
    return [sys.executable, "scripts/run_kim_information_controls.py",
            "--private-root", str(PRIVATE), "--public-root", str(PUBLIC)]


def run(base_commit, lock_sha256):
    directory = PRIVATE / "controller"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"CLAIM.json").exists():
        raise RuntimeError("CONTROLLER_PREVIOUSLY_ATTEMPTED_NO_AUTOMATIC_RETRY")
    if len(base_commit) != 40 or any(x not in "0123456789abcdef" for x in base_commit):
        raise ValueError("FULL_REVIEWED_COMMIT_REQUIRED")
    if sha(PUBLIC/"EXECUTION_LOCK.json") != lock_sha256:
        raise ValueError("PUBLIC_EXECUTION_LOCK_CHANGED")
    lock = read(PUBLIC/"EXECUTION_LOCK.json")
    units = lock["units"]
    if len(units) != 27 or sum(u["expected_fits"] for u in units) != 99:
        raise ValueError("REGISTERED_MATRIX_CHANGED")
    if [u["unit"] for u in units] != [f"U{i:03d}" for i in range(1,28)]:
        raise ValueError("REGISTERED_UNIT_ORDER_CHANGED")
    if command(["git", "diff", "--cached", "--name-only"], directory, "initial_staging"):
        raise ValueError("STAGING_PRESENT_BEFORE_CONTROLLER")
    for index, path in enumerate(BOUND):
        expected = command(["git", "rev-parse", base_commit+":"+path], directory, f"bound_{index}_base")
        current = command(["git", "hash-object", "--path", path, path], directory, f"bound_{index}_current")
        if current != expected:
            raise ValueError("BOUND_EXECUTION_CODE_CHANGED")
    lock_relative = (PUBLIC/"EXECUTION_LOCK.json").relative_to(ROOT).as_posix()
    if command(["git", "rev-parse", "HEAD:"+lock_relative], directory, "lock_committed") != command(
            ["git", "hash-object", "--path", lock_relative, lock_relative], directory, "lock_current"):
        raise ValueError("LOCK_NOT_COMMITTED")
    verify_remote(directory, "initial")
    for unit in units:
        if (PRIVATE/"units"/unit["unit"]).exists():
            raise ValueError("CONTROLLER_REQUIRES_UNATTEMPTED_MATRIX")
    with (directory/"CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(base_commit=base_commit, public_lock_sha256=lock_sha256, automatic_retries=False), stream)
    ledger = dict(status="RUNNING_SOURCE_UNITS", completed_shared_fits=0, units_published=0,
                  base_commit=base_commit, lock_sha256=lock_sha256, units=[], scoring_calls=0)
    try:
        for unit in units:
            name = unit["unit"]
            result = json.loads(command(runner_arguments()+["--run-unit", name, "--published-lock-sha256", lock_sha256], directory, name+"_fit"))
            if result["status"] != "COMPLETE" or result["unit_spec"]["unit"] != name or result["completed_shared_fits"] != unit["expected_fits"]:
                raise RuntimeError("UNIT_COMPLETION_DOES_NOT_MATCH_REGISTERED_FITS")
            if result["heldout_target_decodes"] != 0:
                raise RuntimeError("HELDOUT_TARGET_DECODE_BEFORE_BARRIER")
            ledger["completed_shared_fits"] += result["completed_shared_fits"]
            ledger["pending_publication"] = name
            write(directory/"LEDGER.json", ledger)
            path = PUBLIC/"units"/(name+".json")
            commit = publish(path, directory, name)
            ledger["units_published"] += 1
            ledger["units"].append(dict(unit=name, receipt_sha256=sha(path), verified_remote_commit=commit))
            ledger.pop("pending_publication")
            write(directory/"LEDGER.json", ledger)
            print(json.dumps(dict(unit=name, completed_shared_fits=ledger["completed_shared_fits"], units_published=ledger["units_published"], verified_remote_commit=commit)), flush=True)
        command(runner_arguments()+["--verify-complete"], directory, "freeze")
        barrier_commit = publish(PUBLIC/"PREDICTION_FREEZE.json", directory, "prediction_freeze")
        write(PUBLIC/"PUBLICATION_ATTESTATION.json", dict(schema="KIM_INFORMATION_PREDICTION_PUBLICATION_V1",
              status="VERIFIED_BARRIER_PUBLICATION", remote_url=REMOTE, branch=BRANCH,
              barrier_commit=barrier_commit, verified_remote_head_at_barrier=barrier_commit,
              prediction_freeze_sha256=sha(PUBLIC/"PREDICTION_FREEZE.json"), execution_lock_sha256=lock_sha256))
        attest_commit = publish(PUBLIC/"PUBLICATION_ATTESTATION.json", directory, "publication_attestation")
        ledger.update(status="ALL_PREDICTIONS_PUBLISHED_NOT_SCORED", barrier_commit=barrier_commit,
                      attestation_commit=attest_commit)
        write(directory/"LEDGER.json", ledger)
        return ledger
    except BaseException as exc:
        ledger["actual_fit_claims"] = len(list((PRIVATE/"units").glob("*/fits/*/FIT_CLAIM.json")))
        ledger["actual_completed_fit_jobs"] = len(list((PRIVATE/"units").glob("*/fits/*/FIT_DONE.json")))
        ledger.update(status="STOPPED_NO_AUTOMATIC_RETRY", error_class=type(exc).__name__, error=str(exc))
        write(directory/"HALT.json", ledger)
        write(directory/"LEDGER.json", ledger)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    result = run(args.base_commit, args.lock_sha256)
    print(json.dumps({k:v for k,v in result.items() if k != "units"}))


if __name__ == "__main__":
    main()
