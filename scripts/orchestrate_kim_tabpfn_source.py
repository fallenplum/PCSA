"""Serial fixed TabPFN contexts, per-unit PCSA publication, then prediction barrier.
Derived from the locked information controller; that file is unchanged.

No target decoding/scoring in this controller. No context or publication retries.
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
PUBLIC = ROOT / "results/autonomous_research_20261020/kim_tabpfn_source_v1/training"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/kim_tabpfn_source_v1/training"
CHILD_PYTHON = ROOT / '.cache/autonomous_research_20261020/kim_tabpfn_source_v1/environment/venv/Scripts/python.exe'
BOUND = ["scripts/run_kim_tabpfn_source.py", "scripts/qualify_kim_tabpfn.py",
         "scripts/kim_information_features.py", "scripts/kim_operation_baseline_core.py",
         "scripts/score_kim_tabpfn_source.py", "scripts/orchestrate_kim_tabpfn_source.py",
         "report/autonomous_research_20261020/kim_tabpfn_source_v1/FORMAL_PROTOCOL.md"]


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
    command(["git", "commit", "-m", "Record fixed Kim TabPFN context " + label], directory, label+"_commit")
    command(["git", "push", REMOTE, "HEAD:"+REF], directory, label+"_push")
    return verify_remote(directory, label+"_verified")


def runner_arguments():
    return [str(CHILD_PYTHON), "scripts/run_kim_tabpfn_source.py",
            "--private-root", str(PRIVATE), "--public-root", str(PUBLIC)]


def observed_unit_accounting(units):
    """Reconcile persisted counters even when a failed child never returned JSON."""
    keys = ('context_fit_attempts', 'completed_context_fits', 'prediction_attempts',
            'completed_predictions', 'optimizer_updates')
    totals = {key: 0 for key in keys}
    observed, errors = 0, []
    for unit in units:
        path = PRIVATE / 'units' / unit['unit'] / 'RUNTIME_LEDGER.json'
        if not path.exists():
            continue
        try:
            counters = read(path)['counters']
            if any(type(counters.get(key)) is not int or counters[key] < 0 for key in keys):
                raise ValueError('MALFORMED_PERSISTED_COUNTER')
            for key in keys:
                totals[key] += counters[key]
            observed += 1
        except Exception as error:
            errors.append(dict(unit=unit['unit'], error_class=type(error).__name__))
    return dict(totals=totals, unit_ledgers_observed=observed, audit_errors=errors,
                scope='persisted counters including failed units; abrupt process loss can understate unpersisted work')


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
    if len(units) != 12 or any(u["expected_fits"] != 1 for u in units):
        raise ValueError("REGISTERED_MATRIX_CHANGED")
    if [u["unit"] for u in units] != [f"T{i:03d}" for i in range(1,13)]:
        raise ValueError("REGISTERED_UNIT_ORDER_CHANGED")
    if command(["git", "diff", "--cached", "--name-only"], directory, "initial_staging"):
        raise ValueError("STAGING_PRESENT_BEFORE_CONTROLLER")
    if command(["git", "branch", "--show-current"], directory, "initial_branch") != BRANCH:
        raise ValueError("RESEARCH_BRANCH_IDENTITY_CHANGED")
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
    ledger = dict(status="RUNNING_SOURCE_CONTEXTS", context_fits_completed=0, units_published=0,
                  base_commit=base_commit, lock_sha256=lock_sha256, units=[], scoring_calls=0)
    try:
        for unit in units:
            name = unit["unit"]
            result = json.loads(command(runner_arguments()+["--run-unit", name, "--published-lock-sha256", lock_sha256], directory, name+"_fit"))
            if result["status"] != "COMPLETE" or result["unit_spec"]["unit"] != name or result["context_fits_completed"] != 1:
                raise RuntimeError("UNIT_COMPLETION_DOES_NOT_MATCH_REGISTERED_FITS")
            if result["heldout_target_decodes"] != 0:
                raise RuntimeError("HELDOUT_TARGET_DECODE_BEFORE_BARRIER")
            if result["context_fits_attempted"] != 1 or result["optimizer_updates"] != 0 or result["prediction_calls"] != 2:
                raise RuntimeError("REGISTERED_CONTEXT_OR_INFERENCE_ACCOUNTING_CHANGED")
            ledger["context_fits_completed"] += result["context_fits_completed"]
            ledger["pending_publication"] = name
            write(directory/"LEDGER.json", ledger)
            path = PUBLIC/"units"/(name+".json")
            commit = publish(path, directory, name)
            ledger["units_published"] += 1
            ledger["units"].append(dict(unit=name, receipt_sha256=sha(path), verified_remote_commit=commit))
            ledger.pop("pending_publication")
            write(directory/"LEDGER.json", ledger)
            print(json.dumps(dict(unit=name, context_fits_completed=ledger["context_fits_completed"], units_published=ledger["units_published"], verified_remote_commit=commit)), flush=True)
        command(runner_arguments()+["--verify-complete"], directory, "freeze")
        barrier_commit = publish(PUBLIC/"PREDICTION_FREEZE.json", directory, "prediction_freeze")
        write(PUBLIC/"PUBLICATION_ATTESTATION.json", dict(schema="KIM_TABPFN_PREDICTION_PUBLICATION_V1",
              status="VERIFIED_BARRIER_PUBLICATION", remote_url=REMOTE, branch=BRANCH,
              barrier_commit=barrier_commit, verified_remote_head_at_barrier=barrier_commit,
              prediction_freeze_sha256=sha(PUBLIC/"PREDICTION_FREEZE.json"), execution_lock_sha256=lock_sha256))
        attest_commit = publish(PUBLIC/"PUBLICATION_ATTESTATION.json", directory, "publication_attestation")
        ledger.update(status="ALL_PREDICTIONS_PUBLISHED_NOT_SCORED", barrier_commit=barrier_commit,
                      attestation_commit=attest_commit)
        write(directory/"LEDGER.json", ledger)
        return ledger
    except BaseException as exc:
        ledger["actual_unit_claims"] = len(list((PRIVATE/"units").glob("*/CLAIM.json")))
        ledger["actual_completed_units"] = len(list((PRIVATE/"units").glob("*/DONE.json")))
        ledger["observed_unit_accounting_including_failed"] = observed_unit_accounting(units)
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
