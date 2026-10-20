"""Publish each of twelve locked source information units, without retries.

Does not decode observations or score. Root/remote attestation is emitted only
after all fixed prediction grids and the barrier have been pushed and verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/provided_capacity_observation_information_v2"
PUBLIC = ROOT / "results/autonomous_research_20261020/farasis_capacity_observation_information_v2"
REMOTE = "https://github.com/fallenplum/PCSA.git"
REF = "refs/heads/codex/autonomous-research-20261020"
BOUND_PATHS = [
    'scripts/run_farasis_capacity_observation_information.py',
    'scripts/farasis_capacity_information_core.py',
    'scripts/orchestrate_farasis_capacity_observation_information.py',
    'scripts/qualify_farasis_capacity_observations.py',
    'scripts/qualify_farasis_provided_capacity_product.py',
    'scripts/adjudicate_farasis_structural_empty_v2.py',
    'tests/test_farasis_capacity_information_core.py',
    'tests/test_farasis_capacity_observation_information_runner.py',
    'tests/test_farasis_capacity_observations.py',
    'tests/test_farasis_structural_empty_adjudication_v2.py',
    'report/autonomous_research_20261020/farasis_contract/observation_product_v2/INFORMATION_PROTOCOL.md',
    'report/autonomous_research_20261020/farasis_contract/observation_product_v2/INFORMATION_RUNNER_ACCEPTANCE.json',
    'report/autonomous_research_20261020/farasis_contract/observation_product_v2/PROTOCOL.md',
    'report/autonomous_research_20261020/farasis_contract/observation_product_v2/ACCEPTANCE.json',
    'report/autonomous_research_20261020/farasis_contract/structural_empty_adjudication_v2/PROTOCOL.md',
    'report/autonomous_research_20261020/farasis_contract/structural_empty_adjudication_v2/ACCEPTANCE.json',
    'report/autonomous_research_20261020/farasis_contract/INFORMATION_CORE_ACCEPTANCE.json',
]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def command(args, label):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    directory = PRIVATE / "controller"
    (directory / (label + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
    (directory / (label + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{label}_EXIT_{result.returncode}")
    return result.stdout.strip()


def verify_remote(label):
    current = command(["git", "rev-parse", "HEAD"], label + "_head")
    remote = command(["git", "ls-remote", REMOTE, REF], label + "_remote")
    if remote.split() != [current, REF]:
        raise RuntimeError("EXPLICIT_PCSA_REMOTE_HEAD_MISMATCH")
    return current


def publish(path, label):
    relative = Path(path).relative_to(ROOT).as_posix()
    command(["git", "add", "--", relative], label + "_add")
    if command(["git", "diff", "--cached", "--name-only"], label + "_staged").splitlines() != [relative]:
        raise RuntimeError("UNEXPECTED_OR_EMPTY_STAGING_NO_COMMIT")
    command(["git", "diff", "--cached", "--check"], label + "_check")
    command(["git", "commit", "-m", "Record locked capacity observation information " + label], label + "_commit")
    command(["git", "push", REMOTE, "HEAD:" + REF], label + "_push")
    return verify_remote(label + "_verified")


def run(base_commit, lock_sha):
    directory = PRIVATE / "controller"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "CLAIM.json").exists():
        raise RuntimeError("CONTROLLER_PREVIOUSLY_ATTEMPTED_NO_RETRY")
    if len(base_commit) != 40 or any(c not in "0123456789abcdef" for c in base_commit):
        raise ValueError("FULL_REVIEWED_COMMIT_REQUIRED")
    if sha(PRIVATE / "LOCK.json") != lock_sha:
        raise RuntimeError("INFORMATION_PRIVATE_LOCK_CHANGED")
    public_lock = read(PUBLIC / "INFORMATION_LOCK.json")
    if public_lock["private_lock_sha256"] != lock_sha or public_lock["fit_budget"] != 192:
        raise RuntimeError("PUBLIC_INFORMATION_BUDGET_OR_LOCK_CHANGED")
    names = [u["unit"] for u in public_lock["tasks"]]
    expected = [f"{arm}_F{fold}" for fold in range(4) for arm in ("H", "IT", "ITV")]
    if names != expected:
        raise RuntimeError("FIXED_TWELVE_UNIT_ORDER_CHANGED")
    if (PRIVATE / "HALT.json").exists():
        raise RuntimeError("PRIOR_RUNNER_FAILURE_NO_RETRY")
    for name in names:
        path = PRIVATE / name
        if path.exists() and any(path.iterdir()):
            raise RuntimeError("NEW_CONTROLLER_REQUIRES_UNATTEMPTED_TWELVE_MATRIX")
    command(["git", "merge-base", "--is-ancestor", base_commit, "HEAD"], "base_ancestor")
    for i, path in enumerate(BOUND_PATHS):
        blob = command(["git", "rev-parse", base_commit + ":" + path], f"base_blob_{i}")
        current = command(["git", "hash-object", "--path", path, path], f"current_blob_{i}")
        if blob != current:
            raise RuntimeError("TRACKED_REVIEWED_EXECUTION_CODE_CHANGED")
    command(["git", "diff", "--exit-code", base_commit, "--", *BOUND_PATHS], "bound_diff")
    if command(["git", "diff", "--cached", "--name-only"], "initial_staged"):
        raise RuntimeError("STAGED_WORK_PRESENT_BEFORE_CONTROLLER")
    lock_path = (PUBLIC / "INFORMATION_LOCK.json").relative_to(ROOT).as_posix()
    published_lock = command(["git", "rev-parse", "HEAD:" + lock_path], "published_lock_blob")
    current_lock = command(["git", "hash-object", "--path", lock_path, lock_path], "current_lock_blob")
    if published_lock != current_lock:
        raise RuntimeError("PUBLIC_INFORMATION_LOCK_NOT_COMMITTED_IN_HEAD")
    verify_remote("initial")
    write(directory / "CLAIM.json", dict(base_commit=base_commit, lock_sha256=lock_sha,
                                         script_sha256=sha(__file__), automatic_retry=False))
    ledger = dict(status="RUNNING_TWELVE_SOURCE_UNITS", units_published=0, formal_fits_completed=0,
                  fit_retries=0, git_retries=0, units=[], base_commit=base_commit, lock_sha256=lock_sha)
    try:
        for name in names:
            result = json.loads(command([sys.executable, "scripts/run_farasis_capacity_observation_information.py", "--run-next"], name + "_fit"))
            if result.get("unit") != name or result.get("completed_fits") != 16:
                raise RuntimeError("EXPECTED_SINGLE_SIXTEEN_FIT_UNIT_NOT_RETURNED")
            ledger["formal_fits_completed"] += 16
            ledger["pending_unpublished_unit"] = name
            write(directory / "LEDGER.json", ledger)
            path = PUBLIC / "units" / (name + ".json")
            commit = publish(path, name)
            ledger["units_published"] += 1
            ledger.pop("pending_unpublished_unit", None)
            ledger["units"].append(dict(unit=name, receipt_sha256=sha(path), verified_remote_commit=commit))
            write(directory / "LEDGER.json", ledger)
            print(json.dumps(dict(unit=name, units_published=ledger["units_published"],
                                  formal_fits_completed=ledger["formal_fits_completed"], verified_remote_commit=commit)), flush=True)
        command([sys.executable, "scripts/run_farasis_capacity_observation_information.py", "--run-next"], "freeze_barrier_no_fits")
        path = PUBLIC / "PREDICTION_BARRIER.json"
        commit = publish(path, "prediction_barrier")
        attestation = dict(status="PUBLISHED", published_commit=commit, remote=REMOTE, branch_ref=REF,
                           prediction_barrier_sha256=sha(path), public_lock_sha256=sha(PUBLIC / "INFORMATION_LOCK.json"),
                           all_12_units_frozen=True, verified_remote_sha=commit, scoring_started=False)
        write(PUBLIC / "PUBLICATION_ATTESTATION.json", attestation)
        final_commit = publish(PUBLIC / "PUBLICATION_ATTESTATION.json", "barrier_attestation")
        ledger.update(status="ALL_PREDICTIONS_PUBLISHED_NOT_SCORED", barrier_commit=commit,
                      attestation_commit=final_commit, global_scoring_calls=0)
        write(directory / "LEDGER.json", ledger)
        return ledger
    except BaseException as error:
        # A failed fit or publication can leave real completed work. Count the
        # durable fitting ledger, rather than equating published with trained.
        fit_ledgers = [read(PRIVATE / name / "TRAINING_LEDGER.json") for name in names
                       if (PRIVATE / name / "TRAINING_LEDGER.json").exists()]
        ledger["formal_fit_attempts"] = sum(x["attempted_fits"] for x in fit_ledgers)
        ledger["formal_fits_completed"] = sum(x["completed_fits"] for x in fit_ledgers)
        ledger.update(status="STOPPED_NO_AUTOMATIC_RETRY", error_class=type(error).__name__, error=str(error))
        write(directory / "LEDGER.json", ledger)
        write(directory / "HALT.json", ledger)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    result = run(args.base_commit, args.lock_sha256)
    print(json.dumps({k: v for k, v in result.items() if k != "units"}, indent=2))


if __name__ == "__main__":
    main()
