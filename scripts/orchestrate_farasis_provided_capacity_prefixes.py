"""Serial fixed-source construction; publish every unit, stop on any failure.

This controller never decodes observations. It does not retry a failed unit or
Git operation. Run only after the reviewed code and preparation are published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/provided_capacity_prefixes"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
REMOTE = "https://github.com/fallenplum/PCSA.git"
REF = "refs/heads/codex/autonomous-research-20261020"
BOUND_PATHS = [
    "scripts/prepare_farasis_provided_capacity_prefixes.py",
    "scripts/orchestrate_farasis_provided_capacity_prefixes.py",
    "tests/test_farasis_provided_capacity_prefixes.py",
    "report/autonomous_research_20261020/farasis_contract/PROVIDED_CAPACITY_PREFIX_PROTOCOL.md",
    "report/autonomous_research_20261020/farasis_contract/PROVIDED_CAPACITY_PREFIX_ACCEPTANCE.json",
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def command(args, label):
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (PRIVATE / "controller" / (label + ".stdout.log")).write_text(proc.stdout, encoding="utf-8")
    (PRIVATE / "controller" / (label + ".stderr.log")).write_text(proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"{label}_EXIT_{proc.returncode}")
    return proc.stdout.strip()


def remote_matches_head(label):
    head = command(["git", "rev-parse", "HEAD"], label + "_head")
    remote = command(["git", "ls-remote", REMOTE, REF], label + "_remote")
    if remote.split() != [head, REF]:
        raise RuntimeError("PCSA_REMOTE_HEAD_NOT_VERIFIED")
    return head


def publish(path, label):
    relative = Path(path).relative_to(ROOT).as_posix()
    command(["git", "add", "--", relative], label + "_add")
    # Unrelated staged work must never accidentally enter a research receipt.
    staged = command(["git", "diff", "--cached", "--name-only"], label + "_staged").splitlines()
    if staged != [relative]:
        raise RuntimeError("UNEXPECTED_OR_EMPTY_STAGED_FILES_NO_COMMIT")
    command(["git", "diff", "--cached", "--check"], label + "_check")
    command(["git", "commit", "-m", "Record provided-capacity prefix " + label], label + "_commit")
    command(["git", "push", REMOTE, "HEAD:" + REF], label + "_push")
    return remote_matches_head(label + "_verify")


def run(base_commit, expected_lock_sha):
    directory = PRIVATE / "controller"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "CLAIM.json").exists():
        raise RuntimeError("CONTROLLER_ALREADY_ATTEMPTED_NO_RETRY")
    if len(base_commit) != 40 or any(c not in "0123456789abcdef" for c in base_commit):
        raise ValueError("FULL_REVIEWED_CODE_COMMIT_REQUIRED")
    if sha(PRIVATE / "LOCK.json") != expected_lock_sha:
        raise ValueError("PREPARATION_LOCK_CHANGED")
    command(["git", "merge-base", "--is-ancestor", base_commit, "HEAD"], "preflight_ancestor")
    for index, path in enumerate(BOUND_PATHS):
        # rev-parse must resolve a tracked blob in the reviewed tree. Canonical
        # Git blob hashes handle legitimate Windows CRLF normalization; the
        # data lock separately binds the actual runtime SHA256 bytes.
        original = command(["git", "rev-parse", base_commit + ":" + path], f"preflight_blob_{index}")
        actual = command(["git", "hash-object", "--path", path, path], f"preflight_current_{index}")
        if original != actual:
            raise RuntimeError("REVIEWED_TRACKED_CODE_BLOB_CHANGED")
    command(["git", "diff", "--exit-code", base_commit, "--", *BOUND_PATHS], "preflight_bound_code")
    if command(["git", "diff", "--cached", "--name-only"], "preflight_staged"):
        raise RuntimeError("STAGED_WORK_PRESENT_BEFORE_CONTROLLER")
    remote_matches_head("preflight")
    for index in range(1, 33):
        unit_directory = PRIVATE / f"F{index:02}"
        if unit_directory.exists() and any(unit_directory.iterdir()):
            raise RuntimeError("FIXED_MATRIX_ALREADY_STARTED_BEFORE_NEW_CONTROLLER")
    write(directory / "CLAIM.json", dict(base_commit=base_commit, lock_sha256=expected_lock_sha,
                                         code_sha256=sha(__file__), automatic_retry=False))
    ledger = dict(status="RUNNING_FIXED_32_SOURCE", units_published=0, data_retries=0, git_retries=0,
                  base_commit=base_commit, lock_sha256=expected_lock_sha, publications=[])
    try:
        for index in range(1, 33):
            alias = f"F{index:02}"
            if (PRIVATE / alias / "DONE.json").exists():
                raise RuntimeError("NEW_CONTROLLER_REQUIRES_UNATTEMPTED_FIXED_MATRIX")
            result = command([sys.executable, "scripts/prepare_farasis_provided_capacity_prefixes.py", "--run-next"], alias + "_build")
            receipt = PUBLIC / "provided_capacity_prefix_units" / (alias + ".json")
            parsed = json.loads(result)
            if parsed.get("unit") != alias or not receipt.exists():
                raise RuntimeError("EXPECTED_SINGLE_FIXED_UNIT_RECEIPT_MISSING")
            commit = publish(receipt, alias)
            ledger["units_published"] += 1
            ledger["publications"].append(dict(unit=alias, receipt_sha256=sha(receipt), verified_remote_commit=commit))
            write(directory / "LEDGER.json", ledger)
            print(json.dumps(dict(unit=alias, status=parsed["status"], constructible=parsed["constructible"],
                                  units_published=ledger["units_published"], verified_remote_commit=commit)), flush=True)
        command([sys.executable, "scripts/prepare_farasis_provided_capacity_prefixes.py", "--run-next"], "completion_no_new_reads")
        completion = PUBLIC / "PROVIDED_CAPACITY_PREFIX_COMPLETION.json"
        ledger.update(status="FIXED_32_SOURCE_COMPLETE_PUBLISHED", completion_commit=publish(completion, "completion"))
        write(directory / "LEDGER.json", ledger)
        return ledger
    except BaseException as error:
        ledger.update(status="STOPPED_NO_AUTOMATIC_RETRY", error_class=type(error).__name__, error=str(error),
                      timestamp_UTC=datetime.now(timezone.utc).isoformat())
        write(directory / "LEDGER.json", ledger)
        write(directory / "HALT.json", ledger)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    result = run(args.base_commit, args.lock_sha256)
    print(json.dumps({k: v for k, v in result.items() if k != "publications"}, indent=2))


if __name__ == "__main__":
    main()
