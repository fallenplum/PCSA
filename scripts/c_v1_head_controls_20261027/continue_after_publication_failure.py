"""Explicit operational continuation after the first unit's push failure.

The scientific lock and original worker are unchanged. One completed fit is
retained; exactly the untouched 23-unit suffix runs once, in original order.
Any new failure stops this driver without retry. Old failure evidence survives.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from scripts.c_v1_head_controls_20261027 import run as base

LOCK_SHA = "75d9084e96b2489e59b17497e9c683e7ae839ca3e0b6785da5d6d90721459fa8"
FAILURE_SHA = "de7b06ae11e556c273a3bfce6d42d0487cba48a15999283e911cca2abd137267"
FIRST_COMMIT = "d6f0a55b736654a980823434ec0f6330ee069f72"
FORMAL_COMMIT = "395522a7bd94bc99ce0720997c24a73b1e111896"
SCRIPT = f"scripts/{base.STAGE}/continue_after_publication_failure.py"
TEST = f"scripts/{base.STAGE}/test_publication_continuation.py"
PLAN = f"results/{base.STAGE}/OPERATIONAL_CONTINUATION.json"


def private(name):
    return base.inside(base.PRIVATE, name)


def publication_paths():
    return [SCRIPT, TEST, PLAN]


def captured_git(*args):
    """Same Git options as the frozen publisher; keep failed stderr privately."""
    process = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
        "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2", *args],
        cwd=base.ROOT, env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), capture_output=True, check=False)
    if process.returncode != 0:
        base.write(private(f"continuation_git_errors/{time.time_ns()}.json"), {
            "status": "FAILED_SINGLE_GIT_CALL_NO_AUTOMATIC_RETRY", "args": list(args),
            "returncode": process.returncode,
            "stdout": process.stdout.decode("utf-8", errors="replace"),
            "stderr": process.stderr.decode("utf-8", errors="replace")})
        raise ValueError("GIT_FAILED_" + args[0] + "_" + str(process.returncode))
    return process.stdout


@contextmanager
def operational_io():
    old_git = base.git
    base.git = captured_git
    try:
        yield
    finally:
        base.git = old_git


def original_state():
    """Metadata and opaque byte hashes only; never decode a checkpoint/array."""
    lock, lock_sha = base.checked_formal(LOCK_SHA)
    base.require(lock_sha == LOCK_SHA and base.sha(private("PIPELINE_FAILED.json")) == FAILURE_SHA,
                 "EXACT_ORIGINAL_LOCK_AND_FAILURE_REQUIRED")
    failure = base.read(private("PIPELINE_FAILED.json"))
    first = lock["units"][0]
    expected = {"error": "GIT_FAILED_push_128", "completed_formal_fits": 1,
        "published_formal_fits": 0, "started_formal_fits": 1, "not_started_formal_fits": 23,
        "failed_or_unconfirmed_started": 0, "protocol_lock_sha256": lock_sha,
        "unit_id": first["unit_id"], "inner_evaluations": 0, "outer_evaluations": 0}
    base.require(all(failure.get(k) == value for k, value in expected.items()),
                 "ONLY_FIRST_UNIT_PUBLICATION_PUSH_FAILURE_SUPPORTED")
    original_exit = base.read(private("ORIGINAL_PIPELINE_EXTERNAL_RECEIPT.json"))
    base.require(type(original_exit.get("actual_process_returncode")) is int and
        original_exit["actual_process_returncode"] == 1 and
        original_exit.get("original_pipeline_failure_sha256") == FAILURE_SHA,
        "ORIGINAL_PIPELINE_ACTUAL_FAILED_EXIT_REQUIRED")
    formal = base.verified_formal_gate()
    claim = base.read(private("PIPELINE_CLAIM.json"))
    base.require(formal["commit"] == FORMAL_COMMIT == claim.get("published_code_commit") and
        claim.get("protocol_lock_sha256") == lock_sha and
        claim.get("units") == [u["unit_id"] for u in lock["units"]], "ORIGINAL_PERMIT_IDENTITY_CHANGED")
    paths = base.unit_paths(first)
    external = base.read(paths["receipt"])
    receipt = base.verify_completed(first, external, lock_sha)
    published = base.verify_publication(paths["publication"], exact_paths=[base.relative(paths["public"])])
    base.require(published["commit"] == FIRST_COMMIT and published.get("parent") == FORMAL_COMMIT,
                 "EXACT_REPAIRED_FIRST_PUBLICATION_REQUIRED")
    return lock, external, receipt


def preserved_files(first, receipt):
    paths = base.unit_paths(first)
    names = [private(n) for n in ("PIPELINE_FAILED.json", "PIPELINE_CLAIM.json", "PROGRESS.json",
        "CURRENT_EXECUTION.json", "ORIGINAL_PIPELINE_EXTERNAL_RECEIPT.json")]
    names += [paths[k] for k in ("permit", "consumed", "receipt", "publication", "stdout", "stderr")]
    names += [paths["publication"].with_suffix(s) for s in (".claim.json", ".local_commit.json")]
    names += [paths["output"] / name for name in ("receipt.json", "DONE.json", *receipt["private_artifact_sha256"])]
    return {p.resolve().relative_to(base.PRIVATE.resolve()).as_posix(): base.sha(p) for p in names}


def no_closeout():
    names = ("PIPELINE_DONE.json", "CONTINUATION_CLAIM.json", "CONTINUATION_DONE.json",
             "CONTINUATION_FAILED.json", "publication/barrier.json", "publication/final.json", "finalization/CLAIM.json")
    base.require(not any(private(n).exists() for n in names) and
        not (base.PUBLIC / "TRAINING_COMPLETION.json").exists(), "CONTINUATION_ALREADY_ATTEMPTED_OR_CLOSED")


def prepare():
    with operational_io():
        no_closeout()
        lock, _, receipt = original_state()
        for unit in lock["units"][1:]:
            base.untouched(unit)
            base.require(not private("worker_failures/" + unit["unit_id"] + ".json").exists(),
                         "REMAINING_UNIT_HAS_FAILURE_RECORD")
        source_hashes = {name: base.safe_public_file(name)["sha256"] for name in (SCRIPT, TEST)}
        plan = {"status": "FROZEN_PUBLICATION_FAILURE_ONLY_CONTINUATION", "stage": base.STAGE,
            "reason": "Original first fit succeeded; only Git push failed. No metric triggered this operational change.",
            "original_protocol_lock_sha256": LOCK_SHA, "original_pipeline_failure_sha256": FAILURE_SHA,
            "original_formal_publication_commit": FORMAL_COMMIT, "first_publication_commit": FIRST_COMMIT,
            "first_completed_unit_id": lock["units"][0]["unit_id"], "first_fit_retrained": False,
            "remaining_units": lock["units"][1:], "remaining_formal_fits": 23, "total_formal_fit_limit": 24,
            "operational_source_sha256": source_hashes, "preserved_private_sha256": preserved_files(lock["units"][0], receipt),
            "original_worker_unchanged": True, "same_training_contract": lock["training_contract"],
            "same_final_public_paths": lock["final_public_paths"], "automatic_retries": 0,
            "inner_evaluations": 0, "outer_evaluations": 0,
            "git_error_capture": "Private stdout/stderr capture around the unchanged original publisher; one call, no retry."}
        base.public_guard(plan)
        base.write(base.ROOT / PLAN, plan)
        return plan


def checked_plan(*, fresh=False):
    plan = base.read(base.ROOT / PLAN)
    lock, _, receipt = original_state()
    base.require(plan.get("status") == "FROZEN_PUBLICATION_FAILURE_ONLY_CONTINUATION" and
        plan.get("stage") == base.STAGE and plan.get("original_protocol_lock_sha256") == LOCK_SHA and
        plan.get("original_pipeline_failure_sha256") == FAILURE_SHA and
        plan.get("original_formal_publication_commit") == FORMAL_COMMIT and
        plan.get("first_publication_commit") == FIRST_COMMIT and
        plan.get("first_completed_unit_id") == lock["units"][0]["unit_id"] and
        plan.get("remaining_units") == lock["units"][1:] and len(plan["remaining_units"]) == 23 and
        plan.get("remaining_formal_fits") == 23 and plan.get("total_formal_fit_limit") == 24 and
        plan.get("same_training_contract") == lock["training_contract"] and
        plan.get("same_final_public_paths") == lock["final_public_paths"] and
        plan.get("first_fit_retrained") is False and plan.get("original_worker_unchanged") is True and
        plan.get("automatic_retries") == plan.get("inner_evaluations") == plan.get("outer_evaluations") == 0,
        "OPERATIONAL_PLAN_CONTRACT_CHANGED")
    base.require(set(plan["operational_source_sha256"]) == {SCRIPT, TEST}, "EXACT_OPERATIONAL_SOURCE_SET_REQUIRED")
    for name, expected in plan["operational_source_sha256"].items():
        base.require(base.safe_public_file(name)["sha256"] == expected, "OPERATIONAL_SOURCE_CHANGED")
    base.require(plan.get("preserved_private_sha256") == preserved_files(lock["units"][0], receipt),
                 "ORIGINAL_EXECUTION_EVIDENCE_CHANGED")
    if fresh:
        no_closeout()
        for unit in lock["units"][1:]:
            base.untouched(unit)
            base.require(not private("worker_failures/" + unit["unit_id"] + ".json").exists(),
                         "REMAINING_UNIT_HAS_FAILURE_RECORD")
    return plan, lock


def publish():
    with operational_io():
        checked_plan(fresh=True)
        return base.publish(publication_paths(), private("publication/continuation_operation.json"),
            "research: disclose publication-only continuation of 23 frozen C-v1 head fits")


def progress(status, completed, published, started, unit=None):
    value = {"status": status, "completed_formal_fits": len(completed), "published_formal_fits": len(published),
        "started_formal_fits": len(started), "not_started_formal_fits": 24 - len(started),
        "failed_or_unconfirmed_started": len(started) - len(completed), "unit_id": unit,
        "continued_new_fit_limit": 23, "retained_completed_fits": 1,
        "automatic_retry_allowed": False, "inner_evaluations": 0, "outer_evaluations": 0}
    for name in ("CONTINUATION_PROGRESS.json", "CONTINUATION_CURRENT_EXECUTION.json"):
        target = private(name)
        temporary = target.with_suffix(".tmp")
        base.write(temporary, value)
        os.replace(temporary, target)
    print(__import__("json").dumps(value), flush=True)
    return value


def execute():
    with operational_io():
        plan, lock = checked_plan(fresh=True)
        operation = base.verify_publication(private("publication/continuation_operation.json"), exact_paths=publication_paths())
        base.require(base.git("rev-parse", "HEAD").decode().strip() == operation["commit"],
                     "OPERATIONAL_PUBLICATION_MUST_BE_CURRENT_AT_LAUNCH")
        plan_sha = base.sha(base.ROOT / PLAN)
        base.write(private("CONTINUATION_CLAIM.json"), {"status": "CLAIMED_REMAINING_23_EXACT_ORIGINAL_UNITS",
            "pid": os.getpid(), "protocol_lock_sha256": LOCK_SHA, "operational_plan_sha256": plan_sha,
            "operational_publication_commit": operation["commit"], "published_code_commit": FORMAL_COMMIT,
            "remaining_units": [u["unit_id"] for u in plan["remaining_units"]]})
        first = lock["units"][0]
        completed = {first["unit_id"]: base.read(base.unit_paths(first)["receipt"])}
        published, started = {first["unit_id"]}, [first["unit_id"]]
        try:
            for unit in plan["remaining_units"]:
                base.require(base.sha(base.ROOT / PLAN) == plan_sha, "OPERATIONAL_PLAN_BYTES_CHANGED")
                checked_plan()
                base.untouched(unit)
                uid, paths = unit["unit_id"], base.unit_paths(unit)
                base.write(paths["permit"], {"unit_id": uid, "protocol_lock_sha256": LOCK_SHA,
                    "published_code_commit": FORMAL_COMMIT})
                paths["stdout"].parent.mkdir(parents=True, exist_ok=True)
                started.append(uid)
                progress("RUNNING_REMAINING_ORIGINAL_SOURCE_HEAD_UNIT", completed, published, started, uid)
                began = time.time()
                with paths["stdout"].open("x", encoding="utf-8") as out, paths["stderr"].open("x", encoding="utf-8") as err:
                    process = subprocess.run([sys.executable, "-B", "-m", f"scripts.{base.STAGE}.run", "worker",
                        "--unit", uid, "--lock-sha", LOCK_SHA], cwd=base.ROOT, stdout=out, stderr=err,
                        env=dict(os.environ, PYTHONUNBUFFERED="1"), check=False)
                base.require(type(process.returncode) is int, "ACTUAL_INTEGER_EXTERNAL_EXIT_REQUIRED")
                model_receipt = paths["output"] / "receipt.json"
                external = {"status": "COMPLETED_EXTERNAL_PROCESS" if process.returncode == 0 else "FAILED_EXTERNAL_PROCESS",
                    "returncode": process.returncode, "unit_id": uid, "protocol_lock_sha256": LOCK_SHA,
                    "model_receipt_sha256": base.sha(model_receipt) if model_receipt.is_file() else None,
                    "walltime_seconds": time.time() - began, "operational_plan_sha256": plan_sha}
                base.write(paths["receipt"], external)
                receipt = base.verify_completed(unit, external, LOCK_SHA)
                completed[uid] = external
                public = {**receipt, "external_returncode": 0, "model_receipt_sha256": external["model_receipt_sha256"]}
                base.public_guard(public)
                base.write(paths["public"], public)
                base.publish([base.relative(paths["public"])], paths["publication"], "research: record completed C-v1 head fit " + uid)
                base.verify_publication(paths["publication"], exact_paths=[base.relative(paths["public"])])
                published.add(uid)
                progress("CONTINUED_SOURCE_HEAD_UNIT_COMPLETE_AND_PUBLISHED", completed, published, started, uid)
            base.require(len(completed) == len(published) == len(started) == 24, "ALL_24_REAL_EXITS_AND_PUBLICATIONS_REQUIRED")
            base.require(base.sha(base.ROOT / PLAN) == plan_sha, "OPERATIONAL_PLAN_BYTES_CHANGED")
            checked_plan()
            for unit in lock["units"]:
                paths = base.unit_paths(unit)
                base.require(base.read(paths["receipt"]) == completed[unit["unit_id"]], "EXTERNAL_RECEIPT_CHANGED")
                base.verify_completed(unit, completed[unit["unit_id"]], LOCK_SHA)
                base.verify_publication(paths["publication"], exact_paths=[base.relative(paths["public"])])
            barrier = base.PUBLIC / "TRAINING_COMPLETION.json"
            base.write(barrier, {"status": "ALL_24_SOURCE_HEAD_FITS_COMPLETED_AND_PUBLISHED_BEFORE_UNIFORM_SCORING",
                "completed": 24, "failed": 0, "not_started": 0, "protocol_lock_sha256": LOCK_SHA,
                "inner_evaluations": 0, "outer_evaluations": 0})
            base.publish([base.relative(barrier)], private("publication/barrier.json"), "research: seal all 24 C-v1 head fits before uniform scoring")
            base.verify_publication(private("publication/barrier.json"), exact_paths=[base.relative(barrier)])
            final = base._finalizer().finalize(lock, private_root=base.PRIVATE, public_root=base.PUBLIC)
            base.require(len(final["public_paths"]) == len(lock["final_public_paths"]) and
                set(final["public_paths"]) == set(lock["final_public_paths"]), "EXACT_FROZEN_FINAL_PUBLIC_PATHS_REQUIRED")
            final_pub = base.publish(final["public_paths"], private("publication/final.json"),
                "research: publish matched C-v1 frozen-encoder head controls")
            base.verify_publication(private("publication/final.json"), exact_paths=lock["final_public_paths"])
            base.require(base.sha(base.ROOT / PLAN) == plan_sha, "OPERATIONAL_PLAN_BYTES_CHANGED")
            checked_plan()
            done = {"status": "COMPLETE_24_SOURCE_HEAD_FITS_AND_UNIFORM_SCORING_AFTER_PUBLICATION_ONLY_CONTINUATION",
                "completed": 24, "failed": 0, "not_started": 0, "retained_completed_fits": 1,
                "continued_formal_fits": 23, "protocol_lock_sha256": LOCK_SHA, "operational_plan_sha256": plan_sha,
                "original_pipeline_failure_sha256": FAILURE_SHA, "original_failure_preserved": True,
                "final_publication_commit": final_pub["commit"], "automatic_retries": 0,
                "debug_optimizer_updates": 0, "new_backbones": 0, "inner_evaluations": 0, "outer_evaluations": 0}
            base.write(private("CONTINUATION_DONE.json"), done)
            progress(done["status"], completed, published, started)
            return done
        except BaseException as error:
            state = progress("STOPPED_CONTINUATION_NO_AUTOMATIC_RETRY", completed, published, started, started[-1])
            cost_path = base.unit_paths(next(u for u in lock["units"] if u["unit_id"] == started[-1]))["output"] / "attempt.json"
            base.write(private("CONTINUATION_FAILED.json"), {**state, "protocol_lock_sha256": LOCK_SHA,
                "operational_plan_sha256": plan_sha, "original_pipeline_failure_sha256": FAILURE_SHA,
                "actual_last_unit_cost": base.read(cost_path) if cost_path.is_file() else None,
                "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish", "execute"))
    args = parser.parse_args()
    {"prepare": prepare, "publish": publish, "execute": execute}[args.action]()


if __name__ == "__main__":
    main()
