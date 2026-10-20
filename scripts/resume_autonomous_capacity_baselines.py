"""Supervised publication recovery; run only untouched units of the old lock.

The estimator, inputs, seeds, selection and fit budget stay frozen. Completed
receipts are hash-verified and skipped, never refitted or forwarded. This file
does not retry failed/interrupted fits or a failed publication automatically.
"""
from __future__ import annotations

import argparse
import json

import orchestrate_autonomous_capacity_baselines as ctl
import run_autonomous_capacity_baselines as run


def plan(lock, lock_sha):
    units = []
    for task in run.TASKS:
        for arm in run.FUNCTIONAL_ARMS:
            units.append(("FUNCTIONAL", dict(unit_id=f"{task}__{arm}", task=task, arm=arm)))
    units.extend(("RIDGE", unit) for unit in run.ridge_units())
    units.extend(("NEURAL", unit) for unit in lock["units"])
    remaining, completed = [], []
    for kind, unit in units:
        identifier = unit["unit_id"]
        if (run.public_directory(identifier) / "source_receipt.json").exists():
            run.checked_receipt(identifier, lock_sha)
            completed.append(identifier)
        else:
            private = run.PRIVATE / identifier
            if private.exists() and any(private.iterdir()):
                raise RuntimeError("UNCOMPLETED_ATTEMPT_NO_AUTOMATIC_RETRY")
            remaining.append((kind, unit))
    return completed, remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    run.torch.set_num_threads(1)
    lock, lock_sha = run.verify_lock()
    completed, remaining = plan(lock, lock_sha)
    print(json.dumps(dict(completed_skipped=len(completed),
        remaining={kind: sum(k == kind for k, _ in remaining) for kind in ("FUNCTIONAL", "RIDGE", "NEURAL")},
        optimizer_updates_in_planning=0)), flush=True)
    if args.plan_only:
        return
    control = json.loads((run.PUBLIC / "PUBLICATION_RECOVERY.json").read_text(encoding="utf-8"))
    if (control["resume_script_sha256"] != run.sha(run.Path(__file__))
            or control["lock_sha256"] != lock_sha
            or control["completed_units_skipped"] != len(completed)
            or control["remaining_neural_fits"] != sum(k == "NEURAL" for k, _ in remaining)
            or control["remaining_closed_form_fits"] != sum(k == "RIDGE" for k, _ in remaining)):
        raise RuntimeError("SUPERVISED_RECOVERY_IDENTITY_OR_REMAINING_BUDGET_CHANGED")
    if ctl.git("branch", "--show-current") != ctl.BRANCH or ctl.git("diff", "--cached", "--name-only"):
        raise RuntimeError("REQUIRES_DEDICATED_BRANCH_AND_EMPTY_INDEX")
    # Untracked new literature/audit files are permitted. Every frozen source,
    # acceptance, data content and completed private artifact is still checked.
    identifiers = ctl.private_identifiers(lock, run.DEFAULT_DATA_ROOT)
    try:
        for kind, unit in remaining:
            run.verify_lock()
            if kind == "FUNCTIONAL":
                run.run_functional(unit["task"], unit["arm"], lock, lock_sha)
            elif kind == "RIDGE":
                run.run_ridge(unit, lock, lock_sha)
            else:
                run.train_unit(unit, lock, lock_sha)
            run.checked_receipt(unit["unit_id"], lock_sha)
            ctl.update_status(lock, lock_sha, "SUPERVISED_RESUME_UNTOUCHED_SOURCE_UNITS")
            ctl.publish(f"Autonomous capacity source continuation: {unit['unit_id']}", identifiers)
        run.verify_lock()
        run.summarize(lock, lock_sha)
        ctl.update_status(lock, lock_sha, "COMPLETE_SOURCE_ONLY_STOP")
        ctl.publish("Autonomous capacity: complete original source budget after publication recovery", identifiers)
    except BaseException:
        ctl.update_status(lock, lock_sha, "STOPPED_FAILURE_OR_PUBLICATION_BLOCK")
        raise


if __name__ == "__main__":
    main()
