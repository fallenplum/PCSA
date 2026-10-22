"""Registered I/O adapter and one exact-cursor continuation; no fit retry."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    import os
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import torch
from threadpoolctl import threadpool_limits

import reference_transfer_common as c
import reference_transfer_exact_resume as exact
import reference_transfer_safe_io as safeio
import run_reference_transfer as original

RECOVERY = c.PRIVATE / "engineering_recovery_v1"
RECOVERY_LOCK = c.PUBLIC / "ENGINEERING_RECOVERY_LOCK.json"
SNAPSHOT = RECOVERY / "pre_interruption_snapshot"
UNIT_ID = "F003__HMR__seed42"
ORIGINAL_LOCK_SHA = "7f096290660e5d8f567d38d842af1c9355cdb78333eb819bb2e35238c176dfda"


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def source_paths():
    names = ("scripts/autonomous_research_20261020/recover_reference_transfer_io.py",
             "scripts/autonomous_research_20261020/reference_transfer_exact_resume.py",
             "scripts/autonomous_research_20261020/reference_transfer_safe_io.py",
             "scripts/autonomous_research_20261020/audit_reference_transfer_interruption.py",
             "tests/test_reference_transfer_exact_resume.py", "tests/test_reference_transfer_safe_io.py",
             "tests/test_reference_transfer_recovery.py")
    return {name: ROOT / name for name in names}


def reviews():
    return {name: c.REPORT / name for name in ("ENGINEERING_RECOVERY_PROTOCOL.md", "RECOVERY_METHOD_REVIEW.md", "INTERRUPTION_AND_RECOVERY_BOUNDARY.md")}


def verify_snapshot(audit):
    path = SNAPSHOT / "SNAPSHOT_MANIFEST.json"
    need(c.sha(path) == audit["snapshot_manifest_sha256"], "PRESERVED_SNAPSHOT_MANIFEST_CHANGED")
    manifest = c.read(path)
    need(manifest["unit_id"] == UNIT_ID and manifest["files"] == audit["snapshot_files"], "SNAPSHOT_MEMBERSHIP_CHANGED")
    for row in manifest["files"]:
        file = (SNAPSHOT / row["snapshot_relative_path"]).resolve()
        need(file.is_relative_to(SNAPSHOT.resolve()) and c.sha(file) == row["sha256"], "PRESERVED_INTERRUPTION_ARTIFACT_CHANGED")
    return manifest


def current_complete():
    output = []
    for unit in c.units():
        if c.receipt_path(unit).exists():
            receipt = original.checked_receipt(unit, ORIGINAL_LOCK_SHA)
            output.append((unit, receipt))
    return output


def check_acceptance():
    path = c.REPORT / "RECOVERY_ENGINEERING_ACCEPTANCE.json"
    value = c.read(path)
    need(value.get("status") == "PASS" and value.get("optimizer_updates") == 0 and
         value.get("source_sha256") == {name: c.sha(p) for name, p in source_paths().items()}, "RECOVERY_ACCEPTANCE_NOT_PASS_OR_CHANGED")


def plan():
    need(not RECOVERY_LOCK.exists() and not (RECOVERY / "PLAN_CLAIM.json").exists(), "DO_NOT_OVERWRITE_RECOVERY_PLAN")
    original_lock, lock_sha = c.verify_lock()
    need(lock_sha == ORIGINAL_LOCK_SHA, "ORIGINAL_SCIENTIFIC_LOCK_CHANGED")
    check_acceptance()
    audit = c.read(c.PUBLIC / "INTERRUPTION_AUDIT.json")
    need(audit["status"] == "PASS_READ_ONLY_INTERRUPTION_AUDIT_NOT_RESUMED" and audit["lock_sha256"] == lock_sha,
         "PASS_INTERRUPTION_AUDIT_REQUIRED")
    verify_snapshot(audit)
    unit = next(u for u in c.units() if u["unit_id"] == UNIT_ID)
    for row in audit["snapshot_files"]:
        source = c.PRIVATE / "logs" / row["source_basename"] if row["snapshot_relative_path"].startswith("log/") else c.private_run(unit) / row["source_basename"]
        need(c.sha(source) == row["sha256"], "INTERRUPTED_CURRENT_STATE_CHANGED_BEFORE_PLAN")
    completed = current_complete()
    need(len(completed) == 22 and sum(r["attempt"]["completed_formal_fits"] for _, r in completed) == 30,
         "UNEXPECTED_COMPLETED_COHORT_BEFORE_RECOVERY")
    need(not c.receipt_path(unit).exists() and not (c.private_run(unit)/"ENGINEERING_RESUME_CLAIM.json").exists(), "CONTINUATION_ALREADY_ATTEMPTED")
    RECOVERY.mkdir(parents=True, exist_ok=True)
    with (RECOVERY / "PLAN_CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"original_lock_sha256": lock_sha}, stream); stream.write("\n")
    frozen = {"status": "FROZEN_ONE_EXACT_CURSOR_IO_CONTINUATION", "original_lock_sha256": lock_sha,
              "code_sha256": {name: c.sha(p) for name, p in source_paths().items()},
              "review_sha256": {name: c.sha(p) for name, p in reviews().items()},
              "acceptance_sha256": c.sha(c.REPORT / "RECOVERY_ENGINEERING_ACCEPTANCE.json"),
              "interruption_audit_sha256": c.sha(c.PUBLIC / "INTERRUPTION_AUDIT.json"),
              "snapshot_manifest_sha256": audit["snapshot_manifest_sha256"], "resume_unit": unit,
              "checkpoint": audit["checkpoint"], "generated_program_identity": exact.generated_identity(),
              "completed_reuse": [{"unit": u, "receipt_sha256": c.sha(c.receipt_path(u))} for u, _ in completed],
              "original_formal_model_budget": 416, "new_formal_model_fits": 0,
              "maximum_engineering_continuations": 1, "optimizer_updates_to_replay": 0,
              "epoch_ceiling": 40, "patience": 10, "gradient_prefix_accumulation_not_saved": True,
              "uninterrupted_counterfactual_bitwise_tested": False, "source_held_scores_so_far": 0,
              "inner_outer_evaluations": 0}
    c.jwrite(RECOVERY_LOCK, frozen)
    # Correct a stale operational snapshot; immutable audit retains the old one.
    c.jwrite(c.PUBLIC / "RUN_STATUS.json", {"status": "INTERRUPTED_IO_AUDITED", "lock_sha256": lock_sha,
             "completed_units": 22, "failed_or_interrupted_units": 1, "interrupted_units": 1,
             "active_units": [], "unstarted_units": 265, "completed_formal_fits": 30,
             "formal_fit_attempts_including_partial": 31, "optimizer_updates": 8424,
             "held_scores_computed": 0, "inner_evaluations": 0, "outer_evaluations": 0,
             "historical_worker_exit_failure_count": 1, "experiment_resumed": False})
    return frozen


def verify_recovery_lock(require_publication=True):
    value = c.read(RECOVERY_LOCK)
    _, original_sha = c.verify_lock()
    need(value["status"] == "FROZEN_ONE_EXACT_CURSOR_IO_CONTINUATION" and value["original_lock_sha256"] == original_sha == ORIGINAL_LOCK_SHA,
         "ENGINEERING_OR_ORIGINAL_LOCK_CHANGED")
    need(value["code_sha256"] == {name: c.sha(p) for name, p in source_paths().items()} and
         value["review_sha256"] == {name: c.sha(p) for name, p in reviews().items()}, "FROZEN_ENGINEERING_SOURCE_OR_REVIEW_CHANGED")
    need(value["acceptance_sha256"] == c.sha(c.REPORT / "RECOVERY_ENGINEERING_ACCEPTANCE.json") and
         value["interruption_audit_sha256"] == c.sha(c.PUBLIC / "INTERRUPTION_AUDIT.json"), "RECOVERY_EVIDENCE_CHANGED")
    audit = c.read(c.PUBLIC / "INTERRUPTION_AUDIT.json")
    verify_snapshot(audit)
    need(value["generated_program_identity"] == exact.generated_identity(), "RESUME_PROGRAM_BODY_CHANGED")
    for row in value["completed_reuse"]:
        need(c.sha(c.receipt_path(row["unit"])) == row["receipt_sha256"], "REUSED_COMPLETED_UNIT_RECEIPT_CHANGED")
    check_acceptance()
    if require_publication:
        need(c.read(RECOVERY / "PUBLICATION.json").get("sha256") == c.sha(RECOVERY_LOCK), "ENGINEERING_LOCK_NOT_PUBLISHED")
    return value


def assert_resume_cursor(unit, directory, checkpoint, original_sha):
    lock = verify_recovery_lock()
    need(unit == lock["resume_unit"] and original_sha == ORIGINAL_LOCK_SHA, "UNREGISTERED_CONTINUATION_UNIT")
    need(not c.receipt_path(unit).exists() and not (directory/"ENGINEERING_RESUME_CLAIM.json").exists(), "CONTINUATION_ALREADY_ATTEMPTED")
    cp = lock["checkpoint"]
    need(c.sha(directory/"last.pt") == cp["last_checkpoint_sha256"] and c.sha(directory/"selected.pt") == cp["selected_checkpoint_sha256"],
         "CURRENT_CHECKPOINT_NOT_REGISTERED_SNAPSHOT")
    need(checkpoint["unit"] == unit and checkpoint["lock_sha256"] == original_sha and checkpoint["epoch"] == cp["epoch"] == 29,
         "CHECKPOINT_IDENTITY_OR_EPOCH_CHANGED")
    a = checkpoint["attempt"]
    need(a["optimizer_updates"] == a["optimizer_step_attempts"] == 319 and a["completed_epochs"] == 29 and
         a["formal_fit_attempts"] == 1 and a["completed_formal_fits"] == 0 and a["skipped_empty_batches"] == 0,
         "CHECKPOINT_OPTIMIZATION_CURSOR_CHANGED")
    need([row["epoch"] for row in checkpoint["history"]] == list(range(1, 30)) and
         [row["epoch"] for row in checkpoint["orders"]] == list(range(1, 30)) and
         checkpoint["best_epoch"] == cp["best_epoch"] == 29, "HISTORY_ORDER_OR_BEST_CURSOR_CHANGED")
    need(c.old.state_sha(checkpoint["model_state"]) == checkpoint["model_state_sha256"] == cp["last_model_state_sha256"], "LOADED_CHECKPOINT_WEIGHT_HASH_CHANGED")
    need(set(checkpoint["rng"]) == {"python", "numpy", "torch", "shuffle_generator"}, "FOUR_CHECKPOINT_RNGS_REQUIRED")
    need(len(checkpoint["optimizer_state"]["state"]) == cp["optimizer_parameter_states"] == 6, "SIX_ADAMW_STATE_SLOTS_REQUIRED")
    for slot in checkpoint["optimizer_state"]["state"].values():
        need(float(slot["step"]) == 319 and "exp_avg" in slot and "exp_avg_sq" in slot, "ADAMW_CURSOR_OR_MOMENT_MISSING")


def verify_continuation_done():
    done = c.read(RECOVERY / "CONTINUATION_DONE.json")
    unit = next(u for u in c.units() if u["unit_id"] == UNIT_ID)
    need(done["status"] == "COMPLETE_SAME_FIT_CONTINUATION" and done["unit"] == unit and
         done["original_lock_sha256"] == ORIGINAL_LOCK_SHA and done["engineering_lock_sha256"] == c.sha(RECOVERY_LOCK) and
         done["source_receipt_sha256"] == c.sha(c.receipt_path(unit)) and
         done["optimizer_updates_replayed"] == done["new_formal_model_fits"] == 0 and
         done["historical_IO_interruptions"] == done["engineering_continuations"] == 1,
         "CONTINUATION_DELIVERY_CHANGED_OR_UNREGISTERED")
    return done


def continue_fit():
    recovery = verify_recovery_lock()
    unit = recovery["resume_unit"]
    need(not (c.private_run(unit)/"ENGINEERING_RESUME_CLAIM.json").exists(), "CONTINUATION_ALREADY_ATTEMPTED")
    checkpoint = torch.load(c.private_run(unit)/"last.pt", map_location="cpu", weights_only=False)
    assert_resume_cursor(unit, c.private_run(unit), checkpoint, ORIGINAL_LOCK_SHA)
    provenance = {"engineering_lock_sha256": c.sha(RECOVERY_LOCK), "prefix_checkpoint_sha256": recovery["checkpoint"]["last_checkpoint_sha256"],
                  "prefix_epoch": 29, "prefix_optimizer_updates": 319, "execution_segments": 2,
                  "optimizer_updates_replayed": 0, "gradient_evidence_scope": "continuation_segment_lower_bound; prefix masks not saved"}
    resumer = exact.create_resumer(checkpoint, provenance, assert_resume_cursor)
    lock, lock_sha = c.verify_lock()
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        result = resumer(unit, lock, lock_sha)
    c.jwrite(RECOVERY / "CONTINUATION_DONE.json", {"status": "COMPLETE_SAME_FIT_CONTINUATION", "unit": unit,
             "original_lock_sha256": lock_sha, "engineering_lock_sha256": c.sha(RECOVERY_LOCK),
             "source_receipt_sha256": c.sha(c.receipt_path(unit)), "prefix_optimizer_updates": 319,
             "total_unit_optimizer_updates": result["attempt"]["optimizer_updates"],
             "additional_optimizer_updates": result["attempt"]["optimizer_updates"]-319,
             "optimizer_updates_replayed": 0, "new_formal_model_fits": 0,
             "historical_IO_interruptions": 1, "engineering_continuations": 1,
             "uninterrupted_counterfactual_bitwise_tested": False})
    return result


def finalize_with_context():
    import finalize_reference_transfer as f
    previous_verify, previous_render = f.verify_barrier, f.render_report
    def audited_verify(*args):
        barrier, accounting = previous_verify(*args)
        verify_continuation_done()
        accounting.update(historical_IO_interruptions=1, engineering_continuations=1, replayed_optimizer_updates=0,
                          prefix_gradient_scalar_coverage_not_saved=True)
        return barrier, accounting
    def audited_render(*args):
        rendered = previous_render(*args)
        phrase = "失败/未启动/fit重试0。"
        need(rendered.count(phrase) == 1, "FROZEN_REPORT_EXECUTION_PHRASE_CHANGED")
        rendered = rendered.replace(phrase, "最终未完成/未启动/fit重试0；历史I/O中断1、同一fit工程续段1。", 1)
        return rendered + ("\n工程执行说明：最终未完成拟合数为0，历史Windows I/O中断1次，另登记同一fit精确续段1次；重放optimizer更新0、新增模型拟合0。原断点epoch29/319与续段状态装载证据、私有原字节快照均保留。前29轮梯度累计未保存，续段覆盖仅为全程下界；未实测未中断反事实轨迹逐位一致。见INTERRUPTION_AUDIT、ENGINEERING_RECOVERY_LOCK及工程续段回执。\n")
    f.verify_barrier, f.render_report = audited_verify, audited_render
    try:
        return f.finalize()
    finally:
        f.verify_barrier, f.render_report = previous_verify, previous_render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "continue-fit", "run", "unit", "finalize"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "plan":
        value = plan(); print(json.dumps({"status": value["status"], "new_fits": 0})); return
    verify_recovery_lock()
    patch = safeio.install(c, aliases=(original.c,))
    receipt_name = args.command
    try:
        if args.command == "continue-fit":
            continue_fit()
        elif args.command == "run":
            target = next(u for u in c.units() if u["unit_id"] == UNIT_ID)
            if not c.receipt_path(target).exists():
                continue_fit()
            else:
                original.checked_receipt(target, ORIGINAL_LOCK_SHA)
                verify_continuation_done()
            gc.collect()
            # Only the subprocess entry path changes. All future fits call the
            # original function, whose frozen file and numerical body stay intact.
            original.__file__ = str(Path(__file__).resolve())
            original.run(args.workers)
        elif args.command == "unit":
            lock, lock_sha = c.verify_lock()
            need(args.index is not None and 0 <= args.index < len(c.units()), "REGISTERED_UNIT_INDEX_REQUIRED")
            unit = c.units()[args.index]
            need(unit["unit_id"] != UNIT_ID, "CONTINUATION_UNIT_MUST_USE_ITS_EXCLUSIVE_ENTRY")
            receipt_name = unit["unit_id"]
            with threadpool_limits(limits=1):
                torch.set_num_threads(1)
                (original.train_neural if unit["kind"] == "MLP" else original.train_ridge_grid)(unit, lock, lock_sha)
        else:
            result = finalize_with_context(); print(json.dumps({"decision": result["gate"]["decision"]}))
    finally:
        patch.write_receipt(RECOVERY / "io_receipts" / (receipt_name + "_IO.json"))
        patch.uninstall()


if __name__ == "__main__":
    main()
