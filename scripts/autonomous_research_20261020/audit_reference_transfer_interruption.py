"""Read-only interruption audit and exclusive opaque local snapshot; no resume."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from scripts.autonomous_research_20261020 import run_reference_transfer as runner

c = runner.c
PARTIAL_ID = "F003__HMR__seed42"
RECOVERY = c.PRIVATE / "engineering_recovery_v1"
SNAPSHOT = RECOVERY / "pre_interruption_snapshot"
PUBLIC_RESULT = c.PUBLIC / "INTERRUPTION_AUDIT.json"
PRIVATE_RESULT = c.PRIVATE / "INTERRUPTION_AUDIT_PRIVATE.json"


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def process_check():
    """Query only known scheduler/child PIDs, without command-line disclosure."""
    pids = {49340, 30004}
    for name in ("LIVE_HANDLES.json", "DETACHED_HANDLES.json"):
        path = c.PRIVATE / name
        if path.is_file():
            value = c.read(path)
            if isinstance(value.get("parent_pid"), int):
                pids.add(value["parent_pid"])
            pids.update(int(child["pid"]) for child in value.get("children", []))
    numbers = ",".join(str(pid) for pid in sorted(pids))
    command = "$p=@(Get-Process -Id " + numbers + " -ErrorAction SilentlyContinue | Select-Object Id,ProcessName); ConvertTo-Json -Compress -InputObject $p"
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                            check=True, capture_output=True, text=True, encoding="utf-8")
    active = json.loads(result.stdout.strip() or "[]")
    if isinstance(active, dict):
        active = [active]
    need(not active, "KNOWN_TRAINING_PID_STILL_ACTIVE_STOP_AUDIT")
    return {"checked_pids": sorted(pids), "active_known_training_pids": [],
            "scope": "Get-Process existence for recorded scheduler/children; no training process was started, killed or resumed"}


def enumerate_units(lock, lock_sha):
    complete, partial, unstarted = [], [], []
    for unit in lock["units"]:
        path, directory = c.receipt_path(unit), c.private_run(unit)
        if path.exists():
            receipt = runner.checked_receipt(unit, lock_sha)
            complete.append((unit, receipt, c.sha(path)))
        elif (directory / "CLAIM.json").exists():
            partial.append(unit)
        else:
            need(not directory.exists() or not any(directory.iterdir()), "UNCLAIMED_NONEMPTY_UNIT_DIRECTORY")
            unstarted.append(unit)
    need(len(complete) == 22 and len(partial) == 1 and len(unstarted) == 265, "SOURCE_RECEIPT_CARDINALITY_CHANGED")
    need(partial[0]["unit_id"] == PARTIAL_ID, "UNEXPECTED_PARTIAL_UNIT")
    neural = [row for row in complete if row[0]["kind"] == "MLP"]
    ridge = [row for row in complete if row[0]["kind"] == "RIDGE_GRID"]
    need(len(neural) == 20 and len(ridge) == 2, "COMPLETED_UNIT_FAMILY_COUNTS_CHANGED")
    counts = {"complete_units": 22, "complete_neural_units_and_fits": 20,
              "complete_ridge_grid_units": 2, "complete_ridge_fits": 10,
              "completed_formal_fits": sum(row[1]["attempt"]["completed_formal_fits"] for row in complete),
              "interrupted_partial_units": 1, "unstarted_units": 265, "explicit_FAILED_receipts": 0,
              "completed_unit_optimizer_updates": sum(row[1]["attempt"]["optimizer_updates"] for row in complete),
              "partial_formal_fit_attempts": 1, "partial_completed_formal_fits": 0}
    need(counts["completed_formal_fits"] == 30, "EXACT_30_COMPLETED_FITS_REQUIRED")
    return complete, partial[0], counts


def checkpoint_evidence(unit, lock, lock_sha):
    directory = c.private_run(unit)
    last = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    selected = torch.load(directory / "selected.pt", map_location="cpu", weights_only=False)
    history, orders, attempt = last["history"], last["orders"], last["attempt"]
    need(last["unit"] == selected["unit"] == unit and last["lock_sha256"] == selected["lock_sha256"] == lock_sha,
         "CHECKPOINT_UNIT_OR_LOCK_MISMATCH")
    need(last["epoch"] == attempt["completed_epochs"] == 29 and
         attempt["optimizer_updates"] == attempt["optimizer_step_attempts"] == 319 and
         attempt["formal_fit_attempts"] == 1 and attempt["completed_formal_fits"] == 0 and
         attempt["automatic_retries"] == attempt["skipped_empty_batches"] == 0, "CHECKPOINT_EPOCH_UPDATE_CURSOR_MISMATCH")
    need(len(history) == len(orders) == 29 and [h["epoch"] for h in history] == list(range(1, 30)) and
         [o["epoch"] for o in orders] == list(range(1, 30)), "CHECKPOINT_HISTORY_OR_ORDER_NOT_CONTIGUOUS")
    disk_history = c.read(directory / "history.json")["epochs"]
    need(len(disk_history) == 28 and disk_history == history[:28] and c.read(directory / "orders.json") == orders,
         "DISK_JSON_AND_COMPLETE_CHECKPOINT_PREFIX_DISAGREE")
    identity = lock["initialization"]["HMR"]["42"]
    last_state_sha, selected_state_sha = c.old.state_sha(last["model_state"]), c.old.state_sha(selected["model_state"])
    need(last_state_sha == last["model_state_sha256"] == selected_state_sha == selected["model_state_sha256"] and
         last["initial_state_sha256"] == identity["state_sha256"] and
         last["common_head_initial_sha256"] == identity["head_sha256"] and
         selected["epoch"] == last["best_epoch"] == 29 and
         last["best_score"] == selected["source_validation_mae"], "CHECKPOINT_STATE_OR_SELECTION_IDENTITY_MISMATCH")
    need(last["hyperparameters"] == lock["contract"], "CHECKPOINT_TRAINING_CONTRACT_CHANGED")
    optimizer = last["optimizer_state"]
    states = list(optimizer["state"].values())
    need(len(states) == 6 and len(optimizer["param_groups"]) == 1 and
         all({"step", "exp_avg", "exp_avg_sq"}.issubset(state) for state in states) and
         all(int(state["step"].item()) == 319 for state in states), "ADAMW_STATE_NOT_AT_COMPLETE_STEP319")
    rng = last["rng"]
    need(set(rng) == {"python", "numpy", "torch", "shuffle_generator"} and
         isinstance(rng["python"], tuple) and len(rng["python"]) == 3 and
         isinstance(rng["numpy"], tuple) and len(rng["numpy"]) == 5 and
         all(torch.is_tensor(rng[key]) and rng[key].device.type == "cpu" and rng[key].dtype == torch.uint8 and
             rng[key].ndim == 1 for key in ("torch", "shuffle_generator")), "CHECKPOINT_RNG_INCOMPLETE")
    need(orders[-1]["rows"] == 325 and 29 * ((325 + 31) // 32) == 319, "EPOCH_BATCH_CURSOR_MISMATCH")
    probe = torch.Generator(device="cpu")
    probe.set_state(rng["shuffle_generator"].clone())
    order30_sha = hashlib.sha256(torch.randperm(325, generator=probe).numpy().tobytes()).hexdigest()
    peers = []
    for group in ("H", "H_STRONG", "HM"):
        peer = next(item for item in lock["units"] if item["fold_id"] == "F003" and
                    item["kind"] == "MLP" and item["group"] == group and item["seed"] == 42)
        runner.checked_receipt(peer, lock_sha)
        peer_dir = c.private_run(peer)
        peer_orders = c.read(peer_dir / "orders.json")
        peer_history = c.read(peer_dir / "history.json")["epochs"]
        need(len(peer_orders) >= 30 and len(peer_history) >= 29 and
             peer_orders[:29] == orders and peer_orders[29]["shuffle_order_sha256"] == order30_sha and
             all(a["train_query_labels"] == b["train_query_labels"] for a, b in zip(history, peer_history[:29])),
             "PEER_PREFIX_OR_EPOCH30_RNG_CURSOR_MISMATCH")
        peers.append({"group": group, "prefix29_orders_and_query_support_match": True,
                      "epoch30_order_sha256_matches": True})
    need(not (directory / "gradient.json").exists() and
         not any(any(word in key for word in ("gradient", "nonzero", "seen")) for key in last),
         "UNEXPECTED_GRADIENT_ACCUMULATOR_REQUIRES_REVIEW")
    return {"last_checkpoint_sha256": c.sha(directory / "last.pt"), "selected_checkpoint_sha256": c.sha(directory / "selected.pt"),
            "last_model_state_sha256": last_state_sha, "selected_model_state_sha256": selected_state_sha,
            "epoch": 29, "optimizer_updates": 319, "optimizer_step_attempts": 319,
            "history_length": 29, "orders_length": 29, "disk_history_length": 28,
            "disk_history_matches_checkpoint_prefix": True, "disk_orders_match_checkpoint": True,
            "optimizer_parameter_states": 6, "optimizer_state_steps": 319, "all_required_RNG_states_present": True,
            "best_epoch": 29, "selected_epoch": 29, "selected_identity_and_state_verified": True,
            "source_validation_risk_values_disclosed": False,
            "gradient_prefix_accumulation_saved": False, "gradient_prefix_exact_reconstruction_possible": False,
            "RNG_cursor_probe": {"temporary_generator_only": True, "randperm_calls": 1,
                    "original_checkpoint_rng_modified": False, "fit_count": 325,
                    "epoch30_order_sha256": order30_sha, "peers": peers},
            "continuation_candidate": "start_epoch30_of_same_fit_without_replaying_any_of319_updates",
            "uninterrupted_counterfactual_bitwise_equality_tested": False}


def snapshot_unit(unit, log_path):
    private_root, destination = c.PRIVATE.resolve(), SNAPSHOT.resolve()
    need(destination.is_relative_to(private_root) and destination != private_root and not SNAPSHOT.exists(),
         "SNAPSHOT_TARGET_OUTSIDE_PRIVATE_OR_ALREADY_EXISTS")
    directory = c.private_run(unit).resolve()
    need(directory.is_relative_to(private_root), "SOURCE_UNIT_DIRECTORY_OUTSIDE_PRIVATE")
    files = [(path, Path("unit") / path.name) for path in sorted(directory.iterdir())]
    files.append((log_path, Path("log") / log_path.name))
    need(all(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(private_root)
             for path, _ in files), "SNAPSHOT_SOURCE_NOT_REGULAR_PRIVATE_FILE")
    SNAPSHOT.mkdir(parents=True, exist_ok=False)
    copied = []
    for source, relative in files:
        before = c.sha(source)
        target = SNAPSHOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as original, target.open("xb") as output:
            for block in iter(lambda: original.read(1024 * 1024), b""):
                output.write(block)
        need(c.sha(target) == before == c.sha(source), "SNAPSHOT_COPY_OR_SOURCE_CHANGED")
        copied.append({"snapshot_relative_path": relative.as_posix(), "source_basename": source.name,
                       "bytes": target.stat().st_size, "sha256": before})
    c.jwrite(SNAPSHOT / "SNAPSHOT_MANIFEST.json", {"unit_id": unit["unit_id"], "files": copied,
             "opaque_copy_only": True, "no_original_files_removed_or_replaced": True})
    return copied, c.sha(SNAPSHOT / "SNAPSHOT_MANIFEST.json")


def audit():
    need(not PUBLIC_RESULT.exists() and not PRIVATE_RESULT.exists(), "DO_NOT_OVERWRITE_INTERRUPTION_AUDIT")
    lock, lock_sha = c.verify_lock()
    processes = process_check()
    complete, partial, accounting = enumerate_units(lock, lock_sha)
    log = c.PRIVATE / "logs" / (PARTIAL_ID + ".log")
    text = log.read_bytes().decode("utf-8", errors="replace")
    need(text.count("PermissionError: [WinError 5]") == 2 and "ledger.json.tmp" in text and
         'progress(phase="EPOCH_COMPLETE"' in text and 'progress(phase="FAILED"' in text,
         "LOG_NOT_EXACT_REGISTERED_DOUBLE_ATOMIC_REPLACE_FAILURE")
    directory = c.private_run(partial)
    need(not (directory / "FAILURE.json").exists() and not c.receipt_path(partial).exists(),
         "ORIGINAL_PARTIAL_STATUS_CHANGED")
    evidence = checkpoint_evidence(partial, lock, lock_sha)
    evidence["source_log_sha256"] = c.sha(log)
    RECOVERY.mkdir(parents=True, exist_ok=True)
    with (RECOVERY / "AUDIT_CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"lock_sha256": lock_sha, "audit_script_sha256": c.sha(Path(__file__))}, stream)
        stream.write("\n")
    try:
        copied, snapshot_sha = snapshot_unit(partial, log)
        copied_hashes = {item["snapshot_relative_path"]: item["sha256"] for item in copied}
        need(copied_hashes["unit/last.pt"] == evidence["last_checkpoint_sha256"] and
             copied_hashes["unit/selected.pt"] == evidence["selected_checkpoint_sha256"] and
             copied_hashes["log/" + log.name] == evidence["source_log_sha256"], "AUDITED_CHECKPOINT_OR_LOG_CHANGED_BEFORE_SNAPSHOT")
        process_check()
        again, partial_again, counts_again = enumerate_units(lock, lock_sha)
        need(partial_again == partial and counts_again == accounting and
             [(u, digest) for u, _, digest in complete] == [(u, digest) for u, _, digest in again],
             "SOURCE_RECEIPTS_CHANGED_DURING_AUDIT")
        private = {"status": "PASS_READ_ONLY_INTERRUPTION_AUDIT_NOT_RESUMED", "lock_sha256": lock_sha,
                   "original_execution_evidence": {"session_id": 57398, "exit_code": 1,
                       "provenance": "root-provided unified-exec completion; not an audit rerun"},
                   "process_check": processes, "accounting": accounting, "partial_unit": partial,
                   "checkpoint": evidence, "snapshot_manifest_sha256": snapshot_sha,
                   "snapshot_files": copied,
                   "completed_receipts": [{"unit_id": u["unit_id"], "source_receipt_sha256": digest,
                       "private_artifact_hashes_verified": len(row["private_artifact_sha256"])} for u, row, digest in complete]}
        c.jwrite(PRIVATE_RESULT, private)
        result = {"status": private["status"], "date_UTC": datetime.now(timezone.utc).isoformat(),
                  "audit_script_sha256": c.sha(Path(__file__)), "lock_sha256": lock_sha,
                  "private_audit_sha256": c.sha(PRIVATE_RESULT),
                  "original_execution_evidence": private["original_execution_evidence"],
                  "process_check": processes, "accounting": accounting, "partial_unit_id": PARTIAL_ID,
                  "failure_classification": {"class": "Windows_atomic_JSON_replace_PermissionError_WinError5",
                      "failure_handler_failed_at_same_progress_write": True, "FAILURE_receipt_absent": True,
                      "numerical_or_model_failure_proven": False, "specific_OS_locking_cause_certified": False},
                  "checkpoint": evidence, "snapshot_manifest_sha256": snapshot_sha, "snapshot_files": copied,
                  "new_checkpoint_deserializations": 2, "new_model_constructions": 0,
                  "model_forwards": 0, "optimizer_updates": 0, "model_fit_calls": 0,
                  "held_prediction_or_label_arrays_decoded": 0, "original_source_corpus_arrays_decoded": 0,
                  "opaque_complete_artifact_hashing_may_include_saved_predictions": True,
                  "original_files_modified": 0, "experiment_resumed": False,
                  "scope": "technical interruption only; original stage incomplete, no new scientific effect conclusion"}
        c.jwrite(PUBLIC_RESULT, result)
        return result
    except BaseException as error:
        c.jwrite(RECOVERY / "AUDIT_FAILURE.json", {"error_class": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit",))
    parser.parse_args()
    result = audit()
    print(json.dumps({"status": result["status"], "accounting": result["accounting"],
                      "snapshot_manifest_sha256": result["snapshot_manifest_sha256"]}))
