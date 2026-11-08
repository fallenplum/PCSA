"""Replay old native source-selection decisions without loading any arrays.

The output is a mutable audit product. The execution lock may freeze this code,
while the eventual combined source seal records the completed audit file hash.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BASE_STAGE = "viq_only_10lodo_v1"
EXTENSION_STAGE = "viq_only_10lodo_extension_v1"
NATIVE_ARMS = ("BatteryMFormer-VIQ", "IC2ML-VIQ", "CPTransformer-VIQ")
FINAL_FIELDS = ("selected_epoch", "selected_update", "selected_score", "stop_epoch", "stop_reason")
STATE_FIELDS = ("selected", "best_epoch", "best_update", "best_score", "stale")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def replay_selection(history, config, *, exclude_update0=False, count_zero_stale=True):
    """Replay the recorded metric sequence and the original patience contract.

    Excluding update0 changes candidate eligibility only. The default retains
    the original nonimprovement stale increment. A second replay can omit the
    zero-update stale increments to check sensitivity to that interpretation.
    """
    best_score = None
    best_epoch = None
    best_update = None
    stale = 0
    trace = []
    stop_epoch = None
    stop_reason = None
    for row in history:
        epoch = int(row["epoch"])
        update = int(row["update"])
        score = float(row["source_validation"]["full"]["point_MAPE"])
        if update < 0 or not math.isfinite(score):
            raise ValueError("SOURCE_HISTORY_REQUIRES_FINITE_SCORE_AND_NONNEGATIVE_UPDATE")
        eligible = not exclude_update0 or update > 0
        improved = eligible and (best_score is None or score < best_score - 1e-12)
        if improved:
            best_score = score
            best_epoch = epoch
            best_update = update
            stale = 0
        elif eligible or count_zero_stale:
            stale += 1
        trace.append(dict(epoch=epoch, update=update, selected=improved,
                          best_epoch=best_epoch, best_update=best_update,
                          best_score=best_score, stale=stale))
        patience_reached = stale >= int(config["patience"])
        stopped = patience_reached and epoch >= int(config.get("least_epochs", 0))
        if stopped or epoch >= int(config["train_epochs"]):
            stop_epoch = epoch
            stop_reason = "PATIENCE" if patience_reached else "EPOCH_CAP"
            break
    return dict(selected_epoch=best_epoch, selected_update=best_update,
                selected_score=best_score, stop_epoch=stop_epoch,
                stop_reason=stop_reason, trace=trace)


def _audit_unit(unit, configuration):
    name = unit["name"]
    history_path = ROOT / ".cache" / BASE_STAGE / "fits" / name / "history.json"
    receipt_path = ROOT / "results" / BASE_STAGE / "fits" / (name + ".json")
    receipt_bytes = receipt_path.read_bytes() if receipt_path.exists() else None
    receipt = json.loads(receipt_bytes) if receipt_bytes else None
    item = dict(unit=unit, receipt_present=receipt is not None,
                receipt_sha256=_sha(receipt_bytes) if receipt_bytes else None)
    errors = []
    if receipt is not None:
        item["receipt_selection"] = {key: receipt[key] for key in
                                     ("selected_epoch", "selected_update", "epochs_completed", "stop_reason")}
        if receipt.get("status") != "COMPLETE" or receipt.get("unit") != unit:
            errors.append("RECEIPT_COMPLETION_OR_UNIT_MISMATCH")
        if receipt.get("configuration") != configuration:
            errors.append("RECEIPT_FROZEN_CONFIGURATION_MISMATCH")
        if int(receipt["selected_update"]) <= 0:
            errors.append("FINAL_RECEIPT_SELECTED_UPDATE_NOT_POSITIVE")
    item["audit_errors"] = errors
    if not history_path.exists():
        item["status"] = "HISTORY_NOT_LOCALLY_SYNCED"
        return item
    history_bytes = history_path.read_bytes()
    history = json.loads(history_bytes)
    if not history or [int(row["epoch"]) for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("SOURCE_HISTORY_EPOCH_SEQUENCE_INVALID")
    if any(int(right["update"]) < int(left["update"]) for left, right in zip(history, history[1:])):
        raise ValueError("SOURCE_HISTORY_UPDATE_SEQUENCE_INVALID")
    item["history_sha256"] = _sha(history_bytes)
    item["history_epochs"] = len(history)
    item["history_unchanged_during_read"] = history_path.read_bytes() == history_bytes
    item["receipt_history_hash_matches"] = receipt is not None and receipt["history_sha256"] == _sha(history_bytes)
    if not item["history_unchanged_during_read"]:
        errors.append("SOURCE_HISTORY_CHANGED_DURING_AUDIT")
    if receipt is not None and not item["receipt_history_hash_matches"]:
        errors.append("RECEIPT_HISTORY_HASH_MISMATCH")
    item["configuration"] = {key: configuration[key] for key in
                             ("patience", "least_epochs", "train_epochs", "checkpoint_tie_tolerance",
                              "initial_state_eligible_for_selection")}
    if configuration["initial_state_eligible_for_selection"] is not False or float(configuration["checkpoint_tie_tolerance"]) != 1e-12:
        raise ValueError("FROZEN_SOURCE_SELECTION_CONTRACT_CHANGED")
    zero = [row for row in history if int(row["update"]) == 0]
    item["update0_rows"] = [dict(epoch=int(row["epoch"]), selected=bool(row["selected"]),
                                 stale=int(row["stale"]), source_validation_point_MAPE=float(
                                     row["source_validation"]["full"]["point_MAPE"])) for row in zero]
    original = replay_selection(history, configuration)
    corrected = replay_selection(history, configuration, exclude_update0=True)
    skip_zero = replay_selection(history, configuration, exclude_update0=True, count_zero_stale=False)
    discrepancies = []
    for recorded, expected in zip(history, original["trace"]):
        for key in ("selected", "best_epoch", "stale"):
            if recorded[key] != expected[key]:
                discrepancies.append(dict(epoch=recorded["epoch"], field=key))
    if len(original["trace"]) != len(history):
        discrepancies.append(dict(field="history_continues_after_original_stop"))
    if receipt is not None:
        for key in ("selected_epoch", "selected_update", "stop_reason"):
            if original[key] != receipt[key]:
                discrepancies.append(dict(field="receipt_" + key))
        if original["stop_epoch"] != receipt["epochs_completed"]:
            discrepancies.append(dict(field="receipt_epochs_completed"))
        if float(receipt["source_validation"]["full"]["point_MAPE"]) != original["selected_score"]:
            discrepancies.append(dict(field="receipt_selected_source_score"))
    item["original_rule_replay_errors"] = discrepancies
    if discrepancies:
        errors.append("ORIGINAL_RULE_REPLAY_MISMATCH")
    item["original_replay"] = {key: original[key] for key in FINAL_FIELDS}
    item["exclude_update0_replay"] = {key: corrected[key] for key in FINAL_FIELDS}
    item["exclude_update0_and_skip_stale_replay"] = {key: skip_zero[key] for key in FINAL_FIELDS}
    item["comparison_fields"] = {key: original[key] == corrected[key] for key in FINAL_FIELDS}
    item["final_selection_and_stopping_exactly_equivalent"] = all(item["comparison_fields"].values())
    item["zero_stale_policy_final_equivalence"] = all(corrected[key] == skip_zero[key] for key in FINAL_FIELDS)
    first_positive = next((int(row["epoch"]) for row in history if int(row["update"]) > 0), None)
    item["first_positive_update_epoch"] = first_positive
    divergence = []
    suffix_errors = []
    for old, new in zip(original["trace"], corrected["trace"]):
        changed = [key for key in STATE_FIELDS if old[key] != new[key]]
        if changed:
            divergence.append(dict(epoch=old["epoch"], fields=changed))
            if first_positive is not None and old["epoch"] >= first_positive:
                suffix_errors.append(old["epoch"])
    item["transient_state_divergence"] = divergence
    item["all_states_equivalent_from_first_positive_update"] = not suffix_errors
    item["substantive_decision_difference"] = (
        not item["final_selection_and_stopping_exactly_equivalent"]
        or not item["zero_stale_policy_final_equivalence"] or bool(suffix_errors))
    if item["substantive_decision_difference"]:
        errors.append("EXCLUDING_UPDATE0_CHANGES_RECORDED_SOURCE_DECISIONS")
    item["status"] = "COMPLETE_HISTORY_REPLAYED" if receipt is not None and not errors else "PARTIAL_OR_REVIEW_REQUIRED"
    return item


def _write_product(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(require_complete=False):
    """Audit the registered old60 source histories and refresh the JSON product.

    With require_complete, incomplete coverage or any substantive/hash/replay
    mismatch fails closed after writing the detailed product. This function
    opens JSON/source files only and never starts model inference or training.
    """
    spec_path = ROOT / "configs" / BASE_STAGE / "SPEC.json"
    spec_bytes = spec_path.read_bytes()
    specification = json.loads(spec_bytes)
    units = [unit for unit in specification["units"] if unit["arm"] in NATIVE_ARMS]
    if len(units) != 60 or len({unit["name"] for unit in units}) != 60:
        raise ValueError("EXACTLY_SIXTY_OLD_NATIVE_UNITS_REQUIRED")
    rows = []
    for unit in units:
        try:
            row = _audit_unit(unit, specification["configurations"][unit["arm"]])
        except (KeyError, TypeError, ValueError, OSError) as error:
            row = dict(unit=unit, receipt_present=False, status="AUDIT_INPUT_ERROR",
                       audit_errors=[type(error).__name__ + ": " + str(error)])
        rows.append(row)
    covered = [row for row in rows if "history_sha256" in row]
    receipts = [row for row in rows if row["receipt_present"]]
    missing_history = [row["unit"]["name"] for row in rows if "history_sha256" not in row]
    review = [row["unit"]["name"] for row in rows if row["audit_errors"]]
    substantive = [row["unit"]["name"] for row in rows if row.get("substantive_decision_difference", False)]
    summary = dict(
        expected_native_units=60, local_history_units=len(covered), local_complete_receipts=len(receipts),
        matched_receipt_and_history=sum(row.get("receipt_history_hash_matches", False) for row in rows),
        histories_with_update0=sum(bool(row.get("update0_rows")) for row in rows),
        update0_epoch_rows=sum(len(row.get("update0_rows", [])) for row in rows),
        selected_update0_epoch_rows=sum(sum(item["selected"] for item in row.get("update0_rows", [])) for row in rows),
        final_receipts_selected_update_positive=sum(int(row["receipt_selection"]["selected_update"]) > 0 for row in receipts),
        final_receipts_selected_update_zero=sum(int(row["receipt_selection"]["selected_update"]) == 0 for row in receipts),
        exact_final_selection_and_earlystop_equivalence=sum(row.get("final_selection_and_stopping_exactly_equivalent", False) for row in rows),
        all_states_equal_after_first_positive_update=sum(row.get("all_states_equivalent_from_first_positive_update", False) for row in rows),
        original_replay_errors=[row["unit"]["name"] for row in rows if row.get("original_rule_replay_errors")],
        substantive_differences=substantive, review_required_units=review, missing_history_units=missing_history,
        missing_receipt_units=[row["unit"]["name"] for row in rows if not row["receipt_present"]],
        receipt_only_units=[row["unit"]["name"] for row in receipts if "history_sha256" not in row])
    complete = (len(covered) == len(receipts) == summary["matched_receipt_and_history"] == 60 and not review)
    status = "COMPLETE_SOURCE_DECISION_REPLAY_EQUIVALENT" if complete else "PARTIAL_SOURCE_HISTORY_COVERAGE"
    if review:
        status = "SOURCE_SELECTION_AUDIT_REVIEW_REQUIRED"
    source_path = ROOT / "scripts" / "viq10lodo" / "train_native.py"
    result = dict(
        format="old_native_source_history_update0_audit_v2", timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status=status, complete=complete,
        interpretation="Candidate-identity implementation deviation remains documented. Covered source-only decision replay is equivalent only where the per-unit checks pass. Equivalent selections preserve selected checkpoint decisions and recorded training budgets.",
        candidate_identity_implementation_deviation=summary["selected_update0_epoch_rows"] > 0,
        archival_conclusion=("候选身份实现偏差，source-only决策重放等价，selected模型/预算不变" if not review
                             else "候选身份或source-only决策重放存在待审查差异"),
        archival_conclusion_scope="all60" if complete else "matched_completed_histories_only",
        scope="existing source histories and aggregate receipts only", old_files_modified=False,
        optimizer_updates=0, target_arrays_read=False, weights_loaded=False, output_is_mutable_run_product=True,
        provenance=dict(spec_sha256=_sha(spec_bytes), old_train_native_sha256=_sha(source_path.read_bytes()),
                        audit_code_sha256=_sha(Path(__file__).read_bytes()), selection_code_lines="train_native.py:367-386",
                        metric="source_validation.full.point_MAPE", tie_tolerance=1e-12),
        replay_policy=dict(exclude_update0_candidates=True, epoch_order_unchanged=True,
                           noncandidate_epoch_counts_stale=True, zero_stale_skipped_sensitivity_check=True,
                           original_per_unit_patience_and_least_epochs=True,
                           coverage_caveat="Missing source histories/receipts remain unaudited. Recorded-score decision replay does not reproduce training."),
        summary=summary, units=rows)
    output = ROOT / "results" / EXTENSION_STAGE / "OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json"
    _write_product(output, result)
    if require_complete and not complete:
        raise RuntimeError("OLD_NATIVE_SOURCE_SELECTION_AUDIT_REQUIRES_ALL_60_EQUIVALENT_COMPLETE_HISTORIES")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    arguments = parser.parse_args()
    result = run(require_complete=arguments.require_complete)
    print(json.dumps(dict(status=result["status"], complete=result["complete"], summary=result["summary"]), indent=2))


if __name__ == "__main__":
    main()
