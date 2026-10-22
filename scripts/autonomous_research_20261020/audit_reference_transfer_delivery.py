"""Post-finalization metadata/opaque-byte audit; never deserialize model/data arrays.

Explicit audit only, with a caller-checked source SHA. Existing restore receipts
are checked, not replayed. Risk-valued JSON spans are skipped without decoding.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / ".cache/autonomous_research_20261020/reference_transfer_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020/reference_transfer_v1"
REPORT = ROOT / "report/autonomous_research_20261020/reference_transfer_v1"
SCIENCE_SHA = "7f096290660e5d8f567d38d842af1c9355cdb78333eb819bb2e35238c176dfda"
RECOVERY_SHA = "4eb8fd6dfdf16799013ea2e4a6d4ab57d4c213378ed6d56adf796feff41069d3"
SPAN_SHA = "188fceaa7fd7734c7d4fe1b108dc644e8bd43d0765f8b3c329e117344ab00fbd"
VERIFIER_LOCK_SHA = "324479153c6cbe8e7e87e2cda6efa12a8502226c775c174b9bad90e562d3c724"
RESUMED = "F003__HMR__seed42"


def need(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def safe(root, name, *, flat=False):
    need(isinstance(name, str) and name and not re.match(r"[A-Za-z]:", name), "UNSAFE_ARTIFACT_NAME")
    name = name.replace("\\", "/")
    need(not name.startswith("/") and all(part not in ("", ".", "..") for part in name.split("/"))
         and (not flat or "/" not in name), "UNSAFE_ARTIFACT_NAME")
    target = (root/name).resolve()
    need(target.is_relative_to(root.resolve()) and target.is_file() and not (root/name).is_symlink(),
         "ARTIFACT_OUTSIDE_REGISTERED_ROOT_OR_NOT_FILE")
    return target


def identity_files(manifest, root, key="code_sha256"):
    for name, expected in manifest[key].items():
        need(sha(safe(root, name)) == expected, "BOUND_SOURCE_OR_REVIEW_CHANGED")
    return len(manifest[key])


def audit(expected_source_sha256, *, private_root=PRIVATE, public_root=PUBLIC, report_root=REPORT):
    need(sha(__file__) == expected_source_sha256, "CALLER_EXPECTED_AUDITOR_SOURCE_CHANGED")
    private_root, public_root, report_root = map(Path, (private_root, public_root, report_root))
    output = public_root/"DELIVERY_VERIFICATION.json"
    need(not output.exists(), "DO_NOT_OVERWRITE_DELIVERY_VERIFICATION")
    helper_path = ROOT/"scripts/autonomous_research_20261020/report_reference_transfer_query_support.py"
    need(sha(helper_path) == SPAN_SHA, "METADATA_SPAN_READER_SOURCE_CHANGED")
    spec = importlib.util.spec_from_file_location("reference_delivery_span_reader", helper_path)
    span = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(span)  # Pure stdlib definitions; its report/self-test is not called.
    reads, hashes = 0, {}

    def meta(path, keys=None):
        nonlocal reads
        text = Path(path).read_text(encoding="utf-8")
        reads += 1
        fields = span.document(text)
        return {key: span.selected(text, fields, key) for key in (fields if keys is None else keys)}

    def bind(path, expected):
        value = sha(path)
        need(value == expected, "OPAQUE_BOUND_ARTIFACT_CHANGED")
        return value

    # No private unit/history access until the completed scoring and second
    # aggregation receipts, with their saved input hashes, have been checked.
    done_path = public_root/"FINALIZATION_DONE.json"
    done = meta(done_path)
    need(done.get("status") == "COMPLETE" and done.get("lock_sha256") == SCIENCE_SHA,
         "COMPLETE_ORIGINAL_FINALIZATION_REQUIRED")
    expected_outputs = {"RESULTS.json", "GATE_DECISION.json", "INDEPENDENT_RECOMPUTATION.json",
                        "SUMMARY.csv", "report/RESULTS_REPORT.md"}
    need(set(done["output_sha256"]) == expected_outputs, "FROZEN_FINALIZATION_OUTPUT_SET_CHANGED")
    for name, expected in done["output_sha256"].items():
        path = safe(report_root, name[7:]) if name.startswith("report/") else safe(public_root, name, flat=True)
        hashes[name] = bind(path, expected)
    result = meta(public_root/"RESULTS.json", ("lock_sha256", "source_completion_sha256", "accounting",
                  "support", "inner_evaluations", "outer_evaluations"))
    need(result["lock_sha256"] == SCIENCE_SHA and result["accounting"] == done["accounting"] and
         result["inner_evaluations"] == result["outer_evaluations"] == 0,
         "FINALIZATION_ACCOUNTING_OR_SCOPE_CHANGED")
    aggregate_path = public_root/"AGGREGATION_RECOMPUTATION.json"
    aggregate = meta(aggregate_path)
    need(aggregate.get("status") == "PASS" and aggregate["records"] == 288 and aggregate["folds"] == 32 and
         aggregate["all_aggregate_support_comparison_gate_fields_checked"] is True and
         all(aggregate[key] == 0 for key in ("model_fits", "model_forwards", "optimizer_updates",
                                            "target_or_prediction_arrays_decoded", "model_weights_decoded")),
         "COMPLETE_READ_ONLY_AGGREGATION_RECOMPUTATION_REQUIRED")
    for key, path in (("results", public_root/"RESULTS.json"), ("gate", public_root/"GATE_DECISION.json"),
                      ("finalization_done", done_path), ("held_cell_records", private_root/"HELD_CELL_RECORDS.json")):
        bind(path, aggregate["input_sha256"][key])  # Cell records only opaque-hashed, never decoded.

    lock_path, recovery_path = public_root/"EXECUTION_LOCK.json", public_root/"ENGINEERING_RECOVERY_LOCK.json"
    bind(lock_path, SCIENCE_SHA); bind(recovery_path, RECOVERY_SHA)
    lock, recovery = meta(lock_path), meta(recovery_path)
    need(lock["status"] == "FROZEN_REFERENCE_TRANSFER_SOURCE_DOMAIN_HELD" and
         recovery["status"] == "FROZEN_ONE_EXACT_CURSOR_IO_CONTINUATION" and
         recovery["original_lock_sha256"] == SCIENCE_SHA, "ORIGINAL_SCIENTIFIC_OR_ENGINEERING_LOCK_CHANGED")
    source_files = identity_files(lock, ROOT) + identity_files(recovery, ROOT)
    for manifest in (lock, recovery):
        source_files += identity_files(manifest, report_root, "review_sha256")
    bind(report_root/"ENGINEERING_ACCEPTANCE.json", lock["acceptance_sha256"])
    bind(report_root/"RECOVERY_ENGINEERING_ACCEPTANCE.json", recovery["acceptance_sha256"])
    bind(private_root/"SOURCE_LABEL_READ_MANIFEST.json", lock["private_label_read_manifest_sha256"])
    recovery_root = private_root/"engineering_recovery_v1"
    need(meta(recovery_root/"PUBLICATION.json")["sha256"] == RECOVERY_SHA, "RECOVERY_PUBLICATION_CHANGED")
    barrier_path = public_root/"SOURCE_COMPLETION.json"
    barrier = meta(barrier_path)
    ridge_entries = span.validate_barrier(barrier)
    need(barrier["lock_sha256"] == SCIENCE_SHA and [row["unit"] for row in barrier["units"]] == lock["units"] and
         len(ridge_entries) == 32 and result["source_completion_sha256"] == sha(barrier_path),
         "ORIGINAL_COMPLETION_MATRIX_CHANGED")
    publication = meta(private_root/"SOURCE_COMPLETION_PUBLICATION.json")
    need(publication["sha256"] == sha(barrier_path) and publication["source_marker_bytes_in_verified_commit"] is True and
         publication["verified_commit"] == publication["verified_remote_sha"] and
         re.fullmatch(r"[0-9a-f]{40}", publication["verified_commit"]), "SOURCE_PUBLICATION_ATTESTATION_CHANGED")
    terminal = meta(recovery_root/"TRAINING_SESSION_COMPLETION.json", ("session_id", "exit_code"))
    need(terminal == {"session_id": 81707, "exit_code": 0}, "ROOT_WITNESSED_SCHEDULER_COMPLETION_REQUIRED")

    totals = {key: 0 for key in ("formal_fit_attempts", "completed_formal_fits", "completed_epochs",
              "optimizer_step_attempts", "optimizer_updates", "debug_optimizer_updates", "synthetic_optimizer_updates")}
    receipts, histories, artifact_bindings = {}, {}, []
    artifact_count = neural = ridge = 0
    for entry in barrier["units"]:
        unit = entry["unit"]; uid = unit["unit_id"]
        path = safe(public_root/uid, "source_receipt.json", flat=True)
        bind(path, entry["source_receipt_sha256"])
        keys = ("status", "unit", "lock_sha256", "attempt", "private_artifact_sha256", "execution_receipt_sha256")
        if unit["kind"] == "MLP":
            keys += ("initial_state_sha256", "common_head_initial_sha256", "selected_state_sha256",
                     "selected_epoch", "completed_epochs", "trainable_parameters", "input_dim")
        receipt = meta(path, keys); receipts[uid] = receipt
        need(receipt["status"] == "COMPLETE" and receipt["unit"] == unit and receipt["lock_sha256"] == SCIENCE_SHA,
             "SOURCE_RECEIPT_IDENTITY_CHANGED")
        attempt, expected_fits = receipt["attempt"], 1 if unit["kind"] == "MLP" else 5
        need(attempt["unit_attempts"] == 1 and attempt["formal_fit_attempts"] == attempt["completed_formal_fits"] == expected_fits
             and attempt["automatic_retries"] == attempt["debug_optimizer_updates"] == attempt["synthetic_optimizer_updates"] == 0
             and attempt["optimizer_step_attempts"] == attempt["optimizer_updates"], "FORMAL_ATTEMPT_OR_UPDATE_ACCOUNTING_CHANGED")
        for key in totals:
            need(type(attempt[key]) is int and attempt[key] >= 0, "NONINTEGER_OR_NEGATIVE_EXECUTION_COUNTER")
            totals[key] += attempt[key]
        directory = private_root/"runs"/uid
        artifacts = receipt["private_artifact_sha256"]
        required = {"CLAIM.json", "DONE.json", "ledger.json", "replay.json", "held_predictions.npz",
                    "held_replay.json", "validation_predictions_labels_masks.npz", "validation_metrics.json"}
        required |= ({"selected.pt", "last.pt", "history.json", "orders.json", "gradient.json"}
                     if unit["kind"] == "MLP" else {"ridge_grid.npz", "grid_selection.json", "selected_ridge.npz"})
        need(required <= set(artifacts), "REQUIRED_TRAINING_ARTIFACT_MISSING")
        for name, expected in artifacts.items():
            bind(safe(directory, name, flat=True), expected)
            artifact_count += 1
        artifact_bindings.append({"unit": uid, "source_receipt": entry["source_receipt_sha256"], "artifacts": artifacts})
        need(artifacts["held_predictions.npz"] == entry["held_prediction_sha256"], "BARRIER_HELD_PREDICTION_BINDING_CHANGED")
        claim, final, ledger = (meta(directory/name) for name in ("CLAIM.json", "DONE.json", "ledger.json"))
        need(claim["unit"] == final["unit"] == unit and claim["lock_sha256"] == final["lock_sha256"] == SCIENCE_SHA and
             claim["automatic_retries"] == 0 and final["status"] == "COMPLETE" and final["attempt"] == attempt and
             ledger["phase"] == "COMPLETE" and all(ledger.get(key) == value for key, value in attempt.items()),
             "CLAIM_DONE_OR_LEDGER_CHANGED")
        execution_path = public_root/uid/"execution_receipt.json"
        bind(execution_path, receipt["execution_receipt_sha256"])
        execution = meta(execution_path)
        need(execution["status"] == "COMPLETE" and execution["unit"] == unit and execution["lock_sha256"] == SCIENCE_SHA
             and execution["attempt"] == attempt and execution["inner_evaluations"] == execution["outer_evaluations"] == 0,
             "PUBLIC_EXECUTION_RECEIPT_CHANGED")
        replay, held = meta(directory/"replay.json"), meta(directory/"held_replay.json")
        need(replay["status"] == held["status"] == "PASS" and replay["query_exact"] is True and
             held["query_exact"] is held["dense_exact"] is True and held["target_arrays_received"] == held["held_scores_computed"] == 0
             and replay["max_query_absolute_difference"] == held["max_query_absolute_difference"] == 0.,
             "ORIGINAL_SELECTED_OR_HELD_RESTORE_RECEIPT_NOT_EXACT")
        if unit["kind"] == "MLP":
            neural += 1
            need(replay["dense_exact"] is replay["mask_exact"] is True and replay["max_dense_absolute_difference"] ==
                 held["max_dense_absolute_difference"] == 0. and replay["selected_state_sha256"] == receipt["selected_state_sha256"],
                 "NEURAL_RESTORE_METADATA_CHANGED")
            initial = lock["initialization"][unit["group"]][str(unit["seed"])]
            need(receipt["initial_state_sha256"] == initial["state_sha256"] and
                 receipt["common_head_initial_sha256"] == initial["head_sha256"] and
                 receipt["input_dim"] == initial["input_dim"] and
                 receipt["trainable_parameters"] == initial["parameters"] and
                 1 <= receipt["selected_epoch"] <= receipt["completed_epochs"] == attempt["completed_epochs"] <= 40,
                 "NEURAL_INITIALIZATION_OR_EPOCH_METADATA_CHANGED")
            text = (directory/"history.json").read_text(encoding="utf-8"); reads += 1
            fields = span.document(text)
            need(span.selected(text, fields, "attempt") == attempt, "HISTORY_ATTEMPT_CHANGED")
            positions, _ = span.array_spans(text, fields["epochs"][0])
            history = []
            for begin, _ in positions:
                fields_one, _ = span.object_spans(text, begin)
                history.append({key: span.selected(text, fields_one, key) for key in
                                ("epoch", "train_query_labels", "optimizer_updates", "shuffle_order_sha256")})
            order_text = (directory/"orders.json").read_text(encoding="utf-8"); reads += 1
            parts, end = span.array_spans(order_text, span.white(order_text, 0))
            need(span.white(order_text, end) == len(order_text), "TRAILING_ORDER_METADATA")
            orders = [json.loads(order_text[begin:end]) for begin, end in parts]
            count = attempt["completed_epochs"]
            need(len(history) == len(orders) == count and [row["epoch"] for row in history] == list(range(1, count+1)) and
                 [row["epoch"] for row in orders] == list(range(1, count+1)) and
                 all(row["train_query_labels"] > 0 and row["optimizer_updates"] > (history[index-1]["optimizer_updates"] if index else 0)
                     and row["shuffle_order_sha256"] == orders[index]["shuffle_order_sha256"] for index, row in enumerate(history)) and
                 history[-1]["optimizer_updates"] == attempt["optimizer_updates"] and
                 execution["shuffle_order_sha256"] == [row["shuffle_order_sha256"] for row in orders],
                 "COMPLETED_EPOCH_ORDER_OR_UPDATE_METADATA_CHANGED")
            histories[unit["fold_id"], unit["seed"], unit["group"]] = history
        else:
            ridge += 1
            need(attempt["completed_epochs"] == attempt["optimizer_updates"] == 0, "RIDGE_HAS_UNREGISTERED_OPTIMIZATION")
    need(neural == 256 and ridge == 32 and totals["formal_fit_attempts"] == totals["completed_formal_fits"] == 416,
         "EXACT_256_NEURAL_160_RIDGE_PARAMETER_FITS_REQUIRED")
    common_epochs = 0
    for fid in (f"F{index:03d}" for index in range(1, 33)):
        for seed in (42, 3407):
            group = [histories[fid, seed, name] for name in ("H", "H_STRONG", "HM", "HMR")]
            for epoch in range(min(map(len, group))):
                need(len({item[epoch]["shuffle_order_sha256"] for item in group}) ==
                     len({item[epoch]["train_query_labels"] for item in group}) == 1,
                     "COMMON_EPOCH_ORDER_OR_QUERY_SUPPORT_CHANGED")
                common_epochs += 1
    accounting = {"formal_model_fits": 416, "neural_fits": 256, "ridge_fits": 160,
                  "formal_epochs": totals["completed_epochs"], "optimizer_updates": totals["optimizer_updates"],
                  "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0, "failed_units": 0,
                  "unstarted_units": 0, "fit_retries": 0, "matched_graph_initialization_triplets": 64,
                  "common_head_groups": 64, "common_shuffle_query_epochs": common_epochs,
                  "private_artifact_hashes_verified": artifact_count, "historical_IO_interruptions": 1,
                  "engineering_continuations": 1, "replayed_optimizer_updates": 0,
                  "prefix_gradient_scalar_coverage_not_saved": True}
    need(all(done["accounting"].get(key) == value for key, value in accounting.items()), "FINAL_ACCOUNTING_DISAGREES_WITH_UNIT_METADATA")
    support = result["support"]
    need(support["neural_records"] == 256 and support["selected_ridge_records"] == 32 and
         support["total_records"] == 288 and support["source_model_fit_budget"] == 416,
         "SCORING_RECORD_COUNTS_CHANGED")

    # Old interruption evidence is preserved, not silently reclassified away.
    need(len(recovery["completed_reuse"]) == 22, "ORIGINAL_22_REUSED_RECEIPTS_REQUIRED")
    reused_fits = 0
    for row in recovery["completed_reuse"]:
        uid = row["unit"]["unit_id"]
        bind(public_root/uid/"source_receipt.json", row["receipt_sha256"])
        reused_fits += receipts[uid]["attempt"]["completed_formal_fits"]
    need(reused_fits == 30, "ORIGINAL_REUSED_30_FITS_CHANGED")
    interruption_path = public_root/"INTERRUPTION_AUDIT.json"
    bind(interruption_path, recovery["interruption_audit_sha256"])
    interruption = meta(interruption_path)
    snapshot_root = recovery_root/"pre_interruption_snapshot"
    bind(snapshot_root/"SNAPSHOT_MANIFEST.json", recovery["snapshot_manifest_sha256"])
    snapshot = meta(snapshot_root/"SNAPSHOT_MANIFEST.json")
    need(snapshot["unit_id"] == RESUMED and snapshot["files"] == interruption["snapshot_files"], "INTERRUPTION_SNAPSHOT_MEMBERSHIP_CHANGED")
    for row in snapshot["files"]:
        bind(safe(snapshot_root, row["snapshot_relative_path"]), row["sha256"])
    continuation_path = recovery_root/"CONTINUATION_DONE.json"
    continuation = meta(continuation_path)
    need(continuation["status"] == "COMPLETE_SAME_FIT_CONTINUATION" and continuation["unit"] == recovery["resume_unit"] and
         continuation["original_lock_sha256"] == SCIENCE_SHA and continuation["engineering_lock_sha256"] == RECOVERY_SHA and
         continuation["source_receipt_sha256"] == sha(public_root/RESUMED/"source_receipt.json") and
         continuation["historical_IO_interruptions"] == continuation["engineering_continuations"] == 1 and
         continuation["optimizer_updates_replayed"] == continuation["new_formal_model_fits"] == 0 and
         continuation["prefix_optimizer_updates"] == 319 and continuation["total_unit_optimizer_updates"] == receipts[RESUMED]["attempt"]["optimizer_updates"] and
         continuation["additional_optimizer_updates"] == continuation["total_unit_optimizer_updates"]-319,
         "REGISTERED_SAME_FIT_CONTINUATION_CHANGED")
    restoration = meta(private_root/"runs"/RESUMED/"ENGINEERING_RESTORE_CHECK.json")
    need(all(restoration[key] is True for key in ("model_state_exact", "optimizer_state_exact", "python_rng_exact",
              "numpy_rng_exact", "torch_rng_exact", "shuffle_rng_exact")) and
         restoration["checkpoint_epoch"] == 29 and restoration["checkpoint_optimizer_updates"] == 319 and
         restoration["next_epoch"] == 30 and restoration["optimizer_steps_replayed"] == 0 and
         restoration["model_state_sha256"] == recovery["checkpoint"]["last_model_state_sha256"],
         "ORIGINAL_CONTINUATION_RESTORE_RECEIPT_CHANGED")

    # Metadata receipts from the one existing scoring and postfit publication.
    ledger = meta(private_root/"FINALIZATION_LEDGER.json")
    need(ledger["status"] == "COMPLETE" and ledger["lock_sha256"] == SCIENCE_SHA and ledger["consumption"] == done["scoring_consumption"],
         "PRIVATE_FINALIZATION_DONE_LEDGER_CHANGED")
    scoring = meta(public_root/"INDEPENDENT_RECOMPUTATION.json")
    need(scoring["status"] == "PASS" and all(scoring.get(key) == value for key, value in done["scoring_consumption"].items()) and
         scoring["scored_prediction_records"] == 288 and all(scoring[key] == 0 for key in
         ("model_fits", "model_forwards", "optimizer_updates", "input_statistic_fits", "inner_outer_evaluations")),
         "EXISTING_SCORING_CONSUMPTION_CHANGED")
    verifier_lock_path = public_root/"AGGREGATION_VERIFIER_LOCK.json"
    bind(verifier_lock_path, VERIFIER_LOCK_SHA)
    verifier_lock, utilities = meta(verifier_lock_path), meta(public_root/"DELIVERY_UTILITIES_QUALIFICATION.json")
    for manifest in (verifier_lock, utilities):
        source_files += identity_files(manifest, ROOT)
        need(manifest["original_scientific_lock_sha256"] == SCIENCE_SHA and manifest["engineering_lock_sha256"] == RECOVERY_SHA,
             "DELIVERY_TOOL_SCIENTIFIC_OR_ENGINEERING_IDENTITY_CHANGED")
    need(aggregate["source_sha256"] == verifier_lock["code_sha256"]["scripts/autonomous_research_20261020/verify_reference_transfer_aggregation.py"],
         "INDEPENDENT_AGGREGATION_SOURCE_CHANGED")
    postfit = meta(recovery_root/"POSTFIT_UTILITIES_PUBLICATION.json")
    need(postfit["sha256"] == VERIFIER_LOCK_SHA and postfit["verified_commit"] == postfit["verified_remote_sha"] and
         postfit["verified_commit"] == publication["verified_commit"] and postfit["model_fits"] == 0 and
         postfit["delivery_qualification_sha256"] == sha(public_root/"DELIVERY_UTILITIES_QUALIFICATION.json") and len(postfit["files"]) == 10,
         "DELIVERY_UTILITY_PUBLICATION_METADATA_CHANGED")
    changed_public_notes = 0
    for name, expected in postfit["files"].items():
        current = sha(safe(ROOT, name))
        if Path(name).suffix in (".py", ".json"):
            need(current == expected, "POSTFIT_PUBLISHED_CODE_OR_QUALIFICATION_CHANGED")
        else:
            # A progress note can receive the final outcome after the postfit
            # publication. Its historic publication hash is retained, while
            # code/qualification and all science/recovery reviews stay strict.
            changed_public_notes += int(current != expected)
    support_audit_path = public_root/"SOURCE_QUERY_SUPPORT_AUDIT.json"
    support_audit = meta(support_audit_path)
    need(support_audit["status"] == "PASS" and support_audit["folds"] == 32 and support_audit["alpha_fits"] == 160 and
         support_audit["source_sha256"] == SPAN_SHA and support_audit["source_receipts_checked"] == support_audit["grid_artifacts_checked"] == 32 and
         support_audit["input_sha256"]["source_completion"] == sha(barrier_path) and
         support_audit["input_sha256"]["scientific_lock"] == SCIENCE_SHA and
         support_audit["input_sha256"]["publication"] == sha(private_root/"SOURCE_COMPLETION_PUBLICATION.json"),
         "EXISTING_SOURCE_QUERY_SUPPORT_AUDIT_CHANGED")
    bind(public_root/"SOURCE_QUERY_SUPPORT.csv", support_audit["csv_sha256"])
    evidence_path = report_root/"EVIDENCE_SUMMARY_ZH.md"
    need(evidence_path.is_file(), "COMPLETED_EVIDENCE_SUMMARY_REQUIRED")

    receipt = {"schema": "REFERENCE_TRANSFER_POST_FINALIZATION_DELIVERY_AUDIT_V1", "status": "PASS",
        "completed_units": 288, "final_failed_units": 0, "unstarted_units": 0, "formal_model_fits": 416,
        "neural_fits": 256, "ridge_parameter_fits": 160, "ridge_five_alpha_grid_units": 32,
        "scored_prediction_records": 288, "original_selected_and_held_restore_receipt_pairs_checked": 288,
        "original_22_receipts_byte_unchanged": True, "reused_original_model_fits": 30,
        "historical_IO_interruptions": 1, "same_fit_engineering_continuations": 1, "optimizer_updates_replayed": 0,
        "formal_epochs": totals["completed_epochs"], "formal_optimizer_updates": totals["optimizer_updates"],
        "formal_fit_attempts": totals["formal_fit_attempts"], "private_registered_artifact_hashes_checked": artifact_count,
        "bound_source_review_file_hashes_checked": source_files, "metadata_JSON_files_read": reads,
        "postfit_public_note_bytes_changed_since_recorded_publication": changed_public_notes,
        "new_model_fits": 0, "new_model_forwards": 0, "new_optimizer_updates": 0, "new_scoring_calls": 0,
        "model_or_array_deserializations": 0, "cell_metric_or_label_values_JSON_decoded": 0,
        "auditor_source_sha256": expected_source_sha256, "span_reader_source_sha256": SPAN_SHA,
        "input_sha256": {"scientific_lock": SCIENCE_SHA, "engineering_lock": RECOVERY_SHA,
            "source_completion": sha(barrier_path), "finalization_done": sha(done_path),
            "aggregation_recomputation": sha(aggregate_path), "continuation_done": sha(continuation_path),
            "postfit_utilities_publication": sha(recovery_root/"POSTFIT_UTILITIES_PUBLICATION.json"),
            "postfit_public_note_current_bytes": span.digest({name: sha(safe(ROOT, name)) for name in postfit["files"]
                                                              if Path(name).suffix == ".md"}),
            "registered_unit_artifact_bindings": span.digest(artifact_bindings),
            "source_query_support_audit": sha(support_audit_path), "evidence_summary": sha(evidence_path),
            **hashes},
        "scope": "Metadata reconciliation and opaque registered-artifact hashes; existing restore receipts only, no new replay or metric/label reconstruction.",
        "limitations": ["Remote publication is checked through existing attestation metadata, without a network refresh.",
            "No model-state tensor, prediction, target, prefix, response or cell-risk value is decoded.",
            "JSON source-validation risk spans are lexically skipped, not converted to Python values.",
            "Checkpoint optimizer/RNG equality is evidenced by prior receipts, not independently re-executed.",
            "Prefix-epoch gradient evidence remains missing; resumed coverage is a lower bound.",
            "This posthoc delivery audit is not a scientific gate or evidence of independent outer generalization."]}
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit",))
    parser.add_argument("--expected-source-sha256", required=True)
    args = parser.parse_args()
    try:
        result = audit(args.expected_source_sha256)
    except Exception as error:
        # Never expose a private locator through a filesystem exception string.
        print(json.dumps({"status": "STOP", "error_class": type(error).__name__,
                          "error_code": str(error) if type(error) is ValueError else "DETAIL_NOT_PUBLIC"}))
        sys.exit(1)
    print(json.dumps({key: result[key] for key in ("status", "completed_units", "formal_model_fits",
                      "formal_epochs", "formal_optimizer_updates", "new_model_fits", "new_model_forwards")}))
