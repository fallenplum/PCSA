"""Audit previously certified archive hashes using JSON metadata and file stat.

Checkpoint and prediction contents are never opened. A size match is reported
separately from the historical SHA verification performed by the archive driver.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def contained(root, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative) or ":" in str(relative):
        raise ValueError("ARCHIVE_RELATIVE_PATH_REQUIRED")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("ARCHIVE_PATH_ESCAPES_ROOT")
    return path


def stat_record(path, recorded):
    row = dict(path=str(path.resolve()), recorded_sha256=recorded.get("sha256"),
               recorded_bytes=recorded.get("bytes"), content_rehashed=False)
    row["recorded_identity_valid"] = valid_sha(row["recorded_sha256"]) and isinstance(row["recorded_bytes"], int) and row["recorded_bytes"] > 0
    row["exists"] = path.is_file() and not path.is_symlink()
    row["actual_bytes"] = path.stat().st_size if row["exists"] else None
    row["size_matches"] = row["exists"] and row["actual_bytes"] == row["recorded_bytes"]
    return row


def evaluation_binding(reader, project, stage, name, role):
    directory = "source_replay_receipts" if role == "source" else "evaluation_receipts"
    loaded = reader.read(project / "results" / stage / directory / (name + ".json"), optional=True)
    if loaded is None:
        return dict(available=False, archive_sha256=None)
    receipt, digest = loaded
    expected_status = "COMPLETE_SOURCE_ONLY" if role == "source" else "COMPLETE"
    if receipt.get("status") != expected_status or receipt.get("unit", {}).get("name") != name:
        raise ValueError("ARCHIVE_EVALUATION_RECEIPT_IDENTITY_CHANGED")
    return dict(available=True, receipt_sha256=digest,
                archive_sha256=receipt["outputs"][role]["archive_sha256"])


def audit_archive_unit(reader, args, registration, fits_by_name, state_record):
    unit, stage = registration["unit"], registration["stage"]
    name = unit["name"]
    fit = fits_by_name[name]
    row = dict(unit=unit, stage=stage, completed_fit=fit["status"] == "COMPLETE",
               archive_state_entry_available=state_record is not None, issues=[])
    if state_record is None:
        return row
    ack = state_record.get("acknowledgement", {})
    bundle = ack.get("source_bundle", {})
    row.update(source_bundle_verified=state_record.get("source_bundle_verified") is True,
        archive_acknowledgement_status=ack.get("status"),
        execution_stage_matches=state_record.get("execution_stage", stage) == stage and ack.get("execution_stage", stage) == stage,
        unit_coordinates_match=all(ack.get("unit", {}).get(key) == unit[key] for key in ("name", "arm", "fold", "seed")),
        fit_receipt_sha256=ack.get("fit_receipt_sha256"),
        fit_receipt_matches_project=ack.get("fit_receipt_sha256") == fit["fit_receipt_sha256"],
        source_bundle_historical_sha_verified=bundle.get("source_files_sha_verified") is True,
        source_bundle_fsynced=bundle.get("fsynced") is True,
        retired=state_record.get("retired") is True)
    for field in ("execution_stage_matches", "unit_coordinates_match", "fit_receipt_matches_project"):
        if not row[field]:
            row["issues"].append(field.upper())
    row["checkpoints"] = {}
    for filename in ("selected.pt", "last.pt"):
        details = ack.get("files", {}).get(filename)
        if details is None:
            row["checkpoints"][filename] = dict(registered=False)
            continue
        current = stat_record(contained(args.archive_root, "fits/" + name + "/" + filename), details)
        current["registered"] = True
        if filename == "selected.pt" and fit["status"] == "COMPLETE":
            current["fit_selected_sha_matches"] = details["sha256"] == fit["selected_checkpoint_sha256"]
        retirement = state_record.get("retirement", {})
        current["retirement_identity_matches"] = bool(row["retired"] and retirement.get("status") == "FULL_CHECKPOINTS_RETIRED_AFTER_E_VERIFICATION"
            and retirement.get("fit_receipt_sha256") == ack.get("fit_receipt_sha256")
            and retirement.get("full_checkpoints", {}).get(filename) == details)
        row["checkpoints"][filename] = current
    manifest_path = contained(args.archive_root, "transport/" + name + ".manifest.json")
    loaded = reader.read(manifest_path, optional=True)
    row["manifest"] = dict(available=loaded is not None)
    if loaded:
        manifest, digest = loaded
        source_payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
        source_digest = hashlib.sha256(source_payload).hexdigest()
        manifest_matches = source_digest == bundle.get("manifest_sha256")
        row["manifest"].update(local_JSON_file_sha256=digest, original_archive_serialization_sha256=source_digest,
            source_serialization="json.dumps(sort_keys=True,separators=(',',':')) plus newline UTF8",
            matches_certified_sha=manifest_matches)
        files = manifest.get("files", {})
        fit_entry = files.get("fit_receipts/" + name + ".json", {})
        row["manifest"]["fit_receipt_sha_matches"] = fit_entry.get("sha256") == ack.get("fit_receipt_sha256")
        validation_key = "fits/" + name + "/source_validation.npz"
        validation = files.get(validation_key)
        if validation:
            row["selected_source_validation_archive"] = stat_record(contained(args.archive_root, validation_key), validation)
            row["selected_source_validation_archive"]["registered_in_verified_manifest"] = manifest_matches
            row["selected_source_validation_archive"]["fit_receipt_sha_matches"] = validation["sha256"] == fit.get("validation_archive_sha256")
    if bundle.get("archive_relative_path"):
        row["packed_source_bundle"] = stat_record(contained(args.archive_root, bundle["archive_relative_path"]),
            dict(sha256=bundle.get("archive_sha256"), bytes=bundle.get("archive_bytes")))
    else:
        row["packed_source_bundle"] = dict(registered=False, reason="historical receipt has no explicit packed archive path/size")
    row["evaluation_archives"] = {}
    for role in ("source", "target"):
        expected = evaluation_binding(reader, args.project, stage, name, role)
        details = state_record.get("evaluation_outputs", {}).get(role)
        entry = dict(registered=details is not None, expected_completed_evaluation=expected["available"])
        if details:
            entry.update(stat_record(contained(args.archive_root, "evaluations/" + name + "/" + role + ".npz"), details),
                fsynced=details.get("fsynced") is True, evaluation_receipt_available=expected["available"],
                evaluation_receipt_sha_matches=details["sha256"] == expected["archive_sha256"])
        row["evaluation_archives"][role] = entry
    return row


def summarize(rows):
    result = dict(registered_units=len(rows), completed_fits=sum(row["completed_fit"] for row in rows),
        archive_state_entries=sum(row["archive_state_entry_available"] for row in rows),
        source_bundle_verified_units=sum(row.get("source_bundle_verified", False) for row in rows),
        source_bundle_historical_sha_verified_units=sum(row.get("source_bundle_historical_sha_verified", False) for row in rows),
        source_bundle_fsynced_units=sum(row.get("source_bundle_fsynced", False) for row in rows),
        acknowledgement_verified_status_units=sum(row.get("archive_acknowledgement_status") == "LOCAL_E_FILES_SHA_VERIFIED_FSYNCED" for row in rows),
        fit_receipt_matches_project_units=sum(row.get("fit_receipt_matches_project", False) for row in rows),
        manifest_current_sha_matches_certified_units=sum(row.get("manifest", {}).get("matches_certified_sha", False) for row in rows),
        manifest_fit_receipt_sha_matches_units=sum(row.get("manifest", {}).get("fit_receipt_sha_matches", False) for row in rows),
        retired_units=sum(row.get("retired", False) for row in rows),
        issue_counts=dict(Counter(issue for row in rows for issue in row["issues"])))
    for filename, label in (("selected.pt", "selected"), ("last.pt", "last")):
        entries = [row.get("checkpoints", {}).get(filename, {}) for row in rows]
        result[label + "_checkpoint"] = dict(registered=sum(row.get("registered", False) for row in entries),
            current_size_matches=sum(row.get("size_matches", False) for row in entries),
            recorded_sha_identity_valid=sum(row.get("recorded_identity_valid", False) for row in entries),
            fit_selected_sha_matches=sum(row.get("fit_selected_sha_matches", False) for row in entries) if filename == "selected.pt" else None,
            current_bytes_sum=sum(row.get("actual_bytes") or 0 for row in entries),
            certified_retirement_identity_matches=sum(row.get("retirement_identity_matches", False) for row in entries))
    for role in ("source", "target"):
        entries = [row.get("evaluation_archives", {}).get(role, {}) for row in rows]
        result[role + "_evaluation_archive"] = dict(
            completed_evaluation_receipts=sum(row.get("expected_completed_evaluation", False) for row in entries),
            registered=sum(row.get("registered", False) for row in entries),
            current_size_matches=sum(row.get("size_matches", False) for row in entries),
            receipt_sha_identity_matches=sum(row.get("evaluation_receipt_sha_matches", False) for row in entries),
            fsynced=sum(row.get("fsynced", False) for row in entries))
    entries = [row.get("selected_source_validation_archive", {}) for row in rows]
    result["selected_source_validation_archive"] = dict(
        registered_in_current_sha_verified_manifest=sum(row.get("registered_in_verified_manifest", False) for row in entries),
        fit_receipt_sha_matches=sum(row.get("fit_receipt_sha_matches", False) for row in entries),
        current_size_matches=sum(row.get("size_matches", False) for row in entries))
    all_count = len(rows)
    result["status"] = "COMPLETE_METADATA_AND_SIZE_COVERAGE" if all(
        value == all_count for value in (result["completed_fits"], result["fit_receipt_matches_project_units"],
            result["source_bundle_verified_units"], result["source_bundle_historical_sha_verified_units"],
            result["source_bundle_fsynced_units"], result["acknowledgement_verified_status_units"],
            result["manifest_current_sha_matches_certified_units"], result["manifest_fit_receipt_sha_matches_units"],
            result["selected_checkpoint"]["recorded_sha_identity_valid"], result["last_checkpoint"]["recorded_sha_identity_valid"],
            result["selected_checkpoint"]["fit_selected_sha_matches"],
            result["selected_source_validation_archive"]["registered_in_current_sha_verified_manifest"],
            result["selected_source_validation_archive"]["current_size_matches"],
            result["selected_source_validation_archive"]["fit_receipt_sha_matches"],
            result["selected_checkpoint"]["current_size_matches"],
            result["last_checkpoint"]["current_size_matches"], result["source_evaluation_archive"]["receipt_sha_identity_matches"],
            result["source_evaluation_archive"]["fsynced"], result["target_evaluation_archive"]["fsynced"],
            result["source_evaluation_archive"]["current_size_matches"], result["target_evaluation_archive"]["receipt_sha_identity_matches"],
            result["target_evaluation_archive"]["current_size_matches"])) and not result["issue_counts"] else "PARTIAL_METADATA_AND_SIZE_COVERAGE"
    return result


def audit(reader, args, registrations, fits):
    if args.archive_root is None:
        return dict(status="ARCHIVE_ROOT_NOT_PROVIDED", content_rehashed=False), []
    loaded = reader.read(args.archive_root / "ARCHIVE_STATE.json", optional=True)
    if loaded is None:
        return dict(status="ARCHIVE_STATE_MISSING", content_rehashed=False), []
    state, digest = loaded
    fit_lookup = {row["unit"]["name"]: row for row in fits}
    rows = [audit_archive_unit(reader, args, item, fit_lookup, state["units"].get(item["unit"]["name"]))
            for item in registrations]
    result = summarize(rows)
    result.update(archive_state_sha256=digest, checkpoint_and_prediction_content_rehashed=False,
        json_manifest_verification="current JSON file SHA retained; original archive serializer replay compared with certified manifest SHA",
        historical_SHA_certificates_and_current_file_sizes_are_separate=True)
    return result, rows
