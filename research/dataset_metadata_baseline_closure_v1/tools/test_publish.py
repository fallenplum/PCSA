"""Finite synthetic publication checks, with no real repository mutations."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import publish as p


def make_payload(directory, files):
    directory.mkdir(parents=True)
    records = {}
    for relative, text in files.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        records[relative] = {"sha256": p.sha(path), "bytes": path.stat().st_size,
                             "origin": "synthetic", "source_sha256": None,
                             "exact_source_bytes": False}
    manifest = dict(status="PRIVACY_CHECKED_STAGE_PAYLOAD", public_task=p.PUBLIC_NAME,
                    files=records, sourceper_battery_values_published=False)
    (directory / "PUBLISH_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def expect_error(function, fragment):
    try:
        function()
    except ValueError as error:
        assert fragment in str(error), str(error)
    else:
        raise AssertionError("EXPECTED_FAILURE_" + fragment)


def run():
    root = p.HERE / "test_runs" / datetime.now(timezone.utc).strftime("synthetic_%Y%m%dT%H%M%S%f")
    root.mkdir(parents=True)
    assert root.resolve().is_relative_to(p.HERE.resolve())
    checks = []

    private_path = chr(90) + ":" + "/private/example"
    cell_name = "CELL_PRIVATE001" + ".pkl"
    source = dict(sourceper_battery_values_published=False, per_battery_values_published=False,
                  private_arrays_published=False, per_cell_pickle_value_read=False,
                  battery_ids=["one", "two"], password="synthetic", host="synthetic-host",
                  private_path=private_path, filename=cell_name, labels=[0.1, 0.2],
                  source_sha256="1" * 64, ordinary_count=7,
                  official_source="https://github.com/example/project")
    cleaned = p.clean_json(source, Counter())
    assert cleaned["sourceper_battery_values_published"] is False
    assert cleaned["per_battery_values_published"] is False
    assert cleaned["per_cell_pickle_value_read"] is False
    assert not {"battery_ids", "password", "host", "labels"} & cleaned.keys()
    assert cleaned["source_sha256"] == "1" * 64 and cleaned["ordinary_count"] == 7
    assert cleaned["private_path"] == "[PRIVATE_PATH_REDACTED]"
    assert cleaned["filename"] == "[INDIVIDUAL_ID_REDACTED]"
    assert cleaned["official_source"] == source["official_source"]
    assert p.clean_json(cleaned, Counter()) == cleaned
    checks.append("negative_privacy_flags_retained_and_sensitive_fields_removed")

    csv_path = root / "safe.csv"
    csv_path.write_text("domain,per_cell_pickle_value_read\nCALCE,False\n", encoding="utf-8")
    p.privacy_scan(csv_path)
    unsafe = root / "unsafe.csv"
    unsafe.write_text("battery_id,value\none,1\n", encoding="utf-8")
    expect_error(lambda: p.privacy_scan(unsafe), "INDIVIDUAL_COLUMNS")
    checks.append("aggregate_csv_flags_accepted_individual_columns_rejected")

    delivery = p.Delivery(root / "copy")
    code = root / "source.py"
    code.write_text("def forward(value):\n    return value + 1\n", encoding="utf-8")
    delivery.copy(code, "code/source.py", "synthetic")
    assert (delivery.output / "code/source.py").read_bytes() == code.read_bytes()
    code.write_text("private_location = " + repr(private_path) + "\n", encoding="utf-8")
    expect_error(lambda: delivery.copy(code, "code/rejected.py", "synthetic"), "PRIVATE_LITERAL")
    checks.append("published_source_exact_bytes_and_private_literal_withheld")

    synthetic_source = p.TASK / "visualization/test_pipeline.py"
    assert p.sha(synthetic_source) in p.SYNTHETIC_TEST_SOURCE_SHA256[synthetic_source.name]
    delivery.copy(synthetic_source, "code/test_pipeline.py", "authenticated_synthetic_test")
    p.privacy_scan(delivery.output / "code/test_pipeline.py")
    assert (delivery.output / "code/test_pipeline.py").read_bytes() == synthetic_source.read_bytes()
    changed_source = synthetic_source.read_bytes() + b"\n# altered bytes\n"
    assert p.CELL_FILE.search(p.source_scan_text(changed_source, synthetic_source.name))
    assert p.CELL_FILE.search(p.source_scan_text(synthetic_source.read_bytes(), "unrelated.py"))
    checks.append("synthetic_fixture_exception_requires_exact_registered_source_hash")

    regex_source = p.TASK / "visualization/qa_metadata_strata.py"
    assert p.sha(regex_source) == p.GENERIC_PRIVACY_REGEX_SOURCE_SHA256[regex_source.name]
    delivery.copy(regex_source, "code/qa_metadata_strata.py", "authenticated_generic_privacy_regex")
    p.privacy_scan(delivery.output / "code/qa_metadata_strata.py")
    assert (delivery.output / "code/qa_metadata_strata.py").read_bytes() == regex_source.read_bytes()
    real_private_location = "/" + "home/" + "synthetic_user/protected_file"
    modified_payload = regex_source.read_bytes() + ("\nlocation = " + repr(real_private_location) + "\n").encode()
    scanned = p.source_scan_text(modified_payload, regex_source.name)
    assert real_private_location in scanned and p.PRIVATE_PATH.search(scanned)
    invalid_source = root / "qa_metadata_strata.py"
    invalid_source.write_bytes(modified_payload)
    expect_error(lambda: delivery.copy(invalid_source, "code/rejected_regex.py", "synthetic"), "PRIVATE_LITERAL")
    checks.append("generic_privacy_regex_exception_requires_exact_sha_and_rejects_real_private_paths")

    curve = dict(status="EXISTING_VALIDATED_DOMAIN_TRAJECTORIES", minimum_public_cells=2,
                 models=["SR-111"] + ["SYNTHETIC_MODEL_" + str(i) for i in range(5)],
                 seeds=[31415, 2024, 1234], domain_arrays=[])
    curve["selected_arrays"] = [dict(model=model, fold=domain, seed=seed, archive_sha256="f" * 64)
                                for model in curve["models"] for domain in p.FOLDS for seed in p.SEEDS]
    for domain in p.FOLDS:
        values = [0.9] * 19 + [None]
        curve["domain_arrays"].append(dict(domain=domain, records=list(range(101, 121)),
            n_cells=[2] * 19 + [1], observed_mean=values,
            models={model: dict(mean=values, seed_min=values, seed_max=values) for model in curve["models"]}))
    cleaned_curve = p.clean_public_json(curve, Counter(), "DOMAIN_MEAN_TRAJECTORY_DATA.json")
    assert cleaned_curve == curve
    curve["domain_arrays"][0]["observed_mean"][-1] = 0.9
    expect_error(lambda: p.clean_public_json(curve, Counter(), "DOMAIN_MEAN_TRAJECTORY_DATA.json"),
                 "SINGLE_CELL_DOMAIN_CURVE_VALUE_FORBIDDEN")
    checks.append("supported_domain_means_preserved_and_single_cell_curve_values_rejected")

    assert p.MERGED_STAGE in p.STAGES
    assert p.public_unit(dict(unit=dict(arm="CPMLP-VIQ", fold="CALCE", seed=31415)), p.MERGED_STAGE)
    assert "MERGED_TARGET_GATE_ADAPTER.json" in p.SNAPSHOT_ROOT_FILES
    attributes = root / ".gitattributes"
    attributes.write_bytes(b"* -text\n")
    p.privacy_scan(attributes)
    attributes.write_bytes(b"* text\n")
    expect_error(lambda: p.privacy_scan(attributes), "BYTE_PRESERVATION")
    checks.append("merged_gate_identity_allowlist_and_task_scoped_byte_preservation")

    snapshot = root / "synthetic_snapshot"
    for stage, filename in ((p.MERGED_STAGE, "ALL_SOURCE_SELECTIONS_SEALED.json"),
                            (p.SAMBA_STAGE, "MERGED_TARGET_GATE_ADAPTER.json")):
        artifact = snapshot / "results" / stage / filename
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(json.dumps(dict(status="SYNTHETIC_METADATA", target_scored=False)), encoding="utf-8")
    operational = snapshot / "operational/SOURCE_EVALUATION_PROGRESS.json"
    operational.parent.mkdir(parents=True, exist_ok=True)
    operational.write_text(json.dumps(dict(status="SYNTHETIC_SOURCE_ONLY", target_labels_read=False)), encoding="utf-8")
    snapshot_delivery = p.Delivery(root / "snapshot_delivery")
    p.snapshot_files(snapshot_delivery, snapshot, 1, {})
    assert all((snapshot_delivery.output / "results" / stage / filename).is_file()
               for stage, filename in ((p.MERGED_STAGE, "ALL_SOURCE_SELECTIONS_SEALED.json"),
                                        (p.SAMBA_STAGE, "MERGED_TARGET_GATE_ADAPTER.json")))
    assert (snapshot_delivery.output / "results/operational/SOURCE_EVALUATION_PROGRESS.json").is_file()
    checks.append("exact_merged_samba_and_operational_metadata_snapshots_are_published")

    payload1 = make_payload(root / "payload1", {"README.md": "version one\n", "report/retained.md": "retained\n"})
    repo = root / "synthetic_repo"
    repo.mkdir()
    outside_dirty = repo / "unrelated_dirty.py"
    outside_dirty.write_text("user_dirty = True\n", encoding="utf-8")
    p.apply(payload1, repo)
    target = repo / "research" / p.PUBLIC_NAME
    own_manifest1 = p.read(target / "PUBLISH_MANIFEST.json")
    assert own_manifest1["files"]["README.md"]["sha256"] == p.sha(target / "README.md")
    payload2 = make_payload(root / "payload2", {"README.md": "version two\n", "results/new.json": "{}\n"})
    unrelated = target / "user_note.md"
    unrelated.write_text("user data\n", encoding="utf-8")
    p.apply(payload2, repo)
    assert (target / "README.md").read_text() == "version two\n"
    assert (target / "report/retained.md").read_text() == "retained\n"
    assert unrelated.read_text() == "user data\n"
    assert outside_dirty.read_text() == "user_dirty = True\n"
    checks.append("only_manifest_owned_files_updated_unrelated_and_retained_files_preserved")

    foreign_repo = root / "foreign_repo"
    foreign = foreign_repo / "research" / p.PUBLIC_NAME / "README.md"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("foreign\n", encoding="utf-8")
    expect_error(lambda: p.apply(payload1, foreign_repo), "UNOWNED_PUBLIC_FILE_CONFLICT")
    assert foreign.read_text() == "foreign\n" and not (foreign.parent / "report").exists()
    checks.append("foreign_name_collision_rejected_before_any_public_write")

    (target / "README.md").write_text("external edit\n", encoding="utf-8")
    expect_error(lambda: p.apply(payload1, repo), "CHANGED_OUTSIDE_PUBLISHER")
    assert (target / "README.md").read_text() == "external edit\n"
    checks.append("external_edit_of_owned_file_rejected")

    recovery_repo = root / "recovery_repo"
    recovery_repo.mkdir()
    original_write = p.atomic_public_write
    attempted = 0

    def interrupted_write(*args):
        nonlocal attempted
        attempted += 1
        if attempted == 2:
            raise OSError("SYNTHETIC_INTERRUPTED_WRITE")
        return original_write(*args)

    p.atomic_public_write = interrupted_write
    try:
        try:
            p.apply(payload1, recovery_repo)
        except OSError as error:
            assert "SYNTHETIC_INTERRUPTED_WRITE" in str(error)
        else:
            raise AssertionError("INTERRUPTION_NOT_SIMULATED")
    finally:
        p.atomic_public_write = original_write
    p.apply(payload1, recovery_repo)
    recovery_target = recovery_repo / "research" / p.PUBLIC_NAME
    assert p.sha(recovery_target / "README.md") == p.sha(payload1 / "README.md")
    assert (recovery_target / "report/retained.md").is_file()
    checks.append("same_payload_recovers_interrupted_apply_without_foreign_overwrite")

    changed_payload = make_payload(root / "changed_payload", {"README.md": "before\n"})
    (changed_payload / "README.md").write_text("after\n", encoding="utf-8")
    expect_error(lambda: p.verify_payload(changed_payload), "REVIEW_PAYLOAD_CHANGED")
    checks.append("review_payload_hash_tampering_rejected")

    result = dict(status="PASS", checks=checks, synthetic_cases=len(checks),
                  real_repository_mutations=0, actual_target_or_source_arrays_opened=0,
                  training_updates=0, git_commands_executed=0, ssh_commands_executed=0,
                  sourceper_battery_values_published=False)
    output = p.HERE / "SYNTHETIC_PUBLICATION_ACCEPTANCE.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    p.privacy_scan(output)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
