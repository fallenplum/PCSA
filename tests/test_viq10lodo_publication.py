"""Public artifact policy and mutation-free publication tests."""
from contextlib import nullcontext
import json
import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from scripts.viq10lodo import publication as p


def test_public_paths_require_explicit_allowlist():
    assert p.public_path_allowed("scripts/viq10lodo/bmf_ic2ml.py")
    assert p.public_path_allowed("scripts/viq10lodo/_cp_official_core.py")
    assert p.public_path_allowed("scripts/viq10lodo/BATTERYLIFE_CPTRANSFORMER_LICENSE.txt")
    assert p.public_path_allowed("results/viq_only_10lodo_v1/fits/unit.json")
    assert not p.public_path_allowed(".cache/viq_only_10lodo_v1/selected.pt")
    assert not p.public_path_allowed("results/viq_only_10lodo_v1/labels.npz")
    assert not p.public_path_allowed("scripts/viq10lodo/models/BatteryMFormer.py")
    assert not p.public_path_allowed("scripts/viq10lodo/IC2ML.py")
    assert not p.public_path_allowed("tests/test_unrelated.py")
    assert not p.public_path_allowed("scripts/viq10lodo/../secret.json")


def test_sensitive_text_scan_does_not_echo_values():
    windows = chr(68) + ":" + chr(92) + "private" + chr(92) + "run"
    battery = "_".join(("HUST", "synthetic")) + ".pkl"
    credential = json.dumps({"pass" + "word": "synthetic" + "secret"})
    examples = [(windows, "PRIVATE_ABSOLUTE_WINDOWS_PATH"),
                (battery, "PRIVATE_BATTERY_IDENTIFIER"),
                (credential, "POSSIBLE_CREDENTIAL")]
    for value, rule in examples:
        findings = p.scan_text("report/viq_only_10lodo_v1/test.md", value)
        assert rule in {row["rule"] for row in findings}
        assert all(value not in str(row) for row in findings)


def test_data_arrays_are_blocked_but_code_field_names_are_allowed():
    raw = json.dumps({"target_encoded": [0.1, 0.2]})
    assert any(row["rule"] == "PRIVATE_ARRAY_OR_IDENTITIES" for row in p.scan_text("results/viq_only_10lodo_v1/run.json", raw))
    assert p.scan_text("scripts/viq10lodo/io.py", 'return pack["target_encoded"]') == []
    schema = json.dumps({"predictions": {"query_records": [101, 140], "anchor_record": 100}})
    assert p.scan_text("configs/viq_only_10lodo_v1/SPEC.json", schema) == []
    assert p.scan_text("results/viq_only_10lodo_v1/run.json", schema)


def test_commit_requires_registered_execution_lock():
    with patch.object(p.c, "process_lock", return_value=nullcontext()), \
         patch.object(p.c, "verify_lock", side_effect=RuntimeError("NO_LOCK")), \
         patch.object(p, "_git") as git:
        with pytest.raises(RuntimeError, match="NO_LOCK"):
            p.commit_push({}, "Record completed source unit")
        git.assert_not_called()


def test_commit_stages_only_reviewed_paths_and_never_force_pushes():
    path = "results/viq_only_10lodo_v1/fits/synthetic_unit.json"
    payload = b"synthetic safe aggregate\n"
    prepared = dict(status="PUBLICATION_READY", changed_paths=[path],
        files=[dict(path=path, sha256=hashlib.sha256(payload).hexdigest())])
    commands = []
    def git(arguments, **kwargs):
        commands.append(arguments)
        if arguments[:3] == ["diff", "--cached", "--name-only"]:
            output = (path + chr(0)).encode()
        elif arguments[0] == "diff-tree":
            output = (path + chr(0)).encode()
        elif arguments[0] == "show":
            output = payload
        elif arguments[0] == "rev-parse":
            output = b"synthetic_commit\n"
        elif arguments[0] == "ls-remote":
            output = ("synthetic_commit\trefs/heads/" + p.EXPECTED_BRANCH).encode()
        else:
            output = b""
        return SimpleNamespace(stdout=output, returncode=0)
    with patch.object(p.c, "process_lock", return_value=nullcontext()), \
         patch.object(p.c, "verify_lock", return_value={}), \
         patch.object(p, "prepare_publication", return_value=prepared), \
         patch.object(p, "_git", side_effect=git), patch.object(p.c, "write"):
        result = p.commit_push(prepared, "Record completed source unit")
    assert result["status"] == "PUSHED"
    assert [row for row in commands if row[0] == "add"] == [["add", "--", path]]
    push = next(row for row in commands if row[0] == "push")
    assert push == ["push", "pcsa", "HEAD:refs/heads/" + p.EXPECTED_BRANCH]
    assert all("--force" not in row and "-f" not in row for row in commands)


def test_known_identifier_without_file_suffix_is_blocked():
    identifier = "_".join(("HUST", "synthetic_private"))
    findings = p.scan_text("report/viq_only_10lodo_v1/test.md", identifier,
        protected_identifiers=[identifier])
    assert any(row["rule"] == "KNOWN_PRIVATE_BATTERY_IDENTIFIER" for row in findings)
