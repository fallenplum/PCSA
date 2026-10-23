"""Synthetic parent-process state tests; no real subprocess, Git, data or steps."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "probe_driver_test", Path(__file__).resolve().parents[1] /
    "scripts/autonomous_research_20261020/drive_native_curve_probe_formal.py")
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)
SHA = "a" * 64
UID = "F001__F__seed42"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    private, public = root / "private", root / "results"
    monkeypatch.setattr(d, "ROOT", root)
    monkeypatch.setattr(d, "PRIVATE", private)
    monkeypatch.setattr(d, "PUBLIC", public)
    checked = []
    c = SimpleNamespace(
        receipt_path=lambda u: public / u["unit_id"] / "source_receipt.json",
        private_run=lambda u: private / "runs" / u["unit_id"])
    monkeypatch.setattr(d, "common", lambda: c)
    monkeypatch.setattr(d, "checked_worker_receipt", lambda u, lock_sha, **kw:
                        checked.append((u["unit_id"], dict(kw, require_exit=True))))
    monkeypatch.setattr(d, "publication_preflight", lambda paths: "1" * 40)
    return SimpleNamespace(root=root, private=private, public=public, c=c,
                           checked=checked, unit={"unit_id": UID, "phase": "P0"})


def receipts(rig):
    for name in ("source_receipt.json", "execution_receipt.json"):
        d.write_new(rig.public / UID / name, {"status": "COMPLETE", "unit_id": UID})


def test_actual_child_exit_is_separate_from_worker_receipts(rig):
    calls = []
    def fake(command, **kwargs):
        calls.append(command)
        assert not rig.c.private_run(rig.unit).exists(), "parent pre-created worker claim path"
        rig.c.private_run(rig.unit).mkdir(parents=True)
        receipts(rig)
        kwargs["stdout"].write(b"synthetic worker exit\n")
        return SimpleNamespace(returncode=0)
    result = d.run_worker({}, SHA, rig.unit, run=fake)
    assert result["status"] == "COMPLETE_EXIT_0" and result["exit_code"] == 0
    assert len(calls) == 1 and calls[0][-5:] == ["train", "--unit-id", UID, "--lock-sha256", SHA]
    assert (rig.private / "driver_runs" / UID / "ACTUAL_PROCESS_EXIT.json").is_file()
    assert not (rig.private / "runs" / UID / "UNIT_PUBLICATION.json").exists()
    assert rig.checked[-1][1] == {"require_exit": True, "require_publication": False}


def test_failed_worker_is_never_relaunched(rig):
    calls = []
    def fake(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(returncode=7)
    with pytest.raises(RuntimeError, match="FAILED_EXIT_7"):
        d.run_worker({}, SHA, rig.unit, run=fake)
    with pytest.raises(RuntimeError, match="ATTEMPT_ALREADY_EXISTS"):
        d.run_worker({}, SHA, rig.unit, run=fake)
    assert calls == [1]
    record = d.read_json(rig.private / "driver_runs" / UID / "ACTUAL_PROCESS_EXIT.json")
    assert record["exit_code"] == 7 and record["status"] == "FAILED_EXIT"
    assert not (rig.public / UID / "PROCESS_EXIT_RECEIPT.json").exists()


def test_launch_exception_keeps_claim_and_does_not_invent_exit(rig):
    def fake(*args, **kwargs):
        raise OSError("synthetic launch error")
    with pytest.raises(OSError):
        d.run_worker({}, SHA, rig.unit, run=fake)
    folder = rig.private / "driver_runs" / UID
    assert (folder / "DRIVER_ATTEMPT.json").exists()
    assert d.read_json(folder / "DRIVER_PROCESS_LAUNCH_FAILURE.json")["worker_exit_observed"] is False
    assert not (folder / "ACTUAL_PROCESS_EXIT.json").exists()


def test_exit_zero_without_receipts_does_not_authorize_completion(rig):
    with pytest.raises(RuntimeError, match="WITHOUT_COMPLETE_RECEIPTS"):
        d.run_worker({}, SHA, rig.unit, run=lambda *a, **k: SimpleNamespace(returncode=0))
    assert d.read_json(rig.private / "driver_runs" / UID / "ACTUAL_PROCESS_EXIT.json")["exit_code"] == 0
    assert not (rig.public / UID / "PROCESS_EXIT_RECEIPT.json").exists()


def test_existing_worker_claim_prevents_driver_launch(rig):
    d.write_new(rig.private / "runs" / UID / "UNIT_CLAIM.json", {"test": True})
    with pytest.raises(RuntimeError, match="WORKER_ATTEMPT_ALREADY_EXISTS"):
        d.run_worker({}, SHA, rig.unit, run=lambda *a, **k: pytest.fail("unexpected launch"))


@pytest.mark.parametrize("value", [
    {"targets": [0.9]}, {"path": "D:/private/data.npz"},
    {"result": {"path": "/home/user/weights.pt"}}, {"values": list(range(20))},
    {"mae": float("nan")}, {"status": {1, 2}},
])
def test_private_or_nonfinite_receipts_rejected(value):
    with pytest.raises((RuntimeError, ValueError)):
        d.safe_public_receipt(value)


def test_public_hashes_and_anonymous_aggregate_are_allowed():
    d.safe_public_receipt({"unit_id": UID, "checkpoint_sha256": SHA,
                           "source_mae": 0.1, "updates": 20, "source_masks_sha256": SHA})


class FakeGit:
    def __init__(self, rig, fail_push=False):
        self.rig, self.fail_push = rig, fail_push
        self.calls, self.paths = [], []
        self.head, self.remote = "1" * 40, "1" * 40

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "add":
            self.paths = list(args[2:])
            return b""
        if args[:4] == ("diff", "--cached", "--name-only"):
            return "\n".join(self.paths).encode()
        if args[:3] == ("diff", "--name-only"):
            return b""
        if args[0] == "show":
            rel = args[1].split(":", 1)[1]
            return (self.rig.root / rel).read_bytes()
        if args[0] == "commit":
            self.head = "2" * 40
            return b""
        if args[0] == "rev-parse":
            return self.head.encode()
        if args[0] == "diff-tree":
            return "\n".join(self.paths).encode()
        if args[0] == "branch":
            return d.BRANCH.encode()
        if args[0] == "push":
            if self.fail_push:
                raise RuntimeError("synthetic network failure")
            self.remote = self.head
            return b""
        if args[0] == "ls-remote":
            return (self.remote + "\trefs/heads/" + d.BRANCH).encode()
        raise AssertionError(args)


def ready_for_publish(rig):
    receipts(rig)
    d.write_new(rig.public / UID / "PROCESS_EXIT_RECEIPT.json",
                {"status": "COMPLETE_EXIT_0", "exit_code": 0, "unit_id": UID})


def test_only_three_receipts_are_committed_before_proof(rig, monkeypatch):
    ready_for_publish(rig)
    fake = FakeGit(rig)
    monkeypatch.setattr(d, "git", fake)
    proof = d.publish_unit({}, SHA, rig.unit)
    assert proof["status"] == "REMOTE_VERIFIED" and proof["remote_commit"] == "2" * 40
    added = [args for args in fake.calls if args[0] == "add"]
    assert len(added) == 1 and len(added[0][2:]) == 3
    assert all(name.startswith("results/") for name in added[0][2:])
    assert all(".cache" not in name for name in added[0][2:])
    assert not any("--force" in call or "origin" in call for call in fake.calls)
    assert (rig.private / "runs" / UID / "UNIT_PUBLICATION.json").is_file()


def test_push_failure_preserved_then_explicit_recovery_never_retrains(rig, monkeypatch):
    ready_for_publish(rig)
    fake = FakeGit(rig, fail_push=True)
    monkeypatch.setattr(d, "git", fake)
    with pytest.raises(RuntimeError, match="synthetic network failure"):
        d.publish_unit({}, SHA, rig.unit)
    private = rig.private / "runs" / UID
    assert not (private / "UNIT_PUBLICATION.json").exists()
    assert (private / "LOCAL_COMMIT_001.json").exists()
    fake.fail_push = False
    # Simulate an empty index after commit, while preserving diff-tree identity.
    saved = fake.__call__
    def recovery_git(*args):
        if args == ("diff", "--cached", "--name-only"):
            fake.calls.append(args)
            return b""
        return saved(*args)
    monkeypatch.setattr(d, "git", recovery_git)
    proof = d.publish_unit({}, SHA, rig.unit, recover=True)
    assert proof["remote_commit"] == "2" * 40
    assert len([x for x in fake.calls if x[0] == "commit"]) == 1
    assert len([x for x in fake.calls if x[0] == "add"]) == 1
    assert not (private / "DRIVER_ATTEMPT.json").exists()


def test_remote_divergence_blocks_recovery_without_force(rig, monkeypatch):
    ready_for_publish(rig)
    fake = FakeGit(rig, fail_push=True)
    monkeypatch.setattr(d, "git", fake)
    with pytest.raises(RuntimeError):
        d.publish_unit({}, SHA, rig.unit)
    fake.remote = "3" * 40
    saved = fake.__call__
    def recovery_git(*args):
        return b"" if args == ("diff", "--cached", "--name-only") else saved(*args)
    monkeypatch.setattr(d, "git", recovery_git)
    with pytest.raises(RuntimeError, match="REMOTE_DIVERGED"):
        d.publish_unit({}, SHA, rig.unit, recover=True)
    assert not any("--force" in call for call in fake.calls)


def test_phase_stops_before_second_fit_on_first_failure(rig, monkeypatch):
    units = [{"unit_id": "F%03d__%s__seed42" % (f, mode), "phase": "P0"}
             for f in range(1, 33) for mode in ("Z", "C", "F")]
    rig.c.verify_lock = lambda **kw: ({"P0_units": units}, SHA)
    rig.c.assert_phase_authorized = lambda lock, phase: None
    calls = []
    def failed(*args):
        calls.append(args[2]["unit_id"])
        raise RuntimeError("synthetic first fit failed")
    monkeypatch.setattr(d, "run_worker", failed)
    monkeypatch.setattr(d, "publish_unit", lambda *a: pytest.fail("publish after failed fit"))
    with pytest.raises(RuntimeError, match="first fit failed"):
        d.run_phase(SHA, "P0")
    assert calls == ["F001__Z__seed42"]


def test_unit_path_traversal_rejected(rig):
    with pytest.raises(RuntimeError, match="BAD_UNIT_ID"):
        d.run_worker({}, SHA, {"unit_id": "../../other"}, run=lambda *a, **k: pytest.fail("launch"))


def test_real_checked_receipt_interface_is_unit_then_lock(monkeypatch):
    calls = []
    runner = SimpleNamespace(checked_receipt=lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(d.importlib, "import_module", lambda name: runner if
                        name == "scripts.autonomous_research_20261020.run_native_curve_probe_formal"
                        else pytest.fail("wrong deferred import"))
    d.checked_worker_receipt({"unit_id": UID}, SHA, require_publication=True)
    assert calls == [(({"unit_id": UID}, SHA), {"require_exit": True, "require_publication": True})]
