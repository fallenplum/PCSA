"""Bounded artificial I/O only: no installation in a real worker or fitting."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reference_transfer_safe_io_tested", ROOT / "scripts/autonomous_research_20261020/reference_transfer_safe_io.py")
s = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s)
OLD_SPEC = importlib.util.spec_from_file_location("safe_io_original_writer_fixture", ROOT / "scripts/run_autonomous_capacity_baselines.py")
old = importlib.util.module_from_spec(OLD_SPEC)
OLD_SPEC.loader.exec_module(old)


def patch(tmp_path):
    return s.SafeIO(tmp_path / "private", tmp_path / "public", clean=old.clean)


def error(code):
    exc = PermissionError("artificial error: message must never enter receipt")
    exc.winerror = code
    return exc


def test_json_bytes_identical_to_original_clean_and_lf(tmp_path):
    safe = patch(tmp_path)
    payload = {"中文": np.float32(.5), "nested": [float("nan"), float("inf"), np.int64(3)]}
    before = tmp_path / "old.json"
    after = safe.private / "ledger.json"
    old.jwrite(before, payload)
    safe.jwrite(after, payload)
    assert before.read_bytes() == after.read_bytes()
    assert s.read(after) == {"中文": .5, "nested": [None, None, 3]}
    assert b"\r\n" not in after.read_bytes()


def test_npz_and_torch_serialize_once_restore_semantics(tmp_path):
    safe = patch(tmp_path)
    arrays = {"a": np.arange(8, dtype=np.float32), "mask": np.array([True, False])}
    old.save_npz(tmp_path / "original.npz", **arrays)
    safe.save_npz(safe.private / "ridge_grid.npz", **arrays)
    with np.load(tmp_path / "original.npz", allow_pickle=False) as x, np.load(safe.private / "ridge_grid.npz", allow_pickle=False) as y:
        assert x.files == y.files
        assert all(np.array_equal(x[k], y[k]) for k in x.files)
    payload = {"state": torch.arange(8, dtype=torch.float32), "epoch": 29}
    old.save_torch(tmp_path / "original.pt", payload)
    safe.save_torch(safe.private / "last.pt", payload)
    x = torch.load(tmp_path / "original.pt", weights_only=False)
    y = torch.load(safe.private / "last.pt", weights_only=False)
    assert x["epoch"] == y["epoch"] and torch.equal(x["state"], y["state"])


def test_shared_delete_reader_releases_handle_before_replacement(tmp_path):
    safe = patch(tmp_path)
    path = safe.private / "ledger.json"
    safe.jwrite(path, {"cursor": 1})
    with s.open_shared_read(path) as held:
        assert held.read() == path.read_bytes()
        held.seek(0)
        assert json.loads(held.read()) == {"cursor": 1}
    assert held.closed
    safe.jwrite(path, {"cursor": 2})
    assert safe.read(path) == {"cursor": 2}
    path.unlink()  # The read_bytes/read helpers also released their handles.
    with pytest.raises(OSError):
        s.read_bytes(path)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows open-target replacement behavior")
def test_transient_windows_held_reader_released_during_bounded_retry(tmp_path, monkeypatch):
    safe = patch(tmp_path)
    path = safe.private / "ledger.json"
    safe.jwrite(path, {"cursor": 1})
    held = s.open_shared_read(path)
    delays = []
    def release(delay):
        delays.append(delay)
        held.close()
    monkeypatch.setattr(s.time, "sleep", release)
    try:
        safe.jwrite(path, {"cursor": 2})
    finally:
        held.close()
    assert s.read(path) == {"cursor": 2}
    # Some Windows/filesystem versions may permit replacement immediately.
    # If it was blocked, exactly that same temp is retried after release.
    assert delays in ([], [.02])


def test_only_replace_retried_same_serialization_and_payload_bytes(tmp_path, monkeypatch):
    safe = patch(tmp_path)
    real_replace, real_dump = os.replace, json.dump
    observed, serializations, sleeps = [], [], []
    def replace(source, target):
        observed.append((Path(source), Path(target), Path(source).read_bytes()))
        if len(observed) < 3:
            raise error(5 if len(observed) == 1 else 32)
        return real_replace(source, target)
    def dump(*args, **kwargs):
        serializations.append(1)
        return real_dump(*args, **kwargs)
    monkeypatch.setattr(s.os, "replace", replace)
    monkeypatch.setattr(s.json, "dump", dump)
    monkeypatch.setattr(s.time, "sleep", sleeps.append)
    safe.jwrite(safe.private / "ledger.json", {"payload-secret": "never log"})
    assert len(serializations) == 1 and len(observed) == 3
    assert observed[0] == observed[1] == observed[2]
    assert sleeps == [.02, .04]
    receipt = safe.snapshot()
    assert "payload-secret" not in json.dumps(receipt)
    assert "message must never" not in json.dumps(receipt)
    assert [e["attempt"] for e in receipt["events"] if e["operation"] == "replace"] == [1, 2, 3]


def test_exhaustion_retains_temp_and_other_errors_not_retried(tmp_path, monkeypatch):
    safe = patch(tmp_path)
    calls, sleeps = [], []
    def fail(source, target):
        calls.append(1)
        raise error(5)
    monkeypatch.setattr(s.os, "replace", fail)
    monkeypatch.setattr(s.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError):
        safe.jwrite(safe.private / "ledger.json", {"cursor": 1})
    assert len(calls) == 8 and len(sleeps) == 7 and max(sleeps) <= .2
    assert (safe.private / "ledger.json.tmp").is_file()
    calls.clear()
    def other(source, target):
        calls.append(1)
        raise error(13)
    monkeypatch.setattr(s.os, "replace", other)
    with pytest.raises(PermissionError):
        safe.jwrite(safe.private / "ledger.json", {})
    assert len(calls) == 1


def test_write_bounds_receipt_private_and_no_recursive_event_logging(tmp_path):
    safe = patch(tmp_path)
    with pytest.raises(PermissionError, match="OUTSIDE"):
        safe.jwrite(tmp_path / "outside.json", {})
    safe.jwrite(safe.public / "RUN_STATUS.json", {})
    before = list(safe.events)
    safe.write_receipt(safe.private / "IO_RECEIPT.json")
    assert safe.events == before
    assert s.read(safe.private / "IO_RECEIPT.json")["events"] == before
    with pytest.raises(PermissionError, match="PRIVATE"):
        safe.write_receipt(safe.public / "IO_RECEIPT.json")


def test_explicit_fake_module_install_and_uninstall_preserve_originals(tmp_path):
    qualified_writer = lambda *args: None
    original = lambda *args: None
    fake_old = SimpleNamespace(clean=old.clean, jwrite=original, save_npz=original, save_torch=original)
    qualified = SimpleNamespace(read=original, jwrite=qualified_writer)
    c = SimpleNamespace(PRIVATE=tmp_path / "p", PUBLIC=tmp_path / "u", read=original,
                        jwrite=original, old=fake_old, qualified=qualified)
    alias = SimpleNamespace(**vars(c))
    overlay = s.install(c, aliases=(alias,))
    try:
        assert c.read == alias.read == qualified.read == overlay.read
        assert c.jwrite == alias.jwrite == fake_old.jwrite == overlay.jwrite
        assert qualified.jwrite is qualified_writer
        with pytest.raises(RuntimeError, match="ALREADY"):
            s.install(c)
        c.jwrite(c.PRIVATE / "ledger.json", {"cursor": 1})
        assert alias.read(c.PRIVATE / "ledger.json") == {"cursor": 1}
    finally:
        overlay.uninstall()
    assert c.read is alias.read is fake_old.jwrite is qualified.read is original
    assert qualified.jwrite is qualified_writer


def test_unknown_filename_and_error_detail_redacted_from_memory_receipt(tmp_path):
    safe = patch(tmp_path)
    sensitive = safe.private / "private_battery_identifier.json"
    safe.jwrite(sensitive, {"secret": 42})
    safe.read(sensitive)
    text = json.dumps(safe.snapshot())
    assert "private_battery_identifier" not in text and "secret" not in text
    assert "OTHER.json" in text
