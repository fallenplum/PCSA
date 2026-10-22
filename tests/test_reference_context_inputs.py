"""Artificial-only path, role, isolation and one-attempt product checks."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/prepare_reference_context_inputs.py"
spec = importlib.util.spec_from_file_location("reference_inputs_under_test", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def fake_source(tmp_path, monkeypatch):
    m = module
    if sys.platform == "win32" and not str(tmp_path).startswith("\\\\?\\"):
        tmp_path = Path("\\\\?\\" + str(tmp_path.resolve()))
    root, hcld = tmp_path / "r", tmp_path / "h"
    source = hcld / "dataset/hcld_causal_v1"
    for name, value in (("ROOT", root), ("HCLD_ROOT", hcld), ("SOURCE_ROOT", source),
                        ("PRIVATE", root / "p"), ("PUBLIC", root / "u"), ("REPORT", root / "q")):
        monkeypatch.setattr(m, name, value)
    root.mkdir(); source.mkdir(parents=True); m.REPORT.mkdir()
    code = root / "code.py"; code.write_bytes(b"artificial-code\n")
    monkeypatch.setattr(m, "source_code_paths", lambda: {"code.py": code})
    monkeypatch.setattr(m, "scientific_reference_paths", lambda: {"PROTOCOL.md": m.REPORT / "PROTOCOL.md"})
    (m.REPORT / "PROTOCOL.md").write_bytes(b"artificial-only-protocol\n")
    m.jwrite(m.REPORT / "ENGINEERING_ACCEPTANCE.json", {"status": "PASS", "optimizer_updates": 0,
                                                       "source_sha256": {"code.py": m.sha(code)}})
    for name in ("EXECUTION_LOCK.json", "SOURCE_COMPLETION.json", "GATE_DECISION.json"):
        m.jwrite(root / "results/autonomous_research_20261020/c_raw_information_v1" / name, {"artificial": True})
    train_ids = [f"artificial_train_{i}" for i in range(8)]
    val_ids = [f"artificial_val_{i}" for i in range(6)]
    domains = {uid: f"D{i}" for i, uid in enumerate(train_ids)}
    domains.update({uid: f"D{i}" for i, uid in enumerate(val_ids)})
    native, entries = {}, []
    for i, uid in enumerate(train_ids + val_ids):
        real = (np.linspace(.98, .94, 100) + i / 1000).astype(np.float32)
        point = np.ones((100, 2, 150), dtype=bool)
        row = {"RAW": np.full((100, 2, 3, 150), i + 1, dtype=np.float32),
               "point_valid": point, "coverage": point.reshape(100, 2, 15, 10).mean(-1).astype(np.float32),
               "soh_real": real, "soh_encoded": ((real - np.float32(.8)) / np.float32(.2)).astype(np.float32)}
        native[uid] = row
        directory = source / "private_cells" / hashlib.sha256(uid.encode()).hexdigest()
        m.old.save_npz(directory / "prefix.npz", **row, unrequested_future=np.array([999999.]))
        m.jwrite(directory / "receipt.json", {"artificial": True})
        (directory / "source_target.npz").write_bytes(b"opaque-target-NEVER-np-load")
        e = {"battery_id": uid, "source_target_roles": [{"task": t, "role": "train" if uid in train_ids else "val"} for t in m.TASKS]}
        for kind, pkey, hkey, filename in (("prefix", "prefix_trace_path", "prefix_trace_sha256", "prefix.npz"),
                                          ("receipt", "receipt_path", "receipt_sha256", "receipt.json"),
                                          ("target", "source_target_trace_path", "source_target_trace_sha256", "source_target.npz")):
            path = directory / filename
            e[pkey] = path.relative_to(hcld).as_posix(); e[hkey] = m.sha(path)
        entries.append(e)
    m.jwrite(source / "PROVENANCE_MANIFEST.json", {"status": "PASS", "entries": entries})
    parent = {"tasks": [], "source_contract_binding_sha256": {"artificial": "frozen"}}
    for task in m.TASKS:
        item = {"name": task}
        files = {}
        for role, ids in (("train", train_ids), ("val", val_ids)):
            path = source / task / f"{role}.npz"
            history = np.stack([native[uid]["soh_encoded"] for uid in ids])
            m.old.save_npz(path, ids=np.asarray(ids), domains=np.asarray([domains[uid] for uid in ids]),
                           soh_encoded=history, z100=history[:, -1], target=np.array([123.]), mask=np.array([True]),
                           S=np.array([123.]), RAW=np.array([123.]))
            item[role] = {"path": f"{task}/{role}.npz", "sha256": m.sha(path), "count": len(ids)}
            files[role] = {"sha256": m.sha(path), "count": len(ids)}
        m.jwrite(source / task / "scaler.json", {"must_not_fit_from_this": True})
        m.jwrite(source / task / "manifest.json", {"source_train_domains": [f"D{i}" for i in range(8)],
                "source_validation_domains": [f"D{i}" for i in range(6)], "files": files})
        item["manifest"] = {"path": f"{task}/manifest.json", "sha256": m.sha(source / task / "manifest.json")}
        item["scaler"] = {"path": f"{task}/scaler.json", "sha256": m.sha(source / task / "scaler.json")}
        parent["tasks"].append(item)
    monkeypatch.setattr(m, "verified_parent", lambda: (parent, "parent-sha"))
    monkeypatch.setattr(m, "upstream_paths", lambda: {"point_provenance": source / "PROVENANCE_MANIFEST.json"})
    calls = {"fit": [], "transform": [], "array_reads": []}
    real_load = np.load

    class WhitelistPack:
        def __init__(self, path, *args, **kwargs):
            self.path = Path(path)
            if self.path.name == "source_target.npz":
                raise AssertionError("FUTURE_TARGET_ARCHIVE_OPENED")
            self.pack = real_load(path, *args, **kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.pack.close()
        def __getitem__(self, key):
            allowed = m.PREFIX_FIELDS if self.path.name == "prefix.npz" else ("ids", "domains", "soh_encoded", "z100")
            assert key in allowed, f"FORBIDDEN_ARRAY:{key}"
            calls["array_reads"].append((self.path.name, key))
            return self.pack[key]
    monkeypatch.setattr(m.np, "load", WhitelistPack)

    def fit(rows):
        assert all(r["fold_role"] == "fit" for r in rows)
        ids = [r["battery_id"] for r in rows]
        calls["fit"].append(ids)
        return {"source_scaler": {"train_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
                                  "artificial_mean": float(np.mean([r["soh_real"].mean() for r in rows]))},
                "derived_mean": np.zeros(400), "derived_std": np.ones(400), "keep": np.ones(400, dtype=bool)}
    def transform(rows, scaler):
        calls["transform"].append(([r["battery_id"] for r in rows], rows[0]["fold_role"]))
        encoded = np.stack([r["soh_encoded"] for r in rows])
        s = np.stack([r["soh_real"] for r in rows]) - np.float32(scaler["source_scaler"]["artificial_mean"])
        return {"S": s.astype(np.float32), "features": np.tile(s, (1, 4)).astype(np.float32),
                "soh_encoded": encoded.copy(), "z100": encoded[:, -1].copy()}
    monkeypatch.setitem(sys.modules, "reference_context_features", SimpleNamespace(fit_training_prefixes=fit, transform_prefixes=transform))
    return SimpleNamespace(m=m, parent=parent, native=native, entries=entries, calls=calls, real_load=real_load,
                           domains=domains, train_ids=train_ids, val_ids=val_ids)


def publish(fake):
    fake.m.plan()
    digest = fake.m.sha(fake.m.PUBLIC / "READ_LOCK.json")
    fake.m.jwrite(fake.m.PRIVATE / "READ_LOCK_PUBLICATION.json", {"sha256": digest})
    return digest


def test_plan_32_static_folds_and_metadata_only(fake_source):
    f = fake_source; result = f.m.plan()
    manifest = f.m.read(f.m.PRIVATE / "READ_MANIFEST.json")
    assert result["fold_count"] == len(manifest["folds"]) == 32
    assert set(key for _, key in f.calls["array_reads"]) == {"ids", "domains"}
    for fold in manifest["folds"]:
        assert len(fold["roles"]["held"]) == 1
        assert all(f.domains[uid] != fold["held_domain"] for r in ("fit", "selection") for uid in fold["roles"][r])
        assert set().union(*map(set, fold["roles"].values())) <= set(f.train_ids + f.val_ids)
    assert all(uid not in str(result) for uid in f.train_ids + f.val_ids)
    assert "scaler" not in result or not isinstance(result["scaler"], dict)


@pytest.mark.parametrize("separator", ["/", "\\"])
def test_native_registered_relative_separators_are_equivalent(fake_source, separator):
    f = fake_source; entry = copy.deepcopy(f.entries[0])
    expected = f.m.resolve_trace(entry, "prefix")
    entry["prefix_trace_path"] = entry["prefix_trace_path"].replace("/", separator)
    assert f.m.resolve_trace(entry, "prefix") == expected


@pytest.mark.parametrize("path", ["../outside/prefix.npz", "dataset/../outside/prefix.npz", "..\\outside/prefix.npz",
                                  "C:\\outside\\prefix.npz", "C:prefix.npz", "//host/share/prefix.npz"])
def test_escape_drive_unc_and_mixed_traversal_refused(fake_source, path):
    f = fake_source; entry = copy.deepcopy(f.entries[0]); entry["prefix_trace_path"] = path
    with pytest.raises(RuntimeError):
        f.m.resolve_trace(entry, "prefix")


def test_role_conflict_and_duplicate_provenance_id_are_refused(fake_source):
    f = fake_source; path = f.m.SOURCE_ROOT / "PROVENANCE_MANIFEST.json"
    data = f.m.read(path); data["entries"][0]["source_target_roles"].append({"task": f.m.TASKS[0], "role": "val"})
    f.m.jwrite(path, data)
    with pytest.raises(RuntimeError, match="EXACT_SOURCE_ROLE"):
        f.m.build_manifest(f.parent)
    data["entries"].append(data["entries"][0]); f.m.jwrite(path, data)
    with pytest.raises(RuntimeError, match="DUPLICATE_ID"):
        f.m.build_manifest(f.parent)


def test_wrong_id_directory_and_opaque_target_drift_refused(fake_source):
    f = fake_source; entry = copy.deepcopy(f.entries[0]); entry["prefix_trace_path"] = f.entries[1]["prefix_trace_path"]
    with pytest.raises(RuntimeError, match="WRONG_ID_DIRECTORY"):
        f.m.resolve_trace(entry, "prefix")
    target = f.m.resolve_trace(f.entries[0], "target"); target.write_bytes(b"opaque-change")
    with pytest.raises(RuntimeError, match="CONTENT_CHANGED"):
        f.m.build_manifest(f.parent)


def test_publication_and_accepted_code_are_required(fake_source):
    f = fake_source; f.m.plan(); lock_sha = f.m.sha(f.m.PUBLIC / "READ_LOCK.json")
    with pytest.raises(FileNotFoundError):
        f.m.prepare(lock_sha)
    assert not (f.m.PRIVATE / "CLAIM.json").exists()
    f.m.jwrite(f.m.PRIVATE / "READ_LOCK_PUBLICATION.json", {"sha256": lock_sha})
    (f.m.ROOT / "code.py").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="IDENTITY_CHANGED"):
        f.m.prepare(lock_sha)


def test_prepare_inputs_only_and_exact_fit_membership(fake_source):
    f = fake_source; lock_sha = publish(f); ready = f.m.prepare(lock_sha)
    manifest = f.m.read(f.m.PRIVATE / "READ_MANIFEST.json")
    assert ready["fold_count"] == 32 and len(f.calls["fit"]) == 32
    assert f.calls["fit"] == [fold["roles"]["fit"] for fold in manifest["folds"]]
    assert ready["consumption"]["RAW_arrays_decoded"] == len(f.train_ids + f.val_ids)
    assert ready["consumption"]["prefix_array_decodes"] == {k: 14 for k in f.m.PREFIX_FIELDS}
    assert ready["consumption"]["fold_statistic_fit_attempts"] == ready["consumption"]["fold_statistic_fits_completed"] == 32
    ledger = f.m.read(f.m.PRIVATE / "PREPARATION_LEDGER.json")
    assert ledger["status"] == "COMPLETE" and len(ledger["completed_folds"]) == 32
    assert ready["consumption"]["future_target_arrays_decoded"] == ready["consumption"]["optimizer_updates"] == 0
    assert set(key for name, key in f.calls["array_reads"] if name != "prefix.npz") == {"ids", "domains", "soh_encoded", "z100"}
    for fold in manifest["folds"]:
        for role in ("fit", "selection", "held"):
            path = f.m.PRIVATE / "data" / fold["fold_id"] / f"{role}_inputs.npz"
            with f.real_load(path, allow_pickle=False) as pack:
                assert set(pack.files) == set(f.m.INPUT_FIELDS)
                assert pack["ids"].tolist() == fold["roles"][role]
                assert np.array_equal(pack["z100"], pack["soh_encoded"][:, 99])
                assert pack["features400"].shape == (len(fold["roles"][role]), 400)
    assert all(uid not in str(ready) for uid in f.train_ids + f.val_ids)
    done_sha = f.m.sha(f.m.PRIVATE / "DONE.json")
    with pytest.raises(FileExistsError):
        f.m.prepare(lock_sha)
    assert f.m.sha(f.m.PRIVATE / "DONE.json") == done_sha


@pytest.mark.parametrize("error_class", [ValueError, KeyboardInterrupt])
def test_failure_keeps_claim_real_decode_counts_and_never_retries(fake_source, monkeypatch, error_class):
    f = fake_source; lock_sha = publish(f)
    def broken(rows):
        raise error_class("artificial failure after prefix reads")
    monkeypatch.setattr(sys.modules["reference_context_features"], "fit_training_prefixes", broken)
    with pytest.raises(error_class):
        f.m.prepare(lock_sha)
    failure = f.m.read(f.m.PRIVATE / "FAILURE.json")
    assert failure["stage"] == "BUILD_FOLD_LOCAL_INPUTS"
    assert failure["consumption"]["RAW_arrays_decoded"] == 14
    assert failure["consumption"]["fold_statistic_fit_attempts"] == 1
    assert failure["consumption"]["fold_statistic_fits_completed"] == 0
    assert f.m.read(f.m.PRIVATE / "PREPARATION_LEDGER.json")["status"] == "FAILED"
    before = f.m.sha(f.m.PRIVATE / "FAILURE.json")
    with pytest.raises(FileExistsError):
        f.m.prepare(lock_sha)
    assert f.m.sha(f.m.PRIVATE / "FAILURE.json") == before
    assert not (f.m.PUBLIC / "INPUTS_READY.json").exists()
