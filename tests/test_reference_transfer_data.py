"""Artificial-only source roles, zeroed information slots and label barriers."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/prepare_reference_transfer.py"
spec = importlib.util.spec_from_file_location("reference_transfer_prepare_under_test", SCRIPT)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
c = p.c


@pytest.fixture
def fake(tmp_path, monkeypatch):
    if sys.platform == "win32" and not str(tmp_path).startswith("\\\\?\\"):
        tmp_path = Path("\\\\?\\" + str(tmp_path.resolve()))
    root, upstream = tmp_path / "r", tmp_path / "h"
    for name, value in (("ROOT", root), ("PRIVATE", root / "p"), ("PUBLIC", root / "u"), ("REPORT", root / "q"), ("LOCK", root / "u/EXECUTION_LOCK.json")):
        monkeypatch.setattr(c, name, value)
    for name, value in (("HCLD_ROOT", upstream), ("SOURCE_ROOT", upstream / "dataset/hcld_causal_v1"),
                        ("PRIVATE", root / "qp"), ("PUBLIC", root / "qu")):
        monkeypatch.setattr(c.qualified, name, value)
    root.mkdir(); c.REPORT.mkdir()
    code = root / "code.py"; code.write_bytes(b"artificial-transfer-code\n")
    monkeypatch.setattr(c, "source_paths", lambda: {"code.py": code})
    for name in ("PROTOCOL.md", "ENERGY_PROTOCOL_REVIEW.md", "METHOD_PROTOCOL_REVIEW.md"):
        (c.REPORT / name).write_bytes(b"artificial-only-scope\n")
    c.jwrite(c.REPORT / "ENGINEERING_ACCEPTANCE.json", {"status": "PASS", "optimizer_updates": 0,
                                                      "source_sha256": {"code.py": c.sha(code)}})
    train = [f"toy_train_{i}" for i in range(8)]
    val = [f"toy_val_{i}" for i in range(6)]
    domains = {uid: f"D{i}" for i, uid in enumerate(train)}
    domains.update({uid: f"D{i}" for i, uid in enumerate(val)})
    cells, entries = {}, []
    for i, uid in enumerate(train + val):
        directory = c.qualified.SOURCE_ROOT / "private_cells" / hashlib.sha256(uid.encode()).hexdigest()
        target = np.full(5000, np.float32(i / 100), dtype=np.float32)
        target[300] = np.nan
        mask = np.zeros(5000, dtype=bool); mask[100:200] = True
        c.old.save_npz(directory / "source_target.npz", target=target, mask=mask,
                       forbidden_future_time=np.array([object()], dtype=object))
        path = directory / "source_target.npz"
        cells[uid] = {"battery_id": uid, "domain": domains[uid], "traces": {"target": {
            "path": path.relative_to(c.qualified.SOURCE_ROOT).as_posix(), "sha256": c.sha(path)}}}
        entries.append({"battery_id": uid, "source_target_trace_path": path.relative_to(upstream).as_posix(),
                        "source_target_trace_sha256": c.sha(path),
                        "source_target_roles": [{"task": task, "role": "train" if uid in train else "val"} for task in c.TASKS]})
    provenance = c.qualified.SOURCE_ROOT / "PROVENANCE_MANIFEST.json"
    c.jwrite(provenance, {"status": "PASS", "entries": entries})
    monkeypatch.setattr(c.qualified, "upstream_paths", lambda: {"point_provenance": provenance})
    manifest = {"source_cells": cells, "source_roles": {}, "folds": []}
    artifacts = {"folds": []}
    for task in c.TASKS:
        manifest["source_roles"][task] = {role: {"ids": ids, "domains": [domains[uid] for uid in ids]}
                                          for role, ids in (("train", train), ("val", val))}
        for domain in sorted(set(domains[uid] for uid in train)):
            fold = {"fold_id": f"F{len(manifest['folds'])+1:03d}", "task": task, "held_domain": domain,
                    "roles": {"fit": [uid for uid in train if domains[uid] != domain],
                              "selection": [uid for uid in val if domains[uid] != domain],
                              "held": [uid for uid in train if domains[uid] == domain]}}
            manifest["folds"].append(fold)
            directory = c.qualified.PRIVATE / "data" / fold["fold_id"]
            keep = np.ones(400, dtype=bool); keep[[5, 150, 350]] = False
            c.old.save_npz(directory / "derived_scaler.npz", keep=keep, derived_mean=np.zeros(400), derived_std=np.ones(400))
            c.jwrite(directory / "source_scaler.json", {"artificial": True})
            hashes = {name: c.sha(directory / name) for name in ("derived_scaler.npz", "source_scaler.json")}
            for role, ids in fold["roles"].items():
                s = np.stack([(np.arange(100) / 1000 + (train + val).index(uid)).astype(np.float32) for uid in ids])
                feature = np.concatenate([s, np.full((len(ids), 300), 7, dtype=np.float32)], axis=1)
                history = np.full((len(ids), 100), .75, dtype=np.float32)
                c.old.save_npz(directory / f"{role}_inputs.npz", S=s, features400=feature, soh_encoded=history,
                               z100=history[:, -1], ids=np.asarray(ids), domains=np.asarray([domains[uid] for uid in ids]))
                hashes[f"{role}_inputs.npz"] = c.sha(directory / f"{role}_inputs.npz")
            artifacts["folds"].append({**fold, "artifacts_sha256": hashes})
    c.jwrite(c.qualified.PRIVATE / "READ_MANIFEST.json", manifest)
    c.jwrite(c.qualified.PRIVATE / "ARTIFACT_MANIFEST.json", artifacts)
    for key, path in c.input_paths().items():
        if not path.exists():
            c.jwrite(path, {"artificial_metadata": key})
    binding = {key: c.sha(path) for key, path in c.input_paths().items()}
    monkeypatch.setattr(c, "verified_inputs", lambda check_artifacts=False: (manifest, artifacts, binding))
    monkeypatch.setattr(c, "initial_identity", lambda group, seed: {"input_dim": 100 if group == "H_STRONG" else 400,
                        "state_sha256": f"toy-{100 if group == 'H_STRONG' else 400}-{seed}", "head_sha256": f"toy-head-{seed}"})
    real_load = np.load
    reads = []
    class AllowedPack:
        def __init__(self, path, *args, **kwargs):
            self.path = Path(path); self.pack = real_load(path, *args, **kwargs)
        @property
        def files(self):
            return self.pack.files
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.pack.close()
        def __getitem__(self, key):
            if self.path.name == "source_target.npz":
                assert key in ("target", "mask"), "EXTRA_FUTURE_SOURCE_FIELD_DECODED"
            reads.append((self.path.name, key))
            return self.pack[key]
    monkeypatch.setattr(c.np, "load", AllowedPack)
    return {"manifest": manifest, "artifacts": artifacts, "binding": binding, "reads": reads,
            "entries": entries, "train": train, "val": val, "real_load": real_load, "provenance": provenance}


def plan_and_publish(fake):
    lock = p.plan(); digest = c.sha(c.LOCK)
    c.jwrite(c.PRIVATE / "EXECUTION_LOCK_PUBLICATION.json", {"sha256": digest})
    return lock, digest


def ready_and_publish(fake):
    lock, digest = plan_and_publish(fake)
    ready = p.prepare(digest)
    c.jwrite(c.PRIVATE / "DATA_READY_PUBLICATION.json", {"sha256": c.sha(c.PUBLIC / "DATA_READY.json")})
    return lock, digest, ready


def test_plan_exact_budget_and_no_numeric_label_reads(fake):
    lock = p.plan()
    assert len(lock["units"]) == 288 and lock["formal_model_fits"] == 416
    assert sum(u["kind"] == "MLP" for u in lock["units"]) == 256
    assert sum(u["kind"] == "RIDGE_GRID" for u in lock["units"]) == 32
    assert lock["ridge_alphas"] == [1e-4, 1e-2, 1., 100., 1e4]
    assert fake["reads"] == []
    assert all(uid not in str(lock) for uid in fake["train"] + fake["val"])
    with pytest.raises(RuntimeError, match="DO_NOT_OVERWRITE"):
        p.plan()


def test_original_source_role_and_target_path_fail_closed(fake):
    data = c.read(fake["provenance"])
    data["entries"][0]["source_target_roles"].append({"task": c.TASKS[0], "role": "val"})
    c.jwrite(fake["provenance"], data)
    with pytest.raises(RuntimeError, match="ROLE_CONFLICT"):
        p.plan()
    assert fake["reads"] == []


def test_source_target_wrong_hash_directory_or_content_stops_before_decode(fake):
    data = c.read(fake["provenance"])
    data["entries"][0]["source_target_trace_path"] = data["entries"][1]["source_target_trace_path"]
    c.jwrite(fake["provenance"], data)
    with pytest.raises(RuntimeError, match="WRONG_ID_DIRECTORY"):
        p.plan()
    assert fake["reads"] == []


def test_both_publication_gates_are_required(fake):
    p.plan(); digest = c.sha(c.LOCK)
    with pytest.raises(FileNotFoundError):
        p.prepare(digest)
    assert fake["reads"] == [] and not (c.PRIVATE / "PREPARATION_CLAIM.json").exists()
    c.jwrite(c.PRIVATE / "EXECUTION_LOCK_PUBLICATION.json", {"sha256": digest})
    p.prepare(digest)
    with pytest.raises(FileNotFoundError):
        c.verify_lock()
    assert len(fake["reads"]) == 28


def test_prepare_whitelists_each_source_once_and_no_held_products(fake):
    lock, digest, ready = ready_and_publish(fake)
    original = [read for read in fake["reads"] if read[0] == "source_target.npz"]
    assert len(original) == 28 and set(original) == {("source_target.npz", "target"), ("source_target.npz", "mask")}
    assert ready["consumption"]["source_target_files_completed"] == 14
    assert ready["consumption"]["label_products_written"] == 64
    assert ready["consumption"]["held_label_products_written"] == 0
    assert ready["consumption"]["model_fits"] == ready["consumption"]["optimizer_updates"] == 0
    assert not list((c.PRIVATE / "labels").glob("*/held_labels.npz"))
    assert all(uid not in str(ready) for uid in fake["train"] + fake["val"])
    assert c.verify_lock()[1] == digest
    before = c.sha(c.PRIVATE / "PREPARATION_DONE.json")
    with pytest.raises(FileExistsError):
        p.prepare(digest)
    assert c.sha(c.PRIVATE / "PREPARATION_DONE.json") == before


def test_all_information_arms_share_keep_and_expected_widths(fake):
    lock, _, _ = ready_and_publish(fake)
    units = [u for u in lock["units"] if u["fold_id"] == "F001"]
    by_group = {u["group"]: u for u in units if u["kind"] == "MLP" and u["seed"] == 42}
    for group, unit in by_group.items():
        fit, selection = c.load_unit_data(lock, unit)
        assert fit["role"] == "source-train" and selection["role"] == "source-val"
        assert fit["S"].shape[1] == (100 if group == "H_STRONG" else 400)
        assert (fit["S"][:, 5] == 0).all()
        if group != "H_STRONG":
            assert (fit["S"][:, [150, 350]] == 0).all()
            assert (fit["S"][:, {"H": 100, "HM": 310, "HMR": 400}[group]:] == 0).all()
        # Historical encoded target values need not be bitwise prefix values.
        assert not np.array_equal(fit["target"][:, :100], fit["soh_encoded"])
        assert np.array_equal(fit["z100"], fit["soh_encoded"][:, 99])
        held = c.load_held_inputs(lock, unit)
        assert "target" not in held and "mask" not in held and held["role"] == "source-held-inputs"
    ridge = next(u for u in units if u["kind"] == "RIDGE_GRID")
    assert c.load_unit_data(lock, ridge)[0]["S"].shape[1] == 100
    assert c.load_held_inputs(lock, ridge)["S"].shape[1] == 100


def test_training_api_cannot_request_held_labels(fake):
    lock, _, _ = ready_and_publish(fake)
    before = list(fake["reads"])
    with pytest.raises(RuntimeError, match="HELD_LABELS_FORBIDDEN"):
        c.read_label_packs(lock, lock["units"][0], "held")
    assert fake["reads"] == before


def test_held_labels_only_after_bound_all_unit_barrier(fake):
    lock, digest, _ = ready_and_publish(fake)
    with pytest.raises(FileNotFoundError):
        c.load_held_labels_after_barrier(lock, "F001")
    c.jwrite(c.PUBLIC / "SOURCE_COMPLETION.json", {"status": "PARTIAL", "lock_sha256": digest})
    c.jwrite(c.PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json", {"sha256": c.sha(c.PUBLIC / "SOURCE_COMPLETION.json")})
    with pytest.raises(RuntimeError, match="BARRIER_REQUIRED"):
        c.load_held_labels_after_barrier(lock, "F001")
    c.jwrite(c.PUBLIC / "SOURCE_COMPLETION.json", {"status": "COMPLETE_288_UNITS_416_FITS_UNSCORED", "lock_sha256": digest})
    with pytest.raises(RuntimeError, match="BARRIER_REQUIRED"):
        c.load_held_labels_after_barrier(lock, "F001")
    c.jwrite(c.PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json", {"sha256": c.sha(c.PUBLIC / "SOURCE_COMPLETION.json")})
    counts = {"target_file_open_attempts": 0, "source_target_arrays_decoded": {"target": 0, "mask": 0}}
    values = c.load_held_labels_after_barrier(lock, "F001", counts)
    assert set(values) == {"target", "mask", "ids", "domains"}
    assert values["ids"].tolist() == fake["manifest"]["folds"][0]["roles"]["held"]
    assert counts == {"target_file_open_attempts": 1, "source_target_arrays_decoded": {"target": 1, "mask": 1}}


def test_saved_input_or_label_hash_change_is_rejected(fake):
    lock, _, _ = ready_and_publish(fake); unit = lock["units"][0]
    path = c.PRIVATE / "labels/F001/fit_labels.npz"
    original = path.read_bytes(); path.write_bytes(original + b"drift")
    with pytest.raises(RuntimeError, match="LABEL_ARTIFACT_CHANGED"):
        c.read_label_packs(lock, unit, "fit")
    path.write_bytes(original)
    path = c.qualified.PRIVATE / "data/F001/held_inputs.npz"
    path.write_bytes(path.read_bytes() + b"drift")
    with pytest.raises(RuntimeError, match="INPUT_OR_SCALER_CHANGED"):
        c.load_held_inputs(lock, unit)


@pytest.mark.parametrize("error_class", [ValueError, KeyboardInterrupt])
def test_interrupted_label_preparation_retains_actual_ledger_no_retry(fake, monkeypatch, error_class):
    lock, digest = plan_and_publish(fake)
    original = p.load_original_label
    calls = []
    def interrupt(cell, counts):
        calls.append(cell["battery_id"])
        if len(calls) == 2:
            raise error_class("artificial interrupted original-label access")
        return original(cell, counts)
    monkeypatch.setattr(p, "load_original_label", interrupt)
    with pytest.raises(error_class):
        p.prepare(digest)
    failure = c.read(c.PRIVATE / "PREPARATION_FAILURE.json")
    assert failure["consumption"]["source_target_files_completed"] == 1
    assert failure["consumption"]["target_arrays_decoded"] == failure["consumption"]["mask_arrays_decoded"] == 1
    before = c.sha(c.PRIVATE / "PREPARATION_FAILURE.json")
    with pytest.raises(FileExistsError):
        p.prepare(digest)
    assert c.sha(c.PRIVATE / "PREPARATION_FAILURE.json") == before


def test_unregistered_unit_and_code_drift_rejected(fake):
    lock, _, _ = ready_and_publish(fake)
    wrong = copy.deepcopy(lock["units"][0]); wrong["held_domain"] = "other"
    with pytest.raises(RuntimeError, match="UNREGISTERED"):
        c.load_held_inputs(lock, wrong)
    (c.ROOT / "code.py").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="SOURCE_CHANGED"):
        c.verify_lock()


def test_changed_runtime_environment_rejected_before_loading_labels(fake, monkeypatch):
    lock, _, _ = ready_and_publish(fake)
    before = list(fake["reads"])
    monkeypatch.setattr(c, "runtime_environment", lambda: {"not": "the locked runtime"})
    with pytest.raises(RuntimeError, match="RUNTIME_ENVIRONMENT_CHANGED"):
        c.verify_lock()
    assert fake["reads"] == before
