"""Synthetic/fake-reader guards only; never execute plan or qualify.

No actual dataset, checkpoint, optimizer, temporary disk state or Git operation
is used. Fake NPZ archives expose historical fields but fail on extra decodes.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import io

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import native_curve_probe_inputs as c


H = "a1" * 32


class FakeNPZ:
    def __init__(self, allowed, extras=()):
        self.arrays = allowed
        self.files = list(allowed) + list(extras)
        self.decoded = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __getitem__(self, name):
        if name not in self.arrays:
            raise AssertionError("An unregistered numerical field was decoded")
        self.decoded.append(name)
        return self.arrays[name]


@contextmanager
def fake_stream(path):
    yield io.BytesIO(b"synthetic-only")


def artifact(path, sha=H):
    return {"root": "WORKTREE", "path": path.relative_to(c.ROOT).as_posix(), "sha256": sha}


@pytest.mark.parametrize("kind,name", [("prefix", "prefix.npz"), ("receipt", "receipt.json")])
def test_trace_path_is_exact_id_hash_location(kind, name):
    uid = "synthetic-cell"
    location = "private_cells/" + hashlib.sha256(uid.encode()).hexdigest() + "/" + name
    got = c._trace_path(uid, {"path": location, "sha256": H}, kind)
    assert got == (c.SOURCE_ROOT / location).resolve()
    with pytest.raises(RuntimeError, match="WRONG_NATIVE_TRACE_PATH"):
        c._trace_path("another-synthetic-cell", {"path": location, "sha256": H}, kind)


@pytest.mark.parametrize("path", ["../prefix.npz", "D:/private/prefix.npz", "/private/prefix.npz",
                                  "private_cells\\a\\prefix.npz", "private_cells/./a/prefix.npz"])
def test_noncanonical_paths_are_rejected_without_open(path):
    with pytest.raises(RuntimeError):
        c._trace_path("synthetic", {"path": path, "sha256": H}, "prefix")


def test_target_trace_extra_entry_and_wrong_alias_are_rejected():
    with pytest.raises(RuntimeError, match="ONLY_PREFIX_AND_RECEIPT"):
        c._trace_path("synthetic", {"path": "source_target.npz", "sha256": H}, "target")
    with pytest.raises(RuntimeError, match="ENTRY_SCHEMA"):
        c._resolve({"root": "WORKTREE", "path": "safe.json", "sha256": H, "target": "forbidden"})
    with pytest.raises(RuntimeError, match="UNKNOWN_ARTIFACT_ROOT"):
        c._resolve({"root": "ARBITRARY_ROOT", "path": "safe.json", "sha256": H})
    with pytest.raises(RuntimeError, match="NOT_EXACT_REGISTERED"):
        c._exact(artifact(c.ROOT / "safe.json"), c.ROOT / "other.json")


def test_redirected_inner_native_path_is_rejected_without_open(monkeypatch):
    uid = "synthetic-a"
    relative = "private_cells/" + hashlib.sha256(uid.encode()).hexdigest() + "/prefix.npz"
    expected = c.SOURCE_ROOT / relative
    original = c.Path.resolve
    def redirected(path, *args, **kwargs):
        if path == expected:
            return original(c.SOURCE_ROOT / "private_cells/another-id/prefix.npz")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(c.Path, "resolve", redirected)
    with pytest.raises(RuntimeError, match="WRONG_NATIVE_TRACE_PATH"):
        c._trace_path(uid, {"path": relative, "sha256": H}, "prefix")


@pytest.mark.parametrize("fields,open_key,decode_key", [
    (c.PREFIX_FIELDS, "native_prefix_open_attempts", "native_field_decodes"),
    (("keep",), "derived_keep_open_attempts", "derived_keep_decodes"),
    (c.OLD_INPUT_FIELDS, "old_role_pack_open_attempts", "old_role_field_decodes"),
    (("queries",), "old_selection_pack_open_attempts", "old_selection_queries_decoded"),
])
def test_only_registered_npz_members_are_semantically_decoded(monkeypatch, fields, open_key, decode_key):
    arrays = {name: np.arange(2, dtype=np.float32) for name in fields}
    pack = FakeNPZ(arrays, extras=("target", "mask", "prediction", "features400"))
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "open_shared_read", fake_stream)
    monkeypatch.setattr(c.np, "load", lambda stream, **kwargs: pack)
    count = c.counters()
    got = c._decode_fields(c.ROOT / "synthetic.npz", H, fields, counter=count,
                           open_key=open_key, decode_key=decode_key)
    assert set(got) == set(fields) and pack.decoded == list(fields)
    assert count[open_key] == 1
    assert count["label_array_decodes"] == count["optimizer_steps"] == 0


def test_changed_byte_hash_stops_before_npz_open(monkeypatch):
    monkeypatch.setattr(c, "sha", lambda path: "b2" * 32)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pytest.fail("np.load was reached"))
    count = c.counters()
    with pytest.raises(RuntimeError, match="HASH_CHANGED_BEFORE_DECODE"):
        c._decode_fields(c.ROOT / "synthetic.npz", H, ("queries",), counter=count,
                         open_key="old_selection_pack_open_attempts", decode_key="old_selection_queries_decoded")
    assert count["old_selection_pack_open_attempts"] == 0


def test_partial_field_failure_preserves_actual_consumption(monkeypatch):
    class BrokenPack(FakeNPZ):
        def __getitem__(self, key):
            if key == "point_valid":
                raise ValueError("synthetic decode failure")
            return super().__getitem__(key)
    pack = BrokenPack({name: np.zeros(1) for name in c.PREFIX_FIELDS})
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "open_shared_read", fake_stream)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pack)
    count = c.counters()
    with pytest.raises(ValueError, match="synthetic decode failure"):
        c._decode_fields(c.ROOT / "synthetic.npz", H, c.PREFIX_FIELDS, counter=count,
                         open_key="native_prefix_open_attempts", decode_key="native_field_decodes")
    assert count["native_prefix_open_attempts"] == 1
    assert count["native_field_decodes"]["RAW"] == 1
    assert sum(count["native_field_decodes"].values()) == 1
    assert count["unique_native_prefixes_decoded"] == 0


def test_global_pack_rejects_extra_members_before_any_decode(monkeypatch):
    pack = FakeNPZ({name: np.zeros(1) for name in c.GLOBAL_FIELDS}, extras=("target",))
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "open_shared_read", fake_stream)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pack)
    count = c.counters()
    with pytest.raises(RuntimeError, match="MEMBER_SCHEMA"):
        c._decode_fields(c.ROOT / "synthetic.npz", H, c.GLOBAL_FIELDS, counter=count,
                         open_key="global_pack_open_attempts", decode_key="global_pack_field_decodes", exact_members=True)
    assert not pack.decoded


def test_duplicate_npz_members_are_rejected_before_any_decode(monkeypatch):
    pack = FakeNPZ({"queries": np.zeros(1)}, extras=("queries",))
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "open_shared_read", fake_stream)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pack)
    with pytest.raises(RuntimeError, match="MEMBER_SCHEMA"):
        c._decode_fields(c.ROOT / "synthetic.npz", H, ("queries",), counter=c.counters(),
                         open_key="old_selection_pack_open_attempts", decode_key="old_selection_queries_decoded")
    assert not pack.decoded


def synthetic_manifest():
    ids = [f"synthetic-{i:03d}" for i in range(576)]
    cells = {uid: {"domain": "held" if i == 3 else "train"} for i, uid in enumerate(ids)}
    folds = [{"fold_id": f"F{i:03d}", "task": c.old.TASKS[(i - 1) // 8], "held_domain": "held",
              "roles": {"fit": ids[:2], "selection": ids[2:3], "held": ids[3:4]},
              "membership_sha256": H} for i in range(1, 33)]
    units = [{"unit": c._old_unit(fold, seed), "initial_state_sha256": H, "selected_state_sha256": H}
             for fold in folds for seed in c.SEEDS]
    return {"schema": "NATIVE_CURVE_READ_MANIFEST_V1", "source_cells": cells, "native_ids": sorted(ids),
            "folds": folds, "selected_H": units,
            "metadata_bindings": {name: artifact(path) for name, path in c._metadata_paths().items()}}


def fake_authorization(monkeypatch):
    manifest = synthetic_manifest()
    lock = {"schema": "NATIVE_CURVE_READ_LOCK_V1", "status": c.READ_STATUS, "contract": c.CONTRACT,
            "identity": {"synthetic": True}, "private_read_manifest_sha256": H,
            "metadata_binding_sha256": {name: H for name in c._metadata_paths()},
            "folds": [c._fold_public(fold) for fold in manifest["folds"]], "unique_native_prefixes": 576,
            "selected_H_units": [row["unit"]["unit_id"] for row in manifest["selected_H"]]}
    publication = {"sha256": H, "remote_head": "12" * 20}
    def fake_read(path):
        if path == c.LOCK:
            return lock
        if path == c.PRIVATE / "READ_MANIFEST.json":
            return manifest
        if path == c.PRIVATE / "READ_LOCK_PUBLICATION.json":
            return publication
        raise AssertionError("Unexpected metadata read in synthetic authorization")
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "read", fake_read)
    monkeypatch.setattr(c, "identity", lambda: {"synthetic": True})
    monkeypatch.setattr(c, "check_acceptance", lambda: None)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pytest.fail("Authorization decoded an array"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Authorization loaded a checkpoint"))
    return lock, manifest, publication


def test_read_authorization_is_metadata_only_and_new_lock_required(monkeypatch):
    lock, manifest, publication = fake_authorization(monkeypatch)
    assert c.verify_read_lock(H) == (lock, manifest)
    publication["sha256"] = "ff" * 32
    with pytest.raises(RuntimeError, match="PUBLICATION_REQUIRED"):
        c.verify_read_lock(H)


@pytest.mark.parametrize("fault", ["expected_sha", "code", "metadata", "duplicate_fold", "duplicate_unit", "extra_role"])
def test_read_authorization_rejects_changed_identity_before_decodes(monkeypatch, fault):
    lock, manifest, publication = fake_authorization(monkeypatch)
    expected = H
    if fault == "expected_sha":
        expected = "b2" * 32
    elif fault == "code":
        monkeypatch.setattr(c, "identity", lambda: {"changed": True})
    elif fault == "metadata":
        manifest["metadata_bindings"]["route_lock"]["sha256"] = "b2" * 32
    elif fault == "duplicate_fold":
        manifest["folds"][1]["fold_id"] = "F001"
    elif fault == "duplicate_unit":
        manifest["selected_H"][1] = copy.deepcopy(manifest["selected_H"][0])
    else:
        manifest["folds"][0]["roles"]["target"] = ["synthetic-000"]
        lock["folds"] = [c._fold_public(fold) for fold in manifest["folds"]]
    with pytest.raises(RuntimeError):
        c.verify_read_lock(expected)


def test_new_ready_missing_stops_future_loader_before_array_read(monkeypatch):
    fake_authorization(monkeypatch)
    # fake_read refuses any unregistered metadata path, including absent READY.
    with pytest.raises(AssertionError, match="Unexpected metadata"):
        c.load_fold_prefixes(H, "F001", "fit")
    with pytest.raises(RuntimeError, match="REGISTERED_PREFIX_ROLE"):
        c.load_fold_prefixes(H, "F001", "target")


def fake_ready(monkeypatch):
    lock, manifest, publication = fake_authorization(monkeypatch)
    previous_read = c.read
    count = complete_counters()
    checks = [{"unit_id": row["unit"]["unit_id"], "fold_id": row["unit"]["fold_id"],
               "seed": row["unit"]["seed"], "base_initial_state_sha256": H,
               "base_selected_state_sha256": H, "auxiliary_initial_state_sha256": H,
               "source_selection_replay_exact": True, "initial_ZCF_equals_H": True}
              for row in manifest["selected_H"]]
    ready = {"status": c.READY_STATUS, "read_lock_sha256": H, "read_manifest_sha256": H,
             "private_artifact_manifest_sha256": H, "private_ledger_sha256": H,
             "native_pack_sha256": H, "untrained_state_sha256": H,
             "folds": lock["folds"], "unit_checks": checks, "consumption": count}
    artifacts = {"read_lock_sha256": H, "read_manifest_sha256": H, "consumption": count,
                 "auxiliary_initialization_sha256": {str(seed): H for seed in c.SEEDS},
                 "unit_checks": checks, "native_pack": artifact(c.PRIVATE / "native_prefixes.npz"),
                 "untrained_state": artifact(c.PRIVATE / "qualification_untrained_state.pt")}
    done = {"status": "COMPLETE", "read_lock_sha256": H, "inputs_ready_sha256": H,
            "artifact_manifest_sha256": H, "consumption": count}
    ledger = {"status": "COMPLETE", "read_lock_sha256": H, "consumption": count,
              "completed_folds": [f["fold_id"] for f in manifest["folds"]], "verified_selected_H_units": 64}
    ready_publication = {"sha256": H, "remote_head": "12" * 20}
    extra = {c.PUBLIC / "INPUTS_READY.json": ready, c.PRIVATE / "ARTIFACT_MANIFEST.json": artifacts,
             c.PRIVATE / "DONE.json": done, c.PRIVATE / "QUALIFICATION_LEDGER.json": ledger,
             c.PRIVATE / "INPUTS_READY_PUBLICATION.json": ready_publication}
    monkeypatch.setattr(c, "read", lambda path: extra[path] if path in extra else previous_read(path))
    monkeypatch.setattr(c, "_qualification_failed", lambda: False)
    return lock, manifest, ready, artifacts, done, ledger, ready_publication


def test_new_published_ready_chain_can_be_verified_without_arrays(monkeypatch):
    lock, manifest, ready, artifacts, done, ledger, publication = fake_ready(monkeypatch)
    assert c.verify_ready(H) == (manifest, artifacts)


@pytest.mark.parametrize("fault", ["old_ready", "wrong_lock", "wrong_artifact", "ledger_failed", "incomplete_counts",
                                  "missing_replay", "duplicate_units", "unpublished", "failed_stage", "state_mismatch"])
def test_ready_rejects_partial_old_or_failed_evidence_before_array_decode(monkeypatch, fault):
    lock, manifest, ready, artifacts, done, ledger, publication = fake_ready(monkeypatch)
    if fault == "old_ready":
        ready["status"] = "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION"
    elif fault == "wrong_lock":
        ready["read_lock_sha256"] = "b2" * 32
    elif fault == "wrong_artifact":
        ready["private_artifact_manifest_sha256"] = "b2" * 32
    elif fault == "ledger_failed":
        ledger["status"] = "FAILED"
    elif fault == "incomplete_counts":
        ready["consumption"]["checkpoint_deserializations"] -= 1
    elif fault == "missing_replay":
        ready["unit_checks"][0]["source_selection_replay_exact"] = False
    elif fault == "duplicate_units":
        ready["unit_checks"][1] = copy.deepcopy(ready["unit_checks"][0])
    elif fault == "unpublished":
        publication["sha256"] = "b2" * 32
    elif fault == "failed_stage":
        monkeypatch.setattr(c, "_qualification_failed", lambda: True)
    else:
        ready["unit_checks"][0]["base_selected_state_sha256"] = "b2" * 32
    with pytest.raises(RuntimeError):
        c.load_fold_prefixes(H, "F001", "fit")


def test_valid_future_loader_only_reads_pack_scaler_and_keep(monkeypatch):
    lock, manifest, ready, artifacts, done, ledger, publication = fake_ready(monkeypatch)
    seen = []
    def fake_decode(path, expected_sha, names, **kwargs):
        seen.append(tuple(names))
        assert tuple(names) == c.GLOBAL_FIELDS
        return {"synthetic": True}
    monkeypatch.setattr(c, "_decode_fields", fake_decode)
    monkeypatch.setattr(c, "_load_scaler", lambda fold, count: ({"synthetic": True}, np.ones(400, bool)))
    monkeypatch.setattr(c, "_transform_role", lambda pack, m, fold, role, scaler, keep:
                        {"synthetic": True, "role": role, "fold_id": fold["fold_id"]})
    assert c.load_fold_prefixes(H, "F001", "fit") == {"synthetic": True, "role": "fit", "fold_id": "F001"}
    assert seen == [c.GLOBAL_FIELDS]


def test_row_mapping_and_keep_mask_do_not_touch_anchor(monkeypatch):
    ids = ["synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d"]
    cells = {uid: {"domain": "held" if i == 3 else "train"} for i, uid in enumerate(ids)}
    fold = {"fold_id": "F001", "roles": {"fit": ids[:2], "selection": ids[2:3], "held": ids[3:4]}, "held_domain": "held"}
    manifest = {"source_cells": cells, "native_ids": ids, "folds": [fold]}
    pack = {name: np.zeros((4, 1), np.float32) for name in c.PREFIX_FIELDS}
    pack.update(ids=np.asarray(ids), domains=np.asarray([cells[uid]["domain"] for uid in ids]))
    def fake_transform(rows, supplied):
        assert [row["battery_id"] for row in rows] == ids[:2]
        assert all(row["fold_role"] == "fit" for row in rows)
        return {"RAW": np.ones((2, 1), np.float32), "point_valid": np.ones((2, 1), bool),
                "coverage": np.ones((2, 1), np.float32), "S": np.ones((2, 100), np.float32),
                "soh_encoded": np.full((2, 100), .6, np.float32), "z100": np.full(2, .6, np.float32)}
    monkeypatch.setattr(c.features, "transform_native_prefixes", fake_transform)
    keep = np.ones(400, bool)
    keep[99] = False
    got = c._transform_role(pack, manifest, fold, "fit", {}, keep)
    assert np.array_equal(got["S"][:, 99], np.zeros(2))
    assert np.array_equal(got["z100"], got["soh_encoded"][:, 99])
    assert np.all(got["z100"] == np.float32(.6)) and np.all(got["RAW"] == 1)
    assert set(got) == {"RAW", "point_valid", "coverage", "S", "soh_encoded", "z100", "ids", "domains", "role"}
    with pytest.raises(RuntimeError, match="REGISTERED_FOLD_AND_ROLE"):
        c._rows_from_pack(pack, manifest, fold, "target")
    pack["ids"] = pack["ids"][::-1]
    with pytest.raises(RuntimeError, match="GLOBAL_PACK_IDENTITY"):
        c._rows_from_pack(pack, manifest, fold, "fit")


def test_scaler_fit_members_and_only_keep_are_read(monkeypatch):
    fit = ["synthetic-b", "synthetic-a"]
    fit_sha = hashlib.sha256("\n".join(sorted(fit)).encode()).hexdigest()
    keep = np.ones(400, bool)
    directory = c.QUAL_PRIVATE / "data/F001"
    fold = {"fold_id": "F001", "roles": {"fit": fit}, "fit_ids_sha256": fit_sha,
            "keep_sha256": hashlib.sha256(keep.tobytes()).hexdigest(),
            "source_scaler": artifact(directory / "source_scaler.json"),
            "derived_keep": artifact(directory / "derived_scaler.npz")}
    scaler = {"train_ids_sha256": fit_sha}
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "read", lambda path: scaler)
    seen = []
    def fake_decode(path, expected_sha, names, **kwargs):
        seen.append(names)
        return {"keep": keep}
    monkeypatch.setattr(c, "_decode_fields", fake_decode)
    assert c._load_scaler(fold, c.counters())[0] == scaler
    assert seen == [("keep",)]
    scaler["train_ids_sha256"] = H
    with pytest.raises(RuntimeError, match="WRONG_FIT_MEMBERS"):
        c._load_scaler(fold, c.counters())


def complete_counters():
    count = c.counters()
    count.update(native_prefix_open_attempts=576, unique_native_prefixes_decoded=576,
                 global_pack_open_attempts=1, source_scaler_json_reads=32, derived_keep_open_attempts=32,
                 derived_keep_decodes=32, old_role_pack_open_attempts=96, old_selection_pack_open_attempts=64,
                 old_selection_queries_decoded=64, checkpoint_load_attempts=65, checkpoint_deserializations=65,
                 old_complete_checkpoint_deserializations=64, untrained_state_deserializations=1,
                 old_embedded_optimizer_states_deserialized=64, old_embedded_rng_states_deserialized=64,
                 source_selection_base_forward_calls=64, initial_reference_base_forward_calls=64,
                 initial_ZCF_forward_calls=192, untrained_roundtrip_forward_calls=1,
                 source_selection_units_verified=64, folds_verified=32)
    for name, number in (("native_field_decodes", 576), ("global_pack_field_decodes", 1), ("old_role_field_decodes", 96)):
        count[name] = {key: number for key in count[name]}
    return count


def test_counter_schema_separates_embedded_optimizer_deserialization_from_use():
    count = complete_counters()
    c._expected_consumption(count, expected_selection_calls=64)
    assert count["old_embedded_optimizer_states_deserialized"] == 64 and count["optimizer_restores"] == 0
    count["optimizer_restores"] = 1
    with pytest.raises(RuntimeError, match="FORBIDDEN_QUALIFICATION_CONSUMPTION"):
        c._expected_consumption(count)


def test_extra_counter_or_hidden_decoded_field_prevents_ready():
    count = complete_counters()
    count["native_field_decodes"]["target"] = 576
    with pytest.raises(RuntimeError, match="COUNTER_SCHEMA"):
        c._expected_consumption(count)


@pytest.mark.parametrize("fault", ["checkpoint_deserializations", "initial_ZCF_forward_calls", "source_selection_base_forward_calls"])
def test_incomplete_consumption_cannot_be_ready(fault):
    count = complete_counters()
    count[fault] -= 1
    with pytest.raises(RuntimeError):
        c._expected_consumption(count, expected_selection_calls=64)


def test_state_requires_six_parameters_and_exact_query_buffer():
    from src.models.c_raw_information_baselines.model import build_model
    state = build_model(100, 42).state_dict()
    c._validate_state(state)
    broken = dict(state)
    broken["query_positions"] = broken["query_positions"].clone()
    broken["query_positions"][0] += 1
    with pytest.raises(RuntimeError, match="QUERY_GRID_CHANGED"):
        c._validate_state(broken)
    broken = dict(state)
    broken["invented.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="EXACT_STATE_KEYS"):
        c._validate_state(broken)


def test_checkpoint_metadata_cannot_substitute_other_fold_or_seed():
    from src.models.c_raw_information_baselines.model import build_model
    state = build_model(100, 42).state_dict()
    unit = {"unit_id": "F001__H_STRONG__seed42", "fold_id": "F001", "seed": 42}
    item = {"unit": unit, "tH": 7, "initial_state_sha256": H,
            "common_head_initial_sha256": H, "selected_state_sha256": c.old.state_sha(state)}
    cp = {"model_state": state, "model_state_sha256": item["selected_state_sha256"],
          "unit": unit, "epoch": 7, "lock_sha256": c.OLD_LOCK_SHA256,
          "initial_state_sha256": H, "common_head_initial_sha256": H, "optimizer_state": {}, "rng": {}}
    c._validate_checkpoint(cp, item)
    cp["unit"] = {**unit, "seed": 3407}
    with pytest.raises(RuntimeError, match="CHECKPOINT_IDENTITY_CHANGED"):
        c._validate_checkpoint(cp, item)


def test_changed_selected_hash_stops_before_checkpoint_deserialization(monkeypatch):
    from src.models.native_curve_information_probe import NativeCurveInformationProbe
    probe = NativeCurveInformationProbe(42)
    fold = {"fold_id": "F001", "task": c.old.TASKS[0], "held_domain": "synthetic-held"}
    unit = c._old_unit(fold, 42)
    item = {"unit": unit, "selected": artifact(c.OLD_PRIVATE / "runs" / unit["unit_id"] / "selected.pt"),
            "source_receipt": artifact(c.OLD_PUBLIC / unit["unit_id"] / "source_receipt.json"),
            "execution_receipt": artifact(c.OLD_PUBLIC / unit["unit_id"] / "execution_receipt.json"),
            "initial_state_sha256": c.old.state_sha(probe.base),
            "common_head_initial_sha256": c.old.state_sha(probe.base.common_head.state_dict())}
    monkeypatch.setattr(c, "sha", lambda path: "b2" * 32 if path.name == "selected.pt" else H)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("torch.load was reached"))
    count = c.counters()
    with pytest.raises(RuntimeError, match="HASH_CHANGED_BEFORE_LOAD"):
        c._qualify_models(fold, [item], {}, {}, count, {}, [])
    assert count["checkpoint_load_attempts"] == count["checkpoint_deserializations"] == 0


def test_entire_plan_collection_uses_only_specific_fake_metadata_and_byte_hashes(monkeypatch):
    """Run the collector against fabricated JSON/hash services, never real plan."""
    monkeypatch.setattr(c, "OLD_LOCK_SHA256", H)
    monkeypatch.setattr(c, "ROUTE_LOCK_SHA256", H)
    monkeypatch.setattr(c, "ROUTE_BARRIER_SHA256", H)
    monkeypatch.setattr(c, "runtime_environment", lambda: {"synthetic": True})
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pytest.fail("Collector decoded an array"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Collector loaded a checkpoint"))
    monkeypatch.setattr(c.old, "verify_lock", lambda *args, **kwargs: pytest.fail("Broad old verifier was called"))
    monkeypatch.setattr(c.features.reference, "fit_training_prefixes",
                        lambda *args, **kwargs: pytest.fail("A statistic fit was called"))
    supplied = synthetic_manifest()
    folds, ids = supplied["folds"], supplied["native_ids"]
    cells = {}
    for uid in ids:
        base = "private_cells/" + hashlib.sha256(uid.encode()).hexdigest() + "/"
        cells[uid] = {"battery_id": uid, "domain": supplied["source_cells"][uid]["domain"],
                      "traces": {"prefix": {"path": base + "prefix.npz", "sha256": H},
                                 "receipt": {"path": base + "receipt.json", "sha256": H},
                                 # Old metadata legitimately contains this pointer;
                                 # it must not be copied, opened or even byte-hashed.
                                 "target": {"path": base + "source_target.npz", "sha256": H}}}
    old_manifest = {"folds": folds, "source_cells": cells, "source_root_alias": "HCLD_C_V1", "parent_lock_sha256": H}
    old_folds = []
    for fold in folds:
        names = ("source_scaler.json", "derived_scaler.npz", *(f"{role}_inputs.npz" for role in c.ROLES))
        old_folds.append({**fold, "membership_sha256": c.digest(fold["roles"]),
            "statistic_fit_membership_sha256": c.digest(fold["roles"]["fit"]),
            "source_scaler_fit_ids_sha256": hashlib.sha256("\n".join(sorted(fold["roles"]["fit"])).encode()).hexdigest(),
            "keep_sha256": H, "artifacts_sha256": {name: H for name in names}})
    input_binding = {name: H for name in ("read_lock", "inputs_ready", "verification", "read_manifest", "artifact_manifest", "done")}
    reuse, receipt_docs, barrier_rows = {}, {}, []
    old_artifact_names = ("selected.pt", "validation_predictions_labels_masks.npz", "last.pt", "held_predictions.npz")
    for fold in folds:
        for seed in c.SEEDS:
            unit = c._old_unit(fold, seed)
            name = unit["unit_id"]
            bound = {"T": 40, "tH": 7, "source_receipt_sha256": H, "execution_receipt_sha256": H,
                     "initial_state_sha256": H, "common_head_initial_sha256": H,
                     "selected_state_sha256": H, "artifacts_sha256": {n: H for n in old_artifact_names}}
            reuse[name] = bound
            receipt_docs[c.OLD_PUBLIC / name / "source_receipt.json"] = {
                "status": "COMPLETE", "unit": unit, "lock_sha256": H, "input_dim": 100,
                "trainable_parameters": 93355, "completed_epochs": 40, "selected_epoch": 7,
                "attempt": {"formal_fit_attempts": 1, "completed_formal_fits": 1},
                "private_artifact_sha256": bound["artifacts_sha256"], "selected_state_sha256": H,
                "initial_state_sha256": H, "common_head_initial_sha256": H, "execution_receipt_sha256": H}
            receipt_docs[c.OLD_PUBLIC / name / "execution_receipt.json"] = {
                "status": "COMPLETE", "unit": unit, "lock_sha256": H}
            barrier_rows.append({"unit": unit, "source_receipt_sha256": H})
    for number in range(288 - len(barrier_rows)):
        barrier_rows.append({"unit": {"unit_id": f"synthetic-unrelated-{number}"}, "source_receipt_sha256": H})
    binding = {"old_lock_sha256": H, "input_qualification_sha256": input_binding,
               "old_source_completion_sha256": H, "old_data_ready_sha256": H,
               "old_source_label_manifest_sha256": H, "H_STRONG_reuse": reuse}
    pub = {"sha256": H, "remote_head": "12" * 20}
    consumption = {"synthetic_old_metadata": True}
    docs = {
        "route_lock": {"status": "FROZEN_H_AUX_ROUTE_SOURCE_FUNCTION_AUDIT", "old_binding": binding},
        "route_barrier": {"status": "COMPLETE_192_NEW_64_REUSED_UNSCORED", "lock_sha256": H,
                          "completed_new_fits": 192, "reused_H_STRONG_fits": 64},
        "route_barrier_publication": pub,
        "old_lock": {"status": "FROZEN_REFERENCE_TRANSFER_SOURCE_DOMAIN_HELD", "environment": {"synthetic": True},
                     "input_qualification_sha256": input_binding, "private_label_read_manifest_sha256": H,
                     "initialization": {"H_STRONG": {str(seed): {"state_sha256": H, "head_sha256": H} for seed in c.SEEDS}},
                     "query_positions": c.old.query_positions().tolist(),
                     "contract": {"selection": "nonheld_source_validation_equal_domain_battery_MAE_strict_improvement"}},
        "old_barrier": {"status": "COMPLETE_288_UNITS_416_FITS_UNSCORED", "lock_sha256": H,
                        "completed_units": 288, "completed_formal_fits": 416, "units": barrier_rows},
        "old_barrier_publication": pub,
        "old_data_ready": {"status": "READY_REFERENCE_TRANSFER_SOURCE_LABELS", "lock_sha256": H,
                           "private_label_manifest_sha256": H},
        "old_data_ready_publication": pub,
        "read_lock": {"status": "FROZEN_REFERENCE_CONTEXT_PREFIX_READ_PLAN", "private_read_manifest_sha256": H,
                      "parent_lock_sha256": H, "identity": {}, "source_contract_binding_sha256": {}},
        "inputs_ready": {"status": "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION", "read_lock_sha256": H,
                         "private_artifact_manifest_sha256": H, "identity": {}, "parent_lock_sha256": H,
                         "source_contract_binding_sha256": {}, "fold_count": 32, "consumption": consumption},
        "verification": {"status": "PASS_SAVED_PREFIX_INPUT_VERIFICATION", "read_lock_sha256": H,
                         "inputs_ready_sha256": H, "verified_folds": 32, "verified_artifact_hashes": 160},
        "read_manifest": old_manifest,
        "artifact_manifest": {"folds": old_folds, "consumption": consumption},
        "done": {"read_lock_sha256": H, "inputs_ready_sha256": H, "artifact_manifest_sha256": H,
                 "consumption": consumption},
    }
    docs_by_path = {path: docs[name] for name, path in c._metadata_paths().items() if name != "old_label_manifest"}
    docs_by_path.update(receipt_docs)
    opened, hashed = [], []
    def fake_read(path):
        opened.append(path)
        assert path in docs_by_path, "Unregistered JSON read"
        return docs_by_path[path]
    def fake_hash(path):
        hashed.append(path)
        assert path.name not in ("source_target.npz", "last.pt", "held_predictions.npz"), "Unregistered opaque byte read"
        return H
    monkeypatch.setattr(c, "read", fake_read)
    monkeypatch.setattr(c, "sha", fake_hash)
    got = c.collect_plan_manifest()
    assert len(got["source_cells"]) == 576 and len(got["folds"]) == 32 and len(got["selected_H"]) == 64
    assert all(set(cell["traces"]) == {"prefix", "receipt"} for cell in got["source_cells"].values())
    assert sum(path.name == "prefix.npz" for path in hashed) == 576
    assert sum(path.name == "receipt.json" for path in hashed) == 576
    assert sum(path.name == "selected.pt" for path in hashed) == 64
    assert sum(path.name == "validation_predictions_labels_masks.npz" for path in hashed) == 64
    assert sum(path.name.endswith("_inputs.npz") for path in hashed) == 96
    assert all(path.suffix == ".json" for path in opened)
