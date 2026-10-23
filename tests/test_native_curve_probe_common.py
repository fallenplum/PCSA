"""Artificial metadata/arrays only; no real I/O, checkpoint or optimizer step."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import native_curve_probe_common as c

H = "a1" * 32


def folds():
    return [{"fold_id": f"F{i:03d}", "task": c.old.TASKS[(i - 1) // 8], "held_domain": f"synthetic-domain-{i % 10}",
             "roles": {"fit": [f"synthetic-fit-{i}-a", f"synthetic-fit-{i}-b"],
                       "selection": [f"synthetic-val-{i}"], "held": [f"synthetic-held-{i}"]},
             "membership_sha256": H} for i in range(1, 33)]


def unit():
    return c.units((42,), folds=folds())[0]


def entry(path):
    return {"root": "WORKTREE", "path": path.relative_to(c.ROOT).as_posix(), "sha256": H}


def test_units_are_exact_and_conditional_seed_is_not_default(monkeypatch):
    supplied = folds()
    monkeypatch.setattr(c, "read", lambda path: {"folds": supplied})
    p0, p1 = c.units(), c.units((3407,))
    assert len(p0) == len(p1) == 96
    assert {value["seed"] for value in p0} == {42} and {value["phase"] for value in p0} == {"P0"}
    assert {value["phase"] for value in p1} == {"P1"}
    assert [value["mode"] for value in p0[:3]] == ["Z", "C", "F"]
    assert len({value["unit_id"] for value in c.units((42, 3407))}) == 192
    for wrong in ((2024,), (3407, 42), (42, 42), ()):
        with pytest.raises(RuntimeError, match="REGISTERED_ORDERED_SEEDS"):
            c.units(wrong)


def test_unit_and_phase_paths_cannot_escape_stage():
    item = unit()
    assert c.private_run(item) == c.PRIVATE / "runs/F001__Z__seed42"
    assert c.receipt_path(item) == c.PUBLIC / "F001__Z__seed42/source_receipt.json"
    assert c.phase_paths("P0")["barrier"] == c.PUBLIC / "P0/SOURCE_COMPLETION.json"
    for changed in ({**item, "unit_id": "../selected.pt"}, {**item, "seed": 3407}, {**item, "phase": "P1"}):
        with pytest.raises(RuntimeError):
            c.private_run(changed)
    with pytest.raises(RuntimeError, match="REGISTERED_FORMAL_PHASE"):
        c.phase_paths("P2")


def fake_execution_lock(monkeypatch):
    supplied = folds()
    source = {"old_lock": entry(c.inputs.OLD_PUBLIC / "EXECUTION_LOCK.json"),
              "data_ready": entry(c.inputs.OLD_PUBLIC / "DATA_READY.json"),
              "label_read_manifest": entry(c.inputs.OLD_PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json")}
    selected, binding, synthetic = {"synthetic_selected": True}, {"synthetic_inputs": True}, {"synthetic_prior": True}
    frozen = {"synthetic_source_identity": True}
    lock = {"schema": "NATIVE_CURVE_PROBE_EXECUTION_LOCK_V1", "status": c.LOCK_STATUS,
            "contract": copy.deepcopy(c.CONTRACT), "gate_spec": copy.deepcopy(c.GATE_SPEC), "identity": frozen,
            "input_binding": binding, "selected_H": selected, "source_target_binding": source,
            "synthetic_qualification": synthetic, "folds": [c.inputs._fold_public(fold) for fold in supplied],
            "P0_units": c.units((42,), folds=supplied), "P1_conditional_units": c.units((3407,), folds=supplied)}
    publication = {"sha256": H, "remote_head": "12" * 20}
    def read(path):
        if path == c.LOCK:
            return lock
        if path == c.PRIVATE / "EXECUTION_LOCK_PUBLICATION.json":
            return publication
        raise AssertionError("Unexpected real metadata request")
    monkeypatch.setattr(c, "read", read)
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "identity", lambda: frozen)
    monkeypatch.setattr(c, "check_acceptance", lambda: None)
    monkeypatch.setattr(c, "_input_state", lambda: ({"folds": supplied}, {}, binding))
    monkeypatch.setattr(c, "_selected_map", lambda manifest, artifacts: selected)
    monkeypatch.setattr(c, "source_target_binding", lambda manifest: source)
    monkeypatch.setattr(c, "verify_synthetic_qualification", lambda: synthetic)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pytest.fail("Lock validation decoded an array"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Lock validation deserialized a checkpoint"))
    return lock, publication


def test_formal_lock_verification_is_metadata_only_and_requires_new_publication(monkeypatch):
    lock, publication = fake_execution_lock(monkeypatch)
    assert c.verify_lock() == (lock, H)
    publication["sha256"] = "ff" * 32
    with pytest.raises(RuntimeError, match="PUBLISHED_NEW_FORMAL"):
        c.verify_lock()


@pytest.mark.parametrize("fault", ["old_schema", "code", "threshold", "matrix", "source_path"])
def test_formal_lock_rejects_changed_identity_or_information_contract(monkeypatch, fault):
    lock, publication = fake_execution_lock(monkeypatch)
    if fault == "old_schema":
        lock["schema"] = "NATIVE_CURVE_READ_LOCK_V1"
    elif fault == "code":
        monkeypatch.setattr(c, "identity", lambda: {"source_changed": True})
    elif fault == "threshold":
        lock["gate_spec"]["minimum_relative_full_mae_gain"] = 0
    elif fault == "matrix":
        lock["P1_conditional_units"][0]["mode"] = "C"
    else:
        lock["source_target_binding"]["data_ready"]["path"] = "other/DATA_READY.json"
    with pytest.raises(RuntimeError):
        c.verify_lock()


def phase_gate(monkeypatch):
    lock = {"synthetic": True}
    paths = c.phase_paths("P0")
    gate = {"schema": "NATIVE_CURVE_FORMAL_GATE_DECISION_V1", "status": "PASS_NATIVE_CURVE_INFORMATION_QUALIFICATION_SEED42",
            "phase": "P0", "seed": 42, "candidate": "F", "lock_sha256": H, "source_barrier_sha256": H,
            "execution_validation": "PASS", "metric_gate": {"status": "PASS", "checks": {key: True for key in c.SINGLE_GATE_CHECKS}},
            "finalization_done_sha256": H, "private_cell_records_sha256": H}
    done = {"status": "COMPLETE", "lock_sha256": H, "phase": "P0", "source_barrier_sha256": H,
            "private_cell_records_sha256": H, "results_sha256": H}
    exited = {"status": "COMPLETE_EXIT_0", "exit_code": 0, "phase": "P0", "lock_sha256": H,
              "gate_sha256": H, "source_barrier_sha256": H, "finalization_done_sha256": H}
    publication = {"sha256": H, "remote_head": "12" * 20}
    docs = {paths["gate"]: gate, paths["finalization_done"]: done,
            paths["finalization_execution"]: exited, paths["gate_publication"]: publication}
    monkeypatch.setattr(c, "_current", lambda value: H)
    monkeypatch.setattr(c, "verify_source_barrier", lambda value, phase, **kwargs: ({}, H))
    monkeypatch.setattr(c, "read", lambda path: docs[path])
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c.np, "load", lambda *args, **kwargs: pytest.fail("Phase gate decoded an array"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Phase gate loaded a checkpoint"))
    return lock, gate, done, exited, publication


def test_p0_is_allowed_without_p1_and_complete_gate_allows_p1(monkeypatch):
    lock, gate, done, exited, publication = phase_gate(monkeypatch)
    c.assert_phase_authorized(lock, "P0")
    c.assert_phase_authorized(lock, "P1")


@pytest.mark.parametrize("fault", ["candidate", "metric", "missing_check", "execution", "wrong_seed",
                                  "unpublished", "done", "exit", "old_barrier"])
def test_p1_requires_every_frozen_gate_and_actual_execution_proof(monkeypatch, fault):
    lock, gate, done, exited, publication = phase_gate(monkeypatch)
    if fault == "candidate":
        gate["candidate"] = "C"
    elif fault == "metric":
        gate["metric_gate"]["checks"]["seven_simultaneous_domains"] = False
    elif fault == "missing_check":
        gate["metric_gate"]["checks"].pop("three_simultaneous_tasks")
    elif fault == "execution":
        gate["execution_validation"] = "PARTIAL"
    elif fault == "wrong_seed":
        gate["seed"] = 3407
    elif fault == "unpublished":
        publication["sha256"] = "ff" * 32
    elif fault == "done":
        done["status"] = "PARTIAL"
    elif fault == "exit":
        exited["exit_code"] = 1
    else:
        monkeypatch.setattr(c, "verify_source_barrier", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("own new barrier missing")))
    with pytest.raises(RuntimeError):
        c.assert_phase_authorized(lock, "P1")


def test_barrier_is_exact_new_phase_with_all_units_published(monkeypatch):
    expected = c.units((42,), folds=folds())
    lock = {"P0_units": expected, "P1_conditional_units": c.units((3407,), folds=folds())}
    barrier = {"schema": "NATIVE_CURVE_FORMAL_SOURCE_BARRIER_V1", "status": c.SOURCE_STATUS,
               "phase": "P0", "seed": 42, "lock_sha256": H, "completed_units": 96, "completed_new_fits": 96,
               "failed_units": 0, "held_label_decodes": 0, "held_scores_computed": 0,
               "inner_evaluations": 0, "outer_evaluations": 0, "units": [{"unit": value} for value in expected]}
    publication = {"sha256": H, "remote_head": "12" * 20}
    monkeypatch.setattr(c, "_current", lambda value: H)
    monkeypatch.setattr(c, "sha", lambda path: H)
    monkeypatch.setattr(c, "read", lambda path: publication if path.name.endswith("PUBLICATION.json") else barrier)
    checked = []
    monkeypatch.setattr(c, "_source_receipt", lambda item, lock_sha, row, **kwargs: checked.append((item, kwargs["check_artifacts"])))
    assert c.verify_source_barrier(lock, "P0")[0] == barrier
    assert len(checked) == 96 and all(value for _, value in checked)
    barrier["units"][1] = copy.deepcopy(barrier["units"][0])
    with pytest.raises(RuntimeError, match="SOURCE_BARRIER_INCOMPLETE"):
        c.verify_source_barrier(lock, "P0")


def source_receipt_fixture(monkeypatch):
    item, row = unit(), {key: H for key in ("source_receipt_sha256", "execution_receipt_sha256", "process_exit_receipt_sha256",
        "unit_publication_sha256", "held_prediction_sha256", "selected_checkpoint_sha256", "last_checkpoint_sha256")}
    receipt = {"status": "COMPLETE", "unit": item, "lock_sha256": H,
               "attempt": {"formal_fit_attempts": 1, "completed_formal_fits": 1}, "selected_epoch": 1, "completed_epochs": 5,
               "execution_receipt_sha256": H, "private_artifact_sha256": {name: H for name in ("selected.pt", "last.pt", "held_predictions.npz")}}
    execution = {"status": "COMPLETE", "unit": item, "lock_sha256": H}
    exited = {"status": "COMPLETE_EXIT_0", "exit_code": 0, "unit_id": item["unit_id"], "lock_sha256": H, "source_receipt_sha256": H}
    published = {"status": "REMOTE_VERIFIED", "unit_id": item["unit_id"], "lock_sha256": H,
                 "published_repository": "fallenplum/PCSA", "branch": "codex/synthetic-test", "remote_commit": "12" * 20,
                 "source_receipt_sha256": H, "execution_receipt_sha256": H, "process_exit_receipt_sha256": H}
    docs = {"source_receipt.json": receipt, "execution_receipt.json": execution,
            "PROCESS_EXIT_RECEIPT.json": exited, "UNIT_PUBLICATION.json": published}
    hashed = []
    monkeypatch.setattr(c, "read", lambda path: docs[path.name])
    monkeypatch.setattr(c, "sha", lambda path: hashed.append(path.name) or H)
    return item, row, receipt, execution, exited, published, hashed


def test_unit_source_barrier_hashes_actual_selected_last_held_bytes(monkeypatch):
    item, row, receipt, execution, exited, published, hashed = source_receipt_fixture(monkeypatch)
    c._source_receipt(item, H, row, check_artifacts=True)
    assert all(name in hashed for name in ("selected.pt", "last.pt", "held_predictions.npz"))


@pytest.mark.parametrize("fault", ["exit", "repository", "publication", "retry", "artifact"])
def test_unit_receipt_presence_does_not_replace_exit_publication_or_bytes(monkeypatch, fault):
    item, row, receipt, execution, exited, published, hashed = source_receipt_fixture(monkeypatch)
    if fault == "exit":
        exited["exit_code"] = None
    elif fault == "repository":
        published["published_repository"] = "different/repository"
    elif fault == "publication":
        published["status"] = "PUSH_ATTEMPTED"
    elif fault == "retry":
        receipt["attempt"]["formal_fit_attempts"] = 2
    else:
        row["held_prediction_sha256"] = "ff" * 32
    with pytest.raises(RuntimeError):
        c._source_receipt(item, H, row, check_artifacts=True)


def test_load_source_roles_uses_old_supervision_and_does_not_add_score_threshold(monkeypatch):
    item, fold = unit(), folds()[0]
    lock = {"source_target_binding": {"folds": {"F001": {role: entry(c.inputs.OLD_PRIVATE / "labels/F001" / f"{role}_labels.npz")
                                                       for role in ("fit", "selection")}}}}
    monkeypatch.setattr(c, "_guard_unit", lambda lock, unit: fold)
    monkeypatch.setattr(c, "selected_h", lambda lock, unit: {"unit": {"synthetic": True}})
    monkeypatch.setattr(c, "read", lambda path: {"synthetic": True})
    monkeypatch.setattr(c, "sha", lambda path: H)
    decoded = []
    def prefix(read_sha, fid, role):
        ids = fold["roles"][role]
        return {"ids": np.asarray(ids), "domains": np.asarray(["synthetic-source"] * len(ids)),
                "role": "source-train" if role == "fit" else "source-val", "S": np.zeros((len(ids), 100), np.float32)}
    def labels(original, baseline, role):
        assert role in ("fit", "selection")
        decoded.append(role)
        ids = fold["roles"][role]
        return {"ids": np.asarray(ids), "domains": np.asarray(["synthetic-source"] * len(ids)),
                "target": np.zeros((len(ids), 5000), np.float32), "mask": np.ones((len(ids), 5000), bool)}
    monkeypatch.setattr(c.inputs, "load_fold_prefixes", prefix)
    monkeypatch.setattr(c._legacy, "read_label_packs", labels)
    fit, selection = c.load_unit_data(lock, item)
    assert decoded == ["fit", "selection"]
    assert fit["mask"].all() and selection["mask"].all() and np.all(fit["target"] == 0)


def test_held_inputs_reject_even_accidental_target_keys(monkeypatch):
    fold = folds()[0]
    monkeypatch.setattr(c, "_guard_unit", lambda lock, unit: fold)
    values = {"ids": np.asarray(fold["roles"]["held"]), "role": "source-held-inputs"}
    monkeypatch.setattr(c.inputs, "load_fold_prefixes", lambda *args: values)
    assert "target" not in c.load_held_inputs({}, unit())
    values["mask"] = np.ones(1, bool)
    with pytest.raises(RuntimeError, match="FORBIDS_LABELS"):
        c.load_held_inputs({}, unit())


def test_build_refuses_changed_selected_bytes_before_torch_load(monkeypatch):
    from src.models.native_curve_information_probe import NativeCurveInformationProbe
    item = unit()
    model = NativeCurveInformationProbe(42)
    old_unit = {"unit_id": "F001__H_STRONG__seed42"}
    bound = {"unit": old_unit, "initial_state_sha256": c.old.state_sha(model.base),
             "common_head_initial_sha256": c.old.state_sha(model.base.common_head.state_dict()),
             "auxiliary_initial_state_sha256": c.old.state_sha({k: v for k, v in model.state_dict().items() if not k.startswith("base.")}),
             "selected": entry(c.inputs.OLD_PRIVATE / "runs" / old_unit["unit_id"] / "selected.pt")}
    monkeypatch.setattr(c, "_guard_unit", lambda lock, unit: folds()[0])
    monkeypatch.setattr(c, "selected_h", lambda lock, unit: bound)
    monkeypatch.setattr(c, "sha", lambda path: "ff" * 32)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Changed checkpoint was opened"))
    with pytest.raises(RuntimeError, match="BEFORE_LOAD"):
        c.build_for_unit({}, item)
