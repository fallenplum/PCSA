"""Formal-plan collectors against fabricated JSON/hash backends, never plan()."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import prepare_native_curve_probe_formal as p

c = p.c
H = "a1" * 32


def folds():
    return [{"fold_id": f"F{i:03d}", "task": c.old.TASKS[(i - 1) // 8], "held_domain": f"synthetic-{i % 10}",
             "roles": {"fit": ["synthetic-a", "synthetic-b"], "selection": ["synthetic-c"], "held": ["synthetic-d"]}}
            for i in range(1, 33)]


def entry(path):
    return {"root": "WORKTREE", "path": path.relative_to(c.ROOT).as_posix(), "sha256": H}


def test_background_collection_freezes_old_references_without_hashing_prediction_or_weights(monkeypatch):
    manifest = {"folds": folds(), "metadata_bindings": {
        "old_barrier": entry(c.inputs.OLD_PUBLIC / "SOURCE_COMPLETION.json"), "old_label_manifest": {"sha256": H}}}
    records, docs = [], {}
    for fold in manifest["folds"]:
        groups = [(group, seed) for seed in c.SEEDS for group in ("H", "H_STRONG")] + [("RIDGE", None)]
        for group, seed in groups:
            unit = p._background_unit(fold, group, seed)
            artifacts = {name: H for name in ("held_predictions.npz", "selected.pt", "selected_ridge.npz", "grid_selection.json")}
            docs[c.inputs.OLD_PUBLIC / unit["unit_id"] / "source_receipt.json"] = {
                "status": "COMPLETE", "unit": unit, "lock_sha256": c.inputs.OLD_LOCK_SHA256,
                "private_artifact_sha256": artifacts, "selected_alpha": c.old.RIDGE_ALPHAS[0]}
            records.append({"unit": unit, "source_receipt_sha256": H, "held_prediction_sha256": H})
    for index in range(288 - len(records)):
        records.append({"unit": {"unit_id": f"synthetic-unused-{index}"}})
    docs[c.inputs.OLD_PUBLIC / "SOURCE_COMPLETION.json"] = {
        "status": "COMPLETE_288_UNITS_416_FITS_UNSCORED", "lock_sha256": c.inputs.OLD_LOCK_SHA256,
        "completed_units": 288, "completed_formal_fits": 416, "units": records}
    hashed = []
    def fake_hash(path):
        hashed.append(path.name)
        assert path.suffix == ".json", "A background numerical artifact was byte-read"
        return H
    monkeypatch.setattr(c, "sha", fake_hash)
    monkeypatch.setattr(c, "read", lambda path: docs[path])
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("An array was decoded"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("A checkpoint was loaded"))
    got = p.background_binding(manifest)
    assert len(got["records"]) == 160 and len([r for r in got["records"] if r["seed"] in (None, 42)]) == 96
    assert len(hashed) == 161 and set(hashed) == {"source_receipt.json", "SOURCE_COMPLETION.json"}
    assert got["plan_background_weights_or_prediction_byte_hashes"] == 0


def test_formal_collectors_hash_only_bound_pack_scalers_selected_and_source_labels(monkeypatch):
    manifest = {"folds": []}
    for fold in folds():
        directory = c.inputs.QUAL_PRIVATE / "data" / fold["fold_id"]
        manifest["folds"].append({**fold, "source_scaler": entry(directory / "source_scaler.json"),
                                  "derived_keep": entry(directory / "derived_scaler.npz")})
    artifacts, binding = {"native_pack": entry(c.PRIVATE / "native_prefixes.npz")}, {"native_pack_sha256": H}
    selected = {}
    for fold in manifest["folds"]:
        for seed in c.SEEDS:
            unit = {"unit_id": f"{fold['fold_id']}__H_STRONG__seed{seed}"}
            selected[unit["unit_id"]] = {"unit": unit, "selected": entry(c.inputs.OLD_PRIVATE / "runs" / unit["unit_id"] / "selected.pt")}
    monkeypatch.setattr(c, "_input_state", lambda: (manifest, artifacts, binding))
    monkeypatch.setattr(c, "_selected_map", lambda m, a: selected)
    monkeypatch.setattr(c, "source_target_binding", lambda m, **kwargs: {"source_only": kwargs["check_bytes"]})
    monkeypatch.setattr(p, "background_binding", lambda m: {"metadata_only": True})
    hashed = []
    monkeypatch.setattr(c, "sha", lambda path: hashed.append(path.name) or H)
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("Collector decoded an array"))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Collector loaded a checkpoint"))
    got = p.collect_bindings()
    assert got[1] == binding and got[2] == selected
    assert hashed.count("native_prefixes.npz") == 1 and hashed.count("source_scaler.json") == 32
    assert hashed.count("derived_scaler.npz") == 32 and hashed.count("selected.pt") == 64
    assert len(hashed) == 129


def test_source_supervision_binding_has_no_held_label_entry(monkeypatch):
    supplied = folds()
    manifest = {"folds": supplied, "metadata_bindings": {
        "old_lock": entry(c.inputs.OLD_PUBLIC / "EXECUTION_LOCK.json"),
        "old_data_ready": entry(c.inputs.OLD_PUBLIC / "DATA_READY.json"),
        "old_label_manifest": entry(c.inputs.OLD_PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json")}}
    manifest["metadata_bindings"]["old_lock"]["sha256"] = c.inputs.OLD_LOCK_SHA256
    ready = {"status": "READY_REFERENCE_TRANSFER_SOURCE_LABELS", "lock_sha256": c.inputs.OLD_LOCK_SHA256,
             "private_label_manifest_sha256": H, "folds": {
                 fold["fold_id"]: {role: {"count": len(fold["roles"][role]), "sha256": H}
                                    for role in ("fit", "selection")} for fold in supplied}}
    hashed = []
    def fake_hash(path):
        hashed.append(path)
        return c.inputs.OLD_LOCK_SHA256 if path.name == "EXECUTION_LOCK.json" else H
    monkeypatch.setattr(c, "sha", fake_hash)
    monkeypatch.setattr(c, "read", lambda path: ready)
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("A label was decoded"))
    got = c.source_target_binding(manifest, check_bytes=True)
    assert all(set(roles) == {"fit", "selection"} for roles in got["folds"].values())
    assert sum(path.name.endswith("_labels.npz") for path in hashed) == 64
    ready["folds"]["F001"]["held"] = {"count": 1, "sha256": H}
    with pytest.raises(RuntimeError, match="ONLY_FIT_AND_SELECTION"):
        c.source_target_binding(manifest, check_bytes=True)
