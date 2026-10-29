"""Synthetic orchestration/seal checks: no real fits, predictions or data reads."""
from itertools import product

import pytest
import numpy as np
import torch
from torch import nn

from scripts.mamba_query_observability import driver


def make_units(phase="P1", budget="A"):
    splits = ("MG1", "MG2") if phase == "P3" else ("G1", "G2")
    return [{"unit_id": f"{split}__QSR_{mode}_{budget}__seed{seed}", "split": split,
             "arm": f"QSR_{mode}_{budget}", "model": f"QSR_{mode}_{budget}", "seed": seed,
             "phase": phase, "source": "MATR" if phase == "P3" else "ISU_ILCC", "budget": budget}
            for split, mode, seed in product(splits, ("FULL", "PROJECTED", "BYPASS"), (42, 3407))]


def receipts(units):
    return [dict(u, status="COMPLETE", lock_sha256=driver.c.sha(driver.c.LOCK),
                 selected_checkpoint_sha256="selected_" + u["unit_id"],
                 selected_state_sha256="state_" + u["unit_id"], best_step=200,
                 effective_successful_updates=200, physical_charged_updates=200,
                 private_artifact_sha256={}) for u in units]


def old_specs(source, budget):
    splits = ("MG1", "MG2") if source == "MATR" else ("G1", "G2")
    values = [{"source": source, "split": s, "model": m, "budget": m.rsplit("_", 1)[-1],
               "seed": k, "status": "REUSED", "sha256": "reference_" + s + m + str(k)}
              for s in splits for m in driver.references.neural_models(source, budget) for k in (42, 3407)]
    values += [{"source": source, "split": s, "model": f"Ridge_{f}_{budget}", "budget": budget,
                "seed": None, "status": "REUSED", "sha256": "ridge_" + s + f}
               for s in splits for f in ("RAW", "S")]
    return values


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    c = driver.c
    for key, value in (("ROOT", tmp_path), ("PRIVATE", tmp_path / ".cache"),
                       ("PUBLIC", tmp_path / "results"), ("REPORT", tmp_path / "report"),
                       ("CONFIG", tmp_path / "config.json"), ("LOCK", tmp_path / "report" / "EXPERIMENT_LOCK.json")):
        monkeypatch.setattr(c, key, value)
    monkeypatch.setattr(driver, "_publish", lambda *a, **k: None)
    monkeypatch.setattr(driver.references, "test_specs", old_specs)
    lock = {"units": make_units(), "p2_unit_templates": make_units("P2", "B"),
            "p3_unit_templates": make_units("P3", "A") + make_units("P3", "B")}
    c.write(c.PRIVATE / "OLD_BASELINE_REFERENCE_INVENTORY.json", {"synthetic": True})
    lock["reference_inventory_sha256"] = c.sha(c.PRIVATE / "OLD_BASELINE_REFERENCE_INVENTORY.json")
    c.write(c.LOCK, lock)
    return lock


@pytest.mark.parametrize("phase,budget,count", [("P1", "A", 32), ("P2", "B", 28),
                                               ("P3", "A", 24), ("P3", "B", 24)])
def test_exact_rosters_and_cfix_parent_lineage(workspace, phase, budget, count):
    values = receipts(make_units(phase, budget))
    driver.c.write(driver.c.PRIVATE / (phase + "_TRAINING_RECEIPTS.json"), values)
    path = driver.seal_phase(values, phase)
    seal = driver.c.read(path)
    assert len(seal["readout_units"]) == count
    for row in seal["readout_units"]:
        if "_CFIX_" not in row["model"]:
            continue
        parent = next(r for r in seal["readout_units"] if r["model"] == "QSR_FULL_" + budget
                      and r["split"] == row["split"] and r["seed"] == row["seed"])
        assert row["kind"] == "FROZEN_INTERVENTION" and row["new_fit"] is False
        assert row["selected_checkpoint_sha256"] == parent["selected_checkpoint_sha256"]
        assert row["parent_model"] == parent["model"]


def test_sealed_failed_phase_never_constructs_budget_or_calls_fit(workspace, monkeypatch):
    units = workspace["units"]
    values = receipts(units)
    values[0]["status"] = "FAILED"
    driver.c.write(driver.c.PRIVATE / "P1_TRAINING_RECEIPTS.json", values)
    driver.seal_phase(values, "P1")
    monkeypatch.setattr(driver.train, "fit", lambda *a, **k: pytest.fail("sealed unit retrained"))
    monkeypatch.setattr(driver.train, "UpdateBudget", lambda *a, **k: pytest.fail("sealed budget reopened"))
    assert driver.fit_phase(workspace, units, "P1") == values


def test_seal_repairs_stale_public_ledger_without_touching_private_or_republishing(workspace, monkeypatch):
    c = driver.c
    values = receipts(workspace["units"])
    values[-1]["status"] = "FAILED"
    private = c.PRIVATE / "P1_TRAINING_RECEIPTS.json"
    c.write(private, values)
    original = private.read_bytes()
    public = c.PUBLIC / "P1_TRAINING_LEDGER.json"
    c.write(public, {"registered": 12, "units": values[:11], "not_started": 1})
    publications = []
    monkeypatch.setattr(driver, "_publish", lambda message: publications.append(message))
    monkeypatch.setattr(driver.train, "fit", lambda *a, **k: pytest.fail("seal cannot fit"))
    seal = driver.seal_phase(values, "P1")
    seal_sha = c.sha(seal)
    assert len(c.read(public)["units"]) == 12
    assert c.read(public)["complete"] == 11 and c.read(public)["failed_or_limited"] == 1
    assert private.read_bytes() == original and len(publications) == 1
    c.write(public, {"units": values[:11], "not_started": 1})
    driver.seal_phase(values, "P1")
    assert len(c.read(public)["units"]) == 12 and c.read(public)["not_started"] == 0
    assert c.sha(seal) == seal_sha and private.read_bytes() == original
    assert len(publications) == 1


def test_partial_terminal_failure_is_preserved_without_rescue(workspace, monkeypatch):
    units = workspace["units"]
    previous = receipts(units[:1])
    previous[0]["status"] = "FAILED"
    driver.c.write(driver.c.PRIVATE / "P1_TRAINING_RECEIPTS.json", previous)
    monkeypatch.setattr(driver.train, "UpdateBudget", lambda *a, **k: object())
    called = []
    def fake_fit(u, lock, **kwargs):
        called.append(u["unit_id"])
        return receipts([u])[0]
    monkeypatch.setattr(driver.train, "fit", fake_fit)
    result = driver.fit_phase(workspace, units, "P1")
    assert result[0]["status"] == "FAILED" and units[0]["unit_id"] not in called
    assert len(called) == 11 and len(result) == 12


def test_interrupted_resume_never_truncates_later_terminal_failure(workspace, monkeypatch):
    units = workspace["units"]
    previous = receipts(units[:3])
    previous[1]["status"] = "FAILED"
    path = driver.c.PRIVATE / "P1_TRAINING_RECEIPTS.json"
    driver.c.write(path, previous)
    before = path.read_bytes()
    monkeypatch.setattr(driver.train, "UpdateBudget", lambda *a, **k: object())
    calls = []
    def interrupt_next(u, lock, **kwargs):
        calls.append(u["unit_id"])
        assert u["unit_id"] == units[3]["unit_id"]
        # A hard interruption does not enter the normal terminal-error path.
        raise KeyboardInterrupt("synthetic stop before new receipt commit")
    monkeypatch.setattr(driver.train, "fit", interrupt_next)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            driver.fit_phase(workspace, units, "P1")
        assert path.read_bytes() == before
        assert driver.c.read(path)[1]["status"] == "FAILED"
    assert calls == [units[3]["unit_id"], units[3]["unit_id"]]


def test_validation_error_leaves_entire_existing_ledger_unchanged(workspace, monkeypatch):
    units = workspace["units"]
    previous = receipts(units[:3])
    previous[1]["status"] = "FAILED"
    previous[2]["lock_sha256"] = "wrong_lock"
    path = driver.c.PRIVATE / "P1_TRAINING_RECEIPTS.json"
    driver.c.write(path, previous)
    before = path.read_bytes()
    monkeypatch.setattr(driver.train, "UpdateBudget", lambda *a, **k: pytest.fail("budget before all prior receipts validated"))
    monkeypatch.setattr(driver.train, "fit", lambda *a, **k: pytest.fail("fit before all prior receipts validated"))
    with pytest.raises(RuntimeError, match="TERMINAL_RECEIPT_LOCK_CHANGED"):
        driver.fit_phase(workspace, units, "P1")
    assert path.read_bytes() == before


def gate_inputs(workspace):
    c = driver.c
    c.write(c.PUBLIC / "P1_SELECTION_COMPLETE.json", {"status": "COMPLETE"})
    c.write(c.PUBLIC / "P1_SELECTED_ENGINEERING_AUDIT.json", {"status": "PASS"})
    value = {"identity": {"source_validation_inputs": []},
             "paired_source_validation_support": {"G1": "support1", "G2": "support2"},
             "groups": [{"split_group_id": "private_protocol_A"}]}
    c.write(c.PRIVATE / "source_validation" / "P1_GROUP_EVIDENCE.json", value)
    return {"P1": value}


def test_critical_semantics_block_positive_gate_and_raw_groups_stay_private(workspace, monkeypatch):
    evidence = gate_inputs(workspace)
    monkeypatch.setattr(driver.gates, "budget_B_gate", lambda rows: {
        "status": "APPROVED", "budget": "B", "population": "all", "source_validation_only": True,
        "test_results_used": False, "gates": {}, "groups": rows})
    result = driver.record_gate(workspace, "P2", evidence, {"P1": {"critical_semantic_failure": True}})
    assert result["status"] == "NOT_APPROVED" and result["selected_units"] == []
    assert result["test_results_used"] is False
    public = (driver.c.PUBLIC / "P2_GATE.json").read_text(encoding="utf-8")
    private = (driver.c.PRIVATE / "P2_GATE_RAW.json").read_text(encoding="utf-8")
    assert "private_protocol_A" not in public and "private_protocol_A" in private
    assert "anonymous_split_group_id" in public


def test_gate_resumes_half_published_marker_but_rejects_changed_upstream(workspace, monkeypatch):
    evidence = gate_inputs(workspace)
    monkeypatch.setattr(driver.gates, "budget_B_gate", lambda rows: {
        "status": "NOT_APPROVED", "budget": None, "population": "all", "source_validation_only": True,
        "test_results_used": False, "gates": {}})
    first = driver.record_gate(workspace, "P2", evidence, {"P1": {}})
    (driver.c.PUBLIC / "P2_GATE.json").unlink()
    assert driver.record_gate(workspace, "P2", evidence, {"P1": {}}) == first
    driver.c.write(driver.c.PUBLIC / "P1_SELECTION_COMPLETE.json", {"status": "CHANGED"})
    with pytest.raises(RuntimeError, match="SEALED_SOURCE_GATE_CHANGED"):
        driver.record_gate(workspace, "P2", evidence, {"P1": {}})


def test_prediction_cannot_load_test_before_global_source_seal(workspace, monkeypatch):
    monkeypatch.setattr(driver.data, "load_pack", lambda *a, **k: pytest.fail("premature test load"))
    with pytest.raises(RuntimeError, match="ALL_SOURCE_SELECTIONS_REQUIRED_BEFORE_NEW_INFERENCE"):
        driver.prediction_spec(workspace, workspace["units"][0], receipts(workspace["units"][:1])[0], "P1")


def test_fixed_C_wrapper_preserves_parent_and_never_registers_fit():
    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = "QSR_FULL_A"
            self.query_cycles = torch.tensor([101, 200])
        def forward(self, value, *, fixed_C=False):
            assert fixed_C
            return value + 1
    parent = Parent()
    wrapper = driver.FixedC(parent)
    assert wrapper.arm == "QSR_FULL_CFIX_A" and wrapper.model is parent
    assert torch.equal(wrapper(torch.tensor(2)), torch.tensor(3))


def test_all_authorized_sources_finish_before_first_new_readout(workspace, monkeypatch):
    from scripts.mamba_query_observability import report
    c = driver.c
    events = []
    monkeypatch.setattr(driver, "prepare", lambda: dict(workspace, device="cpu"))
    monkeypatch.setattr(driver.train, "configure_numerics", lambda: {})
    def fit(lock, units, phase):
        events.append("fit_" + phase)
        return receipts(units)
    monkeypatch.setattr(driver, "fit_phase", fit)
    monkeypatch.setattr(driver, "seal_phase", lambda values, phase: events.append("seal_" + phase))
    monkeypatch.setattr(driver.engineering, "run_selected_audit",
                        lambda lock, units, values, phase: {"critical_semantic_failure": False})
    monkeypatch.setattr(driver, "source_validation_groups", lambda *a: {})
    def gate(lock, phase, evidence, audits):
        events.append("gate_" + phase)
        selected = lock["p2_unit_templates"] if phase == "P2" else lock["p3_unit_templates"][:12]
        value = {"status": "APPROVED", "selected_units": selected}
        c.write(c.PUBLIC / (phase + "_GATE.json"), value)
        return value
    monkeypatch.setattr(driver, "record_gate", gate)
    def global_seal(*args):
        events.append("all_source_sealed")
        path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_COMPLETE.json"
        c.write(path, {"status": "COMPLETE"})
        return path
    monkeypatch.setattr(driver, "seal_all_sources", global_seal)
    def read(lock, units, values, phase, **kwargs):
        assert all("fit_" + p in events for p in ("P1", "P2", "P3"))
        assert "all_source_sealed" in events and "gate_P3" in events
        events.append("read_" + phase)
        value = {"status": "COMPLETE"}
        c.write(c.PUBLIC / phase / "READOUT_COMPLETE.json", value)
        return value
    monkeypatch.setattr(driver, "run_readout", read)
    def generate(*args):
        value = {"status": "COMPLETE", "scientific_execution_complete": True,
                 "counts": {"started": 36, "completed": 36, "failed_or_limited": 0,
                            "conditional_not_started": 0, "effective_successful_updates": 7200}}
        c.write(c.REPORT / "REPORT_COMPLETE.json", value)
        return value
    monkeypatch.setattr(report, "generate", generate)
    assert driver.run_all()["counts"]["started"] == 36
    assert events.index("all_source_sealed") < events.index("read_P1")


def test_public_receipt_drops_cell_group_details(workspace):
    value = {"unit_id": "synthetic", "status": "COMPLETE",
             "validation": {"full": {"mae": .01, "by_group": {"private_group": {"mae": .01}},
                                      "by_cell": [{"battery_id": "private_cell"}]}}}
    public = driver.public_receipt(value)
    assert public["validation"]["full"] == {"mae": .01}


@pytest.mark.parametrize("stale_acceptance", [False, True])
def test_prepare_freezes_12_12_24_templates_and_rejects_source_change(workspace, monkeypatch, stale_acceptance):
    c = driver.c
    old_lock = c.ROOT / "old_V2_LOCK.json"
    c.write(old_lock, {"code_sha256": {}})
    monkeypatch.setattr(c, "V2_LOCK", old_lock)
    immutable = c.ROOT / "immutable.py"
    immutable.write_text("# synthetic only\n", encoding="utf-8")
    monkeypatch.setattr(driver, "frozen_paths", lambda: [immutable])
    (c.ROOT.parent / "CODEX_TASK_PCSA_MAMBA_QUERY_OBSERVABILITY_20261029.md").write_text(
        "synthetic task contract\n", encoding="utf-8")
    for name in driver.DOCS:
        path = c.REPORT / name
        if path.suffix == ".json":
            c.write(path, {"status": "FROZEN_BEFORE_ANY_NEW_QSR_FIT"})
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic pretraining document\n", encoding="utf-8")
    for name in driver.ACCEPTANCE:
        c.write(c.PUBLIC / name, {"status": "PASS", "tests_failed": 0})
    c.write(c.PUBLIC / "SYNTHETIC_TESTS.json", {
        "status": "PASS", "tests_failed": 0,
        "code_sha256": {"immutable.py": "stale_hash" if stale_acceptance else c.sha(immutable)}})
    c.write(c.PUBLIC / "PRIOR_ART_SOURCES.json", {"scope": "synthetic"})
    (c.LOCK).unlink()
    def prepare_data():
        c.write(c.PRIVATE / "DATA_MANIFEST.json", {"status": "PREPARED"})
        return {}
    monkeypatch.setattr(driver.data, "prepare", prepare_data)
    monkeypatch.setattr(driver.torch.cuda, "is_available", lambda: True)
    def fake_unit(split, arm, seed, phase):
        value = next(u for u in make_units(phase, arm.rsplit("_", 1)[-1])
                     if u["split"] == split and u["arm"] == arm and u["seed"] == seed)
        for key in ("initial_state_sha256", "shared_initial_sha256", "encoder_initial_sha256",
                    "head_initial_sha256", "state_driver_initial_sha256", "query_projection_initial_sha256"):
            value[key] = "same_for_seed_" + str(seed)
        value["registered_parameters"] = 170768
        return value
    monkeypatch.setattr(driver, "unit", fake_unit)
    if stale_acceptance:
        with pytest.raises(RuntimeError, match="SYNTHETIC_ACCEPTANCE_LIVE_CODE_MISMATCH"):
            driver.prepare()
        assert not c.LOCK.exists()
        return
    lock = driver.prepare()
    assert len(lock["units"]) == len(lock["p2_unit_templates"]) == 12
    assert len(lock["p3_unit_templates"]) == 24
    assert lock["training"]["effective_total"] == 9600
    assert lock["training"]["physical_total_including_recovery"] == 9800
    assert lock["maximum_new_neural_fits"] == 36
    assert driver.prepare() == lock
    immutable.write_text("# changed frozen source\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="FROZEN_SOURCE_CHANGED"):
        driver.prepare()


def test_source_group_cache_uses_saved_support_and_never_invents_ridge_cells(workspace, monkeypatch):
    c = driver.c
    values = receipts(workspace["units"])
    for item in values:
        split = item["split"]
        path = c.PRIVATE / "runs" / item["unit_id"] / "source_val.npz"
        mask = np.zeros((2, 5000), bool)
        mask[:, 100:600] = True
        queries = np.full((2, 128), .1, np.float32)
        c.save_npz(path, prediction=driver.train.metrics.dense_from_queries(queries),
                   queries=queries, query_cycles=c.query_cycles(),
                   target_encoded=np.zeros((2, 5000), np.float32), target_mask=mask,
                   ids=np.array([split + "_private_cell_0", split + "_private_cell_1"]),
                   sources=np.array(["ISU_ILCC"] * 2),
                   split_groups=np.array(["private_group_0", "private_group_1"]), anchor=np.ones(2))
        item["private_artifact_sha256"]["source_val.npz"] = c.sha(path)
    c.write(c.PRIVATE / "P1_TRAINING_RECEIPTS.json", values)
    monkeypatch.setattr(driver.references, "source_validation_neural_specs", lambda budget: [])
    ridge = [{"split": split, "model": "Ridge_" + family + "_A", "seed": None,
              "source_dataset": "ISU_ILCC", "split_group_id": "private_group_" + str(group),
              "window": window, "population": "all", "subset": "all", "mae": .02,
              "batteries": 1, "points": 500, "per_battery_errors_available": False}
             for split, family, group, window in product(("G1", "G2"), ("RAW", "S"), (0, 1),
                                                        ("full", "near", "mid", "far"))]
    monkeypatch.setattr(driver.references, "source_validation_ridge_groups", lambda budget: ridge)
    out = driver.source_validation_groups(workspace, values, "P1")
    assert set(out["paired_source_validation_support"]) == {"G1", "G2"}
    assert all(row["role"] == "source_validation" for row in out["groups"])
    assert all(row["per_battery_errors_available"] is False
               for row in out["groups"] if row["model"].startswith("Ridge"))
    public = (c.PUBLIC / "P1_SOURCE_VALIDATION_GROUP_RISKS.csv").read_text(encoding="utf-8")
    assert "private_cell" not in public and "private_group" not in public
    monkeypatch.setattr(driver.readout, "score_archive", lambda *a: pytest.fail("cached source rescored"))
    assert driver.source_validation_groups(workspace, values, "P1") == out
    path = c.PRIVATE / "runs" / values[0]["unit_id"] / "source_val.npz"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(RuntimeError, match="SOURCE_VALIDATION_ARCHIVE_CHANGED"):
        driver.source_validation_groups(workspace, values, "P1")
