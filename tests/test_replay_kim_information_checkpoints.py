"""Artificial metadata/grids and mocked predictors; zero fits/target opens."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import replay_kim_information_checkpoints as replay


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def grid(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, prediction_Ah=np.full((24, 20), 2.345))


def write_unit(unit, private, public, cases):
    directory = private / "units" / unit["unit"]
    directory.mkdir(parents=True)
    ledger = []
    model_name = "MODEL.pt" if unit["family"] == "MLP" else "MODEL.joblib"
    for tag in replay.runner.expected_job_tags(unit["family"]):
        fitdir = directory / "fits" / tag
        fitdir.mkdir(parents=True)
        dump(fitdir / "SCALER.json", {"SYNTHETIC_METADATA_ONLY": True})
        (fitdir / model_name).write_bytes(b"SYNTHETIC_MODEL_NOT_DESERIALIZED")
        grid(fitdir / "PREDICTIONS.npz")
        fit = dict(family=unit["family"], information=unit["information"], seed=unit["seed"],
                   fitting_cells=48 if tag == "FINAL" else 24, best_epoch=3,
                   shared_predictor_fit_attempts=1, completed_shared_predictor_fits=1,
                   scaler_fits=1, optimizer_updates=0, completed_epochs=0,
                   artifacts={p.name: replay.sha(p) for p in fitdir.iterdir()})
        dump(fitdir / "FIT_DONE.json", fit)
        ledger.append(dict(job=tag, status="COMPLETE", result=fit,
                           fit_done_sha256=replay.sha(fitdir / "FIT_DONE.json")))
    dump(directory / "FIT_LEDGER.json", ledger)
    fields = ("uid", "group", "first_category", "fold", "rep", "order")
    dump(directory / "HELDOUT_CASES.json", [{k: c[k] for k in fields} for c in cases if c["fold"] == unit["fold"]])
    grid(directory / "PREDICTIONS.npz")
    done = dict(status="COMPLETE", unit_spec=unit, private_lock_sha256=replay.sha(private / "LOCK.json"),
                completed_shared_fits=unit["expected_fits"], attempted_shared_fits=unit["expected_fits"],
                scaler_fits=unit["expected_fits"], optimizer_updates=0, completed_epochs=0,
                heldout_target_decodes=0, prediction_cells=24, prediction_slots=20,
                final_model_parameter_count=53458 if unit["family"] == "MLP" else None,
                initial_state_sha256="9" * 64,
                artifacts={p.relative_to(directory).as_posix(): replay.sha(p)
                           for p in directory.rglob("*") if p.is_file()})
    dump(directory / "DONE.json", done)
    receipt = {k: done[k] for k in ("status", "completed_shared_fits", "attempted_shared_fits", "scaler_fits",
               "optimizer_updates", "completed_epochs", "heldout_target_decodes", "prediction_cells",
               "prediction_slots", "final_model_parameter_count", "initial_state_sha256")}
    receipt.update(unit_spec=unit, private_done_sha256=replay.sha(directory / "DONE.json"),
                   predictions_sha256=replay.sha(directory / "PREDICTIONS.npz"))
    dump(public / "units" / (unit["unit"] + ".json"), receipt)
    return receipt


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    repo, private, public, products, oldprivate, oldpublic = [tmp_path / x for x in
        ("repo", "private", "public", "products", "oldprivate", "oldpublic")]
    monkeypatch.setattr(replay, "REPO", repo)
    monkeypatch.setattr(replay, "legacy_roots", lambda: (oldprivate, oldpublic))
    identities = []
    for names in (("scripts/kim_operation_baseline_core.py", "scripts/kim_operation_training.py"),
                  ("scripts/kim_information_features.py", "scripts/kim_information_training.py")):
        identity = {}
        for name in names:
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# artificial identity fixture only\n", encoding="utf-8")
            identity[name] = replay.sha(path)
        identities.append(identity)
    oldidentity, newidentity = identities
    monkeypatch.setattr(replay, "expected_identity", lambda: newidentity)
    cases = []
    orders = list(map("".join, itertools.permutations("LMFH")))
    for oi, order in enumerate(orders):
        plan = np.repeat(["LMFH".index(c) for c in order], 6)
        for repeat in range(1, 4):
            uid = f"C{len(cases) + 1:03d}"
            path = products / uid / "INPUTS.npz"
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, q_history=np.full((1, 5), 3.2), q_mask=np.ones((1, 5), bool),
                                di=np.zeros((1, 10)), di_mask=np.ones((1, 10), bool),
                                past_plan=plan[None, :4], future_plan=plan[None, 4:])
            cases.append(dict(uid=uid, group=f"G{oi:02d}", first_category=order[0], fold=oi % 3,
                              rep=repeat, order=order, prefix_input_path=f"{uid}/INPUTS.npz",
                              input_sha256=replay.sha(path), target_path=f"{uid}/TARGETS.npz",
                              target_sha256="0" * 64))
    dump(products / "CASES.json", cases)
    dump(products / "PRODUCTS_COMPLETION.json", {"status": "PASS", "source_cells": 72})
    common = dict(product_root=str(products), cases=cases, cases_sha256=replay.sha(products / "CASES.json"),
                  completion_sha256=replay.sha(products / "PRODUCTS_COMPLETION.json"),
                  outer_group_folds={c["group"]: c["fold"] for c in cases},
                  inner_group_folds={}, neural_fit_parameters={"synthetic": True},
                  execution_environment=replay.runner.old.execution_environment())
    previous = dict(identity=oldidentity, units=replay.legacy_replay.registered_units(), **common)
    dump(oldprivate / "LOCK.json", previous)
    dump(oldpublic / "EXECUTION_LOCK.json", dict(identity=oldidentity, units=previous["units"],
         private_lock_sha256=replay.sha(oldprivate / "LOCK.json")))
    reused, old_receipts, old_grids = [], {}, {}
    for unit in replay.runner.reused_specs(previous):
        receipt = write_unit(unit, oldprivate, oldpublic, cases)
        digest = replay.sha(oldpublic / "units" / (unit["unit"] + ".json"))
        reused.append(dict(unit_spec=unit, receipt_sha256=digest, prediction_sha256=receipt["predictions_sha256"]))
        old_receipts[unit["unit"]], old_grids[unit["unit"]] = digest, receipt["predictions_sha256"]
    dump(oldpublic / "PREDICTION_FREEZE.json", dict(status="ALL_36_GRIDS_FROZEN_NOT_SCORED",
         completed_final_units=36, completed_shared_fits=144,
         private_lock_sha256=replay.sha(oldprivate / "LOCK.json"),
         public_execution_lock_sha256=replay.sha(oldpublic / "EXECUTION_LOCK.json"),
         unit_receipt_sha256=old_receipts, grid_sha256=old_grids))
    for filename in ("BASELINE_RESULTS.json", "SCORING_DONE.json", "FUNCTION_PREDICTION_FREEZE.json"):
        dump(oldpublic / filename, {"synthetic": True})
    lock = dict(schema="KIM_INFORMATION_CONTROLS_LOCK_V1", identity=newidentity, old_identity=oldidentity,
                units=replay.runner.make_units(), reused_ho=reused, **common)
    for key, path in {"old_private_lock_sha256": oldprivate / "LOCK.json",
                      "old_public_lock_sha256": oldpublic / "EXECUTION_LOCK.json",
                      "old_results_sha256": oldpublic / "BASELINE_RESULTS.json",
                      "old_scoring_done_sha256": oldpublic / "SCORING_DONE.json",
                      "old_function_freeze_sha256": oldpublic / "FUNCTION_PREDICTION_FREEZE.json",
                      "old_prediction_freeze_sha256": oldpublic / "PREDICTION_FREEZE.json"}.items():
        lock[key] = replay.sha(path)
    dump(private / "LOCK.json", lock)
    dump(public / "EXECUTION_LOCK.json", dict(identity=newidentity, units=lock["units"],
         private_lock_sha256=replay.sha(private / "LOCK.json")))
    receipts, grids = {}, {}
    for unit in lock["units"]:
        receipt = write_unit(unit, private, public, cases)
        receipts[unit["unit"]] = replay.sha(public / "units" / (unit["unit"] + ".json"))
        grids[unit["unit"]] = receipt["predictions_sha256"]
    dump(public / "PREDICTION_FREEZE.json", dict(schema="KIM_INFORMATION_PREDICTION_FREEZE_V1",
         status="ALL_27_NEW_AND_9_REUSED_GRIDS_FROZEN_NOT_SCORED", completed_shared_fits=99,
         completed_final_units=27, reused_final_units=9, heldout_target_decodes_for_scoring=0,
         private_lock_sha256=replay.sha(private / "LOCK.json"),
         public_execution_lock_sha256=replay.sha(public / "EXECUTION_LOCK.json"),
         unit_receipt_sha256=receipts, grid_sha256=grids, reused_ho=reused))
    dump(public / "PUBLICATION_ATTESTATION.json", dict(schema="KIM_INFORMATION_PREDICTION_PUBLICATION_V1",
         status="VERIFIED_BARRIER_PUBLICATION", remote_url=replay.legacy_replay.REMOTE,
         branch=replay.legacy_replay.BRANCH, barrier_commit="a" * 40, verified_remote_head_at_barrier="a" * 40,
         prediction_freeze_sha256=replay.sha(public / "PREDICTION_FREEZE.json"),
         execution_lock_sha256=replay.sha(public / "EXECUTION_LOCK.json")))
    return SimpleNamespace(private=private, public=public, products=products, cases=cases)


def test_complete_barrier_and_run_open_no_target_files_and_claim_prevents_retry(matrix, tmp_path, monkeypatch):
    target_opens = []
    path_open = Path.open
    def guarded_open(path, *args, **kwargs):
        if any(part.upper().startswith("TARGET") for part in path.parts):
            target_opens.append(str(path))
            pytest.fail("target file open forbidden, including opaque hashing")
        return path_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    product_root, contexts, binding = replay.audit_barrier(matrix.private, matrix.public)
    assert len(contexts) == 36 and binding["target_hashes_rechecked"] is False
    assert {c["source"] for c in contexts} == {"NEW", "REUSED_HO"}
    assert sum(c["unit"]["family"] == "MLP" for c in contexts) == 24
    calls = []
    def predictor(context, inputs):
        calls.append(context["name"])
        assert inputs.n_cells == 24
        return np.full((24, 20), 2.345)
    monkeypatch.setattr(replay, "restore_predict", predictor)
    private, public = tmp_path / "replay", tmp_path / "replay_public.json"
    result = replay.run_replay(matrix.private, matrix.public, private, public)
    assert len(calls) == 36 and result["exact_equal_units"] == 36
    assert result["target_files_opened"] == 0 and result["target_hashes_rechecked"] is False
    assert result["neural_forward_calls"] == 24 and result["sklearn_predict_calls"] == 12
    assert target_opens == []
    with pytest.raises(FileExistsError):
        replay.run_replay(matrix.private, matrix.public, private, tmp_path / "another_public.json")
    assert len(calls) == 36 and target_opens == []
    assert all(str(matrix.private) not in str(v) for v in result.values())


def test_barrier_incomplete_fails_before_input_decode_or_restore(matrix, monkeypatch):
    freeze = replay.read(matrix.public / "PREDICTION_FREEZE.json")
    freeze["completed_shared_fits"] = 98
    dump(matrix.public / "PREDICTION_FREEZE.json", freeze)
    monkeypatch.setattr(replay, "load_cached_inputs", lambda *a: pytest.fail("no inputs before barrier"))
    monkeypatch.setattr(replay, "restore_predict", lambda *a: pytest.fail("no restore before barrier"))
    with pytest.raises(ValueError, match="BARRIER_REQUIRED"):
        replay.run_replay(matrix.private, matrix.public)


def test_changed_input_hash_fails_without_target_recheck(matrix):
    (matrix.products / matrix.cases[0]["prefix_input_path"]).write_bytes(b"changed artificial INPUTS")
    with pytest.raises(ValueError, match="SOURCE_INPUT_HASH_DRIFT"):
        replay.audit_barrier(matrix.private, matrix.public)


def mock_scaler(tmp_path, monkeypatch, family="MLP", source="NEW", information="HC"):
    import kim_operation_baseline_core as core
    ids = [f"T{i:02d}" for i in range(48)]
    membership = hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()
    calls = []
    class FakeScaler:
        n_fit_cells_ = 48
        fit_cell_ids_sha256_ = membership
        def transform_static(self, inputs, information):
            assert information == "H"
            result = np.zeros((24, 46), dtype=np.float32)
            result[:, 5:10] = 1
            result[:, 20:30] = 1
            return result
    def from_dict(value):
        calls.append(value)
        return FakeScaler()
    monkeypatch.setattr(core.PrefixScaler, "from_dict", from_dict)
    monkeypatch.setattr(core.PrefixScaler, "fit", lambda *a, **k: pytest.fail("no scaler fit"))
    directory = tmp_path / "synthetic_unit"
    dump(directory / "fits/FINAL/SCALER.json", {"PERSISTED_ONLY": True})
    context = dict(unit=dict(unit="U001", family=family, seed=42 if family == "MLP" else 2024,
                            information=information if source == "NEW" else "H"),
                   directory=directory, source=source, information=information, fitting_ids=ids, selected_epoch=3)
    inputs = SimpleNamespace(q_history=np.full((24, 5), 3.2), future_plan=np.zeros((24, 20), dtype=np.int64))
    return context, inputs, calls


@pytest.mark.parametrize("source,information", [("NEW", "HF"), ("NEW", "HC"), ("REUSED_HO", "HO")])
def test_neural_restore_factory_saved_scaler_and_fp32_then_fp64_units(tmp_path, monkeypatch, source, information):
    import torch
    context, inputs, scalers = mock_scaler(tmp_path, monkeypatch, source=source, information=information)
    load_calls, factory_calls = [], []
    def load(path, **kwargs):
        load_calls.append(kwargs)
        result = dict(family="MLP", seed=42, epoch=3, state_dict={"SYNTHETIC": 1})
        if source == "NEW":
            result["information"] = information
        return result
    monkeypatch.setattr(torch, "load", load)
    class FakeModel:
        def cpu(self): return self
        def eval(self): return self
        def load_state_dict(self, state, strict): assert strict and state == {"SYNTHETIC": 1}
        def __call__(self, static, plan, anchor):
            assert static.dtype == torch.float32 and plan.dtype == torch.long and anchor.dtype == torch.float32
            return torch.full((24, 20), .12345678, dtype=torch.float32)
    def factory(seed, information):
        factory_calls.append((seed, information))
        return FakeModel()
    monkeypatch.setattr(replay.features, "build_model", factory)
    result = replay.restore_predict(context, inputs)
    expected = np.full((24, 20), np.float32(.12345678), dtype=np.float64) * 3.2
    assert np.array_equal(result, expected)
    assert load_calls == [{"map_location": "cpu", "weights_only": True}]
    assert factory_calls == [(42, information)] and scalers == [{"PERSISTED_ONLY": True}]


def test_et_saved_scaler_feature_arm_and_anchor_once(tmp_path, monkeypatch):
    import joblib
    context, inputs, scalers = mock_scaler(tmp_path, monkeypatch, family="ET", information="HP")
    class FakeEstimator:
        def predict(self, values):
            assert values.shape == (24 * 20, 133)
            assert np.all(values[:, 30:46] == 0)  # supplied synthetic past values
            assert np.all(values[:, 46:130] == 0)  # HP excludes all future plan features
            return np.full(24 * 20, .03125)
        def fit(self, *a, **k): pytest.fail("no estimator fit")
    monkeypatch.setattr(joblib, "load", lambda path: FakeEstimator())
    result = replay.restore_predict(context, inputs)
    assert np.array_equal(result, np.full((24, 20), (np.float64(np.float32(1.0)) + .03125) * 3.2))
    assert scalers == [{"PERSISTED_ONLY": True}]


def test_scaler_membership_and_checkpoint_information_fail_closed(tmp_path, monkeypatch):
    import torch
    context, inputs, _ = mock_scaler(tmp_path, monkeypatch)
    wrong_context = {**context, "fitting_ids": [f"WRONG{i}" for i in range(48)]}
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("membership first"))
    with pytest.raises(ValueError, match="SCALER_FITTING_MEMBERSHIP"):
        replay.restore_predict(wrong_context, inputs)
    monkeypatch.setattr(torch, "load", lambda *a, **k: dict(family="MLP", seed=42, epoch=3,
                                                        information="HP", state_dict={}))
    with pytest.raises(ValueError, match="CHECKPOINT_METADATA"):
        replay.restore_predict(context, inputs)


def test_fixed_tolerance_and_explicit_target_path_guard(tmp_path):
    reference = np.zeros((24, 20))
    assert replay.compare(reference + 1e-11, reference)["passed"] is True
    assert replay.compare(reference + 1e-6, reference)["passed"] is False
    for relative in ("TARGETS.npz", "cell/TARGETS.npz", "../TARGETS.npz"):
        with pytest.raises(ValueError):
            replay.safe(tmp_path, relative)


def test_failed_comparison_records_predictor_call_and_claim_stops_second_forward(tmp_path, monkeypatch):
    context = dict(name="NEW_U001", unit=dict(unit="U001", family="ET"), source="NEW", information="HF",
                   directory=tmp_path / "synthetic_unit", held=[], artifacts={}, done_sha256="0" * 64,
                   receipt_sha256="0" * 64)
    monkeypatch.setattr(replay, "audit_barrier", lambda *a: (tmp_path, [context], {}))
    monkeypatch.setattr(replay, "load_cached_inputs", lambda *a: None)
    calls = []
    def restore(*args):
        calls.append(1)
        return np.full((24, 20), 3.0)
    monkeypatch.setattr(replay, "restore_predict", restore)
    monkeypatch.setattr(replay, "load_grid", lambda *a: np.full((24, 20), 2.0))
    destination = tmp_path / "replay"
    with pytest.raises(ValueError, match="TOLERANCE_MISMATCH"):
        replay.run_replay(tmp_path, tmp_path, destination, tmp_path / "public.json")
    failure = replay.read(destination / "FAILURE.json")
    assert failure["successful_predictor_calls"] == 1 and failure["persisted_restore_function_attempts"] == 1
    assert failure["target_files_opened"] == 0 and failure["target_hashes_rechecked"] is False
    assert failure["stage"] == "COMPARE_BOTH_FROZEN_GRIDS"
    with pytest.raises(FileExistsError):
        replay.run_replay(tmp_path, tmp_path, destination, tmp_path / "public.json")
    assert calls == [1]
