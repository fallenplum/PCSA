"""Artificial inner-stage acceptance only: zero fits and optimizer updates."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_autonomous_capacity_baseline_inner as inner


def long_path(path):
    """Avoid Windows MAX_PATH for a deliberately nested synthetic task name."""
    path = Path(path).resolve()
    return Path("\\\\?\\" + str(path)) if sys.platform == "win32" else path


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    base = long_path(tmp_path)
    monkeypatch.setattr(inner, "ROOT", base)
    monkeypatch.setattr(inner, "PUBLIC", base / "public")
    monkeypatch.setattr(inner, "PRIVATE", base / "private")
    monkeypatch.setattr(inner, "BARRIER", base / "public/PREDICTION_COMPLETION.json")
    monkeypatch.setattr(inner, "LOCK", base / "LOCK.json")
    monkeypatch.setattr(inner, "PREPARED", base / "public/PREPARED_INPUTS.json")
    monkeypatch.setattr(inner, "REPORT", base / "report")
    return base


def prefix(n=2):
    encoded = np.tile(np.linspace(1, .5, 100, dtype=np.float32), (n, 1))
    return {"S": encoded.copy(), "soh_encoded": encoded,
            "z100": encoded[:, 99].copy(), "ids": np.asarray([f"synthetic-{i}" for i in range(n)]),
            "domains": np.asarray(["synthetic-domain"] * n)}


def registry():
    selection = {task: {"unit_id": inner.source.ridge_id(task, 1.), "alpha": 1.}
                 for task in inner.source.TASKS}
    return inner.selected_units(selection)


def fake_receipts(units, digest="lock"):
    for unit in units:
        pack = inner.pack_path(unit)
        pack.parent.mkdir(parents=True, exist_ok=True)
        pack.write_bytes(unit["unit_id"].encode())
        inner.jwrite(inner.PUBLIC / unit["unit_id"] / "prediction_receipt.json", {
            "status": "COMPLETE", "unit": unit, "lock_sha256": digest,
            "optimizer_updates": 0, "future_arrays_decoded": 0,
            "prediction_pack_sha256": inner.sha(pack)})


def test_prefix_whitelist_never_decodes_coexisting_future(isolated, monkeypatch):
    path = isolated / "coexisting.npz"
    # Both forbidden members require pickle. Any accidental decode fails.
    inner.source.save_npz(path, **prefix(), target=np.asarray([object()], dtype=object),
                          mask=np.asarray([object()], dtype=object), RAW=np.asarray([object()], dtype=object))
    real_load = np.load
    decoded = []

    class WatchedArchive:
        def __enter__(self):
            self.archive = real_load(path, allow_pickle=False)
            return self

        def __exit__(self, *args):
            self.archive.close()

        def __getitem__(self, key):
            decoded.append(key)
            return self.archive[key]

    monkeypatch.setattr(inner.np, "load", lambda *args, **kwargs: WatchedArchive())
    values = inner.prefix_only(path, inner.sha(path), 2)
    assert decoded == list(inner.PREFIX_KEYS)
    assert set(values) == set(inner.PREFIX_KEYS)
    assert np.array_equal(values["z100"], values["soh_encoded"][:, 99])


def test_prepare_requires_source_gate_before_any_archive(isolated, monkeypatch):
    calls = []

    def refuse():
        raise RuntimeError("SOURCE_NOT_COMPLETE")

    monkeypatch.setattr(inner, "source_gate", refuse)
    monkeypatch.setattr(inner.np, "load", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(RuntimeError, match="SOURCE_NOT_COMPLETE"):
        inner.prepare(isolated)
    assert calls == []
    assert not inner.PREPARED.exists()


def test_bound_source_ids_only_refuses_inner_overlap(isolated):
    task = inner.source.TASKS[0]
    data_root = isolated / "source"
    old_task = {"name": task}
    for role in ("train", "val"):
        path = data_root / task / f"{role}.npz"
        inner.source.save_npz(path, ids=np.asarray([f"{role}-0", f"{role}-1"]),
                              target=np.asarray([object()], dtype=object),
                              mask=np.asarray([object()], dtype=object), RAW=np.asarray([object()], dtype=object))
        old_task[role] = {"path": f"{task}/{role}.npz", "sha256": inner.sha(path), "count": 2}
    assert inner.verify_source_inner_id_disjoint(task, prefix()["ids"], old_task, data_root)
    path = data_root / task / "val.npz"
    inner.source.save_npz(path, ids=np.asarray(["synthetic-0", "val-1"]),
                          target=np.asarray([object()], dtype=object), mask=np.asarray([object()], dtype=object))
    old_task["val"]["sha256"] = inner.sha(path)
    with pytest.raises(RuntimeError, match="INNER_SOURCE_ID_OVERLAP:val"):
        inner.verify_source_inner_id_disjoint(task, prefix()["ids"], old_task, data_root)


def test_prefix_and_prediction_identity_guards():
    values = prefix()
    inner.validate_prefix(values, 2)
    values["z100"] = values["z100"] + np.float32(1)
    with pytest.raises(RuntimeError, match="ANCHOR_MISMATCH"):
        inner.validate_prefix(values, 2)
    values = prefix()
    queries = np.repeat(values["z100"][:, None], 128, axis=1)
    pack = {"queries": queries, "prediction": inner.source.dense_from_queries(queries, values["soh_encoded"]),
            "ids": values["ids"], "domains": values["domains"], "anchor_encoded": values["z100"],
            "query_positions": inner.source.query_positions().numpy()}
    inner.validate_pack(pack, values, pack["query_positions"])
    pack["ids"] = pack["ids"][::-1]
    with pytest.raises(RuntimeError, match="COHORT_CHANGED"):
        inner.validate_pack(pack, values, pack["query_positions"])


def test_selected_checkpoint_identity_and_no_optimizer_restoration(isolated, monkeypatch):
    unit = dict(inner.source.formal_units()[0], kind="NEURAL")
    model = inner.source.build_model(unit["arm"], unit["seed"], 1.)
    digest = inner.source.state_sha(model)
    unit.update(selected_epoch=3, initial_state_sha256=digest, selected_state_sha256=digest)
    oldtask = {"name": unit["task"], "train": {"sha256": "train"},
               "val": {"sha256": "val"}, "scaler": {"sha256": "scaler"}}
    old_path = isolated / "old_source_lock.json"
    inner.jwrite(old_path, {"tasks": [oldtask]})
    old_sha = inner.sha(old_path)
    original_unit = {k: unit[k] for k in ("unit_id", "arm", "task", "seed")}
    checkpoint = {"unit": original_unit, "lock_sha256": old_sha, "epoch": 3,
                  "model_state": model.state_dict(), "model_state_sha256": digest,
                  "initial_state_sha256": digest, "source_train_sha256": "train", "source_val_sha256": "val",
                  "scaler_sha256": "scaler", "optimizer_state": {"must_not_be_restored": True}}
    path = isolated / "selected.pt"
    torch.save(checkpoint, path)
    unit["source_parameter"] = {"path": "selected.pt", "sha256": inner.sha(path)}
    monkeypatch.setattr(inner.source, "load_soh_std", lambda *args: 1.)
    restored = inner.restore_neural(unit, {"tasks": [oldtask]}, old_sha, isolated)
    assert not restored.training
    assert inner.source.state_sha(restored) == digest
    # Compare the real new neural predict-one path with the source evaluator,
    # on artificial data only. Both must run eval + torch.no_grad contexts.
    values = prefix()
    source_values = dict(values, target=np.zeros((2, 5000), np.float32), mask=np.ones((2, 5000), bool))
    expected = inner.source.evaluate_model(restored, source_values)["queries"]
    prefix_path = inner.PRIVATE / "prefix/artificial.npz"
    inner.source.save_npz(prefix_path, **values)
    units = registry()
    units[0] = unit
    lock = {"units": units, "query_positions": inner.source.query_positions().tolist(),
            "source_bindings": {"source_lock": inner.file_entry(old_path, isolated)},
            "tasks": [{"name": unit["task"], "count": 2,
                       "private_prefix_projection": inner.file_entry(prefix_path, inner.PRIVATE),
                       "prefix_decoded_sha256": inner.prefix_signature(values)}]}
    monkeypatch.setattr(inner, "verify_lock", lambda *args: (lock, "newlock"))
    build = inner.source.build_model
    contexts = []

    def watched_build(*args):
        result = build(*args)
        result.register_forward_pre_hook(lambda *args: contexts.append(
            (torch.is_grad_enabled(), torch.is_inference_mode_enabled())))
        return result

    monkeypatch.setattr(inner.source, "build_model", watched_build)
    receipt = inner.predict_one(unit["unit_id"], isolated)
    assert receipt["model_forward_calls"] == 1
    assert contexts == [(False, False)]
    with np.load(inner.pack_path(unit), allow_pickle=False) as saved:
        assert np.array_equal(saved["queries"], expected)
    unit["selected_epoch"] = 4
    with pytest.raises(RuntimeError, match="CHECKPOINT_IDENTITY_CHANGED:epoch"):
        inner.restore_neural(unit, {"tasks": [oldtask]}, old_sha, isolated)


def test_both_real_functional_definitions_integrate_through_predict_one(isolated, monkeypatch):
    values, units = prefix(), registry()
    task = inner.source.TASKS[0]
    path = inner.PRIVATE / "prefix/artificial.npz"
    inner.source.save_npz(path, **values)
    lock = {"units": units, "query_positions": inner.source.query_positions().tolist(),
            "tasks": [{"name": task, "count": 2,
                       "private_prefix_projection": inner.file_entry(path, inner.PRIVATE),
                       "prefix_decoded_sha256": inner.prefix_signature(values)}]}
    monkeypatch.setattr(inner, "verify_lock", lambda *args: (lock, "newlock"))
    for arm in inner.source.FUNCTIONAL_ARMS:
        identifier = f"{task}__{arm}"
        unit = next(u for u in units if u["unit_id"] == identifier)
        expected_queries, expected_slope = inner.source.functional_queries(values, arm)
        receipt = inner.predict_one(identifier, isolated)
        assert receipt["model_forward_calls"] == receipt["optimizer_updates"] == 0
        assert receipt["prefix_local_OLS_estimations"] == (2 if arm == "ANCHORED_OLS" else 0)
        with np.load(inner.pack_path(unit), allow_pickle=False) as saved:
            assert np.array_equal(saved["queries"], expected_queries)
            assert np.array_equal(saved["prediction"], inner.source.dense_from_queries(expected_queries, values["soh_encoded"]))
            assert np.array_equal(saved["prediction"][:, :100], values["soh_encoded"])
        if arm == "ANCHOR_HOLD":
            assert np.count_nonzero(expected_slope) == 0
        else:
            assert (expected_slope < 0).all()


def test_interrupted_or_failed_units_cannot_automatically_forward(isolated):
    unit = registry()[0]
    assert inner.begin_prediction(unit, "lock") is None
    assert inner.read(inner.pack_path(unit).parent / "attempt.json")["status"] == "RUNNING"
    with pytest.raises(RuntimeError, match="NO_AUTOMATIC_FORWARD_RETRY"):
        inner.begin_prediction(unit, "lock")
    inner.jwrite(inner.pack_path(unit).parent / "attempt.json", {"status": "FAILED"})
    with pytest.raises(RuntimeError, match="NO_AUTOMATIC_FORWARD_RETRY"):
        inner.begin_prediction(unit, "lock")
    fake_receipts([unit])
    assert inner.begin_prediction(unit, "lock")["status"] == "COMPLETE"
    inner.pack_path(unit).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="PREDICTION_CHANGED"):
        inner.begin_prediction(unit, "lock")


def test_exact_44_and_remote_publication_gate_precede_future_decode(isolated, monkeypatch):
    units = registry()
    lock = {"units": units}
    fake_receipts(units[:-1])
    assert not inner.seal_prediction_completion(lock, "lock")
    with pytest.raises(RuntimeError, match="ALL_44_FROZEN"):
        inner.score_gate(lock, "lock", "a" * 40)
    assert not inner.BARRIER.exists()
    fake_receipts(units[-1:])
    assert inner.seal_prediction_completion(lock, "lock")
    assert inner.read(inner.BARRIER)["prediction_packs"] == 44
    calls = []
    monkeypatch.setattr(inner, "verify_lock", lambda *args: (lock, "lock"))
    monkeypatch.setattr(inner, "load_future_after_gate", lambda *args: calls.append("future"))

    def reject_publication(commit):
        raise RuntimeError("REMOTE_NOT_PUBLISHED")

    monkeypatch.setattr(inner, "verify_publication", reject_publication)
    with pytest.raises(RuntimeError, match="REMOTE_NOT_PUBLISHED"):
        inner.score_all("a" * 40, isolated)
    assert calls == []
    before = inner.sha(inner.BARRIER)
    assert inner.seal_prediction_completion(lock, "lock")
    assert inner.sha(inner.BARRIER) == before


def test_publication_verifies_barrier_bytes_remote_and_branch(isolated, monkeypatch):
    inner.jwrite(inner.BARRIER, {"synthetic_barrier": True})
    commit = "a" * 40
    calls = []

    def git(*args):
        calls.append(args)
        if args[0] == "show":
            return inner.BARRIER.read_bytes()
        if args[0] == "branch":
            return b"codex/autonomous-research-20261020\n"
        if args[0] == "ls-remote":
            assert args[2] == "https://github.com/fallenplum/PCSA.git"
            return f"{commit}\trefs/heads/codex/autonomous-research-20261020\n".encode()
        raise AssertionError(args)

    monkeypatch.setattr(inner, "git_bytes", git)
    assert inner.verify_publication(commit)["barrier_sha256"] == inner.sha(inner.BARRIER)
    assert not any(args[0] in ("fetch", "add", "commit", "push") for args in calls)
    assert not any(args[0] == "remote" or "origin" in args for args in calls)
    monkeypatch.setattr(inner, "git_bytes", lambda *args: b"wrong barrier")
    with pytest.raises(RuntimeError, match="DOES_NOT_CONTAIN"):
        inner.verify_publication(commit)


def test_artificial_44_pack_scoring_uses_same_support_no_forward(isolated, monkeypatch):
    """Tiny 1-battery/task end-to-end scoring; no models or optimizers run."""
    units, tasks = registry(), []
    data_root = isolated / "data"
    for task_name in inner.source.TASKS:
        values = prefix(1)
        path = inner.PRIVATE / "prefix" / task_name / "prefix_only.npz"
        inner.source.save_npz(path, **values)
        target = np.tile(np.linspace(1, -.5, 5000, dtype=np.float32), (1, 1))
        original = np.zeros((1, 5000), dtype=bool)
        original[:, :140] = True
        future = data_root / task_name / "future.npz"
        inner.source.save_npz(future, target=target, mask=original, ids=values["ids"], domains=values["domains"])
        tasks.append({"name": task_name, "count": 1,
                      "private_prefix_projection": inner.file_entry(path, inner.PRIVATE),
                      "future": inner.file_entry(future, data_root)})
    lock = {"units": units, "tasks": tasks, "query_positions": inner.source.query_positions().tolist()}
    for unit in units:
        values = prefix(1)
        queries = np.repeat(values["z100"][:, None], 128, axis=1)
        pack = dict(queries=queries, prediction=inner.source.dense_from_queries(queries, values["soh_encoded"]),
                    ids=values["ids"], domains=values["domains"], anchor_encoded=values["z100"],
                    query_positions=np.asarray(lock["query_positions"], np.float32))
        inner.source.save_npz(inner.pack_path(unit), **pack)
        inner.jwrite(inner.PUBLIC / unit["unit_id"] / "prediction_receipt.json", {
            "status": "COMPLETE", "unit": unit, "lock_sha256": "lock", "optimizer_updates": 0,
            "future_arrays_decoded": 0, "prediction_pack_sha256": inner.sha(inner.pack_path(unit))})
    assert inner.seal_prediction_completion(lock, "lock")
    monkeypatch.setattr(inner, "verify_lock", lambda *args: (lock, "lock"))
    monkeypatch.setattr(inner, "verify_publication", lambda commit: {"barrier_publication_commit": commit,
                                                                   "barrier_sha256": inner.sha(inner.BARRIER)})
    result = inner.score_all("a" * 40, data_root)
    assert result["prediction_packs"] == 44
    assert result["optimizer_updates"] == result["predictor_fits"] == result["scoring_model_forward_calls"] == 0
    completion = inner.read(inner.PUBLIC / "INNER_COMPLETION.json")
    assert len(completion["scored_prediction_pack_sha256"]) == 44
    assert len(completion["task_cohort_and_support_sha256"]) == 4
    assert completion["maximum_window_MSE_identity_error"] < 1e-12
    assert "synthetic-0" not in (inner.PUBLIC / "INNER_OVERALL.csv").read_text()
    with pytest.raises(RuntimeError, match="ALREADY_EXISTS"):
        inner.score_all("a" * 40, data_root)
