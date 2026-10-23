"""Synthetic guard regressions; no real file read or optimizer use."""
import copy
import pytest
from scripts.autonomous_research_20261020 import run_native_same_cell_risk as runner
from scripts.autonomous_research_20261020 import check_native_same_cell_risk as checker


def test_missing_new_publication_rejected_before_any_risk_reader(monkeypatch):
    monkeypatch.setattr(runner, "sha", lambda _: "b" * 64)
    with pytest.raises(RuntimeError, match="NEW_LOCK_ACTUAL"):
        runner.validate_publication({"bound_paths_sha256": {"source.py": "a" * 64}}, {},
                                    head="c" * 40, committed_blobs={})


def test_whole_signature_of_new_publication_bound(monkeypatch):
    monkeypatch.setattr(runner, "sha", lambda _: "b" * 64)
    lock = {"bound_paths_sha256": {"source.py": "a" * 64}}
    expected = dict(lock["bound_paths_sha256"])
    expected[runner.PUBLIC.relative_to(runner.ROOT).as_posix() + "/EXECUTION_LOCK.json"] = "b" * 64
    proof = {"status": "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED", "actual_publisher_exit_code": 0,
             "commit": "c" * 40, "remote_ref_sha": "c" * 40, "branch": runner.BRANCH,
             "remote": runner.REMOTE, "files": [{"path": p, "sha256": s} for p, s in expected.items()]}
    runner.validate_publication(lock, proof, head="c" * 40, committed_blobs=expected)
    for key in ("actual_publisher_exit_code", "remote_ref_sha"):
        broken = copy.deepcopy(proof)
        broken[key] = 3 if key == "actual_publisher_exit_code" else "d" * 40
        with pytest.raises(RuntimeError, match="NEW_LOCK_ACTUAL"):
            runner.validate_publication(lock, broken, head="c" * 40, committed_blobs=expected)
    broken_blobs = dict(expected, **{"source.py": "e" * 64})
    with pytest.raises(RuntimeError, match="NEW_LOCK_EXACT"):
        runner.validate_publication(lock, proof, head="c" * 40, committed_blobs=broken_blobs)


def test_production_budget_rejects_incomplete_matrix():
    with pytest.raises(RuntimeError, match="EXACT_32_FOLD"):
        runner.production_matrix([], [])


def test_independent_probability_weights_respect_unequal_task_fold_sizes():
    events = [{"task": "a", "fold_id": "f0"}] + [
        {"task": "a", "fold_id": "f1"} for _ in range(3)
    ] + [{"task": "b", "fold_id": "f2"}]
    assert checker.weights(events) == pytest.approx([1/4, 1/12, 1/12, 1/12, 1/2])
    assert checker.weighted(events, [1, 1, 0, 0, 0]) == pytest.approx(1/3)
    assert checker.weighted([], []) is None
