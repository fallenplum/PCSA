"""Small artificial scoring fixtures; no real labels, fitting, forward or Git."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kim_operation_baseline_core as core
import score_kim_operation_source_baselines as scoring


def test_prefix_functions_anchor_rank_fallback_and_separate_accounting():
    x = np.arange(5) - 4
    q = np.stack((3 + .02*x - .001*x*x, np.full(5, 3.)))
    mask = np.ones((2, 5), bool); mask[1, :4] = False
    inputs = core.PrefixInputs(q, mask, np.zeros((2, 10)), np.ones((2, 10), bool),
                              np.zeros((2, 4), int), np.zeros((2, 20), int))
    grids, ledger = scoring.function_grids(inputs)
    h = np.arange(1, 21)
    assert grids["ANCHORED_QUADRATIC"][0] == pytest.approx(3 + .02*h - .001*h*h)
    for name in scoring.FUNCTION_NAMES:
        assert grids[name][1].tolist() == [3.] * 20
    assert ledger["analytic_estimation_attempts"] == 4
    assert ledger["ols_solved"] == ledger["quadratic_solved"] == 1
    assert ledger["ols_fallback_to_hold"] == ledger["quadratic_fallback_to_ols_or_hold"] == 1
    assert ledger["shared_model_fits"] == ledger["optimizer_updates"] == ledger["future_labels_used"] == 0


def artificial_score_fixture():
    cases = [dict(uid=f"synthetic_{i}", group=f"group_{i//2}", fold=i//2,
                  first_category="LMF"[i//2]) for i in range(6)]
    target = np.full((6, 20), 2.)
    grids = {}
    for family in scoring.FAMILIES:
        for info in ("H", "HDI"):
            seeds = scoring.SEEDS if family in ("MLP", "GRU") else (2024,)
            for seed in seeds:
                key = family + "_" + info + (f"_SEED{seed}" if family in ("MLP", "GRU") else "")
                grids[key] = target + (.1 if family == "GRU" and info == "HDI" else .2)
    for name in scoring.FUNCTION_NAMES:
        grids[name] = target + .3
    return grids, target, np.ones_like(target, bool), cases


def test_all_model_scoring_risk_mean_gate_and_public_anonymity():
    results, records = scoring.calculate_scores(*artificial_score_fixture(), nboot=100)
    assert len(records) == 19
    gate = results["gate"]
    assert gate["strongest_H_reference"] == "RIDGE_H"
    assert gate["decision"] == "PASS_GRU_HDI_MECHANISM_CANDIDATE_ONLY"
    assert gate["main_paired_comparison"]["windows"]["full"]["relative_gain_percent"] == pytest.approx(50)
    assert results["models"]["GRU_HDI"]["windows"]["full"]["registered_cells"] == 6
    assert records["GRU_HDI"]["full"][0]["seed_count"] == 2
    encoded = json.dumps(results)
    assert "synthetic_" not in encoded and "support_slots" not in encoded and '"by_group"' not in encoded


def test_publication_checks_explicit_remote_and_semantic_json_without_git(tmp_path, monkeypatch):
    public = tmp_path / "public"; public.mkdir()
    freeze = {"sample": 36}; lock = {"sample": 144}
    scoring.runner.new_json(public / "PREDICTION_FREEZE.json", freeze)
    scoring.runner.new_json(public / "EXECUTION_LOCK.json", lock)
    barrier, head = "a"*40, "b"*40
    attest = dict(schema="KIM_SOURCE_PREDICTION_PUBLICATION_V1", status="VERIFIED_BARRIER_PUBLICATION",
                  remote_url=scoring.PCSA_URL, branch=scoring.BRANCH, barrier_commit=barrier,
                  verified_remote_head_at_barrier=barrier,
                  prediction_freeze_sha256=scoring.runner.sha(public / "PREDICTION_FREEZE.json"),
                  execution_lock_sha256=scoring.runner.sha(public / "EXECUTION_LOCK.json"))
    scoring.runner.new_json(public / "PUBLICATION_ATTESTATION.json", attest)
    monkeypatch.setattr(scoring, "_relative_public", lambda p: p.name)
    monkeypatch.setattr(scoring, "identity", lambda: {})
    calls = []
    def fake_git(args):
        calls.append(args)
        if args[0] == "ls-remote":
            return (head + "\trefs/heads/" + scoring.BRANCH + "\n").encode()
        if args[0] == "merge-base":
            assert args[-2:] == [barrier, head]
            return b""
        obj = {"PREDICTION_FREEZE.json": freeze, "EXECUTION_LOCK.json": lock,
               "PUBLICATION_ATTESTATION.json": attest}[args[1].split(":", 1)[1]]
        return json.dumps(obj).replace("\n", "\r\n").encode()
    monkeypatch.setattr(scoring, "_git", fake_git)
    result = scoring.verify_publication(public, head)
    assert result["verified_remote_head"] == head
    assert calls[0][:2] == ["ls-remote", scoring.PCSA_URL]
    with pytest.raises(ValueError, match="REMOTE_HEAD_MISMATCH"):
        scoring.verify_publication(public, "c"*40)


def test_blocked_barrier_never_opens_targets_and_claim_prevents_retry(tmp_path, monkeypatch):
    private, public = tmp_path / "private", tmp_path / "public"
    public.mkdir()
    target_calls = []
    monkeypatch.setattr(scoring, "identity", lambda: {"synthetic": "test"})
    def block(*args, **kwargs):
        raise ValueError("SYNTHETIC_BARRIER_BLOCKED")
    def forbid_targets(*args, **kwargs):
        target_calls.append(True)
        raise AssertionError("target decoding reached before barrier")
    monkeypatch.setattr(scoring, "verified_prediction_barrier", block)
    monkeypatch.setattr(scoring.runner, "load_targets", forbid_targets)
    with pytest.raises(ValueError, match="BARRIER_BLOCKED"):
        scoring.score(private, public, expected_remote_head="b"*40)
    assert target_calls == []
    failure = scoring.runner.read_json(public / "SCORING_FAILURE.json")
    assert failure["stage"] == "VERIFY_ALL_PREDICTIONS_AND_PUBLICATION" and "error" not in failure
    with pytest.raises(FileExistsError):
        scoring.score(private, public, expected_remote_head="b"*40)
