"""Pure artificial arrays, saved-pack fixtures and mocked Git; zero real fits.

Run pytest with an absolute --basetemp under the workspace. Disk fixtures also
create their own checked workspace-only TemporaryDirectory. No model is loaded.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import score_kim_tabpfn_source as score


@pytest.fixture
def workspace():
    base = REPO / ".cache/autonomous_research_20261020/synthetic_kim_tabpfn_scorer_tests"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as directory:
        root = Path(directory).resolve()
        assert root.is_relative_to(base.resolve())
        yield root


def arrays():
    cases = []
    for group, order in enumerate(itertools.permutations("LMFH")):
        for rep in range(3):
            cases.append(dict(uid=f"artificial_{len(cases):03d}", group=f"group_{group:02d}",
                fold=group % 3, first_category=order[0], order="".join(order), rep=rep + 1))
    target = np.broadcast_to(3.1 - .01 * np.arange(20)[None, :], (72, 20)).copy()
    mask = np.ones_like(target, dtype=bool)
    grids = {}
    for info, error in zip(score.INFOS, (.04, .03, .02, .015)):
        grids[f"ET_{info}"] = target + error
        for seed in score.SEEDS:
            grids[f"MLP_{info}_SEED{seed}"] = target + error + (0 if seed == 42 else .001)
    grids["GRU_H_SEED42"] = target + .035
    grids["GRU_H_SEED3407"] = target - .025
    for info, error in zip(score.INFOS, (.03, .025, .012, .01)):
        grids[f"TABPFN_{info}"] = target + error
    for name in score.FUNCTIONS:
        grids[name] = target + .1
    return grids, target, mask, cases


def sources(root, grids, target, mask, cases, *, changed_target=False, changed_mask=False,
            reverse_metadata=False, changed_function=False):
    result = {}
    for name in ("baseline", "information"):
        directory = root / name
        directory.mkdir(parents=True)
        metadata = [{key: case[key] for key in score.metrics.META_KEYS} for case in cases]
        if name == "information" and reverse_metadata:
            metadata.reverse()
        metadata_path = directory / "CELL_METADATA.json"
        score.runner.new_json(metadata_path, metadata)
        if name == "information":
            predictions = {key: value.copy() for key, value in grids.items()
                if key.startswith(("ET_", "MLP_")) or key in score.FUNCTIONS}
            if changed_function:
                predictions[score.FUNCTIONS[0]][0, 0] += .5
            schema, status = "KIM_INFORMATION_RESULTS_V1", "COMPLETE_INFORMATION_CONTROL_SCORING"
        else:
            predictions = {}
            for family in ("RIDGE", "ET"):
                for info in ("H", "HDI"):
                    predictions[f"{family}_{info}"] = grids["ET_HO"].copy() if family == "ET" and info == "H" else target + .08
            for family in ("MLP", "GRU"):
                for info in ("H", "HDI"):
                    for seed in score.SEEDS:
                        key = f"{family}_{info}_SEED{seed}"
                        predictions[key] = (grids[f"MLP_HO_SEED{seed}"] if family == "MLP" else grids[f"GRU_H_SEED{seed}"]).copy() if info == "H" else target + .09
            predictions.update({key: grids[key].copy() for key in score.FUNCTIONS})
            schema, status = "KIM_SOURCE_BASELINE_RESULTS_V1", "COMPLETE_SOURCE_OOF_SCORING"
        y, support = target.copy(), mask.copy()
        if name == "information" and changed_target:
            y[0, 0] += .01
        if name == "information" and changed_mask:
            support[0, 0] = False
        pack = directory / "SCORED_PREDICTIONS_LABELS_MASKS.npz"
        np.savez_compressed(pack, target_Ah=y, mask=support,
                            **{"prediction_" + key: value for key, value in predictions.items()})
        public_result = directory / "PUBLIC_RESULTS.json"
        score.runner.new_json(public_result, dict(schema=schema, private_scored_pack_sha256=score.runner.sha(pack)))
        done = dict(status=status, public_results_sha256=score.runner.sha(public_result))
        public_done, private_done = directory / "SCORING_DONE.json", directory / "DONE.json"
        score.runner.new_json(public_done, done)
        if name == "baseline":
            done = {**done, "private_outputs": {"SCORED_PREDICTIONS_LABELS_MASKS.npz": score.runner.sha(pack),
                                               "CELL_METADATA.json": score.runner.sha(metadata_path)}}
        score.runner.new_json(private_done, done)
        result[name] = {role: dict(path=str(path), sha256=score.runner.sha(path)) for role, path in {
            "public_results": public_result, "public_scoring_done": public_done,
            "private_scoring_done": private_done, "scored_pack": pack, "cell_metadata": metadata_path}.items()}
    return result


def test_registered_primary_not_best_reference_and_no_legacy_gate():
    grids, target, mask, cases = arrays()
    with patch.object(score.information_score, "qualification", side_effect=AssertionError("OLD_GATE")), \
            patch.object(score.source_score, "qualification_gate", side_effect=AssertionError("OLD_GATE")):
        result, records = score.calculate_scores(grids, target, mask, cases, nboot=20)
    assert len(records) == 26
    assert result["primary"]["name"] == "TABPFN_HO_vs_GRU_H"
    main = result["primary"]["primary_result"]
    assert main["baseline_mae"] == pytest.approx(.03)
    assert main["new_mae"] == pytest.approx(.01)
    assert main["absolute_gain"] == pytest.approx(.02)
    assert main["paired_groups"] == 24
    assert main["paired_cells"] == 72
    assert main["improved_cells"] + main["worsened_cells"] + main["unchanged_cells"] == 72
    assert main["scored_points"] == 1440
    assert main["bootstrap_seed"] == 2024
    assert len(result["secondary"]["information_chain"]) == 3
    assert len(result["secondary"]["same_information_direct"]) == 8
    assert len(result["secondary"]["ho_vs_gru_seed"]) == 2
    assert "gates" not in result and "gate" not in result
    assert result["legacy_STOP_decisions_preserved"] is True
    assert "artificial_" not in json.dumps(result)
    assert "by_group" not in json.dumps(result)
    assert "target_sha256" not in json.dumps(result)


def test_risk_mean_and_window_shape_not_prediction_ensemble():
    grids, target, mask, cases = arrays()
    result, _ = score.calculate_scores(grids, target, mask, cases, nboot=10)
    risk = result["models"]["GRU_H"]["windows"]["full"]
    assert risk["mae"] == pytest.approx(.03)
    assert risk["mae"] != pytest.approx(.005)
    assert risk["mse"] == pytest.approx((.035 ** 2 + .025 ** 2) / 2)
    assert risk["shape"]["level_mse"] == pytest.approx((.035 ** 2 + .025 ** 2) / 2)
    assert risk["shape"]["level_mse"] != pytest.approx(risk["bias"] ** 2)
    assert risk["rmse"] == pytest.approx(np.sqrt(risk["mse"]))
    late = result["models"]["TABPFN_HO"]["windows"]["order_ambiguous_15_20"]
    assert late["record_slot_bounds_inclusive"] == [15, 20]
    assert late["scored_points"] == 432
    assert set(result["models"]["TABPFN_HO"]["by_fold"]) == {"0", "1", "2"}
    assert set(result["models"]["TABPFN_HO"]["by_first_category"]) == set("LMFH")


def test_unregistered_grid_missing_or_nonfinite_fail():
    grids, target, mask, cases = arrays()
    grids.pop("TABPFN_HO")
    with pytest.raises(ValueError, match="EXACT_21"):
        score.calculate_scores(grids, target, mask, cases, nboot=10)
    grids, target, mask, cases = arrays()
    grids["TABPFN_HF"][0, 0] = np.nan
    with pytest.raises(ValueError, match="FINITE"):
        score.calculate_scores(grids, target, mask, cases, nboot=10)


def test_saved_references_are_hash_bound_common_arrays_without_target_decode(workspace):
    grids, target, mask, cases = arrays()
    lock = dict(cases=cases, scored_sources=sources(workspace, grids, target, mask, cases))
    original_load = np.load
    opened = []
    def guarded(path, *args, **kwargs):
        opened.append(Path(path).name)
        assert Path(path).name != "TARGETS.npz"
        return original_load(path, *args, **kwargs)
    with patch.object(score.np, "load", side_effect=guarded):
        refs, y, support, provenance = score.load_saved_references(lock)
    assert len(refs) == 17
    assert opened == ["SCORED_PREDICTIONS_LABELS_MASKS.npz"] * 2
    np.testing.assert_array_equal(y, target)
    np.testing.assert_array_equal(support, mask)
    assert provenance["original_TARGETS_file_decodes"] == 0
    assert provenance["label_source"] == "saved_scored_labels_reused_not_independently_redecoded"


@pytest.mark.parametrize("option,error", [("changed_target", "TARGET_OR_MASK"),
    ("changed_mask", "TARGET_OR_MASK"), ("reverse_metadata", "METADATA_ORDER"),
    ("changed_function", "FUNCTION_PREDICTION")])
def test_saved_reference_semantic_disagreement_is_not_silently_repaired(workspace, option, error):
    grids, target, mask, cases = arrays()
    lock = dict(cases=cases, scored_sources=sources(workspace, grids, target, mask, cases, **{option: True}))
    with pytest.raises(ValueError, match=error):
        score.load_saved_references(lock)


def test_reference_sha_drift_rejected_before_np_open(workspace):
    grids, target, mask, cases = arrays()
    lock = dict(cases=cases, scored_sources=sources(workspace, grids, target, mask, cases))
    Path(lock["scored_sources"]["information"]["scored_pack"]["path"]).write_bytes(b"changed")
    with patch.object(score.np, "load") as load:
        with pytest.raises(ValueError, match="ARTIFACT_SHA_DRIFT"):
            score.load_saved_references(lock)
    load.assert_not_called()


def fake_stage(root):
    grids, target, mask, cases = arrays()
    private, public = root / "new_private", root / "new_public"
    public.mkdir()
    lock = dict(cases=cases, units=score.runner.make_units(),
                scored_sources=sources(root / "references", grids, target, mask, cases))
    for unit in lock["units"]:
        directory = private / "units" / unit["unit"]
        held = [case for case in cases if case["fold"] == unit["fold"]]
        fields = ("uid", "group", "first_category", "fold", "rep", "order")
        score.runner.new_json(directory / "HELDOUT_CASES.json", [{key: case[key] for key in fields} for case in held])
        indices = [i for i, case in enumerate(cases) if case["fold"] == unit["fold"]]
        np.savez_compressed(directory / "PREDICTIONS.npz", prediction_Ah=grids[f"TABPFN_{unit['information']}"][indices])
    freeze = dict(schema="KIM_TABPFN_PREDICTION_FREEZE_V1", status="ALL_12_CONTEXT_GRIDS_FROZEN_NOT_SCORED",
        completed_final_units=12, completed_context_fits=12, prediction_calls=24,
        optimizer_updates=0, scaler_fits=0, heldout_target_decodes=0,
        unit_receipt_sha256={unit["unit"]: "a" * 64 for unit in lock["units"]},
        grid_sha256={unit["unit"]: "b" * 64 for unit in lock["units"]})
    score.runner.new_json(public / "PREDICTION_FREEZE.json", freeze)
    return lock, freeze, private, public


def fake_receipt(unit, *args):
    return dict(counters=dict(context_fit_attempts=1, completed_context_fits=1,
        prediction_attempts=2, completed_predictions=2, optimizer_updates=0,
        source_TARGETS_files_opened=0, heldout_target_decodes=0),
        scaler_fits=0, no_heldout_target_decoding=True)


def test_complete_one_shot_score_after_mock_publication_no_real_git_or_fit(workspace):
    lock, freeze, private, public = fake_stage(workspace)
    original_load, calculation = np.load, score.calculate_scores
    published = []
    def publication(*args):
        published.append(True)
        return {"verified_remote_head": "a" * 40}
    def guarded(path, *args, **kwargs):
        assert published
        assert Path(path).name not in {"TARGETS.npz", "CONTEXT.npz", "MODEL.joblib"}
        return original_load(path, *args, **kwargs)
    with patch.object(score.runner, "identity", return_value={"synthetic_only": "a" * 64}), \
            patch.object(score.runner, "audit_lock", return_value=lock), \
            patch.object(score.runner, "verify_complete", return_value=freeze), \
            patch.object(score.runner, "verify_completed", side_effect=fake_receipt), \
            patch.object(score, "verify_publication", side_effect=publication), \
            patch.object(score, "calculate_scores", side_effect=lambda *args: calculation(*args, nboot=10)), \
            patch.object(score.np, "load", side_effect=guarded), \
            patch.object(score.source_score, "_git", side_effect=AssertionError("REAL_GIT_FORBIDDEN")):
        done = score.score(private, public, "a" * 40)
        with pytest.raises(FileExistsError):
            score.score(private, public, "a" * 40)
    assert done["formal_context_fits"] == 12 and done["new_fits"] == 0
    result = score.runner.read_json(public / "TABPFN_RESULTS.json")
    assert result["formal_context_accounting"]["completed_predictions"] == 24
    assert result["original_TARGETS_file_decodes_during_scoring"] == 0
    assert result["new_model_forwards_during_scoring"] == 0
    assert result["primary"]["name"] == "TABPFN_HO_vs_GRU_H"
    assert len(result["unit_metrics"]) == 12
    assert len(result["models"]) == 26
    assert "artificial_" not in json.dumps(result)
    assert str(workspace) not in json.dumps(result)


@pytest.mark.parametrize("failure", ["missing_barrier", "incomplete_barrier", "publication"])
def test_barrier_or_remote_failure_precedes_any_pack_decode_and_no_automatic_rescore(workspace, failure):
    lock, freeze, private, public = fake_stage(workspace)
    if failure == "missing_barrier":
        (public / "PREDICTION_FREEZE.json").unlink()
    if failure == "incomplete_barrier":
        freeze["completed_final_units"] = 11
        (public / "PREDICTION_FREEZE.json").write_text(json.dumps(freeze), encoding="utf-8")
    with patch.object(score.runner, "identity", return_value={"synthetic_only": "a" * 64}), \
            patch.object(score.runner, "audit_lock", return_value=lock), \
            patch.object(score.runner, "verify_complete", return_value=freeze), \
            patch.object(score, "verify_publication", side_effect=ValueError("PUBLICATION_FAILED")), \
            patch.object(score.np, "load") as load:
        with pytest.raises(ValueError):
            score.score(private, public, "a" * 40)
        with pytest.raises(FileExistsError):
            score.score(private, public, "a" * 40)
    load.assert_not_called()
    assert score.runner.read_json(public / "SCORING_FAILURE.json")["status"] == "HALT_NO_AUTOMATIC_RESCORING"
    assert not (public / "TABPFN_RESULTS.json").exists()


def test_publication_rejects_absent_full_commit_without_git(workspace):
    with patch.object(score.source_score, "_git") as git:
        with pytest.raises(ValueError, match="FULL_EXPECTED_REMOTE"):
            score.verify_publication(workspace, "abc")
    git.assert_not_called()


def test_remote_publication_json_and_source_identity_with_mock_git(workspace):
    public = workspace / "publication"
    freeze, lock = {"frozen": 12}, {"locked": True}
    score.runner.new_json(public / "PREDICTION_FREEZE.json", freeze)
    score.runner.new_json(public / "EXECUTION_LOCK.json", lock)
    barrier, head = "b" * 40, "c" * 40
    attest = dict(schema="KIM_TABPFN_PREDICTION_PUBLICATION_V1", status="VERIFIED_BARRIER_PUBLICATION",
        remote_url=score.source_score.PCSA_URL, branch=score.source_score.BRANCH,
        barrier_commit=barrier, verified_remote_head_at_barrier=barrier,
        prediction_freeze_sha256=score.runner.sha(public / "PREDICTION_FREEZE.json"),
        execution_lock_sha256=score.runner.sha(public / "EXECUTION_LOCK.json"))
    score.runner.new_json(public / "PUBLICATION_ATTESTATION.json", attest)
    code = workspace / "synthetic_code.py"
    code.write_text("# synthetic source, not executed\n", encoding="utf-8")
    relative = code.relative_to(score.runner.REPO).as_posix()
    commits = {f"{commit}:{(public / name).relative_to(score.runner.REPO).as_posix()}": json.dumps(value).encode()
               for commit, name, value in [(barrier, "PREDICTION_FREEZE.json", freeze),
                   (barrier, "EXECUTION_LOCK.json", lock), (head, "PUBLICATION_ATTESTATION.json", attest)]}
    commits[f"{head}:{relative}"] = code.read_bytes()
    def git(args):
        if args[0] == "ls-remote":
            return (head + "\trefs/heads/" + score.source_score.BRANCH + "\n").encode()
        if args[0] == "merge-base":
            assert args == ["merge-base", "--is-ancestor", barrier, head]
            return b""
        assert args[0] == "show"
        return commits[args[1]]
    with patch.object(score.runner, "identity", return_value={relative: score.runner.sha(code)}), \
            patch.object(score.source_score, "_git", side_effect=git):
        answer = score.verify_publication(public, head)
        assert answer["barrier_commit"] == barrier
        commits[f"{head}:{relative}"] = b"# different synthetic source\n"
        with pytest.raises(ValueError, match="CODE_NOT_PUBLISHED"):
            score.verify_publication(public, head)
