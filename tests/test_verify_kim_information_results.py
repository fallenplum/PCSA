"""Artificial arrays/JSON only; no production metrics, fits or source products."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_kim_information_results as verify


def metadata(n=6):
    return [dict(uid=f"artificial-cell-{i}", group=f"artificial-group-{i}",
                 fold=i % 3, first_category="LMFH"[i % 4]) for i in range(n)]


def all_grids(target, errors=None):
    errors = dict(HF=.5, HP=.4, HC=.2, HO=.1) if errors is None else errors
    grids = {}
    for info in verify.INFOS:
        grids[f"ET_{info}"] = target + errors[info]
        for seed in verify.SEEDS:
            grids[f"MLP_{info}_SEED{seed}"] = target + errors[info]
    grids.update({name: target + .8 for name in verify.FUNCTIONS})
    return grids


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def test_independent_imports_and_registered_budgets():
    tree = ast.parse(Path(verify.__file__).read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any(any(token in str(n) for token in
                       ("metrics", "training", "score_kim", "torch", "sklearn", "joblib")) for n in names)
    units = verify.registered_units()
    assert len(units) == 27 and sum(u["expected_fits"] for u in units) == 99
    assert sum(u["expected_fits"] for u in units if u["family"] == "ET") == 45
    assert sum(u["expected_fits"] for u in units if u["family"] == "MLP") == 54
    assert len(verify.expected_reused_units()) == 9 and len(verify.expected_grid_keys()) == 15


def test_group_equal_mae_rmse_and_group_metadata():
    y = np.full((3, 20), 3.)
    cases = metadata(3)
    cases[1].update(group=cases[0]["group"], fold=cases[0]["fold"], first_category=cases[0]["first_category"])
    risk = verify.error_risks(y + np.array([1., 1., 4.])[:, None], y, np.ones_like(y, bool))
    out = verify.aggregate(risk, cases, "full")
    assert out["mae"] == 2.5 and out["mse"] == 8.5
    assert out["rmse"] == pytest.approx(np.sqrt(8.5))
    assert out["shape"]["level_mse"] == 8.5 and out["shape"]["residual_mse"] == 0
    assert out["by_group"][0]["supported_cells"] == 2
    assert out["record_slot_bounds_inclusive"] == [1, 20]


def test_six_windows_independent_centering_and_exact_bounds():
    y = np.full((1, 20), 3.)
    error = np.r_[-1., 1., np.full(12, 2.), np.full(6, 4.)][None]
    risks = verify.error_risks(y + error, y, np.ones_like(y, bool))
    assert set(risks) == set(verify.WINDOWS)
    assert risks["near"]["level_mse"][0] == 0 and risks["near"]["residual_mse"][0] == 1
    assert risks["prefix_identifiable_1_14"]["support"].tolist() == [14]
    assert risks["prefix_identifiable_1_14"]["bias"][0] == pytest.approx(24 / 14)
    assert risks["order_ambiguous_15_20"]["bias"].tolist() == [4.]
    assert risks["order_ambiguous_15_20"]["residual_mse"].tolist() == [0.]
    out = verify.aggregate(risks, metadata(1), "order_ambiguous_15_20")
    assert out["record_slot_bounds_inclusive"] == [15, 20]
    assert out["shape"]["window_decompositions_are_not_additive"] is True
    assert out["shape"]["centering_scope"] == "each_cell_within_this_window_and_seed"


def test_mask_positive_targets_and_zero_shape_support():
    y = np.full((2, 20), 3.)
    p = y + .1
    mask = np.zeros_like(y, bool)
    mask[0, 0] = True
    y[1] = np.nan
    p[1] = np.nan
    risk = verify.error_risks(p, y, mask)
    out = verify.aggregate(risk, metadata(2), "full")
    assert out["supported_cells"] == 1 and out["scored_points"] == 1
    assert out["shape"]["supported_cells"] == 0 and out["shape"]["level_mse"] is None
    empty = verify.aggregate(risk, metadata(2), "order_ambiguous_15_20")
    assert empty["mae"] is None and empty["supported_cells"] == 0
    with pytest.raises(ValueError, match="SUPPORTED_VALUE_INVALID"):
        verify.error_risks(p, y, np.ones_like(y, bool))
    with pytest.raises(ValueError, match="ARRAY_SHAPE"):
        verify.error_risks(np.ones((1, 20)), np.ones((1, 20)), np.ones((1, 20), int))


def test_seed_average_is_risk_average_not_prediction_ensemble():
    y = np.full((2, 20), 3.)
    mask = np.ones_like(y, bool)
    risk = verify.mean_seed_risks(verify.error_risks(y + .1, y, mask), verify.error_risks(y - .1, y, mask))
    assert risk["full"]["bias"][0] == pytest.approx(0)
    assert risk["full"]["mae"][0] == pytest.approx(.1)
    assert risk["full"]["level_mse"][0] == pytest.approx(.01)
    assert verify.aggregate(risk, metadata(2), "full")["rmse"] == pytest.approx(.1)


def test_group_bootstrap_fixed_seed_manual_answer():
    y = np.full((3, 20), 3.)
    m = np.ones_like(y, bool)
    base = verify.error_risks(y + np.array([2., 3., 4.])[:, None], y, m)
    new = verify.error_risks(y + 1., y, m)
    out = verify.paired(new, base, metadata(3), "full", nboot=2000)
    assert out["absolute_gain"] == 2 and out["absolute_gain_ci95"] == [1., 3.]
    assert out["improved_cell_fraction"] == 1 and out["paired_groups"] == 3
    assert out["bootstrap_seed"] == 2024


def test_all_19_models_six_chain_pairs_six_function_pairs_and_gates():
    y = np.full((6, 20), 3.)
    result, _ = verify.calculate_expected(all_grids(y), y, np.ones_like(y, bool), metadata(), nboot=80)
    assert len(result["models"]) == 19
    assert len(result["information_chain"]) == len(result["shared_history_vs_functions"]) == 6
    assert len(result["models"]["MLP_HC"]["windows"]) == 6
    assert set(result["models"]["MLP_HC"]["by_fold"]) == {"0", "1", "2"}
    assert set(result["models"]["MLP_HC"]["by_first_category"]) == set("LMFH")
    assert "by_group" not in result["models"]["MLP_HC"]["windows"]["full"]
    assert "by_group" not in result["information_chain"]["ET_HC_vs_HP"]["windows"]["full"]
    assert all(g["decision"] == "RETAIN_INFORMATION_QUESTION_ONLY" for g in result["gates"].values())
    public = copy.deepcopy(result)
    public["models"]["ET_HC"]["windows"]["order_ambiguous_15_20"]["mae"] += .01
    audit = verify.ComparisonAudit()
    audit.compare(result, public)
    assert audit.failures == [dict(path="public/models/ET_HC/windows/order_ambiguous_15_20/mae", reason="NUMERIC_TOLERANCE_EXCEEDED")]
    assert all("actual" not in failure and "expected" not in failure for failure in audit.failures)


def test_order_gate_checks_seed_specific_near_nonworsening():
    y = np.full((6, 20), 3.)
    grids = all_grids(y)
    grids["MLP_HO_SEED3407"][:, :2] = y[:, :2] + .3
    result, _ = verify.calculate_expected(grids, y, np.ones_like(y, bool), metadata(), nboot=80)
    gate = result["gates"]["ordered_information"]
    assert gate["conditions"]["MLP_seed3407_gain_positive"] is True
    assert gate["conditions"]["MLP_seed3407_near_nonworsening"] is False
    assert gate["decision"] == "STOP_CURRENT_INFORMATION_CLAIM"


def test_five_percent_gate_and_zero_reference_cannot_pass():
    y = np.full((6, 20), 3.)
    grids = all_grids(y, dict(HF=.5, HP=.4, HC=.384, HO=.1))
    result, _ = verify.calculate_expected(grids, y, np.ones_like(y, bool), metadata(), nboot=80)
    assert result["gates"]["future_exposure"]["conditions"]["ET_gain_at_least_5_percent"] is False
    assert result["gates"]["future_exposure"]["decision"] == "STOP_CURRENT_INFORMATION_CLAIM"
    grids = all_grids(y)
    grids["ET_HC"] = y + np.array([.1, .1, .1, .41, .41, .41])[:, None]
    result, _ = verify.calculate_expected(grids, y, np.ones_like(y, bool), metadata(), nboot=80)
    assert result["gates"]["future_exposure"]["conditions"]["ET_improved_cells_at_least_55_percent"] is False
    assert result["gates"]["future_exposure"]["decision"] == "STOP_CURRENT_INFORMATION_CLAIM"
    grids = all_grids(y, dict(HF=.5, HP=0., HC=0., HO=0.))
    result, _ = verify.calculate_expected(grids, y, np.ones_like(y, bool), metadata(), nboot=80)
    assert result["gates"]["future_exposure"]["decision"] == "STOP_CURRENT_INFORMATION_CLAIM"


def test_saved_scoring_pack_has_exact_keys_and_common_boolean_support(tmp_path):
    scoring = tmp_path / "scoring"
    scoring.mkdir()
    y = np.full((72, 20), 3.)
    grids = all_grids(y)
    path = scoring / "SCORED_PREDICTIONS_LABELS_MASKS.npz"
    np.savez_compressed(path, target_Ah=y, mask=np.ones_like(y, bool), **{"prediction_" + k: v for k, v in grids.items()})
    loaded, target, mask = verify.saved_arrays(tmp_path)
    assert set(loaded) == set(grids) and np.array_equal(target, y) and mask.all()
    np.savez_compressed(path, target_Ah=y, mask=np.ones_like(y, int), **{"prediction_" + k: v for k, v in grids.items()})
    with pytest.raises(ValueError, match="ARRAY_SUPPORT_OR_FINITE"):
        verify.saved_arrays(tmp_path)


def test_incomplete_barrier_opens_no_array_and_no_automatic_retry(tmp_path, monkeypatch):
    public = tmp_path / "public"
    private = tmp_path / "private"
    write(public / "SCORING_DONE.json", dict(status="NOT_COMPLETE"))
    write(public / "INFORMATION_RESULTS.json", {})
    calls = []
    monkeypatch.setattr(verify.np, "load", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError, match="COMPLETED_SCORING_BINDING"):
        verify.verify(private, public, scoring_done_sha256=verify.sha(public / "SCORING_DONE.json"))
    assert not calls
    assert (private / "independent_recomputation/FAILURE.json").exists()
    with pytest.raises(FileExistsError):
        verify.verify(private, public, scoring_done_sha256=verify.sha(public / "SCORING_DONE.json"))


def test_json_ledger_accounting_99_not_reused_old_fits(tmp_path):
    p, u = tmp_path / "private", tmp_path / "public"
    lock = dict(initializations={f"MLP_{s}": dict(parameter_count=53458, complete_initial_state_sha256="a" * 64)
                                for s in verify.SEEDS})
    write(p / "LOCK.json", lock)
    freeze = dict(unit_receipt_sha256={}, grid_sha256={})
    for unit in verify.registered_units():
        name = unit["unit"]
        directory = p / "units" / name
        tags = ([f"C{i}_I{j}" for i in range(2) for j in range(2)] if unit["family"] == "ET" else ["I0", "I1"]) + ["FINAL"]
        ledger = []
        for tag in tags:
            cells = 48 if tag == "FINAL" else 24
            fit = dict(family=unit["family"], information=unit["information"], seed=unit["seed"],
                       exact_checkpoint_replay=True, maximum_replay_difference=0.,
                       scaler_static_information="H", query_feature_width=133,
                       shared_predictor_fit_attempts=1, completed_shared_predictor_fits=1, scaler_fits=1,
                       optimizer_updates=int(unit["family"] == "MLP"), completed_epochs=int(unit["family"] == "MLP"),
                       fitting_cells=cells, fitting_groups=cells // 3,
                       parameter_count=53458 if unit["family"] == "MLP" else None,
                       initial_state_sha256="a" * 64 if unit["family"] == "MLP" else None)
            path = directory / "fits" / tag / "FIT_DONE.json"
            write(path, fit)
            ledger.append(dict(job=tag, status="COMPLETE", fit_done_sha256=verify.sha(path), result=fit))
        write(directory / "FIT_LEDGER.json", ledger)
        base = dict(status="COMPLETE", unit_spec=unit, private_lock_sha256=verify.sha(p / "LOCK.json"),
                    completed_shared_fits=len(tags), attempted_shared_fits=len(tags), scaler_fits=len(tags),
                    optimizer_updates=sum(j["result"]["optimizer_updates"] for j in ledger),
                    completed_epochs=sum(j["result"]["completed_epochs"] for j in ledger), heldout_target_decodes=0)
        write(directory / "DONE.json", dict(base, artifacts={"FIT_LEDGER.json": verify.sha(directory / "FIT_LEDGER.json")}))
        receipt = dict(base, private_done_sha256=verify.sha(directory / "DONE.json"), predictions_sha256="b" * 64)
        public_path = u / "units" / (name + ".json")
        write(public_path, receipt)
        freeze["unit_receipt_sha256"][name] = verify.sha(public_path)
        freeze["grid_sha256"][name] = "b" * 64
    totals = verify.fit_accounting(lock, p, u, freeze)
    assert totals == dict(shared_fit_attempts=99, completed_shared_fits=99, scaler_fits=99,
                          sklearn_fits=45, neural_trainings=54, optimizer_updates=54, completed_epochs=54)
    directory = p / "units/U001/fits/UNREGISTERED"
    directory.mkdir()
    with pytest.raises(ValueError, match="NEW_FIT_JOB_BUDGET"):
        verify.fit_accounting(lock, p, u, freeze)

