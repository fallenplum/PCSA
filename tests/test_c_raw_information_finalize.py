"""Synthetic risk/gate and fake-artifact integration; zero fit or optimizer."""
import copy
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest


P = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/finalize_c_raw_information.py"
SPEC = importlib.util.spec_from_file_location("c_raw_finalize_artificial", P)
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)


def summary(cells):
    output = {}
    for horizon in f.WINDOWS:
        selected = [r for r in cells if r["horizon"] == horizon and r["support"]]
        domains = {}
        for domain in sorted({r["domain"] for r in selected}):
            rows = [r for r in selected if r["domain"] == domain]
            domains[domain] = dict(batteries=len(rows), points=sum(r["support"] for r in rows),
                                  **{key: sum(r[key] for r in rows) / len(rows) for key in f.METRICS})
        output[horizon] = dict(batteries=len(selected), unsupported_batteries=len(cells) // len(f.WINDOWS) - len(selected),
                               points=sum(r["support"] for r in selected), domains=len(domains), by_domain=domains,
                               **{key: sum(v[key] for v in domains.values()) / len(domains) if domains else None for key in f.METRICS})
    return output


def records(risk=None, domains=("A", "A", "B"), unsupported=None):
    risk = risk or (lambda task, group, seed, cell, horizon: {"H": .1, "HM": .098, "HMR": .096, "HMRD": .09}[group])
    output = []
    for unit in f.registered_units():
        cells = []
        for i, domain in enumerate(domains):
            for horizon in f.WINDOWS:
                row = dict(battery_id=f"PRIVATE_{i}", domain=domain, horizon=horizon,
                           support=0 if unsupported and unsupported(unit["task"], horizon) else 1)
                if row["support"]:
                    v = risk(unit["task"], unit["group"], unit["seed"], i, horizon)
                    row.update(mae=v, rmse=v, mape=v * 100., bias=v, mse=v * v, level_mse=v * v,
                               residual_mse=0., cross_term=0., negative_prediction_fraction=0.)
                cells.append(row)
        output.append({**unit, "cells": cells, "summary": summary(cells)})
    return output


def ridge_for(rows, mae=.095):
    result = {}
    for task in f.TASKS:
        full = copy.deepcopy(next(r for r in rows if r["task"] == task and r["group"] == "H")["summary"]["full"])
        full["mae"] = mae
        result[task] = {"source_validation": {"full": full}}
    return result


def test_all_four_fixed_comparisons_and_positive_gate_are_not_an_innovation_claim():
    rows = records()
    result = f.analyze(rows, ridge_for(rows))
    assert set(result["comparisons"]) == {"HM_vs_H", "HMR_vs_HM", "HMRD_vs_HMR", "HMRD_vs_H"}
    assert result["gate"]["all_checks_pass"] is True
    assert result["gate"]["status"] == "PASS_QUALIFICATION_ONLY"
    assert result["models"]["HMRD"]["full"]["mae"] == pytest.approx(.09)
    assert "PRIVATE_" not in json.dumps(result, allow_nan=False)
    assert "no_architecture_novelty" in result["gate"]["interpretation"]


def test_both_controls_required_even_when_h_is_beaten():
    rows = records(lambda t, g, s, i, h: {"H": .1, "HM": .09, "HMR": .08, "HMRD": .09}[g])
    gate = f.analyze(rows, ridge_for(rows))["gate"]
    assert gate["checks"]["relative_full_MAE_gain_at_least_3pct_vs_H"]
    assert not gate["checks"]["relative_full_MAE_gain_at_least_3pct_vs_HMR"]
    assert gate["status"] == "STOP_DYNAMIC_RAW_ADVANCEMENT"


def test_seed_mean_improves_but_one_seed_harms_is_not_allowed():
    rows = records(lambda t, g, s, i, h: (.11 if s == 42 else .07) if g == "HMRD" else .1)
    result = f.analyze(rows, ridge_for(rows, .11))
    assert result["comparisons"]["HMRD_vs_H"]["overall"]["full"]["gain_mae"] == pytest.approx(.01)
    assert not result["gate"]["checks"]["both_seed_overall_MAE_positive_vs_H"]


def test_three_favorable_tasks_cannot_hide_worst_task_more_than_five_percent_harm():
    rows = records(lambda t, g, s, i, h: (.106 if t == f.TASKS[-1] else .05) if g == "HMRD" else .1)
    checks = f.analyze(rows, ridge_for(rows, .11))["gate"]["checks"]
    assert checks["at_least_3_of_4_tasks_MAE_positive_vs_H"]
    assert not checks["worst_task_at_most_5pct_harm_vs_H"]


@pytest.mark.parametrize("horizon", ["tau50", "tau100", "near_100_150"])
def test_near_tau_harm_and_missing_support_do_not_pass(horizon):
    rows = records(lambda t, g, s, i, h: (.106 if h == horizon else .08) if g == "HMRD" else .1)
    result = f.analyze(rows, ridge_for(rows, .11))
    assert not result["gate"]["checks"][f"{horizon}_MAE_at_most_5pct_harm_vs_H"]
    missing = records(unsupported=lambda task, h: task == f.TASKS[0] and h == horizon)
    result = f.analyze(missing, ridge_for(missing))
    assert not result["gate"]["checks"][f"{horizon}_MAE_at_most_5pct_harm_vs_H"]
    assert not result["models"]["HMRD"][horizon]["complete_task_seed_support"]


def test_fraction_is_same_battery_seed_risk_mean_then_domain_equal_not_micro():
    rows = records(lambda t, g, s, i, h: (.09 if i < 3 else .11) if g == "HMRD" else .1,
                   domains=("A", "A", "A", "B"))
    result = f.analyze(rows, ridge_for(rows, .11))
    paired = result["comparisons"]["HMRD_vs_H"]
    assert paired["battery_improvement_fraction_domain_task_equal"] == .5
    first = paired["by_task"][f.TASKS[0]]["paired_seed_mean"]
    assert first["fraction_raw"] == .75 and first["fraction_domain_equal"] == .5
    assert not result["gate"]["checks"]["seed_mean_battery_fraction_at_least_055_vs_H"]
    # Seed42 alone harms all batteries. The seed-mean risk (.75) beats 1;
    # this fraction is distinct from pooling two seed votes as six batteries.
    rows = records(lambda t, g, s, i, h: (1.5 if s == 42 else 0.) if g == "HMRD" else 1.)
    result = f.analyze(rows, ridge_for(rows, 2.))
    assert result["comparisons"]["HMRD_vs_H"]["battery_improvement_fraction_domain_task_equal"] == 1.
    assert not result["gate"]["checks"]["both_seed_overall_MAE_positive_vs_H"]


def test_zero_reference_policy_fixed_ridge_support_and_strict_ridge_win():
    assert f.relative_gain(0., 0.) == 0.
    assert f.relative_gain(0., .1) is None
    assert f.within_harm(0., 0.) and not f.within_harm(0., .1)
    rows = records()
    tied = ridge_for(rows, .09)
    result = f.analyze(rows, tied)
    assert not result["gate"]["checks"]["overall_MAE_strictly_beats_locked_H_Ridge"]
    incompatible = ridge_for(rows)
    incompatible[f.TASKS[0]]["source_validation"]["full"]["points"] += 1
    with pytest.raises(RuntimeError, match="RIDGE_FULL_SUPPORT"):
        f.analyze(rows, incompatible)


def test_exact_matrix_duplicate_cells_and_changed_domain_or_support_rejected():
    rows = records()
    with pytest.raises(RuntimeError, match="EXACT_32"):
        f.analyze(rows[:-1], ridge_for(rows))
    broken = copy.deepcopy(rows)
    broken[-1]["cells"][0]["support"] += 1
    with pytest.raises(RuntimeError, match="COHORT_DOMAIN_SUPPORT"):
        f.analyze(broken, ridge_for(rows))
    broken = copy.deepcopy(rows)
    broken[-1]["cells"].append(copy.deepcopy(broken[-1]["cells"][0]))
    with pytest.raises(RuntimeError, match="DUPLICATE"):
        f.analyze(broken, ridge_for(rows))
    broken = copy.deepcopy(rows)
    broken[-1]["cells"][0]["mae"] = float("nan")
    with pytest.raises(RuntimeError, match="NONFINITE"):
        f.analyze(broken, ridge_for(rows))


def test_incomplete_barrier_stops_before_pack_or_receipt_access(monkeypatch, tmp_path):
    accessed = []
    def read_only_completion(path):
        accessed.append(Path(path).name)
        assert Path(path).name == "SOURCE_COMPLETION.json"
        return {"status": "INCOMPLETE", "lock_sha256": "x"}
    monkeypatch.setattr(f, "read", read_only_completion)
    monkeypatch.setattr(f.np, "load", lambda *a, **k: pytest.fail("pack read before complete barrier"))
    with pytest.raises(RuntimeError, match="ALL_32"):
        f.completion_gate(tmp_path, tmp_path, {"units": f.registered_units()}, "x")
    assert accessed == ["SOURCE_COMPLETION.json"]


def test_independent_formula_has_real_units_99_plus_tau_and_window_cross_term():
    y = np.ones((1, 5000), dtype=np.float32)
    p = y.copy()
    mask = np.zeros_like(y, dtype=bool)
    mask[0, [149, 150, 199]] = True
    p[0, [149, 150, 199]] += np.array([.1, -.1, .2], np.float32)
    values = dict(prediction=p, target=y, original_target_mask=mask.copy(), mask=mask,
                  ids=np.array(["ARTIFICIAL"]), domains=np.array(["A"]))
    assessed, cells, _, error = f.independent.independent_metrics(values)
    assert assessed["full"]["mae"] == pytest.approx((.02 + .02 + .04) / 3, abs=1e-8)
    assert assessed["tau50"]["mae"] == pytest.approx(.02, abs=1e-8)
    assert assessed["tau100"]["mae"] == pytest.approx(.04, abs=1e-8)
    near = assessed["near_100_150"]
    assert abs(near["mse"] - near["level_mse"] - near["residual_mse"] - near["cross_term"]) < 1e-15
    assert error < 1e-15


def build_fake_complete(root):
    public = root / "results/autonomous_research_20261020" / f.NAME
    private = root / ".cache/autonomous_research_20261020" / f.NAME
    public.mkdir(parents=True)
    lock_sha = "a" * 64
    units = f.registered_units()
    lock = dict(units=units, input_manifest=[], initialization={}, query_positions=np.linspace(100, 4999, 128, dtype=np.float32).tolist())
    for task in f.TASKS:
        directory = private / "data" / task
        directory.mkdir(parents=True)
        for name in ("train.npz", "val.npz", "derived_scaler.npz", "original_C_scaler.json"):
            (directory / name).write_bytes(b"OPAQUE_ONLY_NOT_DECODABLE")
        lock["input_manifest"].append(dict(task=task,
            roles={role: dict(sha256=f.sha(directory / (role + ".npz")), count=3) for role in ("train", "val")},
            derived_scaler_sha256=f.sha(directory / "derived_scaler.npz"), original_C_scaler_sha256=f.sha(directory / "original_C_scaler.json")))
        lock["initialization"][task] = {g: {str(s): dict(state_sha256=g, head_sha256="SHARED", parameters=93344, input_dim=100)
                                           for s in f.SEEDS} for g in f.GROUPS}
    receipt_hashes, actual = {}, []
    for unit in units:
        uid, task, group = unit["unit_id"], unit["task"], unit["group"]
        directory = private / "runs" / uid
        directory.mkdir(parents=True)
        target = np.ones((3, 5000), np.float32)
        prediction = target.copy()
        prediction[:, 100:] += np.float32({"H": .1, "HM": .098, "HMR": .096, "HMRD": .09}[group] / .2)
        original_mask = np.ones(target.shape, dtype=bool)
        mask = original_mask.copy(); mask[:, :100] = False
        values = dict(prediction=prediction, target=target, mask=mask, original_target_mask=original_mask,
                      queries=np.repeat(prediction[:, 100:101], 128, axis=1), query_positions=np.asarray(lock["query_positions"], np.float32),
                      ids=np.array(["PRIVATE_0", "PRIVATE_1", "PRIVATE_2"]), domains=np.array(["A", "A", "B"]), anchor_encoded=np.ones(3, np.float32))
        assessed, cells, _, _ = f.independent.independent_metrics(values)
        actual.append({**unit, "summary": assessed, "cells": cells})
        attempt = dict(unit_attempts=1, formal_fit_attempts=1, completed_formal_fits=1,
                       optimizer_step_attempts=11, optimizer_updates=11, skipped_empty_batches=0, completed_epochs=11,
                       debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_retries=0)
        epochs = []
        for epoch in range(1, 12):
            number = copy.deepcopy(assessed)
            if epoch > 1: number["full"]["mae"] += .01
            epochs.append(dict(epoch=epoch, train_query_mse_encoded=.1, train_query_labels=384, optimizer_updates=epoch,
                               shuffle_order_sha256=f"{epoch:064x}", source_validation=number))
        orders = [dict(epoch=e, rows=3, shuffle_order_sha256=f"{e:064x}") for e in range(1, 12)]
        replay = dict(status="PASS", query_exact=True, dense_exact=True, mask_exact=True,
                      max_query_absolute_difference=0., max_dense_absolute_difference=0., selected_state_sha256="SELECTED")
        for name in ("selected.pt", "last.pt"):(directory / name).write_bytes(b"NOT_A_MODEL_DO_NOT_DESERIALIZE")
        np.savez_compressed(directory / "validation_predictions_labels_masks.npz", **values)
        f.jwrite(directory / "validation_metrics.json", dict(summary=assessed, cells=cells))
        f.jwrite(directory / "CLAIM.json", dict(unit=unit, lock_sha256=lock_sha))
        f.jwrite(directory / "DONE.json", dict(status="COMPLETE", unit=unit, lock_sha256=lock_sha, attempt=attempt))
        f.jwrite(directory / "history.json", dict(epochs=epochs, attempt=attempt))
        f.jwrite(directory / "ledger.json", dict(attempt, phase="COMPLETE"))
        f.jwrite(directory / "orders.json", orders)
        f.jwrite(directory / "gradient.json", dict(artificial=True))
        f.jwrite(directory / "replay.json", replay)
        execution_path = public / uid / "execution_receipt.json"
        f.jwrite(execution_path, dict(status="COMPLETE", unit=unit, lock_sha256=lock_sha, attempt=attempt))
        receipt = dict(status="COMPLETE", unit=unit, lock_sha256=lock_sha, attempt=attempt, inner_evaluations=0, outer_evaluations=0,
                       selected_epoch=1, completed_epochs=11, initial_state_sha256=group, trainable_parameters=93344,
                       input_dim=100, common_head_initial_sha256="SHARED", selected_state_sha256="SELECTED", source_validation=assessed,
                       private_artifact_sha256={p.name:f.sha(p) for p in directory.iterdir()}, execution_receipt_sha256=f.sha(execution_path))
        path = public / uid / "source_receipt.json"
        f.jwrite(path, receipt)
        receipt_hashes[uid] = f.sha(path)
    lock["reused_ridge"] = ridge_for(actual, .095)
    f.jwrite(public / "SOURCE_COMPLETION.json", dict(status="COMPLETE", lock_sha256=lock_sha,
        counts=dict(complete=32, failed=0, partial=0, not_started=0), formal_fit_attempts=32, automatic_retries=0,
        source_receipt_sha256=receipt_hashes, optimizer_updates=352))
    return lock, lock_sha, public, private


def test_fake_32_unit_pipeline_only_decodes_saved_prediction_packs_and_cannot_retry(monkeypatch, tmp_path):
    # The synthetic root adds another complete workspace layout below pytest's
    # descriptive directory; use Windows' explicit long-path form for this
    # fixture only. Production paths and the finalizer stay unchanged.
    if os.name == "nt":
        tmp_path = Path("\\\\?\\" + str(tmp_path.resolve()))
    lock, lock_sha, public, private = build_fake_complete(tmp_path)
    monkeypatch.setattr(f, "verify_contract", lambda root: (lock, lock_sha, {}))
    original_load, decoded = f.np.load, []
    def only_validation(path, *args, **kwargs):
        assert Path(path).name == "validation_predictions_labels_masks.npz"
        decoded.append(Path(path).name)
        return original_load(path, *args, **kwargs)
    monkeypatch.setattr(f.np, "load", only_validation)
    done = f.finalize(tmp_path)
    assert done["status"] == "COMPLETE" and len(decoded) == 32
    result = f.read(public / "RESULTS.json")
    assert result["accounting"]["optimizer_updates"] == 352
    assert result["gate"]["all_checks_pass"]
    assert f.read(public / "INDEPENDENT_RECOMPUTATION.json")["derived_and_original_scaler_opaque_hash_checks"] == 8
    for path in public.glob("*.json"):
        assert "PRIVATE_" not in path.read_text(encoding="utf-8")
    for path in public.glob("*.csv"):
        assert "PRIVATE_" not in path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        f.finalize(tmp_path)
    assert len(decoded) == 32
