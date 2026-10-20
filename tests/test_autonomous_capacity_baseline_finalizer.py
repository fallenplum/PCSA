"""Independent NumPy/artificial-artifact tests: zero fits/forward/updates.

The end-to-end fixture writes explicitly synthetic arrays and fake checkpoint
bytes under pytest's temporary directory. It does not open a research cache,
construct a model, or reproduce any real experimental outcome.
"""
from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import finalize_autonomous_capacity_baselines as final


def extended_path(path):
    """Temporary fixtures nest the production layout: support Windows MAX_PATH."""
    absolute = str(Path(path).resolve())
    return Path("\\\\?\\" + absolute) if sys.platform == "win32" and not absolute.startswith("\\\\?\\") else Path(absolute)


def toy(n=3):
    grid = np.linspace(100, 4999, 128, dtype=np.float32)
    target = np.zeros((n, 5000), dtype=np.float32)
    queries = np.repeat(np.arange(1, n + 1, dtype=np.float32)[:, None] * .25, 128, axis=1)
    prediction = np.zeros_like(target)
    prediction[:, :100] = .25
    prediction[:, 100:] = queries[:, :1]
    original = np.ones_like(target, dtype=bool)
    mask = original.copy()
    mask[:, :100] = False
    return dict(queries=queries, prediction=prediction, target=target, mask=mask,
                original_target_mask=original, ids=np.asarray([f"artificial-cell-{i}" for i in range(n)]),
                domains=np.asarray(["artificial-A"] * (n - 1) + ["artificial-B"]),
                anchor_encoded=np.full(n, .25, dtype=np.float32), query_positions=grid)


def dumped_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)


def test_equal_battery_then_domain_and_window_cross_term():
    values = toy()
    values["prediction"][0, 100:] = 1.
    values["prediction"][1, 100:] = 1.
    values["prediction"][2, 100:] = 3.
    summary, rows, valid, maximum = final.independent_metrics(values)
    assert summary["full"]["mae"] == pytest.approx(.4)
    assert summary["full"]["mape"] == pytest.approx(50.)
    assert not valid[:, :100].any()
    assert maximum < 1e-12
    for row in rows:
        assert row["mse"] == pytest.approx(row["level_mse"] + row["residual_mse"] + row["cross_term"], abs=1e-12)
    # Shift only a window: the full-future b must still define that window's
    # residual, so its cross term is generally nonzero.
    values["prediction"][0, 100:150] = -2.
    _, rows, _, _ = final.independent_metrics(values)
    window = next(r for r in rows if r["battery_id"] == values["ids"][0] and r["horizon"] == "near_100_150")
    assert abs(window["cross_term"]) > .01
    assert window["mse"] == pytest.approx(window["level_mse"] + window["residual_mse"] + window["cross_term"])


def test_average_battery_rmse_is_not_sqrt_of_average_mse():
    values = toy(2)
    values["domains"][:] = "same-domain"
    values["prediction"][0, 100:] = 1.
    values["prediction"][1, 100:] = 3.
    summary, _, _, _ = final.independent_metrics(values)
    assert summary["full"]["rmse"] == pytest.approx(.4)
    assert np.sqrt(summary["full"]["mse"]) != pytest.approx(.4)


def test_empty_support_and_original_threshold_recomputed():
    values = toy(2)
    values["target"][:, 100:150] = -4.  # real zero, no scoring support.
    values["mask"][:, 100:150] = False
    values["original_target_mask"][0, 500:] = False
    values["mask"][0, 500:] = False
    summary, rows, _, _ = final.independent_metrics(values)
    assert summary["near_100_150"]["mae"] is None
    assert summary["near_100_150"]["unsupported_batteries"] == 2
    assert summary["500_5000"]["batteries"] == 1
    assert all("mae" not in r for r in rows if not r["support"])
    values["mask"][0, 100] = True
    with pytest.raises(RuntimeError, match="SCORING_MASK"):
        final.independent_metrics(values)


def test_masked_nan_allowed_supported_nan_rejected():
    values = toy()
    values["target"][0, 150] = np.nan
    values["original_target_mask"][0, 150] = False
    values["mask"][0, 150] = False
    final.independent_metrics(values)
    values["original_target_mask"][0, 150] = True
    with pytest.raises(RuntimeError, match="SUPPORTED_TARGET"):
        final.independent_metrics(values)


def test_independent_interpolation_and_anchor_guard():
    values = toy()
    q = values["query_positions"]
    values["queries"][:] = q[None] * np.float32(.001)
    at = np.arange(100, 5000, dtype=np.float32)
    right = np.searchsorted(q, at).clip(1, 127)
    left = right - 1
    weight = (at - q[left]) / (q[right] - q[left])
    values["prediction"][:, 100:] = values["queries"][:, left] + weight[None] * (values["queries"][:, right] - values["queries"][:, left])
    assert final.verify_prediction_archive(values, q.tolist(), 3) < 2e-6
    values["prediction"][0, 150] += .1
    with pytest.raises(RuntimeError, match="INTERPOLATION_MISMATCH"):
        final.verify_prediction_archive(values, q.tolist(), 3)
    values = toy()
    values["anchor_encoded"][0] = .7
    with pytest.raises(RuntimeError, match="RECIPIENT_ANCHOR"):
        final.verify_prediction_archive(values, q.tolist(), 3)


def test_structural_metric_comparison_rejects_missing_and_wrong_numbers():
    final.assert_same({"metric": .1, "none": None, "count": 1}, {"metric": .1 + 1e-12, "none": None, "count": 1})
    with pytest.raises(RuntimeError, match="KEYS"):
        final.assert_same({"a": 1}, {"b": 1})
    with pytest.raises(RuntimeError, match="NUMBER"):
        final.assert_same(.1, .2)
    with pytest.raises(RuntimeError, match="COUNT"):
        final.assert_same(1, 2)


def test_cohort_identity_binds_labels_masks_ids_and_anchor():
    values = toy()
    original = final.cohort_hash(values)
    changed = copy.deepcopy(values)
    changed["prediction"] += 10  # A model's prediction is not the shared cohort.
    assert final.cohort_hash(changed) == original
    for key in ("target", "original_target_mask", "mask", "anchor_encoded"):
        changed = copy.deepcopy(values)
        changed[key].flat[0] = not changed[key].flat[0] if changed[key].dtype == bool else changed[key].flat[0] + .01
        assert final.cohort_hash(changed) != original


def test_ridge_exact_tie_uses_smaller_alpha_and_requires_all_twenty():
    records = []
    for task in final.TASKS:
        for alpha in reversed(final.ALPHAS):
            records.append(dict(kind="RIDGE", task=task, alpha=alpha, summary={"full": {"mae": .2}}))
    chosen = final.select_ridge(records)
    assert all(r["alpha"] == final.ALPHAS[0] for r in chosen.values())
    with pytest.raises(RuntimeError, match="FIVE"):
        final.select_ridge(records[:-1])


def test_ridge_zero_support_requires_zero_coefficients_and_anchor_fallback():
    values = toy()
    saved = dict(coefficients=np.zeros((128, 101)), query_train_support=np.full(128, 12, dtype=np.int64),
                 query_positions=values["query_positions"].copy(), alpha=np.asarray(1.))
    saved["query_train_support"][-1] = 0
    values["queries"][:, -1] = values["anchor_encoded"]
    receipt = dict(alpha=1., fitted_query_nodes=127, unsupported_query_nodes=1,
                   closed_form_fits=1, optimizer_updates=0)
    final.verify_ridge_support(receipt, values, saved, 12)
    saved["coefficients"][-1, 0] = .01
    with pytest.raises(RuntimeError, match="UNSUPPORTED_RIDGE_QUERY"):
        final.verify_ridge_support(receipt, values, saved, 12)


def synthetic_ledger():
    scores = [.1] + [.11 + .001 * i for i in range(10)]
    history = [dict(epoch=i + 1, optimizer_updates=2 * (i + 1), train_query_labels=100,
                    train_query_mse_encoded=.2, shuffle_order_sha256=f"{i:064x}",
                    source_validation={"full": {"mae": s}}) for i, s in enumerate(scores)]
    attempt = dict(formal_fit_attempts=1, completed_epochs=11, optimizer_updates=22,
                   optimizer_step_attempts=22, skipped_empty_batches=0,
                   debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_retries=0)
    receipt = dict(attempt=copy.deepcopy(attempt), selected_epoch=1, completed_epochs=11,
                   source_validation={"full": {"mae": .1}})
    return receipt, history, attempt


def test_attempt_updates_and_patience_are_checked_without_training():
    receipt, history, attempt = synthetic_ledger()
    assert final.check_neural_ledger(receipt, history, attempt, 33)["optimizer_updates"] == 22
    bad = copy.deepcopy(attempt)
    bad["skipped_empty_batches"] = 1
    receipt["attempt"] = copy.deepcopy(bad)
    with pytest.raises(RuntimeError, match="ACCOUNTING"):
        final.check_neural_ledger(receipt, history, bad, 33)
    receipt, history, attempt = synthetic_ledger()
    receipt["selected_epoch"] = 2
    with pytest.raises(RuntimeError, match="CHECKPOINT"):
        final.check_neural_ledger(receipt, history, attempt, 33)


def test_shared_epoch_order_and_supervision_support_guard():
    records = []
    for task in final.TASKS:
        for seed in final.SEEDS:
            for arm in final.NEURAL_ARMS:
                _, history, _ = synthetic_ledger()
                records.append(dict(task=task, seed=seed, arm=arm, history=history))
    assert len(final.check_common_epoch_order(records)) == 8
    records[0]["history"][0]["shuffle_order_sha256"] = "different"
    with pytest.raises(RuntimeError, match="ORDER"):
        final.check_common_epoch_order(records)


def test_completion_barrier_refuses_partial_before_any_prediction_read(tmp_path):
    with pytest.raises(RuntimeError, match="MUST_COMPLETE"):
        final.completion_gate(tmp_path, "frozen")
    final.jwrite(tmp_path / "SOURCE_COMPLETION.json", dict(status="RUNNING"))
    with pytest.raises(RuntimeError, match="BARRIER"):
        final.completion_gate(tmp_path, "frozen")


def make_synthetic_complete_matrix(root):
    root = extended_path(root)
    public = root / "results/autonomous_research_20261020/baselines"
    private = root / ".cache/autonomous_research_20261020/baselines"
    source = root / "scripts/finalize_autonomous_capacity_baselines.py"
    source.parent.mkdir(parents=True)
    source.write_text("# explicitly synthetic frozen source fixture\n", encoding="utf-8")
    neural = [dict(unit_id=f"{task}__{arm}__seed{seed}", task=task, arm=arm, seed=seed)
              for task in final.TASKS for seed in final.SEEDS for arm in final.NEURAL_ARMS]
    lock = dict(status="FROZEN_READY_SOURCE_ONLY_CAPACITY_BASELINES", scope=final.SCOPE,
                arms=list(final.NEURAL_ARMS), seeds=list(final.SEEDS), ridge_alphas=list(final.ALPHAS),
                units=neural, inner_evaluations_allowed=0, outer_evaluations_allowed=0,
                tasks=[dict(name=t, train={"count": 33}, val={"count": 3}) for t in final.TASKS],
                query_positions=toy()["query_positions"].tolist(),
                source_code_sha256={source.relative_to(root).as_posix(): final.sha(source)},
                model_initialization={t: {a: {str(s): "synthetic-initial-state" for s in final.SEEDS}
                                          for a in final.NEURAL_ARMS} for t in final.TASKS},
                parameter_counts={a: {"tensor_elements": 1, "real_components": 1} for a in final.NEURAL_ARMS})
    lock_path = root / "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
    final.jwrite(lock_path, lock)
    lock_sha = final.sha(lock_path)
    units, bound, records = final.registered_units(lock), {}, []
    for unit in units:
        directory = private / unit["unit_id"]
        directory.mkdir(parents=True)
        values = toy()
        # This fixture never claims physical/architectural provenance. It only
        # supplies distinguishable arrays to exercise all 60 code paths.
        if unit["kind"] == "RIDGE":
            values["queries"][:, -1] = values["anchor_encoded"]
        grid = values["query_positions"]
        for i in range(3):
            values["prediction"][i, 100:] = np.interp(np.arange(100, 5000), grid, values["queries"][i]).astype(np.float32)
        summary, cells, _, _ = final.independent_metrics(values)
        prefix = "selected_source_val" if unit["kind"] == "NEURAL" else "source_val"
        dumped_npz(directory / f"{prefix}_predictions_labels_masks.npz", **values)
        final.jwrite(directory / f"{prefix}_metrics.json", dict(summary=summary, cells=cells))
        receipt = dict(status="COMPLETE", scope=final.SCOPE, lock_sha256=lock_sha,
                       **unit, source_validation=summary, inner_evaluations=0, outer_evaluations=0)
        if unit["kind"] == "NEURAL":
            _, history, attempt = synthetic_ledger()
            for i, row in enumerate(history):
                row["source_validation"] = copy.deepcopy(summary)
                row["source_validation"]["full"]["mae"] += i * .001
            final.jwrite(directory / "history.json", history)
            final.jwrite(directory / "attempt.json", attempt)
            final.jwrite(directory / "replay.json", dict(status="PASS", max_query_absolute_difference=0,
                checkpoint_state_sha256="synthetic-selected", source_validation=summary))
            # Deliberately not torch serialization: a finalizer that tries to
            # load or forward these bytes must fail this synthetic test.
            (directory / "selected.pt").write_bytes(b"artificial-not-a-torch-checkpoint")
            (directory / "last.pt").write_bytes(b"artificial-not-a-torch-checkpoint-last")
            receipt.update(selected_epoch=1, completed_epochs=11, attempt=attempt,
                           initial_state_sha256="synthetic-initial-state", selected_state_sha256="synthetic-selected",
                           trainable_parameters=1, trainable_real_degrees=1, checkpoint_replay_max_query_difference=0)
        elif unit["kind"] == "RIDGE":
            support = np.full(128, 33, dtype=np.int64)
            support[-1] = 0
            dumped_npz(directory / "selected_ridge.npz", coefficients=np.zeros((128, 101)),
                       query_train_support=support, query_positions=grid, alpha=np.asarray(unit["alpha"]))
            final.jwrite(directory / "replay.json", dict(status="PASS", max_query_absolute_difference=0))
            receipt.update(fitted_query_nodes=127, unsupported_query_nodes=1, closed_form_fits=1, optimizer_updates=0)
        else:
            receipt.update(global_fits=0, optimizer_updates=0)
        receipt["private_artifact_sha256"] = {p.name: final.sha(p) for p in directory.iterdir() if p.is_file()}
        receipt_path = public / unit["unit_id"] / "source_receipt.json"
        final.jwrite(receipt_path, receipt)
        bound[unit["unit_id"]] = final.sha(receipt_path)
        records.append(dict(**unit, summary=summary))
    selected = final.select_ridge(records)
    final.jwrite(public / "RIDGE_SELECTION.json", dict(lock_sha256=lock_sha, total_closed_form_search_fits=20,
        selected={task: dict(alpha=r["alpha"], unit_id=r["unit_id"], source_validation=r["summary"])
                  for task, r in selected.items()}))
    overall, _, _ = final.aggregate_records(records, selected)
    final.csvwrite(public / "SOURCE_BASELINE_SUMMARY.csv", [
        dict(arm=r["arm"], tasks=4, source_units=r["source_units"],
             **{m: r[m] for m in ("mae", "rmse", "mape", "bias", "level_mse", "residual_mse", "negative_prediction_fraction")})
        for r in overall if r["horizon"] == "full"])
    final.jwrite(public / "SOURCE_COMPLETION.json", dict(status="COMPLETE_SOURCE_ONLY_STOP", scope=final.SCOPE,
        lock_sha256=lock_sha, neural_fits=32, closed_form_fits=20, functional_evaluations=8,
        inner_evaluations=0, outer_evaluations=0, source_receipt_sha256=bound,
        summary_sha256=final.sha(public / "SOURCE_BASELINE_SUMMARY.csv")))
    return public, private, records


def test_full_artificial_sixty_unit_recomputation_no_torch_forward_or_fits(tmp_path):
    public, private, _ = make_synthetic_complete_matrix(tmp_path)
    final.finalize(extended_path(tmp_path))
    report = final.read(public / "RECOMPUTATION.json")
    accounting = final.read(public / "EXECUTION_ACCOUNTING.json")
    assert report["status"] == "PASS"
    assert report["validation_predictions_recomputed"] == 60
    assert report["predictor_fits"] == report["model_forward_calls"] == report["optimizer_updates"] == 0
    assert accounting["completed_neural_fits"] == accounting["formal_neural_attempts"] == 32
    assert accounting["completed_closed_form_fits"] == 20
    assert accounting["completed_functional_evaluations"] == 8
    assert accounting["neural_optimizer_updates"] == 32 * 22  # Synthetic ledger, not real updates.
    assert len(accounting["common_epoch_order_checks"]) == 8
    assert (private / "INDEPENDENT_PER_BATTERY_METRICS.csv").is_file()
    for path in public.glob("INDEPENDENT_*.csv"):
        assert "artificial-cell-" not in path.read_text()
        assert "battery_id" not in next(csv.reader(io.StringIO(path.read_text())))
    chosen = final.read(public / "INDEPENDENT_RIDGE_SELECTION.json")
    assert all(r["alpha"] == 1e-4 for r in chosen["selected"].values())
    with (public / "INDEPENDENT_SUMMARY.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    deterministic = [r for r in rows if r["arm"] == "RIDGE"]
    assert all(int(r["source_units"]) == 4 and int(r["independent_seed_count"]) == 0 for r in deterministic)


def test_completed_artifact_tamper_stops_finalization(tmp_path):
    public, private, _ = make_synthetic_complete_matrix(tmp_path)
    first = private / f"{final.TASKS[0]}__BS_MLP__seed42"
    (first / "selected.pt").write_bytes(b"changed-after-receipt")
    with pytest.raises(RuntimeError, match="ARTIFACT_HASH"):
        final.finalize(extended_path(tmp_path))
