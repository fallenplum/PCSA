"""Pure synthetic acceptance for nine-model statistics and receipt routing."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from scripts.viq10lodo_extension import common as c
from scripts.viq10lodo_extension import independent_review as independent
from scripts.viq10lodo_extension import report


def rows():
    output = []
    for fold_index, fold in enumerate(c.FOLDS):
        for cell in range(1 + fold_index % 3):
            for seed_index, seed in enumerate(c.SEEDS):
                for arm_index, arm in enumerate(report.ARMS):
                    for window in independent.WINDOWS:
                        value = fold_index + cell * .2 + seed_index * .3 + arm_index
                        output.append(dict(
                            arm=arm, fold=fold, battery_id=f"synthetic_{fold}_{cell}", seed=seed,
                            window=window, support_group="all", points=100,
                            MAPE=value, MAE=value / 100, RMSE=value / 80,
                            signed_bias=value / 200, level_MSE=value**2 / 40000,
                            centered_MSE=value**2 / 40000))
    return output


def units(arms):
    return [dict(name=f"synthetic_{arm}_{fold}_{seed}", arm=arm, fold=fold, seed=seed,
                 action="new_train") for arm in arms for fold in c.FOLDS for seed in c.SEEDS]


def manifests():
    support = dict(status="SOURCE_QUERY_AND_ANCHOR_SUPPORT_AUDITED", rows=[
        dict(fold=fold, role="train", query_record=int(query), supervised_batteries=0 if index > 80 else 2)
        for fold in c.FOLDS for index, query in enumerate(c.QUERY)])
    data = dict(status="ALL_TEN_SOURCE_DATA_PREPARED", fold_rows=[
        dict(fold=fold, source_train=3) for fold in c.FOLDS])
    return support, data


def test_nine_model_matrix_routes_origins_and_preserves_unit_identity():
    original, extension = units(c.base.ARMS), units(c.ARMS)
    for unit in original[:16]:
        unit["action"] = "reuse"
    with patch.object(c.base, "units", return_value=original), patch.object(c, "units", return_value=extension):
        bindings = independent.combined_units()
    assert len(bindings) == 180
    assert sum(row["unit_origin"] == "base" for row in bindings) == 100
    assert sum(row["unit_origin"] == "extension" for row in bindings) == 80
    assert bindings[0]["unit"] is original[0]
    assert bindings[-1]["unit"] is extension[-1]
    with patch.object(c.base, "units", return_value=original), patch.object(c, "units", return_value=extension[:-1]):
        with pytest.raises(RuntimeError, match="180_NINE_MODEL"):
            independent.combined_units()


def test_seeds_are_averaged_per_battery_before_equal_domain_statistics():
    averaged = report.seed_average(rows())
    assert len(averaged) * 2 == len(rows())
    table = report.summarize(averaged)
    candidate = next(row for row in table if row["arm"] == report.CANDIDATE and row["window"] == "full")
    expected_domains = [index + .2 * np.mean(np.arange(1 + index % 3)) + .15 for index in range(10)]
    assert candidate["domain_equal"]["MAPE"] == pytest.approx(np.mean(expected_domains))
    assert candidate["domain_equal"]["MAPE"] != pytest.approx(candidate["battery_equal"]["MAPE"])
    with pytest.raises(ValueError, match="TWO_SEEDS"):
        report.seed_average(rows()[:-1])


def test_bootstrap_has_eight_fixed_comparisons_and_bonferroni8_quantiles():
    result = report.paired_bootstrap(report.seed_average(rows()))
    assert result["repeats"] == 10000 and result["seed"] == 20261107
    assert result["primary_family_size"] == 8
    assert result["corrected_quantiles"] == [0.003125, 0.996875]
    assert len(result["comparisons"]) == 8
    for index, comparison in enumerate(result["comparisons"]):
        expected = index + 1
        risk = comparison["risks"]["MAPE"]
        assert risk["baseline_minus_SR111"] == pytest.approx(expected)
        np.testing.assert_allclose(risk["interval95"], [expected, expected])
        np.testing.assert_allclose(risk["interval99_375_Bonferroni8"], [expected, expected])
        assert "interval98_75_Bonferroni4" not in risk
    incomplete = [row for row in report.seed_average(rows()) if row["arm"] != report.ARMS[-1]]
    with pytest.raises(ValueError, match="NINE_MODELS"):
        report.paired_bootstrap(incomplete, repeats=10)


def test_pairs_win_loss_tie_fractions_near_far_and_ten_domain_deletions():
    averaged = report.seed_average(rows())
    counts, private = report.paired_improvements(averaged)
    assert len(counts) == 8 * 11
    assert all(row["improved_fraction"] == 1 and row["worsened_fraction"] == row["tied_fraction"] == 0
               for row in counts)
    near_far, private_near_far = report.near_far_tradeoffs(private)
    assert len(near_far) == 8 * 11
    assert all(row["categories"] == {"near_gain_far_gain": row["paired_cells"]} for row in near_far)
    assert any("battery_id" in row for row in private_near_far)
    deletions = report.leave_one_domain(averaged)
    assert len(deletions) == 10
    assert all(row["remaining_domains"] == 9 and len(row["comparisons"]) == 8 for row in deletions)


def test_source_manifest_support_is_reused_and_missing_query_fails():
    support_document, data_document = manifests()
    support = independent.support_from_manifests(support_document, data_document)
    assert len(support) == 10
    assert all(value["source_cells"] == 3 and len(value["query_counts"]) == 128 for value in support.values())
    assert support[c.FOLDS[0]]["unsupported_query_records"] == c.QUERY[81:].tolist()
    support_document["rows"].pop()
    with pytest.raises(RuntimeError, match="SOURCE_QUERY_SUPPORT"):
        independent.support_from_manifests(support_document, data_document)


def test_supervision_stencil_partition_preserves_all_dense_points():
    query = np.zeros((2, 128), np.float64)
    mask = np.zeros((2, 5000), bool)
    mask[:, 100:] = True
    archive = dict(queries=query, prediction=independent.independent_dense(query, c.QUERY),
                   query_records=c.QUERY, target_encoded=np.zeros((2, 5000), np.float32),
                   score_mask=mask, ids=np.asarray(["synthetic_a", "synthetic_b"]),
                   domains=np.asarray(["HUST", "HUST"]))
    support = np.zeros(128, bool)
    support[:2] = True
    stencil = independent.supervised_stencil(support)
    assert stencil[c.QUERY[1] - 1] and not stencil[c.QUERY[1]]
    array_rows = independent.array_rows(archive, query_support=support)
    for battery in archive["ids"]:
        full = [row for row in array_rows if row["battery_id"] == battery and row["window"] == "full"]
        assert next(row["points"] for row in full if row["support_group"] == "all") == sum(
            row["points"] for row in full if row["support_group"] != "all")


def test_unsealed_run_stops_before_any_array_read():
    with patch.object(c.base, "verify_lock", return_value={}), patch.object(c, "verify_lock", return_value={}), \
         patch.object(c, "verify_source_seal", side_effect=RuntimeError("synthetic_unsealed")), \
         patch.object(np, "load") as load:
        with pytest.raises(RuntimeError, match="unsealed"):
            independent.run()
        load.assert_not_called()


def test_incomplete_receipt_preflight_stops_before_any_array_read():
    common = SimpleNamespace(PUBLIC=MagicMock(), REPORT=MagicMock(),
                             sha=lambda path: "synthetic_hash", read=MagicMock())
    (common.PUBLIC / "evaluation_receipts" / "synthetic_absent.json").exists.return_value = False
    unit = dict(name="synthetic_absent", arm=report.CANDIDATE, fold=c.FOLDS[0], seed=c.SEEDS[0], action="reuse")
    with patch.object(c.base, "verify_lock", return_value={}), patch.object(c, "verify_lock", return_value={}), \
         patch.object(c.base, "verify_source_seal", return_value={}), patch.object(c, "verify_source_seal", return_value={}), \
         patch.object(independent, "combined_units", return_value=[dict(unit_origin="base", unit=unit)]), \
         patch.object(independent, "origin_common", return_value=common), patch.object(np, "load") as load:
        with pytest.raises(RuntimeError, match="EVALUATION_INCOMPLETE"):
            independent.run()
        load.assert_not_called()


def test_execution_costs_route_base_reuse_and_extension_new_receipts():
    base = SimpleNamespace(PUBLIC=Path("synthetic_base"),
                           base_binding=lambda unit: {"fit_receipt_path": Path("synthetic_reuse")},
                           read=MagicMock(return_value=dict(status="COMPLETE", selected_update=7, optimizer_updates=9)))
    extension = SimpleNamespace(PUBLIC=Path("synthetic_extension"),
                                read=MagicMock(return_value=dict(status="COMPLETE", selected_update=8, successful_updates=10)))
    receipts = [dict(unit=dict(name="synthetic_reuse", arm=report.CANDIDATE, fold=c.FOLDS[0], seed=3407,
                               action="reuse"), unit_origin="base", parameters=100),
                dict(unit=dict(name="synthetic_new", arm=c.ARMS[0], fold=c.FOLDS[0], seed=3407,
                               action="new_train"), unit_origin="extension", parameters=200)]
    with patch.object(independent, "origin_common", side_effect=lambda origin: base if origin == "base" else extension):
        costs = report.execution_costs(receipts)
    base.read.assert_called_once_with(Path("synthetic_reuse"))
    extension.read.assert_called_once_with(Path("synthetic_extension/fits/synthetic_new.json"))
    assert [row["successful_updates"] for row in costs] == [9, 10]
    assert [row["reused"] for row in costs] == [True, False]


def test_generate_schema_has_180_units_and_no_private_battery_ids():
    bootstrap = dict(statistics=dict(battery_bootstrap=dict(replicates=10000, random_seed=20261107)))
    with patch.object(c, "read", return_value=bootstrap), patch.object(c, "write"), \
         patch.multiple(c, PRIVATE=MagicMock(), PUBLIC=MagicMock(), REPORT=MagicMock()), \
         patch.object(report, "historical_reference", return_value=dict(units=100)), \
         patch.object(independent, "run", return_value=({}, rows(), [])), \
         patch.object(report, "execution_costs", return_value=[]), patch.object(report, "render", return_value="synthetic"):
        summary = report.generate()
    assert summary["training_scope"]["total_units"] == 180
    assert summary["training_scope"]["new_units"] == 164
    assert summary["training_scope"]["reused_units"] == 16
    assert len(summary["arms"]) == 9 and summary["main_candidate"] == "SR-111"
    assert summary["historical_100_subset"]["units"] == 100
    assert "synthetic_HUST_" not in json.dumps(summary)
    with patch.object(c, "read", return_value=dict(statistics=dict(battery_bootstrap=dict(replicates=100, random_seed=7)))):
        with pytest.raises(ValueError, match="10000_REPEATS_20261107"):
            report.generate()


def test_render_keeps_negative_results_and_task_adaptation_boundaries():
    raw = rows()
    averaged = report.seed_average(raw)
    counts, private = report.paired_improvements(averaged)
    near_far, _ = report.near_far_tradeoffs(private)
    bootstrap = report.paired_bootstrap(averaged, repeats=20)
    bootstrap["comparisons"][0]["risks"]["MAPE"] = dict(
        baseline_minus_SR111=-.5, interval95=[-.9, -.1], interval99_375_Bonferroni8=[-1., 0.])
    support = independent.support_from_manifests(*manifests())
    summary = dict(risk_tables=report.summarize(raw) + report.summarize(averaged), bootstrap=bootstrap,
                   near_far=near_far, cell_improvement_counts=counts, leave_one_domain=report.leave_one_domain(averaged),
                   independent_review=dict(source_query_support=support, evaluation_units=180,
                                           metric_numbers_compared=100, maximum_absolute_metric_difference=0.))
    text = report.render(summary)
    assert "-0.500000" in text and "99.375%" in text
    assert "180单元" in text and "Eq3" in text and "scalar-life" in text
    assert "历史研发曝光" in text and "microbatch1" in text and "scratch任务适配预算" in text
    assert "synthetic_HUST" not in text
    assert "98.75%" not in text


def test_receipt_preflight_authenticates_selected_source_checkpoint():
    unit = dict(name="synthetic_new", arm=c.ARMS[0], fold=c.FOLDS[0], seed=c.SEEDS[0], action="new_train")
    fit = dict(status="COMPLETE", selected_checkpoint_sha256="selected_source_hash", selected_update=7)
    receipt = dict(status="COMPLETE", unit=unit, lock_sha256="synthetic_hash",
                   source_selection_seal_sha256="synthetic_hash", target_used_for_selection=False,
                   new_optimizer_updates=0, selected_checkpoint_sha256="selected_source_hash",
                   selected_update=7, parameters=100)
    common = SimpleNamespace(PUBLIC=Path("synthetic_extension/public"), REPORT=Path("synthetic_extension/report"),
                             sha=lambda path: "synthetic_hash",
                             read=lambda path: fit if "fits" in path.parts else receipt)
    binding = dict(unit_origin="extension", unit=unit)
    with patch.object(independent, "origin_common", return_value=common), patch.object(Path, "exists", return_value=True):
        authenticated, _ = independent.authenticated_receipts([binding])
        assert authenticated[0]["unit"] is unit
        receipt["selected_checkpoint_sha256"] = "changed_hash"
        with pytest.raises(RuntimeError, match="SELECTED_SOURCE_RECEIPT"):
            independent.authenticated_receipts([binding])
