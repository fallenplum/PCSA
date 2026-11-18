"""Independently replay every OFF table from arrays with no model/scorer imports."""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TAG = "sr111_physical_value_v3"
OLD_TAG = "sr111_physical_view_v1"
PARENT_TAG = "sr111_fusion_attribution_v2"
FOLDS = {"MATR": 103, "HUST": 44, "MICH": 30, "ISU_ILCC": 142}
SEEDS = (11, 22, 33)
ARMS = ("F_MASK", "F_VIQ", "F_phys")
WINDOWS = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
           "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
METRICS = ("MAPE", "MAE", "RMSE", "signed_bias", "anchor_error", "anchor_MAE", "anchor_MSE",
           "change_MAE", "change_RMSE", "change_signed_bias", "change_MSE", "MSE_cross_term", "trajectory_MSE")
IDENTITY_FIELDS = ("ids", "domains", "target_encoded", "score_mask", "anchor_label_encoded",
                   "anchor_capacity_state", "query_records")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def arrays(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def same(first, second, fields):
    for field in fields:
        a, b = first[field], second[field]
        assert a.dtype == b.dtype and a.shape == b.shape, field
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), field


def native(values):
    return (np.float32(.8) + np.float32(.2) * np.asarray(values, dtype=np.float32)).astype(np.float64)


def risks(prediction, identity, window):
    first, last = WINDOWS[window]
    span = slice(first - 1, last)
    truth = native(identity["target_encoded"])
    predicted = native(prediction["prediction"])
    assert np.isfinite(predicted).all()
    support = identity["score_mask"][:, span] & (truth[:, span] > .01)
    counts = support.sum(1)
    result = np.full((len(counts), len(METRICS)), np.nan, dtype=np.float64)
    anchor = native(prediction["anchor"]).reshape(-1)
    anchor_truth = native(identity["anchor_label_encoded"]).reshape(-1)
    for index in np.flatnonzero(counts):
        valid = support[index]
        target = truth[index, span][valid]
        error = predicted[index, span][valid] - target
        assert np.isfinite(error).all() and np.isfinite(target).all()
        result[index, :4] = (100 * np.mean(np.abs(error) / target), np.mean(np.abs(error)),
                             np.sqrt(np.mean(error ** 2)), np.mean(error))
        if identity["anchor_capacity_state"][index] == 1 and np.isfinite(anchor[index]) and np.isfinite(anchor_truth[index]):
            ea = anchor[index] - anchor_truth[index]
            delta = error - ea
            delta_mse, delta_bias = np.mean(delta ** 2), np.mean(delta)
            trajectory = np.mean(error ** 2)
            result[index, 4:] = (ea, abs(ea), ea ** 2, np.mean(np.abs(delta)), np.sqrt(delta_mse),
                                delta_bias, delta_mse, 2 * ea * delta_bias, trajectory)
            assert math.isclose(trajectory, ea ** 2 + delta_mse + 2 * ea * delta_bias,
                                rel_tol=1e-10, abs_tol=1e-12)
    return counts, result


def audit(root, old_root, parent_root):
    started = time.perf_counter()
    public = root / "results" / TAG
    report = root / "research" / TAG
    receipt_path = report / "FROZEN_RESIDUAL_OFF_RECEIPT.json"
    receipt = read(receipt_path)
    assert receipt["status"] == "COMPLETE" and receipt["optimizer_updates"] == 0
    assert receipt["new_model_level_tasks"] == 24 and receipt["reused_old_F_OFF_tasks"] == 12
    assert receipt["new_unique_prediction_microbatches"] == 246
    specification = read(root / "configs" / TAG / "SPEC.json")
    homes = {TAG: root, OLD_TAG: old_root, PARENT_TAG: parent_root}
    seals, seal_hashes = {}, {}
    for tag, home in homes.items():
        folder = home / "research" / tag
        if tag == OLD_TAG:
            folder /= "report"
        path = folder / "SOURCE_SELECTIONS_SEALED.json"
        seals[tag], seal_hashes[tag] = read(path), sha(path)
    assert seals[TAG]["status"] == "ALL_24_SOURCE_SELECTIONS_SEALED"
    assert seal_hashes[TAG] == receipt["source_seal_sha256"]
    assert seal_hashes[OLD_TAG] == specification["original_seal_sha256"]
    assert seal_hashes[PARENT_TAG] == specification["parent_F0_seal_sha256"]
    assert len(seals[TAG]["fit_receipt_sha256"]) == 24
    registered = read(root / "configs" / TAG / "UNITS.json")
    assert {(row["arm"], row["fold"], row["seed"]) for row in registered} == set(product(ARMS[:2], FOLDS, SEEDS))
    for filename, digest in receipt["public_sha256"].items():
        assert sha(public / filename) == digest, filename
    old_receipt_path = parent_root / "research" / PARENT_TAG / "report" / "FROZEN_F_PATH_INTERVENTIONS_RECEIPT.json"
    old_receipt = read(old_receipt_path)
    assert old_receipt["status"] == "COMPLETE" and old_receipt["optimizer_updates"] == 0
    assert old_receipt["previous_source_seal_sha256"] == seal_hashes[OLD_TAG]
    assert sha(parent_root / "results" / PARENT_TAG / "FROZEN_F_PATH_INTERVENTIONS.csv") == old_receipt["native_metric_summary_sha256"]
    assert sha(parent_root / "results" / PARENT_TAG / "FROZEN_F_PATH_INTERVENTION_COSTS.csv") == old_receipt["per_task_cost_sha256"]
    reuse = {(row["domain"], row["seed"]): row for row in receipt["old_F_OFF_reuse"]}
    assert set(reuse) == set(product(FOLDS, SEEDS))
    normal_cache, identities, certified_units, packs = {}, {}, {}, {}

    def normal(tag, name):
        if (tag, name) in normal_cache:
            return normal_cache[tag, name]
        home = homes[tag]
        fit_path = home / "results" / tag / "fits" / (name + ".json")
        eval_path = home / "results" / tag / "evaluation_receipts" / (name + ".json")
        fit, evaluation = read(fit_path), read(eval_path)
        assert fit["status"] == evaluation["status"] == "COMPLETE"
        assert fit["unit"]["name"] == evaluation["unit"]["name"] == name
        assert sha(fit_path) == seals[tag]["fit_receipt_sha256"][name]
        assert fit["selected_checkpoint_sha256"] == evaluation["selected_checkpoint_sha256"]
        assert evaluation["source_seal_sha256"] == seal_hashes[tag]
        path = home / ".cache" / tag / "evaluations" / name / "target.npz"
        digest = sha(path)
        assert evaluation["roles"]["target"]["archive_sha256"] == digest
        source = arrays(path)
        identity = dict(source_seal_sha256=seal_hashes[tag], receipt_sha256=sha(eval_path),
                        archive_sha256=digest, selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                        selected_update=fit["selected_update"])
        normal_cache[tag, name] = source, identity
        return source, identity

    counts, values = {}, {}
    forward_totals = dict(attempted_forward_calls=0, recorded_forward_completions=0,
                          recorded_forward_errors=0, unresolved_forward_events=0, unique_prediction_microbatches=0)
    for fold, seed in product(FOLDS, SEEDS):
        control, control_identity = normal(PARENT_TAG, f"{fold}_F0_seed{seed}")
        if fold in identities:
            same(control, identities[fold], IDENTITY_FIELDS)
        identities[fold] = {key: control[key] for key in IDENTITY_FIELDS}
        assert len(control["ids"]) == len(set(control["ids"])) == FOLDS[fold]
        assert set(control["domains"].astype(str)) == {fold}
        assert control["score_mask"].dtype == np.bool_
        for arm in ARMS:
            tag, original_arm = (OLD_TAG, "F") if arm == "F_phys" else (TAG, arm)
            name = f"{fold}_{original_arm}_seed{seed}"
            current, current_identity = normal(tag, name)
            same(current, control, IDENTITY_FIELDS)
            if arm == "F_phys":
                folder = parent_root / ".cache" / PARENT_TAG / "interventions" / name / "all_physical_zero"
            else:
                folder = root / ".cache" / TAG / "residual_off" / name
            complete_path = folder / "COMPLETE.json"
            complete = read(complete_path)
            assert complete["status"] == "COMPLETE" and complete["optimizer_updates"] == 0
            for filename, digest in complete["sha256"].items():
                assert sha(folder / filename) == digest
            off_path = folder / "predictions.npz"
            disabled = arrays(off_path)
            if arm == "F_phys":
                binding = complete["identity"]
                assert reuse[fold, seed]["OFF_receipt_sha256"] == sha(complete_path)
                assert reuse[fold, seed]["normal"] == current_identity and reuse[fold, seed]["new_forward_calls"] == 0
                assert binding["original_prediction_sha256"] == current_identity["archive_sha256"]
                assert binding["original_receipt_sha256"] == current_identity["receipt_sha256"]
                assert binding["selected_checkpoint_sha256"] == current_identity["selected_checkpoint_sha256"]
                assert binding["unit"]["name"] == name and binding["intervention"] == "all_physical_zero"
                same(disabled, current, ("ids", "domains"))
                if fold not in packs:
                    packs[fold] = sha(old_root / ".cache" / OLD_TAG / "data" / fold / "test.npz")
                assert binding["target_pack_sha256"] == packs[fold]
            else:
                binding = complete["identity"]
                assert binding["source_seal_sha256"] == seal_hashes[TAG]
                assert binding["normal"] == current_identity and binding["F0"] == control_identity
                assert binding["intervention"] == "whole_adapter_E_equals_zero" and binding["unit"]["name"] == name
                assert complete["model_state_unchanged"] is True
                same(disabled, current, IDENTITY_FIELDS)
                for key in forward_totals:
                    forward_totals[key] += complete[key]
            dense = np.stack([np.interp(np.arange(1, 5001), current["query_records"], row)
                              for row in disabled["queries"]])
            assert np.array_equal(dense, disabled["prediction"])
            certified_units[name] = dict(normal=current_identity, OFF_receipt_sha256=sha(complete_path),
                                         OFF_archive_sha256=sha(off_path), old_OFF_reused=arm == "F_phys")
            for window in WINDOWS:
                blocks = [risks(prediction, current, window) for prediction in (current, disabled, control)]
                assert all(np.array_equal(blocks[0][0], block[0]) for block in blocks)
                key = arm, seed, fold, window
                counts[key] = blocks[0][0]
                values[key] = np.stack([block[1] for block in blocks], axis=1)
    assert len(certified_units) == 36 and len(normal_cache) == 48
    assert forward_totals == {"attempted_forward_calls": 246, "recorded_forward_completions": 246,
                              "recorded_forward_errors": 0, "unresolved_forward_events": 0,
                              "unique_prediction_microbatches": 246}
    for key in ("attempted_forward_calls", "recorded_forward_completions", "recorded_forward_errors", "unresolved_forward_events"):
        assert forward_totals[key] == receipt[key]
    maximum = {}
    na_rows = {}

    def check(expected, serialized, group):
        if expected is None:
            assert serialized == "", (group, serialized)
            return
        observed = float(serialized)
        maximum[group] = max(maximum.get(group, 0.), abs(expected - observed))
        assert math.isclose(expected, observed, rel_tol=1e-11, abs_tol=1e-13), (group, expected, observed)

    def block(arm, seed, fold, window, subset):
        chosen_seeds = SEEDS if seed == "seed_mean" else (int(seed),)
        support = counts[arm, chosen_seeds[0], fold, window]
        data = []
        for chosen in chosen_seeds:
            assert np.array_equal(counts[arm, chosen, fold, window], support)
            present = values[arm, chosen, fold, window]
            if data:
                assert np.array_equal(np.isfinite(data[0]), np.isfinite(present))
            data.append(present)
        # Risks are averaged across paired fitted seeds before population reduction.
        averaged = np.mean(np.stack(data), axis=0)
        selected = np.ones(len(support), dtype=bool)
        if subset != "all_registered":
            horizon = {"same_cell_near_far1000": "far1000", "same_cell_near_tail": "tail"}[subset]
            for chosen in chosen_seeds:
                selected &= (counts[arm, chosen, fold, "near"] > 0) & (counts[arm, chosen, fold, horizon] > 0)
        return support[selected], averaged[selected]

    for filename, expected_size in (("FROZEN_RESIDUAL_OFF.csv", 9360), ("FROZEN_RESIDUAL_OFF_SAME_CELL.csv", 6240)):
        table = csv_rows(public / filename)
        assert len(table) == expected_size
        contexts = [("all_registered", window) for window in WINDOWS] if filename == "FROZEN_RESIDUAL_OFF.csv" else [
            ("same_cell_near_" + future, window) for future in ("far1000", "tail") for window in ("near", future)]
        expected_keys = {(arm, str(seed), domain, window, subset, metric, aggregation)
                         for arm, seed, domain, (subset, window), metric, aggregation in product(
                             ARMS, (*SEEDS, "seed_mean"), (*FOLDS, "ALL_FOUR_DOMAINS"), contexts,
                             METRICS, ("cell_equal", "domain_equal"))}
        observed_keys = set()
        missing = 0
        for row in table:
            arm, seed, domain, window, subset, metric, aggregation = (
                row[k] for k in ("arm", "seed", "domain", "window", "subset", "metric", "aggregation"))
            key = arm, seed, domain, window, subset, metric, aggregation
            assert key not in observed_keys and key in expected_keys
            observed_keys.add(key)
            index = METRICS.index(metric)
            selected_folds = FOLDS if domain == "ALL_FOUR_DOMAINS" else (domain,)
            registered_cells = supported_cells = points = 0
            means, cell_values = [], []
            for fold in selected_folds:
                support, data = block(arm, seed, fold, window, subset)
                registered_cells += len(support)
                valid = (support > 0) & np.isfinite(data[:, 0, index])
                assert np.array_equal(valid, (support > 0) & np.isfinite(data[:, 1, index]))
                assert np.array_equal(valid, (support > 0) & np.isfinite(data[:, 2, index]))
                supported_cells += int(valid.sum())
                points += int(support[valid].sum())
                if valid.any():
                    selected = data[valid, :, index]
                    means.append(selected.mean(0))
                    cell_values.append(selected)
            supported_domains = len(means)
            assert (registered_cells, supported_cells, points, supported_domains) == tuple(
                int(row[k]) for k in ("registered_cells", "cells", "points", "supported_domains"))
            unavailable = (supported_cells == 0 or (aggregation == "domain_equal"
                           and domain == "ALL_FOUR_DOMAINS" and supported_domains < 4))
            if unavailable:
                expected = [None] * 7
                missing += 1
            else:
                normal_risk, off_risk, control_risk = (np.mean(means, axis=0)
                    if aggregation == "domain_equal" and domain == "ALL_FOUR_DOMAINS"
                    else np.concatenate(cell_values).mean(0))
                left, right, total = off_risk - normal_risk, control_risk - off_risk, control_risk - normal_risk
                expected = [normal_risk, off_risk, control_risk, left, right, total, abs(left + right - total)]
            for column, value in zip(("normal", "OFF", "F0", "OFF_minus_normal", "F0_minus_OFF",
                                      "F0_minus_normal", "additive_identity_error"), expected):
                check(value, row[column], filename + "/" + column)
        assert observed_keys == expected_keys
        na_rows[filename] = missing
    return dict(status="PASS", implementation_sha256=sha(Path(__file__)),
                input_OFF_receipt_sha256=sha(receipt_path), source_seal_sha256=seal_hashes,
                registered_new_OFF_tasks=24, authenticated_old_OFF_tasks_reused=12,
                authenticated_normal_prediction_archives=36, authenticated_F0_prediction_archives=12,
                units=certified_units, target_cells_per_seed=319, legal_anchor_cells_per_seed=307,
                independently_recomputed_summary_rows=9360, independently_recomputed_same_cell_rows=6240,
                NA_metric_rows_retained=na_rows, verified_forward_accounting=forward_totals,
                verified_tables={name: receipt["public_sha256"][name] for name in (
                    "FROZEN_RESIDUAL_OFF.csv", "FROZEN_RESIDUAL_OFF_SAME_CELL.csv")},
                maximum_absolute_difference=maximum, registered_absolute_tolerance=1e-13,
                registered_relative_tolerance=1e-11, identical_new_OFF_labels_masks_anchors_queries=True,
                old_OFF_identity_boundary="old archives store IDs/domains/predictions/queries/anchor; labels/masks/query grid bind to authenticated original normal archive and original target-pack SHA",
                mean_cell_RMSE_verified=True, seed_mean_before_population_reduction_verified=True,
                unsupported_registered_domain_macro_preserved_as_NA=True,
                no_original_or_new_scoring_functions_imported=True, additional_model_forwards=0,
                additional_optimizer_constructions=0, additional_optimizer_updates=0,
                wall_seconds=time.perf_counter() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--old-root", type=Path, default=ROOT.with_name("_sr111_physical_observable_record100_v1"))
    parser.add_argument("--parent-root", type=Path, default=ROOT.with_name("_sr111_fusion_attribution_record100_v2"))
    options = parser.parse_args()
    result = audit(options.root.resolve(), options.old_root.resolve(), options.parent_root.resolve())
    destination = options.root / "research" / TAG / "OFF_ARRAY_RECALCULATION.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(result["status"], result["independently_recomputed_summary_rows"],
          result["independently_recomputed_same_cell_rows"], max(result["maximum_absolute_difference"].values()), flush=True)
