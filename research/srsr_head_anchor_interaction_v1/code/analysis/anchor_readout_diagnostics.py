"""Offline removal of the fitted new model's additive anchor readout.

This program opens saved arrays and authenticated metadata only. It performs
no neural forward, training, routing, threshold fitting, or baseline ranking.
Source-validation cell-context pairs remain separated by evaluation fold.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import score_interactions as score


ARMS = ("SR111-AnchorRaw", "SR111-AnchorDeep")
STAGE = "viq_only_10lodo_srsr_head_anchor_v1"
READOUTS = ("original", "anchor_readout_removed")
RISK_VALUES = ("MAPE", "MAE", "RMSE", "bias", "mse", "level_mse", "centered_mse")
ANCHOR_VALUES = ("anchor_MAE", "anchor_MSE", "anchor_bias")
DELTA_VALUES = ("delta_effective", "delta_absolute", "delta_squared", "delta_linear", "delta_roundoff")
IDENTITY = ("role", "model", "evaluation_fold", "domain", "id")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_saved_arrays(path, role, evaluation_fold, expected_ids=None):
    require(role in ("target", "source") and evaluation_fold in score.DOMAINS, "REGISTERED_ROLE_FOLD_REQUIRED")
    fields = ("prediction", "queries", "query_records", "target_encoded", "score_mask", "ids", "domains",
              "scaler_sha256", "learned_anchor", "anchor_base_encoded", "anchor_delta_encoded",
              "anchor_label_encoded", "anchor_capacity_state")
    with np.load(path, allow_pickle=False) as archive:
        require(all(key in archive.files for key in fields), "ANCHOR_COMPONENT_ARCHIVE_FIELDS_REQUIRED")
        arrays = {key: np.asarray(archive[key]) for key in fields}
    ids, domains = arrays["ids"].astype(str), arrays["domains"].astype(str)
    require(len(ids) > 0 and len(set(ids)) == len(ids), "UNIQUE_NONEMPTY_ARCHIVE_IDENTITIES_REQUIRED")
    require(set(domains) <= set(score.DOMAINS), "REGISTERED_ORIGINAL_DOMAINS_REQUIRED")
    require(domains.shape == ids.shape, "DOMAIN_GEOMETRY_CHANGED")
    if role == "target":
        require(set(domains) == {evaluation_fold}, "TARGET_FOLD_DOMAIN_CHANGED")
        require(expected_ids is not None and sorted(ids.tolist()) == sorted(expected_ids), "TARGET_COHORT_CHANGED")
    else:
        require(evaluation_fold not in set(domains), "HELDOUT_DOMAIN_PRESENT_IN_SOURCE_VALIDATION")
    order = np.argsort(ids)
    ids, domains = ids[order], domains[order]
    dense = np.asarray(arrays["prediction"], dtype=np.float64)[order]
    target_encoded, mask = arrays["target_encoded"][order], arrays["score_mask"][order]
    require(dense.shape == target_encoded.shape == mask.shape == (len(ids), 5000), "FROZEN_DENSE_GEOMETRY_REQUIRED")
    require(mask.dtype == np.bool_, "BOOLEAN_LEGAL_SCORE_MASK_REQUIRED")
    np.testing.assert_array_equal(arrays["query_records"], score.QUERY)
    query = np.asarray(arrays["queries"], dtype=np.float64)[order]
    require(query.shape == (len(ids), 128), "FROZEN_QUERY_GEOMETRY_REQUIRED")
    reconstructed = np.stack([np.interp(np.arange(1, 5001), score.QUERY, row) for row in query])
    np.testing.assert_array_equal(dense, reconstructed)
    require(np.isfinite(dense).all() and np.isfinite(target_encoded[mask]).all(), "NONFINITE_SCORED_ARRAY_VALUE")
    learned = np.asarray(arrays["learned_anchor"], dtype=np.float64).reshape(-1)[order]
    base = np.asarray(arrays["anchor_base_encoded"], dtype=np.float64).reshape(-1)[order]
    delta = np.asarray(arrays["anchor_delta_encoded"], dtype=np.float64).reshape(-1)[order]
    anchor_target_encoded = arrays["anchor_label_encoded"].reshape(-1)[order]
    anchor_state = arrays["anchor_capacity_state"].reshape(-1)[order]
    require(all(len(value) == len(ids) for value in (learned, base, delta, anchor_target_encoded, anchor_state)),
            "ANCHOR_VECTOR_GEOMETRY_CHANGED")
    require(np.isfinite(learned).all() and np.isfinite(base).all() and np.isfinite(delta).all(),
            "NONFINITE_SAVED_ANCHOR_COMPONENT")
    recovered = (base.astype(np.float32) + delta.astype(np.float32)).astype(np.float64)
    np.testing.assert_array_equal(recovered, learned)
    prediction, target = score.native_decode(dense), score.native_decode(target_encoded)
    anchor, anchor_base = score.native_decode(learned), score.native_decode(base)
    anchor_target = score.native_decode(anchor_target_encoded)
    require(np.isfinite(prediction).all() and np.isfinite(anchor_target[anchor_state == 1]).all(),
            "NONFINITE_NATIVE_LEGAL_VALUE")
    legal = mask & (np.arange(1, 5001)[None] >= 101) & (target > 0.01)
    require(legal.any(axis=1).all(), "NO_LEGAL_FUTURE_SUPPORT")
    # Keep this arithmetic order. Native decoding is already rounded in FP32.
    off = prediction - anchor[:, None] + anchor_base[:, None]
    effective = anchor - anchor_base
    linear = (np.float32(0.2) * delta.astype(np.float32)).astype(np.float64)
    require(np.isfinite(off).all(), "NONFINITE_OFFLINE_REMOVED_READOUT")
    signature = hashlib.sha256()
    signature.update(json.dumps(list(zip(ids.tolist(), domains.tolist()))).encode())
    for value in (legal, target[legal], anchor_state, anchor_target[anchor_state == 1]):
        signature.update(np.ascontiguousarray(value).tobytes())
    signature.update(str(arrays["scaler_sha256"].item()).encode())
    return dict(ids=ids, domains=domains, prediction=prediction, off_prediction=off, target=target,
        mask=legal, anchor_prediction=anchor, anchor_base=anchor_base, anchor_target=anchor_target,
        anchor_state=anchor_state, delta_effective=effective, delta_linear=linear,
        support_signature=signature.hexdigest())


def cell_tables(data, model, evaluation_fold, seed, role):
    risks, anchors, deltas = [], [], []
    positions = np.arange(1, 5001)
    relative_difference = (data["off_prediction"] - data["anchor_base"][:, None]
                           - (data["prediction"] - data["anchor_prediction"][:, None]))
    np.testing.assert_allclose(relative_difference, 0.0, rtol=0, atol=1e-12)
    maximum_centered_mse_difference = 0.0
    for index, identity in enumerate(data["ids"]):
        common = dict(role=role, model=model, evaluation_fold=evaluation_fold,
                      domain=str(data["domains"][index]), id=str(identity), seed=int(seed))
        effective = float(data["delta_effective"][index])
        deltas.append(dict(common, delta_effective=effective, delta_absolute=abs(effective),
            delta_squared=effective**2, delta_linear=float(data["delta_linear"][index]),
            delta_roundoff=abs(effective - float(data["delta_linear"][index])),
            anchor_label_valid=bool(data["anchor_state"][index] == 1)))
        for readout, prediction, anchor in (
                (READOUTS[0], data["prediction"], data["anchor_prediction"]),
                (READOUTS[1], data["off_prediction"], data["anchor_base"])):
            if data["anchor_state"][index] == 1:
                error = float(anchor[index] - data["anchor_target"][index])
                anchors.append(dict(common, readout=readout,
                    anchor_MAE=abs(error), anchor_MSE=error**2, anchor_bias=error))
            for window, (left, right) in score.WINDOWS.items():
                support = data["mask"][index] & (positions >= left) & (positions <= right)
                if not support.any():
                    continue
                error = prediction[index, support] - data["target"][index, support]
                bias = float(error.mean())
                risks.append(dict(common, window=window, readout=readout, points=int(support.sum()),
                    MAPE=float(100 * np.mean(np.abs(error) / data["target"][index, support])),
                    MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.mean(error**2))),
                    bias=bias, mse=float(np.mean(error**2)), level_mse=bias**2,
                    centered_mse=float(np.mean((error - bias)**2))))
        for window in score.WINDOWS:
            members = [row for row in risks[-12:] if row["id"] == str(identity) and row["window"] == window]
            if len(members) == 2:
                maximum_centered_mse_difference = max(maximum_centered_mse_difference,
                    abs(members[0]["centered_mse"] - members[1]["centered_mse"]))
    return risks, anchors, deltas, dict(
        FP32_base_plus_delta_recovers_learned_anchor=True,
        maximum_native_relative_change_absolute_difference=float(np.abs(relative_difference).max()),
        maximum_centered_MSE_absolute_difference=maximum_centered_mse_difference,
        maximum_native_delta_effective_vs_linear_roundoff=float(np.max(np.abs(data["delta_effective"] - data["delta_linear"]))))


def seed_average(rows, value_keys, extra_keys=()):
    grouped = defaultdict(list)
    keys = (*IDENTITY, *extra_keys)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    averaged, incomplete = [], []
    for values, group in sorted(grouped.items()):
        seeds = [row["seed"] for row in group]
        require(len(seeds) == len(set(seeds)), "DUPLICATE_SEED_IN_CELL_CONTEXT")
        if set(seeds) != set(score.SEEDS):
            incomplete.append(dict(zip(keys, values), fitted_seeds=len(seeds)))
            continue
        output = dict(zip(keys, values), fitted_seeds=3)
        if "points" in group[0]:
            require(len({row["points"] for row in group}) == 1, "SEED_SUPPORT_CHANGED")
            output["points"] = group[0]["points"]
        output.update({key: float(np.mean([row[key] for row in group])) for key in value_keys})
        averaged.append(output)
    return averaged, incomplete


def aggregate(rows, keys, value_keys, role):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    count_key = "cells" if role == "target" else "cell_context_pairs"
    for values, group in sorted(groups.items()):
        entry = dict(zip(keys, values), **{count_key: len(group)})
        if "points" in group[0]:
            entry["points"] = sum(row["points"] for row in group)
        entry.update({key: float(np.mean([row[key] for row in group])) for key in value_keys})
        if "anchor_MSE" in entry:
            entry["anchor_RMSE"] = float(np.sqrt(entry["anchor_MSE"]))
        output.append(entry)
    return output


def equal_contexts(rows, keys, child_key, value_keys, role):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    count_key = "cells" if role == "target" else "cell_context_pairs"
    for values, group in sorted(groups.items()):
        require(len({row[child_key] for row in group}) == len(group), "DUPLICATE_AGGREGATION_CONTEXT")
        entry = dict(zip(keys, values), contributing_contexts=len(group),
                     **{count_key: sum(row[count_key] for row in group)})
        if all("points" in row for row in group):
            entry["points"] = sum(row["points"] for row in group)
        entry.update({key: float(np.mean([row[key] for row in group])) for key in value_keys})
        if child_key in ("domain", "evaluation_fold"):
            expected = 10 if role == "target" or child_key == "evaluation_fold" else 9
            entry["expected_contexts"] = expected
            entry["all_expected_contexts_supported"] = len(group) == expected
        if "anchor_MSE" in entry:
            entry["anchor_RMSE"] = float(np.sqrt(entry["anchor_MSE"]))
        output.append(entry)
    return output


def paired_removal(rows):
    groups = defaultdict(dict)
    keys = (*IDENTITY, "window")
    include_seed = bool(rows and "seed" in rows[0])
    if include_seed:
        keys += ("seed",)
    for row in rows:
        identity = tuple(row[key] for key in keys)
        require(row["readout"] not in groups[identity], "DUPLICATE_REMOVAL_READOUT")
        groups[identity][row["readout"]] = row
    output = []
    for identity, pair in sorted(groups.items()):
        require(set(pair) == set(READOUTS), "MATCHED_ORIGINAL_REMOVED_PAIR_REQUIRED")
        original, removed = pair[READOUTS[0]], pair[READOUTS[1]]
        require(original["points"] == removed["points"], "REMOVAL_SCORE_SUPPORT_CHANGED")
        row = dict(zip(keys, identity), points=original["points"])
        for metric in score.METRICS:
            difference = removed[metric] - original[metric]
            row["removed_minus_original_" + metric] = difference
            row["fraction_improved_when_removed_" + metric] = float(difference < 0)
            row["fraction_worsened_when_removed_" + metric] = float(difference > 0)
            row["fraction_tied_when_removed_" + metric] = float(difference == 0)
        output.append(row)
    return output


def delta_distribution(rows, keys, role):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    count_key = "cells" if role == "target" else "cell_context_pairs"
    for values, group in sorted(groups.items()):
        array = np.asarray([row["delta_effective"] for row in group])
        entry = dict(zip(keys, values), **{count_key: len(group)}, delta_mean=float(array.mean()),
            delta_mean_absolute=float(np.mean([row["delta_absolute"] for row in group])),
            delta_mean_square=float(np.mean([row["delta_squared"] for row in group])),
            delta_minimum=float(array.min()), delta_maximum=float(array.max()),
            delta_roundoff_maximum=float(max(row["delta_roundoff"] for row in group)))
        for percentile in (1, 5, 25, 50, 75, 95, 99):
            entry["delta_q" + str(percentile).zfill(2)] = float(np.percentile(array, percentile))
        output.append(entry)
    return output


def authenticate_target_units(manifest_path):
    authenticate = getattr(score, "authenticate_manifest", score.verify_manifest)
    manifest, units, cohort, _ = authenticate(manifest_path)
    require(manifest.get("final_candidate_pool_sealed") is True and manifest.get("pending_artifacts") == [],
            "FINAL_270_CANDIDATE_POOL_REQUIRED")
    gate = manifest["source_gate"]
    require(gate["status"] == "PASS" and gate["source_fits"] == gate["source_replays"] == 176
            and gate["reused_units"] == 94, "COMPLETE_GLOBAL_SOURCE_GATE_REQUIRED")
    base = Path(manifest_path).resolve().parent
    seal = score.read_json(score.authenticated_path(gate["source_selection_seal"], base))
    matrix = score.read_json(score.authenticated_path(gate["matrix_complete"], base))
    require(seal["status"] == "ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED"
            and len(seal["fit_receipt_sha256"]) == len(seal["source_replay_sha256"]) == 176,
            "ALL176_SOURCE_SELECTIONS_AND_REPLAYS_REQUIRED")
    require(matrix["status"] == "COMPLETE" and matrix["new_fits"] == matrix["source_replays"]
            == matrix["target_evaluations"] == 176 and matrix["target_used_for_selection"] is False,
            "ALL176_NEW_TARGETS_MUST_BE_COMPLETE")
    retained = [unit for unit in units if unit["model"] in ARMS]
    require(len(retained) == 60, "EXACT60_ANCHOR_TARGET_ARCHIVES_REQUIRED")
    return retained, cohort


def completed_source_units(project):
    project = Path(project).resolve(strict=True)
    public, private = project / "results" / STAGE, project / ".cache" / STAGE
    lock_path = project / "report" / STAGE / "EXPERIMENT_LOCK.json"
    lock, lock_sha = score.read_json(lock_path), score.sha256(lock_path)
    require(lock["status"] == "IMMUTABLE_SOURCE_TRAIN_LOCK" and lock["source_only_selection"] is True,
            "SOURCE_EXECUTION_BOUNDARY_CHANGED")
    specification = project / "configs" / STAGE / "SPEC.json"
    require(lock["artifact_sha256"][specification.relative_to(project).as_posix()] == score.sha256(specification),
            "SOURCE_SPEC_LOCK_BINDING_CHANGED")
    units = [unit for unit in score.read_json(specification)["new_units"] if unit["arm"] in ARMS]
    require(len(units) == 60, "EXACT60_REGISTERED_ANCHOR_SOURCE_UNITS_REQUIRED")
    complete, pending = [], []
    for unit in units:
        name = unit["name"]
        fit_path = public / "fits" / (name + ".json")
        replay_path = public / "source_replay_receipts" / (name + ".json")
        if not fit_path.exists() or not replay_path.exists():
            pending.append(dict(arm=unit["arm"], fold=unit["fold"], seed=unit["seed"], reason="SOURCE_RECEIPT_PENDING"))
            continue
        fit, replay = score.read_json(fit_path), score.read_json(replay_path)
        if fit["status"] != "COMPLETE" or replay["status"] != "COMPLETE_SOURCE_ONLY":
            pending.append(dict(arm=unit["arm"], fold=unit["fold"], seed=unit["seed"], reason="SOURCE_NOT_FROZEN_COMPLETE"))
            continue
        require(fit["unit"] == replay["unit"] == unit and fit["lock_sha256"] == replay["lock_sha256"] == lock_sha,
                "SOURCE_UNIT_OR_EXECUTION_LOCK_CHANGED")
        require(replay["fit_receipt_sha256"] == score.sha256(fit_path)
                and replay["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                and replay["selected_update"] == fit["selected_update"]
                and replay["target_scored"] is False and replay["target_used_for_selection"] is False,
                "SOURCE_REPLAY_SELECTION_BINDING_CHANGED")
        require(fit["configuration"] == lock["configurations"][unit["arm"]]
                and replay["validation_candidates_replayed"] == fit["validation_count"],
                "SOURCE_CONFIGURATION_OR_CANDIDATE_REPLAY_CHANGED")
        require(0 < fit["selected_update"] <= fit["successful_updates"] <= 4000,
                "SOURCE_SELECTED_UPDATE_INVALID")
        require(score.sha256(private / "fits" / name / "selected.pt") == fit["selected_checkpoint_sha256"],
                "SOURCE_SELECTED_CHECKPOINT_CHANGED")
        path = private / "evaluations" / name / "source.npz"
        require(score.sha256(path) == replay["outputs"]["source"]["archive_sha256"], "SOURCE_ARRAY_SHA_CHANGED")
        complete.append(dict(model=unit["arm"], fold=unit["fold"], seed=unit["seed"],
            archive_path=str(path), archive=dict(sha256=score.sha256(path))))
    return complete, pending


def output_role(role, units, cohort, public_output, private_output, pending=()):
    risks, anchors, deltas, checks, signatures = [], [], [], [], {}
    for unit in units:
        data = load_saved_arrays(unit["archive_path"], role, unit["fold"],
                                 None if role == "source" else cohort[unit["fold"]])
        previous = signatures.setdefault(unit["fold"], data["support_signature"])
        require(previous == data["support_signature"], "SEED_OR_MODEL_SUPPORT_CHANGED")
        rr, aa, dd, cc = cell_tables(data, unit["model"], unit["fold"], unit["seed"], role)
        risks.extend(rr)
        anchors.extend(aa)
        deltas.extend(dd)
        checks.append(dict(model=unit["model"], evaluation_fold=unit["fold"], seed=unit["seed"], **cc))
    require(bool(risks), "NO_COMPLETED_SOURCE_OR_TARGET_ARRAYS")
    cell_risks, risk_incomplete = seed_average(risks, RISK_VALUES, ("window", "readout"))
    cell_anchors, anchor_incomplete = seed_average(anchors, ANCHOR_VALUES, ("readout",))
    cell_deltas, delta_incomplete = seed_average(deltas, DELTA_VALUES)
    if role == "target":
        require(not risk_incomplete and not anchor_incomplete and not delta_incomplete, "TARGET_THREE_SEED_MATRIX_INCOMPLETE")
    gains, cell_gains = paired_removal(risks), paired_removal(cell_risks)
    gain_values = tuple(key for key in gains[0] if key.startswith(("removed_minus", "fraction_")))
    public_output, private_output = Path(public_output) / role, Path(private_output) / role
    for name, rows in {
        "CELL_SEED_RISKS.csv": risks, "CELL_SEED_ANCHOR.csv": anchors, "CELL_SEED_DELTA.csv": deltas,
        "CELL_THREE_SEED_RISKS.csv": cell_risks, "CELL_THREE_SEED_ANCHOR.csv": cell_anchors,
        "CELL_THREE_SEED_DELTA.csv": cell_deltas, "CELL_SEED_REMOVAL_GAINS.csv": gains,
        "CELL_THREE_SEED_REMOVAL_GAINS.csv": cell_gains,
    }.items():
        score.write_csv(private_output / name, rows)
    tables = {}
    fold_key = ("evaluation_fold",) if role == "source" else ()
    for label, rows, averaged, values, extras in (
        ("RISKS", risks, cell_risks, RISK_VALUES, ("window", "readout")),
        ("ANCHOR", anchors, cell_anchors, ANCHOR_VALUES, ("readout",)),
        ("REMOVAL_GAINS", gains, cell_gains, gain_values, ("window",))):
        domain_keys = ("model", *fold_key, "domain", *extras)
        domain_seed = aggregate(rows, (*domain_keys, "seed"), values, role)
        domain = aggregate(averaged, domain_keys, values, role)
        tables[label + "_DOMAIN_SEED.csv"] = domain_seed
        tables[label + "_DOMAIN.csv"] = domain
        if role == "target":
            tables[label + "_TEN_DOMAIN_EQUAL.csv"] = equal_contexts(domain, ("model", *extras), "domain", values, role)
            tables[label + "_SEED_TEN_DOMAIN_EQUAL.csv"] = equal_contexts(
                domain_seed, ("model", *extras, "seed"), "domain", values, role)
            tables[label + "_GLOBAL_CELL_EQUAL.csv"] = aggregate(averaged, ("model", *extras), values, role)
        else:
            fold_seed = equal_contexts(domain_seed, ("model", "evaluation_fold", *extras, "seed"),
                "domain", values, role)
            tables[label + "_FOLD_SOURCE_DOMAIN_EQUAL_SEED.csv"] = fold_seed
            tables[label + "_FOLD_EQUAL_SEED.csv"] = equal_contexts(
                fold_seed, ("model", *extras, "seed"), "evaluation_fold", values, role)
            folds = equal_contexts(domain, ("model", "evaluation_fold", *extras), "domain", values, role)
            tables[label + "_FOLD_SOURCE_DOMAIN_EQUAL.csv"] = folds
            tables[label + "_FOLD_EQUAL.csv"] = equal_contexts(
                folds, ("model", *extras), "evaluation_fold", values, role)
    delta_domain_seed = delta_distribution(
        deltas, ("model", *fold_key, "domain", "seed"), role)
    tables["DELTA_NATIVE_DOMAIN_SEED.csv"] = delta_domain_seed
    delta_domain = delta_distribution(cell_deltas, ("model", *fold_key, "domain"), role)
    tables["DELTA_NATIVE_DOMAIN.csv"] = delta_domain
    delta_moments = ("delta_mean", "delta_mean_absolute", "delta_mean_square")
    if role == "target":
        tables["DELTA_NATIVE_GLOBAL_CELL_EQUAL.csv"] = delta_distribution(cell_deltas, ("model",), role)
        tables["DELTA_NATIVE_GLOBAL_CELL_EQUAL_SEED.csv"] = delta_distribution(deltas, ("model", "seed"), role)
        tables["DELTA_NATIVE_TEN_DOMAIN_EQUAL_MOMENTS.csv"] = equal_contexts(
            delta_domain, ("model",), "domain", delta_moments, role)
        tables["DELTA_NATIVE_SEED_TEN_DOMAIN_EQUAL_MOMENTS.csv"] = equal_contexts(
            delta_domain_seed, ("model", "seed"), "domain", delta_moments, role)
    else:
        fold_seed = equal_contexts(delta_domain_seed, ("model", "evaluation_fold", "seed"),
            "domain", delta_moments, role)
        tables["DELTA_NATIVE_FOLD_SOURCE_DOMAIN_EQUAL_SEED_MOMENTS.csv"] = fold_seed
        tables["DELTA_NATIVE_FOLD_EQUAL_SEED_MOMENTS.csv"] = equal_contexts(
            fold_seed, ("model", "seed"), "evaluation_fold", delta_moments, role)
        folds = equal_contexts(delta_domain, ("model", "evaluation_fold"), "domain", delta_moments, role)
        tables["DELTA_NATIVE_FOLD_SOURCE_DOMAIN_EQUAL_MOMENTS.csv"] = folds
        tables["DELTA_NATIVE_FOLD_EQUAL_MOMENTS.csv"] = equal_contexts(
            folds, ("model",), "evaluation_fold", delta_moments, role)
    for name, rows in tables.items():
        score.write_csv(public_output / name, rows)
    summary = dict(status="COMPLETE" if not pending else "COMPLETED_SOURCE_SUBSET_ONLY", role=role,
        diagnostic_code_sha256=score.sha256(__file__), main_scoring_helper_sha256=score.sha256(score.__file__),
        completed_archives=len(units), pending_source_units=list(pending), public_tables={key: len(value) for key, value in tables.items()},
        incomplete_three_seed_groups=dict(risk=len(risk_incomplete), anchor=len(anchor_incomplete), delta=len(delta_incomplete)),
        per_seed_model_cell_context_records=len(deltas), three_seed_averaged_model_cell_context_records=len(cell_deltas),
        delta_quantiles="per_seed_or_quantiles_of_mean_seed_signed_delta;mean_absolute_delta_averages_absolute_seed_values",
        improvement_direction="removed_minus_original_positive_is_harm_from_removal;improved_when_removed_uses_strict_negative",
        source_overlap="source_counts_are_cell_context_pairs_and_context_points_evaluation_fold_preserved_no_independence_CI" if role == "source" else None,
        aggregation="cell_seed_risks_then_cell_mean_then_ten_target_domain_mean" if role == "target"
            else "complete_three_seed_cell_context_risks_then_source_domain_mean_within_fold_then_fold_equal_description",
        bootstrap_intervals_computed=False, neural_forwards=0, optimizer_updates=0,
        RMSE="mean_of_fitted_cell_seed_RMSE_risks;anchor_RMSE_is_sqrt_of_aggregated_anchor_MSE",
        main_270_model_ranking_modified=False, diagnostic_new_model_proposed=False,
        formula="p_off_native=(p_native-learned_anchor_native)+native_decode(base_encoded)",
        frozen_representation="fitted_new_model;removed_readout_is_not_original_SR111_or_a_training_ablation",
        floating_point_boundary="native_FP32_decode_then_FP64_array_shift;not_exact_original_FP32_forward_with_module_disabled")
    score.write_json(public_output / "ANCHOR_READOUT_DIAGNOSTIC_SUMMARY.json", summary)
    score.write_json(private_output / "ARRAY_DIAGNOSTIC_RECEIPT.json", dict(
        diagnostic_code_sha256=score.sha256(__file__), role=role, unit_checks=checks,
        archive_sha256={unit["model"] + "/" + unit["fold"] + "/" + str(unit["seed"]): unit["archive"]["sha256"] for unit in units},
        support_signatures=signatures, neural_forwards=0, optimizer_updates=0))
    return summary


def run(manifest, new_project, public_output, private_output):
    public_output, private_output = Path(public_output).resolve(), Path(private_output).resolve()
    require(public_output != private_output and not private_output.is_relative_to(public_output),
            "PRIVATE_PER_CELL_OUTPUT_MUST_BE_OUTSIDE_PUBLIC_OUTPUT")
    summaries = {}
    if new_project is not None:
        units, pending = completed_source_units(new_project)
        summaries["source"] = output_role("source", units, None, public_output, private_output, pending)
    if manifest is not None:
        units, cohort = authenticate_target_units(manifest)
        summaries["target"] = output_role("target", units, cohort, public_output, private_output)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--new-project", type=Path)
    parser.add_argument("--public-output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    require(args.manifest is not None or args.new_project is not None, "TARGET_MANIFEST_OR_SOURCE_PROJECT_REQUIRED")
    print(json.dumps(run(args.manifest, args.new_project, args.public_output, args.private_output),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
