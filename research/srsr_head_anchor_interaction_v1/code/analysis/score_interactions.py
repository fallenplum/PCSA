"""Independent fixed-support scoring for the 270-unit head/anchor study.

Run only after all source selections and target archives have been sealed.
The program fits no model, threshold, calibration or ensemble. Private cell
tables retain identifiers. Public outputs contain domain/seed aggregates only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


DOMAINS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL",
           "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)
COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
              RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
MODELS = ("SR111-FLOW", "SR000-FLOW", "SR111-QUERY", "SR111-DIRECT",
          "SR000-DIRECT", "SR000-QUERY", "RLinear-VIQ",
          "SR111-AnchorRaw", "SR111-AnchorDeep")
WINDOWS = dict(full=(101, 5000), near=(101, 200), mid=(201, 500),
               far800=(501, 800), far1000=(501, 1000), tail=(1001, 5000))
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
METRICS = ("MAPE", "MAE", "RMSE")
BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 20261112
CONTRASTS = {
    "interaction_flow_vs_direct": {
        "SR000-FLOW": 1, "SR111-FLOW": -1, "SR000-DIRECT": -1, "SR111-DIRECT": 1},
    "interaction_flow_vs_query": {
        "SR000-FLOW": 1, "SR111-FLOW": -1, "SR000-QUERY": -1, "SR111-QUERY": 1},
    "SR111_flow_gain_over_direct": {"SR111-DIRECT": 1, "SR111-FLOW": -1},
    "SR111_flow_gain_over_query": {"SR111-QUERY": 1, "SR111-FLOW": -1},
    "anchor_raw_gain_over_flow": {"SR111-FLOW": 1, "SR111-AnchorRaw": -1},
    "anchor_deep_gain_over_flow": {"SR111-FLOW": 1, "SR111-AnchorDeep": -1},
    "anchor_raw_gain_over_deep": {"SR111-AnchorDeep": 1, "SR111-AnchorRaw": -1},
    "SR111_flow_gain_over_RLinear": {"RLinear-VIQ": 1, "SR111-FLOW": -1},
}
PRIMARY_INTERACTIONS = ("interaction_flow_vs_direct", "interaction_flow_vs_query")
PAIRS = {
    "SR111_flow_vs_direct": ("SR111-DIRECT", "SR111-FLOW"),
    "SR111_flow_vs_query": ("SR111-QUERY", "SR111-FLOW"),
    "anchor_raw_vs_flow": ("SR111-FLOW", "SR111-AnchorRaw"),
    "anchor_deep_vs_flow": ("SR111-FLOW", "SR111-AnchorDeep"),
    "anchor_raw_vs_deep": ("SR111-AnchorDeep", "SR111-AnchorRaw"),
    "SR111_flow_vs_RLinear": ("RLinear-VIQ", "SR111-FLOW"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def authenticated_path(entry, base):
    path = Path(entry["path"])
    if not path.is_absolute():
        path = Path(base) / path
    path = path.resolve(strict=True)
    require(path.is_file() and sha256(path) == entry["sha256"], "ARTIFACT_SHA_MISMATCH")
    return path


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def native_decode(encoded):
    # This FP32 arithmetic order reproduces the frozen production conversion.
    return (np.float32(0.8) + np.float32(0.2)
            * np.asarray(encoded, dtype=np.float32)).astype(np.float64)


def verify_manifest(manifest_path):
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = read_json(manifest_path)
    base = manifest_path.parent
    require(manifest.get("schema_version") == 1, "MANIFEST_SCHEMA_CHANGED")
    require(tuple(manifest["domains"]) == DOMAINS, "TEN_FROZEN_DOMAINS_CHANGED")
    require(tuple(manifest["seeds"]) == SEEDS, "THREE_FROZEN_SEEDS_CHANGED")
    cohort_path = authenticated_path(manifest["cohort_manifest"], base)
    cohort = read_json(cohort_path)["cells"]
    cohort_ids = {domain: sorted(identity for identity, row in cohort.items()
                                  if row["domain"] == domain) for domain in DOMAINS}
    require({domain: len(ids) for domain, ids in cohort_ids.items()} == COUNTS,
            "FROZEN_576_COHORT_CHANGED")
    support_path = authenticated_path(manifest["source_query_support"], base)
    support = read_json(support_path)
    require(support.get("source_only") is True, "SOURCE_QUERY_SUPPORT_NOT_SOURCE_ONLY")
    require({row["fold"] for row in support["folds"]} == set(DOMAINS),
            "SOURCE_QUERY_SUPPORT_FOLDS_CHANGED")
    models = {model["name"]: model for model in manifest["models"]}
    require(len(models) == len(manifest["models"]) and set(models) == set(MODELS),
            "EXACT_NINE_FIXED_MODELS_REQUIRED")
    expected = {(domain, seed) for domain in DOMAINS for seed in SEEDS}
    units = []
    receipt_count = 0
    for name in MODELS:
        model = models[name]
        require(model.get("status") == "CERTIFIED_COMPLETE", "MODEL_NOT_CERTIFIED_COMPLETE")
        model_units = model["units"]
        keys = {(unit["fold"], int(unit["seed"])) for unit in model_units}
        require(len(model_units) == 30 and keys == expected, "COMPLETE_THIRTY_UNIT_MATRIX_REQUIRED")
        for unit in model_units:
            archive_path = authenticated_path(unit["archive"], base)
            if "receipt" in unit:
                receipt = read_json(authenticated_path(unit["receipt"], base))
                require(receipt.get("status") in ("COMPLETE", "TARGET_COMPLETE"),
                        "TARGET_RECEIPT_NOT_COMPLETE")
                require(receipt.get("target_used_for_selection") is False,
                        "TARGET_SELECTION_BOUNDARY_NOT_CERTIFIED")
                role = unit.get("output_role", "target")
                if unit.get("receipt_output_path") is not None:
                    path = unit["receipt_output_path"]
                    require(isinstance(path, list) and path
                            and all(isinstance(key, str) for key in path),
                            "EXPLICIT_RECEIPT_OUTPUT_PATH_REQUIRED")
                    output = receipt
                    for key in path:
                        require(isinstance(output, dict) and key in output,
                                "EXPLICIT_RECEIPT_OUTPUT_PATH_MISSING")
                        output = output[key]
                else:
                    output = receipt.get("outputs", {}).get(role, receipt)
                require(isinstance(output, dict), "TARGET_RECEIPT_OUTPUT_MAPPING_REQUIRED")
                require(output.get("archive_sha256") == unit["archive"]["sha256"],
                        "TARGET_RECEIPT_ARCHIVE_BINDING_CHANGED")
                identity = receipt.get("unit", {})
                if identity:
                    require(identity.get("fold") == unit["fold"]
                            and int(identity.get("seed", -1)) == int(unit["seed"]),
                            "TARGET_RECEIPT_UNIT_COORDINATES_CHANGED")
                receipt_count += 1
            for field in ("source_selection_seal", "fit_receipt", "source_selection_certificate"):
                if field in unit:
                    authenticated_path(unit[field], base)
            units.append(dict(unit, model=name, archive_path=str(archive_path)))
    return manifest, units, cohort_ids, receipt_count


def load_archive(unit, expected_ids):
    required = ("prediction", "target_encoded", "score_mask", "ids", "domains",
                "query_records", "queries", "scaler_sha256", "learned_anchor",
                "anchor_label_encoded", "anchor_capacity_state")
    with np.load(unit["archive_path"], allow_pickle=False) as archive:
        require(all(key in archive.files for key in required), "CANONICAL_ARRAY_FIELDS_MISSING")
        arrays = {key: np.asarray(archive[key]) for key in required}
    ids = arrays["ids"].astype(str)
    require(len(set(ids)) == len(ids) and sorted(ids.tolist()) == expected_ids,
            "EXACT_FROZEN_TARGET_COHORT_MISMATCH")
    require(set(arrays["domains"].astype(str)) == {unit["fold"]}, "TARGET_DOMAIN_CHANGED")
    shape = (len(ids), 5000)
    require(arrays["prediction"].shape == arrays["target_encoded"].shape
            == arrays["score_mask"].shape == shape, "DENSE_ARRAY_GEOMETRY_CHANGED")
    require(arrays["score_mask"].dtype == np.bool_, "BOOLEAN_LEGAL_MASK_REQUIRED")
    np.testing.assert_array_equal(arrays["query_records"], QUERY)
    query = np.asarray(arrays["queries"], dtype=np.float64)
    require(query.shape == (len(ids), 128), "FIXED_QUERY_GEOMETRY_CHANGED")
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY, row) for row in query])
    np.testing.assert_array_equal(np.asarray(arrays["prediction"], dtype=np.float64), dense)
    require(np.isfinite(dense).all()
            and np.isfinite(arrays["target_encoded"][arrays["score_mask"]]).all(),
            "NONFINITE_LEGAL_ARRAY_VALUES")
    order = np.argsort(ids)
    prediction = native_decode(dense[order])
    target = native_decode(arrays["target_encoded"][order])
    require(np.isfinite(prediction).all(), "NONFINITE_NATIVE_PREDICTION")
    legal = arrays["score_mask"][order] & (np.arange(1, 5001)[None] >= 101) & (target > 0.01)
    require(legal.any(axis=1).all(), "BATTERY_WITHOUT_LEGAL_FUTURE_SUPPORT")
    anchor_prediction = native_decode(arrays["learned_anchor"].reshape(-1)[order])
    anchor_target = native_decode(arrays["anchor_label_encoded"].reshape(-1)[order])
    anchor_state = arrays["anchor_capacity_state"].reshape(-1)[order]
    require(len(anchor_prediction) == len(ids) == len(anchor_target) == len(anchor_state),
            "ANCHOR_GEOMETRY_CHANGED")
    require(np.isfinite(anchor_prediction).all()
            and np.isfinite(anchor_target[anchor_state == 1]).all(), "NONFINITE_CERTIFIED_ANCHOR")
    signature = hashlib.sha256()
    signature.update(json.dumps(ids[order].tolist(), ensure_ascii=True).encode())
    for value in (legal, target[legal], anchor_target, anchor_state):
        signature.update(np.ascontiguousarray(value).tobytes())
    signature.update(str(arrays["scaler_sha256"].item()).encode())
    return dict(ids=ids[order], prediction=prediction, target=target, mask=legal,
                anchor_prediction=anchor_prediction, anchor_target=anchor_target,
                anchor_state=anchor_state, support_signature=signature.hexdigest())


def score_arrays(data, model, domain, seed):
    rows, components = [], []
    coordinates = np.arange(1, 5001)
    for index, identity in enumerate(data["ids"]):
        for window, (left, right) in WINDOWS.items():
            keep = data["mask"][index] & (coordinates >= left) & (coordinates <= right)
            if not keep.any():
                continue
            prediction, target = data["prediction"][index, keep], data["target"][index, keep]
            error = prediction - target
            base = dict(model=model, domain=domain, seed=int(seed), id=str(identity),
                        window=window, points=int(keep.sum()))
            rows.append(dict(base, MAPE=float(100 * np.mean(np.abs(error) / target)),
                             MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
                             bias=float(error.mean()), mse=float(np.mean(error**2))))
            if data["anchor_state"][index] != 1:
                continue
            anchor_prediction = float(data["anchor_prediction"][index])
            anchor_target = float(data["anchor_target"][index])
            anchor_error = anchor_prediction - anchor_target
            change_error = (prediction - anchor_prediction) - (target - anchor_target)
            cross = float(2 * anchor_error * change_error.mean())
            change_mse = float(np.mean(change_error**2))
            trajectory_mse = float(np.mean(error**2))
            level_mse = float(error.mean()**2)
            centered_mse = float(np.mean((error-error.mean())**2))
            np.testing.assert_allclose(error, anchor_error + change_error, rtol=0, atol=1e-14)
            np.testing.assert_allclose(trajectory_mse, anchor_error**2 + change_mse + cross,
                                       rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(trajectory_mse, level_mse+centered_mse,
                                       rtol=1e-12, atol=1e-12)
            components.append(dict(base, anchor_target=anchor_target,
                anchor_prediction=anchor_prediction, anchor_error=anchor_error,
                anchor_abs_error=abs(anchor_error), anchor_squared_error=anchor_error**2,
                change_bias=float(change_error.mean()), change_MAE=float(np.abs(change_error).mean()),
                change_mse=change_mse, anchor_change_cross_term=cross,
                trajectory_mse=trajectory_mse, trajectory_MAE=float(np.abs(error).mean()),
                trajectory_bias=float(error.mean()),
                trajectory_level_MSE=level_mse, trajectory_centered_MSE=centered_mse,
                demeaned_shape_MAE=float(np.abs(error - error.mean()).mean()),
                oracle_true_anchor_MAE=float(np.abs(change_error).mean()),
                oracle_true_change_MAE=abs(anchor_error)))
    return rows, components


def average_seeds(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["domain"], row["id"], row["window"])].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        require(len(group) == len(SEEDS) and {row["seed"] for row in group} == set(SEEDS),
                "PAIRED_THREE_SEED_SUPPORT_CHANGED")
        require(len({row["points"] for row in group}) == 1, "SEED_POINT_SUPPORT_CHANGED")
        numeric = [name for name, value in group[0].items()
                   if isinstance(value, (float, int)) and name not in ("seed", "points")]
        output.append(dict(model=key[0], domain=key[1], id=key[2], window=key[3],
            points=group[0]["points"], **{name: float(np.mean([row[name] for row in group]))
                                        for name in numeric}))
    return output


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for values, group in sorted(groups.items()):
        numeric = [name for name, value in group[0].items()
                   if isinstance(value, (float, int)) and name not in ("seed", "points")]
        output.append(dict(zip(keys, values), cells=len(group),
            points=sum(row["points"] for row in group),
            **{name: float(np.mean([row[name] for row in group])) for name in numeric}))
    return output


def overall(domain_rows, with_seed=False):
    keys = ("model", "window", "seed") if with_seed else ("model", "window")
    groups = defaultdict(list)
    for row in domain_rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for values, group in sorted(groups.items()):
        numeric = [name for name, value in group[0].items()
                   if isinstance(value, (float, int))
                   and name not in ("seed", "points", "cells")]
        output.append(dict(zip(keys, values), domains=len(group),
            complete_ten_domains=len(group) == 10, cells=sum(row["cells"] for row in group),
            **{name: float(np.mean([row[name] for row in group])) for name in numeric}))
    return output


def global_cell_equal(rows):
    output = aggregate(rows, ("model", "window"))
    for row in output:
        members = [value for value in rows
                   if value["model"] == row["model"] and value["window"] == row["window"]]
        row["domains"] = len({value["domain"] for value in members})
        row["mean_cell_RMSE"] = row["RMSE"]
        row["sqrt_mean_cell_MSE"] = float(np.sqrt(row["mse"]))
        row["seeds_per_cell"] = len(SEEDS)
    return output


def _contrast_values(lookup, domain, identities, window, metric, weights, seed=None):
    values = []
    for identity in identities:
        value = 0.0
        for model, coefficient in weights.items():
            key = (model, domain, identity, window)
            if seed is not None:
                key += (seed,)
            value += coefficient * lookup[key][metric]
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def interactions(seed_rows, cell_rows):
    """Paired stratified-cell bootstrap, averaging fitted seed risks first."""
    lookup = {(row["model"], row["domain"], row["id"], row["window"]): row for row in cell_rows}
    seed_lookup = {(row["model"], row["domain"], row["id"], row["window"], row["seed"]): row
                   for row in seed_rows}
    columns = [(name, metric) for name in CONTRASTS for metric in METRICS]
    estimates, domain_estimates, seed_estimates, delete_domain = [], [], [], []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for window in WINDOWS:
        domain_means, domain_bootstraps, domain_sizes = {}, {}, {}
        seed_by_domain = defaultdict(list)
        for domain in DOMAINS:
            identities = sorted(row["id"] for row in cell_rows
                                if row["model"] == "SR111-FLOW"
                                and row["domain"] == domain and row["window"] == window)
            if not identities:
                continue
            require(all((model, domain, identity, window) in lookup
                        for model in MODELS for identity in identities),
                    "CONTRAST_MODEL_SUPPORT_NOT_IDENTICAL")
            matrix = np.column_stack([
                _contrast_values(lookup, domain, identities, window, metric, CONTRASTS[name])
                for name, metric in columns])
            # The same multinomial cell weights are applied to every model,
            # metric and contrast within a domain/window. Seeds stay paired.
            weights = rng.multinomial(len(identities), np.full(len(identities), 1 / len(identities)),
                                      size=BOOTSTRAPS).astype(np.float64) / len(identities)
            samples = weights @ matrix
            domain_means[domain] = matrix.mean(axis=0)
            domain_bootstraps[domain] = samples
            domain_sizes[domain] = len(identities)
            for column, (name, metric) in enumerate(columns):
                entry = dict(contrast=name, metric=metric, domain=domain, window=window,
                             cells=len(identities), effect=float(matrix[:, column].mean()))
                lower, upper = np.quantile(samples[:, column], [0.025, 0.975])
                domain_estimates.append(dict(entry, lower95=float(lower), upper95=float(upper)))
                for seed in SEEDS:
                    value = float(_contrast_values(seed_lookup, domain, identities, window, metric,
                                                    CONTRASTS[name], seed).mean())
                    seed_estimates.append(dict(entry, seed=seed, effect=value))
                    seed_by_domain[(name, metric, seed)].append(value)
        if not domain_means:
            continue
        means = np.stack(list(domain_means.values())).mean(axis=0)
        boot = np.stack(list(domain_bootstraps.values())).mean(axis=0)
        for column, (name, metric) in enumerate(columns):
            lower, upper = np.quantile(boot[:, column], [0.025, 0.975])
            entry = dict(contrast=name, metric=metric, window=window,
                effect=float(means[column]), lower95=float(lower), upper95=float(upper),
                domains=len(domain_means), complete_ten_domains=len(domain_means) == 10,
                cells=sum(domain_sizes.values()), bootstraps=BOOTSTRAPS,
                seed=BOOTSTRAP_SEED, registered_interaction=name in PRIMARY_INTERACTIONS,
                primary_test=name in PRIMARY_INTERACTIONS and metric == "MAPE" and window == "full",
                positive_direction="registered_contrast_positive")
            if name in PRIMARY_INTERACTIONS:
                corrected = np.quantile(boot[:, column], [0.0125, 0.9875])
                entry.update(lower97_5=float(corrected[0]), upper97_5=float(corrected[1]),
                             family_comparisons=2,
                             correction_scope="two_registered_interactions_at_this_metric_and_window")
            estimates.append(entry)
            for seed in SEEDS:
                seed_estimates.append(dict(contrast=name, metric=metric, window=window,
                    domain="ALL_DOMAIN_EQUAL", seed=seed,
                    effect=float(np.mean(seed_by_domain[(name, metric, seed)])),
                    cells=sum(domain_sizes.values()), domains=len(domain_means)))
            for omitted in domain_means:
                retained = [values[column] for domain, values in domain_means.items() if domain != omitted]
                if retained:
                    delete_domain.append(dict(contrast=name, metric=metric, window=window,
                        omitted_domain=omitted, domains=len(retained), effect=float(np.mean(retained)),
                        descriptive_only=True))
    return estimates, domain_estimates, seed_estimates, delete_domain


def paired_near_far(rows):
    lookup = {(row["model"], row["domain"], row["id"], row["window"]): row for row in rows}
    private, pair_rows = [], []
    candidates = [row for row in rows if row["model"] == "SR111-FLOW" and row["window"] == "near"]
    for row in candidates:
        domain, identity = row["domain"], row["id"]
        if not all((model, domain, identity, window) in lookup
                   for model in MODELS for window in ("near", "tail")):
            continue
        for model in MODELS:
            near, far = lookup[(model, domain, identity, "near")], lookup[(model, domain, identity, "tail")]
            private.append(dict(model=model, domain=domain, id=identity,
                near_points=near["points"], far_points=far["points"],
                near_MAE=near["MAE"], far_MAE=far["MAE"],
                near_MAPE=near["MAPE"], far_MAPE=far["MAPE"]))
        for name, (control, candidate) in PAIRS.items():
            near = lookup[(control, domain, identity, "near")]["MAE"] - lookup[
                (candidate, domain, identity, "near")]["MAE"]
            far = lookup[(control, domain, identity, "tail")]["MAE"] - lookup[
                (candidate, domain, identity, "tail")]["MAE"]
            pair_rows.append(dict(comparison=name, domain=domain, id=identity,
                near_gain_MAE=near, far_gain_MAE=far,
                both_improve=int(near > 0 and far > 0), both_worsen=int(near < 0 and far < 0),
                near_only_improves=int(near > 0 and far < 0), far_only_improves=int(near < 0 and far > 0),
                directional_conflict=int(near * far < 0), has_tie=int(near == 0 or far == 0)))
    def summarize(source, keys):
        groups = defaultdict(list)
        for row in source:
            groups[tuple(row[key] for key in keys)].append(row)
        output = []
        for values, group in sorted(groups.items()):
            numeric = [key for key, value in group[0].items()
                       if isinstance(value, (int, float))]
            output.append(dict(zip(keys, values), cells=len(group),
                **{key: float(np.mean([row[key] for row in group])) for key in numeric}))
        return output
    return private, pair_rows, summarize(private, ("model", "domain")), summarize(pair_rows, ("comparison", "domain"))


def paired_improvement(rows):
    lookup = {(row["model"], row["domain"], row["id"], row["window"]): row for row in rows}
    output = []
    for comparison, (control, candidate) in PAIRS.items():
        for domain in DOMAINS:
            for window in WINDOWS:
                cohort = [row for row in rows if row["model"] == control
                          and row["domain"] == domain and row["window"] == window]
                if not cohort:
                    continue
                for metric in METRICS:
                    gains = np.asarray([row[metric] - lookup[
                        (candidate, domain, row["id"], window)][metric] for row in cohort])
                    output.append(dict(comparison=comparison, domain=domain, window=window,
                        metric=metric, cells=len(gains), mean_gain=float(gains.mean()),
                        improved_cells=int((gains > 0).sum()), worsened_cells=int((gains < 0).sum()),
                        tied_cells=int((gains == 0).sum()), improved_fraction=float((gains > 0).mean())))
    return output


def paired_global(rows, group_key):
    """Return global-cell and fixed-domain means on the paired near/far set."""
    groups = defaultdict(list)
    for row in rows:
        groups[row[group_key]].append(row)
    output = []
    for name, group in sorted(groups.items()):
        domains = sorted({row["domain"] for row in group})
        numeric = [key for key, value in group[0].items() if isinstance(value, (int, float))]
        for aggregation in ("global_cell_equal", "domain_equal"):
            result = {group_key: name, "aggregation": aggregation, "cells": len(group),
                      "domains": len(domains), "complete_ten_domains": len(domains) == 10}
            for key in numeric:
                if aggregation == "global_cell_equal":
                    result[key] = float(np.mean([row[key] for row in group]))
                else:
                    result[key] = float(np.mean([
                        np.mean([row[key] for row in group if row["domain"] == domain])
                        for domain in domains]))
            output.append(result)
    return output


def run(manifest_path, public_output, private_output):
    manifest, units, cohort_ids, receipt_count = verify_manifest(manifest_path)
    signatures, risks, components = {}, [], []
    for unit in units:
        data = load_archive(unit, cohort_ids[unit["fold"]])
        previous = signatures.setdefault(unit["fold"], data["support_signature"])
        require(previous == data["support_signature"], "MODEL_OR_SEED_LABEL_MASK_SCALER_SUPPORT_CHANGED")
        unit_rows, unit_components = score_arrays(data, unit["model"], unit["fold"], unit["seed"])
        risks.extend(unit_rows)
        components.extend(unit_components)
    cell_risks, cell_components = average_seeds(risks), average_seeds(components)
    domain_risks = aggregate(cell_risks, ("model", "domain", "window"))
    domain_seed_risks = aggregate(risks, ("model", "domain", "window", "seed"))
    primary = overall(domain_risks)
    cell_equal = global_cell_equal(cell_risks)
    effects, domain_effects, seed_effects, omissions = interactions(risks, cell_risks)
    near_far, near_far_pairs, near_far_public, near_far_pair_public = paired_near_far(cell_risks)
    domain_components = aggregate(cell_components, ("model", "domain", "window"))
    domain_seed_components = aggregate(components, ("model", "domain", "window", "seed"))
    public_output, private_output = Path(public_output), Path(private_output)
    require(public_output.resolve() != private_output.resolve(), "PUBLIC_AND_PRIVATE_OUTPUTS_MUST_DIFFER")
    for name, rows in {
        "CELL_SEED_RISKS.csv": risks, "CELL_SEED_ANCHOR_CHANGE.csv": components,
        "CELL_SEED_AVERAGED_RISKS.csv": cell_risks, "CELL_SEED_AVERAGED_ANCHOR_CHANGE.csv": cell_components,
        "PAIRED_NEAR_FAR_CELLS.csv": near_far, "PAIRED_NEAR_FAR_CELL_GAINS.csv": near_far_pairs,
    }.items():
        write_csv(private_output / name, rows)
    public_tables = {
        "DOMAIN_WINDOW_METRICS.csv": domain_risks, "DOMAIN_SEED_WINDOW_METRICS.csv": domain_seed_risks,
        "DOMAIN_EQUAL_WINDOW_METRICS.csv": primary,
        "SEED_DOMAIN_EQUAL_WINDOW_METRICS.csv": overall(domain_seed_risks, with_seed=True),
        "GLOBAL_CELL_EQUAL_WINDOW_METRICS.csv": cell_equal,
        "REGISTERED_CONTRASTS.csv": effects, "DOMAIN_REGISTERED_CONTRASTS.csv": domain_effects,
        "SEED_REGISTERED_CONTRASTS.csv": seed_effects,
        "DESCRIPTIVE_LEAVE_ONE_DOMAIN_OUT.csv": omissions,
        "DOMAIN_ANCHOR_CHANGE_COMPONENTS.csv": domain_components,
        "DOMAIN_SEED_ANCHOR_CHANGE_COMPONENTS.csv": domain_seed_components,
        "DOMAIN_EQUAL_ANCHOR_CHANGE_COMPONENTS.csv": overall(domain_components),
        "PAIRED_NEAR_FAR_DOMAIN_METRICS.csv": near_far_public,
        "PAIRED_NEAR_FAR_DOMAIN_GAINS.csv": near_far_pair_public,
        "PAIRED_NEAR_FAR_GLOBAL_METRICS.csv": paired_global(near_far, "model"),
        "PAIRED_NEAR_FAR_GLOBAL_GAINS.csv": paired_global(near_far_pairs, "comparison"),
        "PAIRED_CELL_IMPROVEMENT.csv": paired_improvement(cell_risks),
    }
    for name, rows in public_tables.items():
        write_csv(public_output / name, rows)
    summary = dict(status="COMPLETE_INDEPENDENT_ARRAY_SCORING", manifest_sha256=sha256(manifest_path),
        scoring_code_sha256=sha256(__file__), model_names=list(MODELS), units=len(units),
        authenticated_receipts=receipt_count, target_archive_decodes=len(units), optimizer_updates=0,
        frozen_cells=sum(COUNTS.values()), domains=list(DOMAINS), seeds=list(SEEDS), windows=WINDOWS,
        primary_metric="ten_domain_equal_mean_of_cell_three_seed_MAPE_risks",
        native_conversion="FP32(0.8+0.2*encoded)_then_FP64",
        legal_support="unchanged_boolean_score_mask_and_record>=101_and_native_target>0.01",
        RMSE="mean_cell_seed_RMSE_risk;global_sqrt_mean_cell_MSE_also_reported",
        bootstrap=dict(replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED,
            resampling_unit="paired_cells_within_each_fixed_domain_after_mean_of_three_seed_risks",
            intervals=[0.95, 0.975], corrected_family=list(PRIMARY_INTERACTIONS),
            primary_endpoint="full_trajectory_MAPE_for_two_registered_interactions",
            limitation="conditional_on_fitted_seeds_and_exposed_domains;does_not_cover_full_training_randomness_or_historical_search"),
        contrast_formulas=CONTRASTS, main_results=[row for row in primary if row["window"] == "full"],
        registered_contrasts=effects,
        anchor_components="only_anchor_capacity_state==1;main_scoring_cohort_unchanged",
        near_far="same_cells_with_both_near101_200_and_tail1001_5000_support_across_all_nine_models",
        public_table_rows={name: len(rows) for name, rows in public_tables.items()},
        new_model_selection_from_target=False)
    write_json(public_output / "PUBLIC_SUMMARY.json", summary)
    write_json(private_output / "ARRAY_RECOMPUTATION_RECEIPT.json", dict(
        status="COMPLETE", manifest_sha256=sha256(manifest_path), scoring_code_sha256=sha256(__file__),
        archive_sha256={unit["model"] + "/" + unit["fold"] + "/" + str(unit["seed"]):
                       unit["archive"]["sha256"] for unit in units},
        support_signature_by_domain=signatures, cell_seed_risk_rows=len(risks),
        cell_seed_component_rows=len(components), optimizer_updates=0))
    return summary


def self_test():
    """Synthetic arrays only. No study manifest or battery array is opened."""
    probe = np.array([1.234567890123, -0.75, 5.2], dtype=np.float64)
    explicit_fp32 = (probe.astype(np.float32) * np.array(0.2, dtype=np.float32)
                     + np.array(0.8, dtype=np.float32)).astype(np.float64)
    np.testing.assert_array_equal(native_decode(probe), explicit_fp32)
    require(not np.array_equal(native_decode(probe), 0.8 + 0.2 * probe),
            "FP32_CONVERSION_REGRESSION_PROBE_NOT_DISTINCT")
    query = np.full((2, 128), 1.5, dtype=np.float32)
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY, row) for row in query])
    with tempfile.TemporaryDirectory(prefix="pcsa_interaction_scoring_") as temporary:
        directory = Path(temporary).resolve()
        require(directory.parent == Path(tempfile.gettempdir()).resolve()
                and directory.name.startswith("pcsa_interaction_scoring_"), "SYNTHETIC_TEMP_PATH_CHECK")
        path = directory / "synthetic.npz"
        np.savez(path, prediction=dense, queries=query, query_records=QUERY,
                 target_encoded=np.ones((2, 5000), dtype=np.float32),
                 score_mask=np.ones((2, 5000), dtype=bool), ids=np.array(["synthetic_b", "synthetic_a"]),
                 domains=np.array(["HUST", "HUST"]), scaler_sha256=np.array("synthetic_scaler"),
                 learned_anchor=np.full(2, 0.5, dtype=np.float32),
                 anchor_label_encoded=np.ones(2, dtype=np.float32), anchor_capacity_state=np.ones(2, dtype=np.int64))
        data = load_archive(dict(archive_path=str(path), fold="HUST"), ["synthetic_a", "synthetic_b"])
        rows, components = score_arrays(data, "SR111-FLOW", "HUST", 31415)
        require(len(rows) == len(components) == 12, "SYNTHETIC_WINDOW_COUNT")
        for row in components:
            np.testing.assert_allclose(row["trajectory_mse"], row["anchor_squared_error"]
                + row["change_mse"] + row["anchor_change_cross_term"], atol=1e-12)
        np.testing.assert_allclose(rows[0]["MAE"], abs(float(native_decode(1.5) - native_decode(1.0))), atol=0)
        require(rows[0]["points"] == 4900, "FULL_SUPPORT_MUST_EXCLUDE_RECORDS_1_TO_100")
    seed_rows = []
    model_values = {"SR000-FLOW": 4.0, "SR111-FLOW": 2.0,
                    "SR000-DIRECT": 5.0, "SR111-DIRECT": 4.0,
                    "SR000-QUERY": 6.0, "SR111-QUERY": 4.0,
                    "RLinear-VIQ": 7.0, "SR111-AnchorRaw": 1.0, "SR111-AnchorDeep": 1.5}
    for model in MODELS:
        for domain in DOMAINS:
            for identity in ("synthetic_0", "synthetic_1"):
                for seed in SEEDS:
                    value = model_values[model] + SEEDS.index(seed) * 0.1
                    for window in ("full", "near", "tail"):
                        seed_rows.append(dict(model=model, domain=domain, id=identity, seed=seed,
                            window=window, points=100, MAPE=value, MAE=value / 100,
                            RMSE=value / 90, bias=0.0, mse=(value / 90)**2))
    averaged = average_seeds(seed_rows)
    effects, _, seeds, _ = interactions(seed_rows, averaged)
    direct = next(row for row in effects if row["contrast"] == "interaction_flow_vs_direct"
                  and row["metric"] == "MAPE")
    query_effect = next(row for row in effects if row["contrast"] == "interaction_flow_vs_query"
                        and row["metric"] == "MAPE")
    np.testing.assert_allclose([direct["effect"], direct["lower95"], direct["upper97_5"]], 1.0, atol=1e-12)
    np.testing.assert_allclose(query_effect["effect"], 0.0, atol=1e-12)
    require(len(seeds) == len(CONTRASTS) * len(METRICS) * len(SEEDS) * 11 * 3, "SEED_CONTRAST_COUNT")
    near, pair_rows, _, _ = paired_near_far(averaged)
    require(len(near) == len(MODELS) * len(DOMAINS) * 2, "PAIRED_NEAR_FAR_COHORT_COUNT")
    require(len(paired_global(near, "model")) == 2 * len(MODELS), "PAIRED_GLOBAL_COUNT")
    require(len(paired_global(pair_rows, "comparison")) == 2 * len(PAIRS), "PAIRED_GAIN_COUNT")
    return dict(status="PASS_SYNTHETIC_ARRAY_AND_INTERACTION_QA", real_battery_arrays_read=0,
                optimizer_updates=0, bootstrap_replicates=BOOTSTRAPS,
                windows=len(WINDOWS), direct_interaction=direct["effect"],
                query_interaction=query_effect["effect"], native_FP32_conversion_checked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--public-output", type=Path)
    parser.add_argument("--private-output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    if arguments.self_test:
        require(not any((arguments.manifest, arguments.public_output, arguments.private_output)),
                "SELF_TEST_DOES_NOT_ACCEPT_STUDY_PATHS")
        result = self_test()
    else:
        require(all((arguments.manifest, arguments.public_output, arguments.private_output)),
                "MANIFEST_PUBLIC_OUTPUT_PRIVATE_OUTPUT_REQUIRED")
        result = run(arguments.manifest, arguments.public_output, arguments.private_output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
