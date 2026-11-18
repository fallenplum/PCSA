"""Matched target comparisons from certified saved predictions, without model calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.sr111_physical_view_v1 import evaluate as scorer


ROOT = Path(__file__).resolve().parents[2]
OLD_TAG = "sr111_physical_view_v1"
TAG = "sr111_fusion_attribution_v2"
FOLDS = {"MATR": 103, "HUST": 44, "MICH": 30, "ISU_ILCC": 142}
SEEDS = (11, 22, 33)
METRICS = ("MAPE", "MAE", "RMSE")
ANCHOR_METRICS = ("anchor_error", "anchor_MAE", "anchor_MSE", "change_MAE", "change_RMSE",
                  "change_signed_bias", "change_MSE", "MSE_cross_term", "trajectory_MSE")
IDENTITY_FIELDS = ("ids", "domains", "target_encoded", "score_mask", "anchor_label_encoded",
                   "anchor_capacity_state", "query_records")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return scorer.c.sha(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def unit_name(fold, seed, arm):
    return f"{fold}_{arm}_seed{seed}"


def require_matrix(root):
    path = root / "configs" / TAG / "UNITS.json"
    units = read_json(path)
    expected = {unit_name(fold, seed, "F0"): (fold, seed) for fold in FOLDS for seed in SEEDS}
    actual = {row["name"]: (row["fold"], row["seed"]) for row in units}
    if (len(units) != 12 or actual != expected or any(
            row["arm"] != "F0" or row["max_successful_updates"] != 4000 for row in units)):
        raise ValueError("The fixed twelve-unit F0 registration is required before target analysis")
    return sha(path)


def _target_pack(root, tag, unit, seal, *, prior):
    public = root / "results" / tag
    private = root / ".cache" / tag / "evaluations" / unit
    fit_path = public / "fits" / (unit + ".json")
    if sha(fit_path) != seal["fit_receipt_sha256"][unit]:
        raise ValueError(f"Fit receipt differs from source seal for {unit}")
    fit = read_json(fit_path)
    receipt_path = public / "evaluation_receipts" / (unit + ".json")
    receipt = read_json(receipt_path)
    score = receipt["roles"]["target"]
    archive = private / "target.npz"
    if (fit["status"] != "COMPLETE" or receipt["status"] != "COMPLETE"
            or receipt["unit"]["name"] != unit or fit["unit"]["name"] != unit
            or receipt["selected_checkpoint_sha256"] != fit["selected_checkpoint_sha256"]
            or score["archive_sha256"] != sha(archive)):
        raise ValueError(f"Evaluation identity differs from source-selected unit {unit}")
    if prior:
        strata = private / "target_cells.csv"
        if sha(strata) != score["cell_metrics_sha256"]:
            raise ValueError(f"Original coverage metadata hash differs for {unit}")
    return archive, private, {"archive_sha256": score["archive_sha256"], "receipt_sha256": sha(receipt_path)}


def array_identity(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{array.dtype.str}|{array.shape}|".encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def read_arrays(path, fold, seed, arm, existing_identity, coverage=None):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in IDENTITY_FIELDS}
        ids = arrays["ids"].astype(str)
        if len(ids) != FOLDS[fold] or set(arrays["domains"].astype(str)) != {fold}:
            raise ValueError(f"Fixed cohort size or source differs for {fold}")
        observed = {key: array_identity(value) for key, value in arrays.items()}
        if existing_identity is not None and existing_identity != observed:
            raise ValueError(f"Ordered battery, target, mask, anchor or query identity differs in {fold}")
        prediction, anchor = archive["prediction"], archive["anchor"]
    _, cells = scorer.score_soh(prediction, arrays["target_encoded"], arrays["score_mask"],
                                arrays["domains"], ids)
    anchors = scorer.anchor_change_decomposition(
        prediction, anchor, arrays["target_encoded"], arrays["anchor_label_encoded"],
        arrays["score_mask"], arrays["anchor_capacity_state"] == 1, arrays["domains"], ids)
    for row in cells:
        row.update(arm=arm, seed=seed, physical_support_any=coverage[row["battery_id"]])
    for row in anchors:
        row.update(arm=arm, seed=seed, physical_support_any=coverage[row["battery_id"]])
    return cells, anchors, observed


def read_coverage(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["window"] == "full"]
    if any(row["physical_support_any"] not in ("True", "False") for row in rows):
        raise ValueError("Unexpected representation of physical support")
    return {row["battery_id"]: row["physical_support_any"] == "True" for row in rows}


def read_private_rows(path, numeric):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["seed"], row["points"] = int(row["seed"]), int(row["points"])
        row["physical_support_any"] = row["physical_support_any"] == "True"
        for key in numeric:
            row[key] = float(row[key]) if row[key] else None
    return rows


def _read_s0(root, old_root, matrix_hash):
    private = root / ".cache" / TAG / "s0_1"
    cells_file, anchors_file = private / "cells.csv", private / "anchors.csv"
    receipt_path = private / "REPLAY.json"
    old_seal_path = old_root / "research" / OLD_TAG / "report" / "SOURCE_SELECTIONS_SEALED.json"
    old_seal = read_json(old_seal_path)
    if old_seal["status"] != "ALL_72_SOURCE_SELECTIONS_SEALED":
        raise ValueError("The sealed prior 72-unit run is required")
    fixed = {"registration_sha256": matrix_hash, "prior_source_seal_sha256": sha(old_seal_path),
             "scorer_sha256": sha(Path(scorer.__file__)), "analysis_sha256": sha(Path(__file__))}
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if (any(receipt[key] != value for key, value in fixed.items())
                or receipt["cells_sha256"] != sha(cells_file)
                or receipt["anchors_sha256"] != sha(anchors_file)):
            raise ValueError("Cached S0.1 certificate or metrics bytes differ")
        return (read_private_rows(cells_file, METRICS), read_private_rows(anchors_file, ANCHOR_METRICS),
                receipt)

    cells, anchors, sources, identities = [], [], {}, {}
    for fold, size in FOLDS.items():
        coverage = None
        for seed in SEEDS:
            for arm in ("O", "F"):
                unit = unit_name(fold, seed, arm)
                archive, folder, sources[unit] = _target_pack(old_root, OLD_TAG, unit, old_seal, prior=True)
                current = read_coverage(folder / "target_cells.csv")
                if len(current) != size or (coverage is not None and current != coverage):
                    raise ValueError(f"Physical coverage cohort differs for {unit}")
                coverage = current
                cell_rows, anchor_rows, identities[fold] = read_arrays(
                    archive, fold, seed, arm, identities.get(fold), coverage)
                cells.extend(cell_rows)
                anchors.extend(anchor_rows)
    write_csv(cells_file, cells)
    write_csv(anchors_file, anchors)
    receipt = dict(fixed, prior_target_evaluations=sources, target_cohort_arrays=identities,
                   cells_sha256=sha(cells_file), anchors_sha256=sha(anchors_file))
    write_json(receipt_path, receipt)
    return cells, anchors, receipt


def _read_f0(root, cells, anchors, s0):
    seal_path = root / "research" / TAG / "SOURCE_SELECTIONS_SEALED.json"
    seal = read_json(seal_path)
    names = {unit_name(fold, seed, "F0") for fold in FOLDS for seed in SEEDS}
    if seal["status"] != "ALL_12_F0_SOURCE_SELECTIONS_SEALED" or set(seal["fit_receipt_sha256"]) != names:
        raise ValueError("Complete F0 source seal required before comparing target evaluations")
    sources = {}
    for fold in FOLDS:
        coverage = {row["battery_id"]: row["physical_support_any"] for row in cells
                    if row["domain"] == fold and row["arm"] == "O" and row["seed"] == SEEDS[0]
                    and row["window"] == "full"}
        for seed in SEEDS:
            unit = unit_name(fold, seed, "F0")
            archive, _, sources[unit] = _target_pack(root, TAG, unit, seal, prior=False)
            cell_rows, anchor_rows, _ = read_arrays(
                archive, fold, seed, "F0", s0["target_cohort_arrays"][fold], coverage)
            cells.extend(cell_rows)
            anchors.extend(anchor_rows)
    return sources, sha(seal_path)


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def mean_if_present(values):
    values = list(values)
    return mean(values) if values and None not in values else None


def summarize_domains(cells):
    domain = []
    for (arm, fold, seed, window), rows in grouped(cells, "arm", "domain", "seed", "window").items():
        supported = [row for row in rows if row["points"]]
        domain.append(dict(arm=arm, domain=fold, seed=seed, window=window, registered_cells=len(rows),
                           cells=len(supported), points=sum(row["points"] for row in supported),
                           **{metric: mean_if_present(row[metric] for row in supported) for metric in METRICS}))
    return domain


def summarize_aggregate(domain):
    seeded = []
    for (arm, seed, window), rows in grouped(domain, "arm", "seed", "window").items():
        cells = sum(row["cells"] for row in rows)
        present = [row for row in rows if row["cells"]]
        if len(rows) != len(FOLDS):
            raise ValueError("Every arm/seed/window requires the complete registered domain list")
        for mode in ("four_domain_equal", "all_cell_equal"):
            if mode == "four_domain_equal":
                values = {key: mean_if_present(row[key] for row in rows) for key in METRICS}
            else:
                values = {key: sum(row[key] * row["cells"] for row in present) / cells if cells else None
                          for key in METRICS}
            seeded.append(dict(arm=arm, seed=seed, window=window, aggregation=mode,
                               supported_domains=len(present), cells=cells,
                               points=sum(row["points"] for row in rows), **values))
    summaries = []
    for (arm, window, mode), rows in grouped(seeded, "arm", "window", "aggregation").items():
        if {row["seed"] for row in rows} != set(SEEDS) or len({row["cells"] for row in rows}) != 1:
            raise ValueError("Three identical seeded scoring supports are required")
        summary = dict(rows[0], seed="mean")
        for key in METRICS:
            values = [row[key] for row in rows]
            summary[key] = mean_if_present(values)
            summary[key + "_seed_SD"] = stdev(values) if None not in values else None
        summaries.append(summary)
    return [dict(row, **{key + "_seed_SD": None for key in METRICS}) for row in seeded] + summaries


def risk_reduction(values, control, candidate):
    left, right = values[control], values[candidate]
    return left - right if left is not None and right is not None else None


def component_differences(domain, aggregate):
    rows = [dict(row, aggregation="within_domain_cell_equal") for row in domain] + aggregate
    out = []
    for key, part in grouped(rows_with_domains(rows), "aggregation", "domain", "window", "seed").items():
        by_arm = {row["arm"]: row for row in part}
        if set(by_arm) != {"O", "F0", "F"} or len({(row["cells"], row["points"]) for row in part}) != 1:
            raise ValueError("Component comparisons require matched O/F0/F scoring support")
        for metric in METRICS:
            values = {arm: row[metric] for arm, row in by_arm.items()}
            structure = risk_reduction(values, "O", "F0")
            physical = risk_reduction(values, "F0", "F")
            total = risk_reduction(values, "O", "F")
            difference = abs(total - (structure + physical)) if total is not None else None
            if difference is not None and difference > 1e-12:
                raise ValueError("Additive difference replay failed")
            out.append(dict(zip(("aggregation", "domain", "window", "seed"), key), metric=metric,
                            units="percentage_points" if metric == "MAPE" else "native_SOH",
                            cells=part[0]["cells"], points=part[0]["points"], **values,
                            delta_structure=structure, delta_physical_package=physical, delta_total=total,
                            additive_absolute_residual=difference))
    return out


def rows_with_domains(rows):
    return [dict(row, domain=row.get("domain", "ALL")) for row in rows]


def paired_cell_deltas(cells, comparisons):
    out = []
    for (fold, name, window), part in grouped(cells, "domain", "battery_id", "window").items():
        by_arm = grouped(part, "arm")
        if len({(row["points"], row["physical_support_any"]) for row in part}) != 1:
            raise ValueError("All fitted arms must score identical battery points and coverage strata")
        points = part[0]["points"]
        for candidate, control in comparisons:
            values = {}
            for arm in (candidate, control):
                matches = by_arm[(arm,)]
                if len(matches) != len(SEEDS) or {row["seed"] for row in matches} != set(SEEDS):
                    raise ValueError("Exactly three fitted risks are required per arm and battery")
                values[arm] = {row["seed"]: row for row in matches}
            for metric in METRICS:
                delta = mean(values[control][seed][metric] - values[candidate][seed][metric]
                             for seed in SEEDS) if points else None
                out.append(dict(domain=fold, battery_id=name, window=window, candidate=candidate,
                                control=control, metric=metric, points=points,
                                physical_support_any=part[0]["physical_support_any"], improvement=delta))
    return out


def strata_summaries(paired):
    out = []
    for key, rows in grouped(paired, "candidate", "control", "domain", "window", "metric").items():
        for stratum, part in (("all", rows), ("physical_supported", [r for r in rows if r["physical_support_any"]]),
                              ("physical_fallback", [r for r in rows if not r["physical_support_any"]])):
            supported = [row for row in part if row["points"]]
            changes = [row["improvement"] for row in supported]
            benefits = [value for value in changes if value > 0]
            costs = [value for value in changes if value < 0]
            out.append(dict(zip(("candidate", "control", "domain", "window", "metric"), key),
                            physical_support=stratum, registered_cells=len(part), cells=len(changes),
                            points=sum(row["points"] for row in supported), improved=len(benefits),
                            worsened=len(costs), tied=len(changes) - len(benefits) - len(costs),
                            improved_fraction=len(benefits) / len(changes) if changes else None,
                            mean_improvement=mean_if_present(changes),
                            median_improvement=float(np.median(changes)) if changes else None,
                            mean_among_improved=mean_if_present(benefits), mean_among_worsened=mean_if_present(costs)))
    return out


def same_battery_horizons(paired):
    out = []
    for key, rows in grouped(paired, "candidate", "control", "domain", "metric").items():
        windows = {(row["battery_id"], row["window"]): row for row in rows if row["points"]}
        observed_ids = {key[0] for key in windows}
        for future in ("far1000", "tail"):
            near_ids = {name for name in observed_ids if (name, "near") in windows}
            future_ids = {name for name in observed_ids if (name, future) in windows}
            names = sorted(near_ids & future_ids)
            near, far = ([windows[name, window] for name in names] for window in ("near", future))
            paired_values = [(front["improvement"], back["improvement"]) for front, back in zip(near, far)]
            out.append(dict(zip(("candidate", "control", "domain", "metric"), key), horizon=future,
                            near_supported_cells=len(near_ids), horizon_supported_cells=len(future_ids),
                            cells=len(names), near_points=sum(row["points"] for row in near),
                            horizon_points=sum(row["points"] for row in far),
                            near_improvement=mean_if_present(front for front, _ in paired_values),
                            horizon_improvement=mean_if_present(back for _, back in paired_values),
                            both_improved_fraction=(mean(front > 0 and back > 0 for front, back in paired_values)
                                                    if names else None),
                            conflicting_directions_fraction=(mean(front * back < 0 for front, back in paired_values)
                                                             if names else None)))
    return out


def summarize_anchor(anchors, arms):
    by_arm = grouped(anchors, "arm", "domain", "seed", "window")
    result = []
    for fold in FOLDS:
        for seed in SEEDS:
            for window in scorer.WINDOWS:
                prior_support = None
                for arm in arms:
                    rows = by_arm[arm, fold, seed, window]
                    support = {row["battery_id"]: row["points"] for row in rows}
                    if prior_support is not None and support != prior_support:
                        raise ValueError("Anchor decomposition requires identical scoring support")
                    prior_support = support
                    result.append(dict(arm=arm, domain=fold, seed=seed, window=window, cells=len(rows),
                                       points=sum(support.values()), **{metric: mean_if_present(
                                           row[metric] for row in rows) for metric in ANCHOR_METRICS}))
    return result


def run_analysis(stage, old_root, root=ROOT):
    if stage not in ("s0", "final"):
        raise ValueError("Unknown experiment stage")
    matrix_hash = require_matrix(root)
    cells, anchors, s0 = _read_s0(root, old_root, matrix_hash)
    private = root / ".cache" / TAG / "analysis"
    output = root / "results" / TAG
    sources, seal_hash = {}, None
    comparisons = [("F", "O")]
    arms = ("O", "F")
    if stage == "final":
        sources, seal_hash = _read_f0(root, cells, anchors, s0)
        arms = ("O", "F0", "F")
        comparisons.extend((("F0", "O"), ("F", "F0")))
    else:
        output /= "s0_1"
    domain = summarize_domains(cells)
    aggregate = summarize_aggregate(domain)
    paired = paired_cell_deltas(cells, comparisons)
    write_csv(private / stage / "CELL_RISK_DIFFERENCES_AVERAGED_ACROSS_SEEDS.csv", paired)
    if stage == "final":
        write_csv(private / stage / "CELL_SCORES.csv", cells)
        write_csv(private / stage / "CELL_ANCHOR_CHANGE.csv", anchors)
    values = {"FUSION_DOMAIN_SEED_WINDOW.csv": domain, "FUSION_AGGREGATE_WINDOW.csv": aggregate,
              "FUSION_CELL_IMPROVEMENT.csv": strata_summaries(paired),
              "FUSION_SAME_CELL_HORIZONS.csv": same_battery_horizons(paired),
              "FUSION_ANCHOR_CHANGE.csv": summarize_anchor(anchors, arms)}
    if stage == "final":
        values["FUSION_COMPONENT_DIFFERENCES.csv"] = component_differences(domain, aggregate)
    for name, rows in values.items():
        write_csv(output / name, rows)
    receipt = dict(status="COMPLETE", stage=stage, frozen_registration_sha256=matrix_hash,
                   seeded_units=len(arms) * len(FOLDS) * len(SEEDS), fixed_full_cohort_cells=sum(FOLDS.values()),
                   old_target_evaluations_reused=s0["prior_target_evaluations"],
                   f0_target_evaluations=sources, f0_source_seal_sha256=seal_hash,
                   score_operator_sha256=sha(Path(scorer.__file__)),
                   analysis_operator_sha256=sha(Path(__file__)),
                   analysis_forward_calls=0, analysis_optimizer_updates=0, confidence_intervals_computed=False,
                   tables={name: {"rows": len(rows), "sha256": sha(output / name)}
                           for name, rows in values.items()})
    write_json(output / "FUSION_ANALYSIS_RECEIPT.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("s0", "final"))
    parser.add_argument("--old-root", type=Path, required=True)
    options = parser.parse_args()
    result = run_analysis(options.stage, options.old_root.resolve())
    print(result["status"], result["stage"], result["seeded_units"], flush=True)
