"""Score five model families on common native-SOH supports and fitted seeds."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.sr111_physical_view_v1.evaluate import (
    WINDOWS, anchor_change_decomposition, dense_from_queries, native_soh, score_soh,
)
from . import common as c, io
from .reuse import write_csv

METRICS = ("MAPE", "MAE", "RMSE", "signed_bias")
MODELS = ("F_phys", "F0", "O", "Mamba3-Direct", "TimeV2")
PARAMETERS = dict(zip(MODELS, (110701, 108781, 100525, 177109, 62462025)))


def mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in fields)].append(row)
    return result


def summary(rows, fields, metrics):
    output = []
    for keys, selected in group(rows, fields).items():
        supported = [row for row in selected if row["points"]]
        output.append(dict(zip(fields, keys), cells=len(supported), registered_cells=len(selected),
                           points=sum(row["points"] for row in supported),
                           **{metric: mean(supported, metric) for metric in metrics}))
    return output


def by_cell_across_seeds(rows, metrics):
    fields = ("model", "domain", "battery_id", "window")
    output = []
    for key, selected in group(rows, fields).items():
        if {row["seed"] for row in selected} != set(c.SEEDS) or len(selected) != 3:
            continue
        points = {row["points"] for row in selected}
        if len(points) != 1:
            raise ValueError("Per-battery score support varies across seeds")
        output.append(dict(zip(fields, key), points=points.pop(),
                           **{metric: mean(selected, metric) for metric in metrics}))
    return output


def model_aggregates(cells, domain_seed):
    output = []
    for scope, folds in (("ten_domains", set(c.FOLDS)), ("original_four", set(c.OLD_FOLDS)),
                         ("additional_six", set(c.FOLDS) - set(c.OLD_FOLDS))):
        scoped = [row for row in cells if row["domain"] in folds]
        domains = summary(scoped, ("model", "domain", "window"), METRICS)
        for (model, window), rows in group(domains, ("model", "window")).items():
            domain_complete = {row["domain"] for row in rows} == folds
            for weight in ("domain_equal", "cell_equal"):
                if weight == "domain_equal":
                    selected = rows
                else:
                    selected = [row for row in scoped if (row["model"], row["window"]) == (model, window)]
                supported = sum(row["points"] > 0 for row in rows)
                available = domain_complete and (weight == "cell_equal" or supported == len(folds))
                seed_risks = defaultdict(list)
                for r in domain_seed:
                    if (r["model"], r["window"]) == (model, window) and r["domain"] in folds and r["points"]:
                        seed_risks[r["seed"]].append(r)
                record = dict(model=model, window=window, scope=scope, weighting=weight,
                              registered_domains=len(folds), supported_domains=supported,
                              cells=sum(row["cells"] for row in rows),
                              points=sum(row["points"] for row in rows), parameters=PARAMETERS[model])
                for metric in METRICS:
                    record[metric] = mean(selected, metric) if available else None
                    values = []
                    for seed in c.SEEDS:
                        seed_rows = seed_risks[seed]
                        weights = [r["cells"] if weight == "cell_equal" else 1 for r in seed_rows]
                        value = (float(np.average([r[metric] for r in seed_rows], weights=weights))
                                 if available and seed_rows else None)
                        record[f"{metric}_seed{seed}"] = value
                        if value is not None:
                            values.append(value)
                    record[f"{metric}_seed_SD"] = float(np.std(values, ddof=1)) if len(values) == 3 else None
                output.append(record)
    return output


def paired(cells, supported):
    lookup = {(r["model"], r["domain"], r["battery_id"], r["window"]): r for r in cells}
    deltas, horizons = [], []
    for row in cells:
        if row["model"] != "F_phys" or not row["points"]:
            continue
        domain, cell, window = (row[key] for key in ("domain", "battery_id", "window"))
        for control in MODELS[1:]:
            old = lookup.get((control, domain, cell, window))
            if old is None:
                continue
            assert row["points"] == old["points"]
            delta = {m: old[m] - row[m] for m in METRICS[:3]}
            identity = dict(control=control, domain=domain, window=window, points=row["points"],
                            physical_support=supported[(domain, cell)])
            deltas.append(dict(identity, **delta))
            if window in ("far1000", "tail"):
                new_near = lookup.get(("F_phys", domain, cell, "near"))
                old_near = lookup.get((control, domain, cell, "near"))
                if new_near and old_near and new_near["points"]:
                    assert new_near["points"] == old_near["points"]
                    horizons.append(dict(identity, near_points=new_near["points"], **{
                        f"near_{m}": old_near[m] - new_near[m] for m in METRICS[:3]}, **{
                        f"far_{m}": delta[m] for m in METRICS[:3]}))
    strata = deltas + [dict(row, physical_support="all") for row in deltas]
    strata += [dict(row, domain="all_cells") for row in strata]
    result = []
    for key, rows in group(strata, ("control", "domain", "window", "physical_support")).items():
        row = dict(zip(("control", "domain", "window", "physical_support"), key), cells=len(rows),
                   points=sum(r["points"] for r in rows))
        for metric in METRICS[:3]:
            row[f"{metric}_improvement"] = mean(rows, metric)
            for suffix, rule in (("improved", lambda x: x > 0), ("worsened", lambda x: x < 0),
                                 ("tied", lambda x: x == 0)):
                row[f"{metric}_{suffix}"] = sum(rule(r[metric]) for r in rows)
        result.append(row)
    combined_horizons = horizons + [dict(row, physical_support="all") for row in horizons]
    horizon_groups = group(combined_horizons, ("control", "domain", "window", "physical_support"))
    for model in MODELS[1:]:
        for fold in c.FOLDS:
            for window in ("far1000", "tail"):
                horizon_groups.setdefault((model, fold, window, "all"), [])
    horizon_summary = []
    for key, rows in horizon_groups.items():
        horizon_summary.append(dict(zip(("control", "domain", "window", "physical_support"), key),
            cells=len(rows), near_points=sum(r["near_points"] for r in rows),
            far_points=sum(r["points"] for r in rows),
            **{f"{p}_{m}": mean(rows, f"{p}_{m}") for p in ("near", "far") for m in METRICS[:3]},
            direction_conflicts=sum(r["near_MAPE"] * r["far_MAPE"] < 0 for r in rows)))
    return result, horizon_summary


def get_units():
    c.verify_source_seal()
    reuse = write_reuse_table()
    new = []
    for unit in c.units():
        name = unit["name"]
        path = c.PUBLIC / "evaluation_receipts" / f"{name}.json"
        receipt = c.read(path)
        assert receipt["unit"] == unit and receipt["source_selection_seal_sha256"] == c.sha(
            c.REPORT / "SOURCE_SELECTIONS_SEALED.json")
        new.append(dict(model="F_phys", fold=unit["fold"], seed=unit["seed"],
                        archive=str(c.PRIVATE / "evaluations" / name / "target.npz"),
                        archive_sha256=receipt["outputs"]["target"]["archive_sha256"],
                        receipt_scores=receipt["outputs"]["target"]["scoring"],
                        raw_scaler_sha256=io.benchmark_metadata()[unit["fold"], "scaler.json"],
                        disposition="NEW"))
    return new + [row for row in reuse if row["disposition"] == "REUSE"]


def write_reuse_table():
    existing = c.read(c.PRIVATE / "BASELINE_REUSE_PRIVATE.json")
    fuse = c.read(c.PRIVATE / "FUSE_REUSE_PRIVATE.json")
    for row in fuse:
        row["archive"] = str(c.PRIVATE / "fuse_reuse" / row["fold"] / f"{row['seed']}.npz")
    reuse = existing + fuse
    public_reuse = [{key: value for key, value in row.items() if key not in ("archive", "receipt")}
                    for row in reuse]
    write_csv(c.PUBLIC / "REUSE_TABLE.csv", public_reuse)
    return reuse


def read_prediction(unit, expected_ids):
    path = Path(unit["archive"])
    if c.sha(path) != unit["archive_sha256"]:
        raise ValueError("Target prediction archive is not authenticated")
    with np.load(path, allow_pickle=False) as archive:
        order = np.argsort(archive["ids"].astype(str))
        assert archive["ids"][order].astype(str).tolist() == expected_ids
        assert np.array_equal(archive["query_records"], c.QUERY)
        assert str(archive["scaler_sha256"]) == unit["raw_scaler_sha256"]
        fields = ("ids", "domains", "target_encoded", "score_mask", "prediction", "queries",
                  "learned_anchor", "anchor_label_encoded", "anchor_capacity_state")
        data = {key: archive[key][order] for key in fields}
        for key in ("physical_supported_points", "valid_VIQ_points", "valid_bins", "reference_records"):
            if key in archive.files:
                data[key] = archive[key][order]
    assert set(data["domains"].astype(str)) == {unit["fold"]}
    np.testing.assert_array_equal(dense_from_queries(data["queries"]), data["prediction"])
    return data


def score_all():
    units = get_units()
    source_max = c.read(c.REPORT / "SOURCE_EXECUTION_AUDIT.json")["source_max_supervised_query"]
    cells, anchors, support, examples, status = [], [], {}, {}, []
    range_rows = []
    cohort = io.original_bindings()["cells"]
    identity = {}
    physical_rows = []
    differences = []
    for unit in units:
        fold, model, seed = (unit[key] for key in ("fold", "model", "seed"))
        expected = sorted(name for name, row in cohort.items() if row["domain"] == fold)
        data = read_prediction(unit, expected)
        ids = data["ids"].astype(str)
        keys = ("target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state")
        current = {key: data[key] for key in keys}
        if fold not in identity:
            identity[fold] = current
        np.testing.assert_array_equal(current["score_mask"], identity[fold]["score_mask"])
        np.testing.assert_array_equal(current["target_encoded"][current["score_mask"]],
                                      identity[fold]["target_encoded"][current["score_mask"]])
        np.testing.assert_array_equal(current["anchor_capacity_state"], identity[fold]["anchor_capacity_state"])
        legal_anchor = current["anchor_capacity_state"] == 1
        np.testing.assert_array_equal(current["anchor_label_encoded"][legal_anchor],
                                      identity[fold]["anchor_label_encoded"][legal_anchor])
        if model == "F_phys":
            obs = data["physical_supported_points"]
            valid = data["valid_VIQ_points"]
            for name, count in zip(ids, obs):
                label = "physical_supported" if count else "physical_fallback"
                assert support.setdefault((fold, name), label) == label
            if seed == c.SEEDS[0]:
                physical_rows.append(dict(domain=fold, batteries=len(ids),
                    physically_supported=int((obs > 0).sum()), fallback=int((obs == 0).sum()),
                    total_supported_points=int(obs.sum()), total_valid_VIQ_points=int(valid.sum()),
                    median_battery_fraction=float(np.median(obs / valid.clip(min=1))),
                    median_valid_bin_records=float(np.median(data["valid_bins"])),
                    median_max_reference_records_phase0=float(np.median(data["reference_records"][:, 0].max(1))),
                    median_max_reference_records_phase1=float(np.median(data["reference_records"][:, 1].max(1)))))
        risks, rows = score_soh(data["prediction"], data["target_encoded"], data["score_mask"], data["domains"], ids)
        if model == "F_phys":
            for window, risk in risks.items():
                reference = unit["receipt_scores"][window]
                assert risk["points"] == reference["points"] and risk["cells"] == reference["cells"]
                if risk["points"]:
                    differences.extend(abs(risk["cell_equal"][metric] - reference[metric])
                                       for metric in METRICS[:3])
        cells.extend(dict(row, model=model, seed=seed) for row in rows)
        target = native_soh(data["target_encoded"])
        error = native_soh(data["prediction"]) - target
        coordinate = np.arange(1, target.shape[1] + 1)
        legal = data["score_mask"] & (target > .01) & (coordinate[None] >= 101)
        for region, inside in (("inside", coordinate <= source_max[fold]),
                               ("outside", coordinate > source_max[fold])):
            for i, name in enumerate(ids):
                keep = legal[i] & inside
                e = error[i, keep]
                range_rows.append(dict(model=model, seed=seed, domain=fold, battery_id=name,
                    window=region, points=len(e),
                    MAPE=float(100 * np.mean(np.abs(e) / target[i, keep])) if len(e) else None,
                    MAE=float(np.mean(np.abs(e))) if len(e) else None,
                    RMSE=float(np.sqrt(np.mean(e**2))) if len(e) else None))
        parts = anchor_change_decomposition(data["prediction"], data["learned_anchor"],
            data["target_encoded"], data["anchor_label_encoded"], data["score_mask"],
            data["anchor_capacity_state"] == 1, data["domains"], ids)
        anchors.extend(dict(row, model=model, seed=seed) for row in parts)
        example_ids = sorted(ids, key=lambda name: sha256(f"20261111|{fold}|{name}".encode()).hexdigest())[:3]
        ix = [expected.index(name) for name in example_ids]
        examples[(fold, model, seed)] = dict(truth=native_soh(data["target_encoded"][ix]),
            prediction=native_soh(data["prediction"][ix]), mask=data["score_mask"][ix],
            anchor=native_soh(data["learned_anchor"][ix]), truth_anchor=native_soh(data["anchor_label_encoded"][ix]),
            anchor_state=data["anchor_capacity_state"][ix])
        status.append(dict(model=model, fold=fold, seed=seed, archive_sha256=unit["archive_sha256"]))
    maximum_difference = max(differences)
    if maximum_difference > 1e-12:
        raise ValueError("Independent score replay differs from a target receipt")
    anchor_metrics = tuple(key for key in anchors[0] if key not in (
        "battery_id", "domain", "window", "points", "model", "seed"))
    means = by_cell_across_seeds(cells, METRICS)
    anchor_means = by_cell_across_seeds(anchors, anchor_metrics)
    domain_seed = summary(cells, ("model", "domain", "seed", "window"), METRICS)
    domain = summary(means, ("model", "domain", "window"), METRICS)
    gains, horizons = paired(means, support)
    tables = {
        "DOMAIN_SEED_WINDOW.csv": domain_seed,
        "DOMAIN_WINDOW.csv": domain,
        "PRIMARY_AGGREGATES.csv": model_aggregates(means, domain_seed),
        "CELL_PAIRED_SUPPORT_STRATA.csv": gains, "SAME_CELL_HORIZONS.csv": horizons,
        "ANCHOR_CHANGE.csv": summary(anchors, ("model", "domain", "seed", "window"), anchor_metrics)
                         + summary(anchor_means, ("model", "domain", "window"), anchor_metrics),
        "PHYSICAL_AVAILABILITY.csv": physical_rows,
        "SOURCE_QUERY_RANGE_RISK.csv": summary(range_rows, ("model", "domain", "seed", "window"), METRICS[:3]),
    }
    for filename, rows in tables.items():
        write_csv(c.PUBLIC / filename, rows)
    write_csv(c.PRIVATE / "cell_window_results.csv", cells)
    write_csv(c.PRIVATE / "cell_anchor_change.csv", anchors)
    io.store_pack(c.PRIVATE / "trajectory_examples.npz",
                  {f"{fold}/{model}/{seed}/{key}": value
                   for (fold, model, seed), data in examples.items() for key, value in data.items()})
    c.write(c.REPORT / "SCORING_RECEIPT.json", dict(status="COMPLETE" if len(status) == 150 else "INCOMPLETE",
        units=len(status), expected_units=150, archives=status, common_mask_label_query_verified=True,
        maximum_F_phys_score_replay_difference=maximum_difference,
        bootstrap_draws=0, optimizer_updates=0, tables={name: c.sha(c.PUBLIC / name) for name in tables}))
    print("FIVE_MODEL_SCORE_UNITS", len(status), flush=True)


if __name__ == "__main__":
    score_all()
