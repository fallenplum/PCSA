"""Array-only, seal-gated reporting for the four-arm voltage-state experiment.

Individual identities, targets and paired risks stay in the private directory.
No checkpoint selection, fitting, forward pass or bootstrap is performed here.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TAG = "voltage_state_mamba_v1"
ARMS = ("Direct", "FreeVoltage", "Shared", "Unlinked")
FOLDS = ("ISU_ILCC", "MATR")
SEEDS = (2024, 3407)
WINDOWS = dict(full=(101, 5000), near=(101, 200), mid=(201, 500),
               far800=(501, 800), far1000=(501, 1000), tail=(1001, 5000))
METRICS = ("MAPE", "MAE", "RMSE")
FIELDS = ("ids", "query_records", "prediction_encoded", "anchor_encoded",
          "target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def native(encoded):
    """Preserve the authenticated benchmark's FP32 decode, then score in FP64."""
    return (.8 + .2 * np.asarray(encoded).astype(np.float32)).astype(np.float64)


def dense(queries, prediction):
    return np.stack([np.interp(np.arange(1, 5001), queries, row) for row in prediction])


def cell_metrics(target, score_mask, prediction):
    """Original dense score support; no anchor-valid restriction on main risk."""
    support = score_mask & (target > .01) & (np.arange(5000)[None] >= 100)
    error = prediction - target
    result = {}
    for window, (left, right) in WINDOWS.items():
        mask = support[:, left-1:right]
        residual = error[:, left-1:right]
        truth = target[:, left-1:right]
        count = mask.sum(1)
        denominator = count.clip(1)
        risks = dict(
            MAPE=100 * np.where(mask, np.abs(residual) / np.where(mask, truth, 1.), 0.).sum(1) / denominator,
            MAE=np.where(mask, np.abs(residual), 0.).sum(1) / denominator,
            RMSE=np.sqrt(np.where(mask, residual**2, 0.).sum(1) / denominator),
        )
        result[window] = dict(points=count, **{
            key: np.where(count > 0, value, np.nan) for key, value in risks.items()})
    return result


def _validate_arrays(pack):
    missing = set(FIELDS) - set(pack)
    if missing:
        raise ValueError(f"Missing prediction fields: {sorted(missing)}")
    names = pack["ids"].astype(str)
    n = len(names)
    query = pack["query_records"]
    registered = np.linspace(101, 5000, 128).round().astype(np.int64)
    if (names.ndim != 1 or len(set(names)) != n or n == 0
            or query.shape != (128,) or not np.array_equal(query, registered)
            or pack["prediction_encoded"].shape != (n, 128)
            or pack["target_encoded"].shape != (n, 5000)
            or pack["score_mask"].shape != (n, 5000)
            or pack["score_mask"].dtype != np.bool_
            or pack["score_mask"][:, :100].any()):
        raise ValueError("Prediction geometry, identities, fixed queries or scoring mask changed")
    for key in ("anchor_encoded", "anchor_label_encoded", "anchor_capacity_state"):
        if pack[key].shape not in ((n,), (n, 1)):
            raise ValueError(f"Invalid anchor shape: {key}")
        pack[key] = pack[key].reshape(n)
    target = native(pack["target_encoded"])
    mask = pack["score_mask"]
    anchor_valid = pack["anchor_capacity_state"] == 1
    if (not np.isfinite(pack["prediction_encoded"]).all()
            or not np.isfinite(pack["anchor_encoded"]).all()
            or not np.isfinite(target[mask]).all() or not (target[mask] > .01).all()
            or not mask.any(1).all()
            or not np.isfinite(pack["anchor_label_encoded"][anchor_valid]).all()):
        raise ValueError("Nonfinite selected predictions or illegal observed support")


def _same_support(first, second):
    for field in ("ids", "query_records", "target_encoded", "score_mask",
                  "anchor_label_encoded", "anchor_capacity_state"):
        a, b = first[field], second[field]
        equal = (np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc"
                 else np.array_equal(a, b))
        if not equal:
            raise ValueError(f"Arm/seed scoring support differs: {field}")


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def aggregate_cell_risks(rows):
    """Average fitted seed risks per battery before domain-equal averaging."""
    by_seed, averaged = [], []
    for key, members in _group(rows, ("arm", "fold", "seed", "window")).items():
        supported = [row for row in members if row["points"] > 0]
        by_seed.append(dict(zip(("arm", "fold", "seed", "window"), key),
                            cells=len(supported), points=sum(row["points"] for row in supported),
                            **{metric: _mean([row[metric] for row in supported]) for metric in METRICS}))
    for key, members in _group(rows, ("arm", "fold", "cell", "window")).items():
        if {row["seed"] for row in members} != set(SEEDS) or len(members) != len(SEEDS):
            raise ValueError("Incomplete paired seeds per battery")
        if len({row["points"] for row in members}) != 1:
            raise ValueError("Seed scoring supports differ")
        first = members[0]
        averaged.append(dict(zip(("arm", "fold", "cell", "window"), key),
                             points=first["points"], seeds=len(SEEDS),
                             **{metric: (_mean([row[metric] for row in members])
                                         if first["points"] else None) for metric in METRICS}))
    by_domain = []
    for key, members in _group(averaged, ("arm", "fold", "window")).items():
        supported = [row for row in members if row["points"] > 0]
        by_domain.append(dict(zip(("arm", "fold", "window"), key),
                              cells=len(supported), points=sum(row["points"] for row in supported),
                              seeds=len(SEEDS), **{metric: _mean([row[metric] for row in supported])
                                                   for metric in METRICS}))
    overall = []
    for key, members in _group(by_domain, ("arm", "window")).items():
        available = [row for row in members if row["cells"]]
        overall.append(dict(zip(("arm", "window"), key), domains=len(available),
                            cells=sum(row["cells"] for row in available),
                            points=sum(row["points"] for row in available), seeds=len(SEEDS),
                            **{metric: _mean([row[metric] for row in available]) for metric in METRICS}))
    seed_macro = []
    for key, members in _group(by_seed, ("arm", "seed", "window")).items():
        available = [row for row in members if row["cells"]]
        seed_macro.append(dict(zip(("arm", "seed", "window"), key), domains=len(available),
                               cells=sum(row["cells"] for row in available),
                               **{metric: _mean([row[metric] for row in available]) for metric in METRICS}))
    for row in overall:
        selected = [item for item in seed_macro if item["arm"] == row["arm"]
                    and item["window"] == row["window"]]
        for metric in METRICS:
            values = [item[metric] for item in selected if item[metric] is not None]
            row[metric + "_seed_SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return by_seed, averaged, by_domain, overall, seed_macro


def shared_comparisons(rows, averaged):
    paired = []
    for variant, source in (("individual_seed", rows), ("paired_seed_average", averaged)):
        fields = ("fold", "cell", "window") + (("seed",) if variant == "individual_seed" else ())
        for key, members in _group(source, fields).items():
            arms = {row["arm"]: row for row in members}
            if set(arms) != set(ARMS) or len(members) != len(ARMS):
                raise ValueError("Incomplete four-arm battery pairing")
            shared = arms["Shared"]
            for arm in ARMS:
                if arm == "Shared":
                    continue
                other = arms[arm]
                if other["points"] != shared["points"]:
                    raise ValueError("Paired arm supports differ")
                if not shared["points"]:
                    continue
                for metric in METRICS:
                    gain = other[metric] - shared[metric]
                    paired.append(dict(zip(fields, key), pairing=variant, comparator=arm,
                                       metric=metric, points=shared["points"], gain=gain,
                                       improved=float(gain > 0.), worsened=float(gain < 0.),
                                       tied=float(gain == 0.)))
    public = []
    for variant in ("individual_seed", "paired_seed_average"):
        source = [row for row in paired if row["pairing"] == variant]
        fields = ("comparator", "fold", "window", "metric") + (("seed",) if variant == "individual_seed" else ())
        domain_rows = []
        for key, members in _group(source, fields).items():
            row = dict(zip(fields, key), pairing=variant, scope="domain", cells=len(members),
                       points=sum(item["points"] for item in members),
                       gain=_mean([item["gain"] for item in members]),
                       improved_fraction=_mean([item["improved"] for item in members]),
                       worsened_fraction=_mean([item["worsened"] for item in members]),
                       tied_fraction=_mean([item["tied"] for item in members]))
            domain_rows.append(row)
            public.append(row)
        macro_fields = ("comparator", "window", "metric") + (("seed",) if variant == "individual_seed" else ())
        for key, members in _group(domain_rows, macro_fields).items():
            public.append(dict(zip(macro_fields, key), pairing=variant, scope="equal_domain", fold="ALL",
                               cells=sum(row["cells"] for row in members), domains=len(members),
                               points=sum(row["points"] for row in members),
                               **{field: _mean([row[field] for row in members]) for field in
                                  ("gain", "improved_fraction", "worsened_fraction", "tied_fraction")}))
    return paired, public


def near_tail(paired):
    """Use the very same batteries for both horizons, including improvement rates."""
    cells = []
    for key, members in _group(paired, ("pairing", "comparator", "fold", "cell", "metric", "seed")).items():
        windows = {row["window"]: row for row in members}
        if "near" not in windows or "tail" not in windows:
            continue
        near, tail = windows["near"], windows["tail"]
        cells.append(dict(zip(("pairing", "comparator", "fold", "cell", "metric", "seed"), key),
                          near_points=near["points"], tail_points=tail["points"],
                          near_gain=near["gain"], tail_gain=tail["gain"],
                          both_improved=float(near["gain"] > 0 and tail["gain"] > 0),
                          near_worse_tail_better=float(near["gain"] < 0 and tail["gain"] > 0),
                          near_better_tail_worse=float(near["gain"] > 0 and tail["gain"] < 0),
                          both_worse=float(near["gain"] < 0 and tail["gain"] < 0)))
    public, domains = [], []
    values = ("near_gain", "tail_gain", "both_improved", "near_worse_tail_better",
              "near_better_tail_worse", "both_worse")
    for key, members in _group(cells, ("pairing", "comparator", "fold", "metric", "seed")).items():
        row = dict(zip(("pairing", "comparator", "fold", "metric", "seed"), key), scope="domain",
                   cells=len(members), near_points=sum(x["near_points"] for x in members),
                   tail_points=sum(x["tail_points"] for x in members),
                   **{field: _mean([x[field] for x in members]) for field in values})
        public.append(row)
        domains.append(row)
    for key, members in _group(domains, ("pairing", "comparator", "metric", "seed")).items():
        public.append(dict(zip(("pairing", "comparator", "metric", "seed"), key), scope="equal_domain",
                           fold="ALL", cells=sum(x["cells"] for x in members), domains=len(members),
                           near_points=sum(x["near_points"] for x in members),
                           tail_points=sum(x["tail_points"] for x in members),
                           **{field: _mean([x[field] for x in members]) for field in values}))
    return cells, public


def anchor_summary(rows):
    domains = []
    for key, members in _group(rows, ("arm", "fold", "seed")).items():
        valid = [row for row in members if row["anchor_valid"]]
        error = np.asarray([row["error"] for row in valid], dtype=np.float64)
        truth = np.asarray([row["truth"] for row in valid], dtype=np.float64)
        domains.append(dict(zip(("arm", "fold", "seed"), key), scope="domain",
                            cells=len(members), valid_anchor_cells=len(valid),
                            bias=_mean(error), MAE=_mean(np.abs(error)),
                            RMSE=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            MAPE=_mean(100*np.abs(error)/truth) if len(error) else None))
    return domains


def summarize(lock_path, seal_path, private_root, output_root=None):
    from .source_data import verify_source_seal

    private_root, lock_path, seal_path = Path(private_root), Path(lock_path), Path(seal_path)
    output_root = Path(output_root) if output_root else ROOT / "results" / TAG
    lock = read(lock_path)
    expected = {(fold, arm, seed) for fold in FOLDS for arm in ARMS for seed in SEEDS}
    units = lock.get("units", [])
    actual = {(unit["fold"], unit["arm"], int(unit["seed"])) for unit in units}
    if actual != expected or len(units) != 16:
        raise PermissionError("Exactly the registered two-fold, two-seed, four-arm source run is required")
    # This is deliberately before even opening a target-prediction NPZ.
    lock_digest = verify_source_seal(seal_path, lock_path, private_root / "fits")
    seal = read(seal_path)
    identities, rows, anchors, decomposition, by_fold = [], [], [], [], {}
    for unit in units:
        fold, arm, seed, name = unit["fold"], unit["arm"], int(unit["seed"]), unit["name"]
        if name != f"{fold}__{arm}__{seed}":
            raise ValueError("Prediction unit naming changed")
        archive = private_root / "predictions" / (name + ".npz")
        sidecar = archive.with_suffix(".json")
        receipt = read(sidecar)
        digest = sha(archive)
        selected = seal["selected"][name]["checkpoint_sha256"]
        if (receipt.get("archive_sha256") != digest or receipt.get("lock_sha256") != lock_digest
                or receipt.get("selected_checkpoint_sha256") != selected):
            raise PermissionError(f"Prediction archive identity mismatch: {name}")
        with np.load(archive, allow_pickle=False) as stored:
            pack = {field: stored[field] for field in FIELDS}
        _validate_arrays(pack)
        if fold in by_fold:
            _same_support(by_fold[fold], pack)
        else:
            by_fold[fold] = {field: pack[field].copy() for field in
                             ("ids", "query_records", "target_encoded", "score_mask",
                              "anchor_label_encoded", "anchor_capacity_state")}
        y = native(pack["target_encoded"])
        forecast = dense(pack["query_records"], native(pack["prediction_encoded"]))
        risks = cell_metrics(y, pack["score_mask"], forecast)
        a, a_true = native(pack["anchor_encoded"]), native(pack["anchor_label_encoded"])
        a_valid = pack["anchor_capacity_state"] == 1
        for index, cell in enumerate(pack["ids"].astype(str)):
            valid_anchor = bool(a_valid[index])
            anchor_error = float(a[index] - a_true[index]) if valid_anchor else None
            anchors.append(dict(arm=arm, fold=fold, seed=seed, cell=cell, anchor_valid=valid_anchor,
                                prediction=float(a[index]), truth=float(a_true[index]) if valid_anchor else None,
                                error=anchor_error))
            for window, risk in risks.items():
                count = int(risk["points"][index])
                rows.append(dict(arm=arm, fold=fold, seed=seed, cell=cell, window=window, points=count,
                                 **{metric: float(risk[metric][index]) if count else None for metric in METRICS}))
                if not valid_anchor or not count:
                    continue
                left, right = WINDOWS[window]
                mask = pack["score_mask"][index, left-1:right]
                total_error = forecast[index, left-1:right][mask] - y[index, left-1:right][mask]
                delta_error = total_error - anchor_error
                # A pointwise squared-error identity; unlike main risk this is
                # explicitly restricted to observed anchors, never imputed.
                total_mse = float(np.mean(total_error**2))
                delta_mse = float(np.mean(delta_error**2))
                interaction = float(2*anchor_error*np.mean(delta_error))
                decomposition.append(dict(arm=arm, fold=fold, seed=seed, cell=cell, window=window,
                                          points=count, anchor_error=anchor_error,
                                          future_bias=float(np.mean(total_error)),
                                          delta_bias=float(np.mean(delta_error)), total_MSE=total_mse,
                                          anchor_squared=anchor_error**2, delta_MSE=delta_mse,
                                          interaction=interaction,
                                          closure=total_mse-anchor_error**2-delta_mse-interaction))
        identities.append(dict(unit=name, archive_sha256=digest, sidecar_sha256=sha(sidecar),
                               selected_checkpoint_sha256=selected, cells=len(pack["ids"])))
    by_seed, averaged, by_domain, overall, seed_macro = aggregate_cell_risks(rows)
    pairs, comparisons = shared_comparisons(rows, averaged)
    # Make the seed-average sentinel explicit without treating seeds as cells.
    for row in pairs:
        row.setdefault("seed", "paired_average")
    near_cells, near_public = near_tail(pairs)
    private_summary = private_root / "summary"
    private_outputs = {
        "PER_CELL_METRICS.csv": rows, "SEED_AVERAGED_CELL_METRICS.csv": averaged,
        "PER_CELL_SHARED_COMPARISONS.csv": pairs, "PER_CELL_NEAR_TAIL.csv": near_cells,
        "PER_CELL_ANCHOR.csv": anchors, "PER_CELL_ANCHOR_DELTA.csv": decomposition,
    }
    public_outputs = {
        "DOMAIN_SEED_METRICS.csv": by_seed, "DOMAIN_METRICS.csv": by_domain,
        "EQUAL_DOMAIN_METRICS.csv": overall, "SEED_EQUAL_DOMAIN_METRICS.csv": seed_macro,
        "SHARED_COMPARISONS.csv": comparisons, "SAME_CELL_NEAR_TAIL.csv": near_public,
        "ANCHOR_METRICS.csv": anchor_summary(anchors),
    }
    for name, values in private_outputs.items():
        table(private_summary / name, values)
    for name, values in public_outputs.items():
        table(output_root / name, values)
    result = dict(status="COMPLETE", units=16, folds=list(FOLDS), arms=list(ARMS), seeds=list(SEEDS),
                  lock_sha256=lock_digest, source_seal_sha256=sha(seal_path),
                  code_sha256=sha(__file__), predictions=identities,
                  windows={key: list(value) for key, value in WINDOWS.items()},
                  public_files={name: dict(sha256=sha(output_root/name), rows=len(values))
                                for name, values in public_outputs.items()},
                  private_files={name: dict(sha256=sha(private_summary/name), rows=len(values))
                                 for name, values in private_outputs.items()},
                  target_prediction_archives_read_after_verified_source_seal=16,
                  model_forward_calls=0, optimizer_updates=0, bootstrap_replicates=0,
                  aggregation="battery risk averaged over two fitted seeds; then within-fold battery mean; then equal fold mean",
                  uncertainty="Sample SD of the two fitted-seed equal-domain risks only; no confidence interval",
                  units_note="MAE/RMSE use native SOH fraction; MAPE uses percent; gain=comparator minus Shared",
                  support_note="Main risk uses original score_mask; anchor/delta decomposition uses observed anchor only",
                  overlap_note="far800 (501-800) is a subset of far1000 (501-1000)",
                  scientific_limit="Two historically exposed domains and two seeds do not establish independent generalization")
    write_json(output_root / "SUMMARY_RECEIPT.json", result)
    return result


def self_test():
    q = np.linspace(101, 5000, 128).round().astype(np.int64)
    p = np.stack((np.linspace(1., .7, 128), np.linspace(.9, .6, 128)))
    y = dense(q, p)
    mask = np.ones((2, 5000), dtype=bool)
    mask[:, :100] = False
    mask[1, 1000:] = False
    risk = cell_metrics(y, mask, y)
    assert risk["full"]["points"].tolist() == [4900, 900]
    assert risk["tail"]["points"].tolist() == [4000, 0]
    assert np.isnan(risk["tail"]["MAE"][1])
    assert max(float(np.nanmax(value[metric])) for value in risk.values() for metric in METRICS) == 0.
    # Deliberately unequal domain sizes distinguish macro from pooled risk.
    synthetic = []
    for arm in ARMS:
        for fold, count, base in (("ISU_ILCC", 2, 1.), ("MATR", 1, 5.)):
            for seed, offset in ((2024, 0.), (3407, 2.)):
                for cell in range(count):
                    for window in WINDOWS:
                        val = base + offset + (0 if arm == "Shared" else 1)
                        synthetic.append(dict(arm=arm, fold=fold, seed=seed, cell=str(cell),
                                              window=window, points=1, MAPE=val, MAE=val, RMSE=val))
    _, averaged, _, macro, _ = aggregate_cell_risks(synthetic)
    assert next(row for row in macro if row["arm"] == "Shared" and row["window"] == "full")["MAPE"] == 4.
    paired, comparisons = shared_comparisons(synthetic, averaged)
    for row in paired:
        row.setdefault("seed", "paired_average")
    near_cells, near_rows = near_tail(paired)
    assert near_cells and near_rows
    assert all(row["gain"] == 1. for row in comparisons)
    assert all(row["both_improved"] == 1. for row in near_rows)
    # Reproduce the previous scorer, including original FP32 decode semantics.
    from ..shared_degradation_state_v1.fit import native as old_native, metrics as old_metrics
    encoded = np.asarray([[-1.1, 0., 1.2]], dtype=np.float64)
    assert np.array_equal(native(encoded), old_native(encoded))
    original = old_metrics(y, mask, y+.01)
    ours = cell_metrics(y, mask, y+.01)
    for window in WINDOWS:
        for key in ("points", *METRICS):
            assert np.array_equal(original[window][key], ours[window][key], equal_nan=True)
    return dict(status="PASS", optimizer_updates=0, target_archive_reads=0,
                checks=["original_fp32_decode", "original_six_window_metrics", "missing_tail_support",
                        "equal_domain_not_pooled_cells", "paired_seed_before_domain",
                        "same_cell_near_tail", "positive_gain_direction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT/"research"/TAG/"SOURCE_EXECUTION_LOCK.json")
    parser.add_argument("--seal", type=Path, default=ROOT/"research"/TAG/"SOURCE_SELECTIONS_SEALED.json")
    parser.add_argument("--private", type=Path, default=ROOT/".cache"/TAG)
    parser.add_argument("--output", type=Path, default=ROOT/"results"/TAG)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test() if args.self_test else summarize(args.lock, args.seal, args.private, args.output)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
