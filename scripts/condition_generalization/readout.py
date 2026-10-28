"""Sealed, NumPy-only protocol-group readout; no predictor or test reselection.

Per-cell risks are private. Public tables contain protocol/source aggregates.
The driver must finish every registered neural/Ridge selection before opening
test packs or constructing the prediction archives consumed here.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from . import metrics as m

SEEDS = (42, 3407)
CONTRASTS = (("A", "N"), ("A+M", "N+M"), ("N+M", "N"), ("A+M", "A"))
POPULATIONS = ("all", "B_joint")
COUNTS = ("registered_batteries", "population_batteries", "batteries",
          "unsupported_batteries", "points", "groups")
require, mean = m.require, m.mean


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
        indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    require("battery_id" not in keys, "CELL_LEVEL_ROWS_MUST_REMAIN_PRIVATE")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def archive_fields(archive):
    sources = archive.get("sources", archive.get("domains"))
    groups = archive.get("split_groups", archive.get("split_group_ids"))
    require(sources is not None and groups is not None,
            "SOURCE_AND_SPLIT_GROUP_ARCHIVE_IDENTITIES_REQUIRED")
    prediction = archive.get("prediction")
    if "queries" in archive:
        dense = m.dense_from_queries(archive["queries"])
        require(prediction is None or np.array_equal(dense, prediction),
                "FP64_QUERY_INTERPOLATION_REPLAY_CHANGED")
        prediction = dense
    require(prediction is not None, "FROZEN_QUERY_OR_DENSE_PREDICTION_REQUIRED")
    return prediction, archive["target_encoded"], archive["target_mask"], archive["ids"], sources, groups


def support_identity(archive):
    """Bind paired risks to the same targets, support and physical population."""
    _, target, mask, ids, sources, groups = archive_fields(archive)
    mask = m.valid_mask(mask, archive.get("capacity_state"))
    digest = hashlib.sha256()
    for value in (np.asarray(ids).astype(str), np.asarray(sources).astype(str),
                  np.asarray(groups).astype(str), np.asarray(target), np.asarray(mask)):
        contiguous = np.ascontiguousarray(value)
        digest.update(str(contiguous.dtype).encode())
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def score_archive(archive, *, split, model, seed, target_support=None, train_groups=None):
    require(split in ("R", "G1", "G2"), "UNREGISTERED_SPLIT")
    require(seed in SEEDS if model in ("N", "A", "N+M", "A+M") else seed is None,
            "TWO_SEEDS_OR_UNSEEDED_REFERENCE_REQUIRED")
    args = archive_fields(archive)
    state = archive.get("capacity_state")
    certification = archive.get("target_support", target_support)
    if isinstance(certification, np.ndarray) and certification.ndim == 0:
        certification = certification.item()
    require(state is not None or certification == "V1.1", "EXPLICIT_V1_1_SUPPORT_CERTIFICATION_REQUIRED")
    valid = m.valid_mask(args[2], state)
    rows = []
    for population in POPULATIONS:
        members = m.joint_population(valid) if population == "B_joint" else None
        _, risks = m.score(args[0], args[1], valid, *args[3:], members=members)
        for risk in risks:
            risk.update(split=split, model=model, seed=seed, population=population)
            if train_groups is not None:
                # Source-qualified groups are preferred; a flat set remains valid
                # because prepared split_group_ids include the source prefix.
                known = train_groups.get(risk["source_dataset"], ()) if isinstance(train_groups, dict) else train_groups
                risk["train_group_seen"] = risk["split_group_id"] in known
            rows.append(risk)
    return rows


def aggregate_rows(rows):
    """Return source, group and split/seed tables with the actual hierarchy."""
    keys = ("split", "model", "seed", "population")
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[key] for key in keys)].append(row)
    sources, groups, units = [], [], []
    for key, cells in buckets.items():
        meta = dict(zip(keys, key))
        for window, risk in m.aggregate(cells).items():
            flat = {name: value for name, value in risk.items() if name not in ("by_source", "by_group")}
            units.append(dict(meta, window=window, **flat))
            for source, value in risk["by_source"].items():
                sources.append(dict(meta, window=window, source_dataset=source,
                    **{name: item for name, item in value.items() if name != "by_group"}))
            groups.extend(dict(meta, window=window, **value) for value in risk["by_group"].values())
    return sources, groups, units


def overall_rows(unit_rows, *, expected_splits=("G1", "G2")):
    """G risks first, then seed-risk means, never a prediction ensemble."""
    result = []
    by_model = defaultdict(list)
    for row in unit_rows:
        scope = "R" if row["split"] == "R" else "G"
        by_model[(scope, row["model"], row["population"], row["window"])].append(row)
    metric_keys = (*m.METRICS, *("cell_macro_"+name for name in m.METRICS))
    for key, cells in by_model.items():
        scope, model, population, window = key
        seeds = SEEDS if model in ("N", "A", "N+M", "A+M") else (None,)
        splits = ("R",) if scope == "R" else tuple(expected_splits)
        per_seed, missing = [], []
        for seed in seeds:
            chosen = [row for row in cells if row["seed"] == seed]
            observed = {row["split"] for row in chosen}
            if observed != set(splits) or len(chosen) != len(splits):
                missing.extend(f"{split}/{model}/{seed}" for split in splits if split not in observed)
                continue
            metrics = {name: mean(row[name] for row in chosen)
                if all(row[name] is not None for row in chosen) else None for name in metric_keys}
            per_seed.append(dict(scope=scope, model=model, population=population, window=window,
                seed=seed, aggregation="equal_G_risk", splits=list(splits),
                **{name: sum(row[name] for row in chosen) for name in COUNTS}, **metrics))
        result.extend(per_seed)
        complete = len(per_seed) == len(seeds) and not missing
        support_equal = complete and all(len({row[name] for row in per_seed}) == 1 for name in COUNTS)
        result.append(dict(scope=scope, model=model, population=population, window=window,
            seed="mean", aggregation="equal_G_then_equal_seed_risk", seed_count=len(per_seed),
            status="COMPLETE" if complete and support_equal else "EXECUTION_LIMITED",
            missing_units=missing, **{name: per_seed[0][name] if support_equal else None for name in COUNTS},
            **{name: mean(row[name] for row in per_seed)
               if complete and all(row[name] is not None for row in per_seed) else None for name in metric_keys}))
    return result


def _one_contrast(rows, candidate, baseline, *, splits, sources, population, window):
    chosen = [row for row in rows if row["model"] in (candidate, baseline)
              and row["split"] in splits and row["population"] == population and row["window"] == window]
    lookup, missing = {}, []
    for row in chosen:
        key = (row["split"], row["source_dataset"], row["seed"], row["model"])
        cells = lookup.setdefault(key, {})
        require(row["battery_id"] not in cells, "DUPLICATE_PAIRED_CELL")
        cells[row["battery_id"]] = row
    pairs, by_seed_rows = [], []
    for split in splits:
        for source in sources:
            canonical = None
            for seed in SEEDS:
                a = lookup.get((split, source, seed, candidate))
                b = lookup.get((split, source, seed, baseline))
                if not a or not b:
                    for model, values in ((candidate, a), (baseline, b)):
                        if not values:
                            missing.append(f"{split}/{source}/{seed}/{model}:unit_missing")
                    continue
                if set(a) != set(b) or (canonical is not None and set(a) != canonical):
                    missing.append(f"{split}/{source}/{seed}:cell_identity_mismatch")
                    continue
                canonical = set(a)
                for cell in sorted(a):
                    aa, bb = a[cell], b[cell]
                    identity = ("split_group_id", "points", "in_population")
                    if any(aa[name] != bb[name] for name in identity):
                        missing.append(f"{split}/{source}/{seed}:paired_support_mismatch")
                        continue
                    if not aa["in_population"] or not aa["points"]:
                        continue
                    pairs.append(dict(split=split, source_dataset=source, seed=seed,
                        battery_id=cell, split_group_id=aa["split_group_id"], points=aa["points"],
                        candidate_mae=aa["mae"], baseline_mae=bb["mae"]))
                part = [row for row in pairs if row["split"] == split and row["source_dataset"] == source
                        and row["seed"] == seed]
                if not part:
                    missing.append(f"{split}/{source}/{seed}:window_has_no_paired_support")
                    continue
                group_values = []
                for group in sorted({row["split_group_id"] for row in part}):
                    group_cells = [row for row in part if row["split_group_id"] == group]
                    group_values.append(dict(candidate_mae=mean(row["candidate_mae"] for row in group_cells),
                        baseline_mae=mean(row["baseline_mae"] for row in group_cells)))
                by_seed_rows.append(dict(split=split, source_dataset=source, seed=seed,
                    candidate_mae=mean(row["candidate_mae"] for row in group_values),
                    baseline_mae=mean(row["baseline_mae"] for row in group_values)))
    meta = dict(candidate=candidate, baseline=baseline, contrast=candidate+" - "+baseline,
        scope="R" if splits == ("R",) else "G", population=population, window=window,
        expected_splits=list(splits), expected_sources=list(sources))
    if missing:
        return dict(meta, status="EXECUTION_LIMITED", missing=sorted(set(missing))), []
    # Same-cell seed risks must be averaged before building protocol clusters.
    by_cell = defaultdict(list)
    for row in pairs:
        by_cell[(row["split"], row["source_dataset"], row["split_group_id"], row["battery_id"])].append(row)
    cell_means = []
    for key, values in by_cell.items():
        if {row["seed"] for row in values} != set(SEEDS) or len(values) != len(SEEDS) \
                or len({row["points"] for row in values}) != 1:
            return dict(meta, status="EXECUTION_LIMITED", missing=["seed_cell_support_mismatch"]), []
        cell_means.append(dict(zip(("split", "source_dataset", "split_group_id", "battery_id"), key),
            points=values[0]["points"], candidate_mae=mean(row["candidate_mae"] for row in values),
            baseline_mae=mean(row["baseline_mae"] for row in values)))
    clustered = defaultdict(list)
    for row in cell_means:
        clustered[(row["split"], row["source_dataset"], row["split_group_id"])].append(row)
    groups = []
    for key, values in sorted(clustered.items()):
        a, b = (mean(row[name] for row in values) for name in ("candidate_mae", "baseline_mae"))
        groups.append(dict(meta, **dict(zip(("split", "source_dataset", "split_group_id"), key)),
            candidate_mae=a, baseline_mae=b, gain_abs=b-a, batteries=len(values),
            points=sum(row["points"] for row in values)))
    def layer_risk(predicate):
        values = [row for row in by_seed_rows if predicate(row)]
        # Every stratum has one source-macro risk; each source/G/seed gets equal
        # weight. This is algebraically the prescribed G-then-seed hierarchy.
        a, b = (mean(row[name] for row in values) for name in ("candidate_mae", "baseline_mae"))
        return dict(candidate_mae=a, baseline_mae=b, gain_abs=b-a,
                    gain_rel=(b-a)/b if b > 0 else None)
    overall = layer_risk(lambda row: True)
    return dict(meta, status="COMPLETE", missing=[], **overall,
        candidate_minus_baseline=-overall["gain_abs"],
        by_split={split: layer_risk(lambda row, split=split: row["split"] == split) for split in splits},
        by_seed={str(seed): layer_risk(lambda row, seed=seed: row["seed"] == seed) for seed in SEEDS},
        by_source={source: layer_risk(lambda row, source=source: row["source_dataset"] == source) for source in sources},
        tested_groups=len(groups), paired_batteries=len(cell_means),
        points=sum(row["points"] for row in cell_means),
        improved_groups=sum(row["gain_abs"] > 0 for row in groups),
        improved_group_fraction=mean(row["gain_abs"] > 0 for row in groups)), groups


def paired_contrasts(rows, *, expected_splits=("G1", "G2"), expected_sources,
                     metadata_available=True):
    summaries, groups = [], []
    contrasts = CONTRASTS if metadata_available else CONTRASTS[:1]
    for scope, splits in (("G", tuple(expected_splits)), ("R", ("R",))):
        for candidate, baseline in (contrasts if scope == "G" else CONTRASTS[:1]):
            for population in POPULATIONS:
                for window in m.WINDOWS:
                    summary, clustered = _one_contrast(rows, candidate, baseline, splits=splits,
                        sources=tuple(expected_sources), population=population, window=window)
                    summaries.append(summary)
                    groups.extend(clustered)
    return summaries, groups


def bootstrap_pairs(group_pairs, *, resamples=2000, seed=20261028):
    """Frozen-model paired cluster bootstrap within each source x G stratum.

    Input protocol risks already average same-cell seed risks. Draw indices are
    reused for every arm/contrast sharing a stratum and set of protocol groups.
    """
    require(resamples == 2000 and seed == 20261028, "FIXED_PROTOCOL_BOOTSTRAP_REQUIRED")
    experiments, strata_keys = defaultdict(list), set()
    for row in group_pairs:
        key = tuple(row[name] for name in ("scope", "population", "window", "candidate", "baseline"))
        experiments[key].append(row)
    for values in experiments.values():
        for split, source in sorted({(row["split"], row["source_dataset"]) for row in values}):
            ids = tuple(sorted(row["split_group_id"] for row in values
                if row["split"] == split and row["source_dataset"] == source))
            require(ids and len(ids) == len(set(ids)), "UNIQUE_NONEMPTY_PROTOCOL_CLUSTERS_REQUIRED")
            strata_keys.add((split, source, ids))
    rng = np.random.default_rng(seed)
    draws = {key: rng.integers(0, len(key[2]), size=(resamples, len(key[2])))
             for key in sorted(strata_keys)}
    results = []
    for key, values in sorted(experiments.items()):
        per_split = defaultdict(list)
        support = []
        for split, source in sorted({(row["split"], row["source_dataset"]) for row in values}):
            clusters = sorted((row for row in values if row["split"] == split
                and row["source_dataset"] == source), key=lambda row: row["split_group_id"])
            ids = tuple(row["split_group_id"] for row in clusters)
            indices = draws[(split, source, ids)]
            aa = np.asarray([row["candidate_mae"] for row in clusters], dtype=np.float64)[indices].mean(axis=1)
            bb = np.asarray([row["baseline_mae"] for row in clusters], dtype=np.float64)[indices].mean(axis=1)
            per_split[split].append((aa, bb))
            support.append(dict(split=split, source_dataset=source, groups=len(ids),
                                interval_unstable=len(ids) < 6))
        split_values = [(np.stack([a for a, b in values]).mean(axis=0),
                         np.stack([b for a, b in values]).mean(axis=0)) for values in per_split.values()]
        aa = np.stack([a for a, b in split_values]).mean(axis=0)
        bb = np.stack([b for a, b in split_values]).mean(axis=0)
        gain = bb-aa
        low, high = np.quantile(gain, (.025, .975))
        relative = gain/bb if (bb > 0).all() else None
        rel_ci = [float(value) for value in np.quantile(relative, (.025, .975))] if relative is not None else None
        results.append(dict(zip(("scope", "population", "window", "candidate", "baseline"), key),
            gain_abs_ci95=[float(low), float(high)], gain_rel_ci95=rel_ci,
            candidate_minus_baseline_ci95=[float(-high), float(-low)],
            bootstrap_mean_gain_abs=float(gain.mean()), resamples=resamples, seed=seed,
            sampling_unit="split_group_within_source_x_G", support=support,
            interval_unstable=any(row["interval_unstable"] for row in support),
            seed_risks_averaged_before_resampling=True, all_arms_paired=True,
            training_selection_uncertainty_included=False,
            new_source_coverage_guaranteed=False))
    return results


def random_seen_summary(rows):
    selected = [row for row in rows if row["split"] == "R"]
    require(not selected or all("train_group_seen" in row for row in selected),
            "R_TEST_SEEN_UNSEEN_GROUP_TAGS_REQUIRED")
    result = []
    for seen in (True, False):
        source, groups, units = aggregate_rows([row for row in selected if row["train_group_seen"] == seen])
        result.extend(dict(row, train_group_seen=seen, aggregation_level="source") for row in source)
        result.extend(dict(row, train_group_seen=seen, aggregation_level="source_equal_overall") for row in units)
    return result


def validate_selection(path, expected_sha256):
    require(sha(path) == expected_sha256, "SELECTION_COMPLETE_BYTES_CHANGED")
    selection = _read(path)
    require(selection.get("status") in ("COMPLETE", "SELECTION_COMPLETE")
        and selection.get("selection_complete", True) is True, "ALL_SELECTION_STATUSES_MUST_BE_SEALED")
    units = selection.get("units", selection.get("expected_units"))
    require(isinstance(units, list), "SEALED_EXPECTED_SELECTION_UNITS_REQUIRED")
    require(all(unit.get("status") in ("COMPLETE", "FAILED", "EXECUTION_LIMITED", "NO_QUERY_SUPERVISION",
        "SELECTED", "SKIPPED") for unit in units), "UNFINISHED_SELECTION_UNIT")
    identities = [_unit_identity(unit) for unit in units]
    require(len(identities) == len(set(identities)), "DUPLICATE_SEALED_SELECTION_UNIT")
    return selection


def _unit_identity(unit):
    model = unit.get("model", unit.get("arm"))
    require(unit.get("split") in ("R", "G1", "G2") and isinstance(model, str),
            "SEALED_SPLIT_AND_MODEL_REQUIRED")
    seed = unit.get("seed")
    require(seed in SEEDS if model in ("N", "A", "N+M", "A+M") else seed is None,
            "SEALED_UNIT_SEED_CHANGED")
    return unit["split"], model, seed


def registered_units(expected_splits=("G1", "G2"), *, metadata_available=True):
    """Complete protocol matrix, including the zero-training anchor reference."""
    expected = set()
    for split in ("R", *expected_splits):
        arms = ("N", "A") if split == "R" or not metadata_available else ("N", "A", "N+M", "A+M")
        ridges = ("Ridge-S", "Ridge-A") if split == "R" or not metadata_available else (
            "Ridge-S", "Ridge-A", "Ridge-S+M", "Ridge-A+M")
        expected.update((split, arm, seed) for arm in arms for seed in SEEDS)
        expected.update((split, arm, None) for arm in (*ridges, "Anchor"))
    return expected


def run_readout(specs, *, selection_path, selection_sha256, output_dir, private_dir,
                expected_splits=("G1", "G2"), expected_sources, metadata_available=True,
                train_groups=None, scope=None, execution_flags=None):
    """Authenticate the selection barrier before reading any prediction archive."""
    selection = validate_selection(selection_path, selection_sha256)
    sealed_units = selection.get("units", selection.get("expected_units"))
    registered = registered_units(expected_splits, metadata_available=metadata_available)
    require({_unit_identity(unit) for unit in sealed_units} == registered,
            "EXACT_PRESPECIFIED_NEURAL_RIDGE_ANCHOR_SELECTION_MATRIX_REQUIRED")
    successful = {_unit_identity(unit) for unit in sealed_units if unit["status"] in ("COMPLETE", "SELECTED")}
    actual = [_unit_identity(spec) for spec in specs]
    require(len(actual) == len(set(actual)) and set(actual) == successful,
            "TEST_SPECS_MUST_MATCH_ALL_AND_ONLY_SEALED_SUCCESSFUL_SELECTION_UNITS")
    require(bool(expected_sources), "AT_LEAST_ONE_PRESPECIFIED_SOURCE_REQUIRED")
    output_dir, private_dir = Path(output_dir), Path(private_dir)
    completion_path = output_dir/"READOUT_COMPLETE.json"
    if completion_path.exists():
        completion = _read(completion_path)
        require(completion["selection_sha256"] == selection_sha256, "READOUT_IDENTITY_CHANGED")
        require(all(sha(output_dir/name) == digest for name, digest in completion["public_sha256"].items()),
                "COMPLETED_READOUT_ARTIFACT_CHANGED")
        return completion
    rows, hashes, seen_units, inference_failures = [], {}, set(), []
    for spec in specs:
        identity = spec["split"], spec["model"], spec["seed"]
        require(identity not in seen_units, "DUPLICATE_READOUT_UNIT")
        seen_units.add(identity)
        if spec.get("status") == "READOUT_FAILED":
            reason = spec.get("failure_reason")
            require(isinstance(reason, str) and bool(reason), "FAILED_READOUT_REASON_REQUIRED")
            inference_failures.append(dict(split=spec["split"], model=spec["model"], seed=spec["seed"],
                status="READOUT_FAILED", failure_reason=reason,
                exception_type=spec.get("exception_type")))
            continue
        require(spec.get("status", "COMPLETE") == "COMPLETE", "UNKNOWN_TEST_SPEC_STATUS")
        require(sha(spec["path"]) == spec["sha256"], "SELECTED_PREDICTION_ARCHIVE_CHANGED")
        with np.load(spec["path"], allow_pickle=False) as npz:
            archive = {name: npz[name] for name in npz.files}
        support = support_identity(archive)
        require(hashes.setdefault(spec["split"], support) == support,
                "SAME_SPLIT_MODELS_MUST_HAVE_IDENTICAL_TARGETS_AND_SUPPORT")
        rows.extend(score_archive(archive, split=spec["split"], model=spec["model"], seed=spec["seed"],
            target_support=spec.get("target_support"),
            train_groups=(train_groups or {}).get(spec["split"])))
    sources, groups, units = aggregate_rows(rows)
    overall = overall_rows(units, expected_splits=expected_splits)
    contrasts, group_pairs = paired_contrasts(rows, expected_splits=expected_splits,
        expected_sources=expected_sources, metadata_available=metadata_available)
    bootstrap = bootstrap_pairs(group_pairs)
    from .decision import decide
    decision = decide(contrasts, bootstrap, overall=overall, expected_splits=expected_splits,
        expected_sources=expected_sources, metadata_available=metadata_available,
        scope=scope, execution_flags=execution_flags)
    decision["readout_failures"] = inference_failures
    private_dir.mkdir(parents=True, exist_ok=True)
    private_risks = private_dir/"TEST_CELL_RISKS.jsonl"
    with private_risks.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n")
    tables = {"TEST_BY_SOURCE_SPLIT_SEED.csv": sources, "TEST_BY_GROUP.csv": groups,
              "TEST_BY_SPLIT_SEED.csv": units, "TEST_OVERALL.csv": overall,
              "PAIRED_CONTRASTS.csv": contrasts, "PAIRED_PROTOCOL_GROUPS.csv": group_pairs,
              "R_TEST_SEEN_UNSEEN.csv": random_seen_summary(rows)}
    for name, table in tables.items():
        _csv(output_dir/name, table)
    _write(output_dir/"BOOTSTRAP.json", {"status": "COMPLETE", "intervals": bootstrap,
        "resamples": 2000, "seed": 20261028,
        "limitations": "frozen-model protocol-group sampling; train overlap and model-selection uncertainty excluded"})
    _write(output_dir/"RESEARCH_DECISION.json", decision)
    names = [*tables, "BOOTSTRAP.json", "RESEARCH_DECISION.json"]
    completion = dict(status="COMPLETE", selection_sha256=selection_sha256,
        registered_selection_units=len(selection.get("units", selection.get("expected_units"))),
        readout_units=len(specs), scored_readout_units=len(specs)-len(inference_failures),
        readout_failures=inference_failures,
        readout_status="PARTIAL" if inference_failures or len(successful) < len(registered) else "COMPLETE",
        cell_risk_rows=len(rows), support_identity_by_split=hashes,
        aggregation="point_to_cell_to_split_group_to_source_to_G_to_seed_risk",
        public_sha256={name: sha(output_dir/name) for name in names},
        private_sha256={private_risks.name: sha(private_risks)}, private_arrays_published=False)
    _write(completion_path, completion)
    return completion
