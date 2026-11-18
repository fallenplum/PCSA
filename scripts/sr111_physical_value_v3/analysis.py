"""Five-model matched evaluation from certified saved arrays, with zero forwards."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scripts.sr111_fusion_attribution_v2 import analysis as previous


ROOT = Path(__file__).resolve().parents[2]
TAG = "sr111_physical_value_v3"
V1_TAG = "sr111_physical_view_v1"
V2_TAG = "sr111_fusion_attribution_v2"
FOLDS = previous.FOLDS
SEEDS = previous.SEEDS
METRICS = previous.METRICS
ARMS = ("O", "F0", "F", "F_MASK", "F_VIQ")
NEW_ARMS = ("F_MASK", "F_VIQ")
COMPARISONS = (("F", "F_MASK"), ("F", "F_VIQ"), ("F_MASK", "F0"),
               ("F_VIQ", "F0"), ("F", "F0"), ("F", "O"))


def require_matrix(root):
    path = root / "configs" / TAG / "UNITS.json"
    units = previous.read_json(path)
    expected = {previous.unit_name(fold, seed, arm): (fold, seed, arm)
                for fold in FOLDS for seed in SEEDS for arm in NEW_ARMS}
    actual = {row["name"]: (row["fold"], row["seed"], row["arm"]) for row in units}
    if len(units) != 24 or actual != expected or any(
            row["max_successful_updates"] != 4000 for row in units):
        raise ValueError("The fixed 24-unit F_MASK/F_VIQ registration is required")
    return previous.sha(path)


def source_seals(v1_root, v2_root):
    paths = {
        V1_TAG: v1_root / "research" / V1_TAG / "report" / "SOURCE_SELECTIONS_SEALED.json",
        V2_TAG: v2_root / "research" / V2_TAG / "SOURCE_SELECTIONS_SEALED.json",
    }
    seals = {tag: previous.read_json(path) for tag, path in paths.items()}
    if (seals[V1_TAG]["status"] != "ALL_72_SOURCE_SELECTIONS_SEALED"
            or seals[V2_TAG]["status"] != "ALL_12_F0_SOURCE_SELECTIONS_SEALED"):
        raise ValueError("Both certified prior source selections must be sealed")
    return seals, {tag: previous.sha(path) for tag, path in paths.items()}


def read_prior(v1_root, v2_root):
    """Authenticate and replay the three existing arms without copying archives."""
    seals, seal_hashes = source_seals(v1_root, v2_root)
    cells, anchors, provenance, identities, all_coverage = [], [], {}, {}, {}
    for fold, size in FOLDS.items():
        coverage = None
        for seed in SEEDS:
            for arm in ARMS[:3]:
                home, tag = (v2_root, V2_TAG) if arm == "F0" else (v1_root, V1_TAG)
                unit = previous.unit_name(fold, seed, arm)
                archive, folder, provenance[unit] = previous._target_pack(
                    home, tag, unit, seals[tag], prior=arm != "F0")
                if arm != "F0":
                    current = previous.read_coverage(folder / "target_cells.csv")
                    if len(current) != size or (coverage is not None and current != coverage):
                        raise ValueError(f"Prior physical-support membership differs for {unit}")
                    coverage = current
                if coverage is None:
                    raise ValueError("Read original coverage before other arms")
                part, decomposed, identities[fold] = previous.read_arrays(
                    archive, fold, seed, arm, identities.get(fold), coverage)
                cells.extend(part)
                anchors.extend(decomposed)
        all_coverage[fold] = coverage
    return cells, anchors, provenance, identities, all_coverage, seal_hashes


def read_new(root, identities, coverage):
    seal_path = root / "research" / TAG / "SOURCE_SELECTIONS_SEALED.json"
    seal = previous.read_json(seal_path)
    expected = {previous.unit_name(fold, seed, arm)
                for fold in FOLDS for seed in SEEDS for arm in NEW_ARMS}
    if (seal["status"] != "ALL_24_SOURCE_SELECTIONS_SEALED"
            or set(seal["fit_receipt_sha256"]) != expected):
        raise ValueError("All 24 source selections must be sealed before new target scoring")
    cells, anchors, provenance = [], [], {}
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in NEW_ARMS:
                unit = previous.unit_name(fold, seed, arm)
                archive, _, provenance[unit] = previous._target_pack(root, TAG, unit, seal, prior=False)
                part, decomposed, _ = previous.read_arrays(
                    archive, fold, seed, arm, identities[fold], coverage[fold])
                cells.extend(part)
                anchors.extend(decomposed)
    return cells, anchors, provenance, previous.sha(seal_path)


def comparisons(domain, aggregate, pairs):
    """Risk differences retain domain, seed, aggregation and absent-window support."""
    within = [dict(row, aggregation="within_domain_cell_equal") for row in domain]
    for (_, fold, window), rows in previous.grouped(domain, "arm", "domain", "window").items():
        if {row["seed"] for row in rows} != set(SEEDS):
            raise ValueError("All three fitted seeds are required")
        summary = dict(rows[0], seed="mean", aggregation="within_domain_cell_equal")
        summary.update({metric: previous.mean_if_present(row[metric] for row in rows) for metric in METRICS})
        within.append(summary)
    result = []
    for key, rows in previous.grouped(previous.rows_with_domains(within + aggregate),
                                      "aggregation", "domain", "window", "seed").items():
        by_arm = {row["arm"]: row for row in rows}
        for candidate, control in pairs:
            a, b = by_arm[candidate], by_arm[control]
            if (a["cells"], a["points"]) != (b["cells"], b["points"]):
                raise ValueError("Comparison scoring supports differ")
            for metric in METRICS:
                reduction = previous.risk_reduction({candidate: a[metric], control: b[metric]}, control, candidate)
                result.append(dict(zip(("aggregation", "domain", "window", "seed"), key),
                    candidate=candidate, control=control, metric=metric,
                    units="percentage_points" if metric == "MAPE" else "native_SOH",
                    cells=a["cells"], points=a["points"], candidate_risk=a[metric], control_risk=b[metric],
                    improvement=reduction,
                    relative_improvement_percent=(100 * reduction / b[metric]
                                                  if reduction is not None and b[metric] != 0 else None)))
    return result


def verify_prior_replay(v2_root, tables):
    """Check every inherited risk and decomposition against the published v2 tables."""
    result = {}
    for stem, keys in (("DOMAIN_SEED_WINDOW", ("arm", "domain", "seed", "window")),
                       ("AGGREGATE_WINDOW", ("arm", "seed", "window", "aggregation")),
                       ("ANCHOR_CHANGE", ("arm", "domain", "seed", "window"))):
        path = v2_root / "results" / V2_TAG / ("FUSION_" + stem + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            old = list(csv.DictReader(stream))
        current = {tuple(str(row[key]) for key in keys): row for row in tables["VALUE_" + stem + ".csv"]
                   if row["arm"] in ARMS[:3]}
        if len(current) != len(old):
            raise ValueError("Prior table coverage differs")
        maximum = 0.
        for row in old:
            replay = current[tuple(row[key] for key in keys)]
            for field, value in row.items():
                observed = replay[field]
                if value == "":
                    if observed is not None:
                        raise ValueError("Prior NA support changed")
                elif str(observed) != value:
                    residual = abs(float(observed) - float(value))
                    maximum = max(maximum, residual)
                    if residual > 1e-12:
                        raise ValueError(f"Prior risk changed in {path.name}/{field}")
        result[path.name] = {"sha256": previous.sha(path), "rows": len(old),
                             "maximum_absolute_difference": maximum}
    return result


def run_analysis(v1_root, v2_root, *, root=ROOT, stage="final"):
    if stage not in ("prior", "final"):
        raise ValueError("Unknown evaluation stage")
    matrix_hash = require_matrix(root)
    cells, anchors, old_sources, identities, coverage, old_seals = read_prior(v1_root, v2_root)
    new_sources, new_seal_hash = {}, None
    arms = ARMS[:3]
    pairs = tuple(pair for pair in COMPARISONS if set(pair) <= set(arms))
    output = root / "results" / TAG
    if stage == "final":
        part, decomposed, new_sources, new_seal_hash = read_new(root, identities, coverage)
        cells.extend(part)
        anchors.extend(decomposed)
        arms, pairs = ARMS, COMPARISONS
    else:
        output /= "prior_reference"
    domain = previous.summarize_domains(cells)
    aggregate = previous.summarize_aggregate(domain)
    paired = previous.paired_cell_deltas(cells, pairs)
    private = root / ".cache" / TAG / "analysis" / stage
    previous.write_csv(private / "CELL_SCORES.csv", cells)
    previous.write_csv(private / "CELL_ANCHOR_CHANGE.csv", anchors)
    previous.write_csv(private / "CELL_RISK_DIFFERENCES_AVERAGED_ACROSS_SEEDS.csv", paired)
    values = {
        "VALUE_DOMAIN_SEED_WINDOW.csv": domain,
        "VALUE_AGGREGATE_WINDOW.csv": aggregate,
        "VALUE_COMPARISONS.csv": comparisons(domain, aggregate, pairs),
        "VALUE_CELL_IMPROVEMENT.csv": previous.strata_summaries(paired),
        "VALUE_SAME_CELL_HORIZONS.csv": previous.same_battery_horizons(paired),
        "VALUE_ANCHOR_CHANGE.csv": previous.summarize_anchor(anchors, arms),
    }
    replay = verify_prior_replay(v2_root, values)
    for name, rows in values.items():
        previous.write_csv(output / name, rows)
    receipt = dict(status="COMPLETE", stage=stage, frozen_registration_sha256=matrix_hash,
                   seeded_units=len(arms) * len(FOLDS) * len(SEEDS),
                   fixed_full_cohort_cells=sum(FOLDS.values()),
                   old_target_evaluations_reused=old_sources, new_target_evaluations=new_sources,
                   prior_source_seal_sha256=old_seals, new_source_seal_sha256=new_seal_hash,
                   target_cohort_arrays=identities, prior_public_table_replay=replay,
                   score_operator_sha256=previous.sha(Path(previous.scorer.__file__)),
                   reused_summarizer_sha256=previous.sha(Path(previous.__file__)),
                   analysis_operator_sha256=previous.sha(Path(__file__)),
                   comparisons=[dict(candidate=a, control=b) for a, b in pairs],
                   analysis_forward_calls=0, analysis_optimizer_updates=0, confidence_intervals_computed=False,
                   tables={name: {"rows": len(rows), "sha256": previous.sha(output / name)}
                           for name, rows in values.items()})
    previous.write_json(output / "VALUE_ANALYSIS_RECEIPT.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prior", "final"), default="final")
    parser.add_argument("--v1-root", type=Path,
                        default=ROOT.parent / "_sr111_physical_observable_record100_v1")
    parser.add_argument("--v2-root", type=Path,
                        default=ROOT.parent / "_sr111_fusion_attribution_record100_v2")
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args()
    receipt = run_analysis(options.v1_root.resolve(), options.v2_root.resolve(),
                           root=options.root.resolve(), stage=options.stage)
    print(receipt["status"], receipt["stage"], receipt["seeded_units"], flush=True)
