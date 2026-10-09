"""Independent M8 OOF completion, paired-effect, and mechanism audit."""
import csv, itertools, statistics
from pathlib import Path
from m8_common import *

ROOT = Path(__file__).resolve().parents[1]


def rd(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _contrast_weights(name, variants):
    first, second = variants
    return {first: -1.0, second: 1.0}


def audit():
    cfg = read_json(LOCK); splits = cv_splits()
    # Formal fits were sealed by the preflight hash before this post-fit audit
    # implementation was filled in.  Use that immutable fit hash for lineage;
    # the current audit source is recorded separately in the completion marker.
    fit_source_hashes = read_json(ROOT / "audit/M8_PREFLIGHT.json")["source_sha256"]
    cell, metrics, per, mans = {}, {}, {}, {}
    expected = list(itertools.product(cfg["cv_folds"], cfg["seeds"], VARIANTS))
    for outer, seed, variant in expected:
        path = run_path(variant, outer, seed)
        marker = read_json(path / "COMPLETE.json")
        manifest = read_json(path / "run_manifest.json")
        assert marker["status"] == manifest["status"] == "COMPLETE"
        assert manifest["outer_test_accessed"] is False
        assert manifest["source_sha256"] == fit_source_hashes
        assert manifest["lock_sha256"] == sha(LOCK)
        assert manifest["lineage"] == splits[outer]["lineage"]
        for name, digest in marker["artifact_sha256"].items():
            assert sha(path / name) == digest
        assert sha(path / "selected_model.pt") == marker["selected_checkpoint_sha256"]
        hist = rd(path / "training_history.csv")
        selected = min(hist, key=lambda row: (float(row["inner_selection_mape_percent"]), int(row["epoch"])))
        assert int(selected["epoch"]) == int(manifest["selected_epoch"])
        rows = rd(path / "assessment_per_battery.csv")
        assert len(rows) == splits[outer]["lineage"]["assessment_count"]
        ids = [row["battery_id"] for row in rows]
        assert len(set(ids)) == len(ids) and ids_hash(ids) == splits[outer]["lineage"]["assessment_ids_hash"]
        score = statistics.mean(statistics.mean(float(row["mape_percent"]) for row in rows if row["dataset"] == domain)
                                for domain in sorted({row["dataset"] for row in rows}))
        stored = read_json(path / "assessment_metrics.json")
        assert abs(score - stored["dataset_macro_mape_percent"]) < 1e-9
        cell[(outer, seed, variant)] = score
        metrics[(outer, seed, variant)] = stored
        per[(outer, seed, variant)] = {row["battery_id"]: row for row in rows}
        mans[(outer, seed, variant)] = manifest

    model_rows = []
    for variant in VARIANTS:
        vals = [cell[(o, s, variant)] for o, s in itertools.product(cfg["cv_folds"], cfg["seeds"])]
        row = {"variant": variant, "cell_count": len(vals), "mean_dataset_macro_mape_percent": statistics.mean(vals),
               "sd_dataset_macro_mape_percent": statistics.pstdev(vals), "min_dataset_macro_mape_percent": min(vals),
               "max_dataset_macro_mape_percent": max(vals)}
        for key in ("h50_mape_percent", "h100_mape_percent", "h200_mape_percent", "h400_mape_percent", "long_mape_percent"):
            values = [metrics[(o, s, variant)][key] for o, s in itertools.product(cfg["cv_folds"], cfg["seeds"])]
            row["mean_" + key] = statistics.mean(values)
        model_rows.append(row)

    summaries, paired, battery_rows, domain_rows = [], [], [], []
    contrasts = cfg["primary_contrasts"]
    gates = {}
    for name, (first, second) in contrasts.items():
        pair_values = []
        horizon_values = {key: [] for key in ("h50_mape_percent", "h100_mape_percent", "h200_mape_percent", "h400_mape_percent", "long_mape_percent")}
        battery_gains, domain_gains = {}, {}
        for outer, seed in itertools.product(cfg["cv_folds"], cfg["seeds"]):
            gain = cell[(outer, seed, first)] - cell[(outer, seed, second)]
            pair_values.append((outer, seed, gain)); paired.append({"contrast": name, "outer": outer, "seed": seed, "gain_pp": gain})
            for key in horizon_values:
                horizon_values[key].append(metrics[(outer, seed, first)][key] - metrics[(outer, seed, second)][key])
            ref = per[(outer, seed, second)]
            for battery_id, ref_row in ref.items():
                gain_b = float(per[(outer, seed, first)][battery_id]["mape_percent"]) - float(ref_row["mape_percent"])
                battery_gains.setdefault(battery_id, []).append(gain_b)
                domain_gains.setdefault(ref_row["dataset"], []).append(gain_b)
        unique_battery = {b: statistics.mean(v) for b, v in battery_gains.items()}
        source_domain = {d: statistics.mean(v) for d, v in domain_gains.items()}
        fold_means = {o: statistics.mean(g for oo, ss, g in pair_values if oo == o) for o in cfg["cv_folds"]}
        seed_means = {s: statistics.mean(g for oo, ss, g in pair_values if ss == s) for s in cfg["seeds"]}
        result = {
            "contrast": name, "first_error_minus_second_error": [first, second],
            "mean_gain_pp": statistics.mean(g for _, _, g in pair_values),
            "positive_pairs": sum(g > 0 for _, _, g in pair_values),
            "positive_outer_fold_means": sum(g > 0 for g in fold_means.values()),
            "positive_seed_means": sum(g > 0 for g in seed_means.values()),
            "outer_fold_gain_pp": {str(k): v for k, v in fold_means.items()},
            "seed_gain_pp": {str(k): v for k, v in seed_means.items()},
            "unique_batteries": len(unique_battery),
            "unique_battery_improved_fraction": statistics.mean(v > 0 for v in unique_battery.values()),
            "unique_battery_median_gain_pp": statistics.median(unique_battery.values()),
            "source_domain_gain_pp": source_domain,
            "maximum_outer_fold_regression_pp": max(0.0, -min(fold_means.values())),
            "maximum_source_domain_regression_pp": max(0.0, -min(source_domain.values())),
            "horizon_gain_pp": {key: statistics.mean(vals) for key, vals in horizon_values.items()},
        }
        thresholds = cfg["gates_for_mechanism_claim"]
        checks = {
            "margin": result["mean_gain_pp"] >= thresholds["minimum_mean_gain_pp"],
            "outer_consistency": result["positive_outer_fold_means"] >= thresholds["minimum_positive_outer_fold_means"],
            "seed_consistency": result["positive_seed_means"] >= thresholds["minimum_positive_seed_means"],
            "paired_consistency": result["positive_pairs"] >= thresholds["minimum_positive_pairs"],
            "battery_coverage": result["unique_battery_improved_fraction"] >= thresholds["minimum_unique_battery_improved_fraction"],
            "outer_risk": result["maximum_outer_fold_regression_pp"] <= thresholds["maximum_outer_fold_regression_pp"],
            "domain_risk": result["maximum_source_domain_regression_pp"] <= thresholds["maximum_source_domain_regression_pp"],
        }
        result["checks"] = checks; result["status"] = "PASS" if all(checks.values()) else "NO_GO"
        gates[name] = result
        summaries.append({k: v for k, v in result.items() if not isinstance(v, (dict, list))})
        for battery_id, gain in unique_battery.items():
            battery_rows.append({"contrast": name, "battery_id": battery_id, "gain_pp": gain, "improved": gain > 0})
        for domain, gain in source_domain.items():
            domain_rows.append({"contrast": name, "source_domain": domain, "gain_pp": gain})

    write_csv(OUT / "CELL_METRICS.csv", [{"outer": o, "seed": s, "variant": v, "dataset_macro_mape_percent": cell[(o, s, v)]}
                                          for o, s, v in expected])
    write_csv(OUT / "MODEL_SUMMARY.csv", model_rows)
    write_csv(OUT / "PAIRED_EFFECTS.csv", paired)
    write_csv(OUT / "EFFECT_SUMMARY.csv", summaries)
    write_csv(OUT / "PHYSICAL_BATTERY_EFFECTS.csv", battery_rows)
    write_csv(OUT / "SOURCE_DOMAIN_EFFECTS.csv", domain_rows)
    write_json(OUT / "MECHANISM_GATES.json", gates)
    completion = {"status": "DONE", "formal_fits": len(cell), "formal_fit_budget": cfg["formal_fit_budget"],
                  "unique_oof_batteries": 480, "passed_contrasts": [k for k, v in gates.items() if v["status"] == "PASS"],
                  "outer_test": "SEALED_NOT_RUN", "fit_source_sha256": fit_source_hashes,
                  "audit_source_sha256": code_hashes(), "lock_sha256": sha(LOCK)}
    write_json(OUT / "M8_COMPLETION.json", completion)
    print(completion)
    return completion


if __name__ == "__main__": audit()
