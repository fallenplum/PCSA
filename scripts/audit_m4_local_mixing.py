"""Paired effects, interactions, physical-battery and domain-risk audit."""
import csv
import itertools
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from m4_common import *


def factorial_coefficients():
    factors = ("LOCAL", "BC", "DELTA")
    effects = {}
    for n in (1, 2, 3):
        for subset in itertools.combinations(range(3), n):
            name = "MAIN_" + factors[subset[0]] if n == 1 else ("INTERACTION_THREE" if n == 3 else "INTERACTION_" + "_".join(factors[i] for i in subset))
            effects[name] = {f"L{l}_B{b}_D{d}": -np.prod([2 * (l, b, d)[i] - 1 for i in subset]).item() / 2 ** (3 - n)
                             for l, b, d in itertools.product((0, 1), repeat=3)}
    return effects


def all_coefficients(cfg):
    return {**{k: {a: -1, b: 1} for k, (a, b) in cfg["primary_contrasts"].items()}, **factorial_coefficients()}


def _read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate(weights=True):
    cfg = read_json(LOCK)
    records, metric, raw, manifests = [], {}, {}, {}
    for fold, seed, variant in itertools.product(FOLDS, cfg["seeds"], cfg["variants"]):
        path = run_path(variant, fold, seed)
        if not (path / "COMPLETE.json").exists():
            raise RuntimeError(f"incomplete formal cell: {path}")
        manifest, score, rows = verify(path, weights)
        history = _read_csv(path / "training_history.csv")
        selected = min(history, key=lambda h: (float(h["source_val_mape_percent"]), int(h["epoch"])))
        assert int(selected["epoch"]) == manifest["selected_epoch"]
        assert abs(float(selected["source_val_mape_percent"]) - score["dataset_macro_mape_percent"]) < 1e-8
        manifests[(fold, seed, variant)] = manifest
        metric[(fold, seed, variant)] = score
        raw[(fold, seed, variant)] = {r["battery_id"]: r for r in rows}
        records.append({"variant": variant, "fold": fold, "seed": seed, **score,
                        "selected_epoch": manifest["selected_epoch"], "epochs_ran": manifest["epochs_ran"],
                        "train_wall_s": manifest["train_wall_s"], "amp_overflow_count": manifest["amp_overflow_count"]})
    assert len(records) == cfg["formal_fit_budget"]
    order_groups = []
    for fold, seed in itertools.product(FOLDS, cfg["seeds"]):
        orders = [read_json(run_path(v, fold, seed) / "training_order_hashes.json") for v in cfg["variants"]]
        common = min(map(len, orders))
        assert all(o[:common] == orders[0][:common] for o in orders)
        shared = [manifests[(fold, seed, v)]["shared_initial_sha256"] for v in cfg["variants"]]
        assert all(x == shared[0] for x in shared)
        order_groups.append({"fold": fold, "seed": seed, "variants": len(orders), "common_epoch_count": common, "status": "PASS"})
    write_json(ROOT / "audit/M4_SHARED_INITIALIZATION_AND_ORDER.json", {"status": "PASS", "groups": order_groups})
    write_csv(OUT / "CELL_METRICS.csv", records)
    summaries = []
    fields = ("dataset_macro_mape_percent", "mae", "rmse", "signed_bias", "relative_bias_percent",
              "h50_mape_percent", "h100_mape_percent", "h200_mape_percent", "h400_mape_percent", "long_mape_percent")
    for variant in cfg["variants"]:
        cells = [r for r in records if r["variant"] == variant]
        summaries.append({"variant": variant, **{k: float(np.mean([r[k] for r in cells])) for k in fields},
                          "active_trainable_parameters": manifests[(FOLDS[0], cfg["seeds"][0], variant)]["active_trainable_parameters"],
                          "total_epochs": sum(r["epochs_ran"] for r in cells), "total_train_wall_s": sum(r["train_wall_s"] for r in cells)})
    write_csv(OUT / "MODEL_SUMMARY.csv", summaries)
    domain_rows = []
    for (fold, seed, variant), rows in raw.items():
        for domain in sorted(set(r["dataset"] for r in rows.values())):
            subset = [r for r in rows.values() if r["dataset"] == domain]
            domain_rows.append({"fold": fold, "seed": seed, "variant": variant, "source_domain": domain,
                               "batteries": len(subset), "mape_percent": float(np.mean([float(r["mape_percent"]) for r in subset]))})
    write_csv(OUT / "SOURCE_DOMAIN_METRICS.csv", domain_rows)
    effects, pairs, battery_rows, gates = [], [], [], {}
    threshold = cfg["gate"]
    for name, coefficients in all_coefficients(cfg).items():
        gains, batteries, domains = [], {}, {}
        for fold, seed in itertools.product(FOLDS, cfg["seeds"]):
            gain = sum(w * metric[(fold, seed, v)]["dataset_macro_mape_percent"] for v, w in coefficients.items())
            gains.append((fold, seed, gain))
            pairs.append({"contrast": name, "fold": fold, "seed": seed, "gain_pp": gain})
            ref = raw[(fold, seed, "L1_B1_D1")]
            assert all(set(raw[(fold, seed, v)]) == set(ref) for v in coefficients)
            for battery, row in ref.items():
                change = sum(w * float(raw[(fold, seed, v)][battery]["mape_percent"]) for v, w in coefficients.items())
                batteries.setdefault(battery, []).append(change)
                domains.setdefault(row["dataset"], []).append((fold, seed, change))
        # Every physical ID has one appearance per seed in each containing fold.
        # Equal seeds then equal containing folds = average of these appearances.
        unique = {b: float(np.mean(x)) for b, x in batteries.items()}
        for b, gain in unique.items():
            battery_rows.append({"contrast": name, "battery_id": b, "gain_pp": gain,
                                 "appearance_count_including_seeds": len(batteries[b]), "improved": gain > 0})
        domain_gain = {}
        for domain, tuples in domains.items():
            cells = {}
            for f, s, value in tuples:
                cells.setdefault((f, s), []).append(value)
            domain_gain[domain] = float(np.mean([np.mean(v) for v in cells.values()]))
        folds = {f: float(np.mean([v for ff, s, v in gains if ff == f])) for f in FOLDS}
        seeds = {str(s): float(np.mean([v for f, ss, v in gains if ss == s])) for s in cfg["seeds"]}
        result = {"contrast": name, "mean_gain_pp": float(np.mean([v for f, s, v in gains])),
                  "positive_pairs": sum(v > 0 for f, s, v in gains), "positive_fold_means": sum(v > 0 for v in folds.values()),
                  "positive_seed_means": sum(v > 0 for v in seeds.values()), "fold_mean_gain_pp": folds, "seed_mean_gain_pp": seeds,
                  "unique_batteries": len(unique), "unique_battery_improved_fraction": float(np.mean([v > 0 for v in unique.values()])),
                  "unique_battery_median_gain_pp": float(np.median(list(unique.values()))), "source_domain_mean_gain_pp": domain_gain,
                  "maximum_fold_mean_regression_pp": max(0., -min(folds.values())),
                  "maximum_source_domain_mean_regression_pp": max(0., -min(domain_gain.values()))}
        checks = {"margin": result["mean_gain_pp"] >= threshold["minimum_mean_gain_pp"],
                  "four_fold_consistency": result["positive_fold_means"] >= threshold["minimum_positive_fold_means"],
                  "seed_consistency": result["positive_seed_means"] >= threshold["minimum_positive_seed_means"],
                  "paired_consistency": result["positive_pairs"] >= threshold["minimum_positive_pairs"],
                  "battery_coverage": result["unique_battery_improved_fraction"] >= threshold["minimum_unique_battery_improved_fraction"],
                  "fold_risk": result["maximum_fold_mean_regression_pp"] <= threshold["maximum_fold_mean_regression_pp"],
                  "domain_risk": result["maximum_source_domain_mean_regression_pp"] <= threshold["maximum_source_domain_mean_regression_pp"]}
        result.update(status="PASS" if all(checks.values()) else "NO_GO", checks=checks,
                      coefficients=coefficients, interpretation=threshold["interpretation"])
        gates[name] = result
        effects.append({k: v for k, v in result.items() if not isinstance(v, dict)})
    write_csv(OUT / "PAIRED_EFFECTS.csv", pairs)
    write_csv(OUT / "EFFECT_SUMMARY.csv", effects)
    write_csv(OUT / "PHYSICAL_BATTERY_EFFECTS.csv", battery_rows)
    write_json(OUT / "MECHANISM_GATES.json", gates)
    completion = {"status": "DONE", "formal_fits": len(records), "formal_fit_budget": cfg["formal_fit_budget"],
        "epochs": sum(r["epochs_ran"] for r in records), "training_wall_total_s": sum(r["train_wall_s"] for r in records),
        "amp_overflow_count": sum(r["amp_overflow_count"] for r in records), "passed_contrasts": [k for k, v in gates.items() if v["status"] == "PASS"],
        "outer_test": "SEALED_NOT_RUN", "battery_specific_module": "NOT_RUN", "horizon_correction": "NOT_RUN",
        "source_sha256": code_hashes(), "lock_sha256": sha(LOCK), "weights_verified": weights,
        "unique_validation_batteries": len({b for rows in raw.values() for b in rows}),
        "four_fold_battery_appearances_without_seed_repeats": sum(len(raw[(f, cfg['seeds'][0], 'L1_B1_D1')]) for f in FOLDS)}
    write_json(OUT / "M4_COMPLETION.json", completion)
    print(completion, flush=True)
    return completion


if __name__ == "__main__":
    aggregate(weights="--evidence-only" not in sys.argv)
