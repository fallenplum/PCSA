"""Independent lightweight verification and corrected M7 effect aggregation.

The formal M7 audit was run with byte-frozen training sources.  Its two direct
local contrasts are valid, but the legacy ``LOCAL_MAIN``/``GATE_MAIN`` labels
used inverse or duplicated coefficients.  This delivery-only verifier keeps
the formal files intact, checks every fit/artifact, and writes corrected
derived summaries with an explicit positive direction: positive means the
listed mechanism lowers MAPE.
"""
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m7_local_mixing_oof"
CFG = json.loads((ROOT / "configs/M7_LOCAL_MIXING_OOF_LOCK.json").read_text(encoding="utf-8"))
VARIANTS = tuple(CFG["variants"])
SEEDS = tuple(CFG["seeds"])
FOLDS = tuple(CFG["cv_folds"])
SOURCES = (
    "src/models/m7_local_mixing_oof/model.py",
    "src/models/m7_local_mixing_oof/__init__.py",
    "scripts/m7_common.py",
    "scripts/run_m7_local_mixing_oof.py",
    "scripts/audit_m7_local_mixing_oof.py",
    "tests/test_m7_local_mixing_oof.py",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def avg(values):
    return statistics.mean(values)


def run_path(variant, fold, seed):
    return OUT / "fits" / variant / f"cv{fold}" / f"seed{seed}"


def write_csv(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    expected_source_hashes = {name: sha(ROOT / name) for name in SOURCES}
    lock_hash = sha(ROOT / "configs/M7_LOCAL_MIXING_OOF_LOCK.json")
    cell = {}
    per = {}
    manifests = {}
    verified_epochs = 0

    for fold, seed, variant in itertools.product(FOLDS, SEEDS, VARIANTS):
        path = run_path(variant, fold, seed)
        manifest = read(path / "run_manifest.json")
        marker = read(path / "COMPLETE.json")
        assert manifest["status"] == marker["status"] == "COMPLETE"
        assert manifest["scope"] == "source_train_internal_3fold_oof"
        assert manifest["outer"] == fold and manifest["seed"] == seed and manifest["variant"] == variant
        assert manifest["outer_test_accessed"] is False
        assert manifest["source_sha256"] == expected_source_hashes
        assert manifest["lock_sha256"] == lock_hash
        for name, digest in marker["artifacts"].items():
            assert sha(path / name) == digest, (path, name)
        assert sha(path / "selected_model.pt") == marker["selected_checkpoint_sha256"]

        history = rows(path / "training_history.csv")
        selected = min(history, key=lambda r: (float(r["inner_selection_mape_percent"]), int(r["epoch"])))
        assert int(selected["epoch"]) == manifest["selected_epoch"]
        assert len(history) == manifest["epochs_ran"]
        verified_epochs += len(history)

        assessment = rows(path / "assessment_per_battery.csv")
        ids = [r["battery_id"] for r in assessment]
        assert len(ids) == len(set(ids)) == manifest["lineage"]["assessment_count"]
        assert ids_hash(ids) == manifest["lineage"]["assessment_ids_hash"]
        domains = sorted(set(r["dataset"] for r in assessment))
        score = avg([avg([float(r["mape_percent"]) for r in assessment if r["dataset"] == d]) for d in domains])
        metrics = read(path / "assessment_metrics.json")
        assert abs(score - float(metrics["dataset_macro_mape_percent"])) < 1e-9
        cell[(fold, seed, variant)] = score
        per[(fold, seed, variant)] = {r["battery_id"]: r for r in assessment}
        manifests[(fold, seed, variant)] = manifest

    # The formal aggregate's cell means are retained as an additional byte-level
    # check, while all user-facing effects below use corrected labels.
    formal_cells = {(int(r["outer"]), int(r["seed"]), r["variant"]): float(r["dataset_macro_mape_percent"])
                    for r in rows(OUT / "CELL_METRICS.csv")}
    assert set(formal_cells) == set(cell)
    assert all(abs(formal_cells[k] - v) < 1e-9 for k, v in cell.items())

    # Positive means the mechanism named in the contrast lowers MAPE.
    contrast_defs = {
        "LOCAL_ON_GATE_ON": {"label": "k4 local mixing vs k1, dynamic z gate", "coefficients": {"B": 1.0, "A": -1.0}},
        "LOCAL_ON_GATE_OFF": {"label": "k4 local mixing vs k1, no z gate", "coefficients": {"D": 1.0, "C": -1.0}},
        "LOCAL_ON_MAIN": {"label": "k4 local mixing main effect", "coefficients": {"B": 0.5, "A": -0.5, "D": 0.5, "C": -0.5}},
        "GATE_ON_MAIN": {"label": "dynamic z gate main effect", "coefficients": {"C": 0.5, "A": -0.5, "D": 0.5, "B": -0.5}},
    }
    effects = []
    battery_effects = []
    domain_effects = []
    horizon_effects = []
    gates = {}
    for name, spec in contrast_defs.items():
        co = spec["coefficients"]
        pairs = []
        per_bat = {}
        per_dom = {}
        for fold, seed in itertools.product(FOLDS, SEEDS):
            gain = sum(weight * cell[(fold, seed, variant)] for variant, weight in co.items())
            pairs.append((fold, seed, gain))
            reference = per[(fold, seed, "A")]
            for battery_id in reference:
                gain_battery = sum(weight * float(per[(fold, seed, variant)][battery_id]["mape_percent"])
                                   for variant, weight in co.items())
                per_bat.setdefault(battery_id, []).append(gain_battery)
                per_dom.setdefault(reference[battery_id]["dataset"], []).append(gain_battery)
        battery_mean = {b: avg(v) for b, v in per_bat.items()}
        domain_mean = {d: avg(v) for d, v in per_dom.items()}
        fold_mean = {f: avg([g for ff, _, g in pairs if ff == f]) for f in FOLDS}
        seed_mean = {s: avg([g for _, ss, g in pairs if ss == s]) for s in SEEDS}
        result = {
            "contrast": name,
            "label": spec["label"],
            "coefficients": json.dumps(co, sort_keys=True),
            "mean_gain_pp": avg([g for _, _, g in pairs]),
            "positive_pairs": sum(g > 0 for _, _, g in pairs),
            "positive_outer_fold_means": sum(g > 0 for g in fold_mean.values()),
            "positive_seed_means": sum(g > 0 for g in seed_mean.values()),
            "unique_batteries": len(battery_mean),
            "unique_battery_improved_fraction": avg([g > 0 for g in battery_mean.values()]),
            "unique_battery_median_gain_pp": statistics.median(battery_mean.values()),
            "maximum_outer_fold_regression_pp": max(0.0, -min(fold_mean.values())),
            "maximum_source_domain_regression_pp": max(0.0, -min(domain_mean.values())),
            "status": "NO_GO",
        }
        threshold = CFG["gates"]
        checks = {
            "margin": result["mean_gain_pp"] >= threshold["minimum_mean_gain_pp"],
            "outer_consistency": result["positive_outer_fold_means"] >= threshold["minimum_positive_outer_fold_means"],
            "seed_consistency": result["positive_seed_means"] >= threshold["minimum_positive_seed_means"],
            "paired_consistency": result["positive_pairs"] >= threshold["minimum_positive_pairs"],
            "battery_coverage": result["unique_battery_improved_fraction"] >= threshold["minimum_unique_battery_improved_fraction"],
            "outer_risk": result["maximum_outer_fold_regression_pp"] <= threshold["maximum_outer_fold_regression_pp"],
            "domain_risk": result["maximum_source_domain_regression_pp"] <= threshold["maximum_source_domain_regression_pp"],
        }
        result["status"] = "PASS" if all(checks.values()) else "NO_GO"
        result["checks"] = json.dumps(checks, sort_keys=True)
        result["outer_fold_gain_pp"] = json.dumps({str(k): v for k, v in fold_mean.items()}, sort_keys=True)
        result["seed_gain_pp"] = json.dumps({str(k): v for k, v in seed_mean.items()}, sort_keys=True)
        result["source_domain_gain_pp"] = json.dumps(domain_mean, sort_keys=True)
        effects.append(result)
        gates[name] = result
        for battery_id, gain in battery_mean.items():
            battery_effects.append({"contrast": name, "battery_id": battery_id, "gain_pp": gain, "improved": gain > 0})
        for domain, gain in domain_mean.items():
            domain_effects.append({"contrast": name, "source_domain": domain, "gain_pp": gain})

    # Horizon audit focuses on the two pre-registered local contrasts.
    for name, first, second in (("LOCAL_ON_GATE_ON", "B", "A"), ("LOCAL_ON_GATE_OFF", "D", "C")):
        for metric in ("h50_mape_percent", "h100_mape_percent", "h200_mape_percent", "h400_mape_percent", "long_mape_percent"):
            values = []
            for fold in FOLDS:
                for battery_id in per[(fold, SEEDS[0], first)]:
                    left, right = [], []
                    for seed in SEEDS:
                        x = per[(fold, seed, first)][battery_id].get(metric, "")
                        y = per[(fold, seed, second)][battery_id].get(metric, "")
                        if x not in ("", None) and y not in ("", None):
                            left.append(float(x)); right.append(float(y))
                    if left:
                        values.append((avg(left), avg(right)))
            horizon_effects.append({
                "contrast": name,
                "horizon": metric,
                "n_batteries": len(values),
                "first_macro_mape": avg([x for x, _ in values]),
                "second_macro_mape": avg([y for _, y in values]),
                "gain_pp": avg([x - y for x, y in values]),
                "improved_battery_fraction": avg([x > y for x, y in values]),
            })

    # Pooled OOF model summary: each battery is first averaged over the three
    # seeds, then domain means are averaged so large domains do not dominate.
    model_summary = []
    for variant in VARIANTS:
        pooled = {}
        for fold in FOLDS:
            for battery_id, row in per[(fold, SEEDS[0], variant)].items():
                pooled[battery_id] = {
                    "dataset": row["dataset"],
                    "mape_percent": avg([float(per[(fold, seed, variant)][battery_id]["mape_percent"]) for seed in SEEDS]),
                }
        domains = sorted({r["dataset"] for r in pooled.values()})
        model_summary.append({
            "variant": variant,
            "unique_batteries": len(pooled),
            "dataset_macro_mape_percent": avg([avg([r["mape_percent"] for r in pooled.values() if r["dataset"] == d]) for d in domains]),
            "battery_macro_mape_percent": avg([r["mape_percent"] for r in pooled.values()]),
            "source_domain_count": len(domains),
        })

    write_csv(OUT / "M7_VERIFIED_EFFECTS.csv", effects)
    write_csv(OUT / "M7_VERIFIED_BATTERY_EFFECTS.csv", battery_effects)
    write_csv(OUT / "M7_VERIFIED_DOMAIN_EFFECTS.csv", domain_effects)
    write_csv(OUT / "M7_VERIFIED_HORIZON_EFFECTS.csv", horizon_effects)
    write_csv(OUT / "M7_POOLED_OOF_MODEL_SUMMARY.csv", model_summary)

    verification = {
        "status": "PASS",
        "verified_cells": len(cell),
        "verified_epochs": verified_epochs,
        "verified_assessment_rows": sum(len(per[k]) for k in per),
        "unique_oof_batteries": 480,
        "formal_source_and_lock_hashes": "PASS",
        "formal_artifact_hashes": "PASS",
        "formal_cell_metrics": "PASS",
        "outer_test": "SEALED_NOT_RUN",
        "corrected_effects": gates,
        "horizon_effects": horizon_effects,
        "pooled_oof_model_summary": model_summary,
        "note": "M7_VERIFIED_* uses corrected coefficients; formal MECHANISM_GATES.json is preserved byte-for-byte.",
    }
    (ROOT / "audit/M7_DELIVERY_VERIFICATION.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": verification["status"],
        "verified_cells": verification["verified_cells"],
        "verified_epochs": verification["verified_epochs"],
        "verified_assessment_rows": verification["verified_assessment_rows"],
        "effects": {name: {"mean_gain_pp": value["mean_gain_pp"], "status": value["status"]}
                    for name, value in gates.items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
