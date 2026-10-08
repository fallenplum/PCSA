"""Independent stdlib-only verification; --evidence-only excludes local weights."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def near(a, b):
    assert math.isfinite(a) and abs(a - b) < 1e-8, (a, b)


def verify(evidence_only=False):
    out = ROOT / "results/m4_local_selective_mixing"
    lock_path = ROOT / "configs/M4_LOCAL_SELECTIVE_MIXING_LOCK.json"
    cfg, pf = read(lock_path), read(ROOT / "audit/M4_PREFLIGHT.json")
    assert pf["status"] == "PASS"
    rng_audit = read(ROOT / "audit/M4_CUDA_RNG_CORRECTION_AUDIT.json")
    assert rng_audit["status"] == "PASS" and rng_audit["model_seed_pairs"] == 30
    assert all(r["V1_V2_CPU_weights_identical"] and r["V2_CUDA_rng_preserved"] for r in rng_audit["records"])
    assert cfg["protocol"].endswith("V2_CUDA_RNG_FIX")
    initial_states = {(r["seed"], r["variant"]): r["initial_full_state_sha256"] for r in rng_audit["records"]}
    architecture = read(ROOT / "audit/M4_ARCHITECTURE_AUDIT.json")["architectures"]
    assert pf["tests"] == {"tests": 24, "errors": 0, "failures": 0, "skipped": 0}
    assert digest(lock_path) == pf["lock_sha256"]
    for path, h in pf["source_sha256"].items():
        assert digest(ROOT / path) == h, path
    scores, per_battery, orders, shared, count, epochs = {}, {}, {}, {}, 0, 0
    source_commit = read(ROOT / "audit/M4_EXECUTION_SOURCE_COMMIT.json")["head"]
    for fold, seed, variant in itertools.product(cfg["folds"], cfg["seeds"], cfg["variants"]):
        cell = out / "fits" / variant / fold / f"seed{seed}"
        marker, manifest = read(cell / "COMPLETE.json"), read(cell / "run_manifest.json")
        assert manifest["status"] == marker["status"] == "COMPLETE"
        assert manifest["source_commit"] == source_commit
        assert manifest["initial_full_state_sha256"] == initial_states[(seed, variant)]
        assert manifest["active_trainable_parameters"] == architecture[variant]["active_trainable_parameters"]
        assert manifest["source_sha256"] == pf["source_sha256"] and manifest["lock_sha256"] == pf["lock_sha256"]
        assert manifest["lineage"] == pf["lineage"][fold]
        assert not manifest["outer_test_accessed"] and manifest["scope"] == "development_source_validation"
        for path, h in marker["artifacts"].items():
            assert digest(cell / path) == h, str(cell / path)
        if not evidence_only:
            assert digest(cell / "selected_model.pt") == marker["selected_checkpoint_sha256"]
        rr = rows(cell / "validation_per_battery.csv")
        ids = [r["battery_id"] for r in rr]
        assert len(ids) == len(set(ids))
        ih = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        assert ih == manifest["lineage"]["split_id_hashes"]["val"]
        assert all(r["dataset"] != fold and r["scope"] == manifest["scope"] for r in rr)
        domains = sorted({r["dataset"] for r in rr})
        score = statistics.mean(statistics.mean(float(r["mape_percent"]) for r in rr if r["dataset"] == d) for d in domains)
        near(score, read(cell / "validation_metrics.json")["dataset_macro_mape_percent"])
        history = rows(cell / "training_history.csv")
        assert len(history) == manifest["epochs_ran"]
        chosen = min(history, key=lambda r: (float(r["source_val_mape_percent"]), int(r["epoch"])))
        assert int(chosen["epoch"]) == manifest["selected_epoch"]
        near(float(chosen["source_val_mape_percent"]), score)
        key = (fold, seed, variant)
        scores[key], per_battery[key] = score, {r["battery_id"]: r for r in rr}
        orders.setdefault((fold, seed), []).append(read(cell / "training_order_hashes.json"))
        shared.setdefault((fold, seed), []).append(manifest["shared_initial_sha256"])
        count += 1
        epochs += len(history)
    for group in orders.values():
        n = min(map(len, group))
        assert all(r[:n] == group[0][:n] for r in group)
    assert all(all(r == group[0] for r in group) for group in shared.values())
    coeffs = {k: {a: -1., b: 1.} for k, (a, b) in cfg["primary_contrasts"].items()}
    factors = ("LOCAL", "BC", "DELTA")
    for n in (1, 2, 3):
        for subset in itertools.combinations(range(3), n):
            label = "MAIN_" + factors[subset[0]] if n == 1 else "INTERACTION_THREE" if n == 3 else "INTERACTION_" + "_".join(factors[i] for i in subset)
            coeffs[label] = {f"L{l}_B{b}_D{d}": -math.prod(2 * (l, b, d)[i] - 1 for i in subset) / 2 ** (3 - n)
                             for l, b, d in itertools.product((0, 1), repeat=3)}
    gates = read(out / "MECHANISM_GATES.json")
    threshold = cfg["gate"]
    assert set(gates) == set(coeffs)
    for name, weights in coeffs.items():
        g = gates[name]
        assert weights == g["coefficients"]
        pairs = {(f, s): sum(w * scores[(f, s, v)] for v, w in weights.items()) for f, s in itertools.product(cfg["folds"], cfg["seeds"])}
        folds = {f: statistics.mean(pairs[(f, s)] for s in cfg["seeds"]) for f in cfg["folds"]}
        seeds = {str(s): statistics.mean(pairs[(f, s)] for f in cfg["folds"]) for s in cfg["seeds"]}
        for k, v in folds.items():
            near(v, g["fold_mean_gain_pp"][k])
        for k, v in seeds.items():
            near(v, g["seed_mean_gain_pp"][k])
        near(statistics.mean(pairs.values()), g["mean_gain_pp"])
        batteries, source_cells = {}, {}
        for f, s in pairs:
            ref = per_battery[(f, s, "L1_B1_D1")]
            assert all(set(per_battery[(f, s, v)]) == set(ref) for v in weights)
            for b, row in ref.items():
                gain = sum(w * float(per_battery[(f, s, v)][b]["mape_percent"]) for v, w in weights.items())
                batteries.setdefault(b, []).append(gain)
                source_cells.setdefault((row["dataset"], f, s), []).append(gain)
        unique = {b: statistics.mean(v) for b, v in batteries.items()}
        fraction = statistics.mean(v > 0 for v in unique.values())
        near(fraction, g["unique_battery_improved_fraction"])
        source = {}
        for (d, f, s), values in source_cells.items():
            source.setdefault(d, []).append(statistics.mean(values))
        source = {d: statistics.mean(v) for d, v in source.items()}
        for d, v in source.items():
            near(v, g["source_domain_mean_gain_pp"][d])
        checks = {"margin": g["mean_gain_pp"] >= threshold["minimum_mean_gain_pp"],
                  "four_fold_consistency": sum(v > 0 for v in folds.values()) >= threshold["minimum_positive_fold_means"],
                  "seed_consistency": sum(v > 0 for v in seeds.values()) >= threshold["minimum_positive_seed_means"],
                  "paired_consistency": sum(v > 0 for v in pairs.values()) >= threshold["minimum_positive_pairs"],
                  "battery_coverage": fraction >= threshold["minimum_unique_battery_improved_fraction"],
                  "fold_risk": max(0., -min(folds.values())) <= threshold["maximum_fold_mean_regression_pp"],
                  "domain_risk": max(0., -min(source.values())) <= threshold["maximum_source_domain_mean_regression_pp"]}
        assert checks == g["checks"]
        assert g["status"] == ("PASS" if all(checks.values()) else "NO_GO")
    completion = read(out / "M4_COMPLETION.json")
    assert completion["status"] == "DONE" and completion["formal_fits"] == count == cfg["formal_fit_budget"]
    assert completion["epochs"] == epochs
    assert completion["passed_contrasts"] == [k for k in coeffs if gates[k]["status"] == "PASS"]
    process = read(ROOT / "audit/M4_PROCESS_STATUS.json")
    assert process["status"] == "EXIT_ZERO" and process["attempts"][-1]["exit_code"] == 0
    result = {"status": "PASS", "formal_fits_verified": count, "epochs_verified": epochs, "contrasts_verified": len(coeffs),
              "weights_verified": not evidence_only, "evidence_only_does_not_prove_external_retraining": True,
              "shared_initialization_and_common_epoch_order": "PASS", "outer_test": "SEALED_NOT_RUN"}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-only", action="store_true")
    args = parser.parse_args()
    verify(args.evidence_only)
