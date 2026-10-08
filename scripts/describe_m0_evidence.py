"""Post-fit descriptive summaries only: no fitting, tuning or target loading."""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from m0_common import OUT, LOCK, FOLDS, read_json, verify_complete, write_csv, write_json


def rows(path):
    with path.open(encoding="utf-8") as f: return list(csv.DictReader(f))


def main():
    decision = read_json(OUT / "final_decision.json")
    if decision["status"].startswith("PARTIAL"): raise RuntimeError("formal fits incomplete")
    config = read_json(LOCK); cells = []; support = {}; all_diagnostics = []
    for marker in sorted(OUT.glob("R*/*/seed*/COMPLETE.json")):
        run = marker.parent; manifest, metrics = verify_complete(run)
        bs = rows(run / "validation_per_battery.csv")
        hs = rows(run / "training_history.csv")
        steady = hs[1:] if len(hs) > 1 else hs
        cell = {"variant": manifest["variant"], "fold": manifest["fold"], "seed": manifest["seed"],
            "run": str(run.relative_to(ROOT)), "manifest": manifest, "metrics": metrics, "batteries": bs}
        cells.append(cell)
        if manifest["variant"] == "R0" and manifest["seed"] == 2024:
            support[manifest["fold"]] = bs
        cell["resource"] = {"variant": manifest["variant"], "fold": manifest["fold"], "seed": manifest["seed"],
            "epochs": len(hs), "selected_epoch": manifest["selected_epoch"],
            "fit_wall_s": manifest["train_wall_seconds"],
            "steady_training_epoch_median_s": float(np.median([float(h["train_epoch_seconds"]) for h in steady])),
            "steady_loader_median_s": float(np.median([float(h["dataloader_seconds"]) for h in steady])),
            "steady_forward_backward_median_s": float(np.median([float(h["forward_backward_seconds"]) for h in steady])),
            "peak_training_allocated_GiB": manifest["peak_allocated_bytes"] / 1024**3,
            "peak_training_reserved_GiB": manifest["peak_reserved_bytes"] / 1024**3}
        for d in read_json(run / "inference_diagnostics.json"):
            all_diagnostics.append({"variant": manifest["variant"], "fold": manifest["fold"], "seed": manifest["seed"],
                "diagnostic": d["diagnostic"], "mape_percent": d["dataset_macro_mape_percent"],
                "change_vs_full_pp": d["dataset_macro_mape_percent"] - metrics["dataset_macro_mape_percent"]})
    appearances = Counter(b["battery_id"] for bs in support.values() for b in bs)
    support_audit = {"status": "PASS", "scope": "development_source_validation", "unique_physical_batteries": len(appearances),
        "fold_battery_appearances": sum(appearances.values()), "appearances_per_battery_histogram": dict(Counter(appearances.values())),
        "folds": {f: {"validation_batteries": len(bs), "domains": dict(Counter(b["dataset"] for b in bs)),
            "horizon_battery_support": {h: sum(bool(b[h + "_mape_percent"]) for b in bs) for h in ("h50", "h100", "h200", "h400", "long")},
            "horizon_valid_points": {h: sum(int(b[h + "_points"]) for b in bs) for h in ("h50", "h100", "h200", "h400", "long")}}
            for f, bs in support.items()}, "statistical_inference": "NONE; repeated folds and seeds are not independent batteries"}
    write_json(ROOT / "audit/M0_VALIDATION_SUPPORT_AUDIT.json", support_audit)
    write_csv(OUT / "M0_RESOURCE_DECOMPOSITION.csv", [c["resource"] for c in cells])
    write_csv(OUT / "M0_ALL_VARIANT_INFERENCE_DIAGNOSTICS.csv", all_diagnostics)
    candidate = read_json(OUT / "P1_GATE.json")["selected_candidate"]
    groups = [("P1", v, [2024]) for v in config["variants"]]
    if candidate: groups += [("P2", v, [2024, 42, 3407]) for v in ("R0", candidate)]
    summary = []; domain_rows = []; diagnostic_rows = []
    keys = ("mape_percent", "mae", "rmse", "signed_bias", "relative_bias_percent", "tau50_mape_percent",
            "tau100_mape_percent", "tau200_mape_percent", "h50_mape_percent", "h100_mape_percent",
            "h200_mape_percent", "h400_mape_percent", "long_mape_percent", "history_rms")
    for stage, variant, seeds in groups:
        selected = [c for c in cells if c["variant"] == variant and c["seed"] in seeds]
        for key in keys:
            fold_values = []; total_support = 0
            for fold in FOLDS:
                per_battery = defaultdict(list); domains = {}
                for c in selected:
                    if c["fold"] != fold: continue
                    for b in c["batteries"]:
                        domains[b["battery_id"]] = b["dataset"]
                        if b[key] != "": per_battery[b["battery_id"]].append(float(b[key]))
                ds = defaultdict(list)
                for battery, vals in per_battery.items():
                    if len(vals) != len(seeds): raise RuntimeError("seed-dependent metric support")
                    ds[domains[battery]].append(float(np.mean(vals)))
                total_support += len(per_battery)
                if ds:
                    fold_values.append(float(np.mean([np.mean(v) for v in ds.values()])))
                    for domain, vals in ds.items():
                        domain_rows.append({"stage": stage, "variant": variant, "fold": fold, "domain": domain,
                            "metric": key, "battery_first_seed_mean": float(np.mean(vals)), "battery_support": len(vals), "seed_count": len(seeds)})
            summary.append({"stage": stage, "variant": variant, "metric": key,
                "four_fold_battery_first_seed_mean": float(np.mean(fold_values)) if fold_values else None,
                "supporting_fold_count": len(fold_values), "fold_battery_appearances": total_support, "seed_count": len(seeds)})
        for diagnostic in sorted({d["diagnostic"] for d in all_diagnostics}):
            ds = [d for d in all_diagnostics if d["variant"] == variant and d["seed"] in seeds and d["diagnostic"] == diagnostic]
            diagnostic_rows.append({"stage": stage, "variant": variant, "diagnostic": diagnostic,
                "configuration_seed_macro_mape_percent": float(np.mean([d["mape_percent"] for d in ds])),
                "change_vs_full_pp": float(np.mean([d["change_vs_full_pp"] for d in ds])), "cells": len(ds)})
    write_csv(OUT / "M0_METRIC_SUPPLEMENT.csv", summary)
    write_csv(OUT / "M0_DOMAIN_METRIC_SUPPLEMENT.csv", domain_rows)
    write_csv(OUT / "M0_PERTURBATION_SUMMARY.csv", diagnostic_rows)
    print(f"Descriptive summaries: {len(cells)} verified fits; {len(appearances)} unique validation batteries")


if __name__ == "__main__": main()
