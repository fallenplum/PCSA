"""Post-hoc diagnostic of sealed N13 outer artifacts; fits no predictor.

Source-train quantiles define all feature support bins. Target labels and
sealed metrics are used only for descriptive post-hoc analysis, never to
select a checkpoint, tune a threshold, or train a model.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401

IN = ROOT / "results" / "n13_outer_lodo"
OUT = ROOT / "results" / "n13_outer_failure_audit"
LOCK_PATH = ROOT / "configs" / "N13_OUTER_LODO_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
FEATURES = ("soh100", "slope20", "slope50", "slope_change20")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(x: list[float]) -> float | None:
    return float(np.mean(x)) if len(x) else None


def corr(x: list[float], y: list[float]) -> float | None:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def features(soh_encoded: np.ndarray) -> dict[str, np.ndarray]:
    soh = soh_encoded.astype(np.float64) * 0.2 + 0.8
    def slope(start: int, stop: int) -> np.ndarray:
        x = np.arange(stop - start, dtype=float)
        x -= x.mean()
        y = soh[:, start:stop]
        return ((y - y.mean(axis=1, keepdims=True)) * x).sum(axis=1) / np.square(x).sum()
    s20, s50, s_prev = slope(80, 100), slope(50, 100), slope(60, 80)
    return {"soh100": soh[:, 99], "slope20": s20, "slope50": s50, "slope_change20": s20 - s_prev}


def main() -> None:
    all_summary = read_csv(IN / "summary_per_fold_seed.csv")
    by_fit = {(r["cell"], r["fold"], int(r["seed"])): r for r in all_summary}
    averaged = read_csv(IN / "test_per_battery_seed_averaged.csv")
    by_battery = {(r["model"], r["dataset"], r["battery_id"]): float(r["seed_mean_mape_percent"]) for r in averaged}
    support_rows, validation_rows, target_rows, association_rows, bin_rows = [], [], [], [], []
    diagnostic_rows = []
    for fold in LOCK["folds"]:
        with np.load(ROOT / "cache" / "fold_corpora" / f"{fold}.npz", allow_pickle=False) as pack:
            keys = ("split", "soh_input", "soh_trajectory", "trajectory_mask", "file_name", "canonical_dataset_id", "cycle_attn_mask")
            data = {k: pack[k] for k in keys}
        split = data["split"].astype(str)
        train = np.flatnonzero(split == "train")
        target = np.flatnonzero(split == "test")
        if np.any(data["canonical_dataset_id"][train].astype(str) == fold):
            raise RuntimeError(f"target domain occurs in source train: {fold}")
        if not np.all(data["cycle_attn_mask"][np.r_[train, target], :100].astype(bool)):
            raise RuntimeError(f"masked history requires explicit slope repair: {fold}")
        values = features(data["soh_input"])
        quantile_bounds = {}
        for feature in FEATURES:
            source = values[feature][train]
            unseen = values[feature][target]
            q = np.quantile(source, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
            quantile_bounds[feature] = q
            outside = lambda lo, hi: float(np.mean((unseen < lo) | (unseen > hi)))
            support_rows.append({
                "fold": fold, "feature": feature, "source_count": len(train), "target_count": len(target),
                "source_min": q[0], "source_q01": q[1], "source_q05": q[2], "source_q25": q[3],
                "source_median": q[4], "source_q75": q[5], "source_q95": q[6], "source_q99": q[7], "source_max": q[8],
                "target_min": float(unseen.min()), "target_median": float(np.median(unseen)), "target_max": float(unseen.max()),
                "target_fraction_outside_source_minmax": outside(q[0], q[8]),
                "target_fraction_outside_source_q01_q99": outside(q[1], q[7]),
                "target_fraction_outside_source_q05_q95": outside(q[2], q[6]),
            })
        for seed in LOCK["seeds"]:
            h0, satf = by_fit[("H0_DIRECT", fold, seed)], by_fit[("SATF_TREND", fold, seed)]
            vg = float(h0["validation_dataset_macro_mape_percent"]) - float(satf["validation_dataset_macro_mape_percent"])
            tg = float(h0["test_dataset_macro_mape_percent"]) - float(satf["test_dataset_macro_mape_percent"])
            validation_rows.append({"fold": fold, "seed": seed, "source_val_gain_pp": vg, "target_gain_pp": tg,
                                    "source_val_positive": vg > 0, "target_positive": tg > 0, "sign_agreement": (vg > 0) == (tg > 0)})
            diag = json.loads((IN / "SATF_TREND" / fold / f"seed{seed}" / "decoder_diagnostics.json").read_text())
            v, t = diag["correction_abs_mean_encoded"], diag["test_correction_abs_mean_encoded"]
            diagnostic_rows.append({"fold": fold, "seed": seed, "source_val_correction_abs_soh_pp": v * 20,
                                    "target_correction_abs_soh_pp": t * 20, "target_to_val_correction_ratio": t / max(v, 1e-12)})
        for index in target:
            bid = str(data["file_name"][index])
            h0 = by_battery[("H0_DIRECT", fold, bid)]
            satf = by_battery[("SATF_TREND", fold, bid)]
            target_rows.append({"fold": fold, "battery_id": bid, "h0_mape_percent": h0,
                                "satf_mape_percent": satf, "gain_pp": h0 - satf,
                                **{k: float(values[k][index]) for k in FEATURES}})
        # Association reversal is descriptive. No target association is used
        # to learn a correction, choose feature weights or choose thresholds.
        for scope, ids in (("source_train", train), ("target_posthoc", target)):
            for horizon in (50, 100, 200, 500):
                position = 99 + horizon
                valid = data["trajectory_mask"][ids, position].astype(bool)
                ids_valid = ids[valid]
                delta = data["soh_trajectory"][ids_valid, position].astype(float) * 0.2 + 0.8 - values["soh100"][ids_valid]
                for feature in ("slope20", "slope50", "slope_change20"):
                    association_rows.append({"fold": fold, "scope": scope, "feature": feature, "future_horizon": horizon,
                                             "battery_count": len(ids_valid), "pearson_vs_true_future_delta": corr(values[feature][ids_valid].tolist(), delta.tolist())})
        current = [r for r in target_rows if r["fold"] == fold]
        q = quantile_bounds["slope50"]
        edges = np.array([-np.inf, q[3], q[4], q[5], np.inf])
        for b in range(4):
            bucket = [r for r in current if edges[b] <= r["slope50"] < edges[b + 1]]
            bin_rows.append({"fold": fold, "source_defined_slope50_quartile": b + 1, "target_battery_count": len(bucket),
                             "h0_mape_percent": mean([r["h0_mape_percent"] for r in bucket]),
                             "satf_mape_percent": mean([r["satf_mape_percent"] for r in bucket]),
                             "gain_pp": mean([r["gain_pp"] for r in bucket])})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("feature_support.csv", support_rows), ("source_validation_target_disagreement.csv", validation_rows),
                       ("per_battery_gain_features.csv", target_rows), ("future_delta_associations.csv", association_rows),
                       ("source_defined_slope_quartiles.csv", bin_rows), ("correction_magnitude.csv", diagnostic_rows)):
        write_csv(OUT / name, rows)
    fold_summaries = []
    for fold in LOCK["folds"]:
        v = [r for r in validation_rows if r["fold"] == fold]
        b = [r for r in target_rows if r["fold"] == fold]
        d = [r for r in diagnostic_rows if r["fold"] == fold]
        fold_summaries.append({"fold": fold, "source_val_gain_pp": mean([r["source_val_gain_pp"] for r in v]),
                               "target_gain_pp": mean([r["target_gain_pp"] for r in v]), "target_positive_seed_count": sum(r["target_positive"] for r in v),
                               "target_battery_count": len(b), "target_positive_battery_count": sum(r["gain_pp"] > 0 for r in b),
                               "target_correction_abs_soh_pp": mean([r["target_correction_abs_soh_pp"] for r in d]),
                               "correction_target_to_val_ratio": mean([r["target_to_val_correction_ratio"] for r in d]),
                               "slope50_gain_pearson": corr([r["slope50"] for r in b], [r["gain_pp"] for r in b])})
    summary = {
        "status": "COMPLETE", "scope": "POSTHOC_DIAGNOSTIC_ONLY", "predictors_trained": 0,
        "target_metrics_changed": False, "target_used_for_tuning": False,
        "source_val_positive_pairs": sum(r["source_val_positive"] for r in validation_rows),
        "target_positive_pairs": sum(r["target_positive"] for r in validation_rows),
        "source_val_positive_but_target_negative_pairs": sum(r["source_val_positive"] and not r["target_positive"] for r in validation_rows),
        "pair_count": len(validation_rows),
        "source_val_target_gain_pearson": corr([r["source_val_gain_pp"] for r in validation_rows], [r["target_gain_pp"] for r in validation_rows]),
        "folds": fold_summaries,
        "input_protocol_sha256": hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest(),
        "limitations": ["Post-hoc target associations cannot select a model or establish causality.",
                         "Joint training changes the H0 core; correction magnitude alone cannot isolate the causal contribution.",
                         "Source-validation is from the same source domains seen during training; its gain is not an unseen-domain gain."],
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
