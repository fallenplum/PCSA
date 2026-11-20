"""Independently replay the six registered target windows from sealed predictions."""

import csv
import hashlib
from itertools import product
import json

import numpy as np
from scripts.voltage_state_mamba_flex_ablation import score_verified as verified


def main():
    score = verified.locked
    lock, seal, digest, parent_lock, parent_seal, parent_digest, _, _, _ = verified.authorize()
    summary = score.read(score.PUBLIC / "SCORING_RECEIPT.json")
    assert summary["source_lock_sha256"] == digest
    assert summary["source_seal_sha256"] == score.sha(score.SEAL)
    for name, expected in summary["public_files"].items():
        assert hashlib.sha256((score.PUBLIC / name).read_bytes()).hexdigest() == expected["sha256"]

    def read_rows(path):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    windows = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
               "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
    metrics = ("MAPE", "MAE", "RMSE")
    receipt = {r["unit"]: r for r in summary["prediction_archives"]}
    positions = np.arange(1, 5001)
    by_seed = {}
    for arm, fold, seed in product(score.ARMS, score.FOLDS, score.SEEDS):
        label = f"{fold}__{arm}__{seed}"
        reuse = arm == score.REUSED_ARM
        folder = score.parent.PRIVATE if reuse else score.PRIVATE
        archive = folder / "predictions" / (label + ".npz")
        unit_receipt = receipt[label]
        assert unit_receipt["archive_sha256"] == score.sha(archive)
        assert unit_receipt["selected_checkpoint_sha256"] == (parent_seal if reuse else seal)["selected"][label]["checkpoint_sha256"]
        with np.load(archive, allow_pickle=False) as pack:
            query_records = pack["query_records"]
            assert np.array_equal(query_records, score.QUERY_RECORDS)
            predictions = np.asarray([np.interp(positions, query_records, q) for q in pack["prediction_encoded"]], dtype=np.float32)
            pred = (np.float32(0.8) + np.float32(0.2) * predictions).astype(np.float64)
            y = (np.float32(0.8) + np.float32(0.2) * pack["target_encoded"].astype(np.float32)).astype(np.float64)
            valid = pack["score_mask"] & (y > 0.01)
            error = pred - y
            for window, (first, last) in windows.items():
                eligible = valid & (positions >= first) & (positions <= last)
                points = eligible.sum(axis=1)
                present = points > 0
                per_cell = []
                for diff, truth, mask in zip(error[present], y[present], eligible[present]):
                    e = np.abs(diff[mask])
                    per_cell.append((100 * np.mean(e / truth[mask]), np.mean(e), np.sqrt(np.mean(e ** 2))))
                by_seed[arm, fold, seed, window] = (present.sum(), points.sum(), np.mean(per_cell, axis=0))

    each_path = score.PUBLIC / "DOMAIN_SEED_METRICS.csv"
    each = read_rows(each_path)
    max_diff = {metric: 0.0 for metric in metrics}
    for row in each:
        cells, points, values = by_seed[row["arm"], row["fold"], int(row["seed"]), row["window"]]
        assert (cells, points) == (int(row["cells"]), int(row["points"]))
        for metric, value in zip(metrics, values):
            max_diff[metric] = max(max_diff[metric], abs(float(row[metric]) - float(value)))

    overall = read_rows(score.PUBLIC / "EQUAL_DOMAIN_METRICS.csv")
    for row in overall:
        arm, window = row["arm"], row["window"]
        cells, points, vals = [], [], []
        for fold in score.FOLDS:
            first, second = (by_seed[arm, fold, seed, window] for seed in score.SEEDS)
            assert first[:2] == second[:2]
            cells.append(first[0])
            points.append(first[1])
            vals.append((first[2] + second[2]) / 2)
        assert (sum(cells), sum(points)) == (int(row["cells"]), int(row["points"]))
        for metric, value in zip(metrics, np.mean(vals, axis=0)):
            max_diff[metric] = max(max_diff[metric], abs(float(row[metric]) - float(value)))

    assert max(max_diff.values()) < 1e-12, max_diff
    previous = read_rows(score.parent.PUBLIC / "DOMAIN_SEED_METRICS.csv")
    identity = lambda row: (row["fold"], row["seed"], row["window"])
    previous = sorted([row for row in previous if row["arm"] == score.REUSED_ARM], key=identity)
    reused = sorted([row for row in each if row["arm"] == score.REUSED_ARM], key=identity)
    assert previous == reused and len(previous) == 24

    report = {"status": "PASS", "sealed_source_lock_sha256": digest,
              "scoring_receipt_sha256": score.sha(score.PUBLIC / "SCORING_RECEIPT.json"),
              "sealed_prediction_arrays_verified": len(receipt),
              "domain_seed_window_rows_verified": len(each), "equal_domain_window_rows_verified": len(overall),
              "max_abs_difference": max_diff, "historical_flexible_query_rows_exact": len(reused),
              "calculation": "standalone dense interpolation, FP32 affine decode, eligibility and FP64 cell metrics",
              "optimizer_updates": 0, "model_forwards": 0}
    report_path = score.REPORT / "INDEPENDENT_TARGET_REPLAY.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
