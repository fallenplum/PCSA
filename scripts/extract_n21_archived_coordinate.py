"""Recover an archived prefix coordinate without changing canonical V/I/Q."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_bdtf.prefix_curve_reconstruction import file_sha256

LOCK_PATH = ROOT / "configs/N21_ARCHIVED_COORDINATE_EXTRACTION_LOCK.json"
OUT = ROOT / "results/n21_archived_coordinate_features"


def triangular_grid() -> np.ndarray:
    return np.concatenate([np.linspace(0, 1, 150), np.linspace(1, 0, 150)]).astype(np.float16).astype(np.float32)


def main() -> None:
    lock = json.loads(LOCK_PATH.read_text())
    source, canonical = Path(lock["source"]), Path(lock["canonical"])
    if file_sha256(source) != lock["source_sha256"] or file_sha256(canonical) != lock["canonical_sha256"]:
        raise RuntimeError("Archived or canonical corpus hash changed")
    with np.load(source, allow_pickle=False) as z:
        source_names = z["file_name"].astype(str)
        source_curves = z["cycle_curve_data"]
    with np.load(canonical, allow_pickle=False) as z:
        li = np.flatnonzero(z["chemistry"].astype(str) == "Li-ion")
        names = z["file_name"][li].astype(str)
        domains = z["canonical_dataset_id"][li].astype(str)
        canonical_curves = z["cycle_curve_data"][li, :, :3]
    if len(names) != lock["expected_li_batteries"] or len(set(source_names)) != len(source_names) or set(source_names) != set(names):
        raise RuntimeError("Battery identities mismatch")
    lookup = {name: i for i, name in enumerate(source_names)}
    ordered = np.asarray([lookup[name] for name in names], dtype=np.int64)
    if source_curves.shape != (576, 100, 4, 300) or not np.array_equal(source_curves[ordered, :, :3], canonical_curves):
        raise RuntimeError("Non-coordinate curves differ: no protocol-preserving extraction allowed")
    coordinate = source_curves[ordered, :, 3].copy()
    if coordinate.dtype != np.float16 or not np.isfinite(coordinate).all():
        raise RuntimeError("Invalid archived coordinate")
    low = coordinate.astype(np.float32).min(axis=(1, 2))
    high = coordinate.astype(np.float32).max(axis=(1, 2))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "prefix_protocol_coordinate.npz"
    if path.exists():
        raise FileExistsError("Refusing to overwrite an existing coordinate package")
    np.savez_compressed(path, file_name=names, canonical_dataset_id=domains,
                        protocol_coordinate=coordinate, observed_coordinate_min=low, observed_coordinate_max=high)
    feature_index = {name: i for i, name in enumerate(names)}
    phase = triangular_grid()
    battery_rows, domain_rows = [], []
    for task in lock["development_tasks"]:
        corpus = ROOT / "cache/fold_corpora" / f"{task['outer_fold']}.npz"
        with np.load(corpus, allow_pickle=False) as z:
            local_names, local_domains, split = (z[k].astype(str) for k in ("file_name", "canonical_dataset_id", "split"))
        train = np.flatnonzero((split == "train") & (local_domains != task["inner_holdout"]) & (local_domains != task["outer_fold"]))
        task_name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        current_rows = []
        for i in train:
            feature_i = feature_index[local_names[i]]
            value = coordinate[feature_i].astype(np.float32)
            static = low[feature_i] + (high[feature_i] - low[feature_i]) * phase[None]
            row = {"task": task_name, "file_name": local_names[i], "domain": local_domains[i],
                   "coordinate_min": float(low[feature_i]), "coordinate_max": float(high[feature_i]),
                   "rms_difference_from_static_range": float(np.sqrt(np.mean((value-static)**2))),
                   "cross_cycle_coordinate_std_mean": float(value.std(axis=0).mean()),
                   "charge_nondecreasing_fraction": float(np.mean(np.diff(value[:, :150], axis=-1) >= -1e-4)),
                   "discharge_nonincreasing_fraction": float(np.mean(np.diff(value[:, 150:], axis=-1) <= 1e-4)),
                   "outside_unit_interval_fraction": float(np.mean((value < -1e-3) | (value > 1+1e-3)))}
            current_rows.append(row)
            battery_rows.append(row)
        for domain in sorted(set(local_domains[train])):
            rr = [r for r in current_rows if r["domain"] == domain]
            domain_rows.append({"task": task_name, "domain": domain, "source_train_batteries": len(rr),
                                "coordinate_min_median": float(np.median([r["coordinate_min"] for r in rr])),
                                "coordinate_max_median": float(np.median([r["coordinate_max"] for r in rr])),
                                "static_range_difference_rms_median": float(np.median([r["rms_difference_from_static_range"] for r in rr])),
                                "cross_cycle_std_median": float(np.median([r["cross_cycle_coordinate_std_mean"] for r in rr])),
                                "outside_interval_fraction_mean": float(np.mean([r["outside_unit_interval_fraction"] for r in rr]))})
    for name, rows in (("source_train_geometry_per_battery.csv", battery_rows), ("source_train_geometry_per_domain.csv", domain_rows)):
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = {"status": "COMPLETE", "protocol": lock["protocol"], "source_sha256": lock["source_sha256"],
                "canonical_sha256": lock["canonical_sha256"], "feature_sha256": file_sha256(path),
                "script_sha256": file_sha256(Path(__file__)), "lock_sha256": file_sha256(LOCK_PATH),
                "battery_count": len(names), "coordinate_shape": list(coordinate.shape), "feature_size_bytes": path.stat().st_size,
                "canonical_first_three_channels_exact": True, "future_labels_accessed": False,
                "prefix_boundary": 100, "source_train_only_statistics": True, "trained_models": 0,
                "input_information_change": "restores archived protocol-derived coordinate previously replaced by synthetic concatenated index",
                "not_measured_soc": True, "canonical_corpus_changed": False,
                "geometry_source_train_batteries_across_tasks": len(battery_rows)}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "COMPLETION.json").write_text(json.dumps({"status": "COMPLETE", "battery_count": len(names),
         "canonical_VIQ_exact": True, "trained_models": 0}, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
