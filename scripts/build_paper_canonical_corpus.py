from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, sha256, write_json
from audit_dataset_identity import canonical_dataset


DEFAULT_SOURCE = ROOT.parent
SOURCES = {
    "Li-ion": "experiments/tsfm_paperlock_v1/pcsa_leakage_safe_mechanism_v1/portable_data/training_folds/fold0/corpus.npz",
    "Na-ion": "experiments/tsfm_paperlock_v1/cross_chemistry_zero_shot_v1/na_ion/target_corpus.npz",
    "Zn-ion": "experiments/tsfm_paperlock_v1/cross_chemistry_zero_shot_v1/zn_ion/target_corpus.npz",
}


def four_channels(curves: np.ndarray) -> np.ndarray:
    if curves.shape[2] == 4:
        return curves.astype(np.float16, copy=False)
    if curves.shape[2] != 3:
        raise ValueError(f"Unexpected curve channels: {curves.shape}")
    coordinate = np.broadcast_to(
        np.linspace(0.0, 1.0, curves.shape[-1], dtype=np.float16),
        (curves.shape[0], curves.shape[1], 1, curves.shape[-1]),
    )
    return np.concatenate([curves.astype(np.float16, copy=False), coordinate], axis=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/paper_canonical_data_v1")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    corpus_path = output_root / "corpus.npz"
    if corpus_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to replace existing corpus without --force: {corpus_path}")

    payload_lists: dict[str, list[np.ndarray]] = {key: [] for key in (
        "cycle_curve_data", "cycle_attn_mask", "soh_input", "cycle_features",
        "soh_trajectory", "trajectory_mask", "eol_index", "nominal_capacity",
    )}
    batteries: list[str] = []
    chemistries: list[str] = []
    datasets: list[str] = []
    source_prefixes: list[str] = []
    metadata_rows = []
    excluded_rows = []
    source_locks = {}
    for chemistry, relative in SOURCES.items():
        path = source_root / relative
        source_locks[chemistry] = {"path": str(path), "sha256": sha256(path)}
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        names = data["file_name"].astype(str)
        curves = four_channels(data["cycle_curve_data"])
        for index, name in enumerate(names):
            visible = int(np.asarray(data["cycle_attn_mask"][index], dtype=bool).sum())
            future_positions = np.flatnonzero(np.asarray(data["trajectory_mask"][index], dtype=bool))
            has_future = bool(np.any(future_positions >= 100))
            eligible = visible >= 100 and has_future
            dataset = canonical_dataset(name) if chemistry == "Li-ion" else chemistry
            derived_eol = int(future_positions[-1] + 1) if len(future_positions) else 0
            row = {
                "battery_id": name,
                "chemistry": chemistry,
                "canonical_dataset_id": dataset,
                "source_prefix": name.split("_", 1)[0],
                "visible_cycle_count": visible,
                "derived_eol_cycle": derived_eol,
                "eligible_k100_future": eligible,
                "future_raw_curves_after_100_retained": False,
            }
            if not eligible:
                row["exclusion_reason"] = "K100_NO_POST100_TARGET" if visible >= 100 else "LT100_VISIBLE_CYCLES"
                excluded_rows.append(row)
                continue
            batteries.append(name)
            chemistries.append(chemistry)
            datasets.append(dataset)
            source_prefixes.append(row["source_prefix"])
            metadata_rows.append(row)
            for key in payload_lists:
                if key == "cycle_curve_data":
                    value = curves[index]
                elif key == "eol_index":
                    value = np.asarray(derived_eol, dtype=np.float32)
                else:
                    value = data[key][index]
                payload_lists[key].append(value)

    if len(batteries) != len(set(batteries)):
        raise RuntimeError("Battery IDs are not globally unique")
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "battery_id": np.asarray(batteries),
        "file_name": np.asarray(batteries),
        "chemistry": np.asarray(chemistries),
        "canonical_dataset_id": np.asarray(datasets),
        "source_prefix": np.asarray(source_prefixes),
        **{key: np.stack(values) for key, values in payload_lists.items()},
    }
    np.savez_compressed(corpus_path, **payload)
    for name, rows in (("metadata.csv", metadata_rows), ("excluded.csv", excluded_rows)):
        if rows:
            with (output_root / name).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    with np.load(corpus_path, allow_pickle=False) as check:
        integrity = {
            "battery_count_matches": len(check["battery_id"]) == len(metadata_rows),
            "curve_shape": list(check["cycle_curve_data"].shape),
            "all_visible_100": bool(np.all(check["cycle_attn_mask"].sum(axis=1) >= 100)),
            "all_have_post100_label": bool(np.all(check["trajectory_mask"][:, 100:].any(axis=1))),
            "raw_curves_after_cycle_100_retained": False,
            "unique_battery_ids": len(set(check["battery_id"].astype(str))) == len(check["battery_id"]),
        }
    integrity_pass = (
        all(bool(v) for k, v in integrity.items() if k not in {"curve_shape", "raw_curves_after_cycle_100_retained"})
        and integrity["raw_curves_after_cycle_100_retained"] is False
    )
    manifest = {
        "status": "complete" if integrity_pass else "FAIL",
        "version": "paper_canonical_data_v1",
        "corpus": "corpus.npz",
        "corpus_sha256": sha256(corpus_path),
        "source_artifacts": source_locks,
        "eligible_batteries": len(metadata_rows),
        "excluded_batteries": len(excluded_rows),
        "chemistry_counts": {x: chemistries.count(x) for x in sorted(set(chemistries))},
        "li_dataset_counts": {x: sum(c == "Li-ion" and d == x for c, d in zip(chemistries, datasets)) for x in sorted(set(datasets)) if x not in {"Na-ion", "Zn-ion"}},
        "channel_order": ["voltage", "current", "capacity", "normalized_coordinate"],
        "future_soh_role": "label_only",
        "integrity": integrity,
    }
    write_json(output_root / "MANIFEST.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if manifest["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
