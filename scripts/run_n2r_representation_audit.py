"""Post-hoc representation and adaptive-gate diagnostics for N2R.

This script only reads sealed validation representations and source-validation
raw prefixes.  It does not retrain, tune, or materialize outer-test rows.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
VARIANTS = ("N2R-R1_GCONV_DUALABS", "N2R-R2_GCONV_AD", "N2R-R3_GCONV_AMF")
EPS = 1e-8


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.std(x[keep]) < EPS or np.std(y[keep]) < EPS:
        return None
    return float(np.corrcoef(x[keep], y[keep])[0, 1])


def raw_descriptors(fold: str) -> dict[str, np.ndarray]:
    """Return validation-only raw deformation and early SOH slope descriptors."""
    _, data, _ = n1a.n1.fold_data(fold)
    split = data["split"].astype(str)
    val_idx = np.flatnonzero(split == "val")
    raw = data["cycle_curve_data"][val_idx].astype(np.float32, copy=False)
    # Reference is the mean of legal prefix cycles 1--5 and excludes coordinate.
    ref = raw[:, 1:5, :3, :].mean(axis=1, keepdims=True)
    delta = raw[:, :, :3, :] - ref
    magnitude = np.sqrt(np.mean(delta * delta, axis=(2, 3))).astype(np.float32)
    mask = data["cycle_attn_mask"][val_idx].astype(bool)
    q = data["soh_input"][val_idx].astype(np.float32, copy=False)
    slopes = np.zeros(len(val_idx), dtype=np.float32)
    x = np.arange(5, dtype=np.float32)
    for i in range(len(val_idx)):
        valid = np.flatnonzero(mask[i])
        use = valid[valid < 5]
        if len(use) >= 2:
            slopes[i] = np.polyfit(x[use], q[i, use], 1)[0]
        elif len(valid) >= 2:
            use = valid[: min(5, len(valid))]
            slopes[i] = np.polyfit(use.astype(np.float32), q[i, use], 1)[0]
    return {
        "magnitude": magnitude,
        "mask": mask,
        "q": q,
        "slope": slopes,
        "battery_id": np.asarray(data["file_name"][val_idx]).astype(str),
        "dataset": np.asarray(data["canonical_dataset_id"][val_idx]).astype(str),
    }


def representation_audit(out_root: Path) -> None:
    summary_rows: list[dict] = []
    cosine_rows: list[dict] = []
    norm_rows: list[dict] = []
    gate_cycle_rows: list[dict] = []
    gate_fold_rows: list[dict] = []
    all_gate: list[dict] = []

    for fold in FOLDS:
        desc = raw_descriptors(fold)
        for variant in VARIANTS:
            path = ROOT / "results" / "n2r_dev" / variant / fold / f"seed{SEED}" / "validation_representation.npz"
            z = np.load(path, allow_pickle=True)
            absolute = z["diagnostic_absolute"].astype(np.float64)
            second = z["diagnostic_second"].astype(np.float64)
            mask = z["cycle_mask"].astype(bool)
            cosine = np.sum(absolute * second, axis=-1) / (np.linalg.norm(absolute, axis=-1) * np.linalg.norm(second, axis=-1) + EPS)
            abs_norm = np.linalg.norm(absolute, axis=-1)
            second_norm = np.linalg.norm(second, axis=-1)
            feature_delta = np.linalg.norm(second - absolute, axis=-1)
            for cycle in range(absolute.shape[1]):
                keep = mask[:, cycle]
                if not keep.any():
                    continue
                cosine_rows.append({
                    "variant": variant, "fold": fold, "cycle_index": cycle,
                    "valid_battery_count": int(keep.sum()),
                    "cosine_mean": float(np.mean(cosine[keep, cycle])),
                    "cosine_std": float(np.std(cosine[keep, cycle])),
                })
                norm_rows.append({
                    "variant": variant, "fold": fold, "cycle_index": cycle,
                    "valid_battery_count": int(keep.sum()),
                    "abs_norm_mean": float(np.mean(abs_norm[keep, cycle])),
                    "second_norm_mean": float(np.mean(second_norm[keep, cycle])),
                    "feature_deformation_norm_mean": float(np.mean(feature_delta[keep, cycle])),
                })
            valid = mask
            summary_rows.append({
                "variant": variant,
                "fold": fold,
                "valid_battery_count": int(valid.shape[0]),
                "valid_cycle_cells": int(valid.sum()),
                "cosine_mean": float(np.mean(cosine[valid])),
                "cosine_std": float(np.std(cosine[valid])),
                "abs_norm_mean": float(np.mean(abs_norm[valid])),
                "second_norm_mean": float(np.mean(second_norm[valid])),
                "feature_deformation_norm_mean": float(np.mean(feature_delta[valid])),
            })

            if variant == "N2R-R3_GCONV_AMF":
                gate = z["diagnostic_gate"].astype(np.float64)
                gate_mean = gate.mean(axis=-1)
                # The representation and validation loader are both sequential;
                # assert the descriptor order before using raw deformation.
                if not np.array_equal(z["battery_id"].astype(str), desc["battery_id"]):
                    raise RuntimeError(f"battery order mismatch in {fold}")
                if not np.array_equal(z["dataset"].astype(str), desc["dataset"]):
                    raise RuntimeError(f"dataset order mismatch in {fold}")
                for cycle in range(gate.shape[1]):
                    keep = mask[:, cycle]
                    if not keep.any():
                        continue
                    row = {
                        "variant": variant, "fold": fold, "cycle_index": cycle,
                        "valid_battery_count": int(keep.sum()),
                        "gate_mean": float(np.mean(gate_mean[keep, cycle])),
                        "gate_std": float(np.std(gate_mean[keep, cycle])),
                        "gate_channel_mean": float(np.mean(gate[keep, cycle])),
                        "raw_deformation_magnitude_mean": float(np.mean(desc["magnitude"][keep, cycle])),
                        "observed_q_mean": float(np.mean(desc["q"][keep, cycle])),
                        "early_soh_slope_mean": float(np.mean(desc["slope"][keep])),
                    }
                    gate_cycle_rows.append(row)
                valid_cells = mask
                gate_fold_rows.append({
                    "variant": variant, "fold": fold,
                    "valid_battery_count": int(mask.shape[0]),
                    "gate_mean": float(np.mean(gate_mean[valid_cells])),
                    "gate_std": float(np.std(gate_mean[valid_cells])),
                    "raw_deformation_magnitude_mean": float(np.mean(desc["magnitude"][valid_cells])),
                    "observed_q_mean": float(np.mean(desc["q"][valid_cells])),
                    "early_soh_slope_mean": float(np.mean(desc["slope"])),
                })
                for i in range(gate.shape[0]):
                    for cycle in range(gate.shape[1]):
                        if not mask[i, cycle]:
                            continue
                        all_gate.append({
                            "fold": fold,
                            "cycle_index": cycle,
                            "gate_mean": float(gate_mean[i, cycle]),
                            "raw_deformation_magnitude": float(desc["magnitude"][i, cycle]),
                            "observed_q": float(desc["q"][i, cycle]),
                            "early_soh_slope": float(desc["slope"][i]),
                        })

    write_csv(out_root / "summary.csv", summary_rows)
    write_csv(out_root / "cosine_by_cycle.csv", cosine_rows)
    write_csv(out_root / "norm_by_cycle.csv", norm_rows)
    gate_root = ROOT / "results" / "n2r_gate"
    write_csv(gate_root / "gate_by_cycle.csv", gate_cycle_rows)
    write_csv(gate_root / "gate_by_fold.csv", gate_fold_rows)
    flat = {key: np.asarray([r[key] for r in all_gate], dtype=float) for key in ("cycle_index", "gate_mean", "raw_deformation_magnitude", "observed_q", "early_soh_slope")}
    correlations = {
        "status": "PASS",
        "rows": len(all_gate),
        "overall": {
            "gate_vs_cycle": pearson(flat["gate_mean"], flat["cycle_index"]),
            "gate_vs_raw_deformation": pearson(flat["gate_mean"], flat["raw_deformation_magnitude"]),
            "gate_vs_observed_q": pearson(flat["gate_mean"], flat["observed_q"]),
            "gate_vs_early_soh_slope": pearson(flat["gate_mean"], flat["early_soh_slope"]),
        },
        "by_fold": {},
        "near_static_rule": "gate mean cycle std < 0.01 is flagged as near-static",
    }
    for fold in FOLDS:
        rows = [r for r in all_gate if r["fold"] == fold]
        correlations["by_fold"][fold] = {
            "rows": len(rows),
            "gate_vs_cycle": pearson(np.asarray([r["gate_mean"] for r in rows]), np.asarray([r["cycle_index"] for r in rows])),
            "gate_vs_raw_deformation": pearson(np.asarray([r["gate_mean"] for r in rows]), np.asarray([r["raw_deformation_magnitude"] for r in rows])),
            "gate_vs_observed_q": pearson(np.asarray([r["gate_mean"] for r in rows]), np.asarray([r["observed_q"] for r in rows])),
            "gate_vs_early_soh_slope": pearson(np.asarray([r["gate_mean"] for r in rows]), np.asarray([r["early_soh_slope"] for r in rows])),
        }
    gate_root.mkdir(parents=True, exist_ok=True)
    (gate_root / "gate_correlations.json").write_text(json.dumps(correlations, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"representation_rows": len(summary_rows), "gate_rows": len(all_gate), "status": "PASS"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    representation_audit(ROOT / "results" / "n2r_representation")
