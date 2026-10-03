"""Generate locked N2R horizon and validation-error stratification tables."""
from __future__ import annotations

import csv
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
CONTEXT = 100
VARIANTS = {
    "N2R-R0_BASE": "results/n1a_input_attribution/N1A-V4_SOH_RAW",
    "N2R-R1_GCONV_DUALABS": "results/n2r_dev/N2R-R1_GCONV_DUALABS",
    "N2R-R2_GCONV_AD": "results/n2r_dev/N2R-R2_GCONV_AD",
    "N2R-R3_GCONV_AMF": "results/n2r_dev/N2R-R3_GCONV_AMF",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rep(variant: str, fold: str) -> dict[str, np.ndarray]:
    if variant == "N2R-R0_BASE":
        path = ROOT / VARIANTS[variant] / fold / f"seed{SEED}" / "latent_representation.npz"
        z = np.load(path, allow_pickle=True)
        return {"target": z["val_target"], "prediction": z["val_prediction"], "mask": z["val_target_mask"], "battery_id": z["val_battery_id"], "dataset": z["val_dataset"], "eol": z["val_eol_index"], "q": z["val_soh_prefix"]}
    path = ROOT / VARIANTS[variant] / fold / f"seed{SEED}" / "validation_representation.npz"
    z = np.load(path, allow_pickle=True)
    return {"target": z["target"], "prediction": z["prediction"], "mask": z["target_mask"], "battery_id": z["battery_id"], "dataset": z["dataset"], "eol": z["eol_index"], "q": z["soh_prefix"]}


def raw_descriptors(fold: str) -> dict[str, np.ndarray]:
    _, data, _ = n1a.n1.fold_data(fold)
    val_idx = np.flatnonzero(data["split"].astype(str) == "val")
    raw = data["cycle_curve_data"][val_idx].astype(np.float32, copy=False)
    ref = raw[:, 1:5, :3, :].mean(axis=1, keepdims=True)
    deformation = np.sqrt(np.mean((raw[:, :, :3, :] - ref) ** 2, axis=(2, 3)))
    mask = data["cycle_attn_mask"][val_idx].astype(bool)
    q = data["soh_input"][val_idx].astype(np.float32, copy=False)
    slopes = np.zeros(len(val_idx), dtype=np.float32)
    x = np.arange(5, dtype=np.float32)
    for i in range(len(val_idx)):
        use = np.flatnonzero(mask[i])[:5]
        if len(use) >= 2:
            slopes[i] = np.polyfit(x[: len(use)], q[i, use], 1)[0]
    return {"deformation": deformation, "mask": mask, "slope": slopes, "battery_id": data["file_name"][val_idx].astype(str), "dataset": data["canonical_dataset_id"][val_idx].astype(str)}


def battery_metrics(rep: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    target = rep["target"].astype(float)
    pred = rep["prediction"].astype(float)
    mask = rep["mask"].astype(bool)
    for i in range(len(target)):
        keep = mask[i]
        err = pred[i, keep] - target[i, keep]
        denom = np.maximum(np.abs(target[i, keep]), 1e-6)
        rows.append({
            "battery_id": str(rep["battery_id"][i]), "dataset": str(rep["dataset"][i]), "eol_index": float(rep["eol"][i]),
            "valid_points": int(keep.sum()), "mape_percent": float(np.mean(np.abs(err) / denom) * 100.0),
            "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err * err))),
        })
    return rows


def quantile_level(value: float, values: np.ndarray) -> str:
    q1, q2 = np.nanpercentile(values, [33.333333, 66.666667])
    if value <= q1:
        return "low"
    if value >= q2:
        return "high"
    return "mid"


def main() -> int:
    horizon_rows: list[dict] = []
    strata_rows: list[dict] = []
    for fold in FOLDS:
        desc = raw_descriptors(fold)
        for variant in VARIANTS:
            rep = load_rep(variant, fold)
            if not np.array_equal(rep["battery_id"].astype(str), desc["battery_id"]):
                raise RuntimeError(f"battery order mismatch: {variant}/{fold}")
            target = rep["target"].astype(float); pred = rep["prediction"].astype(float); mask = rep["mask"].astype(bool)
            for j in range(target.shape[1]):
                keep = mask[:, j]
                if not keep.any():
                    continue
                err = pred[keep, j] - target[keep, j]
                denom = np.maximum(np.abs(target[keep, j]), 1e-6)
                horizon_rows.append({
                    "variant": variant, "fold": fold, "cycle_index": CONTEXT + j,
                    "valid_battery_count": int(keep.sum()), "mape_percent": float(np.mean(np.abs(err) / denom) * 100.0),
                    "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err * err))),
                })
            rows = battery_metrics(rep)
            desc_deformation = np.asarray([float(np.mean(desc["deformation"][i][desc["mask"][i]])) for i in range(len(rows))])
            desc_slope = desc["slope"].astype(float)
            desc_eol = rep["eol"].astype(float)
            for i, row in enumerate(rows):
                for name, values, value in (("early_soh_slope", desc_slope, desc_slope[i]), ("raw_deformation_magnitude", desc_deformation, desc_deformation[i]), ("eol_lifetime", desc_eol, desc_eol[i])):
                    strata_rows.append({
                        "variant": variant, "fold": fold, "dataset": row["dataset"], "battery_id": row["battery_id"],
                        "stratifier": name, "stratum": quantile_level(float(value), values), "descriptor_value": float(value),
                        "mape_percent": row["mape_percent"], "mae": row["mae"], "rmse": row["rmse"], "valid_points": row["valid_points"],
                    })
                strata_rows.append({
                    "variant": variant, "fold": fold, "dataset": row["dataset"], "battery_id": row["battery_id"],
                    "stratifier": "dataset", "stratum": row["dataset"], "descriptor_value": "", "mape_percent": row["mape_percent"],
                    "mae": row["mae"], "rmse": row["rmse"], "valid_points": row["valid_points"],
                })
    write_csv(ROOT / "results" / "n2r_dev" / "per_horizon.csv", horizon_rows)
    write_csv(ROOT / "results" / "n2r_dev" / "error_stratification.csv", strata_rows)
    print({"per_horizon_rows": len(horizon_rows), "stratification_rows": len(strata_rows), "status": "PASS"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
