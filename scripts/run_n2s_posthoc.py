"""Generate N2S residual, horizon, gate, and validation-only stratification tables."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
CONTEXT = 100
VARIANTS = ("N2S-S0_BASE", "N2S-S1_ABS_RESID", "N2S-S2_DELTA_RESID", "N2S-S3_STATIC_DELTA", "N2S-S4_DYNAMIC_DELTA")
TRAIN_VARIANTS = VARIANTS[1:]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.std(x[keep]) == 0 or np.std(y[keep]) == 0:
        return None
    return float(np.corrcoef(x[keep], y[keep])[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return None
    rx = np.argsort(np.argsort(x[keep])).astype(float); ry = np.argsort(np.argsort(y[keep])).astype(float)
    return pearson(rx, ry)


def load_rep(variant: str, fold: str) -> dict[str, np.ndarray]:
    if variant == "N2S-S0_BASE":
        path = ROOT / "results/n1a_input_attribution/N1A-V4_SOH_RAW" / fold / f"seed{SEED}" / "latent_representation.npz"
        z = np.load(path, allow_pickle=True)
        return {"history": z["val_history"], "mask": z["val_target_mask"], "cycle_mask": z["val_cycle_mask"], "target": z["val_target"], "prediction": z["val_prediction"], "battery_id": z["val_battery_id"], "dataset": z["val_dataset"], "eol": z["val_eol_index"], "q": z["val_soh_prefix"]}
    path = ROOT / "results/n2s_dev" / variant / fold / f"seed{SEED}" / "validation_representation.npz"
    z = np.load(path, allow_pickle=True)
    result = {"history": z["history"], "mask": z["target_mask"], "cycle_mask": z["cycle_mask"], "target": z["target"], "prediction": z["prediction"], "battery_id": z["battery_id"], "dataset": z["dataset"], "eol": z["eol_index"], "q": z["soh_prefix"]}
    for key in ("h_base", "residual", "residual_pre", "residual_applied", "gate"):
        if "diagnostic_" + key in z.files:
            result[key] = z["diagnostic_" + key]
    return result


def descriptors(fold: str) -> dict[str, np.ndarray]:
    _, data, _ = n1a.n1.fold_data(fold)
    val_idx = np.flatnonzero(data["split"].astype(str) == "val")
    raw = data["cycle_curve_data"][val_idx].astype(np.float32, copy=False)
    ref = raw[:, :5, :3, :].mean(axis=1, keepdims=True)
    deformation = np.sqrt(np.mean((raw[:, :, :3, :] - ref) ** 2, axis=(2, 3)))
    mask = data["cycle_attn_mask"][val_idx].astype(bool)
    q = data["soh_input"][val_idx].astype(np.float32, copy=False)
    slope = np.zeros(len(val_idx), dtype=np.float32); x = np.arange(5, dtype=np.float32)
    for i in range(len(val_idx)):
        use = np.flatnonzero(mask[i])[:5]
        if len(use) >= 2:
            slope[i] = np.polyfit(x[:len(use)], q[i, use], 1)[0]
    return {"deformation": deformation, "mask": mask, "q": q, "slope": slope, "battery_id": data["file_name"][val_idx].astype(str), "dataset": data["canonical_dataset_id"][val_idx].astype(str)}


def battery_metrics(rep: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for i in range(len(rep["target"])):
        keep = rep["mask"][i].astype(bool); err = rep["prediction"][i, keep].astype(float) - rep["target"][i, keep].astype(float); denom = np.maximum(np.abs(rep["target"][i, keep].astype(float)), 1e-6)
        rows.append({"battery_id": str(rep["battery_id"][i]), "dataset": str(rep["dataset"][i]), "eol_index": float(rep["eol"][i]), "valid_points": int(keep.sum()), "mape_percent": float(np.mean(np.abs(err) / denom) * 100.0), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err * err)))})
    return rows


def stratum(value: float, values: np.ndarray) -> str:
    q1, q2 = np.nanpercentile(values, [33.333333, 66.666667])
    return "low" if value <= q1 else ("high" if value >= q2 else "mid")


def main() -> int:
    horizon_rows: list[dict] = []; strat_rows: list[dict] = []; residual_cycle: list[dict] = []; residual_fold: list[dict] = []; gate_cycle: list[dict] = []; gate_battery: list[dict] = []; static_rows: list[dict] = []; all_gate: list[dict] = []
    for fold in FOLDS:
        desc = descriptors(fold)
        for variant in VARIANTS:
            rep = load_rep(variant, fold)
            if not np.array_equal(rep["battery_id"].astype(str), desc["battery_id"]):
                raise RuntimeError(f"battery order mismatch: {variant}/{fold}")
            target = rep["target"].astype(float); pred = rep["prediction"].astype(float); mask = rep["mask"].astype(bool); cycle_mask = rep["cycle_mask"].astype(bool)
            for j in range(target.shape[1]):
                keep = mask[:, j]
                if not keep.any(): continue
                err = pred[keep, j] - target[keep, j]; denom = np.maximum(np.abs(target[keep, j]), 1e-6)
                horizon_rows.append({"variant": variant, "fold": fold, "cycle_index": CONTEXT + j, "valid_battery_count": int(keep.sum()), "mape_percent": float(np.mean(np.abs(err) / denom) * 100.0), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err * err)))})
            rows = battery_metrics(rep)
            deformation = np.asarray([float(np.mean(desc["deformation"][i][desc["mask"][i]])) for i in range(len(rows))])
            for i, row in enumerate(rows):
                for name, values, value in (("early_soh_slope", desc["slope"].astype(float), float(desc["slope"][i])), ("raw_deformation_magnitude", deformation, float(deformation[i])), ("eol_lifetime", rep["eol"].astype(float), float(rep["eol"][i]))):
                    strat_rows.append({"variant": variant, "fold": fold, "dataset": row["dataset"], "battery_id": row["battery_id"], "stratifier": name, "stratum": stratum(value, values), "descriptor_value": value, "mape_percent": row["mape_percent"], "mae": row["mae"], "rmse": row["rmse"], "valid_points": row["valid_points"]})
                strat_rows.append({"variant": variant, "fold": fold, "dataset": row["dataset"], "battery_id": row["battery_id"], "stratifier": "dataset", "stratum": row["dataset"], "descriptor_value": "", "mape_percent": row["mape_percent"], "mae": row["mae"], "rmse": row["rmse"], "valid_points": row["valid_points"]})

            if variant in TRAIN_VARIANTS:
                base = rep["h_base"].astype(float); residual = rep["residual"].astype(float); applied = rep["residual_applied"].astype(float); pre = rep["residual_pre"].astype(float)
                base_norm = np.linalg.norm(base, axis=-1); residual_norm = np.linalg.norm(residual, axis=-1); applied_norm = np.linalg.norm(applied, axis=-1); pre_norm = np.linalg.norm(pre, axis=-1); ratio = applied_norm / np.maximum(base_norm, 1e-8); cosine = np.sum(base * residual, axis=-1) / (base_norm * residual_norm + 1e-8)
                gate = rep.get("gate")
                for cycle in range(base.shape[1]):
                    keep = cycle_mask[:, cycle]
                    if not keep.any(): continue
                    row = {"variant": variant, "fold": fold, "cycle_index": cycle, "valid_battery_count": int(keep.sum()), "base_norm_mean": float(np.mean(base_norm[keep, cycle])), "residual_norm_mean": float(np.mean(residual_norm[keep, cycle])), "applied_norm_mean": float(np.mean(applied_norm[keep, cycle])), "residual_base_ratio_mean": float(np.mean(ratio[keep, cycle])), "base_residual_cosine_mean": float(np.mean(cosine[keep, cycle])), "residual_pre_norm_mean": float(np.mean(pre_norm[keep, cycle]))}
                    if gate is not None: row.update({"gate_mean": float(np.mean(gate[keep, cycle])), "gate_std": float(np.std(gate[keep, cycle]))})
                    residual_cycle.append(row)
                valid = cycle_mask
                row = {"variant": variant, "fold": fold, "valid_battery_count": int(cycle_mask.shape[0]), "base_norm_mean": float(np.mean(base_norm[valid])), "residual_norm_mean": float(np.mean(residual_norm[valid])), "applied_norm_mean": float(np.mean(applied_norm[valid])), "residual_base_ratio_mean": float(np.mean(ratio[valid])), "base_residual_cosine_mean": float(np.mean(cosine[valid])), "residual_pre_norm_mean": float(np.mean(pre_norm[valid]))}
                if gate is not None: row.update({"gate_mean": float(np.mean(gate[valid])), "gate_std": float(np.std(gate[valid]))})
                residual_fold.append(row)
                if variant == "N2S-S3_STATIC_DELTA":
                    ckpt = ROOT / "results/n2s_dev" / variant / fold / f"seed{SEED}" / "best_model.pt"; state = torch.load(ckpt, map_location="cpu", weights_only=True); scale = torch.sigmoid(state["cycle_encoder.static_scale.logits"]).numpy()
                    for channel, value in enumerate(scale): static_rows.append({"variant": variant, "fold": fold, "channel": channel, "scale": float(value)})
                if variant == "N2S-S4_DYNAMIC_DELTA":
                    gate_mean = gate.mean(axis=-1)
                    for cycle in range(gate.shape[1]):
                        keep = cycle_mask[:, cycle]
                        if keep.any(): gate_cycle.append({"variant": variant, "fold": fold, "cycle_index": cycle, "valid_battery_count": int(keep.sum()), "gate_mean": float(np.mean(gate_mean[keep, cycle])), "gate_std": float(np.std(gate_mean[keep, cycle])), "gate_channel_std_mean": float(np.mean(np.std(gate[keep, cycle], axis=-1))), "raw_deformation_magnitude_mean": float(np.mean(desc["deformation"][keep, cycle])), "observed_q_mean": float(np.mean(desc["q"][keep, cycle])), "early_soh_slope_mean": float(np.mean(desc["slope"][keep]))})
                    for i in range(gate.shape[0]):
                        keep = cycle_mask[i]
                        vals = gate_mean[i, keep]
                        gate_battery.append({"variant": variant, "fold": fold, "battery_id": str(rep["battery_id"][i]), "dataset": str(rep["dataset"][i]), "gate_mean": float(np.mean(vals)), "within_battery_temporal_gate_std": float(np.std(vals)), "raw_deformation_magnitude": float(np.mean(desc["deformation"][i, keep])), "observed_q_mean": float(np.mean(desc["q"][i, keep])), "early_soh_slope": float(desc["slope"][i]), "delta_hidden_norm_mean": float(np.mean(pre_norm[i, keep]))})
                        for cycle in np.flatnonzero(keep): all_gate.append({"fold": fold, "cycle_index": int(cycle), "gate_mean": float(gate_mean[i, cycle]), "raw_deformation_magnitude": float(desc["deformation"][i, cycle]), "observed_q": float(desc["q"][i, cycle]), "early_soh_slope": float(desc["slope"][i]), "delta_hidden_norm": float(pre_norm[i, cycle])})
    write_csv(ROOT / "results/n2s_dev/per_horizon.csv", horizon_rows); write_csv(ROOT / "results/n2s_dev/error_stratification.csv", strat_rows); write_csv(ROOT / "results/n2s_residual/residual_by_cycle.csv", residual_cycle); write_csv(ROOT / "results/n2s_residual/residual_by_fold.csv", residual_fold); write_csv(ROOT / "results/n2s_gate/static_scale.csv", static_rows); write_csv(ROOT / "results/n2s_gate/dynamic_gate_by_cycle.csv", gate_cycle); write_csv(ROOT / "results/n2s_gate/dynamic_gate_by_battery.csv", gate_battery)
    overall = {key: np.asarray([row[key] for row in all_gate], dtype=float) for key in ("cycle_index", "gate_mean", "raw_deformation_magnitude", "observed_q", "early_soh_slope", "delta_hidden_norm")}
    correlations = {"status": "PASS", "rows": len(all_gate), "overall": {}, "by_fold": {}, "variation": {}}
    for name, key in (("gate_vs_cycle", "cycle_index"), ("gate_vs_observed_q", "observed_q"), ("gate_vs_early_soh_slope", "early_soh_slope"), ("gate_vs_raw_deformation_magnitude", "raw_deformation_magnitude"), ("gate_vs_delta_hidden_norm", "delta_hidden_norm")):
        correlations["overall"][name] = {"pearson": pearson(overall["gate_mean"], overall[key]), "spearman": spearman(overall["gate_mean"], overall[key])}
    for fold in FOLDS:
        sub = [row for row in all_gate if row["fold"] == fold]; arr = {key: np.asarray([row[key] for row in sub], dtype=float) for key in overall}
        correlations["by_fold"][fold] = {name: {"pearson": pearson(arr["gate_mean"], arr[key]), "spearman": spearman(arr["gate_mean"], arr[key])} for name, key in (("gate_vs_cycle", "cycle_index"), ("gate_vs_observed_q", "observed_q"), ("gate_vs_early_soh_slope", "early_soh_slope"), ("gate_vs_raw_deformation_magnitude", "raw_deformation_magnitude"), ("gate_vs_delta_hidden_norm", "delta_hidden_norm"))}
    gate_battery_arr = np.asarray([float(row["gate_mean"]) for row in gate_battery]); within = np.asarray([float(row["within_battery_temporal_gate_std"]) for row in gate_battery]); means_by_fold = [np.mean([float(row["gate_mean"]) for row in gate_battery if row["fold"] == fold]) for fold in FOLDS]
    correlations["variation"] = {"overall_gate_mean": float(np.mean(gate_battery_arr)), "overall_gate_std": float(np.std(gate_battery_arr)), "within_battery_temporal_gate_std_mean": float(np.mean(within)), "between_battery_gate_mean_std": float(np.std(gate_battery_arr)), "between_fold_gate_mean_std": float(np.std(means_by_fold)), "near_static_threshold": 0.01}
    (ROOT / "results/n2s_gate").mkdir(parents=True, exist_ok=True); (ROOT / "results/n2s_gate/gate_correlations.json").write_text(json.dumps(correlations, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"per_horizon_rows": len(horizon_rows), "residual_cycle_rows": len(residual_cycle), "gate_rows": len(all_gate), "status": "PASS"}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
