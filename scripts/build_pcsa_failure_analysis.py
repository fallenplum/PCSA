from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, OUTPUTS, ROOT, SEEDS, write_json


MODELS = ("A0-PM", "Full")
CONTEXT = 100


def valid_curve_values(curves: np.ndarray, cycle_mask: np.ndarray, channel: int) -> np.ndarray:
    values = curves[:, channel, :].astype(np.float32)
    return values[np.broadcast_to(cycle_mask[:, None], values.shape)]


def battery_features(data: dict[str, np.ndarray], index: int) -> dict[str, float]:
    cycle_mask = data["cycle_attn_mask"][index].astype(bool)
    curves = data["cycle_curve_data"][index]
    voltage = valid_curve_values(curves, cycle_mask, 0)
    current = np.abs(valid_curve_values(curves, cycle_mask, 1))
    visible_soh = data["soh_input"][index][cycle_mask]
    early_soh = visible_soh[: min(10, len(visible_soh))]
    trajectory_mask = data["trajectory_mask"][index].astype(bool)
    trajectory = data["soh_trajectory"][index][trajectory_mask]
    diffs = np.diff(trajectory)
    nominal = float(data["nominal_capacity"][index])
    current_p95 = float(np.quantile(current, 0.95))
    return {
        "voltage_mean": float(np.mean(voltage)),
        "voltage_min": float(np.min(voltage)),
        "voltage_max": float(np.max(voltage)),
        "voltage_range": float(np.max(voltage) - np.min(voltage)),
        "early_soh": float(np.mean(early_soh)),
        "life_length": float(data["eol_index"][index]),
        "current_abs_p95": current_p95,
        "c_rate_proxy_p95": current_p95 / nominal if nominal > 0 else float("nan"),
        "nonmonotonicity": float(np.mean(diffs > 0.005)) if len(diffs) else 0.0,
    }


def load_k100_metrics(dataset: str, stage: str) -> tuple[float | None, float | None, float | None, int]:
    values: dict[str, list[float]] = defaultdict(list)
    for model in MODELS:
        for seed in SEEDS:
            path = OUTPUTS / stage / dataset / model / f"seed{seed}/test_predictions/k_slices_per_cell.csv"
            if not path.is_file():
                return None, None, None, 0
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if int(row["context_cycles"]) == CONTEXT:
                        values[model].append(float(row["mape_percent"]))
    if not values["A0-PM"] or not values["Full"]:
        return None, None, None, 0
    a0 = float(np.mean(values["A0-PM"]))
    full = float(np.mean(values["Full"]))
    return a0, full, a0 - full, len(values["Full"])


def quantiles(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    return tuple(float(x) for x in np.quantile(array, [0.25, 0.5, 0.75]))


def main() -> int:
    with np.load(DATA / "corpus.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    chemistry = data["chemistry"].astype(str)
    dataset_ids = data["canonical_dataset_id"].astype(str)
    datasets = sorted(set(dataset_ids[chemistry == "Li-ion"])) + ["Na-ion", "Zn-ion"]
    per_battery = [battery_features(data, index) for index in range(len(chemistry))]

    rows: list[dict[str, object]] = []
    support_keys = (
        "voltage_mean", "voltage_range", "early_soh", "life_length",
        "current_abs_p95", "nonmonotonicity",
    )
    for dataset in datasets:
        target_indices = np.flatnonzero(dataset_ids == dataset)
        if dataset in {"Na-ion", "Zn-ion"}:
            source_indices = np.flatnonzero(chemistry == "Li-ion")
            stage = "crosschem"
        else:
            source_indices = np.flatnonzero((chemistry == "Li-ion") & (dataset_ids != dataset))
            stage = "li_lodo"
        target = [per_battery[int(index)] for index in target_indices]
        source = [per_battery[int(index)] for index in source_indices]
        feature_z = {}
        for key in support_keys:
            source_values = np.asarray([row[key] for row in source], dtype=np.float64)
            target_values = np.asarray([row[key] for row in target], dtype=np.float64)
            scale = max(float(np.std(source_values, ddof=1)), 1e-8)
            feature_z[key] = abs(float(np.mean(target_values)) - float(np.mean(source_values))) / scale
        life_q1, life_median, life_q3 = quantiles([row["life_length"] for row in target])
        cr_q1, cr_median, cr_q3 = quantiles([row["c_rate_proxy_p95"] for row in target])
        a0_k100, full_k100, gain, gain_cells = load_k100_metrics(dataset, stage)
        rows.append({
            "dataset": dataset,
            "chemistry": str(chemistry[target_indices[0]]),
            "battery_count": len(target_indices),
            "voltage_mean": float(np.mean([row["voltage_mean"] for row in target])),
            "voltage_min": float(np.min([row["voltage_min"] for row in target])),
            "voltage_max": float(np.max([row["voltage_max"] for row in target])),
            "early_soh_first10_mean": float(np.mean([row["early_soh"] for row in target])),
            "life_length_q1": life_q1,
            "life_length_median": life_median,
            "life_length_q3": life_q3,
            "current_abs_p95_median": float(np.median([row["current_abs_p95"] for row in target])),
            "c_rate_proxy_p95_q1": cr_q1,
            "c_rate_proxy_p95_median": cr_median,
            "c_rate_proxy_p95_q3": cr_q3,
            "nonmonotonicity_fraction": float(np.mean([row["nonmonotonicity"] for row in target])),
            "support_distance_mean_abs_z": float(np.mean(list(feature_z.values()))),
            "support_feature_z": feature_z,
            "a0_k100_mape_percent": a0_k100,
            "full_k100_mape_percent": full_k100,
            "a0_to_full_gain_k100_mape_points": gain,
            "gain_battery_seed_cells": gain_cells,
        })

    output_csv = ROOT / "results/pcsa_failure_analysis.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = [{key: value for key, value in row.items() if key != "support_feature_z"} for row in rows]
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader(); writer.writerows(flat_rows)

    target_rows = {str(row["dataset"]): row for row in rows}
    pending = [name for name in ("Na-ion", "Zn-ion") if target_rows[name]["a0_to_full_gain_k100_mape_points"] is None]
    negative_li = [
        str(row["dataset"]) for row in rows
        if row["chemistry"] == "Li-ion"
        and row["a0_to_full_gain_k100_mape_points"] is not None
        and float(row["a0_to_full_gain_k100_mape_points"]) < 0
    ]
    payload = {
        "status": "INCOMPLETE" if pending else "COMPLETE",
        "primary_context_cycles": CONTEXT,
        "gain_definition": "A0-PM K100 battery-macro MAPE minus Full PCSA K100 battery-macro MAPE; positive favors Full",
        "nonmonotonicity_definition": "fraction of valid adjacent SOH increments greater than 0.005",
        "support_distance_definition": "mean absolute z shift of target centroids against source batteries over voltage mean/range, early SOH, life length, raw |I| p95 and non-monotonicity",
        "c_rate_proxy_warning": "|I| p95 / nominal_capacity is descriptive only; heterogeneous source units can make it non-physical, especially for Zn-ion.",
        "pending_crosschem": pending,
        "negative_transfer_li_datasets": negative_li,
        "rows": rows,
    }
    write_json(ROOT / "results/PCSA_FAILURE_ANALYSIS.json", payload)

    report = [
        "# Full PCSA 低成本失效分析（K=100）", "",
        f"状态：**{payload['status']}**。增益定义为 `A0-PM MAPE - Full PCSA MAPE`，正值表示 Full 更好。", "",
        "| Dataset | Chemistry | Voltage mean [min,max] | Early SOH (first 10) | Life length median [IQR] | C-rate proxy p95 median [IQR] | Non-monotonicity | Support distance | A0→Full gain (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        gain = row["a0_to_full_gain_k100_mape_points"]
        gain_text = "pending" if gain is None else f"{float(gain):.3f}"
        report.append(
            f"| {row['dataset']} | {row['chemistry']} | {row['voltage_mean']:.3f} "
            f"[{row['voltage_min']:.3f},{row['voltage_max']:.3f}] | {row['early_soh_first10_mean']:.3f} | "
            f"{row['life_length_median']:.0f} [{row['life_length_q1']:.0f},{row['life_length_q3']:.0f}] | "
            f"{row['c_rate_proxy_p95_median']:.2f} [{row['c_rate_proxy_p95_q1']:.2f},{row['c_rate_proxy_p95_q3']:.2f}] | "
            f"{100.0 * row['nonmonotonicity_fraction']:.2f}% | {row['support_distance_mean_abs_z']:.2f} | {gain_text} |"
        )
    report.extend([
        "", "## 结果驱动观察", "",
    ])
    if not pending:
        na = target_rows["Na-ion"]
        zn = target_rows["Zn-ion"]
        report.extend([
            f"- Na-ion 的 A0→Full 增益为 {na['a0_to_full_gain_k100_mape_points']:.3f} pp（相对 A0 约 {100.0 * float(na['a0_to_full_gain_k100_mape_points']) / float(na['a0_k100_mape_percent']):.1f}%）；Full K=100 MAPE 为 {na['full_k100_mape_percent']:.3f}%。",
            f"- Zn-ion 的增益仅 {zn['a0_to_full_gain_k100_mape_points']:.3f} pp（相对 A0 约 {100.0 * float(zn['a0_to_full_gain_k100_mape_points']) / float(zn['a0_k100_mape_percent']):.1f}%）；Full K=100 MAPE 仍为 {zn['full_k100_mape_percent']:.3f}%。因此 Zn 不是完全无增益，而是增益不足以弥补任务与域差异。",
            f"- Na-ion 的 SOH 非单调率为 {100.0 * na['nonmonotonicity_fraction']:.2f}%，寿命 IQR 宽度为 {na['life_length_q3'] - na['life_length_q1']:.0f} cycles；Zn-ion 分别为 {100.0 * zn['nonmonotonicity_fraction']:.2f}% 和 {zn['life_length_q3'] - zn['life_length_q1']:.0f} cycles。Na 更规则、寿命分布更集中，这与 Full 的 last-SOH 锚定和双坐标外推更匹配的机制假说一致，但不能单凭该表确认因果。",
            f"- Zn-ion 的电压均值为 {zn['voltage_mean']:.3f} V，明显低于 Li 源域主范围；其综合支持距离 {zn['support_distance_mean_abs_z']:.2f} 也高于 Na-ion 的 {na['support_distance_mean_abs_z']:.2f}。这支持输入支持失配解释，但仍不是因果证明。",
        ])
    report.extend([
        "", "## 可支持的解释边界", "",
        "- PCSA 的增益来自可见阶段形态、当前 SOH 与未来轨迹之间的稳定对应；当目标域的电压窗口、电流尺度、寿命或非单调性明显越出训练支持时，条件化会失配，Full 可能退化为负迁移。",
        f"- 当前 Li 域内负迁移数据集：{', '.join(negative_li) if negative_li else '无'}。这是一项描述性关联检查，不是新的因果显著性检验。",
        "- MICH、RWTH、Stanford_2 的支持距离并非最大，但 Full 仍为负迁移或近零，说明一个全局域距离不能单独解释 PCSA 成败；还涉及局部轨迹形态与 last-SOH/双坐标归纳偏置是否匹配。",
        "- C-rate proxy 对跨来源单位非常敏感。Zn-ion 的异常值应被解释为输入支持/单位一致性风险，不能直接写成真实倍率。",
    ])
    (ROOT / "report/PCSA_FAILURE_ANALYSIS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "rows": len(rows), "pending": pending}, indent=2))
    return 0 if not pending else 2


if __name__ == "__main__":
    raise SystemExit(main())
