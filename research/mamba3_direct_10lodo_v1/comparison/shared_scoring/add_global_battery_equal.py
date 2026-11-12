"""Recompute battery-equal risks from saved private cell/seed metric rows only."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from scoring import average_seeds, file_sha, global_battery_equal, read_json, write_csv, write_json


def run(private_cell_seed_csv, public_root):
    rows = []
    with Path(private_cell_seed_csv).open(encoding="utf-8-sig", newline="") as stream:
        for source in csv.DictReader(stream):
            rows.append({key: value if key in ("model", "domain", "id", "window")
                         else int(value) if key in ("seed", "points") else float(value)
                         for key, value in source.items()})
    averaged = average_seeds(rows)
    aggregate = global_battery_equal(averaged)
    root = Path(public_root)
    write_csv(root / "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv", aggregate)
    protocol = dict(aggregation="mean_three_seed_risks_per_cell_then_equal_weight_supported_cells",
        primary_ranking_remains="ten_domain_equal_weight_full_MAPE",
        RMSE_definitions=dict(mean_cell_RMSE="mean of each cell's mean seed RMSE risk",
                              sqrt_mean_cell_MSE="square root of mean cell and seed MSE risks"),
        private_source_metric_rows_sha256=file_sha(private_cell_seed_csv),
        source_rows=len(rows), paired_cell_window_rows=len(averaged), target_arrays_read=0,
        source_labels_read=0, optimizer_updates=0, rows=aggregate)
    write_json(root / "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.json", protocol)
    write_comparison(read_json(root / "PUBLIC_SUMMARY.json"), aggregate, root)
    return protocol


def write_comparison(summary, aggregate, root):
    root = Path(root)
    domain_risks = {(row["model"], row["window"]): row for row in summary["overall"]}
    cell_risks = {(row["model"], row["window"]): row for row in aggregate}
    comparison = []
    for (model, window), row in sorted(cell_risks.items()):
        domain = domain_risks[(model, window)]
        domain_sr = domain_risks[("SR-111", window)]
        cell_sr = cell_risks[("SR-111", window)]
        domain_gain = domain["MAPE"] - domain_sr["MAPE"]
        cell_gain = row["MAPE"] - cell_sr["MAPE"]
        comparison.append(dict(model=model, window=window, domains=row["domains"], cells=row["cells"],
            domain_equal_MAPE=domain["MAPE"], global_battery_equal_MAPE=row["MAPE"],
            SR111_gain_domain_equal_MAPE=domain_gain, SR111_gain_battery_equal_MAPE=cell_gain,
            MAPE_direction_agrees=bool(np.sign(domain_gain) == np.sign(cell_gain)),
            domain_equal_MAE=domain["MAE"], global_battery_equal_MAE=row["MAE"],
            SR111_gain_domain_equal_MAE=domain["MAE"] - domain_sr["MAE"],
            SR111_gain_battery_equal_MAE=row["MAE"] - cell_sr["MAE"]))
    write_csv(root / "DOMAIN_VS_BATTERY_EQUAL_COMPARISON.csv", comparison)
    focus = set(summary["figure_models"])
    full = [row for row in comparison if row["window"] == "full" and row["model"] in focus]
    lines = ["# 域等权与全队列电池等权敏感性", "",
        "先对同一电池的三个已拟合种子风险取均值，再跨该窗口有合法支持的电池等权。主排序继续使用十域等权全轨迹MAPE。", "",
        "| 模型 | 域等权MAPE | 电池等权MAPE | SR收益域等权 | SR收益电池等权 |", "|---|---:|---:|---:|---:|"]
    for row in full:
        lines.append(f"| {row['model']} | {row['domain_equal_MAPE']:.6f} | {row['global_battery_equal_MAPE']:.6f} | {row['SR111_gain_domain_equal_MAPE']:+.6f} | {row['SR111_gain_battery_equal_MAPE']:+.6f} |")
    lines.extend(["", "MAPE与收益单位为百分点，收益定义为对照减SR-111。窗口与来源支持数详见CSV和JSON。mean_cell_RMSE沿用逐电池风险平均定义，sqrt_mean_cell_MSE另列。二者均基于逐种子误差风险，没有先平均预测。", "",
        "本表由逐电池、逐种子误差指标汇总。域等权和电池等权改变来源权重，方向差异需要保留，不据此改动主指标或强五baseline选择规则。", ""])
    disagreements = [row for row in comparison if not row["MAPE_direction_agrees"]]
    if disagreements:
        lines.extend(["## 方向不同的比较", ""])
        for row in disagreements:
            lines.extend([f"- {row['model']}的{row['window']}窗口，SR-111收益从域等权{row['SR111_gain_domain_equal_MAPE']:+.6f}百分点变为电池等权{row['SR111_gain_battery_equal_MAPE']:+.6f}百分点。支持为{row['domains']}域、{row['cells']}块电池。", ""])
    (root / "AGGREGATION_SENSITIVITY_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-cell-seed-metrics", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.private_cell_seed_metrics, args.public_root)
    print(f"GLOBAL_BATTERY_EQUAL_COMPLETE source_rows={result['source_rows']} aggregate_rows={len(result['rows'])} target_arrays_read=0")


if __name__ == "__main__":
    main()
