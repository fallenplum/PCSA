"""Compare fixed historical/native and repaired/source budgets from CSVs only.

This preserves both results, checks identical aggregate support, and computes
new minus old. It never opens prediction arrays or selects the better budget.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

from scoring import DOMAIN_COUNTS, DOMAINS, SEEDS, WINDOWS, file_sha, require, write_csv, write_json


ARMS = ("CPMLP-VIQ", "S-Mamba-VIQ", "PatchTST-VIQ", "TimeMixerPP-VIQ")
METRICS = ("MAPE", "MAE", "RMSE")
FILES = dict(domain_seed="DOMAIN_SEED_WINDOW_METRICS.csv", domain="DOMAIN_WINDOW_METRICS.csv",
             domain_equal="ALL_VALID_OVERALL_WINDOW_METRICS.csv", battery_equal="GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv")
TOLERANCE = 1e-10


def load_table(path, kind):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    rows = []
    for row in source:
        if row.get("model") not in ARMS or row.get("window") not in WINDOWS:
            continue
        result = dict(model=row["model"], window=row["window"], cells=int(row["cells"]))
        if kind in ("domain", "domain_seed"):
            require(row.get("domain") in DOMAINS, "BUDGET_COMPARE_UNKNOWN_DOMAIN")
            result["domain"] = row["domain"]
        if kind == "domain_seed":
            result["seed"] = int(row["seed"])
            require(result["seed"] in SEEDS, "BUDGET_COMPARE_UNKNOWN_SEED")
        for field in ("points", "domains"):
            if field in row:
                result[field] = int(row[field])
        if kind == "battery_equal":
            require(int(row["seeds_per_cell"]) == len(SEEDS)
                    and row["aggregation"] == "mean_three_seed_risks_per_cell_then_equal_weight_supported_cells",
                    "BUDGET_COMPARE_BATTERY_WEIGHTING_CHANGED")
        for metric in METRICS:
            field = "mean_cell_RMSE" if kind == "battery_equal" and metric == "RMSE" else metric
            result[metric] = float(row[field])
            require(math.isfinite(result[metric]) and result[metric] >= 0, "BUDGET_COMPARE_NONFINITE_OR_NEGATIVE_RISK")
        require(result["cells"] > 0, "BUDGET_COMPARE_EMPTY_PUBLISHED_GROUP")
        rows.append(result)
    return rows


def key(row, kind):
    fields = ("model", "domain", "seed", "window") if kind == "domain_seed" else (
        ("model", "domain", "window") if kind == "domain" else ("model", "window"))
    return tuple(row[field] for field in fields)


def index_rows(rows, kind):
    result = {}
    for row in rows:
        identity = key(row, kind)
        require(identity not in result, "BUDGET_COMPARE_DUPLICATE_GROUP")
        result[identity] = row
    return result


def support(row):
    return {field: row[field] for field in ("cells", "points", "domains") if field in row}


def metric_match(actual, expected, message):
    require(all(abs(actual[metric]-expected[metric]) <= TOLERANCE for metric in METRICS), message)


def seed_totals(domain_seed_rows):
    grouped = defaultdict(list)
    for row in domain_seed_rows:
        grouped[(row["model"], row["seed"], row["window"])].append(row)
    result = []
    for (model, seed, window), rows in sorted(grouped.items()):
        for aggregation in ("domain_equal", "battery_equal"):
            weights = np.asarray([1. if aggregation == "domain_equal" else row["cells"] for row in rows])
            result.append(dict(model=model, seed=seed, window=window, aggregation=aggregation,
                domains=len(rows), cells=sum(row["cells"] for row in rows), points=sum(row["points"] for row in rows),
                **{metric: float(np.average([row[metric] for row in rows], weights=weights)) for metric in METRICS}))
    return result


def validate_tables(tables):
    indexed = {kind: index_rows(rows, kind) for kind, rows in tables.items()}
    full = {key(row, "domain_seed") for row in tables["domain_seed"] if row["window"] == "full"}
    require(full == {(model, domain, seed, "full") for model in ARMS for domain in DOMAINS for seed in SEEDS},
            "BUDGET_COMPARE_ALL4_MODELS_10FOLDS_3SEEDS_REQUIRED")
    require(all(row["cells"] == DOMAIN_COUNTS[row["domain"]] for row in tables["domain_seed"] if row["window"] == "full"),
            "BUDGET_COMPARE_FULL576_COHORT_COUNTS_CHANGED")
    require(all((model, window) in indexed[kind] for model in ARMS for window in WINDOWS
                for kind in ("domain_equal", "battery_equal")), "BUDGET_COMPARE_ALL6_WINDOWS_REQUIRED")
    grouped = defaultdict(list)
    for row in tables["domain_seed"]:
        grouped[(row["model"], row["domain"], row["window"])].append(row)
    require(set(grouped) == set(indexed["domain"]), "BUDGET_COMPARE_DOMAIN_SEED_KEYS_CHANGED")
    for identity, rows in grouped.items():
        require(len(rows) == 3 and {row["seed"] for row in rows} == set(SEEDS), "BUDGET_COMPARE_THREE_PAIRED_SEEDS_REQUIRED")
        expected = indexed["domain"][identity]
        require(all(support(row) == support(expected) for row in rows), "BUDGET_COMPARE_SEED_SUPPORT_CHANGED")
        metric_match({metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}, expected,
                     "BUDGET_COMPARE_DOMAIN_SEED_RECONSTRUCTION_FAILED")
    totals = seed_totals(tables["domain_seed"])
    for aggregation in ("domain_equal", "battery_equal"):
        for model in ARMS:
            for window in WINDOWS:
                rows = [row for row in totals if row["aggregation"] == aggregation and row["model"] == model and row["window"] == window]
                require(len(rows) == 3, "BUDGET_COMPARE_SEED_AGGREGATION_SUPPORT_CHANGED")
                expected = indexed[aggregation][(model, window)]
                require(all(row["cells"] == expected["cells"] and row["domains"] == expected["domains"] for row in rows),
                        "BUDGET_COMPARE_AGGREGATE_SUPPORT_CHANGED")
                if "points" in expected:
                    require(all(row["points"] == expected["points"] for row in rows), "BUDGET_COMPARE_AGGREGATE_POINTS_CHANGED")
                metric_match({metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}, expected,
                             "BUDGET_COMPARE_OVERALL_RECONSTRUCTION_FAILED")
                # The historical domain-equal CSV has no points column. Derive
                # it from its independently checked domain/seed partitions.
                expected["points"] = rows[0]["points"]
    return indexed, totals


def changes(old, new, dimensions):
    require(support(old) == support(new), "BUDGET_COMPARE_OLD_NEW_SUPPORT_CHANGED")
    output = {field: old[field] for field in dimensions}
    output.update(support(old))
    for metric in METRICS:
        delta = new[metric]-old[metric]
        direction = "improved" if delta < 0 else "worsened" if delta > 0 else "unchanged"
        output.update({"old_"+metric: old[metric], "new_"+metric: new[metric],
                       "new_minus_old_"+metric: delta, "direction_"+metric: direction})
    return output


def compare(old_root, new_root):
    old_tables = {kind: load_table(Path(old_root)/filename, kind) for kind, filename in FILES.items()}
    new_tables = {kind: load_table(Path(new_root)/filename, kind) for kind, filename in FILES.items()}
    old_index, old_seeds = validate_tables(old_tables)
    new_index, new_seeds = validate_tables(new_tables)
    outputs = {}
    dimensions = dict(domain_seed=("model", "domain", "seed", "window"), domain=("model", "domain", "window"),
                      domain_equal=("model", "window"), battery_equal=("model", "window"))
    for kind in FILES:
        require(set(old_index[kind]) == set(new_index[kind]), "BUDGET_COMPARE_OLD_NEW_GROUP_SUPPORT_CHANGED")
        outputs[kind] = [dict(changes(old_index[kind][identity], new_index[kind][identity], dimensions[kind]),
                              aggregation=kind) for identity in sorted(old_index[kind])]
    seed_key = lambda row: tuple(row[field] for field in ("model", "seed", "window", "aggregation"))
    old_seed_index = {seed_key(row): row for row in old_seeds}
    new_seed_index = {seed_key(row): row for row in new_seeds}
    require(set(old_seed_index) == set(new_seed_index), "BUDGET_COMPARE_OLD_NEW_SEED_SUPPORT_CHANGED")
    outputs["seed_overall"] = [changes(old_seed_index[identity], new_seed_index[identity],
        ("model", "seed", "window", "aggregation")) for identity in sorted(old_seed_index)]
    return outputs


def run(old_root, new_root, output_root):
    inputs = {role: {filename: file_sha(Path(path)/filename) for filename in FILES.values()}
              for role, path in (("old", old_root), ("new", new_root))}
    output = compare(old_root, new_root)
    root = Path(output_root)
    filenames = dict(domain_seed="OLD_NEW_DOMAIN_SEED_WINDOW.csv", domain="OLD_NEW_DOMAIN_WINDOW.csv",
                     seed_overall="OLD_NEW_SEED_OVERALL_WINDOW.csv", domain_equal="OLD_NEW_DOMAIN_EQUAL_WINDOW.csv",
                     battery_equal="OLD_NEW_BATTERY_EQUAL_WINDOW.csv")
    for kind, rows in output.items():
        write_csv(root/filenames[kind], rows)
    self_comparison = Path(old_root).resolve() == Path(new_root).resolve()
    protocol = dict(status="PASS_SELF_COMPARISON_NO_NEW_RESULTS" if self_comparison else "PASS_MATCHED_AGGREGATE_BUDGET_COMPARISON",
        implementation_sha256=file_sha(Path(__file__)),
        self_comparison=self_comparison, input_files_identical=inputs["old"] == inputs["new"],
        arms=list(ARMS), seeds=list(SEEDS), windows=list(WINDOWS),
        definition="new fixed source-adaptation risk minus historical native-budget risk; negative means improvement",
        RMSE_definition="mean_cell_RMSE risk, with the specified domain/battery aggregation; seed-mean predictions are never used",
        units=dict(MAPE="percent", MAE="native SOH", RMSE="native SOH", new_minus_old_MAPE="percentage points"),
        support_checks="identical published group keys, paired seed support, cells, domains and points; reconstruction across aggregation levels",
        support_boundary="aggregate counts; cell/label/mask/scaler identity is certified separately by the final replay pipeline",
        no_better_of_old_new_selection=True, old_results_preserved=True, input_csv_sha256=inputs,
        comparison_rows={kind: len(rows) for kind, rows in output.items()},
        target_arrays_read=0, optimizer_updates=0, metric_reconstruction_tolerance=TOLERANCE,
        interpretation="joint fixed optimization revision; TimeV2 also changes training batchwise period routing; no isolated budget/lr/operator causal attribution")
    for role, path in (("old", old_root), ("new", new_root)):
        require(inputs[role] == {filename: file_sha(Path(path)/filename) for filename in FILES.values()}, "BUDGET_COMPARE_INPUT_CSV_MUTATED")
    write_json(root/"BUDGET_COMPARISON_PROTOCOL.json", protocol)
    lines = ["# 原生预算与source修订的匹配对照", "",
        "当前输出为旧聚合自比验收，未使用新实验结果。" if self_comparison else "四臂按固定新协议整体替换旧训练结果。",
        "下表保留两套聚合风险，差值为new−old，负值表示改善。", "",
        "| 模型 | 聚合 | 旧MAPE | 新MAPE | 差值 | 旧MAE | 新MAE | 旧RMSE | 新RMSE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind in ("domain_equal", "battery_equal"):
        for row in output[kind]:
            if row["window"] == "full":
                lines.append(f"| {row['model']} | {kind} | {row['old_MAPE']:.6f} | {row['new_MAPE']:.6f} | {row['new_minus_old_MAPE']:+.6f} | {row['old_MAE']:.6f} | {row['new_MAE']:.6f} | {row['old_RMSE']:.6f} | {row['new_RMSE']:.6f} |")
    lines.extend(["", "逐域、逐种子、六窗口及域/电池等权全部保留在CSV。RMSE沿用mean-cell风险定义。各级聚合支持数严格相同，并复算跨层一致性；逐电池身份与label/mask/scaler一致性由最终数组复算链另行认证。", "",
        "修订共同改变若干优化设置，TimeV2另含训练micro8周期选择变化。差值反映整套登记协议的变化，单独训练预算、学习率或周期算子的效应尚未分离。原生旧结果保留，没有在old/new中选更好者。", ""])
    (root/"SOURCE_ADAPTATION_BUDGET_COMPARISON_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.old_root, args.new_root, args.output_root)
    print(result["status"], result["comparison_rows"], "target_arrays_read=0")
