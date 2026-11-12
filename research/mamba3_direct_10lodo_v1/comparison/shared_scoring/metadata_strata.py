"""Descriptive metadata strata from previously computed private risk rows.

Strata use existing exact values only. This module fits nothing, creates no
threshold, reads no prediction arrays, and publishes no cell-level output.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from scoring import DOMAIN_COUNTS, DOMAINS, SEEDS, WINDOWS, average_seeds, file_sha, read_json, require, write_csv, write_json


FIELDS = ("temperature_setpoint_C", "chemistry", "nominal_capacity_Ah")
FIELD_LABELS = dict(temperature_setpoint_C="老化温度设定", chemistry="材料体系", nominal_capacity_Ah="额定容量")
PUBLIC_MINIMUM_CELLS = 2
STRATA_PROTOCOL = dict(
    fields=list(FIELDS), windows=list(WINDOWS), value_rule="exact previously recorded discrete value; no fitted bins",
    seed_aggregation="mean of three fitted seed risks for the same battery before any subgroup aggregation",
    group_aggregation="equal supported batteries", paired_gain="baseline risk minus SR111 risk on the same cells",
    improvement_rule="strictly positive paired risk reduction, zero is a tie",
    minimum_public_cells=PUBLIC_MINIMUM_CELLS, unknown_conflict_and_code_provenance="retained explicitly",
    global_scope="descriptive only; severely confounded by source, chemistry, operating protocol and nominal capacity",
    no_p_values=True, no_routing_fit=True, no_new_target_arrays_read=True, no_training=True,
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def field_identity(item):
    status = str(item.get("status", "missing"))
    value = item.get("value")
    if value is None:
        label = "UNKNOWN"
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        label = format(Decimal(str(value)).normalize(), "f")
    else:
        label = str(value) if isinstance(value, str) else compact(value)
    if "conflict" in status.lower():
        label = "CONFLICT:" + label
    origin = str(item.get("origin", ""))
    if status in ("missing", "unknown") or value is None:
        provenance = "unknown"
    elif "conflict" in status.lower():
        provenance = "conflict"
    elif "local preprocessing static assignment" in origin.lower():
        provenance = "code_derived"
    elif "preprocessing" in origin.lower():
        provenance = "mixed_documented_and_code"
    else:
        provenance = "documented_source"
    return dict(value=label, status=status, origin=origin, provenance=provenance,
                source_ids=item.get("source_ids", []), confidence=item.get("confidence", "unknown"))


def load_risks(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [{key: value if key in ("model", "domain", "id", "window")
                 else int(value) if key in ("seed", "points") else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]


def selected_models(summary):
    chosen = [row["model"] for row in sorted(summary["ranking"], key=lambda row: row["rank"])
              if row.get("selected_for_figures") is True]
    models = ["SR-111"] + chosen
    require(len(chosen) == 5 and len(set(models)) == 6 and summary["figure_models"] == models,
            "METADATA_STRATA_REQUIRES_PREDEFINED_TOP5_SELECTION")
    return models


def metadata_index(document):
    cells = document["cells"]
    require(isinstance(cells, list) and len(cells) == len({row["cell_file"] for row in cells}), "METADATA_DUPLICATE_CELL")
    result = {}
    for cell in cells:
        require(all(field in cell["metadata"] for field in FIELDS), "METADATA_REQUIRED_FIELDS_MISSING")
        result[cell["cell_file"]] = dict(domain=cell["domain"],
            fields={field: field_identity(cell["metadata"][field]) for field in FIELDS},
            raw_fields={field: cell["metadata"][field] for field in FIELDS})
    return result


def group_metadata(names, metadata, field):
    values = [metadata[name]["fields"][field] for name in names]
    return dict(metadata_status_counts=compact(dict(Counter(item["status"] for item in values))),
                provenance_counts=compact(dict(Counter(item["provenance"] for item in values))),
                origin_counts=compact(dict(Counter(item["origin"] or "missing" for item in values))),
                source_ids=compact(sorted({source for item in values for source in item["source_ids"]})))


def metadata_covariation(metadata):
    groups = defaultdict(int)
    one_to_one = []
    for cell in metadata.values():
        key = (cell["domain"],) + tuple(cell["fields"][field]["value"] for field in FIELDS)
        groups[key] += 1
    rows = [dict(domain=key[0], **dict(zip(FIELDS, key[1:])), cells=count)
            for key, count in sorted(groups.items())]
    for domain in DOMAINS:
        cells = [cell for cell in metadata.values() if cell["domain"] == domain]
        for first, second in ((FIELDS[0], FIELDS[1]), (FIELDS[0], FIELDS[2]), (FIELDS[1], FIELDS[2])):
            pairs = {(cell["fields"][first]["value"], cell["fields"][second]["value"]) for cell in cells
                     if cell["fields"][first]["status"] == cell["fields"][second]["status"] == "known"}
            if len(pairs) > 1 and len({pair[0] for pair in pairs}) == len({pair[1] for pair in pairs}) == len(pairs):
                one_to_one.append(dict(domain=domain, first_field=first, second_field=second,
                    distinct_pairs=len(pairs), interpretation="observed_levels_are_one_to_one; their separate effects cannot be identified"))
    return rows, one_to_one


def analyse(averaged, metadata, models):
    rows = [row for row in averaged if row["model"] in models and row["window"] in WINDOWS]
    indexed = {}
    for row in rows:
        require(row["id"] in metadata and metadata[row["id"]]["domain"] == row["domain"], "METADATA_RISK_EXACT_JOIN_FAILED")
        key = (row["model"], row["id"], row["window"])
        require(key not in indexed, "METADATA_RISK_DUPLICATE_CELL_WINDOW")
        indexed[key] = row
    reference = {(row["id"], row["window"]): row for row in rows if row["model"] == "SR-111"}
    require({name for name, window in reference if window == "full"} == set(metadata), "METADATA_FULL_FROZEN_COHORT_MISMATCH")
    for model in models:
        require({(row["id"], row["window"]) for row in rows if row["model"] == model} == set(reference), "METADATA_MODEL_SUPPORT_MISMATCH")
        require(all(indexed[(model, name, window)]["points"] == value["points"] for (name, window), value in reference.items()), "METADATA_PAIRED_POINT_SUPPORT_MISMATCH")
    groups = defaultdict(list)
    variation = []
    for name, cell in metadata.items():
        for field in FIELDS:
            value = cell["fields"][field]["value"]
            groups[("within_domain", cell["domain"], field, value)].append(name)
            groups[("cross_domain_confounded", "ALL", field, value)].append(name)
    for domain in DOMAINS:
        names = [name for name, cell in metadata.items() if cell["domain"] == domain]
        if not names:
            continue
        for field in FIELDS:
            known = [metadata[name]["fields"][field] for name in names
                     if metadata[name]["fields"][field]["status"] == "known"]
            levels = sorted({item["value"] for item in known})
            interpretation = "DESCRIPTIVE_WITHIN_DOMAIN_VARIATION" if len(levels) > 1 else "CANNOT_DISTINGUISH_THIS_FACTOR_WITHIN_DOMAIN"
            variation.append(dict(domain=domain, field=field, cells=len(names), known_cells=len(known),
                unknown_or_other_status_cells=len(names)-len(known), distinct_known_values=len(levels), values=compact(levels),
                interpretation=interpretation, **group_metadata(names, metadata, field)))
    risks, pairs, private_join, private_pairs = [], [], [], []
    for (scope, domain, field, value), cohort_names in sorted(groups.items()):
        for window in WINDOWS:
            names = [name for name in cohort_names if (name, window) in reference]
            common = dict(scope=scope, domain=domain, field=field, value=value, window=window,
                cohort_metadata_cells=len(cohort_names), cells=len(names),
                domains=len({metadata[name]["domain"] for name in names}),
                points=sum(reference[(name, window)]["points"] for name in names),
                seeds_per_cell=len(SEEDS), outcome_values_published=len(names) >= PUBLIC_MINIMUM_CELLS,
                **group_metadata(names, metadata, field))
            for model in models:
                matched = [indexed[(model, name, window)] for name in names]
                values = dict(MAPE=None, MAE=None, mean_cell_RMSE=None)
                if len(names) >= PUBLIC_MINIMUM_CELLS:
                    values = dict(MAPE=float(np.mean([row["MAPE"] for row in matched])),
                        MAE=float(np.mean([row["MAE"] for row in matched])),
                        mean_cell_RMSE=float(np.mean([row["RMSE"] for row in matched])))
                risks.append(dict(common, model=model, **values))
            for model in models[1:]:
                gain_rows = [{metric: indexed[(model, name, window)][metric] - reference[(name, window)][metric]
                              for metric in ("MAPE", "MAE", "RMSE")} for name in names]
                outcomes = {}
                for metric in ("MAPE", "MAE", "RMSE"):
                    gains = [row[metric] for row in gain_rows]
                    eligible = len(names) >= PUBLIC_MINIMUM_CELLS
                    outcomes.update({"mean_gain_" + metric: float(np.mean(gains)) if eligible else None,
                                     "improved_cells_" + metric: sum(gain > 0 for gain in gains) if eligible else None,
                                     "worsened_cells_" + metric: sum(gain < 0 for gain in gains) if eligible else None,
                                     "tied_cells_" + metric: sum(gain == 0 for gain in gains) if eligible else None,
                                     "improvement_fraction_" + metric: float(np.mean(np.asarray(gains) > 0)) if eligible else None})
                pairs.append(dict(common, baseline=model, candidate="SR-111", **outcomes))
    for row in rows:
        private_join.append(dict(row, **{field + "_metadata": compact(metadata[row["id"]]["raw_fields"][field]) for field in FIELDS}))
    for (name, window), anchor in reference.items():
        for model in models[1:]:
            private_pairs.append(dict(id=name, domain=metadata[name]["domain"], window=window, baseline=model,
                points=anchor["points"], **{"gain_" + metric: indexed[(model, name, window)][metric] - anchor[metric]
                                           for metric in ("MAPE", "MAE", "RMSE")}))
    return risks, pairs, variation, private_join, private_pairs


def report_text(risks, pairs, variation, models, one_to_one):
    lines = ["# 元数据与逐电池预测风险的描述分层", "",
        "使用既有温度设定、材料体系与额定容量的精确离散取值，先平均同电池三个种子风险，再在相同合法支持上分组。比较对象为SR-111与当前按十域等权MAPE选出的强五baseline。没有按误差寻找阈值或拟合路由。", "",
        "## 可区分的域内变化", ""]
    for field in FIELDS:
        variable = [row["domain"] for row in variation if row["field"] == field and row["distinct_known_values"] > 1]
        constant = [row["domain"] for row in variation if row["field"] == field and row["distinct_known_values"] <= 1]
        lines.extend([f"- {FIELD_LABELS[field]}有已知域内变异的来源为{'、'.join(variable) or '无'}。{'、'.join(constant)}在本队列中无法区分该因素。", ""])
    lines.extend(["## 固定域内分组结果", "",
        "下表只列存在已知域内变异的域与字段，窗口固定为全轨迹。收益为对照减SR-111，MAPE单位为百分点。改善比例按电池计算。完整强五与六窗口结果保存在CSV。", "",
        "| 域 | 字段 | 取值 | 电池数 | SR MAPE | SR MAE | 相对第一强基线收益 | 改善比例 |", "|---|---|---|---:|---:|---:|---:|---:|"])
    variable_keys = {(row["domain"], row["field"]) for row in variation if row["distinct_known_values"] > 1}
    pair_index = {(row["domain"], row["field"], row["value"], row["window"], row["baseline"]): row
                  for row in pairs if row["scope"] == "within_domain"}
    for row in risks:
        if row["scope"] != "within_domain" or row["model"] != "SR-111" or row["window"] != "full" or (row["domain"], row["field"]) not in variable_keys:
            continue
        pair = pair_index[(row["domain"], row["field"], row["value"], "full", models[1])]
        values = (f"{row['MAPE']:.6f}", f"{row['MAE']:.6f}", f"{pair['mean_gain_MAPE']:+.6f}", f"{pair['improvement_fraction_MAPE']:.1%}") if row["outcome_values_published"] else ("抑制",)*4
        lines.append(f"| {row['domain']} | {FIELD_LABELS[row['field']]} | {row['value']} | {row['cells']} | {' | '.join(values)} |")
    lines.extend(["", f"本次第一强基线为{models[1]}，由预定全域主指标排序确定。支持少于两块电池的组只发布元信息与支持数。", "",
        "同一元信息组相对不同baseline可能方向不同。上表以第一强基线展示，完整五项对照均保留在配对表；任何适用范围描述都应同时注明对照模型、域与支持数。", "",
        "## 元信息共变", ""])
    for item in one_to_one:
        lines.extend([f"- {item['domain']}的{FIELD_LABELS[item['first_field']]}与{FIELD_LABELS[item['second_field']]}在已观察取值上一一对应，无法单独归因。", ""])
    lines.extend(["逐域温度、材料与容量联合支持数保存在DOMAIN_METADATA_COVARIATION.csv，仅含元信息与计数。", "",
        "## 证据边界与风险", "",
        "- 材料、额定容量、温度、制造商和充放电工况在多个来源内共变。域内分组仍存在工况与个体差异混杂，分组差异不能识别温度或材料的因果作用。", "",
        "- 跨域混合表受来源组成、材料和工况严重混杂，采用电池等权，不能解释为控制其他条件后的效应。", "",
        "- unknown、conflict与code-derived来源保留在状态和来源计数中。额定容量采用先前核验的标称值，RWTH标称2.05Ah与加工用约1.85Ah的差异仍由原元数据来源说明。", "",
        "- 这是已有曝光数据的描述证据。三个既定种子、六个重叠窗口及小样本组没有提供独立来源确认，不计算显著性或据此训练路由。", "",
        "## 优势", "",
        "- 精确连接全部576电池，统一配对种子、模型和合法窗口支持，保留改善比例与反例。", "",
        "- 逐电池结果留私有归档，公开小样本组仅含支持与元信息。", "",
        "结论置信度对已保存指标的描述分层为高，对温度、材料或容量的独立解释力为低。", ""])
    return "\n".join(lines)


def run(private_metrics, private_metadata, summary_path, public_root, private_root):
    summary = read_json(summary_path)
    models = selected_models(summary)
    metadata = metadata_index(read_json(private_metadata))
    require(Counter(row["domain"] for row in metadata.values()) == DOMAIN_COUNTS, "METADATA_FROZEN576_COUNTS_CHANGED")
    averaged = average_seeds(load_risks(private_metrics))
    risks, pairs, variation, joined, private_pairs = analyse(averaged, metadata, models)
    covariation, one_to_one = metadata_covariation(metadata)
    public_root, private_root = Path(public_root), Path(private_root)
    write_csv(private_root / "CELL_METADATA_RISK_JOIN_PRIVATE.csv", joined)
    write_csv(private_root / "CELL_PAIRED_METADATA_GAINS_PRIVATE.csv", private_pairs)
    write_csv(public_root / "DOMAIN_METADATA_STRATA_RISKS.csv", [row for row in risks if row["scope"] == "within_domain"])
    write_csv(public_root / "DOMAIN_METADATA_STRATA_PAIRED_GAINS.csv", [row for row in pairs if row["scope"] == "within_domain"])
    write_csv(public_root / "GLOBAL_METADATA_STRATA_RISKS.csv", [row for row in risks if row["scope"] == "cross_domain_confounded"])
    write_csv(public_root / "GLOBAL_METADATA_STRATA_PAIRED_GAINS.csv", [row for row in pairs if row["scope"] == "cross_domain_confounded"])
    write_csv(public_root / "DOMAIN_FIELD_IDENTIFIABILITY.csv", variation)
    write_csv(public_root / "DOMAIN_METADATA_COVARIATION.csv", covariation)
    protocol = dict(STRATA_PROTOCOL, selected_models=models,
        implementation_sha256=file_sha(Path(__file__)),
        input_sha256=dict(private_metrics=file_sha(private_metrics), private_metadata=file_sha(private_metadata), summary=file_sha(summary_path)),
        private_output_sha256=dict(cell_risk_join=file_sha(private_root / "CELL_METADATA_RISK_JOIN_PRIVATE.csv"),
                                   paired_gains=file_sha(private_root / "CELL_PAIRED_METADATA_GAINS_PRIVATE.csv")),
        cohort_cells=len(metadata), exact_join_cells=len({row["id"] for row in joined}), unmatched_cells=0,
        joined_private_rows=len(joined), paired_private_rows=len(private_pairs),
        metadata_status_counts={field: dict(Counter(cell["fields"][field]["status"] for cell in metadata.values())) for field in FIELDS},
        metadata_provenance_counts={field: dict(Counter(cell["fields"][field]["provenance"] for cell in metadata.values())) for field in FIELDS},
        new_target_arrays_read=0, optimizer_updates=0,
        risk_rows=len(risks), paired_group_rows=len(pairs),
        suppressed_risk_rows=sum(not row["outcome_values_published"] for row in risks),
        suppressed_paired_rows=sum(not row["outcome_values_published"] for row in pairs))
    write_json(public_root / "METADATA_STRATA_PROTOCOL.json", protocol)
    write_json(public_root / "METADATA_STRATA_SUMMARY.json", dict(protocol=protocol, within_domain_identifiability=variation,
        observed_one_to_one_metadata_fields=one_to_one))
    public_root.mkdir(parents=True, exist_ok=True)
    (public_root / "METADATA_STRATA_REPORT_ZH.md").write_text(report_text(risks, pairs, variation, models, one_to_one), encoding="utf-8")
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-cell-seed-metrics", type=Path, required=True)
    parser.add_argument("--private-cell-metadata", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.private_cell_seed_metrics, args.private_cell_metadata, args.summary, args.public_root, args.private_root)
    print(f"METADATA_STRATA_COMPLETE cells={result['cohort_cells']} joined={result['exact_join_cells']} risk_rows={result['risk_rows']} new_target_arrays_read=0")


if __name__ == "__main__":
    main()
