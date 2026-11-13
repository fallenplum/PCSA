"""Render bounded SRSR physics diagnostics from completed aggregate analysis.

The reporting layer never loads checkpoints, training data, or a label archive.
Missing tables remain pending. Input JSON can provide rows directly or refer to
CSV files with a ``tables`` mapping whose paths resolve relative to that JSON.
Individual trajectories are rendered only to the explicit private destination.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path


RISK_FIELDS = (
    "phase", "split", "arm", "domain", "seed", "window", "metric", "value",
    "n_cells", "n_points", "aggregation",
)
COMPARISON_FIELDS = (
    "phase", "split", "candidate", "control", "domain", "seed", "window",
    "metric", "gain", "ci_low", "ci_high", "n_pairs", "aggregation",
)
COST_FIELDS = (
    "phase", "arm", "completed_fits", "successful_updates", "sample_visits",
    "wall_hours", "gpu_hours", "peak_memory_mib", "inference_ms",
    "communication_rounds", "communication_bytes",
)
COUNT_LABELS = (
    ("planned_new_fits", "登记新增训练"),
    ("started_new_fits", "实际启动训练"),
    ("completed_new_fits", "实际完成训练"),
    ("failed_attempts", "失败尝试"),
    ("unfinished_new_fits", "未完成训练"),
    ("unstarted_new_fits", "未启动训练"),
    ("reused_models", "认证复用模型"),
    ("successful_updates", "实际成功更新"),
    ("debug_updates", "调试更新"),
    ("target_evaluation_completed_units", "已完成目标评分单元"),
)
TARGET_SPLITS = {"target", "test", "outer", "outer_test"}
PUBLIC_CURVE_AGGREGATIONS = {
    "domain_mean", "domain_seed_mean", "cohort_mean", "source_validation_mean",
}
SEED_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "*")
INTERFACE = {
    "summary": {
        "study": "study name",
        "status": "actual analysis status",
        "target_evaluation_authorized": "boolean, after all source selections seal",
        "counts": [key for key, _ in COUNT_LABELS],
        "phases": "mapping P0/P1/P2/P3 to status or {status, evidence}",
        "risks": list(RISK_FIELDS),
        "comparisons": list(COMPARISON_FIELDS),
        "cost": list(COST_FIELDS),
        "gates": "rows {phase,name,status,value,threshold,evidence}",
        "decisions": "P1_R2/P3_candidate each {status,decision,entry_conditions,positive,negative,unknown}",
        "limitations": "list of evidence-bounded statements",
        "plot_selection": "optional P1_split,primary_metric,near_window,far_window",
        "tables": "optional mapping risks/comparisons/cost/eligibility to CSV paths",
    },
    "plotdata": {
        "eligibility": "aggregate domain rows from P0_DOMAIN_ELIGIBILITY.csv",
        "operators": "rows {arm,domain,split,intervention,quantity,unit,delta|baseline+intervened,n_cells}",
        "dynamics": "curves {arm,domain,seed,split,quantity,unit,aggregation,tau:[...],values:[...]}",
        "trajectories": "private curves {arm,domain,seed,split,tau:[...],truth:[...],truth_mask:[...],prediction:[...]}",
        "tables": "optional mapping eligibility/operators to CSV paths",
    },
    "comparison_sign": "gain = control risk minus candidate risk",
    "missing_input_policy": "PENDING, without invented performance values",
    "public_curve_policy": "explicit aggregate series only",
}


def _number(value):
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _cell(value):
    if value is None or value == "":
        return "待提供"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "待提供"
        value = format(value, ".8g")
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(rows, fields, labels=None):
    if not rows:
        return "待提供对应分析表。\n"
    labels = labels or fields
    lines = ["| " + " | ".join(labels) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(_cell(row.get(key)) for key in fields) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_payload(path):
    """Load JSON plus explicitly referenced CSV tables, without recursive reads."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("REPORT_INPUT_MUST_BE_A_JSON_OBJECT")
    for name, reference in payload.get("tables", {}).items():
        if name in payload:
            raise ValueError(f"AMBIGUOUS_INLINE_AND_CSV_TABLE_{name}")
        source = Path(reference)
        if not source.is_absolute():
            source = path.parent / source
        with source.open(encoding="utf-8-sig", newline="") as stream:
            payload[name] = list(csv.DictReader(stream))
    return payload


def _allowed_rows(rows, target_authorized):
    return [row for row in rows if target_authorized or str(row.get("split", "")).lower() not in TARGET_SPLITS]


def _numeric_rows(rows, fields, numeric_fields):
    output = []
    for row in rows:
        cleaned = {key: row.get(key) for key in fields}
        for key in numeric_fields:
            cleaned[key] = _number(row.get(key))
        output.append(cleaned)
    return output


def _selection(summary, rows, windows=("full",)):
    selection = summary.get("plot_selection", {})
    split = selection.get("P1_split", "inner")
    metric = selection.get("primary_metric")
    selected = [row for row in rows if row.get("phase") == "P1" and row.get("split") == split
                and row.get("window", "full") in windows]
    if metric is None:
        metrics = sorted({str(row.get("metric", "")) for row in selected})
        mape = [name for name in metrics if "mape" in name.lower()]
        metric = next(iter(mape or metrics), None)
    return [row for row in selected if row.get("metric") == metric], metric


def _plotting():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 160,
    })
    return plt


def _save_figure(plt, fig, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def _plot_eligibility(plt, rows, directory):
    if not rows:
        return []
    import numpy as np
    domains = [str(row["domain"]) for row in rows]
    groups = (
        ("Q_observation_B_cells", "Q observation B"),
        ("curve_geometry_B_cells", "Curve geometry B"),
        ("processed_time_B_cells", "Processed time B"),
        ("temperature_present_probed_cells", "Temperature observed sample"),
        ("temperature_absent_probed_cells", "Temperature absent sample"),
        ("temperature_unprobed_unknown_cells", "Temperature unprobed"),
    )
    matrix = []
    for field, _ in groups:
        values = []
        for row in rows:
            denominator, numerator = _number(row.get("cohort_cells")), _number(row.get(field))
            values.append(numerator / denominator if denominator and numerator is not None else np.nan)
        matrix.append(values)
    fig, ax = plt.subplots(figsize=(max(9, len(domains) * .8), 4.8))
    display = np.ma.masked_invalid(np.asarray(matrix))
    image = ax.imshow(display, cmap="Blues", vmin=0., vmax=1., aspect="auto")
    ax.set_xticks(range(len(domains)), domains, rotation=35, ha="right")
    ax.set_yticks(range(len(groups)), [label for _, label in groups])
    for i, line in enumerate(matrix):
        for j, value in enumerate(line):
            if math.isfinite(value):
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > .6 else "black")
    ax.set_title("P0 evidence coverage within each fixed domain")
    fig.colorbar(image, ax=ax, label="Fraction of fixed cohort")
    return [_save_figure(plt, fig, directory / "P0_eligibility.png")]


def _point_panel(ax, rows, value_key, labels, *, zero=False):
    """Plot every supplied domain/seed row, without performance-based filtering."""
    from matplotlib import colormaps
    domains = sorted({str(row.get("domain", "all")) for row in rows})
    seeds = sorted({str(row.get("seed", "pooled")) for row in rows})
    color_map = colormaps["tab10"]
    seen = set()
    for row in rows:
        value = _number(row.get(value_key))
        if value is None:
            continue
        label = labels(row)
        domain, seed = str(row.get("domain", "all")), str(row.get("seed", "pooled"))
        domain_index, seed_index = domains.index(domain), seeds.index(seed)
        spread = (domain_index - (len(domains) - 1) / 2.) * .035
        spread += (seed_index - (len(seeds) - 1) / 2.) * .012
        first = domain not in seen
        ax.scatter(label + spread, value, s=35, alpha=.85, color=color_map(domain_index % 10),
                   marker=SEED_MARKERS[seed_index % len(SEED_MARKERS)], label=domain if first else None)
        seen.add(domain)
        low, high = _number(row.get("ci_low")), _number(row.get("ci_high"))
        if low is not None and high is not None:
            ax.plot([label + spread, label + spread], [low, high], color=color_map(domain_index % 10), alpha=.6)
    if zero:
        ax.axhline(0., color=".4", linewidth=.9)
    ax.grid(axis="y", alpha=.2)
    return seeds


def _plot_p1_risks(plt, summary, rows, directory):
    rows, metric = _selection(summary, rows)
    rows = [row for row in rows if _number(row.get("value")) is not None]
    if not rows:
        return []
    arms = sorted({str(row["arm"]) for row in rows})
    fig, ax = plt.subplots(figsize=(max(8, len(arms) * .8), 5.6))
    seeds = _point_panel(ax, rows, "value", lambda row: arms.index(str(row["arm"])))
    ax.set_xticks(range(len(arms)), arms, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title("P1 development risks by domain and fitted seed")
    ax.legend(title="Domain", bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=8)
    marker_labels = [f"{SEED_MARKERS[index % len(SEED_MARKERS)]}={seed}" for index, seed in enumerate(seeds)]
    ax.text(0., -.28, "Seed markers: " + ", ".join(marker_labels), transform=ax.transAxes, fontsize=8)
    return [_save_figure(plt, fig, directory / "P1_development_domain_seed.png")]


def _plot_p1_comparisons(plt, summary, rows, directory):
    rows, metric = _selection(summary, rows)
    rows = [row for row in rows if _number(row.get("gain")) is not None]
    if not rows:
        return []
    names = sorted({f"{row['candidate']} vs {row['control']}" for row in rows})
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.1), 5.6))
    _point_panel(ax, rows, "gain", lambda row: names.index(f"{row['candidate']} vs {row['control']}"), zero=True)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_ylabel(f"Control minus candidate ({metric})")
    ax.set_title("P1 prespecified paired-cohort comparisons")
    ax.legend(title="Domain", bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=8)
    return [_save_figure(plt, fig, directory / "P1_paired_comparisons.png")]


def _plot_near_far(plt, summary, rows, directory):
    selection = summary.get("plot_selection", {})
    windows = (selection.get("near_window", "near"), selection.get("far_window", "tail"))
    rows, metric = _selection(summary, rows, windows)
    rows = [row for row in rows if _number(row.get("value")) is not None]
    if not rows:
        return []
    arms = sorted({str(row["arm"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(max(12, len(arms) * 1.5), 5.), squeeze=False)
    for ax, window in zip(axes[0], windows):
        selected = [row for row in rows if row.get("window") == window]
        _point_panel(ax, selected, "value", lambda row: arms.index(str(row["arm"])))
        ax.set_xticks(range(len(arms)), arms, rotation=35, ha="right")
        ax.set_title(f"Window {window}")
        ax.set_ylabel(metric)
        if not selected:
            ax.text(.5, .5, "PENDING INPUT", ha="center", transform=ax.transAxes)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Domain", bbox_to_anchor=(1.01, 1.), loc="upper left", fontsize=8)
    fig.suptitle("P1 near/far risks on each supplied scoring support")
    return [_save_figure(plt, fig, directory / "P1_near_far.png")]


def _slug(value):
    result = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return result[:80] or "quantity"


def _operator_effect(row):
    value = _number(row.get("delta"))
    if value is not None:
        return value
    baseline, intervened = _number(row.get("baseline")), _number(row.get("intervened"))
    return intervened - baseline if baseline is not None and intervened is not None else None


def _plot_operators(plt, rows, directory):
    prepared = []
    for row in rows:
        value = _operator_effect(row)
        if value is not None:
            prepared.append(dict(row, effect=value))
    quantities = sorted({(str(row.get("quantity", "operator")), str(row.get("unit", ""))) for row in prepared})
    outputs = []
    for index, (quantity, unit) in enumerate(quantities):
        selected = [row for row in prepared if str(row.get("quantity", "operator")) == quantity and str(row.get("unit", "")) == unit]
        names = sorted({f"{row.get('arm', '')} / {row.get('intervention', '')}" for row in selected})
        fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.1), 5.2))
        _point_panel(ax, selected, "effect", lambda row: names.index(f"{row.get('arm', '')} / {row.get('intervention', '')}"), zero=True)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_ylabel(f"Intervened minus original {quantity} ({unit})")
        ax.set_title("P2 frozen-weight source operator intervention")
        ax.legend(title="Domain", bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=8)
        outputs.append(_save_figure(plt, fig, directory / f"P2_operator_{index + 1:02d}_{_slug(quantity)}.png"))
    return outputs


def _curve_arrays(row, value_key="values"):
    tau, values = row.get("tau"), row.get(value_key)
    if not isinstance(tau, list) or not isinstance(values, list) or len(tau) != len(values) or not tau:
        raise ValueError("CURVE_REQUIRES_EQUAL_NONEMPTY_TAU_AND_VALUE_LISTS")
    mask = row.get(value_key + "_mask", row.get("mask", [True] * len(tau)))
    if not isinstance(mask, list) or len(mask) != len(tau) or any(x not in (True, False, 0, 1) for x in mask):
        raise ValueError("CURVE_SUPPORT_MASK_MUST_MATCH_COORDINATE")
    pairs = [(_number(x), _number(y) if valid else math.nan) for x, y, valid in zip(tau, values, mask)]
    if any(x is None or y is None for x, y in pairs):
        raise ValueError("CURVE_COORDINATE_AND_SUPPORTED_VALUES_MUST_BE_FINITE")
    if any(b[0] < a[0] for a, b in zip(pairs, pairs[1:])):
        raise ValueError("CURVE_COORDINATE_MUST_BE_SORTED")
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _plot_dynamics(plt, rows, directory):
    selected = [row for row in rows if row.get("aggregation") in PUBLIC_CURVE_AGGREGATIONS]
    quantities = sorted({(str(row.get("quantity", "state")), str(row.get("unit", "")), str(row.get("domain", "all"))) for row in selected})
    for row in selected:
        _curve_arrays(row)
    outputs = []
    for index, (quantity, unit, domain) in enumerate(quantities):
        curves = [row for row in selected if str(row.get("quantity", "state")) == quantity
                  and str(row.get("unit", "")) == unit and str(row.get("domain", "all")) == domain]
        fig, ax = plt.subplots(figsize=(9., 5.))
        for row in curves:
            tau, values = _curve_arrays(row)
            label = " / ".join(str(row.get(k, "")) for k in ("arm", "domain", "seed"))
            ax.plot(tau, values, linewidth=1.2, alpha=.8, label=label)
        ax.set_xlabel("Effective retained-record coordinate (supplied tau)")
        ax.set_ylabel(f"{quantity} ({unit})")
        ax.set_title(f"P3 aggregated effective-coordinate dynamics / {domain}")
        ax.legend(bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=7)
        ax.grid(alpha=.2)
        outputs.append(_save_figure(plt, fig, directory / f"P3_dynamics_{index + 1:02d}_{_slug(quantity)}_{_slug(domain)}.png"))
    return outputs


def _plot_private_trajectories(plt, rows, directory):
    if not rows or directory is None:
        return []
    for row in rows:
        _curve_arrays(row, "prediction")
        _curve_arrays(row, "truth")
    outputs = []
    for index, row in enumerate(rows, 1):
        tau, prediction = _curve_arrays(row, "prediction")
        _, truth = _curve_arrays(row, "truth")
        fig, ax = plt.subplots(figsize=(8., 4.5))
        ax.plot(tau, truth, color="black", linewidth=1.5, label="Observed SOH")
        ax.plot(tau, prediction, linewidth=1.3, label=str(row.get("arm", "prediction")))
        ax.set_xlabel("Effective retained-record coordinate (supplied tau)")
        ax.set_ylabel("Native SOH")
        ax.set_title(f"Private prespecified trajectory {index:03d}")
        ax.legend()
        ax.grid(alpha=.2)
        outputs.append(_save_figure(plt, fig, Path(directory) / f"P3_private_trajectory_{index:03d}.png"))
    return outputs


def _decision_section(name, decision):
    lines = [f"### {name}", ""]
    if not decision:
        return "\n".join(lines + ["待完成对应证据与进入条件判断。", ""])
    lines.extend([f"状态为{_cell(decision.get('status'))}。", "", _cell(decision.get("decision")), ""])
    conditions = decision.get("entry_conditions", [])
    lines.extend([_markdown_table(conditions, ("name", "status", "evidence"), ("条件", "状态", "证据")), ""])
    for key, label in (("positive", "正向证据"), ("negative", "负向证据与代价"), ("unknown", "尚未排除的解释")):
        lines.extend([f"**{label}**", ""])
        values = decision.get(key, [])
        lines.extend(["- " + _cell(value) for value in values] if values else ["待提供相应证据。"])
        lines.append("")
    return "\n".join(lines)


def format_report(summary, manifest, report_dir, results_dir):
    """Format Chinese conclusions using only supplied actual evidence."""
    risks, comparisons = manifest["risk_rows"], manifest["comparison_rows"]
    count_rows = [{"item": label, "value": summary.get("counts", {}).get(key)} for key, label in COUNT_LABELS]
    phases = []
    for phase in ("P0", "P1", "P2", "P3"):
        row = summary.get("phases", {}).get(phase)
        phases.append(dict(phase=phase, **(row if isinstance(row, dict) else {"status": row})))
    lines = ["# SRSR物理观测代理、选择路由与动力学实验报告", "",
             f"研究标识为{_cell(summary.get('study'))}，输入分析状态为{_cell(summary.get('status'))}。", "",
             "## 实际执行与范围", "",
             "计数仅采用输入汇总明确提供的实际记录。缺项保持待提供，制图成功不构成训练或研究完成。", "",
             _markdown_table(count_rows, ("item", "value"), ("项目", "实际值")), "",
             _markdown_table(phases, ("phase", "status", "evidence"), ("阶段", "实际状态", "证据")), "",
             "本轮使用前100条保留记录的VIQ与point mask。四组48维特征是执行代理自主固定的确定性B级观测代理。P3使用有效保留记录坐标，真实物理循环、SOC、电化学状态及calendar老化轴仍需独立认证。", "",
             "用户已授权完整执行各阶段。源域结果门控只记录，不据其提前终止已授权阶段。目标评分仅在source选模与必要诊断封存后统一进行。", "",
             "## 源域进入条件与门控记录", "",
             _markdown_table(summary.get("gates", []), ("phase", "name", "status", "value", "threshold", "evidence"),
                             ("阶段", "条件", "状态", "观测值", "登记标准", "证据")), "",
             "门控状态与预测证据保持原方向。执行继续不代表条件满足，条件未满足也不得改写为已得到物理机制。", "",
             "## 逐域、逐种子与近远端风险", "",
             "以下为提供的全部风险行，domain、seed、window与支持数共同保留。各窗口支持可能不同，同电池配对结论以专门的比较表为准。", "",
             _markdown_table(risks, RISK_FIELDS, ("阶段", "评分集", "模型", "来源", "种子", "窗口", "指标", "风险", "电池数", "点数", "聚合")), "",
             "## 预登记配对比较", "",
             "收益约定为control风险减candidate风险，正值有利candidate。只展示已完成分析提供的差值与区间，不从图形反推显著性。", "",
             _markdown_table(comparisons, COMPARISON_FIELDS,
                             ("阶段", "评分集", "候选", "对照", "来源", "种子", "窗口", "指标", "收益", "区间下限", "区间上限", "配对数", "聚合")), "",
             "## 主要研究决定", "",
             _decision_section("P1 R2的进入条件", summary.get("decisions", {}).get("P1_R2")),
             _decision_section("P3 source-selected候选的进入条件", summary.get("decisions", {}).get("P3_candidate")),
             "## 实际计算与失败成本", "",
             _markdown_table(summary.get("cost", []), COST_FIELDS,
                             ("阶段", "模型", "完成训练", "成功更新", "样本访问", "wall小时", "GPU小时", "峰值MiB", "推理ms", "通信轮数", "通信bytes")), "",
             "失败尝试、恢复、未启动单元与调试更新必须由执行记录计入实际成本。空缺计数不能解释为零。", "",
             "## 诊断图与缺失状态", ""]
    for item in manifest["plots"]:
        lines.extend([f"### {item['name']}", "", f"状态为{item['status']}。{item.get('reason', '')}", ""])
        if item.get("private"):
            lines.extend([f"私有输出图数量为{item.get('artifact_count', 0)}。个体轨迹未写入公开目录。", ""])
        else:
            for filename in item.get("files", []):
                lines.extend([f"![{item['name']}]({filename})", ""])
    lines.extend(["## 优势、风险与尚未解决的问题", "",
                  "优势在于统一信息预算、显式mask、source专属统计与固定对照。确定性代理的收益可用于定位预测计算路径。", "",
                  "风险包括来源异质性、历史研发曝光、上游phase筛选、保留记录与物理循环差异，以及有限原始抽检无法覆盖仪器和校准链。梯度或operator干预敏感性只支持当前模型的计算关联。", ""])
    lines.extend(["- " + _cell(value) for value in summary.get("limitations", [])])
    lines.extend(["", "结构定义与独立数组验收的置信度由对应回执决定。物理状态识别需要额外可辨识和校准证据。预测效应应保留来源、种子、支持与区间限制。", "",
                  "## 完整聚合工件", ""])
    for filename in ("FINAL_RISKS.csv", "FINAL_COMPARISONS.csv", "REPORTING_MANIFEST.json"):
        relative = Path(os.path.relpath(Path(results_dir) / filename, Path(report_dir))).as_posix()
        lines.append(f"- [{filename}]({relative})")
    return "\n".join(lines) + "\n"


def generate_reports(summary, plotdata, report_dir, results_dir, private_analysis_dir=None):
    report_dir, results_dir = Path(report_dir), Path(results_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    authorized = summary.get("target_evaluation_authorized") is True
    risks = _numeric_rows(_allowed_rows(summary.get("risks", []), authorized), RISK_FIELDS, ("value", "n_cells", "n_points"))
    comparisons = _numeric_rows(_allowed_rows(summary.get("comparisons", []), authorized), COMPARISON_FIELDS,
                                ("gain", "ci_low", "ci_high", "n_pairs"))
    manifest = dict(schema="SRSR_PHYSICS_REPORTING_V1", generated_at_utc=datetime.now(timezone.utc).isoformat(),
                    target_evaluation_authorized=authorized, plots=[], risk_rows=risks, comparison_rows=comparisons,
                    excluded_unsealed_target_risk_rows=len(summary.get("risks", [])) - len(risks),
                    excluded_unsealed_target_comparison_rows=len(summary.get("comparisons", [])) - len(comparisons),
                    risk_rows_missing_value=sum(row["value"] is None for row in risks),
                    comparison_rows_missing_gain=sum(row["gain"] is None for row in comparisons))
    plots_dir = report_dir / "figures"
    plt = None
    plotting_error = None
    try:
        plt = _plotting()
    except ImportError as error:
        plotting_error = f"绘图库不可用，{type(error).__name__}。"
    operators = _allowed_rows(plotdata.get("operators", []), authorized)
    dynamics = _allowed_rows(plotdata.get("dynamics", []), authorized)
    trajectories = _allowed_rows(plotdata.get("trajectories", []), authorized)
    eligibility = plotdata.get("eligibility", summary.get("eligibility", []))
    jobs = (
        ("P0可观测资格", lambda: _plot_eligibility(plt, eligibility, plots_dir), False),
        ("P1逐域逐种子", lambda: _plot_p1_risks(plt, summary, risks, plots_dir), False),
        ("P1配对收益", lambda: _plot_p1_comparisons(plt, summary, comparisons, plots_dir), False),
        ("P1近远端", lambda: _plot_near_far(plt, summary, risks, plots_dir), False),
        ("P2算子干预", lambda: _plot_operators(plt, operators, plots_dir), False),
        ("P3聚合动力学", lambda: _plot_dynamics(plt, dynamics, plots_dir), False),
        ("P3私有轨迹", lambda: _plot_private_trajectories(plt, trajectories, private_analysis_dir), True),
    )
    for name, render, private in jobs:
        result = dict(name=name, private=private)
        try:
            if plotting_error:
                raise ImportError(plotting_error)
            files = render()
            result.update(status="DONE" if files else "PENDING", artifact_count=len(files))
            result["reason"] = "使用输入分析明确提供的数据。" if files else "相应输入、合法聚合或私有输出目录尚未提供。"
            if not private:
                result["files"] = [path.relative_to(report_dir).as_posix() for path in files]
        except (ValueError, KeyError, TypeError, RuntimeError, ImportError, OSError) as error:
            if plt is not None:
                plt.close("all")
            code = str(error) if re.fullmatch(r"[A-Z0-9_]+", str(error)) else type(error).__name__
            result.update(status="FAILED", artifact_count=0, reason=f"诊断输入或绘图失败，{type(error).__name__}。", error_code=code)
        manifest["plots"].append(result)
    complete = risks and comparisons and not manifest["risk_rows_missing_value"] and not manifest["comparison_rows_missing_gain"]
    manifest["status"] = "DONE" if complete and all(row["status"] == "DONE" for row in manifest["plots"]) else "PARTIAL_PENDING_INPUT_OR_FAILED"
    _write_csv(results_dir / "FINAL_RISKS.csv", risks, RISK_FIELDS)
    _write_csv(results_dir / "FINAL_COMPARISONS.csv", comparisons, COMPARISON_FIELDS)
    report = format_report(summary, manifest, report_dir, results_dir)
    (report_dir / "FINAL_RESEARCH_REPORT_ZH.md").write_text(report, encoding="utf-8")
    public_manifest = {key: value for key, value in manifest.items() if key not in {"risk_rows", "comparison_rows"}}
    public_manifest["implementation_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    _write_json(results_dir / "REPORTING_MANIFEST.json", public_manifest)
    return public_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--plotdata-json", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--private-analysis-dir", type=Path)
    parser.add_argument("--describe-interface", action="store_true")
    args = parser.parse_args(argv)
    if args.describe_interface:
        print(json.dumps(INTERFACE, ensure_ascii=False, indent=2))
        return 0
    if args.summary_json is None or args.report_dir is None or args.results_dir is None:
        parser.error("--summary-json、--report-dir与--results-dir必须明确提供")
    summary = load_payload(args.summary_json)
    plotdata = load_payload(args.plotdata_json) if args.plotdata_json else {}
    manifest = generate_reports(summary, plotdata, args.report_dir, args.results_dir, args.private_analysis_dir)
    print(json.dumps(dict(status=manifest["status"], plots=manifest["plots"]), ensure_ascii=False))
    return int(any(row["status"] == "FAILED" for row in manifest["plots"]))


if __name__ == "__main__":
    raise SystemExit(main())
