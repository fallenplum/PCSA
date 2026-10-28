"""Chinese evidence report from public aggregates and supplied audit receipts.

No targets, per-cell prediction archives, checkpoints, or private data packs are
opened. Report generation never triggers evaluation, training, or selection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from . import common as c
from .readout import sha, registered_units


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _csv(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        result = list(csv.DictReader(stream))
    for row in result:
        for key, value in list(row.items()):
            if value == "":
                row[key] = None
            elif value in ("True", "False"):
                row[key] = value == "True"
            elif value[:1] in ("[", "{"):
                row[key] = json.loads(value)
            elif key not in ("model", "scope", "split", "window", "population", "source_dataset", "seed"):
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return result


def _number(value, digits=7):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (float, int)):
        return str(int(value)) if float(value).is_integer() else f"{value:.{digits}g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows):
    if not rows:
        return "未提供可核验记录。\n"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_number(value) for value in row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def _list_receipts(receipts, *, ridge=False):
    if receipts is None:
        return []
    if isinstance(receipts, dict):
        if "status" in receipts:
            receipts = [receipts]
        else:
            receipts = list(receipts.values())
    output = []
    for receipt in receipts:
        if isinstance(receipt, (str, Path)):
            raise RuntimeError("PASS_RECEIPT_DICTIONARIES_REPORT_DOES_NOT_OPEN_PRIVATE_PATHS")
        if ridge and "grids" in receipt:
            output.extend(receipt["grids"])
        else:
            output.append(receipt)
    return output


def _mean(values):
    values = list(values)
    return sum(float(value) for value in values)/len(values) if values and all(value is not None for value in values) else None


def _seed_means(rows):
    """Display seed-risk means; unequal/missing support remains visibly limited."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key) for key in ("split", "model", "population", "window"))].append(row)
    results = []
    for key, values in grouped.items():
        model = key[1]
        expected = {"42", "3407"} if model in ("N", "A", "N+M", "A+M") else {None}
        observed = {None if row.get("seed") in (None, "None") else str(row["seed"]) for row in values}
        complete = observed == expected and len(values) == len(expected)
        count_keys = ("batteries", "groups", "points")
        same_support = complete and all(len({row.get(name) for row in values}) == 1 for name in count_keys)
        metrics = ("mae", "rmse", "bias", "cell_macro_mae", "cell_macro_rmse", "cell_macro_bias")
        results.append(dict(zip(("split", "model", "population", "window"), key),
            status="COMPLETE" if complete and same_support else "EXECUTION_LIMITED",
            **{name: values[0].get(name) if same_support else None for name in count_keys},
            **{name: _mean(row.get(name) for row in values) if complete else None for name in metrics}))
    return results


def _cohort_rows(census_summary, support):
    rows = census_summary if isinstance(census_summary, list) else (census_summary or {}).get("rows")
    included = set(support.get("included_sources", []))
    if rows is not None:
        result, exclusions = [], Counter()
        for source in sorted({row["source_dataset"] for row in rows}):
            all_rows = [row for row in rows if row["source_dataset"] == source]
            final = [row for row in all_rows if row.get("eligible") and source in included]
            for row in all_rows:
                if row not in final:
                    reasons = str(row.get("exclusion_reason") or "预登记来源可行性排除").split(";")
                    exclusions.update((source, reason) for reason in reasons)
            result.append((source, len(all_rows), len(final),
                len({row["physical_cell_id"] for row in final}),
                len({row["original_experiment_group"] for row in final}),
                len({row["split_group_id"] for row in final})))
        return result, [(source, reason, count) for (source, reason), count in sorted(exclusions.items())]
    result = []
    split_support = support.get("splits", {})
    split = split_support.get("G1", next(iter(split_support.values()), {}))
    for source, roles in split.get("by_source", {}).items():
        result.append((source, "未提供原始归档计数", sum(roles[role]["cells"] for role in ("train", "val", "test")),
            sum(roles[role].get("physical_cells", roles[role]["cells"]) for role in ("train", "val", "test")),
            "见 CONDITION_CENSUS.csv", sum(roles[role]["groups"] for role in ("train", "val", "test"))))
    return result, []


def _support_table(support):
    rows = []
    for split, entry in sorted(support.get("splits", {}).items()):
        for source, roles in entry.get("by_source", {}).items():
            for role in ("train", "val", "test"):
                value = roles[role]
                rows.append((split, source, role, value["cells"], value.get("physical_cells"),
                    value["groups"], value["cell_fraction"]))
    return rows


def _limit_text(decision, support, query_support):
    sources = decision.get("scope", {}).get("sources", support.get("included_sources", []))
    paragraphs = ["# 结论范围与风险\n",
        "本轮只评价训练已包含来源内、已核实协议因素逐维训练范围内的未见协议组。逐维 min–max 覆盖不保证联合空间密集支持或位于训练凸包内。",
        "最终来源：" + ("、".join(sources) if sources else "没有有效来源") + "。" +
        ("单来源结果不能外推到第二来源或未知材料/实验室。" if len(sources) < 2 else "来源与材料仍混杂，不能把来源差异解释为独立材料因果效应。"),
        "ISU 分组是规定充放倍率 pair，保守绑定多个作者 G 组；它不宣称 DoD、截止条件或 RPT 安排相同。MATR 如纳入则按已核实有效快充阶段绑定，跨 batch 完整实验条件仍可能不同。",
        "M 不含温度、DoD、制造批次、dataset/cell/G/联合协议 ID；未输入完整温度、DoD、休息与截止安排会限制机制解释。材料、容量和缺失模式仍可能承载来源信息。",
        "输入是 BatteryLife provided cycles 1–100，区别于未经处理的设备物理循环。目标是现有观测定义下的容量保持率轨迹，不能宣称每块电池完整认证到 80% EOL。V1.1 只限制评分支持，不新增、恢复或修复未来目标数值。",
        "历史已暴露电池重新分组形成回顾性开发实验，不恢复全新盲测。原实验、原 split、P1 NO-GO、first5 D 与跨度 H 负结果保持不变；没有调用旧 outer 评分。",
        "仅两个训练 seed。2000 次配对区间以 source×G 内 protocol group 重采样，并先平均同电池的 seed 风险。区间条件于本轮已训练和选定的模型，不包含全部训练/选模不确定性；G1/G2 训练集重叠，四个 G×seed 不是四次独立研究。",
        "窗口支持可能不同；all 与 B_joint 同时报出，B_joint 只保留同时有 near/far V1.1 支持的共同电池。不同窗口误差差不能自动解释成同一电池的跨度因果效应。",
        "800 次成功更新是研究预算，不是收敛证明。late_best_at_budget 标志不触发追加训练；执行受限单元不通过删除配对、nanmean 或补 seed 晋级。",
        "N 保留共同 Mstar 观测支持信息，不能叫严格 SOH-only。A 与 N 的唯一 RAW 内容干预必须在同一 Mstar 上；M 的线性接口是信息对照，不是创新架构。",
        "优势：划分、合法信息预算、训练预算、组级选模和统一评分可逐项核验；同组、同来源、同 seed 风险进行方法配对。",
        "风险：协议组数和 seed 数有限，未观测工况仍混杂，历史数据暴露与冻结模型区间限制确认强度。正结果仅支持本轮实际范围的信息增量，负结果仅关闭当前表达在当前协议下的额外投入。"]
    if query_support:
        paragraphs.append("尾端还存在 query 训练监督不均衡；下表只记录支持，未删点评分或用它追加预算。")
    return "\n\n".join(paragraphs) + "\n"


def _next_decision(decision):
    primary = decision.get("primary_contrast_status", "EXECUTION_LIMITED")
    primary_candidate = decision.get("primary_contrast", "").split(" - ")[0]
    ridge = decision.get("primary_ridge_information_control") or next((row
        for row in decision.get("ridge_information_controls", []) if row.get("candidate") == primary_candidate), None)
    competitive = ridge is not None and ridge.get("status") == "SIMPLE_BASELINE_COMPETITIVE"
    if primary == "PASS" and competitive:
        return ("保留主比较的信息收益，但本轮不以复杂网络必要性为下一阶段投入理由；"
            "先确认同信息简单 Ridge 尚未解决的具体误差，再决定是否登记新的模型研究。")
    if primary == "PASS":
        if ridge is None or ridge.get("status") == "EXECUTION_LIMITED":
            return "保留主比较的信息收益；同信息 Ridge 对照尚不完整，当前不能据此投入复杂网络开发，先明确该对照的执行缺口。"
        return ("下一轮只围绕工况已知后仍无法由同信息简单基线解释的可迁移个体退化信息形成研究方案；"
            "先对照已有工况建模工作，不将常规条件投影或残差重命名为创新方法。")
    if primary == "PILOT_ONLY":
        return "仅保留先导信号；没有双划分稳定证据，不进入确认性 RAW adapter 开发。"
    if primary == "EXECUTION_LIMITED":
        return "只保留完整可识别比较；列清具体缺失单元与影响，当前主比较不晋级，不自动追加预算。"
    return ("当前主比较不晋级，关闭本轮具体表达在冻结协议下的额外投入；"
        "辅助正发现保留为辅助事实，不追加 reference、H、epoch、seed 或随机分组寻找正结果。")


def generate(lock, readout_result, decision, training_receipts, ridge_receipts, *,
             public_dir=None, report_dir=None, support=None, census_summary=None):
    """Write reviewable Chinese reports after readout, using public data only."""
    public_dir, report_dir = Path(public_dir or c.PUBLIC), Path(report_dir or c.REPORT)
    report_dir.mkdir(parents=True, exist_ok=True)
    support = support or lock.get("split_support", lock.get("support", {}))
    completed = readout_result.get("status") == "COMPLETE"
    if completed:
        for name, digest in readout_result.get("public_sha256", {}).items():
            path = (public_dir/name).resolve()
            c.require(path.is_relative_to(public_dir.resolve()) and sha(path) == digest,
                "REPORT_PUBLIC_READOUT_IDENTITY_CHANGED")
        frozen = _read(public_dir/"RESEARCH_DECISION.json")
        c.require(decision == frozen, "REPORT_DECISION_MUST_MATCH_FROZEN_READOUT")
    units = _csv(public_dir/"TEST_BY_SPLIT_SEED.csv") if completed else []
    means = _seed_means(units)
    r_seen = _csv(public_dir/"R_TEST_SEEN_UNSEEN.csv") if completed else []
    query_path = public_dir/"QUERY_SUPPORT.json"
    query_support = _read(query_path) if query_path.exists() else {}
    training = _list_receipts(training_receipts)
    ridges = _list_receipts(ridge_receipts, ridge=True)
    source_scope = decision.get("scope", {}).get("sources", support.get("included_sources", []))
    split_scope = decision.get("scope", {}).get("splits", [name for name in support.get("splits", {}) if name != "R"])
    metadata = decision.get("scope", {}).get("metadata_available", lock.get("metadata_available", True))
    expected = sorted((split, model, seed) for split, model, seed in registered_units(split_scope, metadata_available=metadata)
        if model in ("N", "A", "N+M", "A+M")) if split_scope else []
    receipt_index = {(row.get("split", row.get("task")), row.get("model", row.get("arm")), row.get("seed")): row for row in training}
    planned = len(expected)
    status_counts = Counter(receipt_index[key].get("status", "UNKNOWN") if key in receipt_index else "NOT_STARTED" for key in expected)
    count_fields = ("effective_successful_updates", "physical_successful_updates", "physical_step_attempts",
        "physical_amp_skips", "physical_uncertain_or_abandoned_updates", "physical_charged_updates")
    totals = {field: sum(row.get(field, 0) or 0 for row in training) for field in count_fields}
    cohort, exclusions = _cohort_rows(census_summary, support)
    findings = decision.get("contrasts", {})
    main = ["# 已知来源内未见协议组预测：完整研究报告\n",
        "**主确认比较：" + decision.get("primary_contrast", "未形成有效 G") + "；状态：" +
        decision.get("primary_contrast_status", "EXECUTION_LIMITED") + "。** 科学出口：" +
        decision.get("research_exit", "NO_VALID_G") + "；范围标记：" + "、".join(decision.get("conclusion_tags", [])) + "。",
        "本报告由冻结留出聚合结果和执行回执自动生成；不打开未来标签、逐电池预测或模型权重。"
        "判断依据是固定七门槛，不把门槛解释为成功概率。置信度：计算及身份核验为高；跨协议科学外推受下述范围限制。",
        "统一 readout 执行状态："+readout_result.get("readout_status", readout_result.get("status", "UNKNOWN"))+"；"
        "封存成功但留出推理失败的单位保留身份与原因，相关比较标为 EXECUTION_LIMITED，其他完整比较独立判定。",
        _table(("split", "模型", "seed", "留出状态", "失败原因"),
            [(row.get("split"), row.get("model"), row.get("seed"), row.get("status"), row.get("failure_reason"))
             for row in readout_result.get("readout_failures", [])]),
        "## 实际研究范围与排除\n",
        "本轮最终来源为 " + ("、".join(source_scope) if source_scope else "无") + "；协议留出为 " +
        ("、".join(split_scope) if split_scope else "无") + "。显式元数据 M " + ("可用" if metadata else "在训练前整体取消") + "。",
        _table(("来源", "归档候选 cell", "最终 cell", "最终物理电池", "最终原 G/原 protocol", "最终 split_group"), cohort),
        _table(("来源", "排除原因", "cell 数"), exclusions),
        "本轮不是 leave-one-dataset、未见材料或因素范围外测试。R 与 G 的具体训练/测试构成不同，其总误差差不能解释为纯粹的域偏移因果代价。",
        "## 冻结划分与支持\n",
        _table(("划分", "来源", "角色", "cell", "physical cell", "group", "cell 比例"), _support_table(support)),
        "G 内 physical cell 与 split_group 不跨 train/val/test；G1/G2 test 组不相交。"
        "离散核心因素在对应来源 train 已见；val/test 连续因素按同来源、同协议家族逐维 min–max 检查。"
        "这些结论以锁定的支持检查为限，逐维范围不等同于联合支持。",
        "全局候选记录：" + json.dumps(support.get("global_search", {}), ensure_ascii=False, sort_keys=True) + "。",
        "每个 R/G 独立拟合 train-only RAW/SOH/M/Ridge 尺度；不复用其他 split 的 scaler、checkpoint、optimizer 或校准参数。",
        "## 实际执行与预算\n",
        f"冻结计划 {planned} 个神经配置；默认完整计划是 20 个，缩减由训练前数据/合法 M 可行性决定。"
        + "状态计数：" + json.dumps(dict(status_counts), ensure_ascii=False, sort_keys=True) + "。",
        _table(("有效成功更新", "物理成功更新", "物理有监督尝试", "AMP 跳步", "不确定/作废更新", "实际计费更新", "有效上限", "含恢复硬上限"),
            [(totals["effective_successful_updates"], totals["physical_successful_updates"], totals["physical_step_attempts"],
              totals["physical_amp_skips"], totals["physical_uncertain_or_abandoned_updates"], totals["physical_charged_updates"], 800*planned, 825*planned)]),
        "成功更新驱动每 25 步验证、patience=6、minimum_updates=200；每配置至多 800 次成功更新/1000 次有监督尝试。"
        "无有效 query 的 batch 不调用 optimizer。恢复不清零实际成本，early stopping 的主指标实际采用 cell→group→source MAE。"]
    training_rows = []
    for split, model, seed in expected:
        receipt = receipt_index.get((split, model, seed), {})
        tests = [row for row in units if row["split"] == split and row["model"] == model
            and str(row["seed"]) == str(seed) and row["population"] == "all" and row["window"] == "full"]
        training_rows.append((split, model, seed, receipt.get("status", "NOT_STARTED"),
            receipt.get("effective_successful_updates"), receipt.get("physical_charged_updates"),
            receipt.get("physical_step_attempts"), receipt.get("physical_amp_skips"),
            receipt.get("completed_epochs"), receipt.get("best_step"), receipt.get("stop_reason"),
            receipt.get("late_best_at_budget"), tests[0]["mae"] if len(tests) == 1 else None))
    main.append(_table(("split", "arm", "seed", "状态", "有效 update", "实际计费", "attempt", "AMP skip", "完成 epoch", "best step", "停止原因", "late best", "test full MAE"), training_rows))
    ridge_rows = []
    ridge_index = {(row.get("split"), row.get("model", "Ridge-"+row.get("variant", ""))): row for row in ridges}
    expected_ridges = sorted((split, model) for split, model, seed in registered_units(split_scope, metadata_available=metadata)
        if model.startswith("Ridge-")) if split_scope else []
    for split, model in expected_ridges:
        row = ridge_index.get((split, model), {})
        factor = sum(item.get("factorizations", 0) for item in row.get("solver_groups", []))
        grid = row.get("alpha_grid", [])
        ridge_rows.append((split, model, row.get("status", "NOT_STARTED"),
            row.get("selected_alpha"), len(grid), factor, row.get("source_zero_query_count"),
            row.get("validation", {}).get("full", {}).get("mae")))
    main.extend(["Ridge 每个 split 从头用 train-only 特征尺度拟合九个固定 alpha，按 val group-macro native MAE 选一个 alpha，1e-12 内平局取较大 alpha；Ridge 无训练 seed。",
        _table(("split", "family", "状态", "selected alpha", "alpha 候选数", "矩阵分解次数", "零监督 query", "val full MAE"), ridge_rows),
        "## 留出主结果\n",
        "主指标单位是 native SOH；误差 0.0005 对应 0.05 个 SOH 百分比点。"
        "主风险严格为 cell 内点→group 内 cell→来源内 group→来源→G→seed 风险等权；不先平均预测制造 ensemble。"
        "cell-macro 列先在来源内给 cell 等权，再给来源等权，和实际 group-macro 并列。RMSE、bias 同样先算 cell 风险再聚合。"])
    main.append(_table(("split", "模型", "group MAE", "cell MAE", "RMSE", "bias", "cell", "group", "point", "状态"),
        [(row["split"], row["model"], row["mae"], row["cell_macro_mae"], row["rmse"], row["bias"],
          row["batteries"], row["groups"], row["points"], row["status"])
         for row in sorted(means, key=lambda row:(row["split"],row["model"],row["population"],row["window"]))
         if row["population"] == "all" and row["window"] == "full"]))
    windows = defaultdict(dict)
    for row in means:
        windows[(row["split"],row["model"],row["population"])][row["window"]] = row
    window_rows = []
    for key, values in sorted(windows.items()):
        entries = []
        for window in ("full", "near", "mid", "far"):
            row = values.get(window, {})
            entries.append(_number(row.get("mae")) + " [" + "/".join(_number(row.get(name)) for name in ("batteries","groups","points")) + "]")
        window_rows.append((*key, *entries))
    main.extend(["## 窗口与共同电池支持\n",
        "每项写为 group-macro MAE [cell/group/point]；all 与 B_joint 使用各自固定模型无关人口。"
        "near=101–200，mid=201–500，far=501–5000。",
        _table(("split", "模型", "population", "full", "near", "mid", "far"), window_rows),
        "各窗口 cell-macro、RMSE、bias、逐来源和逐 seed 数值保存在 TEST_BY_SOURCE_SPLIT_SEED.csv、TEST_BY_SPLIT_SEED.csv；逐协议组数值保存在 TEST_BY_GROUP.csv。"])
    qrows = []
    for split, roles in sorted(query_support.items()):
        for role in ("train", "val", "test"):
            entry = roles.get(role, {})
            queries = entry.get("queries", [])
            qrows.append((split, role, entry.get("cells"), entry.get("groups"), entry.get("V_future_points"),
                entry.get("zero_query_cells"), sum(row.get("cells", 0) == 0 for row in queries),
                entry.get("dense_points_with_unsupported_interpolation_endpoint")))
    main.extend(["训练 query 与密集插值支持如下；每个 query 的训练 cell/group 数完整保存在 QUERY_SUPPORT.json。"
        "密集点依赖至少一个完全无训练监督的正权插值端点时仍保留评分，不能把该尾端误差全部归因于 RAW 表达。",
        _table(("split", "role", "cell", "group", "V point", "零 query cell", "零监督 query", "依赖无训练端点的评分点"), qrows),
        "## R 中训练已见与未见组\n",
        "R 是来源分层随机物理电池参考，允许协议组跨角色；singleton 等组可能在 test 首次出现，因此不能自动称为纯 IID。",
        _table(("来源/总体", "模型", "seed", "组已见", "MAE", "cell", "group", "point"),
            [(row.get("source_dataset", "来源等权总体"), row["model"], row["seed"], row["train_group_seen"], row["mae"],
              row["batteries"], row["groups"], row["points"]) for row in r_seen
             if row["window"] == "full" and row["population"] == "all"]),
        "## 四个固定对比与资源门槛\n",
        "gain_abs=baseline MAE−candidate MAE，gain_rel=gain_abs/baseline MAE；正值表示改善。"
        "A−N 是 M0 下 RAW 增量；A+M−N+M 是 M1 下 RAW 增量；N+M−N 与 A+M−A 分别是 metadata 增量。"
        "R 只评价 A−N。主确认固定采用 G 的 A+M−N+M，只有训练前整体取消 M 才切换到 A−N。"])
    contrast_table, gate_table = [], []
    for key, value in findings.items():
        full, interval = value.get("full") or {}, value.get("bootstrap") or {}
        contrast_table.append((key, "主确认" if key == decision.get("primary_contrast") else "预定辅助", value["status"],
            full.get("baseline_mae"), full.get("candidate_mae"), full.get("gain_abs"), full.get("gain_rel"),
            interval.get("gain_abs_ci95"), interval.get("gain_rel_ci95")))
        for name, gate in value.get("gates", {}).items():
            gate_table.append((key, name, gate["pass_gate"], json.dumps({k:v for k,v in gate.items() if k != "pass_gate"}, ensure_ascii=False, sort_keys=True)))
        if not value.get("gates"):
            gate_table.append((key, "必要单元核验", False, "; ".join(value.get("reasons", []))))
    main.extend([_table(("比较", "身份", "状态", "baseline MAE", "candidate MAE", "gain abs", "gain rel", "abs 95% CI", "rel 95% CI"), contrast_table),
        _table(("比较", "门槛", "通过", "证据"), gate_table),
        "固定七门槛要求：全程相对收益≥2%且绝对收益≥0.0005；两个 G、两个 seed、每个来源方向均正；"
        "至少 60% 测试组改善；同一 baseline 的 near 恶化≤5%且报告绝对变化；配对 gain_abs 95% 区间下界>0。"
        "baseline MAE 为零不计算相对收益。必要单元缺失不得通过 nanmean、删组、删 source 或缩小配对晋级。",
        "主确认状态与辅助发现独立保存。辅助通过不能覆盖主确认未通过；辅助区间是描述性的，未完成多重检验校正。"
        + ("仅 A+M−A 通过的 SECONDARY_METADATA_GAIN_ON_RAW_ONLY 是合同没有命名的次要结果边界，明确保留其信息收益而不改变主确认状态。"
           if decision.get("secondary_only_exit_not_named_in_original_contract") else ""),
        "## 配对组区间与方向异质性\n",
        "bootstrap 固定 2000 次，seed=20261028。同电池两个 seed 风险先平均，再在 source×G 层内按 protocol group 有放回重采样；组内 cell 均值和所有臂始终配对。"
        "风险重新按 source→G 权重计算，95% 区间同时报告绝对和相对收益。支持少于 6 组的层标为区间不稳定；保留逐组值。",
        "每个比较的 G/seed/source 方向与组改善比例已列入七门槛证据。任一方向反转保留 SPLIT_SENSITIVE，不抽 G3。"
        "G1/G2 训练集仍重叠，区间不包括全部训练/选模不确定性，不能解释为未知来源覆盖。",
        "## 同信息简单模型\n",
        _table(("神经候选", "同信息 Ridge", "神经 MAE", "Ridge MAE", "判定"),
            [(row.get("candidate"), row.get("ridge"), row.get("candidate_mae"), row.get("ridge_mae"), row.get("status"))
             for row in decision.get("ridge_information_controls", [])]),
        "零训练 Anchor 与 Ridge 的本轮新拟合结果列在主结果表。只有 RAW 比较通过后才据同信息 Ridge 检查复杂网络必要性；"
        "Ridge 相同或更低 MAE 时标记 SIMPLE_BASELINE_COMPETITIVE，信息收益结论可保留，复杂网络必要性不成立。",
        "## 仍未解决的具体误差与下一阶段\n",
        _next_decision(decision),
        "观察窗口、逐协议组与尾端监督支持必须联合解释；本报告不凭单个 far 改善替代全程主结果，不凭聚合指标宣布所有来源/seed/协议组均改善。",
        "允许写：本轮实际来源、协议留出、信息设置、冻结预算及观测支持下的完整正/负/先导/执行受限事实。"
        "不允许写：新盲测、未知材料/实验室泛化、完整电化学因果 SOH、完整 EOL、已得到创新模型、SOTA 或 CCF 等级。",
        "原 P1 NO-GO 与 D/H 历史结论保持原样；本轮不调用旧 outer，也不将新旧预算的绝对分数差归因于单个因素。",
        "## 证据索引\n",
        "results/condition_generalization_20261028 下的 TEST_BY_SOURCE_SPLIT_SEED.csv、TEST_BY_GROUP.csv、TEST_BY_SPLIT_SEED.csv、"
        "TEST_OVERALL.csv、PAIRED_CONTRASTS.csv、PAIRED_PROTOCOL_GROUPS.csv、R_TEST_SEEN_UNSEEN.csv、BOOTSTRAP.json、"
        "RESEARCH_DECISION.json、READOUT_COMPLETE.json 共同构成可核验留出证据。"
        "CONDITION_CENSUS/SCHEMA、SPLIT_SUPPORT/QUERY_SUPPORT、EXECUTION_LOCK、TRAINING_LEDGER、RIDGE_LEDGER 提供来源与执行追溯。"
        "逐电池预测、标签、权重与 RNG 状态保留在既有本地私有实验存储。",
        "详细限制见 LIMITATIONS.md。\n"])
    decision_text = "\n\n".join(["# 研究决定\n",
        "**主确认："+decision.get("primary_contrast", "未形成有效 G")+"；"+decision.get("primary_contrast_status", "EXECUTION_LIMITED")+"。**",
        "科学出口："+decision.get("research_exit", "NO_VALID_G")+"。范围标记："+"、".join(decision.get("conclusion_tags", []))+"。",
        _next_decision(decision),
        _table(("比较", "身份", "状态", "baseline MAE", "candidate MAE", "gain abs", "gain rel", "abs 95% CI", "rel 95% CI"), contrast_table),
        "辅助正发现不覆盖主确认；预算触顶或 late best 不触发续训；简单 Ridge 已竞争时不把信息收益解释为复杂网络必要性。",
        "七门槛、执行缺口、范围与逐组证据见 MAIN_REPORT.md 及 RESEARCH_DECISION.json。\n"])
    texts = {"MAIN_REPORT.md": "\n\n".join(main)+"\n",
             "MAIN_RESEARCH_REPORT.md": "\n\n".join(main)+"\n",
             "DECISION.md": decision_text+"\n", "LIMITATIONS.md": _limit_text(decision, support, query_support)}
    for name, text in texts.items():
        (report_dir/name).write_text(text, encoding="utf-8", newline="\n")
    receipt = dict(status="COMPLETE", readout_complete=completed,
        readout_status=readout_result.get("readout_status", readout_result.get("status")),
        readout_failures=readout_result.get("readout_failures", []),
        report_generation_opened_private_targets_predictions_or_weights=False,
        planned_neural_configurations=planned, neural_status_counts=dict(status_counts),
        training_cost_totals=totals, ridge_grids=len(ridges),
        primary_contrast=decision.get("primary_contrast"), primary_contrast_status=decision.get("primary_contrast_status"),
        files={name: sha(report_dir/name) for name in texts})
    c.write(report_dir/"REPORT_COMPLETE.json", receipt)
    return receipt
