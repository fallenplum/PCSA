"""Write four evidence-bounded Chinese section reports from actual analysis.

No model, data archive, target label, or additional report is read here. Source
and confirmation tables come from analysis.py's supplied aggregate summary.
P2_COMPLETE fields are reported at their actual level of detail.
"""

from collections import Counter
import hashlib
from pathlib import Path

from .reporting import _cell, _markdown_table, _number


DOMAINS = (
    "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL",
    "Stanford_2", "Tongji", "UL_PUR",
)
NOMINAL_PARAMETERS = {
    "R0": 100525, "R1": 111789, "R2": 111789, "R3": 111789,
    "R4": 111789, "N1": 111789, "N2": 111789, "F0": 111789,
    "F1": 111789, "F2": 110653, "F3": 110958, "F4": 111741,
    "F5": 110653,
}
RESULTS_LINK = "../../results/srsr_physics_v1/"
METRIC_FIELDS = ("arm", "domain", "seed", "MAPE", "MAE", "RMSE", "n_cells", "n_points")
METRIC_LABELS = ("模型", "来源", "种子", "MAPE %", "native MAE", "native RMSE", "电池数", "合法点数")


def _domain(value):
    value = str(value)
    if value == "DOMAIN_MACRO":
        return "十域/可用域等权"
    if value in DOMAINS:
        return value
    inner = value.rsplit("__inner_", 1)[-1]
    return inner if inner in DOMAINS else "来源待提供"


def _task_status(summary, p2):
    counts = summary.get("counts", {})
    complete = (
        _number(counts.get("completed_new_fits")) == 108
        and _number(counts.get("unfinished_new_fits")) == 0
        and _number(counts.get("failed_units_at_closure")) == 0
        and _number(counts.get("target_evaluation_completed_units")) == 90
        and summary.get("target_evaluation_authorized") is True
        and p2.get("status") == "DONE_WITH_EVIDENCE"
        and _number(p2.get("completed_models")) == 20
        and _number(p2.get("failed_models")) == 0
    )
    return "DONE_WITH_EVIDENCE" if complete else "PENDING_OR_PARTIAL"


def _header(title, summary, p2):
    return [
        "# " + title, "", "本报告生成状态为" + _task_status(summary, p2) + "。", "",
        "所有性能值取自本次实际汇总。缺项保持待提供，阶段运行状态与科学支持分别记录。", "",
        "## 信息预算与确认范围", "",
        "输入为前100条保留记录的VIQ与point mask。新增48维由同一VIQ确定性计算，属于B级观测代理。它们增加表示与参数化路径，新增独立测量信息为0。", "",
        "开发协议覆盖四个既有source-internal上下文及seed2024。十域LODO三种子确认只覆盖固定R2和source-only选出的一个P3候选，原R0登记复用30个模型，实际认证数见执行总账。其余结构的效果范围保持在四源域开发。", "",
        "当前开发矩阵含R1普通融合、R3 FiLM、R4职责拆分及N1/N2负对照。单独NORM没有在本轮新增训练。旧NORM及72次完整因素实验保留其历史开发身份，当前嵌套匹配NORM比较仍缺证据。", "",
        "新增训练登记总数为108，包括48个开发单元、30个固定R2确认单元和30个source-selected P3确认单元。90个目标评价单元由30个R0复用模型及两组各30个新增确认模型构成。实际完成数由执行记录提供。", "",
        "种子固定为31415、2024、1234。十域及种子存在历史研发曝光。GO/NO_GO只作源域科学记录，用户已授权在正、零及负结果下完成全部阶段。", "",
        "MAPE以百分数报告，收益为control减candidate的百分点差。MAE与RMSE使用native SOH小数。主聚合先平均同一电池的已拟合种子风险，再在域内按电池平均，最后域等权。", "",
    ]


def _links():
    return [
        "## 聚合工件与P0依据", "",
        "本轮P0有23块原供应PKL的直接重建，以及576块prefix trace白名单重放。原PKL实际完整反序列化23次，特征计算只使用前100条保留记录。时间、温度和上游筛选限制继续保留。[P0复用与缺口](P0_REUSE_AND_GAPS.md)、[48维特征字典](P0_FEATURE_DICTIONARY.md)、[P0资格](P0_PHYSICS_READINESS.json)", "",
        "20份历史扩展种子的原执行锁字节未找回，逐项数值合同重建与原锁字节身份需要分别登记。旧严格物理前100圈的全队列输入、标签与时轴重建仍未实现，对应16次严格比较保持未启动。当前108次研究使用既有保留记录合同。", "",
        "- [完整中文报告](FINAL_RESEARCH_REPORT_ZH.md)",
        "- [全部风险表](" + RESULTS_LINK + "NATIVE_RISKS.csv)",
        "- [全部配对比较](" + RESULTS_LINK + "PAIRED_COMPARISONS.csv)",
        "- [同电池近远端](" + RESULTS_LINK + "SAME_CELL_NEAR_TAIL.csv)",
        "- [实际计算成本](" + RESULTS_LINK + "COMPUTE_COST.csv)", "",
        "- [14上下文逐域资格覆盖](" + RESULTS_LINK + "P0_FOLD_DOMAIN_FEATURE_COVERAGE.csv)", "",
    ]


def _actual_counts(summary):
    labels = (
        ("planned_new_fits", "登记新增训练"),
        ("started_new_fits", "实际启动"),
        ("completed_new_fits", "实际完成"),
        ("failed_attempts", "失败进程尝试"),
        ("failed_units_at_closure", "结束时失败单元"),
        ("unfinished_new_fits", "未完成单元"),
        ("unstarted_new_fits", "未启动单元"),
        ("successful_updates", "成功更新"),
        ("debug_updates", "调试更新"),
        ("reused_models", "认证复用模型"),
        ("target_evaluation_completed_units", "完成目标评分单元"),
    )
    values = summary.get("counts", {})
    rows = [dict(item=label, value=values.get(key)) for key, label in labels]
    return _markdown_table(rows, ("item", "value"), ("项目", "实际记录"))


def _risk_table(summary, phase, split, *, per_seed=False):
    if split == "test" and summary.get("target_evaluation_authorized") is not True:
        return "目标评分尚未封存授权，结果保持待提供。\n"
    grouped = {}
    for row in summary.get("risks", []):
        if row.get("phase") != phase or row.get("split") != split or row.get("window") != "full":
            continue
        if per_seed:
            if row.get("domain") != "DOMAIN_MACRO" or str(row.get("seed")) == "seed_mean":
                continue
        elif str(row.get("seed")) != "seed_mean":
            continue
        key = (str(row.get("arm")), str(row.get("domain")), str(row.get("seed")))
        group = grouped.setdefault(key, dict(arm=key[0], domain=_domain(key[1]), seed=key[2],
                                             n_cells=row.get("n_cells"), n_points=row.get("n_points")))
        metric = row.get("metric")
        if metric in ("MAPE", "MAE", "RMSE"):
            group[metric] = _number(row.get("value"))
    return _markdown_table([grouped[key] for key in sorted(grouped)], METRIC_FIELDS, METRIC_LABELS)


def _source_gate(summary, phase):
    phase_marker = "R0" if phase == "P1" else "F1"
    for gate in summary.get("source_gate_records", []):
        if phase_marker in gate.get("metrics_by_arm", {}):
            return gate
    return {}


def _source_all_arms(summary, phase):
    gate = _source_gate(summary, phase)
    rows = []
    for arm, values in sorted(gate.get("metrics_by_arm", {}).items()):
        displayed_arm = "F0 (=R2)" if phase == "P3" and arm == "R2" else arm
        rows.append(dict(arm=displayed_arm, domain="四个source-inner域等权", MAPE=values.get("macro_MAPE"), cells=None))
        for context in values.get("contexts", []):
            rows.append(dict(arm=displayed_arm, domain=_domain(context.get("inner_domain")),
                             MAPE=context.get("MAPE"), cells=context.get("cells")))
    return _markdown_table(rows, ("arm", "domain", "MAPE", "cells"), ("模型", "来源范围", "MAPE %", "电池数"))


def _gate_table(summary, phase):
    gate = _source_gate(summary, phase)
    rows = []
    for item in gate.get("comparisons", []):
        met = item.get("descriptive_directional_conditions_met")
        status = "GO_RECORDED" if met is True else "NO_GO_RECORDED" if met is False else None
        rows.append(dict(candidate=item.get("candidate"), control=item.get("control"),
                         gain=item.get("macro_MAPE_gain"), nonworsening=item.get("nonworsening_contexts"), status=status))
    return _markdown_table(rows, ("candidate", "control", "gain", "nonworsening", "status"),
                           ("候选", "对照", "MAPE收益pp", "不恶化上下文数", "仅记录状态"))


def _routing_evidence(summary):
    """Keep whole-system gains distinct from routing against ordinary fusion."""
    models = _source_gate(summary, "P1").get("metrics_by_arm", {})
    comparisons = []
    for control, candidate in (("R0", "R2"), ("R1", "R2"), ("R2", "R4"), ("R1", "R3")):
        baseline = _number(models.get(control, {}).get("macro_MAPE"))
        changed = _number(models.get(candidate, {}).get("macro_MAPE"))
        comparisons.append(dict(control=control, candidate=candidate, control_MAPE=baseline,
                                candidate_MAPE=changed, gain=None if baseline is None or changed is None else baseline - changed))
    lines = ["## 职责路由的独立证据", "",
             _markdown_table(comparisons, ("candidate", "control", "candidate_MAPE", "control_MAPE", "gain"),
                             ("候选", "对照", "source宏MAPE %", "对照宏MAPE %", "收益pp")), "",
             "R2对R0识别新增48维代理、额外参数与职责路由的整体作用。R2相对普通融合的特定路由价值需要R2对R1支持。R4对R2检验进一步将相对变化、innovation和质量分别分配给Δ、B、C的作用。", ""]
    lines.extend(["R1、R2、R3和R4共享111,789个源码登记名义参数及相同48维输入摘要，前向职责和有效梯度支持各自保留。当前矩阵对单独归一化的增量尚无同嵌套身份确认，旧NORM结果不能填补该项。", ""])
    gain = comparisons[1]["gain"]
    if gain is None:
        lines.extend(["当前输入缺R1与R2的可比source均值，特定路由相对普通融合的方向保持未知。", ""])
    elif gain < 0:
        lines.extend(["当前四上下文均值方向有利普通融合R1。R2超过R0的整体收益仍无法支持特定路由独立胜过普通融合。", ""])
    elif gain > 0:
        lines.extend(["当前四上下文均值方向有利R2。该证据限定在单种子source开发，十域确认中的R2对R0比较仍无法单独验证相对普通融合的独立作用。", ""])
    else:
        lines.extend(["当前四上下文宏均值相同，尚未获得该均值口径下的特定路由增量。", ""])
    local_rows = []
    for control, candidate in (("R1", "R2"), ("R2", "R4")):
        base_contexts = {_domain(row.get("inner_domain")): row for row in models.get(control, {}).get("contexts", [])}
        new_contexts = {_domain(row.get("inner_domain")): row for row in models.get(candidate, {}).get("contexts", [])}
        for domain in sorted(set(base_contexts) | set(new_contexts)):
            baseline = _number(base_contexts.get(domain, {}).get("MAPE"))
            changed = _number(new_contexts.get(domain, {}).get("MAPE"))
            local_rows.append(dict(control=control, candidate=candidate, domain=domain,
                                   control_MAPE=baseline, candidate_MAPE=changed,
                                   gain=None if baseline is None or changed is None else baseline - changed))
    lines.extend([_markdown_table(local_rows, ("candidate", "control", "domain", "candidate_MAPE", "control_MAPE", "gain"),
                                  ("候选", "对照", "source-inner来源", "候选MAPE %", "对照MAPE %", "收益pp")), "",
                  "逐域方向全部保留，Tongji等来源的代价与总体均值并列。当前比较还受共享输入摘要、有效梯度与优化条件影响。", ""])
    return lines


def _comparison_rows(summary, phase, split, *, window="full", metric="MAPE", macro=False, control=None):
    if split == "test" and summary.get("target_evaluation_authorized") is not True:
        return []
    rows = []
    for row in summary.get("comparisons", []):
        if row.get("phase") != phase or row.get("split") != split or row.get("window") != window:
            continue
        if row.get("metric") != metric or str(row.get("seed")) != "seed_mean":
            continue
        if macro != (row.get("domain") == "DOMAIN_MACRO"):
            continue
        if control is not None and row.get("control") != control:
            continue
        rows.append(row)
    return rows


def _comparison_table(rows, *, simultaneous=False):
    fields = ["candidate", "control", "domain", "gain", "ci_low", "ci_high", "n_pairs"]
    labels = ["候选", "对照", "来源", "收益pp", "95%下限", "95%上限", "配对电池数"]
    if simultaneous:
        fields.extend(("family_two_97p5_ci_low", "family_two_97p5_ci_high"))
        labels.extend(("两项主比较97.5%下限", "两项主比较97.5%上限"))
    public = [dict(row, domain=_domain(row.get("domain"))) for row in rows]
    return _markdown_table(public, fields, labels)


def _domain_directions(summary, phase, control=None):
    control = control or ("R0" if phase == "P1" else "F0")
    rows = _comparison_rows(summary, phase, "test", control=control)
    positive, negative, neutral, missing = [], [], [], []
    for row in rows:
        gain = _number(row.get("gain"))
        text = f"{_domain(row.get('domain'))}为{_cell(gain)}pp"
        if gain is None:
            missing.append(text)
        elif gain > 0:
            positive.append(text)
        elif gain < 0:
            negative.append(text)
        else:
            neutral.append(text)
    lines = []
    for label, values in (("正向来源", positive), ("负向来源", negative), ("零差来源", neutral), ("支持未知", missing)):
        lines.extend(["**" + label + "**", "", "、".join(values) + "。" if values else "当前提供表中无该类来源记录。", ""])
    return lines


def _near_far(same_cells, phase):
    selected = [row for row in same_cells if row.get("phase") == phase]
    rows = [dict(row, domain=_domain(row.get("domain"))) for row in selected]
    fields = ("candidate", "control", "domain", "cells", "near_MAE_gain", "tail_MAE_gain",
              "both_improved", "near_cost_tail_gain", "near_gain_tail_cost", "both_worse", "neutral_cells", "status")
    labels = ("候选", "对照", "来源", "共同支持电池", "近端MAE收益", "尾段MAE收益",
              "两端改善", "近端代价尾段收益", "近端收益尾段代价", "两端恶化", "至少一端零差", "支持状态")
    return _markdown_table(rows, fields, labels)


def _decision(summary, key):
    decision = summary.get("decisions", {}).get(key, {})
    lines = ["状态为" + _cell(decision.get("status")) + "。", "", _cell(decision.get("decision")), "",
             "输入决策状态记录均值方向，条件区间、来源重复性和物理识别条件分别检查。", ""]
    for field, label in (("positive", "原汇总的区间与支持记录"), ("negative", "原汇总的较弱来源，保留原始符号"), ("unknown", "未排除解释")):
        values = decision.get(field, [])
        lines.extend(["**" + label + "**", ""])
        lines.extend(["- " + _cell(value) for value in values] if values else ["待提供相应实际证据。"])
        lines.append("")
    lines.extend([_markdown_table(decision.get("entry_conditions", []), ("name", "status", "evidence"),
                                  ("进入条件", "状态", "证据")), ""])
    return lines


def _physical_boundary():
    return [
        "## 物理解释边界", "",
        "physical_claim_blocked保持成立。真实时间、SOC、独立电化学状态和全队列传感器校准缺少闭合证据。选择核变化、梯度、正状态或低预测误差均无法单独补齐这些身份。", "",
        "P3的λ、k、d及观测增益属于有效记录坐标下的模型量。参数与状态坐标存在尺度自由度。任何真实SEI厚度、LLI/LAM或化学反应速率结论均需独立观测与可辨识条件。", "",
    ]


def _engineering(summary):
    values = summary.get("engineering_recovery", {})
    rows = [
        dict(item="初始化失败时成功更新", value=values.get("initialization_failure_successful_updates")),
        dict(item="登记完整初值归档数", value=values.get("archived_registered_initializations")),
        dict(item="实际加载登记完整初值的成功训练数", value=values.get("successful_fits_restoring_registered_full_state")),
        dict(item="原始selected source认证模型数", value=values.get("reused_selected_models")),
        dict(item="source query最大绝对差", value=values.get("max_source_query_abs_diff")),
    ]
    lines = ["## 工程失败、恢复与原始控制复用", "", _markdown_table(rows, ("item", "value"), ("项目", "实际回执字段")), ""]
    if not values:
        lines.extend(["当前summary没有engineering_recovery字段。初始化失败0更新、登记39份完整初值归档及30原selected source query差0需要由对应恢复与认证回执补入，当前模板未将这些待核字段写为完成值。", ""])
    else:
        lines.extend(["上述失败与恢复记录属于执行历史。恢复归档与新增完成训练分别记账，原始selected只按source身份认证。目标误差没有参与初始化、恢复或checkpoint挑选。", ""])
    return lines


def _p1(summary, p2, same_cells):
    lines = _header("P1 可观测VIQ特征及职责路由结果", summary, p2)
    arm_definitions = [
        dict(arm="R0", definition="原SR111，未增加48维支路"),
        dict(arm="R1", definition="全部摘要和两视图作普通融合，内容与选择共享融合表示"),
        dict(arm="R2", definition="绝对摘要进入内容，相对变化/innovation/质量共同调制选择输入"),
        dict(arm="R3", definition="全部摘要参与FiLM内容调制，选择继续读取该内容表示"),
        dict(arm="R4", definition="内容使用绝对摘要，相对变化/innovation/质量分别分配到Δ/B/C"),
        dict(arm="N1/N2", definition="R2固定输入负对照，替换规则与兼容支持沿用执行锁"),
    ]
    lines.extend(["## 固定比较对象", "",
                  _markdown_table(arm_definitions, ("arm", "definition"), ("配置", "定义")), ""])
    lines.extend(["## 四源域开发的全部配置", "", _source_all_arms(summary, "P1"), "",
                  "source均值为四个固定inner域等权MAPE，每个单元按电池平均。R0、R1–R4与N1/N2均保留。其他指标和窗口见完整风险表。", "",
                  "N1在各train、validation和inner输入包内部按来源及支持进行记录级错配，同一受体在不同记录可使用不同donor。该负对照涉及多电池前缀访问，破坏对应关系后的风险只在这个访问范围内解释。R2主模型沿用本电池输入。N2从source-train经验边缘分布抽样并保留受体可用性指示，完整联合分布等价仍缺证据。", "",
                  "## Source GO/NO_GO记录", "", _gate_table(summary, "P1"), "",
                  "这些条件只控制结论措辞，全部已授权训练按锁继续。源均值改善与至少3个上下文不恶化属于方向性标准。", ""])
    lines.extend(_routing_evidence(summary))
    lines.extend([
                  "## 十域确认的主要均值与逐域结果", "", _risk_table(summary, "P1", "test"), "",
                  "## 三个拟合种子的域等权结果", "", _risk_table(summary, "P1", "test", per_seed=True), "",
                  "只有R0和R2出现在本轮P1十域确认。R1/R3/R4/N1/N2的十域三种子结论尚无本轮确认。全部domain×seed交叉表保存在完整风险CSV。", "",
                  "## 主要比较的条件区间", "",
                  _comparison_table(_comparison_rows(summary, "P1", "test", macro=True, control="R0"), simultaneous=True), "",
                  "两项主要确认比较统一提供Bonferroni条件97.5%区间。区间以固定域内配对电池重采样并先平均同电池已拟合种子风险，不覆盖完整训练随机性、历史搜索与未知新来源。", "",
                  _comparison_table(_comparison_rows(summary, "P1", "test", control="R0")), ""])
    lines.extend(_domain_directions(summary, "P1"))
    lines.extend(["## 同电池近端与尾段交换", "", _near_far(same_cells, "P1"), "",
                  "近端与尾段在同一电池共同合法支持上配对。无共同支持保留缺失。native MAE差保留原方向，不能用完整曲线均值覆盖近端代价。", "",
                  "## R2研究进入条件", ""])
    lines.extend(_decision(summary, "P1_R2"))
    lines.extend(["## 参数与信息归因", "",
                  "48维是同VIQ的确定性重表达。R0源码登记100,525个名义参数，R1–R4及两个输入负对照登记111,789个。名义参数数目相同仍可能有不同输入支持、活跃列和标量梯度。当前汇总没有逐参数有效梯度数量，不能宣称有效容量完全匹配。", ""])
    lines.extend(_physical_boundary())
    lines.extend(_links())
    return "\n".join(lines)


def _p2(summary, p2):
    lines = _header("P2 真实选择算子与固定权重机制诊断", summary, p2)
    counts = (
        ("status", "P2实际状态"), ("expected_models", "登记模型数"),
        ("completed_models", "实际完成模型数"), ("failed_models", "失败模型数"),
        ("gradient_failures", "累计梯度诊断失败"), ("target_array_reads", "目标数组读取"),
        ("optimizer_updates", "新增优化更新"),
    )
    lines.extend(["## 实际完成范围", "",
                  _markdown_table([dict(item=label, value=p2.get(key)) for key, label in counts], ("item", "value"), ("项目", "P2_COMPLETE实际字段")), ""])
    per_arm = Counter(record.get("unit", {}).get("arm") for record in p2.get("units", []))
    lines.extend([_markdown_table([dict(arm=arm, completed=value) for arm, value in sorted(per_arm.items(), key=lambda item: str(item[0])) if arm],
                                  ("arm", "completed"), ("开发模型", "完成checkpoint数")), "",
                  "诊断对象为R0–R4在四个source-validation上下文的已选权重。选择子集、记录位置和干预规则由原锁决定。P2没有重新训练模型，也不在target实施额外干预。", "",
                  "## 行为与预测收益的对应分析", ""])
    behavior = p2.get("behavior_gain_analysis", {})
    lines.extend([_markdown_table([dict(item="配对行为收益行", value=behavior.get("paired_rows")),
                                  dict(item="描述性关联分析数", value=behavior.get("descriptive_analyses"))],
                                 ("item", "value"), ("项目", "实际字段")), "",
                  "关联解释同时考虑每个context的符号、支持数及配对预测收益。下表仅按summary实际提供的干预、兼容率、风险变化和描述性关联字段列出，缺项保持待提供。", "",
                  "全部已登记的正向、负向及无支持结果应以原聚合回执为准。固定权重替换可能产生分布外输入，干预敏感性用于刻画模型计算依赖。", "",
                  "- [行为与收益关联聚合](" + RESULTS_LINK + "P2_BEHAVIOR_GAIN_ASSOCIATIONS.json)",
                  "- [P2完成回执](" + RESULTS_LINK + "P2_COMPLETE.json)", "",
                  "## 真实算子与梯度的可写范围", "",
                  "实际Δ、B、C与15×15局部核对应SSD线性混合。Δ同时影响衰减和写入，B对应状态写入，C对应线性状态读出。D skip、z门、归一化和残差还参与完整block输出。核含有符号，概率解释缺少依据。", "",
                  "None梯度、非有限梯度与连接但为零的梯度分别保留。逐模型诊断登记前4、次4及重复前4的批次，下表按实际输入保留重复性状态。名义参数来自源码登记，各路径的非零标量数和有效梯度容量仍需对应切片回执。", "",
                  "Mamba-2提供结构化状态空间与序列混合的算子依据。参数或状态数值的电化学身份仍需本任务之外的独立认证。[Mamba-2论文](https://proceedings.mlr.press/v235/dao24a.html)、[固定官方实现](https://github.com/state-spaces/mamba/blob/v2.2.6/mamba_ssm/modules/mamba2.py)", "",
                  "## Source方向与机制准入", "", _gate_table(summary, "P1"), "",
                  "源域预测方向、operator干预和描述性关联共同构成本轮证据。R2对R0的整体增量需与R2对普通融合R1的增量区分。四个上下文及同一开发种子的诊断覆盖有限，独立物理状态标签和跨种子机制复核继续作为未完成条件。GO/NO_GO仅记录。", ""])
    evidence = summary.get("mechanism_evidence", {})
    lines.extend(["## 全部固定干预与兼容支持", "",
                  _markdown_table(evidence.get("interventions", []),
                    ("context", "arm", "intervention", "diagnosable_cells", "unpaired_cells", "compatible_fraction", "source_future_MAPE_change", "kernel_absolute_change", "retention_absolute_change"),
                    ("上下文", "模型", "干预", "兼容电池", "无法配对", "兼容比例", "MAPE变化", "核绝对变化", "衰减绝对变化")), "",
                  "## 算子变化与预测收益的全部关联", "",
                  _markdown_table(evidence.get("behavior_gain_associations", []),
                    ("context", "control", "candidate", "operator", "status", "coefficient", "rows", "positive_gain_cells", "negative_gain_cells"),
                    ("上下文", "对照", "候选", "算子", "可定义状态", "系数", "支持行", "收益正电池", "收益负电池")), "",
                  "## 固定梯度批次的重复性", "",
                  _markdown_table(evidence.get("gradient_repeatability", []),
                    ("context", "arm", "gradient_failures", "repeated_gradient_bitwise_equal"),
                    ("上下文", "模型", "诊断失败数", "重复梯度逐位一致")), ""])
    lines.extend(_physical_boundary())
    lines.extend(_links())
    return "\n".join(lines)


def _p3(summary, p2, same_cells):
    lines = _header("P3 有效记录坐标动力学对照", summary, p2)
    candidate = summary.get("decisions", {}).get("P3_candidate", {}).get("candidate")
    lines.extend(["## 全部source开发配置", "", _source_all_arms(summary, "P3"), "",
                  "F0精确复用R2原Flow路径，无新增训练。F1–F5登记于四个source-internal上下文开发。十域确认候选为" + _cell(candidate) + "，按封存source-only均值排序选择，target没有参与候选挑选。", "",
                  "## Source GO/NO_GO记录", "", _gate_table(summary, "P3"), "",
                  "候选按既定source排序完成确认，效果门控只记录。进入十域确认不代表正向效果、物理身份或先进机制已经成立。", "",
                  "## 十域确认均值与逐域结果", "", _risk_table(summary, "P3", "test"), "",
                  "## 逐种子的域等权结果", "", _risk_table(summary, "P3", "test", per_seed=True), "",
                  "## 主要条件比较", "",
                  _comparison_table(_comparison_rows(summary, "P3", "test", macro=True, control="F0"), simultaneous=True), "",
                  _comparison_table(_comparison_rows(summary, "P3", "test", control="F0")), ""])
    lines.extend(["## 已固定函数族的表达边界", "",
                  "F0是R2原解析Flow控制。F1保持同一前向并加入登记的软单调损失。F2改用正系数平方根增长混合，F3在该族上加入有界残差，F4加入观测历史状态反馈，F5以普通融合编码器使用同一平方根头。", "",
                  "对固定前缀，F2、F4和F5的每个模式满足δd_j(τ)=√(u_j²+2k_jτ)−u_j，u_j、k_j及观测系数为正且随未来query保持固定。累计变化是凹函数，正系数混合得到非增且凸的native SOH预测，表达重点为减缓型下降。加速膝点和容量恢复的适用范围需保留限制。", "",
                  "F4在已观察前缀中累计由代理特征生成的状态，并反馈到选择输入。对固定前缀，它仍使用上述未来平方根族。", "",
                  "正状态约束作用于有效累计量。native SOH的非负下界仍缺结构保证，平方根累计量随远期坐标增长可超过预测anchor。固定查询上的负值、超1及非单调边数逐单元记录在[范围与单调性统计](" + RESULTS_LINK + "NONMONOTONICITY.csv)。超1仅表示归一化水平，需结合原观测恢复和标定定义解释。", "",
                  "F3增加原先登记的有界残差，允许部分恢复和曲率补偿。任意时间依赖的正速度网络尚待单独验证，因此本轮结果的适用范围限定为已实现的平方根族、损失控制及残差/耦合对照。", "",
                  "原SR111控制与所选P3候选的对比属于描述性实用价值比较，主要机制比较仍为候选对F0。", "",
                  "## 相对原SR111的描述性实用比较", "",
                  _comparison_table(_comparison_rows(summary, "P3", "test", macro=True, control="R0")), "",
                  _comparison_table(_comparison_rows(summary, "P3", "test", control="R0")), "",
                  "该描述性比较独立标识为R0控制，不计入R2对R0与P3候选对F0两项主要确认的家族解释。", ""])
    lines.extend(_domain_directions(summary, "P3"))
    lines.extend(["## 同电池近远端代价", "", _near_far(same_cells, "P3"), "",
                  "支持集按同电池共同近端/尾段保留，native MAE差值方向与全程MAPE同时报告。缺少尾段支持的来源没有强行外推配对结果。", "",
                  "## 源域结构比较的边界", "",
                  _comparison_table(_comparison_rows(summary, "P3", "inner", macro=True)), "",
                  "本轮十域三种子确认只包含F0和一个source-selected候选。其余F配置的结构结论保留四源域开发范围，不能将所选候选的十域成绩转移给整个候选族。", "",
                  "## 固定实现的名义参数登记", ""])
    rows = [dict(arm=arm, nominal=NOMINAL_PARAMETERS[arm]) for arm in ("F0", "F1", "F2", "F3", "F4", "F5")]
    lines.extend([_markdown_table(rows, ("arm", "nominal"), ("模型", "源码登记名义参数")), "",
                  "F3残差与F4历史反馈引入真实可学习容量。参数量差与其功能一起进入解释。当前输入没有各标量的有效梯度占比，名义总数无法代替有效容量。", "",
                  "## 候选进入条件", ""])
    lines.extend(_decision(summary, "P3_candidate"))
    lines.extend(["## 先验迁移与观测条件", "",
                  "正状态、受限增长或解析解映射是可检验的预测归纳偏置。原电池PINN/UDE研究具有各自特征、SOC、温度或日程条件，本轮VIQ-only整轨迹外推需保持独立任务身份。直接解映射已有方法先例。[PINN4SOH原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11109204/)、[UDE原文](https://doi.org/10.1016/j.apenergy.2024.125221)、[Neural Flows原文](https://proceedings.neurips.cc/paper/2021/hash/b21f9f98829dea9a48fd8aaddc1f159d-Abstract.html)", ""])
    lines.extend(_physical_boundary())
    lines.extend(_links())
    return "\n".join(lines)


def _research(summary, p2, same_cells):
    lines = _header("本轮研究决定与证据边界", summary, p2)
    lines.extend(["## 实际执行总账", "", _actual_counts(summary), ""])
    lines.extend(_engineering(summary))
    lines.extend(_routing_evidence(summary))
    lines.extend(["## 两项主要确认结果", ""])
    for phase in ("P1", "P3"):
        control = "R0" if phase == "P1" else "F0"
        lines.extend(["### " + phase, "",
                      _comparison_table(_comparison_rows(summary, phase, "test", macro=True, control=control), simultaneous=True), ""])
        lines.extend(_domain_directions(summary, phase))
        lines.extend([_near_far(same_cells, phase), ""])
    lines.extend(["## P1 R2进入决定", ""])
    lines.extend(_decision(summary, "P1_R2"))
    lines.extend(["## P3候选进入决定", ""])
    lines.extend(_decision(summary, "P3_candidate"))
    lines.extend(["## 优势", ""])
    lines.extend(["- " + _cell(value) for value in summary.get("advantages", [])] or ["待提供实际优势证据。"])
    lines.extend(["", "## 风险与代价", ""])
    lines.extend(["- " + _cell(value) for value in summary.get("risks_and_costs", [])] or ["待提供实际风险与成本证据。"])
    lines.extend(["", "## 尚未排除的解释", ""])
    lines.extend(["- " + _cell(value) for value in summary.get("limitations", [])] or ["待提供本轮限制。"])
    lines.extend(["", "## 置信度", ""])
    confidence = summary.get("confidence", {})
    labels = {"engineering": "工程与独立复算", "prediction": "预测效应", "electrochemical_state_identification": "电化学状态识别"}
    lines.extend([_markdown_table([dict(scope=label, evidence=confidence.get(key)) for key, label in labels.items()],
                                  ("scope", "evidence"), ("范围", "输入汇总的置信度条件")), "",
                  "配对bootstrap区间以固定已暴露来源与已拟合种子为条件。均值正向、区间完全正向、来源稳定性和物理识别是各自独立的证据项，当前报告保持各项原状态。", ""])
    lines.extend(_physical_boundary())
    lines.extend(_links())
    return "\n".join(lines)


def write_reports(summary, p2, report_dir, same_cells):
    """Write four section reports without extending the experiment or its claims."""
    if not isinstance(summary, dict) or not isinstance(p2, dict) or not isinstance(same_cells, list):
        raise TypeError("SUMMARY_P2_OBJECTS_AND_AGGREGATE_SAME_CELLS_LIST_REQUIRED")
    if summary.get("target_evaluation_authorized") is not True:
        same_cells = []
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "P1_RESULTS.md": _p1(summary, p2, same_cells),
        "P2_MECHANISM.md": _p2(summary, p2),
        "P3_DYNAMICS.md": _p3(summary, p2, same_cells),
        "RESEARCH_DECISION.md": _research(summary, p2, same_cells),
    }
    files = []
    for filename, text in payloads.items():
        path = report_dir / filename
        path.write_text(text.rstrip() + "\n", encoding="utf-8")
        files.append(dict(name=filename, bytes=path.stat().st_size,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(status=_task_status(summary, p2), reports=files,
                new_training_updates=0, additional_label_reads=0,
                physical_claim_blocked=True, missing_evidence_not_imputed=True)
