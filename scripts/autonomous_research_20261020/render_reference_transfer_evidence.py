"""Format completed public reference-transfer evidence; never calculate risk.

Only FINALIZATION_DONE, hash-bound RESULTS and GATE_DECISION are read. This
is a report formatter, not another scorer, gate, training run, or mechanism
diagnostic. Importing it performs no filesystem access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from numbers import Real
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "results/autonomous_research_20261020/reference_transfer_v1"
REPORT = ROOT / "report/autonomous_research_20261020/reference_transfer_v1"
GROUPS = ("H", "H_STRONG", "HM", "HMR", "RIDGE")
PAIRS = ("HMR_vs_HM", "HM_vs_H", "HMR_vs_H", "HMR_vs_H_STRONG", "HMR_vs_RIDGE")
WINDOWS = ("full", "near_100_150", "100_200", "100_300", "100_500", "500_5000",
           "tau50", "tau100", "tau200", "tau400")
METRICS = (("mae", "MAE"), ("rmse", "RMSE"), ("mape", "MAPE(%)"),
           ("bias", "有符号偏差"), ("mse", "MSE"), ("level_mse", "水平MSE"),
           ("residual_mse", "残余MSE"), ("cross_term", "交叉项"),
           ("negative_prediction_fraction", "负预测比例"))
GATE_LABELS = {
    "registered_all_group_seed_cell_support_paired": "登记臂、种子、ID和支持配对",
    "full_and_near_nonempty_in_every_fold_group_seed": "每折每臂每种子的full和near均非空",
    "HMR_vs_HM_full_relative_MAE_gain_at_least_3pct": "HMR对HM全程MAE改善至少3%",
    "both_seed_overall_full_MAE_gain_positive_vs_HM": "两种子各自总体HMR优于HM",
    "at_least_3_of_4_tasks_positive_vs_HM": "至少3/4任务方向正",
    "at_least_6_of_10_distinct_domains_positive_vs_HM": "至少6/10不同域方向正",
    "seed_mean_battery_improvement_fraction_at_least_055_vs_HM": "先平均种子风险的电池改善比例至少.55",
    "HMR_full_MAE_strictly_beats_H": "全程MAE严格胜H",
    "HMR_full_MAE_strictly_beats_H_STRONG": "全程MAE严格胜H_STRONG",
    "HMR_full_MAE_strictly_beats_RIDGE": "全程MAE严格胜selected H-Ridge",
    "near_MAE_at_most_5pct_harm_vs_HM": "near对HM最多5%恶化",
    "near_MAE_at_most_5pct_harm_vs_H_STRONG": "near对H_STRONG最多5%恶化",
    "near_MAE_at_most_5pct_harm_vs_RIDGE": "near对selected H-Ridge最多5%恶化",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, *, fraction=False, signed=False):
    if value is None:
        return "NA"
    _require(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value),
             "FINITE_PUBLIC_NUMBER_OR_NONE_REQUIRED")
    if fraction:
        return format(value, "+.6%" if signed else ".6%")
    return format(value, ".9f")


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _table(headers, rows):
    return ["|" + "|".join(map(_cell, headers)) + "|",
            "|" + "|".join("---" for _ in headers) + "|"] + [
            "|" + "|".join(map(_cell, row)) + "|" for row in rows]


def _support(risk):
    return (f"电池出现{risk['supported_battery_occurrences']}/{risk['cohort_battery_occurrences']}；"
            f"独特电池{risk['distinct_supported_batteries']}；"
            f"折{risk['folds_supported']}/{risk['folds_expected']}；"
            f"点{risk['points_without_seed_duplication']}")


def _paired(comparison):
    value = comparison["paired_seed_mean"]
    return [_number(value["fraction_task_fold_equal"], fraction=True),
            f"{value['improved_battery_occurrences']}/{value['paired_battery_occurrences']}",
            f"{value['folds_supported']}/{value['folds_expected']}"]


def render(result, gate=None, *, evidence_hashes=None):
    """Pure formatting of stored fields; no recomputed metric or gate."""
    gate = result["gate"] if gate is None else gate
    _require(gate == result["gate"], "RESULT_GATE_DISAGREEMENT")
    _require(gate["decision"] in ("PASS_STATIC_REFERENCE_TRANSFER", "STOP_STATIC_REFERENCE_TRANSFER"),
             "UNREGISTERED_STORED_DECISION")
    accounting, support = result["accounting"], result["support"]
    text = ["# 静态参考整域迁移：中文证据补充", "",
        f"**已存判定：{gate['decision']}。** 本文仅格式化公开聚合，不重算风险、CI或门槛，不替代原主报告与复算回执。", "",
        "## 执行与信息边界", "",
        f"正式模型拟合{accounting['formal_model_fits']}次：神经{accounting['neural_fits']}次、Ridge参数拟合{accounting['ridge_fits']}次（32个五值网格）。"
        f"评分记录{support['total_records']}份，其中神经{support['neural_records']}份、selected Ridge {support['selected_ridge_records']}份；"
        "后者不是Ridge实际拟合次数。",
        f"正式epoch {accounting['formal_epochs']}，optimizer更新{accounting['optimizer_updates']}；"
        f"调试更新{accounting['debug_optimizer_updates']}、合成更新{accounting['synthetic_optimizer_updates']}。"
        f"最终失败单元{accounting['failed_units']}、未启动{accounting['unstarted_units']}、fit重试{accounting['fit_retries']}。",
        f"历史Windows I/O中断{accounting['historical_IO_interruptions']}次，登记同一fit工程续段{accounting['engineering_continuations']}次，"
        f"optimizer更新重放{accounting['replayed_optimizer_updates']}次；不能把最终完成解释成从未中断。"
        "前29轮累计梯度证据未保存，续段覆盖是全程下界；未实测未中断反事实轨迹逐位一致。", "",
        "输入为同电池前100条提供记录的容量历史、支持摘要及早期VIQ参考。C标签是提供运行容量比例代理，非统一RPT SOH或不可逆损伤真值。"
        "管理域/ID不进forward；本轮仅source内部整域留出，重复任务和历史开发曝光保留，inner与最终outer均未评估。", "",
        "## 全组full与near九指标", "",
        "MAE、RMSE、有符号偏差均为真实C比例单位；MAPE已经是百分数。MSE及分量为比例平方，负预测比例仅作百分数展示。"
        "宏RMSE是电池RMSE按登记层级平均，不是宏MSE开方。水平分量使用各电池全程bias；窗口残余与cross-term必须一起解释，不能当独立窗口形状。", ""]
    for window, label in (("full", "full [100,5000)"), ("near_100_150", "near [100,150)")):
        text += [f"### {label}", ""]
        rows = []
        for group in GROUPS:
            item = result["overall"][group][window]
            rows.append([group] + [_number(item[key], fraction=key == "negative_prediction_fraction")
                                   for key, _ in METRICS] + [_support(item)])
        text += _table(["组"] + [label for _, label in METRICS] + ["已存支持（不复制种子）"], rows) + [""]

    text += ["## 五个固定比较", "",
        "相对收益直接展示已存relative_mae_gain，正号有利、负号不利。改善比例先在同折/电池平均两种子MAE，再取严格改善指示，按任务/折等权。"
        "改善出现次数/配对次数仅是描述计数，不能用其比值替代加权改善比例；RIDGE始终只有一份selected风险。", ""]
    for window in ("full", "near_100_150"):
        rows = []
        for pair in PAIRS:
            item = result["comparisons"][pair]["overall"][window]
            rows.append([pair, _number(item["control_mae"]), _number(item["candidate_mae"]),
                         _number(item["relative_mae_gain"], fraction=True, signed=True), *_paired(item)])
        text += [f"### {window}", ""] + _table(
            ["比较", "对照MAE", "候选MAE", "已存相对收益", "加权电池改善比例", "改善/配对出现次数", "支持折"], rows) + [""]

    text += ["## 任务、域和种子：full / near MAE", "",
        "下表每格为full / near MAE，未跨组挑最佳值。任务、域重复出现不构成独立重复实验；域方向已先平均重复任务及种子风险。", ""]
    for scope, label in (("by_task", "四任务"), ("by_domain", "十个不同source域")):
        rows = []
        for key, groups in result[scope].items():
            rows.append([key] + [f"{_number(groups[g]['full']['mae'])} / {_number(groups[g]['near_100_150']['mae'])}"
                                 for g in GROUPS] + [_support(groups["HMR"]["full"]),
                                                    _support(groups["HMR"]["near_100_150"])])
        text += [f"### {label}", ""] + _table(["范围"] + list(GROUPS) + ["HMR full支持", "HMR near支持"], rows) + [""]
    seed_rows = []
    for seed in ("42", "3407"):
        seed_rows.append([seed] + [f"{_number(result['by_seed'][g][seed]['full']['mae'])} / "
            f"{_number(result['by_seed'][g][seed]['near_100_150']['mae'])}" for g in GROUPS if g != "RIDGE"])
    text += ["### 两个神经种子", ""] + _table(["seed", "H", "H_STRONG", "HM", "HMR"], seed_rows)
    ridge = result["by_seed"]["RIDGE"]["NONE"]
    text += ["", f"RIDGE无seed，仅NONE一份：full / near MAE = {_number(ridge['full']['mae'])} / "
             f"{_number(ridge['near_100_150']['mae'])}；不复制进两种子样本量。", ""]

    text += ["## HMR对HM：原十个窗口", "",
        "τ是记录偏移，τ50/100/200/400使用99+τ单点；不同τ按各自实际支持评分，不能称为已核实物理循环间隔。"
        "无支持显示NA，不以单点代替near门槛，也不把不同支持队列的均值变化直接归为时距效应。", ""]
    rows = []
    for window in WINDOWS:
        item = result["comparisons"]["HMR_vs_HM"]["overall"][window]
        rows.append([window, _number(item["control_mae"]), _number(item["candidate_mae"]),
            _number(item["relative_mae_gain"], fraction=True, signed=True), *_paired(item),
            result["overall"]["HMR"][window]["points_without_seed_duplication"]])
    text += _table(["窗口", "HM MAE", "HMR MAE", "已存相对收益", "加权电池改善比例", "改善/配对出现次数", "支持折", "支持点"], rows) + [""]

    text += ["## 原gate逐项判定", "",
        f"已存all_checks_pass = {gate['all_checks_pass']}；有利任务{gate['favorable_tasks']}/{gate['registered_tasks']}，"
        f"有利不同域{gate['favorable_distinct_domains']}/{gate['registered_distinct_domains']}。以下全部抄录原布尔判定，不重新执行阈值比较。", ""]
    text += _table(["登记条件", "原判定", "原字段"], [
        [GATE_LABELS.get(key, key), "通过" if passed else "未通过／反例", key]
        for key, passed in gate["checks"].items()]) + [""]
    main = result["comparisons"]["HMR_vs_HM"]["overall"]["full"]
    text += ["## 可以写与不能写", "",
        f"主比较HMR对HM的已存全程MAE相对收益为{_number(main['relative_mae_gain'], fraction=True, signed=True)}。"
        "它针对给定H和观测支持M后当前静态参考表达的条件预测角色；强H/H_STRONG/RIDGE和near约束则审查整个构造是否值得晋级，两层问题不能互相替代。"]
    if gate["decision"] == "PASS_STATIC_REFERENCE_TRANSFER":
        text.append("PASS只支持这一表示和函数类在历史已暴露source内部的迁移候选资格，可以据此讨论下一步具体问题；不等于已找到新的退化机制、因果状态或达到CCF B/A水平。")
    else:
        text.append("STOP表示当前构造未共同满足登记条件；应保留上表各项反例。整体gate失败不能直接推出RAW无条件增量，也不能用某个通过项目撤回整体STOP或救援旧动态RAW/observer结论。")
    text += ["同图同初值并不等于相同有效容量：禁用槽、fit常数列、活跃权重和优化条件仍不同。"
        "H_STRONG和Ridge减少弱SOH-only对照问题，但仍未把协议/来源指纹与个体退化线索完全分开。平均有符号偏差也不能替代逐电池水平MSE。",
        "优势是折内统计、强直接函数参考、完整预测屏障以及均值/覆盖率/近端风险共同约束。"
        "风险是C代理标签、重复任务、粗来源域、小域和历史曝光；没有独立outer泛化或新网络创新证据。"
        "本格式化步骤只保证展示现有字段，不增加数值或机制证据；后续本轮停止，不自动追加seed、损失、矩阵、微调或外部评估。", ""]
    if evidence_hashes:
        text += ["## 本补充报告读取的公开证据", ""]
        text += _table(["公开文件", "SHA256"], [[name, digest] for name, digest in evidence_hashes.items()]) + [""]
    return "\n".join(text)


def write_summary(*, public_root=PUBLIC, report_root=REPORT):
    """Only COMPLETE and hash-bound public JSON; exclusively create one MD."""
    public_root, report_root = Path(public_root), Path(report_root)
    output = report_root / "EVIDENCE_SUMMARY_ZH.md"
    _require(not output.exists(), "DO_NOT_OVERWRITE_EVIDENCE_SUMMARY")
    done_bytes = (public_root / "FINALIZATION_DONE.json").read_bytes()
    done = json.loads(done_bytes.decode("utf-8"))
    _require(done.get("status") == "COMPLETE", "COMPLETE_FINALIZATION_REQUIRED")
    hashes = {"FINALIZATION_DONE.json": hashlib.sha256(done_bytes).hexdigest()}
    values = {}
    for name in ("RESULTS.json", "GATE_DECISION.json"):
        raw = (public_root / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        _require(done["output_sha256"][name] == digest, "BOUND_PUBLIC_RESULT_CHANGED")
        hashes[name] = digest
        values[name] = json.loads(raw.decode("utf-8"))
    result, gate = values["RESULTS.json"], values["GATE_DECISION.json"]
    _require(isinstance(done.get("lock_sha256"), str) and done["lock_sha256"] and
             done["lock_sha256"] == result.get("lock_sha256") and
             done.get("decision") == gate.get("decision") and result["gate"] == gate,
             "FINALIZATION_IDENTITY_OR_GATE_CHANGED")
    _require(done["accounting"] == result["accounting"], "FINALIZATION_ACCOUNTING_CHANGED")
    content = render(result, gate, evidence_hashes=hashes)
    report_root.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    return {"status": "RENDERED_PUBLIC_EVIDENCE_ONLY", "report_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "input_sha256": hashes, "risk_recalculations": 0, "gate_recalculations": 0,
            "model_fits": 0, "model_forwards": 0, "optimizer_updates": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render",))
    parser.parse_args()
    receipt = write_summary()
    print(json.dumps({"status": receipt["status"], "report_sha256": receipt["report_sha256"]}))
