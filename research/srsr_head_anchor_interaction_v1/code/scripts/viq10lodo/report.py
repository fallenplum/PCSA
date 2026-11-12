"""Final preregistered ten-domain comparison. Run after all100 evaluations."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from . import common as c
from . import independent_review as independent


RISKS = ("MAPE", "MAE", "RMSE")
CANDIDATE = "SR-111"
BASELINES = ("Vanilla-Mamba2-Flow", "BatteryMFormer-VIQ", "IC2ML-VIQ", "CPTransformer-VIQ")


def seed_average(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["arm"], row["fold"], row["battery_id"],
                row["window"], row["support_group"])].append(row)
    result = []
    for key, values in groups.items():
        if len(values) != 2 or {int(row["seed"]) for row in values} != set(c.SEEDS):
            raise ValueError("PAIRED_TWO_SEEDS_REQUIRED")
        if values[0]["points"] != values[1]["points"]:
            raise ValueError("SEED_SCORING_SUPPORT_CHANGED")
        row = {name: values[0][name] for name in
               ("arm", "fold", "battery_id", "window", "support_group", "points")}
        row.update(seed="paired_mean", **{
            risk: float(np.mean([value[risk] for value in values]))
            for risk in (*RISKS, "signed_bias", "level_MSE", "centered_MSE")})
        result.append(row)
    return result


def summarize(rows):
    """Cell risks are first seed-averaged outside this function."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["arm"], str(row["seed"]), row["window"], row["support_group"])].append(row)
    output = []
    for (arm, seed, window, support), values in sorted(groups.items()):
        domains = {}
        for fold in c.FOLDS:
            cells = [row for row in values if row["fold"] == fold]
            if cells:
                domains[fold] = dict(
                    cells=len(cells), points=sum(row["points"] for row in cells),
                    **{risk: float(np.mean([row[risk] for row in cells]))
                       for risk in (*RISKS, "signed_bias", "level_MSE", "centered_MSE")})
            else:
                domains[fold] = dict(cells=0, points=0, **{risk: None for risk in
                    (*RISKS, "signed_bias", "level_MSE", "centered_MSE")})
        included = [value for value in domains.values() if value["cells"]]
        output.append(dict(
            arm=arm, seed=seed, window=window, support_group=support,
            domain_count=len(included), cells=len(values), points=sum(row["points"] for row in values),
            domains=domains,
            domain_equal={risk: float(np.mean([value[risk] for value in included])) if included else None
                          for risk in (*RISKS, "signed_bias", "level_MSE", "centered_MSE")},
            battery_equal={risk: float(np.mean([row[risk] for row in values])) if values else None
                           for risk in (*RISKS, "signed_bias", "level_MSE", "centered_MSE")},
        ))
    return output


def paired_bootstrap(averaged, *, repeats=10000, seed=20261107):
    """Four fixed comparisons share domain-stratified paired battery resampling."""
    groups = defaultdict(dict)
    for row in averaged:
        if row["window"] == "full" and row["support_group"] == "all":
            groups[(row["fold"], row["battery_id"])][row["arm"]] = row
    by_domain = {}
    for fold in c.FOLDS:
        cells = [arms for (domain, _), arms in groups.items() if domain == fold]
        if not cells or any(set(arms) != set(c.ARMS) for arms in cells):
            raise ValueError("MATCHED_ALL_FIVE_MODELS_REQUIRED")
        by_domain[fold] = np.asarray([
            [arms[baseline][risk] - arms[CANDIDATE][risk]
             for baseline in BASELINES for risk in RISKS] for arms in cells], np.float64)
    rng = np.random.default_rng(seed)
    sampled = np.zeros((repeats, len(BASELINES) * len(RISKS)), np.float64)
    point = np.zeros(len(BASELINES) * len(RISKS), np.float64)
    for fold in c.FOLDS:
        differences = by_domain[fold]
        indices = rng.integers(0, len(differences), size=(repeats, len(differences)))
        sampled += differences[indices].mean(1) / len(c.FOLDS)
        point += differences.mean(0) / len(c.FOLDS)
    rows = []
    for baseline_index, baseline in enumerate(BASELINES):
        risks = {}
        for risk_index, risk in enumerate(RISKS):
            index = baseline_index * len(RISKS) + risk_index
            risks[risk] = dict(
                baseline_minus_SR111=float(point[index]),
                interval95=np.quantile(sampled[:, index], [.025, .975]).tolist())
            if risk == "MAPE":
                risks[risk]["interval98_75_Bonferroni4"] = np.quantile(
                    sampled[:, index], [.00625, .99375]).tolist()
        rows.append(dict(baseline=baseline, candidate=CANDIDATE, risks=risks))
    return dict(
        repeats=repeats, seed=seed, resampling_unit="battery_within_fixed_domain",
        seed_handling="average_same_battery_two_fitted_seed_risks_before_resampling",
        primary_family="four_full_MAPE_baseline_minus_SR111_comparisons",
        correction="Bonferroni4, individual98.75percent intervals",
        interval_scope="conditional_on_fitted_models_and_ten_exposed_domains",
        comparisons=rows,
    )


def paired_improvements(averaged):
    groups = defaultdict(dict)
    for row in averaged:
        if row["support_group"] == "all":
            groups[(row["fold"], row["battery_id"], row["window"])][row["arm"]] = row
    private = []
    for (fold, battery, window), arms in groups.items():
        if set(arms) != set(c.ARMS):
            raise ValueError("PAIRED_CELL_MODEL_SUPPORT_CHANGED")
        for baseline in BASELINES:
            private.append(dict(
                fold=fold, battery_id=battery, window=window, baseline=baseline,
                **{risk + "_baseline_minus_SR111": arms[baseline][risk] - arms[CANDIDATE][risk]
                   for risk in RISKS}))
    public = []
    for baseline in BASELINES:
        for fold in (*c.FOLDS, "ALL_BATTERIES"):
            values = [row for row in private if row["baseline"] == baseline and row["window"] == "full"
                      and (fold == "ALL_BATTERIES" or row["fold"] == fold)]
            public.append(dict(
                baseline=baseline, fold=fold, cells=len(values),
                improved_MAPE=sum(row["MAPE_baseline_minus_SR111"] > 1e-12 for row in values),
                worsened_MAPE=sum(row["MAPE_baseline_minus_SR111"] < -1e-12 for row in values),
                tied_MAPE=sum(abs(row["MAPE_baseline_minus_SR111"]) <= 1e-12 for row in values),
                improved_fraction=float(np.mean([row["MAPE_baseline_minus_SR111"] > 1e-12 for row in values]))
                if values else None))
    return public, private


def near_far_tradeoffs(private_pairs):
    by_pair = defaultdict(dict)
    for row in private_pairs:
        if row["window"] in ("near", "tail"):
            by_pair[(row["baseline"], row["fold"], row["battery_id"])][row["window"]] = row
    public, private = [], []
    for (baseline, fold, battery), windows in by_pair.items():
        if set(windows) != {"near", "tail"}:
            continue
        near = windows["near"]["MAE_baseline_minus_SR111"]
        far = windows["tail"]["MAE_baseline_minus_SR111"]
        category = ("near_gain" if near > 1e-12 else "near_cost" if near < -1e-12 else "near_tie")
        category += "_" + ("far_gain" if far > 1e-12 else "far_cost" if far < -1e-12 else "far_tie")
        private.append(dict(baseline=baseline, fold=fold, battery_id=battery,
                            near_MAE_gain=near, tail_MAE_gain=far, category=category))
    for baseline in BASELINES:
        for fold in (*c.FOLDS, "ALL_BATTERIES"):
            cells = [row for row in private if row["baseline"] == baseline
                     and (fold == "ALL_BATTERIES" or row["fold"] == fold)]
            counts = {category: sum(row["category"] == category for row in cells)
                      for category in sorted({row["category"] for row in cells})}
            public.append(dict(
                baseline=baseline, fold=fold, paired_cells=len(cells), categories=counts,
                near_MAE_gain=float(np.mean([row["near_MAE_gain"] for row in cells])) if cells else None,
                tail_MAE_gain=float(np.mean([row["tail_MAE_gain"] for row in cells])) if cells else None))
    return public, private


def leave_one_domain(averaged):
    output = []
    for excluded in c.FOLDS:
        retained = [row for row in averaged if row["fold"] != excluded
                    and row["window"] == "full" and row["support_group"] == "all"]
        table = summarize(retained)
        risks = {row["arm"]: row["domain_equal"] for row in table}
        output.append(dict(
            excluded_domain=excluded, remaining_domains=9,
            risks=risks,
            comparisons={baseline: {
                risk: risks[baseline][risk] - risks[CANDIDATE][risk] for risk in RISKS}
                for baseline in BASELINES},
            interpretation="descriptive_sensitivity_only"))
    return output


def execution_costs(receipt_rows):
    rows = []
    for item in receipt_rows:
        unit = item["unit"]
        if unit["action"] == "new_train":
            fit_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
        else:
            fit_path = c.base_binding(unit)["fit_receipt_path"]
        fit = c.read(fit_path)
        if fit["status"] != "COMPLETE":
            raise ValueError("REPORT_FIT_INCOMPLETE")
        rows.append(dict(
            unit_name=unit["name"], arm=unit["arm"], fold=unit["fold"], seed=unit["seed"],
            reused=unit["action"] == "reuse", parameters=item["parameters"],
            successful_updates=fit.get("successful_updates", fit.get("optimizer_updates")),
            attempts=fit.get("attempts", fit.get("optimizer_attempts")),
            selected_update=fit["selected_update"], selected_epoch=fit.get("selected_epoch"),
            epochs_completed=fit.get("epochs_completed"),
            training_seconds=fit.get("training_seconds"), validation_seconds=fit.get("validation_seconds"),
            training_seconds_scope=fit.get("training_seconds_scope", "original_receipt_scope"),
            seconds_this_invocation=fit.get("seconds_this_invocation"),
            peak_gpu_allocated_bytes=fit.get("peak_gpu_allocated_bytes"),
            peak_gpu_reserved_bytes=fit.get("peak_gpu_reserved_bytes"),
            sample_presentations=fit.get("sample_presentations"),
            component_label_presentations=fit.get("component_label_presentations"),
            recovery_events=fit.get("recovery_events", fit.get("recovery")),
        ))
    return rows


def _format(value, digits=6):
    if value is None:
        return "—"
    if not math.isfinite(float(value)):
        raise ValueError("REPORT_NONFINITE_NUMBER")
    return f"{value:.{digits}f}"


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]])


def render(summary):
    table = summary["risk_tables"]
    main = {row["arm"]: row for row in table if row["seed"] == "paired_mean"
            and row["window"] == "full" and row["support_group"] == "all"}
    comparisons = summary["bootstrap"]["comparisons"]
    significant = sum(row["risks"]["MAPE"]["interval98_75_Bonferroni4"][0] > 0 for row in comparisons)
    positive = sum(row["risks"]["MAPE"]["baseline_minus_SR111"] > 0 for row in comparisons)
    adverse_rows = []
    for baseline in BASELINES:
        values = {fold: main[baseline]["domains"][fold]["MAPE"] - main[CANDIDATE]["domains"][fold]["MAPE"]
                  for fold in c.FOLDS}
        worst = min(values, key=values.get)
        adverse_rows.append([baseline, sum(value > 0 for value in values.values()),
                             worst, _format(values[worst])])
    cost_rows = []
    for arm in c.ARMS:
        values = [row for row in summary.get("execution_costs", []) if row["arm"] == arm]
        if values:
            parameter_counts = sorted({int(row["parameters"]) for row in values})
            new_updates = sum(int(row["successful_updates"] or 0) for row in values if not row["reused"])
            reused_updates = sum(int(row["successful_updates"] or 0) for row in values if row["reused"])
            peak = max(float(row.get("peak_gpu_allocated_bytes") or 0) for row in values) / 2**30
            cost_rows.append([arm, ",".join(map(str, parameter_counts)),
                              sum(not row["reused"] for row in values), sum(row["reused"] for row in values),
                              new_updates, reused_updates, _format(peak, 3)])
    lines = [
        "# SR-111与四项强基线的VIQ-only十域LODO结果",
        "",
        "## 完成范围与数据合同",
        "",
        "100个主评价单元全部完成，其中84个新增训练、16个认证复用。每个模型使用种子3407和2024。"
        "输入为前100条提供记录的VIQ及point mask，未来128个query经同一稠密插值评分。"
        "本轮使用提供记录坐标，原始物理循环映射仍是另一项数据合同问题。",
        "",
        "冻结队列为576块电池。十个来源与既有划分完整保留，CALCE为5块、UL_PUR为2块。"
        "十域均有历史研发曝光，条件区间覆盖固定已训练模型和已暴露来源内的电池重采样。",
        "",
        "## 主结果",
        "",
        "先平均同一电池两个种子的风险，再计算域内电池平均，最后十域等权。MAPE单位为百分数，MAE和RMSE为真实SOH单位。",
        "",
        _table(["模型", "域等权MAPE", "域等权MAE", "域等权RMSE", "电池等权MAPE"],
               [[arm, _format(main[arm]["domain_equal"]["MAPE"]),
                 _format(main[arm]["domain_equal"]["MAE"]), _format(main[arm]["domain_equal"]["RMSE"]),
                 _format(main[arm]["battery_equal"]["MAPE"])] for arm in c.ARMS]),
        "",
        f"四项预登记比较中，SR-111的MAPE点估计有{positive}项有利，Bonferroni四比较校正区间下界有{significant}项大于0。"
        "正增益定义为基线风险减SR-111风险。",
        "",
        _table(["基线", "MAPE增益/百分点", "95%条件区间", "98.75%校正条件区间"],
               [[row["baseline"], _format(row["risks"]["MAPE"]["baseline_minus_SR111"]),
                 "至".join(_format(v) for v in row["risks"]["MAPE"]["interval95"]),
                 "至".join(_format(v) for v in row["risks"]["MAPE"]["interval98_75_Bonferroni4"])]
                for row in comparisons]),
        "",
        f"bootstrap固定为{summary['bootstrap']['repeats']:,}次，随机种子{summary['bootstrap']['seed']}，域内按电池配对重采样。两个已拟合种子的风险在重采样前平均。"
        "MAE/RMSE的补充95%区间以及全部数值保存在FINAL_SUMMARY.json。区间未覆盖完整训练随机性、历史模型搜索和未知来源变化。",
        "",
        "## 来源和种子",
        "",
        _table(["目标来源", "电池数", *c.ARMS],
               [[fold, main[CANDIDATE]["domains"][fold]["cells"],
                 *[_format(main[arm]["domains"][fold]["MAPE"]) for arm in c.ARMS]] for fold in c.FOLDS]),
        "",
        _table(["模型", "种子", "域等权MAPE", "MAE", "RMSE"],
               [[row["arm"], row["seed"], *[_format(row["domain_equal"][risk]) for risk in RISKS]]
                for row in table if row["seed"] != "paired_mean" and row["window"] == "full"
                and row["support_group"] == "all"]),
        "",
        "最小域增益为负时，对应SR-111在该域的误差代价。",
        "",
        _table(["基线", "MAPE改善域数/10", "最小增益域", "该域增益/百分点"], adverse_rows),
        "",
        _table(["基线", "配对电池", "MAPE改善", "恶化", "并列", "改善比例"],
               [[row["baseline"], row["cells"], row["improved_MAPE"], row["worsened_MAPE"], row["tied_MAPE"],
                 _format(row["improved_fraction"], 4)]
                for row in summary.get("cell_improvement_counts", []) if row["fold"] == "ALL_BATTERIES"]),
        "",
        "## 六时距窗口与同电池交换",
        "",
        _table(["模型", "窗口", "域数", "电池数", "MAPE", "MAE", "RMSE"],
               [[row["arm"], row["window"], row["domain_count"], row["cells"],
                 *[_format(row["domain_equal"][risk]) for risk in RISKS]]
                for row in table if row["seed"] == "paired_mean" and row["support_group"] == "all"]),
        "",
        "近端窗口为提供记录101至200，远端配对窗口为1001至5000。仅在同一块电池同时有这两个窗口的合法评分支持时比较。",
        "",
        _table(["基线", "同电池数", "近端MAE增益", "远端MAE增益", "近远均改善", "近改善远代价", "近代价远改善", "近远均代价"],
               [[row["baseline"], row["paired_cells"], _format(row["near_MAE_gain"]),
                 _format(row["tail_MAE_gain"]), row["categories"].get("near_gain_far_gain", 0),
                 row["categories"].get("near_gain_far_cost", 0), row["categories"].get("near_cost_far_gain", 0),
                 row["categories"].get("near_cost_far_cost", 0)]
                for row in summary["near_far"] if row["fold"] == "ALL_BATTERIES"]),
        "",
        "逐域近远交换、逐电池改善比例和十次删一域描述均完整保留在汇总JSON。逐电池预测、标识和配对诊断保存在私有目录。",
        "",
        "## Source监督支持",
        "",
        "每折仅使用source-train的合法128query标签统计支持。稠密坐标在其实际插值节点均有source监督时归入common子集。"
        "精确落在query节点时只要求该节点有监督。其余合法target评分点单独列为无source监督插值节点子集。"
        "全部模型保留原128输出头，评分队列与主结果完整保留。",
        "",
        _table(["fold", "source电池数", "无直接监督query数", "首个无支持query"],
               [[fold, row["source_cells"], len(row["unsupported_query_records"]),
                 row["unsupported_query_records"][0] if row["unsupported_query_records"] else "—"]
                for fold, row in summary["independent_review"]["source_query_support"].items()]),
        "",
        _table(["模型", "评分子集", "域数", "电池数", "MAPE", "MAE", "RMSE"],
               [[row["arm"], row["support_group"], row["domain_count"], row["cells"],
                 *[_format(row["domain_equal"][risk]) for risk in RISKS]]
                for row in table if row["seed"] == "paired_mean" and row["window"] == "full"
                and row["support_group"] != "all"]),
        "",
        "无监督query行仍可能通过共享网络参数受到间接训练，独立输出行参数缺少直接标签梯度的局限保留。"
        "common子集属于预登记支持敏感性口径，主结论仍使用完整合法评分支持。",
        "",
        "## 十次删一域描述",
        "",
        _table(["移除域", *BASELINES],
               [[row["excluded_domain"], *[_format(row["comparisons"][baseline]["MAPE"])
                                          for baseline in BASELINES]]
                for row in summary.get("leave_one_domain", [])]),
        "",
        "表中仍为基线减SR-111的MAPE百分点，属于已完成数据的描述性敏感性分析。",
        "",
        "## 公平适配与计算成本",
        "",
        "部署阶段五种模型均只获得VIQ及mask。source训练保留各模型受冻结标签支持的原生目标。"
        "SR与Vanilla Mamba2-Flow沿用原encoded BOTH多前缀监督。BatteryMFormer、IC2ML和CPTransformer采用native SOH主监督及单独anchor。"
        "BatteryMFormer额外使用source未来query teacher恢复和memory对齐，权重100和10。"
        "IC2ML使用历史SOH和已证实原始Life事件的RUL辅助，权重1和0.5，RUL单位为100个提供记录偏移。"
        "未支持的辅助目标按mask排除，电池队列保留。",
        "",
        "BatteryMFormer采用固定官方Quickstart宽度与层数，工况文本改为全电池共享可训练无条件向量，真实SOC改为存储坐标，"
        "循环能量比使用当前VIQ的VdQ代理。IC2ML保留原作者三分支，将10维容量增量迁移为900维全VIQ与100记录上下文。"
        "原单token cross-attention的Q/K恒零梯度及容量目标迁移差异已披露。CPTransformer使用固定官方架构和129维联合输出。",
        "",
        "原生预算分别为BatteryMFormer300epoch/patience30、IC2ML2000epoch/patience100、CPTransformer100epoch/patience5。"
        "BMF与CP官方两进程每进程batch128，对应global256，IC为128。实际native microbatch固定128，PM16与SR保持8。"
        "IC的BatchNorm统计按128样本前向批更新，与登记的原生批大小一致。"
        "Adam与AdamW、native/encoded损失和预算差异按模型保留，训练更新数与计算量分别披露。",
        "",
        "原作者实现与任务迁移细节另见BMF_IC2ML_SOURCE_AND_ADAPTATION_AUDIT及固定源码认证。"
        "[BatteryMFormer](https://github.com/Ruifeng-Tan/BatteryMFormer/tree/febe174032ad4861fa057b9af23f5bcee8a8fb77) "
        "[IC2ML](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/tree/f4175d842c90df61a5e007e0cdf7340e66a157fc)",

        "",
        "FINAL_SUMMARY.json逐单元记录参数量、成功更新、失败/恢复事件、样本和标签访问、显存及计时scope。"
        "16个复用单元的原训练成本单列，本轮新增训练为84个单元。旧VIQ加SOH六模型结果保留原身份。",
        "",
        _table(["模型", "参数量", "新增fit", "复用fit", "新增成功更新", "复用模型原成功更新", "峰值分配GiB"], cost_rows),
        "",
        "原始计时scope与最后一次调用耗时分别归档，工程失败前的未提交前向计算量按日志保留不确定性。",

        "",
        "## 独立复算与研究判定",
        "",
        f"独立数组复算完成{summary['independent_review']['evaluation_units']}个单元，"
        f"对比{summary['independent_review']['metric_numbers_compared']}个指标数值，"
        f"最大绝对差为{_format(summary['independent_review']['maximum_absolute_metric_difference'], 12)}。"
        "复算采用独立searchsorted线性插值和数组风险计算，并认证100份回执、预测哈希与同fold匹配队列。",
        "",
        ("四项主要比较的校正条件区间均支持SR-111降低当前协议下的MAPE。"
         if significant == 4 else
         "当前主要比较尚未形成对四项强基线全部成立的校正区间证据。")
        + "方法解释应同时保留来源差异、近远端交换、监督支持和适配范围。"
        "本轮可以评估SRSR在共同VIQ部署信息下的预测增量，论文新颖性与独立来源确认需依据这些边界继续论证。",
        "",
        "优势是固定十域全队列、统一信息预算与评分，并保留官方主体及有支持的原生训练任务。"
        "风险包括历史曝光、小样本域、原生目标和预算差异、原生批处理与远期头监督缺口。",
        "",
        "对已完成执行身份和数组复算的置信度为高。对未知来源泛化和物理退化状态归因的置信度仍受本协议覆盖范围限制。",
        "",
    ]
    return "\n".join(lines)


def generate():
    bootstrap_config = c.read(c.SPEC)["statistics"]["battery_bootstrap"]
    review, target_rows, receipt_rows = independent.run()
    averaged = seed_average(target_rows)
    tables = summarize(target_rows) + summarize(averaged)
    improvements, private_pairs = paired_improvements(averaged)
    near_far, private_near_far = near_far_tradeoffs(private_pairs)
    summary = dict(
        status="COMPLETE_100_UNIT_VIQ_ONLY_10LODO_REPORT",
        main_candidate=CANDIDATE, main_risk="two_seed_battery_mean_then_equal_ten_domain_MAPE",
        independent_review=review, risk_tables=tables,
        bootstrap=paired_bootstrap(averaged, repeats=int(bootstrap_config["replicates"]),
                                   seed=int(bootstrap_config["random_seed"])),
        cell_improvement_counts=improvements,
        near_far=near_far, leave_one_domain=leave_one_domain(averaged),
        execution_costs=execution_costs(receipt_rows),
        source_context_scores=receipt_rows,
        training_scope=dict(new_units=84, reused_units=16, total_units=100,
                            fixed_target_cells=576, seeds=list(c.SEEDS), domains=list(c.FOLDS)),
    )
    c.write(c.PRIVATE / "report" / "PAIRED_CELL_COMPARISONS.json", private_pairs)
    c.write(c.PRIVATE / "report" / "SAME_CELL_NEAR_FAR.json", private_near_far)
    c.write(c.PUBLIC / "FINAL_SUMMARY.json", summary)
    path = c.REPORT / "FINAL_REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(summary), encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    generate()
