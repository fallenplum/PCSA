"""Unified nine-model, 180-unit comparison using the two sealed experiment origins."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from . import common as c
from . import independent_review as independent


RISKS = ("MAPE", "MAE", "RMSE")
CANDIDATE = "SR-111"
ARMS = (*c.base.ARMS, *c.ARMS)
BASELINES = tuple(arm for arm in ARMS if arm != CANDIDATE)
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 20261107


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
    """Eight fixed comparisons share domain-stratified paired battery resampling."""
    groups = defaultdict(dict)
    for row in averaged:
        if row["window"] == "full" and row["support_group"] == "all":
            groups[(row["fold"], row["battery_id"])][row["arm"]] = row
    by_domain = {}
    for fold in c.FOLDS:
        cells = [arms for (domain, _), arms in groups.items() if domain == fold]
        if not cells or any(set(arms) != set(ARMS) for arms in cells):
            raise ValueError("MATCHED_ALL_NINE_MODELS_REQUIRED")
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
                risks[risk]["interval99_375_Bonferroni8"] = np.quantile(
                    sampled[:, index], [.003125, .996875]).tolist()
        rows.append(dict(baseline=baseline, candidate=CANDIDATE, risks=risks))
    return dict(
        repeats=repeats, seed=seed, resampling_unit="battery_within_fixed_domain",
        seed_handling="average_same_battery_two_fitted_seed_risks_before_resampling",
        primary_family="eight_full_MAPE_baseline_minus_SR111_comparisons",
        correction="Bonferroni8, individual99.375percent intervals",
        primary_family_size=8, familywise_alpha=0.05,
        corrected_quantiles=[0.003125, 0.996875],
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
        if set(arms) != set(ARMS):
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
                if values else None,
                worsened_fraction=float(np.mean([row["MAPE_baseline_minus_SR111"] < -1e-12 for row in values]))
                if values else None,
                tied_fraction=float(np.mean([abs(row["MAPE_baseline_minus_SR111"]) <= 1e-12 for row in values]))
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


def execution_costs(receipt_rows):
    output = []
    for item in receipt_rows:
        unit = item["unit"]
        common = independent.origin_common(item["unit_origin"])
        fit_path = (common.PUBLIC / "fits" / (unit["name"] + ".json")
                    if unit["action"] == "new_train" else common.base_binding(unit)["fit_receipt_path"])
        fit = common.read(fit_path)
        if fit["status"] != "COMPLETE":
            raise ValueError("REPORT_FIT_INCOMPLETE")
        output.append(dict(
            unit_name=unit["name"], unit_origin=item["unit_origin"], arm=unit["arm"],
            fold=unit["fold"], seed=unit["seed"], reused=unit["action"] == "reuse",
            parameters=item["parameters"],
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
    return output


def historical_reference():
    """Require the original 100-unit report and preserve it as a hashed subset."""
    summary_path = c.base.PUBLIC / "FINAL_SUMMARY.json"
    report_path = c.base.REPORT / "FINAL_REPORT.md"
    if not summary_path.exists() or not report_path.exists():
        raise RuntimeError("HISTORICAL_100_UNIT_REPORT_REQUIRED")
    summary = c.base.read(summary_path)
    if (summary["status"] != "COMPLETE_100_UNIT_VIQ_ONLY_10LODO_REPORT"
            or summary["training_scope"]["total_units"] != 100):
        raise RuntimeError("HISTORICAL_100_UNIT_IDENTITY_MISMATCH")
    return dict(
        status="PRESERVED_HISTORICAL_100_UNIT_SUBSET", units=100, models=5,
        public_stage=c.base.STAGE, report_stage=c.base.STAGE,
        summary_sha256=c.base.sha(summary_path), report_sha256=c.base.sha(report_path),
        interpretation="historical_five_model_subset_of_the_unified_nine_model_180_unit_evaluation",
    )


def adaptation_disclosures():
    return {
        "PatchTST-VIQ": "Pinned original-author BatteryLife scalar-life model adapted with a 129-row native-SOH trajectory head; fixed source-selected architecture and budget.",
        "iTransformer-VIQ": "Pinned original-author BatteryLife scalar-life model adapted with a 129-row native-SOH trajectory head; fixed source-selected architecture and budget.",
        "CPMLP-VIQ": "Pinned original-author BatteryLife scalar-life model adapted with a 129-row native-SOH trajectory head; Li-ion selected architecture combined with the pinned public CPMLP shell training cap.",
        "TimeMixerPP-VIQ": "Pinned 2025 original-author UnifiedTSLib TimeMixer++ blocks, trained from scratch. Paper Eq3 per-scale Linear129 heads average MRM outputs at lengths100/50/25. Entire blocks execute separately per battery so FFT period selection does not pool samples. Effective batch512 with microbatch1. Registered task-adaptation budget Adam1e-3, weight_decay0, epochs100, patience5, least_epochs5, constant LR, FP32. This is a VIQ-to-SOH task adaptation.",
    }


def render(summary):
    table = summary["risk_tables"]
    main = {row["arm"]: row for row in table if row["seed"] == "paired_mean"
            and row["window"] == "full" and row["support_group"] == "all"}
    comparisons = summary["bootstrap"]["comparisons"]
    significant = sum(row["risks"]["MAPE"]["interval99_375_Bonferroni8"][0] > 0 for row in comparisons)
    positive = sum(row["risks"]["MAPE"]["baseline_minus_SR111"] > 0 for row in comparisons)
    adverse_rows = []
    for baseline in BASELINES:
        values = {fold: main[baseline]["domains"][fold]["MAPE"] - main[CANDIDATE]["domains"][fold]["MAPE"]
                  for fold in c.FOLDS}
        worst = min(values, key=values.get)
        adverse_rows.append([baseline, sum(value > 0 for value in values.values()), worst, _format(values[worst])])
    cost_rows = []
    for arm in ARMS:
        values = [row for row in summary.get("execution_costs", []) if row["arm"] == arm]
        if values:
            counts = sorted({int(row["parameters"]) for row in values})
            cost_rows.append([
                arm, ",".join(map(str, counts)), sum(not row["reused"] for row in values),
                sum(row["reused"] for row in values),
                sum(int(row["successful_updates"] or 0) for row in values if not row["reused"]),
                sum(int(row["successful_updates"] or 0) for row in values if row["reused"]),
                _format(max(float(row.get("peak_gpu_allocated_bytes") or 0) for row in values) / 2**30, 3),
            ])
    support = summary["independent_review"]["source_query_support"]
    lines = [
        "# SR-111与八项基线的VIQ-only十域LODO统一结果",
        "",
        "## 完成范围与信息合同",
        "",
        "统一主评价包含9模型、10个LODO域和2个种子，共180单元，其中164单元新增训练、16单元认证复用。"
        "主候选固定为SR-111，种子固定为3407和2024。原5模型100单元报告作为历史子集保留，其文件哈希记录于汇总JSON。",
        "",
        "部署输入为前100条提供记录的VIQ及point mask。128个未来query覆盖提供记录101至5000，经统一稠密插值评分。"
        "native模型另预测记录100的learned anchor。共同source数据、既有划分和source scaler直接复用原研究。"
        "提供记录坐标与原始物理循环映射的区别继续保留。",
        "",
        "冻结队列为576块电池，十域包含CALCE的5块和UL_PUR的2块。十域均存在历史研发曝光。"
        "全部164个新增和16个复用单元的source选择封存后进入target评分。",
        "",
        "## 主结果",
        "",
        "每块电池先平均两个已拟合种子的风险，再在域内按电池平均，最后十域等权。"
        "MAPE采用百分点，MAE和RMSE采用真实SOH单位。",
        "",
        _table(["模型", "域等权MAPE", "域等权MAE", "域等权RMSE", "电池等权MAPE"],
               [[arm, *[_format(main[arm]["domain_equal"][risk]) for risk in RISKS],
                 _format(main[arm]["battery_equal"]["MAPE"])] for arm in ARMS]),
        "",
        f"八项预登记主要比较中，SR-111的MAPE点估计有{positive}项有利，Bonferroni八比较校正条件区间下界有{significant}项大于0。"
        "增益统一定义为基线风险减SR-111风险，负值表示SR-111的误差代价。",
        "",
        _table(["基线", "MAPE增益/百分点", "95%条件区间", "99.375%校正条件区间"],
               [[row["baseline"], _format(row["risks"]["MAPE"]["baseline_minus_SR111"]),
                 "至".join(_format(v) for v in row["risks"]["MAPE"]["interval95"]),
                 "至".join(_format(v) for v in row["risks"]["MAPE"]["interval99_375_Bonferroni8"])]
                for row in comparisons]),
        "",
        f"bootstrap为{summary['bootstrap']['repeats']:,}次，随机种子{summary['bootstrap']['seed']}。"
        "同电池两种子风险平均后，在十个固定域内分别按电池配对重采样，再十域等权。"
        "八项主要MAPE比较的Bonferroni分位点为0.003125和0.996875。MAE/RMSE补充95%区间保存在汇总JSON。",
        "",
        "这些条件区间描述固定已拟合模型在已暴露十域内的电池重采样。完整训练随机性、历史模型搜索和未知来源变化超出该区间覆盖范围。",
        "",
        "## 来源、种子和电池差异",
        "",
        _table(["目标来源", "电池数", *ARMS],
               [[fold, main[CANDIDATE]["domains"][fold]["cells"],
                 *[_format(main[arm]["domains"][fold]["MAPE"]) for arm in ARMS]] for fold in c.FOLDS]),
        "",
        _table(["模型", "种子", "域等权MAPE", "MAE", "RMSE"],
               [[row["arm"], row["seed"], *[_format(row["domain_equal"][risk]) for risk in RISKS]]
                for row in table if row["seed"] != "paired_mean" and row["window"] == "full"
                and row["support_group"] == "all"]),
        "",
        _table(["基线", "MAPE改善域数/10", "最小增益域", "该域增益/百分点"], adverse_rows),
        "",
        _table(["基线", "配对电池", "MAPE改善", "恶化", "并列", "改善比例", "恶化比例", "并列比例"],
               [[row["baseline"], row["cells"], row["improved_MAPE"], row["worsened_MAPE"], row["tied_MAPE"],
                 *[_format(row[key], 4) for key in ("improved_fraction", "worsened_fraction", "tied_fraction")]]
                for row in summary.get("cell_improvement_counts", []) if row["fold"] == "ALL_BATTERIES"]),
        "",
        "## 六窗口与同电池近远交换",
        "",
        _table(["模型", "窗口", "域数", "电池数", "MAPE", "MAE", "RMSE"],
               [[row["arm"], row["window"], row["domain_count"], row["cells"],
                 *[_format(row["domain_equal"][risk]) for risk in RISKS]]
                for row in table if row["seed"] == "paired_mean" and row["support_group"] == "all"]),
        "",
        "六窗口为full101至5000、near101至200、mid201至500、far800的501至800、far1000的501至1000和tail1001至5000。"
        "每模型、每种子和配对种子均保留逐域六窗口风险、支持点数、signed bias与level/centered MSE。",
        "",
        "近远交换仅统计同一块电池同时具有near与tail合法评分支持的配对。",
        "",
        _table(["基线", "同电池数", "近端MAE增益", "远端MAE增益", "近远均改善", "近改善远代价", "近代价远改善", "近远均代价"],
               [[row["baseline"], row["paired_cells"], _format(row["near_MAE_gain"]), _format(row["tail_MAE_gain"]),
                 *[row["categories"].get(key, 0) for key in
                   ("near_gain_far_gain", "near_gain_far_cost", "near_cost_far_gain", "near_cost_far_cost")]]
                for row in summary["near_far"] if row["fold"] == "ALL_BATTERIES"]),
        "",
        "## Source监督插值支持",
        "",
        "支持统计仅依据source-train的128个query监督。稠密坐标的实际插值节点均有source监督时归入common子集。"
        "精确query坐标只要求对应节点有监督，其余合法评分点归入source_unsupervised_stencil。"
        "两项子集与完整主评分并列保留。",
        "",
        _table(["目标域", "source-train电池", "零监督query行数", "首个零监督query"],
               [[fold, support[fold]["source_cells"], len(support[fold]["unsupported_query_records"]),
                 support[fold]["unsupported_query_records"][0] if support[fold]["unsupported_query_records"] else "—"]
                for fold in c.FOLDS]),
        "",
        _table(["模型", "支持分项", "域数", "电池数", "点数", "MAPE", "MAE", "RMSE"],
               [[row["arm"], row["support_group"], row["domain_count"], row["cells"], row["points"],
                 *[_format(row["domain_equal"][risk]) for risk in RISKS]]
                for row in table if row["seed"] == "paired_mean" and row["window"] == "full"
                and row["support_group"] != "all"]),
        "",
        "独立输出行缺少直接标签监督时仍可能经共享参数受到间接训练。该分项属于支持敏感性分析，完整合法评分支持用于主评价。",
        "",
        "## 十次删一域描述",
        "",
        _table(["移除域", *BASELINES],
               [[row["excluded_domain"], *[_format(row["comparisons"][baseline]["MAPE"]) for baseline in BASELINES]]
                for row in summary.get("leave_one_domain", [])]),
        "",
        "每行保留九域等权的基线减SR-111 MAPE，解释限于描述性来源敏感性。",
        "",
        "## 官方主体、任务适配与成本",
        "",
        "SR与Vanilla Mamba2-Flow沿用原encoded BOTH多前缀目标。其余native模型采用真实SOH query主监督与learned anchor。"
        "BatteryMFormer保留source query teacher恢复和memory对齐辅助，权重100和10。"
        "IC2ML保留历史SOH及有原始Life事件支持的RUL辅助，权重1和0.5。辅助监督按已有支持mask生效。",
        "",
        "BatteryMFormer使用共享可训练无条件向量、存储坐标SOC代理和VIQ的VdQ能量代理。"
        "IC2ML的容量增量分支迁移为全VIQ，原单token cross-attention的Q/K零梯度结构及目标迁移差异保留披露。"
        "CPTransformer为原作者主体加129维输出适配。",
        "",
        "新增PatchTST、iTransformer和CPMLP均以BatteryLife原作者scalar-life实现为主体，输出头迁移为129维SOH。"
        "三者身份属于本VIQ轨迹任务的适配。CPMLP的Li-ion已选架构与官方shell训练上限组合已预登记。",
        "",
        "TimeMixer++采用2025年原作者UnifiedTSLib发布的TimeMixer++主体，无预训练。"
        "按论文Eq3对100、50、25三个尺度各设Linear129并平均MRM预测。"
        "该任务头使全部尺度参与输出，保持官方block主体。每块电池单独执行完整block，FFT选周期仅使用该电池，"
        "有效batch512由microbatch1累积。",
        "",
        "TimeMixer++采用d_model64、d_ff256、3层、top3、2级下采样和6个卷积核。"
        "Adam1e-3、weight decay0、100epochs、patience5、least_epochs5、常数学习率和FP32属于预登记scratch任务适配预算。"
        "本实验的结论范围为该VIQ到SOH适配。",
        "",
        "原100与新增80的预算、参数量、成功更新、恢复事件、样本与标签呈现、计时scope和显存逐单元记录于汇总JSON。"
        "16个复用单元的原训练成本单列。",
        "",
        _table(["模型", "参数量", "新增fit", "复用fit", "新增成功更新", "复用原成功更新", "峰值分配GiB"], cost_rows),
        "",
        "计时scope按原回执保留，最后一次调用耗时单独记录。失败后未提交的计算量依日志保留其可核验范围。",
        "",
        "## 独立复算与判定范围",
        "",
        f"独立复算完成{summary['independent_review']['evaluation_units']}个单元，比较"
        f"{summary['independent_review']['metric_numbers_compared']}个指标数值，最大绝对差为"
        f"{_format(summary['independent_review']['maximum_absolute_metric_difference'], 12)}。"
        "复核覆盖180份回执、双来源lock与source seal、预测哈希、同折同角色队列及独立线性插值风险。",
        "",
        ("八项主要比较的校正条件区间均支持SR-111降低当前协议MAPE。" if significant == 8 else
         "八项主要比较的校正条件区间结论存在差异，完整数值与负向比较均保留。")
        + "结论需结合域差异、近远交换、支持分项与任务适配范围。",
        "",
        "优势是九模型固定全队列、共同VIQ部署信息与评分、配对种子统计和来源分项。"
        "劣势与风险包括十域历史曝光、CALCE5与UL_PUR2的小样本、两种子训练随机性覆盖有限、"
        "模型目标和预算差异、scalar-life到SOH迁移，以及远期query监督缺口。",
        "",
        "执行身份和数组复算的置信度依据完整回执与数值一致性评为高。"
        "对未知来源泛化和物理退化状态机制的推断受当前数据与评价设计限制。",
        "",
    ]
    return "\n".join(lines)


def generate():
    configuration = c.read(c.SPEC)["statistics"]["battery_bootstrap"]
    repeats, seed = int(configuration["replicates"]), int(configuration["random_seed"])
    if (repeats, seed) != (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED):
        raise ValueError("REPORT_FIXED_10000_REPEATS_20261107_SEED_REQUIRED")
    historical = historical_reference()
    review, target_rows, receipt_rows = independent.run()
    averaged = seed_average(target_rows)
    improvements, private_pairs = paired_improvements(averaged)
    near_far, private_near_far = near_far_tradeoffs(private_pairs)
    summary = dict(
        schema_version="nine_model_180_unit_v1",
        status="COMPLETE_180_UNIT_NINE_MODEL_VIQ_ONLY_10LODO_REPORT",
        arms=list(ARMS), primary_baselines=list(BASELINES), main_candidate=CANDIDATE,
        main_risk="two_seed_battery_mean_then_equal_ten_domain_MAPE",
        independent_review=review, risk_tables=summarize(target_rows) + summarize(averaged),
        bootstrap=paired_bootstrap(averaged, repeats=repeats, seed=seed),
        cell_improvement_counts=improvements, near_far=near_far,
        leave_one_domain=leave_one_domain(averaged), execution_costs=execution_costs(receipt_rows),
        source_context_scores=receipt_rows, historical_100_subset=historical,
        task_adaptations=adaptation_disclosures(),
        interval_scope=dict(fitted_seeds=list(c.SEEDS), historically_exposed_domains=list(c.FOLDS),
                            small_domain_cells={"CALCE": 5, "UL_PUR": 2},
                            coverage="conditional_on_fitted_models_and_ten_exposed_domains"),
        training_scope=dict(new_units=164, reused_units=16, total_units=180, models=9,
                            original_units=100, extension_units=80, fixed_target_cells=576,
                            seeds=list(c.SEEDS), domains=list(c.FOLDS)),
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
