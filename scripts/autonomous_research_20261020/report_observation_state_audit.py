"""Describe the frozen stage from public aggregates; no training or array reads."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
NAME = "observation_state_audit_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def average(values):
    return statistics.fmean(values)


def fmt(value, digits=6):
    return "无支持" if value is None else f"{value:.{digits}f}"


def main():
    lock = read(PUBLIC / "EXECUTION_LOCK.json")
    p0 = read(PUBLIC / "P0_DECISION.json")
    if p0["status"] == "PASS_QUALIFICATION_ONLY":
        if not (PUBLIC / "P1_DECISION.json").is_file():
            raise RuntimeError("CONDITIONAL_CONFIRMATION_NOT_COMPLETE")
        decision = read(PUBLIC / "P1_DECISION.json")
    else:
        decision = p0
    verification = read(PUBLIC / "INDEPENDENT_RECOMPUTATION.json")
    if verification["status"] != "PASS":
        raise RuntimeError("INDEPENDENT_RECOMPUTATION_NOT_PASS")
    receipts = []
    for unit in lock["units"]:
        path = PUBLIC / unit["unit_id"] / "source_receipt.json"
        if path.is_file():
            receipt = read(path)
            if receipt["status"] != "COMPLETE":
                raise RuntimeError("FORMAL_STAGE_HAS_NONCOMPLETE_UNIT")
            receipts.append(receipt)
    arm_results = {}
    for arm in lock["arms"]:
        values = [receipt["source_validation"] for receipt in receipts if receipt["unit"]["arm"] == arm]
        arm_results[arm] = {key: average([value[key] for value in values])
                            for key in ("primary_mape_percent", "mae", "rmse", "level_mse", "residual_mse", "mse", "prior_observation_mse")}
        for tau in (50, 100, 200, 400):
            supported = [value[f"tau{tau}_mape_percent"] for value in values if value[f"tau{tau}_mape_percent"] is not None]
            arm_results[arm][f"tau{tau}_mape_percent"] = average(supported) if supported else None
    count = len(receipts)
    result = {"stage": decision["stage"], "decision": decision["status"],
              "completed_formal_fits": count, "failed_formal_fits": 0,
              "conditional_not_started": len(lock["units"]) - count,
              "optimizer_updates": sum(item["optimizer_updates"] for item in receipts),
              "epochs": sum(item["epochs_ran"] for item in receipts),
              "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
              "arms": arm_results, "gate": decision["checks"],
              "source_only": True, "inner_evaluations": 0, "outer_evaluations": 0,
              "scope": "retrospective previously exposed source-validation; not a deployment or novelty result"}
    (PUBLIC / "AGGREGATE_RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    status_text = "未达到预登记门槛，停止该具体构造" if decision["status"] == "STOP_THIS_CONSTRUCTION" else "通过本合同的机制资格，尚未形成投稿达标证据"
    lines = ["# 观测残差状态更新：有界机制资格结果", "", f"2026-10-23。**{status_text}。**", "",
             "本轮承接用户允许从世界模型、状态估计等领域迁移机制的授权，只比较直接观测更新与观测残差更新。没有动作优化、奖励、actor/critic或未来工况输入，不能称完整强化学习实验或Dreamer复现。", "",
             "## 实际执行", "",
             f"正式source训练完成{count}、失败0；条件式未启动{len(lock['units'])-count}。实际累计{result['epochs']} epoch、{result['optimizer_updates']}次成功优化更新；真实数据调试和合成optimizer更新均0。所有正式单元完成后保存并推送回执，未隐藏额外baseline、超参搜索或救援。", "",
             "P0只使用seed42；只有通过全部门槛才会启动seed3407。当前逐任务表和gate保留实际seed范围，不将历史seed2024或其他旧模型拼入新匹配统计。", "",
             "两臂均为45,646参数，结构、初值、输入、辅助loss、训练预算与选模规则相同；共有epoch的shuffle-order hash匹配，所有参数有实际梯度路径。差别仅为更新器接收观测或观测减prior预期；后者的decoder额外接收主任务梯度，不称梯度作用相同的纯信息实验。", "",
             "参考来自最早五固定槽，先原标准化、再25/75 winsorized均值，最后汇总固定存储区间。前五槽不计辅助预测证据。首100条之外没有VIQ输入，anchor只加一次，未来监督只用于source训练/选模。", "",
             "## 主结果", "",
             "以下在source-validation上先等电池、再等域、任务、种子；MAPE是百分数，MAE/RMSE是真实SOH单位。source-validation已参与checkpoint选择且历史暴露，既不是OOF，也不是未见域泛化。", "",
             "|更新方式|MAPE (%)|MAE|RMSE|前缀prior观测MSE|", "|---|---:|---:|---:|---:|"]
    for arm, label in (("GENERIC", "直接观测"), ("INNOVATION", "观测残差")):
        item = arm_results[arm]
        lines.append(f"|{label}|{fmt(item['primary_mape_percent'])}|{fmt(item['mae'])}|{fmt(item['rmse'])}|{fmt(item['prior_observation_mse'])}|")
    lines += ["", f"主要比较收益（直接观测−观测残差）：MAPE {fmt(decision['gain_mape_percent'])}个百分点，MAE {fmt(decision['gain_mae'])}。任务及域等权的逐电池改善比例为{decision['domain_task_macro_improvement_fraction']:.6f}；如有双种子，先在同一电池内平均两个seed再判断改善，不把seed或跨任务重复电池当独立样本。", "",
              "前缀prior观测MSE是标准化46维特征的辅助风险，按有效记录计数，与主指标单位及加权不同；它不等于物理状态误差。", "",
              "本轮观测残差臂的prior观测MSE反而更高，因此不能将其总体未来MAPE点改善解释成更准确的曲线观测模型或更可信的物理状态。decoder同时承担主任务梯度和辅助预测的不同作用，是仍未排除的解释；该关联不证明其导致了近端退步，也不授权调整辅助权重进行救援。", "",
              "|任务标识|seed|MAPE收益 (pp)|MAE收益|τ50收益 (pp)|τ100收益 (pp)|域等权改善比例|", "|---|---:|---:|---:|---:|---:|---:|"]
    for item in decision["comparisons"]:
        label = f"outer_{item['task']['outer_fold']}/inner_{item['task']['inner_holdout']}"
        lines.append(f"|{label}|{item['seed']}|{fmt(item['mape_gain_pp'])}|{fmt(item['mae_gain'])}|{fmt(item['tau50_mape_gain_pp'])}|{fmt(item['tau100_mape_gain_pp'])}|{item['battery_improvement_fraction_domain_equal']:.6f}|")
    lines += ["", "上述outer/inner仅为冻结任务名称；实际评估电池来自该任务source-validation，不能把表中任务名误读为已评估outer或inner。所有公开域分项及支持数见各单元source_receipt和冻结DECISION。", "",
              "|固定记录偏移|直接观测 MAPE (%)|观测残差 MAPE (%)|收益 (pp)|", "|---|---:|---:|---:|"]
    for tau in (50, 100, 200, 400):
        a = arm_results["GENERIC"][f"tau{tau}_mape_percent"]
        b = arm_results["INNOVATION"][f"tau{tau}_mape_percent"]
        lines.append(f"|τ{tau}|{fmt(a)}|{fmt(b)}|{fmt(a-b if a is not None and b is not None else None)}|")
    lines += ["", "τ使用记录偏移99+τ，不称已认证物理循环间距。各τ的支持队列可不同，不能事后挑近端/远端或拼接模型。", "",
              "|更新方式|水平MSE|去均值残余MSE|总MSE|", "|---|---:|---:|---:|"]
    for arm, label in (("GENERIC", "直接观测"), ("INNOVATION", "观测残差")):
        item = arm_results[arm]
        lines.append(f"|{label}|{fmt(item['level_mse'],9)}|{fmt(item['residual_mse'],9)}|{fmt(item['mse'],9)}|")
    lines += ["", "水平项为每电池全未来误差均值的平方，残余为去均值误差平方；不是已识别的起点截距/电化学形状机制，也不能将MSE份额解释成MAPE收益份额。", "",
              "## 冻结门槛与复核", "", "|事前检查|结果|", "|---|---|"]
    for key, passed in decision["checks"].items():
        lines.append(f"|{key}|{'通过' if passed else '未通过'}|")
    lines += ["", "checkpoint在同进程内独立构造并恢复，query和dense预测逐值一致；原旧指标实现与新float64主MAPE在预定容差内一致。另以standalone Python math.fsum对保存数组独立复算，并核执行身份与哈希，详见INDEPENDENT_RECOMPUTATION.json。复算以保存标签为来源，不是第二次原始标签生成，也不宣称跨环境恢复。", "",
              "## 可以写与不能写", "",
              f"可以写：在完整执行的{decision['stage']}旧L、source-only匹配筛查中，两种确定性状态更新的实际差异与上述适用边界；该具体构造按原门槛的决定为{decision['status']}。", "",
              "不能写：已恢复LLI/LAM/SEI、发现物理因果、验证跨化学体系通用状态、完整RSSM优劣、RL解决寿命预测、超越全部强基线或达到CCF B录用标准。固定区间摘要可能丢信息；本次也未隔离观测预测辅助相对无辅助训练的独立作用，未进行dropout/错配等新增诊断。", "",
              "旧L上游前缀与标签血缘风险没有消除，共享输入不保证风险抵消。资格前的schema枚举曾解码一份旧inner指标JSON的键名（未查看或使用指标值），没有读取inner预测/标签数组；本阶段正式训练与评分的inner/outer次数均0。", "",
              "优势是唯一结构变化、预算和停止门槛明确，完整预测与权重保留。风险是历史开发暴露、单seed筛查的噪声、观测协议/域特征混杂、摘要的信息损失，以及状态估计改善未必帮助长期外推。对本阶段执行和保存风险的置信度高；对真实部署与新颖性没有确认。", "",
              "本阶段结束；不追加未获门槛支持的seed、门控、loss、骨干或联合微调，不解封outer。总体自主研究目标仍未达到，不把一个机制资格阶段写成完整论文成果。"]
    (REPORT / "RESULTS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report_saved": True, "completed": count, "decision": decision["status"]}))


if __name__ == "__main__":
    main()
