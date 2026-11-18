"""Render the Chinese closeout with the measured ten-domain evidence."""
from . import common as c
from .paper_tables import read_table
from .score import MODELS


def number(value, digits=4):
    return f"{float(value):.{digits}f}" if value not in ("", None) else "NA"


def report():
    p = c.PUBLIC
    receipt = c.read(c.REPORT / "SCORING_RECEIPT.json")
    execution = c.read(c.REPORT / "SOURCE_EXECUTION_AUDIT.json")
    runs = read_table(p / "RUNS.csv")
    assert len(runs) == 30 and execution["status"] == "PASS"
    aggregate = read_table(p / "PRIMARY_AGGREGATES.csv")
    index = {(r["model"], r["scope"], r["weighting"], r["window"]): r for r in aggregate}
    domains = {(r["model"],r["domain"],r["window"]): r for r in read_table(p / "DOMAIN_WINDOW.csv")}
    support = read_table(p / "CELL_PAIRED_SUPPORT_STRATA.csv")
    main = {model: index[model, "ten_domains", "domain_equal", "full"] for model in MODELS
            if (model,"ten_domains","domain_equal","full") in index}
    battery = {model: index[model, "ten_domains", "cell_equal", "full"] for model in main}
    f = float(main["F_phys"]["MAPE"])
    macro_best = min(main, key=lambda m: float(main[m]["MAPE"]))
    cell_best = min(battery, key=lambda m: float(battery[m]["MAPE"]))
    cost = sum(int(r["successful_updates"]) for r in runs)
    failures = sum(int(r["failure_records"]) for r in runs)
    recoveries = sum(int(r["recoveries"]) for r in runs)
    text = [
        "# F_phys 十来源扩展实验报告", "", "## 主结论", "",
        f"新增30次F_phys已完成并经源执行审计，合计 **{cost:,} 次成功更新**。"
        f"历史预测复用 {receipt['units']-30} 份，五组主评价完成 {receipt['units']}/150 单元。",
        "",
        f"**F_phys 十域等权MAPE为 {f:.4f}%**。十域等权最低的是 {macro_best}，"
        f"576块全电池等权最低的是 {cell_best}。",
        "",
        "| 模型 | 十域等权 MAPE % | 种子 SD | 576块等权 MAPE % | 十域 native MAE | 十域 mean-cell RMSE | 参数量 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        if model not in main:
            text.append(f"| {model} | NA | NA | NA | NA | NA | NA |")
            continue
        row = main[model]
        text.append(f"| {model} | {number(row['MAPE'])} | {number(row['MAPE_seed_SD'])} | "
                    f"{number(battery[model]['MAPE'])} | {number(row['MAE'],6)} | "
                    f"{number(row['RMSE'],6)} | {int(row['parameters']):,} |")
    text += ["", "正差表示F_phys误差较小。差值的单位为MAPE百分点。", "",
             "| 对照减F_phys | 十域 | 原四域 | 新增六域 | 电池等权 | 改善电池 | 改善来源 | 三种子差值 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for model in MODELS[1:]:
        if model not in main:
            continue
        differences = [float(index[model, scope, "domain_equal", "full"]["MAPE"]) -
                       float(index["F_phys", scope, "domain_equal", "full"]["MAPE"])
                       for scope in ("ten_domains","original_four","additional_six")]
        full = next(r for r in support if r["control"]==model and r["domain"]=="all_cells"
                    and r["window"]=="full" and r["physical_support"]=="all")
        wins = sum(float(domains[model,d,"full"]["MAPE"]) > float(domains["F_phys",d,"full"]["MAPE"])
                   for d in c.FOLDS)
        seeds = [float(main[model][f"MAPE_seed{seed}"])-float(main["F_phys"][f"MAPE_seed{seed}"])
                 for seed in c.SEEDS]
        battery_delta = float(battery[model]["MAPE"]) - float(battery["F_phys"]["MAPE"])
        text.append(f"| {model} | {differences[0]:+.4f} | {differences[1]:+.4f} | "
                    f"{differences[2]:+.4f} | {battery_delta:+.4f} | {full['MAPE_improved']}/{full['cells']} "
                    f"| {wins}/10 | {' / '.join(f'{x:+.4f}' for x in seeds)} |")
    text += ["", "种子顺序为31415、2024、1234。每块电池的三个拟合种子先各自评分再平均。"
             "两种聚合保留了完整十域。附表逐域保留CALCE的5块及UL_PUR的2块。", "",
             "## 来源、起点及尾部", "",
             "| 来源 | 电池数 | F_phys | F0 | O | Mamba3-Direct | TimeV2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for domain in c.FOLDS:
        values = " | ".join(number(domains.get((model,domain,"full"),{}).get("MAPE"))
                            for model in MODELS)
        text.append(f"| {domain} | {c.DOMAIN_COUNTS[domain]} | {values} |")
    text += ["", "| 来源 | 模型 | 合法anchor电池 | anchor MAE | 变化量MAE | MSE交叉项 | 轨迹MSE |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in read_table(p / "ANCHOR_CHANGE.csv"):
        if row.get("seed") or row["window"] != "full" or row["domain"] not in ("HUST","MICH","ISU_ILCC"):
            continue
        keys = ("anchor_MAE", "change_MAE", "MSE_cross_term", "trajectory_MSE")
        values = " | ".join(number(row[k],6) for k in keys)
        text.append(f"| {row['domain']} | {row['model']} | {row['cells']} | {values} |")
    text += ["", "表中交叉项是两项误差的补偿或叠加。各模型在同一批合法anchor和未来标签上计算。",
             "", "| ISU_ILCC 同电池尾部 | 对照减F_phys MAPE百分点 | 改善电池 | 恶化电池 |",
             "|---|---:|---:|---:|"]
    for row in support:
        if row["domain"] == "ISU_ILCC" and row["window"] == "tail" and row["physical_support"] == "all":
            text.append(f"| {row['control']} | {number(row['MAPE_improvement'])} | "
                        f"{row['MAPE_improved']}/{row['cells']} | {row['MAPE_worsened']}/{row['cells']} |")
    text += ["", "原四域反例、近远端共支持队列和有无物理支持分层均保留。"
             "全十域远期宏平均要求十域都有相应合法评分，空窗口保留NA。", "",
             "## 复用、计算成本与研究边界", "",
             f"正式训练失败事件 {failures}，checkpoint恢复 {recoveries}。"
             f"累计物理研究线为138次正式训练，{364900+cost:,}次成功更新。",
             "",
             f"本轮各单元训练时间相加为 {sum(float(r['training_seconds']) for r in runs)/3600:.2f} 小时，"
             f"累计 {sum(int(r['samples']) for r in runs):,} 次样本呈现。"
             "并行单元时间相加描述训练成本，显卡共享与CPU派发也影响计时。"
             "每个F_phys独立训练并由源验证选模，全部source封存后进行统一目标预测。",
             "",
             "F0以30份认证正常预测直接复用。历史O、Mamba3-Direct及TimeV2沿用原输出和数值后端。"
             "v3四域机制证据使用11、22、33。上述十域种子经过历史选择，目标来源已有研究曝光。"
             "网络部署张量为VIQ与mask。上游静态容量筛选参与掩码形成，坐标仍是供应记录槽位。",
             ""]
    historical = read_table(p / "HISTORICAL_TRAINING_COST.csv")
    text += ["| 复用模型 | 原训练回执覆盖 | 原成功更新 | 本轮新增成功更新 |",
             "|---|---:|---:|---:|"]
    for model in MODELS[1:]:
        entries = [r for r in historical if r["model"] == model]
        verified = [r for r in entries if r["status"] == "VERIFIED"]
        history_updates = sum(int(r["successful_updates"]) for r in verified)
        text.append(f"| {model} | {len(verified)}/{len(entries)} | {history_updates:,} | 0 |")
    text += ["", "原训练回执记账随[历史成本表](../../results/sr111_publication_10lodo_v4/HISTORICAL_TRAINING_COST.csv)交付。", "",
             "### 同设备推理", "",
             "使用HUST折seed31415的认证checkpoint和原源验证顺序中的前8块电池。"
             "下表测量端到端同步墙钟时间。缓存前向以GPU驻留的标准化输入起算，在线F_phys包含物理VIQ视图构造。"
             "峰值为进程内PyTorch的allocated统计。共享服务器及单一来源输入限定了延迟比较的适用范围。", "",
             "| 模型 | 推理范围 | batch | 中位延迟 ms | P95 ms | 峰值 MiB | 重复数 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        path = p / "timing" / f"{model}.json"
        if not path.exists():
            text.append(f"| {model} | 无有效测量 | NA | NA | NA | NA | 0 |")
            continue
        timing = c.read(path)
        assert timing["status"] == "COMPLETE" and timing["arm"] == model
        for row in timing["timings"]:
            scope = ("缓存前向" if row["scope"] == "GPU_resident_preprocessed_to_queries"
                     else "在线物理VIQ输入")
            text.append(f"| {model} | {scope} | {row['batch']} | {row['median_wall_ms']:.3f} "
                        f"| {row['p95_wall_ms']:.3f} | {row['peak_allocated_bytes']/2**20:.2f} | {row['repeats']} |")
    text += ["", "Mamba3-Direct保留官方BF16内核及FP32状态，TimeV2保留逐电池FFT选择。"
             "参数数量和缓存前向只覆盖部署代价的一部分。", "", "## 论文定位", ""]
    delta = float(main.get("F0",main["F_phys"])["MAPE"]) - f
    text.append(
        f"F_phys相对匹配F0的十域变化为 {delta:+.4f} 个百分点。"
        + ("该差值描述固定观测表示在十域宏平均中的经验增量，逐来源、种子与窗口结果限定其适用范围。"
           if delta > 0 else "十域结果限制了四域机制增量的推广。论文应将贡献限定为可核验的观测构造和条件性收益，并保留更弱的十域结果。"))
    text += ["", "十域F0比较仅有1234种子同向改善。另六来源宏平均略降。"
             "按电池等权，支持子集的改善为0.0953个百分点，无支持子集为1.0360个百分点。"
             "RWTH的48块全部无物理支持，该折相对F0仍改善1.4921个百分点。"
             "独立训练改变了共享路径，这部分效果无法直接归给物理通道在推理时的作用。",
             "", "同电池分析揭示近端与尾段交换。HUST的44块同支持电池由近端恶化0.0694转为尾段改善0.8623个百分点。"
             "HUST的变化量MAE上升，起点与变化误差相互抵消得更多。"
             "MICH相对F0的平均起点低估扩大0.00529 SOH。"
             "ISU尾段相对F0有很小的均值收益，但46块中28块恶化，相对Mamba3-Direct仍差9.5634个百分点。",
             "", "**研究决定**。保留原SR-111作为十域等权主基线。"
             "论文可写受观测支持约束的表示构造与四域机制增量，并给出十域的泛化边界。"
             "本轮经验结果的置信度为高，150单元的队列、标签、支持和分数通过复算。"
             "在未知来源上推广该增量的置信度为低，种子经历史选择且十来源均已有研究曝光。",
             "", "本文模型采用观测残差增强的普通FUSE，再接跨记录Mamba和解析Flow。"
             "潜状态物理辨识置信度低，现有实验支持的是观测条件、表示选择与预测风险之间的经验关系。",
             "",
             "## 交付", "",
             "- [中文论文初稿](paper/MANUSCRIPT_ZH.md)、[引用表](paper/REFERENCES_ZH.md)及[五模型主表](paper/TABLE2_MAIN.csv)。",
             "- [参数、源选模与更新](../../results/sr111_publication_10lodo_v4/RUNS.csv)和[历史复用表](../../results/sr111_publication_10lodo_v4/REUSE_TABLE.csv)。",
             "- [逐域逐seed六窗口](../../results/sr111_publication_10lodo_v4/DOMAIN_SEED_WINDOW.csv)、"
             "[同电池近远端](../../results/sr111_publication_10lodo_v4/SAME_CELL_HORIZONS.csv)和"
             "[分解](../../results/sr111_publication_10lodo_v4/ANCHOR_CHANGE.csv)。",
             "- [数据与支持](paper/TABLE1_DATA.csv)、[逐域风险](paper/TABLE3_DOMAINS.csv)和"
             "[模型图](paper/figures/fig1_architecture.png)、[误差分解图](paper/figures/fig4_error_components_and_tail.png)。"
             "图2原始观测及图3的29块固定样本轨迹随私有工件保留。",
             "- [原四域配对控制和OFF](https://github.com/fallenplum/PCSA/blob/12fcf6869bc57b3fbcf1dec96163b8b47dd4222d/research/sr111_physical_value_v3/report/FINAL_REPORT_ZH.md)。",
             ""]
    (c.REPORT / "FINAL_REPORT_ZH.md").write_text("\n".join(text), encoding="utf-8")
    print("FINAL_REPORT_WRITTEN", flush=True)


if __name__ == "__main__":
    report()
