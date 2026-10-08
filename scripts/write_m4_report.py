"""Render evidence tables; interpretations remain bounded by frozen controls."""
import csv
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m4_local_selective_mixing"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(headers, rows):
    return "|" + "|".join(headers) + "|\n|" + "|".join("---" for _ in headers) + "|\n" + "\n".join("|" + "|".join(map(str, row)) + "|" for row in rows)


def main():
    done = read(OUT / "M4_COMPLETION.json")
    assert done["status"] == "DONE"
    gates = read(OUT / "MECHANISM_GATES.json")
    cfg = read(ROOT / "configs/M4_LOCAL_SELECTIVE_MIXING_LOCK.json")
    with (OUT / "MODEL_SUMMARY.csv").open(encoding="utf-8") as f:
        models = list(csv.DictReader(f))
    def effect_row(name, g):
        return (name, f"{g['mean_gain_pp']:+.6f}", f"{g['positive_pairs']}/12", f"{g['positive_fold_means']}/4",
                f"{g['positive_seed_means']}/3", f"{g['unique_battery_improved_fraction']*100:.1f}%", g["status"])
    model_table = table(["模型", "MAPE %", "可训练参数", "h50 %", "h400 %", "long %"],
        [(r["variant"], f"{float(r['dataset_macro_mape_percent']):.6f}", r["active_trainable_parameters"],
          f"{float(r['h50_mape_percent']):.6f}", f"{float(r['h400_mape_percent']):.6f}", f"{float(r['long_mape_percent']):.6f}") for r in models])
    effect_table = table(["比较/效应", "平均gain pp", "正配对", "正配置均值", "正种子均值", "去重电池改善率", "门槛"],
        [effect_row(k, g) for k, g in gates.items()])
    fold_table = table(["比较", *cfg["folds"], "最大source域回退 pp", "失败条件"],
        [(k, *(f"{g['fold_mean_gain_pp'][f]:+.6f}" for f in cfg["folds"]),
          f"{g['maximum_source_domain_mean_regression_pp']:.6f}", ", ".join(c for c, passed in g["checks"].items() if not passed) or "无") for k, g in gates.items()])
    passed = ", ".join(done["passed_contrasts"]) or "无"
    decisions = []
    for label, name in (("局部卷积", "LOCAL"), ("输入依赖B/C整条路径", "BC_INPUT_PRODUCT"),
                        ("B*C相对普通B/C变换", "BC_PRODUCT_VS_ADD"), ("动态Δ相对固定系数", "DELTA_DYNAMIC"),
                        ("softplus Δ相对sigmoid普通门控", "DELTA_SELECTIVE_VS_SIGMOID")):
        g = gates[name]
        wording = "达到本轮稳定收益研发门槛" if g["status"] == "PASS" else "未达到本轮独立收益门槛"
        decisions.append(f"- **{label}：{wording}**；gain={g['mean_gain_pp']:+.6f}pp，{g['positive_fold_means']}/4配置、{g['positive_pairs']}/12配对正收益，去重电池改善{g['unique_battery_improved_fraction']*100:.1f}%。")
    replay = read(ROOT / "audit/M4_SELECTED_WEIGHT_REPLAY.json")
    excluded = read(ROOT / "audit/M4_EXCLUDED_ARTIFACT_PRESERVATION.json")
    process = read(ROOT / "audit/M4_PROCESS_STATUS.json")
    assert replay["status"] == "PASS" and process["status"] == "EXIT_ZERO"
    text = f"""# M4.0 — Local Selective Mixing Mechanism Audit

**DONE：{done['formal_fits']}/{done['formal_fit_budget']}次新训练、三种子、四source-validation配置；通过冻结门槛的比较/效应：{passed}。**

本轮停止新的Horizon Correction，审计非递推Mamba局部结构。所有结论仅为开发集证据，未执行outer LODO、Na/Zn或电池专属新模块。

## 有效、未获支持与未检验的机制

{chr(10).join(decisions)}

“未获支持”不等于普遍无效或等效；“有效”仅指相对本轮特定重新训练对照达到研发门槛。z门控、gated RMSNorm、输出投影、SOH anchor与pooling未在本轮独立消融，状态为**UNKNOWN**，不能把剩余增益自动归给它们。

## 第一性原理与实际执行

逐周期reset使跨周期SSM carry不可用，局部卷积仍连续。由官方单步公式推导当前输出为`x*(D+Δ*(B·C))`；local、B/C、Δ可分别提供邻近周期信息、双线性交互与动态重标定。推导不等于收益证据。

本配置ngroups=1，因此reset后的B·C是一个当前周期标量，结合4个Δ形成4个head系数，不能称为64维跨周期退化记忆。gated RMSNorm会近似抵消共同的正缩放（有限epsilon使其不是严格不变）；不同head的相对系数与符号变化仍可保留。因此B/C或Δ随输入变化，不自动意味着预测获得独立收益；需结合重训配对和相对head系数诊断。Δ在本reset审计中是正门控系数，不具备已验证的物理时间或退化速率含义。

模型审计采用8种L/B/D全因子重训与2种普通变换；统计审计采用配置/种子配对、source域、时距和去重电池；工程审计核验官方kernel、参数梯度、数据身份和恢复。协议见[M4训前协议](M4_LOCAL_SELECTIVE_MIXING_PROTOCOL.md)。

实际120次fit、{done['epochs']}epochs，训练循环wall总和{done['training_wall_total_s']:.2f}s；流水线尝试{len(process['attempts'])}次，最终exit0；记录AMP同batch降scale重试{done['amp_overflow_count']}次。无需把重试解释为新的优化restart。源码冻结提交`{read(ROOT / 'audit/M4_EXECUTION_SOURCE_COMMIT.json')['head']}`。

最终预检24PASS、0FAIL/ERROR/SKIP，初次2项导入路径失败日志保留。完整对照同权重FP32前向与M1原reset一致；每个可训练参数张量有有限非零梯度；local-off没有相邻周期依赖，static B/C或Δ输入变化不影响对应系数；原始数据谱系与M1完全一致。

另有V1初始化实现错误：补偿层全局manual_seed改变CUDA dropout RNG，初次14个已完成fit及1个部分fit全部归档排除，其中11个曾作为早期执行证据推送。修正为独立CPU Generator后，30个模型×seed的CPU初始state与V1逐字节相同，CUDA RNG均保持不变；架构/门槛/预算未改，全部120正式fit重新从scratch运行。归档已完成fit另消耗{excluded['completed_epochs']}epochs/{excluded['completed_wall_seconds']:.2f}s，不计入上述120有效fit或收益表，部分fit另保留而未并入该计算量；负面证据不删除。修正根据代码审计而非性能。

所有模型从scratch训练：K100 RAW+SOH、原cycle encoder、position、masked mean pooling、SOH100 anchor一次、原128-query Direct Head/5000插值。官方SSD scan使用每周期独立seq_idx，A_log16参数冻结。没有post-hoc删层、趋势修正、新损失、预训练或未来信息输入。

## 容量与训练公平性

Local-off=k1卷积+token MLP4；B/C-off=单个静态gain+token MLP66；Δ-off=静态softplus bias+token MLP2。替代MLP均128→hidden→128、SiLU、无bias、只处理当前token，参数实际参与前向。

相对完整模型631424参数，最大容量误差约0.082%，低于冻结1%。BC_ADD保留所有B/C投影/卷积坐标，使用`sum(silu(B)+silu(C))/sqrt128`；DELTA_SIGMOID同dt投影/bias，仅softplus换sigmoid，仍是输入依赖门控。

所有fit共享encoder/head初始哈希、原始split/stats及共同epoch批次顺序；AdamW lr3e-4/wd1e-4、B32、clip1、40epochs/patience10、AMP FP16前向与FP32 loss/验证。按source-validation域等权未来MAPE选epoch，各模型早停实际epoch可不同，但预算/选择规则相同。

## 全模型结果与时距

{model_table}

总体按source域、配置、seed等权。h50/h400为预测起点后累计区间；long为未来>400，按有效长度使用可用电池，其覆盖与总体不同。详细CELL_METRICS和SOURCE_DOMAIN_METRICS保存各配置/种子结果、误差、有符号偏差和域风险。

## 配对、主效应与交互

{effect_table}

gain>0表示候选降低误差；二阶交互为`E10+E01-E11-E00`，对第三组件状态平均；三阶为二阶协同随第三组件改变的差。7项factorial效应与5项完整模型条件配对分别报告，不相互替代。

门槛为mean≥0.03pp、4/4正配置均值、≥9/12正配对、≥2/3正seed、≥50%去重电池改善、最大配置平均回退≤0、最大source域平均回退≤0.15pp；均在正式训练前固定。是研究资源分配门槛，无显著性/等效性主张。

## 四配置风险与失败条件

{fold_table}

## 逐电池与系数使用

共有{done['unique_validation_batteries']}个物理ID、{done['four_fold_battery_appearances_without_seed_repeats']}次配置出现。逐电池先平均种子、再平均其出现的配置；PHYSICAL_BATTERY_EFFECTS.csv保留全部收益分布。不能把配置重复、种子或未来点当成额外独立电池。

全部{replay['selected_cells']}个所选权重重新构建模型并FP32复算，初始完整state身份核验通过；per-battery MAPE与原文件绝对差<{replay['per_battery_absolute_tolerance']}。完整/普通B/C/sigmoid模型记录{replay['trace_rows']}条电池×层系数记录，包括Δ周期变化、B/C内积变化及选择项/D比例。系数变化仅证明使用，不证明收益、因果贡献或SEI/LLI/LAM物理状态。

![配对和交互](figures/m4_local_selective_mixing/M4_PAIRED_COMPONENT_AND_INTERACTION_EFFECTS.png)

![电池覆盖](figures/m4_local_selective_mixing/M4_UNIQUE_BATTERY_COVERAGE.png)

![全因子误差](figures/m4_local_selective_mixing/M4_FACTORIAL_MAPE.png)

图中点为四配置均值、菱形为总体均值，不是置信区间；绿色只有全部门槛通过时使用。PNG/SVG/PDF和源CSV/脚本均保留。

## 优势

重新训练全因子与普通变换对照；实际前向参数容量匹配；同输入/anchor/head/选模；官方scan与三种子；56物理电池覆盖而非仅均值；完整权重重放、哈希及恢复核验。

## 劣势（风险）与置信度

等参数不等函数类或有效自由度。替代MLP改变初始化幅度和表示方式；B/C静态对照同时删除其卷积分支，因此整条路径收益不自动证明B*C本身必要，需结合BC_ADD。k1/k4算子不同，BC_ADD尺度与双线性不同，sigmoid/softplus范围不同；不能把门控比较直接解释为SSM动力学优势。

静态B/C和Δ与D skip存在可合并/不可辨识自由度，非零梯度不能保证所有参数代表独立函数自由度。完整模型条件效应与平均主效应可能不同，负交互不等于组件普遍有害。

验证集已被M0–M3复用并承担checkpoint selection，本轮多项比较没有新增独立外部测试。三种子检查优化稳定性，不能消除电池样本依赖。执行正确性/文件与数值复算置信度**高**；机制收益为特定对照下的开发结论，外部泛化和物理归因置信度**低/未检验**。

## 停止边界与复核

本轮电池专属新模块和Horizon Correction均NOT_RUN。门槛通过项只为后续单独冻结设计提供依据；未过项停止独立机制收益主张，不继续堆叠模块。没有根据结果调整趋势窗口、训练预算、损失或容量。

```bash
python scripts/run_m4_local_mixing.py --preflight
python scripts/run_m4_local_mixing.py --smoke --resume
python scripts/supervise_m4_pipeline.py
python scripts/replay_m4_selected_models.py
python scripts/verify_m4_delivery.py
python scripts/verify_m4_delivery.py --evidence-only
```

完整复核需原canonical数据、官方CUDA环境和本机selected_model.pt；Git只含代码、日志/manifest、轻量指标、报告和图，不上传原始数据/权重/cache。evidence-only复算门槛与文件身份，但不能证明外部重训成功。

## 拓展思考 / 你可能想知道

“组件有效”还应区分信息范围、交互形式与函数容量。若整条B/C路径有收益但B*C不优于普通变换，应保留输入依赖表示的观察，暂停双线性或状态选择特有机制的创新主张；若交互通过而单项未过，后续研究应限定在该组合上下文。
"""
    path = ROOT / "report/M4_LOCAL_SELECTIVE_MIXING_REPORT.md"
    path.write_text(text, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
