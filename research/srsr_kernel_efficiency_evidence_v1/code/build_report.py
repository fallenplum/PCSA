"""Write the evidence report from validated aggregate JSON files."""
import json
from pathlib import Path


folder = Path(__file__).resolve().parent
public = folder / 'public'
summary = json.loads((public / 'EFFICIENCY_SUMMARY.json').read_text())
rows = {row['model']: row for row in summary['rows']}
table = []
for row in summary['rows']:
    label = row['model'].replace('__deployment', ' 预测导出')
    status = '结构权重†' if row['weights_status'].startswith('ARCHITECTURE_ONLY') else 'selected'
    table.append(f"| {label} | {status} | {row['total_parameters']:,} | "
                 f"{row['batch1_median_ms']:.2f} | {row['end_to_end_batch1_median_ms']:.2f} | "
                 f"{row['batch32_throughput_cells_s']:.0f} | {row['batch32_peak_tensor_MiB']:.1f} |")
sr = rows['SR-111']
pm = rows['Vanilla-Mamba2-Flow']
bmf = rows['BatteryMFormer-VIQ__deployment']
ic = rows['IC2ML-VIQ__deployment']
controls = json.loads((public / 'DEPLOYMENT_PHASE_CONTROLS.json').read_text())['rows']
control_table = '\n'.join(
    f"| {row['model']} | {row['batch1_median_ms']:.2f} | "
    f"{row['end_to_end_batch1_median_ms']:.2f} | {row['batch32_median_ms']:.2f} |"
    for row in controls)
bmf_reduction = (1 - sr['total_parameters'] / bmf['total_parameters']) * 100
ic_reduction = (1 - sr['total_parameters'] / ic['total_parameters']) * 100
report = f"""# SRSR 局部核解释与统一推理成本证据

2026-11-10。本轮新增神经训练为零，optimizer 更新为零。部署导出的反向计算仅检查输出图连通性，没有执行参数更新。本轮主要回答面向 DASFAA 的两个证据问题。

## 研究结论

**SRSR 的局部尺度约束已由真实 selected 模型的执行算子核验。现有 source-validation 子集没有提供该行为稳定解释预测收益的证据。SR-111 的参数规模优势成立，普遍推理速度、吞吐和显存优势的主张未获得支持。**

| 主张 | 本轮判断 | 置信度及范围 |
|---|---|---|
| 自参考视图生成 Δ/B/C，使局部选择核对共同 I/Q 缩放不变 | 支持 | 高，限参考有效、支持不变的条件和已执行尺度网格 |
| 原 PM16 的核尺度敏感性越强，SR-111 获益越多 | 证据不足 | 低，平均相关接近零，条件区间跨零，种子方向混合 |
| SR-111 是小参数量轨迹模型 | 支持 | 高，100,525 个参数，FP32 参数存储约 0.383 MiB |
| SR-111 推理普遍优于所比较 baseline | 未支持 | 多个对照延迟更低、吞吐更高或 tensor 显存更小 |
| 现有测试证明了真实嵌入式 BMS 部署优势 | 证据不足 | 当前只测共享桌面 RTX 4060，硬件与现场条件覆盖有限 |

## 第一类证据的覆盖与真实性

计划为 PM16 与 SR-111 各 10 折、三个既定种子。实际恢复 54/60 个 selected 模型，其中 SR-111 为 30 个，PM16 为 24 个。PM16 的 seed 2024 在 CALCE、MICH、SNL、Stanford_2、Tongji、UL_PUR 六折缺少 selected 权重，其状态独立保留。全量 source 预测重放的 54 项输入、标签、支持均一致，query 与原 source archive 的最大差为零。

每折按固定电池哈希选择最多 32 块 source-validation 电池，记录位置固定为 1、5、10、20、40、60、80、100。两相位沿用缓存编号，局部四个 head 各有 15×15 因果核。总计 1,728 个电池／模型／种子／外折观测、768 个两模型配对观测。去重后仅有 56 块电池，种子平均后有 320 次电池／外折／来源出现。各 source 池重叠，统计保留同电池的重复结构。本次参考全部有效，fallback 的真实行为缺少本轮样本支持。

真实 Δ/B/C 从原卷积、SiLU、softplus 和 mask 后提取。捕获开关保持预测逐位相等。独立 NumPy 核与 PyTorch 核最大差 4.44×10⁻¹⁴，核乘内容与真实 FP32 SSD core 的重构最大绝对差 1.44×10⁻⁴、相对 Frobenius 差 6.19×10⁻⁶。此处 core 扣除了 D skip，后续门控归一化、投影、残差和历史编码分别保留。

共同尺度干预只改变合法物理 I/Q，固定 mask、上游相位筛选、source scaler 和模型。尺度为 0.5、1、2。PM16 的逐电池核敏感度中位数为 0.4553，四分位数为 0.2693、0.6544。SR-111 的 Δ/B/C 和完整局部 K 变化均为零。K 包含负值，按有符号线性混合核解释。[Mamba-2 原论文](https://proceedings.mlr.press/v235/dao24a.html)

原始内容、输出门、残差和路径长度仍接收原视图。共同两倍缩放下，SR-111 的单电池最大 query 变化在上下文中的 native SOH 中位数为 0.05095、最大值为 0.27598。局部选择约束与整模型幅值依赖同时存在。

### 选择行为与实际风险的重复关系

预先固定本轮分析变量为 PM16 核敏感度，以及同电池 PM16 MAPE 减 SR-111 MAPE。在外折／真实来源内部计算 Spearman 相关，每个上下文至少五块电池。先平均已有配对 seed，再对支持上下文等权。70 个外折／来源上下文中 28 个满足相关支持。

平均相关为 **ρ＝−0.0241**，10,000 次电池 cluster bootstrap 的条件 95% 区间为 **[−0.1809，0.1431]**。这使用固定经验 rank 的快速条件区间，并将同一电池在重叠上下文中的抽样次数绑定。对 28 个具有重复 seed 支持的上下文，六个全部正向、四个全部负向、17 个正负混合、一个含零相关。

同一诊断子集上的外折／来源等权 MAPE 收益为 −0.03793 个百分点，条件区间 [−0.08775，0.01385]。该子集的结果保留了反例。它的样本和权重与正式 target 主指标不同。本轮关联属于事后描述性机制分析，区间覆盖范围限于已拟合模型和现有 source 电池，训练搜索、未知来源与历史 target 开发曝光分别保留限制。收益含基线误差，公开表同时提供基线难度关联及 partial rank 分析。

[完整核解释](KERNEL_INTERPRETATION.md)，[核与分支图](figures/local_kernel_source_atlas.svg)，[来源／种子关联图](figures/kernel_gain_by_source_seed.svg)。图固定同一个 checkpoint 的局部坐标，B/C 不跨 checkpoint 混合平均。公开幅值图采用 abs(mean signed K)，并保留支持不足来源。

## 第二类证据的统一口径

同一份 HUST 外折 source-validation 的 32 个 VIQ 前缀，网络 FP32、eval、inference_mode、TF32 关闭、CPU intra-op 两线程。全部模型使用相同输入形状 batch×100×2×150×3、128 query、相同冻结 scaler 与合法 mask。每个 batch 为三轮、每轮十次预热和三十次计时，保留 90 个样本。主 batch 为 1、8、32，另计 batch1 从物理 VIQ 到 CPU dense5000 输出的端到端时间。

网络前向计时使用已驻留 GPU 的输入，端到端计时包含参考构造、标准化、传输、网络、正确单位转换及插值。网络为 FP32，参考分位数与 CPU 插值沿用 FP64。同步串行批处理吞吐与在线并发服务有不同边界。参数、输入、scaler、权重及计时配置哈希均已验收匹配。

共完成 11 份完整包装器测量，另完成两份相同 selected 权重的预测导出测量。BatteryMFormer 移除 teacher-only 编码／解码，IC2ML 跳过与正式 query/anchor 无依赖的历史 SOH／RUL 辅助支路。两份导出在 32 块 source 电池上均保持 query、anchor 逐位相等，保留参数全部具有该输出的梯度路径。正式导出成本使用独立纯推理进程，验收反向计算在另一进程完成。

### RTX 4060 Laptop 实测

| 模型 | 权重身份 | 注册参数 | B1前向 ms | B1端到端 ms | B32电池/s | B32峰值 tensor MiB |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

数值为墙钟中位数，吞吐按累计同步墙钟计算。† 表示 selected 权重在归档位置缺失，使用同一冻结构造器的结构权重测架构成本。五项分别为 CPTransformer、PatchTST、iTransformer、CPMLP、TimeMixer++，对应延迟具有权重身份限制。TimeMixer++ 的 FFT 路由还可能依赖已学习表示。其成本可作结构描述，精度—成本联合主张需要对应认证 selected 模型。本轮没有形成跨模型准确率—成本榜单。

前十一行来自主测量阶段，两份预测导出来自其后的独立纯推理测量阶段。在后一阶段还按相同配置重测 SR-111 和 PM16，保留全部轮次，未挑选每个模型最快一轮。

| 后阶段控制 | B1前向 ms | B1端到端 ms | B32前向 ms |
|---|---:|---:|---:|
{control_table}

共享桌面下 PM16 的端到端观测随阶段存在明显波动，因此跨阶段微小延迟差异只作描述。SR-111 在两次观测中均没有形成全面速度优势。完整逐次计时与后阶段控制独立保存。

两份预测导出计数与完整包装器分开呈现。SR-111 相比 BatteryMFormer 预测导出少 **{bmf_reduction:.2f}%** 参数，相比 IC2ML 预测导出少 **{ic_reduction:.2f}%**。SR-111 与 PM16 参数完全相同，其双视图增加实际计算。在本次观测中，SR-111 的 batch32 前向比 PM16 慢 **{(sr['batch32_median_ms']/pm['batch32_median_ms']-1)*100:.2f}%**，batch32 峰值 tensor 为 {sr['batch32_peak_tensor_MiB']:.1f} MiB，PM16 为 {pm['batch32_peak_tensor_MiB']:.1f} MiB。

SR-111 单电池前向为 {sr['batch1_median_ms']:.2f} ms，端到端为 {sr['end_to_end_batch1_median_ms']:.2f} ms，端到端 p95 为 {sr['end_to_end_batch1_p95_ms']:.2f} ms。其单电池 tensor 峰值为 {sr['batch1_peak_tensor_MiB']:.2f} MiB。参数存储小，但多个对照在端到端、吞吐或大 batch 显存上更有利。

MambaSL 的归档注册参数为 2,738,184，Mamba3-Flow 为 163,349，身份依据保存在独立覆盖文件。本机缺少其认证源缓存与 CUDA／Triton 依赖，延迟保留缺失。Mamba3 原内核还使用 BF16 与 FP32 state，和当前全 FP32 网络表有精度边界。[官方 Mamba 覆盖](OFFICIAL_MAMBA_COVERAGE.json)

### 优势与风险

- **优势**。SR-111 保留 100,525 参数，与 PM16 相同，权重加 buffer 数值存储约 0.413 MiB。真实双视图推理已包含在成本中，在所测 GPU 上一次完整预测为数十毫秒。
- **劣势与风险**。SR-111 的大 batch tensor 开销高于多个对照。共享桌面负载、测量顺序、温度与电源状态影响耗时，细小差异缺少独享硬件确认。参数量和 GPU 观测尚不足以外推嵌入式 CPU、BMS 或长期现场部署。

服务器八卡在测量时存在其他工作负载，仅保留一项 SR-111 A6000 共享设备 pilot。正式跨模型比较全部来自同一本机 4060。当前实现使用显式 L×L dense SSD，局部长度 15、跨记录长度 100，其实际成本具有二次长度部分。完整 FLOPs 未完成算子全覆盖统计，相关字段保留缺失。

[效率协议](EFFICIENCY_PROTOCOL.md)，[完整聚合表](EFFICIENCY_SUMMARY.csv)，[实测成本图](figures/efficiency_complete_wrapper_overview.svg)，[导出一致性](PREDICTION_ONLY_EXPORT_ACCEPTANCE.json)。

## 本轮发现的历史报告错误与处置

**上一轮 supplemental baseline 归档存在真实错误，已经发布更正。** 80 个新增 native 单元的输出单位、source 选模、早停和 target 评分失配。归档 S-Mamba 和 SambaMixer 的两个实现还改变了官方核心，已更名为 Custom-BiMamba2-FFN 和 Custom-Mamba2-MLP，暂停其官方准确率比较。iTransformer／CPMLP 拼接三种子的组成也不一致。此前发布的综合准确率排名暂停引用。

本轮只做零训练审查与成本测量，没有恢复受影响的训练轨迹。selected 的正确单位重打分无法自动修复错误 source 选模与早停。40 个较早复用单元保留历史执行身份独立确认状态。NORM／FUSE 另行核验 60 个既有回执，原评价记录的快照重放合计 2,079，恢复与评分最大差均为零，encoded／FP32 路径与上述故障分开记录。

[完整更正](PRIOR_RESULT_CORRECTION.md)。原报告和原数值留作历史记录，新增醒目有效性入口。本轮未增加模型训练。

## 论文可采用的表述与后续判断

可采用的机制表述为“自参考选择路由对局部 SSM 的输入依赖施加了可数值核验的共同尺度约束，同时保留幅值内容路径”。可采用的效率表述为“SR-111 是约 0.10M 参数的轨迹模型，相比本任务适配的若干强基线具有显著更小的参数存储”。实际延迟、吞吐和显存以表中设备与实现边界呈现。

“该尺度约束稳定解释跨来源增益”“整体部署效率领先所有 baseline”“恢复了真实物理退化记忆”等更强表述缺少当前支持。DASFAA 稿件的核心机制证据仍需区分已验证的计算性质和未被稳定关联解释的准确率收益。当前证据支持把参数规模作为次要实证属性，速度优势 claim 应收窄到逐项测得的比较范围。

### 拓展思考

局部 K 的尺度不变性与整模型幅值依赖可以共存。现有反例将问题进一步定位到“局部约束何时有利于预测”，而不是继续重复证明结构上已经确定的不变性。

### 你可能想知道

为何参数少却可能更慢。当前 SR-111 重复计算共享 embedding 和投影，包含多次小算子调用及 dense SSD；基线的较大线性层可以利用 GPU 的并行矩阵计算。参数量决定存储的一部分，延迟还取决于计算图、内存移动、算子实现和请求 batch。

## 保存与复核

公开目录保存源代码、执行身份、合成数学验收、54 份 selected source 重放认证、聚合核图、关联表、全部计时样本、13 份主表成本回执、两份后阶段控制回执及历史结果更正。私有输入、selected 权重、逐电池标签和预测留在本地及授权服务器。

本轮执行记录同时保留 iTransformer 首次缺认证文件的失败、文件补全恢复，以及两份部署导出的验收／计时分进程复测。缓存复用、缺失权重和环境限制均按实际状态记录。公开执行清单在运行结束后汇编，用途为审计，未将其描述为事前外部注册。
"""
(public / 'FINAL_REPORT_ZH.md').write_text(report, encoding='utf-8')
print('REPORT_WRITTEN', len(report))
