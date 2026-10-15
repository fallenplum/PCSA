# N44 实验报告：State-Matched Differential History Attention

## 1. 实际完成范围与结论

本阶段 `screen` 已完成 28 个 cell-task-seed 结果，其中新增 20 个，其他复用经 hash 校验的旧结果；另完成一次 SADT exact reproduction。未改变 N1–N43 结果、数据、输入、K=100、锚点、loss 或评价协议。

主候选 C5 的预注册决策：**未通过，停止状态匹配差分注意力扩展**。本表最低均值为 C3：2.959279%。最低均值不自动赋予机制解释，也不替代预注册晋级门槛。

## 2. 文献到网络的可追踪路径

详细原文来源、模块拆解、适用边界、数学定义和训练前假设见 [DESIGN_AND_LITERATURE.md](DESIGN_AND_LITERATURE.md)。主要依据是 BatteryMFormer 的循环冗余问题、Differential Transformer 的无关上下文注意力问题，以及 TimeBridge 对长期信息保留的区分。DITING 的弱信号动机提供限制条件，不是本轮效果保证。

保留 SADT 全部原路径；只在四层历史注意力旁加入等参数的检索修正。C2 加性检索、C3 非零行和差分、C4 零行和差分、C5 SOH 状态邻域参考、C6 置乱参考状态。当前所有五种结构总参数一致。

严格数学性质：零输出投影保证初始化与 SADT 一致；固定注意力图时，零行和修正抵消常量 value 偏移。两者均不证明整体输入噪声不变性、实验室噪声消除或电化学机理分离。

## 3. 逐域预测结果

所有值为原 real-SOH MAPE（%），四/六个内部域等权。不是旧单阶段 dev 或外层 LODO 结果。

| Cell | ISU_ILCC | MATR | Stanford_2 | Tongji |
| --- | --- | --- | --- | --- |
| C0 | 4.154381 | 2.717895 | 5.088824 | 0.818975 |
| C1 | 4.112134 | 2.739524 | 5.232521 | 1.218994 |
| C2 | 4.083968 | 2.697446 | 5.133908 | 0.844089 |
| C3 | 4.080027 | 2.704887 | 4.236355 | 0.815847 |
| C4 | 4.199195 | 2.716817 | 5.311447 | 0.986687 |
| C5 | 4.153851 | 2.717772 | 4.702215 | 0.786227 |
| C6 | 4.190583 | 2.716404 | 6.059464 | 0.981096 |

## 4. 参数与训练成本

| Cell | MAPE % | 相对 SADT 改善 pp | 总参数 / 有梯度参数 | 平均训练秒 |
| --- | --- | --- | --- | --- |
| C0 SADT | 3.195019 | +0.000000 | 807,652 / 690,784 | 8.00 |
| C1 N41 A8 strong MLP control | 3.325793 | -0.130774 | 1,128,597 / 1,011,729 | 8.16 |
| C2 Matched additive retrieval | 3.189853 | +0.005166 | 1,005,284 / 888,416 | 11.95 |
| C3 Unbalanced differential correction | 2.959279 | +0.235740 | 1,005,284 / 888,416 | 11.37 |
| C4 Zero-sum differential correction | 3.303536 | -0.108517 | 1,005,284 / 888,416 | 13.04 |
| C5 State-matched zero-sum correction | 3.090016 | +0.105002 | 1,005,284 / 888,416 | 13.58 |
| C6 Permuted-state zero-sum correction | 3.486887 | -0.291868 | 1,005,284 / 888,416 | 14.57 |

正的改善值表示 MAPE 下降。C0/C1 的时间取自被复用结果记录，不是本轮同时计时；新结构的时间含训练、验证和 selected-state 诊断，不能据此声称严格硬件吞吐比。相同最大 epoch/patience 不保证实际早停 epoch 一致，逐 run 已记录。

## 5. 机制消融和负迁移

| 候选 / 对照 | 平均改善 pp | 正向域 | 最坏域损失 pp | 通过锁定门槛 |
| --- | --- | --- | --- | --- |
| C5 / C0 | +0.105002 | 4/4 | 0.000000 | True |
| C5 / C1 | +0.235777 | 3/4 | 0.041717 | True |
| C5 / C2 | +0.099836 | 2/4 | 0.069884 | False |
| C5 / C4 | +0.213520 | 3/4 | 0.000955 | True |
| C5 / C6 | +0.396871 | 3/4 | 0.001368 | True |
| C4 / C2 | -0.113684 | 0/4 | 0.177539 | False |
| C3 / C2 | +0.230574 | 3/4 | 0.007441 | True |
| C4 / C3 | -0.344257 | 0/4 | 1.075092 | False |

晋级严格遵循训练前配置：C5 必须同时胜过 C0/C1/C2/C4/C6，平均改善至少 0.03 pp、正向域达到门槛且最坏域负迁移不超过 0.20 pp。没有选择有利域、改动阈值或根据结果重新定义主要候选。

| 待证机制 | 直接消融 | 实测 | 结论 |
| --- | --- | --- | --- |
| 差分检索独立价值 | C4 vs C2 | -0.113684 pp，0/4 域正向 | 证据不足，不成立为论文主张 |
| 真实状态匹配的增量 | C5 vs C4 | +0.213520 pp，3/4 域正向 | 达到本轮筛选标准，仍需独立确认 |
| 状态对应性 | C5 vs C6 | +0.396871 pp，3/4 域正向 | 达到本轮筛选标准，仍需独立确认 |

## 6. 实现与行为证据

- `STRUCTURE_CHECK.json`：三个种子、五个新 cell，共 15 组真实 source-train 输入检查，FP32 eval 和 AMP train 初始化输出差异均为 0。
- `reproduction/C0/.../manifest.json`：SADT 首个任务 selected-state SHA256 与原结果完全一致；MAPE 为 4.154381406179%，不与其他协议 1.8273% 混淆。
- `SCREEN_VALIDATION.csv`：逐 run 文件 hash、逐电池 MAPE 重算、原分割/scaler hash、初始化及训练 sample 顺序检查通过。
- `SCREEN_SELECTED_ATTENTION.csv`：实际 selected state 的每层参考熵、差分幅度、修正幅度和权重范数。没有用这些统计挑选 checkpoint；注意力变化本身不说明预测机制有效。
- `SCREEN_HORIZONS.csv`：按既有真实 SOH 解码和 mask 重算的 horizon 指标，保留每个窗口的有效电池数，不对空窗口填零。
- 原始指标、学习曲线、selected-state hash 和代码全部保留。按磁盘要求不保存临时神经网络/optimizer 权重，复核需要运行相同训练。

## 7. 解释、创新性和下一步

本轮不支持把该状态匹配注意力作为最终网络的核心创新。失败并不说明原论文无效，也不证明所有历史信息无用；它否定的是当前任务、带宽与预算下这一具体模块的稳定独立价值。

相减注意力和零初始化都已有相关工作；本轮任务化变化是用已观测健康状态约束参考检索，并给出加性、非零行和、无状态和错配状态控制。**实现清楚和理论恒等式不能代替实证新颖性。**

C3 为本次筛选中探索性选出的辅助候选，后续单独冻结的确认计划见 [C3_CONFIRMATION_PROTOCOL.md](C3_CONFIRMATION_PROTOCOL.md)，结果见 [N44_C3_CONFIRMATION_REPORT.md](N44_C3_CONFIRMATION_REPORT.md)。此确认不改变本节 C5 的失败判定，也没有重训或扩展 C5。

优势：原预测路径和信息条件保持、容量相同、消融可直接证伪。风险：SOH 相近不保证同退化机制；固定置换可被部分补偿；固定带宽只有一次检验；单种子/少量内部域不能支撑完整 LODO 的论文结论。

置信度：实现与结果文件核验为高；在本轮任务上的经验判断以表内结果为限；对新的目标域及物理噪声解释没有结论。停止扩展该模块；不重跑六 Baseline，不通过增加门控/分支挽救负结果。后续如开启新方向，应先形成不同且可直接消融的检索假设，不能把本轮同一结构换名重跑。

## 8. 复现

Windows 原环境 Python：`D:/Anaconda/envs/tslib/python.exe`；版本见 `ENVIRONMENT.json`。在包含已有 BatteryLife 数据和父阶段结果的同一仓库运行：

```powershell
python scripts/check_n44_structure.py
# 配置已提供；首次建立且不存在 LOCK 时才运行 prepare_n44.py。
python scripts/run_n44.py --stage reproduction
python scripts/run_n44.py --stage screen
python scripts/finalize_n44.py --stage screen
# 仅 SCREEN_DECISION.json 中 promote=true 才允许：
python scripts/run_n44.py --stage confirmation
python scripts/finalize_n44.py --stage confirmation
```

已完成 run 会校验结果后复用。若要全新训练，应使用独立输出目录/干净工作副本，并保留原正式结果。文献公开下载缓存不推送，可通过 `capture_n44_literature.py` 重新获取；URL 与当时 hash 已保留，远端代码后续变更应另记版本。
