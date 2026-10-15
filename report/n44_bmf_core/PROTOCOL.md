# N44-BMF：完整成熟架构的模块审计与最小接口改进

本研究从 N43 提交 a52865ac 开始，独立于已存在的差分注意力 N44 分支。只使用既有 source-internal 任务；K=100、RAW+SOH、原数据/分割/编码、完整未来 SOH 和 MAPE 不变。外层目标域不参与架构选择。

## 成熟模型及公平性边界

母体为仓库完整 BatteryMFormer：Conv1D/PatchNorm/跨循环 MLP 的 SOC View；CyclePatch/Intra-MLP/辅助特征 Embedding 的 Temporal View；4 层 ACDecoder；Top-2 MDPM、轨迹编码/重建、对齐与 gate。采用正式 Baseline 的 d=128、d_ff=d_ffs=128、k_dim=512、8 queries、64 memory slots、kernel=stride=10，因此 SOC token 为30个，而非 TH1 stride5 的59个。

正式 Baseline 和 TH1 必须区分：前者配置为300epochs、patience30、recovery权重100、alignment权重10；后者40epochs、`phase4_trajectory_only=True`、128查询重建。旧结果不覆盖。当前正式 corpus adapter 的 aging-condition 向量为零；这保留 AC 结构，但不提供个体元信息。不能据其消融否定原论文用真实文本元信息的条件机制。

本轮保留完整原生5000输出。所有新增神经网络以**相同的5000点有效未来 masked MSE**作为预测目标；SADT 保留原128点头并经既有插值重建后计算该 MSE。此举避免把成熟5000输出头强行稀疏训练成128点适配。它与 N43 旧查询MSE存在训练权重差别，因此旧 SADT/MLP 只作标注清楚的历史强参考，公平配对使用本轮重新训练的 S0/S1。评价的数据、目标区间与 real-SOH MAPE 未改变。

辅助目标与官方训练代码一致：L=Lpred+100Lrecover+10Lalign。原论文也列出life predictor，但正式代码对BatteryMFormer并未把该损失加入总目标，配置权重为0；本轮不制造额外寿命监督。未来目标只送入 source-train 的训练辅助编码器，推断时不送入。

主比较固定 AdamW LR1.5e-4、WD0、batch32、clip1、CUDA AMP，最多300epoch、patience30，至少40epoch以便报告统一的40-budget诊断。源验证集 macro MAPE选择权重。没有贝叶斯优化、额外重启或按内部域选择学习率。原论文batch128、真实元信息和aging-condition-exclusive划分属于协议差异，不声称逐数复现论文2.248%。

## 第一阶段：机制定位，四域 seed2024

| Cell | 干预 |
|---|---|
| M0 | 完整原模型、重建与alignment |
| M1 | 移除SOC View |
| M2 | 移除Temporal RAW分量，保留相同SOH描述tokens |
| M3 | 同时移除两个RAW分量；SOH仍可用 |
| M4 | 关闭MDPM输出及其alignment，保留轨迹重建目标 |
| M5 | M1与M4组合，检验SOC×MDPM交互 |
| M6 | 只关闭alignment，保留Memory检索 |
| M7 | 完整预测结构，关闭所有辅助目标 |
| S0 | 原SADT头与encoder，同预测loss和预算 |
| S1 | SOH-only小MLP，同预测loss和预算 |

M0/M1/M2/M3检验SOH已知时两种RAW编码的信息贡献与交互，而不是混淆“移除Temporal”与“移除SOH”。M0/M1/M4/M5检验Memory与SOC的组合依赖。关闭模块会减少有梯度参数，必须报告有效参数，不能用未参与forward的参数假装严格等容量。

首轮原定四个任务：outer HUST/inner ISU_ILCC，outer ISU_ILCC/inner MATR，outer RWTH/inner Stanford_2，outer MATR/inner Tongji。均来自N43之前的锁定清单。

## 单一创新假设：PatchNorm之后恢复局部统计信息

只检验SOCPatchEncoder的信息接口。对卷积表示 Z[b,p,k,d]，原结构使用 U=LN_d(Z)，然后沿k以共享MLP聚合到一个SOC token。归一化没有显式输出每个局部区间、每个循环的均值μ与标准差σ。

参考 Non-stationary Transformers（NeurIPS2022）的“归一化后恢复有效统计信息”思想，候选为：

U'=U+W2 GELU(W1[μ,logσ]+b1)+b2；W2=b2=0 初始化。

保持原Temporal MLP和下游所有结构。输入张量/未来监督均不增加。新增网络2→32→128，共4320参数。不是复现NST的tau/delta attention公式，也不声称一般统计恢复本身首创；任务化假设是局部曲线区间×跨循环统计在此接口可能提供独立增量。

第一阶段结果及原生接口核验完成后，才运行：C0真实统计恢复；C1等参数、从已归一化token固定二维正交投影生成的generic correction；C2等参数、同电池内打乱循环对应的统计恢复。C1/C2与C0保持同初始化、参数和预算。固定置换可被部分补偿，不能将其单独解释为因果证据。

LN在epsilon为0的理想情形对正尺度与公共平移不变；实际epsilon使其近似成立。该性质只证明接口可能丢失统计量，不证明被丢的是退化信息。原有Temporal View也可能已补偿，因此必须胜过**完整M0**和强对照才能下结论。

## 晋级条件与停止规则

C0相对M0、C1、C2、S0、S1以及历史SOH-only Ridge，均须四域平均改善≥0.03pp、≥3/4域正向、最大单域负迁移≤0.20pp，才晋级既有六域和seeds42/2024/3407。完整原架构是必要对照，不能只胜过被移除模块的模型。

晋级后全部关键对照均须六域平均改善≥0.03pp、≥4/6域正向、≥2/3seed宏均值正向、最坏域平均负迁移≤0.20pp。只有确认通过才冻结并考虑完整外层LODO；否则停止该接口改进，保留全部负结果，不继续堆叠模块或搜索参数。

每run保存完整收敛曲线、单次最终selected state及预注册40-budget state的独立指标（均只用source-validation选取，各内层评估一次、不用于在两预算之间择优）、参数/有梯度参数、初始化/权重hash、训练顺序和时间。模型/优化器权重仅驻留RAM，按磁盘约束不保存临时文件。原始数据只读复用，不重建处理分支。
