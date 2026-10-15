# BatteryMFormer 逐小网络审计

## 证据及版本

以作者[公开原文](https://arxiv.org/abs/2605.27044) §3、Table3和官方源码为依据。公开源码固定在 `febe174032ad4861fa057b9af23f5bcee8a8fb77`，文件URL与SHA256见 PRIMARY_SOURCES.json。AST核对表明 PCSA N43 的 Attention 与 Decoder 计算定义相同；Model 仅增加 last_source_tokens 记录和显式 trajectory-only 开关，本轮关闭该开关。未把其他自建BatteryMFormer派生模型当原模型。

原文、代码与实验结论分开：下述论文结果为作者自己的四个电池化学/应用域结果，不是本项目四个内部域或外层LODO结果；不能与本项目数字混排。

## 1. 全部小网络的接口与依赖

B为batch，K=100，L=300，d=128，P=30，Q=8，k=512，Nmem=64，T=5000。

| 小网络 | 实际输入→输出 | 数学操作与依赖 | 可证实的限制/需验证的假设 |
|---|---|---|---|
| SOC Conv1D | B×100×4×300 → B×30×100×128 | 四通道卷积，kernel=stride=10，无bias；通道含V/I/Q/既有坐标 | 固定索引patch本身不估计真实SOC，也不执行可变工况对齐；相同patch语义依赖上游采样 |
| PatchNorm | B×30×100×128 → 同形状 | 沿最后128维LayerNorm；mask在其后乘入 | μ/σ没有显式传出。理想LN非单射，但信息丢失是否限制预测必须实测 |
| SOC Temporal MLP | B×30×128×100 → B×30×128 | 100→128(no bias)→GELU/dropout→128→GELU/dropout→1；每channel共享同一网络 | 每局部区间压缩100圈到一个token。它不是Transformer，也没有跨channel的条件聚合；不等于已经证实压缩有害 |
| CyclePatch | B×100×4×300 → B×100×128 | Flatten1200→Linear128 | 每循环线性压缩；不保留显式patch序列，但与SOC View联合后可能补偿 |
| Intra-Cycle MLP | B×100×128 → 同形状，2blocks | Linear128→128、ReLU、dropout、Linear128→128、residual+LN | nonlinear per-cycle处理；不沿cycle轴混合 |
| Feature Embedding | B×100×3 → B×100×128 | Linear投影SOH/CE/EE，加到Temporal tokens | 本轮输入契约RAW+SOH，CE/EE占位为0；不把缺失占位说成真实工况信息 |
| Position/SourceNorm | B×130×128 → 同形状 | Temporal100与SOC30拼接后sinusoidal位置编码、LN | 位置在拼接序列上编码，不等于真实二维SOC×cycle坐标 |
| Condition Encoder | B×1×1024 → B×1×128 | Qwen文本向量后Linear | 原论文用真实元数据；PCSA正式corpus适配器用零向量，只能产生全局bias |
| ACQuery | learnable8×128 + condition projection | 代码用共享128→128 Linear，广播到8queries | 原文Eq13写query-specific W2,i；公开代码为共享向量，不声称完全逐式一致 |
| Self-ACAttention | B×8×128 → 同形状 | 8heads；(QWq+bq)+(cWq+bq)对K作dot product | 条件与query共用投影，bias实际计两次。零元信息时可吸收到普通query的bias；不能验证个体条件机制 |
| Cross-ACAttention | queries B×8×128，source B×130×128 | 同上；原始valid-cycle mask与SOC有效tokens构成cross mask | 基于所有source tokens检索。只有source，不使用未来SOH作为K/V |
| AC FFN/Norm | 4层，每层3个残差规范化 | Conv1d1×1 128→128→128，GELU/dropout | 公布代码的attention dropout对象未施加于softmax；残差/FFN dropout仍生效 |
| Memory Query Generator | B×8×128 → B×512 | Linear128→128、Flatten、Linear1024→512、unit norm | Sequential里没有额外激活，依赖decoder非线性；不将其包装为独立深MLP |
| Top-2 Memory | query B×512，slots64×512 → B×512 | 余弦相似度，Top2 softmax温度1；加权单位化slots | TopK会限制每次更新的slots；原论文需要alignment和recovery共同塑形，不能只关loss就称复现完整MDPM |
| Trajectory Encoder | B×5000 → B×512 | 5000→2500→1250→625→512，前3层GELU，unit norm | 仅训练source未来标签；无标签推断时不调用，不属于inference leakage |
| Trajectory Recovery | B×512 → B×5000 | 单Linear，masked MSE | 原文概括为FFN，公开实现是单层；不能自行补网络后称原模型 |
| Memory Alignment | 两个B×512向量→标量 | mean(1−cos(Vmem,TE(y))) | 无重建约束时不能预设TE标签表征有意义；M6/M7控制其目标依赖 |
| Life Predictor | B×512 → B | Linear | 被计算，但正式训练BatteryMFormer的目标不包含该损失，权重0；本轮不额外启用 |
| Forecast Projection | B×8×128 → B×512 | Flatten→单Linear | 原文Eq28有带GELU的两层形式，公开代码为单层；报告公开实现而非补写理论 |
| Gated Fusion | concat512+512 → gate512 | 1024→256→ReLU/dropout→512→sigmoid；hidden=direct+gate⊙Vmem | Gate不是可解释电化学机制；需结合Memory/aux消融判断依赖 |
| Forecast Head | B×512 → B×5000 | Linear；本项目按锚点加SOH100 | 产生完整原生曲线；无强制单调，不改为低秩或旧失败basis decoder |

`e_layers2`、`cnn_channels`等兼容参数未用于SOC编码器实际层数；不能把改这些值算成有效架构搜索。

## 2. 原论文确实报告了什么消融

以下均为Table3的MAPE (%)，依次为Li-ion/CALB/Na-ion/Zn-ion：

| 原论文变体 | Li-ion | CALB | Na-ion | Zn-ion |
|---|---:|---:|---:|---:|
| 完整 BatteryMFormer | 2.248 | 1.789 | 1.002 | 4.970 |
| w/o SOCView | 2.726 | 2.010 | 1.393 | 6.647 |
| w/o MDPM | 2.497 | 2.158 | 1.252 | 6.133 |
| w/o ACDecoder | 2.560 | 2.449 | 1.243 | 7.722 |
| w/o ACAttention | 2.488 | 2.058 | 1.229 | 7.602 |
| w/o ACQuery | 2.540 | 2.263 | 1.226 | 6.324 |
| w/o LLM | 2.270 | 3.151 | 1.011 | 5.614 |
| CPTransformer-SI | 2.629 | 3.162 | 1.569 | 5.581 |

作者的结果支持在其信息条件与划分下SOC、Memory、条件decoder有贡献；CPTransformer-SI说明只增加同样输入不足以重现其表现。论文没有做本项目所需的Temporal-RAW×SOC-RAW条件于SOH的2×2，也没有单独证明PatchNorm统计恢复或固定patch对齐是瓶颈。不能把后者说成论文已承认的已定位缺陷。

原文§4.2.2承认：增加到25圈以上可能因相邻循环冗余和优化难度而增加误差；§6列出噪声/不规则真实工况挑战。这提供研究问题，并不允许从任一简化失败推出完整方法无效。

## 3. 正式Baseline、TH1和本轮的对应

| 项目 | 正式PCSA Baseline | TH1适配 | 本轮严格内部对照 |
|---|---|---|---|
| 数据划分 | 原正式outer LODO | 原development validation | N43既有source-internal，外层目标硬排除 |
| 训练前缀 | corpus adapter默认可遍历1..100，须按实际runner配置核对 | K=100 | 固定K=100 |
| 输出/预测loss | 原生5000，dense masked MSE | 5000头只抽128点训练/重建 | 原生5000，全部新模型同dense MSE |
| 辅助目标 | recovery100，align10 | 全部关闭 | M0启用；M6/M7按预注册关闭 |
| 最大epochs/patience | 300/30 | 40/10 | 300/30，最低40用于固定预算诊断 |
| 批量 | 128 | 4 | 所有新神经网络32；两条独立串行队列提高利用率 |
| 条件向量 | corpus adapter零1024 | 零1024 | 零1024 |
| SOC patch stride | kernel10 | 5 | kernel10，30tokens |
| SOH/辅助字段 | native corpus字段；物理标准化策略依runner | RAW+SOH适配 | N43 source-train-only标准化；CE/EE零占位 |
| 输出锚点 | 原ABS | 成对ABS/ANCHOR | 所有新模型SOH100 Anchor |

正式已完成Baseline的结果表不修改，不用外层误差选模型。当前源内划分、信息条件和目标权重不相同，因此其数值不能直接复用成当前内部对照；复用的是经核对的原模型与配置。旧N43 Ridge/MLP结果可作同一目标和内部划分下的强预测参考，但其估计器训练目标/预算需注明。

进一步静态追溯：N43 的 `scripts/run_paper_cell.py:baseline_command` 设置 `seq_len=1`、`early_cycle_threshold=100`、`truncate_start_cycle=100`，未设置 `prefixes`；`CorpusDatasetSOH` 在 `prefixes=None` 时展开1..100所有可用prefix。BatteryMFormer也未像CPTransformer-FM那样传入`train_fold_zscore`，使用adapter的`physical_feature_mode=none`默认值。这是已提交runner的代码行为，不是每份历史DONE的命令回执核验；不能将所有历史正式结果概括为同一K100/同一标准化训练。当前新增实验显式固定K100和N43 source-only标准化，未改写历史结果。

SOC语义沿用已经完成的 [N37追溯](../N37_MAIN_REPORT.md)，不重复建数据：canonical V/I/Q存为float16，电流按名义Ah归一化，第四个normalized coordinate不是实测SOC。N37在29个source样本上发现legacy cache key碰撞，capacity分支重建吻合；这不能证明全部corpus只有该分支。即使原始SOC_interval存在，legacy SOC也是协议/容量推断而非直接测量。因此本轮“SOCPatchEncoder”是原模块名，实际实验只可解释为固定局部曲线索引区间，不宣称所有电池patch已物理SOC对齐，也不改动采样轴以制造收益。

原论文目标写为先逐电池对有效点平均再平均电池；公开训练函数实际使用整个batch有效点的sum/sum。当前使用后者，并给所有新增神经网络同样的预测权重，避免悄悄修公式产生额外变量。

辅助网络还有一个优化层面的依赖：本轮沿用全模型`clip_grad_norm_(..., 1)`。因此即使某个消融中recovery网络与forecast图已经断开，裁剪系数仍为`min(1, 1 / ||g_all||)`，可同时缩放预测主路径和辅助路径梯度。M0/M6/M7或去Memory比较包含目标/优化的联合影响，不能只解释为Memory语义质量；没有记录分模块梯度范数，不能仅凭loss标量大小声称辅助梯度主导。C0与完整M0使用同样辅助和裁剪，直接母体比较不额外改变这项设置。

## 4. Literature Gap → 模块 → 可检验创新

| 真实文献问题 | 可迁移部件 | 适用边界 | 本轮决定 |
|---|---|---|---|
| [BatteryMFormer](https://arxiv.org/abs/2605.27044)：SOC局部信号容易被均匀处理稀释；长序列可能冗余 | 双视角、局部SOC token、条件检索与memory | 官方实证带真实条件元信息；本轮条件输入有限 | 先保留完整成熟模型，查清两个RAW视角和MDPM目标依赖 |
| [BatteryLife，KDD2025](https://arxiv.org/abs/2502.18807)：不当跨变量/循环表示与模型适用性 | CyclePatch + intra/inter cycle分工 | 原任务主要寿命标量，不能把其收益直接当完整SOH证据 | 保留其Temporal原编码，不重复N35多尺度结构 |
| [NST，NeurIPS2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4054556fcaa934b0bf76da52cf4f92cb-Abstract-Conference.html)：统一规范化可能移除实例信息，降低注意力区分度 | 原始序列和mean/std经Projector学习tau>0、delta | 原规范化沿time，本轮PatchNorm沿embedding；原tau/delta推导不能照搬 | 只借统计旁路原则，恢复每局部区间每圈的μ/logσ到原Temporal-MLP接口 |
| [DITING，ICML2026](https://proceedings.mlr.press/v306/miao26d.html)：弱早期信号，常规去噪可能删去线索 | 学习embedding中的OT模板、三耦合显化 | 不是固定RAW做差；寿命任务；代码匿名接口此前不可用 | 不从N43固定表示OT负结果否定其全模型；本轮不叠加OT或耦合模块 |
| [PBT，EES2026](https://doi.org/10.1039/d6ee03446b)：异质数据中共享知识和特定老化regime兼顾困难 | BatteryMoE及条件驱动专家、pretrain再target specialization | 需要可用元信息及适配协议，不能假装零标签LODO是原任务 | 不引入dataset ID或目标标签，也不堆MoE |
| [TimeMixer，ICLR2024](https://arxiv.org/abs/2405.14616)：不同尺度模式需不同混合方式 | PDM的多尺度season/trend混合与FMM | 本项目N35/N38已有相近负结果；循环非自然周期时间 | 本轮不重复多尺度搜索 |

## 5. 理论与创新性的明确边界

令Z为单个cycle/patch的128维卷积表征。忽略epsilon时，LN(aZ+b1)=LN(Z)，a>0。因此只看归一化值通常不能唯一恢复μ和σ。这是信息接口的严格非单射性质；实际epsilon带来近似尺度不变。它不是电压曲线中实验室噪声可分离的证明。

新增C0以已观测Z的μ、logσ经4320参数网络恢复到归一化后、跨循环压缩前。末层全零时，完整网络含原生BatteryMFormer为一个参数子空间，初始化相同；优化后无风险保证。C1相同容量但只读取已有归一化token，检验额外函数容量；C2保持统计边际但打乱cycle对应，检验局部演化对应性。必须优于完整M0及Ridge/MLP/SADT后才谈有效。

该加性统计编码只让表示能够依赖μ/σ，并不保证无损重构Z；完整Temporal View也可能已隐含保留这些信息，所以不能从SOC分支的非单射性推出整个encoder已丢掉预测必需信息。CONDITION_AND_NORM_CHECK.json在3个source-train样本上验证了常量条件偏置折叠（预测最大差6.26e-7）及LayerNorm尺度/公共平移近似不变（RMS3.09e-5），没有训练Probe，也没有据此宣称预测收益。

**本轮尚不能声称的创新：** 归一化统计恢复不是新概念；零初始化不是新概念；固定patch、memory或Transformer组合也不是新概念。只有局部cycle×patch统计接口的独立价值、与完整母体的收益及相应消融都复现，才有任务化方法贡献的基础；发表潜力还需新颖性对比与冻结后外层验证。
