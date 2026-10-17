# C：BatLiNet 与 IC²ML 原文、官方实现及迁移边界

审计任务标识为 `research_review_20261017`，实际查阅延续至 2026-10-18（Asia/Shanghai）。本轮只阅读公开文献、固定版本源码及已有 PCSA 报告；没有训练，没有读取新的原始电池数据，没有访问最终 outer test。结论对应所列版本，不代替论文结果复现。

## 先给结论

1. **BatLiNet 原方法在跨电池分支推理时需要 source 参考电池的已知寿命标签；不需要把参考电池整段未来曲线作为网络输入。** 把标量寿命差改为逐时距 SOH 差，必须额外定义参考轨迹、共同坐标和真实标签支持；原论文没有验证这一步迁移。
2. **IC²ML 的 1D 与 2D 是同一批观测容量增量的两种组织方式，不能当作新增独立观测。** 官方默认任务是滑动历史 10 圈预测未来 50 圈，既用早期窗口，也用寿命中后段窗口；与 PCSA 前 100 圈一次预测长未来的任务不同。
3. **IC²ML 三任务监督不等于 SOH–RUL 物理一致性约束。** 正文公式和所审代码均没有强制 RUL 等于预测 SOH 轨迹首次穿越 EOL 阈值的约束。
4. 固定 IC²ML 代码还存在明确的实现边界：跨模态 attention 的 key/value 长度为 1，softmax 恒为 1；该模块没有 query 残差或 concat。因此其 RUL 路径的“选择性跨模态交互”在该版本中退化。**这不否定独立的跨 cycle self-attention、整篇论文的实测结果或其他未审版本。**

## 文献版本与实际完成范围

| 对象 | 第一手来源与固定身份 | 本轮实际完成 | 尚未完成/限制 |
| --- | --- | --- | --- |
| BatLiNet 正式论文 | Zhang 等，Nature Machine Intelligence 7, 270–277 (2025)，[DOI](https://doi.org/10.1038/s42256-024-00972-x) | 下载出版社正式 8 页 PDF，逐页提取文字；实看印刷 pp.274–275、Eq.4–10 与 Fig.5 | 未复现实验；未读取补充材料全文 |
| BatLiNet 预印本 | [arXiv:2310.05052v3](https://arxiv.org/html/2310.05052v3)，2023-11-24 | 对照 Methods、参考聚合、架构说明 | 早于正式版，不把预印本细节无条件覆盖到正式版 |
| BatLiNet 官方代码 | [Han Zhang / fingertap 仓库](https://github.com/fingertap/BatLiNet)，`b092f578623e45ca337d3a3e72685b8bd349cf47`，2024-12-11 | 稀疏克隆源码、配置；作者账号姓名与论文第一作者一致，README 声明官方实现，当前提交作者为论文共同作者 Xiaofan Gui | 出版社直接指定的是 [CodeOcean v2](https://doi.org/10.24433/CO.8904065.v2)，跳转 capsule/2426768/tree/v2 返回403；未证明 GitHub 与该归档逐字节相同 |
| IC²ML 正式论文 | Huang 等，Journal of Power Sources 666 (2026), 239148；[DOI](https://doi.org/10.1016/j.jpowsour.2025.239148)；[作者机构全文](https://research.chalmers.se/publication/550258/file/550258_Fulltext.pdf) | 下载 12 页机构 PDF（含封面），实看论文 pp.3–5，Eq.1–14 和 Fig.1 | 未复现实验或补充材料；不引用互有差异的摘要/正文数值作为 PCSA 基准 |
| IC²ML 官方代码 | [论文 Data availability 指定仓库](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning)，`f4175d842c90df61a5e007e0cdf7340e66a157fc`，2025-11-17 | 实读模型、loader、训练器、默认参数与数据生成 notebook | 提交早于论文最终接收；不假定这是论文所有实验的唯一执行版本 |

完整文件 SHA256、Git blob 身份、查阅页码与失败请求记录见 `C_BATLINET_IC2ML_SOURCES.json`。第三方全文/源码仅放 `.cache/research_review_20261017/`，不随报告上传。

## BatLiNet：相对表示及参考信息预算

正式论文 Eq.6、8–10 的关键关系可写为：

\[
\Delta x_{ij}=x_i-x_j,\qquad \Delta y_{ij}=y_i-y_j,
\]
\[
\hat y_i^o=w^T h_\theta(x_i),\qquad
\hat y_{i|j}^c=w^T h_\phi(x_i-x_j)+y_j.
\]

直接分支与差分分支采用独立编码器、共享最终线性回归层，联合监督原标签与成对差值。它首先是**带标签历史电池作为参考的相对监督**；不是从当前电池历史误差中求解测试时 adapter。

[固定模型源码 L84–128](https://github.com/fingertap/BatLiNet/blob/b092f578623e45ca337d3a3e72685b8bd349cf47/src/models/rul_predictors/batlinet.py#L84-L128) 明确设置两套 CNN、共享无偏置线性头，给 inter 输出加上 `support_label`；评估时对参考预测取中位数，再与 direct 分支加权。训练和推理参考来自 `dataset.train_data`（同文件 L143–147、L178–190），随机抽样位置见 L217–233。默认 MIX-100 配置为 train support=2、test support=32；不是利用测试电池真实寿命挑最佳参考。正文 Fig.5 的最佳/最差参考分析属于事后诊断，不能照搬成可部署 oracle 选择规则。

还应保留公式/实现差别：正文 Eq.9 对各 pair 的误差求和，所审代码 L115–125 则先对一次采样的参考预测求均值，再计算 MSE；当 support size>1 时二者不严格等价。当前审计不把此代码路径冒称为 Eq.9 全 pair 目标的逐项实现。

| 信息 | 原版训练 | 原版推理 | 若改为 PCSA 轨迹预测 |
| --- | --- | --- | --- |
| 目标电池早期充放电曲线 | 使用 | 使用 | 必须限定当前已观测前缀 |
| 目标电池未来寿命标签 | 仅监督 | 不需要；虽 loader 携带标签，非 loss 的 forward 输出不依赖目标 label | 不能进入 forward、参考选择或门控 |
| 参考电池早期曲线 | 使用 | 从 source-train 取 | 按 fold 固定 bank，排除自身/重复身份 |
| 参考电池已知标量寿命 | 使用 | **需要用于加回** | 仅有标量寿命不能提供 `SOH_j(h)` |
| 参考未来整段轨迹 | 原寿命目标的标注过程可能遍历历史全寿命，但网络无需整段轨迹输入 | 原 scalar forward 不需要 | 若显式加回轨迹则需要 source 有效 future-value；必须披露额外信息预算和 mask |

[特征源码 L63–103](https://github.com/fingertap/BatLiNet/blob/b092f578623e45ca337d3a3e72685b8bd349cf47/src/feature/batlinet.py#L63-L103) 只取指定早期 cycle，将 Q 除额定容量，构造充/放 V、I、两阶段电压差及比值型特征；intra 是同电池跨 cycle 相减，inter 是同 cycle 跨电池相减。**相对表示是可迁移的算子；相对表示包含可转移个体退化信息则仍需对照证明。** 官方 extractor 默认 `max_capacity=1.2`，与正文概述 Q∈[0,1] 不能逐字等同。

代码另有重要语义：MIX-100 的 label 经过 `LogScale → ZScore`（配置 L27–33），`DataBundle` 仅用 train labels 拟合统计量，再在评价时逆变换。因此所审配置学习的是**变换后寿命差**，不应无说明写成原始 cycle 数之差。`RULLabelAnnotator` 默认阈值为额定容量的0.8；未发现阈值穿越时可补为记录终点之后，具体 off-by-one 与 padding 见 [L19–35](https://github.com/fingertap/BatLiNet/blob/b092f578623e45ca337d3a3e72685b8bd349cf47/src/label/rul.py#L19-L35)。不能把这个数据标注规则直接替换 PCSA 的 EOL/有效掩码合同。

优势是明确区分 direct 与 pair 两类监督，可测试关系信息是否超出单电池表征。风险是参考标签信息、参考选择和删失支持改变问题；成对样本共享电池，N(N−1) 不等于新增独立电池。原任务的跨材料结果不能证明从相似前缀到长未来逐点差值的映射稳定。

## IC²ML：论文声明、公式和固定代码分列

正文 Eq.1–2 用同一历史容量采样矩阵分别形成 cycle token 与 `[1,cycles,10]` 图像；Eq.5–6 建模跨 cycle 自注意；Eq.8–10 分别输出历史 SOH、未来轨迹及 RUL；Eq.11–14 是三项监督损失加权，权重为1、1、0.5。这里的“2D 图”是周期×曲线采样点矩阵，**不是新增相机图像，更不是第二套独立传感信息**。[正文 pp.3–5](https://research.chalmers.se/publication/550258/file/550258_Fulltext.pdf)

| 问题 | 正文/图中定位 | 固定官方代码实际路径 | 对 PCSA 的限制 |
| --- | --- | --- | --- |
| RAW 来源 | 从充电电压小区间获取容量增量 | notebook cell0：CC 正电流段，在等间隔 V 网格插值 Q，再减本段首点Q；实际输入为10个容量增量 | 不能称为直接消费原始时间电压，也不等于 canonical RAW 四通道 |
| 归一化 | §3.1 说明除额定容量 | `dataloader.py` L42–49 / L106–112 固定除1000；历史/未来容量也除1000 | 代码目标为容量 Ah 的数值，需额外核对才能称为无量纲 SOH；不同额定容量不可直接混为同语义 |
| 区间 | 强调0.1V区间 | runner 数据路径 V3.6-3.7；随附 notebook 默认 `[3.6,3.8]` | 二者默认不一致，未获数据文件前不能宣称生成器完全复现训练输入 |
| 历史与预测长度 | 未来有限 horizon，另报告扩展到100圈 | `run.py` L25–27：hidden256，context10，horizon50；loader L55–77 遍历所有合法滑窗 | 非仅前10圈、非仅早期预测，更非从100圈直接外推4900点 |
| SOH 输入 | 观测局部曲线估计历史 SOH | forward 只用 capacity_increment；start/end volts 与 tgt_soh 未使用（模型 L129–149） | 没有喂入未来 SOH；也没有使用 PCSA 已知 SOH100 anchor；信息预算必须对齐后再比较 |
| EOL/RUL | 有定义的 EOL 下预测剩余寿命 | loader NCA/NCM 阈值2800mAh，NCMNCA阈值2000mAh；RUL为首个阈值下穿行号减当前行号，除100监督；未下穿时用最后记录行 | notebook 可能删圈，因此行号差不自动等于物理 cycle 差；未来标注、筛除未到阈值电池不应作为部署可观测特征 |
| 联合损失 | 三任务共享信息 | `exp/exp_forecasting.py` L61–78：MSE未来容量 + MSE历史容量 +0.5 MSE RUL | 只有多任务监督；没有阈值穿越等式、单调约束或物理残差 |
| 跨模态交互 | Eq.7、Fig.1 给出融合动机 | key/value先全局池化至单 token，再做 attention；下段给出数学核验 | 不能把该版本的模块名当作有效选择性融合的证据 |

精确代码依据：[模型固定版本](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/blob/f4175d842c90df61a5e007e0cdf7340e66a157fc/models/IC2ML.py)、[loader](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/blob/f4175d842c90df61a5e007e0cdf7340e66a157fc/dataloader.py)、[训练器](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/blob/f4175d842c90df61a5e007e0cdf7340e66a157fc/exp/exp_forecasting.py)、[notebook cell0](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/blob/f4175d842c90df61a5e007e0cdf7340e66a157fc/data-generate.ipynb)。

### 单 token attention 的严格范围

`models/IC2ML.py` L49–56 中 Q、K、V 都为 `[B,1,d]`。因此

\[
 A=\operatorname{softmax}(QK^T/\sqrt d)=[1],\qquad AV=V.
\]

该模块返回值不随 query/context 改变。L145–147 没有将 query 残差或 concat 送回 RUL 头；RUL 因此只通过 CNN value 分支计算。**trajectory 则直接接 context_features，仍有真实跨 cycle self-attention；上述结论不涵盖它。**

独立合成算式检查（没有导入官方训练代码、没有拟合）得到 attention 恒1、输出逐位等于V、Q/K最大绝对梯度均0。记录及 SHA 见来源 JSON。此结果证实算式及所审代码路径，不是论文性能复现或全版本结论。

优势是用相同可观测局部曲线同时检查表征、历史健康估计和有限 horizon 预测；风险是任务/容量单位/滑窗阶段分布不同，原报告误差不能用于 PCSA 排名。若仅保留 Inception 2D 局部算子，要与同输入、同参数普通CNN比较；不能继承原论文整体收益。

## 与旧 PCSA 路线的实质差异与必要控制

本地依据为既有 `report/SAED0_ARCHITECTURE_REPORT.md`、`report/N5*_DECISION.md`、`report/N6_DECISION.md`、`report/n43/N43_MAIN_REPORT.md`、`report/n45/N45_RETRIEVAL_REPORT.md`、`report/n46/N46_FINDINGS_AND_DECISION.md`、`report/smht/SMHT_S0_FINDINGS.md`；这次只读这些报告，不生成新性能结论。

| 可迁移元素 | 与旧路线的关系 | 最低可识别控制 | 当前评审 |
| --- | --- | --- | --- |
| BatLiNet 同电池差分 | SAED 已有首五圈 self-reference 与同容量 global reference；self 未超 global | 相同编码器/参数下 absolute、self、global、错配 reference | 不是新的问题或已成立的个体退化机制 |
| BatLiNet 跨电池差值监督＋共享头 | N45 的 key 是 SOH100、早晚差和线性趋势，再加 SOH Pearson；RAW 只用于身份去重，不进入相似度。BatLiNet 是学习 RAW 差值的有监督 pair 网络，二者不等价 | SOH-only direct；相同信息和容量 direct；正确/错配 pair；无共享头；源均值 reference | N45 负结果不能直接否定 learned RAW differences；后者跨域增量仍未建立 |
| 标量寿命差扩展到轨迹差 | N5/N6 已研究寿命—形状因子；引入 reference trajectory 又触及 N45 的 value 支持问题 | 固定物理坐标、真实共同有效mask、强直接函数；source mean/wrong-value controls | 无原文保证；不可用全寿命归一化暗中传入目标EOL |
| IC²ML 两种 RAW 组织 | PCSA 早已有 RAW 表征；N43 只支持部分同域信号，未证稳定跨域条件增量 | 强 SOH-only；SOH+同RAW；给定SOH分层后的正确/错配RAW | 不能从“新encoder”推出“RAW新增信息” |
| IC²ML 历史 SOH 辅助任务 | N46 B1 已有前缀辅助训练有限方向信号 | 同步预算无辅助、辅助only、完整候选；控制损失加权/更新次数 | 可借鉴辅助监督的检验方式，不能重新主张 PRFA/GLS 有效 |
| IC²ML 未来轨迹直接头 | SMHT 已实测 SOH-only 同容量直接预测，H_FULL 不晋级 | Ridge/MLP/局部CNN、同坐标同Anchor同mask | 仅换网络名不构成机制解释 |
| SOH–RUL 一致性 | 当前 IC²ML 公式并未实现硬一致性 | 若另立项，先定义删失和EOL标签、阈值穿越的可微代理与无约束同容量控制 | 不能以原文授权为由直接增加该模块 |

当前适宜交给 D 阶段的是明确的**问题与必要反证**，不是立即把 pair、2D CNN、RUL head 和旧 adapter 拼接。A 阶段另发现现有 processed SOH 的前缀生成因果性尚未被生成脚本版本与逐文件身份充分证明；因此本文的“可观测前缀”是未来必须满足的信息合同，不是对当前资产已经部署合法的认证。可保留至多一个条件候选，**当前获得训练资格的候选数为0**；先完成 A 的来源闭环，再结合 B 的条件增量证据与 ShiFTS 的独立审计评审。文献存在并不自动解除 N46/SMHT 的 STOP 边界。

## 置信度与未决项

- **高：** 固定源码的输入依赖、50圈默认 horizon、三个监督损失、BatLiNet 加回参考 label、singleton attention 数学结论；均有实际文件和行号。
- **中：** 把局部 RAW 或成对监督迁移到 PCSA 的合理性；仅是可检验假设，尚无本任务新增实验。
- **不作结论：** BatLiNet/IC²ML 在 PCSA 上的最终排名，IC²ML 全部论文实验是否执行当前源码，GitHub 与 CodeOcean v2 是否完全一致，或 RAW 是否无信息。

后续若决定复现，先解决容量单位/阈值/坐标、source-only参考身份、滑窗与早期一次预测的差异，再冻结训练矩阵；这份审计本身不代表任何新训练已完成。
