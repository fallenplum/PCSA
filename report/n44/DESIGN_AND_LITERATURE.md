# N44：文献驱动的状态匹配差分历史注意力

本文件在 N44 正式训练前冻结。研究问题：在保留 SADT 的健康水平信息和完整预测路径时，历史注意力中的差分检索是否有独立预测价值；利用已观测 SOH 构造参考邻域是否进一步有效？**这些都是待检验假设，不是已成立机制。**

## 1. 既有证据决定哪些模块值得保留

| 现有证据 | 对本轮设计的约束 |
| --- | --- |
| T/TH 系列支持 SOH100 输出锚点；SADT 是成熟 RAW+SOH 对照 | 保留当前输入、锚点、四层历史网络、直接预测头 |
| N41 六域三种子 E3 为 3.242532%，等容量单 MLP A8 为 3.245413%；二者仅差 0.002882 pp，只有一个种子宏均值正向 | 异质分支不是已验证的核心机制；A8 必须作为强预测对照 |
| N42 CRDF 未通过直接拼接、普通差分、错配条件及容量对照 | 不继续包装条件参考生成器，也不增加工况字段 |
| N43 中 SOH 历史简单模型较强，选择性曲线匹配未通过增量信息门槛 | SOH 是已验证的信息来源；不预设“去噪后隐藏退化信息一定存在” |
| N33/N35/N38 的位置、多尺度、双轴结构没有稳定独立收益 | 不再把相同输入重排、增加尺度或参数作为新机制 |

上述跨阶段结果只指导选题。N44 的性能结论只来自同一 source-internal 协议；不得与旧 1.8273% 或正式外层六 Baseline 表直接排名。

## 2. 2025—2026 原文、模块及适用边界

使用 OpenAlex + AnySearch 双源发现论文，以正式会议/出版商页面和原文确定身份。原始检索回执见 `SEARCH_RESULTS.json`，公开文件 URL、下载状态和 SHA256 见 `PRIMARY_SOURCES.json`。不是只凭题目借用概念。

| 原文及发表信息 | 论文明确提出的问题 | 实际网络部件 | 本轮借鉴与边界 |
| --- | --- | --- | --- |
| [Differential Transformer，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/00b67df24009747e8bbed4c2c6f9c825-Abstract-Conference.html)，§1–2 | 标准 softmax 会向无关上下文分配注意力 | 两组 Q/K 的 softmax 图相减；学习 λ；head-wise RMSNorm | 拆出“注意力图之差”作为可替换部件。原实证是语言模型，不能推导出电池实验室噪声已被识别 |
| [TimeBridge，ICML 2025](https://proceedings.mlr.press/v267/liu25cb.html)，§1、方法 | 统一去除或保留非平稳性，难以兼顾短期依赖和长期关系 | Integrated Attention 与 Cointegrated Attention 分开处理 | 保留 SADT 原注意力和绝对状态，只将差分作为修正。没有证明电池满足其跨变量协整假设，不照搬金融解释 |
| [BatteryMFormer，KDD 2026 作者公开原文](https://arxiv.org/html/2605.27044)，§4.2.2、§6 | 相邻循环变化微弱、长前缀冗余与优化难度；真实工况噪声仍有挑战 | 双视角编码、老化条件 query、退化模式记忆 | 将“循环检索的选择性”作为问题。保留 K=100，不借更多信息，也不重新复制轨迹模式记忆 |
| [DITING，ICML 2026](https://proceedings.mlr.press/v306/miao26d.html)，摘要、§3 | 弱早期信号难与随机波动分开；去噪/分解可能丢掉线索 | OT 选择性健康模板与三耦合显化 | 提醒参考选择需要约束及消融；本轮仅考察同一前缀内部的状态匹配。DITING 做寿命预测，本轮不是其任务或完整复现 |
| [BatteryGPT，Nature Communications 2025](https://www.nature.com/articles/s41467-025-66819-0) | 提供充电序列建模到健康预测的另一种路线 | 充电数据预测与 SOH 估计两个阶段 | 任务和输入时域与当前直接完整轨迹预测不一致；未据此断言 SADT 的具体缺陷，不作为本轮机制成立依据 |
| [PBT，EES 2026](https://doi.org/10.1039/d6ee03446b) | 跨电池异质性与泛化问题 | 公开代码中的元信息条件专家及适配路径 | 适用条件依赖可用元信息/训练协议。本轮不引入元信息或目标标签；出版商 PDF 抓取 403，不能把代码阅读说成完整原文复核 |
| [VisionTS，ICML 2025](https://proceedings.mlr.press/v267/chen25be.html) | 研究视觉预训练向时序预测迁移 | 每变量周期折叠、灰度复制 RGB、MAE 补全 | V/I/Q 输入转 SOH 输出需新增读出，不是原版零样本续写；本轮不引入大型冻结视觉模型 |

代码级核对：DIFF 的官方 `multihead_diffattn.py` 包含配对 Q/K、学习 λ、RMSNorm、RoPE 和因果路径；本轮只改历史检索修正，不使用这些其他部件。TimeBridge 官方 `SelfAttention_Family.py` 对两种注意力分别实现处理。BatteryMFormer 公开模型文件已复用 N41 校验后的原件。DITING 公开匿名代码接口返回 401，未声称完成代码复现。所有下载代码仅阅读，未执行。

另检查 [Integral Transformer 预印本](https://arxiv.org/html/2508.18387v1) 作为相关结构重叠提醒，未将其列为已核实顶会录用。差分注意力、零初始化和状态条件化本身均不是本研究首创。

## 3. 本轮可替换位置和数学定义

输入仍为 `curves[B,100,4,300]`（既有 V/I/Q 与坐标通道）、`physical[B,100,3]`（既有标准化 SOH 和既定占位通道）。不重新插值，不增加未来信息。原 cycle encoder 输出 `H[B,100,128]`，4 层历史块各有 8 个 head，head width 16。原 mean pooling、`128→256→128` 直接残差头和 SOH100 加法不变。

每一层先按原来的 pre-norm 计算 `U=LayerNorm(H)`。对每个 head：

\[
A=\operatorname{softmax}(QK^\top/\sqrt{16}),\quad
B=\operatorname{softmax}(Q_rK_r^\top/\sqrt{16}).
\]

`Q,K,V` 来自原注意力；`Q_r,K_r` 是新增的两组 `128→128` 线性投影。主候选的参考图为：

\[
B^{state}_{ij}=\operatorname{softmax}_j\left((Q_rK_r^\top)_{ij}/\sqrt{16}
-\frac{(s_i-s_j)^2}{2\sigma^2}\right),\qquad\sigma=0.01.
\]

`s_i` 只来自前 100 圈的 SOH。代码对标准化 SOH 乘以 source-train 标准差和编码尺度 0.2；差值中的均值和 0.8 编码偏置相消。带宽在训练前固定，不搜索。没有使用 dataset ID、未来真实 SOH、EOL 或目标域统计量。

原 MHA 输出与新增修正相加：

\[
O=\operatorname{MHA}_{original}(U)+\operatorname{Concat}_{heads}(M V)W_c,
\quad W_c(0)=0.
\]

后续 residual、dropout、FFN、norm 完全沿用。差分图及 `MV` 显式 FP32 计算；新修正不加随机 dropout，以保持行和代数性质及原主路径的随机数消耗。模型其余部分沿用原 AMP。不是把四层 Transformer 全部换成 DIFF Transformer。

## 4. 七个预注册 cell

| Cell | 结构 | 检验问题 |
| --- | --- | --- |
| C0 | 原 SADT | 可靠主对照，复用已有结果并做一次 exact reproduction |
| C1 | N41 A8 强 MLP | 是否胜过已有更强预测结构 |
| C2 | 原主路径 + `0.5(A+B)V Wc` | 同参数加性检索；排除单纯增加容量 |
| C3 | 原主路径 + `(A−0.5B)V Wc` | 一般非零行和差分修正 |
| C4 | 原主路径 + `(A−B)V Wc` | 零行和差分检索，无状态先验 |
| C5 | 原主路径 + `(A−B_state)V Wc` | 主候选：观测健康邻域约束参考检索 |
| C6 | 与 C5 相同，仅对参考先验的 100 个 SOH 状态固定置乱 | 状态与循环对应关系是否有价值 |

C2–C6 都有相同的新增参数、相同的初始化抽样和训练预算。每层增加 `2×(128²+128)+128²=49,408` 参数，4 层增加 197,632。模型预计总参数 1,005,284，参与梯度参数 888,416；由结构检查和实际训练记录确认。C1 是强性能对照，精确容量对照由 C2/C3/C4/C6 提供。不能用继承的未参与 forward 参数伪装容量匹配。

C6 使用 seed=44044 的固定置换，不更改主路径真实 SOH，也不跨电池换值。固定置换可被学习部分补偿，因此它是有限的对应性控制，不能独立证明因果机制。

## 5. 严格性质、假设与可证伪结论

**严格性质一：** 因为 `Wc=0`，初始化时修正为零。真实 source-train 输入上验证 FP32 eval 与相同 dropout RNG 下的 AMP train 输出均与 C0 完全一致。此后全模型共同更新，不能保证训练后风险不劣。

**严格性质二：** 对固定的两张有效 softmax 图，`(A−B)1=0`。若所有 value token 同加常量向量 `c`：

\[
(A-B)(V+\mathbf1c^\top)=(A-B)V.
\]

此性质只属于修正分支、固定注意力图下的 value 偏移。它不证明整个模型对原始输入偏移不变；改变输入也会改变 Q/K、norm 和原主路径。常量成分可能包含有效老化信息，因此原主路径必须保留。

**架构假设：** 状态邻近的循环可提供较合适的比较背景，差分检索可能减少重复历史的支配。SOH 可能有噪声、不同 SOH 也可能包含关键上下文，因而该先验同样可能伤害预测。

**必须由实验支持：** C4 对 C2 的优势才支持差分检索；C5 对 C4/C6 的优势才支持真实状态匹配；C5 对 C0/C1 的优势才支持实际改进。仅画注意力图、行和为零或某个域获益，都不构成上述机制的成功证据。

## 6. 锁定训练和决策

沿用 N41 的六个 source-internal 任务清单与分割 hash；首轮只使用前四个任务：inner ISU_ILCC、MATR、Stanford_2、Tongji。outer held-out 数据始终隔离。训练用 source-train，checkpoint 选择只用 source-validation，inner holdout 每个 selected model 评估一次。评估域不是额外的调参训练集。

- seed=2024；AdamW，LR=3e-4，weight decay=1e-4，batch=32；最多 40 epochs，patience=10，clip=1。
- 原 128-query masked MSE；原完整未来轨迹重建及 real-SOH MAPE；仍为 K=100，不转成早期 K 或 anytime 任务。
- 复用 C0/C1 的 8 个现有完全一致结果，新增 20 个 fit；首个任务额外做一次 C0 精确重现检查。
- 记录 source-train 顺序 hash、初始化 hash、selected state hash、逐电池误差、梯度参与参数、训练时间和 selected attention 行为。
- selected state 只驻留内存，不保存临时 checkpoint 或 optimizer；长期保留配置、代码和小型结果文件。

**晋级条件在训练前固定：** C5 分别相对 C0/C1/C2/C4/C6，每项均须平均 MAPE 改善至少 0.03 pp、至少 3/4 域改善、最坏单域负迁移不超过 0.20 pp。全部满足才进行六域 × seeds 42/2024/3407，保留所有七个 cell。

多种子确认要求每个比较均值改善至少 0.03 pp、至少 4/6 域正向、至少 2/3 seed 宏均值正向、最大域负迁移不超过 0.20 pp。Bootstrap 只作描述性不确定性，不把少量相关任务当独立总体显著性证明。

失败则停止本轮状态匹配机制，保留负结果，不挑选有利域、不移动阈值、不顺手开展另一个无关结构。任意性能改善也不会自动说明具备 CCF B/A 级创新；完整 LODO、强基线及文献新颖性仍需后续证据。

## 7. 优势与风险

优势：不改变任务和信息条件；替换点小且可追踪；新增结构完全等参数；保留已验证主路径；理论性质有明确边界。

风险：历史 SOH 已足够强，差分可能没有增量；同健康值不等于同退化机制；硬编码带宽可能过窄或过宽；小 source-internal 任务上的改进不能代表完整 LODO。当前置信度：结构与代数性质高，预测收益待实测，电化学噪声消除解释不成立。
