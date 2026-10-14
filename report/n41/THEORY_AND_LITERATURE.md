# N41：E3 机制假设、文献边界与数学分析

核对日期：2026-10-14。论文原文和官方代码是动机来源，本地 N41 消融才是 E3 的性能证据。下面的文献判断不依赖 N41 验证结果。

## 1. 原文实际提出什么问题

| 原文及具体位置 | 原文局限与解决路径（摘要） | 对 E3 的启发与边界 |
|---|---|---|
| [BatteryMFormer，KDD 2026](https://arxiv.org/html/2605.27044v1)，§1、§4.2.1、§4.3、Table 3；[官方代码](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/master/models/BatteryMFormer.py) | 早期退化预测应利用老化条件、全局轨迹模式、SOC 局部变化；不同域的强基线及有效归纳偏置不同。模型以条件查询、轨迹模式记忆和双视角编码处理这些问题。 | 支持检验不同预测结构是否互补。E3 没有老化条件元数据、模式记忆或 SOC 专用编码，不能声称已经解决上述三个领域问题，也不能套用其论文数字作为本地 LODO 对比。 |
| [Implicit Forecaster，NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/file/0e82ef0c89df6a6eff8734ea7e27c42f-Paper-Conference.pdf)，§1、§3.1、§4.2、Table 2；[官方实现](https://github.com/rakuyorain/Implicit-Forecaster/blob/main/layers/IFT_EncDec.py) | 仅重视历史编码、逐点解码可能缺少全局输出形态。IF 预测组成波的幅度和相位，结合频谱和逆变换形成未来序列；其解码消融包含同参数 MLP。 | 支持固定编码器后检验解码器。E3 的共享时间坐标网络与未来 Attention 是另一种设计，没有幅相频谱分解；这里的“implicit”不能与 IF 的具体机制混同。 |
| [FreDF，ICLR 2025 正式论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/1457fb1e5d72cdc4ecd88bc10f916095-Paper-Conference.pdf)，§3.1–3.3、Theorem 3.1；[2025 技术版本](https://arxiv.org/html/2402.02399v2)，[官方代码](https://github.com/Master-PLC/FreDF) | 时域逐点平方损失没有显式处理标签自相关。论文分析该损失与相关标签生成假设下的 NLL 差异，并增加频域目标。 | E3 能建立未来节点计算依赖，但本实验保持原 masked MSE，不能声称消除了 FreDF 所讨论的目标函数偏差。MSE 对一般平方风险的条件均值最优性也不能据此否定。 |

不将“原始 Direct MLP 的所有未来点统计独立”写成事实：它共享历史表示、隐藏层及多输出权重，已有计算耦合。可检验的差异是：Joint 分支增加了**显式未来节点之间的交互拓扑**。

FreDF 正式论文 Appendix B 的 NLL 推导采用条件高斯/多元正态结构；其频域渐近去相关讨论还需要广义平稳等条件。不能把这些假设直接当作电池非平稳退化轨迹的已知性质，也不能把 loss 与指定 NLL 不同改写为“任何相关目标上的 MSE 条件均值估计都必然有偏”。本地已核对正式 PDF 页3及附录，而不只依赖摘要。

## 2. Literature Gap → Insight → Model Design → Theory → Ablation → Claim

| Gap | 可证伪 Insight | Design | 数学依据的范围 | 直接消融 | 允许的 Claim |
|---|---|---|---|---|---|
| 不同域的强预测结构不同 | 两类有限宽度修正的组合可能优于同容量单一类型 | Joint + vector MLP 静态融合 | 加性函数族包含对应的单分支子族；不保证两族独立或泛化收益 | A1 vs A6/A7/A8；A2/A3 辅助 | 只有三项等容量对照稳定获胜，才能声称本协议支持异质结构的独立价值 |
| 解码阶段缺少显式未来节点交互 | 未来节点 Attention 可能有独立预测收益 | 128 个未来节点的自注意力 | 一般参数下允许非对角 Jacobian；非对角依赖不等于正确相关性 | A1 vs A4 | 同容量获胜才支持 Attention 的性能贡献 |
| 已有粗预测未进入细化特征 | 值和邻域变化可帮助 Joint 修正 | Coarse Preview 的三维投影 | 所有信息都是 prefix 的确定函数，未增加新观测 | A1 vs A5 | 只检验 Joint 的预测预览，相比等参数时间投影是否有效 |
| 新分支可能破坏主模型初值 | 零读出可保留初始预测 | 两个 correction readout 均为零 | 严格输出恒等式 | 三个种子真实 source-train 输入的数值检查 | 只能声称初始预测保持，不能声称训练风险或最终预测保持 |

## 3. 实际结构与张量

继续使用原始缓存输入及编码器：`curves=[B,100,4,300]`，`physical=[B,100,3]`；这些是继承的数据接口，没有引入新输入。编码器输出 `H=[B,100,128]`，四层历史 Transformer 后按有效 cycle mask 均值池化得到 `p=[B,128]`。

SADT 粗轨迹 `c=D0(p)=[B,128]`，其直接头为 `128→256→128`。固定 query grid 输出 128 个全局 cycle 节点，再沿原网格插值到 5000 个 cycle 位置，仅原任务的有效未来点参与评价。当前 encoded anchor 是 `s=SOH100_encoded`，real SOH 为 `0.8+0.2*encoded`。

Joint：历史投影和三维时间坐标映射生成 `U=[B,128,96]`，历史 FiLM 调制后增加 `P(c)=[B,128,3]` 的投影。`P(c)_h=(c_h,c_h-c_{h-1},c_{h+1}-c_h)`；边界使用端点复制。一个四头未来 Self-Attention block 和逐节点 FFN 后，共享 `96→1` 读出得到 `j=[B,128]`。

MLP：`[p,c]=[B,256]` 经 `256→256→243→128` 网络产生 `m=[B,128]`。它读取整条粗轨迹，因此这个分支本身也有全局计算耦合。

E3 学习两个**全局静态** logits，`w=softmax(logits)`；不是每块电池的动态路由，也不是 horizon-dependent 权重。`v=2w-1` 通过原 N40 的尺度/偏移参数对两分支特征做小幅调制。最终：

\[
\widehat Y_h=s+c_h+w_Jj_h+w_Mm_h,\qquad w_J+w_M=1.
\]

所有 future token 只依赖 prefix 表示、预测粗轨迹与固定时间坐标。真实未来轨迹、EOL 和 dataset ID 均不进入 forward。

## 4. 严格数学结论

### 4.1 零初始化预测保持

两个 correction 的末层权重和偏置都为零，故任意有限内部特征下 `j=m=0`，严格得到 `Y_E3(0)=s+D0(p)=Y_SADT(0)`。数值检查在真实 source-train 输入、三种子、fp32 eval 模式验证这一等式。

这不保证后续训练相同：增加分支会消耗不同的 Dropout RNG，改变优化轨迹。初始化时 correction 的内部参数及融合 logits 梯度为零，末层通常可获得梯度；读出更新后，梯度才进入分支内部。模型未冻结 SADT 主路径，最终主路径也会更新。

### 4.2 异质修正函数族

固定静态权重为 `1/2` 时原 N40 特征调制为恒等映射。定义此时对应 Joint、MLP 修正族为 `F_J,F_M`，它们含零函数且对读出尺度变换封闭。因此

\[
F_J\cup F_M\subseteq \tfrac12F_J+\tfrac12F_M.
\]

证明：取另一分支为零并把目标分支的末层乘二。这个存在性结论不保证两函数族互不包含，不保证固定预算优化能找到好解，也不证明在相同总容量下比双 Joint / 双 MLP 更好。

### 4.3 何时修正可以降低平方风险

仅考虑固定主预测 `f0`，令 `e=Y-f0`、`r=w_Jj+w_Mm`，则

\[
\mathbb E[(Y-f0-r)^2]-\mathbb E[(Y-f0)^2]
=\mathbb E[r^2]-2\mathbb E[er].
\]

修正与原误差的对齐项必须大于其引入的幅度成本，才降低平方风险。两分支存在不同结构或低相关输出本身并不足够。这里也没有从平方风险推出 MAPE 改善的保证。

### 4.4 未来节点交互

Joint 使用 `softmax(QK^T/sqrt(d_head))V`。一般参数下，扰动节点 j 的表示会改变其他节点 h 的输出；与等参数逐节点 QKV 映射相比，Joint 可具有非对角节点 Jacobian。退化权重、零读出或特定输入可能使响应为零，故这里只说“允许”。

改变单个未来 token 后其他输出发生变化，证明的是计算依赖。它不证明学到了电化学因果关系、正确的标签协方差，或更好的外层 LODO 泛化。

## 5. 消融的精确定义

| Cell | 实现 | 容量与可解释边界 |
|---|---|---|
| A0 | 原 SADT | 原结果复用 |
| A1 | 原 N40 E3 Full | 原结果复用；结构不变 |
| A2 | 去 Joint，剩余分支权重重归一为1，复用 N39 D3R | 去掉双分支门控调制；参数更少，单独比较不能排除容量 |
| A3 | 去 MLP，权重重归一为1，复用 N39 D1R | 同上 |
| A4 | Joint MHA 改成逐节点 QKV sigmoid gate；投影参数形状、初始化及计数相同 | FFN、LayerNorm 保留；切断跨节点 attention 边，逐节点变换类型也随之改变 |
| A5 | Joint 的粗轨迹值/差分替换为三维固定时间坐标 | `3→96` 参数完全相同且参与计算；MLP 的粗轨迹输入保留。只能归因 Joint Preview 的增量作用 |
| A6 | 两个独立 Joint 分支，保留静态权重及特征调制 | 与 E3 的 decoder 参数差120，约0.031%；不复制粗头 |
| A7 | 两个独立 MLP 分支，保留静态权重及特征调制 | 与 E3 的 decoder 参数差120，约0.031%；不复制粗头 |
| A8 | 原 N40 E5 单分支宽 MLP | 比 E3 decoder 多1141参数，约0.296%；保持原实现，不能悄悄调窄 |
| A9 | E3 两权重固定为0.5 | `2w-1=0`；移除680个必然无效的门控/调制参数，不用 dummy 参数伪装匹配 |

A6/A7 的第二分支用预注册的独立初始化 seed，防止复制同一参数导致同质双分支始终对称。所有 cell 的 SADT 编码器、主头初值及 source-train DataLoader 顺序一致。

## 6. 预注册决策与证据强度

完整矩阵 `6 tasks×3 seeds×10 cells=180`，复用76项、新训练104项。原四域的 E5 seed2024 结果复用；六域的其余 E5 结果补训。每个模型最多40 epoch、patience10，source-validation MAPE 选择唯一 checkpoint，source-internal holdout 只做描述性评估。

核心异质 Claim 必须对 A6/A7/A8 **每项**满足：平均配对收益>0、至少4/6域均值为正、至少2/3种子宏均值为正，以及预注册任务/种子双向配对重采样区间下界>0。否则停止 E3 扩展。

区间只衡量当前六任务与三种子的重采样敏感性；任务之间 source-train 有重叠，三个种子也不是18个独立域。CALCE仅5块电池，不能把其胜负当作稳定的大域证据。Attention、Preview 等多项次要比较均为描述性，不据此做未校正的多重显著性宣称。

## 7. 交付后允许的写法

严格性质、设计假设和经验结论在最终报告分别列示。不能宣称电化学机制、统计无偏保证或顶会录用保证。只有 N41 核心 gate 通过后才冻结原 E3，进入独立外层 LODO 的统一协议比较；即使通过，CCF B/A 级创新仍需方法差异、主表、泛化范围与计算成本共同支持。
