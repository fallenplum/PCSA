# N46 / PRFA：前缀预测响应识别的个体轨迹适配

**版本：v0.1｜2026-10-17｜状态：已形成设计与参考代码，尚无 BatteryLife 实验结果。**

## 0. 本轮决定

只实施一个主候选：**保留 SADT 的共享预测主路径，利用同一电池前 100 圈内部的预测响应，解析估计一个 4 维个体修正系数，再把该系数用于 cycle 101 onward 的轨迹修正。**

不是把 NCF、DynaInfer、UniCA 和 Mamba 全部拼接。Function Encoders（ICML 2025）是最直接的方法来源；DynaInfer（NeurIPS 2025）提供“由预测响应识别环境”的动机；NCF 提供共享函数与个体上下文的背景。UniCA 的未来条件融合、NCF 的 ODE/JVP 和未来轨迹教师均不进入 v0.1。

本方案不宣称首创低秩、最小二乘、共享均值＋个体残差或零初始化。LANP 已经研究电池轨迹的个体化预测，ALPaCA 已经研究神经特征上的在线 Bayesian regression。这些都必须进入相关工作与对照，不能忽略。

**研究假设 H1：** 同样已观测 SOH 水平下，模型对不同历史子前缀的预测偏差包含可转移的个体信息；这种信息能改善未来预测，而不是只解释源域训练误差。

**研究假设 H2：** 前缀预测响应不是独立观测。重复使用同一锚点造成的相关结构，在固定信息、参数、预算下值得显式处理。

**研究假设 H3：** 让共享预测器独立学习、只让适配器拟合剩余误差，可以避免辅助路径迫使主干人为改变响应；这是一条计算图约束，不是泛化定理。

“个体系数”只是低维函数坐标，不解释成 SEI、LLI、LAM、真实退化速率或工况类别。物理上明确使用的先验只有合法可观测的 SOH 锚点；v0.1 不引入未经数据支持的退化方程。

## 1. 版本、数据与任务合同

### 1.1 代码基础

- 仓库：`fallenplum/PCSA`。
- 参考分支：`codex/cleanup-experiment-artifacts`。
- 精确父提交：`462a4e153acab05b17b33b09c8a1cb8aeba6cf83`。
- 拟新分支：`codex/n46-prefix-response-function-adapter`。若已存在，先检查，不覆盖或强推。
- 保留原 core 构造：`src/models/n1_history_query/model.py:N1HistoryQueryModel(candidate='N1-C0_DIRECT')`。
- 原 core 本身输出 absolute encoded queries，没有 hard anchor。N46 wrapper **只加一次**未标准化 encoded SOH_K。
- 数据入口优先复用 `scripts/n35_common.py:load_task`、`scripts/run_n32_local_cycle_attribution.py:N32Dataset` 及原 fold/source 统计函数。

### 1.2 固定输入与禁止输入

| 名称 | 形状 | 含义 |
|---|---|---|
| curves | B×100×4×300 | 当前 source-train 统计标准化后的 V / C-rate / Ah / canonical coordinate |
| physical | B×100×3 | 标准化 encoded SOH，另两槽恒为 0 |
| cycle_mask | B×100 | 可见且有效的循环 |
| encoded_soh_prefix | B×100 | **未经过 source z-score 的** z=(SOH−0.8)/0.2；用于锚点和观测响应 |
| soh_observed_mask | B×100 | 可选的观测可用性掩码，仅来自前缀 |

第四曲线通道是现有合成采样网格，不称为实测 SOC。电流不重复除额定容量。不能把已经存为 float16 的数值 cast 成 float32 后声称恢复了原始精度。

**forward 不接收** future target、future curves、future operating conditions、EOL、future valid mask、dataset ID、test cohort statistics。训练函数与评估函数可以接收各自合法角色的标签；不能把标签再转交给 forward。源训练电池未来 SOH 作为训练监督是合法的，不等于使用目标域未来标签。

加载 NPZ 可能解压整列，审计要验证哪些数组实际进入统计、Dataset 与计算图；不能声称操作系统绝未读取任何未来字节。

### 1.3 坐标与掩码

对 physical cycle k，zero-based index=k−1。观察 k 圈后的第一预测 index 为 k，即 cycle k+1。

- 正式 K100 查询网格：`linspace(100, 4999, 128)`，不按电池 EOL 缩放。
- k50/k75 内部预测网格：分别 `linspace(50,4999,128)`、`linspace(75,4999,128)`。
- 未来真实 SOH：`s=0.8+0.2*z`。
- 正式主评价：`index>=100 & canonical_trajectory_mask & real_target>0.01`。
- 保留训练 query target 的原始取样规则，不把评估数值过滤悄悄加入训练目标。
- 不强制 SOH∈[0,1]，不强制单调，不把第一未来点当作已观测锚点。SOH100 边界与 SOH101 预测是不同对象。
- 无标签/空窗口报告 NA 与支持数，不记作零误差。

## 2. 逐层共享主干：不新增 attention 或 Mamba

以下是读取原仓库代码得到的结构。每个 cutoff 使用**同一套参数**，但必须真正截断输入并重新编码。

| 层 | 操作 | 输入→输出（省略 B） |
|---|---|---|
| 1 | 每圈重排为单循环样本 | k×4×300 → k 个 4×300 |
| 2 | Conv1d 4→32，kernel9，stride4，padding4 | 4×300 → 32×75 |
| 3 | GELU | 32×75 |
| 4 | Conv1d 32→64，kernel7，stride4，padding3 | 32×75 → 64×19 |
| 5 | GELU | 64×19 |
| 6 | AdaptiveAvgPool1d(8) | 64×19 → 64×8 |
| 7 | Flatten，拼接 physical 3 维 | 512+3=515 |
| 8 | Linear515→128，LayerNorm128，GELU | k×128 |
| 9 | 加 learned cycle position | k×128，截取原 1×100×128 position |
| 10–13 | 四个相同结构的 pre-norm Transformer block | k×128 |
| 14 | history LayerNorm128 | k×128 |
| 15 | 按 cycle mask 做 mean pooling | 128 |
| 16 | Linear128→256，GELU，Dropout0.1，Linear256→128 | 128 个 residual query 值 |
| 17 | 加同一电池的 encoded SOH_k | 128 个 encoded SOH query 值 |
| 18 | 在固定 global-cycle 网格线性插值 | 需要的合法 future 位置 |

每个 Transformer block：

```text
u = LayerNorm(x)
x = x + Dropout(MHA(u,u,u; heads=8, head_dim=16, dropout=0.1, key_padding_mask))
u = LayerNorm(x)
x = x + Dropout(Linear256→128(Dropout(GELU(Linear128→256(u)))))
```

完整已观测前缀内部使用双向注意力没有未来泄漏。但**先编码100圈，再截前50个 token**会让预测50圈之后时偷看后缀，是不允许的。调用顺序固定为100、50、75，各次传入自己的真实前缀。**50/75两个支持回合临时关闭base dropout并使用FP32，但保留autograd**；避免把随机dropout噪声当作个体预测响应。前缀辅助loss仍能更新base。回合结束恢复各子模块原training标志；K100主训练路径保留原dropout/AMP。所有机制组完全一致。

为了兼容旧初始化，保留原 N1 中未进入 C0 forward 的 query/semantic 参数；它们只能计入 total，不计 active。不得删除它们后又声称随机初始化逐位等同原基线。预计原 active=690,784、total=807,652，最终以 Codex 实际构造及梯度审计为准。

记 pooled state 为 p_k，未标准化 encoded SOH 为 z_k，共享预测为：

\[
\mu_\theta(k,t)=z_k+\operatorname{Interp}(D_\theta(p_k),G_k,t),\quad t\ge k.
\]

这里 t 是 zero-based index，G_k 是该 cutoff 的128点网格。

## 3. 个体上下文的观测：两个历史预测回合

不是从源电池库取未来 value，而是在**测试电池自身已观测前缀内**构造下列回合：

| 回合 | 预测器能看见的输入 | 用作响应的已观测 physical cycles |
|---|---|---|
| A | 1–50 圈 | 51、55、60、65、70、75 |
| B | 1–75 圈 | 76、80、85、90、95、100 |

固定 offsets 为 `{1,5,10,15,20,25}`。每个响应：

\[
r_{k,h}=z_{k+h}-\operatorname{sg}[\mu_\theta(k,k+h-1)].
\]

其中 sg 表示 stop-gradient，不表示不允许读取该合法观测。两个回合合成 r∈R¹²。

**重要限制：** 12个响应不是12块独立电池，也不是12个独立试验。128点/5000圈的网格在很短范围内只有少量线性片段；本设计每个回合的 basis 支持点位于第一个网格区间，最多提供2个线性方向，两个回合合计最多4个。选择 rank=4 是容量上限而非证明数据能辨识4个方向。记录奇异值、有效维数与病态程度，不能假装支持信息丰富。

辅助 μ50/μ75 必须在本轮合法训练中学会这些任务。不得将旧 K100-only 预测结果的坐标改成50/75，就当作已训练的早期预测器。

## 4. 新增网络：共享条件基函数，7,653 个参数

### 4.1 层级和精确参数

对于 k=50、75、100：

\[
u_k=[\operatorname{sg}(p_k),z_k,k/100]\in\mathbb R^{130}.
\]

对于查询 index t，physical future offset h=t−k+1，定义：

\[
\tau(h)=[h/5000,\log(1+h)/\log(5001),h/(h+100)].
\]

| 部件 | 层 | 激活 | 参数数 |
|---|---|---|---:|
| 上下文投影 | Linear130→32 | tanh | 4,192 |
| 时距投影 | Linear3→16 | tanh | 64 |
| 拼接融合 | Linear48→64 | tanh | 3,136 |
| 基函数输出 | Linear64→4 | tanh后除2 | 260 |
| 全局修正幅度 | 单一参数 g，γ=tanh(g) | g初值0 | 1 |
| **合计** | — | — | **7,653** |

\[
\phi_\eta(p_k,z_k,k,h)
=\tfrac12\tanh\{W_o\tanh[W_f(\tanh W_c\nu_k\Vert\tanh W_t\tau(h))]\}.
\]

偏置按表中 Linear 使用。所有 basis 权重 Xavier uniform、偏置0，**basis不做零初始化**；没有 Dropout、BatchNorm、Top-k、额外专家或 per-battery gate。γ 是一个可正可负的全局幅度，不解释为概率或置信度。

先在 G_k 的128个节点计算 φ，再按**同一线性插值规则**取得该回合6个支持位置的 basis。因此支持和预测使用一致的离散函数类，没有悄悄给短期拟合一个更密的额外 decoder。

- 支持矩阵 A_b：B×12×4。
- K100 未来 basis Φ_b：B×128×4。
- 个体 c_b：B×4。

预计完整模型 active=698,437、total=815,305；这是原 core 计数成立时的算术，不是已经测过真实 PCSA GPU 梯度。

### 4.2 为什么不是“再增加一个普通条件 MLP”

个体 c 不是一个可自由拟合的 battery-ID embedding，也不由未来标签编码器提供。它由已观测响应与本身可辨识的支持方向解析约束。共享网络学习“哪类响应方向与未来误差相关”，测试时仅估计该电池在这些方向上的系数。

这仍属于 learned function-space adaptation 的方法家族；独立价值必须由普通响应 MLP、普通 FE 与错配对照验证，不能仅凭公式成立推断创新。

## 5. 解析推断层：共享锚点相关结构与 ridge-GLS

### 5.1 观测 incidence

C∈R^(12×100)，每一行对应一个(k,h)：在第k+h圈列放+1，在第k圈列放−1。用 physical cycles 定义，再减1转数组索引。

在“各圈测量误差独立同方差”这个简化模型下，若 ε 为观测误差，增量误差的协方差严格为 σ²CCᵀ。这个结构还包括一个容易漏掉的交叉项：第75圈既是回合A的观测终点，又是回合B的锚点。

v0.1 固定工作相关矩阵：

\[
R=\frac{I+\beta CC^\top}{1+2\beta},\quad\beta=1.
\]

R对角均为1；同一回合的不同响应有+1/3相关；共享第75圈的部分跨回合项有−1/3；R正定。

**这不是从电池数据估计得到的真实噪声协方差。** 实际 μ还依赖带噪历史、模型偏差和未观测工况，故不能写成“真实误差就是R”。它也没有完整建模支持误差与最终SOH100锚点/未来预测误差之间的相关性，不是完整Kalman或Bayesian预测模型。R是受观测拓扑启发的固定预条件，其有用性由R=I对照判定。β=1与ridge=0.1是本版本的初始设计选择，不是文献证明的最优超参数。

### 5.2 规范化与求解

每块电池只取有效支持行；R先取对应principal submatrix，之后再求解，不能先反演完整R再删行。

设有效数量 n，R=LLᵀ：

\[
\bar A=L^{-1}A/\sqrt n,\qquad \bar r=L^{-1}r/\sqrt n,
\]
\[
c=(\bar A^\top\bar A+\lambda I_4)^{-1}\bar A^\top\bar r,\qquad\lambda=0.1.
\]

用 `torch.linalg.cholesky`、`solve_triangular`、`cholesky_solve`，不显式求 inverse。求解段禁用 autocast，FP32；合成独立参考用FP64。若合法行非有限或Cholesky失败，停止并保存失败回执，不静默换算法或重置 λ。

无有效支持时 c=0；非法行在减法和乘法**之前**清零，避免 NaN×0。锚点z100不可用时，当前K100任务不允许预测，不偷偷用最后一个别的观测替换。

### 5.3 输出

\[
\hat z_b(t)=\mu_\theta(100,t)+\gamma\,\Phi_b(t)c_b,\quad t\ge100.
\]

训练 head 时 μ使用sg；推理时数值不变。先得到128 query，按原规则插值到5000坐标，仅评分100..EOL。实际 forward 没有 EOL 参数。

### 5.4 可证明与不可证明

1. λ>0给出唯一系数；即使A欠秩也可解。
2. c位于A的行空间；对A完全不可见的方向，模型不能凭空辨识。
3. 对白化矩阵的任一奇异值 σ，ridge滤波增益 σ/(σ²+λ)≤1/(2√λ)。这限制系数对**白化响应**的放大，不保证MAPE改善。
4. γ初始0使最终输出逐元素等于本轮共享预测器。r=0或无支持时修正也为0。
5. 潜在坐标可以旋转，不能把第1–4维直接指认为物理机理。
6. `(AᵀWA+λI)⁻¹` 不能在未验证噪声模型时充当经过校准的后验协方差。
7. “前25圈响应能预测几千圈的误差”是需要实验证伪的迁移假设。未来未观测工况会破坏它；完全相同的合法输入不可能区分不可观测的未来分歧。

## 6. 训练目标与梯度路径

### 6.1 共享主干 θ

\[
L_\theta=L_{100}^{\rm original}(\mu,y)+0.1L_{\rm prefix}(\mu_{50/75},z_{1:100}).
\]

- `L100` 原128-query masked MSE，沿用原 `QUERY_INDICES/query_targets`；先核对源码/哈希，不能从文字猜 round/floor。
- `Lprefix` 是12个合法支持点上的 point-normalized masked MSE，单位encoded SOH。
- 此辅助目标只改变B1及所有head组；B0为原K100-only主干，辅助系数0。

### 6.2 适配器 η,g

\[
L_{\eta,g}=L_{100}^{\rm original}(\operatorname{sg}\mu+\gamma\Phi c,y).
\]

必须 detach：pooled states进入head时、support mean进入r时、main mean进入head loss时。A、Φ、GLS求解对η保持可微。禁止 `c.detach()`，否则只学future mapping而没有学支持函数。

这一训练法让mean学习自己的任务、head学习其余误差。**不是反向优化共享预测器，让它有意制造某种容易被head使用的预测偏差。** Function Encoder残差方法已有均值梯度分离思想，不将这一点独立宣称首创。

两个互不重叠的AdamW optimizer，分别clip_norm=1。head使用FP32，不接管base的AMP GradScaler；不得全模型统一裁剪，否则head范数会改变base更新，削弱配对归因。可以在一个batch里依次反传两项损失，但必须确保图分离、参数互斥。

### 6.3 固定超参数

| 配置 | v0.1 |
|---|---|
| 基础/适配学习率 | 均3e−4 |
| AdamW weight decay | 1e−4 |
| batch | 32 |
| 最大epoch | 300 |
| 最小训练epoch | 40 |
| early-stopping patience | 30，从至少40epoch后允许停止 |
| source-validation | 每epoch完整K100 real-SOH、等数据集MAPE |
| scheduler | 无 |
| dropout | 仅原core0.1；新head0 |
| 梯度裁剪 | 两参数组各1 |
| precision | 原base AMP FP16（本机验证后）；base loss FP32；head/solver FP32；评估FP32 |
| seeds | screening2024；confirmation42/2024/3407 |
| checkpoint | 同一个epoch的base＋head＋optimizer/RNG；不能拼两个各自最好的epoch |

源验证分数必须是所评模型的最终输出：B1看mean，P看adapted，C看对应control。epoch选择规则相同但选中epoch可以不同。

从前40epoch额外保存一个source-validation最优状态，作为预算诊断；最终主结果只用300/30规则，不能根据inner分数在两种预算里挑好看的。记录每run是否触顶、实际更新步数、选中epoch、整段学习曲线。

原N44B有48项最佳epoch都在40之后的记录，因此本轮不再次把40epoch当作所有模型已收敛的证据。但300同样不保证收敛，触顶必须披露。

### 6.4 初始化与复现

同task/seed，各head组先实例化完全相同base并保存initial hash。新head使用 `fork_rng` 和独立seed，退出后恢复CPU及所有CUDA RNG；不要全局manual_seed影响backbone dropout。固定batch顺序、100→50→75调用顺序、optimizer更新规则。

各head的θ只收到相同Lθ；在相同数值和随机路径下，其公共epoch的base状态应一致。**将其设为待核对的工程性质，不能在未验证CUDA实现前直接声称逐位一致。** 选中epoch不同不违反该性质。

B0不受Lprefix影响，不要求其训练轨迹与B1相同；其作为辅助训练代价对照。B0也可执行50/75只读调用以对齐RNG，且不得产生辅助梯度；必须明确记录其额外只读计算成本。

## 7. 消融：8个预定组，不进行无约束搜索

| ID | 定义 | 新增参数 | 唯一解释目的 |
|---|---|---:|---|
| B0_SADT | 原K100-only共享预测器 | 0 | 原任务参考 |
| B1_AUX_SADT | 共享预测器＋前缀预测辅助目标，无head | 0 | 额外短前缀训练是否解释收益 |
| C_POOL | sg(p100)、z100、K/100，130→29→128普通修正 | 7,640 | 容量/一般读出控制 |
| C_RESP | 同上＋r12＋mask12，154→27→128普通修正 | 7,770 | 响应作为普通特征是否已足够 |
| P_IID | 同基函数与解析系数，但R=I | 7,653 | 最接近条件化FE的独立观测控制 |
| P_ISO | 保留R，用 `(λ+tr(G)/4)⁻¹Abarᵀrbar` 替代矩阵求解 | 7,653 | 各向异性Gram方向是否有贡献 |
| P_SHUFFLE | 保持A/Φ/R，在每块电池每个cutoff内循环置换合法r | 7,653 | 正确响应—时间对应是否重要 |
| **P_FULL** | 完整N46 | **7,653** | 主候选，事前指定 |

C_POOL/C_RESP为tanh hidden＋线性128输出，独立全局γ初始0，其他层Xavier非零。不用把head的最后层和γ同时归零，避免完全死支路。

P_SHUFFLE只在每个回合的合法响应值中roll1，mask位置与数量不变，辅助目标仍是原真实值；它是对应关系控制，不是用错误未来训练。不能据其失败或成功单独解释为电化学因果。

P_ISO是特意构造的matched isotropic control，不冒充官方FE未归一化IP的逐行复现。

选中模型另做不重训诊断：γ=0、r=0、同域且同SOH支持内的跨电池c交换、响应小扰动。跨电池交换是事后诊断，不进入实际推理算法，也不作为新独立种子；小域单例保留并报告可移动率。

## 8. 必须面对的强基线与直接相关工作

### 8.1 SOH-only Ridge

100维合法SOH前缀；仅source-train拟合输入标准化。每个目标坐标按合法source标签拟合，不能将EOL后填零当作标签。alpha候选{0.1,1,10,100}仅source-validation选；支持不足输出预先固定的SOH100先验并报告支持。评估全部原future目标，不只评价有Ridge支持的子集。

### 8.2 SOH-only MLP

100→128→128，GELU、dropout0.1；最后128点残差＋观测z100，原query grid和masked MSE。source-only归一化；与主模型同300/30预算。无需RAW，不能因此删除这个强参考。

### 8.3 FE-ANCHOR（直接相关方法的明确任务适配）

采用时间函数mean与basis，输入仅绝对physical-cycle特征 `[t/5000,log1p(t)/log5001,t/(t+100)]`：

- 共享mean：3→64→64→1，hidden tanh；
- basis：3→64→64→R，hidden/output tanh，输出除√R；
- 支持为本电池1..99圈，相对z100；
- `mu(t)=z100+f(t)−f(100)`，`A(t)=g(t)−g(100)`；
- 拟合 `z_t−mu(t)` 的ridge系数；未来 `mu(t)+[g(t)−g(100)]c`；
- mean loss=原future MSE＋0.1合法prefix MSE；basis loss=sg(mean)+basis correction的future MSE，梯度分离；
- R∈{4,16}、ridge∈{0.001,0.1} 四个配置只由source-validation选择；同300/30预算。

此基线是明确披露了锚定、变长mask、时间参数化及有界basis的适配，**不是**原论文四benchmark的完整复现。它在同信息任务上回答“普通FE已经能否解决问题”，P_IID另外回答“GLS是否超过同上下文FE”。不要把普通FE的结果缺失写成我们比FE更好。

### 8.4 完整外部骨干

DLinear、CPMLP、PatchTST、iTransformer、CPTransformer、BatteryMFormer保留。主性能对照需要相同split/输入可用性/目标/metric；参数匹配不是跨架构主表的必要条件，但输入、训练选择与成本差异必须列清。

BatteryMFormer必须保留完整原生decoder、memory与合法辅助训练。区分其原生ABS、SOH100-anchor和信息适配路径；不能取一个去模块或40epoch欠训练版本冒充最强对照。输入condition若恒0、SOC若是合成网格，应在表中明示。旧表只有在数据、配置、实现、统计口径和预算身份通过核对后才可复用，不能无依据拼入新表。

LANP是电池个体化预测的直接领域相关工作，后续论文完整验证还应纳入合法无资格标签设置的NP/ANP/LANP类对照；不得虚构正常/异常资格标签或用dataset身份充当物理条件。该扩展不属于首轮自动训练，以免尚未通过核心gate就扩展大型矩阵。

## 9. 阶段、运行数与停止边界

### P0：只做工程与数据预检

确认原core身份、source-only split/scaler、query target、mask/units、无未来参数、初始化与梯度。运行本包20项合成测试，再补真实小批与原父模型FP32对齐。合成与真实测试分开记录。

不可通过的工程故障：发现未来输入、错误SOH单位、旧weight污染split、metric不一致、valid NaN、父实现不能解释的差异。遇到这些先修工程，不能看inner结果选修法。

### S：首轮四个source-internal task，seed2024

8组×4task=**32个新核心fit**。

额外强参考预算上限：MLP4fit；FE四配置×4task=16fit；Ridge四alpha×4task=16个确定性解析拟合。合计最多**52个神经fit＋16个Ridge task/config拟合**，不含尚未核对可否复用的完整六baseline。切勿将一条结果记录、一个seed复用或selected-state replay重复计作新fit。

四task沿用现有outer/inner排除规则，不作单源迁移解释：

1. outer HUST / inner ISU_ILCC；
2. outer ISU_ILCC / inner MATR；
3. outer RWTH / inner Stanford_2；
4. outer MATR / inner Tongji。

#### 预定资源分配gate

收益统一为 control MAPE − P_FULL MAPE，单位pp。

- **主实用性gate**：相对B0、B1、C_POOL、C_RESP，每个比较均要求平均≥0.03pp、至少3/4域为正、最大单域损害≤0.20pp。
- **特异性gate**：相对P_IID、P_ISO、P_SHUFFLE，每个比较均要求平均≥0.01pp、至少3/4域为正、最大单域损害≤0.20pp。
- 同时列出SOH-only、FE和已核验完整BMF的风险；若主候选明显弱于这些强参考，不能因为内部消融通过就宣布论文模型成功。

以上是事前研究预算规则，不是显著性阈值、物理机制判据或从文献得到的数值。平均点估计及区间即使接近门槛，也应照实报告，不移动阈值。

主gate失败：停止新架构扩张。主gate过但特异性未过：记录“预测候选有信号、对应机制不支持”，提交报告等待决定，**不自动改名、改β、换cutoff或将另一个组改为主候选**。

### C：仅经过首轮审阅后确认

固定7组B1/C_POOL/C_RESP/P_IID/P_ISO/P_SHUFFLE/P_FULL，六task、三seed。额外task为outer MATR/inner HUST及outer UL_PUR/inner CALCE。

- 总组合：7×6×3=126；
- 严格复用S中7×4×1=28；
- 新核心fit=98。

强参考补充、FE四配置选择与完整baseline另外计数，不纳入126制造完成率。确认门：相对主控制平均≥0.03pp、特异性控制≥0.01pp、至少4/6域及2/3seed均值为正、最坏域损害≤0.20pp。种子不等于独立电池，全部结果保留。

**这六个域在PCSA历史研究中均已有使用，不叫“全新独立外域”。** 新seed是优化重复；新增到本轮的HUST/CALCE并不自动消除历史选择偏差。

### F：最终论文评估，另行冻结

只有前述证据与强模型比较支持继续时，才设计完整10域LODO与第二主干迁移。当前包不授权自动打开outer/Na/Zn。历史outer结果若影响过新设计，新一轮应称为retrospective benchmark，真正独立确认应另锁从未用于选型的队列/数据来源，或充分披露重复开发。

## 10. 评价、统计和行为诊断

### 主结果

每块物理电池仅对合法future点计算real-SOH MAPE；先跨seed平均同电池，再域内平均，最后等域macro。另列battery-micro、MAE/RMSE/bias，不用换指标挽救主结果。

分段physical cycles 101–200、201–500、501–1000、1001+，每段独立列有标签电池数与点数。不同段的电池集合不同，不能解释为同总体单纯时距效应。

### 配对不确定性

配对模型使用相同battery IDs。主CI先平均seed，再以domain为外层、battery为内层配对bootstrap，20,000次、seed46017。该CI条件于现有数据与seed平均，不含完整优化随机性；逐seed宏平均及方向另列。共同训练数据引起的模型间依赖无法由简单bootstrap消除，不宣称“所有未知新域都有保证”。

### 必须输出的诊断

- 各角色train/source-validation/inner的响应分布，检查训练内残差是否过小而未知域偏大；
- A的奇异值、Gram特征值、有效维数 `tr(G(G+λI)⁻¹)`、条件数；
- γ、||c||、修正RMS/最大幅度、base与adapted逐电池差；
- 同观测支持下的response residual误差及未来误差，二者分开；
- P_FULL相对P_SHUFFLE及C_RESP的逐域收益；
- 选中epoch、实际epoch数、触顶比例、40-budget诊断；
- 参数total/active/received-gradient分开；
- 推理实际包括3次前缀forward，B1/C_POOL不需要的调用成本单列；不能仅报7,653参数就宣称低推理成本；
- 同GPU同步计时，B1/B32各warming+重复次数记录，训练/推理显存和吞吐真实测量；
- 失败与NaN回执，空支持数；
- 相同选中权重的zero-response/c交换只作干预，不能当训练消融或独立重复。

## 11. 优势与劣势

**优势：** 定位在一个明确接口；不依赖缺失工况或未来教师；精确同信息主干与强容量控制；解析层可直接检查可辨识方向；正确处理共享锚点与mask；可重放、可用固定权重验证。

**风险：** 早期响应未必能预测后期差异；共享函数假设可能被未来协议变化破坏；低秩支持容易病态；固定R仅是工作假设；支持网格短时分辨率有限；训练内/新域响应分布可能不同；3次前缀forward增加成本；函数空间推断本身已有成熟先例，创新增量可能不足。没有任何实验前的成功概率或录用概率可报告。

**论文叙事允许范围：** 若实验证据成立，可以讨论“以历史可观测预测响应约束个体化轨迹外推”。不能声称“识别真实电化学状态”“无需任何目标电池观测的zero-shot”“LS是新算法”或“理论保证跨域MAPE下降”。更准确的部署说法是：共享权重固定，使用每块目标电池已观测前缀作解析适配，不使用其未来监督。

## 12. 已完成与待完成

本容器已完成：核心数学实现、普通控制head、FE任务适配原型、20项合成测试。`synthetic_tests.log` 记录20 passed。

尚未完成：真实PCSA导入、真实source小批等价、实际dataset审计、GPU AMP/速度测试、实际训练、baseline比较和任何统计增益验证。原始权重与数据不在此包中；请把这些作为Codex P0与S任务，而不是将“未测”填成“PASS”。

完整来源和源码位置见 `LITERATURE_CODE_AUDIT.md`、`SOURCES.json`；机器配置见 `N46_DESIGN_v0.1.json`。
