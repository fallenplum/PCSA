# VIQ 物理响应表征与物理引导选择性状态空间模型
## 阶段 2–6 研究设计与实验执行方案

**文档状态：** 研究设计与 Codex 执行合同；不是实验结果，也不代表候选方法已被验证。  
**基线分支：** \`codex/srsr-physics-v2\`，本设计分支从提交 \`a71dd61ad3fdaab32e07c8fa077247bdb35bf04a\` 建立。  
**核心任务：** 只使用冻结输入合同中的早期 VIQ，预测后续完整 SOH 轨迹；不新增温度、材料、倍率、dataset ID、SOC、未来 SOH 或未来工况输入。

---

## 0. 先给出研究决策

本轮不再从“给 Mamba 增加一个物理分支”出发，而从电池 VIQ 的观测结构出发：

> **每条电池记录是一条受电流激励的电学响应路径；前缀记录序列则是这些响应路径随使用过程发生的演化。绝对电荷/能量尺度、归一化电压响应形态、以及响应形态的跨记录漂移，包含不同但互补的早期健康线索。模型应分别保留这些信息，并让它们承担不同的状态空间职责。**

据此形成三个可检验假设：

- **H1：尺度—形态互补。** 绝对 VIQ 响应尺度与归一化 V–Q 曲线形态并非完全冗余；两者联合表示比只保留原始尺度或只保留归一化形态更有利于早期前缀预测。
- **H2：跨记录漂移有额外信息。** 物理响应特征的水平、相对早期参考变化、相邻记录增量和局部二阶变化，包含不同层次的退化线索。
- **H3：物理响应应改变状态更新职责，而不只是拼接输入。** 让不同响应特征分别调节 Mamba 的状态保留、信息写入和状态读出，比将所有特征普通融合后统一送入 Mamba 更有效。

这三个假设均需通过受控对照验证。不能先把它们写成已证实的电化学规律。

### 当前执行状态：不要重复或中断已启动实验

截至 2026-11-14 09:07:32 UTC，\`codex/srsr-physics-v2\` 的公开执行状态为：

- V2 的 P0 输入与特征验收为 PASS：576 块电池、115,200 个相位记录；23 个原始供应 PKL 的重放与 576 个 prefix trace 的白名单重放已完成；后缀隔离 1,728 项通过、mask 极值干预 576 项通过；显式目标标签读取 0、优化器更新 0。
- 当前 V2 已登记 84 次训练；最新队列为 **60/84 完成、16 待完成、0 失败**，仍有 8 个 GPU worker 在运行。
- 当前 V2 的 48 维特征为 observed-curve geometry、ICA、DVA、voltage-response proxy 四组；G3 因 SOC 对齐和快速时钟认证不足而全缺。
- V2 当前比较的是物理特征普通融合与职责化路由，并包含 ICA/DVA/curve-geometry 缺失和 donor 控制。其 Flow 保持原解析 Flow，不是新的物理动力学模型。

**执行要求：** 不修改、不终止、不覆盖当前 V2 的锁、特征缓存、训练进程、checkpoint 或目标评价顺序。先让 84 次锁定训练、source 选模封存、P2/P3 source 诊断及统一 target 评价按原合同完成。新阶段在独立目录和独立锁中执行，不能与当前 V2 共用可变文件或重写历史结果。

---

## 1. 数据合同与已完成审计：复用为主，不再全量重做

### 1.1 当前数据身份

当前已认证模型输入数组为：

\[
X\in\mathbb R^{576\times100\times2\times150\times3},
\qquad
M\in\{0,1\}^{576\times100\times2\times150}.
\]

最后一维为 V/I/Q；两个相位沿用缓存中的 phase index 0/1；每条记录 150 个保留采样位置；记录轴为 **前 100 条 retained provided records**。

重要限制：

- 当前 100 条 retained records **尚未被认证为严格的前 100 个物理循环**。后续报告、特征名称和图表不得把 record index 直接改称 physical cycle。
- phase 0/1 的真实充放电角色尚未完成全队列独立认证。后续只能称 phase 0/phase 1，不能擅自写成 charge/discharge。
- processed grid_time 可用于其已认证的处理后坐标，但真实日历时间、静置时长、统一物理秒轴尚未认证。
- SOC、温度、化学体系、额定容量、C-rate、真实 LLI/LAM/SEI 标签均不作为模型输入。
- 不允许任何前缀特征、归一化器或模型选择读取前 100 条记录以外的值或未来 SOH。

### 1.2 可直接复用的 P0 证据

当前 V2 的 P0 已经完成，不得再安排一次无差别的 576 电池全量原始数据审计。复用以下工件：

- \`results/srsr_physics_v2/P0_ACCEPTANCE.json\`
- \`results/srsr_physics_v2/P0_COVERAGE_REVIEW_ZH.md\`
- \`results/srsr_physics_v2/P0_FEATURE_COVERAGE.json\`
- \`results/srsr_physics_v2/P0_FAILED_FEATURE_REASONS.csv\`
- \`results/srsr_physics_v2/FEATURE_SOURCE_NUMERICAL_ROBUSTNESS.json\`
- \`results/srsr_physics_v2/SOURCE_SCALER_CERTIFICATION.json\`
- \`report/srsr_physics_v2/PROTOCOL_LOCK.md\`
- \`report/srsr_physics_v2/OBSERVATION_AND_DIAGNOSTIC_LIMITS.md\`

已知覆盖事实：

1. G0 observed-curve geometry 和 G1 ICA 在多个来源有可用支持，但按来源、phase 差异很大；RWTH 在当前冻结资格规则下全缺。
2. G2 DVA 峰特征明显更稀疏：部分来源/phase 有支持，多个来源/phase 全缺，不能假设十域均可用。
3. G3 voltage-response proxy 的 6 个数值与 6 个 availability 全为 0。SOC 对齐和快速阶跃时间响应没有独立认证。
4. 当前 V2 Adapter 因 G3 永久不可观测，存在至少 4,512 个保证为零任务梯度的参数下界。当前锁定 V2 不能中途修改；下一版架构应删除永久不可用的 G3 编码器，而不是继续为其保留死参数。
5. 当前 V2 的 ICA/DVA 是在满足冻结的 near-constant-current、Q 方向、连续性、噪声和峰形资格后提取的观测代理。它们不等于已辨识的电极反应、LLI 或 LAM。

### 1.3 只允许新增的增量审计

新特征只在现有已认证 prefix VIQ 与 point mask 上计算，不重新读取或重建全部原始供应文件。只做“新增特征差分审计”：

- 每个新特征的十域、phase、record 覆盖率及失败原因；
- 前缀因果性：K=40/60/80/100 截断时，K 之前特征逐位不变；
- mask 隔离：无效位置置 NaN、正负 FP32 极值后，特征逐位不变；
- 数值稳定性：固定电压/电荷扰动、不同插值/平滑实现的支持变化与数值变化；
- source-train-only scaler：只在每个 outer fold 的 source-train 电池上拟合，验证集和目标域的变换不能改变 scaler；
- 记录原单位、归一化坐标、支持条件和缺失原因；不把缺失替换为普通统计量后沿用物理名称；
- 目标 SOH 标签读取必须为 0。

只有新增特征通过上述检查，才允许进入训练。若某组特征只在极少数来源有支持，应作为可选诊断或单独消融，不得成为主模型必需输入。

---

## 2. 文献给出的边界：哪些能借鉴，哪些不能声称为创新

### 2.1 PhyMamba（用户提供 PDF）

论文的六维向量不是六个直接从 VIQ 公式计算出来的观测统计量。其 Stage-1 使用 Mamba encoder 从 BMS logs 学习一个六维 latent vector，再将其对齐解释为：

\[
[a_s^p,\ a_s^n,\ \sigma_s^p,\ \sigma_s^n,\ L_{\mathrm{SEI}},\ C_{\mathrm{norm}}].
\]

该向量属于 **data-inferred latent parameterization**，不是直接测量的电化学状态。其 aging mapper 还显式使用 \(\Delta SOH\) 和经验系数；Stage-2 将物理关联表示注入 Mamba 的 step-size：

\[
\Delta_t=
\operatorname{Softplus}
\left(W_\Delta\tilde\delta_t+b_\Delta+\alpha|u_t|\right).
\]

因此：

- “物理特征调节 Mamba 的 \(\Delta\)”已经有直接先例，不能作为本文的首次创新。
- 不能把 PhyMamba 的 \(\Delta SOH\)-driven aging mapper 直接移植到当前任务，因为我们的部署输入不能使用前缀之后的真实 SOH 变化量。
- 不能把六个 latent channel 直接命名为真实 LLI/LAM/SEI 或电极参数；没有独立状态真值时，只能称为 physics-aligned latent descriptors。

原文位置：用户上传 PhyMamba PDF，第 4–7 页的六维参数化、aging mapper 和 selective-SSM modulation；第 8 页 Algorithm 1 也将 \(\Delta SOH\) 列为算法输入。

### 2.2 PSO-APINN

该文构造了 CCCT、CVCT、CCAV；对充后 relaxation voltage 拟合双指数，得到 \(V_\infty,V_0,A,\tau_1,\tau_2,R_{\mathrm{fast}},R_{\mathrm{slow}}\)；并从 IC 曲线构造 LLI/LAM 相关指标，再对预测输出施加梯度符号约束。

迁移边界：

- CCCT/CVCT 需要明确 CC/CV 阶段边界；
- relaxation time constants 需要可认证的静置段和物理时间坐标；
- IC/LAM/LLI 指标依赖合格的单调电压—电荷片段及峰形；
- 当前数据没有全队列 phase role、SOC 和真实时间认证，不能照搬所有特征，也不能把 IC 峰直接称为真实 LLI/LAM。

### 2.3 PID-NN

PID-NN 已经使用 CNN + Mamba 双分支、Softmax gate，以及增量、单调、分支一致性和正交损失。其 CNN 处理相邻循环的局部统计变化，Mamba 处理生命周期循环序列；输入是由 CC-CV 窗口提取的 16 个统计特征及循环索引。

因此：

- “CNN + Mamba + Gate”本身不是本文创新。
- 我们必须明确区分时间轴：本文的 local CNN 候选处理**单条记录内部的 VIQ 响应曲线**；cross-record Mamba 处理**前缀记录之间的响应演化**。
- PID-NN 的 full-lifetime SOH estimation 训练协议不能与当前 prefix-to-future-trajectory LODO 任务直接比较。
- 不得使用需要电池完整寿命 \(T_i\) 才能确定的窗口长度作为部署输入。

### 2.4 Path Signature 与早期电压曲线研究

Ibraheem et al., Applied Energy 2023, DOI: 10.1016/j.apenergy.2023.121974，使用前 100 圈 CC discharge voltage，定义路径 \(X(t)=(t,V(t))\)，构造二阶 path signature，并结合跨循环统计与 RRCT 特征选择，预测 capacity/IR degradation curves。其 signature feature construction 与“前100圈电压曲线形态含有早期寿命信息”高度相关。

Severson et al., Nature Energy 2019, DOI: 10.1038/s41560-019-0356-8，证明在容量退化尚不明显时，前 100 圈 discharge voltage curves 已包含 cycle-life 信息。

另有 2022 年多循环物理特征工作将前 100 圈物理引导特征组织成时间序列，再用 GRU-AE 提取其演化信息。这说明“跨循环特征水平/变化趋势”已有先例。

因此本文不能声称首次使用 path signature、首次使用前100圈电压曲线或首次建模跨循环特征变化。可研究的差异是：**多通道 VIQ 的尺度—形态分解、record-level response path 演化，以及这些响应信息对 Mamba 的 \(\Delta/B/C\) 不同职责的条件化。**

---

## 3. 核心 Insight：电池是一串受激励的响应路径

对每条记录，不应只把 150 个点视为普通 token 序列。更合适的抽象是：

\[
\mathcal P_n=\{(Q_{n,k},V_{n,k},I_{n,k})\}_{k=1}^{150}.
\]

前缀是响应路径序列：

\[
\mathcal P_{1:100}=(\mathcal P_1,\ldots,\mathcal P_{100}).
\]

其中至少存在三类互补信息：

1. **绝对尺度：** 观测到的电荷跨度、能量跨度和电压水平；
2. **响应形态：** 在相对电荷进度下，V–Q 曲线的形状、斜率分布和导数峰；
3. **跨记录漂移：** 上述尺度和形态相对于个体早期参考的变化。

这不是把电池微观退化机制唯一分解成三种状态，而是对 VIQ 可观测响应的操作性分解。其优点是输入量有定义、单位和支持条件，且不需要声称从 VIQ 唯一恢复 LLI/LAM/SEI。

---

## 4. 阶段二：物理关联 VIQ 特征体系

### 4.1 保留当前 V2 的片段资格规则作为比较基线

第一版新特征提取器应复用 V2 的冻结资格门槛，不在本轮同时修改规则：

- 至少 30 个连续有效点；
- median absolute current 大于固定最小值；
- current CV 不超过 0.08；
- Q span 和 V span 达到固定最小值；
- Q 方向为当前规则允许的 nondecreasing，且近单调；
- V 近单调；
- 对登记的相邻电流跳变进行分段；
- 无效点严格由 point mask 屏蔽。

由于 phase role 尚未认证，称为“phase-indexed qualified near-constant-current-like segment”，不能写成已认证 CC charge/discharge phase。

### 4.2 六维可观测响应描述子（建议作为新增核心候选）

对通过资格的片段，定义：

\[
\xi_k=\frac{Q_k-Q_0}{Q_{\mathrm{end}}-Q_0+\epsilon}\in[0,1].
\]

建议六维观测描述子：

\[
\mathbf p_{n,p}=
[
\Delta Q,\ E_Q,\ V_{0.25},\ V_{0.50},\ V_{0.75},\ S_{\mathrm{slope}}
].
\]

各分量定义：

1. \(\Delta Q=Q_{\mathrm{end}}-Q_0\)，单位 Ah，称为**当前合格片段的电荷跨度**，不称为整圈容量或 SOH。
2. \(E_Q=\int V\,dQ\)，用相邻有效点梯形积分，单位 Wh，称为**片段能量吞吐代理**，不称为完整充/放电能量。
3. \(V_{0.25},V_{0.50},V_{0.75}\)：在相对电荷进度 \(\xi=0.25,0.50,0.75\) 的插值电压，单位 V。
4. \(S_{\mathrm{slope}}=\operatorname{IQR}(|dV/d\xi|)\)：曲线局部斜率分布的稳健离散程度，单位 V（\(\xi\) 无量纲）。

这六维是**可观测 VIQ 响应描述子**，不是六个潜在电化学参数。它与 PhyMamba 的六维 latent parameterization 有本质区别：前者每一维都有明确的观测计算式；后者是由神经编码器学习、再与内部参数语义对齐的 latent vector。

必须检查六维之间的冗余，尤其 \(E_Q\)、电压 landmarks 和 \(\Delta Q\) 可能相关。相关性只用于输入特征冗余分析，不读取 target SOH 来挑选。

### 4.3 可选物理关联特征组

- **ICA：** \(dQ/dV\) 的相对峰位、峰高、峰宽；只在当前 V2 的连续性、单调性、噪声底和峰形资格通过时开放。
- **DVA：** \(dV/dQ\) 的相对峰位、峰高、峰宽；当前十域覆盖稀疏，必须作为可选组。ICA 与 DVA 在理想单调可逆区间内数学相关，必须先报告冗余与覆盖，不能默认两者都提供独立机理信息。
- **Path Signature：** 作为独立候选形态描述，不替代现有 G0。优先比较 \(X(\xi)=(\xi,V(\xi))\) 的截断二阶 signature。由于 \(\xi\) 是归一化电荷进度而非物理时间，所有解释必须写成“charge-progress coordinate”；signature 中的常数/端点冗余分量要在 source-only 特征审计中识别。该方法已有 Ibraheem et al. 2023 先例，不能声称首创。
- **跨相位滞回：** 只有当 phase 0/1 的真实充放电角色及共同 SOC/电荷进度对齐被独立认证后，才开放 \(H=\int|V_0(\xi)-V_1(\xi)|d\xi\)。当前认证不足，默认禁用。
- **电流响应/有效阻抗：** 只有检测到足够幅度的真实电流阶跃、相邻支持和可靠时间坐标后，才考虑动态响应参数。当前 processed time 存在 reset/gap compression 风险，不能把 \(\Delta V/\Delta I\) 直接命名为 \(R_0\)，更不能拟合真实 RC time constant。当前默认禁用。

### 4.4 跨记录演化特征

对每个可用特征 \(f_n\)，分别构造：

- level：\(f_n\)；
- prefix-reference change：\(r_n=f_n-f_{n_0}\)，其中 \(n_0\) 是该电池该特征在当前前缀内首个有效记录；
- adjacent-record innovation：\(d_n=f_n-f_{n-1}\)，仅当 n 与 n−1 均有支持；
- second difference：\(a_n=f_n-2f_{n-1}+f_{n-2}\)，仅当 n、n−1、n−2 连续有效。

如果采用 previous-valid-record 差分，必须同时记录两条有效记录间隔，且称为 previous-valid observation difference；不能称为 per-cycle degradation rate。没有严格物理循环坐标时，所有差分只能解释为 retained-record-axis变化，不得解释为每圈速率或真实时间导数。

### 4.5 特征处理规则

- 所有值都保留 availability mask 与失败原因；
- 只在 source-train 电池上拟合 robust scaler；
- 无支持特征置数值 0、availability 0；不能用目标域统计量补齐；
- 不使用未来 SOH、未来长度、温度、化学体系或数据集身份；
- 先比较 current V2 的 48D、六维核心描述子、核心描述子+Path Signature、核心描述子+ICA、核心描述子+ICA+DVA；
- DVA 或其他稀疏特征如果在某些来源长期全缺，应从主模型的常驻参数分支中移除，保留为可选诊断/消融。

---

## 5. 阶段三：从“原始双视图”升级为“尺度—响应形态双视图”

### 5.1 Scale-preserving View（R）

保留原始 VIQ 的绝对尺度和响应幅值：

\[
R_{n,p,k}=[V_{n,p,k},I_{n,p,k},Q_{n,p,k}].
\]

可将 \(\Delta Q,E_Q,V_{0.25},V_{0.50},V_{0.75}\) 作为 record-level scale descriptors。R 的职责是内容表征、门控和残差路径；不能因为归一化而丢掉绝对电压、电流和电荷尺度。

### 5.2 Electrochemical-response View（N）

用相对电荷进度对齐曲线形态：

\[
\tilde V(\xi)=\frac{V(\xi)-V_0}{V_{\mathrm{end}}-V_0+\epsilon},
\qquad
\tilde I=\frac{I}{\operatorname{median}(|I|)+\epsilon}.
\]

N 可包含 \(\xi,\tilde V,\tilde I\)、曲线斜率/曲率摘要、Path Signature、合格的 ICA/DVA 以及 prefix-reference drift。N 的职责是描述“在相对电荷进度下，电池如何响应激励”，不承载真实 SOC 或 C-rate 声称。

尺度—形态分解的基本关系是：

\[
Q(\xi)=Q_0+\Delta Q\,\xi,\qquad
V(\xi)=V_0+\Delta V\,\tilde V(\xi).
\]

R 保留 \(Q_0,\Delta Q,V_0,\Delta V\) 等绝对信息；N 关注 \(\tilde V(\xi)\) 等形态信息。该分解是可观测曲线的坐标分解，不代表已把内部电化学状态唯一分离。

### 5.3 必须比较的双视图结构

1. R-only；
2. N-only；
3. R+N ordinary fusion；
4. R content + N selective routing。

只有第 4 项相对第 3 项在相同输入、参数预算、初始化和训练合同下获得稳定收益，才能支持“物理响应应进入状态选择路径，而不只是作为额外输入”的 claim。

---

## 6. 阶段四：物理响应驱动的选择性状态空间路由

保留标准稳定 SSM 的状态递推形式：

\[
h_t=\bar A_t h_{t-1}+\bar B_t x_t,\qquad
y_t=C_t h_t+D x_t,
\]

\[
\bar A_t=\exp(\Delta_t A),\qquad
\bar B_t\approx \Delta_t B_t,\quad A<0,\ \Delta_t>0.
\]

新的路由假设是让不同 VIQ 响应维度承担不同职责：

- **内容与门控 \(x_R,z_R\)：** 由 Scale-preserving View 产生，保留原始电学内容和幅值；
- **状态保留/更新 \(\Delta\)：** 由跨记录 level、prefix-reference drift 和合格的二阶变化控制，表示“模型应如何调整记忆更新尺度”；
- **信息写入 \(B\)：** 由新记录的 response innovation 和局部激励—响应变化控制，决定新观测写入 latent memory 的方式；
- **状态读出 \(C\)：** 由曲线形态、合格 ICA/DVA 和 response descriptors 控制，决定从历史记忆中读取哪些维度。

形式上：

\[
(x_R,z_R)=f_R(R),\quad
\Delta=g_\Delta(r_n,a_n),\quad
B=g_B(d_n,\text{local response}),\quad
C=g_C(\text{shape},\text{ICA/DVA}).
\]

这是一种**物理关联观测特征条件化的选择性路由**，不是将 \(\Delta\) 解释为真实电化学时间常数，也不是将 Mamba 隐状态直接命名为 SEI/LLI/LAM。必须检查实际 forward、实际梯度和局部 kernel，不能只检查模块是否接线。

### 6.1 必须执行的路由消融

在同一物理特征输入和同一初始化下，执行 8 个职责组合：

| 配置 | \(\Delta\) | \(B\) | \(C\) |
|---|---|---|---|
| 000 | 原始/普通 | 原始/普通 | 原始/普通 |
| 100 | 物理响应 | 原始/普通 | 原始/普通 |
| 010 | 原始/普通 | 物理响应 | 原始/普通 |
| 001 | 原始/普通 | 原始/普通 | 物理响应 |
| 110 | 物理响应 | 物理响应 | 原始/普通 |
| 101 | 物理响应 | 原始/普通 | 物理响应 |
| 011 | 原始/普通 | 物理响应 | 物理响应 |
| 111 | 物理响应 | 物理响应 | 物理响应 |

000 必须是与完整模型严格匹配的 no-physical-routing control；不能把不同参数量、不同 decoder 或不同输入视图混入这一因素矩阵。报告每个组合的 source-validation 和 target 结果、逐域/逐种子指标、参数量、梯度活跃性和 kernel 诊断。

---

## 7. 阶段五：根据时间轴选择 Backbone，而不是盲目拼接

Neural ODE 与 CNN/Mamba/Attention/LSTM 并非完全同类：前四者主要是序列/特征编码器，Neural ODE 更适合作为连续轨迹动力学或 decoder 候选。必须分开比较。

### 7.1 单记录内部（intra-record）编码器

输入是单条记录内部的 150 个 VIQ 点或其 15 个 Patch：

- CNN/TCN：局部斜率、平台、拐点和短程响应；
- local Mamba：选择性局部状态更新；
- CNN + local Mamba：先提取局部响应，再由 Mamba 进行选择性整合。

PID-NN 的 CNN 处理相邻循环统计特征；本研究的 local CNN 必须明确处理单条记录内部的 VIQ 曲线，避免仅复制 PID-NN 的双分支结构。

### 7.2 跨记录（inter-record）编码器

输入是前缀内每条记录的物理响应描述子与局部表示：

- Mamba：选择性长程记忆；
- LSTM/GRU：循环记忆对照；
- Transformer/Attention：显式跨记录交互对照；
- MLP/temporal pooling：低复杂度对照。

### 7.3 轨迹 Decoder

第一轮固定原 SR-111 analytical Flow，避免输入、编码器和 decoder 同时改变。只有编码器与路由贡献明确后，再比较：

- 原解析 Flow；
- shared time-query MLP；
- Neural ODE / continuous latent dynamics head。

没有认证的物理时间轴时，ODE 的时间变量只能称为 normalized retained-record/query coordinate，不能把其导数解释为真实化学反应速率。

### 7.4 采用分阶段筛选，禁止全因子爆炸

先在 4 个既有 source-inner development contexts 上做架构筛选，source-validation 选型。不要一次性运行 local encoder × cross-record encoder × decoder 的全笛卡尔积。

推荐顺序：

1. 固定 cross-record Mamba + Flow，比较 local CNN、local Mamba、CNN+local Mamba；
2. 固定最佳 local encoder + Flow，比较 cross-record Mamba、LSTM/GRU、Transformer、MLP；
3. 固定最佳 encoder，比较 Flow、Query MLP、Neural ODE；
4. 只将 source-validation 选出的少数候选送入十域正式确认。

---

## 8. 阶段二到阶段六的执行矩阵

### 阶段二：特征构造扩展与增量 P0

先复用当前 V2 的 P0，不做全量 raw audit。新增候选：

- F0：当前 V2 的 observed-curve + ICA + DVA 48D（作为已登记基准）；
- F1：六维可观测响应描述子；
- F2：F1 + Path Signature；
- F3：F1 + ICA；
- F4：F1 + ICA + DVA（DVA 只有在覆盖达标时保留）。

筛选只看输入支持、数值稳定、特征冗余和 source-validation。不要按 target 结果调峰值阈值或平滑参数。当前 DVA 稀疏、G3 全缺；不得把 DVA/G3 设为所有域必需特征。

### 阶段三：尺度—响应双视图

在阶段二选出的特征上比较 R-only、N-only、ordinary fusion、selective routing。保持同一 local/cross-record backbone、Flow、训练预算和参数预算。

### 阶段四：\(\Delta/B/C\) 职责路由

执行第 6.1 节 8 组合。先在 4 个 source-inner contexts 进行 development；确认阶段只对预先选定配置进行十域验证。

### 阶段五：Backbone 与 Decoder 互补

按第 7 节分阶段比较。记录参数量、训练时间、端到端特征提取时间和 GPU 前向时间。不能把只计 GPU 内模型前向的延迟称为端到端部署延迟。

### 阶段六：十域正式确认

- 原始 SR-111/R0 作为已完成强基线，复用已认证模型；
- 选出的物理特征模型；
- 选出的职责路由模型；
- 选出的最佳多尺度模型；
- 如 Neural ODE 被选中，单独报告其 decoder 对照。

正式确认沿用原十域 LODO、原 source-train/source-validation 划分、原合法评分支持和三个登记种子 31415/2024/1234。target 标签只能在所有 source checkpoint、超参数、特征选择和最终模型名单封存后统一读取。

主要报告：十域等权宏 MAPE、MAE、RMSE；逐域、逐种子结果；全轨迹曲线与预登记窗口；参数量、训练成本、GPU 前向延迟和特征提取成本。保留负结果和跨域代价，不要求每个域都领先。

---

## 9. 论文创新主张的边界

如果后续实验支持，候选贡献可以表述为：

1. **VIQ observable response decomposition：** 将早期 VIQ 组织为可观测的绝对响应尺度、归一化曲线形态及跨记录漂移，而非把原始曲线简单 Patch 化。
2. **Asymmetric physics-response selective routing：** 让不同响应特征分别条件化 Mamba 的状态保留、写入和读出路径，而非将所有特征统一拼接或只调节 \(\Delta\)。
3. **Hierarchical intra-record/inter-record forecasting：** 将单条记录内部响应形态与前缀记录间的演化分开建模，并服务于完整未来 SOH 轨迹预测。

不得声称：

- 首次使用物理信息调节 Mamba（PhyMamba 已有）；
- 首次使用 Path Signature（Ibraheem et al. 已有）；
- 首次使用 CNN+Mamba 双分支（PID-NN 已有）；
- 已识别真实 SEI、LLI、LAM、极化电阻或电化学时间常数；
- 已实现严格前 100 个物理循环预测（当前输入仍是 retained records）。

---

## 10. Codex 执行清单与验收条件

1. **先完成当前 V2 锁定实验**：84/84 fits、source seal、P2/P3 source diagnostics、60/60 new target evaluations；不得更改原锁。
2. 对阶段二新增特征执行增量 P0；不重跑已有 576 raw audit，不解码 target SOH。
3. 输出逐域/phase/feature 覆盖表、失败原因、单位与公式、数值扰动结果、prefix-causality 和 source-scaler 认证。
4. 只有覆盖与稳定性通过的特征才进入模型；永久全缺组不得保留常驻参数分支。
5. 完成特征、双视图、SSM 路由的 source-only development；记录每个配置的参数量和实际梯度路径。
6. Backbone/Decoder 采用分阶段筛选，不运行无控制的大规模组合搜索。
7. 正式十域 target 评价前，封存全部模型名单、特征选择、scaler、checkpoint、seed、source-validation 选模记录和代码 SHA。
8. 所有新实验写入独立目录，保留配置、锁、失败日志、进度、预测、逐域/逐种子聚合、代码 SHA 和最终报告。
9. 任何新特征如果需要真实时间、SOC、相位角色、温度或材料身份才能解释，先标记为不可用，不得用假设值替代。
10. 结果不佳时报告负结果和原因，不得通过更换阈值、种子、来源或评分窗口追逐 target 分数。

**本方案的核心原则：先证明特征是可观测、可计算、无泄漏的，再证明它们与电池响应有明确联系，最后证明这种信息分工确实改善了 Mamba 的选择性状态更新和完整 SOH 轨迹预测。**
