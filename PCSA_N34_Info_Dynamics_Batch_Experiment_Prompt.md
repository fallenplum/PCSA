# N34：早期电化学可辨识性与状态锚定动力学的批量机制审计 — Codex 一次性交付 Prompt

> **角色**：你是兼具深度学习实验工程、电池退化建模、统计学与可复现性审计经验的资深研究员及工程师。请直接在现有 `fallenplum/PCSA` 仓库中完成这项研究，不要只给方案、不执行实验。执行能力不足时如实落盘 `BLOCKED`/`PARTIAL` 及原因，不伪造任何结果。
>
> **总体目标**：一次性预注册并尽可能多地验证「信息可预测性 → 输入表示 → 轨迹平滑性 → Neural ODE 连续动力学 → 状态依赖必要性 → 长时距和未见域稳定性」的机制链。**核心不是寻找任意指标最小的网络，而是鉴别每个提升来自哪里。** 所有负结果必须保留；禁止失败后临时引入 GNN/Mamba/MoE/新门控补丁或在已打开的评估域上迭代调参。
>
> **工作方式**：采用 1 次完整执行的自动化流水线：P0（低成本审计和数据诊断）→ P1（完整预注册候选单种子并行/串行筛选）→ P2（达到门槛候选的多种子确认）→ P3（分析与科研决策）。P0/P1 的所有独立候选在开始训练前预注册，不需要每完成一个候选就请求用户指示。只有发生缺少数据、无法登录服务器、环境重大阻塞、单轮预算不足、必须开封未见域外测等不可自行安全解决的情况才反馈请求。

---

## 0. 仓库、参考真值与先前研究结论：必须先确认，不许猜测

- 仓库：`fallenplum/PCSA`。**从 `codex/n33-input-representation-audit` 的实际远端 HEAD 拉取并创建新工作分支 `codex/n34-info-dynamics-mechanism-batch`**。若本地已包含比该分支更新的必要代码，先 `git fetch`、比较来源和提交 SHA，避免丢失有效修改；记录 parent commit/HEAD/source SHA。不要向 `main` 或旧的 N33 分支直接写入。
- **重点审查**：
  - `configs/N0_TASK_CONTRACT.json`
  - `reports/N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md`
  - `reports/N31_0_ARCHITECTURE_ATTRIBUTION_REPORT.md`
  - `report/N32_P0_OBSERVABILITY_REPORT.md`
  - `report/N33_INPUT_REPRESENTATION_MAIN_REPORT.md`
  - `reports/N13_OUTER_LODO_REPORT.md`、`reports/N22_OUTER_T2R_CORRECTION_REPORT.md`
  - `report/N5P_MAIN_REPORT.md`、`report/N5R_MAIN_REPORT.md`
  - `scripts/run_n31_0_architecture_attribution.py`、`scripts/run_n33_input_representation.py`
  - `scripts/run_n14_source_holdout_coordinates.py`、`scripts/run_n13_outer_lodo.py`
  - `src/models/n31_state_memory_dynamics/`、`src/models/n33_input_representation/`
  - 较早分支 `codex/b6-dsad` 的 `report/A1R_FINAL_REPORT.md`；需要时读取，不要直接复制其不兼容的 runner。
- 已知参考证据（请核对文件，不可视为 N34 的新成绩）：
  1. `N30` 的 SADT/K100/10 Li LODO × 3 seed outer MAPE：`2.763750%`，ABS_DIRECT `3.529104%`；这属于已发生过的历史外测，**不可拿作 N34 新方案选择标准**。
  2. `N31` 的 single-seed 4-task inner-holdout：SADT `3.195469%`，ODE residual `3.010105%`，17-knot smooth residual `2.924258%`。ODE 不能证明优于平滑控制；此次研究必须针对这个差距设计必要性实验。
  3. `A1R` 修复旧 Neural ODE 后仍未证明优于匹配 direct head；避免重复同一个低维自治 ODE 的失败版本。
  4. `N32/N33` 的 delta-patch/position 表示未达到稳定可归因增益，并揭示 canonical `float16`、第四通道合成坐标、曲线重采样语义问题；**不能将采样坐标伪装成真实 SOC**。
  5. `N13/N22` 说明开发验证上的正增益不代表 held-out-domain 优势，必须以 nested unseen source-domain 为决策标准。
- 当前主任务：**仅观察前 100 个循环的 SOH 历史与合法 V/I/Q 曲线，预测未来完整 SOH 轨迹**，K=100，固定 128 个未来 query，physical future cycle horizon=5000（核实其代码实际 index 定义）。`cycle_curve_data` 为 `[battery,100,4,300]`，通道 `[voltage,current,capacity,normalized_coordinate]`，最后一个不是观测 SOC。核心训练任务先限 `Li-ion` 已验证十域；Na/Zn 仅可做另外完全独立、标签不参与选择的后续零样本协议，**不应混入本轮**。
- **锚点索引审计**：输入为 indices `0..99` 的 100 个可见循环，`soh_prefix[99]` 是最后可观测锚点；target 由数组 index `100` 开始。训练标签 `encoded SOH`，真实值转换为 `real_soh = 0.8 + 0.2 * encoded_soh`。必须根据现有 dataset、query index 和 mask runner 逐行验证，而不是将 cycle-index 或 encoded/real 单位混用。
- 任何模型都不得把预测目标的 `EOL/lifetime`、未来循环的 V/I/Q、未来 SOH、真实未来退化速率、目标域测试统计、完整轨迹 PCA 系数等当作推理输入。EOL 可用作标签有效区间 mask，**不可用作预测 query 归一化尺度**；必须在代码层加断言。

**P0 第一项交付**：`audit/N34_PARENT_AND_CONTRACT_AUDIT.md`，逐项确认上述事实、代码来源、输入输出张量、masked loss、baseline 的 exact reproduction 条件。若有冲突，以实际运行代码和锁文件为依据，并在报告中指出，禁止静默“纠正”。

---

## 1. 科学问题与预注册假设（目标是证伪）

核心问题：前 100 圈的 SOH/V/I/Q 是否包含足够的、可迁移的退化状态信息？如果包含，连续状态动力学能否比直接轨迹回归/平滑函数更好地利用这部分信息？

- **H1 / 信息增量**：合法的早期曲线 V/I/Q 在 SOH history 之外包含对未来轨迹、局部斜率或退化速率变化的可预测信息。
- **H2 / 输入语义**：现有重采样/float16 精度可能损害退化特征；基于真实可观测曲线的规范化/简单描述符是否优于位置打乱、信息打乱和容量匹配对照。
- **H3 / 低维可预测性**：未来损失轨迹可以被低维平滑基拟合，并且这些系数能够从早期观测预测。**oracle reconstruction 与 deployable prediction 必须分别报告。**
- **H4 / 状态初始化**：由 early encoder 推断的 latent `z_K` 具有预测未来动态的信息，而不仅是预测平均轨迹/数据集标签。
- **H5 / 连续动力学必要性**：真正依赖当前 latent state 的 Neural ODE 优于具有相同输入、近似相同预算的时间函数、离散动力学、样条轨迹和 MLP 头。
- **H6 / 退化约束必要性**：将长期净不可逆退化表示为积分损失，比自由向量场更利于未见域泛化；不假定所有观测 SOH 点单调。
- **H7 / 长时距作用**：如果连续动力学有价值，应该在固定距离的 horizon bins 或局部退化速率上体现增益，而非仅依靠前几个 query 的锚定效应。
- **H8 / 可迁移性**：在 source-validation 同域收益以外，在严格 source-internal nested unseen domain 同样成立，而非被单个易预测域或单个 seed 驱动。

注意：如果 H1/H3 在这里没有证据，不要在结论里声称“证明信息不存在”。只能称“在给定样本量、特征、probe 能力和协议下没有发现足够稳定的可部署预测增量”；物理上真实的 SEI/LAM/LLI 机制不是本数据可直接监督的真值。

---

## 2. 强制划分/评估契约（任何违反直接 FAIL_CLOSED）

### 2.1 训练范围与未见域

使用 N31/N32/N33 已锁定的 **四个 source-internal nested tasks**：

1. `outer_HUST__inner_ISU_ILCC`
2. `outer_ISU_ILCC__inner_MATR`
3. `outer_RWTH__inner_Stanford_2`
4. `outer_MATR__inner_Tongji`

每个 task 中：在 dataset 物化前先移除指定 `outer_*` 数据域，再把 `inner_*` 从训练、归一化、early stopping/选模中移除；仅 `source-train` 拟合可学习参数及标准化；`source-validation` 选择 epoch；`inner-holdout` 只在训练/选择完成后做 **一次评估并记录**，不参与同一轮任何超参或模型权重调节。所有预注册候选允许按同一固定协议评估用于比较；**多轮读取相同 inner holdout 会产生研究者自适应选择偏差，P2 不能被宣传为全新独立泛化验证**。

不要重跑已有正式 outer LODO 用来挑方法；历史 N30 outer 数值仅作背景。**N34 不打开任何正式 `outer` 目标域。** 真正论文终测需后来另行锁定新的未使用过的独立数据/评估域；若无法获取，结论明确标记为 `SOURCE_INTERNAL_ONLY`。

### 2.2 协议一致性

- 固定 K100、horizon5000、128 queries、合法 future-only mask；主要结果 `battery → dataset-equal macro MAPE (%)`；记录 MAE、RMSE、query MSE、短中长 horizon 分层（参照 N31 现有 `tau50/100/200/400/long` 及有效样本数），另记录可能的非单调度、尾部不支持样本数。
- baseline 首选 `N31 exact H0 SADT`：`GlobalConv → 4-layer pre-norm Transformer → masked mean → 128-query direct head + SOH100 anchor`，与 N30 明确对应。
- 默认训练：AdamW `lr=3e-4`、weight_decay `1e-4`、batch32、40 epochs、patience10、gradient_clip1；seeds `2024,42,3407`；source-val dataset-macro MAPE 选 checkpoint。若复现 baseline 需使用它的原实现和随机数方式；不能无声明改 schedule、query 或 loss。ODE 内部保持 FP32 固定 RK4；主路径 AMP 可用，但 masked reduction 始终 FP32。
- 主训练损失：与现有 H0 相同的 **masked query MSE**，以便公平。可选 rate/dynamic 辅助项必须作为**独立预注册 cell**，仅对 source-train 真值构造，禁止默认将其加到所有候选上。真实未来相邻标签缺失时不能插值伪造 supervision。
- 可以复用旧 H0 的已提交单元结果，仅在 protocol/split/seed/runner/corpus/metric 完全一致且 hash 核实后；否则重训，不得跨协议拼排名。
- 每个模型对共享 backbone 的初始化、数据行顺序、future mask、选模和负对照尽量做完全配对；保存共同 tensor hash、loader order hash 与差异，禁止未匹配数字声称“因果归因”。
- 有参数量差异的对照，必须增加 **参数量匹配 control** 或将因果级别降低为弱证据。比较数值时注明额外 ODE NFE/实际 wall time，不允许纯看参数量忽视求解计算量。

---

## 3. P0：无需大规模训练的信息/可辨识性诊断（必须全部执行）

### P0-A 数据语义与信息可用性

以每个 task 的 source-train（可加专用 source-val 但只用于诊断，不用于训练诊断对象）为范围，输出：

- 各域电池数、EOL 及 future mask 的长度分布；预测 horizon 有效电池数/域数；标签 SOH 前100变化范围、first-last slope、末 10/25/50 cycle slope；真实未来损失/速率分布；SOC 坐标是否具有真实物理含义；V/I/Q 曲线的 float16 精度、差分零值率，先 cast float32 不得解释为恢复精度。
- 选 4–6 个完全确定的、合法 early statistics：early SOH100、前50/后50 slope、线性趋势与曲率、V/Q 粗统计、I/Q 粗统计、循环间统计差分。每个描述符需有单位或说明仅为 canonical proxy；不得直接命名“阻抗”“锂析出强度”等物理量，除非严格能由已观测曲线、工况和单位导出。
- 检查原始更高精度文件是否已有**真实可用并拥有明确 provenance** 的 source-only 输入。若不存在：只标记 `HIGH_PRECISION_UNAVAILABLE`，绝不可由未来数据恢复或编造新曲线。

### P0-B 相似前缀、未来轨迹分歧

用至少三种锁定距离：`SOH-only`、`simple early statistics`、`frozen H0 history representation`；在 **source-train 内**寻找 top-k 近邻，计算未来同一绝对预测 horizon 上的 paired disagreement、近邻到随机配对的差异、同域与跨域分组。仅比较两块电池未来真实 mask 的公共支持部分，并报告 pair 数与可观测比例。添加特征 shuffle 负对照；随机配对必须匹配 domain/有效长度等明显混杂因素。

报告 conditional spread vs neighbor radius 的曲线及 bootstrap CI，**注明这不是严格 Bayes 下界**：高维距离、有限样本、hidden environmental covariates 都会影响解释。样本量小的域不得下“不可预测”的强结论。

### P0-C 可预测的动力学代理（source-train 中标签可用）

定义各绝对 horizon 的真实 `ΔSOH`, 平均损失速率（有限时距 `-ΔSOH/Δcycle`），可靠掩码下的区间 slope、加速度/斜率变化及 17-knot smooth 目标系数。所有 label-derived 量仅作为监督目标，绝不可作为模型推理特征。分别用 `Ridge`、`HistGradientBoostingRegressor`（依赖可用时）、小 MLP probe 预测。评价采用**source-internal nested holdout**，不能只用 source-train R²；输出每个 fold 和 horizon 的 R²、MAE、Spearman、有效样本数和置换负对照。

### P0-D oracle–deployable gap

在 source-train 上仅根据真实未来有效 mask 拟合曲线：`constant-slope`, `2-piece smooth`, `17-knot smooth`, `masked rank-4/8/16 basis`（仅 source-train 拟合基），报告 oracle reconstruction。再严格训练 early→coefficient probe 并在 inner unseen 上评估真正可部署的 trajectory error；**两张表，禁止混作一张榜**。预注册的 k/维数不得根据 inner 指标事后增加。

### P0-E 输出诊断

必须产出 `P0_OBSERVABILITY.csv`, `P0_NEIGHBOR_DIVERGENCE.csv`, `P0_PROBE_PREDICTABILITY.csv`, `P0_ORACLE_VS_DEPLOYABLE.csv`, `P0_INPUT_VALIDITY_AUDIT.json`，以及至少 4 张无冗余装饰的科研图（图中文字英文 Times/DejaVu，清晰无遮挡；曲线包含有效样本数）。

**P0 不决定是否取消 P1；因为 P1 的核心目的就是多机制反证。** 如果 P0 发现硬性协议违例（future leakage、错误锚点、数据 ID 重叠、无合法 future mask），则 P1 必须停止，先修协议而不是继续训练。

---

## 4. P1：一次性预注册的宽覆盖机制矩阵（重点，尽量全跑）

**预注册 24 个 cell**，四个 inner tasks × seed2024 = **最多 96 次单种子完整拟合**（部分 probe/共享结果可减少实际开销）。禁止看到 P1 前几个结果后新增其他 cell 或更改定义。代码实现时由固定 lock 文件自动生成 job matrix，并标注哪些 cell 是复用/何时从头训练。

### 4.1 信息与历史编码（6 cells；组 F）

| Cell | 输入/编码，除指定变量外保持一致 | 检验 |
|---|---|---|
| `F0_SOH_ONLY` | H0 主干仅喂合法 SOH prefix，V/I/Q 信号置零并使用相同 mask/同等输入接口 | SOH 自身可解释的预测信息 |
| `F1_EARLY_STATS` | SOH prefix + P0 预定义早期 V/I/Q 描述符，不添加未来信息 | 低维可观测特征的增量 |
| `F2_FULL_RAW_SADT` | exact SADT 全部真实曲线 | 基线/全部信号 |
| `F3_CURVE_SHUFFLE` | 前100圈 V/I/Q 在训练样本内作合法固定打乱（保持 SOH、每电池曲线边际统计）；需明确打乱维度及同域/同分割，避免跨域泄漏 | 历史对应关系是否必要 |
| `F4_SOHSLOPE_ONLY` | SOH100 + 前100周期可见斜率/曲率摘要 + capacity matched head | 早期趋势是否足够 |
| `F5_RICH_FEATURES_MATCHED` | 与 F1 相同可观测描述符，采用与 F2 活动参数近似匹配的 MLP/MLP-mixer readout | 排除改善仅来自大模型容量 |

F3 作为诊断性负对照，不意味着部署模型能把 inner 测试样本和其他电池配对。若 F0/F1/F2 很难保持编码架构容量匹配，须提供输入置零组和 trainable-params 审计，而不是改 backbone 然后声称是纯特征贡献。

### 4.2 轨迹预测坐标与平滑性（6 cells；组 S）

| Cell | 预测路径 | 检验 |
|---|---|---|
| `S0_SADT_DIRECT` | exact F2（可去重复用） | 主基线 |
| `S1_PARAM_MATCHED_DIRECT` | 参数匹配、更宽/等效 direct decoder，仍是 absolute-query residual | 仅增加拟合能力会否改善 |
| `S2_SPLINE17` | early history → 17-knot spline coefficients → 解析插值输出未来残差（严格 anchor 起点一致）；可用 source-train mask MSE | 低维平滑性 |
| `S3_SPLINE17_CAPACITY_MATCHED` | 与 ODE 主候选 trainable params ±5% 的 17-knot spline | 排除 ODE 和 spline 容量差异 |
| `S4_PARAMETRIC_TREND` | early state → 少量可学习非负速率/幂律/饱和参数；在初值后积分/解析映射，不能用 true EOL | 简约动力学是否已足够 |
| `S5_SMOOTH_PLUS_RATE_LOSS` | S2 + 仅 source-train 合法区间标签构造的小权重导数监督（权重训练前固定），并带相同权重/监督形式的 ODE 对照 | 导数监督的独立价值 |

严格禁止通过 validation/inner target oracle 样条系数来解码未来。样条不代表真实物理反应机制；指标只用于检验预测轨迹的低维平滑结构。

### 4.3 连续动力学 vs 必要控制（8 cells；组 D）

统一 `h_K=H0_Encoder(prefix)`；`z_K=g_phi(h_K)`（例如 latent=16/32，具体维度在 lock 中固定，禁止根据测试选）。对未来 query 用实际 cycle gap `Δn` 积分。所有模型从 **可观测 `SOH100` 精确初始化**，优先预测累计损失或被明确声明的 residual，不能用真实 EOL 时间规范化。

| Cell | 方程或替代 | 机制对应 |
|---|---|---|
| `D0_FREE_NODE` | `dz/dn=fθ(z, τ;h_K)`；直接由连续潜状态读出 `SOH_hat(n)=SOH100+gθ(z(n))-gθ(z(K))`，无显式累积损失速率，允许净容量变化正负 | **传统潜在 ODE 直接读出**，与 D3 的速率积分表示相区别 |
| `D1_TIME_ONLY_INTEGRAL` | `dL/dn=rθ(τ;h_K)`，无状态反馈；同样数值积分或等精度求积 | **ODE 状态反馈必要对照** |
| `D2_AUTONOMOUS_NODE` | `dz/dn=fθ(z;h_K)`、输出损失积分；不额外输入 τ | 自治 vs 非自治动力学 |
| `D3_NONAUTONOMOUS_NODE` | `dz/dn=fθ(z,τ;h_K)`，其余同 D2 | 外显时间依赖价值 |
| `D4_MONOTONE_LOSS_NODE` | `dL_irrev/dn=softplus(rθ(z,τ;h_K))`、`L_irrev(K)=0`；原始 SOH 的可恢复变化单独归入噪声诊断，不强制观测点处处单调 | 有效净退化非负结构的价值 |
| `D5_SIGNED_RECOVERY_NODE` | D4 + 小幅可控可正可负的恢复/扰动项，且对其幅度惩罚、保留精确锚点 | 与观测非单调性的折中 |
| `D6_DISCRETE_TRANSITION` | 与 D3 输入/隐变量近似匹配的固定步长 ResNet/GRU 离散 latent 更新，积分时间长度匹配 | **连续积分相对离散递推是否必要** |
| `D7_SHUFFLED_STATE_NODE` | **无需重新拟合**，使用 D3 已经完成选模的权重，在同一次 inner assessment 中仅对 `z_K` 做预先锁定的跨电池 derangement（仅从当前 assessment 的无标签早期输入计算 donor 表征，同域可行则同域，记录 singleton）；不改变 SOH anchor、query、参数和评估标签 | `z_K` 与当前电池对应关系的**推理期干预诊断**，绝不用于实际部署 |

绝不能把 D0/D3/D4 的随机种子、损失权重、状态维度、求解器容差或额外数据与对照悄然设得不同。D7 是一次性评估期输入破坏实验，并非可部署的预测模型；不能把 D7 的精度与实际部署模型混为一谈。若 assessment 内不具备合法的同域、至少两电池 donor，则 D7 标记 `BLOCKED_SINGLETON`，**不允许用 inner 标签、source train donor 或未来信息补造**。

### 4.4 输出纠偏 vs 动力学外推（4 cells；组 H）

| Cell | 路径 | 用途 |
|---|---|---|
| `H0_DIRECT_PLUS_SPLINE` | 保留 exact SADT direct 预测，加零初始化小 spline correction；无 ODE | 检查简单后处理残差是否足够 |
| `H1_DIRECT_PLUS_ODE` | 同一 frozen/initialized SADT 主路径，加零初始化 latent ODE correction，初始输出必须精确等于 SADT | 检查 ODE 作为局部校正而非主 decoder 的价值 |
| `H2_DIRECT_PLUS_TIME_INTEGRAL` | H1 等容量、等 zero-start，但 correction 只依赖 horizon+history，不依赖 evolving `z` | **ODE state-dependent correction 的必要对照** |
| `H3_DIRECT_PLUS_ODE_RATE` | H1 + 仅 source-train 的合法未来 rate auxiliary loss；对比 S5 同方向正则 | 导数监督和 ODE 的增益是否耦合 |

**上面共有 F=6、S=6、D=8、H=4，合计 24 cell 名称；`F2=S0` 可复用同一次拟合，`D7` 是 D3 权重上的一次性评估干预、不新增模型拟合，实际训练 job 总数少于 96。** 如果轻量 P0 probes 已被纳入 F 类，则不得重复宣称新的独立模型。S5/H3 rate loss 的权重只在 lock 中提前设置 1 个固定可解释值，并单列训练曲线；若 raw derivatives 不可靠，标记 `RATE_LABEL_UNRELIABLE` 并保持无监督原始 loss 对照，不用未来标签补洞。

**强制机制对照配对**：
- 动力学存在性：`D3 vs S2/S3/S4`。
- 连续性：`D3 vs D6`。
- 状态反馈必要性：`D3 vs D1`、`H1 vs H2`。
- 真实初始状态必要性：`D3 vs D7`（只能支持本特定控制）。
- 非自治性：`D3 vs D2`。
- 非负不可逆损失：`D4 vs D3`，必要时 `D5 vs D4`。
- 增量 vs 主干破坏：`H1 vs H0`，以及 `D3 vs SADT`。
- 平滑/容量虚假收益：`H1 vs H0_DIRECT_PLUS_SPLINE` 和 `S3`。
- 输入增量：`F2 vs F0/F1/F3`，容量变化还须参考 `F5`。

### 4.5 ODE 工程正确性必须先通过

1. 自制合成 ODE：线性衰减、指数衰减、已知 time-varying rate、零向量场、step size 收敛、exact anchor recovery；测试 `Δn=0` 预测等于 SOH_K（若仅输出 future >=K+1，单独调用测试接口）。
2. 梯度测试：`z_K`, `fθ`, `rθ` 和初值 projection 的梯度 finite，非全零；检测 zero-init gating 后第二步 branch 能学习；与 PyTorch autograd 的有限差分抽查（允许合理数值容差）。
3. 固定 FP32 RK4，预注册积分总时距分段/步数（先用 N31 的 16 steps 做可复现基线；长范围误差可作为求解器收敛 **事后诊断**，不允许根据 inner 指标选更好的 step 数）。记录 NFE、FP32/AMP、最大中间值、NaN/Inf、梯度范数和总耗时。
4. **最关键：时间必须使用绝对 cycle gap**，例如 query physical cycle `n` 和当前 `K` 间的 `(n-K)`；为了数值稳定可用训练前固定全局常数（例如 5000）归一化，不得按真实寿命 `EOL_i` 单电池缩放。分清 physical cycle coordinate、label index 与 128 query position。
5. **确认所有模型只预测有效 future mask**。不能把样本尾部未观察到的轨迹当作 zero SOH；不能让积分 solver 偷用 true future EOL；未来标注在 EOL 后缺失，输出可计算但只在有标签的区间评分。
6. D4/D5 的物理语义只允许说是“有效净不可逆容量损失的软归纳偏置”，未经辅助电化学真值不能声称识别 SEI、LAM 或 LLI。

---

## 5. P1 批处理执行与资源策略（不许只做冒烟实验）

- **先实现所有 24 个 cells 和同一 orchestration runner，然后锁定配置，最后开始正式拟合。** 不要每做完一组看结果再修改下一组。若单个 cell 依赖不可用源曲线/硬性语义，记录 `BLOCKED_DATA`，剩余细胞照常执行。
- 开始前扫描 CPU/GPU、可用 RAM/显存、数据路径、磁盘空间和 CUDA/PyTorch。当前用户可使用 4090 类独卡或其他 GPU，但不能假定必定有 GPU/固定路径；自动检测 CUDA，给出 estimated fit time、总耗时预测、storage budget、queue 规划，并写 `RESOURCE_PREFLIGHT.json`。
- 默认顺序建议：先复现 `F2/S0` 在一个 locked task/seed 的数值及同源 order/hash → 完成所有候选预注册结构 smoke（仅测试功能，不作为性能证据）→ **P1 full 4 tasks × seed2024**。各 cell 要么从头训练，要么严格复用 identical artifact；候选尽量按 4 task 分组，相同任务各模型共享相同随机数初始化约定。
- 单卡采用 1 个主训练进程；禁止为了显存空余强行六进程并行造成 CPU/data loader 抢占。并行可只用于 P0 轻量统计或独立无 GPU 的后处理。设置 CPU thread 数，固定 DataLoader num_workers，缓存单次加载后的 source data；提供 `--workers`, `--device`, `--max-fits`, `--max-gpu-hours` CLI 参数。
- 预算：P1 的完整 cell 按 **最多 96 个 fits** 规划，最多 40 epoch/fit。**默认整轮 GPU 预算 24 小时**（配置可显式改）；预算达到前若预计下一个 fit 超出预算，将其标记 `PENDING_BUDGET` 而非假装完成。启动 4-cell pilot 只用于估算时间，不允许在 pilot 结果上挑性能赢家。
- ODE 太慢时优先使用缓存、固定 query、减少重复 forward，不能私自减少 ODE 步数与控制组不匹配；若算力无法覆盖全矩阵，事前锁定执行顺序和优先级 `D3,D1,S2,S3,D6,D4,D2,D7,D0,H1,H2,H0,F0,F2,F1,F3,F4,F5,S1,S4,S5,D5,H3`，并标明 `PARTIAL_BUDGET`，确保优先有完整的机制配对而不是做零散单例。
- 断点恢复：run manifests `PENDING/RUNNING/COMPLETE/FAILED/BLOCKED`，开始前检查 lock/hash/数据 ID；同一 cell 完成且 hash 对齐则跳过；正在运行的任务不可复用伪成功；中断保留能复盘的日志。不要将 RAW NPZ、巨型 dense predictions、多个重训 checkpoint 推到 Git；若为了阶段恢复必须保存权重，只允许本地受控缓存并列出处置规则，最终 git 不纳入权重。
- 每跑 10–20 fits 自动写 progress summary，输出 completed/failed/pending、GPU hours、预计剩余时间。但除重大 BLOCKED 外继续自动执行。

---

## 6. P1 预注册决策门槛与 P2 三种子确认

**主比较单位**：4 个 nested inner-holdout tasks 的 equal-task dataset-macro MAPE；gain = `baseline MAPE - candidate MAPE`（单位 **百分点 pp**，正值更好）。如果 task 内含多个 dataset，先 battery→dataset，再 task 等权；不要混成跨任务按电池数加权。paired effect 应在相同 task/seed 上计算。

**机制筛选门槛**（这些是工程优先级筛选，并非统计显著性检验）：

1. 任何升级的候选必须对 `SADT` 的平均改善 ≥ **0.05 pp**，≥ 3/4 tasks 正向，worst-task gain ≥ `-0.15 pp`。
2. 对最相关的 **必要控制**（例如 ODE 对 spline/time-only/discrete，stateful 对 state-shuffled，input signal 对 shuffled control）平均改善 ≥ **0.03 pp** 且 ≥ 3/4 tasks 正向。无法做 matched control 则标记 `UNATTRIBUTABLE_GAIN`，不可升级为确认的“机制”。
3. 若是低于 0.05 pp 但在几乎所有任务、长时距和计算开销有明显优点，记录 `SECONDARY_SIGNAL`，不单独作为论文主机制，也不允许为此临时修改门槛。
4. 所有性能必须可复算且无输入合同违规，若有 protocol leakage/metric defect 则所有相关运行 `INVALID` 不准排名。

**P2 计划**：P1 全部跑完后，一次性根据固定门槛选择**最多 6 个预注册候选**及其必要 controls，加上强基线，执行 `seed=42`、`seed=3407` 的四任务确认。避免“仅重跑赢家而不重跑 controls”，如控制已有 exact hash-verified 的 42/3407 成绩才可复用。预算规划为 **最多 64 个新 fit**；若 candidates+necessary controls 超出，预设优先顺序为：ODE necessity > smooth > information inputs > correction hybrid，然后只选完整对照组。

P2 的**确认门槛**：
- 同 seed/task 的匹配增益平均 ≥ 0.05 pp、**至少 9/12** 正向（如 4 tasks×3 seeds）、3/3 seed 的 task 平均收益为正；
- 逐域最差失误不得超过预设 -0.15 pp，且不得仅一项 source-internal task 拉动均值；
- 对必要 control 仍达到 ≥0.03 pp、≥9/12 paired positive；
- 各子任务/horizon 有效样本数充分，独立 audit PASS；
- 对 ODE 还必须记录相对直接预测器/Spline 的 FLOPs/NFE/runtime trade-off。

如全部 P1/P2 候选失败，**正常输出 `NO_MECHANISM_PROMOTED`，保留 SADT**，不要重新命名旧架构、自动追加优化器/网络或改筛选阈值。

如果 P1 超出总预算，程序应完成可执行优先队列并提交 `PARTIAL_BUDGET`，保证下次可 `--resume` 接续，而不是在成本未知情况下持续训练。

---

## 7. 额外的机制分析：在同一轮自动完成，不增添任意新模块

对 P1/P2 全部已完成模型离线输出：

1. **时距分解**：短/中/长、固定 query τ50/100/200/400、有标签尾部的分段误差；每段报告有效 battery/domain 数，不要把长时距缺标签当作改善。
2. **可观测性 vs horizon**：P0 early-prefix probe 的可预测 R²/MAE 随 horizon 变化；比较 direct/spline/ODE 的误差随 horizon 的关系。
3. **ODE vector-field诊断**：速率随时间/状态变化、solver path、`z_K` 范数及方差、向量场梯度、latent collapse 比例、ODE NFE、step convergence（只诊断），以及 state shuffle 后预测如何退化。
4. **物理限制**：合法观测标签的非单调率和模型单调违反率、capacity rebound/恢复点、在 observed SOH 非单调样本上的误差；明确 D4 对长期平滑损失的限制不等于强迫观测曲线严格单调。
5. **误差来源分解**：每域 MAPE/MAE、worst-task 增益、source-val–inner disagreement、长度分布依赖、prefix local slope 分组、是否被 HUST/Stanford_2 等困难域主导。
6. **能力–算力收益**：每个模型 trainable/active params、显存峰值、GPU hours、inference latency、NFE，防止贵 10× 才换来微弱 MAPE 改善却包装为工程优越。
7. **两项消融**：如果 ODE 获得入选资格，在 P2 已有模型上验证 `z_K` 正确对应 vs 随机置乱，`D3` vs 时间-only、`D3` vs 离散控制，不能仅展示 baseline vs full 的单条柱状图。
8. **反事实/诊断边界**：source-domain ID proxy 可作为检验“模型是否在利用域标签”的离线 probe，不作为部署输入；没有真实材料/温度/工况标签时不要编造物理解释，不能证明真正电化学机理被识别。

所有诊断要清晰分离 `source-train oracle`、`source-validation`、`nested inner-holdout`、`historical formal outer` 四个来源；绝不可混合排序。

---

## 8. P3 科研决策：明确区分至少四种结果分支

- **CASE A：早期 signal 有明确增量、ODE 超过所有必要控制、跨 seed/task 可靠。** 可形成核心创新主线：`Early-Observation-Conditioned Anchored Degradation Dynamics`。仅这是论文级 ODE mechanism candidate；仍需要新的独立外测、强 baseline、文献新颖性审计。
- **CASE B：early signal 有增量，但 17-knot spline/time-only 与 ODE 持平或更好。** 结论为：低维未来退化曲线结构有用，**ODE 必要性不成立**；下一步研究简化的形状预测，不继续强行组合复杂 ODE。
- **CASE C：SOH anchor 有效，额外 V/I/Q 在 matched controls 下没有稳定收益。** 分析输入语义/量化和任务级潜在不可辨识性；不能声称原始电化学信号完全无信息，也不能继续盲目堆编码器。
- **CASE D：source-validation 明显更好，nested unseen domain 不改善。** 这是泛化/域间动态变化问题；优先判断缺少信息与目标动态变化，不为已反证的 correction branch 加门控补丁。

对于成功候选，交付“论文 motivation → 可验证的数学机制 → 机制必要性对照 → 泛化证据 → 失败域 → 计算代价”的闭环；对失败候选明确 stop reason，不允许改变预注册定义让结果看起来为正。

---

## 9. 文献审计（只为解释机制，不准替代实验）

开始前在本地项目材料和现有参考中阅读/核实：`BatteryMFormer`、`PBT/BatteryMoE`、physics-informed degradation pattern decoupling、Neural ODE/UDE 相关研究。若可联网，再查正式出版来源，至少确认：

- 使用早期电压/电流/容量曲线预测长时寿命/完整轨迹的任务定义；
- Neural ODE、Latent ODE、UDE、physics-informed differential equation 在电池健康中的架构、输入与物理约束；
- 哪些模型拥有额外温度/材料/工况、阻抗、真实 SOC/ECM 参数，不能当作与我们同信息预算的直接公平 SOTA；
- 是否已有“early-prefix encoder + SOH anchor + latent integral dynamics”的高度接近先行工作，避免仅把组件拼接当作新颖性。

输出 `report/N34_LITERATURE_AND_NOVELTY_AUDIT.md`，至少 8 篇可追溯论文（优先近 3 年+经典 Neural ODE）；提供题名、年份、venue/DOI或官方链接、预测任务、是否使用额外协变量、与 N34 的重合点、可借鉴点。**没联网时只写核实到的材料，不杜撰出版信息**。不得用论文存在来替代我们的因果机制消融。

---

## 10. 文件组织、可复现性与自动审计

全部新文件尽量放在 N34 专属命名空间，**不污染既有 runner / 旧实验结果**：

- `configs/N34_INFO_DYNAMICS_BATCH_LOCK.json`：任务、数据、全部 24 cells、seed、optimizer、ODE solver 与步数、训练/评估 gate、GPU预算、每 cell 参数匹配目标，运行前写入并 hash。
- `src/models/n34_info_dynamics/`：复用 H0 base 的最小新模块（ODE/spline/rate/time-only/discrete），尽量统一 forward interface，严禁为了新机制偷偷修改 H0 backbone。
- `scripts/run_n34_batch.py`：CLI 支持 `--stage p0|p1|p2|all`, `--resume`, `--dry-run`, `--aggregate-only`, `--max-fits`, `--max-gpu-hours`, `--device`；支持自动 fault isolation 与 safe resume。
- `scripts/audit_n34_batch.py`：独立校验 split/hash/参数/initial output/order/mask/time-index/source-only/future access/completion；重算已有保存的小型 per-battery metric summary（不依赖在 test 上重推）。
- `tests/test_n34_data_and_ode_contract.py`：包含时间坐标、锚点、模型初始化相等、合成 ODE 梯度、future-only mask、NaN 防护及通道语义测试。
- `results/n34_batch/`：P0/P1/P2 的完整 TSV/CSV/JSON 审计、metrics、per-task、per-seed、per-horizon、optimizer traces 精简版、inference cost、manifest、完成标志；不提交原始语料和权重。
- `report/N34_MAIN_REPORT.md`：中文，按“问题—证据—结论—优势—劣势（风险）—下一步”组织，不能充满空洞的模型术语。
- `report/N34_MECHANISM_EVIDENCE_MATRIX.md`：行=H1–H8，列=必要对照、actual result、支持级别、负证据、claim boundary，能够快速判断哪个 idea 真正 work。
- `report/N34_NEGATIVE_RESULTS.md`：保留全部失败机制、运行证据、是否是实现错误或泛化失败。
- `report/N34_DECISION.md`：首段就写 `PROMOTE_*` / `NO_MECHANISM_PROMOTED` / `PARTIAL_BUDGET` / `BLOCKED_*` 和下一轮唯一合理研究方向。
- `report/N34_REPRODUCTION_AND_RESOURCE.md`：运行命令、Python/PyTorch/CUDA 版本、硬件、启动时间、总 GPU hours、峰值 VRAM、数据/配置/runner commit hash、如何 resume；缺失数据时详细指出待提供路径。
- `report/figures/n34_batch/`：论文风格图，图例不遮挡内容、字号足够大、勿在图里添加误导性的因果标签。

**必须提供的对照表**：
1. `ALL_P1_CELLS_4TASKS.csv`（即便未完成也保留 status）
2. `P1_NECESSITY_COMPARISONS.csv`
3. `P2_MULTI_SEED_MATCHED.csv`
4. `INFORMATION_PROBE_RESULTS.csv`
5. `ODE_VS_SPLINE_RATE_DIAGNOSTICS.csv`
6. `HORIZON_AND_DOMAIN_ERRORS.csv`
7. `COMPUTE_COSTS.csv`
8. `PROTOCOL_AUDIT.json`

**验证次序**：先 synthetic + unit tests，接着单 task baseline 精确再现，之后批处理 P1/P2，最后独立报告校验；不允许通过空文件或伪造哈希让审计 PASS。测试集是否曾打开的声明只能建立在已存 lineage/log 和当前代码访问规则上，不可假装拥有未记录的运行时系统审计。

**Git 提交**：每阶段将源码、lock、精简报告、审计和小型统计文件提交到新 codex 分支，push 后返回 branch/ref/commit。若远端权限不可用，保留本地 commit 并在报告中写明 `PUSH_BLOCKED`，不要声称已经 push。缓存与大数据写 `.gitignore`。

---

## 11. 执行策略与最终回复格式（Codex 请直接开始）

1. **不要先向我反复询问每个实验是否批准**；本提示已授权在新研究分支中按固定预算实现和执行上述 source-internal 实验，且不允许打开正式 outer test。正式新的独立外测、额外付费租赁、不可逆删除已有实验数据，需单独确认。
2. 先在报告中完成代码和协议审计；再创建/核对 24-cell lock；完成 P0、P1 全批和符合预注册门槛的 P2，不要做到中间就停下来只给计划。
3. 同时对少量 ODE、样条和信息 probe 做有独立预测证据的机制归因，不能在一篇报告里混淆 oracle 重建与前缀预测。
4. 如 P0 强制前置门 `FAIL`，或无法读取 corpus，则立即停止错误训练，完成阻塞审计与可复用工程交付，不伪造实验数据。
5. 预算不足时自动留下可恢复状态，尽最大可行范围完成**一整组有必要对照的模型**，剩余标记 PENDING，不要随意缩小 epoch 或修改 benchmark。
6. 最终中文回复**必须先给真实结果而不是描述已经写了多少代码**，按以下结构：
   - `完成度：P0=?, P1=?/96 planned fits（扣除复用）, P2=?/?; PASS/FAIL/BLOCKED`；
   - `候选机制排名（严格限定同 protocol，并注明 controls）`；
   - `信息瓶颈 vs 模型瓶颈的现有证据（可支持和不能支持的边界）`；
   - `ODE vs spline/time-only/discrete 的必要性是否成立`；
   - `跨任务/跨种子增益、最差域退化与计算开销`；
   - `最值得推进的唯一主线及其优势、风险`；
   - `仓库分支、commit、核心报告与审计文件路径`。

**底线**：允许零个机制通过。一个信息丰富、可复现、排除了多个假说的负结果，比让一个没有被必要对照证明的复杂模型恰好降低一点 MAPE 更有科研价值。现在请开始实际审计、编码、执行和交付。

