# N35：Early-Cycle Dual-Axis Representation & Cross-Domain Information Attribution
## PCSA 前100圈 V/I/Q 信息利用、跨循环局部演化与双视角编码器大规模机制审计 —— Codex 一次性交付 Prompt

> **执行任务，不是仅输出方案。** 你是熟悉 PyTorch、电池寿命轨迹预测、跨域泛化、统计学习与科研复现审计的研究工程师。请在用户现有 `fallenplum/PCSA` 仓库中，完成下述代码审计、模型实现、单元测试、成批训练、必要性消融、多种子确认、机制诊断、报告和 Git 推送。未经用户确认，不要打开历史锁定的正式 outer test 来选择新模型。所有无法实际执行的实验标为 `BLOCKED` 或 `PARTIAL`，不编造结果或填写推断数字。
>
> **一句话科研问题**：前 100 圈真实可观测 SOH 与 V/I/Q 是否包含可迁移的局部退化演化信息，而现有 SADT 的 `GlobalConv → cycle token → Transformer → masked mean` 是否因早期压缩而未充分利用？以 BatteryMFormer 的双视角思想为**已知先行工作/技术参照**，严格验证“局部区间 × 跨循环演化”是否必要、能否带来独立跨域预测增益；**不得把已被 BatteryMFormer 提出的双视角编码本身宣称为原创**。
>
> **工作范式**：一次性完成 P0 代码和可观测性审计 → P1 所有预注册结构/必要性候选的同协议筛选 → P2 通过门槛者及其对照的多任务多种子复验 → P3 表征机制、稳定性、资源和失败归因 → P4 形成下一篇论文可行性决策。请尽可能批量执行，不要每个小实验都来询问。只有需要用户提供缺失数据/授权新的独立测试集、不可排除的重大环境故障或超过明确预算时才中断汇报。

---

# 0. 先做仓库取证，防止沿用错误假设

## 0.1 工作分支

1. `git fetch --all --prune`，检查 `git status` 和远端分支。
2. 以 **`codex/n34-info-dynamics-mechanism-batch` 的实际远端 HEAD** 为父提交，创建新工作分支 **`codex/n35-dual-axis-encoder-audit`**。打印父 commit SHA 与代码/数据来源；不要基于旧 `main` 或失效的 N34 P1 初始版本。
3. 保留并标识 N34 修复前的作废结果；不得把 `P1_v3_matched_controls`、`P2_confirmation` 中的 `INVALID_PRE_REPAIR` 数据纳入对照结论。
4. 不覆盖已有研究报告或修改 N30/N34 的已锁定历史结果；只增加 `N35` 命名空间。

必须读取并在 `audit/N35_PARENT_AND_EVIDENCE_AUDIT.md` 记录摘要及路径：

- `configs/N0_TASK_CONTRACT.json`；`configs/N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json`；`configs/N34_INFO_DYNAMICS_REPAIR_LOCK.json`。
- `reports/N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md`、`reports/N31_0_ARCHITECTURE_ATTRIBUTION_REPORT.md`、`report/N32_P0_OBSERVABILITY_REPORT.md`、`report/N33_INPUT_REPRESENTATION_MAIN_REPORT.md`。
- `report/N34_P0_INFORMATION_DIAGNOSTIC_REPORT.md`、`report/N34_REPAIRED_DECISION.md`、`report/N34_REPAIRED_PROTOCOL_AUDIT.md` 和 `results/n34_batch/V4_REPAIRED_PROTOCOL/`。
- `src/models/n1_history_query/model.py`，特别是 `CycleEncoder`、`HistoryBlock`、`N1HistoryQueryModel`。
- `src/models/n33_input_representation/model.py`，特别是 `N33PatchEncoder`。
- `src/models/n34_info_dynamics/model.py`，特别是 F0/F1/F2/F3/F4/F5 输入归因 cell。
- `scripts/run_n1a_input_attribution.py`、`scripts/run_n14_source_holdout_coordinates.py`、`scripts/run_n31_0_architecture_attribution.py`、`scripts/run_n33_input_representation.py`、`scripts/run_n34_repaired_protocol.py`。
- 仓库中所有可找到的 BatteryMFormer 实现：包括 `src/models/raw_shape_adapted_batterymformer/`、`src/models/hierarchical_multiscale_batterymformer/`、`src/models/encoder_pretrained_hyper_batterymformer/`、`src/models/pdet_batterymformer/` 等，先按接口、协议、是否带元数据评估复用价值，不允许直接继承其不兼容实验指标。
- 用户提供论文：**BatteryMFormer: Multi-level Learning for Battery Degradation Trajectory Forecasting (KDD 2026)**，优先使用本地能访问的 `batterymformer(1).pdf` 或既有项目副本。若 Codex 工作环境内没有该文件，报告 `PAPER_ARTIFACT_NOT_LOCAL`；只用已审计的仓库代码和下方机制定义，不得假装读过论文全文。

## 0.2 已知事实，必须复核后再使用

- N30 唯一充分确认的稳定机制：**SADT state-anchored output coordinate**。历史 10 Li-ion outer LODO ×3 seeds：`ABS_DIRECT 3.529104%`、`SADT 2.763750%`。它们是 **历史已暴露的 outer 结果**，新架构不得用其挑超参，也不是本次最终独立验证。
- N34 修复版：24 registered cells ×4 nested tasks，96 manifest rows（注意 F2 复用 S0、D7 是评估性对照，记录行数并不等于独立训练次数）；单 seed 2024，`NO_MECHANISM_PROMOTED`。H1 ODE gain vs SADT `+0.1862pp`，但是 **vs matched spline `−0.0710pp`**，不足以支持 ODE 必要性；此次不再加入 ODE/Mamba/GNN/MoE 解码器。
- N34 输入对照：`S0/F2 FULL RAW 3.1950%`、`F0 SOH-only 2.9394%`、`F4 SOH trend representation 2.8916%`、`F5 descriptor-only MLP 2.7792%`，都是 4-task/single-seed 平均，不是确定的跨域优势或严格同构特征因果效应。特别要注明 F4 人为改造 SOH 历史、F5 更换了 head/backbone，不能直接解释为“SOH slope 优于 V/I/Q”。
- N33 的 `N33PatchEncoder.cycle_pointwise` 实现是 `Conv1d(..., kernel_size=1, groups=width)`，即**沿 cycle 轴并未发生跨循环混合**；并且最终 `mean(dim=2)` 合并 patch。这不是 BatteryMFormer 的真实跨循环局部演化编码器，N33 的负结果不能否定本轮主要假设。
- N34 `F3_CURVE_SHUFFLE` 使用固定 seed 的全样本同一置换，固定置换有可能被模型适应。因此本次必须新增**每电池独立确定性置换**及跨循环 patch 对齐破坏对照，保留原 F3 作桥接，而不能把它当作唯一负对照。
- 现有规范张量 `[battery,100,4,300]`，通道为 `[V,I,Q,normalized_within_cycle_coordinate]`。**第四通道不是已证实的实测 SOC**；之前 `float16` 量化、高频差分信息损失需要如实披露。不能为了复现论文将其重命名为 SOC。
- 论文 BatteryMFormer 在真实/协议推算 SOC 位置上进行 interval patch 和跨循环聚合，同时还有 aging-condition metadata、MDPM、ACDecoder 等贡献。本轮必须隔离 **encoder**，不把条件信息、memory 或 decoder 一起搬入，否则无法归因，也不称“完整 BatteryMFormer 严格复现”。

---

# 1. 锁定预测任务与数据边界

## 1.1 任务不可改

**只用历史前 K=100 圈的合法输入，预测完整未来 SOH trajectory**。与 N30 的 H0 保持一致：

- `cycle_curve_data`: `[B,100,4,300]`, 4 channels `[voltage,current,capacity,normalized_coordinate]`；
- `soh_input`: history indices `0..99`；`soh_prefix[99]` 是同一电池最后可观测 SOH anchor；
- target label 数组 indices `100..` 开始；统一 128 个 fixed future physical-cycle queries，`horizon=5000`；
- anchor 使用 **encoded SOH** 并对 query residual 做加法，评价时转真实 SOH：`real_soh = 0.8 + 0.2*encoded_soh`，严格核对实际代码索引和加法单位；
- EOL 仅用来决定目标 label 的有效 mask，不可用作未来时间坐标归一化因子；
- target test、未来 SOH、未来 V/I/Q、未来工况、数据集身份、EOL 以及真值 knot 不能进入 forward/推理特征。

**必须通过合成数据与真实数据的无泄漏测试**：对未来标签、EOL 数值（除评分 mask）进行任意打乱，历史 encoder input/预测输出不发生变化；anchor 为本电池第 100 个合法 SOH，不得对齐到 first-future target；同一 `query_positions` 与 N30 byte-level 一致。

## 1.2 训练与留域规则

沿用 N31/N34 已锁定的 4 个源域内部嵌套任务作为 **历史 development 机制筛选**：

1. `outer_HUST__inner_ISU_ILCC`
2. `outer_ISU_ILCC__inner_MATR`
3. `outer_RWTH__inner_Stanford_2`
4. `outer_MATR__inner_Tongji`

每任务先物理移除 outer 域，再将 inner 域从 train/val、normalization、checkpoint selection **完全移除**。仅源训练域拟合 scaler/网络；source validation 选 checkpoint；inner holdout 在预注册后仅作固定候选的规定评估，不能观察结果后继续设计并调试当前任务的网络。

额外为 P2 **在 P0 阶段、任何拟合前**，从已经验证合法的 Li-ion 10 域集合中生成 4 个不同的 `outer → inner` 任务（可由 SHA256(seed=3407, sorted domains) 确定，避免与上面完全重复），写入 lock 并保存生成代码。每个 outer 都从对应任务数据源先移除；inner 和 source train/val 不重叠；检查 inner 域训练集无泄漏。

**这些额外任务仍是源域内部 development，不得称 truly untouched outer test。** 仓库历史已经多次访问许多域的外测汇总结果，新论文最终验证仍应需要真正新收集/未用于选择的数据域；如没有新的独立评估域，结论明确限于开发性证据。

固定主要训练：AdamW lr `3e-4`、weight_decay `1e-4`、batch `32`、max `40` epochs、patience `10`、grad clip `1`、主损失与 SADT 一致的 **masked future query MSE**，checkpoint 用 source-val dataset-macro MAPE 选择；seed `2024`，晋级后 `42,3407`。可用 AMP 但 masked 数值归约 FP32。若某类编码器没有在 40 epochs 内收敛，仅作为预注册优化诊断报告，不准无限延长到它赢为止；可在事先写入 lock 的统一 `max80` 公平补充组中让 baseline+候选+control 同时延长，并与主表分开。

固定比较指标：主指标 **per-battery MAPE → equal-domain macro MAPE (%)**；附加 MAE、RMSE、tau50/100/200/400、固定 horizon bins、每 bin 有效电池数/数据集数。宏平均必须遵守 N30/N34 一致的定义。不能跨 `paper_lodo_v1/canonical_crosschem_v1/n_series_development_k100_v1` 等不同协议拼榜。

---

# 2. 科学假设——要检验独立机制，不追求任意小的 MAPE

**H-I（信息增量）**：前100圈 V/I/Q 在 SOH history 之外蕴含可迁移的预测信息；真实曲线在严格同构容量对照中应优于仅 SOH 和破坏曲线—历史配对的对照。

**H-C（Cycle encoding bottleneck）**：当前 GlobalConv stride4/stride4 与 AdaptiveAvgPool(8) 的过早压缩限制了有用局部模式；保留 patch 细节的 CyclePatch 或等容量 local encoder 应产生稳定增益。注意更大 token 数导致参数/计算变化，要计入对照。

**H-T（真正跨循环局部演化）**：对固定 local patch 的 `100 × d` 序列使用 `kernel > 1`、dilated TCN、temporal MLP 或 attention，优于 `kernel=1`（无跨循环 mixing）和 per-battery 独立循环乱序。

**H-P（局部身份与对齐）**：保留 patch identity 与同一局部位置的跨循环对应有用，优于 patch 均值、patch identity 随机扰动、每圈 patch 乱序。**没有真实 SOC 时仅称 normalized-coordinate patch**。

**H-F（双视角互补）**：同时保留 whole-cycle/global history 和 local-evolution tokens，优于同参数的 global-only、local-only、null-branch 以及两分支简单参数堆叠。

**H-R（相对变化）**：相对前 5 个已观测循环的局部变化（delta）对不同域的全局量纲/偏置更稳健，但它需优于绝对局部表征、delta-null 对照；不能把 noisy `float16` 差分说成物理退化机制。

**H-M（多尺度）**：不同 local patch 长度可能包含互补退化尺度，但必须优于同容量 single-scale 与 duplication/control，不能以参数量增加作机制证据。

**H-A（物理坐标与阶段对齐）**：如果能以独立原始记录和可信协议重建 charging/discharging segment 及一致容量/SOC 坐标，真实物理轴对齐可能有额外收益。若语义不满足，则标记 `BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE`，不得在当前 normalized coordinate 上冒充 SOC 运行。

**H-X（跨域有效性）**：真实机制增益不仅体现在 source-validation，也要在 inner source holdout 的多任务、多随机种子比较中成立，不能由单一 HUST/ISU 等任务主导。

---

# 3. P0：必须先执行的代码、张量、信息流审计（轻量）

## P0-A：逐算子审计 SADT、N33 与既有 BatteryMFormer

1. 用带 shape 的自动 trace + 手工断言画出 N30 H0 的数据流：`[B,100,4,300] → Conv(9,s4) → Conv(7,s4) → pool8 → projection128 → Transformer4 → mean → direct128`，核对实际 tensor shape、归一化、mask、梯度路径与 query head。报告每一级有效分辨率、是否包含 sample-axis positional information（不可把 `AdaptiveAvgPool` 当作完全无位置感知）。
2. 证明 N33 `Conv1d(kernel=1)` 对 cycle 轴没有 mixing：一个固定 patch 仅在 cycle j 注入干扰，查看其他 cycle 的 **进入后续 Transformer 前的 local representation** 是否变化。说明后续 Transformer 可间接混合循环，但局部分支本身不做跨循环整合。
3. 详细审查原始 `F0/F3/F4/F5`：F0 是否仍保留 SOH/normalized coord 的其他隐式通道；F4 是否人为替换真实 SOH prefix；F5 是否不是同构 encoder 替换；F3 是否是所有电池共享一个固定置换。由此生成能**排除容量、架构、时间位置信息混杂**的新输入对照。
4. 对比仓库的原始 BatteryMFormer 及衍生实现：有没有真正按 patch `m` 聚集 `[B,100,d]`，TempEnc 是否混合 100 圈，是否借助 aging-condition metadata、模型记忆或 decoder；保存接口/复杂度/论文相似度矩阵。若不能保持只有前100圈合法输入，只抽取一个合法 encoder 思想并标记 `ADAPTED_NOT_FAITHFUL_REPRODUCTION`。
5. 使用每个合法 source-train 域的曲线检查 300 采样位置是哪个量的坐标、charge/discharge 拼接是否有可靠元信息、phase 边界、V/I/Q 有效比例、flat/constant 曲线比例、double/float16 精度。**判断 SOC 与 absolute sampling coordinate 的区别**。

## P0-B：局部退化信号存在性（不得用于 test 调参）

在 source-train 内部固定 patch 分割 `M=15, P=20`，可补充 `M=5, P=60` 与 `M=30, P=10`；按每圈局部 V/I/Q 得到合法 summary（局部 mean/std/range、与首5圈均值之差、跨圈 slope、分位数变化）。

报告：
- 每个 patch 不同域的早期变化幅度、信噪比 proxy、float16 零差分率、每种 feature 的训练源域分布；
- patch×cycle 热图（原始和 first-5 delta），只给采样坐标上的解释，不贴 SOC 标签；
- source-train 组内按电池单位划分 train/probe-val 的 ridge、小树和简单 MLP 预测未来 delta-SOH at fixed tau（50/100/200/400），采用 inner-source holdout 诊断；
- SOH-only vs V/I/Q-stat vs SOH+V/I/Q-stat 的 **conditional incremental signal**，以及每 battery 独立打乱曲线序列、跨电池错配的负对照；
- 若某局部统计无可靠物理意义，只报告 canonical-space proxy，不能说已发现 SEI/LLI/LAM 等材料机制。

保留 N34 frozen H0 probe 缺失的教训：**本轮必须在合法训练完成后，将 source-only best encoder 的 state_dict 按本地非 Git 小文件缓存用于 probe，同时保存 SHA**。不得声称通过随机未训练权重完成 frozen H0 probe。缓存路径 `.cache/n35_states/` 加入 `.gitignore`；如果运行平台重启导致丢失，标记 `BLOCKED_CHECKPOINT_UNAVAILABLE`，不能伪造 latent probe。

## P0-C：机制具象测试

构造人工 synthetic `[B,100,M,d]`，在仅一个 patch 的 cycle10～90 添加可预测 ramp；验证：
- `kernel=1` 无跨循环 mixing，`kernel>1` 真的在 cycle 邻域有非零影响；
- same-patch temporal encoder 的循环置换导致可检测的表征变化；
- patch identity 有效时区间 m 与 m' 的特征可区分；
- patch order perturbation、不成对错配与空输入控制有效且不泄露标签；
- 所有 decoder 输出初始 anchor 单位一致，第一未来查询不是 `SOH[100]` 真值；
- 保证所有适配模型都能反向传播且没有隐式 `detach`/死分支，计算参数的 **total/trainable/active-forward** 数量。

**P0 交付**：`audit/N35_INPUT_ENCODER_FORENSIC.md`、`audit/N35_PHYSICAL_COORDINATE_SEMANTICS.md`、`results/n35/P0/LOCAL_SIGNAL_STATS.csv`、`results/n35/P0/CONDITIONAL_PROBES.csv`、`results/n35/P0/SHAPE_AND_GRADIENT_TESTS.json`、至少 3 张局部变化/跨域分布图、`configs/N35_DUAL_AXIS_LOCK.json`（实验之前落盘，包含所有 cell 配置）。

---

# 4. P1：一次性跑完的预注册编码器结构矩阵

## 4.1 共同控制接口

所有正式 encoder candidate 接收完全相同的合法 `curves, physical, cycle_mask, anchor`；除明确的 input-ablation cell 外，保持完整 SOH/V/I/Q 信息可用。**不得新增 aging-condition/temperature/chemistry/material labels**。为公平隔离 encoder：

- 保留 N30 精确 **SOH anchor**、128-query direct trajectory head、loss、目标索引、source-val checkpoint rule；
- 保留 N30 Transformer history 4 layer 作主对照。改变 encoder 输出时优先统一为 `[B,100,128]` cycle tokens；如 local view 另输出 `[B,M,128]`，使用预注册的 fusion，在进入原 history/head 前完成融合或者通过统一的 adapter 读出，且分别设等容量 global-only 与 null controls；
- 每个 candidate 输出接口 `forward(...) -> trajectory_queries/residual + audit_dict`，在训练、验证中严格采用同一插值/后处理逻辑；
- 编码器新增能力尽量匹配 active-forward 参数（建议控制在 ±5% 内），**参数无法严格匹配的候选必须有等容量无机制的 control**。同时记录 forward FLOPs/activation memory/wall-time；Patch×cycle Transformer 增加 token 数时不可声称“同等计算”；
- 对比机制尽量固定 seed、共享权重 scope 的初始 SHA 与数据 loader source order hash；在不相容的 layer 上用同一 RNG 初始化配对模块；匹配失败不得写作因果机制证据；
- **不得使用随机测试域或未来真值选择/训练 patch 区域或 patch 权重**；Patch 长度及层数预注册，不按结果增删。

## 4.2 候选 cell：按组锁定并批量执行

先构造以下 **26 个独立命名的实验定义**。遇到真正完全同构的 cell 可以复用训练结果，但必须附 hash/定义证明；每个 cell×task 都要有 `COMPLETE/REUSED/BLOCKED` manifest，不能把 REUSED 计入新 fits。

### B 组：现有主干与输入真实性（5 cells）

| Cell | 定义 | 核心归因 |
|---|---|---|
| `B0_EXACT_SADT` | N30-compatible GlobalConv+Transformer+mean+direct anchored head，不更改任何关键超参 | 主基线 |
| `B1_SOH_ONLY_SAME_BACKBONE` | 同 B0，三条 V/I/Q 曲线归零，保留合法 SOH 和 normalized coord，同样参数规模 | 曲线是否有增量价值 |
| `B2_SHARED_FIXED_CYCLE_SHUFFLE` | 同 N34 fixed cycle permutation，但记录所有电池共享同一映射 | 与既有 N34 结果可比 |
| `B3_PER_BATTERY_CYCLE_SHUFFLE` | 对每个 battery 由不含标签的 battery ID hash 生成独立固定 100-cycle permutation，仅置换 V/I/Q，SOH 不动；训练和评估均使用对应 deterministic 置换 | 排除模型学到一个可逆全局重排 |
| `B4_CYCLEPATCH_GLOBAL` | 用 CyclePatch(flatten+projection+small intra-cycle encoder) 替换 GlobalConv，但保持 100-cycle history Transformer、anchor 和 head；匹配 B0 容量 | 过早 GlobalConv 压缩是否限制表现 |

### L 组：真正的「局部 patch × 跨循环」必要性（10 cells）

以 `M=15,P=20`、前三条真实 V/I/Q 通道，先学习 `[B,100,M,d]` 局部 token，不将规范化坐标伪装 SOC；局部 patch 的位置身份可由明确的 patch index embedding 给出，保证不同模型输入语义相同。

| Cell | 机制变化 | 关键对照 |
|---|---|---|
| `L0_PATCH_STATIC` | 每 cycle patch encoding 后直接 pool，无跨循环局部 mixer | L2/L3/L4/L5 |
| `L1_PATCH_K1` | 与 N33 相似的 `Conv1d kernel=1` 且不混合 cycle 轴 | L2 |
| `L2_PATCH_TEMP_CONV5` | 对每个固定 patch m 的100圈序列执行真实 `kernel=5` temporal conv | L1 |
| `L3_PATCH_DILATED_TCN` | 预注册 3-layer dilated depthwise-separable TCN（例如 dilation1/2/4，明确 receptive field），跨循环 | L0/L1 |
| `L4_PATCH_TEMP_MLP` | 每个固定 patch m 对整个100圈做共享 temporal MLP/GELU 聚合，参考 BatteryMFormer SOC View 的机制而非照搬完整模型 | L0/L3 |
| `L5_PATCH_TEMP_ATTN` | 轻量 temporal Transformer 沿100圈建模，严格固定层数/头数及内存预算 | L3/L4 |
| `L6_TCN_SHUFFLED_CYCLES` | 与 L3 等参数，但每电池局部特征时间轴独立 hash 乱序，保留局部幅度分布 | L3 应严格优于乱序 |
| `L7_TCN_BROKEN_PATCH_ALIGNMENT` | 与 L3 等参数，但各 cycle 采用独立 patch permutation，破坏同一局部位置跨循环 correspondence，保留每圈 patch multiset | L3 |
| `L8_TCN_NO_PATCH_ID` | 与 L3 等参数，patch positional embedding 统一均值/常量，避免参数量变化 | L3 |
| `L9_TCN_EARLY_PATCH_MEAN` | 与 L3 等参数，但在进入跨循环模块前对 patch 轴做平均，消除明确 patch identity，匹配通道/宽度 | L3 |

注意：`L*` 家族默认使用同一 adapter 将局部表示转为 `[B,100,128]` 后进入固定 SADT history/head，以使它们与 B0 可比；同时在 P1 下文 F 组考察独立 local tokens 与 global tokens 的双分支融合。对于 `L4` 若 temporal aggregator 只产生每 patch 一个向量 `[B,M,d]`，必须定义统一、可审核的广播/交叉适配策略，并有 matched static control；不可仅因为接口不同把不对等架构混在同一因果表。

### F 组：真正双视角融合与非增量控制（11 cells）

| Cell | 定义 | 要验证的点 |
|---|---|---|
| `F0_GLOBAL_NULL_BRANCH` | 精确 SADT global-cycle 分支 + local branch 参数库但输入全零/输出置零，保持有效参数或增加等容量 global branch 控制；可学习但不包含真实局部信息 | 新增分支/优化效应 |
| `F1_DUAL_TCN_LATE` | B0 global-cycle tokens + L3 的 local-evolution tokens，预注册 late fusion，不改 direct head | 双视角主候选 |
| `F2_DUAL_TCN_GATED` | 与 F1 相同两视角，学习融合权重（仅 source-train），配等容量静态融合 control | 学习融合是否必要 |
| `F3_GLOBAL_CAPACITY_MATCHED` | 将 F1 local branch 计算预算移给 global-cycle branch、屏蔽 local input；参数与 active-forward FLOPs 分别报告 | 排除增加容量 |
| `F4_DUAL_TEMP_MLP` | B0 + L4 (BatteryMFormer-like patch-wise shared temporal MLP)；同输出和 head | 与 F1 对比不同跨循环 mixer |
| `F5_DUAL_ABS_PLUS_DELTA` | F1 的 local branch 同时接收 absolute patch 与相对前5圈参考 patch；参数控制采用同宽度/同容量 | 相对退化变化是否互补 |
| `F6_DUAL_MULTISCALE` | F1 改为 P=10/20/60 三种尺度；总宽度/总 active params 尽量与单尺度匹配 | 多尺度是否必要 |
| `F7_CYCLEPATCH_PLUS_LOCAL_TCN` | B4 CyclePatch-global + L3 local，统一融合/头 | 两个视角是否互补于强 global |
| `F8_DUAL_CROSS_ATTENTION` | 将 global-cycle tokens 作为 query、local patch tokens 作 KV 的交叉注意力；与 F1 使用相近 capacity/FLOPs control | late concat/add vs cross-view interaction |
| `F9_DUAL_WRONG_BATTERY_RAW` | 与 F1 相同结构、训练/评估时将局部 V/I/Q 与另一 source-split 内电池错配（匹配 dataset/可见周期，绝不跨 train/val/inner 拿 donor）；SOH 始终保留本电池 | 局部曲线与电池特异性对应是否必要 |
| `F10_DUAL_LOCAL_NULL_CONTROL` | 真实 global + 同形 local token，但 local 来源为全零或固定随机无信息特征，参数/优化路径匹配 F1 | local branch 是否有真实信息 |

**计数检查**：B 5 + L 10 + F 11 = **26 cells**。若部分 L* 接口不允许按统一语义实现，应 `BLOCKED_IMPLEMENTATION_CONTRACT` 并如实计数；不得临时将 cell 换成容易跑赢的其他模型。

## 4.3 额外真实物理坐标试验（可选，独立支线，不算 26 cell 主矩阵）

若 P0 审计证明能从已有原始记录**仅用前100圈**恢复明确 charge/discharge 分段、合法电流积分、起始 SOC/协议区间、每 battery 名义容量，且能避免域间伪对应，则另运行：

- `A0_CANONICAL_COORD`：原采样坐标 patch 的 F1；
- `A1_VERIFIED_SOC_ALIGN`：以合法重构 SOC 对齐的双视角 F1；
- `A2_SOC_SHUFFLE_CONTROL`：相同 SOC 采样支持，但每电池以固定不同映射破坏跨电池同 SOC 对应；
- `A3_VOLTAGE_GRID_ALIGNMENT`：只对可靠单调充/放电段做无外推 voltage-grid 重采样，记录覆盖率与失败样本；若不能保证合法则禁止运行。

这组必须使用相同的电池样本交集、真实历史信息和模型容量；不可因为 A1 排除了困难电池而报告虚假提升。**如果 SOC 无法可靠计算，整个 A 组 BLOCKED，而非将 normalized_coordinate 当 SOC。**

---

# 5. P1 执行组织、统计与晋级门禁

## 5.1 高吞吐执行

- 在 P0 完成、全部 lock 落盘并自动测试通过后，P1 一次执行 26 cells ×4 既有 nested tasks ×seed2024 = **最多104 个 cell×task 结果槽位**（不等于104次独立训练，需区分 REUSED、BLOCKED、COMPLETE）。
- 尽量复用一致的 data loader、fold stats、source split、query index；共享原始 CPU 缓存与 pinned memory，避免每个模型重复读取整个 NPZ。实际训练只保留一个 GPU process 或受显存保护的有限并发，不允许以并行度造成 CPU 饱和或 OOM；项目曾有 vGPU CPU 限制。
- 每组必须成对调度：例如 L3 必须与 L0/L1/L6/L7/L8/L9 都完成；F1 必须与 B0/F0/F3/F9/F10 都完成。显存/时间预算不足，优先完成**含完整控制的机制家族**，而非只跑主候选。
- 默认**单轮最多48 GPU小时**（记录实际运行用时、GPU型号/显存、NFE=0、吞吐和 peak VRAM）；预算达到则持久化断点和状态 `PARTIAL_RESOURCE_BUDGET`，提供可执行 `--resume` 命令。若用户资源允许继续，自动续跑；不需要重新询问每个 cell。
- 每个 fit 保存 `training_history.csv`、`manifest.json`、`metrics_by_battery.csv`、`metric_by_horizon.csv`、source/inner split audit、initial/shared encoder hash、parameter/FLOP/latency。大模型 checkpoint 仅保存到被 gitignore 的本地缓存，最终只保留 P2 probe 所需模型。

## 5.2 主结果处理

对所有 cell：

- 报告 per-task dataset-macro MAPE (%)、4-task mean；`gain = B0 MAPE − candidate MAPE`，正值代表改善，单位**百分点 pp**，并单独提供相对降幅百分比避免混淆；
- 计算每个 necessary comparison 的 task-level gain、positive tasks、worst-domain degradation、paired bootstrap 区间（4 tasks 小，CI 宽必须注明探索性质）；
- 报告 per-task/per-seed 成绩而非只有 global macro；记录 source-val 与 inner-holdout 增益差异和样本量；
- 每个 horizon bin 显示参与电池数量，禁止在极少有效电池情况下把长时距增益解释为主结论；
- 同时给模型 active params、显存、epoch、训练/推理速度，避免计算成本被隐瞒。

## 5.3 机制级 gate（在训练前预注册）

单候选相对 B0：**mean gain ≥ +0.05 pp、至少3/4 tasks 正向、worst-task retreat ≥ −0.15 pp**；必要性对照：相对预先指定的每个机制必要 control **gain ≥ +0.03 pp、至少3/4 tasks 正向**。这些数是实验决策阈值，不是统计显著性保证。

- **跨循环信息必需**：`L3 > L1/L0`，并且 `L3 > L6/L7`；只有 L3 优于 B0 但无法赢过这些 control 不能称跨循环退化演化机制。
- **局部身份必需**：`L3 > L8/L9`；且破坏每圈 local alignment 的 L7 退化。
- **双视角互补必需**：`F1 > B0`、`F1 > F0/F3/F10`、`F1 > 可匹配的 local-only 强候选`；与 F9 的差必须排除“错误曲线仍然有效”的假象。
- **特征真实性必需**：`B0 > B1/B3` 可以支持 SADT raw 增量；如果 B0 并未胜出，但 F1 相对自己的 strict SOH-only / scrambled-input matched controls 有稳定收益，则只支持**新编码器**的增量利用，不要称原 SADT 已利用这些信息。
- **temporal MLP vs TCN**：`F4 vs F1` 与对应容量控制成对比较，不得仅因 F4 赢了一次就称 BatteryMFormer 技术因果上更优。
- **delta 与多尺度必需**：`F5 > F1` 与 fixed-width absolute+duplicate control；`F6 > F1` 与 single-scale equal-budget control；若对照无法完善，自动将这些结论降级为弱证据并增加对应 control，而不能直接晋级机制。
- 需要建立层级逻辑：如果机制 A 的必要对照 fail，不能因为叠加机制 B 后的绝对分数好，就反推 A 被证明有效。

**IMPORTANT**：P1 的全部 26 cells 是预注册探索性筛选，不用 inner-holdout 结果对原组候选临时修改 kernel/width/heads/patch count；一个假设 fail 后记录 negative，不做 N35.1/N35.2 式无限补丁。

---

# 6. P2：必要机制自动多随机种子、多任务确认

P1 后程序化读取 `P1_NECESSITY_GATE.json`。对完全通过必要性门禁的机制，最多选 **4 个机制代表（按锁定 score+机制类别优先级），每个必须携带全部 necessary controls**，追加 seeds `42,3407` 并在 **8 个 P0 预注册 nested development tasks** 上检查；seed2024 在额外4个任务也补跑。不得使用 P2 的结果反向修改 P1 gate 或结构。

预注册 P2 条件（统计单位是先 seed、后 task 的 paired gain；避免重复同电池假独立）：

1. 对 B0 和 matched controls 的平均 gain ≥ +0.05 pp；
2. 8 个 task 平均至少 6 个正向，3 个 seed 平均都正向；
3. 每个必要性对照的平均 gain ≥ +0.03 pp；
4. 不能出现单域灾难性退化被其它域掩盖（记录 worst task，默认阈值 −0.15 pp；若超限 fail）；
5. bootstrap/seed uncertainty、horizon error、资源成本均完整；
6. 只要某机制的必要对照失败，不能将其标为 `MECHANISM_CONFIRMED`，即使 candidate MAPE 绝对最优。

如果 P1 没有任何候选完成所有必要性门禁，P2 标记 `NOT_OPEN_P1_GATE_FAIL`，**不要为了“多做一些实验”把已经失败的机制强行推进**。不过 P3 的轻量信息归因诊断和完整报告仍必须执行。

注意：如果执行几百 fits 的计算成本超过48 GPUh，采用预注册优先级完成成组必要性对照 + 同一 seed 的 B0，不要跳过对照换取更多候选。必要时输出下一条可续跑命令和预计训练开销。

---

# 7. P3：即使没有晋级，也必须完成的机制诊断

这些实验应从 P1 已训练的权重和/或 source-only best weights 及预注册样本完成；缺少合法权重才 `BLOCKED_NO_CHECKPOINT`。不用未见域标签拟合额外表示或选择机制。

### D1. 早期信号的真实增量贡献

对 paired input ablation，在 **模型权重固定** 的 inference 下依次 zero/permute V、I、Q、SOH，再在 source-only 训练的匹配 counterfactual controls 中比较。**权重固定的 OOD input permutation 与重训练消融必须分两张表**：它们回答的问题不同。SOH anchor 不得随意置换导致输入标签泄漏或改变目标坐标定义。

### D2. Patch 的跨循环响应与保真度

在 train/inner 示例上对固定 local patch m/cycle k 做小幅输入扰动，计算 patch×cycle saliency/finite difference 或 integrated gradients；检查模型响应是否局部集中、是否随循环演化；与完全随机初始化/错位 patch 对照。**可视化注意力/梯度不能单独证明电化学机理**。

### D3. 表征探针（解决 N34 的遗留缺口）

保存训练完成、source-val 选定的 encoder state；冻结后分别提取 `global_cycle`, `local_patch`, `fused` representation。使用仅在 source train 拟合的 Ridge/linear probe 预测 future ΔSOH at tau50/100/200/400、区间 mean loss rate、未来 trajectory low-dim coefficients；在预注册 inner domain 上计算 R²、MAE、rank correlation、分域/长时距稳定性。加入同形随机表示和 feature-permuted controls；oracle future coeff 只作标签，**永远不进推理**。

### D4. 信息瓶颈与模型瓶颈区分

输出明确的 2×2 诊断表：输入 `SOH-only vs SOH+V/I/Q`，编码器 `SADT vs 经必要性验证的 strongest local+dual`。若有改善，进一步与 probe 表现、相似历史未来分歧和同域/留域 gap 联系；不能用几个模型穷举声称达到 Bayes bound。

### D5. 统计域归因与最坏域

统计每个域的 normalized input signal drift、early SOH slope、Patch-level delta variance、预测增益，给出先验指定的图表与置信区间。不得 post-hoc 按增益找阈值构建新 selector；最多把可能相关因素作为下一轮的预注册假设。

### D6. 跨 domain 的可对齐性审计

如果数据有可靠的 phase/capacity/voltage coordinate，比较原采样 patch 对齐与源域拟合的共用物理轴上的 patch 对齐（覆盖率和合法输入约束必须相同）。没有可靠坐标则清晰标注 `UNTESTABLE_IN_CANONICAL`，不是偷换任务为原始电池端点预测。

### D7. 资源与公平性

对所有候选绘制 `MAPE vs train time`、`MAPE vs active params`、`MAPE vs peak VRAM` 散点；报告 batch size、global/local token 数、sequence length、FLOPs 与可复现 seed。性能与资源相同量纲统计，不能将模型参数量相似等同于计算相似。

---

# 8. 工程规范与必备单元测试

**代码组织建议**（可以根据既有组织轻微调整，但交付路径须可追踪）：

```text
configs/N35_DUAL_AXIS_LOCK.json
src/models/n35_dual_axis/{__init__.py,encoders.py,dual_view.py,model.py}
scripts/run_n35_p0.py
scripts/run_n35_batch.py
scripts/audit_n35.py
tests/test_n35_shapes_gradients.py
tests/test_n35_cross_cycle_receptive_field.py
tests/test_n35_randomization_controls.py
tests/test_n35_no_future_leakage.py
audit/N35_PARENT_AND_EVIDENCE_AUDIT.md
audit/N35_INPUT_ENCODER_FORENSIC.md
audit/N35_PHYSICAL_COORDINATE_SEMANTICS.md
results/n35/P0/
results/n35/P1/
results/n35/P2/
report/N35_MAIN_REPORT.md
report/N35_MECHANISM_EVIDENCE_MATRIX.md
report/N35_NEGATIVE_RESULTS.md
report/N35_DECISION.md
report/N35_REPRODUCTION.md
report/figures/n35/
```

**强制测试**：

- `pytest -q tests/test_n35_*.py`：shape、gradient nonzero、canonical mask、query index、anchor 编码值、SOH 解码及 future-only target，固定 seed 完全可复现；
- 在 source train / source val / inner holdout / outer excluded 的 battery-id 清单上计算集合交并，`intersection=0`；scaler 仅按 source-train 拟合；不可用所有电池或目标域整体 mean/std；
- per-battery shuffle 与 per-cycle patch shuffle 的置换必须在不同电池/不同圈确实不同，在同一电池跨重启一致，且不改变原始 SOH/label/valid mask；
- `kernel=1` 和 `kernel=5/dilated TCN` 在 synthetic 跨循环影响测试上必须表现不同；
- 参数量 `total/trainable/active-forward`；数据 batch hash、initial common weights hash、selected state hash、runner & lock sha256；
- NaN/Inf 训练自动断言，并记录处理逻辑；不要吞异常直接填零；
- debug smoke 固定 source-only 小样本，运行后清除临时大文件；禁止 smoke 分数进入总榜；
- 以 `--stage p0|p1|p2|p3|all --resume --max-gpu-hours 48` 方式支持自动续跑、per-cell 全局重启幂等（完整 artifact SHA 匹配可复用，否则显示 stale 错误，绝不能覆盖旧结果）；
- raw corpus / GB级 checkpoint / dense future trajectories 不 push Git；真实需要 P3 probe 的 checkpoint 只放 ignored local cache，报告其 SHA 与缺失时的降级行为。

---

# 9. 数据分析与可视化交付标准

至少生成 10 个清晰、无元素重合的科研图，优先 PNG+PDF/SVG 两版（若资源限制 PNG 优先）：

1. `H0 vs new encoder` 网络数据流结构示意：明确 patch axis、cycle axis、global/local、fusion，注明第四通道是 normalized coordinate。
2. `Patch×Cycle` 的真实 source-train delta 热图：V/I/Q 分开、对比不同 dataset，展示 float16 限制。
3. N33 kernel1 vs N35 true temporal mixer synthetic receptive-field influence 图。
4. P1 26 cells 按预注册机制 family 的 mean MAPE+跨任务误差范围图；图中显式区分未完成/复用。
5. 四个/八个 inner task 上的 paired gain heatmap，明确百分比 vs pp。
6. F1 vs B0 vs null/capacity/shuffle 的必要性对照图。
7. Patch identity preserved / removed / shuffled 的 paired comparison 图。
8. 各个 horizon bins 的 MAPE 和有效支持电池数。
9. frozen global/local/fused probing R² 及置信区间，禁止把辅助 probe 当 end-to-end 主测试。
10. train VRAM/wall time vs error Pareto 图。

图面标题尽量不放图内（用文档 Figure caption）；不要出现 overlapping legends、负的 count、零 support bin 当有效样本；英文 Times New Roman（缺失可用 serif fallback）、中文用可用微软雅黑/思源黑体，保持统一清晰。所有结果既保存 per battery，也保存 per task、per seed，绝不只给漂亮图。

---

# 10. 最终科研判定规则：必须能说 NO-GO

正式总结按以下**互斥主标签**之一给出，附带合理次标签：

- `ENCODER_INFORMATION_GAIN_CONFIRMED_DEV`：至少一个新编码器在开发留域 P2 通过真实曲线 vs SOH-only、strict randomized、matched capacity 控制，且跨任务/种子稳定；**只意味着发展性证据**，不是新 outer 结论。
- `LOCAL_TEMPORAL_MECHANISM_SUPPORTED_DEV`：在上一个条件之外，true cross-cycle local mixer 明确优于 kernel1/no-mixing/shuffle control，双视角必要性对照也通过。
- `DUAL_VIEW_COMPLEMENTARITY_SUPPORTED_DEV`：dual view 优于 global-only、local-only、null branch、equal capacity，真实配对曲线有效；所有必要性门禁通过。
- `RAW_INFORMATION_NOT_SUPPORTED_UNDER_THIS_PIPELINE`：没有充分对照证据证明 V/I/Q 有正增量；**不能等同于物理上无退化信息**。
- `LOCAL_TEMPORAL_EFFECT_NOT_ATTRIBUTABLE`：新模型有绝对收益，但必要性控制同样好或更好；不得宣称局部退化机制。
- `NO_NEW_MECHANISM_PROMOTED`：完整通过预注册实验后无机制晋级；保留 SADT，说明主要可观测缺口。
- `INCOMPLETE_OR_PROTOCOL_INVALID`：泄漏、非法 SOC、关键错误、缺少数据/任务或未完成对照，禁止得出科研结论。

报告中**分别**回答八个具体问题：

1. 早期曲线是否在 SOH prefix 外有可信增量？哪些输入消融支持/反驳？
2. N30 GlobalConv 的信息压缩是否是真正 bottleneck？新 CyclePatch 做得如何？
3. 真实跨循环局部 mixing 是否优于 kernel1、time shuffle 和 patch mismatch？
4. 保留 patch identity 是否必要？
5. global-cycle 与 local-evolution 双视角是否真正互补？
6. 结果是否只是新增容量、计算、初始化/优化收益？
7. 哪些 Li-ion domains 获益或受损？是否在长时距稳定？
8. 如果无机制晋级，下一轮应继续 encoder、改输入任务、做概率预测，还是暂停？请基于证据择一推荐并列明优势、失败风险、成本；不能又给用户堆10个未筛选机制。

**论文定位**：BatteryMFormer 已有 SOC View 与 temporal View，因此仅复现双视角不是 novelty。如果双视角能工作，下一步的原创贡献必须建立在**无工况协变量情况下跨域局部区间的可比性、可观测可靠性、信息选择机制**等经过必要性试验证实的问题上；若没有独立增益，不得写创新故事。

---

# 11. 必须交付并推送的文件

Codex 在结束时应当：

1. 完成源码与测试，保存本轮所有代码 hash、环境版本、CPU/GPU/AMP/随机性记录；
2. 产出 `report/N35_MAIN_REPORT.md`（中文）、`report/N35_MECHANISM_EVIDENCE_MATRIX.md`、`report/N35_NEGATIVE_RESULTS.md`、`report/N35_DECISION.md`、`report/N35_REPRODUCTION.md`；
3. `results/n35/P1/all_cell_task_seed_metrics.csv`、`paired_necessary_controls.csv`、`gate_status.json` 和 P2 对应文件；
4. 自动汇总 `number_of_registered_cells`, `fit_slots`, `actual_new_fits`, `reused_fits`, `blocked_fits`, `completed_task_seed_pairs`, `gpu_hours`；
5. Git commit 并 push **`codex/n35-dual-axis-encoder-audit`**；不要把 NPZ/raw 大文件/训练 checkpoint 加入 Git。报告中给 commit SHA 和相对路径；
6. 终端最终反馈**简短中文摘要**，包含：完成状态；表现最好的可部署候选及 equal-domain MAPE；相对 SADT 及必要对照的 gain、正向 folds/seed；最坏域；是否通过 P2；论文机制是否成立；全部关键报告路径、Git SHA；若未完成列出 `--resume` 命令。

## 最重要的约束（重申）

- 不为了拿到正结果而更改实验门槛、将旧 inner 域当新独立 test、挑一个好看种子或利用未来真值拟合 early features。
- 不把 normalized coordinate 称为 SOC、不把 latent feature 直接称为 SEI/LLI/LAM。
- 不把“输入更多”“模型更大”“优化更容易”写成跨循环局部退化机制的证据。
- 不只是重跑一个 BatteryMFormer 类模型，而是解释为什么某项局部序列信息必须由跨循环编码器提取，及其对 unseen source domain 是否真的有价值。
- 不经用户确认就访问尚未暴露的严格新外测数据用于训练或调参；要做最终独立确认时另行申请授权并冻结一个新的模型版本。
- 如果结果依旧不好，**如实报告 NO-GO，并诊断尚未被区分的瓶颈；禁止再临时新增 ODE/GNN/Mamba/物理门控层补救**。

**现在开始执行 P0；完成合同与 synthetic 单测并锁定所有候选后，尽可能一批跑完 P1；符合门禁则自动续行 P2/P3，最后整理报告、提交并推送。**
