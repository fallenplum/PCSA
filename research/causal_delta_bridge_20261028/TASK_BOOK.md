# PCSA 下一阶段研究任务书
## 合法前缀上的自身差分复验，以及后续机制研究的进入条件

日期：2026-10-28（Asia/Shanghai）  
仓库：fallenplum/PCSA  
本轮性质：研究规划与 Codex 执行任务。本文生成时尚未执行下面的新训练。  
建议新分支：codex/causal-delta-bridge-20261028。这是拟创建的分支名，不是已经存在的分支。

> **执行摘要**
>
> 本次交给 Codex 的正式训练范围是 P0 + P1：把 C 的合法前缀与原研究任务的 processed future 标签建立可追溯连接，然后用 N / A / D 三臂完成同合同、同结构比较。先做四个既有开发 context × 两个 seed × 三臂，共 24 个 neural fits；只有满足预登记的扩展条件，才补第三个 seed，共计最多 36 个。
>
> 同时建立 SOH / absolute-summary / delta-summary 三种低成本 Ridge。所有模型共享 anchor、合法输入边界、未来标签和评分集合。
>
> P2 是本文件明确列出的下一阶段候选：保留原始差分、配准后幅值残差和配准位移的联合表示。**本轮不自动实现或训练 P2**；先用 P1 结果和必要的前缀几何诊断决定它是否成立。P2 不是已确认的创新模型。
>
> Codex 应完成明确修复、训练、评分和报告，无需为每个常规实现选择反复询问。遇到本文件定义的科学停止条件，交付结果并结束本轮；不要自行开启另一轮模块搜索。

---

# 1. 研究目标与本轮要回答的问题

## 1.1 持续不变的目标

仅用第 100 圈及以前可获得的 VIQ 与 SOH，预测之后的 SOH 退化轨迹，并研究对未参与该 context 训练的数据域的迁移。

本轮不把温度、材料、工况标签、倍率标签或数据集 ID 新增为推理输入。额定容量、DoD、单位和原始循环编号等已用于定义现有测量和坐标的静态元数据，可以继续用于数据变换；必须记录其来源，不能把额外元数据偷偷拼入预测器。

所称“SOH”必须附具体定义。C 的记录容量比例和旧 processed SOH 都不是自动获得认证的健康状态真值。

预测声明限于既有试验分布及其可以支持的跨域条件。未观测的未来使用策略可能改变退化轨迹；本轮没有额外未来工况输入，不能宣称对任意未来工况都能唯一预测。这个限制不改变本轮输入任务，但应在论文问题定义中明确。

## 1.2 三个顺序问题

1. **任务桥接：**原来的正向差分证据，能否在只依赖合法前缀的数据合同上继续检验？
2. **内容与表示：**RAW 数值内容是否在 SOH + anchor + 共同 mask 之外提供增量？自身差分是否优于绝对 RAW？
3. **机制：**若自身差分确有增量，是否存在可复现的曲线比较问题，使更合适的表示优于直接逐点相减？

本轮必须完整回答前两个问题。第三个问题形成有证据的下一阶段决策，不能先给一个模型命名再寻找支持理由。

## 1.3 本轮贡献的准确定位

P1 是研究依据的桥接与归因，不是论文方法本身。P1 通过也不能把“anchor + 自身差分”直接宣称为新算法。P2 将来的增益必须相对于 P1 的固定差分基线单独计算。

---

# 2. 已知证据与不应重复的工作

以下均为已读取的仓库证据；旧数值只作历史背景，不与新合同下的分数混排。

| 证据 | 已知结论 | 对计划的影响 |
|---|---|---|
| N36 retrospective | 旧 L 上 R1 zeroRAW 2.948178%、R2 absolute 3.027643%、R3 self-delta 2.806249% 等域 MAPE；R3 相对 R1 改善 0.141929 个百分点 | 有值得复验的候选，不宜断言只有 anchor 有效 |
| N36 域间结果 | 差分相对 absolute 的收益存在明显域间差异 | 要保留四域，不只选择有利域 |
| C-v1/HCLD | 已有强控制、内容读取、不同摘要、完整/粗/零 RAW 等实验 | 不再开展“完整曲线是否比粗曲线好”的大矩阵 |
| native Z/C/F | 报告明确说明它不是 N36 absolute/self-delta 匹配比较 | 合法前缀上的 N/A/D 三臂仍有明确缺口 |
| HCLD H_ALIGN | 学习 query 对 patch 做内容区域读取；后续包含 token 相邻记录差 | 不等价于对同电池早期参考做数值差，也不是 pairwise 单调曲线配准 |
| N43 OT | OT 用于早期参考圈的频谱距离与权重，后续为摘要差 | 不等价于保留配准位移的幅值/相位分解 |
| 最近输出头研究 | 表达能力、监督支持和预测能力并非同一问题 | P1 固定历史编码器、输出头与损失，不顺手继续输出头搜索 |

主要证据文件：

- [N36 结果](https://github.com/fallenplum/PCSA/blob/f3527acbb669b2a9566500cbe1f45afd97535f03/report/n36_mechanism_attribution/RETROSPECTIVE_REPORT.md)
- [N36 level/shape 分析](https://github.com/fallenplum/PCSA/blob/f3527acbb669b2a9566500cbe1f45afd97535f03/report/n36_mechanism_attribution/LEVEL_SHAPE_REPORT.md)
- [N36 原执行协议](https://github.com/fallenplum/PCSA/blob/f3527acbb669b2a9566500cbe1f45afd97535f03/report/n36_mechanism_attribution/RETROSPECTIVE_PROTOCOL.md)
- [native Z/C/F 已完成报告](https://github.com/fallenplum/PCSA/blob/efbde2017fa827fd63446a8b3bc8582f257277f6/report/autonomous_research_20261020/native_same_cell_risk_v1/RESULTS_REPORT.md)
- [C 的数据规则](https://github.com/fallenplum/PCSA/blob/921a87d59ee269ad5fd4f47b1802ba434865ec06/report/hcld_v1/C_DATA_RULES.md)
- [C baseline 科学复核](https://github.com/fallenplum/PCSA/blob/326ce69a189aa29cd0f87a421eecfbd01530e99b/report/autonomous_research_20261020/BASELINE_INNER_SCIENTIFIC_REVIEW.md)
- [query/objective 分析](https://github.com/fallenplum/PCSA/blob/326ce69a189aa29cd0f87a421eecfbd01530e99b/report/query_objective_audit_20261027/RESULTS_REPORT.md)

既有 source-validation 和四个 inner 域已参与过开发。新合同、新分支、新 seed 不会把它们变成独立盲测。本轮统一标记为 legacy development。

---

# 3. P0：只完成必要的数据桥接，不重开全面数据工程

## 3.1 复用位置

C 前缀实现基线：

- commit：921a87d59ee269ad5fd4f47b1802ba434865ec06
- scripts/hcld_data.py：extract_prefix_records、record_coordinates、record_soh、resample_record、prefix_features、fit_source_scaler、apply_source_scaler、RoleRegistry。
- scripts/prepare_hcld.py：process_cell、stack_role、build_task、complete_source_coordinate_traces。
- scripts/run_hcld.py：SourceArrays 及角色/来源检查。

N36 模型与训练算法基线：

- commit：f3527acbb669b2a9566500cbe1f45afd97535f03
- src/models/n36_mechanism_attribution/model.py
- src/models/n36_change_context/model.py
- src/models/n36_change_context/encoders.py
- src/models/n35_dual_axis/encoders.py
- scripts/run_n36_mechanism_attribution.py
- configs/N36_MECHANISM_EXECUTION_LOCK.json

**新建桥接 wrapper、runner、配置和缓存 namespace。** 原 runner 锁定了旧 L 和 32 单元，不能修改其锁字段来冒充本轮已经验收。原数据、旧缓存与旧报告保留。

本规划没有确认执行机上私有数据与缓存已经就绪。Codex 应先检查实际可用性，不把 GitHub 上的代码可读误当作数据可用。

## 3.2 输入合同

### 循环坐标

1. 建立 battery identity、原 record index、提供的原 cycle number 与规范 cycle ID 的对应。
2. 本轮目标是 canonical cycle 1–100。若数据集用 0-based cycle，只有在字段/数据说明支持时按明确规则转换。
3. 缺失循环保留缺失槽，不能拿第 101 圈以后的记录凑足 100 条。
4. SOH100 必须合法可观察；本轮不改为 latest-valid anchor。
5. 不能从未来轨迹形态倒推循环编号。重复编号或无法一一对应的条目必须有确定的来源规则；否则标记不合法。
6. 若某域无法建立物理循环含义，只能诚实称 provided-cycle / record coordinate。它不能静默混入“前 100 个物理循环”的主比较。

### 数值与插值

沿用 C 的记录局部容量定义、V/A/Ah 单位、charge/discharge 切分和支持掩码：

- SOH = 该记录合法 Qd 最大值 / (静态额定 Ah × 静态 DoD)。
- phase 符号阈值沿用 0.01C；每 phase 150 点。
- 只在相邻合法、同 phase、时间严格递增的支持段内部插值。
- rest、缺值、倒序/重复时间、规定的大间隔断段。
- 不跨 phase、跨缺口或向支持之外外推。
- 保留原 point mask、来源索引、插值权重。
- 所有非法数值在参与算术前清零；不能通过数值是否为 0 反推 mask。

C 原实现按 first100 retained records 工作。此处仅复用其 record-local primitive；不能直接假定旧 first100 缓存已经满足规范 cycle 1–100。

### 标准化

每个 context 单独拟合，只用该 context source-train：

- SOH 一个固定均值/总体标准差。
- RAW 每 phase、每 V/I/Q 通道一个固定均值/总体标准差。
- 标准差下限 1e-6。
- 缺失点不进入统计。
- 不对每块电池、每个循环、每条差分分别归一化。
- 不再拟合 delta 专属 scaler。

anchor 独立使用：

    z100 = (SOH100 - 0.8) / 0.2

它不是 source-standardized SOH，输出只加一次 anchor。

## 3.3 未来标签：固定旧任务，明确支持与终点

桥接优先使用旧任务的 processed SOH future，并以 battery identity + 原 cycle mapping 精确连接。未来标签可以经过离线平滑/清洗；它们只进入 loss 和 scoring，这本身不构成前缀泄漏。

规则：

1. 不使用旧 processed prefix 作为输入、physical SOH 或 anchor。
2. 不按数组行号硬拼 L 与 C。
3. 保留旧 processed SOH 的容量分母、标签值与可追溯的原终点语义。
4. 逐点标记原观测支持、清洗值、明确合成/外推尾段、未知处理来源。
5. 主评分排除已明确没有观测支持的合成/外推尾段。它们可以在附录描述，不能当作真实测量点。
6. 能定位到观测循环、但数值清洗细节未知的标签可以保留，名称为 processed SOH；报告未知比例，不能宣称其为独立 RPT 实测。
7. 旧任务若以 0.8 阈值定义终点，沿用并记为 processed-SOH threshold crossing。不能把 C 的全部 SOH > 0.01 记录直接当作“到 80% EOL”的同一目标。
8. 若原终点定义不能核验，仍可以报告原 processed future 支持上的桥接结果，但不得将其升级为“完整 80% EOL 轨迹已验证”。这项限制必须出现在主结论，后续论文确认阶段必须解决。
9. 若无法建立唯一 cycle 映射，不使用近似行号连接；输出受影响电池/域与具体原因。本轮不自动重写整个目标生成器并继续当作同一个桥接实验。
10. 新 prefix SOH100 与旧同坐标 processed SOH 可能不一致。报告两者的 origin offset 分布；不平移每块电池的未来标签使其贴合新 anchor。

本轮结果名称：causal supplied-product prefix → legacy processed future bridge。这里的 causal 仅指已提供数据产品内部的计算依赖；不认证未知的上游仪器流程。

## 3.4 查询与完整轨迹评分

新合同一次生成并保存唯一查询坐标：

    q = rint(linspace(101, 5000, 128, dtype=float64)).astype(int64)
    tau = q - 100

q 是 1-based canonical cycle。完成原记录到 canonical cycle 的映射后，若构建长度 5000 的稠密 target 数组，则第 c 圈存于下标 c-1；同时保存 query_cycles=q 与 query_indices=q-1，loss 用 query_indices 取标签。这个规则不允许跳过原 L record 到 cycle 的映射。

兼容旧插值工具时，新 wrapper 将继承的 query_positions buffer 统一替换为 query_indices.astype(float32)，插值仍在 0..4999 数组坐标上工作；报告与 tau 使用 query_cycles。不能用 q 直接索引长度 5000 的数组，也不能继续保留另一条旧浮点 linspace buffer。direct head 的 128 输出结构保持不变。

要求：

- loss 标签位置、直接输出头的输出位置、插值重建和评分均引用同一个保存的 q。
- 不再出现标签按整数取整、预测却按另一条浮点 linspace 解释的问题。
- head 仍为 128 输出位置的原 direct head，不改成新函数头。
- 训练 query 只有在存在对应有效 target 或原合同允许且来源明确的插值支持时才有监督；不因 query 无支持就伪造标签。
- 由 128 个输出按冻结规则线性插值得到可评分循环位置上的预测。只在 q 的范围内评分，不向范围外外推。
- 每块电池在自身有效未来支持上评分；统一统计支持数。
- 真正超过第 5000 圈的未来不被这轮覆盖，必须报告被截断数量。不能声称已覆盖这些电池的完整寿命。
- q 的上限不依赖当前被预测电池的真实 EOL；target mask、有效未来长度和终点不能进入 forward。

这一坐标修正是所有实验臂共同的数据合同修正，不是新模型贡献。新分数不能直接与旧 record-offset 分数相减。

## 3.5 队列与四个 context

使用原 manifest 的角色，不重新寻找更有利的 split。只按身份映射、输入合法性和预定标签定义形成公共 eligible 队列。

| context 标识 | 排除 outer 域 | 开发 inner 域 | 原 train/val/inner 数量，仅供核对 |
|---|---|---|---|
| C1 | HUST | ISU_ILCC | 352 / 38 / 142 |
| C2 | ISU_ILCC | MATR | 299 / 32 / 103 |
| C3 | RWTH | Stanford_2 | 386 / 41 / 101 |
| C4 | MATR | Tongji | 365 / 39 / 69 |

- 数量来自旧合同，不承诺新队列仍相同。
- 报告逐域、逐角色、逐排除原因的差额。
- 四个 context 均不训练或评分其 outer；outer 在此只是旧角色命名。
- 原始合法前缀但无可评分 future 的电池保留身份记录，评分记 NA，不记 0、不按结果删除。
- 不能按误差、是否容易预测、是否出现拐点、寿命长短重新筛人。
- 如果某个预定 inner 域整体无法形成可评分队列，停止四域主比较，交付 P0_BLOCKED；不静默用另一个域替代。
- 小样本域明确报告不确定性，不把同一电池不同 seed 当作新样本。

## 3.6 零训练检查与 P0 终点

只执行能排除当前具体风险的检查：

1. 任意更改第 100 圈后的容量、VIQ、终点，不改变 prefix 数组、scaler 输入集合和 q。
2. 标准化依赖仅来自本 context source-train。
3. 新 first5 reference 仅来自 canonical slots 1–5。
4. 内部 SOH mask 与 RAW pointmask 分离，RAW 缺测不会删除合法 SOH 历史。
5. 标签、EOL、未来长度不在模型输入字典中。
6. 共同 cohort、mask 和 source shuffle 在 N/A/D 间一致。
7. 一个有支持的输出可以完成有限前向/反向，无 NaN。调试最多每臂 5 次 source-only optimizer update，不用调试分数选方案。
8. 生成每个 context × query 的 source battery 数、source domain 数和各域支持数。

每个 context 必须有非空 source-train 监督与非空 source-validation 评分支持，否则 P0_BLOCKED。一个 batch 若没有任何有效 query 标签，跳过 optimizer update 并记录次数，不对零 loss 执行 AdamW 更新。没有 future 支持的电池身份仍保留。

**P0_GO：**数据身份、前缀、标签、坐标、公共队列可以一致定义，关键计算依赖检查通过。

**P0_BLOCKED：**仍有无法排除的未来输入依赖、关键身份/循环映射不明确，或预定域整体不具备可比支持。先完成能确定的修复，再列出剩余阻塞，不启动比较训练。

本阶段不要求重新认证所有上游仪器处理、不强制补 RPT、不查完所有数据集论文。报告应聚焦上述具体字段。

---

# 4. P1：严格匹配 N / A / D 三臂

## 4.1 张量和 reference

将 C 的 RAW 从：

    [B, 100, 2 phases, 3 channels, 150 points]

正确 permute 后按 charge / discharge 拼为：

    X: [B, 100, 3, 300]
    M: [B, 100, 300]

不能直接 reshape 而混淆 phase/channel。

原 N36 的兼容入口检查 [B,100,4,300]。新 wrapper 可以补一条全零第四通道满足旧检查，也可以明确改写自身的 _prepare；A2 内容编码只使用前三个 V/I/Q 通道。不要把三通道 X 直接送进旧四通道检查。wrapper 必须实际覆盖 raw_slots/表示入口，避免旧实现把新 mask context 再次置零。

X 已按 source-train 的 phase/channel 统计标准化。固定 canonical slots 1–5，在每个 point、channel 上只取合法值，按 25% / 75% quantile winsorize 后求均值，得到 reference r。

- 最早五槽没有支持的位置，reference mask 为 false。
- 不向第 6、7 圈寻找替代参考。
- 不把没有参考的点直接作为有效 0。
- 定义共同可比点支持 M* = M_current AND M_reference。
- 一块电池没有某个 RAW 参考支持时，保留合法 SOH 输入；三臂对该位置都屏蔽 RAW。

## 4.2 三臂定义

| arm | RAW 数值槽 | 共同输入 |
|---|---|---|
| N / nullRAW | 全 0 | standardized SOH、SOH mask、M*、anchor、固定坐标 |
| A / absRAW | X，限 M* 支持 | 同上 |
| D / selfDelta | X - r，限 M* 支持 | 同上 |

physical = stack(standardized SOH, 0, 0)。CE/EE 两列为 0。

N 是“无 RAW 数值内容”控制，仍有合法 RAW 缺测信息，不称完全无 RAW 信息。N/A/D 具有相同参数图和逐 tensor 初值；N 的部分权重因零数值输入可能没有同样的数据依赖梯度，因此不声称三臂有效容量严格相等。D vs A 是重要的同图表示比较。

D vs A 也改变了有效输入范数、静态信息和优化条件。记录训练前两种表示的数值尺度与缺测分布；P1 的正向结果只支持这种表示更有效，不能单独证明收益全部来自某个物理机制或“纯去除静态偏置”。

## 4.3 共同 pointmask 适配

原 N36 只有 cycle mask；本轮新增共同、无新参数的 pointmask 适配：

    context_slot = broadcast_to_3_channels(M*.float() - 1)

有效点 0、缺失点 -1，仍送入原 context_encoder。

- N/A/D 完全共享这个 context。
- 全点有效时退化成原来的零 context。
- 无效 raw value 在算术前清零。
- 这只是缺测适配，不称方法创新，也不称旧 N36 的逐字节复现。
- SOH cycle mask 与 RAW pointmask 分开。

## 4.4 固定网络

复用 N36 A2：

- delta_encoder：LocalEncoder('tcn', width=32, hidden=96)
- context_encoder：同配置
- soh_projection：Linear(3, 128)
- fusion：Linear(256, 128)
- 共享原 4 层 history Transformer、masked pool、128-query direct head。
- anchor 只加一次。
- 三臂均正常训练共享模块；“固定网络”指架构和训练规则固定，不是冻结 SOH 权重。

原注册参数约 803,204；实现时同时报告注册参数与参与实际 forward 的参数。不能通过添加死参数凑相同容量。

原 300 点 / patch_size 20 的划分会在 150 点 phase 边界跨 patch。本轮保留并披露这个局限，不顺手改 phase 分支、patch size、attention 或融合结构。

## 4.5 固定训练与选模

| 项目 | 值 |
|---|---|
| optimizer | AdamW |
| learning rate | 3e-4 |
| weight decay | 1e-4 |
| batch size | 32 |
| max epochs | 40 |
| patience | 10 |
| gradient clipping | norm 1.0 |
| loss | 有效 query 的 encoded SOH masked MSE |
| 附加 loss / regularizer | 无 |
| query | 第 3.4 节冻结的 128 位置 |
| checkpoint selection | source-validation 全有效轨迹，逐电池后等域 MAPE，严格更小才更新，平局保留更早 epoch |
| AMP | 沿已有 CUDA fp16 autocast + GradScaler；环境不同的必要数值适配须三臂一致记录 |
| num_workers | 0 |
| shuffle | source-train only；与 formal seed 相同 |
| history/head | 三臂完全相同 |
| source stage | 全部本批 checkpoint 封存后统一进行本批 inner 评分 |

同一个 seed：

- 三臂 full state_dict 初始哈希一致。
- shared history/head 哈希一致。
- 数据顺序与 shuffle seed 一致。
- 不做每臂专属学习率、early stopping、warm-up 或 loss 修补。
- 不根据 inner 分数选择 checkpoint。

若本机精度/设备不能执行原 fp16 实现，先修正统一数值路径并冻结；不能给表现不好的臂单独切精度。

---

# 5. 简单模型对照：三种同合同 Ridge

每个 context 做以下三种 Ridge；不重复 seed：

1. Ridge-S：合法 SOH 前缀 + 共同缺测/覆盖特征。
2. Ridge-A：Ridge-S 特征 + 固定 absolute RAW 摘要。
3. Ridge-D：Ridge-S 特征 + 同维度 self-delta 摘要。

固定特征提取：

- SOH：100 个 source-standardized 值，缺失置 0；另加 100 个 SOH mask。
- RAW 覆盖：每圈、每 phase 的 M* 有效点比例（200 维）。
- RAW 摘要：四个固定循环块 1–25、26–50、51–75、76–100；每 phase 分成 15 个固定时间网格 bin；每 V/I/Q 通道对合法点求块内/bin 内均值，共 4×2×3×15 = 360 维。
- 另加从同一 M* 计算的块/bin 支持比例 4×2×15 = 120 维，三种 Ridge 都有。
- A/D 的摘要使用相同 M*；缺失摘要置 0，并由支持比例指示。
- 共同 SOH/mask 特征使用同一 source-train 变换。A/D 的 360 维摘要共用在 source-train absolute 摘要上拟合的同一中心与尺度，不另拟合 delta 摘要专属尺度；无支持摘要按共同规则在变换后置 0，并保留支持比例。

输出：同一 128-query anchor residual。每个 query 在其 source-train 有效标签上做带截距的 Ridge；每个 context × Ridge 变体单独选择一个对全部 query 统一的 alpha，候选网格相同，使用 source-validation 全轨迹等域 MAPE 选择：

    alpha_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000]

不依据 inner 选 alpha。无任何 source 标签的 query 固定 residual=0，单列其风险，不将这些 query 从总指标删除。数值解法可用等价 primal/dual/SVD，以稳定和节省计算为准。

Ridge 允许摘要而不是完整曲线，因此它不是“神经编码器充分利用了全部 RAW”的严格反证。它的用途是判断简单表示是否已吸收主要增益，并提供同合同的强低成本参照。

不要直接复用旧 L/C 的 Ridge 分数；只有 input/target/anchor/query/split/scaler/selection hash 全部吻合的 artifact 才能复用。

---

# 6. P1 执行矩阵与停止规则

## 6.1 第一批：24 个 neural fits

    4 contexts × seeds [42, 3407] × arms [N, A, D] = 24

按固定顺序完成本批所有 source 训练、选 checkpoint、封存配置和预测代码，然后统一评价四个 inner 域。不要跑一个 inner 好看就改剩余任务。

这轮不重新引入 R0：N 已提供同图 null 控制，Ridge-S 提供简单 SOH 参照。旧 R0 仅用于历史说明。

## 6.2 唯一允许的扩展：增加 12 个

满足下面的“扩展条件”时，为全部四个 context、全部三臂加入 seed 2024：

    4 contexts × seed [2024] × arms [N, A, D] = 12 新 fits

总计 36。保留前 24 个，不重跑它们，不混入旧合同的 seed2024 artifact。该 seed 在新合同下必须重新训练。

## 6.3 指标和相对改善

令 M_X 是 arm X 的等域、等 seed 全轨迹 MAPE：

    gain(X, Y) = (M_Y - M_X) / M_Y

正数表示候选 X 优于对照 Y。所有百分比门槛均为相对误差比例，不是 MAPE 百分点。

门槛是预登记的资源决策规则，不是统计学常数、显著性或成功概率。不得看结果后改门槛或主指标。

## 6.4 第三 seed 扩展条件

只有同时满足才补 12 个：

1. 两 seed 汇总 gain(D,N) > 0 且 gain(D,A) > 0。
2. D 相对 N、A 的汇总 MAE 均没有超过 2% 的相对恶化。
3. 近端、远端两个分组中，D 相对 N/A 均没有超过 10% 的汇总 MAE 恶化；无支持的分组记 NA，不能当作通过。
4. 没有数据/数值失败使比较失效。

单 seed 或部分域方向冲突可以通过这一次扩展解决训练波动；第三 seed 之后不继续加 seed 寻找想要的结果。

若扩展条件不满足，结束 P1，按第 6.6 节交付相应结论。不能宣称某个算法被普遍否证。

## 6.5 差分研究 GO 条件（完成三 seed 后）

同时要求：

1. gain(D,N) ≥ 2%，gain(D,A) ≥ 1%。
2. 三个 seed 分别在等域汇总上 D 优于 N、A。
3. 对 seed 平均后，至少 3/4 个实际 inner 域中 D 优于 N；至少 3/4 域中 D 优于 A。
4. 反编码后的 processed SOH MAE 相对 N、A 均不恶化。
5. 近端和远端汇总 MAE 相对 N、A 的恶化均不超过 5%；完整报告中端。
6. 逐域、逐跨度风险完整报告，不能由一个域独占大部分平均收益而不说明。
7. 同合同 Ridge 结果已完成。

单列 M_D - min(M_Ridge) 及相对差。若 D 的等域 MAPE 不优于最强同合同 Ridge，标记 neural_advantage_not_established；这不撤销 D 相对 N/A 的差分结论，但不能宣称神经机制必要。若 MAPE 更好而 MAE 更差，标记 metric_tradeoff；只有 MAPE 更好且 MAE 不更差，才标记 neural_candidate_competitive。以上均为开发结果标签，不是显著性或发表判断。本轮仍在 P1 结束。

最强 Ridge 的误差对照是同一开发数据上的结果，使用其信息做研究决策属于开发；不能写成独立确认。

## 6.6 结果类型和后续动作

| 结果 | 可说的结论 | 本轮结束后的动作 |
|---|---|---|
| N/A/D 差异很小，A/D 均无可靠增量，Ridge 也无支持 | 当前表示、编码器和预算下没有获得增量证据 | 停止新增 RAW 模块；报告支持与缺测局限。不能说 VIQ 理论上无信息 |
| A 有增量，D 不优于 A | RAW 可用；自身差分不是已确认的优势 | 保留简单 absolute 基线，结束差分专属路线；不自动换另一种差分窗口 |
| D 有正向但未过稳定性/风险门槛 | 有开发信号，证据不足以投入机制模型 | 保留结果，指出唯一未决问题；不追加种子或超参搜索 |
| D 过门，但最强 Ridge 的 MAPE 不更差 | 差分信息成立，神经优势未成立 | 标记 neural_advantage_not_established；优先简单表示与理论分析 |
| D 过门，MAPE 优于最强 Ridge 但 MAE 更差 | 指标间有取舍 | 标记 metric_tradeoff；如实报告，不宣称全面优势 |
| D 过门，MAPE 优于最强 Ridge 且 MAE 不更差 | 有进入机制研究的开发信号 | 标记 neural_candidate_competitive；形成 P2 进入报告，本任务仍到 P1 结束 |

不要把一次 NO-GO 改写成“整个任务不适合创新”，也不要把一次 GO 改写成“已找到论文模型”。

---

# 7. 评分、风险与不确定性

## 7.1 主评分

将 encoded 预测转回原容量比例单位：

    SOH_hat = 0.8 + 0.2 × z_hat

逐电池，在有效未来位置上计算：

    MAPE_b = 100 × mean(abs(SOH_hat - SOH) / max(abs(SOH), 1e-6))
    MAE_b  = mean(abs(SOH_hat - SOH))
    RMSE_b = sqrt(mean((SOH_hat - SOH)^2))

- mask 由冻结 target 合同决定。
- 分母下限仅防止数值失败；若大量标签接近 0，则说明与原 0.8 终点任务不一致，应报告而非依赖 epsilon 掩盖。
- 先逐电池，再域内平均，再四个实际 inner 域等权、seed 等权。
- 不把全部 query 平铺后平均，使长寿命电池自动占更高权重。
- 无有效未来的电池记 NA 并报告数量。
- 主指标为 MAPE；MAE、RMSE 是必要副指标和风险护栏，不能事后互换主次。
- MAE=0.01 表示 SOH 比例差 0.01；换算为 1 个 SOH 百分点时应明确单位。

## 7.2 必须分层

按相对第 100 圈的固定绝对跨度 h：

- 近端：1 ≤ h ≤ 100
- 中端：100 < h ≤ 400
- 远端：h > 400，限本轮 q 范围

每组同时报告电池数和点数。不要用每块电池真实 EOL 的百分比构造推理输入或查询网格。

某域在某个跨度没有有效标签时，该域分层指标记 NA。分层汇总仅对有支持的域等权，同时报告参与域数和电池数；同一分组的 N/A/D 使用完全相同的域集合。只有整个近端或远端分组都没有支持时，对应门槛不可判定，不能视作通过。

另外报告：

- 每个域、每个 seed。
- source 监督支持为 0 域 / 1 域 / 多域的 query 区间。
- 原观测支持 processed 标签与处理来源不完全已知的标签。
- anchor-origin offset 分组，边界只用 source-train 分位点冻结，不按 inner 最优分界选择。
- per-battery 配对改善比例。
- 去掉任意一个域后的等域改善方向。
- 分离平均残差偏移（level）与去均值残差（shape），沿用旧 N36 level/shape 定义并写出公式；诊断指标不取代主指标。

监督不足的远端不能从总指标中删除。报告它们解释模型能力的边界。

## 7.3 不确定性

可以做 2,000 次固定 seed 的域内配对电池 bootstrap（统计 seed 可用 3407，不代表额外训练）：

- 重采样唯一电池 ID。
- 同一电池的所有 query、所有模型、所有 seed 一起抽样。
- 若同一电池跨 context 重复，保持关联。
- 报告 seed 间波动，不能将 seed 数乘进独立样本量。
- 区间仅描述这些域、这些已训练模型下的条件不确定性。
- 四个域不足以支持面向任意未知域的精确置信保证。
- 本轮有开发选择，普通 bootstrap 不会修正这种选择偏差。

---

# 8. P2：下一阶段的唯一候选与进入条件

## 8.1 拟研究的命题

在自身差分确有迁移价值的前提下，研究：

> 曲线间的原始逐点差分是否把纵向幅值变化与横向坐标变化混在一起；同时保留这两类变化，能否改善有限样本的跨域轨迹预测？

这是候选命题，尚不是数据结论。

说明性的观测模型：

    f_t(u) = r(u - delta_t(u)) + a_t(u) + epsilon_t(u)

在足够平滑、小位移的假设下：

    f_t(u) - r(u) ≈ a_t(u) - r'(u) × delta_t(u) + epsilon_t(u)

该式说明直接相减可能混合不同变化来源。它不证明 PCSA 的主要错误来自坐标错位，不证明 delta_t 是噪声，也不证明可唯一识别真实退化机理。

## 8.2 候选表示

    D_t(u) = f_t(u) - r(u)
    A_t(u) = f_t(gamma_t(u)) - r(u)
    P_t(u) = gamma_t(u) - u

预测器联合使用 D、A、P、SOH 与公共 reference 信息。

- D 保留原差分，避免只保留配准后曲线而彻底删除位移线索。
- A 提供相对参考的配准后幅值残差。
- P 明确保留配准位移，它可能本身有健康信息。
- 不把相位等同于测量噪声，不把 A 宣称为纯物理退化。
- 全部是前缀的确定变换，不增加原始信息，也不自动解决未来不可识别性。
- 可能收益来自有限样本归纳偏置或对明确观测扰动的稳健性，需要实证。

## 8.3 四项进入条件

P1 结束后，形成一页 P2_ENTRY_DECISION：

1. D 在本轮合法前缀合同上有稳定的数值增量。
2. 前缀来源坐标/采样诊断发现可复现的曲线比较困难；有依据区分纯重采样误差与可能的健康信号，不能只凭预测误差猜测。
3. 精读最近邻方法后，能明确写出实质差异；若只是已有 FDA 配准的直接应用，应按应用或表示基线定位，不能冒称新算法。
4. 确定一个主机制命题、一个消融矩阵、一个冻结实现，再考虑正式训练。

本轮允许用已有前缀与预测做有界的描述性诊断，但不训练 P2、不新增配准超参搜索。

## 8.4 坐标的合法性

若只有 normalized phase-time / sample index，gamma 只能称观测索引上的重新参数化，不能自动解释为相同 SOC 或相同电化学状态对齐。

若探索 Q(V)、V(Q)、I(Q) 等物理坐标表示：

- 只在合法、单值或明确单调的段上使用。
- charge/discharge、必要的 CC/CV 分段不能跨接。
- Q(V) 遇到 CV 多值段不能强行插值为单值。
- 保留 V/A/Ah 幅值、支持范围和端点。
- 不按每个循环的总容量各自缩放为单位区间而丢失容量衰减。
- 不用不同化学体系各自 min-max 电压来宣称已经对齐相同 SOC。
- 不超出观测支持。
- 同一条已观测曲线改变采样密度，是可研究的观测扰动；任意电压平移、时间拉伸、容量轴 warp 不能默认标签保持。

本文件不预先规定“用 DTW/OT/某个 gamma penalty 一定正确”。P0/P1 前缺少足够证据把这一选择固定为可执行科学方案。

## 8.5 将来的公平矩阵

如果主命题是 A/P 的互补作用，优先考虑以下同图 2×2 替换矩阵：

| arm | 三个内容分支 | 公共 reference 与 mask |
|---|---|---|
| G | D / D / D | 完全相同 |
| GA | D / A / D | 完全相同 |
| GP | D / D / P | 完全相同 |
| GAP | D / A / P | 完全相同 |

原 P1 D 直接复用作不增容参照，前提是 P2 没有改变数据合同。

如果 P2 新增了 P1 不具备的公共 reference 入口，P1 D 只作端到端性能参照。P1 D 与 P2 G 的差值可能同时包含 reference 信息与容量变化，不能解释为纯增容效应；机制归因以同 reference 信息的 G/GA/GP/GAP 比较为准。

关键细节：

- 所有 arm 共享同样的个体 reference r 信息。gamma 由 f 与 r 计算；如果只有配准模型得到 r，会混入额外输入收益。
- 三个内容 encoder 权重彼此独立，分支内使用不同初值；跨 arm 对应分支使用相同初值。
- G 的重复 D 分支必须实际参与 forward，是可用容量控制，不能用死参数凑数。
- P 通常单通道，D/A 是 V/I/Q 多通道；预先固定确定性等维接口，并说明复制/提升通道不增加 P 的信息量。
- 公共 SOH/history/head/anchor/优化器相同。
- D/A/P 不做逐电池、逐循环单位化；尺度只使用 source-train。
- GAP vs GA 测的是 P 替换一个 D 分支的净效应；GAP vs GP 测的是 A 替换一个 D 分支的净效应。不能过度解释为纯物理因果作用。
- 若论文还要主张“仅配准会删除健康信息”，需另立 alignment-only 对照；当前矩阵不支持该额外主张，不提前增加训练臂。

## 8.6 后续预算预案（非本轮队列）

若以上条件成立且冻结了具体实现：

- 首批可在两个预登记 context × 两 seed × 四臂 = 16 新 fits 做机制筛查。
- 通过后补到四 context × 三 seed × 四臂 = 48 个 P2 fits 总计，复用首批，不重跑。
- 加 P1 最多 36，共 84 个开发 neural fits。
- 84 只是这一路线的预算预案；本次 Codex 实际授权队列仍以 36 为上限。
- 无需为凑足 84 次而继续。任何阶段结论清楚即可停止。

P2 必须分别超过固定 D、同参考信息的 G、对应消融和最强同合同简单模型。只有 D 相对 N 的收益不能归入 P2。

---

# 9. 文献依据与创新性边界

以下提供研究起点，不是把所有相关论文列完。Codex 应将“已读全文”“仅核对官方摘要”“代码可复现性”分开记录。

## 9.1 自身差分与简单基线

Attia, Severson & Witmer, Statistical learning for accurate and interpretable battery lifetime prediction, 2021：

- 使用容量矩阵和曲线差分，讨论简单统计模型与复杂模型的比较。
- 支持认真检验差分表示及其坐标，不支持宣称首次使用 early-cycle difference。
- 任务/化学体系/工况与当前跨数据集完整轨迹任务不同。

原文：https://arxiv.org/pdf/2101.01885

## 9.2 幅值与相位的联合保留

Srivastava et al., Registration of Functional Data Using Fisher-Rao Metric, 2011：

- 函数型数据中的幅值/相位分析已有成熟方法，不是新的概念。
- 原文：https://arxiv.org/pdf/1103.3817

Francom et al., Elastic Bayesian Model Calibration, SIAM/ASA JUQ, 2025：

- 同时使用对齐函数和 warping 函数进行建模。
- 支持“位移信息不应随配准被直接丢弃”的方法学参考，但应用不是电池轨迹预测。
- 论文：https://research.tetonedge.net/Papers/Francom-2025-Calibration-JUQ.pdf
- 官方代码：https://github.com/sandialabs/EFBMC

因此，把 FDA 配准加到 anchor 上并改名，不构成已确认的算法创新。

## 9.3 电化学解释的边界

Weng et al., Differential voltage analysis for battery manufacturing process control, 2023：

- 电压/容量曲线的位置与形状变化可能承载电极信息；解释依赖测量条件和必要的参考数据。
- 不把普通倍率、无 half-cell reference 的曲线配准称为 LLI/LAM 的唯一辨识。
- 原文：https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2023.1087269/full
- 作者代码：https://github.com/wengandrew/dvdq

## 9.4 必须对照的相近电池方法

DITING, ICML 2026：

- 官方摘要已有 early-cycle health template、OT selective matching 和弱退化增强。
- 当前规划已核对官方摘要；未据此假装掌握完整方法公式。
- P2 进入前需读取全文/可获得的代码，核验是否存在与候选实质相同的构造。
- 官方页：https://proceedings.mlr.press/v306/miao26d.html
- 论文：https://raw.githubusercontent.com/mlresearch/v306/main/assets/miao26d/miao26d.pdf

其公开任务是 lifetime early prediction；若改为轨迹 head，只能称适配对照，不能将改造结果说成完整复现其原论文任务。

BatteryMFormer 也应进入相关工作差异表，尤其 physical/SOC views、元数据使用与验证划分：

- https://arxiv.org/html/2605.27044v1

文献缺少可运行代码不能阻止 P1 的标准匹配控制，但会限制后续“新颖性/SOTA 已证实”的结论。

---

# 10. P3：如果机制成立，怎样成为可投稿的研究

这是后续确认路线，不在本次 36-fit 队列中。

## 10.1 冻结后再做系统回测

先冻结：

- data contract / eligible IDs / query grid
- code commit / dependency versions
- 模型与超参
- checkpoint selection
- 全部 baseline 与消融
- metric code / error aggregation
- 终点、未观测 EOL 与超过 5000 圈的处理
- 主命题与失败解释

再做原计划十域 LODO：

- 每一 fold 的 scaler、训练、选模只使用其 source。
- 使用相同 prefix 和真实标签定义。
- 至少包括最强公平基础网络、固定 D、新候选，以及低成本 Ridge。
- 三个 neural 模型 × 十域 × 三 seed = 90 个确认阶段 fits；这是另一阶段预算，不计入 84 个开发 fits。
- 最近邻公开方法适配是另列工作，不能用不同输入或不同任务的原论文数字直接排名。
- 全域报告，不能删除失败域。

此前已经暴露的十域数据仍只能称冻结配置后的系统回测。重新划分已看过的电池不会恢复盲测身份。

## 10.2 外部确认

若之后有实际可获得、此前没有参与训练/选择/人工判断的新批次或新域，再做一次不调参的外部确认。此处没有假定这样的数据已经存在或可访问。

## 10.3 足够支撑方法论文的证据

至少形成以下闭合关系：

1. 问题：既有表示出现具体、可重复的失效现象。
2. 假设：何种观测条件下该现象会产生。
3. 方法：针对该现象改变一个核心机制。
4. 控制：同信息、同容量、同预算的普通方法不能解释全部收益。
5. 消融：关键部分对预登记的性质和预测均有贡献。
6. 泛化：多域、多 seed、固定跨度下结果一致，失败域有清楚解释。
7. 简单对照：改进超过相同 anchor 与输入边界下的强简单模型。
8. 文献：与最近邻方法的差别涉及机制或可证明性质，不只名字/任务换用。

理论可以证明在给定假设下的性质，不能免除真实性和预测收益的实验检验。CCF B/A 结果不由网络复杂度或训练次数保证。

---

# 11. 给 Codex 的实现与执行要求

## 11.1 推荐新增入口

下列是要求 Codex 新建的建议路径，不是声称仓库已经有这些脚本：

- configs/CAUSAL_DELTA_BRIDGE_20261028.json
- src/models/causal_delta_bridge/model.py
- scripts/prepare_causal_delta_bridge.py
- scripts/run_causal_delta_bridge.py
- scripts/finalize_causal_delta_bridge.py
- report/causal_delta_bridge_20261028/

建议 runner 支持：

~~~bash
python scripts/prepare_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json
python scripts/run_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json --stage p1a --resume
python scripts/finalize_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json --stage p1a
~~~

满足扩展条件时由同一队列运行 p1b，随后 finalize。实现时 CLI 可以按仓库已有风格合理调整，但 README 中必须给出实际可执行的命令。

## 11.2 必须保存的结果

合并为少量有用交付物，避免为了流程生成大量空报告：

1. PROTOCOL_AND_BRIDGE.md：合同、映射、差额、检查结果、标签/终点限制。
2. EXECUTION_LOCK.json：完整配置、四 context、24/36 unit 列表、代码/数据/scaler/query/initialization hash。
3. run_manifest.jsonl：每个 fit 的状态、耗时、选中 epoch、恢复记录、失败原因。
4. metrics_by_battery.parquet：本地私密逐电池预测/label/mask/配对指标与 provenance；大数组可用 NPZ/Zarr，文件格式按现有管线。
5. RESULTS.md：主指标、各域各 seed、Ridge、跨度/支持风险、配对不确定性、全部异常。
6. P1_DECISION.json：是否扩展、是否 GO、各条门槛的原始数值与理由。
7. NEXT_RESEARCH_DECISION.md：P2 四项进入条件是否满足；缺哪项、最小下一项工作是什么。
8. checkpoints/ 与恢复状态：本地保留选中模型及中断恢复所需内容。

源域预测/选模与 inner 评分使用不同阶段入口，防止意外读入未来标签。所有模型使用同一 metric 实现，并从保存预测独立复算一次主表。

## 11.3 保存与分支边界

- 使用独立研究分支或 worktree，不修改 main，不合并 PR。
- 按当前仓库的既有远端权限与保存约定，提交代码、配置、聚合结果和脱敏执行记录。
- 数据、真实电池 ID、逐电池标签/预测、权重、凭证和私人绝对路径保留在现有私密忽略目录。
- 不修改原始数据或删除历史实验。
- 若远端保存存在真实权限阻塞，保留本地完整成果并明确报告；不绕过权限。
- 不发送邮件、聊天消息或进行无关发布。

## 11.4 异常与预算

- 中断可以从相同配置 checkpoint 恢复，不能当成换 seed 的机会。
- 明确维度、mask、NaN 或实现错误可以修复；记录受影响的 fit 和使其失效的原因。
- 若修复改变数据/方法合同，生成新版本，旧结果保留，不混入同一主表。
- 实际失败重跑、GPU 时间与正式有效 fits 分开统计，不能隐藏成本。
- 本轮正式科学配置最多 36 个 neural fits；不增加新的 seed、窗口、loss、backbone 或超参网格。
- 若一个科学配置的实现已经正确，只因分数不好不得重跑。
- 不自动执行 P2/P3、outer 评价、额外新域或新模型搜索。
- 不为已有低风险常规修复逐次询问；只有确实缺少数据/权限/无法确定的关键科学定义才留下明确阻塞。

---

# 12. 机器可读的计划摘要

以下摘要不能覆盖正文中的数据和解释规则：

~~~json
{
  "plan_id": "PCSA_CAUSAL_DELTA_BRIDGE_20261028",
  "execution_scope": ["P0", "P1a", "P1b_if_gate_passes"],
  "future_research_only": ["P2", "P3"],
  "input_cutoff_cycle": 100,
  "input_variables": ["VIQ", "SOH", "legal_masks", "known_coordinates"],
  "new_covariate_inputs": [],
  "reference_slots": [1, 2, 3, 4, 5],
  "reference_aggregation": "pointmask_aware_25_75_winsorized_mean",
  "delta_scaler": "none_beyond_shared_source_scaler",
  "arms": ["N", "A", "D"],
  "p1a_seeds": [42, 3407],
  "p1b_extra_seed": [2024],
  "contexts": [
    {"outer": "HUST", "inner": "ISU_ILCC"},
    {"outer": "ISU_ILCC", "inner": "MATR"},
    {"outer": "RWTH", "inner": "Stanford_2"},
    {"outer": "MATR", "inner": "Tongji"}
  ],
  "p1a_neural_fits": 24,
  "p1b_additional_neural_fits": 12,
  "max_neural_fits_this_task": 36,
  "ridge_variants": ["SOH", "SOH_ABS_SUMMARY", "SOH_DELTA_SUMMARY"],
  "ridge_alpha_grid": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000],
  "query_rule": "rint_float64_linspace_101_to_5000_count128",
  "anchor": "(prefix_SOH100 - 0.8) / 0.2_added_once",
  "optimizer": "AdamW",
  "learning_rate": 0.0003,
  "weight_decay": 0.0001,
  "batch_size": 32,
  "max_epochs": 40,
  "patience": 10,
  "gradient_clip_norm": 1.0,
  "loss": "masked_query_MSE_in_encoded_SOH",
  "checkpoint_selection": "source_val_full_trajectory_equal_domain_MAPE_strict",
  "primary_metric": "per_battery_then_equal_domain_and_equal_seed_MAPE",
  "risk_metrics": ["MAE", "RMSE", "near_mid_far", "domain", "source_support"],
  "near_horizon": [1, 100],
  "mid_horizon": [101, 400],
  "far_horizon": [401, 4900],
  "p1_go_relative_MAPE_gain_D_vs_N_min": 0.02,
  "p1_go_relative_MAPE_gain_D_vs_A_min": 0.01,
  "bootstrap_unit": "unique_battery_cluster_with_all_seeds_queries_models",
  "data_status": "legacy_development",
  "outer_evaluations_this_task": 0,
  "automatic_P2_training": false,
  "automatic_P3_training": false
}
~~~

---

# 13. 可直接给 Codex 的启动指令

> 请在 fallenplum/PCSA 仓库中执行本任务书的 P0 与 P1。先读正文与列出的固定 commit 文件，在独立分支实现 C 合法前缀到旧 processed future 的可追溯桥接。完成必要检查后，运行四个 context、seed42/3407、N/A/D 三臂的 24 个匹配实验，以及三种同合同 Ridge。只在预登记门槛满足时补 seed2024，总计最多 36 个 neural fits。
>
> 请完整保存配置、checkpoint、逐电池结果、异常记录和可独立复算的聚合报告。按已授权的仓库保存约定提交代码与脱敏结果。常规实现修复自行完成，不反复请求确认。遇到定义明确的科学停止条件，就报告对应结论并结束；不要自动开始配准模型、P2/P3、outer 测试、额外 seed、超参搜索或其他新模块。
>
> 最终回答必须说明：合法前缀上 RAW 是否有增量、差分是否优于绝对 RAW、简单 Ridge 是否已获得相同收益、跨域和近远端代价是什么、下一阶段候选是否具备进入条件。不能只给一个平均涨点或一个模型名称。

