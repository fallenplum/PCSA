# PCSA N36 — Observable Degradation Change × Battery Context: 信息增量、互补性与弱解耦机制审计

> **交给 Codex 的完整执行指令。** 请以“可证伪科研实验 + 严格数据审计 + 一次性分阶段自动执行”为目标。不要只返回设计方案或示例代码；请在当前 PCSA 仓库中实现、运行允许的实验、生成机器可读结果和正式报告、审计后推送新分支。**允许结论为 NO_MECHANISM_PROMOTED；严禁为了得到正结果事后改变门槛或重新定义任务。**
>
> 主要科学问题：前 100 圈 SOH 与 V/I/Q 中，**早期相对变化（observable degradation change）**和**电池可观测上下文（observable battery context）**是否分别携带有关未来 SOH 轨迹的独立信息？二者有无跨域稳定的互补性？若互补性存在，额外的解耦/不变性正则能否产生超越单纯结构与参数量的必要收益？

## 0. 角色与非谈判原则

你是负责 PCSA 科学实验、实现和可复现审计的高级研究工程师。应主动纠正实现错误，但**不能**自行把失败的实验更换成一个全新的架构问题、改变预测任务、借用目标域标签调参，或隐瞒负结果。

1. 仓库：`fallenplum/PCSA`。首先检查远端并验证工作区，基于最近已完成的 `codex/n35-dual-axis-encoder-audit` **实际 HEAD SHA** 新建 `codex/n36-change-context-identifiability`。如发现后来已有更新分支，不允许静默合并；记录版本和原因。独立保存 N36 实验代码，禁止污染 N35 历史结果。
2. 必须阅读：`report/N35_MAIN_REPORT.md`、`report/N35_DECISION.md`、`audit/N35_FAIRNESS_AND_ATTRIBUTION_BOUNDARIES.md`、`audit/N35_INPUT_ENCODER_FORENSIC.md`、`audit/N35_PHYSICAL_COORDINATE_SEMANTICS.md`、`configs/N35_DUAL_AXIS_LOCK.json`、`src/models/n1_history_query/model.py`、`scripts/run_n1a_input_attribution.py`、`scripts/run_n14_source_holdout_coordinates.py`、`src/models/n35_dual_axis/encoders.py`、`src/models/n35_dual_axis/model.py`。如有未找到的附件或论文，明确 `NOT_AVAILABLE`，不要编造已阅读或代码已与论文一致。
3. 明确继承既有负结果：N35 P2 的 `L5_PATCH_TEMP_ATTN` vs SADT 仅 **+0.014814 pp**，6/8 个任务均值正向，2/3 seeds 正向，最差单任务-种子 **-1.168174 pp**；真实跨循环混合已经通过感受野测试；双视角和跨循环机制 **尚未晋级**。本轮不要重复 N35 的 32-cell 编码器搜索，不把 L5 作为“已有效”的主干，不开展 Neural ODE、Mamba、GNN、MoE 架构堆叠。
4. 这是**已有、反复暴露的数据上的 source-internal development**。历史 N30 外层 LODO 与 N35 扩展任务已被开发者看过；一切开发/确认结果均不能被包装为全新 untouched external validation。严格禁止打开、展示、筛选正式 outer/test 域预测或标签。若有真实、独立且从未被开发使用的新域，须在提交锁文件前明确来源、许可和边界；本轮默认**不启用**。
5. 开发问题目标是识别**统计上可观测的退化变化/上下文**；不能宣称无标签学得的向量就是物理 `LLI`、`LAM`、`Rsei` 或 `R0`。不额外注入未提供的 temperature、chemistry、protocol、dataset_id、EOL、future SOH、未来电流/负载等推理信息。
6. **不预先采用硬性准线性→加速轨迹、双指数规律、Arrhenius 硬路由、等效电路参数提取或时间距离定义退化阶段的对比正负样本**。这些先验目前没有必要的可辨识性/观测条件；只允许作为未来工作的文献假说，不进入主试验。
7. 不使用事后因看到 P1/P2 分数而新增候选、替换域、挑 seed、重改门槛。所有 `cells`、必要性对照、任务集合、统计聚合、训练预算、数据准入标准在第一轮拟合前写入 `configs/N36_LOCK.json`、对文件计算 SHA256、提交。**任何 P0 发现的数据问题必须在正式锁定之前修复并有审计记录；一旦冻结，只能版本化新协议，旧版完整保留。**

## 1. 研究假设：不要把模型结构等同于机制

- **H0-OBS（信息可观测性）**：仅有当前规范化 float16 曲线无法可靠辨认 SOC/充电阶段；对相同采样位置的跨循环差分可以作为**操作性变化描述符**，但不能未经核验称为电化学状态差分。
- **H1-DELTA（变化条件增量）**：已观察到 `SOH_1:100` 时，同电池早期 V/I/Q **相对变化**对未来多 horizon 的退化增量仍有部署可用的独立信息，其性能超过相同容量、相同训练协议的 `SOH-only` 和错配/打乱变化控制。
- **H2-CONTEXT（上下文条件增量）**：已观察到 SOH 前缀和变化信息时，电池早期曲线**绝对基线形态**仍具有独立预测价值，超过错误电池上下文与均值上下文控制。
- **H3-COMP（预测互补）**：变化路径 `z_delta` 与上下文路径 `z_context` 的联合预测，稳定超越仅变化、仅上下文、直接全 RAW、双分支同信息副本，以及同容量的简单 concat/单分支控制；并且任一路删除、破坏真实对应关系会带来可重复的损失。
- **H4-DIS（弱解耦的独立增益）**：仅在 H3 成立时，小权重的**可验证**表征条件不变性或去冗余约束可能改善跨域预测；若不优于无约束双路径，则不支持“解耦机制”。互信息最小化 ≠ 物理独立；低互信息 ≠ 有预测信息。
- **H5-DOMAIN（跨域失效机制）**：退化变化/上下文贡献在域间存在不均匀性；这种差异与曲线阶段可比性、归一化、SOH-only 性能和未来标签覆盖等因素**可能**相关。仅作关联诊断，不夸大为因果。

关键优先级：**先证明 H1/H2 信息贡献，再证明 H3 互补；H3 不成立禁止花费预算测试 H4 解耦。** 不允许先给网络两个名字、再依据模型可视化猜物理意义。

## 2. 预测任务和泄漏红线（必须原样沿用）

- `context_cycles = 100`。合法推理输入仅：`soh_input` 第 1–100 圈、`cycle_curve_data` 前 100 圈的电压/电流/容量/normalized within-cycle coordinate，以及在仓库原协议中明确验证由这些历史产生的 `cycle_features`（先审计 CE/EE 生成，不确定则分别记录并禁用相关候选）。`curve.shape = [B,100,4,300]`。第四通道**不等于 SOC**。
- `soh_prefix[99]` 是第 100 圈锚点，`trajectory[100]` 是第 101 圈的首个未来标签；禁止 off-by-one。保留编码协议 `real_soh = 0.8 + 0.2 * encoded_soh`。未来只按 canonical `trajectory_mask` 计算损失和评估。
- `horizon = 5000`，128 个**固定物理 cycle 查询**；禁止 `EOL`、目标真实终止长度、真实未来退化率或未来曲线用于编码、选择、query 缩放或池化。预测统一在 SADT residual anchor 形式：`yhat_query_encoded = anchor_encoded + delta_head(h)`。损失、评价、外推区间统一 N35/N1 合同。
- 固定 `4-layer history Transformer + masked-mean + direct128` 轨迹输出；保留 exact SADT anchor 和源训练标准化。不能为了候选增益同时更换预测头、标签损失、全局查询、未来曲线插值策略、数据过滤方式、任务定义。
- `train/validation` 从允许源数据中按原先 battery-id 分组构造，所有 scaler、feature selection、临时投影、PCA、异常阈值、probe、统计特征超参数仅用 source-train（及模型选择时合法的 source-val）；inner target、outer 不可参与任何训练/标准化/选择。不接受读取 target 未来用于非报告的衍生特征。
- 若计算未来 `ΔSOH`、寿命、膝点、未来退化速率，仅能在**源训练 probe 的监督标签**或合法 inner holdout 的最终报告指标中使用；绝对不得作为前向模型输入。不要以任何未来标签定义当前状态相似度/锚点/数据增强。
- 不采用 `domain_id` 作为推理输入，也不能在预测时用未标注 target 域全局统计作 adaptation。若要研究不同数据源，只限报告与开发域内 holdout 定义。

## 3. P0：数据可观测性、坐标语义和强制实现测试（必须先做）

### P0-A 实际数据合同审计

使用真实仓库 Dataset/NPZ 调用路径，在**源训练部分**逐域检查：

1. `V/I/Q` 每通道数值区间、长度、缺失 mask、float16 精度、相邻值重复比率、NaN/Inf、符号与单调片段，真实 `cycle_features` 的 CE/EE 语义及构造逻辑。
2. 检查前 1–5 与 91–100 圈的同一样本 index 对应的 V、I、Q 的跨圈统计一致性（操作性 coordinate comparability），区分**同一个电池内部**与**不同电池/不同数据集之间**的可比性；不要把 300 点的 normalized coordinate 解释为原始电压、荷电状态或物理时间。
3. 审计能否从可用原始记录追溯可信恒流充/放电区间、相同电压网格和容量基准；**只有同时通过原始数据字段、阶段和单位验证**，才解锁 `ΔQ(V)` 或平滑 ICA 派生特征。若不满足，标记 `BLOCKED_UNVERIFIED_PHYSICAL_AXIS`，并继续本轮其他实验，不可用插值猜测真实 SOC。
4. 检查 `ΔV`, `ΔI`, `ΔQ` 在 float16 存储造成的精度损失。`float16 -> float32` 仅避免后续算术继续低精度，不恢复丢失的原始分辨率。绝不允许因数值看起来平滑便调用 `dQ/dV`。
5. 校验 SOH 历史平均、斜率、末 10 圈趋势以及早期曲线描述符是否由相同 source-only 代码稳定再现。报告每个源数据集的有效电池数、曲线可用率、物理阶段可信等级 `PHYSICAL_VERIFIED / OPERATIONAL_ONLY / UNUSABLE`。
6. 将电流视为**施加激励与观测混合通道**，不宣称其数值本身反映退化状态；检查曲线强烈携带域/协议识别信息的可能性。

输出：`audit/N36_INPUT_OBSERVABILITY.md`、`results/n36/P0/DOMAIN_INPUT_CONTRACT.csv`、`P0_DATA_INTEGRITY.json`、`P0_DELTA_NUMERICS.csv`、`P0_PHASE_AND_AXIS_AUDIT.csv`、`P0_FEATURE_ELIGIBILITY.json`。

### P0-B 可复现 synthetic tests

必须编写并执行 `tests/test_n36_contract.py`，至少包括：

- 在一条人工 V/Q 曲线上施加已知局部变化，验证数值差分方向、窗口边界、mask 和准确性；确认 `delta=0` 的恒定输入输出符合预期。
- 构造跨周期线性趋势和相反趋势，使 `E_delta` 能数值区分；交换两个电池的 reference 应改变 context 但不应偷偷改变 true label。
- 针对原始/增强处理，任意更改 `future SOH / future EOL / outer labels` 后，所有推理特征与前向结果**严格不变**。
- 检查仅合法前 100 圈的信息进入 reference、delta、context；第 100/101 圈边界，真实 SOH 编解码、masked loss、query cycle 对齐。
- 检查改变第 50 圈曲线时，只有合法涉及此圈的变化描述符改变，且不同电池间不会因 batch 内归一化相互污染；masked 训练样本不会被作为真实 0 值误用。
- 错误电池 donor 必须在相同 source split、相同 domain 内、不同 battery id，采用**确定性的、一对一 derangement**；域内只有一个样本时标记 `BLOCKED_SINGLETON_DONOR`，不得偷偷改为跨域 donor。
- 更改 global seed、数据顺序和 batch 大小不影响**确定性的前处理结果**。

P0 未过合同或实现审计时**不得训练**，先修复后冻结新 SHA；所有错误留痕。

## 4. 特征与分支的明确实现（遵守当前可观测性）

### 4.1 Operational Δ / 退化变化路径：`E_delta`

注意：这里的 `Δ` 仅代表**从历史曲线观察到的相对变化**，不等于 LLI、LAM、SEI 或可唯一识别的退化反应速率。

输入只来自前 100 圈，示例：

```python
# x_raw: [B,100,3,300], source-train scalar/units already audited
# validity masks: distinguish missing cycles from genuine zero current
reference = masked_robust_mean(x_raw[:, :5], valid_mask[:, :5])  # [B,1,3,300]
change = x_raw - reference
# optional robust descriptors built only from cycles 1:100:
# early 1:5, late 91:100; mean delta, signed trend, local amplitude,
# shape summary at operational sample coordinate; log artifacts by domain.
```

- reference 默认为前 5 个可观测周期的源数据派生的**每电池**基线（可审计并避免使用任何未来信息）。不能用 target 域 mean/std 作为 reference；源训练 scalers 仍按 source-train 估计。
- 固定使用历史周期索引位置，而非真实 EOL 归一化 time。训练特征的波动区间、特殊缺失处理必须配有负控制。
- 验证 `change` 形状数值稳定。若某域比较局部 sample point 的物理意义无法证明，输出标注 `operational_change`，不得在论文中直接声称电极 ICA。
- 计算 `SOH` 趋势（first/last mean、斜率/曲率）可作为**共同条件输入**；不要把它藏进只有 `E_delta` 才能获得的信息中，从而使互补比较不公平。
- 优先两个复杂度档位：`HANDCRAFTED_DELTA_STATS`（CPU 探针/简洁 MLP）与 `LEARNED_DELTA_ENCODER`（从 N35 已有 patch/cycle 编码器中选定一种**固定算子**，不要大范围搜索）。

### 4.2 Context / 电池可观测上下文路径：`E_context`

使用同一电池前 5 圈参考曲线及其可用早期绝对形状、同样的 SOH 公共趋势和合法 `cycle_features`；可在冻结前确定是否使用首 5 圈均值和历史绝对描述符，不得使用域标签或不存在的工况变量。上下文指**可观测个体基线和测量相关统计量**，不预先宣称为化学体系或电池制造工艺。

主 `E_context` 不可偷看其他电池的标签；设计错误电池 context 控制时只允许用同源合法 donor 替换此分支专属的上下文输入，原电池 SOH、label、target mask、delta 路仍不变。可加入 source-train mean-context、constant-context 两种控制，用来检测 context 分支是否只是 extra capacity。

### 4.3 融合与 SADT decoder

统一学习到 `z_delta,z_context`，相同映射维度、共同 SOH token/公共特征，保留 N35 的 4-layer history Transformer / masked mean / 128 direct-query decoder / observed SOH anchor。

最简单且**预先固定**的双分支融合：`Linear(concat(z_delta,z_context,shared_soh))` 或等价 matched additive residual。不要本轮同时引入 gated-MoE、cross attention、ODE、prototype memory 等其它机制。为避免“两个分支仅复制 SOH”的假互补，对共同 SOH 主干和私有原始曲线信息做清楚的输入边界及 forward hooks。

需保留 embedding：`z_delta`、`z_context`、共同 SOH 表示、融合前/后、每个 future query 的预测；用于 P4 冻结编码 probe、shuffle 和塌缩诊断。**训练选中 state_dict 必须保存到本机缓存并保留引用 SHA**；如 Git 不允许存权重，保留路径+hash 与复现脚本，禁止用随机 encoder 替代未保存 checkpoint。

### 4.4 可选 ICA/ΔQ(V) 物理特征

只有 P0 证据显示有合规电压、容量单位和相同 phase/rate/range，才创建附加 `PHYSICALLY_VALIDATED_DQDV` 实验支线；使用 source-only smoothing 参数与安全的最小 `ΔV` 阈值，记录可用率和不确定性。

无法验证时保留 `BLOCKED`（**不是失败或负实验**），并且不妨碍主线执行。不得为了本轮交付强行把 normalized coordinate 映射为 SOC，或把 `I` 当稳定激励后拟合虚假的 `Rsei`。

## 5. P1：先做成本很低的条件信息诊断（CPU 优先）

P1 不是最终准确率对照；目的是决定相对变化/上下文两个概念是否包含**可迁移预测信号**，减少后续无意义模型训练。

使用和 N35 一致的 source-train 内部 grouped-by-dataset 交叉验证，**在 source-train 里**构造足够多的 domain-grouped folds；不得用 N35 的 inner holdout 或 outer labels 选择特征。每个 probe 的训练 scaler、PCA、特征选择和正则超参数只使用自己的 train fold。若 domain 数不足，记录样本数及 `LOW_POWER`，不可退化为随机 cell-wise split 冒充 domain generalization。

固定未来合法诊断终点：`τ = 50,100,200,400`，**先核对 actual target index**：由 `SOH_100` 到真实第 `100+τ` 圈应检查是否使用 `target[99+τ]`，不可继承 N35 先前发现的 `tau+1` 错位。覆盖不足时只报告有效电池数及支持范围，不做无有效样本的平均。

对每个 τ 拟合两种 CPU probe：`Ridge` 与 `HistGradientBoostingRegressor`（小固定预算），另可保留单个小 MLP 作为辅助，但不能因为 MLP 在一个域失败就调整直到有效。

**固定 P1 对照矩阵：**

| Probe | 输入 | 要证伪什么 |
|---|---|---|
| Q0 | SOH prefix summary only | 最小公共基线 |
| Q1 | SOH + operational delta stats | H1：相对变化的条件信息 |
| Q2 | SOH + absolute context stats | H2：上下文的条件信息 |
| Q3 | SOH + delta + context | H3：简单融合互补 |
| Q4 | Q3，但 delta 在域内按 battery 随机错配 | 真变化对应是否必要 |
| Q5 | Q3，但 context 在同域同 split 按 battery 错配 | 真上下文对应是否必要 |
| Q6 | SOH + raw curve pooled descriptors | 信息是否只是曲线统计量，非新机制 |
| Q7 | Q3 但 delta 替换为同容量、同尺度噪声/恒定支路 | 是否只是维度和参数更多 |

必须额外报告：`Q1-Q0`、`Q2-Q0`、`Q3-max(Q1,Q2)`、`Q3-Q4`、`Q3-Q5`，按**源留出域**及 τ 逐项配对；每个 probe 的 absolute MAE/median AE、R²、样本数、label 方差、失效/外推比例；不要对负 R² 截断为 0。用域级 bootstrap 作**探索性**区间，不把多个 τ 或重复域伪装为独立样本。

将结果分类：
- `SUPPORTED_PROBE_SIGNAL`：至少两个不同 τ（其中至少一个 τ≥100）和不少于 3 个独立 domain-grouped folds 中，真实输入在两个 probe 中至少一个有稳定且非平凡的 MAE 改善；具体阈值根据 **source-only baseline MAE 尺度**在 lock 中定义，建议相对改善 ≥2%，同时错配控制不应同样提升。
- `INCONCLUSIVE_LOW_POWER`：fold 样本不足、label 覆盖不足、数值不稳或方法间相反结论。
- `NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE`：正对照未通过，不能写成 `I(Y;VIQ|SOH)=0`。

**即使 P1 为弱或负结果，也完成简化的 P2 最小 4 组（SADT、SOH-only、delta、joint/原始 raw 匹配）以免 probe 方法太弱带来假阴性；但禁止打开 P3 的弱解耦阶段。**

输出：`report/N36_P1_CONDITIONAL_INFORMATION.md`、`results/n36/P1/PROBE_PER_DOMAIN_TAU.csv`、`P1_PAIRED_GAINS.csv`、`P1_FEATURE_RELIABILITY.csv`、`P1_PROBE_STATUS.json` 和 4–6 张有意义的研究图。

## 6. P2：严格预测任务下的**等容量、同任务**机制筛选

所有候选从统一的 N35 `B0_EXACT_SADT` 数据合同和预测头出发，训练相关范围完整重新训练（除非可以证明 exact baseline 代码+配置+数据哈希同一且历史复用不产生不公平）。用 shared seed 初始化与 source dataset order hash 确保可配对。**禁止拿 N35 不同分支的 MAPE 直接拼表作为 N36 结果。**

### P2 预注册实验单元（总共 16 个，必要时最小 4 组）

| ID | 模型（核心预测头固定） | 唯一识别的问题 |
|---|---|---|
| A0 | `EXACT_SADT_RAW`：N35 原始 SADT，SOH + RAW V/I/Q | 历史精确基线 |
| A1 | `SOH_ONLY_MATCHED`：与 A0 同主干，仅屏蔽 RAW/合法曲线特征 | 不使用 V/I/Q 的参考 |
| A2 | `SOH_DELTA_ONLY`：只添加变化编码器；上下文真实输入不进入模型 | H1 |
| A3 | `SOH_CONTEXT_ONLY`：只添加上下文编码器；变化输入屏蔽 | H2 |
| A4 | `SOH_DELTA_CONTEXT_JOINT`：两路径完整联合，无解耦损失 | H3 主候选 |
| A5 | `JOINT_DELTA_SHUFFLED`：保持 A4 容量，错配变化路径输入 | H1/H3 必要性 |
| A6 | `JOINT_CONTEXT_SHUFFLED`：保持 A4 容量，错配上下文路径输入 | H2/H3 必要性 |
| A7 | `JOINT_DELTA_NULL`：A4 的 delta 输入恒定/掩码且同构参数保留 | 变化路径存在是否必要 |
| A8 | `JOINT_CONTEXT_NULL`：A4 的 context 输入恒定/掩码且同构参数保留 | 上下文路径存在是否必要 |
| A9 | `JOINT_DELTA_DUPLICATE`：以另一个 context 副本代替 delta 支路，容量匹配 | 两支路互补 vs 冗余容量 |
| A10 | `JOINT_CONTEXT_DUPLICATE`：以另一个 delta 副本代替 context 支路，容量匹配 | 同上 |
| A11 | `SINGLE_PATH_CONCAT_MATCHED`：把全部真实输入拼接给同容量单路径编码器 | 双路径结构必要性 |
| A12 | `SINGLE_PATH_STAT_MLP_MATCHED`：SOH + delta/context 描述符，等容量 MLP 预测 | 只靠合理特征是否足够 |
| A13 | `JOINT_CONTEXT_MEAN`：上下文用 source-train 均值向量，模型参数同构 | 个体上下文 vs 恒定域风格 |
| A14 | `JOINT_DELTA_CYCLE_ORDER_BROKEN`：逐 battery 独立打乱 early V/I/Q 的跨循环顺序，但保留来源，SOH 不打乱 | 真实退化进程顺序是否必要 |
| A15 | `JOINT_DELTA_ALIGNMENT_BROKEN`：在合法样本坐标内破坏 delta 与真实 reference 配对；保持输入边际统计，显式记录方法 | 相对变化的配对语义是否必要 |

**重要**：A5/A6 必须在 source-train 与合法 source-val/inner 各自 split 里，按电池 one-to-one derangement；为避免 trivial OOD donor，可在开发前固定 `SOH100` 桶的近邻或同域同类样本配对作为**第二诊断**，但主门禁使用锁定的标准错配策略。不要根据 holdout 分数决定 donor 分配。

A14 打乱的是与该电池绑定的 V/I/Q 序列，不能仅用 N34 全部电池共享的可逆固定排列；同时需留意“顺序打乱可能改变输入分布”所带来的解释限制。A15 则应尽量保留值分布，只破坏 early-reference 和后续变化的正确配对关系；任何无法满足合法配对的域要标记 `BLOCKED`，并从相应归因结论中排除，而不是默认为改善。

**公平性**：

- exact A0/A1 与 A4 必须包含能归因的信息对照：单路径、null、duplicate、real wrong-battery、顺序随机化，不允许只看 `A4 < A0` 就声称解耦成功。
- 所有结构对照尽可能 **active trainable params ±5%**；若超限，设计预先锁定的 projection width 控制并重训，报告总参数、active、训练时间、显存峰值和 FLOPs 估计局限。参数匹配不等于优化公平，需相同训练预算和收敛诊断。
- 不采用简单的“零输入但 bias 仍激活”作为唯一 null；除零输入外记录 `forward`/gradient 实际支持，必要时增加 pre-reg matched noise/constant 分支，但新增必须发生在拟合前。
- 同一变体换 seed / 换任务训练的 source-val best selection 应独立完成，不能挑 source-val 曲线看着更平滑的模型；inner 只做单次终评。
- 不改变原数据源/下采样策略来使 candidate 胜出；如旧预处理物理意义未验证，记录 `OPERATIONAL_ONLY`。

### P2 任务、优化器与训练预算

- 首轮四任务沿用 N35：`outer_HUST / inner_ISU_ILCC`、`outer_ISU_ILCC / inner_MATR`、`outer_RWTH / inner_Stanford_2`、`outer_MATR / inner_Tongji`。请从 N35 manifests 机械恢复确切 battery split 与 source-val，禁止用新随机划分替代并宣称与 N35 matched。
- `seed=2024`，`AdamW lr=3e-4, wd=1e-4, batch=32, epochs=40, patience=10, grad_clip=1`，必要时 AMP 前向/FP32 loss，和 N35 的精确指标聚合；并行/缓存不得改变优化器 RNG 或 batch 顺序。
- P2 16 cells ×4 tasks = 最多 **64 个训练槽位**；若 P1 负结果触发最小路径，则 A0/A1/A2/A4/A11（**5 cells ×4=20 slots**）仍保留；A4 必须与至少一个 wrong/null 控制同任务计算，若实装需要可保留 A5 作为第 6 个基本单元（最多 24 slots）。
- 每个单元保存 source-validation MAPE、inner MAPE、逐电池/逐 horizon、best epoch、epochs trained、walltime、MAX VRAM、初始参数 hash、optimizer hash、train-loader order hash、source scaler hash、参数统计。异常值 NaN/Inf 和失败记录必须可见。
- 先完成全部同 seed 的配对控制，再做任何晋级判断；不可提前显示某个模型有 improvement 就增大其训练预算。

### P2 信息/互补机制门禁（以降低未来-only真实 SOH MAPE 为正向）

定义 `gain(B,C)=MAPE(C)-MAPE(B)`，单位 `pp`。对开发四任务的每个候选，最少要求：

- 通用预测效果：`mean_gain_vs_A0 >= +0.05 pp`，`positive_tasks >=3/4`，`worst_task >= -0.15 pp`。此处为**最初筛选门槛**，不是论文有效性证据。
- `H1-DELTA`：A2 相较 A1，并且 A4 相较 A5/A7 必须在真实变化对应下可重复改善；若独立于 SOH 的信息不存在，标记 FAIL，即使 A4 比 A0 好。
- `H2-CONTEXT`：A3 相较 A1，并且 A4 相较 A6/A8/A13 必须有真实个体上下文的独立收益。
- `H3-COMP`：A4 同时超过 A2、A3、A9、A10、A11、A12，且至少一项特定破坏真实对应关系的控制明显变差；所有关键 `necessary controls` 需平均至少 `+0.03 pp` 且 3/4 个任务方向为正。若全部 6 个控制要求过严，但部分实验单元能力不足，记录 `PARTIAL_EVIDENCE / NOT_PROMOTED`，不要删除失败对照。
- 另设 domain-wise worst vs SOH-only，不允许通过显著恶化 HUST/CALCE 类域来获得平均增益。
- 对于 `A4 > A0` 但 `A4 ≈ A11` 或 `A4 ≈ A9` 的结果，统一定性 `CAPACITY_OR_SIMPLE_FUSION_EXPLAINS_GAIN`，而不是机制有效。

请区分 `SCREEN_GAIN`、`MECHANISM_NECESSITY_PASS`、`LOW_POWER`、`NOT_ATTRIBUTABLE`、`FAIL`。锁文件冻结 gates 与多个必要控制的执行次序。

输出：`results/n36/P2/ALL_CELL_TASK_METRICS.csv`、`P2_PAIRED_COMPARISONS.csv`、`P2_GATE_STATUS.json`、`report/N36_P2_SCREEN_REPORT.md`。

## 7. P3：多随机种子与**不同目标数据域**的确认

仅针对 P2 同时通过必要性对照的主模型；无合格者**不得**把 P2 不合格者硬升至 P3。例外：为避免验证整体 RAW 假阴性，可在 P3 不开放情况下做轻量诊断，不称“确认”。

**确认域定义**：保留 N35 P2 的六个**不同 inner target**，每个 target 只选择一个**预先固定**的 outer 排除组合，避免将 8 对 outer/inner 当成 8 个独立域。建议锁定：

| inner target | outer exclusion | 既有来源 |
|---|---|---|
| ISU_ILCC | HUST | N35 P1/P2 |
| MATR | ISU_ILCC | N35 P1/P2 |
| Stanford_2 | RWTH | N35 P1/P2 |
| Tongji | MATR | N35 P1/P2 |
| HUST | MATR | N35 P2 |
| CALCE | UL_PUR | N35 P2 |

须先验证这六组可以在相同的 source-train/source-val 规范中合法生成；若出现目标域与 outer 域重复/数据不足，**在锁定前**修正并记录，不能在看到 MAPE 后替换。N35 的其他两个重复 inner task 只能用于 sensitivity，不计作独立域主证据。六个 target 都已经在之前 N35 工作中被看过，P3 只是**扩展开发确认**，不能称新独立测试。

- `seeds=[2024,42,3407]`。P3 至少包含 A0、A1、A4、A11、A4 最关键两个 null/wrong 控制 + 所有已通过 P2 的 finalist，**若无法同时完成对应 controls，不允许只测主模型**。
- 最多 `max_finalists = 2`，总新拟合预算建议 `<= 126`，在 `configs/N36_LOCK.json` 自动计算精确 upper bound。对已经同 SHA、同 seed、同 split 的 P2 runs 可复用，单独计数 `reused_run`，禁止宣称为新拟合。
- 主报告必须按 **unique target domain** 先对各目标域电池平均，再对 6 个域等权平均；每个 seed、每个 target 和两者矩阵逐项给出。单一 battery、单一 τ 无有效样本时不得当作完整 horizon 证据。
- 额外报告 source-val vs inner gap、短/中/长 τ 的 MAPE 和支持电池数；对于真实未来标签稀疏的 horizon 标记 `LOW_SUPPORT`，不能靠有效点 mask 造成虚假改善。
- `max(mean_gain vs A0, ...)` 不可代替完整必要性；预注册 P3 建议要求：`mean gain vs A0 >= +0.05 pp`、**至少 5/6 个 unique target domains 三种子均值为正**、**3/3 seeds mean positive**，且无任何 unique-domain 平均退化 >0.15 pp（单电池/单 task seed 恶化另行完整披露），关键控制平均 `>=+0.03 pp` 且方向在至少 4/6 域成立。若阈值下统计功效不足，原门槛照样报告失败，另作 effect CI，不擅自宽松。
- paired domain bootstrap 应对 domain-level paired gain 进行重采样，给 95% 探索区间，**不能**把每电池/seed/task 当成独立新数据集。按 6 个域分别报告特定失败源。实验已多轮选择，不能给频率学 p 值却不披露 multiple testing/exploration。
- 如 P3 无法在预算内完成全部必需 controls，状态为 `INCOMPLETE_CONFIRMATION`，而不是“确认机制有效”。

输出：`results/n36/P3/PAIRED_6DOMAIN_3SEED.csv`、`P3_DOMAIN_MACRO.csv`、`P3_HORIZON_SUPPORT.csv`、`P3_GATE_STATUS.json`、`report/N36_P3_CONFIRMATION.md`。

## 8. P3b：弱解耦/去冗余实验（**只有 H3 机制已在 P3 晋级时开放**）

**本轮不允许先跑物理损失或 MI 再找证据。** 若前述门禁失败，以下 cells 自动记录 `NOT_OPEN_NO_COMPLEMENTARITY`，且 0 次拟合。

在同一 A4 架构与控制上，比较**参数、预算、前向和标签完全相同**的三个版本：

- `R0`: A4 无额外正则（严格 baseline）。
- `R1`: 小权重**归一化交叉协方差**去冗余损失，仅采用 source-train batch，预设固定 `lambda`（建议相对预测损失规模校准、选定后冻结），不改变输入/预测头。注意相关性在物理上可能合法；结果不一定有益。
- `R2`: 与 R1 等损失量级的**有信息保持约束**（例如 source-train 已许可的历史可观测统计量轻量重构），防止路径输出恒定；不许用未来真实机制类别作为监督。
- `R3`: 只作为**可选**的稳定互信息估计器，如果没有经合成数据检测偏差/塌缩与梯度稳定性的可靠实现，标记 `BLOCKED_ESTIMATOR_UNRELIABLE`，不用代理相关性损失冒称 MI。

诊断 `z_delta,z_context` 的方差、协方差、有效秩、collapse ratio、互补信息移除损失、dropout/梯度范数、每个域的 gain；每项物理命名必须是 `observable` 而非 `causal degradation factor`。

**解耦成立的必要证据**：R1/R2 的预测性能在 unique-domain 稳定优于 R0，且分支互补性仍保留，禁止仅以 MI/正交性降低就宣称解耦成功。若几乎没有预测收益，结论 `REGULARIZER_UNNECESSARY`。

PCGrad 只允许在报告出同任务 data loss 与 regularizer loss 的梯度冲突（例如负 cosine 百分比和冲突对收敛的影响）且 R1/R2 门槛已满足时，作为**额外优化诊断**，必须与等优化预算不使用 PCGrad 的版本对照。不能以此保证“不牺牲精度”。

## 9. P4：机制归因、失败模式、科学结论

无论何种分支均需完成 P4：

1. 对 A0、A1、A2、A3、A4、A11 以及所有完成的 null/wrong/duplicate 进行统一 paired table、逐目标域条形图；清楚区分 “SOH 本身”、“RAW 额外信息”、“变化”、“上下文”、“两者互补”、“更多参数/更易优化”。
2. 用真实 **source-val-selected checkpoint** 提取 `z_delta`, `z_context` 和 fused embedding；禁止临时随机重建的 encoder 被描述为训练表征。冻结 probe 仅在 source-train 拟合，并通过 grouped-by-domain 源域内检验；设 **同结构随机权重**、同域错配特征、SOH-only 等对照。Probe 不是物理因果证明。
3. 把失败分析重点放在历史出现巨大负迁移的 `HUST`、`CALCE`，但与其它域完全同等展示，不单独针对其后验调参。比较 source-target 输入分布差异、label support、SOH-only 与 full 模型的不同预测误差、历史 `τ` 覆盖，判断是观测差异、标签时长还是纯优化问题；所有原因表述都保留 “consistent with/待检验”。
4. 设计**条件敏感性**诊断：固定同一个 SOH prefix 时，分别替换 delta 与 context，观察 full forecast 是否变化以及是否通过其对应的真实模型结构控制；不以注意力热力图、高 saliency 或分支名直接宣称物理因果。
5. 分析是否模型只学了 dataset/protocol indicator：如用 frozen representation 预测 source domain ID，最多作为辅助诊断；高域可识别性不必然等于伪影，低域可识别性也不等于预测机制不变。不能以域分类 accuracy 直接推断物理解释。
6. 绘图：中文用系统可用中文字体，英文 Times/DejaVu 任选可用，**图内不加图标题、图例不遮挡元素、必要时分图**，汇总图要能直接用于后续论文。图源同时输出 SVG/PNG，图中文本不乱码，坐标说明 pp vs %、每个 domain 标注样本数和有效 horizons。
7. 对新方法进行复杂性审计（时间、显存、active vs total params、估计 FLOPs局限、数据存储开销），避免小幅收益掩盖不合理成本。保留所有负结果、失败任务和不可测的物理先验。
8. 对照文献：DR-Net、DCIA-SOH、BatteryMFormer、MAGNet 与电池寿命早期 ΔQ(V) 工作，建立 `PRIOR_WORK_CLAIM_BOUNDARY.md`：哪些是已有共享/私有特征、哪些是本轮**经实验验证**的差异、哪些仅为未来可研究方向。未找到 PDF/官方源码时不得宣称已复现。

最终只输出下述互斥结论之一，并可附原因：

- `NO_STABLE_RAW_INCREMENT`: 当前协议下 RAW 额外信息未稳定证明；**非**物理信息不存在。
- `DELTA_SIGNAL_ONLY`: 有变化条件预测信号，但无双路径必要性。
- `CONTEXT_SIGNAL_ONLY`: 有上下文信号，但无双路径必要性。
- `COMPLEMENTARY_INFORMATION_CONFIRMED_IN_DEVELOPMENT`: 真实变化与上下文通过完整必要性/多 seed 域级门槛；仍只是已暴露开发域确认。
- `DISENTANGLING_REGULARIZER_NECESSARY_IN_DEVELOPMENT`: 上述双路径必要性成立，且弱正则独立超越 R0；仍不能声称识别 LLI/LAM。
- `INCONCLUSIVE_OR_BLOCKED`: 关键输入、对照或统计证据缺失。

**不要把开发域机制证明写成 CCF-B/SOTA 的成功。** 若全部机制失败，请明确说明下一步是否必须调整数据协议、输入可观测性、研究任务、泛化定义或独立测试资源，而不是再自动提出 20 个编码模块。

## 10. 工程实现与产物目录（必须真实交付）

建议文件如下，Codex 可在不违反名称语义的前提下调整：

```text
configs/N36_LOCK.json
src/models/n36_change_context/model.py
src/models/n36_change_context/encoders.py
scripts/run_n36_p0.py
scripts/run_n36_probes.py
scripts/run_n36_batch.py
scripts/run_n36_mechanism_audit.py
scripts/audit_n36_delivery.py
scripts/render_n36_figures.py
tests/test_n36_contract.py
tests/test_n36_pairing_and_leakage.py
audit/N36_PARENT_AND_CONTRACT_AUDIT.md
audit/N36_INPUT_OBSERVABILITY.md
audit/N36_PROTOCOL_AND_FAIRNESS.md
audit/N36_HORIZON_AND_LABEL_SUPPORT.md
audit/N36_PRIOR_WORK_CLAIM_BOUNDARY.md
results/n36/P0/...
results/n36/P1/...
results/n36/P2/...
results/n36/P3/...
results/n36/P3b/...
results/n36/ALL_RUN_MANIFESTS.csv
results/n36/STATUS.json
results/n36/DELIVERY_AUDIT.json
report/N36_MAIN_REPORT.md
report/N36_CONDITIONAL_INFORMATION.md
report/N36_MECHANISM_EVIDENCE_MATRIX.md
report/N36_DOMAIN_FAILURE_ANALYSIS.md
report/N36_NEGATIVE_RESULTS.md
report/N36_FINAL_DECISION.md
report/N36_REPRODUCTION_AND_RESOURCES.md
report/figures/n36/*.png
report/figures/n36/*.svg
```

执行规范：

- 自动 `--stage all --resume` 流程，包含 `P0 -> lock -> P1 -> P2 -> gates -> P3(optional) -> P3b(optional) -> P4 -> audit`。参数改动、不同实验后恢复必须保留 RNG、optimizer、scaler 与 selected state 审计。`completed`/`skipped`/`blocked`/`reused` 严格区分，生成 manifest 不能冒充独立模型拟合。
- 默认不超过 **48 GPU wall-hours**，CPU/P0/P4 另计；只允许单 GPU，避免 GPU OOM 盲目并发。预算不足必须以组为单位完成全部必要对照，再暂停，不能只完成 candidate 不完成 control。
- 默认采用 N35 的 source-only splits（具体 hash 由 N35 manifests 重现），一个 training run 一套独立输出目录；单次计算 `wall_time_sec`, `gpu_max_memory_bytes`, `valid_battery_count`、每 horizon 支持量、source-val best epoch。GPU 不可用则给 `BLOCKED_NO_GPU` 和可运行命令，不伪造训练结果。
- 不使用 shell 输出造假、不生成没有依据的示例 MAPE，不写“已经提高”，除非正式 CSV 有相应结果；恢复出错要从保存的原始真实 artifacts 重算，不能反推/手填分数。
- git 不上传 canonical raw NPZ、GB 级模型权重或被禁止的敏感数据；将重模型权重保留本机 `ignored .cache/n36_states` 与 SHA，确保数据未被损坏。若必须清理，保留用于 P4 必要的 selected checkpoint 和模型复现所需的完整 metadata，绝不把删掉权重的 probe 结果当可复现完成态。
- 所有 Markdown/CSV/JSON **真实 UTF-8 文本**直接保存，不得把 Base64 字节当 `.md/.csv` 推送（N34 曾出现此问题）；进行 `read_text(encoding='utf-8-sig')` round-trip 和 CSV schema tests。任何 NumPy scalar 写 JSON 先规范转换，避免 N35 曾见到的报告阶段序列化失败。
- 严格执行代码 `pytest`、forward-shape test、梯度有效性、未来信息置乱不改变 forward、split train/val/inner/outer ID 去重、重新计算每电池 MAPE 的 independent audit。若只跑部分，应在 `STATUS.json` 真实说明。
- 至少输出 7 张高质量、无题图、无标签遮挡的图：输入变化在各域的可用性、P1 条件增量、P2 机制配对热力图、双路径/单路径比较、P3 逐域收益分布（有 P3 才画）、主要负迁移错误分解、特征冻结探针诊断。未运行阶段不造图。

## 11. 预注册与资源分配：一次性覆盖多机制，但拒绝无效规模扩张

执行次序：

1. **P0 证据门**：数据合法 + 合成测试和现实数据合同通过；物理衍生支线可阻塞而不阻断主线。
2. **P1 信息门**：Q0–Q7 的 source-domain-grouped 条件信息筛选。无信号则进入**最小版 P2**，不开放 P3b。
3. **P2 结构必要性门**：完整 16 cell/4 task/1 seed 最高 64 training slots（若 P1 弱信号仅训练锁定最小 subset）。保证 A4 的 wrong/null、single concat 控制得到完整数据。
4. **P3 统计确认门**：只有完整通过 P2 的最多两个主要机制晋级，联合必要对照完成六种不同 inner target 域 × 3 seeds。没有候选则 0 次；不得硬性跑完 48 小时。
5. **P3b 弱解耦门**：只有变化+上下文互补已在 P3 成立才比较 R0–R2，ML/MI 估计器可阻塞。
6. **P4 完整科研审计**：无论负或正都完成，生成明确下一步决策。

`N36_LOCK.json` 中必须记录 exact expected fit slots、task IDs、source split hashes、seed 列表、cell enum、controls、两种 P1 outcome 对应的路径、P3 upper bound；**不要事后改变路径来挽救负结果**。

如数据源具有大量重复同一原始批次或同电池不同文件，必须先按物理 battery identity/group 去重，避免 sibling leakage；无法确认时明确 `IDENTITY_NOT_VERIFIED`，保守禁止相关任务作为独立验证。

## 12. 成功/失败报告的模板要求

最终 `report/N36_MAIN_REPORT.md` 必须按以下顺序完成（不允许仅列模型排行榜）：

1. 任务、假设、父协议 SHA、为何 N35 失败构成本轮问题；
2. 数据合同：SOH/VIQ、reference、delta、context、coordinate、精度、可用性；
3. P0 测试与可测/不可测物理特征；
4. P1 条件预测信号：含 Q0–Q7、τ、探针、domain、sample counts、错配控制；
5. P2 **每个**候选 vs A0/A1 和全部必要 controls 的 paired pp gain、负结果；
6. P3/P3b（若开放）完整 seed × unique target domain 的指标及门槛；
7. 特征解释与可证伪性：哪些证据证实了额外信息，哪些只证明容量提升/优化差异；
8. HUST、CALCE 等负迁移域与 6-domain 等权统计；
9. 信息受限、量化与物理不可辨识性：不允许把正交/MI 小当 LLI/LAM 证据；
10. 与 DR-Net、DCIA-SOH、MAGNet、BatteryMFormer 的区别，以及是否**尚有可发表创新**；
11. 研究决策：只给一个主结论和清楚的下一阶段 `GO/NO-GO`，禁止无证据设计下一堆模块；
12. 完整环境、运行命令、结果 SHA、代码 commit、实际 fitted/reused/skipped 数、耗时和存储成本。

最后在 ChatGPT 可读的最终回复中，用中文简要给出：

- GitHub N36 分支及 commit SHA；
- P0/P1/P2/P3/P3b 的完成/阻塞状态及运行次数；
- 变化信息、上下文信息、联合互补、弱解耦四项假设各自的 GO/NO-GO；
- 最可靠的 paired 效果和最严重负迁移；
- 哪些结果属于开发集证据，哪些结论目前不可声称；
- 哪几个文件是科研审计的**权威证据**，不要只给一个泛泛总结。

**再次强调：N36 的目的不是保证找出“有效模块”，而是以最低歧义、最少无效训练成本确定早期可观测变化与电池上下文是否真实互补，以及任何所谓物理解耦是否必要。若全为负结果，应直接接受并建议改变研究假设或数据条件，而非自动写 N36.1–N36.9。**
