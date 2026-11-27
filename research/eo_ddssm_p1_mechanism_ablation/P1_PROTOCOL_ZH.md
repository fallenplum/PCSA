# EO-DDSSM P1：M10 机制剥离与锚点—变化量归因协议（实验前锁）

> 状态：**设计锁，未开始训练**。本文件只定义下一轮实验，不修改 R1–R4 锁、R4 结果或 P0 审计工件。
>
> 基线：P0 分支 `codex/eo-ddssm-p0-baseline-audit`，基点 `ce464090950406da22fc5d7ef0cec59c0b463d1e`；R4 主基底 `588552d7546384c6edc05df6ec38b87cc15bd9b8`。
>
> 研究目的：区分 M10 的收益究竟来自闭环观测特征的直接读出、`0.1 L_V` 辅助监督，还是固定 Fick 谱先验；同时确认收益主要作用在 K100 锚点，还是未来相对变化量。

## 1. 已知事实与 P1 假设

P0 已完成以下零训练核验：

- R4 与历史强基线在两折的 train/val/test 电池 ID、顺序、12 项核心数组、Mask 和源域 scaler 逐元素一致，最大绝对差为 0；
- 两折不是“两源域”，而是两个 9-source-domain LODO 折：ISU_ILCC 为 train=392、val=42、test=142；MATR 为 train=427、val=46、test=103；
- M10 等域 full MAPE 为 6.960%，MATR 为 5.870%，ISU_ILCC 为 8.050%；M10 的 full change MAE 为 0.03487，MATR 为 0.02813，等域 tail change MAE 为 0.05350；
- TimeMixerPP-VIQ v2 等域 full MAPE 为 6.346%，但 MATR change MAE 为 0.04054，差于 M10；其优势主要来自 K100 anchor MAE=0.02884 与负交叉项；
- TimeMixerPP-VIQ v2 在 ISU 源查询支持外（查询坐标 >3187）发生 79.264% MAPE、0.66021 change MAE 的外推崩溃；M10 在该区域保持 8.136% MAPE；
- R4 训后同时置零 `delta_z_read[5]`、`innovation_dynamic/sV[1]`、`log1p(E_total)[10]` 后，变化量 MAE 基本不变，主要改变锚点偏差和交叉项；MATR 置零改善不能解释为闭环观测器因果无效，因为置零保留了已训练权重和 `L_V` 塑造。

因此 P1 只检验下面三个可区分假设：

| 假设 | 实验可检验命题 |
|---|---|
| H1：闭环特征直接读出是 M10 锚点收益来源 | 从头训练的 M10-Open 去掉三类闭环读出通道后，anchor 误差应上升；变化量可能基本不变 |
| H2：电压辅助监督是主要来源 | M10-NoVoltageLoss 保留全部闭环输入但去掉 `0.1 L_V` 后，anchor/跨折偏移应显著改变 |
| H3：固定 Fick 谱先验限制了跨工况标定 | M10-FreeSpectrum 只放开有序谱参数后，若两折均改善且无外推不稳定，说明固定谱是可改进的归纳偏置 |

## 2. 固定任务、数据和实验矩阵

### 2.1 任务与推理边界

- 输入仅为前 100 条 VIQ 记录及点级 `point_mask`。
- 输出为 1 个 K100 anchor 和 128 个固定 query 点，覆盖至 5000 圈。
- 推理阶段禁止真实 SOH 历史、额定容量、目标域标签和目标域调参。
- `Q_ref`、5 条中位数参考曲线、所有缩放参考严格由前 20 条记录构造。
- 目标域只在全部源训练/源验证选择封存后打开；目标阶段 optimizer updates 必须为 0。
- 所有比较均采用同一 certified scorer、同一 score mask、同一 query 坐标和同一 encoded/native FP32 转换边界。

### 2.2 折、种子与控制

- 折：`ISU_ILCC`、`MATR`；每折保留完整 9-source-domain LODO 源池。
- 种子：`2024`、`1234`。
- P1 正式变体：`M10-Open`、`M10-NoVoltageLoss`、`M10-FreeSpectrum`，共 12 个训练单元。
- 控制：
  - 首选锁定 R4 已认证的 4 个 M10 单元作为 `M10-R4-Control`；
  - 若 P1 改动了训练/模型代码导致无法直接复用 R4 checkpoint，则额外从头重跑同配方 M10 control，形成 16 单元矩阵，并要求 control 与 R4 在 source replay 上逐项一致；
  - 不使用 MATR 或 ISU 的目标结果选择变体、选 seed 或改超参数。
- 不扩展十域。P1 结果只属于两个开发折，不作十域泛化结论。

### 2.3 训练配方（继承 R4，除变体开关外不变）

- `EFFECTIVE_BATCH=32`，`MICROBATCH=8`；
- AdamW，lr=`3e-4`，weight decay=`0.01`，betas=(0.9,0.999)，eps=`1e-8`；
- FP32，CUDA TF32 关闭，grad clip=`1.0`；
- 最多 4000 successful updates，`VALIDATE_EVERY=100`；
- early-stop：1500 开始、最早 2500、patience=10；
- auxiliary cutoffs 仍为 K40/K60/K80 轮转，`AUX_WEIGHT=0.25`；
- 源选模指标仍为 source-val 的 `full_K100_native_point_weighted_MAPE`，排除 update 0；
- 所有变体必须记录实际 updates、best update、source-val 选择值、参数量和初始化 SHA。

## 3. 三个变体的精确定义

### 3.1 M10-Open：从头开环，保留电压辅助

目的：隔离闭环反馈通道的**直接读出效用**，不是对已训练 M10 做训后置零。

实现约束：

1. 从随机初始化开始训练；不得载入 M10/M11 checkpoint。
2. 保留 M10 的物理臂、参数生成器、`z_open`、共享 20 维记录字段、record projection、Module 2、FutureReadoutHead 和 `L_V`。
3. 训练和推理的 point readout 均将以下三类通道置零：
   - `delta_z_read`
   - `innovation_dynamic/sV`
   - `log1p(E_total)`
4. 保留 `z_open`、合法性 Mask、phase sign 以及其他共同输入。observer 可继续计算 `V_prior`，这样 `L_V` 的存在保持不变；必须在报告中明确这不是“完全删除 observer”，而是“无闭环反馈特征直接读出的物理开环变体”。
5. 训练、source-val 选择和 target 推理都使用同一开关；禁止只在 target 阶段置零。
6. 参数量、初始化、batch 顺序和 seed 与 M10 对齐；若未使用的闭环参数仍保留，必须同时报告“总参数”和“实际参与 point readout 的参数”，不能将其包装为参数减少。

主判据：若 M10-Open 的 change MAE 接近 M10、而 anchor MAE 显著恶化，M10 的主要直接贡献是锚点水平读出；若 full 也同步恶化，才可说明闭环通道对轨迹整体有正效用。

### 3.2 M10-NoVoltageLoss：保留结构，去除 `L_V`

目的：区分闭环结构本身和电压辅助监督。

实现约束：

1. 使用完整 M10 闭环前向，所有观测器通道保留。
2. `L_Q100`、`L_A100`、K40/K60/K80 辅助 SOH 损失保持 R4 原式。
3. 将总损失固定为 `L_total = L_SOH`，即 `VOLTAGE_WEIGHT=0`；不得改变 voltage target、mask、scale 或任何输入构造。
4. 可继续计算 `V_prior` 以便诊断，但不得产生电压损失梯度；回执必须写明 `L_V` 的标量为零权重、不是删除推理输入。
5. 其他训练配方和 source-val 选模完全不变。

主判据：比较 anchor bias、anchor MAE、change MAE 和 cross term。若去掉 `L_V` 只改变 anchor 而不改变 change，`L_V` 更像水平标定正则；若两折方向相反，必须保留域依赖结论，不得平均后宣称稳定作用。

### 3.3 M10-FreeSpectrum：固定 Fick 谱改为有序可学习谱

目的：检验固定谱先验是否限制了跨化学域/跨工况的闭环观测。

实现约束：

1. 仅将 observer 的固定 `FICK_MU` 结构替换为可学习但有序的谱；其他 M10 结构和 `L_V` 保持不变。
2. 采用可复现的有序参数化：固定 `mu_0=FICK_MU[0]`，令 `mu_i=mu_{i-1}+softplus(delta_i)+eps`（i=1…4）；初始化 `delta_i` 使 `mu_i` 等于原 Fick 值；再使用 `r_i=(mu_i/mu_0)^2`。不得直接学习无序 `r_i`。
3. 谱参数对两相共享原 Fick 模态顺序；若实现选择相别独立谱，必须作为另一个预注册变体，不能混入本变体。
4. 训练中记录每个 checkpoint 的 `mu`、`r`、有序性、有限性和相对 Fick 偏离；出现 NaN、非有限、谱次序违反或 rollout 不稳定则该单元 fail-closed。
5. 新增参数数量应单独报告；不得以“参数量几乎相同”替代实际计数。
6. 不为 FreeSpectrum 单独调整 lr、weight decay、梯度裁剪、early stopping 或谱范围；任何稳定性保护须在新锁中预注册。

主判据：只有在两折均不恶化 tail/outside-source 支持、且 anchor/change 至少一个核心指标稳定改善时，才允许把“可学习谱”带入 P2；单折改善不能作为通过依据。

## 4. 统一输出与误差分解

每个变体、每折、每 seed 必须输出：

- full / near / mid / far800 / far1000 / tail 的 MAPE、MAE、RMSE、signed bias；
- K100 anchor MAPE、MAE、RMSE、bias；
- 相对变化量 full / tail MAE、RMSE、bias；
- `anchor_MSE`、`change_MSE`、`cross_term`，并验证
  `trajectory_MSE = anchor_MSE + change_MSE + cross_term`；
- anchor 与 change 的误差相关性、负交叉项电池数；
- ISU 的 inside-source-query-range（≤3187）与 outside-source-query-range（>3187）分层；
- 训练步数、source-val 选择值、参数量、checkpoint/state SHA；
- target read count、target optimizer update count、model forward count（目标推理只允许固定数量的 zero-grad forward）。

禁止只报告 full MAPE。P1 的主结果表至少包含：

| variant | fold | seed | full MAPE | anchor MAE | change full MAE | change tail MAE | outside-support MAPE | anchor bias | change bias | cross term |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

聚合顺序固定为：

1. 逐电池 × seed 计算风险；
2. 域内电池平均；
3. 两 seed 风险平均；
4. ISU_ILCC 与 MATR 等域等权平均。

不得先平均预测再评分，不得将两域按电池数加权替代等域指标。

## 5. 预注册工程门禁

在任何目标评分前必须通过：

- 源 role 只允许 train/val；target/test 在 source seal 前读取数为 0；
- R4/P0 既有锁和结果 SHA 不变；
- 每个变体的 source fit、source-val selection、target prediction 均有 SHA；
- target optimizer updates=0；
- 输入白名单无真实 SOH、额定容量、标签长度或目标域元数据；
- `query_records`、`target_encoded`、`score_mask`、`anchor_label_encoded`、`anchor_capacity_state` 与测试角色逐元素一致；
- M10 control 的 source replay 与 R4 最大绝对差 ≤1e-10；
- M10-Open 的三类置零通道只在训练/推理开关中生效，不能误用训后干预；
- FreeSpectrum 的谱参数全程有限、有序、可复现；
- 评估脚本必须在写出回执前导入 `json`；但不得直接修改 R4 已锁定的 `evaluate_r4.py`。P1 应使用新评估入口或新分支副本，并在回执中记录修复后的代码 SHA。

## 6. 结果判读与 P2 入口

| 观察 | 可接受解释 | P2 动作 |
|---|---|---|
| M10-Open anchor 变差，change 近似不变 | 闭环特征主要帮助 K100 水平估计 | 优先 `L_Δ`、anchor calibration；不再叠加未来动力学 |
| M10-NoVoltageLoss 变差且跨折同向 | `L_V` 提供跨工况水平正则 | 保留 `L_V`，研究可靠性权重而非取消 |
| M10-NoVoltageLoss 与 M10 接近 | `L_V` 不是主要收益来源 | 不把 voltage auxiliary 作为核心创新 |
| FreeSpectrum 两折改善且 tail 不恶化 | 固定 Fick 谱对跨工况有偏 | P2 可研究谱可靠性/受约束自适应 |
| FreeSpectrum 单折改善、另一折恶化 | 学习谱存在域依赖或过拟合 | 保留固定谱，转向 anchor calibration |
| 三变体 change 均接近 | 未来动力学已不是当前瓶颈 | P2 只围绕 anchor、bias、cross-term 和 \\rho_j |

P2 只有在 P1 完成后再定义：

- 解耦监督 `L_Δ`：先核查 encoded/native SOH 尺度及源域 `m_a` 覆盖率，再固定权重；
- 可靠性自适应反馈 `rho_j`：明确区分 `∂V_hat/∂z=C` 与 `dU_ref/dq`，不能把观测器灵敏度混写成参考曲线导数；
- 任何 P2 候选必须保留 M10 的 tail / outside-support 稳健性，并通过相同的两折双 seed 锁。

## 7. 本轮不做的事情

- 不修改 R1–R4 原始锁、R4 报告和已认证结果；
- 不把 P0 的训后 zero-feedback 当作从头训练的开环因果对照；
- 不因 TimeMixer v2 在 MATR 的 full MAPE 较低而宣称 EO-DDSSM 全面优于强基线；
- 不扩展十域、不挑 seed、不做目标域专属门控；
- 不把物理文献解释直接升级为已证实因果机制。

