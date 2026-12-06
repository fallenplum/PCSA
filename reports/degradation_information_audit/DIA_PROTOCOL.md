# DIA 实验锁定协议 (DIA_PROTOCOL)

## 1. 核心研究边界与零泄漏声明
- **分支**：`codex/degradation-information-audit-v1`
- **零新深度训练承诺**：本轮全程不训练、不微调任何深度神经网络（`optimizer updates on deep models = 0`）。仅执行已有冻结 checkpoint 推理（E1/E3）与 CPU 轻量回归探针（`Ridge` 与 `LightGBM`，E2/E3）。
- **严格信息白名单**：所有模型与探针仅接收前 `K <= 100` 个记录位置的 `VIQ` 物理观测与合法观测掩码 `point_mask`；严禁输入额定容量、真实历史 SOH、目标域身份、目标域无标签统计量及未来运行条件。
- **LODO 数据与源域封印协议**：保持原十域 Leave-One-Domain-Out 划分；所有标准化器、缺失中位数填补器、源域电流波动基准 `s_r`、PCA 与回归探针均严格在 `source_train` 上拟合，超参数严格以 `source_val` 等域 MAE 选择并封存后，方可在目标域上评价。
- **历史目标曝光声明**：10 个数据域在前期 V1–V4 迭代与 390-unit 基准测试中均已被多次观察；因此本轮目标域结果属于诊断与归因评估，不得宣称为“首次盲测”。
- **禁止提前设计 V5**：本报告只呈现经验证的事实、机制反证与问题优先级，不提出具体 V5 架构方案。

## 2. 10 域 Checkpoint 可用性与种子规则
- 优先级规则（遵循任务书第 1 节）：优先使用 `2024, 1234` 两个历史种子。
- **实际核查结果**：
  - 4 个核心域（`HUST, ISU_ILCC, MATR, RWTH`）完整保有历史预登记全部 3 个种子（`2024, 1234, 31415`）的 `Vanilla-Mamba2-Flow` checkpoint。
  - 6 个扩展域（`CALCE, MICH, SNL, Stanford_2, Tongji, UL_PUR`）的 `seed_1234` 与 `seed_31415` checkpoint 完整可用；但 `seed_2024` 在历史服务器端清理归档（`REMOTE_OLD_FIT_CLEANUP_AUTH`）后已不存在，按规定标记为 `CHECKPOINT_UNAVAILABLE` 且绝不重训。
  - 因此主表同时报告：
    1. **Ten-Domain Uniform Panel (`1234, 31415`)**：全部 10 域均有完全配对的双种子覆盖（20 units）。
    2. **Priority Seed Panel (`2024/31415-fallback + 1234`)**：核心 4 域取 `(2024, 1234)`、扩展 6 域取 `(1234, 31415)`（20 units）；并在核心 4 域额外给出三种子 `(2024, 1234, 31415)` 完整验证。
  - V4 `PSC-Mamba2` (`M2-Physics` 与同轮 `M0` 控制组，`2024, 1234`) 仅在 `ISU_ILCC` 与 `MATR` 作为补充机制对照，不宣称未完成的十域覆盖。

## 3. 统一预测目标（E1–E3）与评价指标
- 原生健康尺度转换：`SOH = 0.8 + 0.2 * target_encoded`（严格匹配历史认证评分器）。
- 确认观测真值过滤：仅采纳 `capacity_state == 1`（`anchor_capacity_state == 1`）的确认观测，绝不采纳插值标签（`capacity_state in {2,3}`）、不外推、不以最近邻替代、不置零。
- 5 个核心目标：
  - `Y_A = true_SOH[100]`（需 `anchor_capacity_state == 1`）。
  - `Y_B1 = true_SOH[500] - true_SOH[100]`（保留正负号，需 100 与 500 均确认有效）。
  - `Y_B2 = true_SOH[1000] - true_SOH[100]`（保留正负号，需 100 与 1000 均确认有效）。
  - `Y_B3_short = 100 * beta_OLS[100..500]`（每 100 记录位置的变化斜率；要求区间内有效标签 `>= 8` 且跨度 `>= 320` [80%]；预测斜率在完全相同的真值有效位置集合上计算）。
  - `Y_B3_long = 100 * beta_OLS[100..1000]`（要求区间内有效标签 `>= 8` 且跨度 `>= 720` [80%]）。
  - 额外报告 `B1 ∩ B2` 共同有效子集，避免寿命幸存者偏差混淆中期与长期对比。
- 强制指标：`MAE, MSE, RMSE, Bias, Pearson, Spearman, std_ratio, R2, R2_within`（并核验 `MSE = Bias^2 + Centered_MSE`）；`Y_A` 额外报告 `MAPE`；E1 同时保留原 `Full MAPE, Full MAE, Change MAE, Change MSE, Oracle-Anchor MAPE/MAE`。
- 统计严谨性：`R^2_within` 仅在离线评估中使用域均值中心化，严禁用目标均值校准模型；若样本 `< 2` 或真实方差为 0，相关系数与 `R^2` 记为缺失（JSON 中为 `null`）；跨细胞不确定性采用电池级配对 bootstrap（`B=2000`, `seed=2024`），并单列逐域样本支持边界。
