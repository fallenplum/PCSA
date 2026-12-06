# DIA：跨域电池退化信息可辨识性与负迁移诊断最终研究裁决 (DIA_FINAL_RESEARCH_VERDICT_ZH)

- **实验分支**：`codex/degradation-information-audit-v1`
- **基本原则确认**：
  - 全程零新深度训练（`optimizer updates on deep networks = 0`）、零微调、零重选模、零目标域自适应。
  - 所有探针仅接收前 `K <= 100` 记录位置的 `VIQ` 及合法观测掩码，不使用额定容量、真实历史 SOH、目标域身份/无标签统计或未来工况。
  - **历史曝光边界**：十个数据域均在前期研究及 390-unit 评估中出现过，本轮全部目标域结果均作为机制归因与诊断证据，不宣称为首次盲测。
  - **禁止提前设计 V5**：本报告严格聚焦证据链与研究问题优先级，不提出具体 V5 架构方案。

---

## 一、十域基线核验与评价样本支持总览

1. **Checkpoint 审计与精确复现**（[DIA_CHECKPOINT_INVENTORY.csv](./DIA_CHECKPOINT_INVENTORY.csv)）：
   - 24 个可用的十域 `Vanilla-Mamba2-Flow`（`PooledStateDynamicsFlow(backbone='M', r=16)`，`100,525` 可训练参数）checkpoint 全部通过完整装载与复放核验：本地推理 `Full Macro MAPE` 与 390-unit 认证归档 `DOMAIN_SEED_WINDOW_METRICS.csv` 最大绝对误差仅为 **`1.02e-06`** 个百分点；十折源训练集标准化器对 `test['raw']` 的重建误差 `<= 4.77e-07`。
   - **种子完整性**：核心 4 域（`HUST, ISU_ILCC, MATR, RWTH`）具备全部 3 种子（`2024, 1234, 31415`）；扩展 6 域具备 `(1234, 31415)`，其 `seed_2024` 因历史服务器清理已归档缺失，按规则标记为 `CHECKPOINT_UNAVAILABLE` 且未重训。主分析同时对照统一双种子面板（`1234, 31415`）与优先双种子面板。
2. **统一确认观测目标支持边界**（[DIA_TARGET_SUPPORT.csv](./DIA_TARGET_SUPPORT.csv)、[DIA_DATA_AUDIT.md](./DIA_DATA_AUDIT.md)）：
   - 仅使用 `capacity_state == 1` 的确认标签（全域 `score_mask` 与 `cs != 1` 交集为 0）。
   - **`Y_A`（`SOH[100]`）**：10 域均有效，但 `UL_PUR` 仅 `2` 颗、`CALCE` 仅 `5` 颗，`>= 5` 域共 `9` 域（`ISU_ILCC` 130/142 有效）。
   - **`Y_B1`（`SOH[500]-SOH[100]`）**：**`6` 域达到 `>= 10` 颗**（`HUST=44, ISU_ILCC=96, MATR=82, RWTH=48, SNL=17, Stanford_2=96`；`CALCE=3, Tongji=1, MICH=0, UL_PUR=0`），满足 `>=6` 域门槛。
   - **`Y_B3_short`（100..500 OLS 斜率/100 记录）**：**`7` 域达到 `>= 10` 颗**（上述 6 域加 `Tongji=22`，另有 `CALCE=5, MICH=1`），样本覆盖最广、最适合作为未来退化主力评价指标。
   - **`Y_B2` 与 `Y_B3_long`**：分别仅 `3` 域与 `4` 域达到 `>= 10` 颗（不足 6 域），仅用于长寿命子群对照（`B1 ∩ B2` 共支持子集 `HUST=44, ISU_ILCC=35, MATR=16, Stanford_2=7, SNL=5`），不作为独立跨域稳定性宣称依据。

---

## 二、第 6 节六类研究诊断矩阵（Cases 1–6）联合判定

| Case | 诊断假设 | 本轮实证结果 | 裁决 |
|---|---|---|---|
| **Case 1：协议或格式负迁移** | E1 分量/长度干预改善性能 + E2 协议不稳定 + E3 融合后降 | E1 证实删除 `L_chg` 改善 `MATR`（15.10%→5.51%）与 10 域 `Y_B3_short` `R2_within`（-0.169→+0.032/`+0.058`）；删除 `C_dis+L_dis` 改善 10 域 MAPE（6.22%→5.26%）与 `B3s R2w`（+0.154）。E2 `F6` 协议特征单独 `Y_B3_short` Pearson=`-0.171`（MAE 恶化 `-19.8%`）。 | **成立（强支持）** |
| **Case 2：绝对健康与未来退化信息异质** | `F1` 偏 Anchor、`F3/F4/F5` 偏 Change、直融退化 | `E2` 中 `f3_dis_dQV_logvar` 对 `Y_B1/B3s` 域内去均值 Pearson 达 `-0.648 / -0.615`，对 `Y_A` 仅 `-0.169`；`P2_F1` 改善 `Y_B1` 但损害 `Y_B3_short`（`-23.9%`），而 `F4/F5/P8` 改善 `Y_B3_short`（`r=+0.34~+0.59`）却在 `MATR` 严重破坏 `Y_A`；E1 删除 `C_chg` 使 `MATR` Anchor 10 倍改善（0.1276→0.0123）同时 Change MAE 恶化 2.7 倍（0.0228→0.0613）。 | **高度成立（核心实证）** |
| **Case 3：局部退化指纹独立价值** | 有符号 `DeltaQ(V)/DeltaV(q)` 跨多域有效，局部优于绝对中位数，深层表征丢失 | `F3` 自参考 `Deltaq(V)` 在 `Y_B3_short` 达 MAE `0.0075`（`r=+0.287`）显著优于绝对 `DeltaQ(V)`（MAE `0.0115, r=-0.209`）；`F4 (DeltaV(q))` 达 `0.0074`（`-13.7%, r=+0.343, 6/7 域 r>0`）；带 `F5` 的 `P9` 达 `r=+0.517`（`win` 达 `+0.590`）。反例：`P8_global_only` MAE（`0.0067`）反而低于带 `F5` 的 `P8`（`0.0079`），且无域内标定时跨化学 `R2_within` 仍为负，提示需**域不变振幅标定**而非直接高维拼接。 | **部分成立（排名/相关性强成立，振幅校准待解）** |
| **Case 4：融合层导致信息损失** | `Probe 1` 有效 → `Probe 2` 显著退化 + E1 干预呼应 | 在 `Y_B3_short`（`LightGBM` `S2`）上，`L1_h_dis` 为 `0.0077 (r=+0.267)`，`L2_pre_proj_132` 为 `0.0087 (r=+0.250)`，经过 `cycle_projection(132->64)` 后 `L2_post_proj_64` 骤降至 **`0.0112 (r=+0.053)`**（`S1` 从 `0.0104` 跌至 `0.0132, r=-0.043`）；`PCA-16` 同现退化。E1 `C_x_L` 交互在 `MATR` Anchor 上高达 `+0.123`。 | **高度成立（关键瓶颈）** |
| **Case 5：未来生成器限制** | `Probe 4` 能稳定预测 B1/B2/B3 而原 Future Flow 显著更差 | 原 `Future Flow` 在 `Y_B3_short` 为 `MAE=0.0091, r=+0.101`，而冻结 `L4_state_16` (`0.0085, r=+0.081`)、`L4_condition_16` (`0.0095, r=+0.115`)、`L4_summary_128` (`0.0095, r=+0.277`) 同样显著弱于 `Probe 0` 原始特征（`0.0069, r=+0.517`）。虽然 `L4_flow_params_32` PR 有效秩坍塌至 `1.09`、且 `OriginalHead` 的 `r` 从 `summary_128` 的 `+0.277` 进一步损失至 `+0.101`，但**主信息早在 Probe 1–2–4 前段已大幅损失**。 | **次要瓶颈（非首因）** |
| **Case 6：可读取信息不足** | E2 与 E3 各层均无稳定收益 | 对 `Y_B3_short` 与 `Y_B1`，E2 在 6/7 个大域表现出高度一致的负向/正向相关性与 MAE 下降；因此**信息真实存在**，并非任务理论上不可解。对无额定容量的 `Y_A` 个体排序（`R2_within`）在多数域确实缺乏可用无量纲线索。 | **对 Change 否定；对无量纲 `Y_A` 个体排序部分适用** |

---

## 三、第 7 节阶段性工程门槛核查

按第 7 节预登记门槛（相对于合理控制组 `P0`：**Change MAE 相对改善 `>= 5%`**、**`R^2_within` 平均提高 `>= 0.05`**、**至少 `6` 个充足样本域一致改善**）：

1. **`Y_B1`（`6` 域 `>= 10`）**：
   - `P2_F1`（`LightGBM`）：MAE 相对改善 **`+35.4%`**（`0.0353 -> 0.0228`），**`6/6` 域均改善 MAE**，平均 **`R^2_within = +0.1804`**（`3/6` 域 `>= 0.05`）。**通过 `MAE >= 5%`、`R^2_within >= +0.05` 与 `6/6` 域一致改善门槛**（主要来源为绝对 VIQ 与协议-域分布差异在中期变化中的耦合线索）。
   - `P5_F4`（`DeltaV(q)` `LightGBM`）：MAE 改善 **`+16.3%`**（`5/6` 域改善），平均 Pearson `+0.423`（`5/6` 域为正，`4/6` 域 `R^2_within >= 0.05`），但受 `HUST` 单域振幅过冲（`R2w=-0.87` 总体 `-0.873`）影响，平均 `R^2_within` 未过 `+0.05`。
2. **`Y_B3_short`（`7` 域 `>= 10`）**：
   - `P8_global_only`、`P9_PhysDiff_Proto`、`P5_F4`、`P11_All` 的 MAE 相对改善分别为 **`+21.7%`（`6/7` 域改善）**、**`+19.0%`（`5/7` 域改善）**、**`+13.7%`（`4/7` 域改善）**、**`+14.5%`**；`P9` 与 `P8__win` 在 **`7/7` 域全部取得正 Pearson 相关**（均值 **`+0.517` / `+0.590`**）。
   - **未通过门槛的精确原因（保留负结果）**：平均 `R^2_within` 仍为负（`P9 = -0.7115`, `P8_global_only = -0.3063`），尽管 `4/7` 至 `5/7` 个大域各自达到 `R^2_within >= +0.05`（如 `P9`: `ISU +0.278, MATR +0.258, SNL +0.836, Stanford_2 +0.130`），但 **`HUST`（Pearson `+0.702`、MAE 降 `38%`，却因真值极低方差与源回归器振幅过冲导致 `R2w = -6.233`）** 与 **`RWTH`（`R2w = -0.14`）** 拉低了全十域 `R^2_within` 均值。
3. **E3 分层表征损失门槛**：从 `Probe 0`（`0.0069, r=+0.517`）→ `Probe 1 (L1_h_dis S2)`（`0.0077, r=+0.267`）→ `Probe 2 (L2_post_proj_64)`（`0.0112, r=+0.053`），在原生维度、`PCA-16`、以及 `Ridge`/`LightGBM` 两种回归器下表现出方向一致的退化，达到“稳定表征损失”改进优先级标准。

---

## 四、第 8 节十一个核心科学问题逐条解答

### 1. V1–V4 失败后，真正得到证据支持的问题是什么？
真正的问题不是“Mamba 选择性离散化公式不够精妙”或“Flow 解码曲线不够丰富”，而是**三个上游信息表征与目标解耦问题**：
1. **绝对健康锚点（`Y_A`）与未来退化变化（`Y_B`）的信息需求存在根本冲突与负向耦合**；
2. **协议长度 `L` 与跨域偏移的相内表征 `C` 在线性融合层 `cycle_projection` 中直接混合，触发强烈负迁移与个体信息破坏**；
3. **现行逐圈局部编码 + `mean+last` 全局压缩丢失了最有跨域价值的跨圈有符号曲线演进指纹（`Deltaq(V)`、`DeltaV(q)`），并在深层坍缩为极低秩单维表征（`PR = 1.09–1.44`）**。

### 2. `MATR` 充电删除收益来自哪个具体输入分量？
精确来自 **`C_chg`（充电内容表征）与 `L_chg`（充电源域标准化路径长度）的共同贡献及二者强烈的 `C × L` 非线性交互**，而非方向存在性掩码 `M_chg`（[E1_COMPONENT_INTERVENTIONS.csv](./E1_COMPONENT_INTERVENTIONS.csv)、[E1_INTERACTION_ANALYSIS.csv](./E1_INTERACTION_ANALYSIS.csv)）：
- 在 `MATR` 上（`Vanilla-Mamba2-Flow` `1234, 31415` 均值，基准 MAPE `15.10%`, Anchor MAE `0.1276`, Change MAE `0.0228`）：
  - 仅删除 `M_chg`（`B2_M`）：MAPE `15.04%`, Anchor MAE `0.1267`（基本为零效应，`source_ref` 下严格为 `0`）。
  - 仅删除 `L_chg`（`B3_L zero`）：MAPE 骤降至 **`5.51%`**，Anchor MAE 降至 **`0.0315`**，Change MAE 仅微增至 `0.0262`（`source_ref` 亦降至 `12.11% / 0.0940`）。
  - 仅删除 `C_chg`（`B1_C zero` / `source_ref`）：MAPE 降至 **`7.26%` / `7.97%`**，Anchor MAE 骤降至 **`0.0123` / `0.0138`**，但 **Change MAE 恶化约 2.7 倍至 `0.0613 / 0.0651`**！
  - `C × L` 交互项在 `MATR` Anchor MAE 上高达 **`+0.12295`**（`Full MAPE +6.685`）。
  - V4 `M2-Physics` 的 6 路解耦干预（`E1-D`）同样证实：移除 `MATR` 充电时，仅重算 `A_k`（`15.37%`）、仅重算 `Delta`（`16.35%`）、仅删 `M_chg`（`16.37%`）几乎无效，收益几乎全部来自 **`D1_raw_content_only`（`6.46%`）与 `D3_path_length_only`（`7.44%`）及其联合作用（`D6 = 3.91%`）**。

### 3. 这种负迁移现象能否推广至其他数据域？
**可以推广，但呈现明显的方向依赖、域依赖和“Anchor vs Change”目标分离**（[E1_MAIN_RESULTS.csv](./E1_MAIN_RESULTS.csv)）：
- **充电负迁移非 MATR 独有**：在 `E1-B` 中删除 `L_chg`（`B3_L zero`）不仅将 `MATR` MAPE 从 `15.10% -> 5.51%`，还将 `MICH` 从 `7.77% -> 4.73%`、`RWTH` 从 `4.86% -> 3.21%`，使十域均值 MAPE 降为 `5.52%`、`Y_B3_short R^2_within` 从 `-0.1687` 升至 `+0.0315`（`source_ref` 下 `+0.0582`）。然而彻底删除充电（`E1-A2_dis_only`）则会灾难性破坏 `HUST`（`9.12% -> 21.47%`）、`Tongji`（`1.80% -> 19.15%`）、`SNL`（`2.73% -> 15.60%`）、`UL_PUR`（`3.18% -> 20.22%`）的锚点估计。
- **放电负迁移甚至更为普遍**：在 `E1-C`（`zero B5_CL/B7_CML`）中删除放电内容与长度后，十域中有 **6 个域 Full MAPE 下降**（`MATR 15.10%->6.78%`, `RWTH 4.86%->2.55%`, `ISU_ILCC 10.34%->8.57%`, `MICH 7.77%->6.08%`, `HUST 9.12%->8.20%`, `CALCE 3.70%->3.65%`），十域均值 MAPE 降至 **`5.26%`**（`source_ref` 同样降低 `MATR/ISU` 误差但整体均值升至 `6.28%` 因损害 `Tongji/SNL`），且十域平均 `Y_B3_short R^2_within` 提升至 **`+0.1543`**（`source_ref` `+0.0618`）。
- **结论**：十域骨干网络把物理尺度（`E1-E` 证实 `c ∈ {0.5, 2.0}` 联合缩放引起十域平均 `|ΔAnchor|` 高达 `0.055 / 0.034 SOH` 与 MAPE 上升 `+1.05% / +0.64%`）及工况长度编码进了跨相共享融合层，导致在任意未见域的某一方向工况发生偏移时，产生方向依赖的跨域锚点漂移。

### 4. 前 100 位置中是否存在能够跨域预测 Change 的物理特征？
**明确存在，且具有强域内个体辨识相关性与跨化学 LODO 排序/降误差价值，但幅值标定仍受域差异约束**（[E2_MAIN_RESULTS.csv](./E2_MAIN_RESULTS.csv)、[E2_FEATURE_ASSOCIATIONS.csv](./E2_FEATURE_ASSOCIATIONS.csv)）：
- 在全部 576 颗电池上控制域均值后（`within_domain_demeaned`），`f3_dis_10v100_dQV_unmatched_logvar` 与 `Y_B1`、`Y_B3_short`、`Y_B3_long` 的 Pearson 分别高达 **`-0.648`、`-0.615`、`-0.642`**（`ISU_ILCC -0.789`, `MATR -0.696`, `HUST -0.472`），自参考版 `dqV_logvar` 亦达 **`-0.511 / -0.492 / -0.443`**。
- 在严格十域 LODO（LightGBM）中，相对于常数基线 `P0`（`Y_B3_short MAE = 0.0085`）：`P9_PhysDiff_Proto` 降至 **`0.0069`（`-19.0%`，Mean Pearson `+0.517`，7/7 域均为正）**，`P8_global_only` 降至 **`0.0067`（`-21.7%`，6/7 域 MAE 改善）**；在 `Y_B1`（`P0 = 0.0353`）上，`P2_F1` 降至 **`0.0228`（`R^2_within = +0.1804`）**，`P5_F4` 降至 `0.0295`（Pearson `+0.423`），`P8` 达 Pearson `+0.451`。
- 同时必须如实披露：尽管 `ISU_ILCC (+0.278)`、`MATR (+0.258)`、`SNL (+0.836)`、`Stanford_2 (+0.130)` 等多域取得显著正 `R^2_within`，跨化学斜率/方差尺度未校准仍使 `HUST` 等极低方差域出现 `R^2_within` 负值。

### 5. 哪些信息对 Anchor 与 Change 的价值不同？
**两类目标存在清晰的信息分离与负向权衡**：
- **纯退化差分指纹（`F3 DeltaQ(V)/Deltaq(V)`）**：对 `Y_B1/B3_short` 域内排序极强（`-0.648 / -0.615`），但对无额定容量约束的 `Y_A`（`SOH[100]`）域内相关几乎为零（`MATR +0.167, ISU -0.157, within -0.169`），在 `MATR` 上将其强行用于预测 `Y_A` 反而使 MAE 从 `0.0126` 恶化到 `0.0646`。
- **早期绝对电压/相对容量水平（`F1 V_mean/log_Q_ref`、`F2 q_early/q_100-q_10`）与 `F4`**：`f2_dis_dq_10_100` 对 `Y_A` 域内相关性强（`within +0.530`），对 `Y_B3_short` 较弱（`+0.216`）；`f1_log_Q_ref` 在 `MATR/HUST` 强绑定 `Y_A`（`+0.934/+0.911` 反映同族测试标称分组），在 `ISU` 却转为强绑定 `Y_B3_short`（`-0.889`）。
- **冻结模型干预实证**：在 `MATR` 上，`C_chg` 承载着 Change 变化信息（删后 `Change MAE` 从 `0.0228 -> 0.0613`），却同时贡献了主要 Anchor 偏移（删后 `Anchor MAE` 从 `0.1276 -> 0.0123`）。

### 6. 有符号局部曲线变化是否具有独立预测价值？
**有明确证据支持其对未来退化斜率具有独立预测价值，且需自参考归一化，但在极低方差未见域上易过拟合**（[E2_SIGNED_VS_ABSOLUTE.csv](./E2_SIGNED_VS_ABSOLUTE.csv)）：
- **有符号 vs 仅绝对值**：在 `Y_B3_short`（`LightGBM`, 7 域 `>=10`）上，`P5_F4__signed_full`（`MAE=0.0074, R2w=-0.973`）显著优于 `P5_F4__abs_only`（`MAE=0.0092, R2w=-4.275`）；`P4_F3__signed_full`（`0.0086`）优于 `P4_F3__abs_only`（`0.0095`）；`P8__signed_full`（`MAE=0.0079, R2w=-0.686`）优于 `P8__abs_only`（`MAE=0.0088, R2w=-2.993`）；`Y_B1` 上 `P5_F4`（`0.0295 vs 0.0393`）与 `P8`（`0.0319 vs 0.0413`）同向成立。
- **自参考 vs 绝对容量**：`P4_F3__selfref_dqV_only`（`MAE=0.0075, r=+0.287`）大幅胜过 `P4_F3__abs_dQV_only`（`MAE=0.0115, r=-0.209`）。
- **全局 vs 全局+局部反例**：`P8_global_only`（`0.0067, R2w=-0.306`）在 MAE 均值与稳定性上优于加入 `F5` 的 `P8_PhysDiff`（`0.0079, R2w=-0.686`, 虽然 Pearson `+0.422 > +0.394`），说明高维局部切片统计在小域跨化学线性/树回归中更容易放大振幅过拟合。

### 7. 工况匹配是否能够改善退化信息的跨域可读取性？
**在当前前 100 记录单调区间与 `0.25 * s_r` 严格阈值下，未观察到显著改善，反而因严格匹配/网格收缩出现轻微信息损失或持平**（[E2_MATCHED_VS_UNMATCHED.csv](./E2_MATCHED_VS_UNMATCHED.csv)）：
- 在 `E2_FEATURE_COVERAGE.csv` 中，由于大多数电池在同一测试协议下第 10 与第 100 圈电流接近，细胞级 `match_valid` 率在多数域仍较高（`CALCE/MATR/RWTH/SNL/Stanford_2/Tongji = 1.00`，`HUST dis dQV = 0.77`），但部分坐标点被筛选淘汰。
- 在 `Y_B3_short`（`LightGBM`）上，`Unmatched` 均略优于或持平于 `Matched`：`P4_F3`（`0.0086 vs 0.0103`）、`P5_F4`（`0.0074 vs 0.0078`）、`P8`（`0.0079 vs 0.0083`）；仅 `Ridge` 下 `Matched` 因方差略降而绝对爆表减轻（但仍差于 `P0`），`Y_A` 上 `Matched` 对 `P5_F4` 略有降噪（`0.0505 -> 0.0444`）。
- **结论**：单纯用静态源训练全局 `0.25*s_r` 裁切 `10 vs 100` 点位未能带来预测收益；相比之下，用 **早期窗口 `6–15` vs 末期窗口 `91–100`** 替代单圈对比（`P8__win`）将 `Y_B3_short` Pearson 从 `+0.422` 提升至 **`+0.590`**（7/7 域为正），抗随机噪声收益明显大于严格点位工况裁切。

### 8. 现有模型在哪个层级未能保留这些信息？
信息损失发生在 **三个连续递进环节，其中“编码阶段未显式提取跨圈差分 + `cycle_projection` 线性融合破坏 + 全局池化/bottleneck 坍缩”最为致命**（[E3_PROBE_RESULTS.csv](./E3_PROBE_RESULTS.csv)、[E3_DIMENSION_CONTROL.csv](./E3_DIMENSION_CONTROL.csv)、[E3_REPRESENTATION_DIAGNOSTICS.csv](./E3_REPRESENTATION_DIAGNOSTICS.csv)）：
1. **阶段一损失（`Probe 0 -> Probe 1`）**：`Probe 0` 原始差分 `P9`（`0.0069, r=+0.517`）经过逐圈独立 `local` 编码并按底座 `S1(mean+last)` 池化后，`L1_h_dis` 跌至 `0.0109 (r=-0.013)`；即使改用保留演进趋势的 `S2` 池化恢复至 `0.0077 (r=+0.267)`，仍显著低于显式跨圈对齐的 `Probe 0`（证明现行逐圈独立 Mamba 编码未有效对齐相同 `V/q` 坐标上的早期偏移）。
2. **阶段二剧烈损失（`Probe 2`: 132D 融合前 → 64D 融合后）**：在统一 `LightGBM S2` 与 `PCA-16` 控制下，`L2_pre_proj_132`（`MAE=0.0087, r=+0.250`）经 `cycle_projection` 线性融合后，`L2_post_proj_64` 跌至 **`MAE=0.0112, r=+0.053`**（`S1` 从 `0.0104 -> 0.0132, r=-0.043`），证实将 `h_chg, h_dis, m, l` 直接线性混合破坏了可读退化信号。
3. **阶段三低秩坍缩（`Probe 3 -> Probe 4`）**：`L3_cond_norm / L4_summary_128`（`r=+0.277`）压缩到 `16D` `condition/state` 后，`r` 再跌至 `+0.115 / +0.081`；十域平均 PR 有效秩从 `2.57` 坍缩至 **`1.42–1.44`（`L4_flow_params_32` 仅 `1.09`）**，`ISU_ILCC` 跨电池特征标准差从 `0.181` 压缩 4 倍至 `0.045 / 0.039`。

### 9. `Future Flow` 是否仍然是独立瓶颈？
**是局部/末端读出瓶颈，但不再是主要瓶颈**（[E3_HEAD_COMPARISON.csv](./E3_HEAD_COMPARISON.csv)）：
- 在 `Y_B3_short` 上，原生 `OriginalHead_FutureFlow`（`MAE=0.0091, r=+0.101, std_ratio=0.596`）确实低于使用相同冻结终层汇总特征 `L4_summary_128` 训练的 `LightGBM` 探针（`r=+0.277, std_ratio=0.870`），且 `L4_flow_params_32` 的 PR 有效秩在全网最低（`1.09`），说明 `condition_pool -> generator_f` 对最后残存信息存在一定压扁效应（在 `ISU` 等域上 `std_ratio` 坍缩）。
- 然而，即使对 `L4_state_16 / L4_condition_16 / L4_summary_128` 重新拟合轻量探针（`MAE 0.0085–0.0095`, `r=0.08–0.28`），仍全面落后于直接基于 `Probe 0` 原始观测（`MAE 0.0067–0.0069`, `r=+0.517`）与 `Probe 1 (L1_h_dis S2)`（`0.0077`）。因此，**单纯更换 Future Flow 函数族无法修复早已在上游融合与逐圈编码阶段丢失的退化变化信息**。

### 10. 下一代方法应该优先解决哪个问题？
按实证证据强度排序，下一代研究（禁止此时设计具体架构）应优先解决以下四个上游科学问题：
1. **P1（最高优先级）：跨圈物理对齐的退化演进提取**——研究如何让网络在不依赖额定容量的前提下，真正保留类似自参考有符号 `Deltaq(V)` / `DeltaV(q)` 的**早期局部退化变化指纹**（如窗口对比与跨圈坐标对齐，而非逐圈独立压缩后再 `mean+last`）。
2. **P2（高优先级）：Anchor 与 Change 的信息解耦与反捷径隔离**——避免充放电绝对水平/长度/协议 `L, C` 为迎合源域 `Y_A`（`full_K100` 主导误差）而在融合层污染未来变化通路；必须分别确立各自最小充要条件（Anchor 容许跨工况校准边界，Change 严格追求尺度与协议不变性）。
3. **P3（高优先级）：跨化学/跨测试域的 Change 振幅标定**——解决“相关性很强（`r=+0.52..+0.59`）但未见极端低方差域（如 `HUST`）预测方差过冲导致 `R^2_within < 0`”的问题，研究退化速率的无量纲或早期标度对齐规则。
4. **P4（中低优先级，在 P1–P3 解决后才推进）**：重构无坍缩的未来轨迹参数化头。

### 11. 哪些研究假设已获得支持，哪些仍然缺乏证据？
- **已获得充分实证支持的假设**：
  1. 前 100 记录位置包含可跨多域/多化学体系迁移的个体未来退化斜率/变化信息（特别是放电自参考有符号 `Deltaq(V)`、`DeltaV(q)` 及窗口差分）。
  2. 绝对健康水平（`Y_A`）与未来退化变化（`Y_B`）存在显著信息异质性与特征/方向权衡。
  3. 现行主干模型在“未对齐逐圈编码 + `S1` 池化”与“充放电 `cycle_projection` 线性融合”两个环节发生了明确且可量化的信息损失与负迁移（包括 `C × L` 交互和深层低秩坍缩 `PR -> 1.09`）。
- **仍然缺乏证据（或被证伪）的假设**：
  1. 仅凭前 100 位置无额定容量 VIQ 可以实现十域通用且高精度的**单电池 `Y_A`（`SOH[100]`）域内个体排序**（本轮全家族 `Y_A` 均值 `R^2_within` 均 `< 0`，证据不足）。
  2. 严格 `0.25 * s_r` 单点工况匹配可显著提升 `10 vs 100` 曲线差分的跨域可迁移性（本轮与 `Unmatched` 持平或略差）。
  3. 局部高维切片 `F5` 或替换 `Future Flow` 单一项即可解决前期 V1–V4 瓶颈（均非首因）。
  4. `Y_B2`（1000-100）与 `Y_B3_long` 的长视距十域普遍规律（分别仅有 3 域和 4 域达到 `>=10` 样本支持，样本量不足，暂不宣称）。

---

## 五、交付产物清单

- 公共审计：[DIA_PROTOCOL.md](./DIA_PROTOCOL.md)、[DIA_CHECKPOINT_INVENTORY.csv](./DIA_CHECKPOINT_INVENTORY.csv)、[DIA_TARGET_SUPPORT.csv](./DIA_TARGET_SUPPORT.csv)、[DIA_DATA_AUDIT.md](./DIA_DATA_AUDIT.md)
- E1 归因：[E1_MAIN_RESULTS.csv](./E1_MAIN_RESULTS.csv)、[E1_PER_CELL_RESULTS.csv](./E1_PER_CELL_RESULTS.csv)、[E1_COMPONENT_INTERVENTIONS.csv](./E1_COMPONENT_INTERVENTIONS.csv)、[E1_SCALE_SENSITIVITY.csv](./E1_SCALE_SENSITIVITY.csv)、[E1_INTERACTION_ANALYSIS.csv](./E1_INTERACTION_ANALYSIS.csv)、[E1_DIAGNOSIS.md](./E1_DIAGNOSIS.md)
- E2 原始信息：[E2_FEATURE_REGISTRY.csv](./E2_FEATURE_REGISTRY.csv)、[E2_FEATURE_COVERAGE.csv](./E2_FEATURE_COVERAGE.csv)、[E2_MAIN_RESULTS.csv](./E2_MAIN_RESULTS.csv)、[E2_PER_CELL_PREDICTIONS.csv](./E2_PER_CELL_PREDICTIONS.csv)、[E2_FEATURE_ASSOCIATIONS.csv](./E2_FEATURE_ASSOCIATIONS.csv)、[E2_SIGNED_VS_ABSOLUTE.csv](./E2_SIGNED_VS_ABSOLUTE.csv)、[E2_MATCHED_VS_UNMATCHED.csv](./E2_MATCHED_VS_UNMATCHED.csv)、[E2_DIAGNOSIS.md](./E2_DIAGNOSIS.md)
- E3 分层探针：[E3_LAYER_REGISTRY.csv](./E3_LAYER_REGISTRY.csv)、[E3_PROBE_RESULTS.csv](./E3_PROBE_RESULTS.csv)、[E3_PER_CELL_PREDICTIONS.csv](./E3_PER_CELL_PREDICTIONS.csv)、[E3_DIMENSION_CONTROL.csv](./E3_DIMENSION_CONTROL.csv)、[E3_REPRESENTATION_DIAGNOSTICS.csv](./E3_REPRESENTATION_DIAGNOSTICS.csv)、[E3_HEAD_COMPARISON.csv](./E3_HEAD_COMPARISON.csv)、[E3_DIAGNOSIS.md](./E3_DIAGNOSIS.md)
- 本联合研究裁决：[DIA_FINAL_RESEARCH_VERDICT_ZH.md](./DIA_FINAL_RESEARCH_VERDICT_ZH.md)
