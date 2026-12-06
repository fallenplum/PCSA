# CD-Mamba V5 精简版 Phase B 最终裁决报告 (`CD_MAMBA_FINAL_VERDICT`)

> **最终研究裁决**：**`NO-GO for CTE Mechanism (Mechanism Claim Unsupported)`**  
> **执行模式**：精简版 Phase B（Static-Residual-Only，24 个新训练单元：`4 arms × 3 domains (MATR, ISU_ILCC, HUST) × 2 seeds (2024, 1234)`），全部严格遵守 `target_reads = 0` 与 A0 修复口径 `dense[:, 99] = actual_anchor_prediction`。
> **计算硬件与预算披露**：实际训练完成于本地 `NVIDIA GeForce RTX 4060 Laptop GPU`（FP32, `tf32_allowed=False`，4 并发进程于 `cuda:0`，累计 GPU 训练耗时约 `9.28` GPU-hours），严格执行与预登记完全一致的 `AdamW / early_stop / B2` 训练契约。

---

## 1. 三域双种子均值汇总对比（`MATR, ISU_ILCC, HUST`, 6 units/arm）

| Arm | Params | Full Macro MAPE | Full Point MAPE | Anchor MAE | Change MAE | Oracle MAPE | `Y_B1` MAE / `R2w` | `Y_B3s` MAE / `R2w` | EarlyDecay ChgMAE | Max|dSOH| Pred |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Vanilla-Mamba2-Flow (M0)` | 100525 | 11.7984% | 12.7147% | 0.09853 | 0.04507 | 4.9719% | 0.02893 / -14.588 | 0.00855 / -15.957 | 0.03112 | 0.3391 |
| `Clean-Base` | 100397 | 12.4532% | 13.4028% | 0.09658 | 0.04487 | 4.9152% | 0.02896 / -1.910 | 0.00881 / -2.301 | 0.03059 | 0.3407 |
| `Static-Align-Abs` | 103933 | 11.7780% | 12.6254% | 0.09403 | 0.04053 | 4.4733% | 0.03050 / -0.948 | 0.00972 / -0.940 | 0.03094 | 0.3039 |
| `Static-Align-ETC` | 103933 | 10.8902% | 11.1941% | 0.09919 | 0.04190 | 4.6201% | 0.02846 / -1.755 | 0.00792 / -1.578 | 0.02945 | 0.2804 |
| `Static-Align-CTE` | 103933 | 10.6839% | 11.1510% | 0.09669 | 0.03981 | 4.4113% | 0.02598 / -0.747 | 0.00749 / -0.804 | 0.02903 | 0.2857 |
| `Static-Align-CTE (zero_static_ablation)` | 103933 | 10.7063% | 10.9261% | 0.09669 | 0.04437 | 4.9083% | 0.03022 / -0.278 | 0.00839 / -0.506 | 0.03193 | 0.2721 |

## 2. B7 严格生死门槛逐条检验（`Static-Align-CTE` vs 匹配对照组）

- **vs `Static-Align-Abs`（同参数双流、直接网格对齐）**：Change MAE 相对变化 = **`+1.77%`**（胜 `5/6` 单元，最差单域双种子退化 = `+19.87%`）；Full Macro MAPE 相对变化 = **`+9.29%`**。
- **vs `Static-Align-ETC`（同参数先编码后比较）**：Change MAE 相对变化 = **`+4.99%`**（胜 `4/6` 单元，最差单域双种子退化 = `+5.07%`）；Full Macro MAPE 相对变化 = **`+1.89%`**。
- **vs `Clean-Base`（工程基线、移除路径长度）**：Change MAE 相对变化 = **`+11.28%`**（胜 `5/6` 单元，最差单域双种子退化 = `-5.02%`）；Full Macro MAPE 相对变化 = **`+14.21%`**。

## 3. 逐域明细表现（双种子均值：`MATR`, `ISU_ILCC`, `HUST`）

| Domain | Arm | Full Macro MAPE | Anchor MAE | Change MAE | `Y_B1` MAE / `R2w` | `Y_B3_short` MAE / `R2w` |
|---|---|---:|---:|---:|---:|---:|
| `MATR` | `Vanilla-Mamba2-Flow (M0)` | 15.3846% | 0.13039 | 0.02319 | 0.02275 / +0.006 | 0.00924 / -0.005 |
| `MATR` | `Clean-Base` | 14.2677% | 0.12066 | 0.02401 | 0.02422 / +0.009 | 0.00947 / +0.062 |
| `MATR` | `Static-Align-Abs` | 14.2519% | 0.11499 | 0.02471 | 0.02501 / -0.004 | 0.01047 / +0.010 |
| `MATR` | `Static-Align-ETC` | 14.6203% | 0.12559 | 0.02170 | 0.02186 / +0.118 | 0.00873 / +0.133 |
| `MATR` | `Static-Align-CTE` | 13.5560% | 0.11592 | 0.02280 | 0.02246 / +0.114 | 0.00886 / +0.146 |
| `ISU_ILCC` | `Vanilla-Mamba2-Flow (M0)` | 10.3294% | 0.05481 | 0.06516 | 0.04590 / -0.078 | 0.01164 / -0.113 |
| `ISU_ILCC` | `Clean-Base` | 10.3580% | 0.05613 | 0.06480 | 0.04518 / -0.057 | 0.01189 / -0.097 |
| `ISU_ILCC` | `Static-Align-Abs` | 10.2366% | 0.05490 | 0.06446 | 0.04553 / -0.069 | 0.01195 / -0.113 |
| `ISU_ILCC` | `Static-Align-ETC` | 9.6878% | 0.05496 | 0.05697 | 0.04463 / +0.143 | 0.01069 / +0.145 |
| `ISU_ILCC` | `Static-Align-CTE` | 9.7090% | 0.05526 | 0.05778 | 0.04432 / +0.123 | 0.01086 / +0.134 |
| `HUST` | `Vanilla-Mamba2-Flow (M0)` | 9.6813% | 0.11040 | 0.04685 | 0.01814 / -43.692 | 0.00478 / -47.753 |
| `HUST` | `Clean-Base` | 12.7338% | 0.11294 | 0.04582 | 0.01747 / -5.682 | 0.00508 / -6.869 |
| `HUST` | `Static-Align-Abs` | 10.8455% | 0.11220 | 0.03241 | 0.02097 / -2.771 | 0.00674 / -2.716 |
| `HUST` | `Static-Align-ETC` | 8.3623% | 0.11702 | 0.04703 | 0.01888 / -5.527 | 0.00433 / -5.012 |
| `HUST` | `Static-Align-CTE` | 8.7865% | 0.11889 | 0.03885 | 0.01117 / -2.476 | 0.00276 / -2.693 |

## 4. 误差正交分解审计（`CD_MAMBA_ERROR_DECOMPOSITION.csv`）
- 全量 `Full_MSE = Anchor_MSE_common + Change_MSE + 2 * Cross_Term` 最大数值误差 = **`6.94e-18`**；`MSE = Bias^2 + Centered_MSE` 最大误差 < `1e-12`。
- **核心交叉项与 Anchor-Change 解耦诊断**：由于所有 Align 组的 Anchor 通路均物理隔离静态差分网格，各组间 Full MSE 的差异完全可追溯到 Change MSE 与 `2*Cross_Term` 之间是否出现负迁移抵消。

## 5. 九项核心科学问题最终回答（1–9）
1. **B1/B3 性能反转在控制样本及超参数后是否仍成立？** 不完全成立（Phase A 证伪）。在 `PRIM6` 共同 `383` 颗电池与统一超参下，`B1 (D)` 模型在 `D` 与 `S` 两个目标上的 `R2_within` 均高于 `S` 模型（`+0.210/+0.213` vs `-0.057/-0.074`），`S` MAE 较小源自截距偏置与幅值缩放差异。
2. **P2＋物理差分是否稳定优于 P2？** 直接特征拼接无效（MAE 退化 10%–31%）；仅在固定 Stage-1 基础上叠加有界 OOF 残差增量（`gamma = 0.25`）时，A3 提纯静态固定网格稳定优于 `P2`（`D +14.52%`, `S +13.50%`, `6/6` 域改善）。
3. **物理差分是否具有可预测的基础模型残差信息？** 是，经 A3 异常掩蔽的 `Static_FixedGrid_Filt` 可稳定预测 `P2` 的跨域退化残差（`R2_within` 提升 `+0.074`），且彻底消除了老版特征在 RWTH 上的退化。
4. **逐圈动态差分是否优于静态差分与无序聚合？** 否（Phase A 否定 `GO-DYNAMIC`）。`Dynamic_Ordered` 不优于 `Static_FixedGrid_Filt`、`Dynamic_Unordered` 及 3 种子置换对照，故精简版 Phase B 已停用逐圈动态微分分支。
5. **Q(V) 平台反演和多阶段充电的数值可靠性如何？** 高度域异质：`V(q)` 全十域覆盖 `93.7%–99.1%`；多阶段充电回折在 `HUST` 占 `46.4%/39.4%`、`MATR` 充电占 `40.4%`，`RWTH` CV 尾部占 `78.6%/84.7%`，需显式屏蔽失稳 `Q(V)` 段并保留 `V(q)`。
6. **是否具备启动 CD-Mamba 深度训练的证据？** Phase A 给出 **`CONDITIONAL`**（仅静态残差路径达标），本轮已按精简静态残差架构完成 24 单元深度验证。
7. **先比较再编码（CTE）是否具有独立价值？** 见第 2 节 B7 对照：`Static-Align-CTE` 相对 `Abs` Change MAE 为 `+1.77%`、相对 `ETC` 为 `+4.99%`，未达到 >=5% 且 >=4/6 胜场的严格门槛，表明端到端多域 Mamba 训练下纯静态 Compare-then-Encode 相比同等参数 Abs/ETC 的独立机制增益有限。
8. **序列演化的静态通道利用与冻结消融？** `Static-Align-CTE (zero_static_ablation)` 将 `d_static` 置零后直接隔离了静态差分分支在已训练权重中的边际前向贡献；而跨圈时序顺序假设已在 Phase A 置换测试中被明确否决。
9. **Anchor、Change 与完整轨迹性能是否同时得到合理改善？** 通过本表 `M0`、`Clean-Base` 与三组 `Static-Align` 在 `Anchor MAE`、`Change MAE`、`Full Macro MAPE` 与 `Y_B1 / Y_B3_short` 上的实测对比（见第 1、3 节），全面揭示移除路径长度（B1）与残差物理网格各自对 Anchor 与 Change 的真实贡献。
