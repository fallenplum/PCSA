# PCSA F8/F9 探索分支（HYPOTHESIS_ONLY）

> 本报告记录经用户授权的协议偏离探索。上游 F4 gate 为 negative/inconclusive，因此以下结果不构成机制结论，也不修改正式 forensic 判定。

- 单元：16（F8 8 个，F9 8 个）；fold：CALCE、MICH；seed：2024。
- 选择指标：validation K=100 MAPE；测试集：sealed_not_evaluated。
- F8 基准为 T-Mod_NoSum 对应的 state/pattern/summary/decoder 设置，仅切换 StagePyramid 聚合和 DualCoordinate absolute-only。
- F9 固定 StagePyramid + DualCoordinate，逐项审计 `[z_t]`、`[z_t,z_t-z_1]`、`[z_t,z_t-z_(t-1)]`、三者全量。

## F8 validation K=100 MAPE（%）

| Fold | S+D | S+A | M+D | M+A |
|---|---:|---:|---:|---:|
| CALCE | 1.940719 | 2.261130 | 2.080068 | 2.301265 |
| MICH | 2.072188 | 2.011686 | 1.994357 | 2.058785 |

F8 effects are MAPE reductions in percentage points (positive means the named option has lower MAPE). Interaction = Dual benefit at Pyramid minus Dual benefit at Mean:

| Fold | Pyramid main | Dual main | Dual @ Pyramid | Mean pooling @ Dual | Dual @ Mean | Mean pooling @ Absolute | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| CALCE | 0.089742 | 0.270804 | 0.320411 | -0.139349 | 0.221196 | -0.040135 | 0.099215 |
| MICH | -0.015366 | 0.001963 | -0.060502 | 0.077831 | 0.064428 | -0.047099 | -0.124930 |
| mean | 0.037188 | 0.136383 | 0.129955 | -0.030759 | 0.142812 | -0.043617 | -0.012858 |

## F9 validation K=100 MAPE（%）

| Variant | CALCE | MICH | Mean | projection input width | model params | trainable params |
|---|---:|---:|---:|---:|---:|---:|
| z_t | 1.950529 | 1.817099 | 1.883814 | 128 | 1377735 | 1376047 |
| z_t_first | 1.926260 | 2.089521 | 2.007890 | 256 | 1394375 | 1392687 |
| z_t_previous | 2.032446 | 1.933955 | 1.983201 | 256 | 1394375 | 1392687 |
| z_t_first_previous | 2.175017 | 2.107800 | 2.141408 | 384 | 1411015 | 1409327 |

## 边界、优势与风险

- 优势：Stage pooling 与 latent delta 现在是显式可审计开关；F8 不再使用会同时绕过 conditioner 的 `no_stage`；F9 报告输入宽度和参数差异。
- 风险：只有一个 seed、两个 development folds，且上游 state 机制 gate 未通过；验证集差异可能来自初始化或训练噪声。不能外推到全 Li LODO、多 seed 或测试集。
- 复现风险：F8 `S+D` 与 F9 三路 delta 的配置除输出目录外相同，CALCE 验证 K100 相差 0.234298 pp，MICH 相差 0.035612 pp；具体来源尚未定位。单 seed 变体排序不稳定。
- 正式结论保持：F8/F9 未满足 prompt-gated 机制证据条件；本报告只提供假设线索。

