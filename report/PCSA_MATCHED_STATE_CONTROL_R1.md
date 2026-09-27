# PCSA Matched State Control R1

## 协议与边界

修复后的 F4 矩阵在 CALCE、MICH 两个 fold、seed=2024 上完成 16/16 个 cell。Pattern 固定关闭，使用干净 11D conditioner；checkpoint 只按 validation `context_100_mape_percent`（K=100）选择；outer test 全部保持 `sealed_not_evaluated`。所有 16 个 manifest 使用同一修复后源码哈希，未混用旧 60-cell 结果。

## 完成情况

| fold | variant | val K100 MAPE (%) | best epoch |
|---|---|---:|---:|
| CALCE | T-Mod_T-Sum | 2.0411 | 24 |
| CALCE | T-Mod_M-Sum | 2.0411 | 13 |
| CALCE | M-Mod_T-Sum | 1.9360 | 29 |
| CALCE | M-Mod_M-Sum | 1.8822 | 35 |
| CALCE | T-Mod_NoSum | 2.0492 | 22 |
| CALCE | M-Mod_NoSum | 1.9461 | 25 |
| CALCE | NoMod_T-Sum | 2.0050 | 24 |
| CALCE | NoMod_M-Sum | 1.9935 | 10 |
| MICH | T-Mod_T-Sum | 2.1533 | 32 |
| MICH | T-Mod_M-Sum | 1.9197 | 24 |
| MICH | M-Mod_T-Sum | 2.1767 | 2 |
| MICH | M-Mod_M-Sum | 1.9942 | 30 |
| MICH | T-Mod_NoSum | 2.1650 | 38 |
| MICH | M-Mod_NoSum | 2.0782 | 33 |
| MICH | NoMod_T-Sum | 2.1687 | 40 |
| MICH | NoMod_M-Sum | 2.1022 | 28 |

数值来自 `results/pcsa_f4_matched_state_control_r1/F4_MATRIX.csv`；outer-test 数值没有参与选择或比较。

## Primary 配对比较

定义 `delta = MAPE(mean control) - MAPE(true state)`，正值才表示 true state 更好。

| 比较 | CALCE delta (pp) | MICH delta (pp) | 均值 (pp) | 判定 |
|---|---:|---:|---:|---|
| `T-Mod_NoSum` vs `M-Mod_NoSum` | -0.1031 | -0.0868 | -0.0950 | true modulation 未显示独立贡献 |
| `NoMod_T-Sum` vs `NoMod_M-Sum` | -0.0115 | -0.0665 | -0.0390 | true summary 未显示独立贡献 |

两个 fold 的 modulation delta 均为负；因此 F5（Attention/FFN 位置审计）的 prompt gate 未通过。F6 多 seed confirmation、F8 Stage/Dual 分解和 F9 latent-delta 审计按上游 gate 不启动。

## CONFIRMED FACT

- 16/16 cell 完整，失败列表为空。
- 16 个 manifest 的 selection metric 都是 K100；test status 都是 sealed；model/probe/runner source hash 各自只有一个唯一值。
- true-state primary comparison 没有优于 source-train mean control；summary-only comparison 也没有优于 mean summary control。
- `NoMod_M-Sum` 已走修复后的独立 mean-summary 路径，不再因 `state_mode=off` 被错误置零。

## LIKELY EXPLANATION

在这两个 development fold 上，source-train mean profile 的优化更稳定，或当前 11D observable state 在 matched conditional computation 中没有额外信息。该解释不能推广为 degradation state 在所有任务上无用。

## UNRESOLVED / HYPOTHESIS ONLY

- 两个 fold、一个 seed 且只使用 validation，不能给出跨数据集和跨初始化的强统计结论。
- Attention/FFN、Stage Pyramid、DualCoordinate、latent delta 的独立贡献没有在本次 gate 分支中估计。
- CPTransformer-PCSA 的跨 backbone gain 只能归因于整体 structural package；不能拆成单一 state 子模块的因果证据。
