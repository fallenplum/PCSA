# PCSA Population Prior Specificity R3

状态：**P1 完成，Gate A/B 均失败**。共 30 个 cells，失败 0；outer-test 保持封存。评估范围为 CALCE/MICH development validation，K=100。

效应定义为 `control MAPE - ADM MAPE`，正值表示 aligned dynamic mean prior（ADM）优于控制。

| 对比 | Mean effect (pp) | SD (pp) | CALCE mean | MICH mean | Positive cells |
|---|---:|---:|---:|---:|---:|
| ZERO − ADM | -0.03916094 | 0.03689577 | -0.03340317 | -0.04491871 | 1/6 |
| GLOBAL − ADM | -0.04777695 | 0.09586468 | -0.05534622 | -0.04020768 | 2/6 |
| PERM − ADM | -0.05063838 | 0.07665379 | -0.07306158 | -0.02821517 | 1/6 |
| FROZEN − ADM | -0.02921266 | 0.04020742 | -0.03421978 | -0.02420553 | 1/6 |

Gate A 要求 ZERO−ADM 的均值大于 `+0.03 pp`、至少 `5/6` 个正向 cells，并满足 fold 内 seed 条件；实际结果不满足。Gate B 要求 ADM 相对于 GLOBAL 或 PERM 至少有一个比较达到均值 `+0.03 pp`、至少 `4/6` 个正向 cells 和 fold 一致性；实际两个比较均不满足。

结论：当前数据不支持将 population prior 宣称为已确认机制，P2 Prior × Anchor factorial 及之后阶段按 prompt 停止。结果只能标记为 `HYPOTHESIS_ONLY`，不能生成 architecture lock，也不产生 outer-test 结论。

详细结论见 `report/PCSA_POPULATION_PRIOR_FINAL_R3.md`；原始分析见 `results/pcsa_population_prior_specificity_r3/P1_ANALYSIS.json` 和 `per_cell_k100.csv`。