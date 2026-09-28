# PCSA Population Prior R3：最终审计报告

## 状态

- **P1 specificity controls：完成，30/30 cells，失败 0**
- outer test：`sealed`
- evaluation scope：CALCE/MICH development validation，K=100
- reference：`NoExplicitODS-Ref`
- **Gate A：未通过**
- **Gate B：未通过**
- P2 及后续扩展：按协议停止，未执行

本报告不把 R3 结果写成已确认的 Population Degradation Prior 机制。

## P1 结果

效应定义为 `control MAPE - ADM MAPE`，正值表示 ADM 优于对应控制。

| 对比 | mean effect (pp) | SD (pp) | CALCE mean | MICH mean | 正向 cells |
|---|---:|---:|---:|---:|---:|
| ZERO − ADM | -0.03916094 | 0.03689577 | -0.03340317 | -0.04491871 | 1/6 |
| GLOBAL − ADM | -0.04777695 | 0.09586468 | -0.05534622 | -0.04020768 | 2/6 |
| PERM − ADM | -0.05063838 | 0.07665379 | -0.07306158 | -0.02821517 | 1/6 |
| FROZEN − ADM | -0.02921266 | 0.04020742 | -0.03421978 | -0.02420553 | 1/6 |

## Gate 判定

### Gate A：ADM 优于 ZERO

协议要求 mean effect `> +0.03 pp`、overall 至少 `5/6` 个正向 cells，并且两个 fold 满足 seed 条件。实际 mean effect 为 `-0.03916094 pp`，正向 cells 为 `1/6`，两个 fold 的均值均为负，因此 Gate A 未通过。

### Gate B：结构 specificity

协议要求 ADM 相对于 GLOBAL 或 PERM 至少有一个比较满足正向均值、`>=4/6` 正向 cells 和 fold 一致性。实际 GLOBAL 和 PERM 的均值均为负，正向 cells 分别为 `2/6` 和 `1/6`，因此 Gate B 未通过。

## 结论边界

在当前 P1 development validation 范围内，aligned dynamic mean prior 没有显示出相对于 ZERO、GLOBAL 或 time-permuted controls 的稳定增益。结果不支持把 population prior 宣称为已确认机制，也不支持继续执行 P2 Prior × Anchor factorial、P3 profile semantics、P4/P5 fold expansion 或 architecture lock。

outer-test labels 仍保持封存；本结果不产生 Li outer、Na-ion 或 Zn-ion 的测试结论。

## 可追溯文件

- `configs/PCSA_POPULATION_PRIOR_HYPOTHESIS_LOCK_R3.json`
- `configs/pcsa_population_prior_specificity_r3.json`
- `results/pcsa_population_prior_specificity_r3/RUN_STATUS.json`
- `results/pcsa_population_prior_specificity_r3/P1_ANALYSIS.json`
- `results/pcsa_population_prior_specificity_r3/per_cell_k100.csv`
