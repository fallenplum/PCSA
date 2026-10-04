# N8.1R Domain-uniform Sampling Repair

## 目的与严格改动边界

本轮只修复 source-domain sampling / risk estimator。网络、输入、原始 prediction loss、AdamW、learning rate、weight decay、batch size、epoch budget、patience、gradient clipping、source-train normalization 和 source-validation checkpoint selection 均保持不变。

- **R0**：原始 sample ERM，`DataLoader(shuffle=True)`；
- **R1**：`WeightedRandomSampler(replacement=True, w_i=1/N_{d_i}, num_samples=N_train)`，loss 仍是原始 masked query MSE，没有叠加 domain-mean loss。

R1 的期望采样分布为：先均匀采样 source dataset，再在该 dataset 内均匀采样 battery。

## R0 reproduction gate

R0 四折逐折与既有 D0 完全一致，平均值为 **1.827311%**，最大绝对逐折差值为 0。R0 gate：**PASS**。

## R1 sampling audit

R1 每个 epoch 采样 `N_train` 次并允许 replacement。实际记录的九个 source domains 平均 draw fraction：

- 九域平均：0.111080；
- 理论值：1/9 = 0.111111；
- 最大绝对偏差：0.003439；
- 最小域均值：0.108139；
- 最大域均值：0.114550。

因此采样器实际接近 domain-uniform；UL_PUR 不再按原始 2 个样本的比例参与训练。

## 结果

| Cell | mean dataset-macro MAPE (%) | 相对 R0 | risk std | max risk | worst quartile risk |
|---|---:|---:|---:|---:|---:|
| R0 sample ERM | **1.827311** | — | 0.682312 | 2.723561 | 2.582603 |
| R1 domain-uniform sampling | 1.842588 | -0.015277 pp | 0.706954 | 2.743363 | 2.669658 |

逐折 R1 MAPE：

| Fold | R0 | R1 | R1-R0 (pp) |
|---|---:|---:|---:|
| HUST | 1.614474 | 1.567438 | -0.047036 |
| ISU_ILCC | 1.758168 | 1.863434 | +0.105266 |
| RWTH | 2.078904 | 2.024704 | -0.054199 |
| MATR | 1.857699 | 1.914776 | +0.057077 |

R1 在 2/4 folds 改善，但四折平均 MAPE 变差。风险指标也未改善：`Std(R_d)` 增加 0.024642 pp，`R_max` 增加 0.019802 pp，worst-quartile risk 增加 0.087055 pp。

## 结论

**采样 estimator 已经修正并通过实际 draw-count 审计，但 domain-uniform sampling 本身没有改善当前模型的四折平均表现，也没有降低 source-domain risk dispersion。**

因此，前一轮 E1/E2 的负面结果不能归因于 mixed-batch domain loss estimator；在更直接的 domain-uniform sampling 协议下，R1 仍未显示稳定收益。

这不证明所有 domain-aware optimization 都无效，但说明当前瓶颈不能仅靠把 source dataset 的训练概率改成均匀分布来解决。

## 限制

1. 单 seed，不能排除采样随机性。
2. replacement sampling 会重复小域 battery，这是 domain-uniform 目标的直接代价。
3. 当前只做 source-validation selection，未使用 outer-test。

## Evidence

- runner：`scripts/run_n8_1r_domain_uniform_sampling.py`
- lock：`configs/N8_1R_DOMAIN_UNIFORM_SAMPLING_LOCK.json`
- audit：`audit/N8_1R_PROTOCOL_AUDIT.json`
- completion：`results/n8_1r_domain_uniform_sampling/N8_1R_COMPLETION.json`
- R0 gate：`results/n8_1r_domain_uniform_sampling/R0_REPRODUCTION_GATE.json`
- cell summary：`results/n8_1r_domain_uniform_sampling/summary_by_cell.csv`
- domain risk：`results/n8_1r_domain_uniform_sampling/source_domain_risk_all.csv`
- sampling audit：`results/n8_1r_domain_uniform_sampling/sampling_balance_summary.csv`
