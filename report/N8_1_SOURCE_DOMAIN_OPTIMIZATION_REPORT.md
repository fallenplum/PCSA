# N8.1 Source-domain Optimization Screening

## Protocol

本轮固定 `N1-C0_DIRECT_H0` / `N1A-V4_SOH_RAW`，四个 development LODO folds 为 `HUST`、`ISU_ILCC`、`RWTH`、`MATR`，seed 为 2024。网络、输入、source-train normalization、AdamW、batch size 32、40 epochs、patience 10、梯度裁剪和 source-validation checkpoint selection 全部保持不变，只改变 source-train loss。

三个 cell：

- **E0**：`L_sample`，完全复现 sample ERM；
- **E1**：`0.5 L_sample + 0.5 L_domain`；
- **E2**：`L_domain`。

实现中的 `L_domain` 是混合 mini-batch 内的 domain-mean 随机估计量：对当前 batch 中出现的每个 source domain 先求 masked query MSE，再对可用 domain 等权平均。它不是把整个 source corpus 一次性放入内存计算的全数据集 domain loss；这一实现边界已写入 lock 和 audit 文件。

## E0 reproduction gate

E0 逐折与既有 N8A D0 完全一致：

| Fold | E0 MAPE (%) | 参考 MAPE (%) | 差值 (pp) |
|---|---:|---:|---:|
| HUST | 1.614474 | 1.614474 | 0.000000 |
| ISU_ILCC | 1.758168 | 1.758168 | 0.000000 |
| RWTH | 2.078904 | 2.078904 | 0.000000 |
| MATR | 1.857699 | 1.857699 | 0.000000 |
| mean | **1.827311** | **1.827311** | **0.000000** |

E0 reproduction gate：**PASS**。

## Aggregate results

| Cell | mean dataset-macro MAPE (%) | 相对 E0 改善 (pp) | source-domain risk std (%) | max risk (%) | worst quartile risk (%) |
|---|---:|---:|---:|---:|---:|
| E0 sample ERM | 1.827311 | 0.000000 | 0.682312 | 2.723561 | 2.582603 |
| E1 shrinkage | **1.803476** | **+0.023835** | 0.734644 | 2.834582 | 2.672027 |
| E2 domain mean | **1.795877** | **+0.031434** | 0.746975 | 2.855833 | 2.680759 |

E1 在 2/4 folds 优于 E0；E2 在 3/4 folds 优于 E0。E2 的 aggregate MAPE 最低，但优势只来自单 seed 四折 screening，不能作为最终模型结论。

## Domain-risk audit

这里的 `R_d` 是 source-validation 中 domain `d` 的 per-battery MAPE 均值。每个 cell/fold 的逐域数值保存在 `source_domain_risk.csv`，合并文件为 `source_domain_risk_all.csv`。

结果与原假设不一致：

- E1 的平均 risk std 比 E0 **增加 0.052332 pp**；
- E2 的平均 risk std 比 E0 **增加 0.064663 pp**；
- E1 的平均最大域风险增加 **0.111021 pp**；
- E2 的平均最大域风险增加 **0.132272 pp**；
- E1 的平均最差四分位风险增加 **0.089425 pp**；
- E2 的平均最差四分位风险增加 **0.098156 pp**。

因此，这一轮不能声称 domain-balanced objective 已经降低了 source-domain inequality。实际观察是：**总体 dataset-macro MAPE 下降，但 source-domain risk profile 变得更分散，最差域风险均值也上升。**

## 结论

**E0 通过严格 reproduction gate。E1 和 E2 都改善了四折平均 MAPE，但没有改善预期的风险均衡指标；E2 的 aggregate MAPE 最好，却同时具有更高的 risk std、最大风险和 worst-quartile 风险。**

这说明“ERM 的 dataset-size dominance 是唯一瓶颈”目前没有得到完整支持。source-domain optimization 仍然可能影响 held-out 表现，但简单的 domain equalization 在当前实现和单 seed 下，不能同时降低平均误差与最差域风险。

## 限制与下一步

1. 只有单 seed，不能排除优化随机性。
2. E1/E2 使用 mixed-batch domain-mean stochastic estimator；若要严格实现全数据集 `1/D Σ_d L_d`，下一轮应预注册 domain-uniform sampling 或严格的 domain-weighted unbiased estimator，并重新设置独立 reproduction gate。
3. checkpoint 文件按低磁盘策略不保留，但每个 selected model state hash、training history、逐 battery metrics、逐 domain risks 和 manifests 均保留。
4. 在没有修正上述 estimator 定义前，不建议继续扩展更多 domain reweighting 强度。

## Evidence

- runner：`scripts/run_n8_1_source_domain_optimization.py`
- lock：`configs/N8_1_SOURCE_DOMAIN_OPTIMIZATION_LOCK.json`
- audit：`audit/N8_1_PROTOCOL_AUDIT.json`
- completion：`results/n8_1_source_domain_optimization/N8_1_COMPLETION.json`
- E0 gate：`results/n8_1_source_domain_optimization/E0_REPRODUCTION_GATE.json`
- cell summary：`results/n8_1_source_domain_optimization/summary_by_objective.csv`
- fold summary：`results/n8_1_source_domain_optimization/summary_per_fold.csv`
- domain risks：`results/n8_1_source_domain_optimization/source_domain_risk_all.csv`
