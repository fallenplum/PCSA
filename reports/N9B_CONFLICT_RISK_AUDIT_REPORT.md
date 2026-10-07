# N9B：梯度冲突—风险变化审计

## 目的

N9A 已经显示 encoder/history PCGrad 在平均值上有小幅收益，但 ISU_ILCC
三个种子均恶化。N9B 不重新训练模型，只检查 N8.0 的 source-domain
gradient conflict 是否能解释这种域级差异。

## 严格边界

- N8.0 只使用固定 seed 2024 的 H0 checkpoint；因此相关性是机制诊断，不是
  多种子因果估计。
- 使用 N9A 的四个 outer development folds、三个 seed，共 12 个已完成 fit。
- 只读取 source-validation 结果；不访问 outer test，也不使用 target labels。
- 冲突强度预先定义为 `max(0, -cosine)`，域级 burden 是所有涉及该域的有效
  domain-pair 行的均值。

## 决策边界

如果 fold-level 与 domain-level 关系都方向一致、且不是由单个 fold 主导，
才继续研究冲突自适应优化；否则不再叠加 PCGrad 或风险加权变体，转向表示
或预测结构本身。

## 证据

运行 `scripts/analyze_n9b_conflict_risk_audit.py` 后，结果保存在：

- `results/n9b_conflict_risk_audit/N9B_ANALYSIS.json`
- `results/n9b_conflict_risk_audit/fold_conflict_gain.csv`
- `results/n9b_conflict_risk_audit/domain_risk_change_with_conflict.csv`
- `results/n9b_conflict_risk_audit/n8_pair_conflict_rows.csv`

实际结果：

| outer fold | 冲突均值 | 负 cosine 比例 | N9A 平均增益（pp） |
|---|---:|---:|---:|
| HUST | 0.0718 | 0.3778 | +0.0938 |
| ISU_ILCC | 0.1082 | 0.3611 | −0.0444 |
| RWTH | 0.0836 | 0.4339 | +0.0827 |
| MATR | 0.1640 | 0.5556 | +0.0296 |

四个 fold 的冲突均值与 N9A 增益的 Pearson 相关为 **−0.462**，Spearman
相关为 **−0.800**。样本只有四个 fold，这两个数不能作为显著性结论，
但方向已经与“冲突越大越值得 PCGrad”相反。84 条域级风险变化与域冲突
burden 的 Pearson 相关为 **0.038**，Spearman 相关为 **0.059**，没有可见
的稳定关系。

## 决策

**不继续叠加 PCGrad、风险加权或冲突自适应优化变体。** N9A 的小幅平均收益
更像是 fold-specific response，而不是由一个可迁移的 conflict-risk 机制
解释。当前更合理的研究方向是改变表示或预测结构，并在后续模型中保留域级
风险报告，避免把单一平均 MAPE 当作跨域机制证据。

该审计不产生新的 forecasting MAPE，不能单独支持最终架构。
