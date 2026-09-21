# 特征工程 vs. PCSA 算法：单种子机制消融审计

固定 **seed=2024**。主指标为 **K=100 battery/dataset-macro MAPE**；K=10/25/50 只作辅助。所有新模型只拟合 head；Na/Zn 直接复用 clean LoRA/features，Li 的已删除 clean 缓存按保留清单恢复后复用。

## K=100 result

| Chemistry | A0-PM | A0-FM | Full | PCSA-NoPattern |
|---|---:|---:|---:|---:|
| Li-ion | 5.176 | 4.870 | 3.796 | 3.804 |
| Na-ion | 7.225 | 5.294 | 0.992 | 0.807 |
| Zn-ion | 14.829 | 14.814 | 13.394 | 13.862 |

## K=100 paired attribution

正值表示命名的机制降低了 MAPE；CI 只覆盖数据集/电池采样，不覆盖随机种子。

| Chemistry | Effect | Delta (pp) | 95% CI | Direction |
|---|---|---:|---:|---|
| Li-ion | feature_effect_A0PM_minus_A0FM | 0.306 | [0.137, 0.474] | supports_named_effect |
| Li-ion | structured_algorithm_effect_A0FM_minus_Full | 1.074 | [0.722, 1.421] | supports_named_effect |
| Li-ion | pattern_removal_effect_NoPattern_minus_Full | 0.008 | [-0.052, 0.069] | inconclusive |
| Li-ion | overall_effect_A0PM_minus_Full | 1.381 | [1.003, 1.760] | supports_named_effect |
| Na-ion | feature_effect_A0PM_minus_A0FM | 1.931 | [1.810, 2.053] | supports_named_effect |
| Na-ion | structured_algorithm_effect_A0FM_minus_Full | 4.301 | [3.676, 4.942] | supports_named_effect |
| Na-ion | pattern_removal_effect_NoPattern_minus_Full | -0.185 | [-0.304, -0.084] | opposite_direction |
| Na-ion | overall_effect_A0PM_minus_Full | 6.232 | [5.516, 6.962] | supports_named_effect |
| Zn-ion | feature_effect_A0PM_minus_A0FM | 0.015 | [-0.546, 0.598] | inconclusive |
| Zn-ion | structured_algorithm_effect_A0FM_minus_Full | 1.420 | [0.096, 2.722] | supports_named_effect |
| Zn-ion | pattern_removal_effect_NoPattern_minus_Full | 0.468 | [0.133, 0.795] | supports_named_effect |
| Zn-ion | overall_effect_A0PM_minus_Full | 1.435 | [-0.231, 3.051] | inconclusive |

## 核心判断

- **Li-ion：以结构算法贡献为主。** 总体 A0-PM→Full 改善 1.381 pp，其中描述符特征贡献 0.306 pp（约 22%），结构算法贡献 1.074 pp（约 78%）；两者的数据集/电池 bootstrap CI 均为正。Full 在 10 个 Li LODO 中相对 A0-FM 赢 7 个，说明收益并非所有域一致。
- **Na-ion：以结构算法贡献为主且效应最大。** 总改善 6.232 pp，其中特征贡献 1.931 pp（约 31%），结构算法贡献 4.301 pp（约 69%）。但 NoPattern 比 Full 还低 0.185 pp，说明 Na 的巨大收益主要来自 stage-conditioned/dual-coordinate 整体结构，而不是显式 pattern token。
- **Zn-ion：结构算法有局部收益，但模型仍未解决 Zn。** 特征贡献 0.015 pp 且 CI 跨零；结构贡献 1.420 pp、CI 为正；A0-PM→Full 总改善 CI 仍跨零。Pattern 分支在 K=100 带来 0.468 pp 改善，但 Full 的绝对 MAPE 仍为 13.394%。
- **综合答案：当前证据更支持‘算法结构贡献大于特征工程’，而不是‘纯强特征工程’。** 该判断在 Li/Na 最明确；Zn 只能支持局部结构效应，不能支持整体稳定增益。

## 优势与风险

- 优势：同一 seed、同一 split、同一 frozen Moirai/LoRA 表征，且 A0-FM 与 Full 获得同源描述符；因此比跨实验历史数值更接近受控机制比较。
- 风险：A0-FM 有 1,295,821 个参数，Full 有 1,483,171 个参数，二者相差 187,350（Full 多 14.5%）；算法差值仍混有容量差异，不能写成严格纯因果归因。A0-PM 参数更多（1,520,777）却整体弱于 Full，至少排除了‘参数越多就越好’这一简单解释。
- 风险：只有 seed=2024，bootstrap 只覆盖数据集/电池采样，不覆盖初始化方差。Li/Na 的方向证据为中等置信度；Zn 的整体收益为低置信度；任何三种子稳定性措辞均不成立。

## Auxiliary fixed K

| Chemistry | Model | K=10 | K=25 | K=50 |
|---|---|---:|---:|---:|
| Li-ion | A0-PM | 5.031 | 5.061 | 5.085 |
| Li-ion | A0-FM | 5.076 | 4.918 | 4.848 |
| Li-ion | Full | 4.066 | 3.873 | 3.866 |
| Li-ion | PCSA-NoPattern | 3.835 | 3.816 | 3.855 |
| Na-ion | A0-PM | 6.014 | 6.232 | 6.507 |
| Na-ion | A0-FM | 4.608 | 4.537 | 4.680 |
| Na-ion | Full | 1.967 | 1.900 | 1.634 |
| Na-ion | PCSA-NoPattern | 1.894 | 1.674 | 1.413 |
| Zn-ion | A0-PM | 9.130 | 9.590 | 10.755 |
| Zn-ion | A0-FM | 9.039 | 9.920 | 12.199 |
| Zn-ion | Full | 8.914 | 9.723 | 13.058 |
| Zn-ion | PCSA-NoPattern | 8.978 | 10.116 | 13.602 |

## Interpretation boundary

- A0-FM 与 Full 获得相同底层 frozen Moirai/LoRA 表征以及同源退化状态/可见模式描述符；A0-FM 使用普通 Transformer 聚合和 anchor MLP，Full 使用退化条件化层和双坐标解码。
- PCSA-NoPattern 保留 Full 的模块骨架，但把可见模式条件和融合 token 置零并冻结投影，因此差值是该分支的功能删除效应。
- 单种子实验可以区分机制方向和跨电池一致性，但不能估计初始化方差；任何论文措辞必须称为 mechanism ablation，而不是三种子稳定性结论。
- 参数量审计单列，避免把容量差异误写成纯机制因果效应。
