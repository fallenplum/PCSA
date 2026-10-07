# N10 Variance-Optimal Anchor Screen

## 目的

T0R 只做了 source-train 统计审计，得到主要 horizon 的跨 domain 方差最小
线性系数约为 1.08--1.16。N10 将一个预注册的固定值 λ=1.10 放入 H0 的
direct anchored coordinate，检验这个统计量是否能转化为预测增益。

## 严格匹配

- H0 encoder、4-layer Transformer、masked mean、direct 128-output head 完全不变。
- 只有输出坐标从 `r + S_100` 改成 `r + 1.10 S_100`。
- 4 个开发折（HUST、ISU_ILCC、RWTH、MATR）× 3 个种子（42、2024、3407）。
- 训练顺序、AdamW、学习率、40 epoch 上限、patience、梯度裁剪、source-validation
  选择完全沿用 H0；outer test 未访问。
- 12/12 初始模型状态 hash 与 H0D0 精确匹配；参数量均为 807,652。

## 配对结果

| 指标 | 结果 |
|---|---:|
| H0D0 平均 dataset-macro MAPE | 1.7465% |
| λ=1.10 平均 dataset-macro MAPE | 1.7654% |
| 配对差（H0 − λ=1.10） | **−0.0189 pp** |
| 正增益配对 | 3/12 |
| 配对 bootstrap 95% CI | [−0.0436, 0.0049] pp |

按外层开发折：

- HUST：+0.0340 pp，3/3 正；
- ISU_ILCC：−0.0440 pp，0/3 正；
- RWTH：−0.0287 pp，0/3 正；
- MATR：−0.0370 pp，0/3 正。

三个种子的平均增益分别为 −0.0284、−0.0053、−0.0231 pp，均未转正。

## 决策

**停止固定线性 anchor 放大，也不继续做 horizon-wise λ 搜索。** T0R 的
跨域方差最小化是描述性统计量，不能直接替代预测训练目标；N10 的结果还显示
它只在 HUST 有效，具有明显 domain-specific response。继续调 λ 会变成按
validation 结果挑坐标，不能作为跨域端到端创新的证据。

## 工程说明

12 个 fit 已全部写出 `COMPLETE` 运行目录。首次批处理退出码 1 的原因是汇总
代码漏回传 `parameter_count`，不是训练或数据错误；`scripts/finalize_n10_variance_optimal_anchor.py`
独立完成了覆盖、状态、初始 hash 和配对 gate，随后补齐 `N10_COMPLETION.json`。

## 证据文件

- `configs/N10_VARIANCE_OPTIMAL_ANCHOR_LOCK.json`
- `scripts/run_n10_variance_optimal_anchor.py`
- `scripts/finalize_n10_variance_optimal_anchor.py`
- `results/n10_variance_optimal_anchor/N10_COMPLETION.json`
- `results/n10_variance_optimal_anchor/summary_per_fold_seed.csv`
- `results/n10_variance_optimal_anchor/paired_analysis.json`
- `results/n10_variance_optimal_anchor_run.log`

## 优势与风险

- 优势：12 个严格配对、无新增参数、初始状态 hash 对齐，直接检验了 T0R 的理论线索。
- 风险：这是 source-validation 开发折证据，尚未进入 outer LODO 主表；负结果说明 λ
  机制不稳定，不证明所有状态条件方法都无效。
