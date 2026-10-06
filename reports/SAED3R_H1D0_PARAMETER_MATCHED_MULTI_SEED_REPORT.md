# SAED3R H1D0 参数匹配与多种子复验

## 1. 目的

本轮只检验 H1D0 的 0.055398 pp 单种子增益是否可以归因于 dual-axis history encoder，还是仅由额外参数量与优化动态造成。

对照为：

- `H0D0`：原始 GlobalConv + 4-layer Transformer + direct anchored head；复用 T1 A1 true-anchor 结果。
- `H0PM_D0`：原始 H0 路径增加 generic zero-start capacity adapter；不增加输入流、不读取新标签。
- `H1D0`：SAED3 dual-axis history encoder + 原始 direct anchored head。

训练协议固定为 source-train/source-validation、40 epochs、patience 10、AdamW、batch 32、相同 query grid 和 SOH 解码。开发 folds 为 HUST、ISU_ILCC、RWTH、MATR，seeds 为 42、2024、3407。

## 2. 参数匹配

| Cell | Active parameters |
|---|---:|
| H0D0 | 690,784 |
| H0PM_D0 | **788,770** |
| H1D0 | **788,770** |

`H0PM_D0` 比 H0D0 增加 97,986 个参数：

- `Linear(128,381,bias=True)`；
- `Linear(381,128,bias=False)`；
- 69 个固定基底残差参数。

适配器只读取原 H0 的 pooled history summary。最后投影和 69 参数向量零初始化，初始输出与 H0D0 的最大差异为 **0.0**。

## 3. 多种子结果

| Seed | H0D0 | H0PM-D0 | H1D0 | H1D0 vs H0D0 | H1D0 vs H0PM-D0 |
|---:|---:|---:|---:|---:|---:|
| 42 | 1.779190% | **1.727569%** | 1.751367% | +0.027823 pp | −0.023797 pp |
| 2024 | 1.757861% | 1.781869% | **1.702463%** | **+0.055398 pp** | **+0.079406 pp** |
| 3407 | **1.702357%** | 1.707514% | 1.741918% | −0.039561 pp | −0.034404 pp |
| 跨 seed 均值 | 1.746469% | 1.738984% | **1.731916%** | **+0.014554 pp** | **+0.007068 pp** |

正向 seed 数：

- H1D0 相对 H0D0：2/3；
- H1D0 相对 H0PM-D0：1/3；
- H0PM-D0 相对 H0D0：1/3。

## 4. 结论

1. **H1D0 的原始单种子增益没有被多种子稳定复现。** 相对 H0D0 的跨 seed 平均增益只有 0.014554 pp，seed 3407 反向。
2. **严格参数匹配后，H1D0 相对 generic H0PM-D0 的平均优势只有 0.007068 pp，且只有 1/3 个 seed 为正。** 当前证据不足以把 H1D0 宣称为稳定的 history-mechanism 独立增益。
3. H0PM-D0 自身在跨 seed 均值上比 H0D0 好 0.007485 pp，说明额外容量/优化动态确实可以解释原始增益的一部分。
4. 因此本轮应保留 H1D0 作为候选表示，但**不应把它升级为最终机制结论，也不应继续无约束扩展 dual-axis 架构**。

## 5. 优势与风险

### 优势

- H0D0、H0PM-D0、H1D0 的 active parameter count 已严格匹配；
- H0PM 零初始化与 H0D0 初始输出完全一致；
- 多种子、四 development folds、相同训练协议；
- 未访问 outer test、目标域标签、EOL 或未来 SOH；
- 未保留 checkpoint 或完整预测数组，结果目录仅保留审计所需日志与汇总。

### 风险

- H0PM 是一个 generic capacity control，不是所有可能优化动态的穷举；
- seed 2024 的 H0D0 与 H1D0 复用已通过审计的既有 artifacts，未重复训练；
- 当前仍是 development-fold confirmation，不是新的 outer LODO 评估；
- H1D0 与 H0PM 的残余差异很小，不能据此做强机制归因。

## 6. 证据文件

- `results/saed3r_h1d0_parammatch_multiseed/summary_by_cell_seed.csv`
- `results/saed3r_h1d0_parammatch_multiseed/contrasts_by_seed.csv`
- `results/saed3r_h1d0_parammatch_multiseed/summary_across_seeds.csv`
- `results/saed3r_h1d0_parammatch_multiseed/SAED3R_H1D0_PARAMETER_MATCHED_AUDIT.json`
- `configs/SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED_LOCK.json`

审计状态：**PASS**。
