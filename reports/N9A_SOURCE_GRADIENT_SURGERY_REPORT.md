# N9A Source-Gradient Surgery

## 目的

N8.0 的梯度冲突审计显示 source-domain conflict 主要集中在 encoder/history。N9A
在不改变数据、初始化、optimizer、direct anchored head 或 source-validation
选择规则的条件下，测试 PCGrad 是否能把冲突转化为稳定的预测增益。

## 锁定协议

- 开发折：HUST、ISU_ILCC、RWTH、MATR；种子：42、2024、3407。
- 每个 cell 12 个 fit，共 24 个 fit；未访问 outer test。
- H0D0 使用 SAED3R 中已完成的精确复用结果，不重新训练。
- C1：只对 encoder/history 参数做 domain-wise PCGrad，decoder 保持普通完整 batch 梯度。
- C2：对 encoder/history/direct-head 全部参数做 domain-wise PCGrad。
- 训练预算、loader 顺序、初始化、参数量和 validation-selected checkpoint 规则保持一致。
- 初始模型 hash 必须与 H0D0 对齐；24/24 对齐。

首轮运行发现 AMP 梯度被重复 unscale，已在正式运行前删除首轮产物并修复。正式结果只来自修复后的运行；修复说明保存在 runner 的注释中。

## 结果

| Cell | N9A mean MAPE (%) | H0D0 paired mean (%) | paired gain (pp) | 正增益配对 | mean conflict fraction |
|---|---:|---:|---:|---:|---:|
| C1 encoder/history PCGrad | 1.7060 | 1.7465 | **+0.0404** | 8/12 | 0.4198 |
| C2 all-block PCGrad | 1.7243 | 1.7465 | +0.0222 | 6/12 | 0.4140 |

C1 的配对 bootstrap 95% 区间为 [0.0003, 0.0796] pp，C2 为
[-0.0138, 0.0580] pp。C1 相对 C2 的配对差为 +0.0182 pp，9/12 配对为正；
这说明若继续研究，冲突处理应优先限制在 encoder/history，而不是把 direct head
一起投影。

但预注册的稳定性门槛是至少 9/12 配对为正并且不能由单一 domain 贡献。C1
未达到该门槛：ISU_ILCC 三个种子均为负增益（均值 -0.0444 pp），而 HUST、RWTH
为正。这是 domain-specific response，不足以支持把 PCGrad 作为最终架构模块。

## 决策

**N9A 停止作为最终模块。** 结果支持“冲突主要在 encoder/history”的局部线索，
但不支持一个跨 domain 稳定的 PCGrad 增益。下一阶段应先做更小的、可解释的
source-domain 风险估计器审计，区分梯度冲突是否来自 loss scale / domain size，
而不是继续叠加 PCGrad 变体。

## 证据文件

- `configs/N9A_SOURCE_GRADIENT_SURGERY_LOCK.json`
- `scripts/run_n9a_source_gradient_surgery.py`
- `scripts/analyze_n9a_source_gradient_surgery.py`
- `results/n9a_source_gradient_surgery/N9A_COMPLETION.json`
- `results/n9a_source_gradient_surgery/summary_per_fold_seed.csv`
- `results/n9a_source_gradient_surgery/summary_by_cell.csv`
- `results/n9a_source_gradient_surgery/paired_analysis.json`
- `results/n9a_source_gradient_surgery_run.log`
