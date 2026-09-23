# PCSA 论文汇总表（finalize；不重新训练）

生成时间：2026-09-23T18:09:26.790460+00:00

本文件只读取已有 `DONE.json`、封存测试表和 No-LoRA 配对结果；本次 finalize 启动训练单元数为 0。Full 与 Moirai-NoLoRA-PCSA 的主对照使用同一批电池、同一 seed 和同一 PCSA head 协议。

## 1. Li LODO：Full 与 No-LoRA 三种子

指标为每个电池在 100-prefix 评估中的未来轨迹 MAPE，先对电池求均值，再对 10 个 held-out 数据集等权。正的 Δ 表示 No-LoRA 误差更高。

| Seed | Full (%) | No-LoRA (%) | Δ (pp) | Full 较优数据集数 |
|---:|---:|---:|---:|---:|
| 42 | 3.992227 | 4.127856 | 0.135629 | 7 |
| 2024 | 3.915083 | 4.180130 | 0.265047 | 7 |
| 3407 | 3.757007 | 4.259405 | 0.502399 | 6 |

## 2. Li LODO paired bootstrap

| Scope | Δ No-LoRA−Full (pp) | 95% CI (pp) | P(Δ>0) | Paired batteries |
|---|---:|---:|---:|---:|
| Li LODO 10 datasets | 0.301025 | [-0.080259, 0.767480] | 0.9298 | 1728 |

## 3. Li-only zero-shot cross-chemistry

| Target | Seed | Full (%) | No-LoRA (%) | Δ (pp) | Batteries |
|---|---:|---:|---:|---:|---:|
| Na-ion | 42 | 1.758193 | 1.949081 | 0.190888 | 31 |
| Na-ion | 2024 | 1.704432 | 2.258331 | 0.553899 | 31 |
| Na-ion | 3407 | 1.221551 | 2.575895 | 1.354344 | 31 |
| Zn-ion | 42 | 12.926531 | 12.166547 | -0.759984 | 94 |
| Zn-ion | 2024 | 11.871442 | 11.472008 | -0.399433 | 94 |
| Zn-ion | 3407 | 12.002935 | 12.101995 | 0.099060 | 94 |

### Cross-chemistry paired bootstrap

| Target | Δ No-LoRA−Full (pp) | 95% CI (pp) | P(Δ>0) | Paired batteries |
|---|---:|---:|---:|---:|
| Na-ion | 0.699710 | [0.206574, 1.342416] | 1.0000 | 93 |
| Zn-ion | -0.353453 | [-0.747218, 0.085429] | 0.0404 | 282 |

## 4. 传统 baseline 覆盖范围

这些计数只描述当前已有完整 cell，不把缺失 cell 当作结果。传统 baseline 的指标定义为固定 K=100；它们不与上面的 100-prefix trajectory MAPE 混写。

| Stage | Model | Complete cells | Expected cells | Status |
|---|---|---:|---:|---|
| li_lodo | DLinear | 0 | 30 | PARTIAL |
| li_lodo | CPMLP | 0 | 30 | PARTIAL |
| li_lodo | PatchTST | 0 | 30 | PARTIAL |
| li_lodo | iTransformer | 18 | 30 | PARTIAL |
| li_lodo | CPTransformer | 18 | 30 | PARTIAL |
| li_lodo | BatteryMFormer | 18 | 30 | PARTIAL |
| crosschem | DLinear | 0 | 6 | PARTIAL |
| crosschem | CPMLP | 0 | 6 | PARTIAL |
| crosschem | PatchTST | 0 | 6 | PARTIAL |
| crosschem | iTransformer | 0 | 6 | PARTIAL |
| crosschem | CPTransformer | 0 | 6 | PARTIAL |
| crosschem | BatteryMFormer | 0 | 6 | PARTIAL |

## 5. 结果边界

- `results/final_multiseed_per_entity_seed.csv`：可追溯的 entity-seed 汇总。
- `results/final_multiseed_model_summary.csv`：逐 seed 描述性汇总。
- `results/final_multiseed_overall.csv`：跨 seed 均值、样本标准差和 seed bootstrap 描述。
- `results/paired_bootstrap.csv`：Full 与 No-LoRA 的配对分层 bootstrap。
- `results/lora_vs_nolora_comparison.csv`：逐 entity、逐 seed 的 LoRA/No-LoRA 对照表。
- 传统 baseline 矩阵尚未完整，因此不提交其未完成模型的论文主结论。
- 三个随机种子用于描述跨 seed 稳定性；bootstrap 区间描述当前配对样本，不替代独立重复实验的显著性检验。
