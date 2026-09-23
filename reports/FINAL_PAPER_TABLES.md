# PCSA 论文汇总表（finalize；不重新训练）

生成时间：2026-09-23T18:56:54.713730+00:00

本文件只读取已有 `DONE.json`、封存测试表和 No-LoRA 配对结果；本次 finalize 启动训练单元数为 0。Full 与 Moirai-NoLoRA-PCSA 的主对照使用同一批电池、同一 seed 和同一 PCSA head 协议。

## 1. Li LODO：Full 与 No-LoRA 三种子

指标为每个电池在固定 K=100 观察前缀后的未来轨迹 MAPE（只统计 cycle 101 onward），先对电池求均值，再对 10 个 held-out 数据集等权。正的 Δ 表示 No-LoRA 误差更高。

| Seed | Full (%) | No-LoRA (%) | Δ (pp) | Full 较优数据集数 |
|---:|---:|---:|---:|---:|
| 42 | 3.770196 | 3.934553 | 0.164357 | 8 |
| 2024 | 3.795904 | 3.964501 | 0.168597 | 8 |
| 3407 | 3.452404 | 3.978249 | 0.525845 | 6 |

## 2. Li LODO paired bootstrap

| Scope | Δ No-LoRA−Full (pp) | 95% CI (pp) | P(Δ>0) | Paired batteries |
|---|---:|---:|---:|---:|
| Li LODO 10 datasets | 0.286267 | [-0.072252, 0.748749] | 0.9351 | 1728 |

## 3. Li-only zero-shot cross-chemistry

| Target | Seed | Full (%) | No-LoRA (%) | Δ (pp) | Batteries |
|---|---:|---:|---:|---:|---:|
| Na-ion | 42 | 0.899469 | 0.856048 | -0.043421 | 31 |
| Na-ion | 2024 | 0.992489 | 1.258390 | 0.265901 | 31 |
| Na-ion | 3407 | 0.826160 | 1.625251 | 0.799091 | 31 |
| Zn-ion | 42 | 14.975808 | 13.025450 | -1.950358 | 94 |
| Zn-ion | 2024 | 13.394168 | 12.183441 | -1.210727 | 94 |
| Zn-ion | 3407 | 13.009023 | 13.072185 | 0.063162 | 94 |

### Cross-chemistry paired bootstrap

| Target | Δ No-LoRA−Full (pp) | 95% CI (pp) | P(Δ>0) | Paired batteries |
|---|---:|---:|---:|---:|
| Na-ion | 0.340524 | [-0.027447, 0.780248] | 0.9674 | 93 |
| Zn-ion | -1.032641 | [-1.922557, 0.046325] | 0.0355 | 282 |

## 4. 传统 baseline 覆盖范围

这些计数只描述当前已有完整 cell，不把缺失 cell 当作结果。所有模型的论文主指标均固定为 K=100；缺失 cell 不被填充。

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
