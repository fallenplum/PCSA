# Residual Principle Audit v1

本报告仅由已封存的 R0/R1/R2 per-cell 结果生成；finalize 阶段未训练模型、未选择 checkpoint、未重新执行 test。

## Protocol

- 任务：Unseen-Family Early Battery Degradation Trajectory Forecasting（BDTF）。
- Fold 0/1/2 的 held-out family：HUST / MATR / Stanford。
- R1：bounded additive GRU residual；R2：bounded multiplicative GRU residual。
- Seed：42、2024、3407；每个 seed 使用相同的三折 family-exclusive split。
- 主要指标：point-weighted family-macro trajectory MAPE；同时保存 micro MAPE。
- Bootstrap：10,000 次、battery-stratified、within seed-fold-family paired bootstrap。

## Multi-Seed Sealed Results

| Seed | HUST R1 | HUST R2 | MATR R1 | MATR R2 | Stanford R1 | Stanford R2 | R1 macro | R2 macro |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 5.579286 | 5.567129 | 2.535213 | 2.532484 | 4.853197 | 4.856004 | 4.322565 | 4.318539 |
| 2024 | 5.659767 | 5.642045 | 2.458033 | 2.418997 | 3.944852 | 3.984951 | 4.020884 | 4.015331 |
| 3407 | 5.620757 | 5.617880 | 2.394396 | 2.361081 | 4.397086 | 4.464192 | 4.137413 | 4.147718 |

九个 seed-fold 层的 family-macro 平均：R1=4.160287%，R2=4.160529%，R2-R1=-0.000242 个百分点。

## Held-Out Family Means

| Held-out family | R1 mean ± std | R2 mean ± std | R2 better seeds |
|---|---:|---:|---:|
| HUST | 5.619937 ± 0.040246 | 5.609018 ± 0.038236 | 3/3 |
| MATR | 2.462547 ± 0.070517 | 2.437521 ± 0.087190 | 3/3 |
| Stanford | 4.398378 ± 0.454174 | 4.435049 ± 0.436257 | 0/3 |

## Paired Bootstrap

- `R1_vs_R0`：观察改善 0.596732 个百分点；95% CI [0.568104, 0.623260]；P(candidate better)=1.0000。
- `R2_vs_R0`：观察改善 0.596490 个百分点；95% CI [0.569860, 0.621204]；P(candidate better)=1.0000。
- `R2_vs_R1`：观察改善 -0.000242 个百分点；95% CI [-0.003693, 0.003565]；P(candidate better)=0.4767。

## Decision

- Classification: **MULTIPLICATIVE-NOT-SUPPORTED**
- Aggregate family-macro gate: FAIL
- Improved held-out families: 2/3
- Positive seed count: 2/3
- Positive seed-fold count: 6/9
- R2 vs R1 bootstrap CI supports R2: False

## Phase-1 Context

seed2024 首轮 R0/R1/R2 结果与 residual target geometry 诊断仍保留在本目录原有结果文件中；该阶段 gate 通过，但最终结论以本多 seed 封存确认及其统计结果为准。

## Reproducibility Outputs

- `results/multiseed_per_cell.csv`：九个 seed-fold 层的配对电池级结果。
- `results/multiseed_per_family.csv`：每个 seed-fold-variant 的 held-out family 汇总。
- `results/multiseed_summary.csv`：fold-seed、seed、held-out family 和总体统计。
- `results/multiseed_paired_bootstrap.csv/json`：完整 bootstrap 样本与摘要。
- `results/multiseed_artifact_audit.json`：输入 marker 和 CSV 的 hash 清单。
- `results/decision.json`：最终机械化决策记录。
