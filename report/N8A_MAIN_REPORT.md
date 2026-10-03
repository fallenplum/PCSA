# N8A — Source-Domain Alignment Screening

## Protocol

固定 N1-C0 GlobalConv + 4-layer Transformer + direct decoder，单种子 `2024`，四个 LODO folds（HUST、ISU_ILCC、RWTH、MATR）。CORAL 只在 source-train batch 的 masked-mean history representation 上计算；source-validation 只用于 checkpoint 选择，held-out target 不进入训练、对齐或归一化。

预注册 cell：D0 λ=0、D1 λ=0.01、D2 λ=0.1、D3 λ=1.0。停止规则：非零 λ 至少在 3/4 folds 的 source-validation dataset-macro MAPE 低于 D0，才允许继续 MMD/DANN。

## Results

| Cell | λ | Mean MAPE (%) | Positive folds vs D0 | Mean gain (pp) |
|---|---:|---:|---:|---:|
| D0_lambda_0 | 0.0 | 1.827311 | 0/4 | +0.000000 |
| D1_lambda_0p01 | 0.01 | 1.832164 | 0/4 | -0.004853 |
| D2_lambda_0p1 | 0.1 | 1.843464 | 0/4 | -0.016153 |
| D3_lambda_1p0 | 1.0 | 1.792474 | 2/4 | +0.034837 |

逐折 gain 定义为 `D0 MAPE - cell MAPE`（正值表示改善）：

| Cell | HUST | ISU_ILCC | RWTH | MATR |
|---|---:|---:|---:|---:|
| D0_lambda_0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| D1_lambda_0p01 | -0.016017 | -0.000919 | -0.001831 | -0.000644 |
| D2_lambda_0p1 | -0.021501 | -0.009189 | -0.009243 | -0.024678 |
| D3_lambda_1p0 | -0.023191 | -0.035458 | +0.050978 | +0.147021 |

## Decision

**N8A_CORAL_ALIGNMENT_STOP。** λ=0.01 和 0.1 在 0/4 folds 改善；λ=1.0 在 2/4 folds 改善（MATR、RWTH），但在 HUST、ISU_ILCC 变差。因此未满足预注册的 3/4 门槛，不运行 MMD 或 DANN。

D0 重放门与既有 N7 `P0_RANDOM` 四折结果逐折最大绝对差为 0，说明本轮对比没有引入新的 baseline 训练差异。

## Evidence

- runner: `scripts/run_n8a_coral_screening.py`
- lock: `configs/N8A_CORAL_SCREENING_LOCK.json`
- audit: `audit/N8A_PROTOCOL_AUDIT.json`
- completion: `results/n8a_coral/N8A_COMPLETION.json`
- D0 replay gate: `results/n8a_coral/N8A_D0_REPRODUCTION_GATE.json`
- 每个 cell/fold 均提交 `run_manifest.json`、`training_history.csv`、source-validation metrics、checkpoint SHA-256、horizon error 和 trajectory artifacts。

## Limitations

- 这是单种子、source-validation 层面的 screening，不构成多种子确认。
- CORAL 只约束 batch 内可观测的二阶协方差；不同 batch 的域配对不完整，且 λ=1.0 的效果呈域依赖性。
- 结果支持停止当前 domain-invariant alignment 分支，不能证明所有 domain adaptation 方法都无效；后续若继续，应按预注册路线转向 few-shot target calibration，而不是直接扩大方法网格。

