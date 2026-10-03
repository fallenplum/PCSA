# N6 Main Report

Final status: **N6_MIXED_OR_INCONCLUSIVE**

N6 compares the locked N1-C0 direct trajectory decoder with a matched from-scratch factorized branch.

## Protocol

Both branches use seed=2024, the four N5P development folds, the N1A-V4_SOH_RAW input contract, the same optimizer/budget, source-validation checkpoint selection, and the same masked absolute trajectory evaluator.

The factorized branch predicts lifetime, k=8 normalized shape coefficients, and the first future level from history only. Its fixed-cycle output is added through a scalar `tanh` fusion gate initialized at zero, so initialization reproduces the direct branch exactly.

## Comparison

Factorized branch improves dataset-macro MAPE on 2/4 folds; mean relative reduction is 0.006266.

| Fold | Direct MAPE (%) | Factorized MAPE (%) | Relative reduction |
|---|---:|---:|---:|
| HUST | 1.614474 | 1.653127 | -2.3941% |
| ISU_ILCC | 1.758168 | 1.879536 | -6.9031% |
| RWTH | 2.078904 | 1.914361 | +7.9149% |
| MATR | 1.857699 | 1.785453 | +3.8890% |

The result is mixed: the factorized branch should not replace the direct baseline as the default architecture on this single-seed development comparison.

## Boundary

All future values are predicted from the observed prefix. True lifetime and oracle shape are not passed to the factorized branch at inference. PCA bases and target standardization are fit per fold on source-train rows only.

## Claim boundary

This is a development-fold architecture comparison. Formal outer-test evaluation and multi-seed confirmation remain deferred.
