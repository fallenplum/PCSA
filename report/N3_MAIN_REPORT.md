# N3 History Backbone Screening Report

## Protocol

This is the locked single-seed development screen (`seed=2024`) on HUST, ISU_ILCC, RWTH, and MATR. It uses the N1A-V4/S0 RAW+COORD+SOH contract, zeroed CE/EE, the same direct trajectory decoder, masked future trajectory MSE, and source validation only. Multi-seed confirmation and formal outer-test evaluation were deferred as required.

## Results

| Variant | Mean dataset-macro MAPE (%) | Positive folds versus H0 | Status |
|---|---:|---:|---|
| N3-H0_TRANSFORMER | 1.8273109931 | reference | locked S0 reuse |
| N3-H1_MAMBA2 | not run | not available | NOT_RUN_DEPENDENCY_FAILURE |
| N3-H2_MULTISCALE | 1.9247532089 | 1/4 | Gate MS failed |

H0 fold values are 1.61447, 1.75817, 2.07890, and 1.85770%. H2 fold values are 1.77532, 1.98280, 2.18280, and 1.75808%. The H0→H2 mean gain is **−0.097442 pp**. H2 active parameters are 279,139 versus H0 active parameters 690,784; the lower parameter count did not offset the validation loss increase.

## Required questions

1. H0 exactly reuses the locked N1A-V4/S0 checkpoint and metrics.
2. H1 is not verified as Mamba2 because `mamba_ssm` was unavailable.
3. H1 does not have a measured comparison.
4. H1 has zero measured folds.
5. H2 does not beat H0 on the mean gate.
6. H2 improves on 1/4 folds.
7. The lowest runnable development MAPE is H0 Transformer.
8. No candidate passes a promotion gate; H2 fails and H1 is pending dependency repair.
9. H2 gains are not worth its complexity in this screen; it is smaller but less accurate.
10. Reversing content while keeping positions increases H0 MAPE by 0.022261 pp on average; H2 changes by 0.000035 pp.
11. Shuffling content while keeping positions increases H0 MAPE by 0.013570 pp and H2 by 0.000063 pp on average.
12. Removing position increases H0 MAPE by 0.010472 pp; H2's mean change is −0.000625 pp with mixed fold directions.
13. Full history performs best for both runnable backbones.
14. Late windows alone do not outperform full history; H0 improves monotonically toward full context, while H2 also benefits from full context.
15. H2 uses all three branches with nonzero residual norms and near-uniform global weights; there is no evidence of branch collapse.
16. Mamba sequence statistics are unavailable because H1 did not run.
17. H0 is the retained operational baseline among runnable candidates.
18. No architecture is promoted.
19. Multi-seed and outer-test evidence remain unproven.
20. H1 must be rerun after a compatible CUDA/Mamba2 environment is available; only then can the final backbone decision be closed.

## Claim boundary

These diagnostics test temporal inductive bias. They do not identify electrochemical mechanisms, physical states, aging-stage probabilities, or causal degradation dynamics.
