# N4R Main Report

## Locked scope

Single-seed source-validation audit on HUST, ISU_ILCC, RWTH, and MATR. RAW voltage/current/capacity, normalized within-cycle coordinate, observed SOH prefix, first 100 cycles, physical [q, CE, EE] with q retained and CE/EE zeroed, absolute future SOH, masked trajectory MSE, and equal-dataset battery-macro MAPE are unchanged. The outer test was not opened.

Track A starts from a checkpoint selected on source validation, so C1/C2/C3 are diagnostic decomposition cells. Track B is the primary architecture comparison.

## Results

| Cell | HUST | ISU_ILCC | RWTH | MATR | Mean |\n|---|---:|---:|---:|---:|---:|\n| N4R-C0_H0_CHECKPOINT | 1.614474 | 1.758168 | 2.078904 | 1.857699 | 1.827311 |\n| N4R-C1_H0_RESTART_FT | 1.502899 | 1.667336 | 1.992590 | 1.577633 | 1.685114 |\n| N4R-C2_ADAPTER_ONLY | 1.532524 | 1.697077 | 2.038842 | 1.867114 | 1.783889 |\n| N4R-C3_ADAPTER_FULL_FT | 1.502638 | 1.669761 | 1.990635 | 1.579075 | 1.685527 |\n

| Cell | HUST | ISU_ILCC | RWTH | MATR | Mean |\n|---|---:|---:|---:|---:|---:|\n| N4R-F0_H0_SCRATCH | 1.614474 | 1.758168 | 2.078904 | 1.857699 | 1.827311 |\n| N4R-F1_ADAPTER_SCRATCH | 1.602160 | 1.746967 | 1.967142 | 1.862762 | 1.794758 |\n

- Gate O: mean gain 0.142197 pp; positive folds 4/4; PASS\n- Gate AF: mean gain 0.043422 pp; positive folds 3/4; PASS\n- Gate AM: mean gain -0.000413 pp; positive folds 2/4; FAIL\n- Gate S: mean gain 0.032553 pp; positive folds 3/4; PASS

## Required answers

1. C0 reproduces H0: yes; every fold is within 1e-5 pp, maximum absolute difference about 4.6e-11 pp.
2. C3 reproduces N4 R1: yes; C3 mean is 1.685527%, equal to the locked deterministic N4 R1 result.
3. The old R0 to R1 gain is explained by C0 to C1: 0.142197 pp, essentially the C0 to C3 gain 0.141784 pp.
4. C2 improves a frozen H0 representation on 3/4 folds, mean 0.043422 pp.
5. C3 does not beat C1 under matched restart fine-tuning: -0.000413 pp, 2/4 positive folds.
6. F1 improves over F0 on 3/4 folds, mean 0.032553 pp, below the 0.05 pp strong threshold.
7. Horizon effects are nonuniform. Restart lowers mean cycle-500 error from about 2.274% to 2.060%; F1's gain is concentrated on RWTH and is negative on MATR.
8. Largest mean core drift is the position parameter (C1 1.018951; C3 1.045692). This is descriptive, not physical interpretation.
9. C3 and C1 module drifts are close, with C3 slightly larger.
10. Mean residual/global norm ratios are C2 0.067019, C3 0.003938, and F1 0.038392.
11. Evidence supports a second-stage optimization effect under this source-validation protocol, not universal under-optimization.
12. The N4 0.1418 pp result cannot be called a clean adapter architecture gain.
13. Retain the global adapter only as a provisional controlled candidate; do not freeze it as the winner from this audit.
14. Freeze the H0 input/backbone/decoder and locked optimization recipe as the next control; require multi-seed and sealed outer evaluation before promotion.
15. Multi-seed stability, formal outer generalization, and survival of the weak scratch signal remain unproven.

## Status

N4R_MIXED_OR_INCONCLUSIVE

This is mixed/inconclusive: optimization is strong, frozen-adapter and scratch effects pass weak gates, but C1 to C3 fails and the scratch mean is below the strong threshold.
