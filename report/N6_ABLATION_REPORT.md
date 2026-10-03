# N6 R/S Ablation Report

Protocol: single seed 2024, four development folds, N1A-V4_SOH_RAW, source-validation dataset-macro MAPE selection, no outer test.

## Cells

| Track | Cell | Mean dataset-macro MAPE (%) | Relative to R0 |
| R | R0_DIRECT | 1.827311 | +0.0000% |
| R | R1_DIRECT_AUX | 1.790972 | +1.9887% |
| R | R2_AUX_FUSION | 1.808119 | +1.0503% |
| S | S0_RESTART_H0 | 1.685114 | +7.7817% |
| S | S1_RESTART_AUX | 1.730160 | +5.3166% |
| S | S2_RESTART_AUX_FUSION | 1.750942 | +4.1793% |

R1 isolates auxiliary supervision with fusion alpha fixed at zero. R2 is the existing N6 learned-fusion cell. S0 is the existing N4R matched-restart H0 result; S1 and S2 use the same restart initialization and budget.

## Boundary

This is a single-seed development-fold ablation. It does not establish multi-seed stability or outer-test generalization.
