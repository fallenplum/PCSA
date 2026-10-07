# N12 fixed-epoch MCRM + true-anchor revalidation

This revalidation transfers the locked N7 source-train-only MCRM objective to the current T1 true-anchor direct forecaster.

## Results

| Cell | 3-seed mean MAPE (%) | seed std (%) | gain vs H0 (pp) | positive pairs/12 | positive seeds/3 | positive folds/4 |
|---|---:|---:|---:|---:|---:|---:|
| R0 H0D0 | 1.746469 | 0.032385 | 0 | - | - | - |
| R1 MCRM anchored | 1.749238 | 0.035635 | -0.002769 | 6/12 | 1/3 | 2/4 |

## Audit

- New fits: 12/12; reused H0 fits: 12/12.
- Every candidate random initial full-model hash matches its paired H0; the direct head uses the same seed initialization.
- MCRM is fixed at 12 epochs on source-train only; no pretraining validation selection, future SOH/EOL labels, or outer-test access.
- No encoder checkpoint, forecasting array, or model checkpoint is retained.
- Promotion gate: **FAIL**.

## Decision

R1 fails the preregistered gate and MCRM initialization is not promoted.

