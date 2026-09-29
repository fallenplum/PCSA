# PCSA Population Prior R3: Final Audit Report

## Status

- P1 specificity controls: COMPLETE, 30/30 cells, 0 failures
- Outer test: sealed
- Scope: CALCE/MICH development validation, K=100
- Reference: NoExplicitODS-Ref
- Gate A: FAIL
- Gate B: FAIL
- P2 and later expansion: STOPPED by protocol

This report does not claim a confirmed Population Degradation Prior mechanism.

## P1 results

Effect is defined as control MAPE minus ADM MAPE. Positive values favor the aligned dynamic mean prior (ADM).

| Comparison | Mean effect (pp) | SD (pp) | CALCE mean | MICH mean | Positive cells |
|---|---:|---:|---:|---:|---:|
| ZERO - ADM | -0.03916094 | 0.03689577 | -0.03340317 | -0.04491871 | 1/6 |
| GLOBAL - ADM | -0.04777695 | 0.09586468 | -0.05534622 | -0.04020768 | 2/6 |
| PERM - ADM | -0.05063838 | 0.07665379 | -0.07306158 | -0.02821517 | 1/6 |
| FROZEN - ADM | -0.02921266 | 0.04020742 | -0.03421978 | -0.02420553 | 1/6 |

## Gate decisions

Gate A requires ZERO - ADM mean effect > +0.03 pp, at least 5/6 positive cells, and the fold-level seed conditions. The observed mean is -0.03916094 pp with 1/6 positive cells, so Gate A fails.

Gate B requires ADM to beat GLOBAL or PERM with mean effect > +0.03 pp, at least 4/6 positive cells, and fold consistency. Both comparisons have negative means and fail the positive-cell requirement, so Gate B fails.

## Claim boundary

Within the P1 development validation scope, the aligned dynamic mean prior shows no stable gain over ZERO, GLOBAL, or time-permuted controls. The result does not support calling population prior a confirmed mechanism and does not authorize P2, P3, P4/P5, or architecture lock.

Outer-test labels remain sealed. No Li outer, Na-ion, or Zn-ion test claim is produced.

## Traceability

- configs/PCSA_POPULATION_PRIOR_HYPOTHESIS_LOCK_R3.json
- configs/pcsa_population_prior_specificity_r3.json
- results/pcsa_population_prior_specificity_r3/RUN_STATUS.json
- results/pcsa_population_prior_specificity_r3/P1_ANALYSIS.json
- results/pcsa_population_prior_specificity_r3/per_cell_k100.csv
