# N5 Main Report

## Decision

Final status: **N5_INVALID_PROTOCOL**

The locked target extraction contract cannot supply a nonempty complete-anchor matrix. No PCA, SVD, prototype, coefficient, or ridge geometry object was fitted.

## Fold counts

| Fold | Train | Validation | Complete train | Complete validation | Excluded train | Excluded validation |
|---|---:|---:|---:|---:|---:|---:|
| HUST | 480 | 52 | 0 | 0 | 480 | 52 |
| ISU_ILCC | 392 | 42 | 0 | 0 | 392 | 42 |
| RWTH | 477 | 51 | 0 | 0 | 477 | 51 |
| MATR | 427 | 46 | 0 | 0 | 427 | 46 |

## Required answers

1. Complete 128-anchor trajectories: zero in all four folds. Source train/validation rows are HUST=480/52, ISU_ILCC=392/42, RWTH=477/51, MATR=427/46.
2. Absolute SOH low-rank status: not estimable under the locked complete-anchor rule.
3. Shape-only low-rank status: not estimable.
4. First-difference geometry: not estimable.
5. Smallest rank at <=0.50% oracle ABS MAPE: undefined because no train-fitted PCA basis exists.
6. >=3/4 fold condition: not testable.
7. Effective rank and participation ratio: not computed.
8. k=8/k=16 validation coverage: not computed; validation masks were used for coverage audit only.
9. Prototype coverage <=1.00%: not tested; source-train prototype matrix is empty.
10. Prototype collapse: not applicable.
11. Shared versus dataset-specific geometry: not estimable.
12. Poorly covered datasets: all validation rows fail the complete 128-anchor requirement.
13. Train/validation coefficient distributions: not computed.
14. History-to-coefficient probe: NOT_RUN_PROTOCOL_BOUNDARY.
15. Low-rank prior decoder: not justified.
16. Prototype-memory decoder: not justified.
17. Shared/domain-conditioned prior: defer until target contract is repaired.
18. Oracle-only claims: anchor coverage is descriptive; no oracle reconstruction was produced.
19. Predictive claims: none are supported by N5.
20. N6: repair the target anchor contract first, then rerun N5 before any prior decoder experiment.

## Data separation

Validation targets were not used for fitting. No target imputation was performed. The outer test was not accessed.

## Status

N5_INVALID_PROTOCOL
