# N23 Horizon Objective Audit

Protocol status: **STOP_HORIZON_OBJECTIVE_NO_DEVELOPMENT_GATE**.

## Question

Does the exact H0 direct same-battery anchored model benefit from giving later physical horizons more training weight? The outer LODO test was not accessed.

## Locked cells

| Cell | Definition | Fits | Dataset-macro MAPE | τ50 | τ100 | τ200 |
|---|---|---:|---:|---:|---:|---:|
| W0 | Reused exact T1 A1 true-anchor, equal-query masked MSE | 12 | 1.746469 | 0.516081 | 0.725071 | 1.120586 |
| W1 | Same model, linear distance weight 1→2 normalized to mean 1 | 12 | 1.744537 | 0.495734 | 0.709440 | 1.090075 |

## Paired result

- Overall gain W0−W1: **0.001932 pp**.
- Seed means: {'2024': 0.01821598096680982, '3407': -0.009478754712408, '42': -0.0029411121448944533} pp; positive seeds **1/3**.
- Fold means: {'HUST': 0.0033551069027207467, 'ISU_ILCC': -0.0122081181097801, 'MATR': 0.0032640607550299774, 'RWTH': 0.013317102598039199} pp; positive folds **3/4**.
- Horizon gains W0−W1: τ50 **0.020347 pp**, τ100 **0.015631 pp**, τ200 **0.030511 pp**.
- Mean source-domain risk standard deviation changed from **0.705109** to **0.713140** percent.

## Decision

The preregistered development gate required at least 0.02 pp mean gain, 2/3 positive seeds, 3/4 positive folds, and no more than 0.05 pp τ200 degradation. W1 reaches 3/4 positive folds and improves the mean τ200 metric, but it reaches only 1/3 positive seeds and 0.001932 pp overall gain. Therefore the horizon weighting is **not promoted to outer LODO and is not a new architecture**.

## Audit boundary

Independent artifact audit: **PASS**. Initial state hashes match W0 for all 12 pairs; all W1 fits are complete; outer test access is false; no checkpoint artifacts are retained. This supports a negative development result, not a claim that every possible objective weighting is ineffective.
