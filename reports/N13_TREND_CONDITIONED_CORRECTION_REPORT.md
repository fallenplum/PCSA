# N13 — Trend-Conditioned Anchored Correction Screening

## 1. Question

The locked H0 direct anchored forecaster has a reproducible residual pattern:
within each source dataset, recent SOH slope is associated with short-horizon
error. N13 tests whether exposing this observable trend to a tiny
horizon-conditioned correction field improves H0, beyond a same-capacity
generic correction control.

## 2. Matched protocol

Both candidates use the exact H0 GlobalConv + four-layer Transformer + masked
mean + direct head, the same true same-battery SOH100 anchor, AdamW settings,
data order, 40-epoch budget, source-validation selection and four development
folds (HUST, ISU_ILCC, RWTH, MATR) with seeds 42/2024/3407. The correction
last layer is zero initialized, so the initial output is exactly H0. The
outer-test split is never indexed and no checkpoint or prediction array is
retained.

- **R1_GENERIC_CORRECTION**: same 5-input, 32-hidden-unit query field, with
  the three slope inputs fixed to zero.
- **R2_TREND_CONDITIONED**: same field and parameter count, using the recent
  20-cycle slope, 50-cycle slope and slope change, plus normalized horizon.

Both cells have 807,877 parameters; H0 has 807,652.

## 3. Results

| Cell | Mean validation MAPE (%) | Gain vs H0 (pp) | Positive fold means | Positive seed means | Positive pairs |
|---|---:|---:|---:|---:|---:|
| H0 direct anchor | 1.746469 | — | — | — | — |
| R1 generic correction | 1.714788 | +0.031681 | 4/4 | 2/3 | 11/12 |
| **R2 trend-conditioned** | **1.689896** | **+0.056573** | **4/4** | **3/3** | **11/12** |

R2 versus R1 is +0.024892 pp, positive in 10/12 fold-seed pairs, in all four
fold means, and in two of three seed means. Every run passed the H0 core
initial-hash and zero-start gates (maximum difference 0).

## 4. Decision

N13 passes its screening gate and is promoted as a candidate module. The
supported interpretation is narrow: a small query-conditioned correction that
receives observable prefix trend statistics has independent development-fold
value beyond a matched correction capacity. This is not yet an outer-test
result, a physical knee detector, or proof that a linear slope is the only
useful trend representation.

## 5. Risks and next gate

The generic control also improves H0, so optimization/capacity effects remain
material. R2's paired advantage is positive but modest and one seed is not
positive in the R2-versus-R1 contrast. The next gate is a pre-registered
feature ablation (slope-only versus slope-plus-curvature under the same field)
followed by the locked outer 10-fold × 3-seed evaluation of the selected
architecture. No further broad architecture search is justified before those
two checks.
