# N15 — Battery Risk Estimator Control

## Protocol and completeness

Twelve new fits and twelve exact N14 I0 controls cover four source-internal
unseen-domain tasks and seeds 42/2024/3407. The H0 architecture, all 807,652
parameters, initialization, source data, normalization, shuffled sample order,
AdamW, 40-epoch ceiling, patience and source-validation selection are unchanged.
Only the masked-MSE reduction changes from point mean to mean of each battery's
valid-point MSE. There is no domain-uniform sampler or extra domain weighting.

Outer target batteries remain excluded. Inner held-out source domains enter
neither training nor epoch selection, and are evaluated after the selected
state is restored. All twelve artifact checks pass, including independent
reaggregation of both validation and inner-domain metrics. No checkpoints or
dense predictions are retained.

## Results

| Estimator | Unseen source-internal MAPE (%) |
|---|---:|
| Original point-normalized H0 | 3.180597 |
| Per-battery mean MSE | 3.440892 |

Gain is H0 minus candidate; negative values mean worse prediction.

| Task | Mean gain (pp) |
|---|---:|
| outer_HUST__inner_ISU_ILCC | +0.050393 |
| outer_ISU_ILCC__inner_MATR | -0.146629 |
| outer_MATR__inner_Tongji | -0.134102 |
| outer_RWTH__inner_Stanford_2 | -0.810841 |

The candidate loses 0.260295 pp overall, improves
3/12 paired runs and 1/4
task means, and loses on every seed mean. These scores are an inner unseen-domain
screen, not the ordinary source-validation panel or formal outer LODO table.

## Decision and interpretation

**STOP_BATTERY_RISK_NO_STABLE_GAIN**. Do not tune estimator mixing coefficients or run an
outer sweep. The valid-query coefficient imbalance is a real algebraic property,
but changing it does not improve this forecasting protocol. It must not be
presented as an established cause of the model's errors.

Advantage: one changed factor, equal capacity, identical initial state and
unseen source-domain evaluation. Risk: four correlated source tasks and a
finite optimization budget; this does not rule out every possible balanced
estimator in other protocols. Confidence in the recorded screening failure
is high. No new final architecture is established by this experiment.
