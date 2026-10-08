# N19 — Observed Cycle Duration and Temporal Correspondence

## Design

Thirty-six new fits and twelve reused N14 H0 controls cover four unseen
source-internal development domains with seeds 42/2024/3407. All models have
807,652 parameters, identical initial tensors, the same RAW+SOH curves,
Transformer, direct anchored head, sample order, AdamW, original masked loss
and source-validation selection. Only previously zero physical input slot 1
changes. Slot 2 remains zero.

T1 receives source-standardized log1p observed cycle duration in seconds.
T2 receives log1p(duration / the same battery's first-100-cycle median).
T3 permutes the T2 values within the same battery using a deterministic local
RNG; its full within-battery marginal and source standardizer are unchanged.
All statistics use source-train batteries only. The median uses an already
observed K=100 prefix and makes no claim of per-token causality for an anytime
task. This is a K=100 experiment.

The feature-only package stores first-100-cycle summaries, not future values.
Its exact hash is locked. Raw prefix extraction inspected the input
availability of all canonical batteries; N19 training and normalization do
not use outer batteries or inner-domain labels. Temperature is excluded.
Observed per-cycle duration is not full calendar age and does not include
unrecorded inter-cycle downtime.

## Audit

All 36 initialization, IDs, original normalization, independently recomputed
source-only duration statistics, feature marginal, epoch selection and
per-battery metric reaggregation gates pass. No weights, smoke outputs or
dense prediction arrays are retained. The initial aggregation gate bug was
fixed before any formal fit; the corrected configuration and complete runner
were committed and pushed before training.

## Results

These are unseen source-internal development MAPE scores. They are not formal
outer LODO or seen-source validation scores and must not be ranked against
results from those protocols.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
| T0_H0_REUSED | 3.180597 |
| T1_ABSOLUTE_LOG_DURATION | 3.131321 |
| T2_RELATIVE_LOG_DURATION | 3.211719 |
| T3_SHUFFLED_RELATIVE_CONTROL | 3.101587 |

Positive gain means the candidate improves on its stated control.

| Contrast | Gain (pp) | Positive pairs | Locked gate |
|---|---:|---:|---|
| T1_ABSOLUTE_LOG_DURATION vs T0_H0_REUSED | +0.049276 | 8/12 | False |
| T2_RELATIVE_LOG_DURATION vs T0_H0_REUSED | -0.031122 | 4/12 | False |
| T3_SHUFFLED_RELATIVE_CONTROL vs T0_H0_REUSED | +0.079010 | 5/12 | False |
| T2_RELATIVE_LOG_DURATION vs T1_ABSOLUTE_LOG_DURATION | -0.080399 | 5/12 | False |
| T2_RELATIVE_LOG_DURATION vs T3_SHUFFLED_RELATIVE_CONTROL | -0.110132 | 6/12 | False |

## Decision, advantage and risk

**STOP_ELAPSED_TIME_COORDINATE_NO_STABLE_GAIN**. T2 must pass the locked gate versus both H0 and T3;
T1 alone cannot promote a duration-conditioned dynamics module. Failure stops
duration-coordinate tuning and does not trigger an outer experiment.

Advantage: directly observed, universally available time information with
matched parameter count and a preserved-marginal control. Risk: duration can
identify acquisition protocols, a measured cycle can include different phases
across datasets, and a finite four-task screen cannot prove time information
useless for every possible model. Confidence in this completed experiment is
high; no innovative final architecture is established by an input screen.
