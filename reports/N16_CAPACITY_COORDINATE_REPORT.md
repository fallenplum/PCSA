# N16 — Capacity Coordinate and Specification Control

## Design

The completed 2x2 screen reuses twelve exact N14 Q0/H0 fits and adds 36 fits:
Q1 = Q/nominal capacity without explicit size metadata; Q2 = raw Q plus size
metadata; Q3 = Q/nominal capacity plus size metadata. Four source-internal
unseen-domain tasks and seeds 42/2024/3407 use all 807,652 unchanged model
parameters, original loss, data order, AdamW and 40-epoch/patience-10 selection.
The existing zero physical-feature slot receives source-standardized log
nominal capacity in Q2/Q3. This adds specification access, not parameters.
The Q3/Q2 comparison controls for this access.

All source statistics use source-train batteries only. Each outer target is
removed; inner domains enter neither training nor epoch selection. Every
recorded initialization/data/statistics/selection gate passes, and per-battery
metric reaggregation passes. No checkpoints or dense prediction arrays remain.

## Input semantics and prior art

Canonical current was already divided by nominal capacity; it is not divided
again. Canonical Q retains Ah scaling. Prefix Q peaks and nominal sizes differ
substantially across source datasets. Q/nominal is not full SOH in partial
curve windows, especially RWTH and ISU. The fourth coordinate is kept unchanged
and is not relabeled measured SOC.

Nominal-capacity normalization is established preprocessing, including
[Lu et al., Nature Communications 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10183024/).
That work studies cross-domain SOH estimation with unlabeled target samples;
it does not establish gains in this zero-shot full-trajectory LODO protocol.
This experiment therefore cannot establish a standalone architecture novelty.

## Results

Scores are source-internal unseen-domain development MAPE, not formal outer
LODO or ordinary source-validation MAPE.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
| Q0_RAW_REUSED | 3.180597 |
| Q1_NOMINAL_NORMALIZED | 3.232657 |
| Q2_RAW_WITH_NOMINAL | 3.190104 |
| Q3_NORMALIZED_WITH_NOMINAL | 3.295608 |

Positive gain means the candidate improves on its stated control.

| Matched contrast | Gain (pp) | Positive pairs | Locked gate passes |
|---|---:|---:|---|
| Q1_NOMINAL_NORMALIZED vs Q0_RAW_REUSED | -0.052060 | 8/12 | False |
| Q2_RAW_WITH_NOMINAL vs Q0_RAW_REUSED | -0.009507 | 5/12 | False |
| Q3_NORMALIZED_WITH_NOMINAL vs Q0_RAW_REUSED | -0.115011 | 6/12 | False |
| Q3_NORMALIZED_WITH_NOMINAL vs Q2_RAW_WITH_NOMINAL | -0.105504 | 6/12 | False |
| Q3_NORMALIZED_WITH_NOMINAL vs Q1_NOMINAL_NORMALIZED | -0.062951 | 6/12 | False |

## Decision, advantage and risk

**STOP_CAPACITY_COORDINATE_NO_STABLE_GAIN**. Promotion requires Q1 versus Q0, or Q3 versus both
Q0 and Q2, to pass the prespecified mean/pair/task/seed/worst-task thresholds.
No denominator or metadata mixing-coefficient tuning follows a failed gate.

Advantage: the factorial controls separate scale transformation from explicit
specification access at equal parameter count. Risk: metadata can encode
dataset identity, and normalization can remove useful size context; four
development tasks cannot establish universal transfer. Confidence in the
completed artifact audit is high. A passing input screen alone would still
not establish the final innovative end-to-end network.
