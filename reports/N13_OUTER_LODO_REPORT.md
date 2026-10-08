# N13 — Outer LODO Confirmation

## Protocol and completeness

The protocol was committed before evaluation. Both cells use K=100, the exact
RAW+SOH GlobalConv/four-layer Transformer/masked-mean/direct anchored head,
AdamW, 40 epochs, patience 10 and seeds 42/2024/3407 in all ten lithium outer
LODO folds. SATF adds the locked 225-parameter trend correction; its last
layer starts at zero. Source-validation selects the checkpoint. Target test
rows are evaluated after selection and never enter training or selection.

All **60/60 fits** are complete. The artifact audit verifies all paired core
initial hashes, zero-start differences (all zero), lock hashes, selected-state
hashes and required validation/test artifacts. No checkpoint is retained.
The audit checks recorded artifacts; it does not constitute a separate test
evaluation or prove every runtime data access from a sandbox trace.

## Formal outer results

The unit of aggregation is a battery's seed-averaged MAPE, followed by an
equal-dataset average. Lower is better.

| Model | Outer MAPE (%) | Gain over H0 (pp) |
|---|---:|---:|
| H0 direct anchored | 2.763750 | — |
| SATF trend correction | 2.879594 | -0.115844 |

The paired dataset bootstrap 95% interval for the gain is
[-0.484891, +0.120822] pp.
SATF improves 6/10 datasets, but the macro mean worsens. The number of
datasets is small; this interval is descriptive and is not proof of a
population-level benefit or harm.

| Held-out dataset | H0 − SATF MAPE (pp) |
|---|---:|
| CALCE | +0.166613 |
| HUST | -1.652477 |
| ISU_ILCC | -0.265379 |
| MATR | +0.042415 |
| MICH | -0.027640 |
| RWTH | -0.046342 |
| SNL | +0.243979 |
| Stanford_2 | +0.193924 |
| Tongji | +0.074928 |
| UL_PUR | +0.111541 |

## Development-to-outer discrepancy

N13's development result was +0.056573 pp over H0, positive in all four fold
means and all three seed means. Those were **source-validation** results,
not held-out target-domain performance. The formal outer result is
−0.115844 pp; HUST alone loses 1.652477 pp. Source-validation improvement
therefore does not establish domain generalization of the correction.

## Decision, advantage and risk

**SATF fails the pre-registered outer mean-gain gate and is not promoted.**
Its useful evidence is a small, matched development gain and improvement on
six outer datasets. Its decisive risk is severe HUST harm and a development
selection criterion that did not predict target generalization. Confidence
in this recorded negative promotion decision is high; confidence in the
causal reason for the failure remains low until diagnostics are complete.

The next work is an explicitly post-hoc audit of per-battery errors, slope
support and source-validation/target disagreement. Existing target metrics
will not be used to fit or tune a corrective model. A final innovative
architecture and superiority over all six baselines have not been established.
