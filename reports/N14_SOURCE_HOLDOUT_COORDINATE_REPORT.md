# N14 — Source-Holdout Input Coordinate Audit

## Design and completeness

All 36 fits are complete: three input-coordinate cells, four source-internal
holdout tasks and seeds 42/2024/3407. The GlobalConv, four-layer Transformer,
masked mean, direct anchored head, all 807,652 parameters, initialization,
source normalization, data order, optimizer and epoch-selection metric match.
Only the SOH input-coordinate transform changes. Raw V/I/Q stays unchanged.

Each task removes its outer target completely, then holds out a second
dataset from the remaining sources. This inner domain is absent from both
training and epoch selection; it is evaluated after restoration of the
source-validation-selected state. No checkpoints or dense predictions are
saved. All recorded matching, selection and data-boundary gates pass.

## Results

These are **unseen source-internal development risks**, not the formal outer
N13 scores or the earlier ordinary source-validation panel. Cross-protocol
ranking of these absolute numbers is invalid.

| Cell | Inner unseen-domain MAPE (%) | Seen-source validation MAPE (%) |
|---|---:|---:|
| I0_ABSOLUTE_PREFIX | 3.180597 | 1.690791 |
| I1_MEAN_CENTERED_PREFIX | 3.269520 | 1.719336 |
| I2_STATE_CENTERED_PREFIX | 3.208915 | 1.715749 |

- Mean-centered input loses 0.088923 pp versus H0: 5/12 positive pairs,
  1/4 positive task means and 1/3 positive seed means.
- Latest-state-centered input loses 0.028317 pp: 7/12 positive pairs,
  2/4 positive task means and 1/3 positive seed means.
- Latest-state centering beats mean centering by 0.060606 pp in 10/12 pairs,
  but neither beats the unchanged H0 under the promotion gate.

## Sensitivity is not predictive utility

For source-validation counterfactual SOH-only shifts of ±0.05 and ±0.10 real
SOH (raw V/I/Q held fixed), the selected H0 mean residual drift is 2.067187
SOH percentage points across runs and shifts. Both centered variants eliminate
this artificial SOH-channel translation sensitivity numerically. Nonetheless,
forecasting risk does not improve. Insensitivity to this coordinate operation
is therefore not enough to justify removing the absolute-state channel.

This diagnostic is not a physical capacity or chemistry intervention. It
does not imply that true SOH is an arbitrary gauge, or establish invariance
to raw-curve changes.

## Decision, advantage and risk

**STOP_INPUT_COORDINATE_NO_STABLE_GAIN**. No outer centering sweep follows this failed screen.
The advantage of the experiment is clean attribution with real unseen source
domains and equal capacity. Its limitations are only four inner tasks,
correlated source pools and removal of potentially useful absolute state.
Confidence in the recorded gate failure is high; confidence in the causal
explanation for every target-domain failure remains limited.

N15 tests a separate, source-only risk-estimator mismatch under the original
absolute input, with twelve exact reused H0 controls. Input centering is not
promoted as the final architecture or a standalone novelty claim.
