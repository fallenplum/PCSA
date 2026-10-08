# N18 — Causal State-Transition Token Attribution

## Design and completeness

Twenty-four new fits and twelve exact reused N14 H0 controls cover four unseen
source-internal domain tasks with seeds 42/2024/3407. All cells keep the same
807,652 parameters, initial tensors, raw curves, absolute SOH channel, history
Transformer, direct anchored head, optimizer, sample order, future loss and
selection metric. Only two previously zero physical input slots change.

S1 activates them using source-standardized SOH squared/cubed. S2 activates
them using signed backward per-cycle SOH rates over fixed 5- and 20-cycle
lags. Thus S1 controls nonlinear state feature expansion at equal active slot
count. Neither model gets extra observations or metadata. Feature values at
cycle k use only cycles up to k. The synthetic causality check and all artifact
gates pass. No weights or dense predictions remain.

The unchanged N16 fitting function is explicitly reused, with its source hash
recorded as a dependency. Its console prefix remains N16; run manifests, lock
hashes and cell names explicitly identify this N18 protocol.

## Results

The following numbers are unseen source-internal development MAPE; they are
not the formal outer LODO scores or ordinary seen-source validation scores.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
| S0_H0_REUSED | 3.180597 |
| S1_STATE_POLYNOMIAL_CONTROL | 3.142352 |
| S2_STATE_TRANSITION_TOKENS | 3.256709 |

| Contrast | Gain (pp) | Positive pairs | Locked gate passes |
|---|---:|---:|---|
| S1_STATE_POLYNOMIAL_CONTROL vs S0_H0_REUSED | +0.038246 | 8/12 | False |
| S2_STATE_TRANSITION_TOKENS vs S0_H0_REUSED | -0.076112 | 3/12 | False |
| S2_STATE_TRANSITION_TOKENS vs S1_STATE_POLYNOMIAL_CONTROL | -0.114358 | 6/12 | False |

## Decision, advantage and risk

**STOP_STATE_TRANSITION_INPUT_NO_STABLE_GAIN**. S2 must beat both H0 and S1 under all prespecified
mean, task, seed, pair and worst-task gates. A failed screen stops lag/scale
tuning and does not trigger an outer sweep.

Advantage: same input information and parameter count, causal within-prefix
features and an active nonlinear-state control. Risk: measurement noise can
be amplified in rates, source rate distributions can differ, and four inner
tasks provide limited coverage. Even a positive input screen would not alone
justify a final innovative network; a learned transition module and further
attribution would still be required. Confidence in the recorded audit is high.
