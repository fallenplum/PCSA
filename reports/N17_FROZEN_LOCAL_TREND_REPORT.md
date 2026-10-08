# N17 — Frozen H0 Local Trend Diagnostic

## Exact recovery and design

Twelve original source-internal H0 selected models were recovered in memory.
Every complete tensor-state hash exactly matches its recorded N14 selected
state, and source-validation scores reproduce. These weights stay frozen.
Twenty-four new correction fits cover four tasks and seeds 42/2024/3407.
All parameter, matching, selection, metric and locality artifact gates pass.

Both fields have exactly 225 trainable parameters, identical initialization,
zero-initialized output, new AdamW and the same stage-2 selection budget. The
generic field receives five nonzero horizon-polynomial columns. The trend
field receives three recent observable SOH statistics and two horizon columns.
The original H0 path, raw inputs, anchor and full future loss remain unchanged.
The zero-correction epoch0 is an eligible state in both cells.

The correction uses a fixed linear taper to zero at 200 future cycles,
multiplied **after** dense interpolation. Across every selected validation and
inner-domain run, the maximum prediction difference from H0 at h>=200 is
exactly zero. No model weights or dense predictions are retained.

## Results

These are unseen source-internal development scores, not the formal outer
LODO risk or ordinary source-validation risk.

| Cell | Inner unseen-domain MAPE (%) |
|---|---:|
| H0_REUSED | 3.180597 |
| L1_GENERIC_LOCAL_FIELD | 3.170647 |
| L2_TREND_LOCAL_FIELD | 3.168771 |

| Contrast | Gain (pp) | Positive pairs | Locked gate passes |
|---|---:|---:|---|
| Trend vs H0_REUSED | +0.011826 | 8/12 | False |
| Trend vs L1_GENERIC_LOCAL_FIELD | +0.001876 | 6/12 | False |

The trend field's mean improvement over H0 is only 0.011826 pp. Its increment
over the equally sized generic field is 0.001876 pp, positive in only 6/12
paired runs and two of four task means. Source-validation associations did
not become stable unseen-domain predictive utility under this isolated probe.

## Decision, advantage and risk

**STOP_LOCAL_TREND_NO_STABLE_GAIN**. Stop local trend repair. Do not tune the 200-cycle
support boundary, slope windows or field size, and do not launch an outer
sweep for this probe.

Advantage: exact original state recovery and a hard prediction-locality bound
exclude changes to H0 weights or long-horizon output as explanations. Risk:
this is a two-stage frozen diagnostic with additional validation selection;
the generic/trend contrast matches that exposure, while the reused H0 does
not acquire new trainable corrections. It is not a final end-to-end network.
Four correlated tasks and the specific small field cannot disprove every
nonlinear trend model. Confidence in this recorded gate failure is high;
confidence in a universal absence of trend information would be low.
