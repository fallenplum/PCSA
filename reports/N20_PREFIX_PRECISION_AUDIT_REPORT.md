# N20 — Source-Train Prefix Precision and Reconstruction Audit

## Scope and rationale

Twenty-three deterministic source-train batteries from eight source domains
of outer-HUST/inner-ISU development task. No forecasting training, future SOH,
EOL, source-validation or held-out-domain feature statistics are used.
Only raw cycles 1–100 enter the fixed existing SOC-aligned curve routine.
A sentinel after cycle100 addresses its length check without passing cycle101.
Raw files have recorded content hashes. Reconstructed arrays are not retained.

The canonical curve cache is float16; [NumPy](https://numpy.org/doc/stable/user/basics.types.html)
documents its 10-bit mantissa. Local CUDA observation also gives float16
outputs at both cycle-encoder convolutions: True.
This is consistent with the [official PyTorch autocast reference](https://github.com/pytorch/pytorch/blob/main/docs/source/amp.md).
It does not show that storage or AMP causes any forecasting error.

[Severson et al.](https://doi.org/10.1038/s41560-019-0356-8) provide primary evidence
that early discharge-curve differences can predict cycle life in their LFP
setting. Their task is not this zero-shot full-trajectory benchmark; that
paper supplies a reason to inspect fine differences, not a gain guarantee.

## Recorded numerical diagnostic

These are reconstructed float32 versus its float16 round trip, not a
forecasting score. Relative RMS is difference-rounding RMS divided by
float32 cross-cycle difference RMS. Medians pool the sampled batteries;
full domain results remain in CSV. Current is C-rate; capacity is Ah.

| Channel | Difference | Median relative RMS error | Median nonzero differences erased (%) |
|---|---|---:|---:|
| voltage | lag1 | 0.260151 | 79.291 |
| voltage | lag5 | 0.236992 | 63.561 |
| voltage | lag20 | 0.153425 | 42.275 |
| voltage | cycle100_minus_cycle10 | 0.061426 | 22.819 |
| current | lag1 | 0.076323 | 66.721 |
| current | lag5 | 0.056497 | 64.160 |
| current | lag20 | 0.021555 | 62.930 |
| current | cycle100_minus_cycle10 | 0.016801 | 62.348 |
| capacity | lag1 | 0.158568 | 23.439 |
| capacity | lag5 | 0.076283 | 3.670 |
| capacity | lag20 | 0.028277 | 0.814 |
| capacity | cycle100_minus_cycle10 | 0.011070 | 0.000 |

Voltage lag1 exceeds the prelocked 0.2 relative-error threshold in
56.5217% of batteries (required 60%) and 5 domains
(required 3). The numerical follow-up gate therefore passes: **False**.
No matched precision training or precision-specific module is authorized by
this result.

## Raw-to-canonical reproduction boundary

The prelocked 99.9% pixel equality gate passes in 18/23 batteries.
Below-gate cases are:

| Battery | Exact equality (%) | RMS mismatch across V/I/Q | Max absolute mismatch |
|---|---:|---:|---:|
| MATR_b4c7.pkl | 99.6778 | 5.475092e-05 | 0.00390625 |
| SNL_18650_LFP_25C_0-100_0.5-3C_a.pkl | 75.2444 | 0.008729662 | 0.1171875 |
| Tongji1_CY35-05_1--1.pkl | 99.8511 | 8.217328e-06 | 0.0009765625 |
| Tongji2_CY25-05_1--8.pkl | 99.8489 | 1.336869e-05 | 0.001953125 |
| Tongji3_CY25-05_2--3.pkl | 99.8233 | 1.491346e-05 | 0.001953125 |

The combined-channel RMS is a provenance diagnostic mixing three units;
it is not a physical error measure or a threshold for forecasting quality.
Until these differences are localized, precision alone cannot explain the
canonical data. The canonical corpus and every historical result remain
unchanged. A separate read-only provenance follow-up is required before any
proposed replacement of inputs.

## Decision and confidence

**REPAIR_RAW_TO_CANONICAL_PROVENANCE_FIRST**. Artifact reaggregation passes. Stop precision-specific
architecture development because the numerical gate also fails. Investigate
the reconstruction mismatch separately without training or changing data.

Advantage: directly separates archival rounding from preprocessing drift
and protects existing experiments from an unnoticed input-protocol change.
Risk: only 23 source-train cells, no independent physical measurement ground
truth, and reconstruction differences prevent a precision-only attribution.
Confidence is high in the recorded numerical diagnostic and low in any
claim that it identifies the forecasting bottleneck. No final innovative
architecture has been established.
