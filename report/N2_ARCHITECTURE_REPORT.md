# N2 Architecture Screening Report

## Protocol

This is a single-seed (`2024`) source-validation screen on HUST, ISU_ILCC, RWTH, and MATR. The outer test remains sealed. C0 reuses the completed N1A-V4 result because its source corpus, split, configuration, evaluator, and direct decoder contract are identical. C1, C2R, C2, and C3 train for the locked N1A budget (AdamW, learning rate `3e-4`, weight decay `1e-4`, 40 epochs, patience 10, batch size 32).

The legal input is normalized RAW voltage/current/capacity, the normalized within-cycle coordinate, and observed SOH history. CE/EE are excluded. Only the per-cycle curve encoder changes; the four-layer history Transformer, direct pooled-history 128-anchor head, normalization, loss, and evaluator remain fixed.

## Development results

| Candidate | Mean macro MAPE (%) | Gain versus previous (pp) | Positive folds | Active parameters |
|---|---:|---:|---:|---:|
| N2-C0_BASE | 1.827311 | reference | — | 690,784 |
| N2-C1_LEPE | 1.883699 | -0.056388 vs C0 | 2/4 | 708,480 |
| N2-C2R_DUALABS | 1.840164 | — | — | 700,288 |
| N2-C2_ADME | 1.820354 | +0.063345 vs C1 | 2/4 | 700,288 |
| N2-C3_AMF | 1.799754 | +0.020600 vs C2 | 3/4 | 712,768 |

The C2 deformation contrast against the mandatory parameter control is `+0.019810 pp` with only `1/4` positive folds. This does not pass the deformation gate. C3 versus C2 is `+0.020600 pp` with `3/4` positive folds and passes the preregistered adaptive-fusion gate.

## Horizon and strata diagnostics

Across the recorded checkpoints 150, 200, 300, 500, 1000, 2000, and 4000, mean MAPE is 1.76636% for C0 and 1.72250% for C3. The saved `per_horizon.csv` contains every valid cycle from 100 to 4999. The saved error strata use early SOH slope and normalized RAW deformation only as post-hoc diagnostics. C3 has lower mean MAPE in the high-deformation stratum (1.50109% versus C0 1.58535%) and in the low early-slope stratum (1.23398% versus 1.26989%). These are descriptive and are not model-selection inputs.

Source-train-only latent probes were fit after training and evaluated on source validation. For C3, mean validation R2 is `0.9903` for q_K, `0.9390` for early SOH slope, and `0.7984` for EOL index. Future-trajectory PCA PC1 is unstable (mean R2 `-18.0373`), so no future-geometry interpretation is made.

## Efficiency and validity

C3 has 712,768 active parameters, a mean wall time of approximately 26.9 seconds per fold, and a peak validation VRAM of 618 MiB in this run. P0 passed all legal-prefix, delta-reference, coordinate, shape, finite-forward, AMP, decoder-inheritance, and no-outer-test checks. All 16 result manifests are complete or explicitly reused from N1A.

## Claim boundary

The evidence supports an adaptive absolute/deformation representation as the smallest candidate passing the preregistered C3 gate in this single-seed screen. It does not establish a specific electrochemical mechanism. Multi-seed confirmation and formal outer-test evaluation remain deferred.
