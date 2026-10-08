# N13A — Trend Feature Attribution

## Question

N13 passed a matched screening gate. N13A asks whether its observable SOH trend gain is carried by the medium window, the recent window, or only their combination.

## Locked protocol

R3 and R4 retain the exact N13/H0 GlobalConv + four-layer Transformer + masked mean + direct anchored head, 807,877 total parameters, zero-initialized correction output, AdamW, 40 epochs, source-validation selection, four development folds (HUST, ISU_ILCC, RWTH, MATR), and seeds 42/2024/3407. The outer test split was never indexed.

- **R3 SLOPE50_ONLY**: activate only the 50-cycle SOH slope.
- **R4 SLOPE50_PLUS_RECENT**: activate the 50-cycle and recent 20-cycle SOH slopes.
- The previously completed N13 R2 result supplies the full three-channel reference; it was not retrained here.

## Results

| Cell | Mean validation MAPE (%) | Gain vs H0 (pp) | Positive pairs | Positive fold means | Positive seed means |
|---|---:|---:|---:|---:|---:|
| H0 direct anchor | 1.746469 | — | — | — | — |
| R3 50-cycle only | 1.740317 | +0.006152 | 9/12 | 3/4 | 1/3 |
| R4 50-cycle + recent | 1.701450 | +0.045019 | 11/12 | 4/4 | 3/3 |
| N13 R2 full (reused) | 1.689896 | +0.056573 | 11/12 | 4/4 | 3/3 |

R4 is +0.038867 pp better than R3 on the four-fold/three-seed mean. The result supports the recent-plus-medium trend representation; the slope-change channel remains a plausible incremental component and will be evaluated only through the locked outer test of the already selected full N13 cell.

## Decision

N13A is complete. Select the full N13 trend-conditioned cell for the one-shot outer LODO evaluation. R3 is not promoted as a standalone feature set. No broad architecture search is justified before outer evaluation.

## Evidence boundaries

These are development-fold validation results. They establish feature attribution under matched capacity, not generalization to the held-out ten-dataset LODO test. Outer test labels remain sealed until the architecture lock and are accessed only by the next runner after source-validation selection.
