# PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1

- status: **COMPLETE**
- fits: 30 (10 folds × 3 downstream seeds)
- original outer test checkpoint selection: completed after each validation lock
- metric repair: post-hoc inference from the same sealed checkpoints; no retraining or reselection
- feature source: original frozen Moirai, Battery-adapter/LoRA OFF
- repair: inference-only metric recomputation; no model retraining or checkpoint reselection

## Locked primary metric

Per held-out battery, compute MAPE on the future SOH trajectory slice `[100:eol)` after the first 100 observed cycles. Average the three downstream seeds for each battery, average batteries within each held-out dataset, then give the 10 datasets equal weight.

## Corrected result

| Metric | Value |
|---|---:|
| Dataset-macro K=100 per-battery MAPE (%) | 3.430013 |
| Seed std of dataset-macro MAPE (pp) | 0.261644 |
| Cell macro per-battery K=100 MAPE (%) | 3.430013 |
| Cell macro point-weighted K=100 diagnostic (%) | 3.987250 |

The point-weighted cell value is retained only as a diagnostic. It is not the paper comparison metric and must not be compared with CPMPL's battery-macro result.

## Dataset means

| Dataset | Held-out batteries | Seed-averaged K=100 MAPE (%) |
|---|---:|---:|
| CALCE | 5 | 3.266734 |
| HUST | 44 | 7.558763 |
| ISU_ILCC | 142 | 5.845229 |
| MATR | 103 | 2.452347 |
| MICH | 30 | 2.482658 |
| RWTH | 48 | 1.328476 |
| SNL | 32 | 3.758356 |
| Stanford_2 | 101 | 4.916938 |
| Tongji | 69 | 1.830562 |
| UL_PUR | 2 | 0.860069 |

## Seed means

| Seed | Dataset-macro K=100 MAPE (%) |
|---:|---:|
| 42 | 3.570971 |
| 2024 | 3.655819 |
| 3407 | 3.063249 |

All corrected per-cell files retain the original feature and checkpoint hashes. The raw feature caches, checkpoints, and training logs are external to this audit bundle.
