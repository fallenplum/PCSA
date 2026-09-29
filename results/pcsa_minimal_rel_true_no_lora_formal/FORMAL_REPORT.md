# PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1

- status: **COMPLETE**
- outer test: evaluated once after a validation lock for each cell
- folds: 10 Li-ion verified datasets
- downstream seeds: 42, 2024, 3407
- feature source: original frozen Moirai, Battery-adapter/LoRA OFF
- feature cache root: `D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\artifacts\no_lora\seed42`
- primary metric: point-weighted MAPE over valid future SOH points from the K=100 prefix; the reported cell macro gives equal weight to the 30 fold-by-seed cells

## Macro outer-test results

| Metric | Value |
|---|---:|
| Cell macro K=100 MAPE (%) | 3.987238 |
| Cell std K=100 MAPE (pp) | 2.659008 |
| Cell macro all-future MAPE (%) | 4.172223 |
| Completed cells | 30/30 |

## Fold macro K=100 MAPE

| Fold | Seed macro MAPE (%) | Seed std (pp) |
|---|---:|---:|
| CALCE | 3.110648 | 0.229377 |
| HUST | 7.754057 | 0.682713 |
| ISU_ILCC | 7.119927 | 1.115637 |
| MATR | 2.256598 | 0.063426 |
| MICH | 2.461410 | 0.190655 |
| RWTH | 1.305693 | 0.194334 |
| SNL | 7.707560 | 1.191750 |
| Stanford_2 | 5.192909 | 1.000580 |
| Tongji | 1.890738 | 0.964483 |
| UL_PUR | 1.072837 | 0.203900 |

The three downstream seeds quantify uncertainty in the minimal head training while the No-LoRA Moirai representation remains fixed at feature-cache seed 42.
The outer-test labels were not used for checkpoint selection; each cell has a `VALIDATION_LOCK.json` written before `outer_test_metrics.json`.
