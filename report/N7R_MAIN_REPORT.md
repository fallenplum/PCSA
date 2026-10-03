# N7R MCRM Restart Confirmation — Superseded

## Audit correction

The original N7R run selected the MCRM pretraining checkpoint using the same source-validation split later used for supervised checkpoint selection and evaluation. This created a validation-exposure confound:

- B0: supervised source-validation selection + restart source-validation selection = 2 exposures.
- Original B1: MCRM source-validation selection + supervised selection + restart selection = 3 exposures.

This was not future-SOH/EOL label leakage, but it was not a strict optimization-matched comparison. The original result is retained as historical evidence only and is **not inference-eligible**.

| Stage | Mean dataset-macro MAPE (%) |
|---|---:|
| A0_RANDOM_SUPERVISED | 1.827311 |
| A1_MCRM_SUPERVISED | 1.800824 |
| B0_RANDOM_RESTART | 1.685114 |
| Original B1 with pretraining validation selection | 1.629973 |

The repaired protocol is N7RR. It reuses the fixed 12-epoch, source-train-only MCRM encoder from N7 and performs exactly two supervised source-validation selections in B1. See [N7RR_MAIN_REPORT.md](N7RR_MAIN_REPORT.md).

Status: **SUPERSEDED_CONFOUNDED_BY_PRETRAINING_VALIDATION_SELECTION**
