# N7R MCRM Optimization-Matched Confirmation

| Stage | Mean dataset-macro MAPE (%) | Relative to B0 |
|---|---:|---:|
| A0_RANDOM_SUPERVISED | 1.827311 | -8.4384% |
| A1_MCRM_SUPERVISED | 1.800824 | -6.8666% |
| B0_RANDOM_RESTART | 1.685114 | +0.0000% |
| restart_ft | 1.629973 | +3.2723% |

Status: **N7R_MCRM_RESTART_SUPPORTED**

B1 starts from the source-validation-selected MCRM encoder, runs direct supervised fine-tuning, then uses a fresh AdamW matched restart with the same learning rate, 40-epoch budget, patience, train order, and source-validation selection as B0.

This is a single-seed development-fold confirmation; multi-seed and outer-test evaluation remain deferred.
