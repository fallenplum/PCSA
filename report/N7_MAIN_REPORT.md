# N7 Battery-Specific Self-Supervised Pretraining Audit

Final direct forecasting graph: N1-C0 GlobalConv + Transformer with the locked N1A-V4_SOH_RAW input contract.

| Objective | Initialization | Mean dataset-macro MAPE (%) | Relative reduction vs P0 |
|---|---|---:|---:|
| MCRM | P0_RANDOM | 1.827311 | +0.0000% |
| MCRM | PRETRAINED | 1.800824 | +1.4495% |
| TFBP | P0_RANDOM | 1.827311 | +0.0000% |
| TFBP | PRETRAINED | 1.867215 | -2.1838% |

Status: **N7_OBJECTIVE_DEPENDENT**

Pretraining uses source-train batteries only and does not use future SOH, lifetime, EOL, or trajectory labels. P0 and pretrained models use the same direct fine-tuning graph and budget.

This is a single-seed development-fold screening result; multi-seed stability and sealed outer evaluation remain deferred.
