# N4 Baseline Promotion Report

R0 mean MAPE: **1.827311%**.

| Contrast | Mean gain (pp) | Positive folds | Interpretation |
|---|---:|---:|---|
| R0→R1 | 0.141784 | 4/4 | capacity control passes |
| R1→R2 | 0.000463 | 2/4 | recent summary gate fails |
| R2→R3 | -0.000198 | 1/4 | contrast gate fails |
| R0→R2 | 0.142247 | 4/4 | promotion numerically passes, attribution does not |
| R0→R3 | 0.142049 | 4/4 | promotion numerically passes, attribution does not |

The smallest candidate with a clean interpretation is R1, but it is an extra-capacity result. N4 does not support freezing a recent-history readout as a temporal mechanism.
