# N1A Inference-Time Occlusion Report

The locked V0 checkpoint for each fold was evaluated on the same source-validation batteries after zeroing standardized modalities. No weights were retrained and no outer-test row was accessed.

| Occlusion | Mean MAPE (%) | Change from O0 (pp) | Folds worsened |
|---|---:|---:|---:|
| O0 FULL | 1.851467 | 0.000000 | 0/4 |
| O1 remove RAW | 3.093184 | +1.241716 | 4/4 |
| O2 remove Q | 4.666814 | +2.815347 | 4/4 |
| O3 remove CF | 1.896169 | +0.044702 | 4/4 |
| O4 remove RAW + CF | 3.030830 | +1.179363 | 4/4 |
| O5 remove Q + CF | 4.771434 | +2.919967 | 4/4 |

The trained full model is most sensitive to the legal SOH prefix, followed by the raw voltage/current/capacity curves. The small CF occlusion effect agrees with the retrained contrast showing that CF helps beyond SOH but adds little after RAW is already present. Occlusion is an inference reliance diagnostic; it does not establish biological causality.
