# N1A Latent Probe Report

Latent representations were saved for V0, V1, and V4. Linear ridge probes were fit on source-train pooled history latents only and evaluated on source-validation pooled latents. No probe loss was backpropagated into the forecasting model. The future trajectory PCA target uses 32 fixed global positions and PCA fitted on source-train targets only.

Mean validation results across the four folds:

| Variant | Target | Mean R² | Mean MAE |
|---|---|---:|---:|
| V0 FULL | qK | 0.9948 | 0.01299 |
| V0 FULL | early q slope | 0.9156 | 0.000205 |
| V0 FULL | EOL/lifetime | 0.7468 | 162.32 cycles |
| V0 FULL | future trajectory PC1 | −27.0758 | 1.1022 |
| V1 SOH ONLY | qK | 0.9991 | 0.00493 |
| V1 SOH ONLY | early q slope | 0.9938 | 0.000058 |
| V1 SOH ONLY | EOL/lifetime | 0.2039 | 292.37 cycles |
| V1 SOH ONLY | future trajectory PC1 | −19.4299 | 0.7454 |
| V4 SOH + RAW | qK | 0.9938 | 0.01241 |
| V4 SOH + RAW | early q slope | 0.9396 | 0.000176 |
| V4 SOH + RAW | EOL/lifetime | 0.7390 | 161.61 cycles |
| V4 SOH + RAW | future trajectory PC1 | −24.4532 | 1.0292 |

The encoder clearly retains the observed SOH level and early trend. It also carries information related to EOL, but this is a diagnostic correlation and not a model input. The fixed future-trajectory PCA probe is not reliable enough to support a claim that the latent is a stable trajectory-geometry coordinate system. No latent dimension is assigned a physical mechanism.
