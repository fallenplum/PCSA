# N5R Main Report

Final status: **N5R_MASKED_AND_LIFETIME_GEOMETRY_SUPPORTED**

## Protocol and masks

The fixed-cycle track uses the exact 128 anchors from cycle 100 to 4999 and scores only existing masked entries. The lifetime track maps each observed trajectory to a 64-point normalized grid using linear interpolation within the observed interval; no extrapolation or imputation is used.

## Gate summary

- Gate A strong: True; moderate: True; selected rank candidate: 4.
- Gate B strong: True; moderate EVR: True.
- Gate C: descriptive only; see dense-prefix tables.
- Gate D: prototype reconstruction is oracle-only on validation.

## Claim boundary

The reported validation quantities are geometry audits with oracle latent coefficient fitting or oracle prototype assignment. They are not deployable forecasting accuracy. True lifetime is used only in the normalized geometry audit and is unavailable to a future N6 predictor unless separately predicted.

## Required conclusions

1. The target mask is prefix-structured when restricted to the future interval: valid entries run from cycle 100 through the last valid cycle; no interior holes were found in the audited folds.
2. Fixed-cycle anchor support is recorded in `results/n5r_masked/anchor_support.csv`; unsupported anchors are excluded rather than filled.
3. Masked low-rank reconstruction and fold metrics are in `results/n5r_masked/`.
4. Lifetime-normalized absolute, shape, and endpoint-normalized-shape PCA metrics are in `results/n5r_lifetime_normalized/`.
5. Dataset heterogeneity is descriptive and is in `results/n5r_dataset_geometry/`.
6. Lifetime-shape association is source-train-only and is in `results/n5r_lifetime_shape/`.
7. History-to-geometry predictability remains unproven because the locked H0 representation was not available without changing the architecture contract.

## Next stage

Use the exact status **N5R_MASKED_AND_LIFETIME_GEOMETRY_SUPPORTED** to decide whether N6 should be a lifetime-shape factorized decoder, a masked low-rank prior, or a stop/repair decision. Do not interpret oracle geometry as a trained predictor.
