# N5P Main Report

Final status: **N5P_LIFETIME_AND_SHAPE_PREDICTABLE**

## Representation

`s_global` is the frozen H0 N1-C0 history_norm token sequence masked-mean pooled over the 100 legal observed cycles. Four per-fold N1A-V4_SOH_RAW checkpoints are used; no parameter is updated.

## Boundary

H0 consumes cycles 0–99. Cycle 100 is the first future target, so q(0) is not observed and LEVEL_MODE is PREDICTED_FIRST_TARGET.

## Gates

- Gate L: True; strong=True; mean MAE reduction=0.543686; mean Spearman=0.899952.
- Gate S: True; strong=True; mean decoded NRMSE reduction=0.570077; positive coefficient-R2 folds=4/4.
- Gate Q: True; strong=True; mean level MAE reduction=0.987459.
- Gate J: True; strong=True; mean D3 relative MAPE reduction=0.767284.

## Claim boundary

The frozen H0 representation has prior source-validation exposure through checkpoint selection. N5P is a development diagnostic, not a sealed final generalization estimate. D1/D2 remain partial-oracle; D3 is a simple probe with deployable inputs, not the final N6 decoder.

## Sanity

Row alignment and frozen-parameter checks passed. One deterministic label permutation control was run with seed 3407. Outer-test targets and multi-seed training were not used.

## Next stage

Use the exact status **N5P_LIFETIME_AND_SHAPE_PREDICTABLE** to decide whether N6 should be started. Do not interpret N5P as an end-to-end architecture comparison.
