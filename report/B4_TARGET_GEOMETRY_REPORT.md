# B4 Target Geometry Report

## Scope

This report covers B4 P0 and P1 only. The absolute-offset residual basis was fitted on each fold's source-train future targets. Validation future labels were used only for explicitly labelled oracle target-space diagnostics. Outer test remained sealed.

## P1 geometry result

**TARGET_GEOMETRY = SUPPORTED** (3/5 gates). P1 therefore opened the single-seed P2 development screen.

| Gate | Result |
|---|---|
| A rank8 low-dimensionality | FAIL |
| B rank8 capacity | PASS |
| C rank5 sufficient | PASS |
| D learned basis beats cubic by 15% | FAIL |
| E normalized-life rank5 EVR | PASS |

Macro observations:

- absolute-offset rank8 validation weighted EVR: **0.965758**;
- rank8 oracle future MAPE: **0.354200%**;
- rank5 validation EVR: **0.951488**;
- normalized-life rank5 validation EVR: **0.976153**;
- rank8 oracle RMSE versus cubic oracle RMSE: **0.004263** versus **0.004337**.

The geometry is low-dimensional enough for the prompt's 3/5 rule, but the learned absolute-offset basis does not clearly outperform a generic cubic smooth curve. The P1 conclusion is therefore **low-dimensional but not demonstrably battery-specific**.

## Required P1 controls

The report includes masked EVR curves, oracle reconstruction curves, representative reconstructions, source-train basis functions, polynomial controls, normalized-life PCA, and deployment-valid persistence/recent-linear/recent-quadratic controls under `report/figures/b4_target_geometry/`. `DESCRIPTIVE_ONLY_TRUE_EOL_USED` is confined to normalized-life PCA. The persistence and recent-linear controls are ordinary prefix-only controls; recent-quadratic extrapolation is recorded without clipping when it becomes unstable.
