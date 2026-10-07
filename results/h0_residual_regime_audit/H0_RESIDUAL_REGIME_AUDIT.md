# H0 residual regime audit

Rows: 573 fold-seed battery appearances; no model was trained and no outer-test row was indexed.

The audit tests whether observable prefix slope/curvature and cycle-feature drift are associated with horizon-specific H0 residual risk after centering within dataset.

## Within-dataset slope correlations

| Outcome | Pearson (dataset-centered) | n | groups |
|---|---:|---:|---:|
| mape_h50_100 | -0.6746 | 573 | 84 |
| mape_h100_200 | -0.4298 | 537 | 72 |
| mape_h500_1000 | 0.0458 | 294 | 48 |

## Interpretation boundary

These are source-validation residual associations, not causal evidence and not an outer-test result. A stable association can justify a matched zero-start trend-conditioned correction screen; it cannot by itself establish a physical knee mechanism.
