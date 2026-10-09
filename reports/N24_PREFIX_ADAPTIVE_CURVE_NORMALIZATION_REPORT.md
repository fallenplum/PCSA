# N24 Prefix-Adaptive Curve Normalization Audit

Protocol status: **STOP_PREFIX_ADAPTIVE_CURVE_NO_DEVELOPMENT_GATE**.

## Question

Does a prefix-only, per-battery curve-coordinate adaptation reduce the source-to-target coordinate shift of the exact H0 direct anchored model? Only source-train and source-validation data were used; outer LODO test data were not accessed.

## Locked cells

| Cell | Definition | Fits | Dataset-macro MAPE | τ50 | τ100 | τ200 | source-domain-risk SD |
|---|---|---:|---:|---:|---:|---:|---:|
| W0 | Reused exact H0/T1 A1 true-anchor results | 12 | 1.746469 | 0.516081 | 0.725071 | 1.120586 | 0.705109 |
| W1 | Same H0 model; channels V/I/Q use 50/50 source-standardized and prefix-centered views; coordinate channel unchanged | 12 | 1.837386 | 0.545300 | 0.729826 | 1.235749 | 0.732386 |

## Paired result

- Overall gain W0−W1: **-0.090916 pp**; negative means W1 is worse.
- Seed means: {'2024': -0.11063935742776881, '3407': -0.09967151413937758, '42': -0.062438144026241815} pp; positive seeds **0/3**.
- Fold means: {'HUST': -0.08287209060778016, 'ISU_ILCC': -0.02016644009395326, 'MATR': -0.21503742515001786, 'RWTH': -0.04558939827276635} pp; positive folds **0/4**.
- Horizon gains W0−W1: τ50 **-0.029219 pp**, τ100 **-0.004755 pp**, τ200 **-0.115163 pp**.
- Source-domain risk SD changed from **0.705109** to **0.732386** percent.

## Decision

The preregistered development gate required at least 0.02 pp mean gain, at least 2/3 positive seeds, and at least 3/4 positive folds. W1 fails every stability gate: the mean dataset-macro MAPE worsens by 0.090916 pp, all three seed means are negative, all four fold means are negative, and τ200 worsens by 0.115163 pp. The prefix-adaptive normalization is therefore **stopped and is not promoted to outer LODO or a new architecture**.

## Interpretation

This result is consistent with a first-principles interpretation: the absolute V/I/Q curve level or offset carries useful degradation information for H0. Removing part of that level with a prefix-centered view harms the direct anchored predictor, especially at long horizon. The result rejects this fixed 50/50 transform; it does not prove that every possible domain normalization method is ineffective.

## Audit boundary

Independent artifact audit: **PASS**. All 24 rows and 12 paired contrasts are present; all W1 manifests are complete; W0/W1 initial model hashes match for all pairs; no outer test was accessed; no checkpoint artifacts were retained.
