# B4 LRFD Development Report

## Conclusion

**B4-LRFD = UNSUPPORTED for the matched development screen.** P2 used four folds and seed=2024, with the rank8 basis frozen from source-train geometry and the B0 training configuration unchanged. No outer test was evaluated.

| Fold | B0 MAPE (%) | B4-LRFD MAPE (%) | B0−B4 (pp) | B4-MEAN MAPE (%) | B4 beats mean |
|---|---:|---:|---:|---:|---|
| HUST | 1.721873 | 1.655597 | +0.066276 | 3.600099 | yes |
| ISU_ILCC | 1.466684 | 1.476495 | -0.009811 | 3.015205 | yes |
| RWTH | 2.014821 | 1.850763 | +0.164058 | 4.265243 | yes |
| MATR | 1.786529 | 1.920420 | -0.133891 | 4.202315 | yes |


| Gate | Observed | Required | Result |
|---|---:|---:|---|
| macro Δ | +0.021658 pp | ≥ +0.10 pp | FAIL |
| positive folds | 2/4 | ≥ 3/4 | FAIL |
| hard Δ | +0.028232 pp | ≥ 0.00 pp | PASS |
| easy regression limit | -0.133891 pp | ≥ −0.20 pp each | PASS |
| B4 beats B4-MEAN | 4/4 | 4/4 | PASS |

## Required questions

1. **How many dimensions explain the residual variance?** At the absolute-offset level, rank5 reaches macro EVR 0.951488 and rank8 reaches 0.965758; normalized-life rank5 reaches 0.976153.
2. **Does the result hold in absolute future offset?** Partly. Rank8 capacity is strong but Gate A's 0.97 macro threshold fails.
3. **Is normalized-life lower-dimensional?** Yes descriptively: rank5 normalized-life EVR is 0.976153; this uses true EOL only in the descriptive audit.
4. **Are rank5/rank8 enough?** Rank8 oracle MAPE is 0.354200% macro and all folds satisfy the 1.0% per-fold limit; rank5 already passes Gate C.
5. **Is learned basis better than quadratic/cubic?** No meaningful advantage was demonstrated. Gate D failed; cubic oracle RMSE is 0.004337 versus rank8 0.004263.
6. **How far are prefix-only controls from B0?** See the P1 control table and plots. Persistence is weak; recent linear and especially recent quadratic are unstable on several folds, and no clipping was applied.
7. **Is the task simply easy extrapolation?** No. Low-dimensional target geometry coexists with unstable generic extrapolation and does not by itself establish predictive simplicity.
8. **Can the prefix predict the low-rank coefficients?** Only partially. Coefficient-wise Pearson/Spearman diagnostics are saved per fold; several coordinates have weak or negative correlations.
9. **Does B4 beat B0?** No under the P2 gate: macro Δ=+0.021658 pp and only 2/4 folds improve.
10. **Does the gain come from coefficient inference rather than the mean prior?** Where B4 improves, it beats B4-MEAN; the all-fold requirement is recorded as 4/4. B4-MEAN itself is substantially worse, so the route is not only the mean prior, but the predictive coefficient head is not consistently good enough.
11. **Formal paper MAPE?** Not measured; P3 was not run.
12. **Absolute/relative improvement over 3.430013%?** Not measured because outer evaluation is sealed.
13. **Are hard domains stable?** HUST and ISU_ILCC together have Δ=+0.028232 pp; this passes the hard-domain direction gate, but the global P2 gate fails.
14. **Should low-dimensional coordinates become the next core architecture?** No. P1 supports a compact target representation, but P2 does not show reliable prefix inference superiority over B0.

## Boundary and artifacts

- P0: `audit/B4_TARGET_GEOMETRY_P0.md` and `.json`.
- P1: `results/b4_target_geometry/P1_SUMMARY.json` and `report/figures/b4_target_geometry/`.
- P2 diagnostics: `results/b4_lrfd_dev/B4/<fold>/seed2024/` and `report/figures/b4_lrfd_dev/`.
- P3 status: `NOT_RUN_USER_SINGLE_SEED_ONLY_AND_P2_STOP`.
- All P2 summaries report `test_status=sealed_not_evaluated` and `outer_test=sealed`.
