# SAED-2A Initial-State Conditioning Audit

四个 development folds，三种子；C0/C3 的 seed2024 原样复用已完成的 SAED1 causal artifacts，其余 40 个 fit 新运行。所有结果仅使用 source train/validation，未访问 outer LODO test。

## Cell means

| Cell | mean MAPE (%) | seed std (pp) |
|---|---:|---:|
| C0_ZERO_ZERO | 1.739267 | 0.037290 |
| C3_R_X | 1.719934 | 0.026282 |
| C4_PERMUTED_R_X | 1.734128 | 0.033677 |
| C5_LATE_R_X | 1.759905 | 0.045189 |

## Paired comparisons

| Seed | C3 − C4 (pp) | C3 better/C4 folds | C3 − C5 (pp) | C3 better/C5 folds |
|---:|---:|---:|---:|---:|
| 2024 | -0.021297 | 4/4 | -0.046041 | 3/4 |
| 42 | -0.027214 | 2/4 | -0.068554 | 3/4 |
| 3407 | 0.005931 | 1/4 | -0.005318 | 2/4 |

- Same-battery correspondence supported under the preregistered stability rule: **False**.
- Early-state specificity supported under the preregistered stability rule: **False**.

The audit is descriptive evidence on development folds; it does not establish outer-LODO generalization.
