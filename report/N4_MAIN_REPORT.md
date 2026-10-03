# N4 Recent-Global History Readout Report

## Protocol

Single seed `2024`, development folds HUST, ISU_ILCC, RWTH and MATR. R0 reuses the locked H0 Transformer results. R1/R2/R3 start from the same H0 checkpoint and differ only in the `[B,128]` history readout. No multi-seed run and no formal outer-test evaluation were performed.

## Structural status

- P0 structural audit: **PASS**
- Initial functional equivalence: **PASS**
- Outer test accessed: **False**
- Adapter: `Linear(512,64)-GELU-Linear(64,128)`, final layer zero initialized.

## Results

| Variant | HUST | ISU_ILCC | RWTH | MATR | Mean |
|---|---:|---:|---:|---:|---:|
| R0 | 1.614474 | 1.758168 | 2.078904 | 1.857699 | 1.827311 |
| R1 | 1.502638 | 1.669761 | 1.990635 | 1.579075 | 1.685527 |
| R2 | 1.501705 | 1.669853 | 1.988990 | 1.579708 | 1.685064 |
| R3 | 1.501843 | 1.667601 | 1.991805 | 1.579800 | 1.685262 |

R0 mean MAPE is 1.827311%. R1 improves over R0 by 0.141784 pp on average and in 4/4 folds. R2 improves over R1 by only 0.000463 pp in 2/4 folds. R3 is 0.000198 pp worse than R2 on average and improves in 1/4 folds.

## Final status

**`N4_EXTRA_CAPACITY_ONLY`**

The reliable gain is attributable to the added trainable readout capacity. The preregistered recent-history gate and recent-global-contrast gate both fail the required 3/4 positive-fold criterion. R1 is the smallest candidate passing the promotion gate, but it must be interpreted as a capacity-control result rather than evidence for recent-history information.

## Answers to the required questions

1. R0 reuses the locked H0 Transformer result and source manifest.
2. R1/R2/R3 are initially identical to R0.
3. Baseline-core hashes are identical before training.
4. Extra residual capacity helps: R0→R1 is +0.141784 pp, 4/4 folds.
5. R2 beats R1 by +0.000463 pp on average, only 2/4 folds.
6. R2 beats R1 on HUST and RWTH.
7. R2 beats R0 by +0.142247 pp, 4/4 folds.
8. R3 does not beat R2 on average and improves in 1/4 folds.
9. R3 beats R0 by +0.142049 pp, 4/4 folds, but this remains capacity-associated because R1 already passes.
10. R1, R2 and R3 pass the numerical R0 promotion gate; only R1 has a clean capacity interpretation.
11. Recent summaries are nontrivial and are recorded in `results/n4_readout/representation_statistics.csv`.
12. R3 masking deltas are small and fold-dependent; no stable component winner is established.
13. Horizon metrics are reported in `results/n4_dev/per_horizon.csv`; they do not override promotion gates.
14. R1 improves every fold; R2/R3 internal differences change direction across folds.
15. Residual/base norm ratios are reported per battery in `results/n4_readout/residual_statistics.csv`.
16. R1/R2/R3 add 41,152 active parameters and about 4.5 MB peak VRAM in this run.
17. Recent-history predictive value beyond matched capacity: **not supported**.
18. Recent-relative-to-global value: **not supported**.
19. Do not freeze R2/R3 as a history mechanism. R1 can be retained only as a capacity-control variant.
20. Exact mean pooling remains the locked H0 readout unless a capacity-adjusted readout is explicitly desired.
