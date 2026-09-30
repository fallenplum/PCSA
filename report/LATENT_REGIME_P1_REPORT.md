# Latent Degradation Regime Discoverability Audit

- status: **INCONCLUSIVE**
- protocol: `B2_LATENT_REGIME_DISCOVERABILITY_V1_P1`
- folds: `HUST`, `ISU_ILCC`, `RWTH`, `MATR`
- K: `100`; normalized future trajectory points: `64`
- outer test: **sealed and not evaluated**
- prompt SHA-256: `d8f10fd009fe0d33bf80a2f3fce9d62784794e850238073c4364255eb121e46e`

## P1 gate decision

- Gate 1 retrieval: **PASS**; fold-mean improvement=0.1806, positive folds=4/4.
- Gate 2 geometry: **FAIL**; R2 cross-dataset rho macro=0.1652, threshold-positive folds=2/4.
- Gate 3 kNN: **FAIL**; fold-mean gain=-0.3115 MAPE pp, positive folds=0/4.
- passed gate count: **1/3**

## Fold results

### Retrieval (R2, k=5)

| Fold | improvement | positive-query fraction |
|---|---:|---:|
| HUST | 0.2063 | 0.8077 |
| ISU_ILCC | 0.1997 | 0.7857 |
| RWTH | 0.1235 | 0.7843 |
| MATR | 0.1931 | 0.7609 |

### Cross-dataset geometry (R2)

| Fold | Spearman rho |
|---|---:|
| HUST | 0.0604 |
| ISU_ILCC | 0.2612 |
| RWTH | 0.1369 |
| MATR | 0.2023 |

### kNN anchored forecaster (R2, k=5)

| Fold | GLOBAL-MEAN MAPE | R2 kNN MAPE | gain (pp) |
|---|---:|---:|---:|
| HUST | 2.2390 | 2.5996 | -0.3606 |
| ISU_ILCC | 2.0960 | 2.3955 | -0.2995 |
| RWTH | 2.4521 | 2.8767 | -0.4246 |
| MATR | 2.4818 | 2.6432 | -0.1614 |

## Answers to the ten required questions

1. R2 cross-dataset embedding-future rho macro is `0.1652`; R0=`0.1218`, R1=`-0.0137`.
2. R2 is not uniformly stronger than R1 on every fold; the comparison remains diagnostic rather than a model-selection rule.
3. Cross-dataset R2 retrieval improves over random at k=5 in 4/4 fold means, with macro improvement `0.1806`.
4. Geometry reaches the fixed rho threshold in 2/4 folds; the stability gate requires 3/4.
5. Clusters are not interpreted as pure dataset IDs; composition, NMI/ARI, entropy, and distinct-dataset counts are recorded in `cluster_composition.csv`.
6. R2 cluster dispersion ratios are recorded for K=4/8; for example the aggregate flags are `True` and `True`.
7. R2 kNN does not provide the required predictive gain: the P1 fold-mean gain is `-0.3115` MAPE pp versus GLOBAL-MEAN.
8. R2 B0 error vs nearest cross-dataset future-distance Spearman is `0.2852`.
9. Retrieval alone suggests some cross-dataset shared geometry, but the failed geometry and kNN gates do not establish a stable reusable regime.
10. Recommendation: **do not implement prototype/expert/routing architecture yet**; P1 status is `INCONCLUSIVE` and P2 is not opened.

## Boundary and risk

- Future trajectories are used only for source-train/source-validation diagnostics; no outer-test row is included in the outputs.
- Dataset labels are used only for pair filtering and interpretation, never as representation, clustering, routing, or prototype inputs.
- The P1 screen is a four-fold architecture-direction audit, not a formal outer evaluation.
