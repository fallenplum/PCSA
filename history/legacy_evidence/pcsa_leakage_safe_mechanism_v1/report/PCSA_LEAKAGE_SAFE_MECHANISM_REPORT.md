# PCSA Leakage-Safe Mechanism Report

## Protocol gates

- **PRE-FLIGHT-CLEAN-REBUILD-PASS**
- **CLEAN-PCSA-PILOT-PASS**
- **SUPPORT-MECHANISM-SINGLE-SEED-NOT-SUPPORTED**
- Cross-chemistry routing: **NOT_RUN**
- Multi-seed confirmation: **NOT_RUN**

## Clean pilot outer test

| Family | A0-PM MAPE | PCSA MAPE | PCSA gain |
|---|---:|---:|---:|
| HUST | 10.678% | 5.325% | +5.353 pp |
| MATR | 6.337% | 2.649% | +3.688 pp |
| STANFORD | 2.851% | 6.015% | -3.164 pp |
| **Family-Macro** | **6.622%** | **4.663%** | **+1.959 pp** |

The clean pilot passes the pre-registered rule because PCSA improves family-macro MAPE and is positive on 2/3 held-out families. Stanford is a retained negative-transfer result.

## Source-only routing intervention

| Family | A0-PM | PCSA | Routed | Mean PCSA weight |
|---|---:|---:|---:|---:|
| HUST | 10.678% | 5.325% | 5.400% | 0.984 |
| MATR | 6.337% | 2.649% | 6.337% | 0.000 |
| STANFORD | 2.851% | 6.015% | 6.015% | 1.000 |
| Family-Macro | 6.622% | 4.663% | 5.917% | 0.661 |

The validation-locked gate fell back completely to A0-PM on MATR, retained PCSA completely on Stanford, and nearly retained PCSA on HUST. It therefore failed to repair the actual Stanford negative-transfer fold and worsened family-macro MAPE relative to pure PCSA.

## Distance-gain diagnosis

Raw distances are fold-specific and not directly comparable across folds. The audit therefore reports raw pooled, fold-specific, and pooled within-fold-rank correlations. Fold-specific gain correlations are heterogeneous; pooled within-fold-rank effects are small rather than a stable universal monotonic relationship.

| Representation | Distance | Pooled within-fold-rank rho(gain) | 95% bootstrap CI |
|---|---|---:|---:|
| moirai | knn5 | -0.175 | [-0.296, -0.047] |
| moirai | mahalanobis | -0.027 | [-0.144, 0.090] |
| pcsa | knn5 | 0.049 | [-0.084, 0.175] |
| pcsa | mahalanobis | -0.030 | [-0.148, 0.090] |

Across the 12 fold-specific representation/distance gain tests, negative rho count = 9/12. Direction alone is insufficient: the source-only intervention is the decisive falsification test, and it failed.

## Strengths and limitations

- Strength: fold-specific LoRA training uses exactly the head-train batteries; val/test/Na/Zn never update LoRA.
- Strength: all three feature archives have checkpoint/hash/ID lineage and 10 random test traces.
- Strength: gate selection is validation-only and every candidate is retained.
- Limitation: this is one seed; however the prompt forbids extra seeds after a negative Stage 3 gate.
- Limitation: support distance has heterogeneous within-fold associations and cannot identify which OOD domain benefits from PCSA.

## Final claim boundary

The clean results support only: **PCSA provides degradation-specific gains on selected battery domains.**

They do not support the stronger claim that PCSA utility is governed by source-support compatibility or that the proposed source-only gate reduces negative transfer.
