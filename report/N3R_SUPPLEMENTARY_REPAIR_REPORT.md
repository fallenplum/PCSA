# N3R Supplementary Repair Report

## Scope

This supplement repairs the two gaps identified in the N3 history-backbone screen:

1. H2R replaces the parameter-mismatched H2 with a capacity-matched local/recent plus long-history residual backbone.
2. H1 is rerun with the actual `mamba_ssm` Mamba2 implementation in WSL CUDA after the Windows dependency failure.

The protocol remains single seed `2024`, development folds HUST, ISU_ILCC, RWTH, and MATR, N1A-V4 input contract, the same direct decoder and validation-only selection. No outer-test result or multi-seed claim is made.

## Capacity-matched H2R

H2R uses three residual blocks. Each temporal branch preserves 128 channels with a 128→256→128 bottleneck. The local branch uses short-range temporal convolutions, the global branch uses dilations 8 and 16, and a learned channel mixer combines both residuals. The model keeps the input/output width at 128 and uses no fixed equal three-window averaging.

| Fold | H2R dataset-macro MAPE (%) | H0 MAPE (%) | Gain H0→H2R (pp) |
|---|---:|---:|---:|
| HUST | 1.843896 | 1.614474 | −0.229423 |
| ISU_ILCC | 1.924953 | 1.758168 | −0.166785 |
| RWTH | 2.196726 | 2.078904 | −0.117822 |
| MATR | 1.843515 | 1.857699 | +0.014184 |
| **Mean** | **1.952272** | **1.827311** | **−0.124961** |

H2R has 660,192 active parameters and 512,384 history-backbone parameters, compared with H0's 690,784 and 542,976. The capacity match therefore passes the parameter fairness check, but the accuracy gate fails: only 1/4 folds improve.

## H1 Mamba2

The repaired H1 path uses four actual `mamba_ssm.modules.mamba2.Mamba2` blocks with `d_model=128`, `d_state=64`, `d_conv=4`, `expand=2`, and `headdim=64`. H1 receives the ordered cycle embeddings directly and does not add the learned H0 position embedding.

| Fold | H1 dataset-macro MAPE (%) | H0 MAPE (%) | Gain H0→H1 (pp) |
|---|---:|---:|---:|
| HUST | 1.817391 | 1.614474 | −0.202917 |
| ISU_ILCC | 1.988384 | 1.758168 | −0.230216 |
| RWTH | 2.123829 | 2.078904 | −0.044926 |
| MATR | 1.933687 | 1.857699 | −0.075988 |
| **Mean** | **1.965823** | **1.827311** | **−0.138512** |

H1 has 604,816 active forward-path parameters (630,416 instantiated parameters including an unused frozen compatibility tensor) and 469,808 Mamba2 history parameters. It improves on 0/4 folds, so it does not pass the MAPE gate `mean MAPE < 1.8273%`.

## Order and window evidence

For H1, reversing the cycle content while keeping the fixed diagnostic positions changes mean MAPE by **−0.009303 pp** (it improves rather than degrades). Shuffling content changes mean MAPE by **−0.002947 pp**, with 2/4 folds improving. Because H1 has no position embedding, the corresponding “content and position” conditions are numerically identical. This is not the ordered-degradation signature required to support a state-space history claim.

H1 window means are: FIRST_25 2.389025%, FIRST_50 2.153704%, LAST_10 2.154263%, LAST_25 2.072698%, LAST_50 1.991572%, QUARTER_2 2.042299%, QUARTER_3 1.967029%, and FULL_100 1.965823%. Full history is best on the mean, but the H1 advantage over late windows is small.

## Decision

The repaired evidence leaves H0 Transformer as the retained development backbone. H2R is fairer in capacity than H2 but less accurate. H1 now has a valid Mamba2 implementation and formal four-fold results, yet it is worse than H0 and does not show ordered-degradation sensitivity. The final N3 conclusion remains `N3_TRANSFORMER_REMAINS_BEST_ON_DEVELOPMENT`, with multi-seed confirmation and formal outer-test evaluation still open.

## Evidence boundaries

These are source validation results from one seed. They do not establish electrochemical mechanism, physical-state identifiability, or causal degradation dynamics. The WSL proxy warning did not affect the already-installed packages or local CUDA execution; no network-dependent operation was used during the formal run.
