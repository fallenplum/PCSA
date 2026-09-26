# PCSA Core Mechanism V1 — K=100 Sealed Li Evaluation

## Protocol

本报告在 candidate lock 后对 10 个 Li LODO fold 的六个预定义 NoPattern variant 进行 evaluation-only outer-test 评估。未重新训练、未重新 early stop、未根据测试结果改 architecture 或删除 variant。seed 固定为 2024。

主指标：先按电池计算 K=100 future-SOH MAPE，再对每个 dataset 等权平均；配对区间使用 10,000 次按 dataset 分层、dataset 内按 battery 配对重采样。K=10/25/50 仅为辅助切片。

正值的 paired effect 表示右侧 variant 的 MAPE 更低。

## K=100 model summary

| Variant | MAPE (%) | 95% bootstrap CI | Datasets |
|---|---:|---:|---:|
| NP-Both | 3.774217 | [3.643456, 3.904998] | 10 |
| NP-ModOnly | 4.130553 | [4.028106, 4.236162] | 10 |
| NP-SummaryOnly | 3.771392 | [3.633264, 3.917492] | 10 |
| NP-NoState | 3.598635 | [3.476136, 3.722805] | 10 |
| NP-AttnOnly | 3.944031 | [3.795116, 4.101810] | 10 |
| NP-FFNOnly | 3.820934 | [3.681330, 3.967592] | 10 |

## Pre-registered paired effects

| Comparison (left - right) | Delta (pp) | 95% CI | P(delta > 0) | Paired batteries |
|---|---:|---:|---:|---:|
| NP-NoState - NP-ModOnly | -0.531918 | [-0.646702, -0.412677] | 0.0000 | 576 |
| NP-NoState - NP-SummaryOnly | -0.172757 | [-0.255566, -0.084118] | 0.0001 | 576 |
| NP-ModOnly - NP-Both | 0.356336 | [0.290427, 0.418863] | 1.0000 | 576 |
| NP-AttnOnly - NP-ModOnly | -0.186522 | [-0.316597, -0.051993] | 0.0033 | 576 |
| NP-FFNOnly - NP-ModOnly | -0.309619 | [-0.425579, -0.191085] | 0.0000 | 576 |

## Dataset-level K=100 table

| Dataset | NP-Both | NP-ModOnly | NP-SummaryOnly | NP-NoState | NP-AttnOnly | NP-FFNOnly |
|---|---:|---:|---:|---:|---:|---:|
| CALCE | 2.492151 | 3.802933 | 2.146211 | 2.093473 | 2.760912 | 2.861408 |
| HUST | 12.215354 | 13.137752 | 12.017617 | 11.986015 | 12.126249 | 12.204461 |
| ISU_ILCC | 4.574333 | 4.383157 | 4.169635 | 4.785715 | 4.813335 | 4.410352 |
| MATR | 2.685925 | 2.584921 | 2.933527 | 2.535752 | 2.827151 | 2.694518 |
| MICH | 4.031116 | 4.039139 | 3.775861 | 2.815351 | 3.677530 | 3.279559 |
| RWTH | 0.994410 | 1.967905 | 0.754985 | 2.156058 | 1.212332 | 2.486661 |
| SNL | 2.957947 | 2.018037 | 2.931970 | 2.578572 | 2.932862 | 3.147024 |
| Stanford_2 | 4.529094 | 5.706030 | 5.791129 | 5.064599 | 4.937680 | 4.618191 |
| Tongji | 1.056090 | 0.910347 | 0.867486 | 0.913695 | 1.235711 | 0.744869 |
| UL_PUR | 2.205753 | 2.755312 | 2.325502 | 1.057126 | 2.916550 | 1.762295 |

## Auxiliary fixed contexts

| Context | NP-Both | NP-ModOnly | NP-SummaryOnly | NP-NoState | NP-AttnOnly | NP-FFNOnly |
|---|---:|---:|---:|---:|---:|---:|
| K=10 | 3.999905 | 4.343483 | 4.438856 | 4.206114 | 4.134339 | 4.111514 |
| K=25 | 3.868540 | 4.266858 | 4.216982 | 4.035777 | 3.984516 | 4.035319 |
| K=50 | 3.826881 | 4.203530 | 4.025605 | 3.840395 | 3.935044 | 3.938521 |

## Interpretation boundaries

- 本六变体矩阵全部关闭 pattern，因此它能分解 state summary 与 attention/FFN modulation，不能单独证明 pattern on/off 的核心性。
- 只有 seed=2024；bootstrap 只覆盖 battery/dataset sampling，不覆盖 initialization uncertainty。不得写成三种子稳定显著性。
- 所有六个预定义 variant 均保留；表中排序不构成事后模型选择。
