# PCSA Core Pathway Development V1

## Scope and lock

本报告验收 10 个 Li LODO fold × 6 个 NoPattern variant × seed=2024，共 60 个 validation-only fit。所有 fit 使用相同 frozen Moirai/LoRA features、split、StagePyramid、DualCoordinate decoder、last-SOH anchor 与优化配置；outer test 在本阶段保持 sealed。

主指标为固定 K=100 的 validation future-SOH MAPE；K=10/25/50 仅作为辅助切片。每个 fold 都保留，未按 validation 结果删除 variant。

## Validation macro by variant

| Variant | K=100 mean (%) | K=100 fold SD | K=10 | K=25 | K=50 | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| NP-Both | 1.968230 | 0.224879 | 1.929861 | 1.926852 | 1.904635 | 987.5 |
| NP-ModOnly | 1.996847 | 0.194189 | 1.997336 | 1.942390 | 1.894393 | 870.0 |
| NP-SummaryOnly | 2.043639 | 0.196967 | 1.930569 | 1.936281 | 1.917093 | 816.6 |
| NP-NoState | 1.931165 | 0.177374 | 1.874472 | 1.876681 | 1.809570 | 901.4 |
| NP-AttnOnly | 2.052425 | 0.155298 | 1.962221 | 1.940904 | 1.911600 | 676.9 |
| NP-FFNOnly | 1.977365 | 0.283346 | 1.947157 | 1.944212 | 1.882434 | 848.4 |

## Fold-level K=100 validation values

| Fold | NP-Both | NP-ModOnly | NP-SummaryOnly | NP-NoState | NP-AttnOnly | NP-FFNOnly |
|---|---:|---:|---:|---:|---:|---:|
| CALCE | 2.065411 | 1.972936 | 2.090563 | 2.107007 | 2.173769 | 2.274009 |
| HUST | 1.743782 | 1.823977 | 1.836379 | 1.788967 | 1.838614 | 1.718414 |
| ISU_ILCC | 1.479019 | 1.559246 | 1.640871 | 1.541583 | 1.765752 | 1.349826 |
| MATR | 2.128945 | 2.056951 | 2.126909 | 2.070113 | 2.236076 | 2.004409 |
| MICH | 2.214664 | 2.124608 | 2.151336 | 2.171126 | 2.154816 | 2.220240 |
| RWTH | 2.168767 | 2.233104 | 2.383964 | 1.950314 | 2.167723 | 2.264520 |
| SNL | 2.095775 | 2.109144 | 2.102225 | 1.908471 | 2.139523 | 2.075649 |
| Stanford_2 | 1.958600 | 2.159745 | 2.049221 | 1.955564 | 2.023173 | 2.022145 |
| Tongji | 1.972393 | 1.949756 | 2.068943 | 1.930628 | 2.063816 | 2.005230 |
| UL_PUR | 1.854944 | 1.979008 | 1.985977 | 1.887879 | 1.960986 | 1.839208 |

## Interpretation boundary

这些结果只回答 source-validation 上的路径行为，不能作为 outer-test generalization，也不能估计初始化方差。sealed evaluation 使用的 variant 已按 prompt 预定义全部锁定，不根据本报告的排名裁剪。
