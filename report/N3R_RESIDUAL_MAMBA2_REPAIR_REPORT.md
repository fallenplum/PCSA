# N3R Residual Mamba2 Repair Report

## 修正范围

前一版 H1 将四个裸 `Mamba2` mixer 直接串联，只在末端做一次 LayerNorm。该实现没有落实官方多层 Mamba 的 residual carry 和逐层 normalization，因此前一版 1.965823% 结果不作为标准 residual Mamba2 结论。

本轮只修正并重跑 H1，H0、H2 和 H2R 复用已完成结果。协议仍为 seed 2024、HUST/ISU_ILCC/RWTH/MATR 四个开发折、相同 RAW+SOH encoder、相同 mean pooling 和 direct decoder。

## 正确的 residual Mamba2

每一层使用官方 `mamba_ssm.modules.block.Block`，Block 内部使用 Pre-Norm、官方 Mamba2 mixer 和 residual carry。四层之间对 mixer 输出使用 dropout，末端执行官方 `MixerModel` 同样的 residual 加和与 LayerNorm，并使用官方 `_init_weights` 的 output projection rescaling。H1 不使用 learned position embedding。

修正后的 CUDA 前向检查输出为 `[2,100,128]`，轨迹 query 输出为 `[2,128]`，均为有限值。

## 正式四折结果

| Fold | 正确 H1 MAPE (%) | H0 MAPE (%) | H0→H1 gain (pp) |
|---|---:|---:|---:|
| HUST | 1.742775 | 1.614474 | −0.128301 |
| ISU_ILCC | 1.992768 | 1.758168 | −0.234600 |
| RWTH | 2.025529 | 2.078904 | +0.053375 |
| MATR | 1.941137 | 1.857699 | −0.083438 |
| **Mean** | **1.925552** | **1.827311** | **−0.098241** |

正确 H1 仅在 RWTH 提升，提升折数为 1/4，仍未通过 `mean MAPE < 1.8273%` 的门槛。

参数量：总实例化参数 631,440；active forward-path 参数 618,640；Mamba2 history 参数 470,832。H0 active 参数为 690,784，history 参数为 542,976。

## 顺序与窗口诊断

修正后的 H1 顺序诊断结果：

- reverse content：平均 MAPE **改善 0.002536 pp**，4/4 折改善；
- shuffle content：平均 MAPE **恶化 0.002600 pp**，0/4 折改善。

因此只观察到 shuffle 敏感性，未出现 reverse 和 shuffle 都导致性能下降的完整有序退化证据。

窗口均值为：FIRST_25 2.412338%、FIRST_50 2.156686%、LAST_10 2.156845%、LAST_25 2.111448%、LAST_50 2.005128%、QUARTER_2 2.005402%、QUARTER_3 1.950989%、FULL_100 1.925552%。全历史仍是最好窗口，但相对 LAST_50 的差距有限。

## 决策

这次修正解决了 Mamba2 实现层面的结构问题，并完成了新的四折正式结果。正确 residual H1 仍未超过 H0，因此当前开发集继续保留 Transformer。多种子确认和正式外部测试仍未执行。
