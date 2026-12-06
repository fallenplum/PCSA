# E2 原始物理观测跨域退化预测能力诊断报告 (E2_DIAGNOSIS)

- **总注册物理特征数**：`1292` 个固定维度特征（`F0` 质量控制 + `F1–F6` 六大物理观测家族）。
- **严格无泄漏探针**：全部特征缺失中位数填补、缺失掩码、标准化、`s_r` 及 `Ridge`/`LightGBM` 均仅在 `source_train` 拟合，仅以 `source_val` 等域 MAE 选超参并封存。
- **评价域边界**：依据 `DIA_TARGET_SUPPORT.csv`，主变化检验优先关注具有 `>=6` 充分域（`n_valid >= 10`）的 **`Y_A`（8/9 域）、`Y_B1`（6 域）与 `Y_B3_short`（7 域）**；`Y_B2`（3 域）与 `Y_B3_long`（4 域）仅作为长寿命子域补充观察。

## 1. 主特征矩阵（P0–P11）十域充分样本等权汇总

### Target `Y_A`（`n_valid >= 5` 域数 = `9`）

| Spec | Regressor | Mean MAE | Mean RMSE | Mean R2_within | Mean Pearson | Mean std_ratio |
|---|---|---:|---:|---:|---:|---:|
| `P0_ConstMean` | `ConstMean` | 0.0579 | 0.0609 | 0.0000 | nan | 0.000 |
| `P1_F0` | `LightGBM` | 0.0628 | 0.0687 | -4.7481 | -0.0814 | 1.741 |
| `P1_F0` | `Ridge` | 0.1127 | 0.1631 | -225.4177 | -0.0690 | 6.604 |
| `P2_F1` | `LightGBM` | 0.0529 | 0.0580 | -0.8442 | 0.0568 | 0.746 |
| `P2_F1` | `Ridge` | 0.0676 | 0.0748 | -5.7695 | 0.2522 | 1.557 |
| `P3_F2` | `LightGBM` | 0.0492 | 0.0548 | -1.6377 | 0.1123 | 1.263 |
| `P3_F2` | `Ridge` | 0.0644 | 0.0805 | -4.7139 | 0.1583 | 1.826 |
| `P4_F3` | `LightGBM` | 0.0515 | 0.0591 | -3.4255 | -0.1673 | 1.553 |
| `P4_F3` | `Ridge` | 0.0770 | 0.0999 | -40.7771 | 0.0236 | 4.272 |
| `P5_F4` | `LightGBM` | 0.0505 | 0.0580 | -4.2746 | 0.1749 | 1.911 |
| `P5_F4` | `Ridge` | 0.0514 | 0.0624 | -9.7145 | 0.1099 | 2.663 |
| `P6_F5` | `LightGBM` | 0.0434 | 0.0500 | -2.5260 | 0.0646 | 1.344 |
| `P6_F5` | `Ridge` | 0.0843 | 0.1047 | -24.2290 | 0.2729 | 3.365 |
| `P7_F6` | `LightGBM` | 0.0626 | 0.0673 | -0.3107 | 0.0754 | 0.611 |
| `P7_F6` | `Ridge` | 0.0970 | 0.1070 | -18.9403 | 0.1818 | 2.747 |
| `P8_PhysDiff` | `LightGBM` | 0.0447 | 0.0495 | -1.4557 | 0.1174 | 1.210 |
| `P8_PhysDiff` | `Ridge` | 0.1055 | 0.1191 | -22.4288 | 0.2512 | 3.619 |
| `P9_PhysDiff_Proto` | `LightGBM` | 0.0445 | 0.0505 | -4.9057 | 0.2677 | 1.405 |
| `P9_PhysDiff_Proto` | `Ridge` | 0.0778 | 0.0929 | -19.2982 | 0.0578 | 3.331 |
| `P10_AbsVIQ_PhysDiff` | `LightGBM` | 0.0487 | 0.0538 | -1.2725 | -0.0689 | 0.946 |
| `P10_AbsVIQ_PhysDiff` | `Ridge` | 0.0978 | 0.1093 | -17.4906 | 0.1244 | 3.310 |
| `P11_All` | `LightGBM` | 0.0489 | 0.0541 | -3.2543 | -0.0071 | 1.271 |
| `P11_All` | `Ridge` | 0.0733 | 0.0932 | -58.8414 | 0.1431 | 4.505 |

### Target `Y_B1`（`n_valid >= 10` 域数 = `6`）

| Spec | Regressor | Mean MAE | Mean RMSE | Mean R2_within | Mean Pearson | Mean std_ratio |
|---|---|---:|---:|---:|---:|---:|
| `P0_ConstMean` | `ConstMean` | 0.0353 | 0.0413 | 0.0000 | nan | 0.000 |
| `P1_F0` | `LightGBM` | 0.0364 | 0.0438 | -1.1188 | -0.1721 | 0.745 |
| `P1_F0` | `Ridge` | 0.0904 | 0.1847 | -898.6238 | 0.0765 | 14.307 |
| `P2_F1` | `LightGBM` | 0.0228 | 0.0282 | 0.1804 | 0.3165 | 0.369 |
| `P2_F1` | `Ridge` | 0.1458 | 0.1844 | -62.9802 | -0.0780 | 4.042 |
| `P3_F2` | `LightGBM` | 0.0287 | 0.0375 | -0.3902 | 0.2084 | 0.640 |
| `P3_F2` | `Ridge` | 0.0354 | 0.0428 | -0.2458 | 0.1281 | 0.548 |
| `P4_F3` | `LightGBM` | 0.0382 | 0.0447 | -1.1839 | 0.2020 | 0.915 |
| `P4_F3` | `Ridge` | 0.1055 | 0.1564 | -150.8284 | 0.1328 | 7.746 |
| `P5_F4` | `LightGBM` | 0.0295 | 0.0360 | -0.8731 | 0.4235 | 1.063 |
| `P5_F4` | `Ridge` | 0.0365 | 0.0453 | -2.4148 | 0.4971 | 1.479 |
| `P6_F5` | `LightGBM` | 0.0337 | 0.0404 | -2.7463 | 0.4072 | 1.382 |
| `P6_F5` | `Ridge` | 0.0486 | 0.0568 | -1.7686 | 0.4250 | 1.361 |
| `P7_F6` | `LightGBM` | 0.0398 | 0.0470 | -1.7615 | 0.0881 | 0.913 |
| `P7_F6` | `Ridge` | 0.0717 | 0.0826 | -2.4354 | 0.0883 | 1.231 |
| `P8_PhysDiff` | `LightGBM` | 0.0319 | 0.0394 | -3.3834 | 0.4506 | 1.421 |
| `P8_PhysDiff` | `Ridge` | 0.0696 | 0.0942 | -34.2487 | 0.2622 | 4.435 |
| `P9_PhysDiff_Proto` | `LightGBM` | 0.0313 | 0.0380 | -2.0450 | 0.4297 | 1.272 |
| `P9_PhysDiff_Proto` | `Ridge` | 0.0817 | 0.1070 | -24.1862 | 0.2052 | 3.532 |
| `P10_AbsVIQ_PhysDiff` | `LightGBM` | 0.0302 | 0.0368 | -1.0254 | 0.4312 | 1.012 |
| `P10_AbsVIQ_PhysDiff` | `Ridge` | 0.1261 | 0.1499 | -45.3338 | 0.2815 | 4.942 |
| `P11_All` | `LightGBM` | 0.0332 | 0.0398 | -1.6708 | 0.3985 | 1.128 |
| `P11_All` | `Ridge` | 0.1252 | 0.1760 | -49.6914 | -0.0469 | 5.104 |

### Target `Y_B3_short`（`n_valid >= 10` 域数 = `7`）

| Spec | Regressor | Mean MAE | Mean RMSE | Mean R2_within | Mean Pearson | Mean std_ratio |
|---|---|---:|---:|---:|---:|---:|
| `P0_ConstMean` | `ConstMean` | 0.0085 | 0.0101 | -0.0000 | nan | 0.000 |
| `P1_F0` | `LightGBM` | 0.0088 | 0.0106 | -2.5581 | -0.1135 | 1.126 |
| `P1_F0` | `Ridge` | 0.0165 | 0.0280 | -48.2930 | 0.2023 | 3.714 |
| `P2_F1` | `LightGBM` | 0.0106 | 0.0116 | -0.0568 | 0.0480 | 0.427 |
| `P2_F1` | `Ridge` | 0.0302 | 0.0341 | -19.3875 | 0.1382 | 2.928 |
| `P3_F2` | `LightGBM` | 0.0079 | 0.0098 | -2.1689 | 0.1543 | 1.175 |
| `P3_F2` | `Ridge` | 0.0097 | 0.0115 | -0.2685 | 0.0215 | 0.492 |
| `P4_F3` | `LightGBM` | 0.0086 | 0.0100 | -1.1810 | 0.2355 | 0.961 |
| `P4_F3` | `Ridge` | 0.0250 | 0.0494 | -189.4905 | -0.0281 | 8.861 |
| `P5_F4` | `LightGBM` | 0.0074 | 0.0088 | -0.9731 | 0.3426 | 1.052 |
| `P5_F4` | `Ridge` | 0.0092 | 0.0122 | -7.2781 | 0.1632 | 1.977 |
| `P6_F5` | `LightGBM` | 0.0080 | 0.0100 | -4.2470 | 0.4281 | 1.573 |
| `P6_F5` | `Ridge` | 0.0120 | 0.0140 | -4.2309 | 0.3268 | 1.664 |
| `P7_F6` | `LightGBM` | 0.0102 | 0.0123 | -1.7327 | -0.1709 | 0.812 |
| `P7_F6` | `Ridge` | 0.0212 | 0.0243 | -5.1050 | 0.0027 | 1.518 |
| `P8_PhysDiff` | `LightGBM` | 0.0079 | 0.0096 | -0.6860 | 0.4221 | 1.140 |
| `P8_PhysDiff` | `Ridge` | 0.0253 | 0.0327 | -628.0958 | 0.1830 | 11.005 |
| `P9_PhysDiff_Proto` | `LightGBM` | 0.0069 | 0.0084 | -0.7115 | 0.5168 | 1.029 |
| `P9_PhysDiff_Proto` | `Ridge` | 0.0225 | 0.0296 | -319.4702 | 0.1930 | 8.629 |
| `P10_AbsVIQ_PhysDiff` | `LightGBM` | 0.0079 | 0.0095 | -0.3069 | 0.3738 | 0.963 |
| `P10_AbsVIQ_PhysDiff` | `Ridge` | 0.0279 | 0.0370 | -20.9614 | 0.2249 | 3.913 |
| `P11_All` | `LightGBM` | 0.0073 | 0.0086 | -0.3113 | 0.4240 | 0.913 |
| `P11_All` | `Ridge` | 0.0169 | 0.0211 | -39.0397 | 0.0991 | 4.153 |

### Target `Y_B2`（`n_valid >= 10` 域数 = `3`）

| Spec | Regressor | Mean MAE | Mean RMSE | Mean R2_within | Mean Pearson | Mean std_ratio |
|---|---|---:|---:|---:|---:|---:|
| `P0_ConstMean` | `ConstMean` | 0.0434 | 0.0489 | 0.0000 | nan | 0.000 |
| `P1_F0` | `LightGBM` | 0.0433 | 0.0501 | -0.0061 | 0.1342 | 0.178 |
| `P1_F0` | `Ridge` | 0.3105 | 0.6009 | -1382.5505 | 0.1499 | 21.492 |
| `P2_F1` | `LightGBM` | 0.0576 | 0.0697 | -0.2404 | -0.2795 | 0.345 |
| `P2_F1` | `Ridge` | 0.2373 | 0.2527 | -5.0582 | 0.1572 | 1.949 |
| `P3_F2` | `LightGBM` | 0.0413 | 0.0491 | 0.0992 | 0.2659 | 0.410 |
| `P3_F2` | `Ridge` | 0.0495 | 0.0587 | -0.4141 | 0.1201 | 0.708 |
| `P4_F3` | `LightGBM` | 0.0516 | 0.0646 | -0.2927 | 0.0236 | 0.520 |
| `P4_F3` | `Ridge` | 3.9376 | 11.9723 | -142485.2386 | 0.0779 | 223.639 |
| `P5_F4` | `LightGBM` | 0.0524 | 0.0609 | -0.3239 | 0.0300 | 0.450 |
| `P5_F4` | `Ridge` | 0.0873 | 0.1167 | -27.3241 | 0.2791 | 3.340 |
| `P6_F5` | `LightGBM` | 0.0467 | 0.0551 | -0.2943 | 0.1505 | 0.422 |
| `P6_F5` | `Ridge` | 0.3290 | 0.6234 | -198.0032 | -0.1965 | 12.047 |
| `P7_F6` | `LightGBM` | 0.0565 | 0.0666 | -0.4190 | -0.1394 | 0.486 |
| `P7_F6` | `Ridge` | 0.0859 | 0.1071 | -1.3102 | -0.0388 | 1.122 |
| `P8_PhysDiff` | `LightGBM` | 0.0443 | 0.0514 | -0.3310 | 0.1749 | 0.527 |
| `P8_PhysDiff` | `Ridge` | 0.8026 | 2.2056 | -4454.4672 | 0.0225 | 40.718 |
| `P9_PhysDiff_Proto` | `LightGBM` | 0.0454 | 0.0532 | -0.1291 | 0.1305 | 0.374 |
| `P9_PhysDiff_Proto` | `Ridge` | 0.8501 | 2.2831 | -4630.8533 | -0.0820 | 41.953 |
| `P10_AbsVIQ_PhysDiff` | `LightGBM` | 0.0490 | 0.0578 | -0.1489 | -0.0772 | 0.263 |
| `P10_AbsVIQ_PhysDiff` | `Ridge` | 0.8833 | 2.4156 | -5354.7335 | -0.0111 | 44.000 |
| `P11_All` | `LightGBM` | 0.0479 | 0.0574 | -0.1982 | -0.1041 | 0.306 |
| `P11_All` | `Ridge` | 1.0526 | 2.3163 | -7948.7749 | 0.0537 | 67.707 |

### Target `Y_B3_long`（`n_valid >= 10` 域数 = `4`）

| Spec | Regressor | Mean MAE | Mean RMSE | Mean R2_within | Mean Pearson | Mean std_ratio |
|---|---|---:|---:|---:|---:|---:|
| `P0_ConstMean` | `ConstMean` | 0.0069 | 0.0076 | -0.0000 | nan | 0.000 |
| `P1_F0` | `LightGBM` | 0.0075 | 0.0086 | -0.3689 | 0.0127 | 0.603 |
| `P1_F0` | `Ridge` | 0.0569 | 0.1125 | -6491.6285 | -0.0213 | 40.447 |
| `P2_F1` | `LightGBM` | 0.0066 | 0.0077 | 0.1021 | 0.2605 | 0.244 |
| `P2_F1` | `Ridge` | 0.0091 | 0.0102 | -0.6697 | 0.2764 | 0.607 |
| `P3_F2` | `LightGBM` | 0.0083 | 0.0092 | -0.3993 | 0.0189 | 0.646 |
| `P3_F2` | `Ridge` | 0.0095 | 0.0111 | -1.9523 | 0.0776 | 1.278 |
| `P4_F3` | `LightGBM` | 0.0070 | 0.0077 | -0.0535 | 0.2134 | 0.449 |
| `P4_F3` | `Ridge` | 0.2106 | 0.4246 | -18613.6648 | 0.2097 | 70.460 |
| `P5_F4` | `LightGBM` | 0.0069 | 0.0077 | -0.1354 | 0.4026 | 0.500 |
| `P5_F4` | `Ridge` | 0.0072 | 0.0086 | -5.2580 | 0.4007 | 1.776 |
| `P6_F5` | `LightGBM` | 0.0066 | 0.0076 | -0.6345 | 0.1215 | 0.601 |
| `P6_F5` | `Ridge` | 0.0087 | 0.0111 | -2.7565 | 0.1521 | 1.385 |
| `P7_F6` | `LightGBM` | 0.0049 | 0.0058 | -0.1259 | 0.0004 | 0.323 |
| `P7_F6` | `Ridge` | 0.0179 | 0.0191 | -2.8686 | -0.1451 | 1.188 |
| `P8_PhysDiff` | `LightGBM` | 0.0067 | 0.0077 | -0.4091 | 0.1171 | 0.543 |
| `P8_PhysDiff` | `Ridge` | 0.1239 | 0.2514 | -6535.4402 | 0.2696 | 43.363 |
| `P9_PhysDiff_Proto` | `LightGBM` | 0.0068 | 0.0077 | -0.2680 | 0.2459 | 0.513 |
| `P9_PhysDiff_Proto` | `Ridge` | 0.1203 | 0.2402 | -5952.8226 | 0.1794 | 39.958 |
| `P10_AbsVIQ_PhysDiff` | `LightGBM` | 0.0060 | 0.0070 | -0.2227 | 0.1349 | 0.381 |
| `P10_AbsVIQ_PhysDiff` | `Ridge` | 0.1900 | 0.3887 | -16270.1483 | 0.2515 | 65.044 |
| `P11_All` | `LightGBM` | 0.0060 | 0.0071 | -0.2089 | 0.1664 | 0.386 |
| `P11_All` | `Ridge` | 0.0701 | 0.1349 | -1525.6370 | 0.2394 | 25.732 |

## 2. 关键对照实验：方向消融、Signed vs Abs-only、Matched vs Unmatched

| Contrast / Target | Spec A vs Spec B (Regressor) | MAE A | MAE B | R2_within A | R2_within B |
|---|---|---:|---:|---:|---:|
| `Y_B3_short` | `P4_F3__signed_full` vs `P4_F3__abs_only` (`Ridge`) | 0.0250 | 0.0159 | -189.4905 | -7.7292 |
| `Y_B3_short` | `P5_F4__signed_full` vs `P5_F4__abs_only` (`Ridge`) | 0.0092 | 0.0110 | -7.2781 | -1.2497 |
| `Y_B3_short` | `P8_PhysDiff__signed_full` vs `P8_PhysDiff__abs_only` (`Ridge`) | 0.0253 | 0.0163 | -628.0958 | -13.2321 |
| `Y_B3_short` | `P4_F3__unmatched` vs `P4_F3__matched` (`Ridge`) | 0.0250 | 0.0204 | -189.4905 | -123.7375 |
| `Y_B3_short` | `P5_F4__unmatched` vs `P5_F4__matched` (`Ridge`) | 0.0092 | 0.0136 | -7.2781 | -53.9661 |
| `Y_B3_short` | `P8_PhysDiff__unmatched` vs `P8_PhysDiff__matched` (`Ridge`) | 0.0253 | 0.0220 | -628.0958 | -134.7277 |
| `Y_B3_short` | `P8_PhysDiff` vs `P8_PhysDiff__chg_only` (`Ridge`) | 0.0253 | 0.0331 | -628.0958 | -82.9350 |
| `Y_B3_short` | `P8_PhysDiff` vs `P8_PhysDiff__dis_only` (`Ridge`) | 0.0253 | 0.0200 | -628.0958 | -52.5257 |
| `Y_B3_short` | `P4_F3__signed_full` vs `P4_F3__abs_only` (`LightGBM`) | 0.0086 | 0.0095 | -1.1810 | -1.4729 |
| `Y_B3_short` | `P5_F4__signed_full` vs `P5_F4__abs_only` (`LightGBM`) | 0.0074 | 0.0092 | -0.9731 | -4.2754 |
| `Y_B3_short` | `P8_PhysDiff__signed_full` vs `P8_PhysDiff__abs_only` (`LightGBM`) | 0.0079 | 0.0088 | -0.6860 | -2.9930 |
| `Y_B3_short` | `P4_F3__unmatched` vs `P4_F3__matched` (`LightGBM`) | 0.0086 | 0.0103 | -1.1810 | -1.5716 |
| `Y_B3_short` | `P5_F4__unmatched` vs `P5_F4__matched` (`LightGBM`) | 0.0074 | 0.0078 | -0.9731 | -0.6499 |
| `Y_B3_short` | `P8_PhysDiff__unmatched` vs `P8_PhysDiff__matched` (`LightGBM`) | 0.0079 | 0.0083 | -0.6860 | -1.5213 |
| `Y_B3_short` | `P8_PhysDiff` vs `P8_PhysDiff__chg_only` (`LightGBM`) | 0.0079 | 0.0117 | -0.6860 | -1.4895 |
| `Y_B3_short` | `P8_PhysDiff` vs `P8_PhysDiff__dis_only` (`LightGBM`) | 0.0079 | 0.0079 | -0.6860 | -1.8830 |
| `Y_B1` | `P4_F3__signed_full` vs `P4_F3__abs_only` (`Ridge`) | 0.1055 | 0.0480 | -150.8284 | -5.2180 |
| `Y_B1` | `P5_F4__signed_full` vs `P5_F4__abs_only` (`Ridge`) | 0.0365 | 0.0388 | -2.4148 | -3.1903 |
| `Y_B1` | `P8_PhysDiff__signed_full` vs `P8_PhysDiff__abs_only` (`Ridge`) | 0.0696 | 0.0557 | -34.2487 | -15.0709 |
| `Y_B1` | `P4_F3__unmatched` vs `P4_F3__matched` (`Ridge`) | 0.1055 | 0.0882 | -150.8284 | -89.9827 |
| `Y_B1` | `P5_F4__unmatched` vs `P5_F4__matched` (`Ridge`) | 0.0365 | 0.0624 | -2.4148 | -279.4130 |
| `Y_B1` | `P8_PhysDiff__unmatched` vs `P8_PhysDiff__matched` (`Ridge`) | 0.0696 | 0.0699 | -34.2487 | -17.3724 |
| `Y_B1` | `P8_PhysDiff` vs `P8_PhysDiff__chg_only` (`Ridge`) | 0.0696 | 0.1354 | -34.2487 | -118.0284 |
| `Y_B1` | `P8_PhysDiff` vs `P8_PhysDiff__dis_only` (`Ridge`) | 0.0696 | 0.0634 | -34.2487 | -25.1360 |
| `Y_B1` | `P4_F3__signed_full` vs `P4_F3__abs_only` (`LightGBM`) | 0.0382 | 0.0367 | -1.1839 | -0.7512 |
| `Y_B1` | `P5_F4__signed_full` vs `P5_F4__abs_only` (`LightGBM`) | 0.0295 | 0.0393 | -0.8731 | -2.7580 |
| `Y_B1` | `P8_PhysDiff__signed_full` vs `P8_PhysDiff__abs_only` (`LightGBM`) | 0.0319 | 0.0413 | -3.3834 | -0.4932 |
| `Y_B1` | `P4_F3__unmatched` vs `P4_F3__matched` (`LightGBM`) | 0.0382 | 0.0425 | -1.1839 | -0.7500 |
| `Y_B1` | `P5_F4__unmatched` vs `P5_F4__matched` (`LightGBM`) | 0.0295 | 0.0326 | -0.8731 | -1.1710 |
| `Y_B1` | `P8_PhysDiff__unmatched` vs `P8_PhysDiff__matched` (`LightGBM`) | 0.0319 | 0.0345 | -3.3834 | -3.1250 |
| `Y_B1` | `P8_PhysDiff` vs `P8_PhysDiff__chg_only` (`LightGBM`) | 0.0319 | 0.0334 | -3.3834 | -0.7751 |
| `Y_B1` | `P8_PhysDiff` vs `P8_PhysDiff__dis_only` (`LightGBM`) | 0.0319 | 0.0362 | -3.3834 | -2.5925 |
| `Y_A` | `P4_F3__signed_full` vs `P4_F3__abs_only` (`Ridge`) | 0.0770 | 0.0751 | -40.7771 | -51.3318 |
| `Y_A` | `P5_F4__signed_full` vs `P5_F4__abs_only` (`Ridge`) | 0.0514 | 0.0567 | -9.7145 | -4.3377 |
| `Y_A` | `P8_PhysDiff__signed_full` vs `P8_PhysDiff__abs_only` (`Ridge`) | 0.1055 | 0.0648 | -22.4288 | -52.0602 |
| `Y_A` | `P4_F3__unmatched` vs `P4_F3__matched` (`Ridge`) | 0.0770 | 0.0696 | -40.7771 | -10.5777 |
| `Y_A` | `P5_F4__unmatched` vs `P5_F4__matched` (`Ridge`) | 0.0514 | 0.0569 | -9.7145 | -6.3734 |
| `Y_A` | `P8_PhysDiff__unmatched` vs `P8_PhysDiff__matched` (`Ridge`) | 0.1055 | 0.0796 | -22.4288 | -17.4011 |
| `Y_A` | `P8_PhysDiff` vs `P8_PhysDiff__chg_only` (`Ridge`) | 0.1055 | 0.0592 | -22.4288 | -18.8938 |
| `Y_A` | `P8_PhysDiff` vs `P8_PhysDiff__dis_only` (`Ridge`) | 0.1055 | 0.0604 | -22.4288 | -7.6201 |
| `Y_A` | `P4_F3__signed_full` vs `P4_F3__abs_only` (`LightGBM`) | 0.0515 | 0.0511 | -3.4255 | -4.2303 |
| `Y_A` | `P5_F4__signed_full` vs `P5_F4__abs_only` (`LightGBM`) | 0.0505 | 0.0478 | -4.2746 | -2.9591 |
| `Y_A` | `P8_PhysDiff__signed_full` vs `P8_PhysDiff__abs_only` (`LightGBM`) | 0.0447 | 0.0465 | -1.4557 | -4.2709 |
| `Y_A` | `P4_F3__unmatched` vs `P4_F3__matched` (`LightGBM`) | 0.0515 | 0.0500 | -3.4255 | -2.2034 |
| `Y_A` | `P5_F4__unmatched` vs `P5_F4__matched` (`LightGBM`) | 0.0505 | 0.0444 | -4.2746 | -2.0374 |
| `Y_A` | `P8_PhysDiff__unmatched` vs `P8_PhysDiff__matched` (`LightGBM`) | 0.0447 | 0.0487 | -1.4557 | -1.5109 |
| `Y_A` | `P8_PhysDiff` vs `P8_PhysDiff__chg_only` (`LightGBM`) | 0.0447 | 0.0467 | -1.4557 | -1.9320 |
| `Y_A` | `P8_PhysDiff` vs `P8_PhysDiff__dis_only` (`LightGBM`) | 0.0447 | 0.0393 | -1.4557 | -1.3480 |

## 3. 代表性物理特征关联稳定性（域内 vs 跨域整体 vs 控制域均值）

| Feature | Target | MATR Pearson | HUST Pearson | ISU Pearson | Within-Domain De-meaned Pearson | Pooled Overall Pearson |
|---|---|---:|---:|---:|---:|---:|
| `f3_dis_10v100_dQV_unmatched_logvar` | `Y_A` | +0.167 | +0.586 | -0.157 | -0.169 | -0.545 |
| `f3_dis_10v100_dQV_unmatched_logvar` | `Y_B1` | -0.638 | -0.433 | -0.793 | -0.648 | -0.053 |
| `f3_dis_10v100_dQV_unmatched_logvar` | `Y_B3_short` | -0.696 | -0.472 | -0.789 | -0.615 | -0.134 |
| `f3_dis_10v100_dqV_unmatched_logvar` | `Y_A` | +0.142 | +0.572 | -0.318 | -0.207 | -0.503 |
| `f3_dis_10v100_dqV_unmatched_logvar` | `Y_B1` | -0.641 | -0.435 | -0.615 | -0.511 | -0.343 |
| `f3_dis_10v100_dqV_unmatched_logvar` | `Y_B3_short` | -0.697 | -0.473 | -0.562 | -0.492 | -0.371 |
| `f4_dis_10v100_dVq_unmatched_mean` | `Y_A` | -0.096 | +0.678 | +0.000 | +0.070 | +0.495 |
| `f4_dis_10v100_dVq_unmatched_mean` | `Y_B1` | +0.638 | -0.645 | +0.605 | +0.413 | +0.197 |
| `f4_dis_10v100_dVq_unmatched_mean` | `Y_B3_short` | +0.680 | -0.676 | +0.667 | +0.465 | +0.326 |
| `f2_dis_dq_10_100` | `Y_A` | +0.355 | +0.585 | +0.607 | +0.530 | +0.742 |
| `f2_dis_dq_10_100` | `Y_B1` | +0.311 | -0.621 | +0.280 | +0.246 | +0.352 |
| `f2_dis_dq_10_100` | `Y_B3_short` | +0.131 | -0.642 | +0.281 | +0.216 | +0.315 |
| `f1_dis_V_mean` | `Y_A` | -0.517 | -0.516 | -0.086 | -0.087 | -0.067 |
| `f1_dis_V_mean` | `Y_B1` | +0.325 | +0.401 | +0.633 | +0.345 | -0.342 |
| `f1_dis_V_mean` | `Y_B3_short` | +0.494 | +0.411 | +0.693 | +0.403 | -0.251 |
| `f1_log_Q_ref` | `Y_A` | +0.934 | +0.911 | +0.016 | -0.052 | -0.410 |
| `f1_log_Q_ref` | `Y_B1` | -0.161 | -0.047 | -0.861 | -0.653 | +0.138 |
| `f1_log_Q_ref` | `Y_B3_short` | -0.231 | -0.067 | -0.889 | -0.604 | +0.040 |
| `f6_dis_r_mean` | `Y_A` | -0.912 | -0.040 | +0.103 | +0.073 | +0.100 |
| `f6_dis_r_mean` | `Y_B1` | +0.189 | -0.060 | +0.602 | +0.464 | +0.497 |
| `f6_dis_r_mean` | `Y_B3_short` | +0.292 | -0.063 | +0.599 | +0.414 | +0.426 |
