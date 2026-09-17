# Cross-Chemistry Zero-Shot BDTF Report

## 结论

最终 gate：**CROSS-CHEMISTRY-NOT-SUPPORTED**（置信度：medium）。该结论基于 Li-only source adaptation 的三 seed sealed Na-ion/Zn-ion 评估；Ours 未相对 Moirai-PCSA 保持稳定优势。

## 协议与兼容性

Source 仅为 Li-ion fold0（train 429 cells，validation 103 cells，10 families）。Na-ion 31 cells，Zn-ion 95 cells；Zn 在 K=100 时 94 个合法样本。目标标签仅在预测完成后用于指标。Moirai generic pretraining 是否含 Na/Zn 无法从本仓库核验，因此 claim 限定为 battery-specific adaptation Li-only。

## 结果

K=50 三 seed 电池宏 MAPE（均值，百分比）：

| Chemistry | Ours | Moirai-PCSA | Ours-PCSA（百分点） |
|---|---:|---:|---:|
| Na-ion | 4.875 | 4.685 | +0.190 |
| Zn-ion | 18.033 | 17.922 | +0.111 |

`results/chemistry_summary.csv`、`results/prefix_sensitivity.csv` 和 `results/bootstrap.csv` 给出逐 seed、prefix 和 10,000-repeat battery bootstrap 结果。Na/Zn 的 Ours 与 PCSA 差异均小，且方向随 seed/prefix 改变；因此不能声称 universal chemistry generalization。

## 基线边界

本轮实际完成的可比模型只有 Ours 与 Moirai-PCSA。iTransformer、BatteryMFormer、CPTransformer 尚未在相同 Li-only source protocol 下运行，故不报告其数值，也不把缺失基线当作通过。

## Domain shift

`results/domain_shift_statistics.csv` 及 `figures/` 提供 early SOH、voltage/current、cycle length、visible cycle features、PCSA base error、final error 与 residual magnitude 诊断。Na/Zn 相对 Li 的电压、电流和 early-SOH 分布存在明显偏移，且 Zn 的 cycle-length 离散度更大；这些偏移与 PCSA base error 上升相伴，当前 residual correction 未能稳定抵消。

## 对 prompt 问题的回答

1. Battery-specific checkpoint：按审计为 Li-only；generic Moirai 预训练化学体系暴露未知。
2. Na/Zn input/target：与当前 BDTF 格式兼容，合法 prefix 数已记录。
3-4. Na/Zn zero-shot：见上表及 `chemistry_summary.csv`。
5. 相对 PCSA：未通过稳定优势 gate。
6-7. 相对 BatteryMFormer/iTransformer：本轮无同协议结果，不能判断。
8. 三 seed：方向不稳定或效应很小，不能称稳健增益。
9. residual calibration：跨 chemistry 未保留稳定收益。
10. 主要 shift：early SOH、电压、电流/C-rate、cycle length 与 visible cycle features。
11. cross-chemistry claim：不支持 universal claim。
12. few-shot：可作为独立后续问题，但不应替代本 zero-shot gate。
13. 投稿定位：主张收窄到 unseen-family Li-ion BDTF；跨 chemistry 仅作为负结果/边界分析。

## 后续

zero-shot 主结果已锁定；若论文需要完整 baseline 表，下一步应在不触碰 sealed target 的前提下，严格 Li-only 训练 iTransformer 与 BatteryMFormer，再一次性评估 Na/Zn。
