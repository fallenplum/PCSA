# SAED0 输入语义审计

## 结论

规范曲线张量为 `[battery, cycle, channel, sample] = [*, 100, 4, 300]`。通道 0/1/2 分别是 voltage/current/capacity；通道 3 是规范文档定义的 normalized within-cycle coordinate，不能在没有额外证据时改称实测 SOC。M1 因此使用 `[V, I, Q, normalized_coordinate]`，不创造第二套 SOC。

`cycle_features[...,0:2]` 是现有 BatteryMFormer 兼容预处理生成的 CE/EE。规范语料没有 temperature、统一 C-rate 或 protocol metadata；nominal capacity 字段存在，但 M1 不把它作为输入。

## 参考曲线与泄漏边界

M1 的 battery-specific reference 固定为每个 battery 的前 5 个可见周期平均，global control 的 reference 只从 source-train batteries 计算。所有模型输入只读取 cycles 1–100；EOL、future mask、future SOH、target-domain statistics 均不进入输入。

## 导数稳定性

导数审计在四个 development fold 的 source-train 行上计算。有限差分加入固定 epsilon；小分母比例超过 5% 的导数被标记不稳定。M1 screen 不加入导数通道，避免把 derivative 数值处理和 reference-relative hypothesis 混在一个比较中；审计结果保存在 `SAED0_PROTOCOL_AUDIT.json`，供 M2 决定是否使用。

## 逐 fold 摘要

| Fold | source-train batteries | first 5 available | nominal capacity finite |
|---|---:|---|---:|
| HUST | 480 | True | 1.000000 |
| ISU_ILCC | 392 | True | 1.000000 |
| RWTH | 477 | True | 1.000000 |
| MATR | 427 | True | 1.000000 |

## Claim boundary

该审计只证明输入字段、派生规则和可见性边界；它不证明任何 microscopic SEI/LLI/LAM state 已被观测或识别。后续应使用 thermodynamic-oriented / kinetic-oriented 等保守术语。
