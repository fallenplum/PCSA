# R4 AMP 掩码损失异常审计

日期：2026-09-29

## 发现

R4 首次启动的两个 CALCE/FM-ABS 单元在 AMP 开启、batch size=512、预测长度=5000 时连续记录 `train_loss=0.0`。其 `training_fingerprint.json` 记录的首个前向损失也为 `0.0`，因此该批次不能作为正式实验结果。

## 原因

旧实现先把布尔掩码转换为 float16，再计算整个 batch 的掩码和。最大规模的分母约为 `512*5000=2,560,000`，超过 float16 的最大有限值 65504，分母变为 `inf`，有限分子除以该值后被记录为 0。

## 修复与验证

`scripts/run_moirai_battery_adapter_probe.py` 的 `masked_mse` 和 `per_sample_masked_mse` 现在强制使用 float32 做平方误差和掩码归约。修复后相同 CALCE/FM-ABS/seed42 严格单轮验证得到：

- `first_forward_loss=0.5279167294502258`
- `train_loss=0.07879535761652606`
- `val_context_100_mape_percent=3.124919190320146`
- `deterministic_strict=true`, `amp=on`

首次无效单元完整归档在 `results/pcsa_minimality_attribution_r4_invalid_amp_mask_20260929_0200/`，不参与 R4 汇总。正式矩阵使用修复后的源代码哈希重新执行 M0 锁定。
