# 本机完整 baseline 运行时间估计

历史估计对象是 6 个模型、10 个 Li LODO 数据集、3 seeds，共 180 个训练单元；目标硬件为 RTX 4060 Laptop 8 GB。

- 串行训练中心估计：190.84 小时，即连续 7.95 天。
- 加 15% 调度/评估开销：中心估计 9.14 天。
- 四分位规划区间：7.25–12.22 天。
- 当时估计的安全低显存并行方案：约 8.0–8.5 天。

该估计来自相近但不完全相同的历史 folds，且 early stopping 波动较大，置信度为中。当前实际任务已缩减为 BatteryMFormer、CPTransformer、iTransformer 的 Li+Na/Zn 108 cells，故不能直接把 9.14 天作为当前 ETA。

机器可读源：`audit/LOCAL_BASELINE_RUNTIME_ESTIMATE.json`。
