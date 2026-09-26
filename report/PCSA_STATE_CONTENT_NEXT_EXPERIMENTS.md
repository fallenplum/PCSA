# PCSA State Content — Next Experiments

本文件只记录建议，不启动训练。

## 建议顺序

1. 在核心机制六变体锁定后，优先比较 SOH-only、dynamics-only、no-progress，保持 stage pyramid、dual-coordinate、split、seed 和训练协议不变。
2. 再比较 short/medium/long 多尺度删减，并单独评估 lag=5/25 的替代定义；对 early clamp 区间报告独立指标。
3. 最后审计 latent token delta、StagePyramid 与 DualCoordinate；跨 backbone、Na/Zn 和三种子确认在本阶段之后进行。

## 约束

- 不把 outer-test 用于 state-content 选择。
- 不新增 state encoder、loss、backbone 或数据集。
- 任何结论都需 battery-first、dataset-equal macro 和 paired bootstrap，并把初始化不确定性边界写清。
