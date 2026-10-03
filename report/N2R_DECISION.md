# N2R 决策

## 最终状态

**N2R_LOCAL_GAIN_ONLY**

## 证据链

1. P0 结构审计通过，输入、delta 构造、权重共享、数值稳定性和外测封存检查均通过。
2. R0 复用 N1A-V4/N2-C0 的已验证开发结果。
3. R1→R2 平均 +0.0626539956 pp，但仅 1/4 折，Gate D 失败。
4. R2→R3 平均 +0.0444054343 pp，4/4 折，Gate F 通过。
5. R0→R3 平均 -0.0321866912 pp，仅 1/4 折，Gate P 失败。
6. R3 的 gate 按周期近静态，表示 delta 分支虽非同一但没有带来对 R0 的可靠整体优势。

## 保留结论

R0 Global Conv morphology encoder 仍是当前 backbone。N2R 的正面结果只支持“adaptive fusion 在 R2 上有局部预测增益”，不支持跨折 deformation promotion、R3 全局 promotion 或物理机理解释。

## 后续边界

本轮不运行多种子，不开启正式 outer test。下一阶段应从 R0 出发，预注册新的 backbone 对比或针对跨折不稳定性进行控制实验。
