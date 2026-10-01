# B6 严格 OOF 完成审计

**PASS**：4 配置 × 3 inner folds × (1 B0 + 2 B5) = 36 fits。

拟合 wall time 总和：3.8572 小时；已记录的最大峰值显存：1069.23 MiB。

优势：电池级留出、fit/meta/heldout 互斥、完整 OOF 覆盖、实际完成 manifest/hash 可追溯。

劣势（风险）：独立 GPU kernel time 与 B0 峰值显存未测量，JSON 为 null；该审计证明完成与数据边界，不证明 B6 性能。

置信度：高（由完整预测数组、36 个完成 manifest 与精确 split cache 验证）。
