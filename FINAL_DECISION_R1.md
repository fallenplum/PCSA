# FINAL_DECISION_R1

## 当前阶段结论（F0–F2）

1. 上一轮 60-cell mechanism audit 是否可复现？**否（CONFIRMED FACT）。** clean checkout 修复前测试 5/7 失败，旧执行源码未被 SHA 绑定。
2. 是否存在源码 provenance 问题？**是（CONFIRMED FACT）。** manifest commit 与机制 CLI 不一致；旧 dirty source 只能作为候选。
3. checkpoint selection 是否与 K100 主任务一致？**否（CONFIRMED FACT）。** 实际为 all-context MAPE；59 条可重选 history 中 35 条 epoch 不同；旧 checkpoint 缺失。
4. old NoPattern / NoState 是否受到 LayerNorm / zero-slot confound？**存在实现风险（CONFIRMED FACT + code repair）。** pattern-off 已改为 11D；summary-off 已提供无 slot 主路径与 fixed-slot 诊断。
5. battery-specific state information 是否有独立贡献？**UNRESOLVED，F4 尚未完成。**
6. state-conditioned modulation 是否有独立贡献？**UNRESOLVED，F4 尚未完成。**
7. Attention / FFN 哪个位置有效？**UNRESOLVED，F5 被 gate 阻断。**
8. Stage Pyramid 是否有独立贡献？**UNRESOLVED，F8 被 gate 阻断。**
9. DualCoordinate 是否有独立贡献？**UNRESOLVED，F8 被 gate 阻断。**
10. latent degradation delta 是否有独立贡献？**UNRESOLVED，F9 被 gate 阻断。**
11. CPTransformer-PCSA 跨 backbone 增益由哪些已确认机制共同解释？**只能确认整体 package 组成，不能拆成单模块因果（CONFIRMED FACT）。**
12. 当前是否具备足够证据把 PCSA 重构成完整新网络？**否。**
13. 缺的最关键证据是什么？**F4 中 TrueState 对 TrainMean/Shuffle 的 matched-state、同参数量同 LayerNorm、K100 sealed evaluation 结果。**

F5/F6/F8/F9 只有在 F4 通过后才允许启动。
