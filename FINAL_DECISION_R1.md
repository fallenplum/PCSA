# FINAL_DECISION_R1

1. **上一轮 60-cell mechanism audit 是否可复现？**
   - 否。旧执行源码未被 manifest 绑定，旧 checkpoint 不存在，且旧 selection policy 不是 K100；旧结果保持 `PROVISIONAL / QUARANTINED`。
2. **是否存在源码 provenance 问题？**
   - 是。旧 run 记录的 commit 不包含实际机制 CLI/API，未记录执行时的源码 SHA。
3. **checkpoint selection 是否与 K100 主任务一致？**
   - 旧结果不一致；修复后的 F4 全部按 validation `context_100_mape_percent` 选择。
4. **old NoPattern / NoState 消融是否受到 LayerNorm / zero-slot confound？**
   - 是，旧路径存在 zero-slot / normalization 混杂风险。修复后使用干净 11D pattern-off conditioner，并对 summary slot 做显式控制。
5. **battery-specific state information 是否有独立贡献？**
   - 在 CALCE/MICH、seed=2024 的 F4 development gate 中未确认；true-state primary comparison 两折均劣于 train-mean control。
6. **state-conditioned modulation 是否有独立贡献？**
   - 未确认。`T-Mod_NoSum` 相对 `M-Mod_NoSum` 平均差为 `-0.09495 pp`（true 更差）。
7. **Attention / FFN 哪个位置有效？**
   - 未判定。F5 因 F4 gate 未通过而未启动。
8. **Stage Pyramid 是否有独立贡献？**
   - 未判定。F8 上游 gate 未满足。
9. **DualCoordinate 是否有独立贡献？**
   - 未判定。F8 上游 gate 未满足。
10. **latent degradation delta 是否有独立贡献？**
    - 未判定。F9 上游 gate 未满足。
11. **CPTransformer-PCSA 的跨 backbone 增益由哪些已确认机制共同解释？**
    - 已确认它包含 pattern、state modulation、state summary、Stage Pyramid、DualCoordinate、latent absolute/first/previous deltas 和 last-SOH anchor；已有增益只能归于整体 structural package，不能拆成单模块因果证据。
12. **当前是否已经具备足够证据把 PCSA 重构成一个完整新网络？**
    - 没有。state mechanism 的 matched-control gate 未通过，且缺少多 seed 与后续组件分解证据。
13. **如果没有，缺的最关键一条证据是什么？**
    - 在修复后源码下，跨更多 fold 和 seed 的 matched-control 实验证明 true battery-specific state 在 K100 主指标上稳定优于 train-mean control；当前两折一 seed 结果反而相反。

## 证据边界

以上数值仅来自 F4 validation K100；16 个 outer-test 均保持 sealed。任何关于 latent state usefulness、Attention/FFN、Stage/Dual 或新网络的延伸解释均属于未解决问题或假设，不是当前结论。
