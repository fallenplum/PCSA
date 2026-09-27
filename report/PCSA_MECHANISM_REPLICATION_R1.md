# PCSA Mechanism Replication R1

## 最终状态

F0、F1、F1.2、F2 和 F4 已完成。旧 60-cell 结果继续标记为 `PROVISIONAL / QUARANTINED`；F4 修复后 matched matrix 已真实完成 16/16。F5/F6/F8/F9 没有被强行运行，因为 F4 的 true-state primary gate 未通过。

## 已确认的取证事实

- 旧运行缺少可证明的执行源码字节绑定，旧机制 CLI/API 与 clean checkout 不一致；旧执行源码 provenance 不可完全恢复。
- 旧 60-cell 使用 all-context `mape_percent` 选择，而非 K=100；旧目录没有 checkpoint，不能从旧 history 恢复 test 权重。
- F1.2 同源码 policy diagnostic 已完成，说明 all-context 与 K100 会选择不同 epoch，但该诊断不作机制 claim。
- 修复后 `NoMod_M-Sum` 的 mean summary 独立于 modulation state mode；clean tests 10 passed，py_compile 通过。
- F4 所有 cell 固定 pattern-off、11D normalization、source-train-only mean profile、K100 selection 和 sealed outer test。

## Gate 结果

`T-Mod_NoSum` 相对 `M-Mod_NoSum` 的两折平均 delta（mean control MAPE 减 true MAPE）为 `-0.09495 pp`，两个 fold 均为负；`NoMod_T-Sum` 相对 `NoMod_M-Sum` 平均为 `-0.03904 pp`。因此没有观察到 battery-specific true state 或 true summary 的独立正贡献，F5 gate 为 `FAIL_OR_INCONCLUSIVE`。

## 优势与风险

优势是源码哈希、配置、命令、K100 checkpoint policy、sealed-test 边界和每个 cell 的 manifest 均可审计，且没有 OOM 或失败 cell。风险是开发矩阵只有 CALCE/MICH 和 seed=2024，结果是 validation evidence；不能据此否定所有 latent state 或其他 PCSA 组件。

## 后续边界

按 prompt，F5 Attention/FFN、F6 三 seed 10-fold confirmation、F8 Stage/Dual、F9 latent delta 均登记为 gate 未满足，不生成条件性报告或论文 claim。
