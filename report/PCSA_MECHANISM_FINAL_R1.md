# PCSA Mechanism Final R1

## 结论摘要

修复后的 16-cell matched-control development matrix 没有支持当前 11D true-state path 的独立贡献。两个 fold 上，`T-Mod_NoSum` 都比结构和参数预算匹配的 `M-Mod_NoSum` 差；summary-only 对照也没有显示 true summary 优势。因此当前证据不支持把 PCSA state-conditioned modulation 包装成已确认的 battery-specific mechanism。

## CONFIRMED FACT

1. 旧 60-cell 不能作为可复现机制证据：源码 provenance 和 checkpoint selection 均存在缺口。
2. 修复后的 F4 matrix 为 16/16 complete，source hashes 一致，K100 validation selection 一致，outer test sealed。
3. `T-Mod_NoSum` vs `M-Mod_NoSum` 平均 delta 为 `-0.09495 pp`；`NoMod_T-Sum` vs `NoMod_M-Sum` 平均 delta 为 `-0.03904 pp`。负值表示 true variant 的 validation MAPE 更高。
4. F5/F6/F8/F9 是 prompt 条件分支，因 F4 gate 未通过而未运行。

## LIKELY EXPLANATION

当前 mean control 在 CALCE/MICH 上更稳定，或 11D observable descriptors 没有在该 conditional computation 中提供额外的 battery-specific information。该解释只适用于本协议的 development evidence。

## UNRESOLVED

尚未证明 Attention/FFN 位置、Stage Pyramid、DualCoordinate 或 latent delta 的独立贡献，也没有 multi-seed confirmation。CPTransformer-PCSA 的已有跨 backbone gain 仍只能解释为整体 structural package 的结果。

## HYPOTHESIS ONLY

如果未来修复后的多 seed、大范围 matched controls 重新显示 true state 优势，才可以再进入 Attention/FFN 和后续结构分解；在此之前不应实现或宣称一个完整的新网络。
