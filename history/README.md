# 历史实验证据

`legacy_evidence/` 保存决定当前模型与协议所必需的旧实验报告、决策 JSON、审计与小型汇总 CSV。它们不是当前论文主表的数据源。

## 顺序

1. `pcsa_universality_audit_v1`：发现收益条件性，并识别旧 LoRA split 的表示层泄漏。
2. `pcsa_leakage_safe_mechanism_v1`：重建 fold-specific source-only LoRA/features；support-aware gate 被反证。
3. `pcsa_clean_functional_mechanism_v1`：单 seed 功能消融。
4. `relative_pcsa_selected_multiseed_v1`：HUST/Stanford 多种子机制确认，得到负/部分支持结论。
5. `residual_principle_audit_v1`：加法与乘法 GRU residual 等价性审计。
6. `final_candidate_clean_paperlock_v1`：GRU candidate 的三折三种子 paper-lock。
7. `cross_chemistry_zero_shot_v1`：早期跨体系实验，主要用于说明 GRU/PCSA 边界。
8. `cross_chemistry_baselines_repaired_v1`：旧跨体系 baseline；协议与当前正式矩阵不同。
9. `family_exclusive_official_baselines`：旧三折 baseline；不可替代当前 10-dataset 三种子矩阵。

## 使用规则

- 先读每个报告的 protocol/validity 字段。
- 历史数字不可与 `results/` 的当前正式数字直接拼表。
- 标有 contaminated、superseded、single-seed 或 historical-only 的结果只能用于诊断。
- 大型 bootstrap 样本、checkpoint、特征和原始预测未提交；保留的是足以复核决策的摘要。
