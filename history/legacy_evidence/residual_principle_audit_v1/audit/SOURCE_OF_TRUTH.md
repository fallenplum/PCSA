# Residual Principle Audit v1: Source of Truth

本目录唯一对应的实验依据是：

`experiments/tsfm_paperlock_v1/RESIDUAL_PRINCIPLE_AUDIT_ADDITIVE_VS_MULTIPLICATIVE_SOL_PROMPT_CN.md`

本轮只回答一个问题：在冻结 Candidate A 的 backbone、PCSA、输入特征、训练预算和 family-exclusive split 后，GRU residual 的 additive operator 与 multiplicative operator 哪一个更适合 SOH trajectory forecasting。

## 复用的冻结主线

- 主线：Battery-LoRA Moirai + PCSA visible-pattern dual-coordinate decoder + integrated causal GRU residual adapter。
- 输入特征：各 fold 的 `candidate_a_family_exclusive_v1/fold*/moirai_lora_cycle_features.npz`。
- PCSA 预测：各 fold 的 `candidate_a_family_exclusive_v1/fold*/pcsa_predictions`。
- PCSA head checkpoint：各 fold 的 `pcsa_visible_pattern_dual_coordinate/best_model.pt`。
- 原始 Candidate A 结果不被覆盖，本轮所有新文件仅写入 `residual_principle_audit_v1/`。

## 版本

- 当前 git commit：`c67c617ff97e10702f0785eab8052ac3b5e390a0`。
- 工作区在启动本轮前已存在用户/历史改动；这些改动不属于本轮，也不被恢复或删除。
- prompt SHA256：`4C6A8C87A6F179DB492475C4BC863836C4C4704A3BCF3126DF9E7F3B13EAB6B4`。

## 结果解释边界

指标是 100 个 early prefixes 下未来 SOH trajectory 点的 point-weighted MAPE；本轮不是 EOL/RUL MAPE。主汇总指标为 held-out family macro MAPE，同时保留 micro、per-family 和 per-cell 结果。

只有本目录中 R0/R1/R2 的 validation lock、sealed test、paired bootstrap、residual target statistics 和要求的汇总文件都真实生成后，才对 multiplicative 是否得到支持作结论。
