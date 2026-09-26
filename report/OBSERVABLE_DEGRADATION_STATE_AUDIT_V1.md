# Observable Degradation State Audit V1

## Scope

- 仅读取 `cache/fold_corpora/*.npz`；每个 Li LODO fold 只取 `split==train` 的 source-train batteries。
- 未读取 `soh_trajectory` 或 `trajectory_mask`，未修改 clean corpus、split 或正式结果。
- 统计脚本：`scripts/audit_observable_degradation_state_v1.py`。

## Early clamp duplication

- **Δ5 与 Δfirst**：10 个 fold 均为 `1.000000–1.000000`，合并有效行比例为 `1.000000`。
- **Δ25 与 Δfirst**：10 个 fold 均为 `1.000000–1.000000`，合并有效行比例为 `1.000000`。

这验证了当前代码的 clamp 事实：前 5 个可见位置的 Δ5、前 25 个可见位置的 Δ25，在对应早期区间逐维退化为相对首周期差分。论文中不能把这些位置全部描述为真实固定 lag 差分。

## State distribution and rank

- 每个 fold 的 11D state 均为 full effective rank（`11–11`）；没有维度达到近零方差阈值 `1e-8`。
- 中心化 state matrix condition number 范围 `18.868–37.732`；这是数值条件性描述，不是显著性检验。
- 每个 fold 的均值、标准差和 IQR 见 `results/ods_audit_v1/per_fold_state_stats.csv`。
- Pearson/Spearman 与 |rho|≥0.95 redundancy flags 见 `results/ods_audit_v1/state_pairwise_correlation.csv`；本次 pooled source-train 行级计算没有标记 |rho|≥0.95 的 pair。

## Interpretation boundary

- early clamp duplication 是确定性的结构事实；它不等于模型性能增益或显著性。
- 行级 state matrix 没有降秩，不代表 state 各路径无 shortcut；state summary 与 modulation 的独立贡献仍需按 prompt 的六变体 validation-only development 和 sealed evaluation 判断。
- 本报告不包含 outer-test 指标，也不启动 Na/Zn 或三种子实验。
