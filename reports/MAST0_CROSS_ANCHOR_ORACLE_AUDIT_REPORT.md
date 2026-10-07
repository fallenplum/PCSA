# MAST-0 Cross-Anchor Oracle Audit

## 目的

本轮不训练 MAST-Net，也不修改现有模型。审计两个前置问题：

1. 多 cutoff 的真实 SOH transition 是否满足路径组合恒等式；
2. 真实 transition curve 是否存在足够低维的结构，值得尝试 anchored basis decoder。

对于 cutoff (K_a<K_b) 和共同目标 cycle (t)，使用真实 SOH 构造：

\[
\Delta(K,t)=S_t-S_K.
\]

再检查：

\[
\Delta(K_a,t)-(S_{K_b}-S_{K_a})-\Delta(K_b,t)=0.
\]

协议索引与现有 canonical K=100 实现一致：(S_K) 使用数组位置 `K-1`，未来目标 (t) 使用 `trajectory[t]`。

## 数据边界

- LODO development folds：HUST、ISU_ILCC、RWTH、MATR。
- 仅使用每个 fold 的 source-train 电池。
- cutoffs：25、50、75、100。
- cutoff pairs：六组 ((25,50),(25,75),(25,100),(50,75),(50,100),(75,100))。
- target cycles：200、300、500、1000、2000。
- SOH 使用 `0.8 + 0.2 * encoded_SOH` 解码。
- 不访问 outer-test，不使用 target-domain 标签，不训练模型。

## Oracle 恒等式结果

共得到 **30,450** 条 battery-pair-target 记录，120 个 coverage cells 全部有有效电池。

| 指标 | 结果 |
|---|---:|
| 最大绝对恒等式残差 | 0.0 |
| 平均绝对恒等式残差 | 0.0 |
| 恒等式容差 | (1\times10^{-6}) |
| coverage cells | 120/120 |

这说明真实观测轨迹满足 cross-anchor path composition。这个结果是数据恒等式的可计算验证，**不能直接证明训练后的预测器会满足该约束**；它也不能证明 consistency loss 会降低 LODO MAPE。

## Anchored transition basis 可行性诊断

对每个 cutoff，取完整可用的 transition curve：

\[
[\Delta(K,25),\Delta(K,50),\Delta(K,100),\Delta(K,200),\Delta(K,400),\Delta(K,800)],
\]

在 source-train 电池上进行中心化 SVD。该表是描述性统计，没有预注册通过阈值。

| Cutoff | 平均完整曲线数 | Rank-1 explained variance | Rank-2 | Rank-4 |
|---:|---:|---:|---:|---:|
| 25 | 126.0 | 0.8577 | 0.9538 | 0.9939 |
| 50 | 118.5 | 0.8528 | 0.9508 | 0.9865 |
| 75 | 106.3 | 0.8456 | 0.9389 | 0.9893 |
| 100 | 97.3 | 0.8535 | 0.9455 | 0.9880 |

初步结果显示，低秩 transition 表示具有可行性：rank-2 平均解释约 93.9%–95.4% 的中心化曲线方差，rank-4 约 98.7%–99.4%。这支持继续评估固定 smooth basis 或小型 anchored basis decoder，但不支持直接宣称它会优于 direct head。

## 结论边界

### 支持的结论

- **多 anchor 的真实 transition 具有严格的路径组合结构。**
- **transition curve 存在明显低维统计结构，basis decoder 值得做最小 matched test。**

### 尚未回答的问题

- 普通 direct predictor 在不同 cutoff 上的预测是否违反该恒等式；
- consistency loss 是否能减少预测 inconsistency；
- structured decoder 是否改善 MAPE、长 horizon 或跨域稳定性。

## 下一步建议

下一步只做一个最小实验：固定现有 GlobalConv + Transformer encoder，使用相同 anchor 和训练预算，比较：

1. direct anchored head；
2. 参数匹配的 anchored basis decoder；
3. 同一 decoder 加 cross-anchor consistency loss。

先在 cutoff (K\in\{25,50,75,100\}) 的 source-train/source-validation matched protocol 上验证，再决定是否扩展到完整 MAST-Net。

## 文件

- [锁定协议](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/configs/MAST0_CROSS_ANCHOR_ORACLE_LOCK.json)
- [运行脚本](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/scripts/run_mast0_cross_anchor_oracle_audit.py)
- [审计脚本](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/scripts/audit_mast0_cross_anchor_oracle.py)
- [恒等式逐条结果](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/results/mast0_cross_anchor_oracle/identity_rows.csv)
- [覆盖率结果](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/results/mast0_cross_anchor_oracle/identity_coverage.csv)
- [低秩诊断](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/results/mast0_cross_anchor_oracle/basis_rank_summary.csv)
- [审计 JSON](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/results/mast0_cross_anchor_oracle/MAST0_AUDIT.json)

