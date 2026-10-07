# MAST-1 Multi-Anchor State Transition

## 实验目标

本轮用四个 observation cutoff（25、50、75、100 cycles）训练同一个 RAW+SOH GlobalConv + 4-layer Transformer backbone，比较：

- **D0**：direct anchored trajectory head；
- **D1**：固定四项幂基的 anchored transition decoder；
- **D2**：D1 加 cross-anchor transition consistency loss。

训练样本按 battery 分组，每个 batch 同时包含同一电池的四个 cutoff。D2 的一致性项为

\[
\Delta(K_a,t)-(S_{K_b}-S_{K_a})-\Delta(K_b,t),
\]

只使用两个可观测 anchor 和模型输出，没有将 future SOH 标签放入 consistency loss。

## 协议边界

- folds：HUST、ISU_ILCC、RWTH、MATR。
- seed：2024。
- source-train 优化，source-validation 选择。
- 40 epochs，AdamW，学习率 (3\times10^{-4})，weight decay (10^{-4})。
- 指标为四个 cutoff 的 dataset-macro MAPE 等权平均。
- 未访问 outer-test，未使用 target-domain 标签。

## 主结果

| Fold | D0 direct anchored | D1 anchored basis | D2 basis + consistency |
|---|---:|---:|---:|
| HUST | 1.7566% | 2.0783% | 2.0974% |
| ISU_ILCC | 1.6692% | 2.2103% | 2.2956% |
| RWTH | 1.9350% | 2.4200% | 2.3915% |
| MATR | 1.8716% | 2.1300% | 2.1396% |
| **四 fold 均值** | **1.8081%** | **2.2097%** | **2.2310%** |

D0 在四个 fold 均优于 D1 和 D2：

- D1 相对 D0：**+0.4016 pp**；
- D2 相对 D0：**+0.4229 pp**；
- D2 相对 D1：**+0.0214 pp**。

D2 的 consistency loss 在四个 fold 都实际执行，训练期的 consistency loss 均为正；但它没有转化为预测增益，仅在 RWTH 相对 D1 略有改善。

## 参数审计

| Cell | 参数量 |
|---|---:|
| D0 | 807,652 |
| D1/D2 | 807,960 |

最大差异为 308 个参数（约 0.04%）。因此这是容量近似匹配的比较；不是严格逐参数相等的比较。D1/D2 的差异来自 basis head 的 LayerNorm 和隐藏宽度设置。

## 结论

### 支持的结论

- 在当前固定四项幂基实现下，anchored basis decoder 没有超过 direct anchored head。
- 加入 cross-anchor consistency loss 没有弥补 basis decoder 的损失。
- MAST 的“多 cutoff + transition coordinate”训练链路已经跑通，但本轮没有证明 fixed basis 或 consistency loss 有独立预测价值。

### 不支持的结论

- 不能据此否定所有 state transition decoder；当前只否定了这一个低秩幂基实现及其 consistency 版本。
- 不能把 D0 的表现直接与只用 K=100 的历史结果做严格同协议比较，因为本轮训练分布包含四个 cutoff。

## 停止边界与下一步

当前不继续扩大 basis 阶数、换 spline、加 cross-attention 或做大规模架构搜索。若要继续验证 MAST，最有信息量的下一 cell 是：

> **D3：保留 direct 128-output head，只增加 cross-anchor consistency loss。**

这样可以把“basis decoder 容量/函数族限制”和“consistency objective 是否有效”分开。如果 D3 仍不超过 D0，应停止 MAST consistency 路线；如果 D3 有效，再重新设计 transition decoder。

## 复核文件

- [锁定协议](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/configs/MAST1_MULTI_ANCHOR_TRANSITION_LOCK.json)
- [运行脚本](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/scripts/run_mast1_multi_anchor_transition.py)
- [审计脚本](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/scripts/audit_mast1_multi_anchor_transition.py)
- [汇总结果](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/results/mast1_multi_anchor_transition/summary_per_fold.csv)
- [审计结果](D:/develop/patchtst/battery_ai/_n3m_residual_worktree/results/mast1_multi_anchor_transition/MAST1_AUDIT.json)

