# SAED3R：History / Decoder 2×2 归因审计

## 协议

本轮锁定 seed 2024，在 HUST、ISU_ILCC、RWTH、MATR 四个 development folds 上运行。H0D0 复用 T1 A1 true-anchor 的正式结果；H1D0、H0D1、H1D1 使用相同的 source-train/source-validation 划分、AdamW、40 epochs、patience 10、query grid 和 SOH 解码。

H0 是 T1 的 GlobalConv + 4-layer Transformer。H1 是 within-cycle local curve regions 加两个 cross-cycle streams。D0 是原 direct anchored head。D1 使用

\[
\hat{Y}_h=SOH_K-L_h^{irr}+R_h^{rev},
\]

其中积分边界是 cycle 100，首个未来点是 cycle 101，\(L^{irr}\) 使用 softplus rate，\(R^{rev}=0.05\tanh(r^{rev})\)，没有额外 horizon ramp。

H1 和 D1 分别用固定隔离初始化，跨另一条轴保持相同。H0D0 的 N1 初始状态哈希与 T1 正式 manifest 一致。所有训练和选择只使用 source validation，未访问 outer test、target-domain label、EOL 或未来 SOH。

## 2×2 结果

| Cell | 含义 | 四折均值 MAPE (%) | 相对 H0D0 (pp) | 正向 folds | active params |
|---|---|---:|---:|---:|---:|
| H0D0 | 原 Transformer + 原 direct anchored head | 1.757861 | — | — | 690,784 |
| H1D0 | 新 dual-axis history + 原 direct head | **1.702463** | **+0.055398** | **4/4** | 788,770 |
| H0D1 | 原 history + signed dynamics decoder | 2.081433 | −0.323572 | 0/4 | 939,234 |
| H1D1 | 新 history + signed dynamics decoder | 2.086744 | −0.328883 | 0/4 | 1,037,220 |

H1D0 的 fold MAPE 分别为 1.645317、1.634628、1.880866、1.649042%。H0D1 和 H1D1 在四个 fold 都高于 H0D0。D1 在 H1 上也没有带来额外收益：H1D1 比 H0D1 再高 0.005311 pp。

## Oracle 与冻结 encoder 诊断

### 单调可行性

对每块 source-validation battery，直接求以 cycle-100 实测 SOH 为上界、未来轨迹非增的精确 MAPE 投影。四折 dataset-macro 平均为 **0.074500%**；unit-weight L2 版本为 0.078683%。这说明严格单调性本身远低于 2% 级误差，不能解释 SAED3 的失败。

### Frozen SAED3 encoder + direct head

由于原 SAED3 没有保留 checkpoint，本轮逐 fold 重放原训练，并验证初始/selected model hash 与原 manifest 全部一致，然后冻结 selected degradation-state encoder，只训练一个 `[z_deg, horizon] → encoded ΔSOH` MLP。四折均值为 **3.261937%**，高于原 SAED3 selected decoder 的 2.131476%。四个 fold 的 frozen encoder 都没有梯度。

这个诊断支持“encoder 表示本身也有问题”的判断；它不是严格的全模型等参数比较，因为 frozen direct head 与原 SAED3 transition decoder 的归纳偏置不同，因此结论置信度为**中等**。

## 结论

1. **当前最有价值的正向信号来自 H1D0**：dual-axis history 在单种子四折上改善 0.055398 pp，四折一致。
2. **signed dynamics decoder 没有独立增益**：在 H0、H1 上都恶化，后续不应继续堆叠这个 decoder。
3. **单调约束不是主要瓶颈**：oracle 误差只有 0.0745%。下一步若继续，应优先审查 H1 表示学习目标、summary bottleneck 和容量匹配，而不是再改 recovery 公式。
4. H1D0 比 H0D0 多约 98k active parameters，因此该改善仍可能混有容量/优化效应；它是 history encoder 候选的支持证据，不是机制的唯一证明。

## 优势与风险

- 优势：H0D0 复用链、H1/D1 跨轴初始化、D1 边界、source-only selection 和 frozen encoder hash 均有独立 receipt；audit 脚本返回 PASS。
- 风险：当前只有 seed 2024；H1D0 不是参数量严格匹配；frozen direct-head oracle 的 decoder 形式与原 SAED3 decoder 不同。不能把本轮结果外推为多种子或 outer LODO 结论。

相关机器可读证据：`results/saed3r_audit/SAED3R_EVIDENCE_CHAIN_AUDIT.json`、`results/saed3_oracles_v2/ORACLE_MONOTONE_FEASIBILITY_V2.json`、`results/saed3_frozen_direct_head_oracle/SAED3_FROZEN_DIRECT_HEAD_ORACLE.json`。
