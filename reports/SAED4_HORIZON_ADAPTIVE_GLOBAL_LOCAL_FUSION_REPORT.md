# SAED-4 — Horizon-Adaptive Global–Local Fusion

## 1. 实验问题

本轮只检验 global history 与 local electrochemical branch 的互补性，并将局部分支的收益与同等参数容量控制分离。三类模型都使用相同的 RAW+SOH 输入、四个 development LODO folds、三个随机种子、AdamW、40 epochs 上限、patience=10 和 direct anchored decoder。

| Cell | Global history | Local / auxiliary branch | Fusion gate |
|---|---|---|---|
| F0 | H0：GlobalConv + 4-layer Transformer | 只读 H0 summary 的 generic branch | static |
| F1 | H0 | SAED3 electrochemical dual-axis local encoder | static |
| F2 | H0 | 与 F1 完全相同的 local encoder | horizon-conditioned |

F0 的 generic branch 参数数与 F1/F2 的 local branch 完全相同。三个 cell 的可训练参数均为 **1,480,452**；F1/F2 共用 local、fusion 和 decoder 的隔离初始化。F1 的 gate 使用零 horizon features，F2 的 gate 使用归一化 horizon 与其平方；direct decoder 两者都使用真实 horizon features。

## 2. 证据链和泄漏边界

- 36 fits：4 folds × 3 seeds × 3 cells。
- source validation 只用于 checkpoint selection 和最终 source-validation macro MAPE。
- outer test 未访问；target-domain labels、EOL/lifetime、future SOH、dataset ID 和 target-domain statistics 均未使用。
- 不保留 checkpoint 或 prediction array；只保留可复核的 manifest、训练顺序 hash、验证指标和 domain-risk 汇总。
- `scripts/audit_saed4_horizon_fusion.py` 的 fail-closed 审计结果为 `PASS`，36/36 fits 完成，结构审计也为 `PASS`。

## 3. 主要结果

指标是 source-validation 的 dataset-macro MAPE（百分比，越低越好）。

| Cell | seed 42 | seed 2024 | seed 3407 | 三种子均值 |
|---|---:|---:|---:|---:|
| F0 | 2.1173 | 2.0826 | 2.0311 | **2.0770** |
| F1 | 2.0320 | 2.0771 | 2.0121 | **2.0404** |
| F2 | 2.0455 | 2.0340 | 2.0000 | **2.0265** |

定义 gain 为右侧 cell MAPE 减左侧 cell MAPE，正值表示左侧更好：

| 对照 | 跨种子平均 gain (pp) | 正向种子数 | 正向 fold 数 |
|---|---:|---:|---:|
| **F2 − F0** | **+0.0505** | **3/3** | **10/12** |
| F1 − F0 | +0.0366 | 3/3 | 9/12 |
| F2 − F1 | +0.0139 | 2/3 | 7/12 |

## 4. 结论

### 4.1 F2 相对 F0

F2 在同等可训练参数预算下，三种子均优于 generic capacity control，平均降低 0.0505 pp，且 12 个 fold 中 10 个正向。这个结果支持：**local branch 带来的信息不能由等参数 generic capacity 完全解释**。当前证据强度为**中等置信度**：增益方向在种子层面稳定，但幅度较小，仍然只来自四个 development domains 的 source-validation。

### 4.2 F1 相对 F0

F1 已经相对 F0 平均降低 0.0366 pp，说明 local electrochemical branch 的主要可识别增益在 static fusion 下已经出现。它不是只由 horizon gate 造成的。

### 4.3 F2 相对 F1

F2 相对 F1 只增加 0.0139 pp，且 seed 42 为负、seed 2024/3407 为正。因此，**horizon-conditioned gate 的独立增益目前是弱到中等证据，不能宣称为稳定机制收益**。下一步若继续，应优先做 gate 的容量/初始化控制和 horizon-wise 分析，而不是继续增加网络模块。

## 5. 风险与限制

- F0 是 summary-only generic branch，因此控制了参数容量和优化通道，但不可能匹配 local branch 的输入张量结构；F2−F0 是信息归因证据，不是机制识别证明。
- source-validation macro MAPE 是选择和报告指标；没有使用 outer target domain，所以本轮不能直接宣称 zero-shot target 泛化提升。
- F2 的 gate 初始 query-axis variation 通过结构审计，但数值很小；因此 F2 与 F1 的差异需要结合 selected-state gate diagnostics 继续审计。
- 三种子结果的均值差距小于 0.1 pp，论文中应报告完整 fold/seed 数值，不应只报告最佳 seed。

## 6. 可复核文件

- 锁定协议：`configs/SAED4_HORIZON_ADAPTIVE_GLOBAL_LOCAL_FUSION_LOCK.json`
- 模型：`src/models/saed4_horizon_fusion/model.py`
- runner：`scripts/run_saed4_horizon_fusion.py`
- audit：`scripts/audit_saed4_horizon_fusion.py`
- 结构审计：`results/saed4_horizon_fusion/SAED4_STRUCTURAL_AUDIT.json`
- 完整审计：`results/saed4_horizon_fusion/SAED4_AUDIT.json`
- 决策汇总：`results/saed4_horizon_fusion/SAED4_DECISION.json`
- 逐 fit 结果：`results/saed4_horizon_fusion/{F0,F1,F2}/{HUST,ISU_ILCC,RWTH,MATR}/seed{42,2024,3407}/`
