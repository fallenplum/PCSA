# Canonical Protocol Ledger

**锁定状态：`PROTOCOL_SCOPED_NO_GLOBAL_NUMERIC_WINNER`**

本 ledger 将当前证据按 protocol 隔离。只有在 context、数据划分、seed、验证选择、指标和测试策略全部一致时，才允许在同一 protocol 内比较数值。**禁止用 N-series development、canonical-dev、old BDTF 和 canonical paper LODO 的数字做跨协议排名。**

## 1. Protocol 边界

| Protocol | 状态 | 关键边界 | 可否与其他 protocol 数值排名 |
|---|---|---|---|
| `paper_lodo_v1` | 仓库已验证 | 100 cycles、10 个 Li-ion dataset、3 seeds、source-validation selection、sealed one-shot outer LODO | 否 |
| `canonical_crosschem_v1` | 仓库已验证的独立切片 | Na-ion/Zn-ion，100 cycles，3 seeds；当前完整模型为 A0-PM 与 Full | 否 |
| `canonical_dev_v1` | 仅截图上下文 | 截图标为 canonical-dev；仓库未找到对应 artifact | 否 |
| `n_series_development_k100_v1` | 仓库已验证但仅开发 | 100 cycles、5000 horizon、HUST/ISU_ILCC/RWTH/MATR 四折、seed 2024；未打开 outer test | 否 |
| `old_bdtf_v0` | 仅截图上下文 | 截图标为旧 BDTF protocol；仓库未找到对应 artifact | 否 |

## 2. Canonical ledger

| Model | Protocol | 证据状态 | 开发指标 | Seeds | Outer LODO | Na/Zn | 参数量 | 机制证据 |
|---|---|---|---:|---|---|---|---|---|
| A0-PM | `paper_lodo_v1` | repo verified | 未记录 canonical-dev 值 | 42/2024/3407 | 已验证 | 独立 crosschem 切片已验证 | 未在 ledger source 统一记录 | baseline |
| Full PCSA | `paper_lodo_v1` | repo verified | 未记录 canonical-dev 值 | 42/2024/3407 | paper group 90 cells | 独立 crosschem 切片已验证 | 未形成单一 matched 值 | crosschem candidate；机制消融有参数混杂 |
| Final PCSA+GRU | `paper_lodo_v1` | repo verified，但 crosschem 已退役 | 未晋级为 crosschem final | 42/2024/3407 | paper group 90 cells | 未在 canonical crosschem 运行 | 未记录 | 不稳定/退役，不作为 global winner |
| MINIMAL-REL-TRUE | `canonical_dev_v1` | **仅截图** | 1.8536%（截图值） | 截图称当前有限 | 未正式确认 | 未运行 | 493k（截图值） | 截图称 strong anchor；待仓库 provenance |
| N1-C0/H0 | `n_series_development_k100_v1` | repo verified development-only | **1.82731099311123%**（N8A D0、N8.1R R0） | 2024 | 未打开 | 未运行 | active 690,784（约691k）；structural audit total 807,652 | RAW V/I/Q + SOH → GlobalConv → 4-layer Transformer → direct decoder |
| Candidate A | `old_bdtf_v0` | **仅截图** | 未显示 | 5 | 不同协议，未验证 | 未记录 | 118M total（截图值） | 截图称 partial；不可与 canonical 排名 |
| BatteryMFormer | `paper_lodo_v1` | repo verified external baseline | 无单一 canonical-dev 值 | 42/2024/3407 | N0 formal baseline 30 cells | crosschem 未完成 | 未记录 | external baseline |

> 表中“未记录/未验证”不是零，也不是失败；它表示当前证据链没有提供可复核值。

## 3. 同一 protocol 内的已完成判断

### 3.1 Canonical paper / crosschem

- `audit/N0_FORMAL_BASELINE_ACCEPTANCE.json`：BatteryMFormer、CPTransformer、iTransformer 的 canonical baseline 90/90 cells PASS。
- `results/PAPER_GROUP_COMPLETE.json`：A0-PM、Full、Final 的 paper group 90/90 cells complete。
- `results/CROSSCHEM_PAPER_K100.json`：Na-ion 与 Zn-ion 的完整 crosschem cells 是 A0-PM 和 Full；`Full` 被选为该切片 candidate，Final/GRU 退役且不运行。
- 这些结论只适用于 canonical paper/crosschem protocol，不能用来压过 N-series 的 1.8273% development 数字。

### 3.2 N-series development

N8.1R 的 R0 reproduction gate 精确通过：

- R0 sample ERM：1.82731099311123%
- R1 domain-uniform sampling：1.8425879298097954%
- 两者都是同一 N-series development protocol、同一 seed 和四折，因此 R1 不晋级。
- R1 的 source-domain risk std、max risk 和 worst-quartile risk 也均上升；这是开发筛选证据，不是 outer LODO 结论。

N8A CORAL screening 只达到 2/4 positive folds（lambda=1.0），没有满足预注册的 3/4 stop gate，因此不进入后续 alignment 方法扩展。

## 4. Final model lock

本仓库现在锁定的是**协议范围**，不是一个跨 protocol 的“最低数字模型”：

- canonical crosschem slice：`Full PCSA` 作为 candidate lock；Final PCSA+GRU 不再进入该切片。
- canonical-dev：`MINIMAL-REL-TRUE` 仅保留为截图声明的 anchor，直到找到对应仓库 artifact 前不升级为正式证据。
- N-series development：`N1-C0/H0` 是 development anchor；N8.1R R1 和 N8A CORAL 不晋级。
- global numeric winner：**不声明**。

## 5. 风险与下一步

**优势**

- 把 protocol、scope、seed、outer-test 状态和机制证据放进同一可审计入口。
- 明确区分“仓库已验证”和“截图提供但仓库未找到”的数字。
- 保留同 protocol 内的 reproduction gate，同时阻止跨协议误排名。

**劣势与风险**

- MINIMAL-REL-TRUE、Candidate A 的截图信息缺少仓库 artifact，无法形成完整 provenance。
- paper finalization-only coverage 与 N0 formal baseline acceptance 的模型集合不同，不能简单合并成一个总完成率。
- N-series 仍是单 seed、四折 development evidence，不能替代 outer LODO。

下一步若要把截图中的两行升级为正式证据，必须补齐对应 runner、config、split lock、checkpoint/hash、per-fold metrics 和 completion manifest；在此之前维持 `unverified` 标记。
