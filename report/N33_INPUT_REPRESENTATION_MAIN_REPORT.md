# N33 输入表示验证报告

## 结论

N33 的 P1 单种子筛选完成了预注册的 `6 cells × 4 outer/inner tasks = 24 fits`。按锁定门禁，**P2 多种子不开放，N33 在当前协议下停止**。原因不是训练失败，而是表示变换和 patch 位置没有达到独立增益门槛。

## 固定协议

- 主干：原始 SADT 路径、四层 pre-norm Transformer、原始 direct 128-query head 和 SOH100 anchor；这些部分未改动。
- 训练选择：source-validation best checkpoint；optimizer、batch size、40 epoch 上限、patience 和数据切分复用 N32 锁定协议。
- 任务：`outer_HUST__inner_ISU_ILCC`、`outer_ISU_ILCC__inner_MATR`、`outer_RWTH__inner_Stanford_2`、`outer_MATR__inner_Tongji`。
- P1 seed：2024。未访问 outer target，未保存 checkpoint、预测张量或额外大文件。

候选局部支路均为 814,500 个参数和 814,500 个 active 参数。B0 原始 SADT 为 807,652 个参数；因此 M0 是等容量空输入控制，C1–C4 之间严格参数匹配。

## Cell 定义

| Cell | 局部曲线输入 | Patch 位置 | 作用 |
|---|---|---|---|
| B0_SADT | 无新增局部支路 | 原始主干位置 | 精确基线 |
| M0_NULL_POS | 全零 V/I/Q | 保留等大小位置参数库 | 容量和优化控制 |
| C1_ABS_POS | 原始绝对 V/I/Q patch | 保留 | 绝对曲线 + 位置 |
| C2_ABS_NOPOS | 原始绝对 V/I/Q patch | 去除 patch identity | 位置控制 |
| C3_DELTA_POS | 相对首五圈的 V/I/Q | 保留 | 相对退化 + 位置 |
| C4_DELTA_NOPOS | 相对首五圈的 V/I/Q | 去除 patch identity | 相对退化位置控制 |

所有新增 correction projection 零初始化，因此训练初始时六个 cell 的输出与 B0 完全一致。

## P1 结果

| Cell | inner-holdout macro MAPE (%) | 相对 B0 (pp) |
|---|---:|---:|
| B0_SADT | 3.195469 | 0 |
| M0_NULL_POS | 3.185215 | +0.010253 |
| C1_ABS_POS | 3.189734 | +0.005735 |
| C2_ABS_NOPOS | 3.189316 | +0.006153 |
| C3_DELTA_POS | 3.177154 | +0.018315 |
| C4_DELTA_NOPOS | 3.177208 | +0.018261 |

这里的“增益”定义为 `B0 MAPE - candidate MAPE`，正值表示 candidate 更低。

### 任务级配对结果

- M0 相对 B0：平均 `+0.01025 pp`，3/4 task 正向；未达到预注册 `≥0.03 pp` capacity-control gate。
- C1 相对 B0：四个任务均为正，但平均仅 `+0.00574 pp`，没有达到候选增益门槛。
- C2 相对 B0：四个任务均为正，平均 `+0.00615 pp`；C1 与 C2 的差仅 `+0.00042 pp`，不支持 patch 位置带来可重复的独立收益。
- C3 相对 B0：平均 `+0.01831 pp`，3/4 task 正向；`outer_ISU_ILCC__inner_MATR` 退化 `0.07728 pp`，未达到 `+0.03 pp` screening gate。
- C4 相对 B0：平均 `+0.01826 pp`，与 C3 几乎相同；C3 相对 C4 的差仅 `-0.00005 pp`，不支持位置保留的增益。

## 门禁判定

| 门禁 | 结果 | 证据 |
|---|---|---|
| 24/24 fit 完成 | PASS | `P1_COMPLETION.json` |
| 输出初始等价 | PASS | 最大差异 0 |
| 候选参数严格匹配 | PASS | 814,500 / 814,500，spread 0 |
| 数据隔离 | PASS | inherited N32 split audit；outer target 未访问 |
| capacity-control gain | FAIL | M0 仅 +0.01025 pp |
| patch-position gain | FAIL | C1-C2 仅 +0.00042 pp；C3-C4 约 -0.00005 pp |
| relative-representation gate | FAIL | C3 平均 +0.01831 pp，且一任务明显退化 |

## 解释边界

本轮支持的结论是：在当前 SADT 主干、四个 LODO 任务、单种子和现有训练预算下，**相对首五圈的简单 delta 表示没有形成足够稳定的独立泛化增益，patch 位置显式参数也没有可检测的增益**。C3/C4 比 B0 略低的数值不足以支撑继续做多种子确认，因为它没有通过预注册筛选门槛，且收益主要被任务间异质性抵消。

本轮不能证明原始曲线信息没有价值，也不能证明更强的局部编码器一定无效：M0 的小幅改善说明额外容量/优化动力学本身仍可能贡献约 0.01 pp；本轮只审计了一个轻量、等参数的局部 patch 支路。

## 文件

- 结构审计：`audit/N33_P0_5_STRUCTURAL_AUDIT.json`
- 训前审计说明：`audit/N33_INPUT_REPRESENTATION_AUDIT.md`
- P1 决策：`results/n33_input_representation/N33_P1_DECISION.json`
- P1 汇总：`results/n33_input_representation/summary_by_cell.csv`
- 任务级配对：`results/n33_input_representation/paired_effects.csv`

**最终状态：`N33_STOP_AFTER_P1`。**
