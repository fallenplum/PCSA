# PCSA Checkpoint Selection Audit R1 — F1

## 审计对象

对旧 `results/pcsa_core_mechanism_v1/dev/**/**/seed2024/training_history.csv` 做离线 policy 重选，不重训、不读取 outer-test label。旧运行的 `summary.json` 作为实际 best epoch 记录，主指标候选为 `val_context_100_mape_percent`。

## 结果

| 项目 | 结果 |
|---|---:|
| 历史 run | 60 |
| 可用逐 epoch K100 曲线 | 59 |
| K100 曲线不可用 | 1（`CALCE/NP-Both/seed2024`） |
| 旧 best epoch 与 all-context 最小值一致 | 59/59（可用 run） |
| all-context 与 K100 选择相同 epoch | 24/59（40.68%） |
| all-context 与 K100 选择不同 epoch | 35/59 |
| all-context 选中 epoch 的 K100 相对 K100 policy 的平均差 | +0.02799 percentage points |
| 该差值最大绝对值 | 0.13275 percentage points |
| 历史 checkpoint 可恢复性 | 否；目录没有 `best_model.pt` 或逐 epoch checkpoint |

逐 run 表保存在 `results/pcsa_mechanism_forensic_r1/checkpoint_selection_offline.csv`，汇总保存在同目录 JSON。

## 结论

**CONFIRMED FACT：** 旧 runner 的实际选择与 `summary.json` 一致，使用 all-context `mape_percent`；这与 K=100 主指标不一致。59 个可离线重选 run 中只有 24 个 epoch 恰好相同，35 个不同；因此不能将旧 best epoch 当作 K100-selected checkpoint。

**CONFIRMED LIMITATION：** 旧目录只保留 history、summary 和 sealed test 标记，没有 checkpoint。离线重选只能说明 policy 会改变 epoch，不能产生新的 test 数值。

**F1.2 两 fold 重跑：** 当前 clean checkout 在 F0 已证明缺少旧 runner 所需 API/CLI，故按顺序 gate 暂不伪造重跑结果；必须先完成 F2 修复并在同一修复源码上固定 CALCE/MICH、seed=2024、all-context 与 K100 两种 policy。该重跑仅作 policy 诊断，不能替代 F4 matched-control gate。

## 优势与风险

- 优势：使用同一历史轨迹直接比较两种 policy，避免重训噪声；K100 曲线存在时结论可复核。
- 风险：没有 checkpoint，不能验证 checkpoint 权重本身的 test 差异；一条 run 缺 K100 曲线，59/60 不是全覆盖。

F1=`COMPLETE`（离线部分）；F1.2=`BLOCKED_UNTIL_F2`。


## F1.2 实际两 fold policy 诊断（完成）

在修复后的同一当前源码 hash、seed=2024、相同 CALCE/MICH 数据与超参数下，分别运行 all-context 与 K100 selection；outer-test 全部 sealed。旧的 CALCE/all-context 首次 run 因启动时源码 hash 不同，标记为 `superseded_source_hash_mismatch`，不纳入下表。

| fold | all-context epoch | K100 epoch | all-context 选中 epoch 的 val K100 | K100 policy val K100 | 同源码 |
|---|---:|---:|---:|---:|---:|
| CALCE | 24 | 40 | 2.11697 | 2.07454 | 是 |
| MICH | 31 | 24 | 2.00290 | 2.01017 | 是 |

证据 JSON：`results/pcsa_mechanism_forensic_r1/policy_diagnostic/policy_diagnostic_summary.json`。这组结果只证明 policy 会改变选择 epoch/validation K100，**不用于任何 state mechanism claim**。
