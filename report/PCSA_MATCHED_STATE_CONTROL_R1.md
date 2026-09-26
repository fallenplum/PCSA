# PCSA Matched State Control R1

## 目的与协议

主问题是 battery-specific observable state 是否通过 conditional computation 提供独立信息。Pattern 固定关闭，并使用 11D conditioner；K=100 (`context_100_mape_percent`) 选择；outer-test 在 development 阶段 sealed；development seed=2024。

## 已实现的控制接口

- `state_mode=true/off/mean/shuffled`。
- `state_summary_mode=true/off/mean/shuffled`。
- `state_summary_slot=false` 产生真正 no-summary fusion；保留 `use_state_summary=false` 的 fixed-slot 形式作为兼容诊断。
- source-train-only mean profile 由 probe 从 train batteries 计算并写入 manifest；mean/shuffle 不读取 labels。
- `DegradationConditionedBlock` 的 scope=`none/attention/ffn/both` 对 inactive chunks 不接收梯度。

## F4 矩阵（待运行）

| Variant | modulation | summary | slot | 状态 |
|---|---|---|---:|---|
| T-Mod_T-Sum | true | true | yes | PENDING |
| T-Mod_M-Sum | true | train_mean | yes | PENDING |
| M-Mod_T-Sum | train_mean | true | yes | PENDING |
| M-Mod_M-Sum | train_mean | train_mean | yes | PENDING |
| T-Mod_NoSum | true | off | no | PENDING |
| NoMod_T-Sum | off | true | yes | PENDING |
| NoMod_M-Sum | off | train_mean | yes | PENDING |

F4 必须先完成 CALCE + MICH gate，再扩展 10 folds。当前没有任何 F4 数值，因此不得写 True-vs-Mean 的机制 claim。
