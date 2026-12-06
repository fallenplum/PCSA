# A0：DIA 锚点评价口径修复核验报告 (ANCHOR_EVALUATION_FIX)

## 1. 漏洞定位与修复定义
- **原 DIA 实现偏差**：`scripts/signal_only_4lodo_epo/metrics.py` 的 `dense_from_queries()` 仅以 `[101..5000]` 128 个未来查询坐标构造 `dense[:, :5000]`，对 `< 101` 位置执行 `np.interp` 左端点外延，致使 `dense[:, 99]`（第 100 记录位置）实际读取了 `queries[:, 0]`（即第 101 位置预测）而非模型真实的 `out['anchor']` 输出。
- **修复方式**：新增 `dense_from_queries_with_anchor(q_pred, anchor_pred)`，显式赋值 `dense[:, 99] = actual_anchor_prediction`，并严格保持 `dense[:, 100:]`（101–5000 位置）完全不变。
- **全量 28 个冻结 Checkpoint（24 个十域 `Vanilla-Mamba2-Flow` + 4 个 V4 `M2-Physics`）最大影响幅度**：
  - `Full MAPE` (101–5000 窗口) 最大绝对变化：**`0.00e+00`**（严格为零）。
  - `Anchor MAE` 最大变化：`0.000668`；`Change MAE` 最大变化：`0.000535`；`Oracle-Anchor MAE` 最大变化：`0.000535`。
  - `Y_B1 MAE` 最大变化：`0.000537`；`Y_B3_short MAE` 最大变化：`0.000003`。

## 2. 修正前后十域均值对比（`Vanilla-Mamba2-Flow`, 统一双种子 `1234, 31415`）

| Arm | Mode | Full MAPE | Anchor MAE | Anchor MSE | Change MAE | Change MSE | Oracle MAE | `Y_B1` MAE | `Y_B3_short` MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1-A0_full` | `BEFORE_q101_proxy` | 6.2247% | 0.060364 | 0.005450 | 0.029424 | 0.002620 | 0.029424 | 0.031908 | 0.011366 |
| `E1-A0_full` | `AFTER_actual_anchor` | 6.2247% | 0.060382 | 0.005448 | 0.029477 | 0.002621 | 0.029477 | 0.032095 | 0.011366 |
| `E1-A1_chg_only` | `BEFORE_q101_proxy` | 5.2700% | 0.047997 | 0.003439 | 0.028169 | 0.002312 | 0.028169 | 0.032394 | 0.010341 |
| `E1-A1_chg_only` | `AFTER_actual_anchor` | 5.2700% | 0.048006 | 0.003442 | 0.028221 | 0.002315 | 0.028221 | 0.032517 | 0.010341 |
| `E1-A2_dis_only` | `BEFORE_q101_proxy` | 12.1678% | 0.086154 | 0.010827 | 0.041160 | 0.003766 | 0.041160 | 0.049747 | 0.017804 |
| `E1-A2_dis_only` | `AFTER_actual_anchor` | 12.1678% | 0.086193 | 0.010823 | 0.041201 | 0.003773 | 0.041201 | 0.049868 | 0.017804 |
| `E1-B_chg_B1_C` | `BEFORE_q101_proxy` | 10.4372% | 0.081944 | 0.010224 | 0.035233 | 0.003355 | 0.035233 | 0.054869 | 0.014650 |
| `E1-B_chg_B1_C` | `AFTER_actual_anchor` | 10.4372% | 0.082047 | 0.010241 | 0.035342 | 0.003368 | 0.035342 | 0.055104 | 0.014650 |
| `E1-B_chg_B3_L` | `BEFORE_q101_proxy` | 5.5157% | 0.050052 | 0.004139 | 0.029185 | 0.002663 | 0.029185 | 0.029927 | 0.011199 |
| `E1-B_chg_B3_L` | `AFTER_actual_anchor` | 5.5157% | 0.050127 | 0.004140 | 0.029239 | 0.002663 | 0.029239 | 0.030046 | 0.011198 |
| `E1-C_dis_B5_CL` | `BEFORE_q101_proxy` | 5.2646% | 0.047943 | 0.003429 | 0.027971 | 0.002283 | 0.027971 | 0.032067 | 0.010284 |
| `E1-C_dis_B5_CL` | `AFTER_actual_anchor` | 5.2646% | 0.047952 | 0.003431 | 0.028025 | 0.002286 | 0.028025 | 0.032194 | 0.010284 |

## 3. MATR 成对干预与 E3 原始预测头复核

- **MATR `E1-A0_full`**：修正前 Anchor MAE = `0.127595`, Change MAE = `0.022828`；修正后 Anchor MAE = `0.127729`, Change MAE = `0.022838`。
- **MATR `E1-A2_dis_only`（删除充电）**：修正前 Anchor MAE = `0.038085`, Change MAE = `0.037252`；修正后 Anchor MAE = `0.038368`, Change MAE = `0.037453`。
- **MATR `E1-B_chg_B1_C`**：修正后 Anchor MAE = `0.012198`, Change MAE = `0.061659`。

### 3.2 E3 `OriginalHead_FutureFlow`（修正前后）与最优 `Probe 4` 对比

| Target | Domains (`n>=min_n`) | `OriginalHead` BEFORE (MAE / R2_within) | `OriginalHead` AFTER (MAE / R2_within) | Best Probe 4 (MAE / R2_within) | Best Probe Spec |
|---|---:|---:|---:|---:|---|
| `Y_A` | 9 | 0.062584 / -0.1850 | 0.062593 / -0.1842 | 0.058929 / -0.4365 | `L4_cond_state_32/LightGBM` |
| `Y_B1` | 6 | 0.036943 / -7.1845 | 0.037032 / -7.1994 | 0.028862 / -2.8383 | `L4_flow_params_32/Ridge` |
| `Y_B3_short` | 7 | 0.009704 / -6.7605 | 0.009704 / -6.7607 | 0.007736 / -3.0970 | `L4_flow_params_32/Ridge` |
| `Y_B3_long` | 4 | 0.008652 / -1.9803 | 0.008652 / -1.9803 | 0.005685 / -0.6935 | `L4_state_16/LightGBM` |

## 4. 对 DIA 核心研究判断的影响结论
- `q[101]` 代理值与真实 `Anchor Head` 输出在绝大多数电池上相差仅 **`0.0001–0.0003 SOH`**（约 `1e-4` 量级，最大 Anchor MAE 变化 `0.000668`）。
- 因此，`ANCHOR_EVALUATION_FIX` 严格消除了 `dense[:, 99]` 读取第 101 位置代理值的索引偏差，**Full MAPE (101–5000) 严格不变（差 `0.0`），E1 成对干预方向与量级、MATR 负迁移分解及 E3 原始头瓶颈结论均不受影响**；后续 Phase A 与 Phase B 全部强制采用真实 `actual_anchor_prediction` 口径。
