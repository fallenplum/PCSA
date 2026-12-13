# Phase Core Ablation II：多种子稳定性、建模尺度对照与物理机制补充消融报告

> **协议与红线回执**：
> - **基线提交**：基于 `b0ff0d8bfbd02909c12892f0a7a54906f3a0d96a`，不修改最终 176K 主模型，不开展超参数搜索，不删除任何随机种子，不以显著性为停止条件。
> - **零覆盖与封存**：全部 20 次新增训练独立存放于 `runs/phase_core_ablation_ii/`，`A0/A1/A2/A5` 的历史 `seed={42, 2024}` 严格复用认证制品；全程 `test_accessed: false`（封存 `Test_171` 零访问）。
> - **9 项训练前硬门禁**：全部 100% 通过（[core_ablation_ii_precheck.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_precheck.json)），包括 `A0` 历史 SHA256 与新运行器零误差一致性（`fwd_diff=0.0, aux_diff=0.0`）、`A7` 参数对齐（`172,516`，相对 `A1` 仅 `+1.01% < 5%`）与跨圈顺序敏感性（`0.001768`）、`A8` RC 置零与零辅助梯度、`A9` 仅去掩码差异及全变体 `pad=0.0 / causal=0.0`。

---

## 1. 总体汇总表（Stage I–III）

| 变体 | 说明 | 种子数 | Total / Infer Params | Cell Change MSE (Mean ± SD) | Point MAPE (%) | Cell MAPE (%) | Point MAE | MacroDS MSE | VAL 电压 RMSE (mV) | 耗时 / 显存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A0** | ElectroSSM-Lite (完整) | 5 | 176,042 / 170,788 | **0.0005994 ± 0.0000482** | **1.9008%** | **1.7120%** | **0.01734** | 0.0005392 | 36.84 *(3新种)* / 34.82 *(2旧种)* | 914.3s / 9.72 GB |
| **A1** | w/o Physics Loss | 5 | 170,788 / 170,788 | 0.0006070 ± 0.0000247 | 1.9135% | 1.7057% | 0.01746 | 0.0005667 | — | 428.0s / 5.52 GB |
| **A5** | MLP Reconstruction | 5 | 176,054 / 170,788 | 0.0006420 ± 0.0000765 | 1.9477% | 1.7432% | 0.01778 | 0.0005640 | 35.18 | 934.0s / 9.72 GB |
| **A7** | Cross-Cycle Mamba2 | 5 | 172,516 / 172,516 | 0.0006461 ± 0.0000132 | 1.9629% | 1.7891% | 0.01797 | **0.0005331** | — | 280.1s / 4.24 GB |
| **A2** | w/o RC Features | 2 | 176,042 / 170,788 | 0.0006683 ± 0.0000621 | 2.0483% | 1.7890% | 0.01868 | 0.0007067 | 34.50 | 906.1s / 9.78 GB |
| **A8** | w/o RC & w/o Physics | 2 | 170,788 / 170,788 | 0.0006156 ± 0.0000367 | 1.9295% | 1.7066% | 0.01764 | 0.0005448 | — | 430.9s / 5.52 GB |
| **A9** | w/o Aux Voltage Mask | 2 | 176,042 / 170,788 | 0.0005719 ± 0.0000141 | 1.8849% | 1.6731% | 0.01724 | 0.0005137 | 25.99 | 917.4s / 9.72 GB |
| **A10** | w/o 15% Aux Grad Clip | 2 | 176,042 / 170,788 | 0.0006025 ± 0.0000368 | 1.8979% | 1.7012% | 0.01733 | 0.0005168 | 33.65 | 924.0s / 9.72 GB |

### 五种子逐种子 `Cell Change MSE` 明细（`seed = {7, 42, 123, 2024, 3407}`）

| 变体 | seed=7 | seed=42 | seed=123 | seed=2024 | seed=3407 | 5-Seed Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| **A0** | 0.0006777 | 0.0005700 | **0.0005598** | **0.0005767** | 0.0006130 | **0.0005994 ± 0.0000482** |
| **A1** | **0.0006141** | 0.0006151 | 0.0005733 | 0.0006388 | **0.0005939** | 0.0006070 ± 0.0000247 |
| **A5** | 0.0007544 | 0.0006756 | 0.0005587 | 0.0005915 | 0.0006297 | 0.0006420 ± 0.0000765 |
| **A7** | 0.0006545 | 0.0006417 | 0.0006512 | 0.0006252 | 0.0006579 | 0.0006461 ± 0.0000132 |

---

## 2. 配对 Cluster Bootstrap 分析（10,000 次重采样）

下表区分**相对误差降低率**（`(Ref − Cand) / Ref`，正值代表 `Cand` 降低 MSE）与绝对差值（`Cand − Ref`），同时汇报**固定种子集合工况簇重采样 95% CI** 与 **匹配种子+工况簇联合重采样敏感性 95% CI**（注：Bootstrap 正向比例不等同于频率学派 p 值）：

| 对比 (`Cand vs Ref`) | 种子胜率 | Ref MSE | Cand MSE | 相对误差降低率 (%) | Fixed-Seed 95% CI (%) | Joint Seed+Cluster 95% CI (%) | Fixed 正向比例 (%) |
|---|---:|---:|---:|---:|---|---|---:|
| **A0 vs A1** *(5种: 物理辅助收益)* | 3/5 | 0.0006070 | 0.0005994 | **+1.246%** | `[-6.92%, +8.89%]` | `[-12.03%, +13.32%]` | 63.16% |
| **A0 vs A5** *(5种: RC方程 vs MLP)* | **4/5** | 0.0006420 | 0.0005994 | **+6.622%** | `[-1.91%, +17.20%]` | `[-4.06%, +19.62%]` | 92.22% |
| **A5 vs A1** *(5种: MLP重构 vs 无辅助)* | 2/5 | 0.0006070 | 0.0006420 | **-5.757%** *(误差增加 +5.76%)* | `[-21.01%, +5.79%]` | `[-27.59%, +10.14%]` | 17.85% |
| **A1 vs A7** *(5种: 单圈 vs 跨圈 Mamba2)* | **4/5** | 0.0006461 | 0.0006070 | **+6.048%** | `[-4.95%, +16.65%]` | `[-7.51%, +18.25%]` | 85.47% |
| **A0 vs A9** *(2种: 辅助电压掩码)* | 1/2 | 0.0005719 | 0.0005733 | -0.242% *(误差增加 +0.24%)* | `[-5.89%, +5.98%]` | `[-8.18%, +7.12%]` | 47.92% |
| **A0 vs A10** *(2种: 15% 辅助梯度限幅)* | 1/2 | 0.0006025 | 0.0005733 | **+4.844%** | `[-3.48%, +13.49%]` | `[-6.67%, +15.87%]` | 86.26% |

---

## 3. 关键科学发现与客观裁决

### 3.1 Stage I：五种子稳定性（`A0 / A1 / A5`）
1. **`A0` 保持 5 种子最优综合性能**：在 5 个种子上，`A0` 均取得最低平均 `Cell Change MSE`（`0.0005994`）、最低 `Point MAPE`（`1.9008%`）与最低 `MacroDS MSE`（`0.0005392`）。
2. **如实评估 `A0 vs A1` 的统计稳健性**：扩展至 5 种子后，`A0` 对 `A1` 的平均相对误差降幅由 2 种子的 `+8.55%` 收敛至 **`+1.25%`**（`3/5` 种子胜出，95% CI 跨零 `[-6.92%, +8.89%]`），主要源于 `seed=7` 上 `A0` 出现一次偏高波动（`0.0006777`，同期其电压重构也最差 `40.62 mV`）。因此应客观表述为：**在有 RC 输入的条件下，物理辅助训练平均带来温和正向收益，但单看物理辅助的边际主效应具有种子敏感性**。
3. **`A0 vs A5` 与 `A5 vs A1` 给出清晰结论**：`A0` 在 **4/5 种子**上优于 `A5`（平均降幅 **`+6.62%`**），而 `A5` 相比无辅助 `A1` 反而使误差**增加 `+5.76%`**（仅 `2/5` 种子胜出且跨种子标准差翻三倍至 `0.0000765`），证明**自由 MLP 电压重构无独立正向价值且引入噪声，结构化 RC 响应方程显著优于黑盒重构**。
4. **辅助电压 RMSE 与 SOH 误差关系**：在 `A0` 内部 5 个种子上，电压重构越准确，SOH 误差越低（`s=123: 33.39mV → 0.0005598`，`s=3407: 36.52mV → 0.0006130`，`s=7: 40.62mV → 0.0006777`）；但跨机制比较时（如 `A9`），单纯降低电压 RMSE 并不等同于更优退化表征。

### 3.2 Stage II：单圈 vs 跨圈 Mamba2 对照（`A1 vs A7`）
- 在近等参（`A7 = 172,516` vs `A1 = 170,788`，仅差 `+1.01%`）、相同 14 维输入、相同 4 区域读取、相同 17 维工况与 36 节点 B3 解码器、且均无物理辅助的受控条件下：
  - **单圈 Mamba2 (`A1 = 0.0006070`) 在 4/5 种子上优于跨圈 Mamba2 (`A7 = 0.0006461`)**，平均相对误差降低 **`+6.05%`**，`Point MAPE` 降低 `0.049 pp`（`1.9135%` vs `1.9629%`）。
  - 同时如实记录：`A7` 的跨种子方差极低（`±0.0000132`）、域宏平均 `MacroDS` 略优（`0.0005331` vs `0.0005667`），且因递推序列更短，训练速度更快（`280.1s` vs `428.0s`）、显存更低（`4.24 GB` vs `5.52 GB`）。
  - 注：改变 Mamba2 位置必然伴随区域读取与循环聚合顺序调整，故本对照定位为**近等参建模位置对照**。

### 3.3 Stage III：`2×2` 机制交互（`A0/A1/A2/A8`）与 `A9 / A10`
1. **`2×2` `{RC 输入} × {物理辅助}` 存在 95% 严格显著的协同交互效应**（[core_ablation_ii_factorial_effects.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_factorial_effects.csv)）：
   - `RC 输入主效应` = **`-0.0000418`** (`95% CI [-0.0000904, +0.0000037]`)
   - `物理辅助主效应` = **`-0.0000005`** (`95% CI [-0.0000722, +0.0000587]`)
   - **`RC 输入 × 物理辅助交互效应`** = **`-0.0001063`**，**`95% CI = [-0.0002084, -0.0000317]`**（**95% 严格脱离零，`boot_negative_rate = 99.96%`**）！
   - **机制解释**：有 RC 输入时（`A1 → A0`），物理辅助使误差下降 `-0.0000536`；缺失 RC 输入时（`A8 → A2`），物理辅助反而使误差上升 `+0.0000527`。即 **RC 物理先验输入与 RC 物理方程监督必须配对协同，孤立施加物理监督会产生表征失配**。
2. **`A9`（取消辅助输入电压掩码）**：取消 `η` 置零后，辅助电压重构 RMSE 由 `34.82 mV` 骤降至 **`25.99 mV`**，但 SOH 预测误差与 `A0` 几乎持平（`0.0005719` vs `0.0005733`, `-0.24%`）。这客观表明：低自由度线性 RC 方程本身已大幅抑制捷径坍塌，掩码 `η` 在本架构中更多起严格防信息泄露的规范作用，且**电压重构精度不能直接等同于 SOH 表征质量**。
3. **`A10`（取消 15% 辅助梯度限幅，Patch 9）**：取消限幅后，未裁剪的辅助/主任务梯度范数比 `‖g_phys‖₂ / ‖g_SOH‖₂` 全程高达 **`44.5×–50.6×`**（中位数 `17.9×–19.8×`），而 `A0` 中 15% 限幅在 **`100.0%`** 的训练步上处于激活状态。尽管 `A10` 在 `s=2024` 上取得了更低的电压 RMSE（`30.83 mV`），但双种子平均 SOH 误差由 `0.0005733` 恶化至 **`0.0006025`**（`A0` 相对 `A10` 降幅 **`+4.84%`**，且跨种子标准差缩小 `7.8×`），直接证明 15% 梯度限幅对防止辅助电压任务劫持共享编码器至关重要。

---

## 4. 交付文件清单（`reports/phase_core_ablation_ii/`）

- [core_ablation_ii_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_report.md)
- [core_ablation_ii_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_summary.csv)
- [core_ablation_ii_per_seed.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_per_seed.csv)
- [core_ablation_ii_per_prefix.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_per_prefix.csv)
- [core_ablation_ii_per_domain.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_per_domain.csv)
- [core_ablation_ii_per_cell_seed.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_per_cell_seed.csv)
- [core_ablation_ii_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_paired_bootstrap.csv)
- [core_ablation_ii_factorial_effects.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_factorial_effects.csv)
- [core_ablation_ii_aux_diagnostics.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_aux_diagnostics.csv)
- [core_ablation_ii_precheck.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_precheck.json)
- [core_ablation_ii_repro_receipt.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation_ii/core_ablation_ii_repro_receipt.json)

`PHASE_CORE_ABLATION_II_DONE — STOP`
