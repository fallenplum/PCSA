# Phase D1：认证 V10 电池退化曲线探索性分析报告

> **数据纪律声明**：本报告严格基于认证 V10 数据集开展纯 CPU 描述性探索，**零模型训练、零架构预设、零创新宣称**。所有形态发现、分位统计、方差坍缩测算与代表性样本选择均**仅使用 `train` 集（`N=578`）**；`val` 集（`N=183`）仅独立记录于台账元数据表以作库存核对；封存 `test` 集（`N=171`）**全程禁止且零访问（`test_accessed == False`）**。所有真实 `EOL` 归一化分析均**仅针对 `477` 颗非右删失（`True EOL`）训练电芯**进行离线描述性统计，严禁作为任何在线预测输入。

---

## 1. 数据库存、质量核对与验证集隔离

- **脚本与数据溯源**：由 [run_trajectory_discovery_d1.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_d1/run_trajectory_discovery_d1.py) 联合读取认证 `Scheme B` 数据包、`phase3x_raw_meta_ir.pt` 与经 `load_train_val_whitelist` 鉴权的 `761` 个本地 `.pkl` 原始文件（`578 train + 183 val`，零测试文件）。
- **总览台账**：[cell_trajectory_inventory.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/cell_trajectory_inventory.csv) 完整记录全部 `761` 颗电芯（以 `split` 列严格区分 `train=578` 与 `val=183`）的原始容量、认证 `Q_label`、V10 重建 `SOH`、有效循环数、化学体系、工况、DoD、EOL 与右删失标签。
- **原始容量 vs V10 SOH 一致性（Train 578）**：在两者同时有效的循环上，原始放电容量归一值（`Q_raw / Q_label`）与 V10 `soh_target` 的中位 MAE 为 **`2.30e-8`**（p95 为 `5.81e-5`，中位最大绝对偏差 `1.19e-7`），仅在部分尖峰/异常截断循环上存在因果滤波差异（最大单点差值见于 `ISU_ILCC` `0.264`、`Tongji` `0.141`、`MATR` `0.133`、`SNL` `0.123`）。
- **完整逐电芯图册（Small Multiples，20 页覆盖 578/578 训练电芯零遗漏）**：索引见 [atlas_index.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/atlas_index.csv)，20 张 `6×6` 高密度拼图位于 `reports/trajectory_discovery_d1/figures/atlas_01_CALCE_p1.png` 至 `atlas_20_UL_PUR_p1.png`（浅灰线叠加原始 `Q_dis/Q_label`，蓝实线为 `True EOL`，橙虚线为 `Right-Censored`）。

| 数据集 | Train 总数 | Train True-EOL | Train Right-Censored | Train True-EOL 中位寿命 | Val 独立库存数（未参与探索） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CALCE` | 5 | 5 | 0 | 534.0 | 4 (True EOL=4, RC=0) |
| `HUST` | 44 | 0 | **44 (100%)** | — | 18 (True EOL=0, RC=18) |
| `ISU_ILCC` | 142 | 141 | 1 (0.7%) | 728.0 | 44 (True EOL=44, RC=0) |
| `MATR` | 103 | 58 | **45 (43.7%)** | 546.5 | 36 (True EOL=18, RC=18) |
| `MICH` | 30 | 30 | 0 | 322.0 | 0 |
| `RWTH` | 48 | 48 | 0 | 669.5 | 0 |
| `SNL` | 34 | 32 | 2 (5.9%) | 503.0 | 10 (True EOL=10, RC=0) |
| `Stanford_2` | 101 | 101 | 0 | 678.0 | 41 (True EOL=41, RC=0) |
| `Tongji` | 69 | 62 | 7 (10.1%) | 406.0 | 30 (True EOL=29, RC=1) |
| `UL_PUR` | 2 | 0 | **2 (100%)** | — | 0 |
| **合计** | **578** | **477 (82.5%)** | **101 (17.5%)** | **610.0** | **183 (True EOL=146, RC=37)** |

---

## 2. 宏观退化曲线、右删失结构与预测视距样本支持

对应图表：[fig01_all_train_overview.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig01_all_train_overview.png)、[fig02_by_dataset_10panel.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig02_by_dataset_10panel.png)、[fig03_by_chemistry_and_condition.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig03_by_chemistry_and_condition.png)、[fig04_eol_and_obs_length_dist.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig04_eol_and_obs_length_dist.png)、[fig05_horizon_support_and_quantiles.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig05_horizon_support_and_quantiles.png)；完整支撑表：[horizon_support.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/horizon_support.csv)。

### 核心实证观察

1. **显著的跨域基线高度与极化差异**：
   - 在周期起点（`S=1`–`10`），不同数据集的初始 SOH 中位数跨越 **`0.904` 至 `1.089`**：`HUST` 中位 `soh_init = 1.089`、`Stanford_2 = 1.022`、`ISU_ILCC = 1.004`、`CALCE = 1.003`、`MICH = 0.994`、`MATR = 0.971`、`RWTH = 0.965`、`SNL = 0.964`、`Tongji = 0.950`、`UL_PUR = 0.904`。
   - 即便同属 **LFP** 体系（`n=154`），`HUST` 全部从 `~1.09` 起步，而 `MATR` 与 `SNL-LFP` 从 `~0.97` 起步，且 `HUST`（`44/44`）与 `MATR` 的长寿命部分（`45/103`）构成训练集 `101` 颗右删失电芯的主体（占比 `89/101 = 88.1%`）。
2. **长跨度样本支持衰减与“幸存者/删失抬头假象”**：
   - 关键预测视距的有效样本支持（`ALL_TRAIN=578`）：

| 循环位置 `c` | 总有效电芯 `n_valid` (占比) | 仍存活 True-EOL | 仍存活 Right-Censored | 全局 SOH 中位数 | 全局 p10–p90 跨度 | IQR (p75–p25) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 578 (100.0%) | 477 | 101 | 0.9723 | 0.8803 – 1.0468 | 0.0895 |
| 200 | 566 (97.9%) | 467 | 99 | 0.9578 | 0.8497 – 1.0352 | 0.1055 |
| 500 | 408 (70.6%) | 316 | 92 | **0.9232** | 0.8263 – 1.0413 | 0.1075 |
| 1000 | 120 (20.8%) | 60 | 60 | **0.9463** | 0.8138 – 1.0304 | 0.1400 |
| 1500 | 81 (14.0%) | 36 | 45 | 0.9243 | 0.8411 – 0.9832 | 0.0808 |
| 2000 | 48 (8.3%) | 26 | 22 | 0.8851 | 0.8343 – 0.9536 | 0.0657 |
| 3000 | 17 (2.9%) | 14 | 3 | 0.8573 | 0.8116 – 0.9192 | 0.0542 |
| 5000 | 1 (0.2%) | 0 | 1 | 0.8738 | — | — |

   - **核心发现**：在 `c=500 -> 1000` 之间，全局有效样本由 `408` 骤降至 `120`（`MICH`/`Tongji`/`CALCE` 基本退出，`RWTH` 于 `c=782` 全部退出，`Stanford_2` 从 `96` 跌至 `7`），右删失电芯比例由 `22.5%` 升至 **`50.0%`**，且 `HUST`（高起点 `1.089`）占留存样本的 `36.7%`（`44/120`）。这导致全局样本均值/中位数 SOH 在 `c≈700–1000` 区间出现从 **`~0.905` 反升至 `~0.955`** 的宏观“假回升”（`fig05b`）。这意味着**任何直接拟合跨数据集原始循环边际均值的模型都会在 `c>500` 受到严重的删失幸存者偏差污染**。

---

## 3. 曲线形态、同工况去均值差异与“倍速伸缩 vs 形态分叉”方差坍缩率

对应图表：[fig06_raw_vs_eol_normalized_aligned.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig06_raw_vs_eol_normalized_aligned.png)、[fig07_within_condition_demeaned_deviations.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig07_within_condition_demeaned_deviations.png)；全表：[trajectory_shape_statistics.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/trajectory_shape_statistics.csv)。

### 3.1 形态异质性概览（曲率、膝点与局部恢复）

1. **三类共存的宏观曲率形态**（未强行聚类，由弦距与中点凹度 `concavity_mid = SOH(u=0.5) - 0.5*(SOH(u=0.05)+SOH(u=1.0))` 描述）：
   - **上凸加速退化 / 晚膝点型（`concavity_mid > +0.05`，`knee_frac > 0.70`）**：`Stanford_2`（中位 `+0.075`，`knee_frac=0.724`）、`HUST`（`+0.071`，`0.596`）、`MATR`（`+0.070`，`0.726`）、`MICH`（`+0.063`，`0.771`）。前期极缓，在寿命 `60%–80%` 附近拐折骤降。
   - **下凹初期快衰 / 缓平台型（`concavity_mid < 0`，`knee_frac < 0.37`）**：`Tongji`（中位 `-0.014`，`knee_frac=0.287`）、`SNL`（`-0.014`，`0.367`）、`RWTH`（`-0.010`，`0.369`）。初期 `SEI` 生长/内阻变化主导前段衰减，随后进入近线性缓衰。
   - **准线性及混合波动型（`concavity_mid` 介于 `0.008–0.017` 但 IQR 较大）**：`ISU_ILCC`（中位 `+0.011`，`IQR=0.0375`）与 `CALCE`（`+0.017`，`IQR=0.0298`）内部同时存在平直衰减与带膝点曲线。
2. **高频锯齿状局部容量恢复与 RPT 跳变**：
   - 全训练集 **`63.0%`** 的电芯存在至少一次单步容量回升 `> 0.005`（`0.5% SOH`）。在 `CALCE`、`RWTH`、`Stanford_2`、`ISU_ILCC`（`99.3%–100%` 电芯出现）、`SNL`（`82.4%`）和 `MICH`（`80.0%`）中，定期静置/参考性能测试（RPT）引发显著的锯齿状容量回弹（p90 单步回升幅度达 `0.025–0.073 SOH`）；而在连续快充循环的 `HUST`（`0%`）、`MATR`（`8.7%`）和 `Tongji`（`10.1%`）中曲线几乎单调平滑。
   - **局部例外记录**：`477` 颗 `True-EOL` 电芯中仅 `2` 颗在 `soh_end > 0.85` 处终止（`ISU-ILCC_G21C3.pkl` 在 `c=447` 仍为 `0.9445`、于 `c=449` 因原始容量骤降至 `0.049 Ah` 触发 EOL；`ISU-ILCC_G43C3.pkl` 在 `c=992` 为 `0.9839`、于 `c=994` 触发 EOL）。

### 3.2 核心定量回答：时间倍速伸缩 vs 形态分叉（方差坍缩率）

在严格排除右删失样本后的 `477` 颗 `True-EOL` 电芯上，我们在各自真实观测区间内无外推插值，对比原始循环坐标 `c >= 10`（取活跃电芯占比 `>= 50%` 周期平均 `Var_active50` 与样本加权 `Var_weighted`）和真实 EOL 归一化坐标 `u = c / EOL in [0.05, 1.00]` 下的跨电芯方差坍缩率 `(1 - Var_eol / Var_raw) * 100%`：

| 分析范围（仅 True-EOL） | `n_EOL` | 原始坐标方差 `Var_raw (a50)` | EOL 归一方差 `Var_eol` | 原始 SOH 方差坍缩率 `(a50 / w)` | 首圈对齐方差 `Var_aln (a50)` | 首圈对齐 EOL 方差 `Var_aln_eol` | 首圈对齐方差坍缩率 `(a50 / w)` | 主导方差形态归因 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **全局 `ALL_TRAIN`** | **477** | 0.003525 | 0.002395 | **32.1% / 30.2%** | 0.002417 | 0.001533 | **36.6% / 42.5%** | **混合主导（约1/3时间缩放，约2/3形态与基线分叉）** |
| **数据集：`MATR`** | 58 | 0.000708 | 0.000225 | **68.2% / 70.1%** | 0.000829 | 0.000176 | **78.8% / 78.7%** | **时间倍速缩放高度主导** |
| **数据集：`SNL`** | 32 | 0.001973 | 0.000660 | **66.6% / 52.7%** | 0.001801 | 0.000527 | **70.7% / 65.3%** | 时间倍速主导（多体系混杂次之） |
| **数据集：`Stanford_2`** | 101 | 0.000647 | 0.000362 | **44.0% / 43.7%** | 0.000640 | 0.000249 | **61.1% / 60.5%** | 强时间缩放 + 中等 RPT/基线偏差 |
| **数据集：`ISU_ILCC`** | 141 | 0.003630 | 0.002063 | **43.2% / 39.4%** | 0.003850 | 0.001208 | **68.6% / 67.1%** | 强时间缩放 + 初始高度/RPT 偏移 |
| **数据集：`Tongji`** | 62 | 0.000233 | 0.000101 | **56.7% / 58.2%** | 0.000242 | 0.000276 | **-14.2% / -7.5%** | 初始偏差+曲线族跨工况曲率分化 |
| **数据集：`MICH`** | 30 | 0.000805 | 0.000403 | **50.0% / 48.3%** | 0.000223 | 0.000368 | **-65.0% / -64.5%** | 初始基线分离使原始固定周期差很小，但跨条件形状分叉 |
| **数据集：`RWTH`** | 48 | 0.000060 | 0.000055 | **8.0% / 6.9%** | 0.000062 | 0.000053 | **13.3% / 11.5%** | **极低方差 + 非缩放锯齿与早发斜率分叉** |
| **同工况：`Stanford_2__c174`** | 6 | 0.000685 | 0.000055 | **92.0% / 91.7%** | 0.000641 | 0.000037 | **94.2% / 93.9%** | **同工况纯倍速缩放（>91%方差坍缩）** |
| **同工况：`MATR__c8`** | 6 | 0.000363 | 0.000037 | **89.7% / 89.4%** | 0.000266 | 0.000033 | **87.5% / 86.7%** | 同工况纯倍速缩放 |
| **同工况：`MATR__c10/c14/c15`** | 5/5/5 | — | — | 61.0% – 80.6% | — | — | **84.3% – 90.8%** | 同工况强倍速缩放 |
| **同工况：`Tongji__c129`** | 22 | 0.000227 | 0.000030 | **86.7% / 85.7%** | 0.000249 | 0.000038 | **84.9% / 83.9%** | 同工况强倍速缩放（45C 快衰分叉极早期已现） |
| **同工况：`MICH__c122`** | 10 | 0.000136 | 0.000025 | **81.9% / 79.7%** | 0.000128 | 0.000024 | **80.9% / 78.6%** | 同工况膝点时间缩放主导 |
| **同工况：`Tongji__c132`** | 23 | 0.000020 | 0.000007 | **63.3% / 63.1%** | 0.000010 | 0.000012 | **-19.4% / -20.1%** | 轨迹极紧（`EOL IQR=22`），初始偏差即占去均值主导部分 |
| **同工况：`MICH__c120/c121`** | 9/11 | — | — | 37.3% / 44.5% | — | — | **-136.8% / 0.2%** | 个别单细胞早期凹陷或晚发膝点主导异质性（`fig07` 红线） |

**结论直答**：
1. **全局尺度上，个体退化并非单一的“通用主曲线倍速缩放”**：全局真实 EOL 归一化仅消除了 **`32.1%`（原始） / `36.6%`（首圈对齐）** 的跨电芯方差；剩余 **`63%–68%`** 的全局方差源于跨数据集/化学体系截然不同的曲线曲率（上凸膝点 vs 下凹快衰）、初始极化高度与 RPT 锯齿幅值。
2. **在固定数据集和单一老化条件内部，“时间倍速缩放”大幅上升但呈显著的双模态分型**：
   - 在膝点型或加速型大跨度同工况组（`Stanford_2 c174`、`MATR c8/c10/c14/c15`、`Tongji c129`、`MICH c122`），EOL 归一化可坍缩 **`80%–94%`** 的方差，表明**同工况下的生命长短差异主要表现为沿着相近退化模板的快慢倍速推进**。
   - 反之，在 `RWTH c124`（仅 `8%–13%` 坍缩）和 `MICH c120/121`、`Tongji c130/132`（`fig07`）中，同工况去均值个体偏离曲线呈现出**固定垂直偏移 + RPT 恢复振幅差异 + 个别早死电芯早期大幅下凹**，首圈对齐后经 EOL 归一化方差不降反升（负坍缩率）。

---

## 4. 早期微观特征与“早期相似—后期分叉”电芯对叠加检验

对应图表：[fig08_early_zoom_S10_25_50_100.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig08_early_zoom_S10_25_50_100.png)、[fig09_rep_short_mid_long_life.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig09_rep_short_mid_long_life.png)、[fig10_early_similar_late_divergent_overlay.png](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/figures/fig10_early_similar_late_divergent_overlay.png)；选样台账与数据：[representative_cells_selection.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/representative_cells_selection.csv)、[early_divergent_pairs_overlay.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/early_divergent_pairs_overlay.csv)。

### 4.1 确定性选样规则（零人工挑拣）

1. **短/中/长寿命代表样本（`fig09`）**：分别在 `MATR`（LFP）、`Stanford_2`（NMC）与 `ISU_ILCC`（NMC）全部 `True-EOL` 且前 100 圈有效点数 `>= 80`、且 `c~3` 与 `c~100` 均具合法放电 `V(SOC)` 与 `VRCSS` 观测的电芯中，按 `eol_cycle_number` 升序严格选取 **`p10`（Short）、`p50`（Mid）、`p90`（Long）** 分位电芯：
   - `MATR`：`b2c44`（455）/ `b2c36`（534）/ `b4c29`（887）
   - `Stanford_2`：`Regular_149`（537）/ `Regular_137`（678）/ `Regular_301`（962）
   - `ISU_ILCC`：`G60C4`（406）/ `G25C1`（728）/ `G40C4`（2678）
2. **早期 SOH 相似但后期退化悬殊样本对（`fig10`）**：在同 `(dataset, aging_condition_id)` 组内搜索所有满足前 100 圈有效交集 `>= 70`、`MAE(SOH_A - SOH_B, 1..100) < 0.005` 且 `|SOH_A(c~100) - SOH_B(c~100)| < 0.006` 的 `True-EOL` 电芯对（全训练集共 810 对，覆盖 7 个数据集），按 `EOL_ratio = max(EOL)/min(EOL)` 降序，取来自 4 个不同数据集的首位代表对：
   - **Pair 1 (`ISU_ILCC c=260`)**：`G21C2`（EOL=745）vs `G21C3`（EOL=449，注意后者于 `c=448` 突降触发 EOL），`MAE=0.0047`，`1.66×`。
   - **Pair 2 (`Tongji c=130`)**：`Tongji2_CY25-05_1--13`（EOL=327）vs `1--12`（EOL=199），`MAE=0.0033`，`1.64×`。
   - **Pair 3 (`MATR c=15`)**：`MATR_b4c16`（EOL=909）vs `MATR_b4c31`（EOL=559），`MAE=0.0043`，`1.63×`。
   - **Pair 4 (`RWTH c=124`)**：`RWTH_024`（EOL=765）vs `RWTH_038`（EOL=513），`MAE=0.0026`，`1.49×`。

### 4.2 前 100 圈早期特征的关键发现

1. **`fig08`（S=10/25/50/100）显示标量 `SOH(1..100)` 在域内存在严重信息瓶颈**：对于 `MATR`、`Stanford_2` 及绝大多数 `LFP`/`NMC` 膝点型电芯，前 50–100 圈 `SOH` 几乎水平（斜率接近 0，甚至微升），不同寿命电芯在 `SOH(1..100)` 空间高度重叠。
2. **`fig10` 同轴叠加揭露：当 `SOH(1..100)` 重合（MAE 0.0026–0.0047）时，高 SOC 末端放电电压弛豫 `dV(SOC)` 与部分 VRCSS 桶演化已呈现可观测分化（但在部分电极/RPT 体系中仍较微弱）**：
   - **最强分化出现在 `MATR c=15` 与 `Tongji c=130`**：在 `MATR_b4c16 (909)` vs `b4c31 (559)` 中，虽然 `c=100` SOH 仅差 `0.004`，短命电芯 `b4c31` 在放电末端 `SOC≈0.90–0.95` 的电压演变量 `dV(c100 - c3)` 已骤降至 **`-250 mV` 附近**（同一周期 `V_long(100) - V_short(100)` 在末端达 `+104.4 mV` 以上，5% 网格上最大 `|dV_L - dV_S| = 81.5 mV`，VRCSS `L1|q100_L - q100_S| = 0.0481`）。在 `Tongji c=130` 中，短命电芯 `1--12 (199)` 在 `SOC≈0.84` 同样出现更深的末端电压下潜（5% 网格最大 `|dV_L - dV_S| = 64.2 mV`，VRCSS 5 号及 8 号高电压平台桶演化差异 `L1|dq_L - dq_S| = 0.0245`）。
   - **中等/混合分化出现在 `RWTH c=124`**：`RWTH_024 (765)` vs `RWTH_038 (513)` 的 VRCSS 低电压平台演化（1–3 桶与 6 桶）以及早期高 SOC 段（`SOC=0.1–0.3`）`dV(SOC)` 呈现 `79.8 mV` 局部极值差异（5% 网格上），`L1|dq_L - dq_S| = 0.0411`（部分受第 100 圈前后 RPT/工况采样窗口相对位置影响）。
   - **弱分化例外（`ISU_ILCC c=260`）**：`G21C2` 与发生 `c=448` 突降的 `G21C3` 在前 100 圈 `V_L(100) - V_S(100)` 仅差 `5.4 mV`，VRCSS 分布差 `0.0129`，说明**前 100 圈电化学指纹能够预警渐进式极化/活性锂损失驱动的后期加速分叉，但难以提前识别突发机械/测试突变型截断**。
3. **`fig09` 跨寿命分位特征对比**：在 `MATR` 与 `Stanford_2` 中，不同寿命分位在放电 ICA 峰高（`ica_pk_h`）与 VRCSS 中段主容量桶（`MATR` 6/7 号桶、`Stanford_2` 3/4 号桶）的截距与前 100 圈衰落斜率上呈明显差异；但在 `ISU_ILCC` 中不同测试协议（DoD/电流）主导了 `ICA_h`（`1.8–4.5`）与 `VRCSS` 桶分布的绝对位置，跨工况混用绝对特征而不做工况条件化会引入巨大尺度混淆。

---

## 5. 可检验的研究假设（仅作后续探索备忘，不预设架构）

基于上述纯粹数据事实，提出四项可在后续对照实验中严格检验的研究假设：

1. **假设 H1（水平-速率分离的物理可行性与边界）**：在训练集中，跨数据集预测误差主要由**基线极化高度（`soh_init ∈ [0.904, 1.089]`）**与**跨化学体系/工况的曲率分型（`concavity_mid ∈ [-0.024, +0.081]`）**驱动；而在同工况内部（特别是膝点型组），**`80%–94%`** 的个体方差可归结为一维或低维寿命倍速因子。因此，后续任何预测框架若试图直接从绝对标量跨工况回归残差 `y(h) - f_cal(h)`，在同工况内或可由少数速率隐变量表征，但在跨数据集/长视距（`c > 500`）时极易过拟合到 `HUST/MATR` 的删失生存偏差或截然不同的曲率族。
2. **假设 H2（高 SOC 末端电压弛豫 `dV(SOC)` 与局部 VRCSS 增量对早期可辨识性的补充）**：对于 `SOH(1..100)` 高度重合但真实 EOL 相差 `1.5–1.65×` 的同工况电芯对，可辨识分化并非均匀分布在整个放电过程，而是集中于**高 DoD/放电末端区域（`SOC ≈ 0.80–0.95`）的 `dV(c_late - c_early)` 陡降**以及**对应高电压/平台区 VRCSS 容量桶的相对迁移 `dq_bin`**。仅依赖全局均值池化或宽平滑统计量可能稀释这一局部末端极化信号。
3. **假设 H3（删失权重与长视距评估偏差假设）**：由于 `c >= 1000` 区间仅剩 `20.8%` 训练样本且其中 `50%` 为右删失电芯（集中在 `HUST` 与高起点 `ISU_ILCC`），若训练或评估损失不显式对**循环位置支持衰减**和**右删失尾部缺失**保持鲁棒，长视距残差估计将在 `c > 700` 发生系统性正向偏置。
4. **假设 H4（RPT 锯齿事件与单调假设失配假设）**：全训练集 `63.0%` 电芯含 `>0.5%` 的非单调恢复事件，集中在 `CALCE/RWTH/ISU_ILCC/Stanford_2/MICH/SNL`。任何假设单调光滑演化的隐状态演化假设，在这些含定期 RPT 恢复的数据集上都会遭遇结构性系统误差（在 `RWTH c=124` 中直接表现为 EOL 归一化方差坍缩率仅 `8%–13%`）。

---

## 6. 交付物清单

- [run_trajectory_discovery_d1.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_d1/run_trajectory_discovery_d1.py)
- [cell_trajectory_inventory.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/cell_trajectory_inventory.csv) (`761` rows: `578 train + 183 val`)
- [trajectory_shape_statistics.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/trajectory_shape_statistics.csv) (`31` groups incl. global/dataset/chemistry/condition variance collapse rates)
- [horizon_support.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/horizon_support.csv) (`308` rows across global + 10 datasets)
- [atlas_index.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/atlas_index.csv) (`578` train cells mapped to 20 grid pages)
- [representative_cells_selection.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/representative_cells_selection.csv) & [early_divergent_pairs_overlay.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/trajectory_discovery_d1/early_divergent_pairs_overlay.csv)
- `reports/trajectory_discovery_d1/figures/`：`30` 张 PNG（`14.21 MB`，零散装 578 单电芯 PNG、零大体积 JSON）
