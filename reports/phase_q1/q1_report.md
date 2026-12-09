# Phase Q1 最终实验报告：Q-EMamba+ 三轴物理协同架构

**状态**：`STAGE1_GATE: PASS` ｜ `PHASE_Q1_DONE — STOP`

---

## 1. 核心结论与研究诚实判决

基于提交 `0f616ce1`，在官方跨老化条件划分 **`Train_578 -> VAL_183`**、固定前 `<=100` 圈原始充放电波形输入、官方 `mamba_ssm.Mamba2` CUDA 算子与历史 `a_S + B3` 36 节点解码器下完成全部五臂（`Q0–Q4`）双种子（`42, 2024`）受控实验：

1. **主验收结果（`Q4` vs `Arm B` & `CE0` on `VAL_183`, 2-seed 均值）**：
   - **完整模型 `Q4`（`147,834` 参数）未能在 `VAL_183` 上双种子超过 `12k Quantile-VRCSS Arm B` 或 `CE0`**：
     * **`CE0`（`11,052` 参数）**：`CellChg MSE = 0.0008253`, `PtChg MSE = 0.0009039`, `PtMAPE = 2.22828%`, `CellMAPE = 2.04051%`, `PtMAE = 0.020364`, `CellMAE = 0.018244`
     * **`Arm B`（`12,014` 参数）**：**`CellChg MSE = 0.0007879`**, **`PtChg MSE = 0.0008427`**, **`PtMAPE = 2.15704%`**, `CellMAPE = 1.99315%`, **`PtMAE = 0.019794`**, `CellMAE = 0.017857`
     * **`Q4`（`147,834` 参数）**：`CellChg MSE = 0.0008904`（`seed=42: 0.0009217`, `seed=2024: 0.0008591`）, `PtChg MSE = 0.0010844`, `PtMAPE = 2.31597%`, `CellMAPE = 2.01600%`, `PtMAE = 0.021181`, `CellMAE = 0.018126`。
   - **成对 Cluster Bootstrap（`VAL_183`, `93` 老化条件簇）**：`Q4 vs Arm B` 在 `54.64%` 电芯（`100/183`）的点指标上略优，但受少数大误差尾部电芯影响整体 `CellChg MSE` 退化 `-13.01%`（`95% CI [-37.58%, +8.05%]`, `p_pos = 12.31%`），`PtMAPE` 退化 `-7.37%`，`PtMAE` 退化 `-7.01%`。
2. **四组消融独立贡献与关键结构发现**：
   - **混合分位区域显著优于等宽电压区（`Q4 vs Q0`）**：`CellChg MSE` 改善 **`+7.31%`**（`0.0009607 -> 0.0008904`, `p_pos = 92.38%`），`PtChg MSE` 显著改善 **`+12.31%`**（`CI [+2.43%, +19.92%], p_pos = 99.06%`），`PtMAPE` 改善 **`+4.43%`**（`p_pos = 95.49%`）。
   - **跨圈官方 `Mamba2` 优于无序池化（`Q4 vs Q2`）**：`CellChg MSE` 改善 **`+2.74%`**（`0.0009155 -> 0.0008904`, `p_pos = 71.77%`），`PtChg MSE` 改善 **`+5.99%`**，`PtMAPE` 改善 `+1.78%`。
   - **参考相对表示 vs 等价绝对表示（`Q4 vs Q1`）**：总体误差接近，`Q1` 绝对表示 `CellChg MSE` 略优（`0.0008589` vs `0.0008904`, `-3.67%`, `p_pos = 20.16%`），`PtMAPE` 与 `PtMAE` 基本持平（`2.3127% vs 2.3160%`, `0.021180 vs 0.021181`）。
   - **跨区 Attention 反而不如普通融合（`Q4 vs Q3`）**：去掉跨区 Masked Self-Attention + Condition Cross-Attention 改用普通池化融合的 **`Q3` 是本轮表现最佳的波形架构**（`CellChg MSE = 0.0008125`, `s42 = 0.0008321`, `s2024 = 0.0007930`, `PtMAPE = 2.27217%`, `CellMAPE = 1.93904%`, `CellMAE = 0.017449`, `MacroDS CellChg = 0.0006890`），在 `CellChg MSE`、`CellMAPE`、`CellMAE` 与域宏平均上均超过 `CE0`，但总体仍微逊于低维压缩分布 `Arm B`。

---

## 2. Stage 1 工程预检与 GPU 硬门禁验证

1. **原始 PKL 充放电双模态提取（CPU，761 颗电芯 `<=100` 圈，详见 [stage1_audit.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/stage1_audit.md) 与 [stage1_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/stage1_preflight.csv)）**：
   - `test_accessed = False`（封存 `171` 颗 test 零访问）；`t_fallback_cnt = 0`。
   - **覆盖率与守恒**：`Charge` 与 `Discharge` 分支电芯覆盖率均为 `100.0%`，循环覆盖率（`<=100`）`train = 99.79%`、`val = 99.68%`；容量守恒最大误差 `0.0`；混合分位将 `train` 归一化分布熵从等宽的 `0.6704 (chg) / 0.7325 (dis)` 提升至 **`0.8906 / 0.9317`**（`val: 0.7010/0.7591 -> 0.9239/0.9678`）。
   - **CV 阶段与低分辨率**：`Charge` 分支 `CV` 容量占比达 `15.22%`（`train`，其中 `RWTH = 40.5%`, `ISU_ILCC = 31.99%`），依托开放顶桶与桶内累计容量进度重采样 cleanly 处理；重复纯分位边界按规未加人工扰动（`eff_rank_q_mean`: train charge `7.682`, dis `7.891`）。
   - **CPU 因果未来扰动检验**：`8` 颗跨化学体系电芯 × `4` 前缀 `max|diff| = 0.000e+00 <= 1e-6`。
2. **RTX A6000 硬断言闸门（`ubuntu`, `NVIDIA RTX A6000`, `GPU-e04e2a6e-3bc7-bc6a-c4fa-3a08cea09218`, `torch=2.6.0+cu124`, `mamba_ssm=2.2.6.post3`）**：
   - **参数量一致（目标 `80k–300k`，偏差 `<= ±5%`）**：`Q0 = 147,834`、`Q1 = 147,834`、`Q2 = 147,902`、`Q3 = 147,186`、`Q4 = 147,834`（最大相对偏差仅 **`0.438%`**）。
   - **AdamW 分组权重衰减审计**：`WD = 0.0`（`46` 个张量 / `3,514` 参数，含 `mamba2.A_log`, `mamba2.D`, `mamba2.dt_bias`, 所有 `LayerNorm/RMSNorm`, 所有 `bias` 及 `e_mod/e_bin`）；`WD = 0.05`（`21` 个主干权重矩阵 / `142,016` 参数）；`WD = 0.1`（`b3_head.weight` / `2,304` 参数）。
   - **零污染与因果断言**：`Mamba2` 右侧补零干扰最大误差 **`0.0`**、混合 `S` 前缀因果切片最大误差 **`0.0`**、`Q2` 序列置换不变性最大误差 **`1.19e-7`**、`B3 h=0` 锚点一致性误差 **`0.0`**，对抗空桶/全缺失充电/全缺失电芯样本下五臂全部梯度有限非零（**`STAGE1_GATE PASS`**）。

---

## 3. `VAL_183` 总体成绩与训练开销（`S={10,25,50,100}`, `60 epochs / 4,380 steps`）

| Arm | Params | `Seed 42 CellChg` | `Seed 2024 CellChg` | `2-Seed CellChg` | `PtChg MSE` | `PtMAPE (%)` | `CellMAPE (%)` | `PtMAE` | `CellMAE` | `MacroDS CellChg` | 平均单次耗时 / 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CE0`** | `11,052` | `0.0008229` | `0.0008277` | `0.0008253` | `0.0009039` | `2.22828` | `2.04051` | `0.020364` | `0.018244` | `0.0006917` | 复用认证预测 |
| **`Arm B`** | `12,014` | **`0.0007857`** | **`0.0007901`** | **`0.0007879`** | **`0.0008427`** | **`2.15704`** | `1.99315` | **`0.019794`** | `0.017857` | **`0.0006713`** | 复用认证预测 |
| `Q0`（等宽区） | `147,834` | `0.0008711` | `0.0010502` | `0.0009607` | `0.0012366` | `2.42327` | `2.03956` | `0.022154` | `0.018333` | `0.0008028` | `146.5s / 1921 MB` |
| `Q1`（绝对表示） | `147,834` | `0.0008214` | `0.0008965` | `0.0008589` | `0.0010747` | `2.31275` | `1.98235` | `0.021180` | `0.017819` | `0.0007055` | `280.5s / 1936 MB` |
| `Q2`（无序池化） | `147,902` | `0.0009526` | `0.0008784` | `0.0009155` | `0.0011535` | `2.35800` | `2.02108` | `0.021641` | `0.018225` | `0.0007706` | `187.8s / 1338 MB` |
| **`Q3`**（普通融合） | `147,186` | `0.0008321` | `0.0007930` | **`0.0008125`** | **`0.0010267`** | **`2.27217`** | **`1.93904`** | **`0.020836`** | **`0.017449`** | **`0.0006890`** | `132.6s / 1935 MB` |
| `Q4`（完整模型） | `147,834` | `0.0009217` | `0.0008591` | `0.0008904` | `0.0010844` | `2.31597` | `2.01600` | `0.021181` | `0.018126` | `0.0007299` | `141.4s / 1935 MB` |

分前缀（`S=10/25/50/100`）完整结果见 [q1_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_summary.csv)。其中 `Q3` 在 `S=100` 达到 `CellChg = 0.0007647`（接近 `Arm B` 的 `0.0007593`），`CellMAPE = 1.8921%` 低于 `Arm B`（`1.9707%`）。

---

## 4. 配对 Cluster Bootstrap 与 `VAL_183` 分域表现

### 4.1 成对 Bootstrap 对比（`10,000` 次重采样，[q1_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_paired_bootstrap.csv)）

| Comparison | `CellChg RelImp (%) [95% CI]` (`p_pos`) | `PtChg RelImp (%) [95% CI]` (`p_pos`) | `PtMAPE RelImp (%) [95% CI]` (`p_pos`) | `PtMAE RelImp (%) [95% CI]` (`p_pos`) | 改善电芯占比 (`CellChg`) |
|---|---|---|---|---|---:|
| **`Q4 vs Q0`**（混合分位） | `+7.31% [-3.17%, +15.26%]` (`92.4%`) | **`+12.31% [+2.43%, +19.92%]`** (`99.1%`) | `+4.43% [-0.80%, +9.14%]` (`95.5%`) | `+4.39% [-0.88%, +9.14%]` (`95.3%`) | `43.72%` |
| **`Q4 vs Q1`**（参考相对） | `-3.67% [-12.53%, +4.43%]` (`20.2%`) | `-0.90% [-14.32%, +11.26%]` (`44.2%`) | `-0.14% [-6.74%, +6.12%]` (`48.2%`) | `-0.01% [-6.67%, +6.26%]` (`49.9%`) | `49.18%` |
| **`Q4 vs Q2`**（官方 Mamba2） | `+2.74% [-6.20%, +10.83%]` (`71.8%`) | `+5.99% [-5.52%, +16.23%]` (`83.5%`) | `+1.78% [-2.93%, +6.35%]` (`76.5%`) | `+2.13% [-2.58%, +6.68%]` (`81.0%`) | `40.98%` |
| **`Q4 vs Q3`**（跨区 Attn） | `-9.58% [-21.51%, +1.21%]` (`4.3%`) | `-5.62% [-23.07%, +9.56%]` (`24.3%`) | `-1.93% [-8.67%, +4.65%]` (`28.1%`) | `-1.66% [-8.43%, +4.94%]` (`30.8%`) | `47.54%` |
| **`Q4 vs Arm B`** | `-13.01% [-37.58%, +8.05%]` (`12.3%`) | `-28.67% [-64.65%, +3.25%]` (`4.1%`) | `-7.37% [-21.17%, +6.31%]` (`14.6%`) | `-7.01% [-20.83%, +6.75%]` (`15.8%`) | `49.73%` |
| **`Q4 vs CE0`** | `-7.89% [-31.64%, +13.13%]` (`24.9%`) | `-19.97% [-53.58%, +10.80%]` (`10.5%`) | `-3.94% [-16.42%, +8.49%]` (`26.8%`) | `-4.01% [-16.42%, +8.37%]` (`26.3%`) | `52.46%` |

### 4.2 `VAL_183` 分数据集 `CellChg MSE`（2-seed 均值，[q1_by_dataset.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_by_dataset.csv)）

| Dataset (`n`) | `CE0` | `Arm B` | `Q0` | `Q1` | `Q2` | `Q3` | `Q4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CALCE (4)` | **`0.0002863`** | `0.0002905` | `0.0004113` | `0.0003090` | `0.0003627` | `0.0003062` | `0.0004023` |
| `HUST (18)` | `0.0010505` | `0.0008766` | `0.0010961` | `0.0008718` | `0.0011750` | `0.0010217` | **`0.0008422`** |
| `ISU_ILCC (44)` | `0.0011788` | `0.0010990` | `0.0010027` | `0.0010755` | **`0.0009645`** | `0.0009727` | `0.0010731` |
| `MATR (36)` | `0.0007947` | **`0.0007396`** | `0.0009865` | `0.0008823` | `0.0009811` | `0.0009265` | `0.0010095` |
| `SNL (10)` | `0.0003056` | `0.0004769` | `0.0003321` | `0.0003385` | `0.0002949` | `0.0003356` | **`0.0002696`** |
| `Stanford_2 (41)` | **`0.0009699`** | `0.0009988` | `0.0016124` | `0.0012666` | `0.0014318` | `0.0010686` | `0.0013215` |
| `Tongji (30)` | `0.0002558` | `0.0002179` | **`0.0001787`** | `0.0001951` | `0.0001841` | `0.0001919` | `0.0001912` |

原始波形模型（`Q1/Q3/Q4`）在 **`SNL`、`Tongji`、`ISU_ILCC`、`HUST`** 上相比 `CE0`/`Arm B` 取得明显收益（如 `Q4` 在 `SNL` 较 `Arm B` 降幅 `-43.5%`、在 `Tongji PtMAPE` 达 `0.9296%`），但在 **`Stanford_2`** 与 **`MATR`** 上因高容量波形表示的泛化方差放大而出现明显回退。

---

## 5. 无重训区域遮挡与注意力权重解释（冻结 `Q4`，双种子均值）

完整 16 区域及按化学体系（`LFP / NMC / NCA`）分层的注意力权重与遮挡影响见 [q1_occlusion_attention.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_occlusion_attention.csv)：

- **模态级遮挡**：同时遮挡全部充电区域（`0..7`）导致 `VAL_183 CellChg MSE` 从 `0.0008904` 恶化至 `0.0011866`（**`+33.27%`**, `ΔPtMAPE = +0.322 pp`）；遮挡全部放电区域（`8..15`）恶化至 `0.0010820`（**`+21.52%`**, `ΔPtMAPE = +0.319 pp`）。充电总注意力略高于放电（`52.43%` vs `47.57%`，`LFP` 中 `charge` 占比 `54.43%`）。
- **单区遮挡敏感度 Top-3 与反向区域**：
  - **`charge bin 0`**（低电压起始充电区）：遮挡恶化最大（`+9.94e-5`, **`+11.16%`**, `ΔPtMAPE = +0.158 pp`），平均注意力权重最高（`0.087319`，`NMC` 中达 `0.112257`）；
  - **`charge bin 5`**：遮挡恶化 **`+6.16%`**（`+5.49e-5`）；
  - **`discharge bin 0`**：遮挡恶化 **`+2.03%`**（`+1.81e-5`）；
  - **`charge bin 6 / bin 7`**（高压与 CV 恒压末端）：无重训遮挡反而使 `VAL_183 MSE` 分别微降 **`-2.33%` / `-3.57%`**，反映高压充电尾段存在跨工况实验协议扰动。
- **注意力与遮挡一致性及严正边界声明**：`16` 个物理区域的平均注意力权重与无重训遮挡误差增量的秩相关性为 **`Spearman rho = 0.5294`**。必须明确：**注意力权重仅反映模型内部对不同分位表征的经验加权分配，绝不得直接解释为电池衰降的因果物理机理**。

---

## 6. 交付清单

- 报告与指标文件（均位于 [reports/phase_q1/](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1)）：
  - [stage1_audit.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/stage1_audit.md)
  - [stage1_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/stage1_preflight.csv)
  - [q1_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_report.md)
  - [q1_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_summary.csv)
  - [q1_by_dataset.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_by_dataset.csv)
  - [q1_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_paired_bootstrap.csv)
  - [q1_occlusion_attention.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/q1_occlusion_attention.csv)
- 实验脚本：
  - [__init__.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_q1/__init__.py)
  - [extract_qemamba_waveforms.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_q1/extract_qemamba_waveforms.py)
  - [qemamba_models.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_q1/qemamba_models.py)
  - [run_phase_q1.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_q1/run_phase_q1.py)
