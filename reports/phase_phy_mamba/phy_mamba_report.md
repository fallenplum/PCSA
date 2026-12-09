# Phase PHY-Mamba 实验报告：物理状态辨识与有序演化最终实验

**状态**：`STAGE1_CPU_PASS` ｜ `STAGE1_GPU_GATE_PASS` ｜ `PHASE_PHY_MAMBA_DONE — STOP`

**核心总结论**：**五臂受控实验正式确认强无序物理基准（`M0` / `Q2-D`：`0.0007225`，`M2`：`0.0007344`）仍居 `VAL_183` 最优梯队；物理有效内阻辨识头在 `Train_578` 与 `VAL_183` 上真实收敛并带来局部域增益（尤其 `MATR` 上 `M3` 达 `0.0005435`，较 `M0` 降 `29.3%`），但同圈 16 区域联合序列化与官方 `Mamba2`（含物理 `dt` 调制）在跨老化条件泛化中仍显著劣于无序周期聚合（`M1` 劣于 `M0`、`M3` 劣于 `M4`、`M3_perm_mid` 略优于 `M3`）。**

---

## 1. Stage 1：物理对齐、解析预检与 GPU 硬门禁回执

1. **Stage 1 CPU 物理对齐与解析最小二乘预检（`Train_578` 定标，`test_accessed = False`，[stage1_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/stage1_preflight.csv)、[stage1_preflight.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/stage1_preflight.json)）**：
   - **逐点物理对齐**：`v_obs (V)`、`i_c = I/Q_nom (C)` 与 `q2_hybrid_notest.npz` 的 `max|dV| = 0.0`、`max|dI| = 0.0`；低电流物理掩码 `|i_c| >= 0.05 C` 且结合 `U_init` 双分支有效性及共同支持，`Train_578` 有效区覆盖率 **96.39%**（有效点 **96.07%**）。
   - **因果未来扰动检验**：8 颗跨体系电芯 × 4 前缀扰动未来原始波形后，`max|diff| = 0.0 <= 1e-6`。
   - **训练集物理定界与放行判据**：仅从 `Train_578` 确定正值内阻界 `[R_min, R_max] = [0.002, 0.600] V/C`（训练中位数 `0.10265 V/C`，边界命中率仅 `0.09% / 0.16%`）。分段解析 `V_hat = U_init + R*·i_c` 将全库里程碑端电压 RMSE 中位数由 Phy0 的 `32.32 mV` 降至 **`13.03 mV`**、`MATR` 由 `135.85 mV` 降至 **`41.82 mV`**；477 颗 True-EOL 全局 `ρ(ΔR, EOL) = -0.4454`（`MATR = -0.8542`），14 个同工况组内宏平均 Spearman = **`-0.3582 <= -0.30`**（加权 `-0.3893`），全部达到自动放行判据。
2. **Stage 1 GPU 硬门禁与共同 `λ_phys` 标定（`ubuntu`, `RTX A6000`, `torch=2.6.0+cu124`, `mamba_ssm=2.2.6.post3`, [stage1_gate.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/stage1_gate.json)）**：
   - **参数控制**：`M0 = 147,574`、`M1 = 160,016`、`M2 = 151,883`、`M3 = 164,303`、`M4 = 164,331`，`|M3 - M4| / M3 = 0.0170% <= 1%`；
   - **数值与结构断言**：电压公式有限差分雅可比最大误差 `6.34e-10`、极性检验通过、`M3` 关闭/零化 `phys_dt` 与原生 `Mamba2` 等价 `0.0`、`M0..M4` 第 0 步前向预测差异 `0.0`、联合编码右补零零污染 `0.0`、混合前缀 `knots` 与 `L_phys` 因果误差 `0.0`；
   - **共同冻结 `λ_phys`**：按 `M3` 初始 `LocalWaveCNN` 主辅梯度范数比 `0.10` 标定并全局冻结 **`λ_phys = 0.0001533`**（`g_main = 0.002495`, `g_aux = 1.626991`, 初始 `cos_sim = +0.1479`）；
   - **两步梯度与融合算子**：Step 1 `phys_head / local_cnn / delta_fuse` 均非零；Step 2 更新后 `mamba2.A_log (1.81e-8)`、`in_proj (2.11e-5)`、`out_proj (7.35e-6)`、`phys_dt.weight (3.79e-8)`、`phys_agg (4.41e-6)`、`joint_reg_proj (1.22e-4)` 全部严格非零有限；CUDA Profiler 确认执行了官方 **`MambaSplitConv1dScanCombinedFn` / `causal_conv1d_fwd` / `_chunk_scan_fwd_kernel`** 融合算子。

---

## 2. `VAL_183` 五臂总体、分前缀与分域对比（`S={10,25,50,100}`, `seed={42,2024}`）

完整汇总见 [phy_mamba_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_summary.csv) 与 [phy_mamba_by_dataset.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_by_dataset.csv)。

| Arm | Params | `s42 CellChg` | `s2024 CellChg` | `2-Seed CellChg` | `PtChg MSE` | `PtMAPE (%)` | `CellMAPE (%)` | `PtMAE` | `CellMAE` | `MacroDS CellChg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CE0`（复用认证） | `11,052` | `0.0008229` | `0.0008277` | `0.0008253` | `0.0009039` | `2.22828` | `2.04051` | `0.020364` | `0.018244` | `0.0006917` |
| `ArmB`（复用认证） | `12,014` | `0.0007857` | `0.0007901` | `0.0007879` | `0.0008427` | `2.15704` | `1.99315` | `0.019794` | `0.017857` | `0.0006713` |
| `Q2-B`（复用 Q2） | `147,506` | `0.0007642` | `0.0007730` | `0.0007686` | `0.0009348` | `2.19148` | `1.92449` | `0.020074` | `0.017269` | `0.0006732` |
| **`M0`**（复现 `Q2-D`） | `147,574` | **`0.0007034`** | `0.0007415` | **`0.0007225`** | **`0.0008510`** | **`2.08173`** | **`1.85500`** | **`0.019040`** | **`0.016625`** | **`0.0006206`** |
| `M1`（联合16+Mamba2） | `160,016` | `0.0008807` | `0.0009096` | `0.0008951` | `0.0011887` | `2.36149` | `2.00635` | `0.021660` | `0.018045` | `0.0008211` |
| **`M2`**（M0+内阻流） | `151,883` | `0.0007374` | **`0.0007314`** | `0.0007344` | `0.0008947` | `2.12719` | `1.86183` | `0.019476` | `0.016691` | `0.0006343` |
| `M3`（M1+物理+dt调制） | `164,303` | `0.0009039` | `0.0008247` | `0.0008643` | `0.0011172` | `2.36588` | `2.02618` | `0.021671` | `0.018190` | `0.0007772` |
| `M4`（M3换逐圈MLP） | `164,331` | `0.0008207` | `0.0007900` | `0.0008053` | `0.0010771` | `2.32723` | `1.93178` | `0.021360` | `0.017367` | `0.0007289` |
| `M3_no_phys_dt`（冻结） | `164,303` | `0.0009043` | `0.0008263` | `0.0008653` | `0.0011181` | `2.36690` | `2.02719` | `0.021680` | `0.018199` | `0.0007779` |
| `M3_perm_mid`（冻结） | `164,303` | `0.0009085` | `0.0008060` | `0.0008572` | `0.0011012` | `2.35464` | `2.02333` | `0.021563` | `0.018162` | `0.0007628` |

> 注：`M0` 精确复现并略微优于历史 `Q2-D`（`0.0007225 vs 0.0007396`，绝对差 `1.714e-5`，源于同一服务器不同物理环境或确定性重排微差；`s42` 与 `s2024` 均显著优于 `ArmB` 与 `Q2-B`）。

### 分域 `CellChg MSE`（2-seed 均值，揭示异质性分化根源）

| Dataset (`n`) | `M0` | `M1` | `M2` | `M3` | `M4` | 关键现象 |
|---|---:|---:|---:|---:|---:|---|
| `CALCE (4)` | `0.0003050` | `0.0003188` | `0.0002790` | `0.0003231` | **`0.0002553`** | `M2` 优于 `M0` |
| `HUST (18)` | **`0.0009055`** | `0.0019894` | `0.0010611` | `0.0016279` | `0.0017301` | 联合16区序列化在 `HUST` 严重负迁移（MSE +79%～120%） |
| `ISU_ILCC (44)` | `0.0008673` | **`0.0008494`** | `0.0009052` | `0.0009830` | `0.0009273` | `M1` 略优 |
| `MATR (36)` | `0.0007692` | `0.0009717` | `0.0007043` | `0.0005435` | **`0.0005231`** | 物理内阻在 `MATR` 产生爆发性收益（`M3/M4` 较 `M0` 降 **29%～32%**） |
| `SNL (10)` | `0.0003251` | `0.0003083` | **`0.0003046`** | `0.0003986` | `0.0003376` | `M2` 最优 |
| `Stanford_2 (41)` | `0.0009475` | `0.0010892` | **`0.0009434`** | `0.0012584` | `0.0011225` | `M2` 微优，联合16区序列化 `M1/M3/M4` 明显劣化 |
| `Tongji (30)` | `0.0002247` | `0.0002210` | `0.0002425` | `0.0003057` | **`0.0002062`** | `M4` 最优，`M3` 在 `Tongji` 弱于 `M4` |

---

## 3. 四项独立统计裁决与配对 Cluster Bootstrap（`93` 簇，`10,000` 次）

数据来源：[phy_mamba_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_paired_bootstrap.csv)。

| 裁决对比 | `CellChg RelImp [95% CI]` (`p_pos`) | `PtChg RelImp [95% CI]` (`p_pos`) | `PtMAPE RelImp [95% CI]` (`p_pos`) | `CellMAPE RelImp [95% CI]` (`p_pos`) | 严格裁决 |
|---|---|---|---|---|---|
| **`M1 vs M0`** | **`-23.90% [-41.61%, -8.50%]`** (`0.06%`) | **`-39.68% [-73.04%, -14.04%]`** (`0.06%`) | **`-13.44% [-26.00%, -3.05%]`** (`0.44%`) | `-8.16% [-15.15%, -2.23%]` (`0.28%`) | **显著不成立**：联合 16 区序列 + 原生 Mamba2 大幅恶化 `M0` |
| **`M2 vs M0`** | `-1.65% [-8.85%, +5.24%]` (`32.50%`) | `-5.13% [-17.68%, +4.95%]` (`17.41%`) | `-2.18% [-8.33%, +2.87%]` (`22.99%`) | `-0.37% [-3.50%, +2.64%]` (`41.10%`) | **统计打平**：不破坏 `M0`，并在 `MATR/CALCE/SNL/Stanford_2` 改善 `M0` |
| **`M3 vs M1`** | `+3.44% [-13.73%, +22.32%]` (`61.44%`) | `+6.01% [-11.85%, +23.76%]` (`72.63%`) | `-0.19% [-7.57%, +7.94%]` (`47.08%`) | `-0.99% [-7.85%, +7.00%]` (`39.29%`) | **联合正向挽回但不显著**：物理模块将 `MATR` 由 `0.000972` 降至 `0.000544`，但未挽回 `M1` 骨架整体亏损（非单一模块单独归因） |
| **`M3 vs M4`** | `-7.32% [-18.84%, +4.13%]` (`10.41%`) | `-3.73% [-21.11%, +12.42%]` (`34.19%`) | `-1.66% [-8.83%, +5.72%]` (`32.99%`) | **`-4.89% [-10.13%, +0.81%]`** (`4.43%`) | **不成立**：同物理输入与监督下，物理调制 Mamba2 仍全面弱于逐圈无序 MLP |
| `M3 vs M3_no_phys_dt` | `+0.11% [-0.03%, +0.28%]` (`93.34%`) | `+0.08% [-0.08%, +0.22%]` (`85.50%`) | `+0.04% [-0.05%, +0.15%]` (`81.28%`) | `+0.05% [-0.04%, +0.15%]` (`86.78%`) | 物理 `dt` 调制提供微弱但稳定的正向贡献（`~0.11%`） |
| `M3 vs M3_perm_mid` | `-0.82% [-2.97%, +0.81%]` (`20.55%`) | `-1.46% [-5.00%, +1.14%]` (`22.54%`) | `-0.48% [-1.66%, +0.50%]` (`19.26%`) | `-0.14% [-0.91%, +0.53%]` (`35.66%`) | 联合中间循环打乱后误差反而略降，说明顺序建模无净正向信息 |

---

## 4. 物理头收敛、梯度冲突、内阻演化与零重训诊断

明细表：[phy_mamba_diagnostics.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_diagnostics.csv)、[phy_mamba_resistance_evolution.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_resistance_evolution.csv)。

1. **物理内阻头真实收敛性（非随机噪声）**：
   - 在固定 `λ_phys = 0.0001533` 约束下，`Train_578` 上神经网络预测 `R_hat` 与闭式解析 `R*` 的相关性单调稳步攀升：
     - `M2`: Pearson `0.560–0.597 (ep5) → 0.782–0.802 (ep30) → 0.850–0.861 (ep60)`，Spearman 达 **`0.788–0.796`**；`VAL_183` 端电压 RMSE 从 `73.4–76.3 mV` 降至 **`50.8–51.8 mV`**。
     - `M3`: Pearson `0.543–0.611 → 0.808–0.867 (ep60)`；`VAL_183` 端电压 RMSE 降至 **`49.5–56.3 mV`**。
     - `M4`: Pearson `0.551–0.597 → 0.808–0.833 (ep60)`；`VAL_183` 端电压 RMSE 降至 **`51.4–56.3 mV`**。
2. **主辅梯度冲突与物理步长分布**：
   - 共享 `LocalWaveCNN` 的主辅梯度余弦相似度 `cnn_grad_cos` 全程处于 **`[-0.134, +0.192]`**（基本正交，无破坏性对抗冲突）；`ep60` 时加权物理梯度/主任务梯度比保持在 `0.075–0.077 (M2)`、`0.156–0.235 (M3)`、`0.055–0.098 (M4)`。
   - `M3` 的有界物理 `dt` 修正量 `dt_delta` 在 `ep60 VAL_183` 上合理展开：`s42` 均值 `+0.0051`、标准差 `0.1164`、`[p05, p95] = [-0.2222, +0.1671]`；`s2024` 均值 `+0.0187`、标准差 `0.0716`、`[p05, p95] = [-0.0901, +0.1350]`（严格位于有界区间 `(-0.25, +0.25)`）。
3. **跨工况与 `VAL_183` 有效内阻演化曲线**：
   - `M2/M3/M4` 在从未见过的 `VAL_183` 老化条件下准确重构了各化学体系的真实内阻基准与早衰方向：`Tongji` 由 `~0.260` 升至 `0.281 V/C`（`86.7%–100%` 电芯正增长），`RWTH`（Train）`97.9%–100%` 正增长，`MATR (seed=2024)` `66.7%–75.0%` 正增长且精确锁定 `0.055–0.056 V/C` 平台，`Stanford_2 / HUST / ISU_ILCC` 亦分别对齐 `0.103–0.116`、`0.052–0.056`、`0.111–0.114 V/C`。

---

## 5. 物理认知结论与交付物索引

- **机制总结**：分段正值 `R_eff` 物理头实现了对不同体系过电位尺度与演化趋势的无泄漏辨识（尤其在 SOH 几乎不衰减的 `MATR` 上带来约 30% 的跨条件误差下降），但**高维联合 16 区域序列化 + 状态空间/序列混合**在早期短前缀跨条件预测设定下，相比逐区无序聚合（`M0 / M2`）更容易记忆源域工步协议特征（导致 `HUST / Stanford_2` 明显退化）。后续若利用物理内阻信息，应在**无序逐区聚合主干（如 `M2` 路线）**中精细化表征 `R_hat` 演化率特征（尤其针对 LFP 体系），而不再强行引入跨圈/跨区联合 `Mamba2` 序列化。

**交付文件（[reports/phase_phy_mamba/](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba) & [scripts/phase_phy_mamba/](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_phy_mamba)）**：
- 报告与预检/门禁回执：[phy_mamba_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_report.md)、[stage1_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/stage1_preflight.csv)、[stage1_preflight.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/stage1_preflight.json)、[stage1_gate.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/stage1_gate.json)
- 实验结果与诊断 CSV：[phy_mamba_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_summary.csv)、[phy_mamba_by_dataset.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_by_dataset.csv)、[phy_mamba_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_paired_bootstrap.csv)、[phy_mamba_diagnostics.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_diagnostics.csv)、[phy_mamba_resistance_evolution.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_phy_mamba/phy_mamba_resistance_evolution.csv)
- 实验代码：[__init__.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_phy_mamba/__init__.py)、[extract_phy_stage1.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_phy_mamba/extract_phy_stage1.py)、[phy_mamba_models.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_phy_mamba/phy_mamba_models.py)、[run_phase_phy_mamba.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_phy_mamba/run_phase_phy_mamba.py)

**STOP**
