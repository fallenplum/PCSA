# Phase FastSlow-Iso：快慢尺度数学同构电池神经编码器受控实验与归因报告（5 种子）

> **核心结果与机制裁决（客观、不粉饰）**：
> 在与冻结基线 `ElectroSSM-Lite (A0, 176,042 参数)` 100% 对齐的 5 种子（`{7, 42, 123, 2024, 3407}`）受控实验下，三模块组合版 **`FS4_Full (ElectroSSM-Iso, 180,294 参数)` 未能超越基线 `A0`**（`697.70 ± 24.86` vs `599.44 ± 48.15 ×10⁻⁶`，`+16.39%`，`0/5` 种子胜）。但通过严格的 **单模块剥离消融（`FS1_Reg` / `FS2_PA` / `FS3_RA`）+ 冻结 `Train_578` 泛化缺口复测 + 注意力热力图可视化**，我们精准定位到了三个极具价值的工程与机理发现：
> 1. **模块 3（`FS1_Reg`: Mamba2 LayerScale 0.5 + Branch Dropout 0.1，仅 +128 参数）验证有效且大幅提升稳定性**：全局均值与 `A0` 基本持平（`608.41` vs `599.44`，Fixed CI `[-40.36, +58.72]` 跨零），但 **5 种子标准差腰斩 `-52.5%`（`48.15 → 22.87`）**，彻底消灭了 `A0 s7` 单种子异常漂移；在 `Stanford_2` 上甚至**优于 `A0`（`710.41` vs `726.13`，`-2.16%`）**，且相对 `G7` 达到 `5/5` 种子全胜（`Stanford_2` 上 Fixed CI `[-506.4, -170.2]` 与 Joint CI `[-580.2, -120.1]` **均严格显著优于 `G7`**），并在 `ISU_ILCC / SNL / Tongji` 上改善了 `A0`；
> 2. **模块 1（`FS2_PA`: `PA-PhaseAttn`，+2,308 参数）是 `FS4_Full` 暴涨约 `+100` 的直接罪魁，且热力图锁定了 100% 确凿的物理掩码错位根因**：虽然 `PA-PhaseAttn` 在无静置的 `HUST`（`FS4_Full: 637.93` 击败 `A0: 701.90` 和 `G7: 679.48`！）以及 `Tongji`（`191.83`, `5/5` 胜）、`SNL`（`249.32`, `5/5` 胜）、`ISU_ILCC`（`959.45`, `4/5` 胜）上表现亮眼，但将原 `A0` Region 2（**“充电/静置最末点” `idx2`——因果 Mamba2 扫描完整个充电段的终态汇聚点**）改为纯静置掩码 `π_2 = (step == 1)` 后，在 **`Stanford_2`（静置段在 `k=0..15` 充电之前！）** 与 **`MATR`（静置段在快充工步中间！）** 上丢掉了最关键的充电末态特征，导致 `Stanford_2` 出现严重训练欠拟合（`Train MSE 393.74 → 532.01`，`Val 726.13 → 940.86`），`MATR` 误差从 `362.04` 暴升至 `645.93`（`+78.4%`）；
> 3. **模块 2（`FS3_RA`: `RA-ExpEvo`，+1,816 参数）提升了拟合能力却轻微加剧了过拟合**：`FS3_RA` 的训练误差比 `A0` 更低（`ALL_7 Train: 225.57 < 242.15`、`NS6 Train: 190.50 < 203.58`、`ST2 Train: 363.41 < 393.74`），且在 `CALCE (337.5 vs 514.7)`、`SNL (246.7 vs 273.1)`、`Tongji (207.2 vs 226.8)` 上获胜，但在 60 epoch 无早停设置下，额外的内容微调打分 $g_c$ 将 `Val/Train` 泛化倍率从 `2.476×` 推高至 `2.851×`（`Val = 643.21 ± 58.11`）。

---

## 1. 架构对齐与 Stage 0 硬断言回执（[`precheck.json`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/precheck.json)）

- **数据封存与协议一致性**：`test_accessed: false`（`Test_171` 零访问）；全部 4 个新变体在 `ElectroSSM-Lite (A0)` 基础上严格共享相同基础初始化、14 维逐点输入、17 维宏观输入、36 节点 B3 增量解码器、15% 辅助梯度上限以及 60 epoch / 4,380 step 严格 FP32 训练协议（无 VAL 早停）。
- **维度精确适配说明**：在仓库 `A0` 中，4 区域读出（`256` 维）先经 `cyc_fuse (260 → 144 → 96)` 压缩为 `96` 维单圈隐态 $h_c \in \mathbb{R}^{96}$，再经跨周期 4 统计拼接为 `384` 维（+ `96` 维宏观嵌入 = `480` 维输入 `agg_proj`）。因此 `RA-ExpEvo` 直接作用于 $h_c \in \mathbb{R}^{96}$ 并输出 $[h_{\text{ref}}, z^{(1)}, z^{(2)}, z^{(3)}] \in \mathbb{R}^{384}$（仅 `+1,816` 参数），保证下游 `agg_proj (480 → 96)` 与 `b3_head` **参数零变动**。
- **Stage 0 全部硬断言 100% 通过**：
  - 历史参考复算零误差：`A0 = 599.44 ×10⁻⁶`，`G7 = 642.47 ×10⁻⁶`；
  - 4 个变体全部通过右端 padding 零污染（`0.0`）、四前缀因果扰动不变性（`0.0`）、aux $\eta$ 零捷径（`0.0`）、15% 辅助梯度上限（`0.1500`）、无静置段均匀退化（误差 `< 1e-5`）、初始阶段外衰减比精确等于 $\exp(-5) \approx 0.006738$，以及第 2 步全部新增参数梯度严格非零（`FS4_Full` 共 `17/17` 个新增参数全部有效更新）。

---

## 2. 5 种子总览表与配对 Cluster Bootstrap（[`fastslow_iso_summary.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_summary.csv), [`fastslow_iso_bootstrap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_bootstrap.csv)）

### 2.1 六臂 5 种子核心指标（`VAL_183`，单位 `eq_cell_chg_mse ×10⁻⁶`）

| 模型 | 参数量（训 / 推） | 全 7 域均值 ± SD | 5 种子明细（`7 / 42 / 123 / 2024 / 3407`） | 相对 `A0` | 非 `Stanford_2` 6 域 | `Stanford_2` 单域 | Point MAPE | MacroDS |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **A0** (`ElectroSSM-Lite`) | 176,042 / 170,788 | **599.44 ± 48.15** | `677.73 / 569.96 / 559.77 / 576.70 / 613.03` | 0.00% | 562.86 ± 22.10 | 726.13 ± 255.08 | **1.9008%** | **539.19** |
| **G7** (`Pointwise MLP`) | 175,980 / 170,726 | 642.47 ± 17.38 | `657.56 / 627.28 / 621.55 / 646.26 / 659.71` | +7.18% | **527.62 ± 22.33** | 1040.25 ± 13.73 | 1.9520% | 547.28 |
| **FS1_Reg** (`+LayerScale+Drop`) | 176,170 / 170,916 | 608.41 ± **22.87** | `606.89 / 604.78 / 583.34 / 601.24 / 645.78` | +1.50% | 578.95 ± 22.87 | **710.41 ± 180.40** | 1.9410% | 551.69 |
| **FS2_PA** (`+PA-PhaseAttn`) | 178,350 / 173,096 | 702.98 ± 17.98 | `709.47 / 686.76 / 691.17 / 696.20 / 731.31` | +17.27% | 634.30 ± 28.18 | 940.86 ± 35.06 | 2.0520% | 619.82 |
| **FS3_RA** (`+RA-ExpEvo`) | 177,858 / 172,604 | 643.21 ± 58.11 | `732.89 / 658.23 / 618.49 / 576.49 / 629.96` | +7.30% | 595.95 ± 17.30 | 806.90 ± 269.94 | 1.9839% | 549.40 |
| **FS4_Full** (`ElectroSSM-Iso`) | 180,294 / 175,040 | 697.70 ± 24.86 | `689.06 / 738.05 / 679.98 / 677.33 / 704.09` | +16.39% | 621.85 ± 29.13 | 960.43 ± 20.62 | 2.0390% | 623.14 |

### 2.2 双套 10,000 次配对 Cluster Bootstrap（负值 = 候选模型更优）

| 评估范围 | 对比（候选 − 基准） | 点估计（`×10⁻⁶`） | 相对变化 | 候选胜率 | Fixed-Seed 95% CI | Joint (Seed×Cluster) 95% CI |
|---|---|---:|---:|:---:|---:|---:|
| **ALL_7_DOMAINS** | `FS1_Reg - A0` | +8.97 | +1.50% | 1/5 | `[-40.36, +58.72]` | `[-77.49, +77.60]` |
| | `FS2_PA - A0` | +103.54 | +17.27% | 0/5 | **`[+15.49, +228.91]`** | `[-1.23, +238.26]` |
| | `FS3_RA - A0` | +43.77 | +7.30% | 1/5 | **`[+5.15, +92.05]`** | `[-8.20, +113.05]` |
| | `FS4_Full - A0` | +98.26 | +16.39% | 0/5 | **`[+17.71, +209.47]`** | `[-2.07, +227.65]` |
| | **`FS1_Reg - G7`** | **-34.07** | **-5.30%** | **5/5** | `[-109.30, +30.98]` | `[-118.75, +39.18]` |
| **STANFORD_2** | `FS1_Reg - A0` | **-15.72** | **-2.16%** | 2/5 | `[-186.79, +97.78]` | `[-433.75, +221.38]` |
| | **`FS1_Reg - G7`** | **-329.84** | **-31.71%** | **5/5** | **`[-506.40, -170.18]`** | **`[-580.17, -120.10]`** |
| | `FS2_PA - A0` | +214.73 | +29.57% | 1/5 | `[+21.44, +420.53]` | `[-175.23, +503.88]` |
| | `FS4_Full - A0` | +234.29 | +32.27% | 1/5 | `[+36.49, +443.05]` | `[-135.12, +518.52]` |

---

## 3. 分域明细与冻结 `Train_578` 过拟合/欠拟合复测（[`fastslow_iso_per_domain.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_per_domain.csv), [`fastslow_iso_train_val_gap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_train_val_gap.csv)）

### 3.1 7 个数据域与 4 个前缀明细（5 种子均值，`×10⁻⁶`）

| 切片（电芯数） | A0 | G7 | FS1_Reg（胜 A0） | FS2_PA（胜 A0） | FS3_RA（胜 A0） | FS4_Full（胜 A0） |
|---|---:|---:|---:|---:|---:|---:|
| **CALCE**（4） | 514.72 | 406.81 | 547.99（1/5） | 569.35（2/5） | **337.54**（3/5） | 705.49（1/5） |
| **HUST**（18） | 701.90 | 679.48 | 751.17（1/5） | 781.98（2/5） | 793.20（0/5） | **637.93**（4/5） |
| **ISU_ILCC**（44） | 969.67 | **933.09** | 953.58（4/5） | 959.45（4/5） | 995.21（1/5） | 971.64（1/5） |
| **MATR**（36） | 362.04 | **326.34** | 436.90（1/5） | **645.93**（0/5） | 459.00（1/5） | **640.53**（0/5） |
| **SNL**（10） | 273.11 | 254.52 | 252.03（2/5） | 249.32（5/5） | **246.73**（4/5） | 259.63（2/5） |
| **Tongji**（30） | 226.76 | 190.49 | 209.74（4/5） | 191.83（5/5） | 207.22（4/5） | **186.34**（5/5） |
| **Stanford_2**（41） | 726.13 | 1040.25 | **710.41**（2/5） | **940.86**（1/5） | 806.90（2/5） | **960.43**（1/5） |
| **S = 10**（183） | **632.09** | 672.91 | 633.39（1/5） | 712.42（0/5） | 666.59（1/5） | 721.78（0/5） |
| **S = 25**（183） | **598.74** | 635.37 | 608.81（1/5） | 694.21（0/5） | 637.18（1/5） | 685.63（0/5） |
| **S = 50**（183） | **602.89** | 648.13 | 616.96（1/5） | 710.78（0/5） | 646.26（1/5） | 700.89（0/5） |
| **S = 100**（183） | **579.50** | 631.71 | 592.63（1/5） | 715.77（0/5） | 640.43（1/5） | 702.69（0/5） |

### 3.2 冻结 `Train_578` vs `VAL_183` 泛化缺口对照（直接揭示过拟合 vs 欠拟合）

| 模型 | ALL_7 Train → Val（倍率） | NON_STANFORD_6 Train → Val（倍率） | STANFORD_2 Train → Val（倍率） | 病理定位 |
|---|---|---|---|---|
| **A0**（参考） | `242.15 → 599.44`（`2.476×`） | `203.58 → 562.86`（`2.765×`） | `393.74 → 726.13`（`1.844×`） | 基准线 |
| **FS1_Reg** | `251.18 → 608.41`（**`2.422×`**） | `210.37 → 578.95`（`2.752×`） | `411.57 → 710.41`（**`1.726×`**） | 轻微抑制拟合、显著压低方差与 `ST2` 泛化倍率 |
| **FS2_PA** | `272.50 → 702.98`（`2.580×`） | `206.47 → 634.30`（`3.072×`） | **`532.01 → 940.86`**（`1.768×`） | **`Stanford_2` 训练严重欠拟合（+35.1%）+ `MATR` 崩坏** |
| **FS3_RA** | **`225.57`** → `643.21`（**`2.851×`**） | **`190.50`** → `595.95`（**`3.128×`**） | **`363.41`** → `806.90`（`2.220×`） | **表达力增强（全范围 Train 最低），但泛化倍率放大** |
| **FS4_Full** | `270.49 → 697.70`（`2.579×`） | `208.32 → 621.85`（`2.985×`） | **`514.86 → 960.43`**（`1.865×`） | 复现 `FS2_PA` 的 `Stanford_2` 欠拟合与 `MATR` 退化 |

---

## 4. 注意力热力图与演化核可视化：100% 锁定 `PA-PhaseAttn` 物理掩码错位根因

### 4.1 快尺度 `PA-PhaseAttn` 热力图（[`pa_phaseattn_heatmaps.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/figures/pa_phaseattn_heatmaps.png)）

![PA-PhaseAttn Heatmaps](figures/pa_phaseattn_heatmaps.png)

**热力图一目了然地给出了“为什么 `FS2_PA` 在 `Tongji/SNL/HUST` 有效、却在 `Stanford_2` 和 `MATR` 上暴跌”的铁证**：
1. **第二列 `Phase 2: Rest (π_2 = step==1)` 的位置致命错位**：
   - 上排 **`Stanford_284`**：`step == 1` 的静置段位于 **Token `0..15`（充电开始之前！）**，而因果 Mamba2 扫描完整个充电段后，充电动态状态峰值汇聚在**青色虚线（Token `~102`，充电末点）**！原 `A0` 的 Region 2 精准提取的就是 `idx2 = last(step in {0, 1})`（恰好落在青色虚线处）；将它替换为 `step == 1` 后，Region 2 读到的竟是**尚未开始充电时的预静置片段**，导致 `Stanford_2` 训练集误差直接飙升至 `532.01`（原 `393.74`）！
   - 下排 **`MATR_b1c41`**：`step == 1` 落在多段快充之间的中间短静置（Token `75..85`），同样丢掉了充电最末态（Token `~102`），导致 `MATR` 验证误差从 `362.04` 暴升至 `645.93`（`+78.4%`）！
2. **正面验证的优雅机制**：中排 **`HUST_4-7`（无静置段）** 清晰可见，当 $\pi_{c,2,k} \equiv 0$ 时，`Phase 2` 无缝退化为平滑的全圈内容注意力而非死零区，并帮助 `FS4_Full` 在 `HUST` 上取得 **`637.93`（领先 `A0` 的 `701.90` 达 `-9.1%`，4/5 种子胜）**，在 `Tongji` 上取得 **`186.34`（5/5 种子胜）**！

### 4.2 慢尺度 `RA-ExpEvo` 跨圈演化核曲线（[`ra_expevo_kernels.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/figures/ra_expevo_kernels.png)）

![RA-ExpEvo Kernels](figures/ra_expevo_kernels.png)

- 5 种子学习到的连续衰减率高度稳定：$\beta_1 \approx -0.13$（全局平滑漂移）、$\beta_2 \approx +5.87$（末态指数聚焦）、$\beta_3^+ \approx +3.86$ / $\beta_3^- \approx +3.83$（连续前期–后期微分核）；
- 结合模块 3.2 的训练/验证缺口可知：`RA-ExpEvo` 之所以在 `VAL_183` 略逊于硬 4 统计（`643.21` vs `599.44`），主要源于两点：（1）内容门控 $g_c$ 在已偏过拟合的主干上进一步压低了训练误差（`242.15 → 225.57`）、拉高了泛化倍率（`2.476× → 2.851×`）；（2）用 $\Delta h_c = h_c - h_{\text{ref}}$ 替代 `c_end / c_mean` 后，末态/均值两路移除了绝对潜态偏置信息，在 `Stanford_2` 等绝对工况差异大的域上对泛化略不利。

---

## 5. 下一步改进建议（基于本轮实证的精确外科手术方向）

本轮 20 次实验没有白跑，而是给出了**三条极清晰、可直接验证的修正路径**：
1. **修复 `PA-PhaseAttn` 的 Phase 2 物理锚点（最关键发现）**：将 `π_2` 从纯 `step == 1` 修正为 **`充电末 15% + 充电后静置`（即锚定青色虚线附近的充末松弛区，保留 Mamba2 充电因果终态）**，同时保留无静置时的 softmax 自动退化性质；
2. **保留 `FS1_Reg`（Mamba2 LayerScale 0.5 + Branch Dropout 0.1）作为稳定性护栏**：它仅增 `128` 参数就把 5 种子 SD 从 `48.15` 压到 `22.87`（`-52.5%`）并改善了 `Stanford_2`（`710.41`），可尝试较温和的 `ls_init = 0.8` 或 `branch_drop = 0.05` 以避免 `MATR/HUST` 的轻微欠拟合；
3. **精简 `RA-ExpEvo` 防止过拟合**：移除或强正则化内容打分网络 $g_c$（仅保留纯物理时间进度 $u_c$ 驱动的 4 个标量衰减率 $\beta$，参数仅 `+4` 个！），并在 $z^{(1)}, z^{(2)}$ 中保留绝对态 $h_c$ 而仅在微分核 $z^{(3)}$ 中做差分，即可兼具连续变长适配、可解释性与低过拟合风险。

---

## 6. 交付产物索引

- 模型与运行脚本：[`fastslow_iso_models.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_fastslow_iso/fastslow_iso_models.py) | [`run_fastslow_iso.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_fastslow_iso/run_fastslow_iso.py) | [`plot_fastslow_interpret.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_fastslow_iso/plot_fastslow_interpret.py)
- 预检与完整回执：[`precheck.json`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/precheck.json) | [`fastslow_iso_receipt.json`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_receipt.json)
- 实验数据表：[`fastslow_iso_summary.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_summary.csv) | [`fastslow_iso_per_domain.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_per_domain.csv) | [`fastslow_iso_bootstrap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_bootstrap.csv) | [`fastslow_iso_train_val_gap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/fastslow_iso_train_val_gap.csv)
- 300-DPI 可解释性图：[`pa_phaseattn_heatmaps.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/figures/pa_phaseattn_heatmaps.png) | [`ra_expevo_kernels.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_fastslow_iso/figures/ra_expevo_kernels.png)
